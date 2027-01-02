//! 1-Click Tissue Microarray (TMA) Automatic De-Arrayer (Track 6B-1).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `ChaCha8Rng` + `libm` + `BTreeMap`
//! deterministic implementation (0-bit parity between native and `wasm32-unknown-unknown`):
//! - Adaptive foreground tissue segmentation (auto-detecting brightfield dark-on-light vs.
//!   fluorescence light-on-dark polarity with coarse illumination flattening and Otsu thresholding)
//! - 4-connected component extraction with marching-squares contour circularity, convex-hull
//!   solidity, 2nd-moment elongation, and physical area filtering
//! - Deterministic `ChaCha8Rng`-seeded RANSAC 2D rotated/skewed regular lattice solver
//!   `(origin, u_vec, v_vec)` followed by 2-pass exact global OLS affine refinement
//! - Canonical row/column grid labeling (`A1..P24` and beyond) with explicit `Present`,
//!   `Missing`, `Folded`, and `Partial` core QC flags
//! - Clinical metadata map join (`join_tma_clinical_map`) producing strictly bounded crop ROIs
//!   (pixel + micrometer coordinates with halo padding) ready for `HaloTiledExecutor`.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_fabs, det_floor, det_hypot, det_round, det_sin, det_sqrt,
    deterministic_rng, median_f64, next_u64_below, percentile_f64, solve_linear_system,
    NeumaierSum, PI, SQRT_2,
};
use crate::microscopy::threshold_otsu;
use crate::spatial::convex_hull_area_px;

// ===========================================================================
// Public Types & Parameters
// ===========================================================================

/// Foreground intensity polarity of the TMA thumbnail.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TmaForegroundPolarity {
    /// Automatically infer polarity by comparing slide border median against Otsu threshold.
    Auto,
    /// Brightfield histology (H&E / IHC): dark tissue cores on bright glass background.
    DarkOnLight,
    /// Fluorescence / darkfield imaging: bright tissue cores on dark background.
    LightOnDark,
}

/// Per-core tissue quality / presence status on the TMA lattice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TmaCoreStatus {
    /// Intact, well-formed tissue core present at the lattice site.
    Present,
    /// Empty / missing core slot (no tissue detected above threshold).
    Missing,
    /// Folded, torn, or severely distorted tissue core (low solidity/circularity or high elongation).
    Folded,
    /// Partial core (reduced tissue area or clipped by the slide boundary).
    Partial,
}

/// Configuration parameters for `dearray_tma_slide`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaDearrayParams {
    pub polarity: TmaForegroundPolarity,
    /// Subtract coarse 8x8 tile 15th-percentile illumination surface before Otsu thresholding.
    pub adaptive_illumination_flatten: bool,
    /// Minimum plausible core diameter in micrometers (default `200.0`).
    pub min_core_diameter_um: f64,
    /// Maximum plausible core diameter in micrometers (default `3000.0`).
    pub max_core_diameter_um: f64,
    /// Minimum circularity (`4*pi*A / P^2`) required for RANSAC lattice-fitting inlier candidates (default `0.45`).
    pub min_circularity: f64,
    /// Optional expected grid row count (used to retain missing edge rows / validate extent).
    pub expected_rows: Option<usize>,
    /// Optional expected grid column count (used to retain missing edge columns / validate extent).
    pub expected_cols: Option<usize>,
    /// Maximum allowed shear/skew deviation from 90 degrees between lattice axes in degrees (default `20.0`).
    pub max_skew_deg: f64,
    /// Spatial inlier tolerance as a fraction of the smaller lattice pitch (default `0.25`).
    pub inlier_tolerance_fraction: f64,
    /// Number of deterministic RANSAC lattice hypotheses to sample (default `400`).
    pub ransac_iterations: usize,
    /// Deterministic `ChaCha8Rng` seed for RANSAC sampling (default `20260401`).
    pub seed: u64,
    /// Maximum foreground fill fraction inside expected core disk to classify as `Missing` (default `0.15`).
    pub missing_max_fill_fraction: f64,
    /// Area ratio (`core_area / median_core_area`) below which a non-missing, non-folded core is `Partial` (default `0.65`).
    pub partial_max_area_fraction: f64,
    /// Solidity below which a detected core is flagged as `Folded` (default `0.78`).
    pub folded_max_solidity: f64,
    /// Circularity below which a detected core is flagged as `Folded` (default `0.55`).
    pub folded_max_circularity: f64,
    /// Major/minor axis ratio above which a detected core is flagged as `Folded` (default `1.80`).
    pub folded_min_aspect_ratio: f64,
    /// Multiplier on core radius for generating bounded crop ROIs (default `1.25`).
    pub crop_margin_scale: f64,
    /// Recommended halo tile padding in micrometers for downstream `HaloTiledExecutor` (default `64.0`).
    pub halo_padding_um: f64,
}

impl Default for TmaDearrayParams {
    fn default() -> Self {
        Self {
            polarity: TmaForegroundPolarity::Auto,
            adaptive_illumination_flatten: true,
            min_core_diameter_um: 200.0,
            max_core_diameter_um: 3000.0,
            min_circularity: 0.45,
            expected_rows: None,
            expected_cols: None,
            max_skew_deg: 20.0,
            inlier_tolerance_fraction: 0.25,
            ransac_iterations: 400,
            seed: 20260401,
            missing_max_fill_fraction: 0.15,
            partial_max_area_fraction: 0.65,
            folded_max_solidity: 0.78,
            folded_max_circularity: 0.55,
            folded_min_aspect_ratio: 1.80,
            crop_margin_scale: 1.25,
            halo_padding_um: 64.0,
        }
    }
}

/// Fitted 2D rotated/skewed regular lattice parameterization:
/// `P(row, col) = origin + col * u_vec + row * v_vec`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaLatticeModel {
    /// Grid origin `(x_px, y_px)` corresponding to canonical core `A1` (`row = 0, col = 0`).
    pub origin_px: (f64, f64),
    /// Column step vector `(ux_px, uy_px)` pointing along increasing column number (`A1 -> A2`).
    pub u_vec_px: (f64, f64),
    /// Row step vector `(vx_px, vy_px)` pointing along increasing row letter (`A1 -> B1`).
    pub v_vec_px: (f64, f64),
    pub origin_um: (f64, f64),
    pub u_vec_um: (f64, f64),
    pub v_vec_um: (f64, f64),
    pub col_pitch_um: f64,
    pub row_pitch_um: f64,
    /// Rotation angle of the column axis `u_vec` in degrees (`atan2(uy, ux)`).
    pub rotation_deg: f64,
    /// Deviation from 90 degrees between `u_vec` and `v_vec` in degrees (`0.0` = orthogonal).
    pub skew_deg: f64,
    pub n_rows: usize,
    pub n_cols: usize,
    pub ransac_inlier_count: usize,
    pub rms_fit_error_px: f64,
    pub rms_fit_error_um: f64,
}

/// Bounded rectangular crop ROI (both thumbnail pixels and physical micrometers)
/// ready for `HaloTiledExecutor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaCropRoi {
    pub x_px: usize,
    pub y_px: usize,
    pub width_px: usize,
    pub height_px: usize,
    pub x_um: f64,
    pub y_um: f64,
    pub width_um: f64,
    pub height_um: f64,
    pub center_x_px: f64,
    pub center_y_px: f64,
    pub center_x_um: f64,
    pub center_y_um: f64,
    pub radius_px: f64,
    pub radius_um: f64,
    /// Recommended halo tile padding in micrometers for `HaloTiledExecutor`.
    pub halo_padding_um: f64,
}

/// Detected & labeled TMA core record at lattice position `(row_index, col_index)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaCoreDetection {
    /// Canonical alphanumeric core ID (`"A1"` .. `"P24"`, etc.).
    pub core_id: String,
    pub row_index: usize,
    pub col_index: usize,
    pub row_letter: String,
    pub col_number: usize,
    pub status: TmaCoreStatus,
    pub expected_center_px: (f64, f64),
    pub detected_center_px: Option<(f64, f64)>,
    pub center_offset_px: f64,
    pub area_px: usize,
    pub area_um2: f64,
    pub circularity: f64,
    pub solidity: f64,
    pub aspect_ratio: f64,
    pub fill_fraction: f64,
    pub crop_roi: TmaCropRoi,
}

/// Complete output of `dearray_tma_slide`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaDearrayResult {
    pub image_width: usize,
    pub image_height: usize,
    pub um_per_px: f64,
    pub resolved_polarity: TmaForegroundPolarity,
    pub foreground_threshold: f64,
    pub median_core_diameter_um: f64,
    pub lattice: TmaLatticeModel,
    pub cores: Vec<TmaCoreDetection>,
    pub present_count: usize,
    pub missing_count: usize,
    pub folded_count: usize,
    pub partial_count: usize,
}

/// Single row from an uploaded clinical metadata map keyed by TMA `core_id`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TmaClinicalRecord {
    pub core_id: String,
    pub patient_id: String,
    #[serde(default)]
    pub diagnosis: Option<String>,
    #[serde(default)]
    pub cohort: Option<String>,
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub attributes: BTreeMap<String, String>,
}

/// TMA core joined with its clinical metadata record and tiled-execution readiness flag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaJoinedCore {
    pub core_id: String,
    pub row_index: usize,
    pub col_index: usize,
    pub row_letter: String,
    pub col_number: usize,
    pub status: TmaCoreStatus,
    pub crop_roi: TmaCropRoi,
    pub clinical: Option<TmaClinicalRecord>,
    /// `true` when the core contains analyzable tissue (`status != Missing`) and a valid crop ROI.
    pub ready_for_tiled_execution: bool,
}

/// Bounded core crop ROI packaged with clinical provenance for `HaloTiledExecutor`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaExecutableCoreRoi {
    pub core_id: String,
    pub patient_id: Option<String>,
    pub cohort: Option<String>,
    pub status: TmaCoreStatus,
    pub crop_roi: TmaCropRoi,
}

/// Output of `join_tma_clinical_map`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TmaClinicalJoinResult {
    pub joined_cores: Vec<TmaJoinedCore>,
    pub executable_rois: Vec<TmaExecutableCoreRoi>,
    pub matched_count: usize,
    pub unmatched_core_ids: Vec<String>,
    pub unmatched_clinical_ids: Vec<String>,
}

// ===========================================================================
// Canonical Row Lettering & Core ID Normalization
// ===========================================================================

/// Convert a 0-based row index to Excel/TMA canonical letters (`0 -> "A"`, `15 -> "P"`, `26 -> "AA"`).
pub fn row_index_to_letter(mut row_idx: usize) -> String {
    let mut chars = Vec::new();
    loop {
        let rem = row_idx % 26;
        chars.push((b'A' + rem as u8) as char);
        if row_idx < 26 {
            break;
        }
        row_idx = (row_idx / 26) - 1;
    }
    chars.reverse();
    chars.into_iter().collect()
}

/// Normalize a user-supplied core ID (e.g. `" a01 "` -> `"A1"`, `"p024"` -> `"P24"`).
pub fn normalize_core_id(raw: &str) -> String {
    let trimmed = raw.trim();
    let mut letters = String::new();
    let mut digits = String::new();
    let mut in_digits = false;
    for ch in trimmed.chars() {
        if !in_digits && ch.is_ascii_alphabetic() {
            letters.push(ch.to_ascii_uppercase());
        } else if ch.is_ascii_digit() {
            in_digits = true;
            digits.push(ch);
        }
    }
    if !letters.is_empty() && !digits.is_empty() {
        if let Ok(col_num) = digits.parse::<usize>() {
            return format!("{letters}{col_num}");
        }
    }
    trimmed.to_ascii_uppercase()
}

// ===========================================================================
// Internal Image Processing & Morphology Helpers
// ===========================================================================

#[derive(Debug, Clone)]
#[allow(dead_code)]
struct BlobComponent {
    pixels: Vec<(usize, usize)>,
    area_px: usize,
    centroid_x: f64,
    centroid_y: f64,
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
    touches_border: bool,
    perimeter_px: f64,
    circularity: f64,
    solidity: f64,
    aspect_ratio: f64,
}

/// Subtract coarse 8x8 tile 15th-percentile background surface (bilinearly interpolated)
/// so uneven illumination gradients are flattened without hollowing solid TMA cores.
fn flatten_coarse_background(fg: &[f64], width: usize, height: usize) -> Vec<f64> {
    let gx = 8usize.min(width.max(1));
    let gy = 8usize.min(height.max(1));
    let mut tile_bg = vec![0.0_f64; gx * gy];

    for ty in 0..gy {
        let y0 = ty * height / gy;
        let y1 = ((ty + 1) * height / gy).max(y0 + 1).min(height);
        for tx in 0..gx {
            let x0 = tx * width / gx;
            let x1 = ((tx + 1) * width / gx).max(x0 + 1).min(width);
            let mut vals = Vec::with_capacity((x1 - x0) * (y1 - y0));
            for y in y0..y1 {
                let row = y * width;
                for x in x0..x1 {
                    vals.push(fg[row + x]);
                }
            }
            tile_bg[ty * gx + tx] = percentile_f64(&vals, 15.0).unwrap_or(0.0);
        }
    }

    let mut out = vec![0.0_f64; width * height];
    let tile_w = (width as f64) / (gx as f64);
    let tile_h = (height as f64) / (gy as f64);

    for y in 0..height {
        let fy = ((y as f64) + 0.5) / tile_h - 0.5;
        let iy0 = det_floor(fy).clamp(0.0, (gy - 1) as f64) as usize;
        let iy1 = (iy0 + 1).min(gy - 1);
        let wy = (fy - (iy0 as f64)).clamp(0.0, 1.0);
        let row = y * width;

        for x in 0..width {
            let fx = ((x as f64) + 0.5) / tile_w - 0.5;
            let ix0 = det_floor(fx).clamp(0.0, (gx - 1) as f64) as usize;
            let ix1 = (ix0 + 1).min(gx - 1);
            let wx = (fx - (ix0 as f64)).clamp(0.0, 1.0);

            let v00 = tile_bg[iy0 * gx + ix0];
            let v10 = tile_bg[iy0 * gx + ix1];
            let v01 = tile_bg[iy1 * gx + ix0];
            let v11 = tile_bg[iy1 * gx + ix1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            let bg_est = top * (1.0 - wy) + bot * wy;
            out[row + x] = (fg[row + x] - bg_est).max(0.0);
        }
    }
    out
}

/// Exact marching-squares contour perimeter length at level 0.5 on a component's padded bounding box.
fn marching_squares_perimeter(
    pixels: &[(usize, usize)],
    min_x: usize,
    min_y: usize,
    max_x: usize,
    max_y: usize,
) -> f64 {
    let bw = max_x - min_x + 3; // 1-pixel zero pad on every side
    let bh = max_y - min_y + 3;
    let mut grid = vec![0u8; bw * bh];
    for &(x, y) in pixels {
        let lx = x - min_x + 1;
        let ly = y - min_y + 1;
        grid[ly * bw + lx] = 1;
    }

    let diag = 0.5 * SQRT_2;
    let mut perim = NeumaierSum::new();
    for y in 0..(bh - 1) {
        let r0 = y * bw;
        let r1 = (y + 1) * bw;
        for x in 0..(bw - 1) {
            let mask = (grid[r0 + x])
                | (grid[r0 + x + 1] << 1)
                | (grid[r1 + x + 1] << 2)
                | (grid[r1 + x] << 3);
            let seg = match mask {
                0 | 15 => 0.0,
                1 | 2 | 4 | 8 | 7 | 11 | 13 | 14 => diag,
                3 | 6 | 9 | 12 => 1.0,
                5 | 10 => SQRT_2,
                _ => 0.0,
            };
            if seg > 0.0 {
                perim.add(seg);
            }
        }
    }
    perim.total()
}

/// Extract 4-connected foreground components and compute exact morphological descriptors.
fn extract_connected_components(
    mask: &[bool],
    width: usize,
    height: usize,
    min_area_px: usize,
    max_area_px: usize,
) -> Vec<BlobComponent> {
    let npix = width * height;
    let mut visited = vec![false; npix];
    let mut queue = VecDeque::new();
    let mut components = Vec::new();

    for sy in 0..height {
        for sx in 0..width {
            let start = sy * width + sx;
            if !mask[start] || visited[start] {
                continue;
            }
            visited[start] = true;
            queue.clear();
            queue.push_back((sx, sy));
            let mut pixels = Vec::new();

            let mut min_x = sx;
            let mut max_x = sx;
            let mut min_y = sy;
            let mut max_y = sy;
            let mut sum_x = 0u64;
            let mut sum_y = 0u64;

            while let Some((x, y)) = queue.pop_front() {
                pixels.push((x, y));
                sum_x += x as u64;
                sum_y += y as u64;
                if x < min_x {
                    min_x = x;
                }
                if x > max_x {
                    max_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if y > max_y {
                    max_y = y;
                }

                // 4-connected neighbors
                if x > 0 {
                    let ni = y * width + (x - 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((x - 1, y));
                    }
                }
                if x + 1 < width {
                    let ni = y * width + (x + 1);
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((x + 1, y));
                    }
                }
                if y > 0 {
                    let ni = (y - 1) * width + x;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((x, y - 1));
                    }
                }
                if y + 1 < height {
                    let ni = (y + 1) * width + x;
                    if mask[ni] && !visited[ni] {
                        visited[ni] = true;
                        queue.push_back((x, y + 1));
                    }
                }
            }

            let area_px = pixels.len();
            if area_px < min_area_px || area_px > max_area_px {
                continue;
            }

            let af = area_px as f64;
            let cx = (sum_x as f64) / af;
            let cy = (sum_y as f64) / af;

            // 2nd central moments for major/minor axes & aspect ratio
            let mut mxx = NeumaierSum::new();
            let mut myy = NeumaierSum::new();
            let mut mxy = NeumaierSum::new();
            for &(x, y) in &pixels {
                let dx = (x as f64) - cx;
                let dy = (y as f64) - cy;
                mxx.add(dx * dx);
                myy.add(dy * dy);
                mxy.add(dx * dy);
            }
            // Add 1/12 pixel-variance correction so thin/small regions stay well-conditioned
            let uxx = mxx.total() / af + 1.0 / 12.0;
            let uyy = myy.total() / af + 1.0 / 12.0;
            let uxy = mxy.total() / af;
            let trace = uxx + uyy;
            let disc = det_sqrt(((uxx - uyy) * (uxx - uyy) + 4.0 * uxy * uxy).max(0.0));
            let lam_max = 0.5 * (trace + disc);
            let lam_min = (0.5 * (trace - disc)).max(1e-6);
            let aspect_ratio = det_sqrt(lam_max / lam_min);

            let perimeter_px = marching_squares_perimeter(&pixels, min_x, min_y, max_x, max_y);
            let circularity = if perimeter_px > 1e-9 {
                (4.0 * PI * af / (perimeter_px * perimeter_px)).clamp(0.0, 1.0)
            } else {
                0.0
            };

            let convex_area = convex_hull_area_px(&pixels).max(af);
            let solidity = (af / convex_area).clamp(0.0, 1.0);
            let touches_border =
                min_x == 0 || min_y == 0 || max_x + 1 >= width || max_y + 1 >= height;

            components.push(BlobComponent {
                pixels,
                area_px,
                centroid_x: cx,
                centroid_y: cy,
                min_x,
                min_y,
                max_x,
                max_y,
                touches_border,
                perimeter_px,
                circularity,
                solidity,
                aspect_ratio,
            });
        }
    }

    components
}

// ===========================================================================
// Deterministic RANSAC 2D Regular Lattice Solver + OLS Refinement
// ===========================================================================

/// Canonicalize two basis vectors `(a, b)` into `(u, v)` such that:
/// - `u` is the vector among `{a, -a, b, -b}` whose direction is closest to `+x` (`|atan2(y, x)|` minimal)
/// - `v` is positively oriented relative to `u` in image coords (`u_x * v_y - u_y * v_x > 0`, i.e., pointing downward)
fn canonicalize_lattice_basis(a: (f64, f64), b: (f64, f64)) -> ((f64, f64), (f64, f64)) {
    let candidates = [(a, b), ((-a.0, -a.1), b), (b, a), ((-b.0, -b.1), a)];
    let mut best_u = a;
    let mut best_other = b;
    let mut best_abs_ang = f64::INFINITY;
    for &(u_cand, other) in &candidates {
        let ang = det_fabs(det_atan2(u_cand.1, u_cand.0));
        if ang < best_abs_ang {
            best_abs_ang = ang;
            best_u = u_cand;
            best_other = other;
        }
    }
    let det = best_u.0 * best_other.1 - best_u.1 * best_other.0;
    let best_v = if det < 0.0 {
        (-best_other.0, -best_other.1)
    } else {
        best_other
    };
    (best_u, best_v)
}

#[derive(Debug, Clone)]
struct LatticeFitCandidate {
    origin: (f64, f64),
    u_vec: (f64, f64),
    v_vec: (f64, f64),
    inliers: Vec<(usize, i64, i64, f64)>, // (point_idx, col, row, err_px)
    mean_err: f64,
    obs_rows: usize,
    obs_cols: usize,
    min_r: i64,
    min_c: i64,
}

fn evaluate_lattice_hypothesis(
    points: &[(f64, f64)],
    origin: (f64, f64),
    u_vec: (f64, f64),
    v_vec: (f64, f64),
    inlier_tol_fraction: f64,
) -> Option<LatticeFitCandidate> {
    let det = u_vec.0 * v_vec.1 - u_vec.1 * v_vec.0;
    if det_fabs(det) < 1e-6 || !det.is_finite() {
        return None;
    }
    let u_len = det_hypot(u_vec.0, u_vec.1);
    let v_len = det_hypot(v_vec.0, v_vec.1);
    let tol_px = (u_len.min(v_len) * inlier_tol_fraction).max(1.5);
    let inv_det = 1.0 / det;

    // 1-to-1 best match per integer lattice site (row, col)
    let mut cell_best: BTreeMap<(i64, i64), (usize, f64)> = BTreeMap::new();
    for (idx, &(px, py)) in points.iter().enumerate() {
        let dx = px - origin.0;
        let dy = py - origin.1;
        let cf = (v_vec.1 * dx - v_vec.0 * dy) * inv_det;
        let rf = (-u_vec.1 * dx + u_vec.0 * dy) * inv_det;
        let ci = det_round(cf) as i64;
        let ri = det_round(rf) as i64;
        let pred_x = origin.0 + (ci as f64) * u_vec.0 + (ri as f64) * v_vec.0;
        let pred_y = origin.1 + (ci as f64) * u_vec.1 + (ri as f64) * v_vec.1;
        let err = det_hypot(px - pred_x, py - pred_y);
        if err <= tol_px {
            match cell_best.get(&(ri, ci)) {
                Some(&(_, prev_err)) if prev_err <= err => {}
                _ => {
                    cell_best.insert((ri, ci), (idx, err));
                }
            }
        }
    }

    if cell_best.len() < 3 {
        return None;
    }

    let mut min_r = i64::MAX;
    let mut max_r = i64::MIN;
    let mut min_c = i64::MAX;
    let mut max_c = i64::MIN;
    let mut err_sum = NeumaierSum::new();
    let mut inliers = Vec::with_capacity(cell_best.len());

    for (&(ri, ci), &(idx, err)) in &cell_best {
        if ri < min_r {
            min_r = ri;
        }
        if ri > max_r {
            max_r = ri;
        }
        if ci < min_c {
            min_c = ci;
        }
        if ci > max_c {
            max_c = ci;
        }
        err_sum.add(err);
        inliers.push((idx, ci, ri, err));
    }

    let obs_rows = (max_r - min_r + 1) as usize;
    let obs_cols = (max_c - min_c + 1) as usize;
    let mean_err = err_sum.total() / (inliers.len() as f64);

    Some(LatticeFitCandidate {
        origin,
        u_vec,
        v_vec,
        inliers,
        mean_err,
        obs_rows,
        obs_cols,
        min_r,
        min_c,
    })
}

type LatticeVectors = ((f64, f64), (f64, f64), (f64, f64));

/// Exact global OLS affine refinement of `(origin, u_vec, v_vec)` over matched inliers.
fn refine_lattice_ols(
    points: &[(f64, f64)],
    inliers: &[(usize, i64, i64, f64)],
) -> Option<LatticeVectors> {
    if inliers.len() < 3 {
        return None;
    }
    let n = inliers.len() as f64;
    let mut sc = NeumaierSum::new();
    let mut sr = NeumaierSum::new();
    let mut scc = NeumaierSum::new();
    let mut srr = NeumaierSum::new();
    let mut scr = NeumaierSum::new();
    let mut sx = NeumaierSum::new();
    let mut scx = NeumaierSum::new();
    let mut srx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    let mut scy = NeumaierSum::new();
    let mut sry = NeumaierSum::new();

    for &(idx, ci, ri, _) in inliers {
        let c = ci as f64;
        let r = ri as f64;
        let (x, y) = points[idx];
        sc.add(c);
        sr.add(r);
        scc.add(c * c);
        srr.add(r * r);
        scr.add(c * r);
        sx.add(x);
        scx.add(c * x);
        srx.add(r * x);
        sy.add(y);
        scy.add(c * y);
        sry.add(r * y);
    }

    let a = [
        n,
        sc.total(),
        sr.total(),
        sc.total(),
        scc.total(),
        scr.total(),
        sr.total(),
        scr.total(),
        srr.total(),
    ];
    let bx = [sx.total(), scx.total(), srx.total()];
    let by = [sy.total(), scy.total(), sry.total()];

    let sol_x = solve_linear_system(&a, &bx, 3)?;
    let sol_y = solve_linear_system(&a, &by, 3)?;

    Some((
        (sol_x[0], sol_y[0]),
        (sol_x[1], sol_y[1]),
        (sol_x[2], sol_y[2]),
    ))
}

/// Fit rotated/skewed 2D regular lattice via deterministic `ChaCha8Rng` RANSAC + 2-pass OLS refinement.
fn fit_tma_lattice_ransac(
    points: &[(f64, f64)],
    params: &TmaDearrayParams,
) -> EngineResult<LatticeFitCandidate> {
    let m = points.len();
    if m < 4 {
        return Err(EngineError::InvalidInput(format!(
            "TMA lattice fitting requires at least 4 detected tissue cores, found {m}"
        )));
    }

    // Estimate median nearest-neighbor pitch scale
    let mut nn_dists = Vec::with_capacity(m);
    for i in 0..m {
        let mut best_d = f64::INFINITY;
        for j in 0..m {
            if i == j {
                continue;
            }
            let d = det_hypot(points[j].0 - points[i].0, points[j].1 - points[i].1);
            if d < best_d {
                best_d = d;
            }
        }
        if best_d.is_finite() && best_d > 0.0 {
            nn_dists.push(best_d);
        }
    }
    let d_med = median_f64(&nn_dists).ok_or_else(|| {
        EngineError::NumericalError("failed to estimate median nearest-neighbor core pitch".into())
    })?;
    if d_med <= 1.0 {
        return Err(EngineError::NumericalError(
            "estimated core pitch is degenerate (<= 1 px)".into(),
        ));
    }

    let min_step = 0.65 * d_med;
    let max_step = 1.65 * d_med;
    let max_abs_cos = det_sin((params.max_skew_deg.clamp(1.0, 44.0)) * PI / 180.0);

    // Precompute nearby candidate neighbors per point sorted by distance
    let mut local_nbrs: Vec<Vec<(usize, f64)>> = Vec::with_capacity(m);
    for i in 0..m {
        let mut nbrs = Vec::new();
        for j in 0..m {
            if i == j {
                continue;
            }
            let d = det_hypot(points[j].0 - points[i].0, points[j].1 - points[i].1);
            if d >= min_step && d <= max_step {
                nbrs.push((j, d));
            }
        }
        nbrs.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        nbrs.truncate(10);
        local_nbrs.push(nbrs);
    }

    let is_better = |cand: &LatticeFitCandidate, best: &Option<LatticeFitCandidate>| -> bool {
        let Some(ref b) = best else {
            return true;
        };
        if cand.inliers.len() != b.inliers.len() {
            return cand.inliers.len() > b.inliers.len();
        }
        // Prefer matching expected grid dimensions if specified
        let cand_dim_match = match (params.expected_rows, params.expected_cols) {
            (Some(er), Some(ec)) => {
                (cand.obs_rows == er && cand.obs_cols == ec)
                    || (cand.obs_rows <= er && cand.obs_cols <= ec)
            }
            _ => false,
        };
        let best_dim_match = match (params.expected_rows, params.expected_cols) {
            (Some(er), Some(ec)) => {
                (b.obs_rows == er && b.obs_cols == ec) || (b.obs_rows <= er && b.obs_cols <= ec)
            }
            _ => false,
        };
        if cand_dim_match != best_dim_match {
            return cand_dim_match;
        }
        // Prefer more compact grid bounding box (guards against sparse sub-harmonic lattices)
        let cand_area = cand.obs_rows * cand.obs_cols;
        let best_area = b.obs_rows * b.obs_cols;
        if cand_area != best_area {
            return cand_area < best_area;
        }
        // Finally prefer lower mean residual error
        cand.mean_err < b.mean_err
    };

    let mut best_fit: Option<LatticeFitCandidate> = None;
    let mut rng = deterministic_rng(params.seed);

    let mut test_anchor_pair = |anchor_idx: usize, b_idx: usize, c_idx: usize| {
        let pa = points[anchor_idx];
        let pb = points[b_idx];
        let pc = points[c_idx];
        let v1 = (pb.0 - pa.0, pb.1 - pa.1);
        let v2 = (pc.0 - pa.0, pc.1 - pa.1);
        let l1 = det_hypot(v1.0, v1.1);
        let l2 = det_hypot(v2.0, v2.1);
        if l1 < min_step || l2 < min_step || l1 > max_step || l2 > max_step {
            return;
        }
        let cos_ang = det_fabs((v1.0 * v2.0 + v1.1 * v2.1) / (l1 * l2));
        if cos_ang > max_abs_cos {
            return;
        }
        let (u_vec, v_vec) = canonicalize_lattice_basis(v1, v2);
        if let Some(cand) =
            evaluate_lattice_hypothesis(points, pa, u_vec, v_vec, params.inlier_tolerance_fraction)
        {
            if is_better(&cand, &best_fit) {
                best_fit = Some(cand);
            }
        }
    };

    // Deterministic RANSAC sampling over anchors & their local neighbor pairs
    let n_iters = params.ransac_iterations.max(32);
    for _ in 0..n_iters {
        let a_idx = next_u64_below(&mut rng, m as u64) as usize;
        let nbrs = &local_nbrs[a_idx];
        if nbrs.len() < 2 {
            continue;
        }
        let k1 = next_u64_below(&mut rng, nbrs.len() as u64) as usize;
        let mut k2 = next_u64_below(&mut rng, (nbrs.len() - 1) as u64) as usize;
        if k2 >= k1 {
            k2 += 1;
        }
        test_anchor_pair(a_idx, nbrs[k1].0, nbrs[k2].0);
    }

    // Also deterministically test the closest orthogonal neighbor pair for up to 16 well-connected
    // interior points so small/sparse grids always evaluate optimal local basis triples.
    let mut hub_order: Vec<usize> = (0..m).collect();
    hub_order.sort_by(|&a, &b| {
        local_nbrs[b]
            .len()
            .cmp(&local_nbrs[a].len())
            .then_with(|| a.cmp(&b))
    });
    for &a_idx in hub_order.iter().take(16) {
        let nbrs = &local_nbrs[a_idx];
        let cap = nbrs.len().min(6);
        for i in 0..cap {
            for j in (i + 1)..cap {
                test_anchor_pair(a_idx, nbrs[i].0, nbrs[j].0);
            }
        }
    }

    let mut winning = best_fit.ok_or_else(|| {
        EngineError::NumericalError(
            "RANSAC failed to fit a valid 2D regular TMA lattice to detected cores".into(),
        )
    })?;

    // 2-pass global OLS refinement over inliers
    for _ in 0..2 {
        if let Some((ref_o, ref_u, ref_v)) = refine_lattice_ols(points, &winning.inliers) {
            let (canon_u, canon_v) = canonicalize_lattice_basis(ref_u, ref_v);
            if let Some(re_eval) = evaluate_lattice_hypothesis(
                points,
                ref_o,
                canon_u,
                canon_v,
                params.inlier_tolerance_fraction,
            ) {
                if re_eval.inliers.len() >= winning.inliers.len() {
                    winning = re_eval;
                }
            }
        }
    }

    // Shift origin so (min_r, min_c) becomes (0, 0) -> canonical A1
    let shifted_origin = (
        winning.origin.0
            + (winning.min_c as f64) * winning.u_vec.0
            + (winning.min_r as f64) * winning.v_vec.0,
        winning.origin.1
            + (winning.min_c as f64) * winning.u_vec.1
            + (winning.min_r as f64) * winning.v_vec.1,
    );
    let final_eval = evaluate_lattice_hypothesis(
        points,
        shifted_origin,
        winning.u_vec,
        winning.v_vec,
        params.inlier_tolerance_fraction,
    )
    .unwrap_or(winning);

    Ok(final_eval)
}

// ===========================================================================
// 1. Main TMA Automatic De-Arrayer Entry Point
// ===========================================================================

/// Automatically detect TMA tissue cores, fit a rotated/skewed 2D regular lattice via
/// deterministic RANSAC + OLS refinement, assign canonical `(row_letter, col_number)` IDs
/// (`A1..P24`), flag `Missing` / `Folded` / `Partial` cores, and emit bounded crop ROIs.
pub fn dearray_tma_slide(
    thumbnail_gray: &[f64],
    width: usize,
    height: usize,
    um_per_px: f64,
    params: &TmaDearrayParams,
) -> EngineResult<TmaDearrayResult> {
    if width < 8 || height < 8 {
        return Err(EngineError::InvalidInput(
            "TMA thumbnail must be at least 8x8 pixels".into(),
        ));
    }
    let npix = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("thumbnail dimensions overflow usize".into()))?;
    if thumbnail_gray.len() != npix {
        return Err(EngineError::DimensionMismatch {
            expected: npix.to_string(),
            actual: thumbnail_gray.len().to_string(),
        });
    }
    if !um_per_px.is_finite() || um_per_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "um_per_px must be finite and > 0".into(),
        ));
    }
    if !params.min_core_diameter_um.is_finite()
        || !params.max_core_diameter_um.is_finite()
        || params.min_core_diameter_um <= 0.0
        || params.max_core_diameter_um <= params.min_core_diameter_um
    {
        return Err(EngineError::InvalidInput(
            "min_core_diameter_um must be > 0 and < max_core_diameter_um".into(),
        ));
    }

    let mut min_val = f64::INFINITY;
    let mut max_val = f64::NEG_INFINITY;
    for (idx, &v) in thumbnail_gray.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "thumbnail pixel {idx} is non-finite"
            )));
        }
        if v < min_val {
            min_val = v;
        }
        if v > max_val {
            max_val = v;
        }
    }
    if (max_val - min_val) <= 1e-12 {
        return Err(EngineError::EmptyData(
            "thumbnail has zero dynamic range (blank image)".into(),
        ));
    }

    // 1. Resolve brightfield vs fluorescence polarity
    let raw_otsu = threshold_otsu(thumbnail_gray)?;
    let resolved_polarity = match params.polarity {
        TmaForegroundPolarity::Auto => {
            let mut border = Vec::with_capacity(2 * (width + height));
            for x in 0..width {
                border.push(thumbnail_gray[x]);
                border.push(thumbnail_gray[(height - 1) * width + x]);
            }
            for y in 1..(height - 1) {
                border.push(thumbnail_gray[y * width]);
                border.push(thumbnail_gray[y * width + (width - 1)]);
            }
            let border_med = median_f64(&border).unwrap_or(raw_otsu);
            if border_med >= raw_otsu {
                TmaForegroundPolarity::DarkOnLight
            } else {
                TmaForegroundPolarity::LightOnDark
            }
        }
        other => other,
    };

    // Orient signal so tissue foreground is always HIGH and glass background is LOW
    let raw_fg: Vec<f64> = match resolved_polarity {
        TmaForegroundPolarity::DarkOnLight => thumbnail_gray.iter().map(|&v| max_val - v).collect(),
        TmaForegroundPolarity::LightOnDark | TmaForegroundPolarity::Auto => {
            thumbnail_gray.iter().map(|&v| v - min_val).collect()
        }
    };

    let fg_signal = if params.adaptive_illumination_flatten {
        flatten_coarse_background(&raw_fg, width, height)
    } else {
        raw_fg
    };

    let fg_thresh = threshold_otsu(&fg_signal)?;
    let fg_mask: Vec<bool> = fg_signal.iter().map(|&v| v > fg_thresh).collect();

    // 2. Connected components + area/circularity filtering
    let min_r_px = 0.5 * params.min_core_diameter_um / um_per_px;
    let max_r_px = 0.5 * params.max_core_diameter_um / um_per_px;
    let min_intact_area_px = (PI * min_r_px * min_r_px).max(4.0);
    // Keep partial/fragmented blobs down to 20% of minimum core area for status classification
    let min_blob_area_px = det_floor(0.20 * min_intact_area_px).max(4.0) as usize;
    let max_blob_area_px = det_ceil(2.5 * PI * max_r_px * max_r_px).max(16.0) as usize;

    let all_components =
        extract_connected_components(&fg_mask, width, height, min_blob_area_px, max_blob_area_px);
    if all_components.len() < 4 {
        return Err(EngineError::EmptyData(format!(
            "fewer than 4 tissue blobs detected (found {})",
            all_components.len()
        )));
    }

    // Preliminary intact core filter for robust RANSAC lattice fitting
    let intact_floor = det_floor(min_intact_area_px).max(4.0) as usize;
    let mut intact_indices: Vec<usize> = all_components
        .iter()
        .enumerate()
        .filter(|(_, c)| {
            c.area_px >= intact_floor
                && c.circularity >= params.min_circularity
                && c.solidity >= 0.65
        })
        .map(|(idx, _)| idx)
        .collect();
    if intact_indices.len() < 4 {
        // Fallback: relax morphological filter if cores are heavily folded/fragmented
        intact_indices = (0..all_components.len()).collect();
    }

    let prelim_areas: Vec<f64> = intact_indices
        .iter()
        .map(|&i| all_components[i].area_px as f64)
        .collect();
    let prelim_med_area = median_f64(&prelim_areas).unwrap_or(min_intact_area_px);

    let mut lattice_comp_indices: Vec<usize> = intact_indices
        .iter()
        .copied()
        .filter(|&i| {
            let a = all_components[i].area_px as f64;
            a >= 0.35 * prelim_med_area && a <= 2.25 * prelim_med_area
        })
        .collect();
    if lattice_comp_indices.len() < 4 {
        lattice_comp_indices = intact_indices;
    }

    let lattice_points: Vec<(f64, f64)> = lattice_comp_indices
        .iter()
        .map(|&i| (all_components[i].centroid_x, all_components[i].centroid_y))
        .collect();

    // 3. Deterministic RANSAC 2D regular lattice fit + global OLS refinement
    let mut fit = fit_tma_lattice_ransac(&lattice_points, params)?;

    // Determine final grid dimensions (honoring expected_rows/cols if edge rows/cols are missing)
    let mut n_rows = fit.obs_rows;
    let mut n_cols = fit.obs_cols;

    if let (Some(er), Some(ec)) = (params.expected_rows, params.expected_cols) {
        // If slide is rotated ~90 degrees and non-square grid dimensions match swapped axes,
        // rotate the basis by 90 degrees so row/column labels match the clinical layout.
        if er != ec && n_rows == ec && n_cols == er {
            let new_origin = (
                fit.origin.0 + ((n_rows - 1) as f64) * fit.v_vec.0,
                fit.origin.1 + ((n_rows - 1) as f64) * fit.v_vec.1,
            );
            let new_u = (-fit.v_vec.0, -fit.v_vec.1);
            let new_v = fit.u_vec;
            if let Some(rotated) = evaluate_lattice_hypothesis(
                &lattice_points,
                new_origin,
                new_u,
                new_v,
                params.inlier_tolerance_fraction,
            ) {
                fit = rotated;
                n_rows = fit.obs_rows;
                n_cols = fit.obs_cols;
            }
        }
        if n_rows < er {
            n_rows = er;
        }
        if n_cols < ec {
            n_cols = ec;
        }
    } else {
        if let Some(er) = params.expected_rows {
            n_rows = n_rows.max(er);
        }
        if let Some(ec) = params.expected_cols {
            n_cols = n_cols.max(ec);
        }
    }

    // Compute median area/radius strictly from lattice inliers
    let inlier_areas: Vec<f64> = fit
        .inliers
        .iter()
        .map(|&(pt_idx, _, _, _)| all_components[lattice_comp_indices[pt_idx]].area_px as f64)
        .collect();
    let median_area_px = median_f64(&inlier_areas).unwrap_or(prelim_med_area);
    let median_radius_px = det_sqrt(median_area_px / PI).max(1.0);
    let median_core_diameter_um = 2.0 * median_radius_px * um_per_px;

    // Lattice summary diagnostics
    let u_len_px = det_hypot(fit.u_vec.0, fit.u_vec.1);
    let v_len_px = det_hypot(fit.v_vec.0, fit.v_vec.1);
    let rotation_deg = det_atan2(fit.u_vec.1, fit.u_vec.0) * 180.0 / PI;
    let cos_uv = ((fit.u_vec.0 * fit.v_vec.0 + fit.u_vec.1 * fit.v_vec.1) / (u_len_px * v_len_px))
        .clamp(-1.0, 1.0);
    let angle_uv_deg = libm::acos(cos_uv) * 180.0 / PI;
    let skew_deg = angle_uv_deg - 90.0;

    let mut sq_err_sum = NeumaierSum::new();
    for &(_, _, _, err) in &fit.inliers {
        sq_err_sum.add(err * err);
    }
    let rms_err_px = det_sqrt(sq_err_sum.total() / (fit.inliers.len().max(1) as f64));

    let lattice = TmaLatticeModel {
        origin_px: fit.origin,
        u_vec_px: fit.u_vec,
        v_vec_px: fit.v_vec,
        origin_um: (fit.origin.0 * um_per_px, fit.origin.1 * um_per_px),
        u_vec_um: (fit.u_vec.0 * um_per_px, fit.u_vec.1 * um_per_px),
        v_vec_um: (fit.v_vec.0 * um_per_px, fit.v_vec.1 * um_per_px),
        col_pitch_um: u_len_px * um_per_px,
        row_pitch_um: v_len_px * um_per_px,
        rotation_deg,
        skew_deg,
        n_rows,
        n_cols,
        ransac_inlier_count: fit.inliers.len(),
        rms_fit_error_px: rms_err_px,
        rms_fit_error_um: rms_err_px * um_per_px,
    };

    // 4. Match every detected component to its nearest lattice slot (1-to-1 greedy by distance)
    let match_radius_px = 0.45 * u_len_px.min(v_len_px);
    let mut candidate_matches: Vec<(f64, usize, usize, usize)> = Vec::new(); // (dist, row, col, comp_idx)
    for r in 0..n_rows {
        for c in 0..n_cols {
            let px = fit.origin.0 + (c as f64) * fit.u_vec.0 + (r as f64) * fit.v_vec.0;
            let py = fit.origin.1 + (c as f64) * fit.u_vec.1 + (r as f64) * fit.v_vec.1;
            for (comp_idx, comp) in all_components.iter().enumerate() {
                let d = det_hypot(comp.centroid_x - px, comp.centroid_y - py);
                if d <= match_radius_px {
                    candidate_matches.push((d, r, c, comp_idx));
                }
            }
        }
    }
    candidate_matches.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.3.cmp(&b.3))
    });

    let mut slot_comp: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut comp_used = vec![false; all_components.len()];
    for &(_, r, c, comp_idx) in &candidate_matches {
        if !comp_used[comp_idx] && !slot_comp.contains_key(&(r, c)) {
            comp_used[comp_idx] = true;
            slot_comp.insert((r, c), comp_idx);
        }
    }

    // 5. Inspect every lattice site, classify Present/Missing/Folded/Partial, and emit crop ROIs
    let mut cores = Vec::with_capacity(n_rows * n_cols);
    let mut present_count = 0usize;
    let mut missing_count = 0usize;
    let mut folded_count = 0usize;
    let mut partial_count = 0usize;

    let disk_r2 = median_radius_px * median_radius_px;
    let disk_r_ceil = det_ceil(median_radius_px) as isize;
    let expected_disk_area = (PI * disk_r2).max(1.0);
    let margin_scale = params.crop_margin_scale.max(1.0);

    for r in 0..n_rows {
        let row_letter = row_index_to_letter(r);
        for c in 0..n_cols {
            let col_number = c + 1;
            let core_id = format!("{row_letter}{col_number}");
            let exp_x = fit.origin.0 + (c as f64) * fit.u_vec.0 + (r as f64) * fit.v_vec.0;
            let exp_y = fit.origin.1 + (c as f64) * fit.u_vec.1 + (r as f64) * fit.v_vec.1;

            // Measure foreground fill fraction inside expected core disk
            let clipped_by_border = exp_x - median_radius_px < 0.0
                || exp_y - median_radius_px < 0.0
                || exp_x + median_radius_px >= (width as f64)
                || exp_y + median_radius_px >= (height as f64);

            let cx_i = det_round(exp_x) as isize;
            let cy_i = det_round(exp_y) as isize;
            let mut fg_in_disk = 0usize;
            let mut total_in_disk = 0usize;
            for dy in -disk_r_ceil..=disk_r_ceil {
                let yy = cy_i + dy;
                if yy < 0 || yy >= (height as isize) {
                    continue;
                }
                for dx in -disk_r_ceil..=disk_r_ceil {
                    let xx = cx_i + dx;
                    if xx < 0 || xx >= (width as isize) {
                        continue;
                    }
                    let ddx = (xx as f64) - exp_x;
                    let ddy = (yy as f64) - exp_y;
                    if ddx * ddx + ddy * ddy <= disk_r2 {
                        total_in_disk += 1;
                        if fg_mask[(yy as usize) * width + (xx as usize)] {
                            fg_in_disk += 1;
                        }
                    }
                }
            }
            let disk_fill_fraction = (fg_in_disk as f64) / expected_disk_area;

            let (
                status,
                det_center,
                offset_px,
                area_px,
                circularity,
                solidity,
                aspect_ratio,
                roi_cx,
                roi_cy,
                roi_r,
            ) = if let Some(&comp_idx) = slot_comp.get(&(r, c)) {
                let comp = &all_components[comp_idx];
                let area_ratio = (comp.area_px as f64) / median_area_px.max(1.0);
                let comp_r = det_sqrt((comp.area_px as f64) / PI).max(median_radius_px * 0.5);
                let offset = det_hypot(comp.centroid_x - exp_x, comp.centroid_y - exp_y);

                let status = if comp.solidity < params.folded_max_solidity
                    || comp.circularity < params.folded_max_circularity
                    || comp.aspect_ratio > params.folded_min_aspect_ratio
                {
                    TmaCoreStatus::Folded
                } else if comp.touches_border
                    || clipped_by_border
                    || area_ratio < params.partial_max_area_fraction
                {
                    TmaCoreStatus::Partial
                } else {
                    TmaCoreStatus::Present
                };

                (
                    status,
                    Some((comp.centroid_x, comp.centroid_y)),
                    offset,
                    comp.area_px,
                    comp.circularity,
                    comp.solidity,
                    comp.aspect_ratio,
                    comp.centroid_x,
                    comp.centroid_y,
                    comp_r.max(median_radius_px),
                )
            } else if disk_fill_fraction < params.missing_max_fill_fraction || total_in_disk == 0 {
                (
                    TmaCoreStatus::Missing,
                    None,
                    0.0,
                    fg_in_disk,
                    0.0,
                    0.0,
                    0.0,
                    exp_x,
                    exp_y,
                    median_radius_px,
                )
            } else {
                let status =
                    if clipped_by_border || disk_fill_fraction < params.partial_max_area_fraction {
                        TmaCoreStatus::Partial
                    } else {
                        TmaCoreStatus::Folded
                    };
                (
                    status,
                    Some((exp_x, exp_y)),
                    0.0,
                    fg_in_disk,
                    0.0,
                    0.0,
                    1.0,
                    exp_x,
                    exp_y,
                    median_radius_px,
                )
            };

            match status {
                TmaCoreStatus::Present => present_count += 1,
                TmaCoreStatus::Missing => missing_count += 1,
                TmaCoreStatus::Folded => folded_count += 1,
                TmaCoreStatus::Partial => partial_count += 1,
            }

            // Strictly bounded crop ROI clamped to [0, width) x [0, height)
            let half_crop = roi_r * margin_scale;
            let x0 = det_floor(roi_cx - half_crop).clamp(0.0, width as f64) as usize;
            let y0 = det_floor(roi_cy - half_crop).clamp(0.0, height as f64) as usize;
            let x1 = det_ceil(roi_cx + half_crop).clamp(0.0, width as f64) as usize;
            let y1 = det_ceil(roi_cy + half_crop).clamp(0.0, height as f64) as usize;
            let w_px = x1.saturating_sub(x0);
            let h_px = y1.saturating_sub(y0);

            let crop_roi = TmaCropRoi {
                x_px: x0,
                y_px: y0,
                width_px: w_px,
                height_px: h_px,
                x_um: (x0 as f64) * um_per_px,
                y_um: (y0 as f64) * um_per_px,
                width_um: (w_px as f64) * um_per_px,
                height_um: (h_px as f64) * um_per_px,
                center_x_px: roi_cx,
                center_y_px: roi_cy,
                center_x_um: roi_cx * um_per_px,
                center_y_um: roi_cy * um_per_px,
                radius_px: roi_r,
                radius_um: roi_r * um_per_px,
                halo_padding_um: params.halo_padding_um,
            };

            cores.push(TmaCoreDetection {
                core_id,
                row_index: r,
                col_index: c,
                row_letter: row_letter.clone(),
                col_number,
                status,
                expected_center_px: (exp_x, exp_y),
                detected_center_px: det_center,
                center_offset_px: offset_px,
                area_px,
                area_um2: (area_px as f64) * um_per_px * um_per_px,
                circularity,
                solidity,
                aspect_ratio,
                fill_fraction: disk_fill_fraction.clamp(0.0, 1.0),
                crop_roi,
            });
        }
    }

    Ok(TmaDearrayResult {
        image_width: width,
        image_height: height,
        um_per_px,
        resolved_polarity,
        foreground_threshold: fg_thresh,
        median_core_diameter_um,
        lattice,
        cores,
        present_count,
        missing_count,
        folded_count,
        partial_count,
    })
}

// ===========================================================================
// 2. Clinical Metadata Map Join -> Bounded ROIs for HaloTiledExecutor
// ===========================================================================

/// Join de-arrayed TMA cores against an uploaded clinical metadata map (normalizing IDs like
/// `"a01"` -> `"A1"`), reporting unmatched entries and emitting bounded core crop ROIs ready
/// for downstream `HaloTiledExecutor` streaming.
pub fn join_tma_clinical_map(
    dearray: &TmaDearrayResult,
    clinical_records: &[TmaClinicalRecord],
) -> EngineResult<TmaClinicalJoinResult> {
    let mut clinical_by_id: BTreeMap<String, TmaClinicalRecord> = BTreeMap::new();
    for rec in clinical_records {
        let norm_id = normalize_core_id(&rec.core_id);
        if norm_id.is_empty() {
            return Err(EngineError::InvalidInput(
                "clinical record contains empty core_id".into(),
            ));
        }
        if clinical_by_id
            .insert(norm_id.clone(), rec.clone())
            .is_some()
        {
            return Err(EngineError::InvalidInput(format!(
                "duplicate clinical metadata record for core_id '{norm_id}'"
            )));
        }
    }

    let mut matched_clinical_keys: BTreeMap<String, bool> = BTreeMap::new();
    let mut joined_cores = Vec::with_capacity(dearray.cores.len());
    let mut executable_rois = Vec::new();
    let mut unmatched_core_ids = Vec::new();
    let mut matched_count = 0usize;

    for core in &dearray.cores {
        let norm_id = normalize_core_id(&core.core_id);
        let clinical = clinical_by_id.get(&norm_id).cloned();
        if clinical.is_some() {
            matched_count += 1;
            matched_clinical_keys.insert(norm_id, true);
        } else {
            unmatched_core_ids.push(core.core_id.clone());
        }

        let ready = core.status != TmaCoreStatus::Missing
            && core.crop_roi.width_px > 0
            && core.crop_roi.height_px > 0;

        if ready {
            executable_rois.push(TmaExecutableCoreRoi {
                core_id: core.core_id.clone(),
                patient_id: clinical.as_ref().map(|c| c.patient_id.clone()),
                cohort: clinical.as_ref().and_then(|c| c.cohort.clone()),
                status: core.status,
                crop_roi: core.crop_roi.clone(),
            });
        }

        joined_cores.push(TmaJoinedCore {
            core_id: core.core_id.clone(),
            row_index: core.row_index,
            col_index: core.col_index,
            row_letter: core.row_letter.clone(),
            col_number: core.col_number,
            status: core.status,
            crop_roi: core.crop_roi.clone(),
            clinical,
            ready_for_tiled_execution: ready,
        });
    }

    let mut unmatched_clinical_ids = Vec::new();
    for norm_id in clinical_by_id.keys() {
        if !matched_clinical_keys.contains_key(norm_id) {
            unmatched_clinical_ids.push(norm_id.clone());
        }
    }

    Ok(TmaClinicalJoinResult {
        joined_cores,
        executable_rois,
        matched_count,
        unmatched_core_ids,
        unmatched_clinical_ids,
    })
}

// ===========================================================================
// Comprehensive Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::det_cos;
    use std::collections::BTreeSet;

    #[allow(clippy::too_many_arguments)]
    fn render_synthetic_tma(
        width: usize,
        height: usize,
        origin: (f64, f64),
        u_vec: (f64, f64),
        v_vec: (f64, f64),
        n_rows: usize,
        n_cols: usize,
        core_radius_px: f64,
        missing: &BTreeSet<(usize, usize)>,
        folded: &BTreeSet<(usize, usize)>,
        partial: &BTreeSet<(usize, usize)>,
        dark_on_light: bool,
    ) -> Vec<f64> {
        let mut img = vec![if dark_on_light { 240.0 } else { 10.0 }; width * height];
        // Add subtle smooth illumination gradient across the slide to test adaptive flattening
        for y in 0..height {
            for x in 0..width {
                let grad = 8.0 * ((x as f64) / (width as f64) - 0.5)
                    + 6.0 * ((y as f64) / (height as f64) - 0.5);
                img[y * width + x] += grad;
            }
        }

        for r in 0..n_rows {
            for c in 0..n_cols {
                if missing.contains(&(r, c)) {
                    continue;
                }
                let cx = origin.0 + (c as f64) * u_vec.0 + (r as f64) * v_vec.0;
                let cy = origin.1 + (c as f64) * u_vec.1 + (r as f64) * v_vec.1;
                let is_folded = folded.contains(&(r, c));
                let is_partial = partial.contains(&(r, c));

                let rad = if is_partial {
                    core_radius_px * 0.62 // ~38% area -> partial core
                } else {
                    core_radius_px
                };
                let r_ceil = det_ceil(core_radius_px * 1.4) as isize;
                let cxi = det_round(cx) as isize;
                let cyi = det_round(cy) as isize;

                for dy in -r_ceil..=r_ceil {
                    let yy = cyi + dy;
                    if yy < 0 || yy >= (height as isize) {
                        continue;
                    }
                    for dx in -r_ceil..=r_ceil {
                        let xx = cxi + dx;
                        if xx < 0 || xx >= (width as isize) {
                            continue;
                        }
                        let fx = (xx as f64) - cx;
                        let fy = (yy as f64) - cy;
                        let inside = if is_folded {
                            // Crescent / folded ribbon: outer disk minus shifted cutout -> low solidity & circularity
                            let in_outer = fx * fx + fy * fy <= (core_radius_px * 1.15).powi(2);
                            let cut_x = fx - core_radius_px * 0.45;
                            let cut_y = fy;
                            let in_cutout =
                                cut_x * cut_x + cut_y * cut_y <= (core_radius_px * 0.85).powi(2);
                            in_outer && !in_cutout
                        } else {
                            fx * fx + fy * fy <= rad * rad
                        };
                        if inside {
                            let val = if dark_on_light { 75.0 } else { 215.0 };
                            img[(yy as usize) * width + (xx as usize)] = val;
                        }
                    }
                }
            }
        }
        img
    }

    /// Synthetic rotated 8x12 TMA grid (14.5 deg rotation + slight 3 deg shear/skew) with
    /// 6 missing cores must de-array with 100% core ID accuracy and exact missing-core flags,
    /// plus 0-bit determinism and clinical metadata map join.
    #[test]
    fn test_rotated_8x12_tma_with_6_missing_cores_exact_dearray_and_join() {
        let width = 640usize;
        let height = 520usize;
        let um_per_px = 50.0; // 1 px = 50 um -> core radius 11 px = 1100 um diameter, pitch ~36 px = 1800 um
        let n_rows = 8usize;
        let n_cols = 12usize;

        let rot_rad = 14.5 * PI / 180.0;
        let skew_rad = 3.0 * PI / 180.0;
        let col_pitch = 36.0;
        let row_pitch = 38.0;

        let u_vec = (col_pitch * det_cos(rot_rad), col_pitch * det_sin(rot_rad));
        let v_vec = (
            row_pitch * det_cos(rot_rad + PI / 2.0 + skew_rad),
            row_pitch * det_sin(rot_rad + PI / 2.0 + skew_rad),
        );
        let origin = (150.0, 75.0);

        let missing_coords: BTreeSet<(usize, usize)> = [
            (0, 3),  // A4
            (1, 7),  // B8
            (3, 0),  // D1
            (4, 5),  // E6
            (6, 10), // G11
            (7, 2),  // H3
        ]
        .into_iter()
        .collect();

        let img = render_synthetic_tma(
            width,
            height,
            origin,
            u_vec,
            v_vec,
            n_rows,
            n_cols,
            11.0,
            &missing_coords,
            &BTreeSet::new(),
            &BTreeSet::new(),
            true,
        );

        let params = TmaDearrayParams::default();
        let res1 = dearray_tma_slide(&img, width, height, um_per_px, &params).unwrap();
        let res2 = dearray_tma_slide(&img, width, height, um_per_px, &params).unwrap();

        // 0-bit determinism check
        assert_eq!(res1, res2);
        assert_eq!(res1.resolved_polarity, TmaForegroundPolarity::DarkOnLight);
        assert_eq!(res1.lattice.n_rows, 8);
        assert_eq!(res1.lattice.n_cols, 12);
        assert_eq!(res1.cores.len(), 96);
        assert_eq!(res1.present_count, 90);
        assert_eq!(res1.missing_count, 6);
        assert_eq!(res1.folded_count, 0);
        assert_eq!(res1.partial_count, 0);

        // Verify lattice rotation & skew accuracy
        assert!(
            (res1.lattice.rotation_deg - 14.5).abs() < 0.25,
            "expected rotation ~14.5 deg, got {}",
            res1.lattice.rotation_deg
        );
        assert!(
            (res1.lattice.skew_deg - 3.0).abs() < 0.35,
            "expected skew ~3.0 deg, got {}",
            res1.lattice.skew_deg
        );
        assert!(res1.lattice.rms_fit_error_px < 0.5);

        // Verify 100% core ID accuracy, exact missing-core flags, and sub-pixel center recovery
        let expected_missing_ids: BTreeSet<String> = ["A4", "B8", "D1", "E6", "G11", "H3"]
            .into_iter()
            .map(String::from)
            .collect();
        let mut observed_missing_ids: BTreeSet<String> = BTreeSet::new();

        for core in &res1.cores {
            let expected_id = format!(
                "{}{}",
                row_index_to_letter(core.row_index),
                core.col_index + 1
            );
            assert_eq!(core.core_id, expected_id);

            let true_x =
                origin.0 + (core.col_index as f64) * u_vec.0 + (core.row_index as f64) * v_vec.0;
            let true_y =
                origin.1 + (core.col_index as f64) * u_vec.1 + (core.row_index as f64) * v_vec.1;
            let err = det_hypot(
                core.expected_center_px.0 - true_x,
                core.expected_center_px.1 - true_y,
            );
            assert!(
                err < 1.0,
                "core {} predicted center error {err:.3} px exceeds 1.0 px",
                core.core_id
            );

            // Verify crop ROI is strictly bounded inside image
            assert!(core.crop_roi.x_px + core.crop_roi.width_px <= width);
            assert!(core.crop_roi.y_px + core.crop_roi.height_px <= height);
            assert!(core.crop_roi.width_px > 0 && core.crop_roi.height_px > 0);

            if core.status == TmaCoreStatus::Missing {
                observed_missing_ids.insert(core.core_id.clone());
            } else {
                assert_eq!(core.status, TmaCoreStatus::Present);
            }
        }
        assert_eq!(observed_missing_ids, expected_missing_ids);

        // Verify clinical metadata join (including zero-padded lowercase IDs like "a01")
        let mut clinical = Vec::new();
        for r in 0..n_rows {
            for c in 0..n_cols {
                let raw_id = if r == 0 && c == 0 {
                    " a01 ".to_string()
                } else {
                    format!("{}{:02}", row_index_to_letter(r), c + 1)
                };
                clinical.push(TmaClinicalRecord {
                    core_id: raw_id,
                    patient_id: format!("PT-{:03}", r * n_cols + c + 1),
                    diagnosis: Some("LUAD".to_string()),
                    cohort: Some(if r < 4 { "Responder" } else { "NonResponder" }.to_string()),
                    stage: Some("IIIA".to_string()),
                    attributes: BTreeMap::new(),
                });
            }
        }
        let join = join_tma_clinical_map(&res1, &clinical).unwrap();
        assert_eq!(join.matched_count, 96);
        assert!(join.unmatched_core_ids.is_empty());
        assert!(join.unmatched_clinical_ids.is_empty());
        // Only the 90 non-missing cores are queued for HaloTiledExecutor
        assert_eq!(join.executable_rois.len(), 90);
        assert_eq!(join.executable_rois[0].core_id, "A1");
        assert_eq!(
            join.executable_rois[0].patient_id.as_deref(),
            Some("PT-001")
        );
    }

    /// Test fluorescence (light-on-dark) polarity auto-detection plus Folded & Partial core QC flags.
    #[test]
    fn test_tma_fluorescence_folded_and_partial_core_flagging() {
        let width = 420usize;
        let height = 340usize;
        let um_per_px = 50.0;
        let rot_rad = -11.0 * PI / 180.0;
        let pitch = 42.0;
        let u_vec = (pitch * det_cos(rot_rad), pitch * det_sin(rot_rad));
        let v_vec = (-pitch * det_sin(rot_rad), pitch * det_cos(rot_rad));
        let origin = (70.0, 105.0);

        let missing: BTreeSet<(usize, usize)> = [(1, 2)].into_iter().collect(); // B3
        let folded: BTreeSet<(usize, usize)> = [(2, 3), (3, 1)].into_iter().collect(); // C4, D2
        let partial: BTreeSet<(usize, usize)> = [(0, 4), (4, 2)].into_iter().collect(); // A5, E3

        let img = render_synthetic_tma(
            width, height, origin, u_vec, v_vec, 5, 6, 13.0, &missing, &folded, &partial,
            false, // fluorescence light-on-dark
        );

        let res = dearray_tma_slide(&img, width, height, um_per_px, &TmaDearrayParams::default())
            .unwrap();
        assert_eq!(res.resolved_polarity, TmaForegroundPolarity::LightOnDark);
        assert_eq!(res.lattice.n_rows, 5);
        assert_eq!(res.lattice.n_cols, 6);
        assert_eq!(res.missing_count, 1);
        assert_eq!(res.folded_count, 2);
        assert_eq!(res.partial_count, 2);
        assert_eq!(res.present_count, 25);

        let status_of = |id: &str| {
            res.cores
                .iter()
                .find(|c| c.core_id == id)
                .map(|c| c.status)
                .unwrap()
        };
        assert_eq!(status_of("B3"), TmaCoreStatus::Missing);
        assert_eq!(status_of("C4"), TmaCoreStatus::Folded);
        assert_eq!(status_of("D2"), TmaCoreStatus::Folded);
        assert_eq!(status_of("A5"), TmaCoreStatus::Partial);
        assert_eq!(status_of("E3"), TmaCoreStatus::Partial);
        assert_eq!(status_of("A1"), TmaCoreStatus::Present);
    }

    #[test]
    fn test_row_letter_and_core_id_normalization() {
        assert_eq!(row_index_to_letter(0), "A");
        assert_eq!(row_index_to_letter(15), "P");
        assert_eq!(row_index_to_letter(25), "Z");
        assert_eq!(row_index_to_letter(26), "AA");
        assert_eq!(normalize_core_id(" a01 "), "A1");
        assert_eq!(normalize_core_id("P024"), "P24");
        assert_eq!(normalize_core_id("b12"), "B12");
    }
}
