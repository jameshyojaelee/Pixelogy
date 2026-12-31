//! Pure-Rust, `libm`-deterministic 3D Object Segmentation & MorphoLibJ-Style 3D Morphometrics.
//!
//! Features:
//! - 3D auto-thresholding (Otsu, Yen, Triangle, Li) and manual thresholding with NaN/constant safety.
//! - Exact separable anisotropic 3D Euclidean Distance Transform (`dx_um, dy_um, dz_um`) via
//!   Felzenszwalb–Huttenlocher $O(N)$ parabolic lower envelopes.
//! - Exact 26-connected 3D H-maxima suppression via Vincent (1993) hybrid morphological
//!   reconstruction by dilation.
//! - Deterministic 3D Meyer priority-queue marker-controlled watershed & 6/26-connected labeling.
//! - Calibrated 13-direction anisotropic Cauchy–Crofton surface area estimator using exact
//!   gnomonic spherical Voronoi solid-angle weights on $S^2$ (`< 2%` error on analytical spheres,
//!   isotropic & anisotropic).
//! - Per-object MorphoLibJ-style metrics: `label_id`, `voxel_count`, `volume_um3`,
//!   `surface_area_um2`, `sphericity` ($\pi^{1/3}(6V)^{2/3}/A$), `equiv_diameter_um`,
//!   `centroid_um`, `bbox`, 3D PCA `principal_radii_um` / `elongation` / `flatness`, and
//!   intensity statistics (`mean`, `max`, `min`, `integrated`).

use std::cmp::Ordering;
use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::blot::parabolic_envelope_1d_min_with_scratch;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_cbrt, det_ceil, det_exp, det_fabs, det_floor, det_ln, det_sqrt, NeumaierSum, PI,
};
use crate::microscopy::{auto_threshold, ThresholdMethod};
use crate::vesselness::symmetric_eigenvalues_3x3_descending;

// ---------------------------------------------------------------------------
// 1. Connectivity, Parameters & Output Types
// ---------------------------------------------------------------------------

/// 3D voxel neighborhood connectivity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Connectivity3d {
    /// 6 face-adjacent neighbors `(±1,0,0), (0,±1,0), (0,0,±1)`.
    Six,
    /// All 26 face-, edge-, and vertex-adjacent neighbors in `[-1, 1]^3 \ {0}`.
    #[default]
    TwentySix,
}

/// Configuration for 3D segmentation and MorphoLibJ-style 3D object analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Objects3dParams {
    /// Physical voxel size `[dx_um, dy_um, dz_um]` in µm (default `[1.0, 1.0, 1.0]`).
    #[serde(default = "default_voxel_size_3d")]
    pub voxel_size_um: [f64; 3],
    /// Auto-thresholding method used when `manual_threshold` is `None` (default `Otsu`).
    #[serde(default = "default_threshold_method")]
    pub threshold_method: ThresholdMethod,
    /// Optional explicit intensity threshold (voxels strictly `> threshold` are foreground).
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    /// Enable 3D H-maxima EDT watershed separation of touching objects (default `true`).
    /// When `false`, labels foreground strictly by 6/26-connected components.
    #[serde(default = "default_true")]
    pub use_watershed: bool,
    /// H-maxima prominence threshold on the physical 3D EDT in µm (default `1.0`).
    #[serde(default = "default_h_maxima_um")]
    pub h_maxima_h_um: f64,
    /// Optional isotropic voxel-space Gaussian smoothing $\sigma$ applied to the 3D EDT
    /// prior to H-maxima seed detection (`0.0` disables smoothing; default `0.75`).
    #[serde(default = "default_edt_smooth_vox")]
    pub edt_smooth_sigma_vox: f64,
    /// Neighborhood connectivity for connected components and watershed (default `TwentySix`).
    #[serde(default)]
    pub connectivity: Connectivity3d,
    /// Minimum voxel count required to retain a segmented 3D object (default `8`).
    #[serde(default = "default_min_voxels")]
    pub min_voxel_count: usize,
    /// Seed any foreground connected component lacking an H-maximum at its peak EDT voxel
    /// so smaller isolated objects below `h_maxima_h_um` are preserved (default `true`).
    #[serde(default = "default_true")]
    pub fallback_unseeded_components: bool,
    /// Optional isotropic voxel-space Gaussian pre-smoothing $\sigma$ applied to the input
    /// intensity volume prior to thresholding (`0.0` disables pre-smoothing; default `0.0`).
    #[serde(default)]
    pub pre_smooth_sigma_vox: f64,
    /// Optional minimum physical object volume in µm³ required to retain a segmented 3D object
    /// (combined with `min_voxel_count` via `max`; default `None`).
    #[serde(default)]
    pub min_volume_um3: Option<f64>,
}

fn default_voxel_size_3d() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}
fn default_threshold_method() -> ThresholdMethod {
    ThresholdMethod::Otsu
}
fn default_true() -> bool {
    true
}
fn default_h_maxima_um() -> f64 {
    1.0
}
fn default_edt_smooth_vox() -> f64 {
    0.75
}
fn default_min_voxels() -> usize {
    8
}

impl Default for Objects3dParams {
    fn default() -> Self {
        Self {
            voxel_size_um: default_voxel_size_3d(),
            threshold_method: default_threshold_method(),
            manual_threshold: None,
            use_watershed: true,
            h_maxima_h_um: default_h_maxima_um(),
            edt_smooth_sigma_vox: default_edt_smooth_vox(),
            connectivity: Connectivity3d::TwentySix,
            min_voxel_count: default_min_voxels(),
            fallback_unseeded_components: true,
            pre_smooth_sigma_vox: 0.0,
            min_volume_um3: None,
        }
    }
}

/// MorphoLibJ-style quantitative metrics for a single 3D labeled object.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Object3dMetrics {
    pub label_id: u32,
    pub voxel_count: u64,
    pub volume_um3: f64,
    pub surface_area_um2: f64,
    /// Wadell sphericity $\Psi = \pi^{1/3} (6 V)^{2/3} / A$ (`1.0` for an ideal sphere).
    pub sphericity: f64,
    /// Equivalent spherical diameter $(6 V / \pi)^{1/3}$ in µm.
    pub equiv_diameter_um: f64,
    /// Physical centroid `[x_um, y_um, z_um]`.
    pub centroid_um: [f64; 3],
    /// Voxel bounding box `[min_x, min_y, min_z, size_x, size_y, size_z]`.
    pub bbox: [usize; 6],
    /// Inertia-equivalent ellipsoid principal semi-axes `[r1, r2, r3]` in µm (`r1 >= r2 >= r3`).
    pub principal_radii_um: [f64; 3],
    /// MorphoLibJ PCA elongation ratio `r1 / r2` (`1.0` for a sphere, `> 1` for prolate rods).
    pub elongation: f64,
    /// MorphoLibJ PCA flatness ratio `r2 / r3` (`1.0` for a sphere, `> 1` for oblate plates).
    pub flatness: f64,
    pub mean_intensity: f64,
    pub max_intensity: f64,
    pub min_intensity: f64,
    pub integrated_intensity: f64,
}

/// Complete output of 3D segmentation and morphometric measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Segmentation3dResult {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub voxel_size_um: [f64; 3],
    pub threshold_used: f64,
    pub object_count: u32,
    pub labels: Vec<u32>,
    pub objects: Vec<Object3dMetrics>,
}

/// Compute canonical little-endian SHA-256 hex digest of a `u32` label slice without
/// allocating a full-volume byte copy.
pub fn hash_u32_labels_sha256(labels: &[u32]) -> String {
    #[cfg(target_endian = "little")]
    {
        crate::provenance::hash_bytes_sha256(bytemuck::cast_slice(labels))
    }
    #[cfg(not(target_endian = "little"))]
    {
        use sha2::{Digest, Sha256};
        let mut hasher = Sha256::new();
        let mut buf = [0u8; 4096 * 4];
        for chunk in labels.chunks(4096) {
            for (i, &v) in chunk.iter().enumerate() {
                buf[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
            hasher.update(&buf[..chunk.len() * 4]);
        }
        crate::provenance::bytes_to_hex(hasher.finalize().as_slice())
    }
}

fn validate_dims_3d(width: usize, height: usize, depth: usize, len: usize) -> EngineResult<usize> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 3D dimensions {width}x{height}x{depth}"))
        })?;
    if len != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: len.to_string(),
        });
    }
    Ok(n)
}

fn validate_voxel_spacing(voxel_size_um: [f64; 3]) -> EngineResult<()> {
    for &d in &voxel_size_um {
        if !d.is_finite() || d <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "voxel spacing must be finite and > 0 (got {voxel_size_um:?})"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1b. Fast Bit-Exact 3D Auto-Thresholding (O(N), Zero Full Sort on 8/16-bit & Float)
// ---------------------------------------------------------------------------

/// Bit-exact equivalent of `microscopy::build_norm_hist` without $O(N \log N)$ full sorting:
/// - Fast path for exact integer intensities in `0..=65535` (all 8-bit/16-bit microscopy stacks):
///   single-pass 65,536-bin integer histogram (~512 KB, L2-resident) gives exact `min_v`, `max_v`,
///   exact `k`-th order statistics (`robust_lo`, `robust_hi`), and exact 256-bin probabilities.
/// - General `f64` fallback: $O(N)$ `select_nth_unstable_by` for the two order statistics.
fn build_norm_hist_3d_fast(values: &[f64], bins: usize) -> Option<(Vec<f64>, f64, f64)> {
    if values.is_empty() {
        return None;
    }

    // Attempt exact u16 integer histogram fast path (single pass over volume).
    let mut hist16 = vec![0u64; 65_536];
    let mut count: usize = 0;
    let mut all_u16 = true;
    for &v in values {
        if !v.is_finite() {
            continue;
        }
        // Check exact non-negative integer in 0..=65535 (excluding -0.0 via is_sign_positive)
        if v.is_sign_positive() && v <= 65_535.0 {
            let vi = v as u16;
            if (vi as f64) == v {
                hist16[vi as usize] += 1;
                count += 1;
                continue;
            }
        }
        all_u16 = false;
        break;
    }

    if all_u16 {
        if count == 0 {
            return None;
        }
        let min_i = hist16.iter().position(|&c| c > 0)?;
        let max_i = hist16.iter().rposition(|&c| c > 0)?;
        if max_i <= min_i {
            return None;
        }
        let min_v = min_i as f64;
        let max_v = max_i as f64;
        let mut eff_min = min_v;
        let mut eff_max = max_v;

        if count >= 32 {
            let k = (count / 10_000).max(1).min(count / 4);
            let target_lo = k as u64;
            let target_hi = (count - 1 - k) as u64;
            let mut cum = 0u64;
            let mut robust_lo = min_v;
            let mut robust_hi = max_v;
            let mut found_lo = false;
            for (i, &c) in hist16.iter().enumerate().take(max_i + 1).skip(min_i) {
                if c == 0 {
                    continue;
                }
                cum += c;
                if !found_lo && cum > target_lo {
                    robust_lo = i as f64;
                    found_lo = true;
                }
                if cum > target_hi {
                    robust_hi = i as f64;
                    break;
                }
            }
            let robust_span = robust_hi - robust_lo;
            if robust_span > 0.0 && (8.0 * robust_span).is_finite() {
                if (max_v - robust_lo) > 8.0 * robust_span {
                    eff_max = robust_hi;
                }
                if (robust_hi - min_v) > 8.0 * robust_span {
                    eff_min = robust_lo;
                }
            }
        }
        if eff_max <= eff_min {
            eff_min = min_v;
            eff_max = max_v;
        }

        let span = eff_max - eff_min;
        let bins_f = bins as f64;
        let mut h_counts = vec![0u64; bins];
        for (i, &c) in hist16.iter().enumerate().take(max_i + 1).skip(min_i) {
            if c == 0 {
                continue;
            }
            let clamped = (i as f64).clamp(eff_min, eff_max);
            let idx = (det_floor(((clamped - eff_min) / span) * bins_f) as usize).min(bins - 1);
            h_counts[idx] += c;
        }
        let inv = 1.0 / (count as f64);
        let h: Vec<f64> = h_counts.into_iter().map(|c| (c as f64) * inv).collect();
        return Some((h, eff_min, eff_max));
    }

    // General f64 fallback: O(N) order statistics via select_nth_unstable_by.
    drop(hist16);
    let mut finite = Vec::with_capacity(values.len());
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            finite.push(v);
        }
    }
    let count = finite.len();
    if count == 0 || max_v <= min_v {
        return None;
    }

    let mut eff_min = min_v;
    let mut eff_max = max_v;
    if count >= 32 {
        let k = (count / 10_000).max(1).min(count / 4);
        let hi_idx = count - 1 - k;
        let (_, lo_ref, right) = finite.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        let robust_lo = *lo_ref;
        let robust_hi = if hi_idx == k {
            robust_lo
        } else {
            *right
                .select_nth_unstable_by(hi_idx - k - 1, |a, b| a.total_cmp(b))
                .1
        };
        let robust_span = robust_hi - robust_lo;
        if robust_span > 0.0 && (8.0 * robust_span).is_finite() {
            let hi_gap = max_v - robust_lo;
            if !hi_gap.is_finite() || hi_gap > 8.0 * robust_span {
                eff_max = robust_hi;
            }
            let lo_gap = robust_hi - min_v;
            if !lo_gap.is_finite() || lo_gap > 8.0 * robust_span {
                eff_min = robust_lo;
            }
        }
    }
    if eff_max <= eff_min {
        eff_min = min_v;
        eff_max = max_v;
    }

    let span = eff_max - eff_min;
    let bins_f = bins as f64;
    let mut h_counts = vec![0u64; bins];
    if span.is_finite() && span > 0.0 {
        for &v in &finite {
            let clamped = v.clamp(eff_min, eff_max);
            let idx = (det_floor(((clamped - eff_min) / span) * bins_f) as usize).min(bins - 1);
            h_counts[idx] += 1;
        }
    } else {
        let half_span = 0.5 * eff_max - 0.5 * eff_min;
        if !half_span.is_finite() || half_span <= 0.0 {
            return None;
        }
        let half_min = 0.5 * eff_min;
        for &v in &finite {
            let clamped = v.clamp(eff_min, eff_max);
            let frac = ((0.5 * clamped - half_min) / half_span).clamp(0.0, 1.0);
            let idx = (det_floor(frac * bins_f) as usize).min(bins - 1);
            h_counts[idx] += 1;
        }
    }
    let inv = 1.0 / (count as f64);
    let h: Vec<f64> = h_counts.into_iter().map(|c| (c as f64) * inv).collect();
    Some((h, eff_min, eff_max))
}

#[inline]
fn bin_pos_to_value_3d(bin_pos: f64, bins: usize, min_v: f64, max_v: f64) -> f64 {
    let span = max_v - min_v;
    if span.is_finite() {
        min_v + (bin_pos + 0.5) * span / (bins as f64)
    } else {
        let t = ((bin_pos + 0.5) / (bins as f64)).clamp(0.0, 1.0);
        min_v * (1.0 - t) + max_v * t
    }
}

#[inline]
fn bin_to_value_3d(bin: usize, bins: usize, min_v: f64, max_v: f64) -> f64 {
    bin_pos_to_value_3d(bin as f64, bins, min_v, max_v)
}

fn auto_threshold_3d_fast(values: &[f64], method: ThresholdMethod) -> EngineResult<f64> {
    const BINS: usize = 256;
    match method {
        ThresholdMethod::Otsu => {
            let Some((p, min_v, max_v)) = build_norm_hist_3d_fast(values, BINS) else {
                return Err(EngineError::EmptyData(
                    "cannot threshold empty or constant data".into(),
                ));
            };
            let mut total_mean = 0.0;
            for (i, &pi) in p.iter().enumerate() {
                total_mean += (i as f64) * pi;
            }
            let mut w0 = 0.0;
            let mut mu0_num = 0.0;
            let mut best_var = -1.0_f64;
            let mut first_best = 0usize;
            let mut last_best = 0usize;

            for (t, &pt) in p.iter().enumerate().take(BINS - 1) {
                w0 += pt;
                mu0_num += (t as f64) * pt;
                let w1 = 1.0 - w0;
                if w0 <= 1e-12 || w1 <= 1e-12 {
                    continue;
                }
                let mu0 = mu0_num / w0;
                let mu1 = (total_mean - mu0_num) / w1;
                let between = w0 * w1 * (mu0 - mu1) * (mu0 - mu1);
                if between > best_var + 1e-12 {
                    best_var = between;
                    first_best = t;
                    last_best = t;
                } else if best_var >= 0.0 && det_fabs(between - best_var) <= 1e-12 {
                    last_best = t;
                }
            }
            let mid_bin = 0.5 * ((first_best + last_best) as f64);
            Ok(bin_pos_to_value_3d(mid_bin, BINS, min_v, max_v))
        }
        ThresholdMethod::Yen => {
            let Some((p, min_v, max_v)) = build_norm_hist_3d_fast(values, BINS) else {
                return Err(EngineError::EmptyData(
                    "cannot threshold empty or constant data".into(),
                ));
            };
            let mut p1 = [0.0_f64; BINS];
            let mut p1_sq = [0.0_f64; BINS];
            let mut p2_sq = [0.0_f64; BINS];
            p1[0] = p[0];
            p1_sq[0] = p[0] * p[0];
            for i in 1..BINS {
                p1[i] = p1[i - 1] + p[i];
                p1_sq[i] = p1_sq[i - 1] + p[i] * p[i];
            }
            p2_sq[BINS - 1] = 0.0;
            for i in (0..(BINS - 1)).rev() {
                p2_sq[i] = p2_sq[i + 1] + p[i + 1] * p[i + 1];
            }

            let mut best_tc = f64::NEG_INFINITY;
            let mut first_best = 0usize;
            let mut last_best = 0usize;
            for t in 0..(BINS - 1) {
                let w1 = p1[t];
                let w2 = 1.0 - w1;
                if w1 <= 1e-12 || w2 <= 1e-12 || p1_sq[t] <= 1e-18 || p2_sq[t] <= 1e-18 {
                    continue;
                }
                let crit = -det_ln(p1_sq[t] * p2_sq[t]) + 2.0 * det_ln(w1 * w2);
                if crit > best_tc + 1e-12 {
                    best_tc = crit;
                    first_best = t;
                    last_best = t;
                } else if best_tc.is_finite() && det_fabs(crit - best_tc) <= 1e-12 {
                    last_best = t;
                }
            }
            let mid_bin = 0.5 * ((first_best + last_best) as f64);
            Ok(bin_pos_to_value_3d(mid_bin, BINS, min_v, max_v))
        }
        ThresholdMethod::Triangle => {
            let Some((p, min_v, max_v)) = build_norm_hist_3d_fast(values, BINS) else {
                return Err(EngineError::EmptyData(
                    "cannot threshold empty or constant data".into(),
                ));
            };
            let mut peak_idx = 0usize;
            let mut peak_val = -1.0_f64;
            let mut first_nz = BINS;
            let mut last_nz = 0usize;
            for (i, &pi) in p.iter().enumerate() {
                if pi > 0.0 {
                    if first_nz == BINS {
                        first_nz = i;
                    }
                    last_nz = i;
                }
                if pi > peak_val {
                    peak_val = pi;
                    peak_idx = i;
                }
            }
            let (start, end, step_dir) = if last_nz - peak_idx >= peak_idx - first_nz {
                (peak_idx, last_nz, 1isize)
            } else {
                (peak_idx, first_nz, -1isize)
            };
            if start == end {
                return Ok(bin_to_value_3d(peak_idx, BINS, min_v, max_v));
            }
            let x1 = start as f64;
            let y1 = p[start];
            let x2 = end as f64;
            let y2 = p[end];
            let dx_chord = x2 - x1;
            let mut best_dist = f64::NEG_INFINITY;
            let mut best_t = start;
            let mut cur = start as isize;
            loop {
                let i = cur as usize;
                let x0 = i as f64;
                let y0 = p[i];
                let frac = (x0 - x1) / dx_chord;
                let y_chord = y1 + (y2 - y1) * frac;
                let dist = y_chord - y0;
                if dist > best_dist {
                    best_dist = dist;
                    best_t = i;
                }
                if i == end {
                    break;
                }
                cur += step_dir;
            }
            Ok(bin_to_value_3d(best_t, BINS, min_v, max_v))
        }
        ThresholdMethod::Li => auto_threshold(values, ThresholdMethod::Li),
    }
}

// ---------------------------------------------------------------------------
// 2. Exact Separable Anisotropic 3D Euclidean Distance Transform
// ---------------------------------------------------------------------------

/// Tight half-open 3D foreground bounding box `[x0..x1, y0..y1, z0..z1]`.
#[derive(Debug, Clone, Copy)]
struct BBox3d {
    x0: usize,
    x1: usize,
    y0: usize,
    y1: usize,
    z0: usize,
    z1: usize,
}

/// Core in-place 3-pass separable anisotropic 3D EDT on a sub-box `[rx0..rx1, ry0..ry1, rz0..rz1]`
/// inside a strided `buf` (width `buf_w`, slice stride `buf_ss`), reading foreground flags from
/// `mask_buf` with the exact same layout (`buf_w`, `buf_ss`).
///
/// Precondition: `buf` is zero-initialized on the active region, and every voxel in the full
/// volume outside `[rx0..rx1, ry0..ry1, rz0..rz1]` has `mask == false` (with at least 1 real
/// background layer inside the box on any side that does not touch the volume border).
#[allow(clippy::too_many_arguments)]
fn edt_3d_inplace_subbox(
    mask_buf: &[bool],
    buf: &mut [f64],
    buf_w: usize,
    buf_ss: usize,
    rx0: usize,
    rx1: usize,
    ry0: usize,
    ry1: usize,
    rz0: usize,
    rz1: usize,
    voxel_size_um: [f64; 3],
    inf: f64,
) {
    let [dx, dy, dz] = voxel_size_um;
    let cx = dx * dx;
    let cy = dy * dy;
    let cz = dz * dz;

    let rw = rx1 - rx0;
    let rh = ry1 - ry0;
    let rd = rz1 - rz0;
    let max_dim = rw.max(rh).max(rd);

    let mut v_scratch = vec![0usize; max_dim];
    let mut z_scratch = vec![0.0_f64; max_dim + 1];
    let mut row_dist = vec![0u32; rw];

    // Track active (x, y) pillars that contain at least one foreground voxel across Z.
    let mut pillar_has_fg = vec![false; rw * rh];
    let mut col_has_fg = vec![false; rw];

    const Y_TILE: usize = 16;
    let mut y_tile_buf = vec![0.0_f64; Y_TILE * rh];
    let mut col_out = vec![0.0_f64; rh];
    let mut active_xs = [0usize; Y_TILE];

    // Passes 1 (X) and 2 (Y) fused per Z-slice for L3 cache residency.
    for z in rz0..rz1 {
        let z_base = z * buf_ss;
        let mut slice_has_fg = false;
        col_has_fg.fill(false);

        // Pass 1: exact 1D binary X-EDT via two linear sweeps (zero parabolic-envelope overhead)
        for ry in 0..rh {
            let y = ry0 + ry;
            let row_off = z_base + y * buf_w + rx0;
            let mrow = &mask_buf[row_off..row_off + rw];

            // Fast scan: check if row has any foreground and any background
            let mut row_has_fg = false;
            let mut row_has_bg = false;
            for &m in mrow {
                if m {
                    row_has_fg = true;
                } else {
                    row_has_bg = true;
                }
            }
            if !row_has_fg {
                continue;
            }
            slice_has_fg = true;
            let out_row = &mut buf[row_off..row_off + rw];
            let p_row = &mut pillar_has_fg[ry * rw..(ry + 1) * rw];

            if !row_has_bg {
                // Entire row is foreground
                for rx in 0..rw {
                    out_row[rx] = inf;
                    col_has_fg[rx] = true;
                    p_row[rx] = true;
                }
                continue;
            }

            // Forward pass: distance to nearest false on the left
            let mut d = u32::MAX / 2;
            for rx in 0..rw {
                if !mrow[rx] {
                    d = 0;
                } else {
                    d += 1;
                    col_has_fg[rx] = true;
                    p_row[rx] = true;
                }
                row_dist[rx] = d;
            }
            // Backward pass: min with distance to nearest false on the right, write cx * d * d
            d = u32::MAX / 2;
            for rx in (0..rw).rev() {
                if !mrow[rx] {
                    d = 0;
                    out_row[rx] = 0.0;
                } else {
                    d += 1;
                    let md = row_dist[rx].min(d) as f64;
                    out_row[rx] = cx * md * md;
                }
            }
        }

        if !slice_has_fg {
            continue;
        }

        // Pass 2: Y columns with c = dy^2, tiled in X strips for cache locality
        let mut rx_start = 0usize;
        while rx_start < rw {
            let rx_end = (rx_start + Y_TILE).min(rw);
            let mut n_act = 0usize;
            for (rx, &has) in col_has_fg[rx_start..rx_end].iter().enumerate() {
                if has {
                    active_xs[n_act] = rx_start + rx;
                    n_act += 1;
                }
            }
            if n_act > 0 {
                // Gather active columns row-by-row (cache-friendly across X)
                for ry in 0..rh {
                    let row_off = z_base + (ry0 + ry) * buf_w + rx0;
                    for k in 0..n_act {
                        y_tile_buf[k * rh + ry] = buf[row_off + active_xs[k]];
                    }
                }
                // Run 1D parabolic lower envelope per active column
                for k in 0..n_act {
                    let col_in = &y_tile_buf[k * rh..(k + 1) * rh];
                    parabolic_envelope_1d_min_with_scratch(
                        col_in,
                        cy,
                        &mut col_out,
                        &mut v_scratch,
                        &mut z_scratch,
                    );
                    y_tile_buf[k * rh..(k + 1) * rh].copy_from_slice(&col_out);
                }
                // Scatter back row-by-row
                for ry in 0..rh {
                    let row_off = z_base + (ry0 + ry) * buf_w + rx0;
                    for k in 0..n_act {
                        buf[row_off + active_xs[k]] = y_tile_buf[k * rh + ry];
                    }
                }
            }
            rx_start = rx_end;
        }
    }

    // Pass 3: Z pillars with c = dz^2 + sqrt, tiled in X strips to eliminate 3.65 MB stride misses
    const Z_TILE: usize = 32;
    let mut z_tile_buf = vec![0.0_f64; Z_TILE * rd];
    let mut pil_out = vec![0.0_f64; rd];
    let mut active_zx = [0usize; Z_TILE];

    for ry in 0..rh {
        let y = ry0 + ry;
        let p_row = &pillar_has_fg[ry * rw..(ry + 1) * rw];
        let y_off = y * buf_w + rx0;

        let mut rx_start = 0usize;
        while rx_start < rw {
            let rx_end = (rx_start + Z_TILE).min(rw);
            let mut n_act = 0usize;
            for (rx, &has) in p_row[rx_start..rx_end].iter().enumerate() {
                if has {
                    active_zx[n_act] = rx_start + rx;
                    n_act += 1;
                }
            }
            if n_act > 0 {
                // Gather Z pillars for active X in this strip (one cache line serves nearby X)
                for rz in 0..rd {
                    let base = (rz0 + rz) * buf_ss + y_off;
                    for k in 0..n_act {
                        z_tile_buf[k * rd + rz] = buf[base + active_zx[k]];
                    }
                }
                // Run 1D parabolic lower envelope + det_sqrt per active pillar
                for k in 0..n_act {
                    let pil_in = &z_tile_buf[k * rd..(k + 1) * rd];
                    parabolic_envelope_1d_min_with_scratch(
                        pil_in,
                        cz,
                        &mut pil_out,
                        &mut v_scratch,
                        &mut z_scratch,
                    );
                    let dst = &mut z_tile_buf[k * rd..(k + 1) * rd];
                    for rz in 0..rd {
                        let d2 = pil_out[rz];
                        dst[rz] = if d2 <= 0.0 || d2 >= inf * 0.5 {
                            0.0
                        } else {
                            det_sqrt(d2)
                        };
                    }
                }
                // Scatter back slice-by-slice
                for rz in 0..rd {
                    let base = (rz0 + rz) * buf_ss + y_off;
                    for k in 0..n_act {
                        buf[base + active_zx[k]] = z_tile_buf[k * rd + rz];
                    }
                }
            }
            rx_start = rx_end;
        }
    }
}

/// Exact separable anisotropic 3D Euclidean Distance Transform in $O(W \cdot H \cdot D)$
/// via Felzenszwalb–Huttenlocher 1D parabolic lower envelopes.
///
/// Returns physical distance in µm from every `true` foreground voxel to the nearest `false`
/// background voxel.
pub fn euclidean_distance_transform_3d(
    mask: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
) -> EngineResult<Vec<f64>> {
    let n = validate_dims_3d(width, height, depth, mask.len())?;
    validate_voxel_spacing(voxel_size_um)?;

    let slice_stride = width * height;
    let mut x0 = width;
    let mut x1 = 0usize;
    let mut y0 = height;
    let mut y1 = 0usize;
    let mut z0 = depth;
    let mut z1 = 0usize;
    let mut fg_count = 0usize;

    for z in 0..depth {
        let zb = z * slice_stride;
        for y in 0..height {
            let row = &mask[zb + y * width..zb + (y + 1) * width];
            if let Some(first) = row.iter().position(|&m| m) {
                let last = row.iter().rposition(|&m| m).unwrap_or(first);
                if first < x0 {
                    x0 = first;
                }
                if last + 1 > x1 {
                    x1 = last + 1;
                }
                if y < y0 {
                    y0 = y;
                }
                if y + 1 > y1 {
                    y1 = y + 1;
                }
                if z < z0 {
                    z0 = z;
                }
                if z + 1 > z1 {
                    z1 = z + 1;
                }
                fg_count += row[first..=last].iter().filter(|&&m| m).count();
            }
        }
    }

    if fg_count == 0 || fg_count == n {
        return Ok(vec![0.0; n]);
    }

    let [dx, dy, dz] = voxel_size_um;
    let span_x = (width as f64) * dx;
    let span_y = (height as f64) * dy;
    let span_z = (depth as f64) * dz;
    let inf = (span_x * span_x + span_y * span_y + span_z * span_z) * 100.0 + 1e12;

    // Expand tight foreground bbox by 1 real voxel on each non-border side so every
    // foreground voxel's nearest background voxel is guaranteed to lie inside the box.
    let ex0 = x0.saturating_sub(1);
    let ex1 = (x1 + 1).min(width);
    let ey0 = y0.saturating_sub(1);
    let ey1 = (y1 + 1).min(height);
    let ez0 = z0.saturating_sub(1);
    let ez1 = (z1 + 1).min(depth);

    let mut out = vec![0.0_f64; n];
    edt_3d_inplace_subbox(
        mask,
        &mut out,
        width,
        slice_stride,
        ex0,
        ex1,
        ey0,
        ey1,
        ez0,
        ez1,
        voxel_size_um,
        inf,
    );
    Ok(out)
}

/// Streaming in-place 3D isotropic voxel-space Gaussian smoothing on a sentinel-padded bbox
/// (`pw = bw + 2, ph = bh + 2, pd = bd + 2`), masked directly by `mask_pad`.
///
/// Uses only a `(2*r + 1)`-slice 2D ring buffer (~25 MB for typical stacks instead of 1.4 GB)
/// while preserving bit-exact clamping and FP addition order relative to full-volume smoothing.
#[allow(clippy::too_many_arguments)]
fn gaussian_smooth_3d_inplace_padded(
    edt_pad: &mut [f64],
    mask_pad: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    bbox: BBox3d,
    sigma_vox: f64,
) {
    if !sigma_vox.is_finite() || sigma_vox <= 0.1 || sigma_vox > 128.0 {
        return;
    }
    let r = (det_ceil(3.0 * sigma_vox) as usize).max(1);
    let len = 2 * r + 1;
    let inv_2s2 = 1.0 / (2.0 * sigma_vox * sigma_vox);
    let mut k = vec![0.0_f64; len];
    let mut sum = 0.0_f64;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-d * d * inv_2s2);
        *slot = w;
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }

    let bw = bbox.x1 - bbox.x0;
    let bh = bbox.y1 - bbox.y0;
    let bd = bbox.z1 - bbox.z0;
    let pw = bw + 2;
    let ph = bh + 2;
    let p_ss = pw * ph;
    let b_ss = bw * bh;
    let ri = r as isize;
    let wi_max = (width - 1) as isize;
    let hi_max = (height - 1) as isize;
    let di_max = (depth - 1) as isize;

    // 2D scratch for X pass and sliding ring buffer of `len` 2D slices for XY-smoothed output.
    let mut slice_tmp1 = vec![0.0_f64; b_ss];
    let mut ring_tmp2 = vec![0.0_f64; len * b_ss];
    let mut row_nz = vec![false; bh];

    // Precompute interior X range where `x - r >= bbox.x0` and `x + r < bbox.x1` (no clamp needed;
    // edt_pad has a 1-voxel zero shell only, so unclamped indexing into src_row is safe for bx >= r).
    let fast_bx_start = r.min(bw);
    let fast_bx_end = bw.saturating_sub(r).max(fast_bx_start);

    // Helper closure to compute X + Y smoothing of real slice `z` (in bbox.z0..bbox.z1)
    // into `ring_tmp2[(z % len) * b_ss ..]`.
    let compute_xy_slice = |z: usize,
                            edt_pad_ref: &[f64],
                            tmp1: &mut [f64],
                            ring: &mut [f64],
                            row_nz_buf: &mut [bool]| {
        let pz = z - bbox.z0 + 1;
        let pzb = pz * p_ss;
        let dst_slot = (z % len) * b_ss;
        let dst_slice = &mut ring[dst_slot..dst_slot + b_ss];

        // Pass X into tmp1
        let mut any_nz = false;
        for by in 0..bh {
            let py = by + 1;
            let src_row = &edt_pad_ref[pzb + py * pw..pzb + (py + 1) * pw];
            let has_nz = src_row[1..=bw].iter().any(|&v| v != 0.0);
            row_nz_buf[by] = has_nz;
            let dst_row = &mut tmp1[by * bw..(by + 1) * bw];
            if !has_nz {
                dst_row.fill(0.0);
                continue;
            }
            any_nz = true;

            // Left boundary: bx in 0..fast_bx_start
            for (bx, dst) in dst_row[..fast_bx_start].iter_mut().enumerate() {
                let x = bbox.x0 + bx;
                let mut acc = 0.0_f64;
                for (ki, &kw) in k.iter().enumerate() {
                    let sx = (x as isize + ki as isize - ri).clamp(0, wi_max) as usize;
                    if sx >= bbox.x0 && sx < bbox.x1 {
                        acc += src_row[sx - bbox.x0 + 1] * kw;
                    }
                }
                *dst = acc;
            }
            // Interior fast path: no clamping, contiguous slice dot product
            for (off_bx, dst) in dst_row[fast_bx_start..fast_bx_end].iter_mut().enumerate() {
                let px_base = fast_bx_start + off_bx + 1 - r;
                let mut acc = 0.0_f64;
                for (ki, &kw) in k.iter().enumerate() {
                    acc += src_row[px_base + ki] * kw;
                }
                *dst = acc;
            }
            // Right boundary: bx in fast_bx_end..bw
            for (off_bx, dst) in dst_row[fast_bx_end..bw].iter_mut().enumerate() {
                let x = bbox.x0 + fast_bx_end + off_bx;
                let mut acc = 0.0_f64;
                for (ki, &kw) in k.iter().enumerate() {
                    let sx = (x as isize + ki as isize - ri).clamp(0, wi_max) as usize;
                    if sx >= bbox.x0 && sx < bbox.x1 {
                        acc += src_row[sx - bbox.x0 + 1] * kw;
                    }
                }
                *dst = acc;
            }
        }

        dst_slice.fill(0.0);
        if !any_nz {
            return;
        }

        // Pass Y: contiguous X inner loop, skipping empty tmp1 rows
        for by in 0..bh {
            let y = bbox.y0 + by;
            let dst_row = &mut dst_slice[by * bw..(by + 1) * bw];
            for (ki, &kw) in k.iter().enumerate() {
                let sy = (y as isize + ki as isize - ri).clamp(0, hi_max) as usize;
                if sy < bbox.y0 || sy >= bbox.y1 {
                    continue;
                }
                let sby = sy - bbox.y0;
                if !row_nz_buf[sby] {
                    continue;
                }
                let src_row = &tmp1[sby * bw..(sby + 1) * bw];
                for bx in 0..bw {
                    dst_row[bx] += src_row[bx] * kw;
                }
            }
        }
    };

    if depth <= 1 {
        compute_xy_slice(
            bbox.z0,
            edt_pad,
            &mut slice_tmp1,
            &mut ring_tmp2,
            &mut row_nz,
        );
        let slot = (bbox.z0 % len) * b_ss;
        let src_slice = &ring_tmp2[slot..slot + b_ss];
        let pzb = p_ss; // pz = 1
        for by in 0..bh {
            let pro = pzb + (by + 1) * pw + 1;
            let sro = by * bw;
            for bx in 0..bw {
                edt_pad[pro + bx] = if mask_pad[pro + bx] {
                    src_slice[sro + bx]
                } else {
                    0.0
                };
            }
        }
        return;
    }

    // Stream Z slices: advance next_xy_z up to min(z1 - 1, z + r) before writing Z-pass output
    // back into edt_pad[pz] in-place.
    let mut next_xy_z = bbox.z0;
    let mut z_row_acc = vec![0.0_f64; bw];

    for bz in 0..bd {
        let z = bbox.z0 + bz;
        let need_up_to = (z + r).min(bbox.z1 - 1);
        while next_xy_z <= need_up_to {
            compute_xy_slice(
                next_xy_z,
                edt_pad,
                &mut slice_tmp1,
                &mut ring_tmp2,
                &mut row_nz,
            );
            next_xy_z += 1;
        }

        let pz = bz + 1;
        let pzb = pz * p_ss;
        for by in 0..bh {
            let py = by + 1;
            let pro = pzb + py * pw + 1;
            let mrow = &mask_pad[pro..pro + bw];
            if !mrow.iter().any(|&m| m) {
                edt_pad[pro..pro + bw].fill(0.0);
                continue;
            }
            z_row_acc.fill(0.0);
            let sro = by * bw;
            for (ki, &kw) in k.iter().enumerate() {
                let sz = (z as isize + ki as isize - ri).clamp(0, di_max) as usize;
                if sz < bbox.z0 || sz >= bbox.z1 {
                    continue;
                }
                let src_base = (sz % len) * b_ss + sro;
                let src_row = &ring_tmp2[src_base..src_base + bw];
                for bx in 0..bw {
                    z_row_acc[bx] += src_row[bx] * kw;
                }
            }
            let dst_row = &mut edt_pad[pro..pro + bw];
            for bx in 0..bw {
                dst_row[bx] = if mrow[bx] { z_row_acc[bx] } else { 0.0 };
            }
        }
    }
}

/// Streaming separable 3D isotropic voxel-space Gaussian pre-smoothing on a raw volume
/// using a `(2*r + 1)`-slice 2D ring buffer (low peak memory, NaN-safe via normalized
/// finite-voxel fallback when non-finite voxels are present).
fn gaussian_pre_smooth_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    sigma_vox: f64,
) -> Vec<f64> {
    let n = width * height * depth;
    if !sigma_vox.is_finite() || sigma_vox <= 0.0 || sigma_vox > 128.0 {
        return volume.to_vec();
    }
    let r = (det_ceil(3.0 * sigma_vox) as usize).max(1);
    let len = 2 * r + 1;
    let inv_2s2 = 1.0 / (2.0 * sigma_vox * sigma_vox);
    let mut k = vec![0.0_f64; len];
    let mut sum = 0.0_f64;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-d * d * inv_2s2);
        *slot = w;
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }

    let ss = width * height;
    let ri = r as isize;
    let wi_max = (width - 1) as isize;
    let hi_max = (height - 1) as isize;
    let di_max = (depth - 1) as isize;
    let has_non_finite = volume.iter().any(|v| !v.is_finite());

    let mut out = vec![0.0_f64; n];
    if !has_non_finite {
        let mut slice_tmp1 = vec![0.0_f64; ss];
        let mut ring_tmp2 = vec![0.0_f64; len * ss];
        let fast_x0 = r.min(width);
        let fast_x1 = width.saturating_sub(r).max(fast_x0);

        let compute_xy = |z: usize, tmp1: &mut [f64], ring: &mut [f64]| {
            let zb = z * ss;
            for y in 0..height {
                let src_row = &volume[zb + y * width..zb + (y + 1) * width];
                let dst_row = &mut tmp1[y * width..(y + 1) * width];
                for (x, dst) in dst_row[..fast_x0].iter_mut().enumerate() {
                    let mut acc = 0.0_f64;
                    for (ki, &kw) in k.iter().enumerate() {
                        let sx = (x as isize + ki as isize - ri).clamp(0, wi_max) as usize;
                        acc += src_row[sx] * kw;
                    }
                    *dst = acc;
                }
                for (off_x, dst) in dst_row[fast_x0..fast_x1].iter_mut().enumerate() {
                    let base = fast_x0 + off_x - r;
                    let mut acc = 0.0_f64;
                    for (ki, &kw) in k.iter().enumerate() {
                        acc += src_row[base + ki] * kw;
                    }
                    *dst = acc;
                }
                for (off_x, dst) in dst_row[fast_x1..width].iter_mut().enumerate() {
                    let x = fast_x1 + off_x;
                    let mut acc = 0.0_f64;
                    for (ki, &kw) in k.iter().enumerate() {
                        let sx = (x as isize + ki as isize - ri).clamp(0, wi_max) as usize;
                        acc += src_row[sx] * kw;
                    }
                    *dst = acc;
                }
            }
            let dst_slice = &mut ring[(z % len) * ss..(z % len + 1) * ss];
            dst_slice.fill(0.0);
            for y in 0..height {
                let dst_row = &mut dst_slice[y * width..(y + 1) * width];
                for (ki, &kw) in k.iter().enumerate() {
                    let sy = (y as isize + ki as isize - ri).clamp(0, hi_max) as usize;
                    let src_row = &tmp1[sy * width..(sy + 1) * width];
                    for x in 0..width {
                        dst_row[x] += src_row[x] * kw;
                    }
                }
            }
        };

        if depth <= 1 {
            compute_xy(0, &mut slice_tmp1, &mut ring_tmp2);
            out.copy_from_slice(&ring_tmp2[..ss]);
            return out;
        }

        let mut next_xy_z = 0usize;
        for z in 0..depth {
            let need = (z + r).min(depth - 1);
            while next_xy_z <= need {
                compute_xy(next_xy_z, &mut slice_tmp1, &mut ring_tmp2);
                next_xy_z += 1;
            }
            let out_slice = &mut out[z * ss..(z + 1) * ss];
            for (ki, &kw) in k.iter().enumerate() {
                let sz = (z as isize + ki as isize - ri).clamp(0, di_max) as usize;
                let src_slice = &ring_tmp2[(sz % len) * ss..(sz % len + 1) * ss];
                for i in 0..ss {
                    out_slice[i] += src_slice[i] * kw;
                }
            }
        }
        return out;
    }

    // NaN/Inf-safe normalized convolution fallback
    let mut slice_v = vec![0.0_f64; ss];
    let mut slice_w = vec![0.0_f64; ss];
    let mut ring_v = vec![0.0_f64; len * ss];
    let mut ring_w = vec![0.0_f64; len * ss];

    let compute_xy_nan =
        |z: usize, sv: &mut [f64], sw: &mut [f64], rv: &mut [f64], rw: &mut [f64]| {
            let zb = z * ss;
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let mut av = 0.0_f64;
                    let mut aw = 0.0_f64;
                    for (ki, &kw) in k.iter().enumerate() {
                        let sx = (x as isize + ki as isize - ri).clamp(0, wi_max) as usize;
                        let v = volume[zb + row + sx];
                        if v.is_finite() {
                            av += v * kw;
                            aw += kw;
                        }
                    }
                    sv[row + x] = av;
                    sw[row + x] = aw;
                }
            }
            let dst_v = &mut rv[(z % len) * ss..(z % len + 1) * ss];
            let dst_w = &mut rw[(z % len) * ss..(z % len + 1) * ss];
            dst_v.fill(0.0);
            dst_w.fill(0.0);
            for y in 0..height {
                let dst_row_v = &mut dst_v[y * width..(y + 1) * width];
                let dst_row_w = &mut dst_w[y * width..(y + 1) * width];
                for (ki, &kw) in k.iter().enumerate() {
                    let sy = (y as isize + ki as isize - ri).clamp(0, hi_max) as usize;
                    let sr_v = &sv[sy * width..(sy + 1) * width];
                    let sr_w = &sw[sy * width..(sy + 1) * width];
                    for x in 0..width {
                        dst_row_v[x] += sr_v[x] * kw;
                        dst_row_w[x] += sr_w[x] * kw;
                    }
                }
            }
        };

    let mut next_xy_z = 0usize;
    let mut acc_v = vec![0.0_f64; ss];
    let mut acc_w = vec![0.0_f64; ss];
    for z in 0..depth {
        let need = (z + r).min(depth - 1);
        while next_xy_z <= need {
            compute_xy_nan(
                next_xy_z,
                &mut slice_v,
                &mut slice_w,
                &mut ring_v,
                &mut ring_w,
            );
            next_xy_z += 1;
        }
        acc_v.fill(0.0);
        acc_w.fill(0.0);
        for (ki, &kw) in k.iter().enumerate() {
            let sz = (z as isize + ki as isize - ri).clamp(0, di_max) as usize;
            let src_v = &ring_v[(sz % len) * ss..(sz % len + 1) * ss];
            let src_w = &ring_w[(sz % len) * ss..(sz % len + 1) * ss];
            for i in 0..ss {
                acc_v[i] += src_v[i] * kw;
                acc_w[i] += src_w[i] * kw;
            }
        }
        let zb = z * ss;
        for i in 0..ss {
            out[zb + i] = if volume[zb + i].is_finite() && acc_w[i] > 1e-15 {
                acc_v[i] / acc_w[i]
            } else {
                f64::NAN
            };
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3. 3D Morphological Reconstruction, H-Maxima, Connected Components & Watershed
// ---------------------------------------------------------------------------

const NEIGHBORS_6: [(isize, isize, isize); 6] = [
    (-1, 0, 0),
    (1, 0, 0),
    (0, -1, 0),
    (0, 1, 0),
    (0, 0, -1),
    (0, 0, 1),
];

const NEIGHBORS_26: [(isize, isize, isize); 26] = [
    (-1, -1, -1),
    (0, -1, -1),
    (1, -1, -1),
    (-1, 0, -1),
    (0, 0, -1),
    (1, 0, -1),
    (-1, 1, -1),
    (0, 1, -1),
    (1, 1, -1),
    (-1, -1, 0),
    (0, -1, 0),
    (1, -1, 0),
    (-1, 0, 0),
    (1, 0, 0),
    (-1, 1, 0),
    (0, 1, 0),
    (1, 1, 0),
    (-1, -1, 1),
    (0, -1, 1),
    (1, -1, 1),
    (-1, 0, 1),
    (0, 0, 1),
    (1, 0, 1),
    (-1, 1, 1),
    (0, 1, 1),
    (1, 1, 1),
];

#[inline]
fn linear_offsets_26(width: usize, slice_stride: usize) -> [isize; 26] {
    let wi = width as isize;
    let si = slice_stride as isize;
    let mut offs = [0isize; 26];
    for (i, &(dx, dy, dz)) in NEIGHBORS_26.iter().enumerate() {
        offs[i] = dz * si + dy * wi + dx;
    }
    offs
}

#[inline]
fn linear_offsets_6(width: usize, slice_stride: usize) -> [isize; 6] {
    let wi = width as isize;
    let si = slice_stride as isize;
    let mut offs = [0isize; 6];
    for (i, &(dx, dy, dz)) in NEIGHBORS_6.iter().enumerate() {
        offs[i] = dz * si + dy * wi + dx;
    }
    offs
}

/// Exact 26-connected 3D morphological reconstruction by dilation of `marker <= mask`
/// using Vincent (1993) hybrid raster + FIFO propagation with interior offset fast paths
/// and zero-floor / floor-value skipping.
pub fn morphological_reconstruction_dilation_3d(
    marker: &[f64],
    mask: &[f64],
    width: usize,
    height: usize,
    depth: usize,
) -> EngineResult<Vec<f64>> {
    let n = validate_dims_3d(width, height, depth, marker.len())?;
    if mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: mask.len().to_string(),
        });
    }

    let mut rec: Vec<f64> = Vec::with_capacity(n);
    let mut min_m = f64::INFINITY;
    let mut max_m = f64::NEG_INFINITY;
    let mut min_rec = f64::INFINITY;
    for (&mk, &ms) in marker.iter().zip(mask.iter()) {
        let r = mk.min(ms);
        rec.push(r);
        if ms.is_finite() {
            if ms < min_m {
                min_m = ms;
            }
            if ms > max_m {
                max_m = ms;
            }
        }
        if r.is_finite() && r < min_rec {
            min_rec = r;
        }
    }

    let span = if min_m.is_finite() && max_m.is_finite() {
        (max_m - min_m).max(0.0)
    } else {
        0.0
    };
    let recon_eps = (span * 1e-12).min(1e-12);
    // Floor optimization: when every rec >= min_m, any voxel with mask == min_m is already
    // permanently at its ceiling (rec == min_m) and can neither grow nor raise any neighbor.
    let can_skip_floor = min_m.is_finite() && min_rec.is_finite() && min_rec >= min_m;

    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let offs = linear_offsets_26(width, slice_stride);
    let fwd_offs = &offs[..13];
    let bwd_offs = &offs[13..];

    // 1. Forward raster pass over the 13 causal 26-neighbors
    for z in 0..depth {
        let zb = z * slice_stride;
        let z_inner = z > 0 && z + 1 < depth;
        for y in 0..height {
            let yb = zb + y * width;
            let zy_inner = z_inner && y > 0 && y + 1 < height;
            for x in 0..width {
                let idx = yb + x;
                let mv = mask[idx];
                if can_skip_floor && mv <= min_m {
                    continue;
                }
                let mut best = rec[idx];
                if zy_inner && x > 0 && x + 1 < width {
                    for &off in fwd_offs {
                        let nv = rec[idx.wrapping_add_signed(off)];
                        if nv > best {
                            best = nv;
                        }
                    }
                } else {
                    for &(dx, dy, dz) in &NEIGHBORS_26[..13] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        let nz = z as isize + dz;
                        if nx >= 0 && ny >= 0 && nz >= 0 && nx < wi && ny < hi && nz < di {
                            let nidx = (nz as usize) * slice_stride
                                + (ny as usize) * width
                                + (nx as usize);
                            if rec[nidx] > best {
                                best = rec[nidx];
                            }
                        }
                    }
                }
                rec[idx] = best.min(mv);
            }
        }
    }

    // 2. Backward raster pass over the 13 anti-causal 26-neighbors + FIFO seeding
    let mut fifo = VecDeque::new();
    let mut in_queue = vec![false; n];
    for z in (0..depth).rev() {
        let zb = z * slice_stride;
        let z_inner = z > 0 && z + 1 < depth;
        for y in (0..height).rev() {
            let yb = zb + y * width;
            let zy_inner = z_inner && y > 0 && y + 1 < height;
            for x in (0..width).rev() {
                let idx = yb + x;
                let mv = mask[idx];
                if can_skip_floor && mv <= min_m {
                    continue;
                }
                let mut best = rec[idx];
                if zy_inner && x > 0 && x + 1 < width {
                    for &off in bwd_offs {
                        let nv = rec[idx.wrapping_add_signed(off)];
                        if nv > best {
                            best = nv;
                        }
                    }
                    let val = best.min(mv);
                    rec[idx] = val;
                    if can_skip_floor && val <= min_m {
                        continue;
                    }
                    for &off in bwd_offs {
                        let nidx = idx.wrapping_add_signed(off);
                        if rec[nidx] + recon_eps < val && rec[nidx] + recon_eps < mask[nidx] {
                            if !in_queue[idx] {
                                in_queue[idx] = true;
                                fifo.push_back(idx);
                            }
                            break;
                        }
                    }
                } else {
                    for &(dx, dy, dz) in &NEIGHBORS_26[13..] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        let nz = z as isize + dz;
                        if nx >= 0 && ny >= 0 && nz >= 0 && nx < wi && ny < hi && nz < di {
                            let nidx = (nz as usize) * slice_stride
                                + (ny as usize) * width
                                + (nx as usize);
                            if rec[nidx] > best {
                                best = rec[nidx];
                            }
                        }
                    }
                    let val = best.min(mv);
                    rec[idx] = val;
                    if can_skip_floor && val <= min_m {
                        continue;
                    }
                    for &(dx, dy, dz) in &NEIGHBORS_26[13..] {
                        let nx = x as isize + dx;
                        let ny = y as isize + dy;
                        let nz = z as isize + dz;
                        if nx >= 0 && ny >= 0 && nz >= 0 && nx < wi && ny < hi && nz < di {
                            let nidx = (nz as usize) * slice_stride
                                + (ny as usize) * width
                                + (nx as usize);
                            if rec[nidx] + recon_eps < val && rec[nidx] + recon_eps < mask[nidx] {
                                if !in_queue[idx] {
                                    in_queue[idx] = true;
                                    fifo.push_back(idx);
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. FIFO propagation to exact convergence
    while let Some(cur) = fifo.pop_front() {
        in_queue[cur] = false;
        let val = rec[cur];
        let z = cur / slice_stride;
        let rem = cur % slice_stride;
        let y = rem / width;
        let x = rem % width;
        if x > 0 && x + 1 < width && y > 0 && y + 1 < height && z > 0 && z + 1 < depth {
            for &off in &offs {
                let nidx = cur.wrapping_add_signed(off);
                let nm = mask[nidx];
                if can_skip_floor && nm <= min_m {
                    continue;
                }
                if rec[nidx] + recon_eps < val && rec[nidx] + recon_eps < nm {
                    rec[nidx] = val.min(nm);
                    if !in_queue[nidx] {
                        in_queue[nidx] = true;
                        fifo.push_back(nidx);
                    }
                }
            }
        } else {
            for &(dx, dy, dz) in &NEIGHBORS_26 {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                let nz = z as isize + dz;
                if nx >= 0 && ny >= 0 && nz >= 0 && nx < wi && ny < hi && nz < di {
                    let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                    let nm = mask[nidx];
                    if can_skip_floor && nm <= min_m {
                        continue;
                    }
                    if rec[nidx] + recon_eps < val && rec[nidx] + recon_eps < nm {
                        rec[nidx] = val.min(nm);
                        if !in_queue[nidx] {
                            in_queue[nidx] = true;
                            fifo.push_back(nidx);
                        }
                    }
                }
            }
        }
    }

    Ok(rec)
}

/// Local scratch workspace reused across 26-connected foreground components during
/// per-component H-maxima + watershed processing (fits in L2/L3 cache, zero per-component allocs).
struct LocalCompScratch {
    edt: Vec<f64>,
    rec: Vec<f64>,
    mask: Vec<bool>,
    in_q: Vec<bool>,
    seed: Vec<bool>,
    labels: Vec<u32>,
    sub_cc: Vec<u32>,
    fifo: VecDeque<usize>,
    comp_buf: Vec<usize>,
    seed_indices: Vec<usize>,
}

impl LocalCompScratch {
    fn new() -> Self {
        Self {
            edt: Vec::new(),
            rec: Vec::new(),
            mask: Vec::new(),
            in_q: Vec::new(),
            seed: Vec::new(),
            labels: Vec::new(),
            sub_cc: Vec::new(),
            fifo: VecDeque::new(),
            comp_buf: Vec::new(),
            seed_indices: Vec::new(),
        }
    }
}

/// Exact 26-connected H-maxima on a single 26-connected foreground component's 1-voxel padded
/// local bounding box `(lw, lh, ld)`.
///
/// `touch_vol_border = [min_x_at_0, max_x_at_w, min_y_at_0, max_y_at_h, min_z_at_0, max_z_at_d]`
/// marks which outer faces of the local box lie outside the true 3D volume (those shell voxels
/// are set to `f64::NAN` during regional-maxima BFS; real in-volume shell voxels remain `0.0`).
#[allow(clippy::too_many_arguments)]
fn h_maxima_3d_local_component(
    sc: &mut LocalCompScratch,
    lw: usize,
    lh: usize,
    ld: usize,
    h: f64,
    recon_eps: f64,
    touch_vol_border: [bool; 6],
) {
    let ln = lw * lh * ld;
    let l_ss = lw * lh;
    let cw = lw - 2;
    let ch = lh - 2;
    let cd = ld - 2;

    sc.rec.clear();
    sc.rec.resize(ln, 0.0);
    sc.in_q.clear();
    sc.in_q.resize(ln, false);
    sc.seed.clear();
    sc.seed.resize(ln, false);
    sc.seed_indices.clear();
    sc.fifo.clear();

    for lz in 1..=cd {
        let lzb = lz * l_ss;
        for ly in 1..=ch {
            let row = lzb + ly * lw;
            for lx in 1..=cw {
                let idx = row + lx;
                let v = sc.edt[idx];
                if v > h {
                    sc.rec[idx] = v - h;
                }
            }
        }
    }

    let offs = linear_offsets_26(lw, l_ss);
    let fwd_offs = &offs[..13];
    let bwd_offs = &offs[13..];

    // 1. Forward raster pass on foreground voxels only
    for lz in 1..=cd {
        let lzb = lz * l_ss;
        for ly in 1..=ch {
            let row = lzb + ly * lw;
            for lx in 1..=cw {
                let idx = row + lx;
                let mv = sc.edt[idx];
                if mv <= 0.0 {
                    continue;
                }
                let mut best = sc.rec[idx];
                for &off in fwd_offs {
                    let nv = sc.rec[idx.wrapping_add_signed(off)];
                    if nv > best {
                        best = nv;
                    }
                }
                sc.rec[idx] = best.min(mv);
            }
        }
    }

    // 2. Backward raster pass + FIFO seeding
    for lz in (1..=cd).rev() {
        let lzb = lz * l_ss;
        for ly in (1..=ch).rev() {
            let row = lzb + ly * lw;
            for lx in (1..=cw).rev() {
                let idx = row + lx;
                let mv = sc.edt[idx];
                if mv <= 0.0 {
                    continue;
                }
                let mut best = sc.rec[idx];
                for &off in bwd_offs {
                    let nv = sc.rec[idx.wrapping_add_signed(off)];
                    if nv > best {
                        best = nv;
                    }
                }
                let val = best.min(mv);
                sc.rec[idx] = val;
                if val <= 0.0 {
                    continue;
                }
                for &off in bwd_offs {
                    let nidx = idx.wrapping_add_signed(off);
                    let nm = sc.edt[nidx];
                    if nm > 0.0 && sc.rec[nidx] + recon_eps < val && sc.rec[nidx] + recon_eps < nm {
                        if !sc.in_q[idx] {
                            sc.in_q[idx] = true;
                            sc.fifo.push_back(idx);
                        }
                        break;
                    }
                }
            }
        }
    }

    // 3. FIFO propagation to exact convergence
    while let Some(cur) = sc.fifo.pop_front() {
        sc.in_q[cur] = false;
        let val = sc.rec[cur];
        for &off in &offs {
            let nidx = cur.wrapping_add_signed(off);
            let nm = sc.edt[nidx];
            if nm > 0.0 && sc.rec[nidx] + recon_eps < val && sc.rec[nidx] + recon_eps < nm {
                sc.rec[nidx] = val.min(nm);
                if !sc.in_q[nidx] {
                    sc.in_q[nidx] = true;
                    sc.fifo.push_back(nidx);
                }
            }
        }
    }

    // 4. Regional maxima BFS: reuse `sc.in_q` (all-false) as `visited`.
    // Mark entire outer shell visited=true; set ONLY truly out-of-volume faces/edges/corners to
    // NaN so real in-volume 0.0 background neighbors still trigger `lower = true` while
    // out-of-volume neighbors on border edges/corners never leak 0.0 into 26-neighbor checks.
    let [tx0, tx1, ty0, ty1, tz0, tz1] = touch_vol_border;
    for lz in 0..ld {
        let lzb = lz * l_ss;
        if lz == 0 || lz == ld - 1 {
            sc.in_q[lzb..lzb + l_ss].fill(true);
            if (lz == 0 && tz0) || (lz == ld - 1 && tz1) {
                sc.rec[lzb..lzb + l_ss].fill(f64::NAN);
            }
        }
        sc.in_q[lzb..lzb + lw].fill(true);
        if ty0 {
            sc.rec[lzb..lzb + lw].fill(f64::NAN);
        }
        let last_row = lzb + (lh - 1) * lw;
        sc.in_q[last_row..last_row + lw].fill(true);
        if ty1 {
            sc.rec[last_row..last_row + lw].fill(f64::NAN);
        }
        for ly in 0..lh {
            let r0 = lzb + ly * lw;
            sc.in_q[r0] = true;
            if tx0 {
                sc.rec[r0] = f64::NAN;
            }
            sc.in_q[r0 + lw - 1] = true;
            if tx1 {
                sc.rec[r0 + lw - 1] = f64::NAN;
            }
        }
    }

    let plateau_tol = (h * 1e-6).min(1e-9);
    let mut near_zero_exists = false;
    for lz in 1..=cd {
        let lzb = lz * l_ss;
        for ly in 1..=ch {
            let row = lzb + ly * lw;
            for lx in 1..=cw {
                let v = sc.rec[row + lx];
                if v > 0.0 && v <= plateau_tol {
                    near_zero_exists = true;
                    break;
                }
            }
            if near_zero_exists {
                break;
            }
        }
        if near_zero_exists {
            break;
        }
    }

    sc.fifo.clear();
    if near_zero_exists {
        // Flood from every real in-volume 0.0 voxel (including in-volume shell faces)
        for idx in 0..ln {
            if sc.rec[idx] == 0.0 {
                sc.in_q[idx] = true;
                sc.fifo.push_back(idx);
            }
        }
        while let Some(cur) = sc.fifo.pop_front() {
            for &off in &offs {
                let nidx = cur.wrapping_add_signed(off);
                if nidx < ln && !sc.in_q[nidx] && sc.rec[nidx] <= plateau_tol {
                    sc.in_q[nidx] = true;
                    sc.fifo.push_back(nidx);
                }
            }
        }
    }

    for lz in 1..=cd {
        let lzb = lz * l_ss;
        for ly in 1..=ch {
            let row = lzb + ly * lw;
            for lx in 1..=cw {
                let idx = row + lx;
                if sc.in_q[idx] {
                    continue;
                }
                let val = sc.rec[idx];
                if val <= 0.0 {
                    continue;
                }
                sc.in_q[idx] = true;
                sc.fifo.push_back(idx);
                sc.comp_buf.clear();
                let mut higher = false;
                let mut lower = false;
                let hi_thresh = val + plateau_tol;
                let lo_thresh = val - plateau_tol;

                while let Some(cur) = sc.fifo.pop_front() {
                    sc.comp_buf.push(cur);
                    for &off in &offs {
                        let nidx = cur.wrapping_add_signed(off);
                        let nv = sc.rec[nidx];
                        if nv > hi_thresh {
                            higher = true;
                        } else if nv < lo_thresh {
                            lower = true;
                        } else if !sc.in_q[nidx] {
                            sc.in_q[nidx] = true;
                            sc.fifo.push_back(nidx);
                        }
                    }
                }
                if !higher && lower {
                    for &c in &sc.comp_buf {
                        if sc.mask[c] {
                            sc.seed[c] = true;
                            sc.seed_indices.push(c);
                        }
                    }
                }
            }
        }
    }
}

/// 3D H-maxima suppression: returns boolean mask of 26-connected regional maxima of `volume`
/// with prominence `>= h`.
pub fn h_maxima_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    h: f64,
) -> EngineResult<Vec<bool>> {
    let n = validate_dims_3d(width, height, depth, volume.len())?;
    if !h.is_finite() || h <= 0.0 {
        return Ok(vec![false; n]);
    }

    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut all_finite = true;
    for &v in volume {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        } else {
            all_finite = false;
        }
    }

    if all_finite && min_v.is_finite() && max_v.is_finite() && (max_v - min_v) <= h {
        return Ok(vec![false; n]);
    }

    let floor_active = all_finite && min_v.is_finite() && max_v.is_finite() && (max_v - min_v) > h;
    let marker: Vec<f64> = if floor_active {
        volume.iter().map(|&v| (v - h).max(min_v)).collect()
    } else {
        volume.iter().map(|&v| v - h).collect()
    };
    let recon = morphological_reconstruction_dilation_3d(&marker, volume, width, height, depth)?;

    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let offs = linear_offsets_26(width, slice_stride);

    let mut visited = vec![false; n];
    let mut is_hmax = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let plateau_tol = (h * 1e-6).min(1e-9);

    // If floor_active, check whether any voxel lies in (min_v, min_v + plateau_tol];
    // if none do (the common case), all min_v voxels can be skipped in O(1).
    let skip_min_v = floor_active && !recon.iter().any(|&v| v > min_v && v <= min_v + plateau_tol);

    for idx in 0..n {
        if visited[idx] {
            continue;
        }
        let val = recon[idx];
        if skip_min_v && val == min_v {
            continue;
        }
        visited[idx] = true;
        queue.push_back(idx);
        comp.clear();
        let mut higher = false;
        let mut lower = false;
        let hi_thresh = val + plateau_tol;
        let lo_thresh = val - plateau_tol;

        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            let z = cur / slice_stride;
            let rem = cur % slice_stride;
            let y = rem / width;
            let x = rem % width;
            if x > 0 && x + 1 < width && y > 0 && y + 1 < height && z > 0 && z + 1 < depth {
                for &off in &offs {
                    let nidx = cur.wrapping_add_signed(off);
                    let nv = recon[nidx];
                    if nv > hi_thresh {
                        higher = true;
                    } else if nv < lo_thresh {
                        lower = true;
                    } else if !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            } else {
                for &(dx, dy, dz) in &NEIGHBORS_26 {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    let nz = z as isize + dz;
                    if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
                        continue;
                    }
                    let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                    let nv = recon[nidx];
                    if nv > hi_thresh {
                        higher = true;
                    } else if nv < lo_thresh {
                        lower = true;
                    } else if !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            }
        }
        if !higher && lower {
            for &c in &comp {
                is_hmax[c] = true;
            }
        }
    }

    Ok(is_hmax)
}

/// Deterministic 6- or 26-connected 3D component labeling (`0` = background, `1..=K` = objects).
pub fn connected_components_3d(
    mask: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    connectivity: Connectivity3d,
) -> EngineResult<(Vec<u32>, u32)> {
    let n = validate_dims_3d(width, height, depth, mask.len())?;
    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let offs6 = linear_offsets_6(width, slice_stride);
    let offs26 = linear_offsets_26(width, slice_stride);
    let (neighbors, offs): (&[(isize, isize, isize)], &[isize]) = match connectivity {
        Connectivity3d::Six => (&NEIGHBORS_6, &offs6),
        Connectivity3d::TwentySix => (&NEIGHBORS_26, &offs26),
    };

    let mut labels = vec![0u32; n];
    let mut next_id = 0u32;
    let mut queue = VecDeque::new();

    for idx in 0..n {
        if !mask[idx] || labels[idx] != 0 {
            continue;
        }
        next_id += 1;
        labels[idx] = next_id;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            let z = cur / slice_stride;
            let rem = cur % slice_stride;
            let y = rem / width;
            let x = rem % width;
            if x > 0 && x + 1 < width && y > 0 && y + 1 < height && z > 0 && z + 1 < depth {
                for &off in offs {
                    let nidx = cur.wrapping_add_signed(off);
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_id;
                        queue.push_back(nidx);
                    }
                }
            } else {
                for &(dx, dy, dz) in neighbors {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    let nz = z as isize + dz;
                    if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
                        continue;
                    }
                    let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_id;
                        queue.push_back(nidx);
                    }
                }
            }
        }
    }

    Ok((labels, next_id))
}

/// Sentinel-padded 3D connected components on `mask_pad` (1-voxel false shell => zero bounds checks).
fn connected_components_3d_padded(
    mask_pad: &[bool],
    pw: usize,
    ph: usize,
    pd: usize,
    connectivity: Connectivity3d,
) -> (Vec<u32>, u32) {
    let pn = pw * ph * pd;
    let p_ss = pw * ph;
    let bw = pw - 2;
    let bh = ph - 2;
    let bd = pd - 2;
    let offs6 = linear_offsets_6(pw, p_ss);
    let offs26 = linear_offsets_26(pw, p_ss);
    let offs: &[isize] = match connectivity {
        Connectivity3d::Six => &offs6,
        Connectivity3d::TwentySix => &offs26,
    };

    let mut labels = vec![0u32; pn];
    let mut next_id = 0u32;
    let mut queue = VecDeque::new();

    for pz in 1..=bd {
        let pzb = pz * p_ss;
        for py in 1..=bh {
            let row = pzb + py * pw;
            for px in 1..=bw {
                let idx = row + px;
                if !mask_pad[idx] || labels[idx] != 0 {
                    continue;
                }
                next_id += 1;
                labels[idx] = next_id;
                queue.push_back(idx);
                while let Some(cur) = queue.pop_front() {
                    for &off in offs {
                        let nidx = cur.wrapping_add_signed(off);
                        if mask_pad[nidx] && labels[nidx] == 0 {
                            labels[nidx] = next_id;
                            queue.push_back(nidx);
                        }
                    }
                }
            }
        }
    }

    (labels, next_id)
}

/// Compact 16-byte min-heap entry for 3D watershed when `pn <= u32::MAX`.
/// Label is read directly from `labels[idx]` (eliminating 4+4 bytes of padding).
#[derive(Clone, Copy, Debug)]
struct WsEntryCompact {
    elevation: f64,
    age: u32,
    idx: u32,
}

/// 64-bit fallback entry for gigantic volumes with `n > u32::MAX`.
#[derive(Clone, Copy, Debug)]
struct WsEntryWide {
    elevation: f64,
    age: u64,
    idx: usize,
}

/// Cache-friendly 4-ary min-heap for deterministic 3D watershed.
/// Because every pushed entry has a strictly unique `age`, heap pop order is 100% unique
/// and bit-identical to `std::collections::BinaryHeap` while halving cache misses on sift-down.
struct FourAryMinHeap<T> {
    data: Vec<T>,
}

impl<T: Copy> FourAryMinHeap<T> {
    fn with_capacity(cap: usize) -> Self {
        Self {
            data: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn push<F: Fn(&T, &T) -> bool>(&mut self, item: T, lt: F) {
        let mut idx = self.data.len();
        self.data.push(item);
        while idx > 0 {
            let parent = (idx - 1) >> 2;
            if lt(&item, &self.data[parent]) {
                self.data[idx] = self.data[parent];
                idx = parent;
            } else {
                break;
            }
        }
        self.data[idx] = item;
    }

    #[inline]
    fn pop<F: Fn(&T, &T) -> bool>(&mut self, lt: F) -> Option<T> {
        let len = self.data.len();
        if len == 0 {
            return None;
        }
        let top = self.data[0];
        let last = self.data.pop().unwrap();
        let new_len = len - 1;
        if new_len > 0 {
            let mut idx = 0usize;
            loop {
                let first_child = (idx << 2) + 1;
                if first_child >= new_len {
                    break;
                }
                let mut best = first_child;
                let last_child = (first_child + 4).min(new_len);
                let mut c = first_child + 1;
                while c < last_child {
                    if lt(&self.data[c], &self.data[best]) {
                        best = c;
                    }
                    c += 1;
                }
                if lt(&self.data[best], &last) {
                    self.data[idx] = self.data[best];
                    idx = best;
                } else {
                    break;
                }
            }
            self.data[idx] = last;
        }
        Some(top)
    }
}

#[inline(always)]
fn ws_compact_lt_min_elev(a: &WsEntryCompact, b: &WsEntryCompact) -> bool {
    match a.elevation.total_cmp(&b.elevation) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => (a.age, a.idx) < (b.age, b.idx),
    }
}

#[inline(always)]
fn ws_compact_lt_max_edt(a: &WsEntryCompact, b: &WsEntryCompact) -> bool {
    // Larger EDT == smaller (-EDT) under total_cmp
    match b.elevation.total_cmp(&a.elevation) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => (a.age, a.idx) < (b.age, b.idx),
    }
}

#[inline(always)]
fn ws_wide_lt_min_elev(a: &WsEntryWide, b: &WsEntryWide) -> bool {
    match a.elevation.total_cmp(&b.elevation) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => (a.age, a.idx) < (b.age, b.idx),
    }
}

#[inline(always)]
fn ws_wide_lt_max_edt(a: &WsEntryWide, b: &WsEntryWide) -> bool {
    match b.elevation.total_cmp(&a.elevation) {
        Ordering::Less => true,
        Ordering::Greater => false,
        Ordering::Equal => (a.age, a.idx) < (b.age, b.idx),
    }
}

/// Deterministic 3D Meyer priority-queue marker-controlled watershed on `elevation`,
/// restricted to `mask`, returning `u32` instance labels (`0` = background).
#[allow(clippy::too_many_arguments)]
pub fn watershed_3d(
    elevation: &[f64],
    markers: &[u32],
    mask: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    connectivity: Connectivity3d,
) -> EngineResult<Vec<u32>> {
    let n = validate_dims_3d(width, height, depth, elevation.len())?;
    if markers.len() != n || mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: format!("markers={}, mask={}", markers.len(), mask.len()),
        });
    }

    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let offs6 = linear_offsets_6(width, slice_stride);
    let offs26 = linear_offsets_26(width, slice_stride);
    let (neighbors, offs): (&[(isize, isize, isize)], &[isize]) = match connectivity {
        Connectivity3d::Six => (&NEIGHBORS_6, &offs6),
        Connectivity3d::TwentySix => (&NEIGHBORS_26, &offs26),
    };

    // labels[i] == 0 means unclaimed; labels[i] > 0 means claimed/queued (eliminates `queued: Vec<bool>`).
    let mut labels = vec![0u32; n];

    if n <= u32::MAX as usize {
        let mut heap: FourAryMinHeap<WsEntryCompact> = FourAryMinHeap::with_capacity(4096);
        let mut age: u32 = 0;
        for i in 0..n {
            let mk = markers[i];
            if mk > 0 && mask[i] {
                labels[i] = mk;
                heap.push(
                    WsEntryCompact {
                        elevation: elevation[i],
                        age,
                        idx: i as u32,
                    },
                    ws_compact_lt_min_elev,
                );
                age += 1;
            }
        }
        while let Some(cur) = heap.pop(ws_compact_lt_min_elev) {
            let cidx = cur.idx as usize;
            let cur_lbl = labels[cidx];
            let z = cidx / slice_stride;
            let rem = cidx % slice_stride;
            let y = rem / width;
            let x = rem % width;
            if x > 0 && x + 1 < width && y > 0 && y + 1 < height && z > 0 && z + 1 < depth {
                for &off in offs {
                    let nidx = cidx.wrapping_add_signed(off);
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = cur_lbl;
                        heap.push(
                            WsEntryCompact {
                                elevation: elevation[nidx],
                                age,
                                idx: nidx as u32,
                            },
                            ws_compact_lt_min_elev,
                        );
                        age += 1;
                    }
                }
            } else {
                for &(dx, dy, dz) in neighbors {
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    let nz = z as isize + dz;
                    if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
                        continue;
                    }
                    let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = cur_lbl;
                        heap.push(
                            WsEntryCompact {
                                elevation: elevation[nidx],
                                age,
                                idx: nidx as u32,
                            },
                            ws_compact_lt_min_elev,
                        );
                        age += 1;
                    }
                }
            }
        }
    } else {
        let mut heap: FourAryMinHeap<WsEntryWide> = FourAryMinHeap::with_capacity(4096);
        let mut age: u64 = 0;
        for i in 0..n {
            let mk = markers[i];
            if mk > 0 && mask[i] {
                labels[i] = mk;
                heap.push(
                    WsEntryWide {
                        elevation: elevation[i],
                        age,
                        idx: i,
                    },
                    ws_wide_lt_min_elev,
                );
                age += 1;
            }
        }
        while let Some(cur) = heap.pop(ws_wide_lt_min_elev) {
            let cur_lbl = labels[cur.idx];
            let z = cur.idx / slice_stride;
            let rem = cur.idx % slice_stride;
            let y = rem / width;
            let x = rem % width;
            for &(dx, dy, dz) in neighbors {
                let nx = x as isize + dx;
                let ny = y as isize + dy;
                let nz = z as isize + dz;
                if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
                    continue;
                }
                let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                if mask[nidx] && labels[nidx] == 0 {
                    labels[nidx] = cur_lbl;
                    heap.push(
                        WsEntryWide {
                            elevation: elevation[nidx],
                            age,
                            idx: nidx,
                        },
                        ws_wide_lt_min_elev,
                    );
                    age += 1;
                }
            }
        }
    }

    Ok(labels)
}

/// Sentinel-padded in-place 3D watershed directly on positive `edt_pad` (highest EDT popped first,
/// bit-exact with `-edt_pad` min-heap).
///
/// `labels_pad` is initialized with `u32::MAX` for all background & 1-voxel sentinel-shell voxels,
/// `0` for unclaimed foreground voxels, and `1..=M` for seed marker voxels. Each neighbor check is
/// a SINGLE load (`labels_pad[nidx] == 0`) with ZERO div/mod and ZERO bounds checks!
fn watershed_3d_padded_max_edt(
    edt_pad: &[f64],
    labels_pad: &mut [u32],
    seed_indices: &[usize],
    pw: usize,
    ph: usize,
    connectivity: Connectivity3d,
) {
    let pn = labels_pad.len();
    let p_ss = pw * ph;
    let offs6 = linear_offsets_6(pw, p_ss);
    let offs26 = linear_offsets_26(pw, p_ss);
    let offs: &[isize] = match connectivity {
        Connectivity3d::Six => &offs6,
        Connectivity3d::TwentySix => &offs26,
    };

    if pn <= u32::MAX as usize {
        let mut heap: FourAryMinHeap<WsEntryCompact> =
            FourAryMinHeap::with_capacity(seed_indices.len().max(4096));
        let mut age: u32 = 0;
        for &idx in seed_indices {
            heap.push(
                WsEntryCompact {
                    elevation: edt_pad[idx],
                    age,
                    idx: idx as u32,
                },
                ws_compact_lt_max_edt,
            );
            age += 1;
        }
        while let Some(cur) = heap.pop(ws_compact_lt_max_edt) {
            let cidx = cur.idx as usize;
            let cur_lbl = labels_pad[cidx];
            for &off in offs {
                let nidx = cidx.wrapping_add_signed(off);
                if labels_pad[nidx] == 0 {
                    labels_pad[nidx] = cur_lbl;
                    heap.push(
                        WsEntryCompact {
                            elevation: edt_pad[nidx],
                            age,
                            idx: nidx as u32,
                        },
                        ws_compact_lt_max_edt,
                    );
                    age += 1;
                }
            }
        }
    } else {
        let mut heap: FourAryMinHeap<WsEntryWide> =
            FourAryMinHeap::with_capacity(seed_indices.len().max(4096));
        let mut age: u64 = 0;
        for &idx in seed_indices {
            heap.push(
                WsEntryWide {
                    elevation: edt_pad[idx],
                    age,
                    idx,
                },
                ws_wide_lt_max_edt,
            );
            age += 1;
        }
        while let Some(cur) = heap.pop(ws_wide_lt_max_edt) {
            let cur_lbl = labels_pad[cur.idx];
            for &off in offs {
                let nidx = cur.idx.wrapping_add_signed(off);
                if labels_pad[nidx] == 0 {
                    labels_pad[nidx] = cur_lbl;
                    heap.push(
                        WsEntryWide {
                            elevation: edt_pad[nidx],
                            age,
                            idx: nidx,
                        },
                        ws_wide_lt_max_edt,
                    );
                    age += 1;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Calibrated 13-Direction Anisotropic Cauchy–Crofton Surface Area Weights
// ---------------------------------------------------------------------------

const CROFTON_DIRS_13: [(isize, isize, isize); 13] = [
    // 3 axis-aligned directions
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    // 6 face-diagonal directions
    (1, 1, 0),
    (1, -1, 0),
    (1, 0, 1),
    (1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
    // 4 space-diagonal directions
    (1, 1, 1),
    (1, -1, 1),
    (1, 1, -1),
    (1, -1, -1),
];

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    det_sqrt(dot3(a, a))
}

#[inline]
fn normalize3(a: [f64; 3]) -> [f64; 3] {
    let n = norm3(a);
    [a[0] / n, a[1] / n, a[2] / n]
}

/// Sutherland–Hodgman clipping of a 2D convex polygon against half-plane `a * x + b * y + c <= 0`.
fn clip_polygon_halfplane(poly: &[[f64; 2]], a: f64, b: f64, c: f64) -> Vec<[f64; 2]> {
    if poly.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(poly.len() + 2);
    let m = poly.len();
    for i in 0..m {
        let p1 = poly[i];
        let p2 = poly[(i + 1) % m];
        let v1 = a * p1[0] + b * p1[1] + c;
        let v2 = a * p2[0] + b * p2[1] + c;
        let in1 = v1 <= 1e-13;
        let in2 = v2 <= 1e-13;
        if in1 && in2 {
            out.push(p2);
        } else if in1 && !in2 {
            let denom = v1 - v2;
            if det_fabs(denom) > 1e-18 {
                let t = v1 / denom;
                out.push([p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])]);
            }
        } else if !in1 && in2 {
            let denom = v1 - v2;
            if det_fabs(denom) > 1e-18 {
                let t = v1 / denom;
                out.push([p1[0] + t * (p2[0] - p1[0]), p1[1] + t * (p2[1] - p1[1])]);
            }
            out.push(p2);
        }
    }
    out
}

/// Compute exact hemispherical Voronoi solid-angle weights `w_k` (summing to `1.0`) for the 13
/// discrete lattice directions on an anisotropic grid `(dx, dy, dz)` via gnomonic tangent-plane
/// clipping and Van Oosterom–Strackee spherical triangle solid angles.
pub fn crofton_13_weights(voxel_size_um: [f64; 3]) -> EngineResult<[f64; 13]> {
    validate_voxel_spacing(voxel_size_um)?;
    let [dx, dy, dz] = voxel_size_um;

    let mut dirs = [[0.0_f64; 3]; 26];
    for (k, &(ax, ay, az)) in CROFTON_DIRS_13.iter().enumerate() {
        let u = normalize3([(ax as f64) * dx, (ay as f64) * dy, (az as f64) * dz]);
        dirs[k] = u;
        dirs[k + 13] = [-u[0], -u[1], -u[2]];
    }

    let mut omegas = [0.0_f64; 13];
    let mut sum_omega = NeumaierSum::new();

    for k in 0..13 {
        let uk = dirs[k];
        let helper = if det_fabs(uk[0]) < 0.9 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 1.0, 0.0]
        };
        let e1 = normalize3(cross3(helper, uk));
        let e2 = cross3(uk, e1);

        // Every Voronoi cell of the 26 directions (which always include ±ex, ±ey, ±ez)
        // satisfies v·u_k >= max(|vx|, |vy|, |vz|) >= 1/sqrt(3), so tan(theta) <= sqrt(2) < 2.0.
        let r_bound = 2.0;
        let mut poly = vec![
            [-r_bound, -r_bound],
            [r_bound, -r_bound],
            [r_bound, r_bound],
            [-r_bound, r_bound],
        ];

        for (j, &uj) in dirs.iter().enumerate() {
            if j == k {
                continue;
            }
            let n_vec = [uj[0] - uk[0], uj[1] - uk[1], uj[2] - uk[2]];
            let a = dot3(n_vec, e1);
            let b = dot3(n_vec, e2);
            let c = dot3(n_vec, uk);
            poly = clip_polygon_halfplane(&poly, a, b, c);
            if poly.is_empty() {
                break;
            }
        }

        let mut omega = 0.0_f64;
        if poly.len() >= 3 {
            let verts: Vec<[f64; 3]> = poly
                .iter()
                .map(|&[px, py]| {
                    normalize3([
                        px * e1[0] + py * e2[0] + uk[0],
                        px * e1[1] + py * e2[1] + uk[1],
                        px * e1[2] + py * e2[2] + uk[2],
                    ])
                })
                .collect();
            let nv = verts.len();
            for i in 0..nv {
                let va = verts[i];
                let vb = verts[(i + 1) % nv];
                let num = dot3(uk, cross3(va, vb));
                let den = 1.0 + dot3(uk, va) + dot3(va, vb) + dot3(vb, uk);
                omega += det_fabs(2.0 * det_atan2(num, den));
            }
        }
        omegas[k] = omega;
        sum_omega.add(omega);
    }

    let total = sum_omega.total();
    if total <= 0.0 || !total.is_finite() {
        return Err(EngineError::NumericalError(
            "Crofton Voronoi solid-angle sum collapsed".into(),
        ));
    }
    let mut weights = [0.0_f64; 13];
    for k in 0..13 {
        weights[k] = omegas[k] / total;
    }
    Ok(weights)
}

// ---------------------------------------------------------------------------
// 5. MorphoLibJ-Style Per-Object 3D Metrics Extraction
// ---------------------------------------------------------------------------

struct ObjectAccumulator {
    label_id: u32,
    voxel_count: u64,
    sum_x: NeumaierSum,
    sum_y: NeumaierSum,
    sum_z: NeumaierSum,
    min_x: usize,
    min_y: usize,
    min_z: usize,
    max_x: usize,
    max_y: usize,
    max_z: usize,
    sum_intensity: NeumaierSum,
    min_intensity: f64,
    max_intensity: f64,
    intensity_count: u64,
    crossings: [u64; 13],
}

impl ObjectAccumulator {
    fn new(label_id: u32, x: usize, y: usize, z: usize) -> Self {
        Self {
            label_id,
            voxel_count: 0,
            sum_x: NeumaierSum::new(),
            sum_y: NeumaierSum::new(),
            sum_z: NeumaierSum::new(),
            min_x: x,
            min_y: y,
            min_z: z,
            max_x: x,
            max_y: y,
            max_z: z,
            sum_intensity: NeumaierSum::new(),
            min_intensity: f64::INFINITY,
            max_intensity: f64::NEG_INFINITY,
            intensity_count: 0,
            crossings: [0u64; 13],
        }
    }
}

struct CovAcc {
    c_xx: NeumaierSum,
    c_xy: NeumaierSum,
    c_xz: NeumaierSum,
    c_yy: NeumaierSum,
    c_yz: NeumaierSum,
    c_zz: NeumaierSum,
    centroid: [f64; 3],
}

/// Fast internal implementation of `measure_objects_3d` with optional known tight bbox `[x0..x1, y0..y1, z0..z1]`.
fn measure_objects_3d_bbox(
    labels: &[u32],
    intensity: Option<&[f64]>,
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
    scan_bbox: BBox3d,
) -> EngineResult<Vec<Object3dMetrics>> {
    let [dx, dy, dz] = voxel_size_um;
    let voxel_vol = dx * dy * dz;
    let weights = crofton_13_weights(voxel_size_um)?;
    let mut area_factor = [0.0_f64; 13];
    for (k, &(ax, ay, az)) in CROFTON_DIRS_13.iter().enumerate() {
        let ell = det_sqrt(
            ((ax as f64) * dx) * ((ax as f64) * dx)
                + ((ay as f64) * dy) * ((ay as f64) * dy)
                + ((az as f64) * dz) * ((az as f64) * dz),
        );
        area_factor[k] = 2.0 * weights[k] * voxel_vol / ell;
    }

    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let mut crofton_offs = [0isize; 13];
    for (k, &(ox, oy, oz)) in CROFTON_DIRS_13.iter().enumerate() {
        crofton_offs[k] = oz * (slice_stride as isize) + oy * wi + ox;
    }

    // Dense O(1) lookup table for label IDs <= DENSE_LIMIT; sparse BTreeMap fallback for larger IDs.
    const DENSE_LIMIT: u32 = 1_000_000;
    let mut dense_slot: Vec<usize> = Vec::new();
    let mut sparse_slot: BTreeMap<u32, usize> = BTreeMap::new();
    let mut accs: Vec<ObjectAccumulator> = Vec::new();

    let mut ux0 = width;
    let mut ux1 = 0usize;
    let mut uy0 = height;
    let mut uy1 = 0usize;
    let mut uz0 = depth;
    let mut uz1 = 0usize;

    // Pass 1: voxel counts, centroids, bboxes, intensities, and 13-direction Crofton crossings
    for z in scan_bbox.z0..scan_bbox.z1 {
        let zb = z * slice_stride;
        let z_um = (z as f64) * dz;
        let z_inner = z > 0 && z + 1 < depth;
        for y in scan_bbox.y0..scan_bbox.y1 {
            let yb = zb + y * width;
            let row_slice = &labels[yb + scan_bbox.x0..yb + scan_bbox.x1];
            if !row_slice.iter().any(|&l| l != 0) {
                continue;
            }
            let y_um = (y as f64) * dy;
            let zy_inner = z_inner && y > 0 && y + 1 < height;

            for x in scan_bbox.x0..scan_bbox.x1 {
                let idx = yb + x;
                let lbl = labels[idx];
                if lbl == 0 {
                    continue;
                }
                if x < ux0 {
                    ux0 = x;
                }
                if x + 1 > ux1 {
                    ux1 = x + 1;
                }
                if y < uy0 {
                    uy0 = y;
                }
                if y + 1 > uy1 {
                    uy1 = y + 1;
                }
                if z < uz0 {
                    uz0 = z;
                }
                if z + 1 > uz1 {
                    uz1 = z + 1;
                }

                let slot = if lbl <= DENSE_LIMIT {
                    let li = lbl as usize;
                    if li >= dense_slot.len() {
                        dense_slot.resize(li + 1, usize::MAX);
                    }
                    let s = dense_slot[li];
                    if s == usize::MAX {
                        let ns = accs.len();
                        dense_slot[li] = ns;
                        accs.push(ObjectAccumulator::new(lbl, x, y, z));
                        ns
                    } else {
                        s
                    }
                } else {
                    *sparse_slot.entry(lbl).or_insert_with(|| {
                        let ns = accs.len();
                        accs.push(ObjectAccumulator::new(lbl, x, y, z));
                        ns
                    })
                };

                let acc = &mut accs[slot];
                let x_um = (x as f64) * dx;
                acc.voxel_count += 1;
                acc.sum_x.add(x_um);
                acc.sum_y.add(y_um);
                acc.sum_z.add(z_um);
                if x < acc.min_x {
                    acc.min_x = x;
                }
                if y < acc.min_y {
                    acc.min_y = y;
                }
                if z < acc.min_z {
                    acc.min_z = z;
                }
                if x > acc.max_x {
                    acc.max_x = x;
                }
                if y > acc.max_y {
                    acc.max_y = y;
                }
                if z > acc.max_z {
                    acc.max_z = z;
                }

                if let Some(img) = intensity {
                    let v = img[idx];
                    if v.is_finite() {
                        acc.sum_intensity.add(v);
                        if v < acc.min_intensity {
                            acc.min_intensity = v;
                        }
                        if v > acc.max_intensity {
                            acc.max_intensity = v;
                        }
                        acc.intensity_count += 1;
                    }
                }

                // Count boundary transitions along both +d_k and -d_k for each of the 13 directions.
                // Deep interior voxels (~85% of solid 3D objects) have all 26 neighbors == lbl,
                // checked branchlessly in one bitwise OR before touching acc.crossings.
                if zy_inner && x > 0 && x + 1 < width {
                    let pm = idx - slice_stride;
                    let pp = idx + slice_stride;
                    let diff_or = (labels[idx - 1] ^ lbl)
                        | (labels[idx + 1] ^ lbl)
                        | (labels[idx - width - 1] ^ lbl)
                        | (labels[idx - width] ^ lbl)
                        | (labels[idx - width + 1] ^ lbl)
                        | (labels[idx + width - 1] ^ lbl)
                        | (labels[idx + width] ^ lbl)
                        | (labels[idx + width + 1] ^ lbl)
                        | (labels[pm - width - 1] ^ lbl)
                        | (labels[pm - width] ^ lbl)
                        | (labels[pm - width + 1] ^ lbl)
                        | (labels[pm - 1] ^ lbl)
                        | (labels[pm] ^ lbl)
                        | (labels[pm + 1] ^ lbl)
                        | (labels[pm + width - 1] ^ lbl)
                        | (labels[pm + width] ^ lbl)
                        | (labels[pm + width + 1] ^ lbl)
                        | (labels[pp - width - 1] ^ lbl)
                        | (labels[pp - width] ^ lbl)
                        | (labels[pp - width + 1] ^ lbl)
                        | (labels[pp - 1] ^ lbl)
                        | (labels[pp] ^ lbl)
                        | (labels[pp + 1] ^ lbl)
                        | (labels[pp + width - 1] ^ lbl)
                        | (labels[pp + width] ^ lbl)
                        | (labels[pp + width + 1] ^ lbl);
                    if diff_or != 0 {
                        for (k, &off) in crofton_offs.iter().enumerate() {
                            let mut cr = 0u64;
                            if labels[idx.wrapping_add_signed(off)] != lbl {
                                cr += 1;
                            }
                            if labels[idx.wrapping_add_signed(-off)] != lbl {
                                cr += 1;
                            }
                            acc.crossings[k] += cr;
                        }
                    }
                } else {
                    for (k, &(ox, oy, oz)) in CROFTON_DIRS_13.iter().enumerate() {
                        let px = x as isize + ox;
                        let py = y as isize + oy;
                        let pz = z as isize + oz;
                        if px < 0
                            || py < 0
                            || pz < 0
                            || px >= wi
                            || py >= hi
                            || pz >= di
                            || labels[(pz as usize) * slice_stride
                                + (py as usize) * width
                                + (px as usize)]
                                != lbl
                        {
                            acc.crossings[k] += 1;
                        }

                        let mx = x as isize - ox;
                        let my = y as isize - oy;
                        let mz = z as isize - oz;
                        if mx < 0
                            || my < 0
                            || mz < 0
                            || mx >= wi
                            || my >= hi
                            || mz >= di
                            || labels[(mz as usize) * slice_stride
                                + (my as usize) * width
                                + (mx as usize)]
                                != lbl
                        {
                            acc.crossings[k] += 1;
                        }
                    }
                }
            }
        }
    }

    if accs.is_empty() {
        return Ok(Vec::new());
    }

    // Pass 2: exact centered 3D physical covariance per object over the union bbox in scanline order
    let mut covs: Vec<CovAcc> = accs
        .iter()
        .map(|acc| {
            let inv_n = 1.0 / (acc.voxel_count as f64);
            CovAcc {
                c_xx: NeumaierSum::new(),
                c_xy: NeumaierSum::new(),
                c_xz: NeumaierSum::new(),
                c_yy: NeumaierSum::new(),
                c_yz: NeumaierSum::new(),
                c_zz: NeumaierSum::new(),
                centroid: [
                    acc.sum_x.total() * inv_n,
                    acc.sum_y.total() * inv_n,
                    acc.sum_z.total() * inv_n,
                ],
            }
        })
        .collect();

    for z in uz0..uz1 {
        let zb = z * slice_stride;
        let z_um = (z as f64) * dz;
        for y in uy0..uy1 {
            let yb = zb + y * width;
            let row_slice = &labels[yb + ux0..yb + ux1];
            if !row_slice.iter().any(|&l| l != 0) {
                continue;
            }
            let y_um = (y as f64) * dy;
            for x in ux0..ux1 {
                let lbl = labels[yb + x];
                if lbl == 0 {
                    continue;
                }
                let slot = if lbl <= DENSE_LIMIT {
                    dense_slot[lbl as usize]
                } else {
                    sparse_slot[&lbl]
                };
                let cov = &mut covs[slot];
                let rx = (x as f64) * dx - cov.centroid[0];
                let ry = y_um - cov.centroid[1];
                let rz = z_um - cov.centroid[2];
                cov.c_xx.add(rx * rx);
                cov.c_xy.add(rx * ry);
                cov.c_xz.add(rx * rz);
                cov.c_yy.add(ry * ry);
                cov.c_yz.add(ry * rz);
                cov.c_zz.add(rz * rz);
            }
        }
    }

    // Parallel-axis voxel box variance prevents zero eigenvalues on 1-voxel/planar objects
    // while matching continuous solid-voxel moments exactly.
    let vox_var_x = (dx * dx) / 12.0;
    let vox_var_y = (dy * dy) / 12.0;
    let vox_var_z = (dz * dz) / 12.0;

    // Sort output by ascending label_id (matching original BTreeMap order).
    let mut order: Vec<usize> = (0..accs.len()).collect();
    order.sort_by_key(|&i| accs[i].label_id);

    let mut results = Vec::with_capacity(accs.len());
    for slot in order {
        let acc = &accs[slot];
        let cov = &covs[slot];
        let volume_um3 = (acc.voxel_count as f64) * voxel_vol;
        let mut area_acc = NeumaierSum::new();
        for k in 0..13 {
            area_acc.add((acc.crossings[k] as f64) * area_factor[k]);
        }
        let surface_area_um2 = area_acc.total();
        let sphericity = if surface_area_um2 > 1e-15 {
            (det_cbrt(PI * (6.0 * volume_um3) * (6.0 * volume_um3)) / surface_area_um2)
                .clamp(0.0, 1.0)
        } else {
            0.0
        };
        let equiv_diameter_um = det_cbrt((6.0 * volume_um3) / PI);

        let inv_n = 1.0 / (acc.voxel_count as f64);
        let cxx = cov.c_xx.total() * inv_n + vox_var_x;
        let cxy = cov.c_xy.total() * inv_n;
        let cxz = cov.c_xz.total() * inv_n;
        let cyy = cov.c_yy.total() * inv_n + vox_var_y;
        let cyz = cov.c_yz.total() * inv_n;
        let czz = cov.c_zz.total() * inv_n + vox_var_z;

        let ev = symmetric_eigenvalues_3x3_descending(cxx, cxy, cxz, cyy, cyz, czz);
        let r1 = det_sqrt((5.0 * ev[0]).max(1e-30));
        let r2 = det_sqrt((5.0 * ev[1]).max(1e-30));
        let r3 = det_sqrt((5.0 * ev[2]).max(1e-30));
        let elongation = (r1 / r2).max(1.0);
        let flatness = (r2 / r3).max(1.0);

        let (mean_intensity, max_intensity, min_intensity, integrated_intensity) =
            if acc.intensity_count > 0 {
                let integ = acc.sum_intensity.total();
                (
                    integ / (acc.intensity_count as f64),
                    acc.max_intensity,
                    acc.min_intensity,
                    integ,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };

        results.push(Object3dMetrics {
            label_id: acc.label_id,
            voxel_count: acc.voxel_count,
            volume_um3,
            surface_area_um2,
            sphericity,
            equiv_diameter_um,
            centroid_um: cov.centroid,
            bbox: [
                acc.min_x,
                acc.min_y,
                acc.min_z,
                acc.max_x - acc.min_x + 1,
                acc.max_y - acc.min_y + 1,
                acc.max_z - acc.min_z + 1,
            ],
            principal_radii_um: [r1, r2, r3],
            elongation,
            flatness,
            mean_intensity,
            max_intensity,
            min_intensity,
            integrated_intensity,
        });
    }

    Ok(results)
}

/// Compute MorphoLibJ-style 3D calibrated metrics for all objects (`label > 0`) in `labels`.
pub fn measure_objects_3d(
    labels: &[u32],
    intensity: Option<&[f64]>,
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
) -> EngineResult<Vec<Object3dMetrics>> {
    let n = validate_dims_3d(width, height, depth, labels.len())?;
    validate_voxel_spacing(voxel_size_um)?;
    if let Some(img) = intensity {
        if img.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: img.len().to_string(),
            });
        }
    }
    let full_bbox = BBox3d {
        x0: 0,
        x1: width,
        y0: 0,
        y1: height,
        z0: 0,
        z1: depth,
    };
    measure_objects_3d_bbox(
        labels,
        intensity,
        width,
        height,
        depth,
        voxel_size_um,
        full_bbox,
    )
}

// ---------------------------------------------------------------------------
// 6. Full End-to-End 3D Segmentation + MorphoLibJ Metrics Pipeline
// ---------------------------------------------------------------------------

/// Segment 3D objects from a calibrated volume via Otsu/manual threshold -> anisotropic 3D EDT
/// -> H-maxima seeded 3D watershed (or 6/26-connected labeling) -> size filtering -> calibrated
/// MorphoLibJ 3D morphometric table.
pub fn segment_and_measure_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    params: &Objects3dParams,
) -> EngineResult<Segmentation3dResult> {
    let n = validate_dims_3d(width, height, depth, volume.len())?;
    validate_voxel_spacing(params.voxel_size_um)?;

    if let Some(t) = params.manual_threshold {
        if !t.is_finite() {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
    }
    if !params.h_maxima_h_um.is_finite() || params.h_maxima_h_um < 0.0 {
        return Err(EngineError::InvalidInput(
            "h_maxima_h_um must be finite and >= 0".into(),
        ));
    }
    if !params.edt_smooth_sigma_vox.is_finite()
        || params.edt_smooth_sigma_vox < 0.0
        || params.edt_smooth_sigma_vox > 128.0
    {
        return Err(EngineError::InvalidInput(
            "edt_smooth_sigma_vox must be finite and in [0, 128]".into(),
        ));
    }
    if !params.pre_smooth_sigma_vox.is_finite()
        || params.pre_smooth_sigma_vox < 0.0
        || params.pre_smooth_sigma_vox > 128.0
    {
        return Err(EngineError::InvalidInput(
            "pre_smooth_sigma_vox must be finite and in [0, 128]".into(),
        ));
    }
    if let Some(min_vol) = params.min_volume_um3 {
        if !min_vol.is_finite() || min_vol < 0.0 {
            return Err(EngineError::InvalidInput(
                "min_volume_um3 must be finite and >= 0".into(),
            ));
        }
    }

    let voxel_vol = params.voxel_size_um[0] * params.voxel_size_um[1] * params.voxel_size_um[2];
    let eff_min_voxels = match params.min_volume_um3 {
        Some(min_vol) if min_vol > 0.0 => {
            let req = det_ceil((min_vol / voxel_vol) - 1e-12).max(0.0);
            if req.is_finite() && req <= (usize::MAX as f64) {
                params.min_voxel_count.max(req as usize)
            } else {
                usize::MAX
            }
        }
        _ => params.min_voxel_count,
    };

    let smoothed_owned = if params.pre_smooth_sigma_vox > 0.0 {
        Some(gaussian_pre_smooth_3d(
            volume,
            width,
            height,
            depth,
            params.pre_smooth_sigma_vox,
        ))
    } else {
        None
    };
    let seg_vol: &[f64] = smoothed_owned.as_deref().unwrap_or(volume);

    let threshold_used = match params.manual_threshold {
        Some(t) => t,
        None => match auto_threshold_3d_fast(seg_vol, params.threshold_method) {
            Ok(t) => t,
            Err(EngineError::EmptyData(_)) => {
                // Constant, all-zero, or all-NaN volume safely yields 0 objects.
                return Ok(Segmentation3dResult {
                    width,
                    height,
                    depth,
                    voxel_size_um: params.voxel_size_um,
                    threshold_used: 0.0,
                    object_count: 0,
                    labels: vec![0u32; n],
                    objects: Vec::new(),
                });
            }
            Err(e) => return Err(e),
        },
    };

    // Single pass: build foreground bbox `[x0..x1, y0..y1, z0..z1]` and foreground count.
    let slice_stride = width * height;
    let mut x0 = width;
    let mut x1 = 0usize;
    let mut y0 = height;
    let mut y1 = 0usize;
    let mut z0 = depth;
    let mut z1 = 0usize;
    let mut fg_count = 0usize;

    for z in 0..depth {
        let zb = z * slice_stride;
        for y in 0..height {
            let row = &seg_vol[zb + y * width..zb + (y + 1) * width];
            let raw_row = &volume[zb + y * width..zb + (y + 1) * width];
            let mut row_first = width;
            let mut row_last = 0usize;
            for (x, (&v, &rv)) in row.iter().zip(raw_row.iter()).enumerate() {
                if rv.is_finite() && v.is_finite() && v > threshold_used {
                    if row_first == width {
                        row_first = x;
                    }
                    row_last = x;
                    fg_count += 1;
                }
            }
            if row_first < width {
                if row_first < x0 {
                    x0 = row_first;
                }
                if row_last + 1 > x1 {
                    x1 = row_last + 1;
                }
                if y < y0 {
                    y0 = y;
                }
                if y + 1 > y1 {
                    y1 = y + 1;
                }
                if z < z0 {
                    z0 = z;
                }
                if z + 1 > z1 {
                    z1 = z + 1;
                }
            }
        }
    }

    if fg_count == 0 {
        return Ok(Segmentation3dResult {
            width,
            height,
            depth,
            voxel_size_um: params.voxel_size_um,
            threshold_used,
            object_count: 0,
            labels: vec![0u32; n],
            objects: Vec::new(),
        });
    }

    let bbox = BBox3d {
        x0,
        x1,
        y0,
        y1,
        z0,
        z1,
    };
    let bw = x1 - x0;
    let bh = y1 - y0;
    let bd = z1 - z0;
    let pw = bw + 2;
    let ph = bh + 2;
    let pd = bd + 2;
    let p_ss = pw * ph;
    let pn = p_ss * pd;

    // Populate compact 1-voxel sentinel-padded foreground mask `mask_pad`.
    let mut mask_pad = vec![false; pn];
    for bz in 0..bd {
        let src_zb = (z0 + bz) * slice_stride;
        let dst_zb = (bz + 1) * p_ss;
        for by in 0..bh {
            let src_row =
                &seg_vol[src_zb + (y0 + by) * width + x0..src_zb + (y0 + by) * width + x1];
            let raw_row = &volume[src_zb + (y0 + by) * width + x0..src_zb + (y0 + by) * width + x1];
            let dst_row =
                &mut mask_pad[dst_zb + (by + 1) * pw + 1..dst_zb + (by + 1) * pw + 1 + bw];
            for (dst, (&v, &rv)) in dst_row.iter_mut().zip(src_row.iter().zip(raw_row.iter())) {
                *dst = rv.is_finite() && v.is_finite() && v > threshold_used;
            }
        }
    }
    drop(smoothed_owned);

    const BG_SENTINEL: u32 = u32::MAX;
    let mut labels = vec![0u32; n];

    let max_raw_label: u32 = if params.use_watershed && params.h_maxima_h_um > 0.0 {
        // Step A: In-place exact 3D EDT on compact sentinel-padded bbox.
        let mut edt_pad = vec![0.0_f64; pn];
        if fg_count < n {
            let [dx, dy, dz] = params.voxel_size_um;
            let span_x = (width as f64) * dx;
            let span_y = (height as f64) * dy;
            let span_z = (depth as f64) * dz;
            let inf = (span_x * span_x + span_y * span_y + span_z * span_z) * 100.0 + 1e12;

            // Include real 1-voxel background layer inside `edt_pad` on every non-border face;
            // on volume-border faces (e.g. x0 == 0), start at 1 so no fake background is introduced.
            let rx0 = if x0 > 0 { 0 } else { 1 };
            let rx1 = if x1 < width { bw + 2 } else { bw + 1 };
            let ry0 = if y0 > 0 { 0 } else { 1 };
            let ry1 = if y1 < height { bh + 2 } else { bh + 1 };
            let rz0 = if z0 > 0 { 0 } else { 1 };
            let rz1 = if z1 < depth { bd + 2 } else { bd + 1 };

            edt_3d_inplace_subbox(
                &mask_pad,
                &mut edt_pad,
                pw,
                p_ss,
                rx0,
                rx1,
                ry0,
                ry1,
                rz0,
                rz1,
                params.voxel_size_um,
                inf,
            );
        }

        // Step B: Streaming in-place 3D Gaussian smooth on `edt_pad` (masked by `mask_pad`).
        if params.edt_smooth_sigma_vox > 0.1 {
            gaussian_smooth_3d_inplace_padded(
                &mut edt_pad,
                &mask_pad,
                width,
                height,
                depth,
                bbox,
                params.edt_smooth_sigma_vox,
            );
        }

        // Step C..F: Per-26-connected-component H-maxima + fallback seeding + watershed!
        // Because background (0.0) forms an impassable wall in zero-floor morphological
        // reconstruction and watershed never crosses between connected components, decomposing
        // into 26-connected components is 100% bit-exact while keeping every component's working
        // buffers in L2/L3 cache and skipping priority-queue watershed completely for single-seed
        // and sub-min_voxel_count components!
        struct CompInfo {
            id: u32,
            min_px: usize,
            max_px: usize,
            min_py: usize,
            max_py: usize,
            min_pz: usize,
            max_pz: usize,
            voxel_count: usize,
            max_edt: f64,
        }
        let mut comp_id = vec![0u32; pn];
        let mut comps: Vec<CompInfo> = Vec::new();
        let mut global_max_edt = 0.0_f64;
        let offs26_p = linear_offsets_26(pw, p_ss);
        let mut cc_q: VecDeque<(usize, usize, usize, usize)> = VecDeque::new();

        for pz in 1..=bd {
            let pzb = pz * p_ss;
            for py in 1..=bh {
                let row = pzb + py * pw;
                let mrow = &mask_pad[row + 1..row + 1 + bw];
                if !mrow.iter().any(|&m| m) {
                    continue;
                }
                for px in 1..=bw {
                    let idx = row + px;
                    if !mask_pad[idx] || comp_id[idx] != 0 {
                        continue;
                    }
                    let cid = (comps.len() as u32) + 1;
                    comp_id[idx] = cid;
                    cc_q.push_back((idx, px, py, pz));
                    let mut min_px = px;
                    let mut max_px = px;
                    let mut min_py = py;
                    let mut max_py = py;
                    let mut min_pz = pz;
                    let mut max_pz = pz;
                    let mut vox_cnt = 0usize;
                    let mut c_max_edt = 0.0_f64;
                    while let Some((cur, cx, cy, cz)) = cc_q.pop_front() {
                        vox_cnt += 1;
                        let ev = edt_pad[cur];
                        if ev > c_max_edt {
                            c_max_edt = ev;
                        }
                        if cx < min_px {
                            min_px = cx;
                        }
                        if cx > max_px {
                            max_px = cx;
                        }
                        if cy < min_py {
                            min_py = cy;
                        }
                        if cy > max_py {
                            max_py = cy;
                        }
                        if cz < min_pz {
                            min_pz = cz;
                        }
                        if cz > max_pz {
                            max_pz = cz;
                        }
                        for (ni, &off) in offs26_p.iter().enumerate() {
                            let nidx = cur.wrapping_add_signed(off);
                            if mask_pad[nidx] && comp_id[nidx] == 0 {
                                comp_id[nidx] = cid;
                                let (dx, dy, dz) = NEIGHBORS_26[ni];
                                cc_q.push_back((
                                    nidx,
                                    (cx as isize + dx) as usize,
                                    (cy as isize + dy) as usize,
                                    (cz as isize + dz) as usize,
                                ));
                            }
                        }
                    }
                    if c_max_edt > global_max_edt {
                        global_max_edt = c_max_edt;
                    }
                    comps.push(CompInfo {
                        id: cid,
                        min_px,
                        max_px,
                        min_py,
                        max_py,
                        min_pz,
                        max_pz,
                        voxel_count: vox_cnt,
                        max_edt: c_max_edt,
                    });
                }
            }
        }
        drop(mask_pad);

        let recon_eps = (global_max_edt * 1e-12).min(1e-12);
        let mut next_raw_id = 0u32;
        let mut sc = LocalCompScratch::new();

        for ci in &comps {
            if ci.voxel_count < eff_min_voxels {
                continue;
            }
            let cw = ci.max_px - ci.min_px + 1;
            let ch = ci.max_py - ci.min_py + 1;
            let cd = ci.max_pz - ci.min_pz + 1;
            let gx0 = x0 + ci.min_px - 1;
            let gy0 = y0 + ci.min_py - 1;
            let gz0 = z0 + ci.min_pz - 1;

            // Fast path: component peak EDT <= h => guaranteed 0 H-maxima!
            if ci.max_edt <= params.h_maxima_h_um || global_max_edt <= params.h_maxima_h_um {
                if !params.fallback_unseeded_components {
                    continue;
                }
                if params.connectivity == Connectivity3d::TwentySix {
                    next_raw_id += 1;
                    let rid = next_raw_id;
                    for dz in 0..cd {
                        let pzb = (ci.min_pz + dz) * p_ss;
                        let gzb = (gz0 + dz) * slice_stride;
                        for dy in 0..ch {
                            let prow = pzb + (ci.min_py + dy) * pw + ci.min_px;
                            let grow = gzb + (gy0 + dy) * width + gx0;
                            for dx in 0..cw {
                                if comp_id[prow + dx] == ci.id {
                                    labels[grow + dx] = rid;
                                }
                            }
                        }
                    }
                    continue;
                }
                // Six-connectivity: partition ci locally into 6-connected subcomponents
                let lw = cw + 2;
                let lh = ch + 2;
                let ld = cd + 2;
                let l_ss = lw * lh;
                let ln = l_ss * ld;
                sc.mask.clear();
                sc.mask.resize(ln, false);
                for dz in 0..cd {
                    let pzb = (ci.min_pz + dz) * p_ss;
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let prow = pzb + (ci.min_py + dy) * pw + ci.min_px;
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if comp_id[prow + dx] == ci.id {
                                sc.mask[lrow + dx] = true;
                            }
                        }
                    }
                }
                let offs6_l = linear_offsets_6(lw, l_ss);
                sc.labels.clear();
                sc.labels.resize(ln, 0);
                sc.fifo.clear();
                for lz in 1..=cd {
                    let lzb = lz * l_ss;
                    for ly in 1..=ch {
                        let lrow = lzb + ly * lw;
                        for lx in 1..=cw {
                            let lidx = lrow + lx;
                            if !sc.mask[lidx] || sc.labels[lidx] != 0 {
                                continue;
                            }
                            next_raw_id += 1;
                            let rid = next_raw_id;
                            sc.labels[lidx] = rid;
                            sc.fifo.push_back(lidx);
                            while let Some(cur) = sc.fifo.pop_front() {
                                for &off in &offs6_l {
                                    let nidx = cur.wrapping_add_signed(off);
                                    if sc.mask[nidx] && sc.labels[nidx] == 0 {
                                        sc.labels[nidx] = rid;
                                        sc.fifo.push_back(nidx);
                                    }
                                }
                            }
                        }
                    }
                }
                for dz in 0..cd {
                    let gzb = (gz0 + dz) * slice_stride;
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let grow = gzb + (gy0 + dy) * width + gx0;
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if sc.mask[lrow + dx] {
                                labels[grow + dx] = sc.labels[lrow + dx];
                            }
                        }
                    }
                }
                continue;
            }

            // General case: run local H-maxima inside component's L2/L3-resident bbox
            let lw = cw + 2;
            let lh = ch + 2;
            let ld = cd + 2;
            let l_ss = lw * lh;
            let ln = l_ss * ld;
            sc.edt.clear();
            sc.edt.resize(ln, 0.0);
            sc.mask.clear();
            sc.mask.resize(ln, false);
            for dz in 0..cd {
                let pzb = (ci.min_pz + dz) * p_ss;
                let lzb = (dz + 1) * l_ss;
                for dy in 0..ch {
                    let prow = pzb + (ci.min_py + dy) * pw + ci.min_px;
                    let lrow = lzb + (dy + 1) * lw + 1;
                    for dx in 0..cw {
                        if comp_id[prow + dx] == ci.id {
                            sc.mask[lrow + dx] = true;
                            sc.edt[lrow + dx] = edt_pad[prow + dx];
                        }
                    }
                }
            }

            let touch_vol_border = [
                ci.min_px == 1 && bbox.x0 == 0,
                ci.max_px == bw && bbox.x1 == width,
                ci.min_py == 1 && bbox.y0 == 0,
                ci.max_py == bh && bbox.y1 == height,
                ci.min_pz == 1 && bbox.z0 == 0,
                ci.max_pz == bd && bbox.z1 == depth,
            ];
            h_maxima_3d_local_component(
                &mut sc,
                lw,
                lh,
                ld,
                params.h_maxima_h_um,
                recon_eps,
                touch_vol_border,
            );

            let offs26_l = linear_offsets_26(lw, l_ss);

            if params.connectivity == Connectivity3d::TwentySix {
                // Count 26-connected seed clusters inside this single 26-connected component
                sc.seed_indices.sort_unstable();
                sc.labels.clear();
                sc.labels.resize(ln, BG_SENTINEL);
                for dz in 0..cd {
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if sc.mask[lrow + dx] {
                                sc.labels[lrow + dx] = 0;
                            }
                        }
                    }
                }
                let mut n_seed_clusters = 0u32;
                sc.fifo.clear();
                for &sidx in &sc.seed_indices {
                    if sc.labels[sidx] != 0 {
                        continue;
                    }
                    n_seed_clusters += 1;
                    sc.labels[sidx] = n_seed_clusters;
                    sc.fifo.push_back(sidx);
                    while let Some(cur) = sc.fifo.pop_front() {
                        for &off in &offs26_l {
                            let nidx = cur.wrapping_add_signed(off);
                            if sc.seed[nidx] && sc.labels[nidx] == 0 {
                                sc.labels[nidx] = n_seed_clusters;
                                sc.fifo.push_back(nidx);
                            }
                        }
                    }
                }

                if n_seed_clusters == 0 {
                    if !params.fallback_unseeded_components {
                        continue;
                    }
                    next_raw_id += 1;
                    let rid = next_raw_id;
                    for dz in 0..cd {
                        let gzb = (gz0 + dz) * slice_stride;
                        let lzb = (dz + 1) * l_ss;
                        for dy in 0..ch {
                            let grow = gzb + (gy0 + dy) * width + gx0;
                            let lrow = lzb + (dy + 1) * lw + 1;
                            for dx in 0..cw {
                                if sc.mask[lrow + dx] {
                                    labels[grow + dx] = rid;
                                }
                            }
                        }
                    }
                    continue;
                }

                if n_seed_clusters == 1 {
                    // Single seed cluster inside a 26-connected component => ZERO WATERSHED NEEDED!
                    next_raw_id += 1;
                    let rid = next_raw_id;
                    for dz in 0..cd {
                        let gzb = (gz0 + dz) * slice_stride;
                        let lzb = (dz + 1) * l_ss;
                        for dy in 0..ch {
                            let grow = gzb + (gy0 + dy) * width + gx0;
                            let lrow = lzb + (dy + 1) * lw + 1;
                            for dx in 0..cw {
                                if sc.mask[lrow + dx] {
                                    labels[grow + dx] = rid;
                                }
                            }
                        }
                    }
                    continue;
                }

                // Multi-seed touching cluster: run fast local L2/L3-resident watershed!
                watershed_3d_padded_max_edt(
                    &sc.edt,
                    &mut sc.labels,
                    &sc.seed_indices,
                    lw,
                    lh,
                    Connectivity3d::TwentySix,
                );

                let base_id = next_raw_id;
                next_raw_id += n_seed_clusters;
                for dz in 0..cd {
                    let gzb = (gz0 + dz) * slice_stride;
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let grow = gzb + (gy0 + dy) * width + gx0;
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if sc.mask[lrow + dx] {
                                let ll = sc.labels[lrow + dx];
                                if ll > 0 && ll != BG_SENTINEL {
                                    labels[grow + dx] = base_id + ll;
                                }
                            }
                        }
                    }
                }
            } else {
                // Six-connectivity: fallback seeding per 6-connected subcomponent, then local 6-watershed
                let offs6_l = linear_offsets_6(lw, l_ss);
                if params.fallback_unseeded_components {
                    sc.sub_cc.clear();
                    sc.sub_cc.resize(ln, 0);
                    sc.fifo.clear();
                    let mut next_sub = 0u32;
                    for lz in 1..=cd {
                        let lzb = lz * l_ss;
                        for ly in 1..=ch {
                            let lrow = lzb + ly * lw;
                            for lx in 1..=cw {
                                let lidx = lrow + lx;
                                if !sc.mask[lidx] || sc.sub_cc[lidx] != 0 {
                                    continue;
                                }
                                next_sub += 1;
                                sc.sub_cc[lidx] = next_sub;
                                sc.fifo.push_back(lidx);
                                let mut has_seed = false;
                                let mut best_val = f64::NEG_INFINITY;
                                let mut best_idx = usize::MAX;
                                while let Some(cur) = sc.fifo.pop_front() {
                                    if sc.seed[cur] {
                                        has_seed = true;
                                    }
                                    let v = sc.edt[cur];
                                    if v > best_val || (v == best_val && cur < best_idx) {
                                        best_val = v;
                                        best_idx = cur;
                                    }
                                    for &off in &offs6_l {
                                        let nidx = cur.wrapping_add_signed(off);
                                        if sc.mask[nidx] && sc.sub_cc[nidx] == 0 {
                                            sc.sub_cc[nidx] = next_sub;
                                            sc.fifo.push_back(nidx);
                                        }
                                    }
                                }
                                if !has_seed && best_idx != usize::MAX {
                                    sc.seed[best_idx] = true;
                                    sc.seed_indices.push(best_idx);
                                }
                            }
                        }
                    }
                }
                sc.seed_indices.sort_unstable();
                if sc.seed_indices.is_empty() {
                    continue;
                }
                sc.labels.clear();
                sc.labels.resize(ln, BG_SENTINEL);
                for dz in 0..cd {
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if sc.mask[lrow + dx] {
                                sc.labels[lrow + dx] = 0;
                            }
                        }
                    }
                }
                // Label seed clusters using 6-connectivity so 6-disconnected subcomponents
                // touching diagonally are never merged by 26-connected seed labeling.
                let mut n_seed_clusters = 0u32;
                sc.fifo.clear();
                for &sidx in &sc.seed_indices {
                    if sc.labels[sidx] != 0 {
                        continue;
                    }
                    n_seed_clusters += 1;
                    sc.labels[sidx] = n_seed_clusters;
                    sc.fifo.push_back(sidx);
                    while let Some(cur) = sc.fifo.pop_front() {
                        for &off in &offs6_l {
                            let nidx = cur.wrapping_add_signed(off);
                            if sc.seed[nidx] && sc.labels[nidx] == 0 {
                                sc.labels[nidx] = n_seed_clusters;
                                sc.fifo.push_back(nidx);
                            }
                        }
                    }
                }
                watershed_3d_padded_max_edt(
                    &sc.edt,
                    &mut sc.labels,
                    &sc.seed_indices,
                    lw,
                    lh,
                    Connectivity3d::Six,
                );

                let base_id = next_raw_id;
                next_raw_id += n_seed_clusters;
                for dz in 0..cd {
                    let gzb = (gz0 + dz) * slice_stride;
                    let lzb = (dz + 1) * l_ss;
                    for dy in 0..ch {
                        let grow = gzb + (gy0 + dy) * width + gx0;
                        let lrow = lzb + (dy + 1) * lw + 1;
                        for dx in 0..cw {
                            if sc.mask[lrow + dx] {
                                let ll = sc.labels[lrow + dx];
                                if ll > 0 && ll != BG_SENTINEL {
                                    labels[grow + dx] = base_id + ll;
                                }
                            }
                        }
                    }
                }
            }
        }
        drop(comp_id);
        drop(edt_pad);
        next_raw_id
    } else {
        let (cc_pad, cc_cnt) =
            connected_components_3d_padded(&mask_pad, pw, ph, pd, params.connectivity);
        drop(mask_pad);
        for bz in 0..bd {
            let src_zb = (bz + 1) * p_ss;
            let dst_zb = (z0 + bz) * slice_stride;
            for by in 0..bh {
                let src_row = &cc_pad[src_zb + (by + 1) * pw + 1..src_zb + (by + 1) * pw + 1 + bw];
                let dst_row =
                    &mut labels[dst_zb + (y0 + by) * width + x0..dst_zb + (y0 + by) * width + x1];
                dst_row.copy_from_slice(src_row);
            }
        }
        cc_cnt
    };

    // Filter by min_voxel_count and compact in-place on `labels` within `bbox` to canonical
    // scanline-ordered IDs `1..=K`.
    let k_max = max_raw_label as usize;
    let mut counts = vec![0usize; k_max + 1];
    for z in z0..z1 {
        let zb = z * slice_stride;
        for y in y0..y1 {
            let row = &labels[zb + y * width + x0..zb + y * width + x1];
            for &l in row {
                if l > 0 {
                    counts[l as usize] += 1;
                }
            }
        }
    }

    let mut remap = vec![0u32; k_max + 1];
    let mut seen = vec![false; k_max + 1];
    let mut next_id = 0u32;
    for z in z0..z1 {
        let zb = z * slice_stride;
        for y in y0..y1 {
            let row = &mut labels[zb + y * width + x0..zb + y * width + x1];
            for slot in row.iter_mut() {
                let l = *slot;
                if l == 0 {
                    continue;
                }
                let lu = l as usize;
                if !seen[lu] {
                    seen[lu] = true;
                    if counts[lu] >= eff_min_voxels {
                        next_id += 1;
                        remap[lu] = next_id;
                    }
                }
                *slot = remap[lu];
            }
        }
    }

    let objects = measure_objects_3d_bbox(
        &labels,
        Some(volume),
        width,
        height,
        depth,
        params.voxel_size_um,
        bbox,
    )?;

    Ok(Segmentation3dResult {
        width,
        height,
        depth,
        voxel_size_um: params.voxel_size_um,
        threshold_used,
        object_count: next_id,
        labels,
        objects,
    })
}
