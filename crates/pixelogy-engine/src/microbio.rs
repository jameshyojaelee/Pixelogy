//! Microbiology & Plates Quantitative Compute Suite (Wave V2-4 Track 4A).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic algorithms
//! compiling identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit parity):
//!
//! 1. **Kirby–Bauer Disk Diffusion (`analyze_kirby_bauer`)** — antibiotic disk detection,
//!    Voronoi-partitioned concentric radial intensity profiling, sub-pixel clearing halo
//!    diameter (mm), and optional research-only `S/I/R` susceptibility categorization from
//!    user-supplied breakpoints.
//! 2. **Viral Plaque / FFU Assay (`analyze_viral_plaque`)** — single-dish or multi-well
//!    plaque/focus counting with meniscus rim exclusion, H-maxima watershed clump splitting,
//!    serial-dilution back-calculation to exact `pfu_per_ml` / `ffu_per_ml`, and replicate
//!    mean ± SD + Poisson pooled titer.
//! 3. **Blue–White (X-Gal) & GFP Colony Screening (`analyze_colony_screening_*`)** — RGB
//!    chrominance separation for lacZ X-Gal Blue–White plates and dual-channel brightfield/total
//!    + GFP fluorescence colony classification returning counts, `% positive`, and per-colony tables.
//! 4. **96-Well & Single-Well ELISPOT / FluoroSpot (`analyze_elispot`)** — brightfield ELISPOT
//!    and 2/3-color FluoroSpot spot counting, calibrated spot area distribution (`um2`),
//!    SFU per `1e6` cells, and 1-to-1 cross-channel co-expression counts (dual & triple positive).
//! 5. **Hemocytometer & Trypan Blue Viability (`analyze_hemocytometer`)** — automatic or
//!    explicit Improved Neubauer ruled-grid square detection, linear-grid suppression, live
//!    (phase-bright) vs Trypan-blue dead cell classification with phase-halo rejection, and
//!    exact `live_cells_per_ml`, `dead_cells_per_ml`, `total_cells_per_ml`, and `viability_pct`
//!    accounting for dilution factor and `0.1 mm` chamber depth.
//! 6. **Transwell Invasion (`analyze_transwell_invasion`)** — crystal-violet invading cell
//!    counting with morphological + optional chrominance membrane-pore rejection.
//! 7. **Organoid Core–Shell Radial Viability (`analyze_organoid_viability`)** — Calcein-AM
//!    (live shell) vs PI/EthD-1 (necrotic core) concentric radial profiling returning core/shell
//!    ratios, necrotic core radius fraction, calibrated diameter (`um`), and Cauchy–Crofton
//!    circularity.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_log10, det_sin, det_sqrt,
    mad_sigma_f64, mean_std_f64, median_f64, percentile_f64, NeumaierSum, PI, SQRT_2, TAU,
};
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    watershed_2d,
};
use crate::provenance::hash_bytes_sha256;

// ===========================================================================
// Shared Deterministic Helpers (Hashing, Sanitization, Morphology, Geometry)
// ===========================================================================

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn push_bool(&mut self, v: bool) {
        self.bytes.push(u8::from(v));
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        let canonical = if !v.is_finite() || v == 0.0 {
            0.0_f64
        } else {
            v
        };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    #[inline]
    fn push_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.push_u8(1);
                self.push_f64(x);
            }
            None => self.push_u8(0),
        }
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_usize(s.len());
        self.bytes.extend_from_slice(s.as_bytes());
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

fn validate_dims(width: usize, height: usize, actual_len: usize) -> EngineResult<usize> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (overflow)"),
            actual: actual_len.to_string(),
        });
    };
    if width == 0 || height == 0 || actual_len != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: actual_len.to_string(),
        });
    }
    Ok(n)
}

fn sanitize_f32_to_f64(src: &[f32]) -> Vec<f64> {
    let mut finite_vals = Vec::new();
    let mut has_non_finite = false;
    for &v in src {
        let x = f64::from(v);
        if x.is_finite() {
            if has_non_finite {
                finite_vals.push(x);
            }
        } else {
            has_non_finite = true;
        }
    }
    if !has_non_finite {
        return src.iter().map(|&v| f64::from(v)).collect();
    }
    let fill = if finite_vals.is_empty() {
        let all_finite: Vec<f64> = src
            .iter()
            .map(|&v| f64::from(v))
            .filter(|x| x.is_finite())
            .collect();
        median_f64(&all_finite).unwrap_or(0.0)
    } else {
        let all_finite: Vec<f64> = src
            .iter()
            .map(|&v| f64::from(v))
            .filter(|x| x.is_finite())
            .collect();
        median_f64(&all_finite).unwrap_or(0.0)
    };
    src.iter()
        .map(|&v| {
            let x = f64::from(v);
            if x.is_finite() {
                x
            } else {
                fill
            }
        })
        .collect()
}

fn sample_bilinear(img: &[f64], width: usize, height: usize, x: f64, y: f64) -> Option<f64> {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x > ((width - 1) as f64)
        || y > ((height - 1) as f64)
    {
        return None;
    }
    let x0 = det_floor(x) as usize;
    let y0 = det_floor(y) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let fx = x - (x0 as f64);
    let fy = y - (y0 as f64);
    let v00 = img[y0 * width + x0];
    let v10 = img[y0 * width + x1];
    let v01 = img[y1 * width + x0];
    let v11 = img[y1 * width + x1];
    let top = v00 * (1.0 - fx) + v10 * fx;
    let bot = v01 * (1.0 - fx) + v11 * fx;
    Some(top * (1.0 - fy) + bot * fy)
}

fn binary_erode_disk(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return mask.to_vec();
    }
    let r = radius as isize;
    let r2 = r * r;
    let mut out = vec![false; width * height];
    for y in 0..height {
        for x in 0..width {
            if !mask[y * width + x] {
                continue;
            }
            let mut ok = true;
            'nbr: for dy in -r..=r {
                let ny = y as isize + dy;
                if ny < 0 || ny >= height as isize {
                    ok = false;
                    break;
                }
                for dx in -r..=r {
                    if dx * dx + dy * dy > r2 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx < 0
                        || nx >= width as isize
                        || !mask[(ny as usize) * width + (nx as usize)]
                    {
                        ok = false;
                        break 'nbr;
                    }
                }
            }
            out[y * width + x] = ok;
        }
    }
    out
}

fn binary_dilate_disk(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    if radius == 0 {
        return mask.to_vec();
    }
    let r = radius as isize;
    let r2 = r * r;
    let mut out = vec![false; width * height];
    for y in 0..height {
        for x in 0..width {
            if !mask[y * width + x] {
                continue;
            }
            for dy in -r..=r {
                let ny = y as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -r..=r {
                    if dx * dx + dy * dy > r2 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    if nx >= 0 && nx < width as isize {
                        out[(ny as usize) * width + (nx as usize)] = true;
                    }
                }
            }
        }
    }
    out
}

fn binary_open(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let e = binary_erode_disk(mask, width, height, radius);
    binary_dilate_disk(&e, width, height, radius)
}

fn binary_close(mask: &[bool], width: usize, height: usize, radius: usize) -> Vec<bool> {
    let d = binary_dilate_disk(mask, width, height, radius);
    binary_erode_disk(&d, width, height, radius)
}

fn binary_fill_holes(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    let mut exterior = vec![false; n];
    let mut queue = VecDeque::new();
    for x in 0..width {
        let top = x;
        let bot = (height - 1) * width + x;
        if !mask[top] && !exterior[top] {
            exterior[top] = true;
            queue.push_back(top);
        }
        if !mask[bot] && !exterior[bot] {
            exterior[bot] = true;
            queue.push_back(bot);
        }
    }
    for y in 0..height {
        let left = y * width;
        let right = y * width + (width - 1);
        if !mask[left] && !exterior[left] {
            exterior[left] = true;
            queue.push_back(left);
        }
        if !mask[right] && !exterior[right] {
            exterior[right] = true;
            queue.push_back(right);
        }
    }
    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let nidx = (ny as usize) * width + (nx as usize);
            if !mask[nidx] && !exterior[nidx] {
                exterior[nidx] = true;
                queue.push_back(nidx);
            }
        }
    }
    exterior.into_iter().map(|ext| !ext).collect()
}

/// Exact 4-direction Cauchy–Crofton perimeter for a binary mask inside a bounding box.
/// Achieves < 1% perimeter error on circles (circularity ~ 1.00).
pub(crate) fn crofton_perimeter_mask(mask: &[bool], width: usize, height: usize) -> f64 {
    let mut nh: usize = 0;
    let mut nv: usize = 0;
    let mut nd1: usize = 0;
    let mut nd2: usize = 0;

    let get = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= width as isize || y >= height as isize {
            false
        } else {
            mask[(y as usize) * width + (x as usize)]
        }
    };

    for y in -1..(height as isize) {
        for x in -1..(width as isize) {
            let c = get(x, y);
            if c != get(x + 1, y) {
                nh += 1;
            }
            if c != get(x, y + 1) {
                nv += 1;
            }
            if c != get(x + 1, y + 1) {
                nd1 += 1;
            }
            if get(x + 1, y) != get(x, y + 1) {
                nd2 += 1;
            }
        }
    }

    (PI / 8.0) * (((nh + nv) as f64) + ((nd1 + nd2) as f64) / SQRT_2)
}

#[derive(Debug, Clone)]
struct LabelRegionStats {
    area_px: usize,
    centroid_x: f64,
    centroid_y: f64,
    circularity: f64,
}

fn compute_label_region_stats(
    labels: &[u32],
    width: usize,
    height: usize,
) -> BTreeMap<u32, LabelRegionStats> {
    struct Acc {
        area: usize,
        sx: NeumaierSum,
        sy: NeumaierSum,
        x0: usize,
        y0: usize,
        x1: usize,
        y1: usize,
    }
    let mut accs: BTreeMap<u32, Acc> = BTreeMap::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let l = labels[row + x];
            if l == 0 {
                continue;
            }
            let e = accs.entry(l).or_insert_with(|| Acc {
                area: 0,
                sx: NeumaierSum::new(),
                sy: NeumaierSum::new(),
                x0: x,
                y0: y,
                x1: x,
                y1: y,
            });
            e.area += 1;
            e.sx.add(x as f64);
            e.sy.add(y as f64);
            if x < e.x0 {
                e.x0 = x;
            }
            if y < e.y0 {
                e.y0 = y;
            }
            if x > e.x1 {
                e.x1 = x;
            }
            if y > e.y1 {
                e.y1 = y;
            }
        }
    }

    let mut out = BTreeMap::new();
    for (label, acc) in accs {
        let bw = acc.x1 - acc.x0 + 1;
        let bh = acc.y1 - acc.y0 + 1;
        let mut sub = vec![false; bw * bh];
        for y in acc.y0..=acc.y1 {
            let row = y * width;
            let srow = (y - acc.y0) * bw;
            for x in acc.x0..=acc.x1 {
                if labels[row + x] == label {
                    sub[srow + (x - acc.x0)] = true;
                }
            }
        }
        let perim = crofton_perimeter_mask(&sub, bw, bh).max(1e-6);
        let circ = ((4.0 * PI * (acc.area as f64)) / (perim * perim)).clamp(0.0, 1.0);
        out.insert(
            label,
            LabelRegionStats {
                area_px: acc.area,
                centroid_x: acc.sx.total() / (acc.area as f64),
                centroid_y: acc.sy.total() / (acc.area as f64),
                circularity: circ,
            },
        );
    }
    out
}

/// Deterministic H-maxima + EDT watershed clump splitting on a binary foreground mask.
/// Returns `(compacted_labels, object_count)`.
fn watershed_split_binary(
    fg: &[bool],
    width: usize,
    height: usize,
    h_maxima_h: f64,
    min_area_px: usize,
    max_area_px: usize,
) -> (Vec<u32>, u32) {
    let n = width * height;
    if !fg.iter().any(|&v| v) {
        return (vec![0u32; n], 0);
    }
    let raw_labels = if h_maxima_h > 0.0 && h_maxima_h.is_finite() {
        let dist = euclidean_distance_transform_2d(fg, width, height);
        let seeds = h_maxima_2d(&dist, width, height, h_maxima_h);
        let (mut markers, seed_cnt) = connected_components_2d(&seeds, width, height);
        let (cc_labels, cc_count) = connected_components_2d(fg, width, height);
        let mut cc_has_seed = vec![false; (cc_count as usize) + 1];
        for i in 0..n {
            if markers[i] > 0 && cc_labels[i] > 0 {
                cc_has_seed[cc_labels[i] as usize] = true;
            }
        }
        let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); (cc_count as usize) + 1];
        for i in 0..n {
            let c = cc_labels[i] as usize;
            if c > 0 && !cc_has_seed[c] && dist[i] > cc_peak[c].1 {
                cc_peak[c] = (i, dist[i]);
            }
        }
        let mut next_m = seed_cnt;
        for &(idx, _) in cc_peak.iter().skip(1) {
            if idx != usize::MAX {
                next_m += 1;
                markers[idx] = next_m;
            }
        }
        let neg_dist: Vec<f64> = dist.iter().map(|&d| -d).collect();
        watershed_2d(&neg_dist, &markers, fg, width, height)
    } else {
        connected_components_2d(fg, width, height).0
    };

    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &l in &raw_labels {
        if l > 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    let min_a = min_area_px.max(1);
    let max_a = max_area_px.max(min_a);
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    for (id, area) in areas {
        if area >= min_a && area <= max_a {
            next_id += 1;
            remap.insert(id, next_id);
        }
    }
    let mut out = vec![0u32; n];
    for i in 0..n {
        out[i] = remap.get(&raw_labels[i]).copied().unwrap_or(0);
    }
    (out, next_id)
}

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let s = sigma.max(0.25);
    let r = (det_ceil(3.0 * s) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let inv2s2 = 0.5 / (s * s);
    let mut sum = NeumaierSum::new();
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) * inv2s2);
        *slot = w;
        sum.add(w);
    }
    let total = sum.total().max(1e-15);
    for w in &mut k {
        *w /= total;
    }
    k
}

fn gaussian_blur_2d(img: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 0.1 || width == 0 || height == 0 {
        return img.to_vec();
    }
    let k = gaussian_kernel_1d(sigma);
    let r = k.len() / 2;
    let n = width * height;
    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (i, &w) in k.iter().enumerate() {
                let xx =
                    (x as isize + i as isize - r as isize).clamp(0, (width - 1) as isize) as usize;
                acc.add(img[row + xx] * w);
            }
            tmp[row + x] = acc.total();
        }
    }
    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (i, &w) in k.iter().enumerate() {
                let yy =
                    (y as isize + i as isize - r as isize).clamp(0, (height - 1) as isize) as usize;
                acc.add(tmp[yy * width + x] * w);
            }
            out[y * width + x] = acc.total();
        }
    }
    out
}

/// Robust adaptive threshold combining Otsu with background-class MAD noise floor.
fn robust_signal_threshold(signal_vals: &[f64], min_snr: f64, min_abs_floor: f64) -> f64 {
    if signal_vals.is_empty() {
        return f64::INFINITY;
    }
    let max_sig = signal_vals.iter().copied().fold(0.0_f64, f64::max);
    if max_sig <= min_abs_floor.max(1e-12) {
        return f64::INFINITY;
    }
    let otsu = threshold_otsu(signal_vals).unwrap_or(0.5 * max_sig);
    let mut bg_class: Vec<f64> = signal_vals.iter().copied().filter(|&v| v <= otsu).collect();
    if bg_class.len() < 8 {
        let mut sorted = signal_vals.to_vec();
        sorted.sort_by(f64::total_cmp);
        let take_n = (sorted.len() / 4).max(1);
        bg_class = sorted[..take_n].to_vec();
    }
    let bg_med = median_f64(&bg_class).unwrap_or(0.0);
    let bg_mad = mad_sigma_f64(&bg_class).unwrap_or(0.0);
    let noise_floor = (bg_med + min_snr * bg_mad).max(min_abs_floor);
    otsu.max(noise_floor)
}

// ===========================================================================
// 1. Kirby–Bauer Disk Diffusion (Antibiotic Clearing Halo Diameter mm)
// ===========================================================================

/// Polarity of the clearing zone relative to the surrounding bacterial lawn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HaloContrastMode {
    /// Automatically infer whether the clearing zone is darker or brighter than the lawn.
    #[default]
    Auto,
    /// Reflected light over dark bench: clearing zone is darker than the opaque bacterial lawn.
    DarkHaloOnBrightLawn,
    /// Trans-illuminated brightfield: clearing zone is brighter than the turbid bacterial lawn.
    BrightHaloOnDarkLawn,
}

/// Research-only susceptibility categorization from user-supplied breakpoints.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SusceptibilityCategory {
    #[serde(rename = "S")]
    Susceptible,
    #[serde(rename = "I")]
    Intermediate,
    #[serde(rename = "R")]
    Resistant,
    #[default]
    Uncategorized,
}

/// Optional user-defined zone diameter breakpoints (mm) for research `S/I/R` classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirbyBauerBreakpoints {
    /// Diameters `<= resistant_max_mm` are categorized as Resistant (`R`).
    pub resistant_max_mm: f64,
    /// Diameters `>= susceptible_min_mm` are categorized as Susceptible (`S`).
    pub susceptible_min_mm: f64,
}

/// Explicit specification for one antibiotic disk on a Kirby–Bauer plate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirbyBauerDiskSpec {
    pub disk_id: String,
    #[serde(default)]
    pub antibiotic_name: Option<String>,
    pub center_x: f64,
    pub center_y: f64,
    /// Optional per-disk physical diameter in mm (defaults to `params.disk_diameter_mm`, `6.0`).
    #[serde(default)]
    pub disk_diameter_mm: Option<f64>,
    #[serde(default)]
    pub breakpoints: Option<KirbyBauerBreakpoints>,
}

fn default_kb_pixel_size_mm() -> f64 {
    0.1
}
fn default_kb_disk_diameter_mm() -> f64 {
    6.0
}
fn default_kb_max_halo_radius_mm() -> f64 {
    25.0
}
fn default_kb_radial_step_px() -> f64 {
    0.5
}
fn default_kb_min_contrast_snr() -> f64 {
    3.5
}

/// Parameters for Kirby–Bauer disk diffusion zone diameter quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirbyBauerParams {
    /// Physical calibration in mm per pixel (default `0.1`, i.e., 10 px/mm).
    #[serde(default = "default_kb_pixel_size_mm")]
    pub pixel_size_mm: f64,
    /// Expected filter-paper antibiotic disk diameter in mm (standard `6.0`).
    #[serde(default = "default_kb_disk_diameter_mm")]
    pub disk_diameter_mm: f64,
    /// Maximum radial search extent from disk center in mm (default `25.0`, i.e., 50 mm diameter).
    #[serde(default = "default_kb_max_halo_radius_mm")]
    pub max_halo_radius_mm: f64,
    /// Concentric radial profile step in pixels (default `0.5`).
    #[serde(default = "default_kb_radial_step_px")]
    pub radial_step_px: f64,
    /// Clearing halo polarity relative to bacterial lawn (default `Auto`).
    #[serde(default)]
    pub halo_mode: HaloContrastMode,
    /// Minimum signal-to-noise ratio between lawn and clearing zone to call a halo (default `3.5`).
    #[serde(default = "default_kb_min_contrast_snr")]
    pub min_contrast_snr: f64,
    /// Optional explicit disk locations. If empty, disks are auto-detected from extreme circular blobs.
    #[serde(default)]
    pub disks: Vec<KirbyBauerDiskSpec>,
    /// Optional default breakpoints applied to auto-detected or unspecified disks.
    #[serde(default)]
    pub default_breakpoints: Option<KirbyBauerBreakpoints>,
}

impl Default for KirbyBauerParams {
    fn default() -> Self {
        Self {
            pixel_size_mm: default_kb_pixel_size_mm(),
            disk_diameter_mm: default_kb_disk_diameter_mm(),
            max_halo_radius_mm: default_kb_max_halo_radius_mm(),
            radial_step_px: default_kb_radial_step_px(),
            halo_mode: HaloContrastMode::Auto,
            min_contrast_snr: default_kb_min_contrast_snr(),
            disks: Vec::new(),
            default_breakpoints: None,
        }
    }
}

/// One concentric annular sample of the Kirby–Bauer radial intensity profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RadialProfileBin {
    pub radius_px: f64,
    pub radius_mm: f64,
    pub mean_intensity: f64,
    pub median_intensity: f64,
    pub std_intensity: f64,
    pub sample_count: usize,
}

/// Per-disk Kirby–Bauer measurement result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirbyBauerDiskResult {
    pub disk_id: String,
    pub antibiotic_name: Option<String>,
    pub center_x: f64,
    pub center_y: f64,
    pub disk_diameter_px: f64,
    pub disk_diameter_mm: f64,
    pub halo_radius_px: f64,
    pub halo_diameter_px: f64,
    pub halo_diameter_mm: f64,
    pub zone_width_mm: f64,
    pub zone_intensity: f64,
    pub lawn_intensity: f64,
    pub contrast_snr: f64,
    pub has_clearing_zone: bool,
    pub category: SusceptibilityCategory,
    pub radial_profile: Vec<RadialProfileBin>,
}

/// Complete Kirby–Bauer disk diffusion analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KirbyBauerReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_mm: f64,
    pub disk_count: usize,
    pub disks: Vec<KirbyBauerDiskResult>,
    pub report_sha256: String,
}

fn auto_detect_kirby_bauer_disks(
    img: &[f64],
    width: usize,
    height: usize,
    expected_disk_radius_px: f64,
) -> Vec<(f64, f64)> {
    let expected_area = PI * expected_disk_radius_px * expected_disk_radius_px;
    let min_area = (expected_area * 0.25).max(9.0) as usize;
    let max_area = (expected_area * 3.0).max((min_area + 10) as f64) as usize;

    let min_v = img.iter().copied().fold(f64::INFINITY, f64::min);
    let max_v = img.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let span = max_v - min_v;
    if !span.is_finite() || span <= 1e-6 {
        return Vec::new();
    }

    // Score both bright-disk candidates (reflected light) and dark-disk candidates (trans-illuminated)
    let mut best_candidates: Vec<(f64, f64)> = Vec::new();
    let mut best_score = f64::NEG_INFINITY;

    for &bright_disk in &[true, false] {
        for &frac in &[0.80, 0.70, 0.88] {
            let fg: Vec<bool> = if bright_disk {
                let thr = min_v + frac * span;
                img.iter().map(|&v| v >= thr).collect()
            } else {
                let thr = max_v - frac * span;
                img.iter().map(|&v| v <= thr).collect()
            };
            let (labels, count) = connected_components_2d(&fg, width, height);
            if count == 0 {
                continue;
            }
            let stats = compute_label_region_stats(&labels, width, height);
            let mut found = Vec::new();
            let mut score = 0.0_f64;
            for reg in stats.values() {
                if reg.area_px >= min_area && reg.area_px <= max_area && reg.circularity >= 0.55 {
                    let area_ratio = (reg.area_px as f64) / expected_area;
                    let size_fit = 1.0 / (1.0 + det_fabs(area_ratio - 1.0));
                    score += size_fit * reg.circularity;
                    found.push((reg.centroid_x, reg.centroid_y));
                }
            }
            if !found.is_empty() && score > best_score {
                best_score = score;
                best_candidates = found;
            }
        }
    }

    // Deterministic top-to-bottom, left-to-right ordering
    best_candidates.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
    best_candidates
}

fn categorize_susceptibility(
    diameter_mm: f64,
    bp: Option<&KirbyBauerBreakpoints>,
) -> SusceptibilityCategory {
    let Some(b) = bp else {
        return SusceptibilityCategory::Uncategorized;
    };
    if !b.resistant_max_mm.is_finite() || !b.susceptible_min_mm.is_finite() {
        return SusceptibilityCategory::Uncategorized;
    }
    if diameter_mm >= b.susceptible_min_mm {
        SusceptibilityCategory::Susceptible
    } else if diameter_mm <= b.resistant_max_mm {
        SusceptibilityCategory::Resistant
    } else {
        SusceptibilityCategory::Intermediate
    }
}

/// Analyze Kirby–Bauer antibiotic disk diffusion plates: concentric radial profiling,
/// sub-pixel clearing halo diameter (`mm`), and optional research `S/I/R` classification.
pub fn analyze_kirby_bauer(
    image: &[f32],
    width: usize,
    height: usize,
    params: &KirbyBauerParams,
) -> EngineResult<KirbyBauerReport> {
    validate_dims(width, height, image.len())?;
    if !params.pixel_size_mm.is_finite() || params.pixel_size_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_mm must be finite and strictly positive".into(),
        ));
    }
    if !params.disk_diameter_mm.is_finite() || params.disk_diameter_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "disk_diameter_mm must be finite and strictly positive".into(),
        ));
    }
    if !params.max_halo_radius_mm.is_finite() || params.max_halo_radius_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "max_halo_radius_mm must be finite and strictly positive".into(),
        ));
    }

    let img = sanitize_f32_to_f64(image);
    let px_mm = params.pixel_size_mm;
    let step_px = if params.radial_step_px.is_finite() && params.radial_step_px >= 0.1 {
        params.radial_step_px
    } else {
        0.5
    };
    let expected_disk_radius_px = 0.5 * params.disk_diameter_mm / px_mm;

    let specs: Vec<KirbyBauerDiskSpec> = if params.disks.is_empty() {
        auto_detect_kirby_bauer_disks(&img, width, height, expected_disk_radius_px)
            .into_iter()
            .enumerate()
            .map(|(i, (cx, cy))| KirbyBauerDiskSpec {
                disk_id: format!("D{}", i + 1),
                antibiotic_name: None,
                center_x: cx,
                center_y: cy,
                disk_diameter_mm: Some(params.disk_diameter_mm),
                breakpoints: params.default_breakpoints.clone(),
            })
            .collect()
    } else {
        params.disks.clone()
    };

    let centers: Vec<(f64, f64)> = specs.iter().map(|s| (s.center_x, s.center_y)).collect();
    let max_r_px = (params.max_halo_radius_mm / px_mm)
        .min(det_hypot(width as f64, height as f64))
        .max(expected_disk_radius_px + 2.0);
    let num_steps = (det_floor(max_r_px / step_px) as usize).max(2);

    let mut disk_results = Vec::with_capacity(specs.len());

    for (disk_idx, spec) in specs.iter().enumerate() {
        let cx = spec.center_x;
        let cy = spec.center_y;
        let d_mm = spec
            .disk_diameter_mm
            .filter(|v| v.is_finite() && *v > 0.0)
            .unwrap_or(params.disk_diameter_mm);
        let r_disk_px = 0.5 * d_mm / px_mm;

        // Build concentric Voronoi-exclusive radial intensity profile
        let mut profile = Vec::with_capacity(num_steps + 1);
        for s in 0..=num_steps {
            let r = (s as f64) * step_px;
            let n_ang = if r < 0.5 {
                1usize
            } else {
                (det_ceil(TAU * r) as usize).clamp(36, 360)
            };
            let mut ring_vals = Vec::with_capacity(n_ang);
            for a in 0..n_ang {
                let theta = TAU * (a as f64) / (n_ang as f64);
                let sx = cx + r * det_cos(theta);
                let sy = cy + r * det_sin(theta);
                // Voronoi exclusion against neighboring disks so overlapping zones do not bias
                let d_self2 = (sx - cx) * (sx - cx) + (sy - cy) * (sy - cy);
                let mut closest_self = true;
                for (oi, &(ox, oy)) in centers.iter().enumerate() {
                    if oi == disk_idx {
                        continue;
                    }
                    let d_other2 = (sx - ox) * (sx - ox) + (sy - oy) * (sy - oy);
                    if d_other2 < d_self2 {
                        closest_self = false;
                        break;
                    }
                }
                if !closest_self {
                    continue;
                }
                if let Some(val) = sample_bilinear(&img, width, height, sx, sy) {
                    ring_vals.push(val);
                }
            }
            if ring_vals.is_empty() {
                break;
            }
            let (mean_i, std_i) = mean_std_f64(&ring_vals).unwrap_or((0.0, 0.0));
            let med_i = median_f64(&ring_vals).unwrap_or(mean_i);
            profile.push(RadialProfileBin {
                radius_px: r,
                radius_mm: r * px_mm,
                mean_intensity: mean_i,
                median_intensity: med_i,
                std_intensity: std_i,
                sample_count: ring_vals.len(),
            });
        }

        // Analyze zone outside the antibiotic disk (skipping thin disk-edge transition band)
        let edge_margin_px = (1.5_f64).max(0.25 / px_mm).min(3.5);
        let start_r_px = r_disk_px + edge_margin_px;
        let outer_bins: Vec<usize> = profile
            .iter()
            .enumerate()
            .filter(|(_, b)| b.radius_px >= start_r_px)
            .map(|(i, _)| i)
            .collect();

        let (halo_radius_px, zone_intensity, lawn_intensity, contrast_snr, has_clearing_zone) =
            if outer_bins.len() < 4 {
                (r_disk_px, 0.0, 0.0, 0.0, false)
            } else {
                let first_idx = outer_bins[0];
                let last_idx = *outer_bins.last().unwrap();
                let n_out = outer_bins.len();

                // Estimate bacterial lawn plateau from outer 25% of radial profile
                let lawn_start = first_idx + ((n_out * 3) / 4).min(n_out - 1);
                let lawn_slice: Vec<f64> = profile[lawn_start..=last_idx]
                    .iter()
                    .map(|b| b.median_intensity)
                    .collect();
                let lawn_i = median_f64(&lawn_slice).unwrap_or(0.0);
                let lawn_ring_noise: Vec<f64> = profile[lawn_start..=last_idx]
                    .iter()
                    .map(|b| b.std_intensity)
                    .collect();
                let lawn_mad = mad_sigma_f64(&lawn_slice).unwrap_or(0.0);
                let ring_std_med = median_f64(&lawn_ring_noise).unwrap_or(0.0);
                let noise_scale = lawn_mad.max(ring_std_med * 0.25).max(1e-3);

                // Estimate inner clearing zone intensity from band right outside disk edge
                let max_inner = (n_out / 3).max(1);
                let min_inner = 3.min(max_inner);
                let inner_span =
                    (det_ceil((1.2 / px_mm) / step_px) as usize).clamp(min_inner, max_inner);
                let inner_end = (first_idx + inner_span).min(last_idx);
                let zone_slice: Vec<f64> = profile[first_idx..=inner_end]
                    .iter()
                    .map(|b| b.median_intensity)
                    .collect();
                let zone_i = median_f64(&zone_slice).unwrap_or(lawn_i);

                let delta = lawn_i - zone_i;
                let signed_delta = match params.halo_mode {
                    HaloContrastMode::DarkHaloOnBrightLawn => delta,
                    HaloContrastMode::BrightHaloOnDarkLawn => -delta,
                    HaloContrastMode::Auto => det_fabs(delta),
                };
                let sign = match params.halo_mode {
                    HaloContrastMode::DarkHaloOnBrightLawn => 1.0_f64,
                    HaloContrastMode::BrightHaloOnDarkLawn => -1.0_f64,
                    HaloContrastMode::Auto => {
                        if delta >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                };
                let snr = signed_delta / noise_scale;

                if signed_delta <= 0.0 || snr < params.min_contrast_snr {
                    (r_disk_px, zone_i, lawn_i, snr.max(0.0), false)
                } else {
                    // Oriented monotonically increasing signal: 0 in clearing zone, 1 in lawn
                    let vals: Vec<f64> = profile[first_idx..=last_idx]
                        .iter()
                        .map(|b| sign * (b.median_intensity - zone_i) / signed_delta)
                        .collect();

                    // Smooth slightly with 3-tap [0.25, 0.5, 0.25] kernel for gradient peak stability
                    let m = vals.len();
                    let mut smooth = vec![0.0_f64; m];
                    for i in 0..m {
                        let lo = if i > 0 { vals[i - 1] } else { vals[i] };
                        let hi = if i + 1 < m { vals[i + 1] } else { vals[i] };
                        smooth[i] = 0.25 * lo + 0.5 * vals[i] + 0.25 * hi;
                    }

                    // Locate the steepest positive rising edge from clearing zone -> bacterial lawn
                    let mut best_grad = f64::NEG_INFINITY;
                    let mut best_k = 0usize;
                    for i in 0..(m - 1) {
                        let g = smooth[i + 1] - smooth[i];
                        if g > best_grad {
                            best_grad = g;
                            best_k = i;
                        }
                    }

                    // Find exact 50% midpoint crossing nearest to the steepest transition edge
                    let mut cross_r = 0.5
                        * (profile[first_idx + best_k].radius_px
                            + profile[first_idx + best_k + 1].radius_px);
                    let mut best_dist = usize::MAX;
                    for i in 0..(m - 1) {
                        let v0 = vals[i];
                        let v1 = vals[i + 1];
                        if v0 <= 0.5 && v1 >= 0.5 && (v1 - v0) > 1e-9 {
                            let d = i.abs_diff(best_k);
                            if d < best_dist {
                                best_dist = d;
                                let t = ((0.5 - v0) / (v1 - v0)).clamp(0.0, 1.0);
                                let r0 = profile[first_idx + i].radius_px;
                                let r1 = profile[first_idx + i + 1].radius_px;
                                cross_r = r0 + t * (r1 - r0);
                            }
                        }
                    }
                    let final_r = cross_r.max(r_disk_px);
                    (final_r, zone_i, lawn_i, snr, true)
                }
            };

        let halo_diameter_px = 2.0 * halo_radius_px;
        let halo_diameter_mm = halo_diameter_px * px_mm;
        let zone_width_mm = ((halo_diameter_mm - d_mm) * 0.5).max(0.0);
        let bp = spec
            .breakpoints
            .as_ref()
            .or(params.default_breakpoints.as_ref());
        let category = categorize_susceptibility(halo_diameter_mm, bp);

        disk_results.push(KirbyBauerDiskResult {
            disk_id: spec.disk_id.clone(),
            antibiotic_name: spec.antibiotic_name.clone(),
            center_x: cx,
            center_y: cy,
            disk_diameter_px: 2.0 * r_disk_px,
            disk_diameter_mm: d_mm,
            halo_radius_px,
            halo_diameter_px,
            halo_diameter_mm,
            zone_width_mm,
            zone_intensity,
            lawn_intensity,
            contrast_snr,
            has_clearing_zone,
            category,
            radial_profile: profile,
        });
    }

    let mut dig = DigestBuilder::new();
    dig.push_str("kirby_bauer_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_f64(px_mm);
    dig.push_usize(disk_results.len());
    for d in &disk_results {
        dig.push_str(&d.disk_id);
        dig.push_f64(d.center_x);
        dig.push_f64(d.center_y);
        dig.push_f64(d.halo_diameter_mm);
        dig.push_f64(d.zone_intensity);
        dig.push_f64(d.lawn_intensity);
        dig.push_bool(d.has_clearing_zone);
        dig.push_u8(d.category as u8);
    }

    Ok(KirbyBauerReport {
        width,
        height,
        pixel_size_mm: px_mm,
        disk_count: disk_results.len(),
        disks: disk_results,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 2. Viral Plaque / Focus-Forming Unit (PFU / FFU) Assay
// ===========================================================================

/// Mode of viral infectivity readout (Plaque-Forming Units vs Focus-Forming Units).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ViralAssayMode {
    #[default]
    PlaquePfu,
    FocusFfu,
}

fn default_inoculum_ml() -> f64 {
    0.1
}
fn default_dilution_fraction() -> f64 {
    1.0
}
fn default_replicate_group() -> String {
    "default".to_string()
}

/// Specification for one dish or plate well in a viral plaque / FFU assay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViralPlaqueWellSpec {
    pub well_id: String,
    pub center_x: f64,
    pub center_y: f64,
    pub radius_px: f64,
    /// Fraction of viral stock applied (e.g. `1e-4` for a `10^-4` serial dilution; `0 < d <= 1`).
    #[serde(default = "default_dilution_fraction")]
    pub dilution_fraction: f64,
    /// Inoculum volume plated into the well in milliliters (e.g. `0.1` or `0.2` mL).
    #[serde(default = "default_inoculum_ml")]
    pub inoculum_volume_ml: f64,
    /// Replicate / sample group identifier for mean ± SD and pooled serial-dilution aggregation.
    #[serde(default = "default_replicate_group")]
    pub replicate_group: String,
}

fn default_vp_rim_exclusion() -> f64 {
    0.10
}
fn default_true() -> bool {
    true
}
fn default_vp_min_area() -> usize {
    12
}
fn default_vp_max_area() -> usize {
    50_000
}
fn default_vp_min_circ() -> f64 {
    0.25
}
fn default_vp_h_max() -> f64 {
    1.2
}
fn default_vp_countable_min() -> usize {
    1
}
fn default_vp_countable_max() -> usize {
    1000
}
fn default_vp_pixel_size_mm() -> f64 {
    0.1
}

/// Parameters for viral plaque / FFU counting and serial-dilution titer back-calculation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViralPlaqueParams {
    #[serde(default)]
    pub assay_mode: ViralAssayMode,
    /// `true` for bright clearing plaques on a dark crystal-violet monolayer (or bright FFU).
    #[serde(default = "default_true")]
    pub bright_plaques_on_dark_bg: bool,
    /// Fraction of well radius excluded inward from rim to reject meniscus shadows (default `0.10`).
    #[serde(default = "default_vp_rim_exclusion")]
    pub rim_exclusion_fraction: f64,
    #[serde(default = "default_vp_min_area")]
    pub min_plaque_area_px: usize,
    #[serde(default = "default_vp_max_area")]
    pub max_plaque_area_px: usize,
    #[serde(default = "default_vp_min_circ")]
    pub min_circularity: f64,
    #[serde(default = "default_vp_h_max")]
    pub h_maxima_h: f64,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default = "default_vp_countable_min")]
    pub countable_min: usize,
    #[serde(default = "default_vp_countable_max")]
    pub countable_max: usize,
    #[serde(default = "default_vp_pixel_size_mm")]
    pub pixel_size_mm: f64,
    /// Optional multi-well specifications. If empty, the full image is treated as a single dish.
    #[serde(default)]
    pub wells: Vec<ViralPlaqueWellSpec>,
    /// Dilution fraction used when `wells` is empty (single-dish mode, default `1.0`).
    #[serde(default = "default_dilution_fraction")]
    pub single_dish_dilution_fraction: f64,
    /// Inoculum volume (mL) used when `wells` is empty (single-dish mode, default `0.1`).
    #[serde(default = "default_inoculum_ml")]
    pub single_dish_inoculum_volume_ml: f64,
}

impl Default for ViralPlaqueParams {
    fn default() -> Self {
        Self {
            assay_mode: ViralAssayMode::PlaquePfu,
            bright_plaques_on_dark_bg: true,
            rim_exclusion_fraction: default_vp_rim_exclusion(),
            min_plaque_area_px: default_vp_min_area(),
            max_plaque_area_px: default_vp_max_area(),
            min_circularity: default_vp_min_circ(),
            h_maxima_h: default_vp_h_max(),
            manual_threshold: None,
            countable_min: default_vp_countable_min(),
            countable_max: default_vp_countable_max(),
            pixel_size_mm: default_vp_pixel_size_mm(),
            wells: Vec::new(),
            single_dish_dilution_fraction: default_dilution_fraction(),
            single_dish_inoculum_volume_ml: default_inoculum_ml(),
        }
    }
}

/// One detected plaque or fluorescent focus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlaqueObject {
    pub plaque_id: u32,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub area_mm2: f64,
    pub equivalent_diameter_mm: f64,
    pub circularity: f64,
}

/// Per-well viral plaque / FFU counting and titer result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViralPlaqueWellResult {
    pub well_id: String,
    pub replicate_group: String,
    pub dilution_fraction: f64,
    pub inoculum_volume_ml: f64,
    pub effective_well_area_px: usize,
    pub plaque_count: usize,
    pub in_countable_range: bool,
    pub pfu_per_ml: f64,
    pub ffu_per_ml: f64,
    pub mean_plaque_diameter_mm: f64,
    pub pct_lysed_area: f64,
    pub plaques: Vec<PlaqueObject>,
}

/// Replicate-group summary combining serial-dilution wells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViralReplicateSummary {
    pub replicate_group: String,
    pub countable_well_count: usize,
    pub total_plaques_counted: usize,
    pub mean_titer_per_ml: f64,
    pub sd_titer_per_ml: f64,
    pub cv_pct: f64,
    /// Exact Poisson maximum-likelihood pooled titer across serial dilutions: `sum(N_i) / sum(d_i * V_i)`.
    pub pooled_titer_per_ml: f64,
}

/// Complete viral plaque / FFU assay report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ViralPlaqueReport {
    pub width: usize,
    pub height: usize,
    pub assay_mode: ViralAssayMode,
    pub well_count: usize,
    pub wells: Vec<ViralPlaqueWellResult>,
    pub replicate_summaries: Vec<ViralReplicateSummary>,
    pub overall_mean_pfu_per_ml: f64,
    pub overall_sd_pfu_per_ml: f64,
    pub overall_mean_ffu_per_ml: f64,
    pub overall_sd_ffu_per_ml: f64,
    pub overall_pooled_titer_per_ml: f64,
    pub report_sha256: String,
}

/// Count viral plaques or fluorescent foci (FFU) across a single dish or multi-well plate,
/// excluding well-rim meniscus artifacts and back-calculating exact `pfu_per_ml` / `ffu_per_ml`.
pub fn analyze_viral_plaque(
    image: &[f32],
    width: usize,
    height: usize,
    params: &ViralPlaqueParams,
) -> EngineResult<ViralPlaqueReport> {
    validate_dims(width, height, image.len())?;
    if !params.pixel_size_mm.is_finite() || params.pixel_size_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_mm must be finite and positive".into(),
        ));
    }
    if !params.rim_exclusion_fraction.is_finite()
        || params.rim_exclusion_fraction < 0.0
        || params.rim_exclusion_fraction >= 0.9
    {
        return Err(EngineError::InvalidInput(
            "rim_exclusion_fraction must lie in [0.0, 0.9)".into(),
        ));
    }

    let img = sanitize_f32_to_f64(image);
    let px_mm = params.pixel_size_mm;
    let px_area_mm2 = px_mm * px_mm;

    let specs: Vec<ViralPlaqueWellSpec> = if params.wells.is_empty() {
        vec![ViralPlaqueWellSpec {
            well_id: "DISH1".to_string(),
            center_x: 0.5 * ((width - 1) as f64),
            center_y: 0.5 * ((height - 1) as f64),
            radius_px: 0.5 * (width.min(height) as f64),
            dilution_fraction: params.single_dish_dilution_fraction,
            inoculum_volume_ml: params.single_dish_inoculum_volume_ml,
            replicate_group: default_replicate_group(),
        }]
    } else {
        params.wells.clone()
    };

    for w in &specs {
        if !w.dilution_fraction.is_finite()
            || w.dilution_fraction <= 0.0
            || w.dilution_fraction > 1.0
        {
            return Err(EngineError::InvalidInput(format!(
                "well {} dilution_fraction must be in (0, 1]",
                w.well_id
            )));
        }
        if !w.inoculum_volume_ml.is_finite() || w.inoculum_volume_ml <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "well {} inoculum_volume_ml must be > 0",
                w.well_id
            )));
        }
        if !w.radius_px.is_finite() || w.radius_px <= 1.0 {
            return Err(EngineError::InvalidInput(format!(
                "well {} radius_px must be > 1",
                w.well_id
            )));
        }
    }

    let mut well_results = Vec::with_capacity(specs.len());

    for spec in &specs {
        let r_eff = (spec.radius_px * (1.0 - params.rim_exclusion_fraction)).max(1.0);
        let r_eff2 = r_eff * r_eff;
        let x0 =
            (det_floor(spec.center_x - r_eff) as isize).clamp(0, (width - 1) as isize) as usize;
        let x1 = (det_ceil(spec.center_x + r_eff) as isize).clamp(0, (width - 1) as isize) as usize;
        let y0 =
            (det_floor(spec.center_y - r_eff) as isize).clamp(0, (height - 1) as isize) as usize;
        let y1 =
            (det_ceil(spec.center_y + r_eff) as isize).clamp(0, (height - 1) as isize) as usize;
        let cw = x1 - x0 + 1;
        let ch = y1 - y0 + 1;

        let mut roi_mask = vec![false; cw * ch];
        let mut roi_raw = Vec::new();
        for y in 0..ch {
            let gy = (y + y0) as f64;
            let dy = gy - spec.center_y;
            for x in 0..cw {
                let gx = (x + x0) as f64;
                let dx = gx - spec.center_x;
                if dx * dx + dy * dy <= r_eff2 {
                    roi_mask[y * cw + x] = true;
                    roi_raw.push(img[(y + y0) * width + (x + x0)]);
                }
            }
        }
        let well_area_px = roi_raw.len();
        if well_area_px == 0 {
            well_results.push(ViralPlaqueWellResult {
                well_id: spec.well_id.clone(),
                replicate_group: spec.replicate_group.clone(),
                dilution_fraction: spec.dilution_fraction,
                inoculum_volume_ml: spec.inoculum_volume_ml,
                effective_well_area_px: 0,
                plaque_count: 0,
                in_countable_range: false,
                pfu_per_ml: 0.0,
                ffu_per_ml: 0.0,
                mean_plaque_diameter_mm: 0.0,
                pct_lysed_area: 0.0,
                plaques: Vec::new(),
            });
            continue;
        }

        let bg_ref = if params.bright_plaques_on_dark_bg {
            percentile_f64(&roi_raw, 25.0).unwrap_or(0.0)
        } else {
            percentile_f64(&roi_raw, 75.0).unwrap_or(255.0)
        };

        let mut sig = vec![0.0_f64; cw * ch];
        let mut sig_vals = Vec::with_capacity(well_area_px);
        for y in 0..ch {
            for x in 0..cw {
                let idx = y * cw + x;
                if !roi_mask[idx] {
                    continue;
                }
                let raw = img[(y + y0) * width + (x + x0)];
                let s = if params.bright_plaques_on_dark_bg {
                    (raw - bg_ref).max(0.0)
                } else {
                    (bg_ref - raw).max(0.0)
                };
                sig[idx] = s;
                sig_vals.push(s);
            }
        }

        let thresh = match params.manual_threshold {
            Some(t) if t.is_finite() => t,
            _ => robust_signal_threshold(&sig_vals, 4.5, 1e-3),
        };

        let fg_raw: Vec<bool> = (0..(cw * ch))
            .map(|i| roi_mask[i] && sig[i] > thresh)
            .collect();
        let fg = if params.min_plaque_area_px >= 9 {
            binary_open(&fg_raw, cw, ch, 1)
        } else {
            fg_raw
        };

        let (labels, _) = watershed_split_binary(
            &fg,
            cw,
            ch,
            params.h_maxima_h,
            params.min_plaque_area_px,
            params.max_plaque_area_px,
        );
        let reg_stats = compute_label_region_stats(&labels, cw, ch);

        let mut plaques = Vec::new();
        let mut total_lysed_px = 0usize;
        let mut diam_sum = NeumaierSum::new();
        let mut next_pid = 0u32;

        for reg in reg_stats.values() {
            if reg.circularity < params.min_circularity {
                continue;
            }
            next_pid += 1;
            let area_mm2 = (reg.area_px as f64) * px_area_mm2;
            let eq_diam_mm = 2.0 * det_sqrt(area_mm2 / PI);
            total_lysed_px += reg.area_px;
            diam_sum.add(eq_diam_mm);
            plaques.push(PlaqueObject {
                plaque_id: next_pid,
                centroid_x: reg.centroid_x + (x0 as f64),
                centroid_y: reg.centroid_y + (y0 as f64),
                area_px: reg.area_px,
                area_mm2,
                equivalent_diameter_mm: eq_diam_mm,
                circularity: reg.circularity,
            });
        }

        let count = plaques.len();
        let denom = spec.dilution_fraction * spec.inoculum_volume_ml;
        let titer = (count as f64) / denom;
        let in_countable = count >= params.countable_min && count <= params.countable_max;

        well_results.push(ViralPlaqueWellResult {
            well_id: spec.well_id.clone(),
            replicate_group: spec.replicate_group.clone(),
            dilution_fraction: spec.dilution_fraction,
            inoculum_volume_ml: spec.inoculum_volume_ml,
            effective_well_area_px: well_area_px,
            plaque_count: count,
            in_countable_range: in_countable,
            pfu_per_ml: titer,
            ffu_per_ml: titer,
            mean_plaque_diameter_mm: if count > 0 {
                diam_sum.total() / (count as f64)
            } else {
                0.0
            },
            pct_lysed_area: 100.0 * (total_lysed_px as f64) / (well_area_px as f64),
            plaques,
        });
    }

    // Aggregate replicate groups (deterministic BTreeMap order)
    let mut grouped: BTreeMap<String, Vec<&ViralPlaqueWellResult>> = BTreeMap::new();
    for w in &well_results {
        grouped
            .entry(w.replicate_group.clone())
            .or_default()
            .push(w);
    }
    let mut replicate_summaries = Vec::with_capacity(grouped.len());
    for (group, wells) in grouped {
        let countable: Vec<&&ViralPlaqueWellResult> =
            wells.iter().filter(|w| w.in_countable_range).collect();
        let titers: Vec<f64> = countable.iter().map(|w| w.pfu_per_ml).collect();
        let (mean_t, sd_t) = mean_std_f64(&titers).unwrap_or((0.0, 0.0));
        let cv_pct = if mean_t > 0.0 {
            100.0 * sd_t / mean_t
        } else {
            0.0
        };
        let mut total_n = 0usize;
        let mut total_eff_vol = NeumaierSum::new();
        for w in &countable {
            total_n += w.plaque_count;
            total_eff_vol.add(w.dilution_fraction * w.inoculum_volume_ml);
        }
        let pooled = if total_eff_vol.total() > 0.0 {
            (total_n as f64) / total_eff_vol.total()
        } else {
            0.0
        };
        replicate_summaries.push(ViralReplicateSummary {
            replicate_group: group,
            countable_well_count: countable.len(),
            total_plaques_counted: total_n,
            mean_titer_per_ml: mean_t,
            sd_titer_per_ml: sd_t,
            cv_pct,
            pooled_titer_per_ml: pooled,
        });
    }

    let all_countable_titers: Vec<f64> = well_results
        .iter()
        .filter(|w| w.in_countable_range)
        .map(|w| w.pfu_per_ml)
        .collect();
    let (overall_mean, overall_sd) = mean_std_f64(&all_countable_titers).unwrap_or((0.0, 0.0));
    let mut all_n = 0usize;
    let mut all_vol = NeumaierSum::new();
    for w in well_results.iter().filter(|w| w.in_countable_range) {
        all_n += w.plaque_count;
        all_vol.add(w.dilution_fraction * w.inoculum_volume_ml);
    }
    let overall_pooled = if all_vol.total() > 0.0 {
        (all_n as f64) / all_vol.total()
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("viral_plaque_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_u8(params.assay_mode as u8);
    dig.push_usize(well_results.len());
    for w in &well_results {
        dig.push_str(&w.well_id);
        dig.push_usize(w.plaque_count);
        dig.push_f64(w.pfu_per_ml);
        dig.push_f64(w.pct_lysed_area);
    }
    dig.push_f64(overall_mean);
    dig.push_f64(overall_sd);
    dig.push_f64(overall_pooled);

    Ok(ViralPlaqueReport {
        width,
        height,
        assay_mode: params.assay_mode,
        well_count: well_results.len(),
        wells: well_results,
        replicate_summaries,
        overall_mean_pfu_per_ml: overall_mean,
        overall_sd_pfu_per_ml: overall_sd,
        overall_mean_ffu_per_ml: overall_mean,
        overall_sd_ffu_per_ml: overall_sd,
        overall_pooled_titer_per_ml: overall_pooled,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 3. Blue–White (X-Gal) & Dual-Channel GFP Colony Screening
// ===========================================================================

/// Colony screening modality.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColonyScreeningMode {
    #[default]
    #[serde(rename = "xgal_blue_white")]
    XGalBlueWhite,
    DualChannelGfp,
}

/// Classification label assigned to each screened colony.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColonyClass {
    Blue,
    White,
    GfpPositive,
    GfpNegative,
}

fn default_cs_min_area() -> usize {
    12
}
fn default_cs_max_area() -> usize {
    20_000
}
fn default_cs_h_max() -> f64 {
    1.2
}
fn default_cs_blue_chroma() -> f64 {
    0.08
}
fn default_cs_gfp_snr() -> f64 {
    5.0
}

/// Parameters for X-Gal Blue–White and dual-channel GFP colony screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColonyScreeningParams {
    /// Minimum colony pixel area (default `12`).
    #[serde(default = "default_cs_min_area")]
    pub min_colony_area_px: usize,
    /// Maximum colony pixel area (default `20000`).
    #[serde(default = "default_cs_max_area")]
    pub max_colony_area_px: usize,
    /// H-maxima depth for watershed splitting of touching colonies (default `1.2`).
    #[serde(default = "default_cs_h_max")]
    pub h_maxima_h: f64,
    /// Optional circular dish ROI `[center_x, center_y, radius_px]`.
    #[serde(default)]
    pub plate_roi: Option<[f64; 3]>,
    /// Rim exclusion fraction applied to `plate_roi` (default `0.05`).
    #[serde(default)]
    pub rim_exclusion_fraction: f64,
    /// Minimum normalized blue chrominance `(B - R) / (R + G + B)` for X-Gal blue colonies (default `0.08`).
    #[serde(default = "default_cs_blue_chroma")]
    pub blue_chrominance_threshold: f64,
    /// Optional manual agar-color distance threshold (X-Gal) or total-channel signal threshold (GFP).
    #[serde(default)]
    pub manual_detection_threshold: Option<f64>,
    /// For GFP screening: `true` if colonies in `total_channel` are bright on dark background;
    /// `false` if dark on brightfield background (default `true`).
    #[serde(default = "default_true")]
    pub bright_colonies_in_total_channel: bool,
    /// Minimum GFP SNR above background to classify a colony as GFP+ (default `5.0`).
    #[serde(default = "default_cs_gfp_snr")]
    pub min_gfp_snr: f64,
    /// Optional explicit GFP mean-above-background threshold for GFP+ classification.
    #[serde(default)]
    pub manual_gfp_threshold: Option<f64>,
}

impl Default for ColonyScreeningParams {
    fn default() -> Self {
        Self {
            min_colony_area_px: default_cs_min_area(),
            max_colony_area_px: default_cs_max_area(),
            h_maxima_h: default_cs_h_max(),
            plate_roi: None,
            rim_exclusion_fraction: 0.05,
            blue_chrominance_threshold: default_cs_blue_chroma(),
            manual_detection_threshold: None,
            bright_colonies_in_total_channel: true,
            min_gfp_snr: default_cs_gfp_snr(),
            manual_gfp_threshold: None,
        }
    }
}

/// Per-colony record emitted by Blue–White or GFP colony screening.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScreenedColonyRecord {
    pub colony_id: u32,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub equivalent_diameter_px: f64,
    pub circularity: f64,
    pub classification: ColonyClass,
    /// `true` for `Blue` (X-Gal lacZ+) or `GfpPositive`.
    pub is_positive: bool,
    pub mean_rgb: Option<[f64; 3]>,
    pub blue_chrominance: Option<f64>,
    pub gfp_mean_above_bg: Option<f64>,
    pub gfp_snr: Option<f64>,
}

/// Complete Blue–White or GFP colony screening report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColonyScreeningReport {
    pub mode: ColonyScreeningMode,
    pub width: usize,
    pub height: usize,
    pub total_colonies: usize,
    /// Blue count (X-Gal) or GFP+ count (GFP mode).
    pub positive_count: usize,
    /// White count (X-Gal) or GFP- count (GFP mode).
    pub negative_count: usize,
    pub positive_pct: f64,
    pub negative_pct: f64,
    pub blue_count: Option<usize>,
    pub white_count: Option<usize>,
    pub gfp_positive_count: Option<usize>,
    pub gfp_negative_count: Option<usize>,
    pub colonies: Vec<ScreenedColonyRecord>,
    pub report_sha256: String,
}

fn build_plate_mask(
    width: usize,
    height: usize,
    plate_roi: Option<[f64; 3]>,
    rim_excl: f64,
) -> Vec<bool> {
    let n = width * height;
    let Some([cx, cy, r]) = plate_roi else {
        return vec![true; n];
    };
    let r_eff = (r * (1.0 - rim_excl.clamp(0.0, 0.85))).max(1.0);
    let r2 = r_eff * r_eff;
    let mut mask = vec![false; n];
    for y in 0..height {
        let dy = (y as f64) - cy;
        for x in 0..width {
            let dx = (x as f64) - cx;
            if dx * dx + dy * dy <= r2 {
                mask[y * width + x] = true;
            }
        }
    }
    mask
}

/// Perform X-Gal Blue–White RGB chrominance colony screening on planar RGB channels.
pub fn analyze_colony_screening_xgal(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params: &ColonyScreeningParams,
) -> EngineResult<ColonyScreeningReport> {
    let n = validate_dims(width, height, r.len())?;
    validate_dims(width, height, g.len())?;
    validate_dims(width, height, b.len())?;

    let rf = sanitize_f32_to_f64(r);
    let gf = sanitize_f32_to_f64(g);
    let bf = sanitize_f32_to_f64(b);
    let roi_mask = build_plate_mask(
        width,
        height,
        params.plate_roi,
        params.rim_exclusion_fraction,
    );

    // Estimate agar plate RGB background from ROI medians
    let mut rr = Vec::new();
    let mut gg = Vec::new();
    let mut bb = Vec::new();
    for i in 0..n {
        if roi_mask[i] {
            rr.push(rf[i]);
            gg.push(gf[i]);
            bb.push(bf[i]);
        }
    }
    if rr.is_empty() {
        return Err(EngineError::EmptyData("plate ROI has zero pixels".into()));
    }
    let bg_r = median_f64(&rr).unwrap_or(200.0);
    let bg_g = median_f64(&gg).unwrap_or(200.0);
    let bg_b = median_f64(&bb).unwrap_or(200.0);

    // Color distance from agar background separates BOTH blue colonies and white/cream colonies!
    let mut dist_map = vec![0.0_f64; n];
    let mut roi_dists = Vec::with_capacity(rr.len());
    for i in 0..n {
        if !roi_mask[i] {
            continue;
        }
        let dr = rf[i] - bg_r;
        let dg = gf[i] - bg_g;
        let db = bf[i] - bg_b;
        let d = det_sqrt(dr * dr + dg * dg + db * db);
        dist_map[i] = d;
        roi_dists.push(d);
    }

    let thresh = match params.manual_detection_threshold {
        Some(t) if t.is_finite() => t,
        _ => robust_signal_threshold(&roi_dists, 5.0, 6.0),
    };

    let fg_raw: Vec<bool> = (0..n)
        .map(|i| roi_mask[i] && dist_map[i] > thresh)
        .collect();
    let fg = if params.min_colony_area_px >= 9 {
        binary_open(&fg_raw, width, height, 1)
    } else {
        fg_raw
    };

    let (labels, _) = watershed_split_binary(
        &fg,
        width,
        height,
        params.h_maxima_h,
        params.min_colony_area_px,
        params.max_colony_area_px,
    );
    let stats = compute_label_region_stats(&labels, width, height);

    // Accumulate mean RGB per colony
    let mut rgb_sums: BTreeMap<u32, (NeumaierSum, NeumaierSum, NeumaierSum, usize)> =
        BTreeMap::new();
    for i in 0..n {
        let l = labels[i];
        if l == 0 {
            continue;
        }
        let e = rgb_sums.entry(l).or_insert_with(|| {
            (
                NeumaierSum::new(),
                NeumaierSum::new(),
                NeumaierSum::new(),
                0,
            )
        });
        e.0.add(rf[i]);
        e.1.add(gf[i]);
        e.2.add(bf[i]);
        e.3 += 1;
    }

    let bg_chroma = (bg_b - bg_r) / (bg_r + bg_g + bg_b).max(1.0);
    let mut colonies = Vec::with_capacity(stats.len());
    let mut blue_count = 0usize;
    let mut white_count = 0usize;

    for (cid_idx, (label, reg)) in stats.iter().enumerate() {
        let Some((sr, sg, sb, cnt)) = rgb_sums.get(label) else {
            continue;
        };
        let inv = 1.0 / ((*cnt).max(1) as f64);
        let mr = sr.total() * inv;
        let mg = sg.total() * inv;
        let mb = sb.total() * inv;
        let chroma = (mb - mr) / (mr + mg + mb).max(1.0);
        let rel_chroma = chroma - bg_chroma.max(0.0);
        let is_blue = rel_chroma >= params.blue_chrominance_threshold;
        if is_blue {
            blue_count += 1;
        } else {
            white_count += 1;
        }
        colonies.push(ScreenedColonyRecord {
            colony_id: (cid_idx + 1) as u32,
            centroid_x: reg.centroid_x,
            centroid_y: reg.centroid_y,
            area_px: reg.area_px,
            equivalent_diameter_px: 2.0 * det_sqrt((reg.area_px as f64) / PI),
            circularity: reg.circularity,
            classification: if is_blue {
                ColonyClass::Blue
            } else {
                ColonyClass::White
            },
            is_positive: is_blue,
            mean_rgb: Some([mr, mg, mb]),
            blue_chrominance: Some(chroma),
            gfp_mean_above_bg: None,
            gfp_snr: None,
        });
    }

    let total = colonies.len();
    let positive_pct = if total > 0 {
        100.0 * (blue_count as f64) / (total as f64)
    } else {
        0.0
    };
    let negative_pct = if total > 0 {
        100.0 * (white_count as f64) / (total as f64)
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("colony_screening_xgal_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_usize(total);
    dig.push_usize(blue_count);
    dig.push_usize(white_count);
    for c in &colonies {
        dig.push_u32(c.colony_id);
        dig.push_f64(c.centroid_x);
        dig.push_f64(c.centroid_y);
        dig.push_usize(c.area_px);
        dig.push_bool(c.is_positive);
        dig.push_opt_f64(c.blue_chrominance);
    }

    Ok(ColonyScreeningReport {
        mode: ColonyScreeningMode::XGalBlueWhite,
        width,
        height,
        total_colonies: total,
        positive_count: blue_count,
        negative_count: white_count,
        positive_pct,
        negative_pct,
        blue_count: Some(blue_count),
        white_count: Some(white_count),
        gfp_positive_count: None,
        gfp_negative_count: None,
        colonies,
        report_sha256: dig.finish(),
    })
}

/// Perform dual-channel GFP+ / GFP- fluorescence colony screening using a total-colony
/// channel (brightfield or darkfield/transmitted) paired with a GFP fluorescence channel.
pub fn analyze_colony_screening_gfp(
    total_channel: &[f32],
    gfp_channel: &[f32],
    width: usize,
    height: usize,
    params: &ColonyScreeningParams,
) -> EngineResult<ColonyScreeningReport> {
    let n = validate_dims(width, height, total_channel.len())?;
    validate_dims(width, height, gfp_channel.len())?;

    let tot = sanitize_f32_to_f64(total_channel);
    let gfp = sanitize_f32_to_f64(gfp_channel);
    let roi_mask = build_plate_mask(
        width,
        height,
        params.plate_roi,
        params.rim_exclusion_fraction,
    );

    let mut tot_roi = Vec::new();
    for i in 0..n {
        if roi_mask[i] {
            tot_roi.push(tot[i]);
        }
    }
    if tot_roi.is_empty() {
        return Err(EngineError::EmptyData("plate ROI has zero pixels".into()));
    }

    let bg_tot = if params.bright_colonies_in_total_channel {
        percentile_f64(&tot_roi, 20.0).unwrap_or(0.0)
    } else {
        percentile_f64(&tot_roi, 80.0).unwrap_or(255.0)
    };

    let mut sig = vec![0.0_f64; n];
    let mut sig_roi = Vec::with_capacity(tot_roi.len());
    for i in 0..n {
        if !roi_mask[i] {
            continue;
        }
        let s = if params.bright_colonies_in_total_channel {
            (tot[i] - bg_tot).max(0.0)
        } else {
            (bg_tot - tot[i]).max(0.0)
        };
        sig[i] = s;
        sig_roi.push(s);
    }

    let thresh = match params.manual_detection_threshold {
        Some(t) if t.is_finite() => t,
        _ => robust_signal_threshold(&sig_roi, 4.5, 1e-3),
    };
    let fg_raw: Vec<bool> = (0..n).map(|i| roi_mask[i] && sig[i] > thresh).collect();
    let fg = if params.min_colony_area_px >= 9 {
        binary_open(&fg_raw, width, height, 1)
    } else {
        fg_raw
    };

    let (labels, _) = watershed_split_binary(
        &fg,
        width,
        height,
        params.h_maxima_h,
        params.min_colony_area_px,
        params.max_colony_area_px,
    );
    let stats = compute_label_region_stats(&labels, width, height);

    // Estimate GFP background and noise strictly from non-colony ROI pixels
    let mut gfp_bg_vals = Vec::new();
    for i in 0..n {
        if roi_mask[i] && labels[i] == 0 {
            gfp_bg_vals.push(gfp[i]);
        }
    }
    let gfp_bg = median_f64(&gfp_bg_vals).unwrap_or(0.0);
    let gfp_sigma = mad_sigma_f64(&gfp_bg_vals).unwrap_or(0.0).max(1e-3);

    let mut gfp_sums: BTreeMap<u32, (NeumaierSum, usize)> = BTreeMap::new();
    for i in 0..n {
        let l = labels[i];
        if l == 0 {
            continue;
        }
        let e = gfp_sums.entry(l).or_insert_with(|| (NeumaierSum::new(), 0));
        e.0.add(gfp[i] - gfp_bg);
        e.1 += 1;
    }

    let mut colony_gfp_means = Vec::with_capacity(stats.len());
    for label in stats.keys() {
        let mean_g = gfp_sums
            .get(label)
            .map(|(s, c)| s.total() / ((*c).max(1) as f64))
            .unwrap_or(0.0);
        colony_gfp_means.push(mean_g);
    }

    let gfp_noise_floor = params.min_gfp_snr * gfp_sigma;
    let gfp_thresh = match params.manual_gfp_threshold {
        Some(t) if t.is_finite() => t,
        _ => {
            if colony_gfp_means.len() >= 4 {
                let min_m = colony_gfp_means
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let max_m = colony_gfp_means
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                if max_m - min_m > 2.0 * gfp_noise_floor && min_m < gfp_noise_floor {
                    threshold_otsu(&colony_gfp_means)
                        .unwrap_or(gfp_noise_floor)
                        .max(gfp_noise_floor)
                } else {
                    gfp_noise_floor
                }
            } else {
                gfp_noise_floor
            }
        }
    };

    let mut colonies = Vec::with_capacity(stats.len());
    let mut gfp_pos = 0usize;
    let mut gfp_neg = 0usize;

    for (idx, (label, reg)) in stats.iter().enumerate() {
        let mean_above = gfp_sums
            .get(label)
            .map(|(s, c)| s.total() / ((*c).max(1) as f64))
            .unwrap_or(0.0);
        let snr = mean_above / gfp_sigma;
        let is_pos = mean_above >= gfp_thresh && snr >= params.min_gfp_snr;
        if is_pos {
            gfp_pos += 1;
        } else {
            gfp_neg += 1;
        }
        colonies.push(ScreenedColonyRecord {
            colony_id: (idx + 1) as u32,
            centroid_x: reg.centroid_x,
            centroid_y: reg.centroid_y,
            area_px: reg.area_px,
            equivalent_diameter_px: 2.0 * det_sqrt((reg.area_px as f64) / PI),
            circularity: reg.circularity,
            classification: if is_pos {
                ColonyClass::GfpPositive
            } else {
                ColonyClass::GfpNegative
            },
            is_positive: is_pos,
            mean_rgb: None,
            blue_chrominance: None,
            gfp_mean_above_bg: Some(mean_above),
            gfp_snr: Some(snr),
        });
    }

    let total = colonies.len();
    let positive_pct = if total > 0 {
        100.0 * (gfp_pos as f64) / (total as f64)
    } else {
        0.0
    };
    let negative_pct = if total > 0 {
        100.0 * (gfp_neg as f64) / (total as f64)
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("colony_screening_gfp_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_usize(total);
    dig.push_usize(gfp_pos);
    dig.push_usize(gfp_neg);
    for c in &colonies {
        dig.push_u32(c.colony_id);
        dig.push_f64(c.centroid_x);
        dig.push_f64(c.centroid_y);
        dig.push_usize(c.area_px);
        dig.push_bool(c.is_positive);
        dig.push_opt_f64(c.gfp_mean_above_bg);
    }

    Ok(ColonyScreeningReport {
        mode: ColonyScreeningMode::DualChannelGfp,
        width,
        height,
        total_colonies: total,
        positive_count: gfp_pos,
        negative_count: gfp_neg,
        positive_pct,
        negative_pct,
        blue_count: None,
        white_count: None,
        gfp_positive_count: Some(gfp_pos),
        gfp_negative_count: Some(gfp_neg),
        colonies,
        report_sha256: dig.finish(),
    })
}

/// Unified input wrapper for `analyze_colony_screening`.
pub enum ColonyScreeningInput<'a> {
    XGalRgb {
        r: &'a [f32],
        g: &'a [f32],
        b: &'a [f32],
    },
    DualChannelGfp {
        total_channel: &'a [f32],
        gfp_channel: &'a [f32],
    },
}

/// Unified entry point for X-Gal Blue–White and dual-channel GFP colony screening.
pub fn analyze_colony_screening(
    input: &ColonyScreeningInput<'_>,
    width: usize,
    height: usize,
    params: &ColonyScreeningParams,
) -> EngineResult<ColonyScreeningReport> {
    match input {
        ColonyScreeningInput::XGalRgb { r, g, b } => {
            analyze_colony_screening_xgal(r, g, b, width, height, params)
        }
        ColonyScreeningInput::DualChannelGfp {
            total_channel,
            gfp_channel,
        } => analyze_colony_screening_gfp(total_channel, gfp_channel, width, height, params),
    }
}

// ===========================================================================
// 4. 96-Well / Single-Well ELISPOT & 2/3-Color FluoroSpot
// ===========================================================================

/// Assay polarity / channel mode for ELISPOT vs multi-color FluoroSpot.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EliSpotMode {
    /// Single-channel brightfield ELISPOT (dark chromogenic spots on light membrane).
    #[default]
    #[serde(rename = "brightfield_elispot")]
    BrightfieldEliSpot,
    /// 2- or 3-color fluorescence FluoroSpot (bright spots on dark membrane).
    #[serde(rename = "fluorospot")]
    FluoroSpot,
}

/// Explicit well specification for ELISPOT / FluoroSpot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotWellSpec {
    pub well_id: String,
    pub center_x: f64,
    pub center_y: f64,
    pub radius_px: f64,
    pub cells_seeded: f64,
}

/// Regular grid layout (e.g., 96-well `8x12` plate) for automated ELISPOT / FluoroSpot scoring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotGridSpec {
    pub rows: usize,
    pub cols: usize,
    pub origin_x: f64,
    pub origin_y: f64,
    pub pitch_x: f64,
    pub pitch_y: f64,
    pub well_radius_px: f64,
    pub cells_seeded_per_well: f64,
}

fn default_eli_pixel_um() -> f64 {
    10.0
}
fn default_eli_rim_excl() -> f64 {
    0.08
}
fn default_eli_min_area() -> usize {
    4
}
fn default_eli_max_area() -> usize {
    4_000
}
fn default_eli_min_snr() -> f64 {
    4.5
}
fn default_eli_h_max() -> f64 {
    1.0
}
fn default_eli_coloc_px() -> f64 {
    3.5
}
fn default_eli_cells_seeded() -> f64 {
    200_000.0
}

/// Parameters for brightfield ELISPOT and 2/3-color FluoroSpot quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotParams {
    #[serde(default)]
    pub mode: EliSpotMode,
    #[serde(default = "default_eli_pixel_um")]
    pub pixel_size_um: f64,
    #[serde(default = "default_eli_rim_excl")]
    pub rim_exclusion_fraction: f64,
    #[serde(default = "default_eli_min_area")]
    pub min_spot_area_px: usize,
    #[serde(default = "default_eli_max_area")]
    pub max_spot_area_px: usize,
    #[serde(default = "default_eli_min_snr")]
    pub min_snr: f64,
    #[serde(default = "default_eli_h_max")]
    pub h_maxima_h: f64,
    /// Optional Gaussian background sigma in pixels (`0` disables high-pass subtraction).
    #[serde(default)]
    pub background_sigma_px: f64,
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    /// Maximum centroid distance (px) for cross-channel FluoroSpot co-expression matching.
    #[serde(default = "default_eli_coloc_px")]
    pub colocalization_radius_px: f64,
    /// Default seeded cell count per well for SFU per `1e6` cells calculation.
    #[serde(default = "default_eli_cells_seeded")]
    pub default_cells_seeded: f64,
    #[serde(default)]
    pub channel_names: Vec<String>,
    /// Optional 96-well / custom grid layout (ignored if `wells` is non-empty).
    #[serde(default)]
    pub grid: Option<EliSpotGridSpec>,
    /// Optional explicit well list (if both `wells` and `grid` are empty, single full-image well).
    #[serde(default)]
    pub wells: Vec<EliSpotWellSpec>,
}

impl Default for EliSpotParams {
    fn default() -> Self {
        Self {
            mode: EliSpotMode::BrightfieldEliSpot,
            pixel_size_um: default_eli_pixel_um(),
            rim_exclusion_fraction: default_eli_rim_excl(),
            min_spot_area_px: default_eli_min_area(),
            max_spot_area_px: default_eli_max_area(),
            min_snr: default_eli_min_snr(),
            h_maxima_h: default_eli_h_max(),
            background_sigma_px: 0.0,
            manual_threshold: None,
            colocalization_radius_px: default_eli_coloc_px(),
            default_cells_seeded: default_eli_cells_seeded(),
            channel_names: Vec::new(),
            grid: None,
            wells: Vec::new(),
        }
    }
}

/// Summary statistics of spot areas (`um2`) in one channel of a well.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotAreaDistribution {
    pub count: usize,
    pub min_um2: f64,
    pub median_um2: f64,
    pub mean_um2: f64,
    pub sd_um2: f64,
    pub p90_um2: f64,
    pub max_um2: f64,
    pub total_area_um2: f64,
}

/// One detected ELISPOT / FluoroSpot spot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotRecord {
    pub spot_id: u32,
    pub channel_index: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub area_um2: f64,
    pub peak_signal: f64,
    pub integrated_signal: f64,
}

/// Cross-channel co-expression breakdown for 2- or 3-color FluoroSpot wells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluoroSpotCoexpression {
    pub ch0_only: usize,
    pub ch1_only: usize,
    pub ch2_only: usize,
    pub ch0_ch1_only: usize,
    pub ch0_ch2_only: usize,
    pub ch1_ch2_only: usize,
    pub triple_positive: usize,
    /// Total cells positive for both channel 0 and channel 1 (including triple-positive).
    pub ch0_ch1_total: usize,
    /// Total cells positive for both channel 0 and channel 2 (including triple-positive).
    pub ch0_ch2_total: usize,
    /// Total cells positive for both channel 1 and channel 2 (including triple-positive).
    pub ch1_ch2_total: usize,
    pub total_unique_events: usize,
    pub dual_positive_sfu_per_million: f64,
    pub triple_positive_sfu_per_million: f64,
}

/// Per-channel quantification inside one ELISPOT / FluoroSpot well.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotChannelResult {
    pub channel_index: usize,
    pub channel_name: String,
    pub spot_count: usize,
    pub sfu_per_million: f64,
    pub area_distribution: SpotAreaDistribution,
    pub spots: Vec<EliSpotRecord>,
}

/// Per-well ELISPOT / FluoroSpot result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotWellResult {
    pub well_id: String,
    pub cells_seeded: f64,
    pub channels: Vec<EliSpotChannelResult>,
    pub coexpression: Option<FluoroSpotCoexpression>,
}

/// Complete ELISPOT / FluoroSpot plate report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EliSpotReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub mode: EliSpotMode,
    pub channel_count: usize,
    pub channel_names: Vec<String>,
    pub well_count: usize,
    pub wells: Vec<EliSpotWellResult>,
    pub total_spots_per_channel: Vec<usize>,
    pub mean_sfu_per_million_per_channel: Vec<f64>,
    pub total_dual_positive_ch0_ch1: usize,
    pub total_triple_positive: usize,
    pub report_sha256: String,
}

fn summarize_spot_areas(areas: &[f64]) -> SpotAreaDistribution {
    if areas.is_empty() {
        return SpotAreaDistribution {
            count: 0,
            min_um2: 0.0,
            median_um2: 0.0,
            mean_um2: 0.0,
            sd_um2: 0.0,
            p90_um2: 0.0,
            max_um2: 0.0,
            total_area_um2: 0.0,
        };
    }
    let (mean_u, sd_u) = mean_std_f64(areas).unwrap_or((0.0, 0.0));
    let mut sum = NeumaierSum::new();
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &a in areas {
        sum.add(a);
        if a < min_v {
            min_v = a;
        }
        if a > max_v {
            max_v = a;
        }
    }
    SpotAreaDistribution {
        count: areas.len(),
        min_um2: min_v,
        median_um2: median_f64(areas).unwrap_or(mean_u),
        mean_um2: mean_u,
        sd_um2: sd_u,
        p90_um2: percentile_f64(areas, 90.0).unwrap_or(max_v),
        max_um2: max_v,
        total_area_um2: sum.total(),
    }
}

/// Deterministic greedy nearest-neighbor 1-to-1 matching between two spot lists within `max_dist`.
fn match_spots_1to1(
    a: &[EliSpotRecord],
    b: &[EliSpotRecord],
    max_dist: f64,
) -> Vec<(usize, usize)> {
    let mut pairs: Vec<(f64, usize, usize)> = Vec::new();
    for (ia, sa) in a.iter().enumerate() {
        for (ib, sb) in b.iter().enumerate() {
            let d = det_hypot(sa.centroid_x - sb.centroid_x, sa.centroid_y - sb.centroid_y);
            if d <= max_dist {
                pairs.push((d, ia, ib));
            }
        }
    }
    pairs.sort_by(|x, y| {
        x.0.total_cmp(&y.0)
            .then_with(|| x.1.cmp(&y.1))
            .then_with(|| x.2.cmp(&y.2))
    });
    let mut used_a = vec![false; a.len()];
    let mut used_b = vec![false; b.len()];
    let mut matched = Vec::new();
    for (_, ia, ib) in pairs {
        if !used_a[ia] && !used_b[ib] {
            used_a[ia] = true;
            used_b[ib] = true;
            matched.push((ia, ib));
        }
    }
    matched
}

fn compute_fluorospot_coexpression(
    channels: &[EliSpotChannelResult],
    max_dist: f64,
    cells_seeded: f64,
) -> Option<FluoroSpotCoexpression> {
    if channels.len() < 2 {
        return None;
    }
    let s0 = &channels[0].spots;
    let s1 = &channels[1].spots;
    let m01 = match_spots_1to1(s0, s1, max_dist);
    let mut c0_to_c1: Vec<Option<usize>> = vec![None; s0.len()];
    let mut c1_matched0 = vec![false; s1.len()];
    for &(i0, i1) in &m01 {
        c0_to_c1[i0] = Some(i1);
        c1_matched0[i1] = true;
    }

    let sfu_scale = if cells_seeded > 0.0 {
        1_000_000.0 / cells_seeded
    } else {
        0.0
    };

    if channels.len() == 2 {
        let ch0_ch1_only = m01.len();
        let ch0_only = s0.len() - ch0_ch1_only;
        let ch1_only = s1.len() - ch0_ch1_only;
        return Some(FluoroSpotCoexpression {
            ch0_only,
            ch1_only,
            ch2_only: 0,
            ch0_ch1_only,
            ch0_ch2_only: 0,
            ch1_ch2_only: 0,
            triple_positive: 0,
            ch0_ch1_total: ch0_ch1_only,
            ch0_ch2_total: 0,
            ch1_ch2_total: 0,
            total_unique_events: ch0_only + ch1_only + ch0_ch1_only,
            dual_positive_sfu_per_million: (ch0_ch1_only as f64) * sfu_scale,
            triple_positive_sfu_per_million: 0.0,
        });
    }

    // 3-color FluoroSpot exact Venn partition
    let s2 = &channels[2].spots;
    let m02 = match_spots_1to1(s0, s2, max_dist);
    let mut c0_to_c2: Vec<Option<usize>> = vec![None; s0.len()];
    let mut c2_used = vec![false; s2.len()];
    for &(i0, i2) in &m02 {
        c0_to_c2[i0] = Some(i2);
        c2_used[i2] = true;
    }

    let mut triple = 0usize;
    let mut c01_only = 0usize;
    let mut c02_only = 0usize;
    let mut c0_only = 0usize;
    for i0 in 0..s0.len() {
        match (c0_to_c1[i0], c0_to_c2[i0]) {
            (Some(_), Some(_)) => triple += 1,
            (Some(_), None) => c01_only += 1,
            (None, Some(_)) => c02_only += 1,
            (None, None) => c0_only += 1,
        }
    }

    // Match remaining unmatched channel-1 spots with remaining unmatched channel-2 spots
    let rem1: Vec<EliSpotRecord> = s1
        .iter()
        .enumerate()
        .filter(|(i, _)| !c1_matched0[*i])
        .map(|(_, s)| s.clone())
        .collect();
    let rem2: Vec<EliSpotRecord> = s2
        .iter()
        .enumerate()
        .filter(|(i, _)| !c2_used[*i])
        .map(|(_, s)| s.clone())
        .collect();
    let m12 = match_spots_1to1(&rem1, &rem2, max_dist);
    let c12_only = m12.len();
    let c1_only = rem1.len() - c12_only;
    let c2_only = rem2.len() - c12_only;

    let ch0_ch1_total = c01_only + triple;
    let ch0_ch2_total = c02_only + triple;
    let ch1_ch2_total = c12_only + triple;
    let total_unique = c0_only + c1_only + c2_only + c01_only + c02_only + c12_only + triple;

    Some(FluoroSpotCoexpression {
        ch0_only: c0_only,
        ch1_only: c1_only,
        ch2_only: c2_only,
        ch0_ch1_only: c01_only,
        ch0_ch2_only: c02_only,
        ch1_ch2_only: c12_only,
        triple_positive: triple,
        ch0_ch1_total,
        ch0_ch2_total,
        ch1_ch2_total,
        total_unique_events: total_unique,
        dual_positive_sfu_per_million: (ch0_ch1_total as f64) * sfu_scale,
        triple_positive_sfu_per_million: (triple as f64) * sfu_scale,
    })
}

fn well_label_for_grid(row: usize, col: usize) -> String {
    let row_char = (b'A' + ((row % 26) as u8)) as char;
    format!("{row_char}{}", col + 1)
}

/// Analyze brightfield ELISPOT (1 channel) or 2/3-color FluoroSpot across single-well,
/// explicit multi-well, or 96-well grid layouts.
pub fn analyze_elispot(
    channels: &[&[f32]],
    width: usize,
    height: usize,
    params: &EliSpotParams,
) -> EngineResult<EliSpotReport> {
    if channels.is_empty() || channels.len() > 3 {
        return Err(EngineError::InvalidInput(
            "analyze_elispot requires 1 to 3 image channels".into(),
        ));
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and positive".into(),
        ));
    }
    for ch in channels {
        validate_dims(width, height, ch.len())?;
    }

    let ch_count = channels.len();
    let effective_mode = if ch_count >= 2 {
        EliSpotMode::FluoroSpot
    } else {
        params.mode
    };
    let dark_spots = matches!(effective_mode, EliSpotMode::BrightfieldEliSpot);

    let channel_names: Vec<String> = (0..ch_count)
        .map(|i| {
            params
                .channel_names
                .get(i)
                .cloned()
                .unwrap_or_else(|| format!("Ch{}", i + 1))
        })
        .collect();

    let ch_f64: Vec<Vec<f64>> = channels
        .iter()
        .map(|c| {
            let raw = sanitize_f32_to_f64(c);
            if params.background_sigma_px > 0.5 && params.background_sigma_px.is_finite() {
                let bg = gaussian_blur_2d(&raw, width, height, params.background_sigma_px);
                if dark_spots {
                    bg.iter()
                        .zip(raw.iter())
                        .map(|(&b, &v)| (b - v).max(0.0))
                        .collect()
                } else {
                    raw.iter()
                        .zip(bg.iter())
                        .map(|(&v, &b)| (v - b).max(0.0))
                        .collect()
                }
            } else {
                raw
            }
        })
        .collect();
    let pre_subtracted = params.background_sigma_px > 0.5 && params.background_sigma_px.is_finite();

    // Resolve well layout
    let well_specs: Vec<EliSpotWellSpec> = if !params.wells.is_empty() {
        params.wells.clone()
    } else if let Some(grid) = &params.grid {
        if grid.rows == 0 || grid.cols == 0 || grid.well_radius_px <= 1.0 {
            return Err(EngineError::InvalidInput(
                "invalid EliSpotGridSpec: rows, cols must be > 0 and well_radius_px > 1".into(),
            ));
        }
        let mut ws = Vec::with_capacity(grid.rows * grid.cols);
        for r in 0..grid.rows {
            for c in 0..grid.cols {
                ws.push(EliSpotWellSpec {
                    well_id: well_label_for_grid(r, c),
                    center_x: grid.origin_x + (c as f64) * grid.pitch_x,
                    center_y: grid.origin_y + (r as f64) * grid.pitch_y,
                    radius_px: grid.well_radius_px,
                    cells_seeded: grid.cells_seeded_per_well,
                });
            }
        }
        ws
    } else {
        vec![EliSpotWellSpec {
            well_id: "A1".to_string(),
            center_x: 0.5 * ((width - 1) as f64),
            center_y: 0.5 * ((height - 1) as f64),
            radius_px: 0.5 * (width.min(height) as f64),
            cells_seeded: params.default_cells_seeded,
        }]
    };

    let px_area_um2 = params.pixel_size_um * params.pixel_size_um;
    let mut wells_out = Vec::with_capacity(well_specs.len());
    let mut total_spots_per_channel = vec![0usize; ch_count];
    let mut sfu_sums = vec![NeumaierSum::new(); ch_count];
    let mut total_dual_ch0_ch1 = 0usize;
    let mut total_triple = 0usize;

    for wspec in &well_specs {
        let r_eff =
            (wspec.radius_px * (1.0 - params.rim_exclusion_fraction.clamp(0.0, 0.85))).max(1.0);
        let r_eff2 = r_eff * r_eff;
        let x0 =
            (det_floor(wspec.center_x - r_eff) as isize).clamp(0, (width - 1) as isize) as usize;
        let x1 =
            (det_ceil(wspec.center_x + r_eff) as isize).clamp(0, (width - 1) as isize) as usize;
        let y0 =
            (det_floor(wspec.center_y - r_eff) as isize).clamp(0, (height - 1) as isize) as usize;
        let y1 =
            (det_ceil(wspec.center_y + r_eff) as isize).clamp(0, (height - 1) as isize) as usize;
        let cw = x1 - x0 + 1;
        let ch_h = y1 - y0 + 1;

        let mut roi_mask = vec![false; cw * ch_h];
        let mut roi_count = 0usize;
        for y in 0..ch_h {
            let dy = ((y + y0) as f64) - wspec.center_y;
            for x in 0..cw {
                let dx = ((x + x0) as f64) - wspec.center_x;
                if dx * dx + dy * dy <= r_eff2 {
                    roi_mask[y * cw + x] = true;
                    roi_count += 1;
                }
            }
        }

        let mut ch_results = Vec::with_capacity(ch_count);
        for c_idx in 0..ch_count {
            let mut roi_raw = Vec::with_capacity(roi_count);
            for y in 0..ch_h {
                let row = (y + y0) * width;
                for x in 0..cw {
                    if roi_mask[y * cw + x] {
                        roi_raw.push(ch_f64[c_idx][row + x + x0]);
                    }
                }
            }

            let mut sig = vec![0.0_f64; cw * ch_h];
            let mut sig_vals = Vec::with_capacity(roi_count);
            if !roi_raw.is_empty() {
                let bg = if pre_subtracted {
                    0.0
                } else if dark_spots {
                    percentile_f64(&roi_raw, 80.0).unwrap_or(255.0)
                } else {
                    percentile_f64(&roi_raw, 20.0).unwrap_or(0.0)
                };
                for y in 0..ch_h {
                    let row = (y + y0) * width;
                    for x in 0..cw {
                        let idx = y * cw + x;
                        if !roi_mask[idx] {
                            continue;
                        }
                        let v = ch_f64[c_idx][row + x + x0];
                        let s = if pre_subtracted {
                            v.max(0.0)
                        } else if dark_spots {
                            (bg - v).max(0.0)
                        } else {
                            (v - bg).max(0.0)
                        };
                        sig[idx] = s;
                        sig_vals.push(s);
                    }
                }
            }

            let thresh = match params.manual_threshold {
                Some(t) if t.is_finite() => t,
                _ => robust_signal_threshold(&sig_vals, params.min_snr, 1e-3),
            };

            let fg: Vec<bool> = (0..(cw * ch_h))
                .map(|i| roi_mask[i] && sig[i] > thresh)
                .collect();
            let (labels, _) = watershed_split_binary(
                &fg,
                cw,
                ch_h,
                params.h_maxima_h,
                params.min_spot_area_px,
                params.max_spot_area_px,
            );
            let stats = compute_label_region_stats(&labels, cw, ch_h);

            let mut peak_int: BTreeMap<u32, (f64, NeumaierSum)> = BTreeMap::new();
            for i in 0..(cw * ch_h) {
                let l = labels[i];
                if l == 0 {
                    continue;
                }
                let e = peak_int
                    .entry(l)
                    .or_insert_with(|| (0.0, NeumaierSum::new()));
                if sig[i] > e.0 {
                    e.0 = sig[i];
                }
                e.1.add(sig[i]);
            }

            let mut spots = Vec::with_capacity(stats.len());
            let mut areas_um2 = Vec::with_capacity(stats.len());
            for (sid, (label, reg)) in stats.iter().enumerate() {
                let area_um2 = (reg.area_px as f64) * px_area_um2;
                areas_um2.push(area_um2);
                let (pk, integ) = peak_int
                    .get(label)
                    .map(|(p, s)| (*p, s.total()))
                    .unwrap_or((0.0, 0.0));
                spots.push(EliSpotRecord {
                    spot_id: (sid + 1) as u32,
                    channel_index: c_idx,
                    centroid_x: reg.centroid_x + (x0 as f64),
                    centroid_y: reg.centroid_y + (y0 as f64),
                    area_px: reg.area_px,
                    area_um2,
                    peak_signal: pk,
                    integrated_signal: integ,
                });
            }

            let spot_count = spots.len();
            let sfu = if wspec.cells_seeded > 0.0 {
                (spot_count as f64) * 1_000_000.0 / wspec.cells_seeded
            } else {
                0.0
            };
            total_spots_per_channel[c_idx] += spot_count;
            sfu_sums[c_idx].add(sfu);

            ch_results.push(EliSpotChannelResult {
                channel_index: c_idx,
                channel_name: channel_names[c_idx].clone(),
                spot_count,
                sfu_per_million: sfu,
                area_distribution: summarize_spot_areas(&areas_um2),
                spots,
            });
        }

        let coexpr = compute_fluorospot_coexpression(
            &ch_results,
            params.colocalization_radius_px,
            wspec.cells_seeded,
        );
        if let Some(co) = &coexpr {
            total_dual_ch0_ch1 += co.ch0_ch1_total;
            total_triple += co.triple_positive;
        }

        wells_out.push(EliSpotWellResult {
            well_id: wspec.well_id.clone(),
            cells_seeded: wspec.cells_seeded,
            channels: ch_results,
            coexpression: coexpr,
        });
    }

    let mean_sfu_per_million_per_channel: Vec<f64> = sfu_sums
        .iter()
        .map(|s| {
            if wells_out.is_empty() {
                0.0
            } else {
                s.total() / (wells_out.len() as f64)
            }
        })
        .collect();

    let mut dig = DigestBuilder::new();
    dig.push_str("elispot_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_u8(effective_mode as u8);
    dig.push_usize(ch_count);
    dig.push_usize(wells_out.len());
    for w in &wells_out {
        dig.push_str(&w.well_id);
        for ch in &w.channels {
            dig.push_usize(ch.spot_count);
            dig.push_f64(ch.sfu_per_million);
            dig.push_f64(ch.area_distribution.total_area_um2);
        }
        if let Some(co) = &w.coexpression {
            dig.push_usize(co.ch0_ch1_total);
            dig.push_usize(co.triple_positive);
        }
    }

    Ok(EliSpotReport {
        width,
        height,
        pixel_size_um: params.pixel_size_um,
        mode: effective_mode,
        channel_count: ch_count,
        channel_names,
        well_count: wells_out.len(),
        wells: wells_out,
        total_spots_per_channel,
        mean_sfu_per_million_per_channel,
        total_dual_positive_ch0_ch1: total_dual_ch0_ch1,
        total_triple_positive: total_triple,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 5. Hemocytometer (Improved Neubauer Grid + Trypan Blue Viability)
// ===========================================================================

/// Explicit bounds of one Neubauer counting square `[x0, x1) x [y0, y1)` in pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NeubauerSquareBounds {
    pub square_id: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

fn default_hemo_dilution() -> f64 {
    2.0
}
fn default_hemo_depth_mm() -> f64 {
    0.1
}
fn default_hemo_square_side_mm() -> f64 {
    1.0
}
fn default_hemo_min_cell_area() -> usize {
    6
}
fn default_hemo_max_cell_area() -> usize {
    1_500
}
fn default_hemo_min_circ() -> f64 {
    0.45
}
fn default_hemo_live_snr() -> f64 {
    4.0
}
fn default_hemo_dead_snr() -> f64 {
    4.0
}
fn default_hemo_blue_index() -> f64 {
    0.03
}
fn default_hemo_h_max() -> f64 {
    0.9
}

/// Parameters for Improved Neubauer hemocytometer & Trypan blue viability analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HemocytometerParams {
    /// Sample dilution factor (e.g., `2.0` for standard 1:1 Trypan blue mix).
    #[serde(default = "default_hemo_dilution")]
    pub dilution_factor: f64,
    /// Chamber depth in mm (standard Improved Neubauer = `0.1` mm).
    #[serde(default = "default_hemo_depth_mm")]
    pub chamber_depth_mm: f64,
    /// Physical side length of each counted Neubauer large square in mm (standard `1.0` mm).
    #[serde(default = "default_hemo_square_side_mm")]
    pub square_side_mm: f64,
    #[serde(default = "default_hemo_min_cell_area")]
    pub min_cell_area_px: usize,
    #[serde(default = "default_hemo_max_cell_area")]
    pub max_cell_area_px: usize,
    #[serde(default = "default_hemo_min_circ")]
    pub min_circularity: f64,
    #[serde(default = "default_hemo_live_snr")]
    pub live_min_snr: f64,
    #[serde(default = "default_hemo_dead_snr")]
    pub dead_min_snr: f64,
    /// Minimum normalized Trypan-blue excess `(B - R) / (R + G + B)` on RGB images (default `0.03`).
    #[serde(default = "default_hemo_blue_index")]
    pub min_trypan_blue_index: f64,
    #[serde(default = "default_hemo_h_max")]
    pub h_maxima_h: f64,
    /// Optional explicit square bounds. If empty, Neubauer ruled grid squares are auto-detected.
    #[serde(default)]
    pub squares: Vec<NeubauerSquareBounds>,
}

impl Default for HemocytometerParams {
    fn default() -> Self {
        Self {
            dilution_factor: default_hemo_dilution(),
            chamber_depth_mm: default_hemo_depth_mm(),
            square_side_mm: default_hemo_square_side_mm(),
            min_cell_area_px: default_hemo_min_cell_area(),
            max_cell_area_px: default_hemo_max_cell_area(),
            min_circularity: default_hemo_min_circ(),
            live_min_snr: default_hemo_live_snr(),
            dead_min_snr: default_hemo_dead_snr(),
            min_trypan_blue_index: default_hemo_blue_index(),
            h_maxima_h: default_hemo_h_max(),
            squares: Vec::new(),
        }
    }
}

/// Live vs Trypan-blue dead status for a detected hemocytometer cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HemocytometerCellClass {
    Live,
    Dead,
}

/// One detected cell inside a hemocytometer counting square.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HemocytometerCell {
    pub cell_id: u32,
    pub square_id: String,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub classification: HemocytometerCellClass,
    pub luminance_delta: f64,
    pub blue_index: f64,
}

/// Per-square hemocytometer counting result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HemocytometerSquareResult {
    pub square_id: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    pub live_count: usize,
    pub dead_count: usize,
    pub total_count: usize,
    pub viability_pct: f64,
}

/// Complete hemocytometer & Trypan blue viability report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HemocytometerReport {
    pub width: usize,
    pub height: usize,
    pub grid_auto_detected: bool,
    pub dilution_factor: f64,
    pub chamber_depth_mm: f64,
    pub square_side_mm: f64,
    pub volume_per_square_ml: f64,
    pub square_count: usize,
    pub total_live_count: usize,
    pub total_dead_count: usize,
    pub total_cell_count: usize,
    pub live_cells_per_ml: f64,
    pub dead_cells_per_ml: f64,
    pub total_cells_per_ml: f64,
    pub viability_pct: f64,
    pub squares: Vec<HemocytometerSquareResult>,
    pub cells: Vec<HemocytometerCell>,
    pub report_sha256: String,
}

/// Cluster dark ruled-line indices in a 1D row/column median profile into `(center, integrated_strength)`.
fn detect_grid_line_clusters(profile: &[f64], merge_gap: usize) -> Vec<(f64, f64)> {
    let n = profile.len();
    if n < 8 {
        return Vec::new();
    }
    let bg = median_f64(profile).unwrap_or(0.0);
    let mad = mad_sigma_f64(profile).unwrap_or(0.0);
    let min_v = profile.iter().copied().fold(f64::INFINITY, f64::min);
    let max_dip = bg - min_v;
    if max_dip < 10.0 || max_dip < 3.5 * mad {
        return Vec::new();
    }
    let thr = (bg - (4.0 * mad).max(0.20 * max_dip)).min(bg - 8.0);
    let mut hits: Vec<(usize, f64)> = Vec::new();
    for (i, &v) in profile.iter().enumerate() {
        if v <= thr {
            hits.push((i, (bg - v).max(0.0)));
        }
    }
    if hits.is_empty() {
        return Vec::new();
    }

    let mut clusters: Vec<(f64, f64)> = Vec::new();
    let mut cur_last = hits[0].0;
    let mut w_pos = NeumaierSum::new();
    let mut w_sum = NeumaierSum::new();
    w_pos.add((hits[0].0 as f64) * hits[0].1);
    w_sum.add(hits[0].1);

    for &(idx, dip) in hits.iter().skip(1) {
        if idx <= cur_last + merge_gap {
            cur_last = idx;
            w_pos.add((idx as f64) * dip);
            w_sum.add(dip);
        } else {
            let strength = w_sum.total();
            clusters.push((w_pos.total() / strength.max(1e-9), strength));
            cur_last = idx;
            w_pos = NeumaierSum::new();
            w_sum = NeumaierSum::new();
            w_pos.add((idx as f64) * dip);
            w_sum.add(dip);
        }
    }
    let strength = w_sum.total();
    clusters.push((w_pos.total() / strength.max(1e-9), strength));
    clusters
}

/// Select major Neubauer counting square boundaries from detected dark ruled-line clusters.
fn select_major_grid_lines(clusters: &[(f64, f64)]) -> Vec<f64> {
    if clusters.len() < 2 {
        return Vec::new();
    }
    let strengths: Vec<f64> = clusters.iter().map(|c| c.1).collect();
    let max_s = strengths.iter().copied().fold(0.0_f64, f64::max);
    let med_s = median_f64(&strengths).unwrap_or(max_s);

    // If triple-ruled outer boundaries stand out strongly over single internal 4x4 rulings, pick them
    let strong: Vec<f64> = clusters
        .iter()
        .filter(|(_, s)| *s >= 0.55 * max_s && *s >= 1.35 * med_s)
        .map(|(p, _)| *p)
        .collect();
    if strong.len() >= 2 {
        return strong;
    }

    // Standard single 1mm Neubauer square with 4x4 internal minor lines has 5 equally spaced lines
    if clusters.len() == 5 {
        return vec![clusters[0].0, clusters[4].0];
    }

    clusters.iter().map(|(p, _)| *p).collect()
}

/// Remove straight horizontal & vertical Neubauer ruled lines per channel without distorting circular cells.
fn suppress_ruled_lines_channel(
    chan: &[f64],
    width: usize,
    height: usize,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut row_med = vec![0.0_f64; height];
    let mut row_buf = vec![0.0_f64; width];
    for (y, slot) in row_med.iter_mut().enumerate() {
        let off = y * width;
        row_buf.copy_from_slice(&chan[off..off + width]);
        *slot = median_f64(&row_buf).unwrap_or(0.0);
    }
    let mut col_med = vec![0.0_f64; width];
    let mut col_buf = vec![0.0_f64; height];
    for (x, slot) in col_med.iter_mut().enumerate() {
        for y in 0..height {
            col_buf[y] = chan[y * width + x];
        }
        *slot = median_f64(&col_buf).unwrap_or(0.0);
    }
    let global_bg = median_f64(&row_med).unwrap_or(0.0);
    let row_mad = mad_sigma_f64(&row_med).unwrap_or(0.0);
    let col_mad = mad_sigma_f64(&col_med).unwrap_or(0.0);
    let row_dip_thr = (3.5 * row_mad).max(6.0);
    let col_dip_thr = (3.5 * col_mad).max(6.0);

    let mut clean = vec![0.0_f64; width * height];
    for (y, &rm) in row_med.iter().enumerate() {
        let dr = rm - global_bg;
        let r_adj = if dr < -row_dip_thr { dr } else { 0.0 };
        let row = y * width;
        for (x, &cm) in col_med.iter().enumerate() {
            let dc = cm - global_bg;
            let c_adj = if dc < -col_dip_thr { dc } else { 0.0 };
            // At a line intersection, both r_adj and c_adj are negative -> use min to avoid double compensation
            let line_offset = if r_adj < 0.0 && c_adj < 0.0 {
                r_adj.min(c_adj)
            } else {
                r_adj + c_adj
            };
            clean[row + x] = chan[row + x] - line_offset;
        }
    }
    (clean, row_med, col_med)
}

/// Analyze an Improved Neubauer hemocytometer field (RGB or monochrome channels) to detect
/// counting squares, classify live (bright) vs Trypan-blue dead cells, and compute exact
/// `live_cells_per_ml`, `dead_cells_per_ml`, `total_cells_per_ml`, and `viability_pct`.
pub fn analyze_hemocytometer(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params: &HemocytometerParams,
) -> EngineResult<HemocytometerReport> {
    let n = validate_dims(width, height, r.len())?;
    validate_dims(width, height, g.len())?;
    validate_dims(width, height, b.len())?;
    if !params.dilution_factor.is_finite() || params.dilution_factor <= 0.0 {
        return Err(EngineError::InvalidInput(
            "dilution_factor must be finite and positive".into(),
        ));
    }
    if !params.chamber_depth_mm.is_finite() || params.chamber_depth_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "chamber_depth_mm must be finite and positive".into(),
        ));
    }
    if !params.square_side_mm.is_finite() || params.square_side_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "square_side_mm must be finite and positive".into(),
        ));
    }

    let rf = sanitize_f32_to_f64(r);
    let gf = sanitize_f32_to_f64(g);
    let bf = sanitize_f32_to_f64(b);

    // Check whether input carries true RGB chrominance or is monochrome (R == G == B)
    let mut is_rgb = false;
    for i in 0..n {
        if det_fabs(rf[i] - bf[i]) > 1e-3 || det_fabs(rf[i] - gf[i]) > 1e-3 {
            is_rgb = true;
            break;
        }
    }

    // 1. Suppress Neubauer ruled lines cleanly per channel & extract line profiles
    let (rc, r_row_med, r_col_med) = suppress_ruled_lines_channel(&rf, width, height);
    let (gc, g_row_med, g_col_med) = suppress_ruled_lines_channel(&gf, width, height);
    let (bc, b_row_med, b_col_med) = suppress_ruled_lines_channel(&bf, width, height);

    let lum_row_med: Vec<f64> = (0..height)
        .map(|y| 0.299 * r_row_med[y] + 0.587 * g_row_med[y] + 0.114 * b_row_med[y])
        .collect();
    let lum_col_med: Vec<f64> = (0..width)
        .map(|x| 0.299 * r_col_med[x] + 0.587 * g_col_med[x] + 0.114 * b_col_med[x])
        .collect();

    // 2. Resolve Neubauer counting squares (explicit or auto-detected)
    let (square_specs, grid_auto_detected) = if !params.squares.is_empty() {
        (params.squares.clone(), false)
    } else {
        let merge_gap = (width.min(height) / 40).max(5);
        let x_clusters = detect_grid_line_clusters(&lum_col_med, merge_gap);
        let y_clusters = detect_grid_line_clusters(&lum_row_med, merge_gap);
        let x_lines = select_major_grid_lines(&x_clusters);
        let y_lines = select_major_grid_lines(&y_clusters);
        if x_lines.len() >= 2 && y_lines.len() >= 2 {
            let mut sq = Vec::new();
            let mut idx = 0usize;
            for wy in 0..(y_lines.len() - 1) {
                for wx in 0..(x_lines.len() - 1) {
                    if x_lines[wx + 1] - x_lines[wx] >= 16.0
                        && y_lines[wy + 1] - y_lines[wy] >= 16.0
                    {
                        idx += 1;
                        sq.push(NeubauerSquareBounds {
                            square_id: format!("SQ{idx}"),
                            x0: x_lines[wx],
                            y0: y_lines[wy],
                            x1: x_lines[wx + 1],
                            y1: y_lines[wy + 1],
                        });
                    }
                }
            }
            if !sq.is_empty() {
                (sq, true)
            } else {
                (
                    vec![NeubauerSquareBounds {
                        square_id: "SQ1".to_string(),
                        x0: 0.0,
                        y0: 0.0,
                        x1: width as f64,
                        y1: height as f64,
                    }],
                    false,
                )
            }
        } else {
            (
                vec![NeubauerSquareBounds {
                    square_id: "SQ1".to_string(),
                    x0: 0.0,
                    y0: 0.0,
                    x1: width as f64,
                    y1: height as f64,
                }],
                false,
            )
        }
    };

    // 3. Luminance & robust background estimation on line-suppressed image
    let mut lum = vec![0.0_f64; n];
    for i in 0..n {
        lum[i] = 0.299 * rc[i] + 0.587 * gc[i] + 0.114 * bc[i];
    }
    let bg_lum = median_f64(&lum).unwrap_or(180.0);
    let lum_sigma = mad_sigma_f64(&lum).unwrap_or(0.0).max(1.5);

    // 4. Detect live (phase-bright) cells first
    let live_sig: Vec<f64> = lum.iter().map(|&v| (v - bg_lum).max(0.0)).collect();
    let live_thr = (params.live_min_snr * lum_sigma).max(12.0);
    let live_max = live_sig.iter().copied().fold(0.0_f64, f64::max);
    let live_fg: Vec<bool> = if live_max > live_thr {
        let t = robust_signal_threshold(&live_sig, params.live_min_snr, 12.0).min(0.65 * live_max);
        live_sig.iter().map(|&s| s > t.max(live_thr)).collect()
    } else {
        vec![false; n]
    };

    let (live_labels, _) = watershed_split_binary(
        &live_fg,
        width,
        height,
        params.h_maxima_h,
        params.min_cell_area_px,
        params.max_cell_area_px,
    );
    let live_stats = compute_label_region_stats(&live_labels, width, height);

    // Build halo exclusion mask around detected live cells so dark phase-contrast rings
    // around bright live cells are NEVER misclassified as Trypan-blue dead cells!
    let mut live_centers: Vec<(f64, f64, f64)> = Vec::new();
    for reg in live_stats.values() {
        if reg.circularity >= params.min_circularity {
            let eq_r = det_sqrt((reg.area_px as f64) / PI);
            live_centers.push((reg.centroid_x, reg.centroid_y, eq_r + 2.5));
        }
    }

    // 5. Detect dead (Trypan-blue dark) cells excluding live-cell phase halos
    let dead_sig: Vec<f64> = lum.iter().map(|&v| (bg_lum - v).max(0.0)).collect();
    let dead_thr = (params.dead_min_snr * lum_sigma).max(15.0);
    let dead_max = dead_sig.iter().copied().fold(0.0_f64, f64::max);
    let mut dead_fg = if dead_max > dead_thr {
        let t = robust_signal_threshold(&dead_sig, params.dead_min_snr, 15.0).min(0.65 * dead_max);
        let eff_t = t.max(dead_thr);
        dead_sig.iter().map(|&s| s > eff_t).collect()
    } else {
        vec![false; n]
    };

    // Mask out non-blue phase halos immediately surrounding live cells
    for &(lx, ly, halo_r) in &live_centers {
        let hr2 = halo_r * halo_r;
        let x0 = (det_floor(lx - halo_r) as isize).clamp(0, (width - 1) as isize) as usize;
        let x1 = (det_ceil(lx + halo_r) as isize).clamp(0, (width - 1) as isize) as usize;
        let y0 = (det_floor(ly - halo_r) as isize).clamp(0, (height - 1) as isize) as usize;
        let y1 = (det_ceil(ly + halo_r) as isize).clamp(0, (height - 1) as isize) as usize;
        for y in y0..=y1 {
            let dy = (y as f64) - ly;
            for x in x0..=x1 {
                let dx = (x as f64) - lx;
                if dx * dx + dy * dy <= hr2 {
                    let idx = y * width + x;
                    if dead_fg[idx] {
                        let bi = (bc[idx] - rc[idx]) / (rc[idx] + gc[idx] + bc[idx]).max(1.0);
                        if !is_rgb || bi < params.min_trypan_blue_index * 2.0 {
                            dead_fg[idx] = false;
                        }
                    }
                }
            }
        }
    }

    let (dead_labels, _) = watershed_split_binary(
        &dead_fg,
        width,
        height,
        params.h_maxima_h,
        params.min_cell_area_px,
        params.max_cell_area_px,
    );
    let dead_stats = compute_label_region_stats(&dead_labels, width, height);

    // Accumulate mean luminance & blue index per detected live/dead cell
    let mut live_feat: BTreeMap<u32, (NeumaierSum, NeumaierSum, usize)> = BTreeMap::new();
    let mut dead_feat: BTreeMap<u32, (NeumaierSum, NeumaierSum, usize)> = BTreeMap::new();
    for i in 0..n {
        let ll = live_labels[i];
        if ll > 0 {
            let e = live_feat
                .entry(ll)
                .or_insert_with(|| (NeumaierSum::new(), NeumaierSum::new(), 0));
            e.0.add(lum[i] - bg_lum);
            e.1.add((bc[i] - rc[i]) / (rc[i] + gc[i] + bc[i]).max(1.0));
            e.2 += 1;
        }
        let dl = dead_labels[i];
        if dl > 0 {
            let e = dead_feat
                .entry(dl)
                .or_insert_with(|| (NeumaierSum::new(), NeumaierSum::new(), 0));
            e.0.add(lum[i] - bg_lum);
            e.1.add((bc[i] - rc[i]) / (rc[i] + gc[i] + bc[i]).max(1.0));
            e.2 += 1;
        }
    }

    // 6. Assign cells to Neubauer counting squares using half-open [x0, x1) x [y0, y1) inclusion rule
    let mut sq_counts: Vec<(usize, usize)> = vec![(0, 0); square_specs.len()];
    let mut cells = Vec::new();
    let mut next_cid = 0u32;

    let find_square = |cx: f64, cy: f64| -> Option<usize> {
        for (si, sq) in square_specs.iter().enumerate() {
            if cx >= sq.x0 && cx < sq.x1 && cy >= sq.y0 && cy < sq.y1 {
                return Some(si);
            }
        }
        None
    };

    for (label, reg) in &live_stats {
        if reg.circularity < params.min_circularity {
            continue;
        }
        let Some(si) = find_square(reg.centroid_x, reg.centroid_y) else {
            continue;
        };
        let (dlum, bi) = live_feat
            .get(label)
            .map(|(a, b, c)| {
                (
                    a.total() / ((*c).max(1) as f64),
                    b.total() / ((*c).max(1) as f64),
                )
            })
            .unwrap_or((0.0, 0.0));
        next_cid += 1;
        sq_counts[si].0 += 1;
        cells.push(HemocytometerCell {
            cell_id: next_cid,
            square_id: square_specs[si].square_id.clone(),
            centroid_x: reg.centroid_x,
            centroid_y: reg.centroid_y,
            area_px: reg.area_px,
            classification: HemocytometerCellClass::Live,
            luminance_delta: dlum,
            blue_index: bi,
        });
    }

    for (label, reg) in &dead_stats {
        if reg.circularity < params.min_circularity {
            continue;
        }
        let Some(si) = find_square(reg.centroid_x, reg.centroid_y) else {
            continue;
        };
        let (dlum, bi) = dead_feat
            .get(label)
            .map(|(a, b, c)| {
                (
                    a.total() / ((*c).max(1) as f64),
                    b.total() / ((*c).max(1) as f64),
                )
            })
            .unwrap_or((0.0, 0.0));
        if is_rgb && bi < params.min_trypan_blue_index {
            continue;
        }
        next_cid += 1;
        sq_counts[si].1 += 1;
        cells.push(HemocytometerCell {
            cell_id: next_cid,
            square_id: square_specs[si].square_id.clone(),
            centroid_x: reg.centroid_x,
            centroid_y: reg.centroid_y,
            area_px: reg.area_px,
            classification: HemocytometerCellClass::Dead,
            luminance_delta: dlum,
            blue_index: bi,
        });
    }

    // 7. Compute exact cells/mL using chamber volume per square (mm^3 * 1e-3 = mL)
    let volume_per_square_ml =
        params.square_side_mm * params.square_side_mm * params.chamber_depth_mm * 1e-3;
    let sq_n = square_specs.len().max(1) as f64;
    let mut total_live = 0usize;
    let mut total_dead = 0usize;
    let mut squares_out = Vec::with_capacity(square_specs.len());

    for (si, sq) in square_specs.iter().enumerate() {
        let (lv, dd) = sq_counts[si];
        let tot = lv + dd;
        total_live += lv;
        total_dead += dd;
        squares_out.push(HemocytometerSquareResult {
            square_id: sq.square_id.clone(),
            x0: sq.x0,
            y0: sq.y0,
            x1: sq.x1,
            y1: sq.y1,
            live_count: lv,
            dead_count: dd,
            total_count: tot,
            viability_pct: if tot > 0 {
                100.0 * (lv as f64) / (tot as f64)
            } else {
                0.0
            },
        });
    }

    let total_cells = total_live + total_dead;
    let live_cells_per_ml =
        ((total_live as f64) / sq_n) * params.dilution_factor / volume_per_square_ml;
    let dead_cells_per_ml =
        ((total_dead as f64) / sq_n) * params.dilution_factor / volume_per_square_ml;
    let total_cells_per_ml =
        ((total_cells as f64) / sq_n) * params.dilution_factor / volume_per_square_ml;
    let viability_pct = if total_cells > 0 {
        100.0 * (total_live as f64) / (total_cells as f64)
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("hemocytometer_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_bool(grid_auto_detected);
    dig.push_usize(squares_out.len());
    dig.push_usize(total_live);
    dig.push_usize(total_dead);
    dig.push_f64(live_cells_per_ml);
    dig.push_f64(dead_cells_per_ml);
    dig.push_f64(viability_pct);
    for c in &cells {
        dig.push_u32(c.cell_id);
        dig.push_f64(c.centroid_x);
        dig.push_f64(c.centroid_y);
        dig.push_u8(c.classification as u8);
    }

    Ok(HemocytometerReport {
        width,
        height,
        grid_auto_detected,
        dilution_factor: params.dilution_factor,
        chamber_depth_mm: params.chamber_depth_mm,
        square_side_mm: params.square_side_mm,
        volume_per_square_ml,
        square_count: squares_out.len(),
        total_live_count: total_live,
        total_dead_count: total_dead,
        total_cell_count: total_cells,
        live_cells_per_ml,
        dead_cells_per_ml,
        total_cells_per_ml,
        viability_pct,
        squares: squares_out,
        cells,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 6. Transwell Invasion (Crystal-Violet Counting with Membrane-Pore Rejection)
// ===========================================================================

fn default_tw_pixel_um() -> f64 {
    1.0
}
fn default_tw_pore_diam_um() -> f64 {
    8.0
}
fn default_tw_pore_tol() -> f64 {
    1.25
}
fn default_tw_min_pore_diam_um() -> f64 {
    2.5
}
fn default_tw_min_pore_circ() -> f64 {
    0.72
}
fn default_tw_min_cell_diam_um() -> f64 {
    12.5
}
fn default_tw_max_cell_diam_um() -> f64 {
    150.0
}
fn default_tw_h_max() -> f64 {
    2.5
}

/// Parameters for Boyden-chamber / Transwell crystal-violet cell invasion quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranswellInvasionParams {
    /// Physical calibration in `um` per pixel (default `1.0`).
    #[serde(default = "default_tw_pixel_um")]
    pub pixel_size_um: f64,
    /// Nominal Transwell membrane pore diameter in `um` (standard PET/PC membrane = `8.0` um).
    #[serde(default = "default_tw_pore_diam_um")]
    pub pore_diameter_um: f64,
    /// Upper tolerance multiplier on `pore_diameter_um` for circular pore rejection (default `1.25`).
    #[serde(default = "default_tw_pore_tol")]
    pub pore_diameter_tolerance: f64,
    /// Minimum diameter (`um`) to register as a pore rather than sub-resolution debris (default `2.5`).
    #[serde(default = "default_tw_min_pore_diam_um")]
    pub min_pore_diameter_um: f64,
    /// Minimum Cauchy–Crofton circularity to classify a small dark disk as a membrane pore (default `0.72`).
    #[serde(default = "default_tw_min_pore_circ")]
    pub min_pore_circularity: f64,
    /// Minimum equivalent diameter (`um`) for a stained invading cell (default `12.5`).
    #[serde(default = "default_tw_min_cell_diam_um")]
    pub min_cell_diameter_um: f64,
    /// Maximum equivalent diameter (`um`) for a stained invading cell (default `150.0`).
    #[serde(default = "default_tw_max_cell_diam_um")]
    pub max_cell_diameter_um: f64,
    /// H-maxima depth (px) for watershed splitting of touching invading cells (default `2.5`).
    #[serde(default = "default_tw_h_max")]
    pub h_maxima_h: f64,
    /// Optional manual optical-density threshold (`-log10(I / I0)`).
    #[serde(default)]
    pub manual_threshold_od: Option<f64>,
    /// Optional override for imaged membrane field area in `mm^2`.
    #[serde(default)]
    pub field_area_mm2: Option<f64>,
}

impl Default for TranswellInvasionParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_tw_pixel_um(),
            pore_diameter_um: default_tw_pore_diam_um(),
            pore_diameter_tolerance: default_tw_pore_tol(),
            min_pore_diameter_um: default_tw_min_pore_diam_um(),
            min_pore_circularity: default_tw_min_pore_circ(),
            min_cell_diameter_um: default_tw_min_cell_diam_um(),
            max_cell_diameter_um: default_tw_max_cell_diam_um(),
            h_maxima_h: default_tw_h_max(),
            manual_threshold_od: None,
            field_area_mm2: None,
        }
    }
}

/// Classification of one segmented dark object on a Transwell membrane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranswellObjectClass {
    InvadingCell,
    MembranePore,
    Debris,
}

/// Morphometric and densitometric record for one Transwell object (cell or rejected pore).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranswellObject {
    pub object_id: u32,
    pub classification: TranswellObjectClass,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub area_um2: f64,
    pub equivalent_diameter_um: f64,
    pub circularity: f64,
    pub mean_od: f64,
    pub max_od: f64,
}

/// Complete Transwell crystal-violet invasion analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranswellInvasionReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub field_area_mm2: f64,
    pub invading_cell_count: usize,
    pub rejected_pore_count: usize,
    pub rejected_debris_count: usize,
    pub invading_cells_per_mm2: f64,
    pub invading_area_pct: f64,
    pub mean_cell_area_um2: f64,
    pub mean_cell_od: f64,
    pub cells: Vec<TranswellObject>,
    pub rejected_pores: Vec<TranswellObject>,
    pub report_sha256: String,
}

/// Quantify crystal-violet stained invading cells on a Transwell membrane while filtering
/// small circular dark membrane pores from larger stained invading cells.
pub fn analyze_transwell_invasion(
    image: &[f32],
    width: usize,
    height: usize,
    params: &TranswellInvasionParams,
) -> EngineResult<TranswellInvasionReport> {
    let n = validate_dims(width, height, image.len())?;
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and positive".into(),
        ));
    }

    let img = sanitize_f32_to_f64(image);
    let px_um = params.pixel_size_um;
    let px_area_um2 = px_um * px_um;
    let field_area_mm2 = params
        .field_area_mm2
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or((n as f64) * px_area_um2 * 1e-6);

    // Brightfield membrane background (85th percentile) -> Beer-Lambert optical density
    let bg_ref = percentile_f64(&img, 85.0).unwrap_or(240.0).max(1.0);
    let mut od = vec![0.0_f64; n];
    for i in 0..n {
        let ratio = (img[i].max(1e-3) / bg_ref).clamp(1e-4, 10.0);
        od[i] = (-det_log10(ratio)).max(0.0);
    }

    let thresh = match params.manual_threshold_od {
        Some(t) if t.is_finite() => t,
        _ => robust_signal_threshold(&od, 4.0, 0.08),
    };

    let fg: Vec<bool> = od.iter().map(|&v| v > thresh).collect();
    let max_cell_area_px = (det_ceil(
        0.25 * PI * (params.max_cell_diameter_um / px_um) * (params.max_cell_diameter_um / px_um),
    ) as usize)
        .max(50);

    // Split touching cells via H-maxima watershed (keeping small pores intact for explicit classification)
    let (labels, _) =
        watershed_split_binary(&fg, width, height, params.h_maxima_h, 3, max_cell_area_px);
    let stats = compute_label_region_stats(&labels, width, height);

    let mut od_acc: BTreeMap<u32, (NeumaierSum, f64, usize)> = BTreeMap::new();
    for i in 0..n {
        let l = labels[i];
        if l == 0 {
            continue;
        }
        let e = od_acc
            .entry(l)
            .or_insert_with(|| (NeumaierSum::new(), 0.0, 0));
        e.0.add(od[i]);
        if od[i] > e.1 {
            e.1 = od[i];
        }
        e.2 += 1;
    }

    let max_pore_diam_um = params.pore_diameter_um * params.pore_diameter_tolerance;
    let mut cells = Vec::new();
    let mut rejected_pores = Vec::new();
    let mut rejected_debris_count = 0usize;
    let mut total_cell_area_px = 0usize;
    let mut cell_area_um2_sum = NeumaierSum::new();
    let mut cell_od_sum = NeumaierSum::new();
    let mut next_cell_id = 0u32;
    let mut next_pore_id = 0u32;

    for (label, reg) in &stats {
        let area_um2 = (reg.area_px as f64) * px_area_um2;
        let eq_diam_um = 2.0 * det_sqrt(area_um2 / PI);
        let (mean_od, max_od) = od_acc
            .get(label)
            .map(|(s, mx, c)| (s.total() / ((*c).max(1) as f64), *mx))
            .unwrap_or((0.0, 0.0));

        // Classification rule:
        // 1. Small circular dark features matching membrane pore geometry -> MembranePore
        // 2. Sub-pore or oversize artifacts -> Debris
        // 3. Stained objects >= min_cell_diameter_um -> InvadingCell
        let is_pore_size =
            eq_diam_um >= params.min_pore_diameter_um && eq_diam_um <= max_pore_diam_um;
        if is_pore_size
            && (reg.circularity >= params.min_pore_circularity
                || eq_diam_um < params.min_cell_diameter_um)
        {
            next_pore_id += 1;
            rejected_pores.push(TranswellObject {
                object_id: next_pore_id,
                classification: TranswellObjectClass::MembranePore,
                centroid_x: reg.centroid_x,
                centroid_y: reg.centroid_y,
                area_px: reg.area_px,
                area_um2,
                equivalent_diameter_um: eq_diam_um,
                circularity: reg.circularity,
                mean_od,
                max_od,
            });
        } else if eq_diam_um >= params.min_cell_diameter_um
            && eq_diam_um <= params.max_cell_diameter_um
        {
            next_cell_id += 1;
            total_cell_area_px += reg.area_px;
            cell_area_um2_sum.add(area_um2);
            cell_od_sum.add(mean_od);
            cells.push(TranswellObject {
                object_id: next_cell_id,
                classification: TranswellObjectClass::InvadingCell,
                centroid_x: reg.centroid_x,
                centroid_y: reg.centroid_y,
                area_px: reg.area_px,
                area_um2,
                equivalent_diameter_um: eq_diam_um,
                circularity: reg.circularity,
                mean_od,
                max_od,
            });
        } else {
            rejected_debris_count += 1;
        }
    }

    let cell_count = cells.len();
    let pore_count = rejected_pores.len();
    let invading_cells_per_mm2 = if field_area_mm2 > 0.0 {
        (cell_count as f64) / field_area_mm2
    } else {
        0.0
    };
    let invading_area_pct = 100.0 * (total_cell_area_px as f64) / (n as f64);
    let mean_cell_area_um2 = if cell_count > 0 {
        cell_area_um2_sum.total() / (cell_count as f64)
    } else {
        0.0
    };
    let mean_cell_od = if cell_count > 0 {
        cell_od_sum.total() / (cell_count as f64)
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("transwell_invasion_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_f64(px_um);
    dig.push_usize(cell_count);
    dig.push_usize(pore_count);
    dig.push_usize(rejected_debris_count);
    dig.push_f64(invading_cells_per_mm2);
    for c in &cells {
        dig.push_u32(c.object_id);
        dig.push_f64(c.centroid_x);
        dig.push_f64(c.centroid_y);
        dig.push_usize(c.area_px);
    }

    Ok(TranswellInvasionReport {
        width,
        height,
        pixel_size_um: px_um,
        field_area_mm2,
        invading_cell_count: cell_count,
        rejected_pore_count: pore_count,
        rejected_debris_count,
        invading_cells_per_mm2,
        invading_area_pct,
        mean_cell_area_um2,
        mean_cell_od,
        cells,
        rejected_pores,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 7. Organoid Core–Shell Radial Viability (Calcein-AM Live Rim vs PI Core)
// ===========================================================================

fn default_org_pixel_um() -> f64 {
    2.0
}
fn default_org_radial_bins() -> usize {
    25
}
fn default_org_core_frac() -> f64 {
    0.5
}
fn default_org_min_area() -> usize {
    64
}
fn default_org_pi_snr() -> f64 {
    4.0
}

/// Parameters for radial core–shell Calcein-AM vs PI/EthD-1 organoid viability analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganoidViabilityParams {
    /// Physical calibration in `um` per pixel (default `2.0`).
    #[serde(default = "default_org_pixel_um")]
    pub pixel_size_um: f64,
    /// Number of concentric normalized radial shells in `[0, 1]` (default `25`).
    #[serde(default = "default_org_radial_bins")]
    pub num_radial_bins: usize,
    /// Reference geometric core boundary fraction (`r / R <= core_boundary_fraction`) used for
    /// fixed core-vs-shell enrichment ratios (default `0.5`).
    #[serde(default = "default_org_core_frac")]
    pub core_boundary_fraction: f64,
    /// Minimum segmented organoid area in pixels (default `64`).
    #[serde(default = "default_org_min_area")]
    pub min_organoid_area_px: usize,
    /// Minimum PI peak-to-background SNR required to report a necrotic core (default `4.0`).
    #[serde(default = "default_org_pi_snr")]
    pub min_pi_snr: f64,
}

impl Default for OrganoidViabilityParams {
    fn default() -> Self {
        Self {
            pixel_size_um: default_org_pixel_um(),
            num_radial_bins: default_org_radial_bins(),
            core_boundary_fraction: default_org_core_frac(),
            min_organoid_area_px: default_org_min_area(),
            min_pi_snr: default_org_pi_snr(),
        }
    }
}

/// One concentric normalized radial bin (`r / R` in `[0, 1]`) of an organoid viability profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganoidRadialBin {
    pub r_norm_center: f64,
    pub radius_um: f64,
    pub pixel_count: usize,
    pub mean_calcein: f64,
    pub mean_pi: f64,
    pub normalized_calcein: f64,
    pub normalized_pi: f64,
    pub viability_fraction: f64,
}

/// Complete organoid core–shell viability and morphometry report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OrganoidViabilityReport {
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: f64,
    pub detected: bool,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub area_um2: f64,
    pub perimeter_um: f64,
    pub diameter_um: f64,
    pub equivalent_radius_px: f64,
    pub circularity: f64,
    pub calcein_background: f64,
    pub pi_background: f64,
    pub mean_calcein_core: f64,
    pub mean_calcein_shell: f64,
    pub mean_pi_core: f64,
    pub mean_pi_shell: f64,
    /// Core-to-shell PI necrotic enrichment ratio (`mean_pi_core / mean_pi_shell`).
    pub core_shell_ratio: f64,
    /// Shell-to-core Calcein live enrichment ratio (`mean_calcein_shell / mean_calcein_core`).
    pub calcein_shell_to_core_ratio: f64,
    /// Detected necrotic core radius as a fraction of equivalent organoid radius `r_core / R` in `[0, 1]`.
    pub necrotic_core_radius_fraction: f64,
    /// Estimated necrotic core area fraction `(r_core / R)^2` in `[0, 1]`.
    pub necrotic_core_area_fraction: f64,
    pub necrotic_core_diameter_um: f64,
    pub overall_viability_pct: f64,
    pub radial_profile: Vec<OrganoidRadialBin>,
    pub report_sha256: String,
}

/// Analyze organoid radial core–shell viability from paired Calcein-AM (live rim) and
/// PI/EthD-1 (necrotic core) fluorescence planes, with optional explicit organoid mask.
pub fn analyze_organoid_viability(
    calcein: &[f32],
    pi: &[f32],
    organoid_mask: Option<&[u8]>,
    width: usize,
    height: usize,
    params: &OrganoidViabilityParams,
) -> EngineResult<OrganoidViabilityReport> {
    let n = validate_dims(width, height, calcein.len())?;
    validate_dims(width, height, pi.len())?;
    if let Some(m) = organoid_mask {
        validate_dims(width, height, m.len())?;
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and positive".into(),
        ));
    }

    let cal_raw = sanitize_f32_to_f64(calcein);
    let pi_raw = sanitize_f32_to_f64(pi);
    let px_um = params.pixel_size_um;
    let num_bins = params.num_radial_bins.clamp(5, 200);
    let core_frac = params.core_boundary_fraction.clamp(0.1, 0.9);

    // 1. Obtain organoid binary mask (explicit or auto-segmented from union Calcein + PI)
    let mask: Vec<bool> = if let Some(m) = organoid_mask {
        m.iter().map(|&v| v != 0).collect()
    } else {
        let cal_p15 = percentile_f64(&cal_raw, 15.0).unwrap_or(0.0);
        let pi_p15 = percentile_f64(&pi_raw, 15.0).unwrap_or(0.0);
        let cal_p99 = percentile_f64(&cal_raw, 99.0).unwrap_or(1.0);
        let pi_p99 = percentile_f64(&pi_raw, 99.0).unwrap_or(1.0);
        let cal_span = (cal_p99 - cal_p15).max(1e-6);
        let pi_span = (pi_p99 - pi_p15).max(1e-6);

        let cal_sig: Vec<f64> = cal_raw.iter().map(|&v| (v - cal_p15).max(0.0)).collect();
        let pi_sig: Vec<f64> = pi_raw.iter().map(|&v| (v - pi_p15).max(0.0)).collect();
        let cal_has = (cal_p99 - cal_p15) > 4.0 * mad_sigma_f64(&cal_raw).unwrap_or(0.0).max(1e-3);
        let pi_has = (pi_p99 - pi_p15) > 4.0 * mad_sigma_f64(&pi_raw).unwrap_or(0.0).max(1e-3);

        let union_sig: Vec<f64> = (0..n)
            .map(|i| {
                let c = if cal_has { cal_sig[i] / cal_span } else { 0.0 };
                let p = if pi_has { pi_sig[i] / pi_span } else { 0.0 };
                c.max(p)
            })
            .collect();
        let thr = robust_signal_threshold(&union_sig, 4.0, 0.05);
        let raw_fg: Vec<bool> = union_sig.iter().map(|&v| v > thr).collect();
        let closed = binary_close(&raw_fg, width, height, 2);
        let filled = binary_fill_holes(&closed, width, height);
        // Keep largest connected component
        let (cc, cnt) = connected_components_2d(&filled, width, height);
        if cnt == 0 {
            vec![false; n]
        } else {
            let mut counts: BTreeMap<u32, usize> = BTreeMap::new();
            for &l in &cc {
                if l > 0 {
                    *counts.entry(l).or_insert(0) += 1;
                }
            }
            let best_l = counts
                .into_iter()
                .max_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)))
                .map(|(l, _)| l)
                .unwrap_or(0);
            cc.into_iter().map(|l| l == best_l).collect()
        }
    };

    let area_px = mask.iter().filter(|&&v| v).count();
    if area_px < params.min_organoid_area_px {
        let mut dig = DigestBuilder::new();
        dig.push_str("organoid_viability_empty_v1");
        dig.push_usize(width);
        dig.push_usize(height);
        return Ok(OrganoidViabilityReport {
            width,
            height,
            pixel_size_um: px_um,
            detected: false,
            centroid_x: 0.0,
            centroid_y: 0.0,
            area_px: 0,
            area_um2: 0.0,
            perimeter_um: 0.0,
            diameter_um: 0.0,
            equivalent_radius_px: 0.0,
            circularity: 0.0,
            calcein_background: 0.0,
            pi_background: 0.0,
            mean_calcein_core: 0.0,
            mean_calcein_shell: 0.0,
            mean_pi_core: 0.0,
            mean_pi_shell: 0.0,
            core_shell_ratio: 0.0,
            calcein_shell_to_core_ratio: 0.0,
            necrotic_core_radius_fraction: 0.0,
            necrotic_core_area_fraction: 0.0,
            necrotic_core_diameter_um: 0.0,
            overall_viability_pct: 0.0,
            radial_profile: Vec::new(),
            report_sha256: dig.finish(),
        });
    }

    // 2. Morphometry (centroid, equivalent radius, diameter um, Cauchy-Crofton circularity)
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    let mut bg_cal_vals = Vec::new();
    let mut bg_pi_vals = Vec::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if mask[idx] {
                sx.add(x as f64);
                sy.add(y as f64);
            } else {
                bg_cal_vals.push(cal_raw[idx]);
                bg_pi_vals.push(pi_raw[idx]);
            }
        }
    }
    let cx = sx.total() / (area_px as f64);
    let cy = sy.total() / (area_px as f64);
    let eq_r_px = det_sqrt((area_px as f64) / PI);
    let diameter_um = 2.0 * eq_r_px * px_um;
    let area_um2 = (area_px as f64) * px_um * px_um;
    let perim_px = crofton_perimeter_mask(&mask, width, height).max(1e-6);
    let perimeter_um = perim_px * px_um;
    let circularity = ((4.0 * PI * (area_px as f64)) / (perim_px * perim_px)).clamp(0.0, 1.0);

    let cal_bg = median_f64(&bg_cal_vals).unwrap_or(0.0);
    let pi_bg = median_f64(&bg_pi_vals).unwrap_or(0.0);
    let pi_bg_mad = mad_sigma_f64(&bg_pi_vals).unwrap_or(0.0).max(1e-3);
    let cal_bg_mad = mad_sigma_f64(&bg_cal_vals).unwrap_or(0.0).max(1e-3);

    // 3. Concentric normalized radial binning
    let mut bin_cal = vec![NeumaierSum::new(); num_bins];
    let mut bin_pi = vec![NeumaierSum::new(); num_bins];
    let mut bin_cnt = vec![0usize; num_bins];

    let mut core_cal = NeumaierSum::new();
    let mut core_pi = NeumaierSum::new();
    let mut core_cnt = 0usize;
    let mut shell_cal = NeumaierSum::new();
    let mut shell_pi = NeumaierSum::new();
    let mut shell_cnt = 0usize;
    let mut tot_cal = NeumaierSum::new();
    let mut tot_pi = NeumaierSum::new();

    for y in 0..height {
        let dy = (y as f64) - cy;
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            if !mask[idx] {
                continue;
            }
            let dx = (x as f64) - cx;
            let r_norm = (det_hypot(dx, dy) / eq_r_px).clamp(0.0, 0.999_999);
            let b_idx = (det_floor(r_norm * (num_bins as f64)) as usize).min(num_bins - 1);
            let c_val = (cal_raw[idx] - cal_bg).max(0.0);
            let p_val = (pi_raw[idx] - pi_bg).max(0.0);

            bin_cal[b_idx].add(c_val);
            bin_pi[b_idx].add(p_val);
            bin_cnt[b_idx] += 1;
            tot_cal.add(c_val);
            tot_pi.add(p_val);

            if r_norm <= core_frac {
                core_cal.add(c_val);
                core_pi.add(p_val);
                core_cnt += 1;
            } else {
                shell_cal.add(c_val);
                shell_pi.add(p_val);
                shell_cnt += 1;
            }
        }
    }

    let mean_cal_bins: Vec<f64> = (0..num_bins)
        .map(|b| {
            if bin_cnt[b] > 0 {
                bin_cal[b].total() / (bin_cnt[b] as f64)
            } else {
                0.0
            }
        })
        .collect();
    let mean_pi_bins: Vec<f64> = (0..num_bins)
        .map(|b| {
            if bin_cnt[b] > 0 {
                bin_pi[b].total() / (bin_cnt[b] as f64)
            } else {
                0.0
            }
        })
        .collect();

    let mut cal_min = f64::INFINITY;
    let mut cal_max = 0.0_f64;
    let mut pi_min = f64::INFINITY;
    let mut pi_max = 0.0_f64;
    for b in 0..num_bins {
        if bin_cnt[b] > 0 {
            if mean_cal_bins[b] < cal_min {
                cal_min = mean_cal_bins[b];
            }
            if mean_cal_bins[b] > cal_max {
                cal_max = mean_cal_bins[b];
            }
            if mean_pi_bins[b] < pi_min {
                pi_min = mean_pi_bins[b];
            }
            if mean_pi_bins[b] > pi_max {
                pi_max = mean_pi_bins[b];
            }
        }
    }
    if !cal_min.is_finite() {
        cal_min = 0.0;
    }
    if !pi_min.is_finite() {
        pi_min = 0.0;
    }

    let cal_span = (cal_max - cal_min).max(1e-9);
    let pi_span = (pi_max - pi_min).max(1e-9);

    let mut radial_profile = Vec::with_capacity(num_bins);
    for b in 0..num_bins {
        let r_center = ((b as f64) + 0.5) / (num_bins as f64);
        let mc = mean_cal_bins[b];
        let mp = mean_pi_bins[b];
        let nc = if bin_cnt[b] > 0 && cal_max > params.min_pi_snr * cal_bg_mad {
            ((mc - cal_min) / cal_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let np = if bin_cnt[b] > 0 && pi_max > params.min_pi_snr * pi_bg_mad {
            ((mp - pi_min) / pi_span).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let denom = mc + mp;
        let viab = if denom > 1e-12 { mc / denom } else { 0.0 };
        radial_profile.push(OrganoidRadialBin {
            r_norm_center: r_center,
            radius_um: r_center * eq_r_px * px_um,
            pixel_count: bin_cnt[b],
            mean_calcein: mc,
            mean_pi: mp,
            normalized_calcein: nc,
            normalized_pi: np,
            viability_fraction: viab,
        });
    }

    // 4. Detect necrotic core radius fraction via sub-bin crossing over populated radial bins only
    let populated_bins: Vec<usize> = (0..num_bins).filter(|&b| bin_cnt[b] > 0).collect();
    let pi_present = pi_max >= params.min_pi_snr * pi_bg_mad;
    let cal_present = cal_max >= params.min_pi_snr * cal_bg_mad;
    let necrotic_core_radius_fraction = if !pi_present || populated_bins.is_empty() {
        0.0
    } else if !cal_present {
        // Purely PI-positive organoid: check if PI drops toward rim, otherwise 1.0
        let outer_pi = mean_pi_bins[*populated_bins.last().unwrap()];
        if outer_pi > 0.5 * pi_max {
            1.0
        } else {
            let mut frac = 1.0;
            for w in populated_bins.windows(2) {
                let b0 = w[0];
                let b1 = w[1];
                let p0 = radial_profile[b0].normalized_pi;
                let p1 = radial_profile[b1].normalized_pi;
                if p0 >= 0.5 && p1 < 0.5 && (p0 - p1) > 1e-9 {
                    let t = ((p0 - 0.5) / (p0 - p1)).clamp(0.0, 1.0);
                    frac = radial_profile[b0].r_norm_center
                        + t * (radial_profile[b1].r_norm_center - radial_profile[b0].r_norm_center);
                    break;
                }
            }
            frac.clamp(0.0, 1.0)
        }
    } else {
        // Both PI and Calcein present: find transition where D(r) = norm_PI(r) - norm_Calcein(r) crosses 0
        // strictly across populated bins (avoiding empty-bin artifacts on small/even-diameter organoids).
        let d_pop: Vec<(f64, f64)> = populated_bins
            .iter()
            .map(|&b| {
                (
                    radial_profile[b].r_norm_center,
                    radial_profile[b].normalized_pi - radial_profile[b].normalized_calcein,
                )
            })
            .collect();
        if d_pop[0].1 <= 0.0 {
            0.0
        } else if d_pop.last().unwrap().1 >= 0.0 {
            1.0
        } else {
            let mut found = None;
            for w in d_pop.windows(2) {
                let (r0, d0) = w[0];
                let (r1, d1) = w[1];
                if d0 >= 0.0 && d1 <= 0.0 && (d0 - d1) > 1e-9 {
                    let t = (d0 / (d0 - d1)).clamp(0.0, 1.0);
                    found = Some((r0 + t * (r1 - r0)).clamp(0.0, 1.0));
                    break;
                }
            }
            found.unwrap_or(0.0)
        }
    };

    let mean_calcein_core = if core_cnt > 0 {
        core_cal.total() / (core_cnt as f64)
    } else {
        0.0
    };
    let mean_calcein_shell = if shell_cnt > 0 {
        shell_cal.total() / (shell_cnt as f64)
    } else {
        0.0
    };
    let mean_pi_core = if core_cnt > 0 {
        core_pi.total() / (core_cnt as f64)
    } else {
        0.0
    };
    let mean_pi_shell = if shell_cnt > 0 {
        shell_pi.total() / (shell_cnt as f64)
    } else {
        0.0
    };

    let core_shell_ratio = if mean_pi_shell > 1e-6 {
        mean_pi_core / mean_pi_shell
    } else if mean_pi_core > 1e-6 {
        mean_pi_core / pi_bg_mad
    } else {
        0.0
    };
    let calcein_shell_to_core_ratio = if mean_calcein_core > 1e-6 {
        mean_calcein_shell / mean_calcein_core
    } else if mean_calcein_shell > 1e-6 {
        mean_calcein_shell / cal_bg_mad
    } else {
        0.0
    };

    let necrotic_core_area_fraction = necrotic_core_radius_fraction * necrotic_core_radius_fraction;
    let necrotic_core_diameter_um = necrotic_core_radius_fraction * diameter_um;
    let tot_sum = tot_cal.total() + tot_pi.total();
    let overall_viability_pct = if tot_sum > 1e-12 {
        100.0 * tot_cal.total() / tot_sum
    } else {
        0.0
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("organoid_viability_v1");
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_usize(area_px);
    dig.push_f64(diameter_um);
    dig.push_f64(circularity);
    dig.push_f64(core_shell_ratio);
    dig.push_f64(necrotic_core_radius_fraction);
    dig.push_f64(overall_viability_pct);

    Ok(OrganoidViabilityReport {
        width,
        height,
        pixel_size_um: px_um,
        detected: true,
        centroid_x: cx,
        centroid_y: cy,
        area_px,
        area_um2,
        perimeter_um,
        diameter_um,
        equivalent_radius_px: eq_r_px,
        circularity,
        calcein_background: cal_bg,
        pi_background: pi_bg,
        mean_calcein_core,
        mean_calcein_shell,
        mean_pi_core,
        mean_pi_shell,
        core_shell_ratio,
        calcein_shell_to_core_ratio,
        necrotic_core_radius_fraction,
        necrotic_core_area_fraction,
        necrotic_core_diameter_um,
        overall_viability_pct,
        radial_profile,
        report_sha256: dig.finish(),
    })
}
