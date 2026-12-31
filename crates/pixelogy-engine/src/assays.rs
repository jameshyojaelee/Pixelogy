//! Clonogenic Colony Formation, Halo-Robust Spheroid/Organoid, and Texture-Based
//! Scratch-Wound Kinetics Quantifiers (M1.4).
//!
//! 100% deterministic pure-Rust (`libm`-backed):
//! - Clonogenic Colony counter: circular well meniscus erosion, adaptive Otsu,
//!   H-maxima distance-transform watershed clump-splitting, PE & Surviving Fraction (SF)
//! - Halo-Robust Spheroid/Organoid quantifier: Scharr gradient + 7x7 local variance
//!   boundary energy, hole-filling, morphometry, fluorescence & brightfield necrotic core ratio
//! - Texture Scratch-Wound time-lapse quantifier: $O(1)$/px integral-image local SD,
//!   $t=0$ locked threshold, gap area/width/closure curve, front velocity $v_{\text{front}}$

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::blot::detect_blot_polarity;
pub use crate::blot::PolarityMode;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_fabs, det_floor, det_hypot, det_ln, det_log10, det_round, det_sqrt, mean_std_f64,
    median_f64, NeumaierSum, PI,
};
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    watershed_2d,
};
use crate::spatial::convex_hull_area_px;

// ---------------------------------------------------------------------------
// Fast Morphological & Integral-Image Helpers
// ---------------------------------------------------------------------------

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

/// Fast $O(1)$/pixel local box mean via shifted 2D summed-area table.
fn local_box_mean_2d(image: &[f64], width: usize, height: usize, half_win: usize) -> Vec<f64> {
    let n = width * height;
    if n == 0 || half_win == 0 {
        return image.to_vec();
    }
    let sw = width + 1;
    let sh = height + 1;
    let mut sat = vec![0.0_f64; sw * sh];
    for y in 0..height {
        let mut row_s = 0.0;
        for x in 0..width {
            row_s += image[y * width + x];
            sat[(y + 1) * sw + (x + 1)] = sat[y * sw + (x + 1)] + row_s;
        }
    }
    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        let y0 = y.saturating_sub(half_win);
        let y1 = (y + half_win + 1).min(height);
        for x in 0..width {
            let x0 = x.saturating_sub(half_win);
            let x1 = (x + half_win + 1).min(width);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let s = sat[y1 * sw + x1] - sat[y0 * sw + x1] - sat[y1 * sw + x0] + sat[y0 * sw + x0];
            out[y * width + x] = s / area;
        }
    }
    out
}

/// Fast $O(N)$ 1D sliding minimum over window `[i - half_win ..= i + half_win]`.
fn sliding_min_1d(src: &[f64], half_win: usize, dst: &mut [f64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if half_win == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * half_win + 2);
    let mut r = 0usize;
    for (i, slot) in dst.iter_mut().enumerate().take(n) {
        let r_end = (i + half_win).min(n - 1);
        while r <= r_end {
            while let Some(&back) = dq.back() {
                if src[back] >= src[r] {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(r);
            r += 1;
        }
        let l_start = i.saturating_sub(half_win);
        while let Some(&front) = dq.front() {
            if front < l_start {
                dq.pop_front();
            } else {
                break;
            }
        }
        *slot = src[*dq.front().unwrap()];
    }
}

/// Fast $O(N)$ 1D sliding maximum over window `[i - half_win ..= i + half_win]`.
fn sliding_max_1d(src: &[f64], half_win: usize, dst: &mut [f64]) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if half_win == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * half_win + 2);
    let mut r = 0usize;
    for (i, slot) in dst.iter_mut().enumerate().take(n) {
        let r_end = (i + half_win).min(n - 1);
        while r <= r_end {
            while let Some(&back) = dq.back() {
                if src[back] <= src[r] {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(r);
            r += 1;
        }
        let l_start = i.saturating_sub(half_win);
        while let Some(&front) = dq.front() {
            if front < l_start {
                dq.pop_front();
            } else {
                break;
            }
        }
        *slot = src[*dq.front().unwrap()];
    }
}

/// Suppress straight horizontal and vertical printed Wolffhügel counting-grid lines on dark-field
/// Petri-dish photographs via 1D directional morphological openings of chord length `2*half_len+1`
/// (much longer than any colony diameter, so circular colonies are 100% preserved).
fn suppress_orthogonal_counting_grid(
    image: &[f64],
    dish_pad_mask: &[bool],
    agar_fill: f64,
    width: usize,
    height: usize,
    half_len: usize,
) -> Vec<f64> {
    let n = width * height;
    let mut padded = vec![agar_fill; n];
    for i in 0..n {
        if dish_pad_mask[i] {
            padded[i] = image[i];
        }
    }

    // Horizontal 1D opening: dilate(erode(row, half_len), half_len)
    let mut open_x = vec![0.0_f64; n];
    let mut row_tmp = vec![0.0_f64; width];
    for y in 0..height {
        let s = y * width;
        sliding_min_1d(&padded[s..s + width], half_len, &mut row_tmp);
        sliding_max_1d(&row_tmp, half_len, &mut open_x[s..s + width]);
    }

    // Vertical 1D opening: dilate(erode(col, half_len), half_len)
    let mut open_y = vec![0.0_f64; n];
    let mut col_in = vec![0.0_f64; height];
    let mut col_er = vec![0.0_f64; height];
    let mut col_op = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = padded[y * width + x];
        }
        sliding_min_1d(&col_in, half_len, &mut col_er);
        sliding_max_1d(&col_er, half_len, &mut col_op);
        for y in 0..height {
            open_y[y * width + x] = col_op[y];
        }
    }

    // Local smooth agar baseline via longer 2D separable box average of min(open_x, open_y)
    let min_xy: Vec<f64> = open_x
        .iter()
        .zip(open_y.iter())
        .map(|(&ox, &oy)| ox.min(oy))
        .collect();
    let agar_base = local_box_mean_2d(&min_xy, width, height, (half_len / 2).max(8));

    // Dilate horizontal line excess perpendicularly along Y and vertical line excess along X to cover
    // out-of-focus bokeh shoulders of beneath-dish grid lines, then sum X + Y contributions so `+`
    // grid intersections (`I_agar + dI_x + dI_y`) cancel without leaving bright corner blobs.
    let dil_r = (width.min(height) / 340).clamp(2, 10);
    let mut exc_x = vec![0.0_f64; n];
    let mut exc_y = vec![0.0_f64; n];
    for i in 0..n {
        exc_x[i] = (open_x[i] - agar_base[i]).max(0.0);
        exc_y[i] = (open_y[i] - agar_base[i]).max(0.0);
    }
    let mut exc_x_dil = vec![0.0_f64; n];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = exc_x[y * width + x];
        }
        sliding_max_1d(&col_in, dil_r, &mut col_op);
        for y in 0..height {
            exc_x_dil[y * width + x] = col_op[y];
        }
    }
    let mut exc_y_dil = vec![0.0_f64; n];
    for y in 0..height {
        let s = y * width;
        sliding_max_1d(&exc_y[s..s + width], dil_r, &mut exc_y_dil[s..s + width]);
    }

    let mut out = image.to_vec();
    for i in 0..n {
        if dish_pad_mask[i] {
            let g_sum = exc_x_dil[i] + exc_y_dil[i];
            let no_grid = (image[i] - 1.25 * g_sum).max(agar_base[i]);
            // Flatten low-frequency radial Petri-dish illumination shading relative to `agar_base`
            // so bright outer-ring agar shading never triggers false colonies above global `bg_ref`.
            out[i] = agar_fill + (no_grid - agar_base[i]).max(0.0);
        }
    }
    out
}

/// Fast $O(1)$/pixel local variance & standard deviation via shifted 2D summed-area tables.
fn local_std_map_2d(image: &[f64], width: usize, height: usize, half_win: usize) -> Vec<f64> {
    let n = width * height;
    let global_mean = image.iter().sum::<f64>() / (n.max(1) as f64);
    let sw = width + 1;
    let sh = height + 1;
    let mut sat = vec![0.0_f64; sw * sh];
    let mut sat2 = vec![0.0_f64; sw * sh];

    for y in 0..height {
        let mut row_s = 0.0;
        let mut row_s2 = 0.0;
        for x in 0..width {
            let v = image[y * width + x] - global_mean;
            row_s += v;
            row_s2 += v * v;
            let idx = (y + 1) * sw + (x + 1);
            sat[idx] = sat[y * sw + (x + 1)] + row_s;
            sat2[idx] = sat2[y * sw + (x + 1)] + row_s2;
        }
    }

    let mut out = vec![0.0_f64; n];
    for y in 0..height {
        let y0 = y.saturating_sub(half_win);
        let y1 = (y + half_win + 1).min(height);
        for x in 0..width {
            let x0 = x.saturating_sub(half_win);
            let x1 = (x + half_win + 1).min(width);
            let area = ((x1 - x0) * (y1 - y0)) as f64;
            let s = sat[y1 * sw + x1] - sat[y0 * sw + x1] - sat[y1 * sw + x0] + sat[y0 * sw + x0];
            let s2 =
                sat2[y1 * sw + x1] - sat2[y0 * sw + x1] - sat2[y1 * sw + x0] + sat2[y0 * sw + x0];
            let mean = s / area;
            let var = (s2 / area - mean * mean).max(0.0);
            out[y * width + x] = det_sqrt(var);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 1. Clonogenic Colony Formation Quantifier (Clump-Splitting + PE & SF)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellSpec {
    pub well_id: String,
    pub center_x: f64,
    pub center_y: f64,
    pub radius_px: f64,
    pub dose: f64,
    pub seeded_cells: f64,
    pub is_control: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColonyAssayParams {
    /// Fraction of well radius eroded inward to exclude meniscus/rim shadow (default `0.08`).
    pub rim_erosion_fraction: f64,
    /// `true` for brightfield crystal-violet/stained colonies (dark on light background).
    pub dark_colonies_on_light_bg: bool,
    /// Optional explicit polarity mode (`Auto`, `DarkOnLight`, `LightOnDark`). When `None`,
    /// honors `dark_colonies_on_light_bg` for backwards compatibility.
    #[serde(default)]
    pub polarity: Option<PolarityMode>,
    /// Minimum colony pixel area (filters lint/dust).
    pub min_colony_area_px: usize,
    /// H-maxima depth in pixels for distance-transform clump splitting.
    pub h_maxima_h: f64,
    /// Optional fixed optical-density / signal threshold (if `None`, adaptive Otsu per well).
    pub manual_threshold: Option<f64>,
    pub pixel_size_mm: f64,
}

impl Default for ColonyAssayParams {
    fn default() -> Self {
        Self {
            rim_erosion_fraction: 0.08,
            dark_colonies_on_light_bg: true,
            polarity: None,
            min_colony_area_px: 8,
            h_maxima_h: 0.8,
            manual_threshold: None,
            pixel_size_mm: 0.1,
        }
    }
}

/// Automatically detect whether an assay image shows dark objects on a light background (`true`)
/// or bright objects on a dark background (`false`).
pub fn detect_assay_polarity(image: &[f64], width: usize, height: usize) -> EngineResult<bool> {
    Ok(detect_blot_polarity(image, width, height)?.light_background)
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellColonyResult {
    pub well_id: String,
    pub dose: f64,
    pub seeded_cells: f64,
    pub well_area_px: usize,
    #[serde(default)]
    pub nominal_well_area_px: usize,
    #[serde(default = "default_one_f64")]
    pub inspected_area_fraction: f64,
    pub colony_count: usize,
    #[serde(default)]
    pub area_corrected_colony_count: f64,
    pub mean_colony_area_px: f64,
    pub mean_colony_area_mm2: f64,
    pub total_colony_area_px: usize,
    pub total_colony_area_mm2: f64,
    pub pct_area_covered: f64,
    pub plating_efficiency: Option<f64>,
    #[serde(default)]
    pub area_corrected_plating_efficiency: Option<f64>,
    pub surviving_fraction: Option<f64>,
}

fn default_one_f64() -> f64 {
    1.0
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColonyPlateReport {
    pub control_plating_efficiency: f64,
    #[serde(default)]
    pub area_corrected_control_plating_efficiency: f64,
    pub wells: Vec<WellColonyResult>,
}

/// Core colony segmentation over an arbitrary boolean ROI mask inside sub-box `[x0, x1) x [y0, y1)`,
/// returning `(WellColonyResult, compacted_sub_labels_1_to_K)`.
#[allow(clippy::too_many_arguments)]
fn quantify_colony_region(
    image: &[f64],
    width: usize,
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    roi_mask: &[bool],
    nominal_well_area_px: usize,
    well_id: &str,
    dose: f64,
    seeded_cells: f64,
    dark_on_light: bool,
    params: &ColonyAssayParams,
) -> EngineResult<(WellColonyResult, Vec<u32>)> {
    let mut well_raw_vals = Vec::new();
    for y in 0..ch {
        for x in 0..cw {
            if roi_mask[y * cw + x] {
                well_raw_vals.push(image[(y + y0) * width + (x + x0)]);
            }
        }
    }
    let well_area_px = well_raw_vals.len();
    if well_area_px == 0 {
        return Err(EngineError::EmptyData("well mask has zero pixels".into()));
    }
    let nom_area = nominal_well_area_px.max(well_area_px);
    let inspected_area_fraction = ((well_area_px as f64) / (nom_area as f64)).clamp(1e-6, 1.0);

    // Convert brightfield intensity to Beer-Lambert Optical Density relative to well background I_0
    // (scale-free `.max(1e-6)` so normalized `[0, 1]` float32 images are never clamped to 1.0!).
    let bg_ref = if dark_on_light {
        crate::math::percentile_f64(&well_raw_vals, 85.0)
            .unwrap_or(255.0)
            .max(1e-6)
    } else {
        crate::math::percentile_f64(&well_raw_vals, 15.0).unwrap_or(0.0)
    };

    let mut signal = vec![0.0_f64; cw * ch];
    let mut in_well_sig = Vec::with_capacity(well_area_px);
    for y in 0..ch {
        for x in 0..cw {
            let idx = y * cw + x;
            if !roi_mask[idx] {
                continue;
            }
            let raw = image[(y + y0) * width + (x + x0)];
            let s = if dark_on_light {
                let ratio = (raw.max(bg_ref * 1e-4) / bg_ref).clamp(1e-4, 10.0);
                (-det_log10(ratio)).max(0.0)
            } else {
                (raw - bg_ref).max(0.0)
            };
            signal[idx] = s;
            in_well_sig.push(s);
        }
    }

    // Determine foreground threshold using lower-Otsu background class noise estimate
    // (robust even when >50% of well area is covered by dense colonies), gating brightfield
    // OD floors on `dark_on_light == true` and sterile dark-field agar mottling on `!dark_on_light`.
    let max_sig = in_well_sig.iter().copied().fold(0.0_f64, f64::max);
    let full_mad = crate::math::mad_sigma_f64(&in_well_sig).unwrap_or(0.0);
    let rel_floor = if bg_ref >= 20.0 { 0.34 } else { 0.26 };
    let darkfield_min_peak = (rel_floor * bg_ref.abs()).max(5.5 * full_mad);
    let thresh = match params.manual_threshold {
        Some(t) => t,
        None => {
            if (dark_on_light && max_sig < 0.05)
                || (!dark_on_light && max_sig <= darkfield_min_peak)
                || max_sig <= 1e-12
            {
                f64::INFINITY
            } else {
                let otsu = threshold_otsu(&in_well_sig).unwrap_or(if dark_on_light {
                    0.15
                } else {
                    0.5 * max_sig
                });
                let mut bg_class: Vec<f64> =
                    in_well_sig.iter().copied().filter(|&v| v <= otsu).collect();
                if bg_class.len() < 4 {
                    let mut sorted = in_well_sig.clone();
                    sorted.sort_by(f64::total_cmp);
                    let take_n = (sorted.len() / 4).max(1);
                    bg_class = sorted[..take_n].to_vec();
                }
                let bg_med = median_f64(&bg_class).unwrap_or(0.0);
                let bg_mad = crate::math::mad_sigma_f64(&bg_class).unwrap_or(0.0);
                let noise_floor = if dark_on_light {
                    (bg_med + 4.0 * bg_mad.max(0.01)).max(0.04)
                } else {
                    (bg_med + 4.5 * bg_mad.max(full_mad * 0.5))
                        .max((rel_floor - 0.02) * bg_ref.abs())
                };
                otsu.max(noise_floor)
            }
        }
    };

    let fg_raw: Vec<bool> = (0..(cw * ch))
        .map(|i| roi_mask[i] && signal[i] > thresh)
        .collect();
    if !fg_raw.iter().any(|&b| b) {
        let pe = if seeded_cells > 0.0 { Some(0.0) } else { None };
        return Ok((
            WellColonyResult {
                well_id: well_id.to_string(),
                dose,
                seeded_cells,
                well_area_px,
                nominal_well_area_px: nom_area,
                inspected_area_fraction,
                colony_count: 0,
                area_corrected_colony_count: 0.0,
                mean_colony_area_px: 0.0,
                mean_colony_area_mm2: 0.0,
                total_colony_area_px: 0,
                total_colony_area_mm2: 0.0,
                pct_area_covered: 0.0,
                plating_efficiency: pe,
                area_corrected_plating_efficiency: pe,
                surviving_fraction: None,
            },
            vec![0u32; cw * ch],
        ));
    }
    // Light opening (radius 1) if min_colony_area_px >= 9 to clean 1-px noise specks
    let fg = if params.min_colony_area_px >= 9 {
        binary_open(&fg_raw, cw, ch, 1)
    } else {
        fg_raw
    };

    // Exact 2D EDT + H-maxima + Meyer priority-queue watershed to split touching colony clumps
    let dist = euclidean_distance_transform_2d(&fg, cw, ch);
    let seeds = h_maxima_2d(&dist, cw, ch, params.h_maxima_h);
    let (mut markers, seed_cnt) = connected_components_2d(&seeds, cw, ch);
    // Any small isolated foreground colony whose max EDT <= h_maxima_h still gets its own marker
    let (cc_labels, cc_count) = connected_components_2d(&fg, cw, ch);
    let mut cc_has_seed = vec![false; (cc_count as usize) + 1];
    for i in 0..(cw * ch) {
        if markers[i] > 0 && cc_labels[i] > 0 {
            cc_has_seed[cc_labels[i] as usize] = true;
        }
    }
    let mut next_marker = seed_cnt;
    let mut cc_peak_idx: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); (cc_count as usize) + 1];
    for i in 0..(cw * ch) {
        let c = cc_labels[i] as usize;
        if c > 0 && !cc_has_seed[c] && dist[i] > cc_peak_idx[c].1 {
            cc_peak_idx[c] = (i, dist[i]);
        }
    }
    for &(idx, _) in cc_peak_idx.iter().skip(1) {
        if idx != usize::MAX {
            next_marker += 1;
            markers[idx] = next_marker;
        }
    }

    let neg_dist: Vec<f64> = dist.iter().map(|&d| -d).collect();
    let raw_labels = watershed_2d(&neg_dist, &markers, &fg, cw, ch);

    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &l in &raw_labels {
        if l > 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    let mut total_colony_area_px = 0usize;
    for (id, area) in areas {
        if area >= params.min_colony_area_px {
            next_id += 1;
            remap.insert(id, next_id);
            total_colony_area_px += area;
        }
    }
    let compact_labels: Vec<u32> = raw_labels
        .into_iter()
        .map(|l| remap.get(&l).copied().unwrap_or(0))
        .collect();

    let colony_count = next_id as usize;
    let area_corrected_colony_count = (colony_count as f64) / inspected_area_fraction;
    let mean_colony_area_px = if colony_count > 0 {
        (total_colony_area_px as f64) / (colony_count as f64)
    } else {
        0.0
    };
    let px_mm2 = params.pixel_size_mm * params.pixel_size_mm;
    let pe = if seeded_cells > 0.0 {
        Some((colony_count as f64) / seeded_cells)
    } else {
        None
    };
    let area_corrected_pe = if seeded_cells > 0.0 {
        Some(area_corrected_colony_count / seeded_cells)
    } else {
        None
    };

    let res = WellColonyResult {
        well_id: well_id.to_string(),
        dose,
        seeded_cells,
        well_area_px,
        nominal_well_area_px: nom_area,
        inspected_area_fraction,
        colony_count,
        area_corrected_colony_count,
        mean_colony_area_px,
        mean_colony_area_mm2: mean_colony_area_px * px_mm2,
        total_colony_area_px,
        total_colony_area_mm2: (total_colony_area_px as f64) * px_mm2,
        pct_area_covered: 100.0 * (total_colony_area_px as f64) / (well_area_px as f64),
        plating_efficiency: pe,
        area_corrected_plating_efficiency: area_corrected_pe,
        surviving_fraction: None,
    };
    Ok((res, compact_labels))
}

/// Resolve colony polarity strictly from pixels INSIDE the active well/dish mask so dark imaging
/// trays or dark lab benches surrounding brightfield wells never invert `PolarityMode::Auto`.
fn resolve_colony_polarity_in_mask(
    mask_vals: &[f64],
    params: &ColonyAssayParams,
) -> EngineResult<bool> {
    match params.polarity {
        None => Ok(params.dark_colonies_on_light_bg),
        Some(PolarityMode::DarkOnLight) => Ok(true),
        Some(PolarityMode::LightOnDark) => Ok(false),
        Some(PolarityMode::Auto) => {
            let finite: Vec<f64> = mask_vals
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            if finite.is_empty() {
                return Err(EngineError::EmptyData(
                    "no finite pixels in colony ROI".into(),
                ));
            }
            let min_v = finite.iter().copied().fold(f64::INFINITY, f64::min);
            let max_v = finite.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let med = median_f64(&finite).unwrap_or(0.0);
            let p002 = crate::math::percentile_f64(&finite, 0.2).unwrap_or(min_v);
            let p998 = crate::math::percentile_f64(&finite, 99.8).unwrap_or(max_v);
            let mid = 0.5 * (p002 + p998);
            let tail_low = (med - p002).max(0.0);
            let tail_high = (p998 - med).max(0.0);
            // Require clear lower-tail dominance (`tail_low > 1.35 * tail_high`) so medium-gray
            // dark-field agar dishes (`med ~ 115..160`) with bright colonies/grids (`250`) resolve
            // cleanly to `LightOnDark` (`false`).
            let light_bg = (med > mid && tail_low > 1.35 * tail_high)
                || (med > 0.55 * (min_v + max_v) && (med - min_v) > 2.2 * (max_v - med).max(0.0));
            Ok(light_bg)
        }
    }
}

/// Detect circular Petri dish `(roi_mask, pad_mask, nominal_area_px)` when photographed inside a
/// dark or bright outer bench frame; returns full-frame all-`true` masks on borderless agar crops.
fn detect_single_petri_dish_masks(
    image: &[f64],
    width: usize,
    height: usize,
    rim_erosion_fraction: f64,
) -> Option<(Vec<bool>, Vec<bool>, usize)> {
    let n = width * height;
    if width < 48 || height < 48 {
        return None;
    }
    let cw = (width / 16).max(2);
    let ch = (height / 16).max(2);
    let mut corners = Vec::with_capacity(4 * cw * ch);
    for &(x0, y0) in &[
        (0usize, 0usize),
        (width - cw, 0),
        (0, height - ch),
        (width - cw, height - ch),
    ] {
        for y in y0..(y0 + ch) {
            for x in x0..(x0 + cw) {
                let v = image[y * width + x];
                if v.is_finite() {
                    corners.push(v);
                }
            }
        }
    }
    let mut center = Vec::new();
    let step = (width.min(height) / 80).max(1);
    for y in ((height / 4)..((height * 3) / 4)).step_by(step) {
        for x in ((width / 4)..((width * 3) / 4)).step_by(step) {
            let v = image[y * width + x];
            if v.is_finite() {
                center.push(v);
            }
        }
    }
    if corners.is_empty() || center.is_empty() {
        return None;
    }
    let corner_med = median_f64(&corners).unwrap_or(0.0);
    let corner_mad = crate::math::mad_sigma_f64(&corners).unwrap_or(0.0);
    let int_p20 = crate::math::percentile_f64(&center, 20.0).unwrap_or(corner_med);
    let int_med = median_f64(&center).unwrap_or(corner_med);
    let int_p80 = crate::math::percentile_f64(&center, 80.0).unwrap_or(corner_med);
    let min_v = image
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::INFINITY, f64::min);
    let max_v = image
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (max_v - min_v).max(1e-6);

    let dark_bench =
        corner_med < int_p20 - 0.14 * span && corner_mad < 0.08 * span && int_med > corner_med;
    let bright_bench = corner_med >= min_v + 0.88 * span
        && corner_med > int_p80 + 0.20 * span
        && corner_mad < 0.05 * span
        && int_med < corner_med;
    if !dark_bench && !bright_bench {
        return None;
    }

    let thr = if dark_bench {
        0.5 * (corner_med + int_p20)
    } else {
        0.5 * (corner_med + int_p80)
    };
    let raw: Vec<bool> = if dark_bench {
        image.iter().map(|&v| v.is_finite() && v > thr).collect()
    } else {
        image.iter().map(|&v| v.is_finite() && v < thr).collect()
    };
    let filled = binary_fill_holes(&raw, width, height);
    let (cc, cnt) = connected_components_2d(&filled, width, height);
    if cnt == 0 {
        return None;
    }
    let mut areas = vec![0usize; (cnt as usize) + 1];
    for &l in &cc {
        if l > 0 {
            areas[l as usize] += 1;
        }
    }
    let (best_l, &best_area) = areas.iter().enumerate().skip(1).max_by_key(|&(_, &a)| a)?;
    let best_l = best_l as u32;
    if best_area < n / 5 {
        return None;
    }
    if cc[0] == best_l
        || cc[width - 1] == best_l
        || cc[(height - 1) * width] == best_l
        || cc[n - 1] == best_l
    {
        return None;
    }

    let mut sum_x = 0.0_f64;
    let mut sum_y = 0.0_f64;
    for y in 0..height {
        for x in 0..width {
            if cc[y * width + x] == best_l {
                sum_x += x as f64;
                sum_y += y as f64;
            }
        }
    }
    let cx = sum_x / (best_area as f64);
    let cy = sum_y / (best_area as f64);
    let r_dish = det_sqrt((best_area as f64) / PI);
    // Plastic Petri dish wall + specular bevel + molded bottom stacking ribs & recycling numbers
    // span outer ~26-27% of dish outer silhouette
    let erode_frac = rim_erosion_fraction.clamp(0.0, 0.4).max(0.27);
    let r_roi = (r_dish * (1.0 - erode_frac)).max(4.0);
    let r_pad = (r_dish * 0.90).max(r_roi);
    let r_roi2 = r_roi * r_roi;
    let r_pad2 = r_pad * r_pad;

    let mut roi_mask = vec![false; n];
    let mut pad_mask = vec![false; n];
    for y in 0..height {
        let dy = (y as f64) - cy;
        for x in 0..width {
            let dx = (x as f64) - cx;
            let d2 = dx * dx + dy * dy;
            let idx = y * width + x;
            if d2 <= r_pad2 && cc[idx] == best_l {
                pad_mask[idx] = true;
                if d2 <= r_roi2 {
                    roi_mask[idx] = true;
                }
            }
        }
    }
    let roi_cnt = roi_mask.iter().filter(|&&b| b).count();
    if roi_cnt < 64 {
        return None;
    }
    // Nominal flat agar bed inside plastic wall is ~0.88 * r_dish
    let r_agar_nom = (r_dish * 0.88).max(r_roi);
    let nom_area = det_round(PI * r_agar_nom * r_agar_nom) as usize;
    Some((roi_mask, pad_mask, nom_area.max(roi_cnt)))
}

/// Quantify colonies inside a single circular well with inner rim meniscus exclusion,
/// Beer-Lambert optical density conversion (for brightfield scans), adaptive Otsu,
/// and H-maxima distance-transform watershed clump splitting.
pub fn quantify_clonogenic_well(
    image: &[f64],
    width: usize,
    height: usize,
    well: &WellSpec,
    params: &ColonyAssayParams,
) -> EngineResult<WellColonyResult> {
    let (res, _, _, _, _, _) =
        quantify_clonogenic_well_submask(image, width, height, well, params)?;
    Ok(res)
}

fn quantify_clonogenic_well_submask(
    image: &[f64],
    width: usize,
    height: usize,
    well: &WellSpec,
    params: &ColonyAssayParams,
) -> EngineResult<(WellColonyResult, Vec<u32>, usize, usize, usize, usize)> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !well.center_x.is_finite()
        || !well.center_y.is_finite()
        || !well.radius_px.is_finite()
        || !params.pixel_size_mm.is_finite()
        || params.pixel_size_mm <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "well coordinates, radius_px, and pixel_size_mm must be finite and valid".into(),
        ));
    }
    let eff_r = well.radius_px * (1.0 - params.rim_erosion_fraction.clamp(0.0, 0.4));
    if eff_r <= 2.0 {
        return Err(EngineError::InvalidInput(
            "effective well radius too small".into(),
        ));
    }

    // Crop tight bounding box around eroded well for fast processing
    let x0_i = (well.center_x - eff_r - 2.0) as isize;
    let y0_i = (well.center_y - eff_r - 2.0) as isize;
    let x1_i = (well.center_x + eff_r + 2.0) as isize;
    let y1_i = (well.center_y + eff_r + 2.0) as isize;
    if x1_i <= 0 || y1_i <= 0 || x0_i >= width as isize || y0_i >= height as isize {
        return Err(EngineError::InvalidInput(
            "well outside image bounds".into(),
        ));
    }
    let x0 = x0_i.clamp(0, width as isize) as usize;
    let y0 = y0_i.clamp(0, height as isize) as usize;
    let x1 = x1_i.clamp(0, width as isize) as usize;
    let y1 = y1_i.clamp(0, height as isize) as usize;
    let cw = x1.saturating_sub(x0);
    let ch = y1.saturating_sub(y0);
    if cw < 5 || ch < 5 {
        return Err(EngineError::InvalidInput(
            "well outside image bounds".into(),
        ));
    }

    let r_nom = well.radius_px;
    let r_nom2 = r_nom * r_nom;
    let nx0 = det_floor(well.center_x - r_nom).max(0.0) as usize;
    let ny0 = det_floor(well.center_y - r_nom).max(0.0) as usize;
    let nx1 = (det_ceil(well.center_x + r_nom) as usize).min(width.saturating_sub(1));
    let ny1 = (det_ceil(well.center_y + r_nom) as usize).min(height.saturating_sub(1));
    let mut nominal_well_area_px = 0usize;
    if nx0 <= nx1 && ny0 <= ny1 {
        for gy in ny0..=ny1 {
            let dy = (gy as f64) - well.center_y;
            for gx in nx0..=nx1 {
                let dx = (gx as f64) - well.center_x;
                if dx * dx + dy * dy <= r_nom2 {
                    nominal_well_area_px += 1;
                }
            }
        }
    }

    let r2 = eff_r * eff_r;
    let mut well_mask = vec![false; cw * ch];
    let mut well_vals = Vec::new();
    for y in 0..ch {
        let dy = ((y + y0) as f64) - well.center_y;
        for x in 0..cw {
            let dx = ((x + x0) as f64) - well.center_x;
            if dx * dx + dy * dy <= r2 {
                well_mask[y * cw + x] = true;
                well_vals.push(image[(y + y0) * width + (x + x0)]);
            }
        }
    }

    let dark_on_light = resolve_colony_polarity_in_mask(&well_vals, params)?;
    let (res, sub_labels) = quantify_colony_region(
        image,
        width,
        x0,
        y0,
        cw,
        ch,
        &well_mask,
        nominal_well_area_px,
        &well.well_id,
        well.dose,
        well.seeded_cells,
        dark_on_light,
        params,
    )?;
    Ok((res, sub_labels, x0, y0, cw, ch))
}

/// Quantify an entire clonogenic plate (or full-frame single dish when `wells` is empty)
/// AND return the stitched full-image `u32` watershed instance mask (globally unique IDs
/// `1..=N_total`, with `< min_colony_area_px` specks zeroed out).
pub fn quantify_clonogenic_plate_with_mask(
    image: &[f64],
    width: usize,
    height: usize,
    wells: &[WellSpec],
    params: &ColonyAssayParams,
) -> EngineResult<(ColonyPlateReport, Vec<u32>)> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: image.len().to_string(),
        });
    };
    if width == 0 || height == 0 || image.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !params.pixel_size_mm.is_finite() || params.pixel_size_mm <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_mm must be finite and positive".into(),
        ));
    }

    // Single-dish / full-frame fallback when no explicit well grid is specified
    if wells.is_empty() {
        let detected_dish =
            detect_single_petri_dish_masks(image, width, height, params.rim_erosion_fraction);
        let is_framed_dish = detected_dish.is_some();
        let (roi_mask, pad_mask, nom_area) =
            detected_dish.unwrap_or_else(|| (vec![true; n], vec![true; n], n));
        let mask_vals: Vec<f64> = (0..n).filter(|&i| roi_mask[i]).map(|i| image[i]).collect();
        let dark_on_light = resolve_colony_polarity_in_mask(&mask_vals, params)?;
        let work_img: Vec<f64>;
        let img_ref: &[f64] = if !dark_on_light && width.min(height) >= 256 {
            let agar_med = median_f64(&mask_vals).unwrap_or(0.0);
            let half_len = (det_round(0.03 * (width.min(height) as f64)) as usize).clamp(18, 110);
            work_img = suppress_orthogonal_counting_grid(
                image, &pad_mask, agar_med, width, height, half_len,
            );
            &work_img
        } else {
            image
        };

        // Scale physical minimum colony area on high-resolution framed Petri-dish photographs so
        // microscopic (<0.35 mm) plastic scratches/lint flecks on 8-MP dishes are rejected when
        // caller left the low-res 8-px default.
        let mut eff_params = params.clone();
        if is_framed_dish && width.min(height) >= 1200 && eff_params.min_colony_area_px <= 16 {
            eff_params.min_colony_area_px = eff_params
                .min_colony_area_px
                .max((nom_area / 20_000).max(96));
        }

        // Crop tight bounding box around `roi_mask` so EDT/watershed does not scan empty frame borders
        let mut x0 = width;
        let mut y0 = height;
        let mut x1 = 0usize;
        let mut y1 = 0usize;
        for y in 0..height {
            for x in 0..width {
                if roi_mask[y * width + x] {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        if x0 > x1 || y0 > y1 {
            return Err(EngineError::EmptyData("dish mask has zero pixels".into()));
        }
        let cw = x1 - x0 + 1;
        let ch = y1 - y0 + 1;
        let mut sub_roi = vec![false; cw * ch];
        for sy in 0..ch {
            for sx in 0..cw {
                sub_roi[sy * cw + sx] = roi_mask[(y0 + sy) * width + (x0 + sx)];
            }
        }
        let (res, sub_labels) = quantify_colony_region(
            img_ref,
            width,
            x0,
            y0,
            cw,
            ch,
            &sub_roi,
            nom_area,
            "full_frame",
            0.0,
            0.0,
            dark_on_light,
            &eff_params,
        )?;
        let mut full_labels = vec![0u32; n];
        if res.colony_count > 0 {
            for sy in 0..ch {
                for sx in 0..cw {
                    let l = sub_labels[sy * cw + sx];
                    if l > 0 {
                        full_labels[(y0 + sy) * width + (x0 + sx)] = l;
                    }
                }
            }
        }
        return Ok((
            ColonyPlateReport {
                control_plating_efficiency: 0.0,
                area_corrected_control_plating_efficiency: 0.0,
                wells: vec![res],
            },
            full_labels,
        ));
    }

    let mut results = Vec::with_capacity(wells.len());
    let mut full_labels = vec![0u32; n];
    let mut id_offset: u32 = 0;

    for w in wells {
        let (res, sub_labels, x0, y0, cw, ch) =
            quantify_clonogenic_well_submask(image, width, height, w, params)?;
        let count_in_well = res.colony_count as u32;
        for sy in 0..ch {
            let dst_row = (y0 + sy) * width;
            let src_row = sy * cw;
            for sx in 0..cw {
                let lbl = sub_labels[src_row + sx];
                if lbl > 0 {
                    full_labels[dst_row + x0 + sx] = id_offset + lbl;
                }
            }
        }
        id_offset = id_offset.saturating_add(count_in_well);
        results.push(res);
    }

    let ctrl_pes: Vec<f64> = wells
        .iter()
        .zip(results.iter())
        .filter(|(w, _)| w.is_control)
        .filter_map(|(_, r)| r.plating_efficiency)
        .collect();
    let ctrl_pe = if !ctrl_pes.is_empty() {
        ctrl_pes.iter().sum::<f64>() / (ctrl_pes.len() as f64)
    } else {
        results
            .first()
            .and_then(|r| r.plating_efficiency)
            .unwrap_or(1.0)
    };

    let ctrl_corr_pes: Vec<f64> = wells
        .iter()
        .zip(results.iter())
        .filter(|(w, _)| w.is_control)
        .filter_map(|(_, r)| r.area_corrected_plating_efficiency)
        .collect();
    let area_corrected_ctrl_pe = if !ctrl_corr_pes.is_empty() {
        ctrl_corr_pes.iter().sum::<f64>() / (ctrl_corr_pes.len() as f64)
    } else {
        results
            .first()
            .and_then(|r| r.area_corrected_plating_efficiency)
            .unwrap_or(ctrl_pe)
    };

    for r in &mut results {
        if ctrl_pe > 1e-12 && r.seeded_cells > 0.0 {
            r.surviving_fraction = Some((r.colony_count as f64) / (r.seeded_cells * ctrl_pe));
        }
    }

    Ok((
        ColonyPlateReport {
            control_plating_efficiency: ctrl_pe,
            area_corrected_control_plating_efficiency: area_corrected_ctrl_pe,
            wells: results,
        },
        full_labels,
    ))
}

/// Quantify an entire clonogenic multi-well plate, computing Control Plating Efficiency (PE)
/// and per-well Surviving Fraction $\text{SF}(D) = N_c(D) / (N_{\text{seeded}}(D) \cdot \text{PE})$.
pub fn quantify_clonogenic_plate(
    image: &[f64],
    width: usize,
    height: usize,
    wells: &[WellSpec],
    params: &ColonyAssayParams,
) -> EngineResult<ColonyPlateReport> {
    if wells.is_empty() {
        return Err(EngineError::EmptyData("no wells specified".into()));
    }
    Ok(quantify_clonogenic_plate_with_mask(image, width, height, wells, params)?.0)
}

// ---------------------------------------------------------------------------
// 2. Halo-Robust Spheroid / Organoid Quantifier (+ Necrotic Core Ratio)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpheroidResult {
    pub area_px: usize,
    pub area_um2: f64,
    pub centroid_x_px: f64,
    pub centroid_y_px: f64,
    pub equiv_diameter_um: f64,
    pub major_axis_um: f64,
    pub minor_axis_um: f64,
    pub spherical_volume_um3: f64,
    pub prolate_volume_um3: f64,
    pub circularity: f64,
    pub solidity: f64,
    pub roughness_index: f64,
    pub necrotic_core_area_ratio: f64,
    pub necrotic_core_intensity_ratio: Option<f64>,
    pub is_brightfield_proxy: bool,
}

fn scharr_gradient_magnitude(image: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; width * height];
    for y in 1..(height.saturating_sub(1)) {
        for x in 1..(width.saturating_sub(1)) {
            let p = |xx: usize, yy: usize| image[yy * width + xx];
            let gx = -3.0 * p(x - 1, y - 1) + 3.0 * p(x + 1, y - 1) - 10.0 * p(x - 1, y)
                + 10.0 * p(x + 1, y)
                - 3.0 * p(x - 1, y + 1)
                + 3.0 * p(x + 1, y + 1);
            let gy = -3.0 * p(x - 1, y - 1) - 10.0 * p(x, y - 1) - 3.0 * p(x + 1, y - 1)
                + 3.0 * p(x - 1, y + 1)
                + 10.0 * p(x, y + 1)
                + 3.0 * p(x + 1, y + 1);
            out[y * width + x] = det_hypot(gx, gy) / 32.0;
        }
    }
    out
}

/// Halo-robust spheroid/organoid morphometry and necrotic core ratio quantifier.
/// Uses Scharr boundary gradient + 5x5 local texture SD + closing + hole-filling so
/// phase/DIC diffraction halos do not fracture the spheroid contour.
pub fn quantify_spheroid(
    brightfield: &[f64],
    live_fluo: Option<&[f64]>,
    dead_fluo: Option<&[f64]>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> EngineResult<SpheroidResult> {
    Ok(quantify_spheroid_with_mask(
        brightfield,
        live_fluo,
        dead_fluo,
        width,
        height,
        pixel_size_um,
    )?
    .0)
}

/// Compute isotropic 8-direction Cauchy-Crofton perimeter across axial `(1,0), (0,1)`,
/// diagonal `(1,1), (-1,1)`, and knight `(2,1), (1,2), (-1,2), (-2,1)` lattice lines.
/// Eliminates the 21.5% Manhattan axis-alignment bias so circles (`~1.00`), axis-aligned squares
/// (`~0.80`), and 45°-rotated diamonds (`~0.80`) have rotation-invariant circularity.
fn cauchy_crofton_perimeter_8dir(mask: &[bool], width: usize, height: usize) -> f64 {
    let dirs: &[(isize, isize, f64)] = &[
        // delta_theta / L:
        // axial: atan(1/2) / 1.0 = 0.4636476090008061
        (1, 0, 0.463_647_609_000_806_1),
        (0, 1, 0.463_647_609_000_806_1),
        // diagonal: (pi/4 - atan(1/2)) / sqrt(2) = 0.22751200282192205
        (1, 1, 0.227_512_002_821_922_05),
        (-1, 1, 0.227_512_002_821_922_05),
        // knight: (pi/8) / sqrt(5) = 0.17562036827601843
        (2, 1, 0.175_620_368_276_018_43),
        (1, 2, 0.175_620_368_276_018_43),
        (-1, 2, 0.175_620_368_276_018_43),
        (-2, 1, 0.175_620_368_276_018_43),
    ];
    let w_i = width as isize;
    let h_i = height as isize;
    let pad = 2isize;
    let mut sum = 0.0_f64;
    for &(dx, dy, weight) in dirs {
        let mut crossings = 0usize;
        for y in -pad..(h_i + pad) {
            let in_y0 = y >= 0 && y < h_i;
            let y1 = y + dy;
            let in_y1 = y1 >= 0 && y1 < h_i;
            if !in_y0 && !in_y1 {
                continue;
            }
            for x in -pad..(w_i + pad) {
                let b0 = in_y0 && x >= 0 && x < w_i && mask[(y as usize) * width + (x as usize)];
                let x1 = x + dx;
                let b1 =
                    in_y1 && x1 >= 0 && x1 < w_i && mask[(y1 as usize) * width + (x1 as usize)];
                if b0 != b1 {
                    crossings += 1;
                }
            }
        }
        sum += (crossings as f64) * weight;
    }
    0.5 * sum
}

/// Halo-robust spheroid/organoid quantifier returning BOTH `SpheroidResult` AND the exact
/// full-image `u32` label mask (`0 = background`, `1 = viable spheroid rim`, `2 = necrotic core`).
pub fn quantify_spheroid_with_mask(
    brightfield: &[f64],
    live_fluo: Option<&[f64]>,
    dead_fluo: Option<&[f64]>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> EngineResult<(SpheroidResult, Vec<u32>)> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: brightfield.len().to_string(),
        });
    };
    if width < 9 || height < 9 || brightfield.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (>=9x9)", width, height),
            actual: brightfield.len().to_string(),
        });
    }
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(EngineError::CalibrationError(
            "pixel_size_um must be positive".into(),
        ));
    }

    // Primary absorptive silhouette segmentation: uses log-compressed negative contrast relative to
    // outer border background (`dark_sig = max(0, bg_med - I)`), which:
    //   1. Cancels bright outer phase-contrast diffraction halos (`I > bg_med => dark_sig == 0`)!
    //   2. Captures asymmetric / soft out-of-focus spheroid rims without needing a closed gradient ring!
    //   3. Avoids 5x5 local-SD window dilation on small spheroids (`r = 5..15 px`) and sharp shapes!
    let bx = (width / 20).clamp(1, 8);
    let by = (height / 20).clamp(1, 8);
    let mut border_vals = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if x < bx || x + bx >= width || y < by || y + by >= height {
                let v = brightfield[y * width + x];
                if v.is_finite() {
                    border_vals.push(v);
                }
            }
        }
    }
    let bg_med = median_f64(&border_vals).unwrap_or(255.0);
    let bg_mad = crate::math::mad_sigma_f64(&border_vals).unwrap_or(0.0);

    let mut dark_sig = vec![0.0_f64; n];
    let mut max_dark = 0.0_f64;
    for i in 0..n {
        let d = (bg_med - brightfield[i]).max(0.0);
        dark_sig[i] = d;
        if d > max_dark {
            max_dark = d;
        }
    }

    let mut filled: Option<Vec<bool>> = None;
    if max_dark > (4.5 * bg_mad).max(1e-6) {
        // Core-winsorized linear absorptive contrast: cap the darkest 30% of above-noise foreground
        // pixels so a pitch-black necrotic core never starves Otsu from including a lighter viable
        // shell, while keeping linear `[0 .. fg_p70]` edge profiles so soft blurred rims segment
        // right at their 50% half-maximum contour instead of flaring outward.
        let fg_gate = (3.5 * bg_mad).max(max_dark * 0.05);
        let fg_samples: Vec<f64> = dark_sig.iter().copied().filter(|&d| d > fg_gate).collect();
        let cap_dark = if fg_samples.len() >= 16 {
            crate::math::percentile_f64(&fg_samples, 70.0)
                .unwrap_or(max_dark)
                .max(fg_gate * 2.0)
        } else {
            max_dark
        };
        let win_dark: Vec<f64> = dark_sig.iter().map(|&d| d.min(cap_dark)).collect();
        if let Ok(t_win) = threshold_otsu(&win_dark) {
            let eff_t = t_win.max(3.5 * bg_mad);
            let raw_dark: Vec<bool> = win_dark.iter().map(|&v| v > eff_t).collect();
            let raw_area = raw_dark.iter().filter(|&&b| b).count();
            if raw_area >= 4 && raw_area * 10 < n * 9 {
                let est_r = det_sqrt((raw_area as f64) / PI);
                let close_r = if est_r < 14.0 {
                    0
                } else if est_r < 32.0 {
                    1
                } else {
                    2
                };
                let closed = binary_close(&raw_dark, width, height, close_r);
                let cand = binary_fill_holes(&closed, width, height);
                if cand.iter().any(|&b| b) {
                    filled = Some(cand);
                }
            }
        }
    }

    // Fallback for purely zero-mean phase-texture organoids (no net brightfield absorption)
    let filled = match filled {
        Some(f) => f,
        None => {
            let grad = scharr_gradient_magnitude(brightfield, width, height);
            let lstd = local_std_map_2d(brightfield, width, height, 2);
            let max_g = grad.iter().copied().fold(1e-9_f64, f64::max);
            let max_s = lstd.iter().copied().fold(1e-9_f64, f64::max);
            let energy: Vec<f64> = grad
                .iter()
                .zip(lstd.iter())
                .map(|(&g, &s)| 0.5 * (g / max_g) + 0.5 * (s / max_s))
                .collect();
            let thresh = threshold_otsu(&energy)?;
            let raw_edges: Vec<bool> = energy.iter().map(|&e| e > thresh).collect();
            let prelim_area = raw_edges.iter().filter(|&&b| b).count();
            let est_r = det_sqrt((prelim_area as f64) / PI);
            let close_r = if est_r < 12.0 {
                1
            } else if est_r < 24.0 {
                2
            } else {
                3
            };
            let closed = binary_close(&raw_edges, width, height, close_r);
            let filled_raw = binary_fill_holes(&closed, width, height);
            let eroded = binary_erode_disk(&filled_raw, width, height, close_r.min(2));
            if eroded.iter().any(|&b| b) {
                eroded
            } else {
                filled_raw
            }
        }
    };

    let (labels, count) = connected_components_2d(&filled, width, height);
    if count == 0 {
        return Err(EngineError::EmptyData("no spheroid detected".into()));
    }
    let mut comp_counts = vec![0usize; (count as usize) + 1];
    for &l in &labels {
        if l > 0 {
            comp_counts[l as usize] += 1;
        }
    }
    let (best_lbl, _) = comp_counts
        .iter()
        .enumerate()
        .skip(1)
        .max_by_key(|&(_, &c)| c)
        .unwrap();
    let sph_mask: Vec<bool> = labels.iter().map(|&l| l == best_lbl as u32).collect();

    let mut coords = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if sph_mask[y * width + x] {
                coords.push((x, y));
            }
        }
    }

    let area_px = coords.len();
    let area_f = area_px as f64;
    let area_um2 = area_f * pixel_size_um * pixel_size_um;
    let cx = coords.iter().map(|c| c.0 as f64).sum::<f64>() / area_f;
    let cy = coords.iter().map(|c| c.1 as f64).sum::<f64>() / area_f;

    let mut m20 = 0.0;
    let mut m02 = 0.0;
    let mut m11 = 0.0;
    for &(x, y) in &coords {
        let dx = (x as f64) - cx;
        let dy = (y as f64) - cy;
        m20 += dx * dx;
        m02 += dy * dy;
        m11 += dx * dy;
    }
    m20 = m20 / area_f + 1.0 / 12.0;
    m02 = m02 / area_f + 1.0 / 12.0;
    m11 /= area_f;
    let common = det_sqrt((m20 - m02) * (m20 - m02) + 4.0 * m11 * m11);
    let major_um = 4.0 * det_sqrt((0.5 * (m20 + m02 + common)).max(1e-12)) * pixel_size_um;
    let minor_um = 4.0 * det_sqrt((0.5 * (m20 + m02 - common)).max(0.0)) * pixel_size_um;

    let equiv_diameter_um = 2.0 * det_sqrt(area_um2 / PI);
    let spherical_volume_um3 =
        (PI / 6.0) * equiv_diameter_um * equiv_diameter_um * equiv_diameter_um;
    let prolate_volume_um3 = (PI / 6.0) * major_um * minor_um * minor_um;

    let perim_px =
        cauchy_crofton_perimeter_8dir(&sph_mask, width, height).max(det_sqrt(4.0 * PI * area_f));
    let circularity = ((4.0 * PI * area_f) / (perim_px * perim_px)).clamp(0.0, 1.0);
    let hull_area = convex_hull_area_px(&coords);
    let solidity = (area_f / hull_area).clamp(0.0, 1.0);
    let roughness_index = (perim_px / (PI * (equiv_diameter_um / pixel_size_um))).max(1.0);

    // Necrotic Core Ratio (Fluorescence Live/Dead if provided, else Brightfield OD proxy).
    // Guard against unimodal noise in healthy spheroids via exterior background floor / OD floor.
    let mut label_mask = vec![0u32; n];
    for i in 0..n {
        if sph_mask[i] {
            label_mask[i] = 1;
        }
    }
    let (ncr_area, ncr_int, is_bf_proxy) = match (live_fluo, dead_fluo) {
        (Some(live), Some(dead)) if live.len() == n && dead.len() == n => {
            let mut dead_in = Vec::with_capacity(area_px);
            let mut dead_bg = Vec::new();
            let mut sum_live = NeumaierSum::new();
            let mut sum_dead = NeumaierSum::new();
            for i in 0..n {
                if sph_mask[i] {
                    dead_in.push(dead[i]);
                    sum_live.add(live[i].max(0.0));
                    sum_dead.add(dead[i].max(0.0));
                } else {
                    dead_bg.push(dead[i]);
                }
            }
            let dead_bg_med = median_f64(&dead_bg).unwrap_or(0.0);
            let dead_bg_mad = crate::math::mad_sigma_f64(&dead_bg).unwrap_or(0.0);
            let dead_floor = dead_bg_med + 4.0 * dead_bg_mad.max(1e-6);
            let dead_max = dead_in.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let mut dead_area = 0usize;
            if dead_max > dead_floor {
                let dead_t = threshold_otsu(&dead_in)
                    .unwrap_or(f64::INFINITY)
                    .max(dead_floor);
                for i in 0..n {
                    if sph_mask[i] && dead[i] > dead_t {
                        dead_area += 1;
                        label_mask[i] = 2;
                    }
                }
            }
            let tot_fluo = sum_live.total() + sum_dead.total();
            let int_ratio = if tot_fluo > 1e-12 {
                sum_dead.total() / tot_fluo
            } else {
                0.0
            };
            ((dead_area as f64) / area_f, Some(int_ratio), false)
        }
        _ => {
            // Brightfield OD proxy inside spheroid interior: subtract expected 3D Beer-Lambert
            // spherical chord attenuation `k_shell * sqrt(u * (2 - u))` estimated from the viable
            // outer shell (`u = edt / edt_max in [0.12, 0.42]`) so healthy translucent 3D spheres
            // are not falsely flagged ~60% necrotic solely from thicker center path length.
            let mut bg_vals = Vec::new();
            for i in 0..n {
                if !sph_mask[i] {
                    bg_vals.push(brightfield[i]);
                }
            }
            let i0 = median_f64(&bg_vals).unwrap_or(255.0).max(1e-6);
            let edt = euclidean_distance_transform_2d(&sph_mask, width, height);
            let d_max = edt
                .iter()
                .zip(sph_mask.iter())
                .filter(|(_, &m)| m)
                .map(|(&d, _)| d)
                .fold(0.0_f64, f64::max)
                .max(1.0);

            let mut od_in = Vec::with_capacity(area_px);
            let mut od_indices = Vec::with_capacity(area_px);
            let mut u_in = Vec::with_capacity(area_px);
            let mut chord_in = Vec::with_capacity(area_px);
            let mut shell_mu = Vec::new();

            for i in 0..n {
                if sph_mask[i] {
                    let ratio = (brightfield[i].max(i0 * 1e-4) / i0).clamp(1e-4, 10.0);
                    let od = (-det_log10(ratio)).max(0.0);
                    let u = (edt[i] / d_max).clamp(0.0, 1.0);
                    let chord = det_sqrt((u * (2.0 - u)).max(1e-6));
                    if (0.12..=0.42).contains(&u) {
                        shell_mu.push(od / chord);
                    }
                    od_in.push(od);
                    od_indices.push(i);
                    u_in.push(u);
                    chord_in.push(chord);
                }
            }

            let k_shell = if shell_mu.len() >= 8 {
                crate::math::percentile_f64(&shell_mu, 75.0).unwrap_or(0.0)
            } else {
                0.0
            };
            let excess_od: Vec<f64> = od_in
                .iter()
                .zip(chord_in.iter())
                .zip(u_in.iter())
                .map(|((&od, &ch), &u)| {
                    if u >= 0.14 {
                        (od - k_shell * ch).max(0.0)
                    } else {
                        0.0
                    }
                })
                .collect();

            let od_floor = 0.20_f64;
            let excess_max = excess_od.iter().copied().fold(0.0_f64, f64::max);
            let mut core_area = 0usize;
            if excess_max > od_floor {
                if let Ok(t) = threshold_otsu(&excess_od) {
                    let eff_t = t.max(od_floor);
                    for (&v, &idx) in excess_od.iter().zip(od_indices.iter()) {
                        if v > eff_t {
                            core_area += 1;
                            label_mask[idx] = 2;
                        }
                    }
                }
            }
            ((core_area as f64) / area_f, None, true)
        }
    };

    Ok((
        SpheroidResult {
            area_px,
            area_um2,
            centroid_x_px: cx,
            centroid_y_px: cy,
            equiv_diameter_um,
            major_axis_um: major_um,
            minor_axis_um: minor_um,
            spherical_volume_um3,
            prolate_volume_um3,
            circularity,
            solidity,
            roughness_index,
            necrotic_core_area_ratio: ncr_area,
            necrotic_core_intensity_ratio: ncr_int,
            is_brightfield_proxy: is_bf_proxy,
        },
        label_mask,
    ))
}

// ---------------------------------------------------------------------------
// 3. Texture-Based Time-Lapse Scratch-Wound Kinetics Quantifier
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScratchWoundParams {
    /// Half-window radius in pixels for local texture SD (`default = 6`, i.e. 13x13).
    pub texture_half_window_px: usize,
    /// Physical spacing (`um / px`).
    pub pixel_size_um: f64,
    /// Time interval between consecutive frames in hours.
    pub dt_hours: f64,
    /// Optional fixed texture SD threshold; if `None`, Otsu calibrated on frame `t = 0` and locked.
    pub locked_texture_threshold: Option<f64>,
}

impl Default for ScratchWoundParams {
    fn default() -> Self {
        Self {
            texture_half_window_px: 6,
            pixel_size_um: 1.0,
            dt_hours: 2.0,
            locked_texture_threshold: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WoundTimepointMetrics {
    pub frame_index: usize,
    pub time_hours: f64,
    pub wound_area_px: usize,
    pub wound_area_um2: f64,
    pub mean_width_px: f64,
    pub mean_width_um: f64,
    pub width_std_px: f64,
    pub pct_closure: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScratchWoundSeriesReport {
    pub calibrated_texture_threshold: f64,
    pub initial_wound_area_px: usize,
    pub final_pct_closure: f64,
    /// Single cell-front migration velocity `v_front = -0.5 * d(mean_width)/dt`.
    pub front_velocity_px_per_h: f64,
    pub front_velocity_um_per_h: f64,
    pub area_closure_rate_um2_per_h: f64,
    pub linear_fit_r_squared: f64,
    /// Detected scratch-wound orientation (`true` = horizontal gap running along X; `false` = vertical along Y).
    #[serde(default)]
    pub is_horizontal: bool,
    /// Detected wound span along its primary length axis at `t = 0` (pixels).
    #[serde(default)]
    pub wound_length_px: f64,
    pub timepoints: Vec<WoundTimepointMetrics>,
}

/// Quantify a label-free brightfield/phase-contrast scratch-wound time-lapse series using
/// fast integral-image local texture SD with $t = 0$ locked thresholding and linear-phase
/// migration front velocity regression.
pub fn quantify_scratch_wound_series(
    frames: &[&[f64]],
    width: usize,
    height: usize,
    params: &ScratchWoundParams,
) -> EngineResult<ScratchWoundSeriesReport> {
    Ok(quantify_scratch_wound_series_with_masks(frames, width, height, params)?.0)
}

/// Quantify a scratch-wound time-lapse series AND return the exact per-frame binary wound
/// gap masks (`0 = cell monolayer`, `1 = wound gap`, one `Vec<u8>` per frame).
pub fn quantify_scratch_wound_series_with_masks(
    frames: &[&[f64]],
    width: usize,
    height: usize,
    params: &ScratchWoundParams,
) -> EngineResult<(ScratchWoundSeriesReport, Vec<Vec<u8>>)> {
    if frames.is_empty() || width < 16 || height < 16 {
        return Err(EngineError::InvalidInput(
            "scratch-wound series requires >= 1 frame of size >= 16x16".into(),
        ));
    }
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: "frame dimension overflow".into(),
        });
    };
    if frames.iter().any(|f| f.len() != n) {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: "mismatched frame size".into(),
        });
    }
    if !params.dt_hours.is_finite() || params.dt_hours <= 0.0 {
        return Err(EngineError::CalibrationError(
            "dt_hours must be positive".into(),
        ));
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::CalibrationError(
            "pixel_size_um must be positive".into(),
        ));
    }

    let hw = params.texture_half_window_px.clamp(2, 25);
    let high_res_auto = width.min(height) >= 768 && params.locked_texture_threshold.is_none();
    let hw_macro = if high_res_auto {
        (width.min(height) / 64).clamp(hw, 36)
    } else {
        hw
    };
    let morph_r = if high_res_auto {
        (width.min(height) / 512).clamp(2, 5)
    } else {
        2
    };

    // Detect dark microscope objective vignetting on high-resolution brightfield/phase images
    // (e.g. dark left margin < 38% of sheet median) so vignette shadows are never merged into wound.
    let detect_vignette = |frame: &[f64]| -> Vec<bool> {
        if !high_res_auto {
            return vec![false; n];
        }
        let stride = (width.min(height) / 256).max(2);
        let mut samp = Vec::new();
        for y in (0..height).step_by(stride) {
            for x in (0..width).step_by(stride) {
                let v = frame[y * width + x];
                if v.is_finite() {
                    samp.push(v);
                }
            }
        }
        let f_med = median_f64(&samp).unwrap_or(0.0);
        let f_p03 = crate::math::percentile_f64(&samp, 3.0).unwrap_or(f_med);
        if f_med > 30.0 && f_p03 < 0.36 * f_med {
            let v_gate = 0.40 * f_med;
            let raw_v: Vec<bool> = frame.iter().map(|&v| v < v_gate).collect();
            binary_dilate_disk(&raw_v, width, height, 4)
        } else {
            vec![false; n]
        }
    };

    let vig0 = detect_vignette(frames[0]);
    let tex_fine0 = local_std_map_2d(frames[0], width, height, hw);
    let (tex0, log_scale_ref, log_cap_val, locked_thresh) = if high_res_auto {
        let mut nv_vals = Vec::new();
        let step = (n / 65_536).max(1);
        for i in (0..n).step_by(step) {
            if !vig0[i] {
                nv_vals.push(tex_fine0[i]);
            }
        }
        let p10 = crate::math::percentile_f64(&nv_vals, 10.0).unwrap_or(1.0);
        let p92 = crate::math::percentile_f64(&nv_vals, 92.0).unwrap_or(10.0);
        let s_ref = (p10 * 0.5).max(0.25);
        let c_val = p92.max(s_ref * 2.0);
        let log_map: Vec<f64> = tex_fine0
            .iter()
            .map(|&t| det_ln(1.0 + t.min(c_val) / s_ref))
            .collect();
        let pooled = local_box_mean_2d(&log_map, width, height, hw_macro);
        let non_vig_pooled: Vec<f64> = (0..n).filter(|&i| !vig0[i]).map(|i| pooled[i]).collect();
        let thr = if non_vig_pooled.len() >= 16 {
            threshold_otsu(&non_vig_pooled)?
        } else {
            threshold_otsu(&pooled)?
        };
        (pooled, s_ref, c_val, thr)
    } else {
        let thr = match params.locked_texture_threshold {
            Some(t) => t,
            None => threshold_otsu(&tex_fine0)?,
        };
        (tex_fine0.clone(), 1.0, f64::INFINITY, thr)
    };

    let mut timepoints = Vec::with_capacity(frames.len());
    let mut frame_masks = Vec::with_capacity(frames.len());
    let mut initial_area: usize = 0;
    let mut initial_wound_mask = vec![false; n];
    let mut mono_ref_t0 = 1.0_f64;
    let mut is_horizontal = false;
    let mut length_min = 0usize;
    let mut length_max = height.saturating_sub(1);
    let mut wound_length_px = height as f64;
    let mut tilt_cos_theta = 1.0_f64;
    let mut unclipped_span: Option<(usize, usize)> = None;
    let px_um2 = params.pixel_size_um * params.pixel_size_um;

    for (t_idx, frame) in frames.iter().enumerate() {
        let vig = if t_idx == 0 {
            vig0.clone()
        } else {
            detect_vignette(frame)
        };
        let tex = if t_idx == 0 {
            tex0.clone()
        } else if high_res_auto {
            let mut fine_t = local_std_map_2d(frame, width, height, hw);
            // Normalize inter-frame lamp / contrast gain on the intact outer monolayer flanks
            // (`!initial_wound_mask && !vig`) so exposure/focus drift never collapses 24h closure.
            let step = (n / 32_768).max(1);
            let mut flank_vals = Vec::new();
            for i in (0..n).step_by(step) {
                if !initial_wound_mask[i] && !vig[i] {
                    flank_vals.push(fine_t[i]);
                }
            }
            if flank_vals.len() >= 32 && mono_ref_t0 > 1e-6 {
                let mono_t = median_f64(&flank_vals).unwrap_or(mono_ref_t0);
                if mono_t > 1e-6 {
                    let gain = (mono_ref_t0 / mono_t).clamp(0.5, 2.0);
                    for v in &mut fine_t {
                        *v *= gain;
                    }
                }
            }
            let log_map: Vec<f64> = fine_t
                .iter()
                .map(|&t| det_ln(1.0 + t.min(log_cap_val) / log_scale_ref))
                .collect();
            local_box_mean_2d(&log_map, width, height, hw_macro)
        } else {
            local_std_map_2d(frame, width, height, hw)
        };

        let low_tex: Vec<bool> = (0..n).map(|i| !vig[i] && tex[i] < locked_thresh).collect();
        let mut cleaned = binary_close(
            &binary_open(&low_tex, width, height, morph_r),
            width,
            height,
            morph_r,
        );
        if high_res_auto {
            // Fill small isolated floating dead-cell / debris islands enclosed strictly inside the
            // wound gap without altering monolayer borders or genuine healed cell bridges.
            let max_debris_area = (n / 600).max(64);
            let inv: Vec<bool> = cleaned.iter().map(|&b| !b).collect();
            let (inv_lbl, inv_cnt) = connected_components_2d(&inv, width, height);
            if inv_cnt > 0 {
                let mut inv_area = vec![0usize; (inv_cnt as usize) + 1];
                let mut touches_border = vec![false; (inv_cnt as usize) + 1];
                for y in 0..height {
                    for x in 0..width {
                        let l = inv_lbl[y * width + x] as usize;
                        if l > 0 {
                            inv_area[l] += 1;
                            if x == 0 || x + 1 == width || y == 0 || y + 1 == height {
                                touches_border[l] = true;
                            }
                        }
                    }
                }
                for i in 0..n {
                    let l = inv_lbl[i] as usize;
                    if l > 0 && !touches_border[l] && inv_area[l] <= max_debris_area {
                        cleaned[i] = true;
                    }
                }
            }
        }

        let (labels, count) = connected_components_2d(&cleaned, width, height);
        let mut active_labels = vec![false; (count as usize) + 1];

        if t_idx == 0 {
            // Select the central scratch-wound component at t=0 supporting BOTH vertical and horizontal scratches
            let mut best_label = 0u32;
            let mut best_score = 0.0_f64;
            let mut best_bounds = (
                0usize,
                width.saturating_sub(1),
                0usize,
                height.saturating_sub(1),
            );
            if count > 0 {
                // (area, sum_x, sum_y, x_min, x_max, y_min, y_max)
                let mut stats: Vec<(usize, f64, f64, usize, usize, usize, usize)> =
                    vec![(0, 0.0, 0.0, width, 0, height, 0); (count as usize) + 1];
                for y in 0..height {
                    for x in 0..width {
                        let l = labels[y * width + x] as usize;
                        if l > 0 {
                            let st = &mut stats[l];
                            st.0 += 1;
                            st.1 += x as f64;
                            st.2 += y as f64;
                            if x < st.3 {
                                st.3 = x;
                            }
                            if x > st.4 {
                                st.4 = x;
                            }
                            if y < st.5 {
                                st.5 = y;
                            }
                            if y > st.6 {
                                st.6 = y;
                            }
                        }
                    }
                }
                let mid_x = (width as f64) * 0.5;
                let mid_y = (height as f64) * 0.5;
                for (l, &(area, sum_x, sum_y, x_min, x_max, y_min, y_max)) in
                    stats.iter().enumerate().skip(1)
                {
                    if area == 0 {
                        continue;
                    }
                    let cx = sum_x / (area as f64);
                    let cy = sum_y / (area as f64);
                    let dist_center_x = det_fabs(cx - mid_x) / (width as f64);
                    let dist_center_y = det_fabs(cy - mid_y) / (height as f64);
                    let x_span = (x_max.saturating_sub(x_min) + 1) as f64;
                    let y_span = (y_max.saturating_sub(y_min) + 1) as f64;
                    let vert_score =
                        (area as f64) * (y_span / (height as f64)) / (0.25 + dist_center_x);
                    let horiz_score =
                        (area as f64) * (x_span / (width as f64)) / (0.25 + dist_center_y);
                    let score = vert_score.max(horiz_score);
                    if score > best_score {
                        best_score = score;
                        best_label = l as u32;
                        best_bounds = (x_min, x_max, y_min, y_max);
                    }
                }
            }
            if best_label == 0 {
                return Err(EngineError::EmptyData(
                    "no initial scratch wound detected at t=0".into(),
                ));
            }
            active_labels[best_label as usize] = true;
            for i in 0..n {
                initial_wound_mask[i] = labels[i] == best_label;
            }
            if high_res_auto {
                let step = (n / 32_768).max(1);
                let mut flank_vals = Vec::new();
                for i in (0..n).step_by(step) {
                    if !initial_wound_mask[i] && !vig[i] {
                        flank_vals.push(tex_fine0[i]);
                    }
                }
                if flank_vals.len() >= 32 {
                    mono_ref_t0 = median_f64(&flank_vals).unwrap_or(1.0);
                }
            }
            let (x_min, x_max, y_min, y_max) = best_bounds;
            let x_span = x_max.saturating_sub(x_min) + 1;
            let y_span = y_max.saturating_sub(y_min) + 1;
            is_horizontal = if x_span != y_span {
                x_span > y_span
            } else {
                (x_span as f64) / (width as f64) > (y_span as f64) / (height as f64)
            };
            if is_horizontal {
                length_min = x_min;
                length_max = x_max;
                wound_length_px = (x_span.max(1)) as f64;
            } else {
                length_min = y_min;
                length_max = y_max;
                wound_length_px = (y_span.max(1)) as f64;
            }

            // Estimate wound centerline tilt angle `theta` from unclipped interior cross-sections
            // at t=0 so tilted wounds (`10°..45°`) multiply slice chords by `cos(theta)` instead of
            // inflating width and front migration velocity by `sec(theta)`.
            let mut slice_centers: Vec<(usize, f64)> = Vec::new();
            if is_horizontal {
                for x in length_min..=length_max {
                    let mut y_lo = height;
                    let mut y_hi = 0usize;
                    let mut cnt = 0usize;
                    let mut sum_y = 0.0;
                    for y in 0..height {
                        if initial_wound_mask[y * width + x] {
                            cnt += 1;
                            sum_y += y as f64;
                            if y < y_lo {
                                y_lo = y;
                            }
                            if y > y_hi {
                                y_hi = y;
                            }
                        }
                    }
                    if cnt >= 3 && y_lo > 1 && y_hi + 2 < height {
                        slice_centers.push((x, sum_y / (cnt as f64)));
                    }
                }
            } else {
                for y in length_min..=length_max {
                    let mut x_lo = width;
                    let mut x_hi = 0usize;
                    let mut cnt = 0usize;
                    let mut sum_x = 0.0;
                    for x in 0..width {
                        if initial_wound_mask[y * width + x] {
                            cnt += 1;
                            sum_x += x as f64;
                            if x < x_lo {
                                x_lo = x;
                            }
                            if x > x_hi {
                                x_hi = x;
                            }
                        }
                    }
                    if cnt >= 3 && x_lo > 1 && x_hi + 2 < width {
                        slice_centers.push((y, sum_x / (cnt as f64)));
                    }
                }
            }
            if slice_centers.len() >= 10 {
                let trim = slice_centers.len() / 10;
                let core = &slice_centers[trim..(slice_centers.len() - trim)];
                if core.len() >= 8 {
                    let nf = core.len() as f64;
                    let mu_u = core.iter().map(|p| p.0 as f64).sum::<f64>() / nf;
                    let mu_v = core.iter().map(|p| p.1).sum::<f64>() / nf;
                    let mut suu = 0.0;
                    let mut suv = 0.0;
                    for &(u, v) in core {
                        let du = (u as f64) - mu_u;
                        suu += du * du;
                        suv += du * (v - mu_v);
                    }
                    if suu > 1e-9 {
                        let slope = suv / suu;
                        if det_fabs(slope) >= 0.03 && det_fabs(slope) <= 3.0 {
                            tilt_cos_theta = 1.0 / det_sqrt(1.0 + slope * slope);
                            unclipped_span = Some((core[0].0, core[core.len() - 1].0));
                        }
                    }
                }
            }
        } else {
            // For t > 0, include ALL cleaned gap components intersecting the t=0 wound footprint
            // so pinching/bridging wounds split into multiple sub-gaps are counted completely.
            for i in 0..n {
                let l = labels[i] as usize;
                if l > 0 && initial_wound_mask[i] {
                    active_labels[l] = true;
                }
            }
        }

        let mut wound_area_px = 0usize;
        let mut frame_mask = vec![0u8; n];
        for i in 0..n {
            let l = labels[i] as usize;
            if l > 0 && active_labels[l] {
                wound_area_px += 1;
                frame_mask[i] = 1;
            }
        }

        let (slice_lo, slice_hi) = unclipped_span.unwrap_or((length_min, length_max));
        let cross_widths: Vec<f64> = if is_horizontal {
            let mut cols = Vec::with_capacity(slice_hi.saturating_sub(slice_lo) + 1);
            for x in slice_lo..=slice_hi {
                let mut col_h = 0usize;
                for y in 0..height {
                    if frame_mask[y * width + x] != 0 {
                        col_h += 1;
                    }
                }
                cols.push((col_h as f64) * tilt_cos_theta);
            }
            cols
        } else {
            let mut rows = Vec::with_capacity(slice_hi.saturating_sub(slice_lo) + 1);
            for y in slice_lo..=slice_hi {
                let mut row_w = 0usize;
                for x in 0..width {
                    if frame_mask[y * width + x] != 0 {
                        row_w += 1;
                    }
                }
                rows.push((row_w as f64) * tilt_cos_theta);
            }
            rows
        };
        frame_masks.push(frame_mask);

        if t_idx == 0 {
            if wound_area_px == 0 {
                return Err(EngineError::EmptyData(
                    "no initial scratch wound detected at t=0".into(),
                ));
            }
            initial_area = wound_area_px;
        }
        let (slice_mean_w, width_std_px) = mean_std_f64(&cross_widths).unwrap_or((0.0, 0.0));
        let mean_width_px = if unclipped_span.is_some() && !cross_widths.is_empty() {
            slice_mean_w
        } else {
            (wound_area_px as f64) * tilt_cos_theta / wound_length_px.max(1.0)
        };
        if t_idx == 0 && unclipped_span.is_some() && mean_width_px > 1e-6 {
            wound_length_px = (initial_area as f64) / mean_width_px;
        }
        let pct_closure =
            (100.0 * (1.0 - (wound_area_px as f64) / (initial_area as f64))).clamp(-100.0, 100.0);

        timepoints.push(WoundTimepointMetrics {
            frame_index: t_idx,
            time_hours: (t_idx as f64) * params.dt_hours,
            wound_area_px,
            wound_area_um2: (wound_area_px as f64) * px_um2,
            mean_width_px,
            mean_width_um: mean_width_px * params.pixel_size_um,
            width_std_px,
            pct_closure,
        });
    }

    // Fit OLS slope d(mean_width)/dt over linear migration phase C(t) in [10%, 80%]
    let mut fit_pts: Vec<(f64, f64, f64)> = timepoints
        .iter()
        .filter(|tp| tp.pct_closure >= 10.0 && tp.pct_closure <= 80.0)
        .map(|tp| (tp.time_hours, tp.mean_width_px, tp.wound_area_um2))
        .collect();
    if fit_pts.len() < 2 {
        fit_pts = timepoints
            .iter()
            .map(|tp| (tp.time_hours, tp.mean_width_px, tp.wound_area_um2))
            .collect();
    }

    let (front_vel_px, area_rate_um2, r2) = if fit_pts.len() >= 2 {
        let nf = fit_pts.len() as f64;
        let mt = fit_pts.iter().map(|p| p.0).sum::<f64>() / nf;
        let mw = fit_pts.iter().map(|p| p.1).sum::<f64>() / nf;
        let ma = fit_pts.iter().map(|p| p.2).sum::<f64>() / nf;
        let mut stt = 0.0;
        let mut stw = 0.0;
        let mut sta = 0.0;
        let mut sww = 0.0;
        for &(t, w_px, a_um2) in &fit_pts {
            let dt = t - mt;
            let dw = w_px - mw;
            stt += dt * dt;
            stw += dt * dw;
            sta += dt * (a_um2 - ma);
            sww += dw * dw;
        }
        if stt > 1e-12 {
            let slope_w = stw / stt;
            let slope_a = sta / stt;
            let intercept_w = mw - slope_w * mt;
            let rss: f64 = fit_pts
                .iter()
                .map(|&(t, w_px, _)| {
                    let e = (intercept_w + slope_w * t) - w_px;
                    e * e
                })
                .sum();
            let r2_val = if sww > 1e-12 {
                (1.0 - rss / sww).clamp(0.0, 1.0)
            } else {
                1.0
            };
            (-0.5 * slope_w, -slope_a, r2_val)
        } else {
            (0.0, 0.0, 0.0)
        }
    } else {
        (0.0, 0.0, 0.0)
    };

    let final_pct_closure = timepoints.last().map(|t| t.pct_closure).unwrap_or(0.0);

    Ok((
        ScratchWoundSeriesReport {
            calibrated_texture_threshold: locked_thresh,
            initial_wound_area_px: initial_area,
            final_pct_closure,
            front_velocity_px_per_h: front_vel_px,
            front_velocity_um_per_h: front_vel_px * params.pixel_size_um,
            area_closure_rate_um2_per_h: area_rate_um2,
            linear_fit_r_squared: r2,
            is_horizontal,
            wound_length_px,
            timepoints,
        },
        frame_masks,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{deterministic_rng, next_normal_f64};

    #[test]
    fn test_clonogenic_clump_splitting_and_pe_sf() {
        let w = 200usize;
        let h = 100usize;
        let mut img = vec![235.0_f64; w * h];
        // Well 1 (Control, center (50,50), R=42): 4 colonies including 1 touching dumbbell pair
        let ctrl_spots = [
            (38.0, 42.0, 5.0),
            (47.0, 42.0, 5.0),
            (62.0, 55.0, 5.0),
            (44.0, 65.0, 5.0),
        ];
        // Well 2 (Treated, center (150,50), R=42): 2 colonies
        let treat_spots = [(142.0, 45.0, 5.0), (160.0, 58.0, 5.0)];
        for &(cx, cy, r) in ctrl_spots.iter().chain(treat_spots.iter()) {
            for y in 0..h {
                for x in 0..w {
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= r {
                        img[y * w + x] = 55.0;
                    }
                }
            }
        }
        let wells = vec![
            WellSpec {
                well_id: "A1".into(),
                center_x: 50.0,
                center_y: 50.0,
                radius_px: 42.0,
                dose: 0.0,
                seeded_cells: 10.0,
                is_control: true,
            },
            WellSpec {
                well_id: "A2".into(),
                center_x: 150.0,
                center_y: 50.0,
                radius_px: 42.0,
                dose: 1.0,
                seeded_cells: 10.0,
                is_control: false,
            },
        ];
        let rep =
            quantify_clonogenic_plate(&img, w, h, &wells, &ColonyAssayParams::default()).unwrap();
        assert_eq!(rep.wells[0].colony_count, 4);
        assert_eq!(rep.wells[1].colony_count, 2);
        assert!((rep.control_plating_efficiency - 0.4).abs() < 1e-9);
        assert!((rep.wells[1].surviving_fraction.unwrap() - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_halo_robust_spheroid_with_necrotic_core() {
        let w = 128usize;
        let h = 128usize;
        let mut bf = vec![180.0_f64; w * h];
        let mut live = vec![10.0_f64; w * h];
        let mut dead = vec![10.0_f64; w * h];
        let r_sph = 28.0_f64;
        let r_core = 14.0_f64;
        for y in 0..h {
            for x in 0..w {
                let d = det_hypot((x as f64) - 64.0, (y as f64) - 64.0);
                // Bright diffraction halo on outer rim + textured interior + dark core
                if (d - r_sph).abs() <= 2.5 {
                    bf[y * w + x] = 245.0;
                } else if d < r_core {
                    bf[y * w + x] = 60.0;
                    dead[y * w + x] = 1500.0;
                } else if d < r_sph {
                    bf[y * w + x] = 130.0 + if (x + y) % 2 == 0 { 15.0 } else { -15.0 };
                    live[y * w + x] = 1500.0;
                }
            }
        }
        let res = quantify_spheroid(&bf, Some(&live), Some(&dead), w, h, 2.0).unwrap();
        let expected_d = 2.0 * r_sph * 2.0; // 112 um
        assert!(
            (res.equiv_diameter_um - expected_d).abs() / expected_d < 0.12,
            "got equiv_d={} vs {}",
            res.equiv_diameter_um,
            expected_d
        );
        assert!(!res.is_brightfield_proxy);
        // Area ratio of r=14 inside r=28 is ~0.25
        assert!(
            (res.necrotic_core_area_ratio - 0.25).abs() < 0.08,
            "got ncr={}",
            res.necrotic_core_area_ratio
        );
    }

    #[test]
    fn test_scratch_wound_kinetics_velocity() {
        let w = 128usize;
        let h = 96usize;
        let mut rng = deterministic_rng(7);
        let widths = [56.0_f64, 46.0, 36.0, 26.0, 16.0]; // -10 px per 2h => v_front = 2.5 px/h
        let mut frames = Vec::new();
        for &gap_w in &widths {
            let mut img = vec![128.0_f64; w * h];
            let half_g = gap_w * 0.5;
            for y in 0..h {
                for x in 0..w {
                    let dx = ((x as f64) - 64.0).abs();
                    if dx > half_g {
                        img[y * w + x] = 128.0 + 38.0 * next_normal_f64(&mut rng);
                    } else {
                        img[y * w + x] = 128.0 + 1.5 * next_normal_f64(&mut rng);
                    }
                }
            }
            frames.push(img);
        }
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let rep = quantify_scratch_wound_series(
            &refs,
            w,
            h,
            &ScratchWoundParams {
                texture_half_window_px: 4,
                pixel_size_um: 2.0,
                dt_hours: 2.0,
                locked_texture_threshold: None,
            },
        )
        .unwrap();
        assert!(
            (rep.front_velocity_px_per_h - 2.5).abs() < 0.35,
            "got v={} px/h",
            rep.front_velocity_px_per_h
        );
        assert!(rep.linear_fit_r_squared > 0.95);
    }

    #[test]
    fn test_scratch_wound_horizontal_orientation_width() {
        // Non-square 160x80 image with a HORIZONTAL scratch wound of height 20 px across the
        // full 160-px width (closing by 2 px/frame = 1 px/frame per front -> v = 0.5 px/h at dt=2h).
        let (w, h) = (160usize, 80usize);
        let mut frames = Vec::new();
        for t in 0..4usize {
            let half_gap = 10usize - t;
            let mut img = vec![0.0_f64; w * h];
            for y in 0..h {
                let in_gap = y >= (40 - half_gap) && y < (40 + half_gap);
                for x in 0..w {
                    img[y * w + x] = if in_gap {
                        50.0
                    } else if (x + y) % 2 == 0 {
                        220.0
                    } else {
                        20.0
                    };
                }
            }
            frames.push(img);
        }
        let refs: Vec<&[f64]> = frames.iter().map(|v| v.as_slice()).collect();
        let rep = quantify_scratch_wound_series(
            &refs,
            w,
            h,
            &ScratchWoundParams {
                texture_half_window_px: 3,
                pixel_size_um: 1.0,
                dt_hours: 1.0,
                locked_texture_threshold: None,
            },
        )
        .unwrap();
        assert!(
            rep.is_horizontal,
            "horizontal wound must be detected as is_horizontal=true"
        );
        assert!(
            rep.wound_length_px > 120.0 && rep.wound_length_px <= (w as f64),
            "wound_length_px must track horizontal span (~{w}), got {}",
            rep.wound_length_px
        );
        // True initial width is ~20 px (not area / height = 40 px!)
        let w0 = rep.timepoints[0].mean_width_px;
        assert!(
            (w0 - 20.0).abs() < 6.0,
            "horizontal wound width should be ~20 px (area/width), got {w0}"
        );
    }
}
