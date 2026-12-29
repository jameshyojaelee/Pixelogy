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

pub use crate::blot::PolarityMode;
use crate::blot::{detect_blot_polarity, resolve_light_background};
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_fabs, det_hypot, det_log10, det_sqrt, mean_std_f64, median_f64, NeumaierSum, PI,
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
    pub colony_count: usize,
    pub mean_colony_area_px: f64,
    pub mean_colony_area_mm2: f64,
    pub total_colony_area_px: usize,
    pub total_colony_area_mm2: f64,
    pub pct_area_covered: f64,
    pub plating_efficiency: Option<f64>,
    pub surviving_fraction: Option<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColonyPlateReport {
    pub control_plating_efficiency: f64,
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

    // Convert brightfield intensity to Beer-Lambert Optical Density relative to well background I_0
    let bg_ref = if dark_on_light {
        crate::math::percentile_f64(&well_raw_vals, 85.0)
            .unwrap_or(255.0)
            .max(1.0)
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
                let ratio = (raw.max(1e-3) / bg_ref).clamp(1e-4, 10.0);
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
    // OD floors strictly on `dark_on_light == true`.
    let max_sig = in_well_sig.iter().copied().fold(0.0_f64, f64::max);
    let thresh = match params.manual_threshold {
        Some(t) => t,
        None => {
            if (dark_on_light && max_sig < 0.05) || max_sig <= 1e-12 {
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
                    bg_med + 4.0 * bg_mad
                };
                otsu.max(noise_floor)
            }
        }
    };

    let fg_raw: Vec<bool> = (0..(cw * ch))
        .map(|i| roi_mask[i] && signal[i] > thresh)
        .collect();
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

    let res = WellColonyResult {
        well_id: well_id.to_string(),
        dose,
        seeded_cells,
        well_area_px,
        colony_count,
        mean_colony_area_px,
        mean_colony_area_mm2: mean_colony_area_px * px_mm2,
        total_colony_area_px,
        total_colony_area_mm2: (total_colony_area_px as f64) * px_mm2,
        pct_area_covered: 100.0 * (total_colony_area_px as f64) / (well_area_px as f64),
        plating_efficiency: pe,
        surviving_fraction: None,
    };
    Ok((res, compact_labels))
}

fn resolve_colony_polarity(
    image: &[f64],
    width: usize,
    height: usize,
    params: &ColonyAssayParams,
) -> EngineResult<bool> {
    match params.polarity {
        Some(mode) => resolve_light_background(image, width, height, mode),
        None => Ok(params.dark_colonies_on_light_bg),
    }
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

    let r2 = eff_r * eff_r;
    let mut well_mask = vec![false; cw * ch];
    for y in 0..ch {
        let dy = ((y + y0) as f64) - well.center_y;
        for x in 0..cw {
            let dx = ((x + x0) as f64) - well.center_x;
            if dx * dx + dy * dy <= r2 {
                well_mask[y * cw + x] = true;
            }
        }
    }

    let dark_on_light = resolve_colony_polarity(image, width, height, params)?;
    let (res, sub_labels) = quantify_colony_region(
        image,
        width,
        x0,
        y0,
        cw,
        ch,
        &well_mask,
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
        let dark_on_light = resolve_colony_polarity(image, width, height, params)?;
        let full_mask = vec![true; n];
        let (res, full_labels) = quantify_colony_region(
            image,
            width,
            0,
            0,
            width,
            height,
            &full_mask,
            "full_frame",
            0.0,
            0.0,
            dark_on_light,
            params,
        )?;
        return Ok((
            ColonyPlateReport {
                control_plating_efficiency: 0.0,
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

    for r in &mut results {
        if ctrl_pe > 1e-12 && r.seeded_cells > 0.0 {
            r.surviving_fraction = Some((r.colony_count as f64) / (r.seeded_cells * ctrl_pe));
        }
    }

    Ok((
        ColonyPlateReport {
            control_plating_efficiency: ctrl_pe,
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

    // Fused halo-robust boundary-energy map: normalized Scharr gradient + 5x5 local SD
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
    let closed = binary_close(&raw_edges, width, height, 3);
    // Erode by 2 px after hole-filling to compensate for outward halo + local-SD window expansion
    let filled_raw = binary_fill_holes(&closed, width, height);
    let filled = binary_erode_disk(&filled_raw, width, height, 2);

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
    let mut exposed_edges = 0usize;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if sph_mask[idx] {
                coords.push((x, y));
                if x == 0 || !sph_mask[idx - 1] {
                    exposed_edges += 1;
                }
                if x + 1 == width || !sph_mask[idx + 1] {
                    exposed_edges += 1;
                }
                if y == 0 || !sph_mask[idx - width] {
                    exposed_edges += 1;
                }
                if y + 1 == height || !sph_mask[idx + width] {
                    exposed_edges += 1;
                }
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

    let perim_px = ((exposed_edges as f64) * (PI / 4.0)).max(det_sqrt(4.0 * PI * area_f));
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
            // Brightfield OD proxy inside spheroid interior
            let mut bg_vals = Vec::new();
            for i in 0..n {
                if !sph_mask[i] {
                    bg_vals.push(brightfield[i]);
                }
            }
            let i0 = median_f64(&bg_vals).unwrap_or(255.0).max(1.0);
            let mut od_in = Vec::with_capacity(area_px);
            let mut od_indices = Vec::with_capacity(area_px);
            for i in 0..n {
                if sph_mask[i] {
                    let ratio = (brightfield[i].max(1e-3) / i0).clamp(1e-4, 10.0);
                    od_in.push((-det_log10(ratio)).max(0.0));
                    od_indices.push(i);
                }
            }
            let od_floor = 0.25_f64;
            let od_max = od_in.iter().copied().fold(0.0_f64, f64::max);
            let mut core_area = 0usize;
            if od_max > od_floor {
                if let Ok(t) = threshold_otsu(&od_in) {
                    let eff_t = t.max(od_floor);
                    for (&v, &idx) in od_in.iter().zip(od_indices.iter()) {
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
    let tex0 = local_std_map_2d(frames[0], width, height, hw);
    let locked_thresh = match params.locked_texture_threshold {
        Some(t) => t,
        None => threshold_otsu(&tex0)?,
    };

    let mut timepoints = Vec::with_capacity(frames.len());
    let mut frame_masks = Vec::with_capacity(frames.len());
    let mut initial_area: usize = 0;
    let mut initial_wound_mask = vec![false; n];
    let mut is_horizontal = false;
    let mut length_min = 0usize;
    let mut length_max = height.saturating_sub(1);
    let mut wound_length_px = height as f64;
    let px_um2 = params.pixel_size_um * params.pixel_size_um;

    for (t_idx, frame) in frames.iter().enumerate() {
        let tex = if t_idx == 0 {
            tex0.clone()
        } else {
            local_std_map_2d(frame, width, height, hw)
        };
        let low_tex: Vec<bool> = tex.iter().map(|&s| s < locked_thresh).collect();
        let cleaned = binary_close(&binary_open(&low_tex, width, height, 2), width, height, 2);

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

        let cross_widths: Vec<f64> = if is_horizontal {
            let mut cols = Vec::with_capacity(length_max.saturating_sub(length_min) + 1);
            for x in length_min..=length_max {
                let mut col_h = 0usize;
                for y in 0..height {
                    if frame_mask[y * width + x] != 0 {
                        col_h += 1;
                    }
                }
                cols.push(col_h as f64);
            }
            cols
        } else {
            let mut rows = Vec::with_capacity(length_max.saturating_sub(length_min) + 1);
            for y in length_min..=length_max {
                let mut row_w = 0usize;
                for x in 0..width {
                    if frame_mask[y * width + x] != 0 {
                        row_w += 1;
                    }
                }
                rows.push(row_w as f64);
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
        let mean_width_px = (wound_area_px as f64) / wound_length_px.max(1.0);
        let (_, width_std_px) = mean_std_f64(&cross_widths).unwrap_or((mean_width_px, 0.0));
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
