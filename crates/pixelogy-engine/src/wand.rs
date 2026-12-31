//! Pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic **Edge-Aware Smart Tissue Wand**.
//!
//! Grows a connected tissue selection from one or more clicked/brushed seed points using
//! multi-channel local appearance statistics + Sobel edge barriers + interior hole filling +
//! Moore boundary tracing + Ramer-Douglas-Peucker polygon simplification for crisp ROI
//! outlines on brightfield H&E/IHC and fluorescence/multiplex IF images.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_floor, det_hypot, det_sqrt, median_f64, percentile_f64, NeumaierSum};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct SmartWandConfig {
    /// Local appearance tolerance multiplier (in units of seed local std + base epsilon; default `2.4`).
    pub tolerance: f64,
    /// Edge barrier strength (`0.0` = disabled, `1.0` = strong tissue boundary snapping; default `0.65`).
    pub edge_weight: f64,
    /// Radius in pixels around each seed used to estimate tissue appearance (default `3`).
    pub sample_radius_px: usize,
    /// Fill small enclosed interior holes in the grown mask (default `true`).
    pub fill_holes: bool,
    /// Polygon contour simplification tolerance in pixels (Ramer-Douglas-Peucker; default `1.2`).
    pub simplify_epsilon_px: f64,
    /// Hard safety cap on grown pixels (default `4_000_000`).
    pub max_pixels: usize,
}

impl Default for SmartWandConfig {
    fn default() -> Self {
        Self {
            tolerance: 2.4,
            edge_weight: 0.65,
            sample_radius_px: 3,
            fill_holes: true,
            simplify_epsilon_px: 1.2,
            max_pixels: 4_000_000,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmartWandResult {
    pub width: usize,
    pub height: usize,
    pub area_px: usize,
    pub bbox_x: usize,
    pub bbox_y: usize,
    pub bbox_w: usize,
    pub bbox_h: usize,
    pub polygon: Vec<(f64, f64)>,
    /// Compact run-length encoded mask (`[start_idx, run_len, ...]`) or full mask available via helper.
    pub mask_rle: Vec<usize>,
    /// `true` when selection growth or hole filling was capped by `SmartWandConfig::max_pixels`.
    #[serde(default)]
    pub truncated: bool,
}

/// Run edge-aware smart tissue wand selection from 1+ seed coordinates `(x_px, y_px)` across
/// any `1..C` channel image.
pub fn run_smart_tissue_wand(
    channel_planes: &[&[f64]],
    width: usize,
    height: usize,
    seeds_px: &[(f64, f64)],
    config: &SmartWandConfig,
) -> EngineResult<SmartWandResult> {
    if channel_planes.is_empty() || width < 3 || height < 3 {
        return Err(EngineError::InvalidInput(
            "run_smart_tissue_wand: image must be at least 3x3 with >= 1 channel".to_string(),
        ));
    }
    if seeds_px.is_empty() {
        return Err(EngineError::InvalidInput(
            "run_smart_tissue_wand: at least 1 seed point is required".to_string(),
        ));
    }
    let npix = width.saturating_mul(height);
    for p in channel_planes {
        if p.len() != npix {
            return Err(EngineError::DimensionMismatch {
                expected: npix.to_string(),
                actual: p.len().to_string(),
            });
        }
    }

    let c_count = channel_planes.len();
    // Normalize each channel to [0, 1] using robust [p0.5, p99.5] percentiles (falling back to
    // [min, max] on low-cardinality or tiny images) so isolated dead (0) / hot (65535) outlier
    // pixels cannot collapse H&E tissue-vs-glass contrast, and impute isolated non-finite pixels
    // from finite 4-neighbors so a single NaN near the seed never halts region growing.
    let mut norm_planes: Vec<Vec<f64>> = Vec::with_capacity(c_count);
    let mut finite_masks: Vec<Vec<bool>> = Vec::with_capacity(c_count);
    for plane in channel_planes {
        let mut finite_vals = Vec::with_capacity(npix);
        let mut lo_min = f64::INFINITY;
        let mut hi_max = f64::NEG_INFINITY;
        let mut fmask = vec![false; npix];
        for (idx, &v) in plane.iter().enumerate() {
            if v.is_finite() {
                fmask[idx] = true;
                finite_vals.push(v);
                if v < lo_min {
                    lo_min = v;
                }
                if v > hi_max {
                    hi_max = v;
                }
            }
        }
        if finite_vals.is_empty() {
            return Err(EngineError::InvalidInput(
                "run_smart_tissue_wand: channel contains no finite pixel values".to_string(),
            ));
        }
        let (lo, hi) = if finite_vals.len() >= 256 {
            let p_lo = percentile_f64(&finite_vals, 0.5).unwrap_or(lo_min);
            let p_hi = percentile_f64(&finite_vals, 99.5).unwrap_or(hi_max);
            if p_hi > p_lo + 1e-12 {
                (p_lo, p_hi)
            } else {
                (lo_min, hi_max)
            }
        } else {
            (lo_min, hi_max)
        };
        let span = if hi > lo { hi - lo } else { 1.0 };
        let med_norm = ((median_f64(&finite_vals).unwrap_or(lo) - lo) / span).clamp(0.0, 1.0);
        let mut norm: Vec<f64> = plane
            .iter()
            .map(|&v| {
                if v.is_finite() {
                    ((v - lo) / span).clamp(0.0, 1.0)
                } else {
                    med_norm
                }
            })
            .collect();
        if finite_vals.len() < npix {
            for y in 0..height {
                for x in 0..width {
                    let idx = y * width + x;
                    if !fmask[idx] {
                        let mut nsum = 0.0_f64;
                        let mut ncnt = 0usize;
                        if x > 0 && fmask[idx - 1] {
                            nsum += norm[idx - 1];
                            ncnt += 1;
                        }
                        if x + 1 < width && fmask[idx + 1] {
                            nsum += norm[idx + 1];
                            ncnt += 1;
                        }
                        if y > 0 && fmask[idx - width] {
                            nsum += norm[idx - width];
                            ncnt += 1;
                        }
                        if y + 1 < height && fmask[idx + width] {
                            nsum += norm[idx + width];
                            ncnt += 1;
                        }
                        norm[idx] = if ncnt > 0 {
                            nsum / (ncnt as f64)
                        } else {
                            med_norm
                        };
                    }
                }
            }
        }
        norm_planes.push(norm);
        finite_masks.push(fmask);
    }

    // Multi-channel Sobel edge magnitude
    let mut edge_mag = vec![0.0_f64; npix];
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let mut g2 = 0.0_f64;
            for ch in &norm_planes {
                let gx = -ch[(y - 1) * width + (x - 1)] + ch[(y - 1) * width + (x + 1)]
                    - 2.0 * ch[y * width + (x - 1)]
                    + 2.0 * ch[y * width + (x + 1)]
                    - ch[(y + 1) * width + (x - 1)]
                    + ch[(y + 1) * width + (x + 1)];
                let gy = -ch[(y - 1) * width + (x - 1)]
                    - 2.0 * ch[(y - 1) * width + x]
                    - ch[(y - 1) * width + (x + 1)]
                    + ch[(y + 1) * width + (x - 1)]
                    + 2.0 * ch[(y + 1) * width + x]
                    + ch[(y + 1) * width + (x + 1)];
                g2 += (gx * gx + gy * gy) / 16.0;
            }
            edge_mag[y * width + x] = det_sqrt(g2 / (c_count as f64));
        }
    }

    // Estimate seed appearance (mean + std per channel in sample_radius_px disk)
    let sr = config.sample_radius_px.clamp(1, 16) as isize;
    let mut seed_coords = Vec::new();
    let mut ch_sum = vec![NeumaierSum::new(); c_count];
    let mut ch_sq = vec![NeumaierSum::new(); c_count];
    let mut sample_count = 0usize;

    for &(sx, sy) in seeds_px {
        if !sx.is_finite() || !sy.is_finite() {
            continue;
        }
        let ix = det_floor(sx) as isize;
        let iy = det_floor(sy) as isize;
        if ix < 0 || iy < 0 || (ix as usize) >= width || (iy as usize) >= height {
            continue;
        }
        seed_coords.push((ix as usize, iy as usize));
        for dy in -sr..=sr {
            let y = iy + dy;
            if y < 0 || (y as usize) >= height {
                continue;
            }
            for dx in -sr..=sr {
                let x = ix + dx;
                if x < 0 || (x as usize) >= width || dx * dx + dy * dy > sr * sr {
                    continue;
                }
                let idx = (y as usize) * width + (x as usize);
                if (0..c_count).all(|c| finite_masks[c][idx]) {
                    for c in 0..c_count {
                        let v = norm_planes[c][idx];
                        ch_sum[c].add(v);
                        ch_sq[c].add(v * v);
                    }
                    sample_count += 1;
                }
            }
        }
    }

    // Fallback if every pixel in the seed disks had an isolated non-finite channel: use imputed seed pixels
    if !seed_coords.is_empty() && sample_count == 0 {
        for &(sx, sy) in &seed_coords {
            let idx = sy * width + sx;
            for c in 0..c_count {
                let v = norm_planes[c][idx];
                ch_sum[c].add(v);
                ch_sq[c].add(v * v);
            }
            sample_count += 1;
        }
    }

    if seed_coords.is_empty() || sample_count == 0 {
        return Err(EngineError::InvalidInput(
            "run_smart_tissue_wand: all seeds fell outside image bounds".to_string(),
        ));
    }

    let nf = sample_count as f64;
    let mut mean = vec![0.0_f64; c_count];
    let mut inv_scale = vec![1.0_f64; c_count];
    for c in 0..c_count {
        let m = ch_sum[c].total() / nf;
        let sd = det_sqrt(((ch_sq[c].total() / nf) - m * m).max(0.0));
        mean[c] = m;
        // Combine observed local variance with a minimum 0.04 intensity floor so uniform regions grow cleanly
        inv_scale[c] = 1.0 / sd.max(0.04);
    }

    let tol = config.tolerance.clamp(0.4, 12.0);
    let edge_w = config.edge_weight.clamp(0.0, 5.0);
    let max_pix = config.max_pixels.min(npix).max(1);

    let mut mask = vec![false; npix];
    let mut visited = vec![false; npix];
    let mut queue: VecDeque<(usize, usize)> = VecDeque::new();
    let mut grown = 0usize;
    let mut truncated = false;

    for &(sx, sy) in &seed_coords {
        let idx = sy * width + sx;
        if !visited[idx] {
            if grown >= max_pix {
                truncated = true;
                break;
            }
            visited[idx] = true;
            mask[idx] = true;
            grown += 1;
            queue.push_back((sx, sy));
        }
    }

    'grow: while let Some((x, y)) = queue.pop_front() {
        let cur_idx = y * width + x;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = (x as isize) + dx;
            let ny = (y as isize) + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                continue;
            }
            let nux = nx as usize;
            let nuy = ny as usize;
            let nidx = nuy * width + nux;
            if visited[nidx] {
                continue;
            }
            visited[nidx] = true;

            // Normalized color/intensity distance from seed distribution
            let mut d2 = 0.0_f64;
            let mut step_diff2 = 0.0_f64;
            for c in 0..c_count {
                let nv = norm_planes[c][nidx];
                let z = (nv - mean[c]) * inv_scale[c];
                d2 += z * z;
                let step = (nv - norm_planes[c][cur_idx]) * inv_scale[c];
                step_diff2 += step * step;
            }
            let dist = det_sqrt(d2 / (c_count as f64));
            let step_d = det_sqrt(step_diff2 / (c_count as f64));
            let edge_cost = edge_w * edge_mag[nidx] * 4.0;
            if dist + edge_cost <= tol && step_d <= tol * 1.15 {
                if grown >= max_pix {
                    truncated = true;
                    break 'grow;
                }
                mask[nidx] = true;
                grown += 1;
                queue.push_back((nux, nuy));
            }
        }
    }

    if config.fill_holes
        && grown > 0
        && grown < npix
        && fill_interior_holes(&mut mask, width, height, &mut grown, max_pix)
    {
        truncated = true;
    }

    // Bounding box + area + RLE
    let mut min_x = width;
    let mut min_y = height;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut area_px = 0usize;
    let mut mask_rle = Vec::new();
    let mut run_start: Option<usize> = None;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if mask[idx] {
                area_px += 1;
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
                if run_start.is_none() {
                    run_start = Some(idx);
                }
            } else if let Some(st) = run_start.take() {
                mask_rle.push(st);
                mask_rle.push(idx - st);
            }
        }
    }
    if let Some(st) = run_start {
        mask_rle.push(st);
        mask_rle.push(npix - st);
    }

    let polygon = trace_and_simplify_all_contours(
        &mask,
        width,
        height,
        config.simplify_epsilon_px.clamp(0.2, 8.0),
    );

    let (bbox_x, bbox_y, bbox_w, bbox_h) = if area_px > 0 {
        (min_x, min_y, max_x - min_x + 1, max_y - min_y + 1)
    } else {
        (0, 0, 0, 0)
    };

    Ok(SmartWandResult {
        width,
        height,
        area_px,
        bbox_x,
        bbox_y,
        bbox_w,
        bbox_h,
        polygon,
        mask_rle,
        truncated,
    })
}

fn fill_interior_holes(
    mask: &mut [bool],
    width: usize,
    height: usize,
    grown: &mut usize,
    max_pixels: usize,
) -> bool {
    let npix = width * height;
    let mut exterior = vec![false; npix];
    let mut q = VecDeque::new();
    for x in 0..width {
        for y in [0usize, height - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    for y in 0..height {
        for x in [0usize, width - 1] {
            let idx = y * width + x;
            if !mask[idx] && !exterior[idx] {
                exterior[idx] = true;
                q.push_back((x, y));
            }
        }
    }
    while let Some((x, y)) = q.pop_front() {
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = (x as isize) + dx;
            let ny = (y as isize) + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                continue;
            }
            let nidx = (ny as usize) * width + (nx as usize);
            if !mask[nidx] && !exterior[nidx] {
                exterior[nidx] = true;
                q.push_back((nx as usize, ny as usize));
            }
        }
    }
    let mut truncated = false;
    for i in 0..npix {
        if !exterior[i] && !mask[i] {
            if *grown >= max_pixels {
                truncated = true;
                break;
            }
            mask[i] = true;
            *grown += 1;
        }
    }
    truncated
}

/// Trace outer Moore-neighbor contours across ALL 8-connected components in `mask`, simplify
/// each closed loop via Ramer–Douglas–Peucker, and join disjoint multi-seed islands with
/// zero-width closed keyhole returns to `loops[0][0]` so `polygon` covers every grown island
/// without losing disjoint multi-seed selections.
fn trace_and_simplify_all_contours(
    mask: &[bool],
    width: usize,
    height: usize,
    eps: f64,
) -> Vec<(f64, f64)> {
    let npix = width * height;
    let mut comp_id = vec![0u32; npix];
    let mut comp_starts: Vec<(usize, usize, usize)> = Vec::new();
    let mut q = VecDeque::new();
    let mut next_cid = 0u32;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if !mask[idx] || comp_id[idx] != 0 {
                continue;
            }
            next_cid += 1;
            comp_id[idx] = next_cid;
            q.push_back((x, y));
            let mut area = 0usize;
            while let Some((cx, cy)) = q.pop_front() {
                area += 1;
                for dy in -1isize..=1 {
                    let ny = (cy as isize) + dy;
                    if ny < 0 || (ny as usize) >= height {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        if dx == 0 && dy == 0 {
                            continue;
                        }
                        let nx = (cx as isize) + dx;
                        if nx < 0 || (nx as usize) >= width {
                            continue;
                        }
                        let nidx = (ny as usize) * width + (nx as usize);
                        if mask[nidx] && comp_id[nidx] == 0 {
                            comp_id[nidx] = next_cid;
                            q.push_back((nx as usize, ny as usize));
                        }
                    }
                }
            }
            comp_starts.push((x, y, area));
        }
    }

    if comp_starts.is_empty() {
        return Vec::new();
    }

    let mut loops: Vec<Vec<(f64, f64)>> = Vec::with_capacity(comp_starts.len());
    for (ci, &(sx, sy, comp_area)) in comp_starts.iter().enumerate() {
        let target_cid = (ci + 1) as u32;
        let raw =
            trace_component_outer_contour(&comp_id, target_cid, sx, sy, comp_area, width, height);
        let mut simp = simplify_polygon_rdp(&raw, eps);
        if simp.len() >= 2 && simp.first() != simp.last() {
            simp.push(simp[0]);
        }
        if !simp.is_empty() {
            loops.push(simp);
        }
    }

    if loops.is_empty() {
        return Vec::new();
    }
    if loops.len() == 1 {
        return loops.into_iter().next().unwrap();
    }

    let anchor = loops[0][0];
    let total_pts: usize = loops.iter().map(|l| l.len() + 2).sum();
    let mut combined = Vec::with_capacity(total_pts);
    combined.extend_from_slice(&loops[0]);
    for lp in loops.into_iter().skip(1) {
        if combined.last().copied() != Some(anchor) {
            combined.push(anchor);
        }
        combined.extend_from_slice(&lp);
        if combined.last().copied() != Some(anchor) {
            combined.push(anchor);
        }
    }
    combined
}

/// Moore-neighbor outer boundary tracer on a single 8-connected component `target_cid`,
/// starting at its top-left foreground pixel `(sx, sy)` (entered from West `dir = 0`).
fn trace_component_outer_contour(
    comp_id: &[u32],
    target_cid: u32,
    sx: usize,
    sy: usize,
    comp_area: usize,
    width: usize,
    height: usize,
) -> Vec<(f64, f64)> {
    // 8-connected clockwise offsets starting from West (-1, 0)
    const DIRS: [(isize, isize); 8] = [
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
    ];

    let mut contour = vec![(sx as f64 + 0.5, sy as f64 + 0.5)];
    let mut cx = sx;
    let mut cy = sy;
    let mut backtrack_dir = 0usize; // entered from West
    let max_steps = (comp_area.saturating_mul(2) + 16)
        .min((width + height).saturating_mul(32) + 64)
        .max((width + height).saturating_mul(16) + 32);

    for _ in 0..max_steps {
        let mut found = None;
        for step in 0..8 {
            let dir = (backtrack_dir + 1 + step) % 8;
            let nx = (cx as isize) + DIRS[dir].0;
            let ny = (cy as isize) + DIRS[dir].1;
            if nx >= 0
                && ny >= 0
                && (nx as usize) < width
                && (ny as usize) < height
                && comp_id[(ny as usize) * width + (nx as usize)] == target_cid
            {
                let next_back = (dir + 4) % 8;
                found = Some((nx as usize, ny as usize, next_back));
                break;
            }
        }
        let Some((nx, ny, back)) = found else {
            break;
        };
        if nx == sx && ny == sy && contour.len() > 2 {
            contour.push((sx as f64 + 0.5, sy as f64 + 0.5));
            break;
        }
        contour.push((nx as f64 + 0.5, ny as f64 + 0.5));
        cx = nx;
        cy = ny;
        backtrack_dir = back;
    }
    contour
}

fn point_to_segment_dist(p: (f64, f64), a: (f64, f64), b: (f64, f64)) -> f64 {
    let dx = b.0 - a.0;
    let dy = b.1 - a.1;
    let l2 = dx * dx + dy * dy;
    if l2 <= 1e-12 {
        return det_hypot(p.0 - a.0, p.1 - a.1);
    }
    let t = (((p.0 - a.0) * dx + (p.1 - a.1) * dy) / l2).clamp(0.0, 1.0);
    det_hypot(p.0 - (a.0 + t * dx), p.1 - (a.1 + t * dy))
}

fn rdp_rec(pts: &[(f64, f64)], eps: f64, out: &mut Vec<(f64, f64)>) {
    if pts.len() <= 2 {
        return;
    }
    let a = pts[0];
    let b = pts[pts.len() - 1];
    let mut best_idx = 0usize;
    let mut best_d = -1.0_f64;
    for (i, &p) in pts.iter().enumerate().take(pts.len() - 1).skip(1) {
        let d = point_to_segment_dist(p, a, b);
        if d > best_d {
            best_d = d;
            best_idx = i;
        }
    }
    if best_d > eps && best_idx > 0 {
        rdp_rec(&pts[..=best_idx], eps, out);
        out.push(pts[best_idx]);
        rdp_rec(&pts[best_idx..], eps, out);
    }
}

fn simplify_polygon_rdp(contour: &[(f64, f64)], eps: f64) -> Vec<(f64, f64)> {
    if contour.len() <= 4 {
        return contour.to_vec();
    }
    let mut out = Vec::with_capacity(contour.len() / 2 + 2);
    out.push(contour[0]);
    rdp_rec(contour, eps, &mut out);
    if out.last() != contour.last() {
        out.push(contour[contour.len() - 1]);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smart_tissue_wand_traces_tissue_island_and_stops_at_edge() {
        let w = 64usize;
        let h = 64usize;
        let mut r = vec![245.0_f64; w * h];
        let mut g = vec![245.0_f64; w * h];
        let mut b = vec![245.0_f64; w * h];
        // Purple tissue island centered at (32, 32), radius 14, with a 2px hole inside
        for y in 0..h {
            for x in 0..w {
                let d = det_hypot((x as f64) - 32.0, (y as f64) - 32.0);
                if (2.0..=14.0).contains(&d) {
                    r[y * w + x] = 135.0;
                    g[y * w + x] = 95.0;
                    b[y * w + x] = 175.0;
                }
            }
        }
        let res = run_smart_tissue_wand(
            &[&r, &g, &b],
            w,
            h,
            &[(26.0, 32.0)],
            &SmartWandConfig::default(),
        )
        .unwrap();
        // Area of circle r=14 is ~615 px (hole filled!)
        assert!(
            res.area_px > 500 && res.area_px < 720,
            "area={}",
            res.area_px
        );
        assert!(res.polygon.len() >= 8);
        assert!(res.bbox_x >= 16 && res.bbox_w <= 32);
    }

    #[test]
    fn test_smart_wand_3x3_no_panic_and_max_pixels_truncation() {
        // 3x3 valid image (n = 9 < 16) must not panic on clamp(16, n)
        let img3x3 = vec![100.0_f64; 9];
        let res =
            run_smart_tissue_wand(&[&img3x3], 3, 3, &[(1.0, 1.0)], &SmartWandConfig::default())
                .unwrap();
        assert_eq!(res.area_px, 9);
        assert!(!res.truncated);

        // Enforce max_pixels cap during BFS growth with explicit truncation flag
        let (w, h) = (16usize, 16usize);
        let uniform = vec![200.0_f64; w * h];
        let cfg = SmartWandConfig {
            max_pixels: 25,
            fill_holes: true,
            ..SmartWandConfig::default()
        };
        let capped = run_smart_tissue_wand(&[&uniform], w, h, &[(8.0, 8.0)], &cfg).unwrap();
        assert_eq!(capped.area_px, 25);
        assert!(capped.truncated, "truncated flag must be true when capped");

        // Enforce max_pixels cap during interior hole filling as well
        let (rw, rh) = (32usize, 32usize);
        let mut ring = vec![0.0_f64; rw * rh];
        for y in 4..28 {
            for x in 4..28 {
                if !(10..22).contains(&x) || !(10..22).contains(&y) {
                    ring[y * rw + x] = 200.0;
                }
            }
        }
        // Ring itself has 24*24 - 12*12 = 432 px; hole has 144 px (total 576 px).
        // Capping at 460 lets BFS finish the ring (~432 px) and truncates during hole filling.
        let cfg_hole = SmartWandConfig {
            max_pixels: 460,
            edge_weight: 0.0,
            fill_holes: true,
            ..SmartWandConfig::default()
        };
        let capped_hole =
            run_smart_tissue_wand(&[&ring], rw, rh, &[(5.0, 5.0)], &cfg_hole).unwrap();
        assert!(
            capped_hole.area_px <= 460,
            "hole filling must respect max_pixels=460, got {}",
            capped_hole.area_px
        );
        assert!(
            capped_hole.truncated,
            "truncated flag must be true when hole filling hits max_pixels"
        );
    }
}
