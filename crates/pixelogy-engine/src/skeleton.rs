//! Neurite / Filament & Angiogenesis Tube-Formation Skeleton Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic tracing:
//! - Otsu or manual thresholding
//! - Zhang–Suen iterative 2D morphological thinning (bounded, 8-connected thin skeleton)
//! - Exact 8-connected arc length, branch-point clustering (`degree >= 3`), endpoints
//!   (`degree == 1`), and 4-connected interior background hole counting (angiogenesis loops)
//! - Concentric Sholl analysis from user or EDT-soma-centroid origin.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_ceil, det_fabs, det_hypot, NeumaierSum};
use crate::microscopy::{euclidean_distance_transform_2d, threshold_otsu};

fn default_pixel_size_um() -> f64 {
    1.0
}
fn default_sholl_step_px() -> f64 {
    8.0
}
fn default_max_thin_iters() -> usize {
    256
}

/// Parameters for neurite / filament / angiogenesis skeletonization and Sholl analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonParams {
    #[serde(default)]
    pub manual_threshold: Option<f64>,
    #[serde(default)]
    pub light_background: bool,
    #[serde(default = "default_pixel_size_um")]
    pub pixel_size_um: f64,
    #[serde(default)]
    pub seed_x: Option<f64>,
    #[serde(default)]
    pub seed_y: Option<f64>,
    #[serde(default = "default_sholl_step_px")]
    pub sholl_step_px: f64,
    #[serde(default)]
    pub sholl_max_radius_px: Option<f64>,
    #[serde(default = "default_max_thin_iters")]
    pub max_thin_iters: usize,
}

impl Default for SkeletonParams {
    fn default() -> Self {
        Self {
            manual_threshold: None,
            light_background: false,
            pixel_size_um: default_pixel_size_um(),
            seed_x: None,
            seed_y: None,
            sholl_step_px: default_sholl_step_px(),
            sholl_max_radius_px: None,
            max_thin_iters: default_max_thin_iters(),
        }
    }
}

/// Single concentric Sholl ring measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShollBin {
    pub radius_px: f64,
    pub radius_um: f64,
    pub intersections: usize,
}

/// Complete skeleton topology and Sholl profile output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkeletonReport {
    pub width: usize,
    pub height: usize,
    pub threshold_used: f64,
    pub skeleton_mask: Vec<u8>,
    pub skeleton_pixel_count: usize,
    pub total_length_px: f64,
    pub total_length_um: f64,
    pub branch_points: Vec<(usize, usize)>,
    pub endpoints: Vec<(usize, usize)>,
    pub enclosed_loops_count: usize,
    pub seed_x_px: f64,
    pub seed_y_px: f64,
    pub sholl_profile: Vec<ShollBin>,
    pub critical_radius_um: f64,
    pub max_intersections: usize,
}

/// Classic Zhang-Suen iterative 2D morphological thinning preserving 8-connectivity.
/// Validates `binary.len() == width * height` safely before indexing (returning an empty
/// mask if dimensions overflow or mismatch `binary.len()`).
pub fn zhang_suen_thinning(
    binary: &[bool],
    width: usize,
    height: usize,
    max_iters: usize,
) -> Vec<u8> {
    let Some(n) = width.checked_mul(height) else {
        return Vec::new();
    };
    if binary.len() != n {
        return Vec::new();
    }
    let mut img: Vec<u8> = binary.iter().map(|&b| u8::from(b)).collect();
    if width < 3 || height < 3 || n == 0 {
        return img;
    }

    let mut to_remove = Vec::new();
    let max_steps = max_iters.clamp(1, 1024);
    for _ in 0..max_steps {
        let mut changed = false;
        for step in 0..2 {
            to_remove.clear();
            for y in 1..(height - 1) {
                let row = y * width;
                for x in 1..(width - 1) {
                    let idx = row + x;
                    if img[idx] == 0 {
                        continue;
                    }
                    // Clockwise neighbors P2..P9 starting at North
                    let p2 = img[idx - width];
                    let p3 = img[idx - width + 1];
                    let p4 = img[idx + 1];
                    let p5 = img[idx + width + 1];
                    let p6 = img[idx + width];
                    let p7 = img[idx + width - 1];
                    let p8 = img[idx - 1];
                    let p9 = img[idx - width - 1];

                    let b = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9;
                    if !(2..=6).contains(&b) {
                        continue;
                    }
                    let a = u8::from(p2 == 0 && p3 == 1)
                        + u8::from(p3 == 0 && p4 == 1)
                        + u8::from(p4 == 0 && p5 == 1)
                        + u8::from(p5 == 0 && p6 == 1)
                        + u8::from(p6 == 0 && p7 == 1)
                        + u8::from(p7 == 0 && p8 == 1)
                        + u8::from(p8 == 0 && p9 == 1)
                        + u8::from(p9 == 0 && p2 == 1);
                    if a != 1 {
                        continue;
                    }
                    let cond = if step == 0 {
                        (p2 * p4 * p6 == 0) && (p4 * p6 * p8 == 0)
                    } else {
                        (p2 * p4 * p8 == 0) && (p2 * p6 * p8 == 0)
                    };
                    if cond {
                        to_remove.push(idx);
                    }
                }
            }
            if !to_remove.is_empty() {
                changed = true;
                for &idx in &to_remove {
                    img[idx] = 0;
                }
            }
        }
        if !changed {
            break;
        }
    }
    img
}

/// Count 4-connected interior background holes enclosed by an 8-connected skeleton.
fn count_enclosed_loops(skel: &[u8], width: usize, height: usize) -> usize {
    let Some(n) = width.checked_mul(height) else {
        return 0;
    };
    if width < 3 || height < 3 || skel.len() != n {
        return 0;
    }
    let mut visited = vec![false; n];
    let mut queue = VecDeque::new();

    // Seed flood-fill with all exterior border background pixels
    for x in 0..width {
        for y in [0usize, height - 1] {
            let idx = y * width + x;
            if skel[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                queue.push_back(idx);
            }
        }
    }
    for y in 1..(height - 1) {
        for x in [0usize, width - 1] {
            let idx = y * width + x;
            if skel[idx] == 0 && !visited[idx] {
                visited[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    let flood4 = |start: Option<usize>, visited: &mut [bool], q: &mut VecDeque<usize>| -> usize {
        if let Some(s) = start {
            visited[s] = true;
            q.push_back(s);
        }
        let mut area = 0usize;
        while let Some(cur) = q.pop_front() {
            area += 1;
            let cx = cur % width;
            let cy = cur / width;
            if cx > 0 {
                let nb = cur - 1;
                if skel[nb] == 0 && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
            if cx + 1 < width {
                let nb = cur + 1;
                if skel[nb] == 0 && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
            if cy > 0 {
                let nb = cur - width;
                if skel[nb] == 0 && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
            if cy + 1 < height {
                let nb = cur + width;
                if skel[nb] == 0 && !visited[nb] {
                    visited[nb] = true;
                    q.push_back(nb);
                }
            }
        }
        area
    };

    // Mark exterior background
    let _ = flood4(None, &mut visited, &mut queue);

    // Count enclosed interior background regions (>= 4 px to skip 1-3 px aliasing pinholes)
    let mut loops = 0usize;
    for idx in 0..n {
        if skel[idx] == 0 && !visited[idx] {
            let hole_area = flood4(Some(idx), &mut visited, &mut queue);
            if hole_area >= 4 {
                loops += 1;
            }
        }
    }
    loops
}

/// Count 8-connected skeleton crossings of the concentric ring at radius `r` around `(cx, cy)`.
fn count_sholl_intersections(
    skel: &[u8],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    r: f64,
) -> usize {
    let x0 = ((cx - r - 2.0).max(0.0) as usize).min(width);
    let x1 = (det_ceil(cx + r + 2.0).max(0.0) as usize).min(width);
    let y0 = ((cy - r - 2.0).max(0.0) as usize).min(height);
    let y1 = (det_ceil(cy + r + 2.0).max(0.0) as usize).min(height);
    if x0 >= x1 || y0 >= y1 {
        return 0;
    }

    let mut ring_hits: Vec<(usize, usize)> = Vec::new();
    for y in y0..y1 {
        let dy = (y as f64) - cy;
        for x in x0..x1 {
            if skel[y * width + x] == 0 {
                continue;
            }
            let d = det_hypot((x as f64) - cx, dy);
            // Half the radial step between consecutive 45° diagonal pixels `(k, k)` and `(k+1, k+1)`
            // is `sqrt(2)/2 = 0.70710678`; using `0.72 > sqrt(2)/2` eliminates diagonal blind spots
            // while 8-adjacent component grouping below merges any 2-pixel radial overlap into 1 hit.
            if det_fabs(d - r) <= 0.72 {
                ring_hits.push((x, y));
            }
        }
    }
    if ring_hits.is_empty() {
        return 0;
    }

    // Group 8-adjacent hit pixels so each neurite crossing counts exactly once
    let mut visited = vec![false; ring_hits.len()];
    let mut components = 0usize;
    let mut stack = Vec::new();
    for i in 0..ring_hits.len() {
        if visited[i] {
            continue;
        }
        components += 1;
        visited[i] = true;
        stack.push(i);
        while let Some(cur) = stack.pop() {
            let (ax, ay) = ring_hits[cur];
            for j in 0..ring_hits.len() {
                if !visited[j] {
                    let (bx, by) = ring_hits[j];
                    if ax.abs_diff(bx) <= 1 && ay.abs_diff(by) <= 1 {
                        visited[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
    }
    components
}

/// Threshold, thin via Zhang–Suen, extract graph topology, and compute concentric Sholl profile.
pub fn analyze_skeleton_sholl(
    image: &[f64],
    width: usize,
    height: usize,
    params: &SkeletonParams,
) -> EngineResult<SkeletonReport> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}"),
            actual: image.len().to_string(),
        });
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    if !params.sholl_step_px.is_finite() || params.sholl_step_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "sholl_step_px must be finite and > 0".into(),
        ));
    }

    let thresh = match params.manual_threshold {
        Some(t) if t.is_finite() => t,
        Some(_) => {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
        None => threshold_otsu(image)?,
    };

    let binary: Vec<bool> = image
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                false
            } else if params.light_background {
                v < thresh
            } else {
                v > thresh
            }
        })
        .collect();

    let skel = zhang_suen_thinning(&binary, width, height, params.max_thin_iters);
    let skeleton_pixel_count = skel.iter().filter(|&&v| v > 0).count();

    // Arc length over forward 8-neighbors (no overcounting diagonal shortcuts on L-bends)
    let mut length_sum = NeumaierSum::new();
    let sqrt2 = core::f64::consts::SQRT_2;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            if skel[idx] == 0 {
                continue;
            }
            let right = x + 1 < width && skel[idx + 1] > 0;
            let down = y + 1 < height && skel[idx + width] > 0;
            if right {
                length_sum.add(1.0);
            }
            if down {
                length_sum.add(1.0);
            }
            if x + 1 < width && y + 1 < height && skel[idx + width + 1] > 0 && !right && !down {
                length_sum.add(sqrt2);
            }
            if x > 0 && y + 1 < height && skel[idx + width - 1] > 0 {
                let left = skel[idx - 1] > 0;
                if !left && !down {
                    length_sum.add(sqrt2);
                }
            }
        }
    }
    let total_length_px = length_sum.total();
    let total_length_um = total_length_px * params.pixel_size_um;

    // Endpoints (deg == 1) and branch pixels (deg >= 3), clustering adjacent branch pixels
    let mut endpoints = Vec::new();
    let mut raw_branches: Vec<(usize, usize, u8)> = Vec::new();
    for y in 0..height {
        for x in 0..width {
            if skel[y * width + x] == 0 {
                continue;
            }
            let mut deg = 0u8;
            for dy in -1isize..=1 {
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = x as isize + dx;
                    let ny = y as isize + dy;
                    if nx >= 0
                        && ny >= 0
                        && (nx as usize) < width
                        && (ny as usize) < height
                        && skel[(ny as usize) * width + (nx as usize)] > 0
                    {
                        deg += 1;
                    }
                }
            }
            if deg == 1 {
                endpoints.push((x, y));
            } else if deg >= 3 {
                raw_branches.push((x, y, deg));
            }
        }
    }

    let mut branch_points = Vec::new();
    let mut b_vis = vec![false; raw_branches.len()];
    let mut stack = Vec::new();
    for i in 0..raw_branches.len() {
        if b_vis[i] {
            continue;
        }
        b_vis[i] = true;
        stack.push(i);
        let mut best = raw_branches[i];
        while let Some(cur) = stack.pop() {
            let (ax, ay, adeg) = raw_branches[cur];
            if adeg > best.2 || (adeg == best.2 && (ay, ax) < (best.1, best.0)) {
                best = (ax, ay, adeg);
            }
            for j in 0..raw_branches.len() {
                if !b_vis[j] {
                    let (bx, by, _) = raw_branches[j];
                    if ax.abs_diff(bx) <= 1 && ay.abs_diff(by) <= 1 {
                        b_vis[j] = true;
                        stack.push(j);
                    }
                }
            }
        }
        branch_points.push((best.0, best.1));
    }

    let enclosed_loops_count = count_enclosed_loops(&skel, width, height);

    // Soma origin for Sholl: user-specified or peak EDT of binary mask (fallback: skeleton centroid)
    let (seed_x_px, seed_y_px) = match (params.seed_x, params.seed_y) {
        (Some(sx), Some(sy)) if sx.is_finite() && sy.is_finite() => (sx, sy),
        _ => {
            let edt = euclidean_distance_transform_2d(&binary, width, height);
            let mut best_d = 0.0_f64;
            let mut best_xy = ((width as f64) * 0.5, (height as f64) * 0.5);
            for y in 0..height {
                for x in 0..width {
                    let d = edt[y * width + x];
                    if d > best_d {
                        best_d = d;
                        best_xy = (x as f64, y as f64);
                    }
                }
            }
            if best_d > 0.0 {
                best_xy
            } else if skeleton_pixel_count > 0 {
                let mut sx = 0.0;
                let mut sy = 0.0;
                for y in 0..height {
                    for x in 0..width {
                        if skel[y * width + x] > 0 {
                            sx += x as f64;
                            sy += y as f64;
                        }
                    }
                }
                (
                    sx / (skeleton_pixel_count as f64),
                    sy / (skeleton_pixel_count as f64),
                )
            } else {
                ((width as f64) * 0.5, (height as f64) * 0.5)
            }
        }
    };

    let mut max_skel_r = 0.0_f64;
    for y in 0..height {
        for x in 0..width {
            if skel[y * width + x] > 0 {
                let d = det_hypot((x as f64) - seed_x_px, (y as f64) - seed_y_px);
                if d > max_skel_r {
                    max_skel_r = d;
                }
            }
        }
    }
    let max_r = params
        .sholl_max_radius_px
        .filter(|r| r.is_finite() && *r > 0.0)
        .unwrap_or(max_skel_r);

    const MAX_SHOLL_BINS: usize = 65_536;
    if max_r > 0.0 && (max_r / params.sholl_step_px) > (MAX_SHOLL_BINS as f64) {
        return Err(EngineError::InvalidInput(format!(
            "Sholl ring count ({:.0}) exceeds maximum {MAX_SHOLL_BINS}; increase sholl_step_px",
            max_r / params.sholl_step_px
        )));
    }

    let mut sholl_profile = Vec::new();
    let mut max_intersections = 0usize;
    let mut critical_radius_um = 0.0_f64;
    let mut step_idx = 1usize;
    while step_idx <= MAX_SHOLL_BINS {
        let r = (step_idx as f64) * params.sholl_step_px;
        if r > max_r + 1e-9 {
            break;
        }
        let hits = count_sholl_intersections(&skel, width, height, seed_x_px, seed_y_px, r);
        let r_um = r * params.pixel_size_um;
        if hits > max_intersections {
            max_intersections = hits;
            critical_radius_um = r_um;
        }
        sholl_profile.push(ShollBin {
            radius_px: r,
            radius_um: r_um,
            intersections: hits,
        });
        step_idx += 1;
    }

    Ok(SkeletonReport {
        width,
        height,
        threshold_used: thresh,
        skeleton_mask: skel,
        skeleton_pixel_count,
        total_length_px,
        total_length_um,
        branch_points,
        endpoints,
        enclosed_loops_count,
        seed_x_px,
        seed_y_px,
        sholl_profile,
        critical_radius_um,
        max_intersections,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_skeleton_sholl_star_neurite_and_enclosed_angiogenesis_loop() {
        let w = 128usize;
        let h = 128usize;
        let mut img = vec![10.0_f64; w * h];
        // Soma at (64, 64) + 4 orthogonal neurites of length ~40 px (3 px thick)
        for y in 0..h {
            for x in 0..w {
                let dx = (x as isize) - 64;
                let dy = (y as isize) - 64;
                if dx * dx + dy * dy <= 36 {
                    img[y * w + x] = 1000.0;
                }
                if dy.abs() <= 1 && dx.abs() <= 45 {
                    img[y * w + x] = 1000.0;
                }
                if dx.abs() <= 1 && dy.abs() <= 45 {
                    img[y * w + x] = 1000.0;
                }
            }
        }
        let params = SkeletonParams {
            pixel_size_um: 0.5,
            sholl_step_px: 10.0,
            ..SkeletonParams::default()
        };
        let rep = analyze_skeleton_sholl(&img, w, h, &params).unwrap();
        assert_eq!(rep.endpoints.len(), 4, "4-arm star should have 4 endpoints");
        assert!(
            !rep.branch_points.is_empty(),
            "star center should yield branch point(s)"
        );
        assert_eq!(rep.enclosed_loops_count, 0);
        assert_eq!(
            rep.max_intersections, 4,
            "Sholl ring around 4-arm star must cross 4 neurites"
        );
        assert!((rep.total_length_px - 178.0).abs() < 15.0);

        // Now add a closed rectangular angiogenesis tube loop in upper-right quadrant
        for x in 80..=110 {
            for dy in 0..=2 {
                img[(16 + dy) * w + x] = 1000.0;
                img[(44 + dy) * w + x] = 1000.0;
            }
        }
        for y in 16..=46 {
            for dx in 0..=2 {
                img[y * w + (80 + dx)] = 1000.0;
                img[y * w + (108 + dx)] = 1000.0;
            }
        }
        let rep2 = analyze_skeleton_sholl(&img, w, h, &params).unwrap();
        assert_eq!(
            rep2.enclosed_loops_count, 1,
            "closed tube ring should register exactly 1 enclosed loop"
        );
    }

    #[test]
    fn test_skeleton_validates_mask_length_and_overflow() {
        // Mismatched mask length must not panic
        let short_mask = vec![true; 5];
        let short_skel = vec![1u8; 5];
        let thinned = zhang_suen_thinning(&short_mask, 10, 10, 10);
        assert!(thinned.is_empty());
        assert_eq!(count_enclosed_loops(&short_skel, 10, 10), 0);

        // Overflowing width * height must not panic
        let thinned_ov = zhang_suen_thinning(&short_mask, usize::MAX, 2, 10);
        assert!(thinned_ov.is_empty());
        assert_eq!(count_enclosed_loops(&short_skel, usize::MAX, 2), 0);
    }
}
