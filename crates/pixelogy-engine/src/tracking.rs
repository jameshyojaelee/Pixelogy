//! Live-Cell & Particle Tracking Engine (TrackMate LAP Parity).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic tracking:
//! - Frame-to-frame optimal Linear Assignment Problem (exact Kuhn–Munkres Hungarian
//!   solver with deterministic greedy fallback for very dense frames > 256 objects)
//! - Tracklet gap closing across up to `max_gap_frames` dropped detections
//! - Per-track kinematics (total distance, net displacement, mean speed, straightness,
//!   origin-shifted rose-plot trajectory)
//! - Ensemble Mean Squared Displacement (MSD) curve across frame lags.

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_hypot, median_f64, NeumaierSum};

/// Single detected cell or particle in one frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackedDetection {
    pub x_px: f64,
    pub y_px: f64,
    #[serde(default)]
    pub intensity: f64,
    #[serde(default)]
    pub area_px: f64,
}

fn default_max_link_dist() -> f64 {
    25.0
}
fn default_max_gap() -> usize {
    2
}
fn default_dt_hours() -> f64 {
    1.0
}
fn default_pixel_size_um() -> f64 {
    1.0
}
fn default_min_track_len() -> usize {
    2
}

/// Parameters controlling frame-to-frame linking and gap closing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackingParams {
    #[serde(default = "default_max_link_dist")]
    pub max_link_dist_px: f64,
    #[serde(default = "default_max_gap")]
    pub max_gap_frames: usize,
    #[serde(default = "default_dt_hours")]
    pub dt_hours: f64,
    #[serde(default = "default_pixel_size_um")]
    pub pixel_size_um: f64,
    #[serde(default = "default_min_track_len")]
    pub min_track_length: usize,
}

impl Default for TrackingParams {
    fn default() -> Self {
        Self {
            max_link_dist_px: default_max_link_dist(),
            max_gap_frames: default_max_gap(),
            dt_hours: default_dt_hours(),
            pixel_size_um: default_pixel_size_um(),
            min_track_length: default_min_track_len(),
        }
    }
}

/// Single spatiotemporal vertex along a tracked trajectory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackPoint {
    pub t: usize,
    pub x_px: f64,
    pub y_px: f64,
    pub x_um: f64,
    pub y_um: f64,
}

/// Per-track kinematic summary and origin-shifted rose-plot coordinates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackSummary {
    pub track_id: u32,
    pub points: Vec<TrackPoint>,
    pub total_distance_um: f64,
    pub net_displacement_um: f64,
    pub mean_speed_um_per_h: f64,
    pub straightness: f64,
    pub rose_points: Vec<[f64; 2]>,
}

/// Ensemble Mean Squared Displacement at a given frame lag.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MsdPoint {
    pub lag_frames: usize,
    pub lag_hours: f64,
    pub mean_msd_um2: f64,
    pub n_pairs: usize,
}

/// Full multi-frame tracking report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackReport {
    pub frame_count: usize,
    pub track_count: usize,
    pub tracks: Vec<TrackSummary>,
    pub msd_curve: Vec<MsdPoint>,
    pub median_speed_um_per_h: f64,
    pub median_straightness: f64,
    pub median_net_displacement_um: f64,
    pub median_total_distance_um: f64,
}

/// Exact O(n^3) Hungarian / Kuhn–Munkres algorithm minimizing sum of costs on an `n x n` matrix.
/// Returns `assignment[row] = col`.
fn hungarian_min_cost(cost: &[f64], n: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    // 1-indexed potentials for the classic Jonker/Kuhn–Munkres formulation
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if !delta.is_finite() || j1 == 0 {
                break;
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    for j in 1..=n {
        if p[j] > 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

/// Maximum single connected-component bipartite dimension (`|L_c| + |R_c|`) solved via exact
/// Hungarian Kuhn–Munkres assignment. Because `solve_sparse_lap` first decomposes the sparse
/// proximity graph into independent connected components, frames with thousands of cells whose
/// local ambiguity clusters have `|L_c| + |R_c| <= 1024` are solved to 100% global optimality.
const MAX_EXACT_LAP_COMPONENT_DIM: usize = 1024;

/// Optimal bipartite assignment between `n_left` and `n_right` items given a list of allowed
/// `(left_idx, right_idx, cost)` edges (with costs strictly `>= 0` and `<= cutoff`).
/// Decomposes the bipartite graph into independent connected components first and solves every
/// component with `|L_c| + |R_c| <= 1024` via exact Hungarian LAP (eliminating the global
/// `n_left + n_right > 256` accuracy cliff on dense fields of view).
fn solve_sparse_lap(
    n_left: usize,
    n_right: usize,
    edges: &[(usize, usize, f64)],
    cutoff: f64,
) -> Vec<(usize, usize)> {
    if n_left == 0 || n_right == 0 || edges.is_empty() {
        return Vec::new();
    }

    let mut adj_l: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_left];
    let mut adj_r: Vec<Vec<usize>> = vec![Vec::new(); n_right];
    let mut has_any = false;
    for &(i, j, c) in edges {
        if i < n_left && j < n_right && c.is_finite() && c <= cutoff {
            adj_l[i].push((j, c));
            adj_r[j].push(i);
            has_any = true;
        }
    }
    if !has_any {
        return Vec::new();
    }

    let mut vis_l = vec![false; n_left];
    let mut vis_r = vec![false; n_right];
    let mut map_l = vec![0usize; n_left];
    let mut map_r = vec![0usize; n_right];
    let mut matches = Vec::new();
    let mut queue: Vec<(bool, usize)> = Vec::new();

    for start_l in 0..n_left {
        if vis_l[start_l] || adj_l[start_l].is_empty() {
            continue;
        }
        let mut comp_l = Vec::new();
        let mut comp_r = Vec::new();
        vis_l[start_l] = true;
        queue.clear();
        queue.push((true, start_l));
        let mut q_head = 0usize;
        while q_head < queue.len() {
            let (is_left, u) = queue[q_head];
            q_head += 1;
            if is_left {
                comp_l.push(u);
                for &(v, _) in &adj_l[u] {
                    if !vis_r[v] {
                        vis_r[v] = true;
                        queue.push((false, v));
                    }
                }
            } else {
                comp_r.push(u);
                for &v in &adj_r[u] {
                    if !vis_l[v] {
                        vis_l[v] = true;
                        queue.push((true, v));
                    }
                }
            }
        }
        comp_l.sort_unstable();
        comp_r.sort_unstable();

        // Fast path for isolated 1-to-1 edge component
        if comp_l.len() == 1 && comp_r.len() == 1 {
            matches.push((comp_l[0], comp_r[0]));
            continue;
        }

        let nl = comp_l.len();
        let nr = comp_r.len();
        let dim = nl + nr;
        if dim <= MAX_EXACT_LAP_COMPONENT_DIM {
            for (li, &orig_i) in comp_l.iter().enumerate() {
                map_l[orig_i] = li;
            }
            for (rj, &orig_j) in comp_r.iter().enumerate() {
                map_r[orig_j] = rj;
            }
            let dummy_cost = cutoff + 1.0;
            let forbidden = (cutoff + 1.0) * 1e4;
            let mut mat = vec![forbidden; dim * dim];
            for li in 0..nl {
                mat[li * dim + (nr + li)] = dummy_cost;
            }
            for rj in 0..nr {
                mat[(nl + rj) * dim + rj] = dummy_cost;
            }
            for rj in 0..nr {
                for li in 0..nl {
                    mat[(nl + rj) * dim + (nr + li)] = 0.0;
                }
            }
            for (li, &orig_i) in comp_l.iter().enumerate() {
                for &(orig_j, c) in &adj_l[orig_i] {
                    let rj = map_r[orig_j];
                    let slot = &mut mat[li * dim + rj];
                    if c < *slot {
                        *slot = c;
                    }
                }
            }
            let assign = hungarian_min_cost(&mat, dim);
            for (li, &rj) in assign.iter().enumerate().take(nl) {
                if rj < nr && mat[li * dim + rj] <= cutoff {
                    matches.push((comp_l[li], comp_r[rj]));
                }
            }
        } else {
            let mut comp_edges = Vec::new();
            for &orig_i in &comp_l {
                for &(orig_j, c) in &adj_l[orig_i] {
                    comp_edges.push((orig_i, orig_j, c));
                }
            }
            comp_edges.sort_by(|a, b| a.2.total_cmp(&b.2).then(a.0.cmp(&b.0)).then(a.1.cmp(&b.1)));
            let mut used_l = vec![false; n_left];
            let mut used_r = vec![false; n_right];
            for (i, j, _) in comp_edges {
                if !used_l[i] && !used_r[j] {
                    used_l[i] = true;
                    used_r[j] = true;
                    matches.push((i, j));
                }
            }
        }
    }

    matches.sort_unstable_by_key(|&(i, j)| (i, j));
    matches
}

/// Track detected objects across frames using frame-to-frame LAP linking + gap closing.
pub fn track_objects_lap(
    frames: &[Vec<TrackedDetection>],
    params: &TrackingParams,
) -> EngineResult<TrackReport> {
    if !params.max_link_dist_px.is_finite() || params.max_link_dist_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "max_link_dist_px must be finite and > 0".into(),
        ));
    }
    if !params.dt_hours.is_finite() || params.dt_hours <= 0.0 {
        return Err(EngineError::InvalidInput(
            "dt_hours must be finite and > 0".into(),
        ));
    }
    if !params.pixel_size_um.is_finite() || params.pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and > 0".into(),
        ));
    }
    for (t, dets) in frames.iter().enumerate() {
        for d in dets {
            if !d.x_px.is_finite() || !d.y_px.is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "non-finite detection coordinate in frame {t}"
                )));
            }
        }
    }

    let frame_count = frames.len();
    if frame_count == 0 {
        return Ok(TrackReport {
            frame_count: 0,
            track_count: 0,
            tracks: Vec::new(),
            msd_curve: Vec::new(),
            median_speed_um_per_h: 0.0,
            median_straightness: 0.0,
            median_net_displacement_um: 0.0,
            median_total_distance_um: 0.0,
        });
    }

    // Stage 1: Build frame-to-frame tracklets
    // Each tracklet is a Vec<(frame_t, x_px, y_px)>
    let mut tracklets: Vec<Vec<(usize, f64, f64)>> = Vec::new();
    // Tracklet index currently owning each detection in the previous frame
    let mut prev_owners: Vec<usize> = Vec::new();

    for (d_idx, det) in frames[0].iter().enumerate() {
        let tid = tracklets.len();
        tracklets.push(vec![(0, det.x_px, det.y_px)]);
        prev_owners.push(tid);
        let _ = d_idx;
    }

    let max_d2 = params.max_link_dist_px * params.max_link_dist_px;
    if !max_d2.is_finite() || !((max_d2 + 1.0) * 1e4).is_finite() {
        return Err(EngineError::InvalidInput(
            "max_link_dist_px is too large for finite squared-distance LAP costs".into(),
        ));
    }
    for t in 1..frame_count {
        let prev = &frames[t - 1];
        let curr = &frames[t];
        let mut edges = Vec::new();
        for (i, p) in prev.iter().enumerate() {
            for (j, c) in curr.iter().enumerate() {
                let dx = c.x_px - p.x_px;
                let dy = c.y_px - p.y_px;
                let d2 = dx * dx + dy * dy;
                if d2 <= max_d2 {
                    edges.push((i, j, d2));
                }
            }
        }
        let pairs = solve_sparse_lap(prev.len(), curr.len(), &edges, max_d2);
        let mut curr_owners: Vec<Option<usize>> = vec![None; curr.len()];
        for (i, j) in pairs {
            let tid = prev_owners[i];
            tracklets[tid].push((t, curr[j].x_px, curr[j].y_px));
            curr_owners[j] = Some(tid);
        }
        let mut next_prev_owners = Vec::with_capacity(curr.len());
        for (j, det) in curr.iter().enumerate() {
            let tid = match curr_owners[j] {
                Some(existing) => existing,
                None => {
                    let new_id = tracklets.len();
                    tracklets.push(vec![(t, det.x_px, det.y_px)]);
                    new_id
                }
            };
            next_prev_owners.push(tid);
        }
        prev_owners = next_prev_owners;
    }

    // Stage 2: Gap closing between ended tracklets and newly started tracklets.
    // Normalize displacement across a `dt`-frame gap by `dt^2` (comparing squared per-frame speed
    // `(d / dt)^2` with a mild 5% per-skipped-frame tie-breaker penalty) so a true 2..3-frame gap
    // along a trajectory is not penalized `dt^2`x relative to an off-axis single-frame jump.
    if params.max_gap_frames > 0 && tracklets.len() > 1 {
        let n_tr = tracklets.len();
        let max_dt = params.max_gap_frames.saturating_add(1);
        let max_gap_d = params.max_link_dist_px * (max_dt as f64);
        let max_gap_cost = max_d2 * (1.0 + 0.05 * ((max_dt as f64) - 1.0).max(0.0));
        if !max_gap_d.is_finite()
            || !max_gap_cost.is_finite()
            || !((max_gap_cost + 1.0) * 1e4).is_finite()
        {
            return Err(EngineError::InvalidInput(
                "max_link_dist_px * (max_gap_frames + 1) overflows finite LAP costs".into(),
            ));
        }

        let mut gap_edges = Vec::new();
        for (i, ti) in tracklets.iter().enumerate() {
            let &(t_end, x_end, y_end) = ti.last().unwrap();
            for (j, tj) in tracklets.iter().enumerate() {
                if i == j {
                    continue;
                }
                let &(t_start, x_start, y_start) = tj.first().unwrap();
                if t_start > t_end + 1 && t_start - t_end <= max_dt {
                    let dt = (t_start - t_end) as f64;
                    let dx = x_start - x_end;
                    let dy = y_start - y_end;
                    let d2_per_frame = (dx * dx + dy * dy) / (dt * dt);
                    if d2_per_frame <= max_d2 {
                        let cost = d2_per_frame * (1.0 + 0.05 * (dt - 1.0));
                        gap_edges.push((i, j, cost));
                    }
                }
            }
        }
        let gap_pairs = solve_sparse_lap(n_tr, n_tr, &gap_edges, max_gap_cost);
        let mut next_link: Vec<Option<usize>> = vec![None; n_tr];
        let mut has_prev = vec![false; n_tr];
        for (i, j) in gap_pairs {
            next_link[i] = Some(j);
            has_prev[j] = true;
        }
        let mut merged = Vec::new();
        for (start, &is_continuation) in has_prev.iter().enumerate() {
            if is_continuation {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = Some(start);
            let mut visited = 0usize;
            while let Some(idx) = cur {
                if visited >= n_tr {
                    break;
                }
                visited += 1;
                chain.extend_from_slice(&tracklets[idx]);
                cur = next_link[idx];
            }
            merged.push(chain);
        }
        tracklets = merged;
    }

    // Stage 3: Build per-track summaries & ensemble MSD
    let min_len = params.min_track_length.max(1);
    let px_um = params.pixel_size_um;
    let mut tracks = Vec::new();
    let mut next_id = 1u32;

    for raw in tracklets {
        if raw.len() < min_len {
            continue;
        }
        let points: Vec<TrackPoint> = raw
            .iter()
            .map(|&(t, x_px, y_px)| TrackPoint {
                t,
                x_px,
                y_px,
                x_um: x_px * px_um,
                y_um: y_px * px_um,
            })
            .collect();
        let p0 = &points[0];
        let plast = points.last().unwrap();

        let mut total_dist = NeumaierSum::new();
        for win in points.windows(2) {
            total_dist.add(det_hypot(
                win[1].x_um - win[0].x_um,
                win[1].y_um - win[0].y_um,
            ));
        }
        let total_distance_um = total_dist.total();
        let net_displacement_um = det_hypot(plast.x_um - p0.x_um, plast.y_um - p0.y_um);
        let elapsed_frames = plast.t.saturating_sub(p0.t);
        let mean_speed_um_per_h = if elapsed_frames > 0 {
            total_distance_um / ((elapsed_frames as f64) * params.dt_hours)
        } else {
            0.0
        };
        let straightness = if total_distance_um > 1e-12 {
            (net_displacement_um / total_distance_um).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let rose_points: Vec<[f64; 2]> = points
            .iter()
            .map(|p| [p.x_um - p0.x_um, p.y_um - p0.y_um])
            .collect();

        tracks.push(TrackSummary {
            track_id: next_id,
            points,
            total_distance_um,
            net_displacement_um,
            mean_speed_um_per_h,
            straightness,
            rose_points,
        });
        next_id += 1;
    }

    let max_lag = frame_count.saturating_sub(1);
    let mut msd_sums = vec![NeumaierSum::new(); max_lag + 1];
    let mut msd_counts = vec![0usize; max_lag + 1];
    for tr in &tracks {
        let pts = &tr.points;
        for i in 0..pts.len() {
            for j in (i + 1)..pts.len() {
                let lag = pts[j].t.saturating_sub(pts[i].t);
                if lag >= 1 && lag <= max_lag {
                    let dx = pts[j].x_um - pts[i].x_um;
                    let dy = pts[j].y_um - pts[i].y_um;
                    msd_sums[lag].add(dx * dx + dy * dy);
                    msd_counts[lag] += 1;
                }
            }
        }
    }
    let mut msd_curve = Vec::new();
    for lag in 1..=max_lag {
        if msd_counts[lag] > 0 {
            msd_curve.push(MsdPoint {
                lag_frames: lag,
                lag_hours: (lag as f64) * params.dt_hours,
                mean_msd_um2: msd_sums[lag].total() / (msd_counts[lag] as f64),
                n_pairs: msd_counts[lag],
            });
        }
    }

    let speeds: Vec<f64> = tracks.iter().map(|t| t.mean_speed_um_per_h).collect();
    let straightnesses: Vec<f64> = tracks.iter().map(|t| t.straightness).collect();
    let net_disps: Vec<f64> = tracks.iter().map(|t| t.net_displacement_um).collect();
    let tot_dists: Vec<f64> = tracks.iter().map(|t| t.total_distance_um).collect();

    Ok(TrackReport {
        frame_count,
        track_count: tracks.len(),
        tracks,
        msd_curve,
        median_speed_um_per_h: median_f64(&speeds).unwrap_or(0.0),
        median_straightness: median_f64(&straightnesses).unwrap_or(0.0),
        median_net_displacement_um: median_f64(&net_disps).unwrap_or(0.0),
        median_total_distance_um: median_f64(&tot_dists).unwrap_or(0.0),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lap_tracking_linear_crossing_and_gap_closing() {
        // Two particles crossing each other + one particle with a 1-frame dropped detection
        let mut frames: Vec<Vec<TrackedDetection>> = Vec::new();
        for t in 0..8usize {
            let mut dets = vec![
                // Track A: moves +4 px/frame in x
                TrackedDetection {
                    x_px: 10.0 + (t as f64) * 4.0,
                    y_px: 20.0,
                    intensity: 1000.0,
                    area_px: 15.0,
                },
                // Track B: moves +3 px/frame in y (passes near Track A without exact-tie collision)
                TrackedDetection {
                    x_px: 24.0,
                    y_px: 6.0 + (t as f64) * 3.0,
                    intensity: 900.0,
                    area_px: 15.0,
                },
            ];
            // Track C: moves +5 px/frame diagonally, missing at frame t=3 (1-frame gap!)
            if t != 3 {
                dets.push(TrackedDetection {
                    x_px: 80.0 + (t as f64) * 3.0,
                    y_px: 80.0 + (t as f64) * 4.0,
                    intensity: 800.0,
                    area_px: 12.0,
                });
            }
            frames.push(dets);
        }

        let params = TrackingParams {
            max_link_dist_px: 12.0,
            max_gap_frames: 2,
            dt_hours: 0.5,
            pixel_size_um: 1.0,
            min_track_length: 2,
        };
        let report = track_objects_lap(&frames, &params).unwrap();
        assert_eq!(report.track_count, 3, "gap closing should keep 3 tracks");

        // All 3 tracks move strictly linearly -> straightness ~ 1.0
        for tr in &report.tracks {
            assert!(
                tr.straightness > 0.99,
                "expected straightness ~1.0, got {}",
                tr.straightness
            );
            assert_eq!(tr.rose_points[0], [0.0, 0.0]);
        }
        // Track C (7 detections spanning frames 0..=7, 5 um/frame -> 35 um over 3.5 h = 10 um/h)
        let track_c = report
            .tracks
            .iter()
            .find(|tr| (tr.total_distance_um - 35.0).abs() < 1e-6)
            .expect("gap-closed Track C should span 35 um");
        assert_eq!(track_c.points.len(), 7);
        assert!((track_c.mean_speed_um_per_h - 10.0).abs() < 1e-6);

        // MSD curve increases quadratically with lag for ballistic motion
        assert!(!report.msd_curve.is_empty());
        assert!(report.msd_curve[1].mean_msd_um2 > report.msd_curve[0].mean_msd_um2 * 3.5);
    }

    #[test]
    fn test_lap_tracking_rejects_overflowing_link_distance_and_handles_empty() {
        let empty = track_objects_lap(&[], &TrackingParams::default()).unwrap();
        assert_eq!(empty.track_count, 0);
        let huge = TrackingParams {
            max_link_dist_px: 1e200,
            ..TrackingParams::default()
        };
        let frames = vec![vec![TrackedDetection {
            x_px: 1.0,
            y_px: 2.0,
            intensity: 10.0,
            area_px: 5.0,
        }]];
        assert!(track_objects_lap(&frames, &huge).is_err());
    }
}
