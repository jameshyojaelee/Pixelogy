//! Live-Cell, Particle & 4D Division-Aware Lineage Tracking Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic tracking:
//! - Legacy 2D+T TrackMate-parity Linear Assignment Problem (exact Kuhn–Munkres Hungarian
//!   solver with connected-component decomposition and tracklet gap closing)
//! - Full 2D+T and 3D+T Division-Aware Lineage Tracking (`link_lineage_4d`):
//!   - Robust 3D stage drift correction (`estimate_and_correct_drift_3d`) via Hodges–Lehmann
//!     median pairwise displacement + multi-start Iterative Closest Centroid refinement
//!   - Trackastra-compatible edge-probability & division-score solver OR deterministic
//!     biophysical cost model (3D displacement, volume conservation `V_parent ≈ V_d1 + V_d2`,
//!     intensity/embedding appearance similarity, multi-frame occlusion gap closing)
//!   - Exact connected-component Branch-and-Bound + Hungarian Max-Weight Matching solving
//!     globally optimal non-conflicting links + `MitosisEvent` splits (rejecting merges/spurious splits)
//!   - Phylogenetic `LineageForest` metrics (generation depth, exact inter-mitotic time,
//!     3D displacement/confinement/instantaneous velocity/MSD, and synchronized multi-channel
//!     fluorescence traces including FUCCI ratios, nuclear/cytoplasmic translocation, and calcium peaks)
//!   - Deterministic interactive proofreading operations (`apply_lineage_edit`: `CutTrack`,
//!     `JoinTracks`, `ReparentMitosis`, `DeleteTrack`) with canonical forest rebuild + audit delta.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_exp, det_fabs, det_hypot, det_ln, det_log2, det_sqrt, mad_sigma_f64, median_f64,
    percentile_f64, NeumaierSum,
};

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

// ============================================================================
// 2D+T / 3D+T Division-Aware Live-Cell Lineage Tracking (Track 6A-2)
// ============================================================================

/// Single 2D+T or 3D+T cell detection with physical coordinates, volume,
/// multi-channel mean fluorescence intensities, and optional learned appearance embedding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackDetection3D {
    pub id: u64,
    pub frame_t: usize,
    pub x_um: f64,
    pub y_um: f64,
    #[serde(default)]
    pub z_um: f64,
    #[serde(default)]
    pub volume_um3: f64,
    #[serde(default)]
    pub mean_intensities: BTreeMap<String, f64>,
    #[serde(default)]
    pub embedding: Vec<f32>,
}

fn default_drift_inlier_radius_um() -> f64 {
    5.0
}
fn default_drift_max_iters() -> usize {
    10
}
fn default_drift_tol_um() -> f64 {
    1e-6
}
fn default_drift_temporal_reg() -> f64 {
    0.25
}

/// Parameters controlling robust 3D stage drift estimation across frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftCorrectionParams {
    /// Truncated-quadratic inlier gating radius (µm) during Iterative Closest Centroid refinement.
    #[serde(default = "default_drift_inlier_radius_um")]
    pub inlier_radius_um: f64,
    /// Maximum ICP refinement iterations per frame transition.
    #[serde(default = "default_drift_max_iters")]
    pub max_iterations: usize,
    /// Convergence tolerance (µm) on incremental drift updates.
    #[serde(default = "default_drift_tol_um")]
    pub convergence_tol_um: f64,
    /// Small temporal smoothness tie-breaker weight toward the previous frame's drift step.
    #[serde(default = "default_drift_temporal_reg")]
    pub temporal_regularization: f64,
}

impl Default for DriftCorrectionParams {
    fn default() -> Self {
        Self {
            inlier_radius_um: default_drift_inlier_radius_um(),
            max_iterations: default_drift_max_iters(),
            convergence_tol_um: default_drift_tol_um(),
            temporal_regularization: default_drift_temporal_reg(),
        }
    }
}

/// Result of 3D stage drift estimation and coordinate correction across `T` frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DriftCorrection3DResult {
    /// Cumulative stage drift `[dx, dy, dz]` (µm) at each frame relative to frame 0.
    pub frame_drifts_um: Vec<[f64; 3]>,
    /// Incremental step drift `[dx, dy, dz]` (µm) from `t - 1` to `t`.
    pub step_drifts_um: Vec<[f64; 3]>,
    /// Detections with cumulative stage drift subtracted from `(x_um, y_um, z_um)`.
    pub corrected_frames: Vec<Vec<TrackDetection3D>>,
    /// Euclidean magnitude (µm) of net drift from frame 0 to the final frame.
    pub total_drift_magnitude_um: f64,
    /// Largest single-frame step drift magnitude (µm).
    pub max_step_drift_um: f64,
    /// Median post-correction nearest-neighbor residual (µm) across consecutive frames.
    pub median_inlier_residual_um: f64,
}

#[inline]
fn dist3_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    det_sqrt(dist3_sq(a, b))
}

#[inline]
fn det_pos(d: &TrackDetection3D) -> [f64; 3] {
    [d.x_um, d.y_um, d.z_um]
}

fn validate_frames_3d(frames: &[Vec<TrackDetection3D>]) -> EngineResult<()> {
    let mut seen_ids = BTreeSet::new();
    let mut prev_frame_t: Option<usize> = None;
    for (slice_idx, dets) in frames.iter().enumerate() {
        let mut slice_frame_t: Option<usize> = None;
        for d in dets {
            if !d.x_um.is_finite() || !d.y_um.is_finite() || !d.z_um.is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "non-finite 3D coordinate on detection {} in frame slice {slice_idx}",
                    d.id
                )));
            }
            if !d.volume_um3.is_finite() || d.volume_um3 < 0.0 {
                return Err(EngineError::InvalidInput(format!(
                    "volume_um3 must be finite and >= 0 on detection {}",
                    d.id
                )));
            }
            for (ch, &val) in &d.mean_intensities {
                if !val.is_finite() {
                    return Err(EngineError::InvalidInput(format!(
                        "non-finite intensity in channel '{ch}' on detection {}",
                        d.id
                    )));
                }
            }
            for &e in &d.embedding {
                if !e.is_finite() {
                    return Err(EngineError::InvalidInput(format!(
                        "non-finite embedding value on detection {}",
                        d.id
                    )));
                }
            }
            if !seen_ids.insert(d.id) {
                return Err(EngineError::InvalidInput(format!(
                    "duplicate TrackDetection3D id {}",
                    d.id
                )));
            }
            match slice_frame_t {
                None => slice_frame_t = Some(d.frame_t),
                Some(ft) if ft != d.frame_t => {
                    return Err(EngineError::InvalidInput(format!(
                        "inconsistent frame_t ({} vs {}) within frame slice {slice_idx}",
                        d.frame_t, ft
                    )));
                }
                _ => {}
            }
        }
        if let Some(ft) = slice_frame_t {
            if let Some(prev_ft) = prev_frame_t {
                if ft <= prev_ft {
                    return Err(EngineError::InvalidInput(format!(
                        "frame_t must strictly increase across non-empty frames ({ft} <= {prev_ft})"
                    )));
                }
            }
            prev_frame_t = Some(ft);
        }
    }
    Ok(())
}

/// Robust Hodges–Lehmann pairwise displacement median between `prev` and `curr`.
fn hodges_lehmann_shift_3d(prev: &[[f64; 3]], curr: &[[f64; 3]]) -> [f64; 3] {
    let n = prev.len();
    let m = curr.len();
    if n == 0 || m == 0 {
        return [0.0, 0.0, 0.0];
    }
    let step_p = if n * m > 16_384 { (n / 128).max(1) } else { 1 };
    let step_c = if n * m > 16_384 { (m / 128).max(1) } else { 1 };
    let mut dxs = Vec::new();
    let mut dys = Vec::new();
    let mut dzs = Vec::new();
    let mut i = 0;
    while i < n {
        let p = prev[i];
        let mut j = 0;
        while j < m {
            let c = curr[j];
            dxs.push(c[0] - p[0]);
            dys.push(c[1] - p[1]);
            dzs.push(c[2] - p[2]);
            j += step_c;
        }
        i += step_p;
    }
    [
        median_f64(&dxs).unwrap_or(0.0),
        median_f64(&dys).unwrap_or(0.0),
        median_f64(&dzs).unwrap_or(0.0),
    ]
}

/// Run Iterative Closest Centroid translation refinement from an initial shift `d_init`,
/// returning `(refined_shift, truncated_quadratic_loss, inlier_residuals)`.
fn refine_icp_shift_3d(
    prev: &[[f64; 3]],
    curr: &[[f64; 3]],
    d_init: [f64; 3],
    prior_shift: [f64; 3],
    params: &DriftCorrectionParams,
) -> ([f64; 3], f64, Vec<f64>) {
    let delta = params.inlier_radius_um;
    let delta2 = delta * delta;
    let mut d = d_init;

    for _ in 0..params.max_iterations.max(1) {
        let mut residuals: Vec<(f64, [f64; 3])> = Vec::with_capacity(curr.len());
        for &c in curr {
            let shifted_c = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
            let mut best_d2 = f64::INFINITY;
            let mut best_p = prev[0];
            for &p in prev {
                let r2 = dist3_sq(shifted_c, p);
                if r2 < best_d2 {
                    best_d2 = r2;
                    best_p = p;
                }
            }
            residuals.push((
                det_sqrt(best_d2),
                [c[0] - best_p[0], c[1] - best_p[1], c[2] - best_p[2]],
            ));
        }

        // First gate by truncated inlier radius; fall back to all correspondences if none pass.
        let mut inliers: Vec<(f64, [f64; 3])> = residuals
            .iter()
            .copied()
            .filter(|&(r, _)| r <= delta)
            .collect();
        if inliers.is_empty() {
            inliers = residuals;
        }

        // Secondary MAD trimming on larger frames (>= 4 inliers) to suppress migrating outliers.
        if inliers.len() >= 4 {
            let rs: Vec<f64> = inliers.iter().map(|&(r, _)| r).collect();
            if let Some(r_med) = median_f64(&rs) {
                let r_mad = mad_sigma_f64(&rs).unwrap_or(0.0);
                let cut = r_med + 2.5 * r_mad + 1e-6;
                let trimmed: Vec<(f64, [f64; 3])> =
                    inliers.iter().copied().filter(|&(r, _)| r <= cut).collect();
                if !trimmed.is_empty() {
                    inliers = trimmed;
                }
            }
        }

        let xs: Vec<f64> = inliers.iter().map(|&(_, v)| v[0]).collect();
        let ys: Vec<f64> = inliers.iter().map(|&(_, v)| v[1]).collect();
        let zs: Vec<f64> = inliers.iter().map(|&(_, v)| v[2]).collect();
        let mut d_next = [
            median_f64(&xs).unwrap_or(d[0]),
            median_f64(&ys).unwrap_or(d[1]),
            median_f64(&zs).unwrap_or(d[2]),
        ];
        // When only 1-2 cells are matched (e.g. during single-cell occlusion), damp step
        // updates toward the temporal continuity prior so individual cell migration does not
        // masquerade as global stage drift.
        if inliers.len() <= 2 && params.temporal_regularization > 0.0 {
            let n_in = inliers.len() as f64;
            let w_prior = params.temporal_regularization;
            let denom = n_in + w_prior;
            for k in 0..3 {
                d_next[k] = (n_in * d_next[k] + w_prior * prior_shift[k]) / denom;
            }
        }
        let step_change = dist3(d_next, d);
        d = d_next;
        if step_change <= params.convergence_tol_um {
            break;
        }
    }

    // Evaluate robust truncated-quadratic objective + tiny temporal continuity tie-breaker.
    let mut loss = NeumaierSum::new();
    let mut res_out = Vec::with_capacity(curr.len());
    for &c in curr {
        let shifted_c = [c[0] - d[0], c[1] - d[1], c[2] - d[2]];
        let mut best_d2 = f64::INFINITY;
        for &p in prev {
            let r2 = dist3_sq(shifted_c, p);
            if r2 < best_d2 {
                best_d2 = r2;
            }
        }
        loss.add(best_d2.min(delta2));
        res_out.push(det_sqrt(best_d2));
    }
    let reg = params.temporal_regularization * dist3_sq(d, prior_shift);
    (d, loss.total() + reg, res_out)
}

/// Robust 3D stage drift estimation and correction across `T` frames using Hodges–Lehmann
/// median pairwise displacement + multi-start Iterative Closest Centroid refinement.
pub fn estimate_and_correct_drift_3d(
    frames: &[Vec<TrackDetection3D>],
) -> EngineResult<DriftCorrection3DResult> {
    estimate_and_correct_drift_3d_with_params(frames, &DriftCorrectionParams::default())
}

/// Parameterized 3D stage drift estimation and correction across `T` frames.
pub fn estimate_and_correct_drift_3d_with_params(
    frames: &[Vec<TrackDetection3D>],
    params: &DriftCorrectionParams,
) -> EngineResult<DriftCorrection3DResult> {
    if !params.inlier_radius_um.is_finite() || params.inlier_radius_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "inlier_radius_um must be finite and > 0".into(),
        ));
    }
    if !params.convergence_tol_um.is_finite() || params.convergence_tol_um < 0.0 {
        return Err(EngineError::InvalidInput(
            "convergence_tol_um must be finite and >= 0".into(),
        ));
    }
    if !params.temporal_regularization.is_finite() || params.temporal_regularization < 0.0 {
        return Err(EngineError::InvalidInput(
            "temporal_regularization must be finite and >= 0".into(),
        ));
    }
    validate_frames_3d(frames)?;

    let t_len = frames.len();
    if t_len == 0 {
        return Ok(DriftCorrection3DResult {
            frame_drifts_um: Vec::new(),
            step_drifts_um: Vec::new(),
            corrected_frames: Vec::new(),
            total_drift_magnitude_um: 0.0,
            max_step_drift_um: 0.0,
            median_inlier_residual_um: 0.0,
        });
    }

    let mut step_drifts_um = vec![[0.0_f64; 3]; t_len];
    let mut all_residuals = Vec::new();
    let mut last_non_empty: Option<usize> = None;
    let mut prev_per_frame_step = [0.0_f64; 3];

    for (t, dets) in frames.iter().enumerate() {
        if dets.is_empty() {
            continue;
        }
        if let Some(prev_t) = last_non_empty {
            let prev_pts: Vec<[f64; 3]> = frames[prev_t].iter().map(det_pos).collect();
            let curr_pts: Vec<[f64; 3]> = dets.iter().map(det_pos).collect();
            let span = (t - prev_t) as f64;
            let prior = [
                prev_per_frame_step[0] * span,
                prev_per_frame_step[1] * span,
                prev_per_frame_step[2] * span,
            ];

            // Multi-start candidates: continuity prior, Hodges-Lehmann median, zero,
            // and (for small colonies) exact pairwise displacements to handle occlusions.
            let mut candidates: Vec<[f64; 3]> = Vec::new();
            candidates.push(prior);
            candidates.push(hodges_lehmann_shift_3d(&prev_pts, &curr_pts));
            candidates.push([0.0, 0.0, 0.0]);
            if prev_pts.len().saturating_mul(curr_pts.len()) <= 64 {
                for &p in &prev_pts {
                    for &c in &curr_pts {
                        candidates.push([c[0] - p[0], c[1] - p[1], c[2] - p[2]]);
                    }
                }
            }

            let mut best_shift = prior;
            let mut best_loss = f64::INFINITY;
            let mut best_res = Vec::new();
            for cand in candidates {
                let (refined, loss, res) =
                    refine_icp_shift_3d(&prev_pts, &curr_pts, cand, prior, params);
                if loss < best_loss - 1e-12 {
                    best_loss = loss;
                    best_shift = refined;
                    best_res = res;
                }
            }

            let per_frame = [
                best_shift[0] / span,
                best_shift[1] / span,
                best_shift[2] / span,
            ];
            step_drifts_um[(prev_t + 1)..=t].fill(per_frame);
            prev_per_frame_step = per_frame;
            all_residuals.extend(best_res);
        }
        last_non_empty = Some(t);
    }

    let mut frame_drifts_um = vec![[0.0_f64; 3]; t_len];
    let mut acc_x = NeumaierSum::new();
    let mut acc_y = NeumaierSum::new();
    let mut acc_z = NeumaierSum::new();
    let mut max_step_drift_um = 0.0_f64;

    for t in 0..t_len {
        let s = step_drifts_um[t];
        let smag = dist3(s, [0.0, 0.0, 0.0]);
        if smag > max_step_drift_um {
            max_step_drift_um = smag;
        }
        acc_x.add(s[0]);
        acc_y.add(s[1]);
        acc_z.add(s[2]);
        frame_drifts_um[t] = [acc_x.total(), acc_y.total(), acc_z.total()];
    }

    let mut corrected_frames = Vec::with_capacity(t_len);
    for (t, dets) in frames.iter().enumerate() {
        let d = frame_drifts_um[t];
        let corrected: Vec<TrackDetection3D> = dets
            .iter()
            .map(|det| {
                let mut c = det.clone();
                c.x_um -= d[0];
                c.y_um -= d[1];
                c.z_um -= d[2];
                c
            })
            .collect();
        corrected_frames.push(corrected);
    }

    let total_drift_magnitude_um = frame_drifts_um
        .last()
        .map(|&d| dist3(d, [0.0, 0.0, 0.0]))
        .unwrap_or(0.0);

    Ok(DriftCorrection3DResult {
        frame_drifts_um,
        step_drifts_um,
        corrected_frames,
        total_drift_magnitude_um,
        max_step_drift_um,
        median_inlier_residual_um: median_f64(&all_residuals).unwrap_or(0.0),
    })
}

/// Learned frame-to-frame continuation probability (`source_id -> target_id`) in Trackastra format.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackastraLinkScore {
    pub source_id: u64,
    pub target_id: u64,
    /// Calibrated probability in `[0.0, 1.0]`.
    pub probability: f64,
}

/// Learned mitosis / cell-division probability (`parent_id -> [daughter_a, daughter_b]`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrackastraDivisionScore {
    pub parent_id: u64,
    pub daughter_ids: [u64; 2],
    /// Calibrated probability in `[0.0, 1.0]`.
    pub probability: f64,
}

/// Trackastra-compatible learned edge-probability table for division-aware lineage linking.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TrackastraEdgeScores {
    #[serde(default)]
    pub link_scores: Vec<TrackastraLinkScore>,
    #[serde(default)]
    pub division_scores: Vec<TrackastraDivisionScore>,
}

fn default_max_link_dist_um() -> f64 {
    20.0
}
fn default_max_div_dist_um() -> f64 {
    25.0
}
fn default_weight_disp() -> f64 {
    1.0
}
fn default_weight_vol() -> f64 {
    0.6
}
fn default_weight_app() -> f64 {
    0.4
}
fn default_max_div_vol_err() -> f64 {
    0.45
}
fn default_max_div_asym() -> f64 {
    0.50
}
fn default_min_link_score() -> f64 {
    0.15
}
fn default_min_div_score() -> f64 {
    0.45
}
fn default_min_cell_cycle_frames() -> usize {
    1
}

/// Parameters controlling 2D+T and 3D+T division-aware lineage linking.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageTrackingParams {
    #[serde(default = "default_max_link_dist_um")]
    pub max_link_distance_um: f64,
    #[serde(default = "default_max_div_dist_um")]
    pub max_division_distance_um: f64,
    #[serde(default = "default_max_gap")]
    pub max_gap_frames: usize,
    #[serde(default = "default_dt_hours")]
    pub dt_hours: f64,
    #[serde(default = "default_min_track_len")]
    pub min_track_length: usize,
    #[serde(default)]
    pub apply_drift_correction: bool,
    #[serde(default = "default_weight_disp")]
    pub weight_displacement: f64,
    #[serde(default = "default_weight_vol")]
    pub weight_volume: f64,
    #[serde(default = "default_weight_app")]
    pub weight_appearance: f64,
    #[serde(default = "default_max_div_vol_err")]
    pub max_division_volume_error: f64,
    #[serde(default = "default_max_div_asym")]
    pub max_division_asymmetry: f64,
    #[serde(default = "default_min_link_score")]
    pub min_link_score: f64,
    #[serde(default = "default_min_div_score")]
    pub min_division_score: f64,
    #[serde(default = "default_min_cell_cycle_frames")]
    pub min_cell_cycle_frames: usize,
    #[serde(default)]
    pub max_division_gap_frames: usize,
}

impl Default for LineageTrackingParams {
    fn default() -> Self {
        Self {
            max_link_distance_um: default_max_link_dist_um(),
            max_division_distance_um: default_max_div_dist_um(),
            max_gap_frames: default_max_gap(),
            dt_hours: default_dt_hours(),
            min_track_length: default_min_track_len(),
            apply_drift_correction: false,
            weight_displacement: default_weight_disp(),
            weight_volume: default_weight_vol(),
            weight_appearance: default_weight_app(),
            max_division_volume_error: default_max_div_vol_err(),
            max_division_asymmetry: default_max_div_asym(),
            min_link_score: default_min_link_score(),
            min_division_score: default_min_div_score(),
            min_cell_cycle_frames: default_min_cell_cycle_frames(),
            max_division_gap_frames: 0,
        }
    }
}

/// Explicit mitotic division event linking one parent track to two daughter tracks.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MitosisEvent {
    pub parent_track_id: u32,
    pub parent_frame: usize,
    pub daughter_track_ids: [u32; 2],
    pub division_score: f64,
    pub volume_asymmetry: f64,
}

/// Instantaneous 3D velocity vector and speed between consecutive detections on a track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstantaneousVelocity {
    pub frame_t: usize,
    pub dt_frames: usize,
    pub speed_um_per_h: f64,
    pub vx_um_per_h: f64,
    pub vy_um_per_h: f64,
    pub vz_um_per_h: f64,
}

/// Detected transient peak along a single-cell fluorescence trace (e.g., calcium spike).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluorescencePeak {
    pub frame_t: usize,
    pub time_hours: f64,
    pub value: f64,
    pub delta_f_over_f0: f64,
    pub z_score: f64,
}

/// Synchronized single-cell fluorescence intensity time-series for one channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FluorescenceTrace {
    pub channel: String,
    pub frames: Vec<usize>,
    pub times_hours: Vec<f64>,
    pub values: Vec<f64>,
    pub baseline: f64,
    pub mean: f64,
    pub min: f64,
    pub max: f64,
    pub auc: f64,
    pub peak_frames: Vec<usize>,
}

/// Synchronized two-channel ratio time-series (e.g., FUCCI red/green or nuclear/cytoplasmic).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelRatioTrace {
    pub numerator_channel: String,
    pub denominator_channel: String,
    pub frames: Vec<usize>,
    pub times_hours: Vec<f64>,
    pub ratios: Vec<f64>,
    pub log2_ratios: Vec<f64>,
    pub transition_frames: Vec<usize>,
}

/// Full phylogenetic, kinematic, and multi-channel fluorescence summary for a single cell track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageTrack {
    pub track_id: u32,
    pub root_track_id: u32,
    pub parent_track_id: Option<u32>,
    pub daughter_track_ids: Vec<u32>,
    pub generation: u32,
    pub detections: Vec<TrackDetection3D>,
    pub start_frame: usize,
    pub end_frame: usize,
    pub duration_frames: usize,
    /// Exact inter-mitotic cycle length in frames (`end_frame - parent_mitosis_frame`),
    /// defined for non-censored tracks that both start from and end in a mitosis event.
    pub inter_mitotic_frames: Option<usize>,
    /// Exact inter-mitotic time in hours (`inter_mitotic_frames * dt_hours`).
    pub inter_mitotic_time_hours: Option<f64>,
    pub total_displacement_um: f64,
    pub net_displacement_um: f64,
    pub confinement_ratio: f64,
    pub mean_speed_um_per_h: f64,
    pub instantaneous_velocities_um_per_h: Vec<InstantaneousVelocity>,
    pub msd_curve: Vec<MsdPoint>,
    pub fluorescence_traces: BTreeMap<String, FluorescenceTrace>,
}

/// Summary of one connected phylogenetic tree rooted at a founder track.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageTreeSummary {
    pub root_track_id: u32,
    pub track_ids: Vec<u32>,
    pub max_generation: u32,
    pub mitosis_count: usize,
    pub leaf_count: usize,
}

/// Complete canonical 2D+T / 3D+T phylogenetic lineage forest, kinematics, and fluorescence traces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageForest {
    pub frame_count: usize,
    pub dt_hours: f64,
    pub tracks: Vec<LineageTrack>,
    pub mitosis_events: Vec<MitosisEvent>,
    pub trees: Vec<LineageTreeSummary>,
    pub ensemble_msd_curve: Vec<MsdPoint>,
    pub max_generation: u32,
    pub median_inter_mitotic_time_hours: Option<f64>,
    pub median_speed_um_per_h: f64,
    pub median_confinement_ratio: f64,
    pub drift_correction: Option<DriftCorrection3DResult>,
}

/// Interactive proofreading edit applied deterministically to a [`LineageForest`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LineageEdit {
    /// Split `track_id` at `split_frame`: detections with `frame_t < split_frame` remain on
    /// `track_id`, while detections with `frame_t >= split_frame` move to a newly allocated track
    /// ID inheriting any outgoing mitosis event.
    CutTrack { track_id: u32, split_frame: usize },
    /// Concatenate `second_track_id` onto the end of `first_track_id`.
    JoinTracks {
        first_track_id: u32,
        second_track_id: u32,
    },
    /// Attach or reassign a mitosis event `new_parent_track_id -> daughter_track_ids`.
    ReparentMitosis {
        new_parent_track_id: u32,
        daughter_track_ids: [u32; 2],
        #[serde(default)]
        division_score: Option<f64>,
    },
    /// Delete `track_id` (optionally cascading to all descendant tracks).
    DeleteTrack {
        track_id: u32,
        #[serde(default)]
        cascade_descendants: bool,
    },
}

/// Structured audit delta emitted by [`apply_lineage_edit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageAuditDelta {
    pub operation: String,
    pub added_track_ids: Vec<u32>,
    pub removed_track_ids: Vec<u32>,
    pub modified_track_ids: Vec<u32>,
    pub added_mitoses: Vec<MitosisEvent>,
    pub removed_mitoses: Vec<MitosisEvent>,
    pub track_count_before: usize,
    pub track_count_after: usize,
    pub mitosis_count_before: usize,
    pub mitosis_count_after: usize,
}

/// Canonical updated forest and audit record returned by [`apply_lineage_edit`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineageEditResult {
    pub forest: LineageForest,
    pub delta: LineageAuditDelta,
}

// ---------------------------------------------------------------------------
// Biophysical scoring, appearance similarity, and fluorescence trace helpers
// ---------------------------------------------------------------------------

fn appearance_dissimilarity(a: &TrackDetection3D, b: &TrackDetection3D) -> f64 {
    let mut parts_sum = 0.0_f64;
    let mut parts_cnt = 0usize;

    if !a.embedding.is_empty() && a.embedding.len() == b.embedding.len() {
        let mut dot = NeumaierSum::new();
        let mut na = NeumaierSum::new();
        let mut nb = NeumaierSum::new();
        for (&va, &vb) in a.embedding.iter().zip(b.embedding.iter()) {
            let fa = va as f64;
            let fb = vb as f64;
            dot.add(fa * fb);
            na.add(fa * fa);
            nb.add(fb * fb);
        }
        let denom = det_sqrt(na.total()) * det_sqrt(nb.total());
        if denom > 1e-12 {
            let cos = (dot.total() / denom).clamp(-1.0, 1.0);
            parts_sum += 0.5 * (1.0 - cos);
            parts_cnt += 1;
        }
    }

    if !a.mean_intensities.is_empty() && !b.mean_intensities.is_empty() {
        let mut diff_sum = NeumaierSum::new();
        let mut shared = 0usize;
        for (ch, &va) in &a.mean_intensities {
            if let Some(&vb) = b.mean_intensities.get(ch) {
                let denom = det_fabs(va) + det_fabs(vb) + 1e-9;
                diff_sum.add(det_fabs(va - vb) / denom);
                shared += 1;
            }
        }
        if shared > 0 {
            parts_sum += diff_sum.total() / (shared as f64);
            parts_cnt += 1;
        }
    }

    if parts_cnt == 0 {
        0.0
    } else {
        (parts_sum / (parts_cnt as f64)).clamp(0.0, 1.0)
    }
}

fn biophysical_link_score(
    u: &TrackDetection3D,
    v: &TrackDetection3D,
    dt_frames: usize,
    params: &LineageTrackingParams,
) -> Option<f64> {
    biophysical_link_score_with_velocity(u, v, dt_frames, params, None)
}

fn biophysical_link_score_with_velocity(
    u: &TrackDetection3D,
    v: &TrackDetection3D,
    dt_frames: usize,
    params: &LineageTrackingParams,
    vel_per_frame: Option<[f64; 3]>,
) -> Option<f64> {
    if dt_frames == 0 {
        return None;
    }
    let dt = dt_frames as f64;
    let raw_dist = dist3(det_pos(u), det_pos(v));
    let step_dist = raw_dist / dt;
    if step_dist > params.max_link_distance_um {
        return None;
    }
    let eff_dist = if let Some(vel) = vel_per_frame {
        // Constant-velocity motion prediction (damped slightly for Brownian noise) prevents
        // identity swaps when two migrating cells cross paths at close range.
        let pred = [
            u.x_um + 0.85 * vel[0] * dt,
            u.y_um + 0.85 * vel[1] * dt,
            u.z_um + 0.85 * vel[2] * dt,
        ];
        dist3(pred, det_pos(v)).min(raw_dist)
    } else {
        raw_dist
    };
    let norm_d = (eff_dist / dt) / params.max_link_distance_um;
    let c_disp = norm_d * norm_d;
    let c_vol = if u.volume_um3 > 1e-12 && v.volume_um3 > 1e-12 {
        let lr = det_ln(v.volume_um3 / u.volume_um3);
        lr * lr
    } else {
        0.0
    };
    let c_app = appearance_dissimilarity(u, v);
    let c_gap = 0.12 * (dt - 1.0);
    let energy = params.weight_displacement * c_disp
        + params.weight_volume * c_vol
        + params.weight_appearance * c_app
        + c_gap;
    let score = det_exp(-energy).clamp(0.0, 1.0);
    if score >= params.min_link_score {
        Some(score)
    } else {
        None
    }
}

fn volume_asymmetry_between(d1: &TrackDetection3D, d2: &TrackDetection3D) -> f64 {
    let v_sum = d1.volume_um3 + d2.volume_um3;
    if v_sum > 1e-12 {
        (det_fabs(d1.volume_um3 - d2.volume_um3) / v_sum).clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn biophysical_division_score(
    parent: &TrackDetection3D,
    d1: &TrackDetection3D,
    d2: &TrackDetection3D,
    params: &LineageTrackingParams,
) -> Option<(f64, f64)> {
    let pp = det_pos(parent);
    let p1 = det_pos(d1);
    let p2 = det_pos(d2);
    let dist_1 = dist3(pp, p1);
    let dist_2 = dist3(pp, p2);
    if dist_1 > params.max_division_distance_um || dist_2 > params.max_division_distance_um {
        return None;
    }
    let mid = [
        0.5 * (p1[0] + p2[0]),
        0.5 * (p1[1] + p2[1]),
        0.5 * (p1[2] + p2[2]),
    ];
    let dist_mid = dist3(pp, mid);
    if dist_mid > params.max_division_distance_um {
        return None;
    }

    let vol_asym = volume_asymmetry_between(d1, d2);
    let has_volumes = parent.volume_um3 > 1e-12 && d1.volume_um3 > 1e-12 && d2.volume_um3 > 1e-12;
    let c_vol_div = if has_volumes {
        let v_sum = d1.volume_um3 + d2.volume_um3;
        let vol_err = det_fabs(v_sum / parent.volume_um3 - 1.0);
        if vol_err > params.max_division_volume_error {
            return None;
        }
        if vol_asym > params.max_division_asymmetry {
            return None;
        }
        // Reject spurious splits where a single daughter nearly equals or exceeds parent volume.
        if d1.volume_um3 > 0.92 * parent.volume_um3 || d2.volume_um3 > 0.92 * parent.volume_um3 {
            return None;
        }
        let ve_norm = vol_err / params.max_division_volume_error.max(1e-6);
        let va_norm = vol_asym / params.max_division_asymmetry.max(1e-6);
        0.65 * ve_norm * ve_norm + 0.35 * va_norm * va_norm
    } else {
        0.0
    };

    let dmax = params.max_division_distance_um;
    let mid_n = dist_mid / dmax;
    let d1_n = dist_1 / dmax;
    let d2_n = dist_2 / dmax;
    let c_geom = 0.65 * (mid_n * mid_n) + 0.35 * 0.5 * (d1_n * d1_n + d2_n * d2_n);
    let c_app = (appearance_dissimilarity(parent, d1)
        + appearance_dissimilarity(parent, d2)
        + appearance_dissimilarity(d1, d2))
        / 3.0;
    let energy = params.weight_displacement * c_geom
        + params.weight_volume * c_vol_div
        + params.weight_appearance * c_app;
    let score = det_exp(-energy).clamp(0.0, 1.0);
    if score >= params.min_division_score {
        Some((score, vol_asym))
    } else {
        None
    }
}

/// Exact maximum-weight bipartite matching on `(nl, nr)` given edges `(li, rj, reward > 0)`
/// respecting `used_l` and `used_r` exclusion masks.
fn solve_max_weight_bipartite(
    nl: usize,
    nr: usize,
    link_edges: &[(usize, usize, f64)],
    used_l: &[bool],
    used_r: &[bool],
) -> (f64, Vec<(usize, usize)>) {
    let mut free_l = Vec::new();
    let mut map_l = vec![usize::MAX; nl];
    for i in 0..nl {
        if !used_l[i] {
            map_l[i] = free_l.len();
            free_l.push(i);
        }
    }
    let mut free_r = Vec::new();
    let mut map_r = vec![usize::MAX; nr];
    for j in 0..nr {
        if !used_r[j] {
            map_r[j] = free_r.len();
            free_r.push(j);
        }
    }
    let fl = free_l.len();
    let fr = free_r.len();
    if fl == 0 || fr == 0 {
        return (0.0, Vec::new());
    }

    let mut active_edges = Vec::new();
    let mut max_r = 0.0_f64;
    for &(i, j, r) in link_edges {
        if r > 0.0 && i < nl && j < nr && !used_l[i] && !used_r[j] {
            let li = map_l[i];
            let rj = map_r[j];
            active_edges.push((li, rj, r));
            if r > max_r {
                max_r = r;
            }
        }
    }
    if active_edges.is_empty() {
        return (0.0, Vec::new());
    }

    let m = fl.max(fr);
    if m <= MAX_EXACT_LAP_COMPONENT_DIM {
        let cap = max_r + 1.0;
        let mut rew = vec![0.0_f64; m * m];
        for &(li, rj, r) in &active_edges {
            let slot = &mut rew[li * m + rj];
            if r > *slot {
                *slot = r;
            }
        }
        let mut cost = vec![cap; m * m];
        for idx in 0..(m * m) {
            cost[idx] = cap - rew[idx];
        }
        let assign = hungarian_min_cost(&cost, m);
        let mut total = NeumaierSum::new();
        let mut pairs = Vec::new();
        for (li, &rj) in assign.iter().enumerate().take(fl) {
            if rj < fr {
                let r = rew[li * m + rj];
                if r > 0.0 {
                    total.add(r);
                    pairs.push((free_l[li], free_r[rj]));
                }
            }
        }
        pairs.sort_unstable();
        (total.total(), pairs)
    } else {
        active_edges.sort_by(|a, b| {
            b.2.total_cmp(&a.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut ul = vec![false; fl];
        let mut ur = vec![false; fr];
        let mut total = NeumaierSum::new();
        let mut pairs = Vec::new();
        for (li, rj, r) in active_edges {
            if !ul[li] && !ur[rj] {
                ul[li] = true;
                ur[rj] = true;
                total.add(r);
                pairs.push((free_l[li], free_r[rj]));
            }
        }
        pairs.sort_unstable();
        (total.total(), pairs)
    }
}

#[derive(Debug, Clone)]
struct DivCandidate {
    li: usize,
    rj1: usize,
    rj2: usize,
    reward: f64,
    div_score: f64,
    vol_asym: f64,
}

struct FrameStepSolution {
    links: Vec<(usize, usize)>,
    divisions: Vec<(usize, usize, usize, f64, f64)>,
}

/// Globally optimal non-conflicting frame-to-frame solver over 1-to-1 continuation edges
/// and 1-to-2 mitosis hyper-edges via connected-component decomposition + admissible
/// Branch-and-Bound over divisions backed by exact Hungarian max-weight matching.
fn solve_division_aware_frame_step(
    n_prev: usize,
    n_curr: usize,
    link_edges: &[(usize, usize, f64)],
    div_edges: &[DivCandidate],
) -> FrameStepSolution {
    if n_prev == 0 || n_curr == 0 || (link_edges.is_empty() && div_edges.is_empty()) {
        return FrameStepSolution {
            links: Vec::new(),
            divisions: Vec::new(),
        };
    }

    // Build connected components across both link edges and division hyper-edges.
    let mut adj_l: Vec<Vec<usize>> = vec![Vec::new(); n_prev];
    let mut adj_r: Vec<Vec<usize>> = vec![Vec::new(); n_curr];
    for &(i, j, r) in link_edges {
        if r > 0.0 && i < n_prev && j < n_curr {
            adj_l[i].push(j);
            adj_r[j].push(i);
        }
    }
    for d in div_edges {
        if d.reward > 0.0 && d.li < n_prev && d.rj1 < n_curr && d.rj2 < n_curr && d.rj1 != d.rj2 {
            adj_l[d.li].push(d.rj1);
            adj_l[d.li].push(d.rj2);
            adj_r[d.rj1].push(d.li);
            adj_r[d.rj2].push(d.li);
        }
    }

    let mut vis_l = vec![false; n_prev];
    let mut vis_r = vec![false; n_curr];
    let mut comp_of_l = vec![usize::MAX; n_prev];
    let mut comp_of_r = vec![usize::MAX; n_curr];
    let mut comps_l: Vec<Vec<usize>> = Vec::new();
    let mut comps_r: Vec<Vec<usize>> = Vec::new();
    let mut queue: Vec<(bool, usize)> = Vec::new();

    for start_l in 0..n_prev {
        if vis_l[start_l] || adj_l[start_l].is_empty() {
            continue;
        }
        let cid = comps_l.len();
        let mut cl = Vec::new();
        let mut cr = Vec::new();
        vis_l[start_l] = true;
        queue.clear();
        queue.push((true, start_l));
        let mut qh = 0usize;
        while qh < queue.len() {
            let (is_l, u) = queue[qh];
            qh += 1;
            if is_l {
                comp_of_l[u] = cid;
                cl.push(u);
                for &v in &adj_l[u] {
                    if !vis_r[v] {
                        vis_r[v] = true;
                        queue.push((false, v));
                    }
                }
            } else {
                comp_of_r[u] = cid;
                cr.push(u);
                for &v in &adj_r[u] {
                    if !vis_l[v] {
                        vis_l[v] = true;
                        queue.push((true, v));
                    }
                }
            }
        }
        cl.sort_unstable();
        cr.sort_unstable();
        comps_l.push(cl);
        comps_r.push(cr);
    }

    let n_comp = comps_l.len();
    let mut comp_links: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); n_comp];
    let mut comp_divs: Vec<Vec<DivCandidate>> = vec![Vec::new(); n_comp];
    let mut local_l = vec![0usize; n_prev];
    let mut local_r = vec![0usize; n_curr];
    for cid in 0..n_comp {
        for (idx, &orig) in comps_l[cid].iter().enumerate() {
            local_l[orig] = idx;
        }
        for (idx, &orig) in comps_r[cid].iter().enumerate() {
            local_r[orig] = idx;
        }
    }

    for &(i, j, r) in link_edges {
        if r > 0.0 && i < n_prev && j < n_curr && comp_of_l[i] != usize::MAX {
            let cid = comp_of_l[i];
            comp_links[cid].push((local_l[i], local_r[j], r));
        }
    }
    for d in div_edges {
        if d.reward > 0.0
            && d.li < n_prev
            && d.rj1 < n_curr
            && d.rj2 < n_curr
            && d.rj1 != d.rj2
            && comp_of_l[d.li] != usize::MAX
        {
            let cid = comp_of_l[d.li];
            let a = local_r[d.rj1];
            let b = local_r[d.rj2];
            let (rj1, rj2) = if a < b { (a, b) } else { (b, a) };
            comp_divs[cid].push(DivCandidate {
                li: local_l[d.li],
                rj1,
                rj2,
                reward: d.reward,
                div_score: d.div_score,
                vol_asym: d.vol_asym,
            });
        }
    }

    let mut all_links = Vec::new();
    let mut all_divs = Vec::new();

    for cid in 0..n_comp {
        let nl = comps_l[cid].len();
        let nr = comps_r[cid].len();
        let links = &comp_links[cid];
        let mut divs = comp_divs[cid].clone();

        if divs.is_empty() {
            let ul = vec![false; nl];
            let ur = vec![false; nr];
            let (_, pairs) = solve_max_weight_bipartite(nl, nr, links, &ul, &ur);
            for (li, rj) in pairs {
                all_links.push((comps_l[cid][li], comps_r[cid][rj]));
            }
            continue;
        }

        // Deduplicate identical (li, rj1, rj2) keeping highest reward, then sort descending.
        divs.sort_by(|a, b| {
            a.li.cmp(&b.li)
                .then_with(|| a.rj1.cmp(&b.rj1))
                .then_with(|| a.rj2.cmp(&b.rj2))
                .then_with(|| b.reward.total_cmp(&a.reward))
        });
        divs.dedup_by(|a, b| a.li == b.li && a.rj1 == b.rj1 && a.rj2 == b.rj2);
        divs.sort_by(|a, b| {
            b.reward
                .total_cmp(&a.reward)
                .then_with(|| a.li.cmp(&b.li))
                .then_with(|| a.rj1.cmp(&b.rj1))
                .then_with(|| a.rj2.cmp(&b.rj2))
        });

        let mut best_link_l = vec![0.0_f64; nl];
        for &(li, _, r) in links {
            if r > best_link_l[li] {
                best_link_l[li] = r;
            }
        }

        // Seed best solution with (1) pure 1-to-1 LAP and (2) greedy marginal-gain division search.
        let mut used_l = vec![false; nl];
        let mut used_r = vec![false; nr];
        let (mut best_reward, mut best_links) =
            solve_max_weight_bipartite(nl, nr, links, &used_l, &used_r);
        let mut best_div_indices: Vec<usize> = Vec::new();

        {
            let mut g_ul = vec![false; nl];
            let mut g_ur = vec![false; nr];
            let mut g_chosen: Vec<usize> = Vec::new();
            let mut g_div_rew = 0.0_f64;
            let mut g_cur_total = best_reward;
            type BestDivAdd = (usize, f64, Vec<(usize, usize)>);
            loop {
                let mut best_add: Option<BestDivAdd> = None;
                for (k, d) in divs.iter().enumerate() {
                    if g_ul[d.li] || g_ur[d.rj1] || g_ur[d.rj2] {
                        continue;
                    }
                    g_ul[d.li] = true;
                    g_ur[d.rj1] = true;
                    g_ur[d.rj2] = true;
                    let (lap_r, lap_p) = solve_max_weight_bipartite(nl, nr, links, &g_ul, &g_ur);
                    g_ul[d.li] = false;
                    g_ur[d.rj1] = false;
                    g_ur[d.rj2] = false;
                    let cand_total = g_div_rew + d.reward + lap_r;
                    if cand_total > g_cur_total + 1e-12 {
                        let better = match &best_add {
                            None => true,
                            Some((_, prev_best, _)) => cand_total > *prev_best + 1e-12,
                        };
                        if better {
                            best_add = Some((k, cand_total, lap_p));
                        }
                    }
                }
                if let Some((k, new_total, new_links)) = best_add {
                    let d = &divs[k];
                    g_ul[d.li] = true;
                    g_ur[d.rj1] = true;
                    g_ur[d.rj2] = true;
                    g_chosen.push(k);
                    g_div_rew += d.reward;
                    g_cur_total = new_total;
                    if new_total > best_reward + 1e-12 {
                        best_reward = new_total;
                        best_links = new_links;
                        best_div_indices = g_chosen.clone();
                    }
                } else {
                    break;
                }
            }
        }

        // Exact admissible Branch-and-Bound over candidate divisions.
        struct BnbCtx<'a> {
            nl: usize,
            nr: usize,
            links: &'a [(usize, usize, f64)],
            divs: &'a [DivCandidate],
            best_link_l: &'a [f64],
            best_reward: f64,
            best_links: Vec<(usize, usize)>,
            best_div_indices: Vec<usize>,
            nodes_visited: usize,
            node_budget: usize,
        }

        fn bnb_search(
            ctx: &mut BnbCtx<'_>,
            div_idx: usize,
            cur_div_reward: f64,
            used_l: &mut [bool],
            used_r: &mut [bool],
            chosen: &mut Vec<usize>,
        ) {
            if ctx.nodes_visited >= ctx.node_budget {
                return;
            }
            ctx.nodes_visited += 1;

            // Admissible optimistic upper bound on remaining free left nodes.
            let mut ub = NeumaierSum::new();
            for li in 0..ctx.nl {
                if used_l[li] {
                    continue;
                }
                let mut cap = ctx.best_link_l[li];
                for d in &ctx.divs[div_idx..] {
                    if d.li == li && !used_r[d.rj1] && !used_r[d.rj2] && d.reward > cap {
                        cap = d.reward;
                    }
                }
                ub.add(cap);
            }
            if cur_div_reward + ub.total() <= ctx.best_reward + 1e-12 {
                return;
            }

            // Evaluate leaf (stop adding divisions, complete remaining nodes with exact LAP).
            if !chosen.is_empty() {
                let (lap_r, lap_p) =
                    solve_max_weight_bipartite(ctx.nl, ctx.nr, ctx.links, used_l, used_r);
                let total = cur_div_reward + lap_r;
                if total > ctx.best_reward + 1e-12 {
                    ctx.best_reward = total;
                    ctx.best_links = lap_p;
                    ctx.best_div_indices = chosen.clone();
                }
            }

            // Find next compatible division candidate.
            let mut next_k = div_idx;
            while next_k < ctx.divs.len() {
                let d = &ctx.divs[next_k];
                if !used_l[d.li] && !used_r[d.rj1] && !used_r[d.rj2] {
                    break;
                }
                next_k += 1;
            }
            if next_k >= ctx.divs.len() {
                return;
            }

            // Branch 1: Include division `next_k`.
            let d = &ctx.divs[next_k];
            used_l[d.li] = true;
            used_r[d.rj1] = true;
            used_r[d.rj2] = true;
            chosen.push(next_k);
            bnb_search(
                ctx,
                next_k + 1,
                cur_div_reward + d.reward,
                used_l,
                used_r,
                chosen,
            );
            chosen.pop();
            used_l[d.li] = false;
            used_r[d.rj1] = false;
            used_r[d.rj2] = false;

            // Branch 2: Exclude division `next_k`.
            bnb_search(ctx, next_k + 1, cur_div_reward, used_l, used_r, chosen);
        }

        let mut ctx = BnbCtx {
            nl,
            nr,
            links,
            divs: &divs,
            best_link_l: &best_link_l,
            best_reward,
            best_links,
            best_div_indices,
            nodes_visited: 0,
            node_budget: 4096,
        };
        let mut chosen = Vec::new();
        bnb_search(&mut ctx, 0, 0.0, &mut used_l, &mut used_r, &mut chosen);

        for (li, rj) in ctx.best_links {
            all_links.push((comps_l[cid][li], comps_r[cid][rj]));
        }
        for k in ctx.best_div_indices {
            let d = &divs[k];
            let orig_l = comps_l[cid][d.li];
            let a = comps_r[cid][d.rj1];
            let b = comps_r[cid][d.rj2];
            let (r1, r2) = if a < b { (a, b) } else { (b, a) };
            all_divs.push((orig_l, r1, r2, d.div_score, d.vol_asym));
        }
    }

    all_links.sort_unstable();
    all_divs.sort_by_key(|&(l, r1, r2, _, _)| (l, r1, r2));
    FrameStepSolution {
        links: all_links,
        divisions: all_divs,
    }
}

#[inline]
fn link_score_to_reward(score: f64, min_link_score: f64) -> f64 {
    if score < min_link_score {
        return 0.0;
    }
    let denom = (1.0 - min_link_score).max(1e-6);
    ((score - min_link_score) / denom).clamp(1e-6, 1.0)
}

#[inline]
fn div_score_to_reward(score: f64, min_div_score: f64) -> f64 {
    if score < min_div_score {
        return 0.0;
    }
    let denom = (1.0 - min_div_score).max(1e-6);
    // Coefficient 1.65 in (1.0, 2.0): a high-confidence mitosis beats a single continuation + orphan
    // birth, while two high-confidence continuations always beat a spurious split + track death.
    1.65 * ((score - min_div_score) / denom).clamp(1e-6, 1.0)
}

/// Detect transient fluorescence peaks (e.g., calcium spikes) along a single-cell trace.
pub fn detect_calcium_peaks(
    trace: &FluorescenceTrace,
    prominence_z: f64,
    min_distance_frames: usize,
) -> Vec<FluorescencePeak> {
    let n = trace.values.len();
    if n < 3 || !prominence_z.is_finite() || prominence_z < 0.0 {
        return Vec::new();
    }
    let baseline = percentile_f64(&trace.values, 20.0).unwrap_or(trace.baseline);
    let sigma = mad_sigma_f64(&trace.values).unwrap_or(0.0);
    let range = trace.max - baseline;
    let threshold = if sigma > 1e-12 {
        baseline + prominence_z * sigma
    } else if range > 1e-12 {
        baseline + 0.20 * range
    } else {
        return Vec::new();
    };
    let denom_z = if sigma > 1e-12 {
        sigma
    } else {
        (0.1 * range).max(1e-9)
    };
    let f0_denom = det_fabs(baseline).max(1e-9);

    let mut raw_peaks = Vec::new();
    for i in 1..(n - 1) {
        let v = trace.values[i];
        if v > trace.values[i - 1] && v >= trace.values[i + 1] && v > threshold {
            // Confirm strict descent to the right across any flat plateau.
            let mut k = i + 1;
            while k + 1 < n && trace.values[k] == v {
                k += 1;
            }
            if trace.values[k] < v {
                let df_f0 = (v - baseline) / f0_denom;
                let z = (v - baseline) / denom_z;
                raw_peaks.push(FluorescencePeak {
                    frame_t: trace.frames[i],
                    time_hours: trace.times_hours[i],
                    value: v,
                    delta_f_over_f0: df_f0,
                    z_score: z,
                });
            }
        }
    }

    if min_distance_frames == 0 || raw_peaks.len() <= 1 {
        return raw_peaks;
    }

    // Greedy prominence-ordered non-maximum suppression by frame distance.
    raw_peaks.sort_by(|a, b| {
        b.value
            .total_cmp(&a.value)
            .then_with(|| a.frame_t.cmp(&b.frame_t))
    });
    let mut kept: Vec<FluorescencePeak> = Vec::new();
    for cand in raw_peaks {
        let too_close = kept.iter().any(|p| {
            let diff = p.frame_t.abs_diff(cand.frame_t);
            diff < min_distance_frames
        });
        if !too_close {
            kept.push(cand);
        }
    }
    kept.sort_by_key(|p| p.frame_t);
    kept
}

/// Compute synchronized frame-by-frame ratio and `log2(numerator / denominator)` trace for
/// biosensor analysis (e.g., FUCCI red/green ratio or nuclear/cytoplasmic translocation).
pub fn compute_channel_ratio_trace(
    track: &LineageTrack,
    numerator_channel: &str,
    denominator_channel: &str,
) -> EngineResult<ChannelRatioTrace> {
    let num = track
        .fluorescence_traces
        .get(numerator_channel)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "numerator channel '{numerator_channel}' not present on track {}",
                track.track_id
            ))
        })?;
    let den = track
        .fluorescence_traces
        .get(denominator_channel)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "denominator channel '{denominator_channel}' not present on track {}",
                track.track_id
            ))
        })?;

    let mut den_by_frame = BTreeMap::new();
    for (&f, &v) in den.frames.iter().zip(den.values.iter()) {
        den_by_frame.insert(f, v);
    }

    let mut frames = Vec::new();
    let mut times_hours = Vec::new();
    let mut ratios = Vec::new();
    let mut log2_ratios = Vec::new();

    for ((&f, &t_h), &nv) in num
        .frames
        .iter()
        .zip(num.times_hours.iter())
        .zip(num.values.iter())
    {
        if let Some(&dv) = den_by_frame.get(&f) {
            if dv > 1e-12 && nv > 1e-12 {
                let r = nv / dv;
                frames.push(f);
                times_hours.push(t_h);
                ratios.push(r);
                log2_ratios.push(det_log2(r));
            }
        }
    }

    let mut transition_frames = Vec::new();
    for w in 1..log2_ratios.len() {
        let prev = log2_ratios[w - 1];
        let curr = log2_ratios[w];
        if (prev < 0.0 && curr >= 0.0) || (prev > 0.0 && curr <= 0.0) {
            transition_frames.push(frames[w]);
        }
    }

    Ok(ChannelRatioTrace {
        numerator_channel: numerator_channel.to_string(),
        denominator_channel: denominator_channel.to_string(),
        frames,
        times_hours,
        ratios,
        log2_ratios,
        transition_frames,
    })
}

fn build_fluorescence_traces(
    detections: &[TrackDetection3D],
    dt_hours: f64,
) -> BTreeMap<String, FluorescenceTrace> {
    let mut per_channel: BTreeMap<String, Vec<(usize, f64)>> = BTreeMap::new();
    for det in detections {
        for (ch, &val) in &det.mean_intensities {
            per_channel
                .entry(ch.clone())
                .or_default()
                .push((det.frame_t, val));
        }
    }

    let mut traces = BTreeMap::new();
    for (ch, samples) in per_channel {
        if samples.is_empty() {
            continue;
        }
        let frames: Vec<usize> = samples.iter().map(|&(f, _)| f).collect();
        let times_hours: Vec<f64> = frames.iter().map(|&f| (f as f64) * dt_hours).collect();
        let values: Vec<f64> = samples.iter().map(|&(_, v)| v).collect();

        let mut sum = NeumaierSum::new();
        let mut min_v = f64::INFINITY;
        let mut max_v = f64::NEG_INFINITY;
        for &v in &values {
            sum.add(v);
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
        let mean = sum.total() / (values.len() as f64);
        let baseline = percentile_f64(&values, 20.0).unwrap_or(min_v);

        let mut auc = NeumaierSum::new();
        for w in 1..values.len() {
            let dt = times_hours[w] - times_hours[w - 1];
            auc.add(0.5 * (values[w - 1] + values[w]) * dt);
        }

        let mut trace = FluorescenceTrace {
            channel: ch.clone(),
            frames,
            times_hours,
            values,
            baseline,
            mean,
            min: min_v,
            max: max_v,
            auc: auc.total(),
            peak_frames: Vec::new(),
        };
        let peaks = detect_calcium_peaks(&trace, 2.5, 1);
        trace.peak_frames = peaks.into_iter().map(|p| p.frame_t).collect();
        traces.insert(ch, trace);
    }
    traces
}

/// Canonical builder turning `(track_id -> sorted detections)` and mitosis events into a
/// fully self-consistent [`LineageForest`] with phylogenetic depths, exact inter-mitotic times,
/// 3D kinematics, MSD curves, and synchronized fluorescence traces.
fn rebuild_lineage_forest(
    mut raw_tracks: BTreeMap<u32, Vec<TrackDetection3D>>,
    mut mitosis_events: Vec<MitosisEvent>,
    frame_count: usize,
    dt_hours: f64,
    drift_correction: Option<DriftCorrection3DResult>,
) -> EngineResult<LineageForest> {
    // Normalize detection ordering within each track and drop empty tracks.
    raw_tracks.retain(|_, dets| {
        dets.sort_by_key(|d| (d.frame_t, d.id));
        !dets.is_empty()
    });

    // Normalize and validate mitosis events against existing tracks.
    let mut parent_to_mitosis: BTreeMap<u32, MitosisEvent> = BTreeMap::new();
    let mut daughter_to_parent: BTreeMap<u32, (u32, usize)> = BTreeMap::new();

    mitosis_events.sort_by_key(|m| (m.parent_frame, m.parent_track_id, m.daughter_track_ids));
    for mut m in mitosis_events {
        if m.daughter_track_ids[0] > m.daughter_track_ids[1] {
            m.daughter_track_ids.swap(0, 1);
        }
        let [d1, d2] = m.daughter_track_ids;
        if d1 == d2 || m.parent_track_id == d1 || m.parent_track_id == d2 {
            return Err(EngineError::InvalidInput(format!(
                "invalid mitosis event on parent {}: non-distinct tracks",
                m.parent_track_id
            )));
        }
        let (Some(p_dets), Some(d1_dets), Some(d2_dets)) = (
            raw_tracks.get(&m.parent_track_id),
            raw_tracks.get(&d1),
            raw_tracks.get(&d2),
        ) else {
            continue;
        };
        let p_end = p_dets.last().unwrap().frame_t;
        let d1_start = d1_dets.first().unwrap().frame_t;
        let d2_start = d2_dets.first().unwrap().frame_t;
        if p_end >= d1_start || p_end >= d2_start {
            return Err(EngineError::InvalidInput(format!(
                "mitosis causality violation on parent {} (end {p_end}) -> daughters [{d1}@{d1_start}, {d2}@{d2_start}]",
                m.parent_track_id
            )));
        }
        m.parent_frame = p_end;
        m.volume_asymmetry =
            volume_asymmetry_between(d1_dets.first().unwrap(), d2_dets.first().unwrap());

        if daughter_to_parent.contains_key(&d1) || daughter_to_parent.contains_key(&d2) {
            return Err(EngineError::InvalidInput(format!(
                "impossible merge: daughter track already has a parent in mitosis {}",
                m.parent_track_id
            )));
        }
        if parent_to_mitosis.contains_key(&m.parent_track_id) {
            return Err(EngineError::InvalidInput(format!(
                "parent track {} cannot have multiple mitosis events",
                m.parent_track_id
            )));
        }
        daughter_to_parent.insert(d1, (m.parent_track_id, m.parent_frame));
        daughter_to_parent.insert(d2, (m.parent_track_id, m.parent_frame));
        parent_to_mitosis.insert(m.parent_track_id, m);
    }

    // Compute root_track_id and generation depth for every track with cycle guard.
    let mut track_root: BTreeMap<u32, u32> = BTreeMap::new();
    let mut track_gen: BTreeMap<u32, u32> = BTreeMap::new();
    for &tid in raw_tracks.keys() {
        let mut cur = tid;
        let mut depth = 0u32;
        let mut visited = BTreeSet::new();
        visited.insert(cur);
        while let Some(&(par, _)) = daughter_to_parent.get(&cur) {
            if !visited.insert(par) {
                return Err(EngineError::InvalidInput(format!(
                    "cycle detected in lineage tree involving track {tid}"
                )));
            }
            cur = par;
            depth += 1;
        }
        track_root.insert(tid, cur);
        track_gen.insert(tid, depth);
    }

    let max_frame_observed = raw_tracks
        .values()
        .filter_map(|dets| dets.last().map(|d| d.frame_t + 1))
        .max()
        .unwrap_or(0);
    let eff_frame_count = frame_count.max(max_frame_observed);
    let max_lag = eff_frame_count.saturating_sub(1);
    let mut ens_msd_sums = vec![NeumaierSum::new(); max_lag + 1];
    let mut ens_msd_counts = vec![0usize; max_lag + 1];

    let mut tracks = Vec::with_capacity(raw_tracks.len());
    for (&tid, dets) in &raw_tracks {
        let start_frame = dets.first().unwrap().frame_t;
        let end_frame = dets.last().unwrap().frame_t;
        let duration_frames = end_frame.saturating_sub(start_frame);
        let parent_info = daughter_to_parent.get(&tid).copied();
        let parent_track_id = parent_info.map(|(p, _)| p);
        let child_mitosis = parent_to_mitosis.get(&tid);
        let daughter_track_ids = child_mitosis
            .map(|m| m.daughter_track_ids.to_vec())
            .unwrap_or_default();

        // Exact inter-mitotic cycle duration: time from birth mitosis to own mitosis.
        let (inter_mitotic_frames, inter_mitotic_time_hours) = match (parent_info, child_mitosis) {
            (Some((_, birth_parent_frame)), Some(own_mit)) => {
                let imt_frames = own_mit.parent_frame.saturating_sub(birth_parent_frame);
                (Some(imt_frames), Some((imt_frames as f64) * dt_hours))
            }
            _ => (None, None),
        };

        let mut total_disp = NeumaierSum::new();
        let mut inst_vels = Vec::with_capacity(dets.len().saturating_sub(1));
        for w in dets.windows(2) {
            let dt_f = w[1].frame_t.saturating_sub(w[0].frame_t);
            let dx = w[1].x_um - w[0].x_um;
            let dy = w[1].y_um - w[0].y_um;
            let dz = w[1].z_um - w[0].z_um;
            let step_d = det_sqrt(dx * dx + dy * dy + dz * dz);
            total_disp.add(step_d);
            let dt_h = (dt_f as f64) * dt_hours;
            let (speed, vx, vy, vz) = if dt_h > 1e-12 {
                (step_d / dt_h, dx / dt_h, dy / dt_h, dz / dt_h)
            } else {
                (0.0, 0.0, 0.0, 0.0)
            };
            inst_vels.push(InstantaneousVelocity {
                frame_t: w[1].frame_t,
                dt_frames: dt_f,
                speed_um_per_h: speed,
                vx_um_per_h: vx,
                vy_um_per_h: vy,
                vz_um_per_h: vz,
            });
        }

        let total_displacement_um = total_disp.total();
        let net_displacement_um = dist3(
            det_pos(dets.first().unwrap()),
            det_pos(dets.last().unwrap()),
        );
        let confinement_ratio = if total_displacement_um > 1e-12 {
            (net_displacement_um / total_displacement_um).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let mean_speed_um_per_h = if duration_frames > 0 {
            total_displacement_um / ((duration_frames as f64) * dt_hours)
        } else {
            0.0
        };

        // Per-track and ensemble 3D MSD across all frame lags.
        let track_max_lag = duration_frames;
        let mut tr_msd_sums = vec![NeumaierSum::new(); track_max_lag + 1];
        let mut tr_msd_counts = vec![0usize; track_max_lag + 1];
        for i in 0..dets.len() {
            let pi = det_pos(&dets[i]);
            for j in (i + 1)..dets.len() {
                let lag = dets[j].frame_t.saturating_sub(dets[i].frame_t);
                if lag >= 1 && lag <= track_max_lag {
                    let sq = dist3_sq(pi, det_pos(&dets[j]));
                    tr_msd_sums[lag].add(sq);
                    tr_msd_counts[lag] += 1;
                    if lag <= max_lag {
                        ens_msd_sums[lag].add(sq);
                        ens_msd_counts[lag] += 1;
                    }
                }
            }
        }
        let mut msd_curve = Vec::new();
        for lag in 1..=track_max_lag {
            if tr_msd_counts[lag] > 0 {
                msd_curve.push(MsdPoint {
                    lag_frames: lag,
                    lag_hours: (lag as f64) * dt_hours,
                    mean_msd_um2: tr_msd_sums[lag].total() / (tr_msd_counts[lag] as f64),
                    n_pairs: tr_msd_counts[lag],
                });
            }
        }

        let fluorescence_traces = build_fluorescence_traces(dets, dt_hours);

        tracks.push(LineageTrack {
            track_id: tid,
            root_track_id: track_root[&tid],
            parent_track_id,
            daughter_track_ids,
            generation: track_gen[&tid],
            detections: dets.clone(),
            start_frame,
            end_frame,
            duration_frames,
            inter_mitotic_frames,
            inter_mitotic_time_hours,
            total_displacement_um,
            net_displacement_um,
            confinement_ratio,
            mean_speed_um_per_h,
            instantaneous_velocities_um_per_h: inst_vels,
            msd_curve,
            fluorescence_traces,
        });
    }

    let mut canonical_mitoses: Vec<MitosisEvent> = parent_to_mitosis.into_values().collect();
    canonical_mitoses.sort_by_key(|m| (m.parent_frame, m.parent_track_id, m.daughter_track_ids));

    // Summarize connected phylogenetic trees rooted at each generation-0 founder.
    let mut tree_groups: BTreeMap<u32, Vec<&LineageTrack>> = BTreeMap::new();
    for tr in &tracks {
        tree_groups.entry(tr.root_track_id).or_default().push(tr);
    }
    let mut trees = Vec::with_capacity(tree_groups.len());
    for (root_id, members) in tree_groups {
        let track_ids: Vec<u32> = members.iter().map(|t| t.track_id).collect();
        let max_gen = members.iter().map(|t| t.generation).max().unwrap_or(0);
        let mitosis_count = members
            .iter()
            .filter(|t| !t.daughter_track_ids.is_empty())
            .count();
        let leaf_count = members
            .iter()
            .filter(|t| t.daughter_track_ids.is_empty())
            .count();
        trees.push(LineageTreeSummary {
            root_track_id: root_id,
            track_ids,
            max_generation: max_gen,
            mitosis_count,
            leaf_count,
        });
    }

    let mut ensemble_msd_curve = Vec::new();
    for lag in 1..=max_lag {
        if ens_msd_counts[lag] > 0 {
            ensemble_msd_curve.push(MsdPoint {
                lag_frames: lag,
                lag_hours: (lag as f64) * dt_hours,
                mean_msd_um2: ens_msd_sums[lag].total() / (ens_msd_counts[lag] as f64),
                n_pairs: ens_msd_counts[lag],
            });
        }
    }

    let max_generation = tracks.iter().map(|t| t.generation).max().unwrap_or(0);
    let imts: Vec<f64> = tracks
        .iter()
        .filter_map(|t| t.inter_mitotic_time_hours)
        .collect();
    let speeds: Vec<f64> = tracks.iter().map(|t| t.mean_speed_um_per_h).collect();
    let confs: Vec<f64> = tracks.iter().map(|t| t.confinement_ratio).collect();

    Ok(LineageForest {
        frame_count: eff_frame_count,
        dt_hours,
        tracks,
        mitosis_events: canonical_mitoses,
        trees,
        ensemble_msd_curve,
        max_generation,
        median_inter_mitotic_time_hours: median_f64(&imts),
        median_speed_um_per_h: median_f64(&speeds).unwrap_or(0.0),
        median_confinement_ratio: median_f64(&confs).unwrap_or(0.0),
        drift_correction,
    })
}

/// Full 2D+T and 3D+T Trackastra-compatible Division-Aware Lineage Tracker.
///
/// Accepts optional learned [`TrackastraEdgeScores`] (continuation and/or mitosis probabilities);
/// when `edge_scores` is `None`, computes a deterministic biophysical cost model combining 3D
/// displacement, volume conservation (`V_parent ≈ V_d1 + V_d2`), intensity/embedding similarity,
/// and occlusion gap closing up to `params.max_gap_frames`.
pub fn link_lineage_4d(
    frames: &[Vec<TrackDetection3D>],
    params: &LineageTrackingParams,
    edge_scores: Option<&TrackastraEdgeScores>,
) -> EngineResult<LineageForest> {
    if !params.max_link_distance_um.is_finite() || params.max_link_distance_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "max_link_distance_um must be finite and > 0".into(),
        ));
    }
    if !params.max_division_distance_um.is_finite() || params.max_division_distance_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "max_division_distance_um must be finite and > 0".into(),
        ));
    }
    if !params.dt_hours.is_finite() || params.dt_hours <= 0.0 {
        return Err(EngineError::InvalidInput(
            "dt_hours must be finite and > 0".into(),
        ));
    }
    if !params.weight_displacement.is_finite()
        || params.weight_displacement < 0.0
        || !params.weight_volume.is_finite()
        || params.weight_volume < 0.0
        || !params.weight_appearance.is_finite()
        || params.weight_appearance < 0.0
    {
        return Err(EngineError::InvalidInput(
            "biophysical cost weights must be finite and >= 0".into(),
        ));
    }
    if !params.min_link_score.is_finite()
        || !(0.0..=1.0).contains(&params.min_link_score)
        || !params.min_division_score.is_finite()
        || !(0.0..=1.0).contains(&params.min_division_score)
    {
        return Err(EngineError::InvalidInput(
            "min_link_score and min_division_score must be finite and in [0, 1]".into(),
        ));
    }
    if !params.max_division_volume_error.is_finite()
        || params.max_division_volume_error <= 0.0
        || !params.max_division_asymmetry.is_finite()
        || !(0.0..=1.0).contains(&params.max_division_asymmetry)
    {
        return Err(EngineError::InvalidInput(
            "max_division_volume_error (> 0) and max_division_asymmetry ([0, 1]) must be valid"
                .into(),
        ));
    }

    validate_frames_3d(frames)?;

    if frames.is_empty() {
        return Ok(LineageForest {
            frame_count: 0,
            dt_hours: params.dt_hours,
            tracks: Vec::new(),
            mitosis_events: Vec::new(),
            trees: Vec::new(),
            ensemble_msd_curve: Vec::new(),
            max_generation: 0,
            median_inter_mitotic_time_hours: None,
            median_speed_um_per_h: 0.0,
            median_confinement_ratio: 0.0,
            drift_correction: None,
        });
    }

    // Optional 3D stage drift correction prior to linking.
    let drift_result = if params.apply_drift_correction {
        Some(estimate_and_correct_drift_3d(frames)?)
    } else {
        None
    };
    let work_frames: &[Vec<TrackDetection3D>] = match &drift_result {
        Some(res) => &res.corrected_frames,
        None => frames,
    };

    // Index all detections by ID for Trackastra edge-score lookup.
    let mut det_loc: BTreeMap<u64, (usize, usize)> = BTreeMap::new();
    for (f_idx, dets) in work_frames.iter().enumerate() {
        for (l_idx, det) in dets.iter().enumerate() {
            det_loc.insert(det.id, (f_idx, l_idx));
        }
    }

    // Parse and validate learned Trackastra edge scores if supplied.
    let mut learned_links_step: BTreeMap<usize, Vec<(usize, usize, f64)>> = BTreeMap::new();
    let mut learned_links_gap: BTreeMap<(u64, u64), f64> = BTreeMap::new();
    let mut learned_divs_step: BTreeMap<usize, Vec<(usize, usize, usize, f64)>> = BTreeMap::new();
    let mut has_learned_gap_edges = false;
    let mut has_explicit_learned_divs = false;

    if let Some(scores) = edge_scores {
        for ls in &scores.link_scores {
            if !ls.probability.is_finite() || !(0.0..=1.0).contains(&ls.probability) {
                return Err(EngineError::InvalidInput(format!(
                    "TrackastraLinkScore probability must be finite and in [0, 1] (edge {} -> {})",
                    ls.source_id, ls.target_id
                )));
            }
            if let (Some(&(sf, si)), Some(&(tf, ti))) =
                (det_loc.get(&ls.source_id), det_loc.get(&ls.target_id))
            {
                let s_t = work_frames[sf][si].frame_t;
                let t_t = work_frames[tf][ti].frame_t;
                if t_t <= s_t {
                    return Err(EngineError::InvalidInput(format!(
                        "TrackastraLinkScore violates temporal causality ({}@{s_t} -> {}@{t_t})",
                        ls.source_id, ls.target_id
                    )));
                }
                if tf == sf + 1 && t_t == s_t + 1 {
                    if ls.probability >= params.min_link_score {
                        learned_links_step
                            .entry(sf)
                            .or_default()
                            .push((si, ti, ls.probability));
                    }
                } else if t_t - s_t <= params.max_gap_frames.saturating_add(1) {
                    has_learned_gap_edges = true;
                    if ls.probability >= params.min_link_score {
                        let slot = learned_links_gap
                            .entry((ls.source_id, ls.target_id))
                            .or_insert(0.0);
                        if ls.probability > *slot {
                            *slot = ls.probability;
                        }
                    }
                }
            }
        }
        for ds in &scores.division_scores {
            if !ds.probability.is_finite() || !(0.0..=1.0).contains(&ds.probability) {
                return Err(EngineError::InvalidInput(format!(
                    "TrackastraDivisionScore probability must be finite and in [0, 1] (parent {})",
                    ds.parent_id
                )));
            }
            if ds.daughter_ids[0] == ds.daughter_ids[1] {
                return Err(EngineError::InvalidInput(format!(
                    "TrackastraDivisionScore on parent {} has duplicate daughter id {}",
                    ds.parent_id, ds.daughter_ids[0]
                )));
            }
            if let (Some(&(pf, pi)), Some(&(f1, i1)), Some(&(f2, i2))) = (
                det_loc.get(&ds.parent_id),
                det_loc.get(&ds.daughter_ids[0]),
                det_loc.get(&ds.daughter_ids[1]),
            ) {
                let pt = work_frames[pf][pi].frame_t;
                let t1 = work_frames[f1][i1].frame_t;
                let t2 = work_frames[f2][i2].frame_t;
                if t1 <= pt || t2 <= pt || f1 != f2 {
                    return Err(EngineError::InvalidInput(format!(
                        "TrackastraDivisionScore violates temporal causality on parent {}",
                        ds.parent_id
                    )));
                }
                has_explicit_learned_divs = true;
                if f1 == pf + 1 && ds.probability >= params.min_division_score {
                    let (a, b) = if i1 < i2 { (i1, i2) } else { (i2, i1) };
                    learned_divs_step
                        .entry(pf)
                        .or_default()
                        .push((pi, a, b, ds.probability));
                }
            }
        }
    }

    // Stage 1: Frame-to-frame division-aware assignment building tracklets & mitosis links.
    struct RawTracklet {
        detections: Vec<TrackDetection3D>,
        born_from_mitosis: bool,
        birth_parent_frame: Option<usize>,
        ended_in_mitosis: bool,
    }

    struct RawMitosis {
        parent_tl: usize,
        parent_frame: usize,
        daughter_tls: [usize; 2],
        division_score: f64,
        volume_asymmetry: f64,
    }

    let mut tracklets: Vec<RawTracklet> = Vec::new();
    let mut raw_mitoses: Vec<RawMitosis> = Vec::new();
    let mut prev_owners: Vec<usize> = Vec::new();

    for det in &work_frames[0] {
        let tid = tracklets.len();
        tracklets.push(RawTracklet {
            detections: vec![det.clone()],
            born_from_mitosis: false,
            birth_parent_frame: None,
            ended_in_mitosis: false,
        });
        prev_owners.push(tid);
    }

    for f_idx in 1..work_frames.len() {
        let prev = &work_frames[f_idx - 1];
        let curr = &work_frames[f_idx];

        let mut step_link_edges: Vec<(usize, usize, f64)> = Vec::new();
        let mut step_div_edges: Vec<DivCandidate> = Vec::new();

        if !prev.is_empty() && !curr.is_empty() {
            let dt_frames = curr[0].frame_t.saturating_sub(prev[0].frame_t);

            if edge_scores.is_some() {
                // Learned Trackastra mode.
                if let Some(ls_list) = learned_links_step.get(&(f_idx - 1)) {
                    for &(i, j, prob) in ls_list {
                        let rew = link_score_to_reward(prob, params.min_link_score);
                        if rew > 0.0 {
                            step_link_edges.push((i, j, rew));
                        }
                    }
                }
                if has_explicit_learned_divs {
                    if let Some(ds_list) = learned_divs_step.get(&(f_idx - 1)) {
                        for &(pi, r1, r2, prob) in ds_list {
                            let tl_idx = prev_owners[pi];
                            if let Some(bf) = tracklets[tl_idx].birth_parent_frame {
                                if prev[pi].frame_t.saturating_sub(bf)
                                    < params.min_cell_cycle_frames
                                {
                                    continue;
                                }
                            }
                            let rew = div_score_to_reward(prob, params.min_division_score);
                            if rew > 0.0 {
                                step_div_edges.push(DivCandidate {
                                    li: pi,
                                    rj1: r1,
                                    rj2: r2,
                                    reward: rew,
                                    div_score: prob,
                                    vol_asym: volume_asymmetry_between(&curr[r1], &curr[r2]),
                                });
                            }
                        }
                    }
                } else if let Some(ls_list) = learned_links_step.get(&(f_idx - 1)) {
                    // Implicit Trackastra division synthesis from paired high-probability links.
                    let mut by_parent: BTreeMap<usize, Vec<(usize, f64)>> = BTreeMap::new();
                    for &(i, j, prob) in ls_list {
                        if prob >= params.min_division_score {
                            by_parent.entry(i).or_default().push((j, prob));
                        }
                    }
                    for (pi, mut targets) in by_parent {
                        let tl_idx = prev_owners[pi];
                        if let Some(bf) = tracklets[tl_idx].birth_parent_frame {
                            if prev[pi].frame_t.saturating_sub(bf) < params.min_cell_cycle_frames {
                                continue;
                            }
                        }
                        targets.sort_by_key(|&(j, _)| j);
                        for a in 0..targets.len() {
                            for b in (a + 1)..targets.len() {
                                let (r1, p1) = targets[a];
                                let (r2, p2) = targets[b];
                                let has_vol = prev[pi].volume_um3 > 1e-12
                                    && curr[r1].volume_um3 > 1e-12
                                    && curr[r2].volume_um3 > 1e-12;
                                if has_vol {
                                    let v_sum = curr[r1].volume_um3 + curr[r2].volume_um3;
                                    let verr = det_fabs(v_sum / prev[pi].volume_um3 - 1.0);
                                    if verr > params.max_division_volume_error {
                                        continue;
                                    }
                                }
                                let prob = det_sqrt(p1 * p2);
                                let rew = div_score_to_reward(prob, params.min_division_score);
                                if rew > 0.0 {
                                    step_div_edges.push(DivCandidate {
                                        li: pi,
                                        rj1: r1,
                                        rj2: r2,
                                        reward: rew,
                                        div_score: prob,
                                        vol_asym: volume_asymmetry_between(&curr[r1], &curr[r2]),
                                    });
                                }
                            }
                        }
                    }
                }
            } else {
                // Deterministic biophysical cost model (with constant-velocity prediction for
                // established tracklets to avoid identity swaps when migrating cells cross).
                for (i, p) in prev.iter().enumerate() {
                    let tl_dets = &tracklets[prev_owners[i]].detections;
                    let vel_opt = if tl_dets.len() >= 2 {
                        let a = &tl_dets[tl_dets.len() - 2];
                        let b = &tl_dets[tl_dets.len() - 1];
                        let dtf = b.frame_t.saturating_sub(a.frame_t) as f64;
                        if dtf > 0.0 {
                            Some([
                                (b.x_um - a.x_um) / dtf,
                                (b.y_um - a.y_um) / dtf,
                                (b.z_um - a.z_um) / dtf,
                            ])
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let mut near_daughters: Vec<usize> = Vec::new();
                    for (j, c) in curr.iter().enumerate() {
                        if let Some(score) =
                            biophysical_link_score_with_velocity(p, c, dt_frames, params, vel_opt)
                        {
                            let rew = link_score_to_reward(score, params.min_link_score);
                            if rew > 0.0 {
                                step_link_edges.push((i, j, rew));
                            }
                        }
                        if dt_frames <= params.max_division_gap_frames.saturating_add(1)
                            && dist3(det_pos(p), det_pos(c)) <= params.max_division_distance_um
                        {
                            near_daughters.push(j);
                        }
                    }

                    // Candidate mitosis hyper-edges for parent `i`.
                    let tl_idx = prev_owners[i];
                    let can_divide = match tracklets[tl_idx].birth_parent_frame {
                        Some(bf) => p.frame_t.saturating_sub(bf) >= params.min_cell_cycle_frames,
                        None => true,
                    };
                    if can_divide && near_daughters.len() >= 2 {
                        for a in 0..near_daughters.len() {
                            for b in (a + 1)..near_daughters.len() {
                                let r1 = near_daughters[a];
                                let r2 = near_daughters[b];
                                if let Some((div_score, vol_asym)) =
                                    biophysical_division_score(p, &curr[r1], &curr[r2], params)
                                {
                                    let rew =
                                        div_score_to_reward(div_score, params.min_division_score);
                                    if rew > 0.0 {
                                        step_div_edges.push(DivCandidate {
                                            li: i,
                                            rj1: r1,
                                            rj2: r2,
                                            reward: rew,
                                            div_score,
                                            vol_asym,
                                        });
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let sol = solve_division_aware_frame_step(
            prev.len(),
            curr.len(),
            &step_link_edges,
            &step_div_edges,
        );

        let mut curr_owners: Vec<Option<usize>> = vec![None; curr.len()];

        // Apply 1-to-1 continuations.
        for (i, j) in sol.links {
            let tid = prev_owners[i];
            tracklets[tid].detections.push(curr[j].clone());
            curr_owners[j] = Some(tid);
        }

        // Apply 1-to-2 mitosis events.
        for (i, r1, r2, div_score, vol_asym) in sol.divisions {
            let parent_tl = prev_owners[i];
            let parent_frame = prev[i].frame_t;
            tracklets[parent_tl].ended_in_mitosis = true;

            let d1_tl = tracklets.len();
            tracklets.push(RawTracklet {
                detections: vec![curr[r1].clone()],
                born_from_mitosis: true,
                birth_parent_frame: Some(parent_frame),
                ended_in_mitosis: false,
            });
            let d2_tl = tracklets.len();
            tracklets.push(RawTracklet {
                detections: vec![curr[r2].clone()],
                born_from_mitosis: true,
                birth_parent_frame: Some(parent_frame),
                ended_in_mitosis: false,
            });

            curr_owners[r1] = Some(d1_tl);
            curr_owners[r2] = Some(d2_tl);
            raw_mitoses.push(RawMitosis {
                parent_tl,
                parent_frame,
                daughter_tls: [d1_tl, d2_tl],
                division_score: div_score,
                volume_asymmetry: vol_asym,
            });
        }

        // Any remaining unmatched detections start new tracklets.
        let mut next_prev_owners = Vec::with_capacity(curr.len());
        for (j, det) in curr.iter().enumerate() {
            let tid = match curr_owners[j] {
                Some(existing) => existing,
                None => {
                    let new_id = tracklets.len();
                    tracklets.push(RawTracklet {
                        detections: vec![det.clone()],
                        born_from_mitosis: false,
                        birth_parent_frame: None,
                        ended_in_mitosis: false,
                    });
                    new_id
                }
            };
            next_prev_owners.push(tid);
        }
        prev_owners = next_prev_owners;
    }

    // Stage 2: Multi-frame occlusion gap closing between non-dividing ends and non-daughter starts.
    let n_tl = tracklets.len();
    let mut tl_remap: Vec<usize> = (0..n_tl).collect();
    if params.max_gap_frames > 0 && n_tl > 1 {
        let max_dt = params.max_gap_frames.saturating_add(1);
        let mut gap_edges: Vec<(usize, usize, f64)> = Vec::new();
        for (i, ti) in tracklets.iter().enumerate() {
            if ti.ended_in_mitosis || ti.detections.is_empty() {
                continue;
            }
            let end_det = ti.detections.last().unwrap();
            for (j, tj) in tracklets.iter().enumerate() {
                if i == j || tj.born_from_mitosis || tj.detections.is_empty() {
                    continue;
                }
                let start_det = tj.detections.first().unwrap();
                if start_det.frame_t > end_det.frame_t + 1
                    && start_det.frame_t - end_det.frame_t <= max_dt
                {
                    let dt = start_det.frame_t - end_det.frame_t;
                    let score_opt = if edge_scores.is_some() && has_learned_gap_edges {
                        learned_links_gap.get(&(end_det.id, start_det.id)).copied()
                    } else {
                        biophysical_link_score(end_det, start_det, dt, params)
                    };
                    if let Some(score) = score_opt {
                        let rew = link_score_to_reward(score, params.min_link_score);
                        if rew > 0.0 {
                            gap_edges.push((i, j, rew));
                        }
                    }
                }
            }
        }

        if !gap_edges.is_empty() {
            let ul = vec![false; n_tl];
            let ur = vec![false; n_tl];
            let (_, gap_pairs) = solve_max_weight_bipartite(n_tl, n_tl, &gap_edges, &ul, &ur);
            let mut next_link: Vec<Option<usize>> = vec![None; n_tl];
            let mut has_prev = vec![false; n_tl];
            for (i, j) in gap_pairs {
                next_link[i] = Some(j);
                has_prev[j] = true;
            }

            let mut merged_tracklets: Vec<RawTracklet> = Vec::new();
            for start in 0..n_tl {
                if has_prev[start] {
                    continue;
                }
                let new_idx = merged_tracklets.len();
                let mut chain_dets = Vec::new();
                let born_from_mitosis = tracklets[start].born_from_mitosis;
                let birth_parent_frame = tracklets[start].birth_parent_frame;
                let mut ended_in_mitosis = false;
                let mut cur = Some(start);
                let mut visited = 0usize;
                while let Some(idx) = cur {
                    if visited >= n_tl {
                        break;
                    }
                    visited += 1;
                    tl_remap[idx] = new_idx;
                    chain_dets.extend(tracklets[idx].detections.iter().cloned());
                    ended_in_mitosis = tracklets[idx].ended_in_mitosis;
                    cur = next_link[idx];
                }
                merged_tracklets.push(RawTracklet {
                    detections: chain_dets,
                    born_from_mitosis,
                    birth_parent_frame,
                    ended_in_mitosis,
                });
            }
            tracklets = merged_tracklets;
            for m in &mut raw_mitoses {
                m.parent_tl = tl_remap[m.parent_tl];
                m.daughter_tls[0] = tl_remap[m.daughter_tls[0]];
                m.daughter_tls[1] = tl_remap[m.daughter_tls[1]];
            }
        }
    }

    // Stage 3: Filter isolated short fragments, sort canonically, and assign 1-based track IDs.
    let mut lineage_participant = BTreeSet::new();
    for m in &raw_mitoses {
        lineage_participant.insert(m.parent_tl);
        lineage_participant.insert(m.daughter_tls[0]);
        lineage_participant.insert(m.daughter_tls[1]);
    }
    let min_len = params.min_track_length.max(1);
    let mut kept_indices: Vec<usize> = (0..tracklets.len())
        .filter(|&idx| {
            !tracklets[idx].detections.is_empty()
                && (tracklets[idx].detections.len() >= min_len
                    || lineage_participant.contains(&idx))
        })
        .collect();

    kept_indices.sort_by_key(|&idx| {
        let first = tracklets[idx].detections.first().unwrap();
        (first.frame_t, first.id)
    });

    let mut old_to_canonical: BTreeMap<usize, u32> = BTreeMap::new();
    let mut canonical_tracks: BTreeMap<u32, Vec<TrackDetection3D>> = BTreeMap::new();
    for (pos, &old_idx) in kept_indices.iter().enumerate() {
        let tid = (pos + 1) as u32;
        old_to_canonical.insert(old_idx, tid);
        canonical_tracks.insert(tid, tracklets[old_idx].detections.clone());
    }

    let mut canonical_mitoses = Vec::new();
    for m in raw_mitoses {
        if let (Some(&pt), Some(&d1), Some(&d2)) = (
            old_to_canonical.get(&m.parent_tl),
            old_to_canonical.get(&m.daughter_tls[0]),
            old_to_canonical.get(&m.daughter_tls[1]),
        ) {
            let mut daughters = [d1, d2];
            daughters.sort_unstable();
            canonical_mitoses.push(MitosisEvent {
                parent_track_id: pt,
                parent_frame: m.parent_frame,
                daughter_track_ids: daughters,
                division_score: m.division_score,
                volume_asymmetry: m.volume_asymmetry,
            });
        }
    }

    rebuild_lineage_forest(
        canonical_tracks,
        canonical_mitoses,
        work_frames.len(),
        params.dt_hours,
        drift_result,
    )
}

/// Deterministically apply an interactive proofreading edit (`CutTrack`, `JoinTracks`,
/// `ReparentMitosis`, `DeleteTrack`) to a [`LineageForest`], returning the updated canonical
/// forest alongside a structured [`LineageAuditDelta`].
pub fn apply_lineage_edit(
    forest: &LineageForest,
    edit: &LineageEdit,
) -> EngineResult<LineageEditResult> {
    let mut raw_tracks: BTreeMap<u32, Vec<TrackDetection3D>> = forest
        .tracks
        .iter()
        .map(|t| (t.track_id, t.detections.clone()))
        .collect();
    let mut mitoses: Vec<MitosisEvent> = forest.mitosis_events.clone();
    let mitoses_before = forest.mitosis_events.clone();
    let track_count_before = forest.tracks.len();
    let mitosis_count_before = forest.mitosis_events.len();

    let mut added_track_ids = Vec::new();
    let mut removed_track_ids = Vec::new();
    let mut modified_track_ids = Vec::new();
    let operation: String;

    match edit {
        LineageEdit::CutTrack {
            track_id,
            split_frame,
        } => {
            operation = "CutTrack".to_string();
            let dets = raw_tracks.get(track_id).ok_or_else(|| {
                EngineError::InvalidInput(format!("CutTrack: track {track_id} not found"))
            })?;
            let mut prefix = Vec::new();
            let mut suffix = Vec::new();
            for d in dets {
                if d.frame_t < *split_frame {
                    prefix.push(d.clone());
                } else {
                    suffix.push(d.clone());
                }
            }
            if prefix.is_empty() || suffix.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "CutTrack: split_frame {split_frame} does not split track {track_id} into two non-empty segments"
                )));
            }
            let new_track_id = raw_tracks.keys().next_back().copied().unwrap_or(0) + 1;
            raw_tracks.insert(*track_id, prefix);
            raw_tracks.insert(new_track_id, suffix);

            // Suffix inherits any outgoing mitosis of `track_id`.
            for m in &mut mitoses {
                if m.parent_track_id == *track_id {
                    m.parent_track_id = new_track_id;
                }
            }
            added_track_ids.push(new_track_id);
            modified_track_ids.push(*track_id);
        }
        LineageEdit::JoinTracks {
            first_track_id,
            second_track_id,
        } => {
            operation = "JoinTracks".to_string();
            if first_track_id == second_track_id {
                return Err(EngineError::InvalidInput(
                    "JoinTracks: cannot join a track to itself".into(),
                ));
            }
            let first = raw_tracks.get(first_track_id).ok_or_else(|| {
                EngineError::InvalidInput(format!("JoinTracks: track {first_track_id} not found"))
            })?;
            let second = raw_tracks.get(second_track_id).ok_or_else(|| {
                EngineError::InvalidInput(format!("JoinTracks: track {second_track_id} not found"))
            })?;
            let first_end = first.last().unwrap().frame_t;
            let second_start = second.first().unwrap().frame_t;
            if first_end >= second_start {
                return Err(EngineError::InvalidInput(format!(
                    "JoinTracks: tracks {first_track_id} (end {first_end}) and {second_track_id} (start {second_start}) overlap or are out of temporal order"
                )));
            }
            if mitoses.iter().any(|m| m.parent_track_id == *first_track_id) {
                return Err(EngineError::InvalidInput(format!(
                    "JoinTracks: first track {first_track_id} already ends in a mitosis event"
                )));
            }
            if mitoses
                .iter()
                .any(|m| m.daughter_track_ids.contains(second_track_id))
            {
                return Err(EngineError::InvalidInput(format!(
                    "JoinTracks: second track {second_track_id} is already a daughter of a mitosis event"
                )));
            }

            let mut combined = first.clone();
            combined.extend(second.iter().cloned());
            raw_tracks.insert(*first_track_id, combined);
            raw_tracks.remove(second_track_id);

            // `first_track_id` inherits any outgoing mitosis of `second_track_id`.
            for m in &mut mitoses {
                if m.parent_track_id == *second_track_id {
                    m.parent_track_id = *first_track_id;
                }
            }
            removed_track_ids.push(*second_track_id);
            modified_track_ids.push(*first_track_id);
        }
        LineageEdit::ReparentMitosis {
            new_parent_track_id,
            daughter_track_ids,
            division_score,
        } => {
            operation = "ReparentMitosis".to_string();
            let mut daughters = *daughter_track_ids;
            daughters.sort_unstable();
            let [d1, d2] = daughters;
            if d1 == d2 || *new_parent_track_id == d1 || *new_parent_track_id == d2 {
                return Err(EngineError::InvalidInput(
                    "ReparentMitosis: parent and both daughters must be distinct track IDs".into(),
                ));
            }
            let parent_dets = raw_tracks.get(new_parent_track_id).ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "ReparentMitosis: parent track {new_parent_track_id} not found"
                ))
            })?;
            let d1_dets = raw_tracks.get(&d1).ok_or_else(|| {
                EngineError::InvalidInput(format!("ReparentMitosis: daughter track {d1} not found"))
            })?;
            let d2_dets = raw_tracks.get(&d2).ok_or_else(|| {
                EngineError::InvalidInput(format!("ReparentMitosis: daughter track {d2} not found"))
            })?;

            let p_last = parent_dets.last().unwrap();
            let d1_first = d1_dets.first().unwrap();
            let d2_first = d2_dets.first().unwrap();
            if p_last.frame_t >= d1_first.frame_t || p_last.frame_t >= d2_first.frame_t {
                return Err(EngineError::InvalidInput(format!(
                    "ReparentMitosis: temporal causality violated (parent ends at {}, daughters start at {} and {})",
                    p_last.frame_t, d1_first.frame_t, d2_first.frame_t
                )));
            }

            let score = match division_score {
                Some(s) => {
                    if !s.is_finite() || !(0.0..=1.0).contains(s) {
                        return Err(EngineError::InvalidInput(
                            "ReparentMitosis: division_score must be finite and in [0, 1]".into(),
                        ));
                    }
                    *s
                }
                None => {
                    let vol_asym = volume_asymmetry_between(d1_first, d2_first);
                    let p_pos = det_pos(p_last);
                    let mid = [
                        0.5 * (d1_first.x_um + d2_first.x_um),
                        0.5 * (d1_first.y_um + d2_first.y_um),
                        0.5 * (d1_first.z_um + d2_first.z_um),
                    ];
                    let dm = dist3(p_pos, mid);
                    let d_scale = 25.0;
                    let energy = (dm / d_scale) * (dm / d_scale) + 0.5 * vol_asym * vol_asym;
                    det_exp(-energy).clamp(0.0, 1.0)
                }
            };

            // Remove any prior mitosis involving the new parent or either daughter.
            let mut touched_parents = BTreeSet::new();
            mitoses.retain(|m| {
                let conflict = m.parent_track_id == *new_parent_track_id
                    || m.daughter_track_ids.contains(&d1)
                    || m.daughter_track_ids.contains(&d2);
                if conflict {
                    touched_parents.insert(m.parent_track_id);
                }
                !conflict
            });

            mitoses.push(MitosisEvent {
                parent_track_id: *new_parent_track_id,
                parent_frame: p_last.frame_t,
                daughter_track_ids: daughters,
                division_score: score,
                volume_asymmetry: volume_asymmetry_between(d1_first, d2_first),
            });

            touched_parents.insert(*new_parent_track_id);
            touched_parents.insert(d1);
            touched_parents.insert(d2);
            modified_track_ids.extend(touched_parents);
        }
        LineageEdit::DeleteTrack {
            track_id,
            cascade_descendants,
        } => {
            operation = "DeleteTrack".to_string();
            if !raw_tracks.contains_key(track_id) {
                return Err(EngineError::InvalidInput(format!(
                    "DeleteTrack: track {track_id} not found"
                )));
            }
            let mut to_remove = BTreeSet::new();
            to_remove.insert(*track_id);
            if *cascade_descendants {
                let mut stack = vec![*track_id];
                while let Some(cur) = stack.pop() {
                    for m in &mitoses {
                        if m.parent_track_id == cur {
                            for &d in &m.daughter_track_ids {
                                if to_remove.insert(d) {
                                    stack.push(d);
                                }
                            }
                        }
                    }
                }
            }

            let mut modified_set = BTreeSet::new();
            mitoses.retain(|m| {
                let affected = to_remove.contains(&m.parent_track_id)
                    || to_remove.contains(&m.daughter_track_ids[0])
                    || to_remove.contains(&m.daughter_track_ids[1]);
                if affected {
                    if !to_remove.contains(&m.parent_track_id) {
                        modified_set.insert(m.parent_track_id);
                    }
                    for &d in &m.daughter_track_ids {
                        if !to_remove.contains(&d) {
                            modified_set.insert(d);
                        }
                    }
                }
                !affected
            });

            for &tid in &to_remove {
                raw_tracks.remove(&tid);
                removed_track_ids.push(tid);
            }
            modified_track_ids.extend(modified_set);
        }
    }

    let updated = rebuild_lineage_forest(
        raw_tracks,
        mitoses,
        forest.frame_count,
        forest.dt_hours,
        forest.drift_correction.clone(),
    )?;

    let added_mitoses: Vec<MitosisEvent> = updated
        .mitosis_events
        .iter()
        .filter(|m| !mitoses_before.contains(m))
        .cloned()
        .collect();
    let removed_mitoses: Vec<MitosisEvent> = mitoses_before
        .iter()
        .filter(|m| !updated.mitosis_events.contains(m))
        .cloned()
        .collect();

    added_track_ids.sort_unstable();
    added_track_ids.dedup();
    removed_track_ids.sort_unstable();
    removed_track_ids.dedup();
    modified_track_ids.sort_unstable();
    modified_track_ids.dedup();

    let delta = LineageAuditDelta {
        operation,
        added_track_ids,
        removed_track_ids,
        modified_track_ids,
        added_mitoses,
        removed_mitoses,
        track_count_before,
        track_count_after: updated.tracks.len(),
        mitosis_count_before,
        mitosis_count_after: updated.mitosis_events.len(),
    };

    Ok(LineageEditResult {
        forest: updated,
        delta,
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

    fn make_det_3d(
        id: u64,
        frame_t: usize,
        pos: [f64; 3],
        volume_um3: f64,
        intensities: &[(&str, f64)],
        embedding: &[f32],
    ) -> TrackDetection3D {
        let mut mean_intensities = BTreeMap::new();
        for &(k, v) in intensities {
            mean_intensities.insert(k.to_string(), v);
        }
        TrackDetection3D {
            id,
            frame_t,
            x_um: pos[0],
            y_um: pos[1],
            z_um: pos[2],
            volume_um3,
            mean_intensities,
            embedding: embedding.to_vec(),
        }
    }

    #[test]
    fn test_4d_dividing_colony_drift_occlusion_kinetics_and_proofreading() {
        use crate::math::det_sin;

        // Synthetic 3D+T dividing colony over 20 frames (dt = 0.5 h):
        //   - Gen 0: Founder F (t=0..=5), divides at t=5 -> 6 into D1, D2
        //   - Gen 1: D1 (t=6..=12, OCCLUDED at t=9!) & D2 (t=6..=12), both divide at t=12 -> 13
        //            Exact inter-mitotic duration = 12 - 5 = 7 frames = 3.5 hours
        //   - Gen 2: G1a, G1b (from D1) and G2a, G2b (from D2) over t=13..=19
        //   - Nonlinear 3D stage drift (~43 um total across 20 frames) added to every detection.
        let n_frames = 20usize;
        let dt_hours = 0.5_f64;
        let mut frames: Vec<Vec<TrackDetection3D>> = vec![Vec::new(); n_frames];
        let mut next_det_id = 100u64;

        // Ground-truth detection ID sets per true biological track.
        let mut gt_ids: BTreeMap<&str, BTreeSet<u64>> = BTreeMap::new();
        let drift_at = |t: usize| -> [f64; 3] {
            let tf = t as f64;
            [1.8 * tf + 0.4 * det_sin(0.35 * tf), -1.2 * tf, 0.7 * tf]
        };
        let add_drift = |p: [f64; 3], t: usize| -> [f64; 3] {
            let d = drift_at(t);
            [p[0] + d[0], p[1] + d[1], p[2] + d[2]]
        };

        // Founder F: t=0..=5
        for (t, frame) in frames.iter_mut().enumerate().take(6) {
            let tf = t as f64;
            let pos = add_drift([50.0, 50.0, 20.0], t);
            let vol = 650.0 + 70.0 * tf; // grows 650 -> 1000 um^3
            let id = next_det_id;
            next_det_id += 1;
            gt_ids.entry("F").or_default().insert(id);
            frame.push(make_det_3d(
                id,
                t,
                pos,
                vol,
                &[
                    ("fucci_red", 200.0 - 25.0 * tf),
                    ("fucci_green", 40.0 + 35.0 * tf),
                    ("calcium", 100.0),
                ],
                &[0.8, 0.5, 0.2, 0.1],
            ));
        }

        // Gen 1: D1 (left, occluded at t=9!) and D2 (right), t=6..=12
        for (t, frame) in frames.iter_mut().enumerate().take(13).skip(6) {
            let age = (t - 6) as f64; // 0..=6
            let vol = 500.0 + (500.0 / 6.0) * age; // 500 -> 1000 um^3
            let fucci_red = 220.0 - 30.0 * age; // drops 220 -> 40
            let fucci_green = 40.0 + 35.0 * age; // rises 40 -> 250 (crosses around age=3, t=9)

            // D1 moves slowly (-0.6 um/frame in x) and is occluded at t=9!
            if t != 9 {
                let pos_d1 = add_drift([47.0 - 0.6 * age, 50.0, 21.0 + 0.2 * age], t);
                let id = next_det_id;
                next_det_id += 1;
                gt_ids.entry("D1").or_default().insert(id);
                frame.push(make_det_3d(
                    id,
                    t,
                    pos_d1,
                    vol,
                    &[
                        ("fucci_red", fucci_red),
                        ("fucci_green", fucci_green),
                        ("calcium", 100.0),
                    ],
                    &[0.82, 0.48, 0.22, 0.10],
                ));
            }

            // D2 moves slowly (+0.6 um/frame in x), full visibility t=6..=12
            let pos_d2 = add_drift([53.0 + 0.6 * age, 50.0, 19.0 - 0.2 * age], t);
            let id = next_det_id;
            next_det_id += 1;
            gt_ids.entry("D2").or_default().insert(id);
            frame.push(make_det_3d(
                id,
                t,
                pos_d2,
                vol,
                &[
                    ("fucci_red", fucci_red),
                    ("fucci_green", fucci_green),
                    ("nfkb_nuc", 50.0 + 25.0 * age),
                    ("nfkb_cyto", 160.0 - 15.0 * age),
                    ("calcium", 100.0),
                ],
                &[0.78, 0.52, 0.18, 0.12],
            ));
        }

        // Gen 2: G1a, G1b from D1@(43.4, 50.0, 22.2) and G2a, G2b from D2@(56.6, 50.0, 17.8)
        let d1_end = [43.4, 50.0, 22.2];
        let d2_end = [56.6, 50.0, 17.8];
        type Gen2Spec = (&'static str, [f64; 3], f64, [f32; 4], f64);
        for (t, frame) in frames.iter_mut().enumerate().take(n_frames).skip(13) {
            let age = (t - 13) as f64;
            let vol_a = 505.0 + 35.0 * age;
            let vol_b = 495.0 + 35.0 * age;

            let specs: [Gen2Spec; 4] = [
                (
                    "G1a",
                    [
                        d1_end[0] - 0.3 * age,
                        d1_end[1] - 2.6 - 0.3 * age,
                        d1_end[2] + 0.5,
                    ],
                    vol_a,
                    [0.83, 0.47, 0.23, 0.10],
                    100.0,
                ),
                (
                    "G1b",
                    [
                        d1_end[0] - 0.3 * age,
                        d1_end[1] + 2.6 + 0.3 * age,
                        d1_end[2] - 0.5,
                    ],
                    vol_b,
                    [0.81, 0.49, 0.21, 0.11],
                    100.0,
                ),
                (
                    "G2a",
                    [
                        d2_end[0] + 0.3 * age,
                        d2_end[1] - 2.6 - 0.3 * age,
                        d2_end[2] + 0.5,
                    ],
                    vol_a,
                    [0.79, 0.51, 0.19, 0.12],
                    if t == 16 { 280.0 } else { 100.0 }, // sharp calcium spike at t=16!
                ),
                (
                    "G2b",
                    [
                        d2_end[0] + 0.3 * age,
                        d2_end[1] + 2.6 + 0.3 * age,
                        d2_end[2] - 0.5,
                    ],
                    vol_b,
                    [0.77, 0.53, 0.17, 0.13],
                    100.0,
                ),
            ];
            for (label, base_pos, vol, emb, ca) in specs {
                let id = next_det_id;
                next_det_id += 1;
                gt_ids.entry(label).or_default().insert(id);
                frame.push(make_det_3d(
                    id,
                    t,
                    add_drift(base_pos, t),
                    vol,
                    &[
                        ("fucci_red", 210.0 - 20.0 * age),
                        ("fucci_green", 45.0 + 25.0 * age),
                        ("calcium", ca),
                    ],
                    &emb,
                ));
            }
        }

        // 1) Verify standalone 3D drift correction accuracy across all 20 frames.
        let drift_res = estimate_and_correct_drift_3d(&frames).unwrap();
        assert_eq!(drift_res.frame_drifts_um.len(), n_frames);
        let true_final_drift = drift_at(n_frames - 1);
        let est_final_drift = drift_res.frame_drifts_um[n_frames - 1];
        let drift_err = dist3(true_final_drift, est_final_drift);
        assert!(
            drift_err < 1.0,
            "3D stage drift recovery error too large: {drift_err:.3} um (true={true_final_drift:?}, est={est_final_drift:?})"
        );
        assert!(drift_res.total_drift_magnitude_um > 35.0);

        // 2) Run full 4D division-aware lineage tracking with integrated drift correction.
        let params = LineageTrackingParams {
            max_link_distance_um: 10.0,
            max_division_distance_um: 12.0,
            max_gap_frames: 2,
            dt_hours,
            min_track_length: 2,
            apply_drift_correction: true,
            min_cell_cycle_frames: 3,
            ..LineageTrackingParams::default()
        };
        let forest = link_lineage_4d(&frames, &params, None).unwrap();

        assert_eq!(
            forest.tracks.len(),
            7,
            "expected 1 founder + 2 daughters + 4 granddaughters"
        );
        assert_eq!(
            forest.mitosis_events.len(),
            3,
            "expected exactly 3 mitosis events"
        );
        assert_eq!(
            forest.trees.len(),
            1,
            "expected 1 connected phylogenetic tree"
        );
        assert_eq!(forest.max_generation, 2);
        assert_eq!(forest.trees[0].mitosis_count, 3);
        assert_eq!(forest.trees[0].leaf_count, 4);

        // Map recovered tracks back to ground-truth biological labels by detection ID set.
        let mut label_to_tid: BTreeMap<&str, u32> = BTreeMap::new();
        for tr in &forest.tracks {
            let det_set: BTreeSet<u64> = tr.detections.iter().map(|d| d.id).collect();
            let matched = gt_ids
                .iter()
                .find(|(_, ids)| **ids == det_set)
                .map(|(&lbl, _)| lbl)
                .unwrap_or_else(|| {
                    panic!(
                        "recovered track {} detection set {:?} did not match any ground-truth cell",
                        tr.track_id, det_set
                    )
                });
            label_to_tid.insert(matched, tr.track_id);
        }
        assert_eq!(
            label_to_tid.len(),
            7,
            "every ground-truth cell (including occluded D1) must match 1-to-1"
        );

        // Verify 100% mitosis Precision, Recall, and F1 against ground truth.
        let expected_mitoses: BTreeSet<(u32, usize, [u32; 2])> = [
            ("F", 5usize, ["D1", "D2"]),
            ("D1", 12usize, ["G1a", "G1b"]),
            ("D2", 12usize, ["G2a", "G2b"]),
        ]
        .iter()
        .map(|&(p, pf, [a, b])| {
            let mut ds = [label_to_tid[a], label_to_tid[b]];
            ds.sort_unstable();
            (label_to_tid[p], pf, ds)
        })
        .collect();
        let predicted_mitoses: BTreeSet<(u32, usize, [u32; 2])> = forest
            .mitosis_events
            .iter()
            .map(|m| (m.parent_track_id, m.parent_frame, m.daughter_track_ids))
            .collect();
        let tp = expected_mitoses.intersection(&predicted_mitoses).count() as f64;
        let precision = tp / (predicted_mitoses.len() as f64);
        let recall = tp / (expected_mitoses.len() as f64);
        let f1 = 2.0 * precision * recall / (precision + recall);
        assert_eq!(f1, 1.0, "expected 100% mitosis F1, got {f1}");

        // Verify exact generations and exact inter-mitotic durations (7 frames = 3.5 hours).
        let track_by_id = |tid: u32| -> &LineageTrack {
            forest.tracks.iter().find(|t| t.track_id == tid).unwrap()
        };
        let f_tr = track_by_id(label_to_tid["F"]);
        let d1_tr = track_by_id(label_to_tid["D1"]);
        let d2_tr = track_by_id(label_to_tid["D2"]);
        let g2a_tr = track_by_id(label_to_tid["G2a"]);

        assert_eq!(f_tr.generation, 0);
        assert_eq!(f_tr.inter_mitotic_frames, None);
        assert_eq!(d1_tr.generation, 1);
        assert_eq!(
            d1_tr.detections.len(),
            6,
            "D1 has 1-frame occlusion gap at t=9"
        );
        assert_eq!(d1_tr.inter_mitotic_frames, Some(7));
        assert_eq!(d1_tr.inter_mitotic_time_hours, Some(3.5));
        assert_eq!(d2_tr.generation, 1);
        assert_eq!(d2_tr.inter_mitotic_frames, Some(7));
        assert_eq!(d2_tr.inter_mitotic_time_hours, Some(3.5));
        assert_eq!(forest.median_inter_mitotic_time_hours, Some(3.5));
        assert_eq!(g2a_tr.generation, 2);
        assert_eq!(g2a_tr.root_track_id, f_tr.track_id);
        assert!(!forest.ensemble_msd_curve.is_empty());
        assert!(!d2_tr.instantaneous_velocities_um_per_h.is_empty());

        // Verify synchronized fluorescence traces: FUCCI transition, translocation, calcium spike.
        let fucci_ratio = compute_channel_ratio_trace(d2_tr, "fucci_red", "fucci_green").unwrap();
        assert_eq!(fucci_ratio.frames.len(), 7);
        assert!(
            fucci_ratio.ratios[0] > 1.0,
            "G1 should start FUCCI red > green"
        );
        assert!(
            *fucci_ratio.ratios.last().unwrap() < 1.0,
            "G2 should end FUCCI red < green"
        );
        assert!(
            !fucci_ratio.transition_frames.is_empty(),
            "FUCCI red/green ratio must detect G1->S transition"
        );
        let transloc = compute_channel_ratio_trace(d2_tr, "nfkb_nuc", "nfkb_cyto").unwrap();
        assert!(*transloc.ratios.last().unwrap() > transloc.ratios[0] * 3.0);

        let ca_trace = g2a_tr.fluorescence_traces.get("calcium").unwrap();
        assert_eq!(ca_trace.peak_frames, vec![16]);
        let ca_peaks = detect_calcium_peaks(ca_trace, 2.5, 1);
        assert_eq!(ca_peaks.len(), 1);
        assert_eq!(ca_peaks[0].frame_t, 16);
        assert!((ca_peaks[0].delta_f_over_f0 - 1.8).abs() < 1e-6);

        // 3) Interactive proofreading round-trips: CutTrack -> JoinTracks restores exact forest.
        let d2_id = label_to_tid["D2"];
        let cut_res = apply_lineage_edit(
            &forest,
            &LineageEdit::CutTrack {
                track_id: d2_id,
                split_frame: 9,
            },
        )
        .unwrap();
        assert_eq!(cut_res.delta.operation, "CutTrack");
        assert_eq!(cut_res.delta.added_track_ids.len(), 1);
        assert_eq!(cut_res.forest.tracks.len(), 8);
        let new_tail_id = cut_res.delta.added_track_ids[0];
        let tail_tr = cut_res
            .forest
            .tracks
            .iter()
            .find(|t| t.track_id == new_tail_id)
            .unwrap();
        assert_eq!(tail_tr.start_frame, 9);
        assert_eq!(tail_tr.end_frame, 12);
        assert_eq!(
            tail_tr.daughter_track_ids.len(),
            2,
            "tail inherits outgoing mitosis"
        );

        let join_res = apply_lineage_edit(
            &cut_res.forest,
            &LineageEdit::JoinTracks {
                first_track_id: d2_id,
                second_track_id: new_tail_id,
            },
        )
        .unwrap();
        assert_eq!(join_res.delta.operation, "JoinTracks");
        assert_eq!(join_res.delta.removed_track_ids, vec![new_tail_id]);
        assert_eq!(
            join_res.forest, forest,
            "CutTrack followed by JoinTracks must round-trip to the exact original LineageForest"
        );

        // 4) ReparentMitosis round-trip: move [G2a, G2b] onto D1, then restore original mitoses.
        let d1_id = label_to_tid["D1"];
        let g1_pair = [label_to_tid["G1a"], label_to_tid["G1b"]];
        let g2_pair = [label_to_tid["G2a"], label_to_tid["G2b"]];
        let orig_d1_score = forest
            .mitosis_events
            .iter()
            .find(|m| m.parent_track_id == d1_id)
            .unwrap()
            .division_score;
        let orig_d2_score = forest
            .mitosis_events
            .iter()
            .find(|m| m.parent_track_id == d2_id)
            .unwrap()
            .division_score;

        let reparented = apply_lineage_edit(
            &forest,
            &LineageEdit::ReparentMitosis {
                new_parent_track_id: d1_id,
                daughter_track_ids: g2_pair,
                division_score: Some(0.91),
            },
        )
        .unwrap();
        assert_eq!(reparented.forest.mitosis_events.len(), 2);
        let restored_1 = apply_lineage_edit(
            &reparented.forest,
            &LineageEdit::ReparentMitosis {
                new_parent_track_id: d1_id,
                daughter_track_ids: g1_pair,
                division_score: Some(orig_d1_score),
            },
        )
        .unwrap();
        let restored_2 = apply_lineage_edit(
            &restored_1.forest,
            &LineageEdit::ReparentMitosis {
                new_parent_track_id: d2_id,
                daughter_track_ids: g2_pair,
                division_score: Some(orig_d2_score),
            },
        )
        .unwrap();
        assert_eq!(
            restored_2.forest, forest,
            "ReparentMitosis round-trip must restore exact original LineageForest"
        );

        // 5) DeleteTrack: non-cascading orphans daughters; cascading removes entire subtree.
        let del_non_cascade = apply_lineage_edit(
            &forest,
            &LineageEdit::DeleteTrack {
                track_id: d1_id,
                cascade_descendants: false,
            },
        )
        .unwrap();
        assert_eq!(del_non_cascade.forest.tracks.len(), 6);
        assert_eq!(del_non_cascade.delta.removed_track_ids, vec![d1_id]);
        for &gid in &g1_pair {
            let gtr = del_non_cascade
                .forest
                .tracks
                .iter()
                .find(|t| t.track_id == gid)
                .unwrap();
            assert_eq!(gtr.generation, 0, "orphaned daughter becomes gen-0 root");
            assert_eq!(gtr.parent_track_id, None);
        }

        let del_cascade = apply_lineage_edit(
            &forest,
            &LineageEdit::DeleteTrack {
                track_id: d1_id,
                cascade_descendants: true,
            },
        )
        .unwrap();
        assert_eq!(del_cascade.forest.tracks.len(), 4);
        assert_eq!(del_cascade.delta.removed_track_ids.len(), 3);
    }

    #[test]
    fn test_4d_trackastra_edge_scores_and_conflict_rejection() {
        // Frame 0: Parent A (id=1), Cell B (id=2)
        // Frame 1: Daughters A1 (id=10), A2 (id=11) from A; Cell B continues to B' (id=12)
        //          Also supply a conflicting merge edge B -> A2 and a spurious low-score split on B.
        // Frame 2: A1 continues (id=20), A2 is OCCLUDED at frame 2, B' continues (id=22)
        // Frame 3: A1 continues (id=30), A2 reappears via Trackastra gap edge 11->31 (id=31), B' continues (id=32)
        let frames = vec![
            vec![
                make_det_3d(1, 0, [0.0, 0.0, 0.0], 900.0, &[], &[]),
                make_det_3d(2, 0, [30.0, 0.0, 0.0], 850.0, &[], &[]),
            ],
            vec![
                make_det_3d(10, 1, [-2.0, 0.0, 0.0], 450.0, &[], &[]),
                make_det_3d(11, 1, [2.0, 0.0, 0.0], 450.0, &[], &[]),
                make_det_3d(12, 1, [31.0, 0.0, 0.0], 860.0, &[], &[]),
            ],
            vec![
                make_det_3d(20, 2, [-2.5, 0.0, 0.0], 480.0, &[], &[]),
                make_det_3d(22, 2, [32.0, 0.0, 0.0], 870.0, &[], &[]),
            ],
            vec![
                make_det_3d(30, 3, [-3.0, 0.0, 0.0], 510.0, &[], &[]),
                make_det_3d(31, 3, [3.0, 0.0, 0.0], 500.0, &[], &[]),
                make_det_3d(32, 3, [33.0, 0.0, 0.0], 880.0, &[], &[]),
            ],
        ];

        let scores = TrackastraEdgeScores {
            link_scores: vec![
                // A has continuation scores to A1, A2, but division score is higher
                TrackastraLinkScore {
                    source_id: 1,
                    target_id: 10,
                    probability: 0.72,
                },
                TrackastraLinkScore {
                    source_id: 1,
                    target_id: 11,
                    probability: 0.70,
                },
                // B strongly continues to B', weakly competes for A2 (must NOT cause merge!)
                TrackastraLinkScore {
                    source_id: 2,
                    target_id: 12,
                    probability: 0.96,
                },
                TrackastraLinkScore {
                    source_id: 2,
                    target_id: 11,
                    probability: 0.40,
                },
                // Frame 1 -> 2
                TrackastraLinkScore {
                    source_id: 10,
                    target_id: 20,
                    probability: 0.95,
                },
                TrackastraLinkScore {
                    source_id: 12,
                    target_id: 22,
                    probability: 0.97,
                },
                // Frame 2 -> 3
                TrackastraLinkScore {
                    source_id: 20,
                    target_id: 30,
                    probability: 0.95,
                },
                TrackastraLinkScore {
                    source_id: 22,
                    target_id: 32,
                    probability: 0.97,
                },
                // Learned 2-frame gap edge closing A2 (11 -> 31)
                TrackastraLinkScore {
                    source_id: 11,
                    target_id: 31,
                    probability: 0.89,
                },
            ],
            division_scores: vec![
                TrackastraDivisionScore {
                    parent_id: 1,
                    daughter_ids: [10, 11],
                    probability: 0.94,
                },
                // Spurious low-confidence split on B -> [11, 12] must be rejected
                TrackastraDivisionScore {
                    parent_id: 2,
                    daughter_ids: [11, 12],
                    probability: 0.30,
                },
            ],
        };

        let params = LineageTrackingParams {
            max_gap_frames: 2,
            min_track_length: 1,
            ..LineageTrackingParams::default()
        };
        let forest = link_lineage_4d(&frames, &params, Some(&scores)).unwrap();
        assert_eq!(forest.mitosis_events.len(), 1);
        assert_eq!(
            forest.tracks.len(),
            4,
            "A (parent), A1, A2 (gap-closed), and B"
        );
        assert_eq!(
            forest.trees.len(),
            2,
            "lineage tree A and independent track B"
        );

        // Confirm A2 was gap-closed across frame 2 (contains ids 11 and 31).
        let a2 = forest
            .tracks
            .iter()
            .find(|t| t.detections.iter().any(|d| d.id == 11))
            .unwrap();
        let a2_ids: Vec<u64> = a2.detections.iter().map(|d| d.id).collect();
        assert_eq!(a2_ids, vec![11, 31]);
        assert!(a2.parent_track_id.is_some());

        // Also confirm implicit Trackastra mode (link_scores only, empty division_scores).
        let implicit_scores = TrackastraEdgeScores {
            link_scores: vec![
                TrackastraLinkScore {
                    source_id: 1,
                    target_id: 10,
                    probability: 0.90,
                },
                TrackastraLinkScore {
                    source_id: 1,
                    target_id: 11,
                    probability: 0.88,
                },
                TrackastraLinkScore {
                    source_id: 2,
                    target_id: 12,
                    probability: 0.96,
                },
                TrackastraLinkScore {
                    source_id: 10,
                    target_id: 20,
                    probability: 0.95,
                },
                TrackastraLinkScore {
                    source_id: 12,
                    target_id: 22,
                    probability: 0.97,
                },
                TrackastraLinkScore {
                    source_id: 20,
                    target_id: 30,
                    probability: 0.95,
                },
                TrackastraLinkScore {
                    source_id: 22,
                    target_id: 32,
                    probability: 0.97,
                },
                TrackastraLinkScore {
                    source_id: 11,
                    target_id: 31,
                    probability: 0.89,
                },
            ],
            division_scores: Vec::new(),
        };
        let implicit_forest = link_lineage_4d(&frames, &params, Some(&implicit_scores)).unwrap();
        assert_eq!(implicit_forest.mitosis_events.len(), 1);
        assert_eq!(implicit_forest.tracks.len(), 4);
    }

    #[test]
    fn test_4d_rejects_spurious_splits_on_passing_cells_and_2dt_mode() {
        // Two non-dividing cells passing closely in 2D+T (z_um == 0.0) plus a third cell entering
        // at frame 3 near cell 1 with full adult volume (must NOT trigger a false mitosis!).
        let mut frames = Vec::new();
        let mut id = 1u64;
        for t in 0..8usize {
            let tf = t as f64;
            let mut dets = vec![
                make_det_3d(
                    id,
                    t,
                    [10.0 + 3.0 * tf, 20.0, 0.0],
                    800.0,
                    &[("gfp", 500.0)],
                    &[],
                ),
                make_det_3d(
                    id + 1,
                    t,
                    [22.0, 12.0 + 2.5 * tf, 0.0],
                    820.0,
                    &[("gfp", 480.0)],
                    &[],
                ),
            ];
            id += 2;
            if t >= 3 {
                // New full-size cell enters near cell 1's path
                dets.push(make_det_3d(
                    id,
                    t,
                    [10.0 + 3.0 * tf, 25.0 + 1.0 * (tf - 3.0), 0.0],
                    790.0,
                    &[("gfp", 510.0)],
                    &[],
                ));
                id += 1;
            }
            frames.push(dets);
        }
        let params = LineageTrackingParams {
            max_link_distance_um: 10.0,
            max_division_distance_um: 12.0,
            ..LineageTrackingParams::default()
        };
        let forest = link_lineage_4d(&frames, &params, None).unwrap();
        assert_eq!(
            forest.mitosis_events.len(),
            0,
            "passing cells and newly entering adult cell must produce 0 false mitoses"
        );
        assert_eq!(forest.tracks.len(), 3);
        assert_eq!(forest.max_generation, 0);
        for tr in &forest.tracks {
            assert!(tr.confinement_ratio > 0.99);
        }
    }

    #[test]
    fn test_4d_lineage_determinism_and_error_validation() {
        let frames = vec![
            vec![make_det_3d(
                1,
                0,
                [0.0, 0.0, 0.0],
                1000.0,
                &[("ch0", 100.0)],
                &[1.0, 0.0],
            )],
            vec![
                make_det_3d(
                    2,
                    1,
                    [-2.0, 0.0, 0.5],
                    500.0,
                    &[("ch0", 98.0)],
                    &[0.99, 0.05],
                ),
                make_det_3d(
                    3,
                    1,
                    [2.0, 0.0, -0.5],
                    500.0,
                    &[("ch0", 102.0)],
                    &[0.99, -0.05],
                ),
            ],
            vec![
                make_det_3d(
                    4,
                    2,
                    [-2.5, 0.0, 0.5],
                    530.0,
                    &[("ch0", 99.0)],
                    &[0.99, 0.05],
                ),
                make_det_3d(
                    5,
                    2,
                    [2.5, 0.0, -0.5],
                    530.0,
                    &[("ch0", 101.0)],
                    &[0.99, -0.05],
                ),
            ],
        ];
        let params = LineageTrackingParams {
            min_track_length: 1,
            apply_drift_correction: true,
            ..LineageTrackingParams::default()
        };
        let f1 = link_lineage_4d(&frames, &params, None).unwrap();
        let f2 = link_lineage_4d(&frames, &params, None).unwrap();
        assert_eq!(
            serde_json::to_string(&f1).unwrap(),
            serde_json::to_string(&f2).unwrap(),
            "0-bit deterministic serialization must match identically"
        );

        // Error checks: duplicate ID, non-finite coordinate, invalid Trackastra prob, invalid edits.
        let dup_frames = vec![vec![
            make_det_3d(1, 0, [0.0, 0.0, 0.0], 100.0, &[], &[]),
            make_det_3d(1, 0, [5.0, 0.0, 0.0], 100.0, &[], &[]),
        ]];
        assert!(link_lineage_4d(&dup_frames, &params, None).is_err());

        let nan_frames = vec![vec![make_det_3d(
            1,
            0,
            [f64::NAN, 0.0, 0.0],
            100.0,
            &[],
            &[],
        )]];
        assert!(estimate_and_correct_drift_3d(&nan_frames).is_err());

        let bad_scores = TrackastraEdgeScores {
            link_scores: vec![TrackastraLinkScore {
                source_id: 1,
                target_id: 2,
                probability: 1.5,
            }],
            division_scores: Vec::new(),
        };
        assert!(link_lineage_4d(&frames, &params, Some(&bad_scores)).is_err());

        // Invalid CutTrack (out-of-range split frame) & JoinTracks (already divided parent)
        assert!(apply_lineage_edit(
            &f1,
            &LineageEdit::CutTrack {
                track_id: 1,
                split_frame: 0,
            }
        )
        .is_err());
        assert!(apply_lineage_edit(
            &f1,
            &LineageEdit::JoinTracks {
                first_track_id: 1,
                second_track_id: 2,
            }
        )
        .is_err());
        assert!(apply_lineage_edit(
            &f1,
            &LineageEdit::ReparentMitosis {
                new_parent_track_id: 2,
                daughter_track_ids: [2, 3],
                division_score: None,
            }
        )
        .is_err());
        assert!(apply_lineage_edit(
            &f1,
            &LineageEdit::DeleteTrack {
                track_id: 999,
                cascade_descendants: false,
            }
        )
        .is_err());
    }
}
