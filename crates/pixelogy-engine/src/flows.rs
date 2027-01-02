//! Pure-Rust, zero-unsafe, 0-bit deterministic 2D & 3D Gradient-Flow Instance Decoder
//! (Cellpose 3 / Cellpose-SAM / Omnipose compatible).
//!
//! Implements:
//! - Exact iterative heat-diffusion ground-truth flow field generation in 2D (`compute_target_flows_2d`)
//!   and anisotropic 3D (`compute_target_flows_3d`), guaranteeing convergence to an interior medoid even
//!   for strongly non-convex, curved (banana/crescent), and elongated cells.
//! - Fast Euler and RK2 (midpoint) ODE particle integration with bilinear (2D) / trilinear (3D) or
//!   nearest-neighbor flow interpolation restricted to foreground pixels (`cellprob >= cellprob_threshold`).
//! - Deterministic convergence-histogram basin clustering (steepest-ascent plateau resolution plus
//!   morphological peak merging with 8-connected 2D and 6/26-connected 3D neighborhoods).
//! - Exact Cellpose-style flow-error auditing (`compute_flow_error_2d`, `compute_flow_error_3d`) to
//!   reject hallucinated, merged, or flow-inconsistent candidate masks.
//! - Min-size/min-volume filtering, interior hole filling, `max_instances` capping, canonical
//!   scanline-ordered instance ID assignment (top-to-bottom, left-to-right; front-to-back in 3D),
//!   and `libm` + `NeumaierSum` + `BTreeMap`/`BTreeSet` 0-bit native <-> `wasm32-unknown-unknown` parity.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_ceil, det_floor, det_hypot, det_round, NeumaierSum};
use crate::objects3d::{hash_u32_labels_sha256, Connectivity3d};

pub use crate::objects3d::Connectivity3d as FlowConnectivity3D;

// ---------------------------------------------------------------------------
// 1. Parameters & Public Output Types
// ---------------------------------------------------------------------------

/// Configuration for 2D and 3D gradient-flow instance decoding.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientFlowParams {
    /// Foreground probability or logit threshold (`cellprob >= cellprob_threshold`).
    ///
    /// Default is `0.0`, matching Cellpose 2/3/SAM logit outputs (`P >= 0.5`).
    /// When passing sigmoid probabilities in `[0, 1]`, set e.g. `0.5`.
    #[serde(default = "default_cellprob_threshold")]
    pub cellprob_threshold: f64,
    /// Maximum allowed mean squared L2 flow error (`mean(||f_pred - f_target||^2)`)
    /// per candidate instance. Instances exceeding this threshold are rejected.
    ///
    /// Default is `0.4` (canonical Cellpose default). Set to `0.0` to disable rejection
    /// while still computing and reporting `flow_mse` per instance.
    #[serde(default = "default_flow_error_threshold")]
    pub flow_error_threshold: f64,
    /// Base number of ODE integration steps (default `200`).
    #[serde(default = "default_n_iter")]
    pub n_iter: usize,
    /// Integration step size in xy-pixel units (default `1.0`).
    #[serde(default = "default_step_size")]
    pub step_size: f64,
    /// Use 2nd-order Runge-Kutta (midpoint) integration when `true` (default),
    /// or forward Euler integration when `false`.
    #[serde(default = "default_true")]
    pub use_rk2: bool,
    /// Minimum instance size in pixels (2D) or voxels (3D) (default `15`).
    #[serde(default = "default_min_size_px")]
    pub min_size_px: usize,
    /// Maximum number of retained instances (default `100_000`).
    /// When exceeded, the largest instances (breaking ties by higher `mean_cellprob`,
    /// then canonical scanline order) are retained and canonically relabeled `1..=K`.
    #[serde(default = "default_max_instances")]
    pub max_instances: usize,
    /// Physical Z-to-XY voxel spacing ratio `dz / dxy` for 3D flow integration and
    /// anisotropic 3D heat diffusion (default `1.0`, isotropic).
    #[serde(default = "default_anisotropy_z")]
    pub anisotropy_z: f64,
    /// Use bilinear (2D) / trilinear (3D) flow interpolation when `true` (default),
    /// or nearest-neighbor sampling when `false`.
    #[serde(default = "default_true")]
    pub interp_bilinear: bool,
    /// Optional expected cell diameter in xy pixels. When `Some(d)`, ensures at least
    /// `ceil(200.0 * d / 30.0)` integration iterations so large cells converge fully.
    #[serde(default)]
    pub diameter_px: Option<f64>,
    /// 3D neighborhood connectivity (`Six` or `TwentySix`) for 3D convergence-basin
    /// clustering (default `TwentySix`).
    #[serde(default)]
    pub connectivity_3d: Connectivity3d,
    /// Fill enclosed interior background holes per candidate instance (default `true`).
    #[serde(default = "default_true")]
    pub fill_holes: bool,
}

fn default_cellprob_threshold() -> f64 {
    0.0
}
fn default_flow_error_threshold() -> f64 {
    0.4
}
fn default_n_iter() -> usize {
    200
}
fn default_step_size() -> f64 {
    1.0
}
fn default_min_size_px() -> usize {
    15
}
fn default_max_instances() -> usize {
    100_000
}
fn default_anisotropy_z() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}

impl Default for GradientFlowParams {
    fn default() -> Self {
        Self {
            cellprob_threshold: default_cellprob_threshold(),
            flow_error_threshold: default_flow_error_threshold(),
            n_iter: default_n_iter(),
            step_size: default_step_size(),
            use_rk2: default_true(),
            min_size_px: default_min_size_px(),
            max_instances: default_max_instances(),
            anisotropy_z: default_anisotropy_z(),
            interp_bilinear: default_true(),
            diameter_px: None,
            connectivity_3d: Connectivity3d::TwentySix,
            fill_holes: default_true(),
        }
    }
}

/// Axis-aligned 2D bounding box with inclusive minima and exclusive maxima
/// (`min_y..max_y`, `min_x..max_x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowBBox2D {
    pub min_y: usize,
    pub min_x: usize,
    pub max_y: usize,
    pub max_x: usize,
}

impl FlowBBox2D {
    #[inline]
    pub const fn height(&self) -> usize {
        self.max_y.saturating_sub(self.min_y)
    }

    #[inline]
    pub const fn width(&self) -> usize {
        self.max_x.saturating_sub(self.min_x)
    }
}

/// Axis-aligned 3D bounding box with inclusive minima and exclusive maxima
/// (`min_z..max_z`, `min_y..max_y`, `min_x..max_x`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FlowBBox3D {
    pub min_z: usize,
    pub min_y: usize,
    pub min_x: usize,
    pub max_z: usize,
    pub max_y: usize,
    pub max_x: usize,
}

impl FlowBBox3D {
    #[inline]
    pub const fn depth(&self) -> usize {
        self.max_z.saturating_sub(self.min_z)
    }

    #[inline]
    pub const fn height(&self) -> usize {
        self.max_y.saturating_sub(self.min_y)
    }

    #[inline]
    pub const fn width(&self) -> usize {
        self.max_x.saturating_sub(self.min_x)
    }
}

/// Quantitative summary for a single decoded 2D gradient-flow instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientFlow2DInstance {
    pub id: u32,
    pub area_px: usize,
    pub centroid_y: f64,
    pub centroid_x: f64,
    pub bbox: FlowBBox2D,
    pub mean_cellprob: f64,
    pub flow_mse: f64,
}

/// Complete deterministic output of `decode_gradient_flows_2d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientFlow2DResult {
    pub height: usize,
    pub width: usize,
    /// Row-major (`y * width + x`) instance label mask (`0` = background, `1..=object_count`).
    pub labels: Vec<u32>,
    pub instances: Vec<GradientFlow2DInstance>,
    pub object_count: u32,
    pub rejected_min_size_count: usize,
    pub rejected_flow_error_count: usize,
    /// Canonical little-endian SHA-256 hex digest of `labels`.
    pub labels_sha256: String,
}

/// Quantitative summary for a single decoded 3D gradient-flow instance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientFlow3DInstance {
    pub id: u32,
    pub volume_voxels: usize,
    /// Anisotropy-adjusted physical volume in cubic xy-pixel units (`volume_voxels * anisotropy_z`).
    pub physical_volume_px3: f64,
    pub centroid_z: f64,
    pub centroid_y: f64,
    pub centroid_x: f64,
    pub bbox: FlowBBox3D,
    pub mean_cellprob: f64,
    pub flow_mse: f64,
}

/// Complete deterministic output of `decode_gradient_flows_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GradientFlow3DResult {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub anisotropy_z: f64,
    /// Row-major (`(z * height + y) * width + x`) instance label mask (`0` = background, `1..=object_count`).
    pub labels: Vec<u32>,
    pub instances: Vec<GradientFlow3DInstance>,
    pub object_count: u32,
    pub rejected_min_size_count: usize,
    pub rejected_flow_error_count: usize,
    /// Canonical little-endian SHA-256 hex digest of `labels`.
    pub labels_sha256: String,
}

/// Unit-normalized 2D heat-diffusion target flow field generated from an instance mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetFlows2D {
    pub height: usize,
    pub width: usize,
    pub flow_y: Vec<f32>,
    pub flow_x: Vec<f32>,
}

/// Unit-normalized anisotropic 3D heat-diffusion target flow field generated from a 3D instance mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TargetFlows3D {
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub anisotropy_z: f64,
    pub flow_z: Vec<f32>,
    pub flow_y: Vec<f32>,
    pub flow_x: Vec<f32>,
}

// ---------------------------------------------------------------------------
// 2. Input & Parameter Validation
// ---------------------------------------------------------------------------

fn validate_params(params: &GradientFlowParams) -> EngineResult<usize> {
    if !params.cellprob_threshold.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "cellprob_threshold must be finite, got {}",
            params.cellprob_threshold
        )));
    }
    if !params.flow_error_threshold.is_finite() || params.flow_error_threshold < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "flow_error_threshold must be finite and >= 0.0, got {}",
            params.flow_error_threshold
        )));
    }
    if params.n_iter == 0 {
        return Err(EngineError::InvalidInput("n_iter must be >= 1".to_string()));
    }
    if !params.step_size.is_finite() || params.step_size <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "step_size must be finite and > 0.0, got {}",
            params.step_size
        )));
    }
    if !params.anisotropy_z.is_finite() || params.anisotropy_z <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "anisotropy_z must be finite and > 0.0, got {}",
            params.anisotropy_z
        )));
    }
    let effective_iters = match params.diameter_px {
        Some(d) => {
            if !d.is_finite() || d <= 0.0 {
                return Err(EngineError::InvalidInput(format!(
                    "diameter_px must be finite and > 0.0 when specified, got {d}"
                )));
            }
            let scaled = det_ceil(200.0 * d / 30.0);
            if !scaled.is_finite() || scaled > (usize::MAX as f64) {
                return Err(EngineError::InvalidInput(format!(
                    "diameter_px produces invalid iteration count: {d}"
                )));
            }
            params.n_iter.max((scaled as usize).max(1))
        }
        None => params.n_iter,
    };
    Ok(effective_iters)
}

fn checked_size_2d(height: usize, width: usize) -> EngineResult<usize> {
    if height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(format!(
            "2D dimensions must be > 0, got {height}x{width}"
        )));
    }
    height.checked_mul(width).ok_or_else(|| {
        EngineError::InvalidInput(format!("2D grid size overflow: {height}x{width}"))
    })
}

fn checked_size_3d(depth: usize, height: usize, width: usize) -> EngineResult<usize> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(EngineError::InvalidInput(format!(
            "3D dimensions must be > 0, got {depth}x{height}x{width}"
        )));
    }
    depth
        .checked_mul(height)
        .and_then(|dh| dh.checked_mul(width))
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("3D volume size overflow: {depth}x{height}x{width}"))
        })
}

fn validate_slice_len(name: &str, actual: usize, expected: usize) -> EngineResult<()> {
    if actual != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{name} length {expected}"),
            actual: actual.to_string(),
        });
    }
    Ok(())
}

fn validate_all_finite(name: &str, data: &[f32]) -> EngineResult<()> {
    for (idx, &v) in data.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "{name} contains non-finite value ({v}) at index {idx}"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Deterministic Union-Find for Basin Peak Merging
// ---------------------------------------------------------------------------

struct DisjointSet {
    parent: Vec<u32>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len as u32).collect(),
        }
    }

    fn find(&mut self, mut x: u32) -> u32 {
        while self.parent[x as usize] != x {
            let p = self.parent[x as usize];
            let gp = self.parent[p as usize];
            self.parent[x as usize] = gp;
            x = gp;
        }
        x
    }

    /// Always attach larger root to smaller root for canonical root IDs.
    fn union(&mut self, a: u32, b: u32) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return;
        }
        if ra < rb {
            self.parent[rb as usize] = ra;
        } else {
            self.parent[ra as usize] = rb;
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Exact Iterative Heat-Diffusion Target Flows (2D & 3D)
// ---------------------------------------------------------------------------

/// Compute exact Cellpose-style iterative heat-diffusion ground-truth unit flow fields
/// `(flow_y, flow_x)` from a 2D instance label mask (`0` = background, `id > 0` = instance).
///
/// For each distinct instance ID:
/// 1. Finds the interior medoid (pixel inside the mask minimizing squared distance to the
///    instance mean coordinate, breaking ties canonically by `(y, x)`), guaranteeing the heat
///    sink lies inside even strongly non-convex / banana / crescent cells.
/// 2. Solves the discrete 2D heat equation with a continuous unit point source at the medoid
///    and Dirichlet `0` boundary conditions outside the instance mask via deterministic Jacobi
///    9-point (3x3) averaging in `f64` for `2 * (bbox_h + bbox_w)` iterations (extended up to
///    `4 * (bbox_h + bbox_w)` if any connected pixel still has zero heat).
/// 3. Computes centered finite-difference gradients `(mu[y+1, x] - mu[y-1, x], mu[y, x+1] - mu[y, x-1])`
///    and normalizes them to unit length via `libm::hypot` (avoiding underflow even in long thin arms).
pub fn compute_target_flows_2d(
    labels: &[u32],
    height: usize,
    width: usize,
) -> EngineResult<TargetFlows2D> {
    let n = checked_size_2d(height, width)?;
    validate_slice_len("labels", labels.len(), n)?;

    let mut flow_y = vec![0.0_f32; n];
    let mut flow_x = vec![0.0_f32; n];

    // Group pixel coordinates by instance ID in deterministic BTreeMap order.
    struct InstancePixels2D {
        min_y: usize,
        min_x: usize,
        max_y: usize,
        max_x: usize,
        coords: Vec<(usize, usize)>,
    }

    let mut groups: BTreeMap<u32, InstancePixels2D> = BTreeMap::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let id = labels[row + x];
            if id == 0 {
                continue;
            }
            groups
                .entry(id)
                .and_modify(|g| {
                    if y < g.min_y {
                        g.min_y = y;
                    }
                    if x < g.min_x {
                        g.min_x = x;
                    }
                    if y > g.max_y {
                        g.max_y = y;
                    }
                    if x > g.max_x {
                        g.max_x = x;
                    }
                    g.coords.push((y, x));
                })
                .or_insert_with(|| InstancePixels2D {
                    min_y: y,
                    min_x: x,
                    max_y: y,
                    max_x: x,
                    coords: vec![(y, x)],
                });
        }
    }

    if groups.is_empty() {
        return Ok(TargetFlows2D {
            height,
            width,
            flow_y,
            flow_x,
        });
    }

    let mut mu: Vec<f64> = Vec::new();
    let mut mu_next: Vec<f64> = Vec::new();
    let mut local_idx: Vec<usize> = Vec::new();

    for group in groups.values() {
        let count = group.coords.len();
        if count <= 1 {
            continue;
        }

        // Exact mean coordinate via integer accumulation (0-bit exact).
        let mut sum_y: u64 = 0;
        let mut sum_x: u64 = 0;
        for &(y, x) in &group.coords {
            sum_y += y as u64;
            sum_x += x as u64;
        }
        let mean_y = (sum_y as f64) / (count as f64);
        let mean_x = (sum_x as f64) / (count as f64);

        // Find interior medoid pixel (guaranteed inside the mask).
        let mut med_y = group.coords[0].0;
        let mut med_x = group.coords[0].1;
        let mut best_d2 = f64::INFINITY;
        for &(y, x) in &group.coords {
            let dy = (y as f64) - mean_y;
            let dx = (x as f64) - mean_x;
            let d2 = dy * dy + dx * dx;
            if d2 < best_d2 {
                best_d2 = d2;
                med_y = y;
                med_x = x;
            }
        }

        let bh = group.max_y - group.min_y + 1;
        let bw = group.max_x - group.min_x + 1;
        let ph = bh + 2;
        let pw = bw + 2;
        let psize = ph * pw;

        mu.clear();
        mu.resize(psize, 0.0_f64);
        mu_next.clear();
        mu_next.resize(psize, 0.0_f64);

        local_idx.clear();
        local_idx.reserve(count);
        for &(y, x) in &group.coords {
            let ly = (y - group.min_y) + 1;
            let lx = (x - group.min_x) + 1;
            local_idx.push(ly * pw + lx);
        }

        let med_local = ((med_y - group.min_y) + 1) * pw + ((med_x - group.min_x) + 1);
        let base_iters = (2 * (bh + bw)).max(16);
        let max_iters = (4 * (bh + bw)).max(32);

        for iter in 0..max_iters {
            mu[med_local] += 1.0;
            for &idx in &local_idx {
                let sum = mu[idx - pw - 1]
                    + mu[idx - pw]
                    + mu[idx - pw + 1]
                    + mu[idx - 1]
                    + mu[idx]
                    + mu[idx + 1]
                    + mu[idx + pw - 1]
                    + mu[idx + pw]
                    + mu[idx + pw + 1];
                mu_next[idx] = sum * (1.0 / 9.0);
            }
            // Copy updated mask pixels back into `mu` (outside remains 0.0).
            for &idx in &local_idx {
                mu[idx] = mu_next[idx];
            }
            if iter + 1 >= base_iters {
                let all_positive = local_idx.iter().all(|&idx| mu[idx] > 0.0);
                if all_positive {
                    break;
                }
            }
        }

        for (&(y, x), &idx) in group.coords.iter().zip(local_idx.iter()) {
            let mut dy = mu[idx + pw] - mu[idx - pw];
            let mut dx = mu[idx + 1] - mu[idx - 1];
            let mut norm = det_hypot(dy, dx);
            if norm <= 1e-300 && (y != med_y || x != med_x) && mu[idx] == 0.0 {
                // Fallback only for pixels strictly disconnected from the medoid's component.
                dy = (med_y as f64) - (y as f64);
                dx = (med_x as f64) - (x as f64);
                norm = det_hypot(dy, dx);
            }
            if norm > 1e-300 {
                let out_idx = y * width + x;
                flow_y[out_idx] = (dy / norm) as f32;
                flow_x[out_idx] = (dx / norm) as f32;
            }
        }
    }

    Ok(TargetFlows2D {
        height,
        width,
        flow_y,
        flow_x,
    })
}

/// Compute exact anisotropic 3D iterative heat-diffusion ground-truth unit physical flow fields
/// `(flow_z, flow_y, flow_x)` from a 3D instance label mask (`0` = background, `id > 0` = instance).
///
/// Uses physical coordinate spacing `(dz, dy, dx) = (anisotropy_z, 1.0, 1.0)`:
/// - Medoid minimizes physical squared distance `((z - mz) * anisotropy_z)^2 + (y - my)^2 + (x - mx)^2`.
/// - Solves the anisotropic 7-point physical Laplacian with weights `w_xy = 1.0`,
///   `w_z = 1.0 / (anisotropy_z^2)` (unconditionally stable positive convex combination).
/// - Outputs unit-normalized physical gradients `((mu[z+1] - mu[z-1]) / anisotropy_z, mu[y+1] - mu[y-1], mu[x+1] - mu[x-1])`,
///   matching the anisotropic ODE step `(step / anisotropy_z * fz, step * fy, step * fx)` in
///   `decode_gradient_flows_3d`.
pub fn compute_target_flows_3d(
    labels: &[u32],
    depth: usize,
    height: usize,
    width: usize,
    anisotropy_z: f64,
) -> EngineResult<TargetFlows3D> {
    let n = checked_size_3d(depth, height, width)?;
    validate_slice_len("labels", labels.len(), n)?;
    if !anisotropy_z.is_finite() || anisotropy_z <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "anisotropy_z must be finite and > 0.0, got {anisotropy_z}"
        )));
    }

    let mut flow_z = vec![0.0_f32; n];
    let mut flow_y = vec![0.0_f32; n];
    let mut flow_x = vec![0.0_f32; n];

    struct InstanceVoxels3D {
        min_z: usize,
        min_y: usize,
        min_x: usize,
        max_z: usize,
        max_y: usize,
        max_x: usize,
        coords: Vec<(usize, usize, usize)>,
    }

    let slice_stride = height * width;
    let mut groups: BTreeMap<u32, InstanceVoxels3D> = BTreeMap::new();
    for z in 0..depth {
        let z_off = z * slice_stride;
        for y in 0..height {
            let y_off = z_off + y * width;
            for x in 0..width {
                let id = labels[y_off + x];
                if id == 0 {
                    continue;
                }
                groups
                    .entry(id)
                    .and_modify(|g| {
                        if z < g.min_z {
                            g.min_z = z;
                        }
                        if y < g.min_y {
                            g.min_y = y;
                        }
                        if x < g.min_x {
                            g.min_x = x;
                        }
                        if z > g.max_z {
                            g.max_z = z;
                        }
                        if y > g.max_y {
                            g.max_y = y;
                        }
                        if x > g.max_x {
                            g.max_x = x;
                        }
                        g.coords.push((z, y, x));
                    })
                    .or_insert_with(|| InstanceVoxels3D {
                        min_z: z,
                        min_y: y,
                        min_x: x,
                        max_z: z,
                        max_y: y,
                        max_x: x,
                        coords: vec![(z, y, x)],
                    });
            }
        }
    }

    if groups.is_empty() {
        return Ok(TargetFlows3D {
            depth,
            height,
            width,
            anisotropy_z,
            flow_z,
            flow_y,
            flow_x,
        });
    }

    let w_z = 1.0 / (anisotropy_z * anisotropy_z);
    let inv_denom = 1.0 / (1.0 + 4.0 + 2.0 * w_z);
    let inv_aniso = 1.0 / anisotropy_z;

    let mut mu: Vec<f64> = Vec::new();
    let mut mu_next: Vec<f64> = Vec::new();
    let mut local_idx: Vec<usize> = Vec::new();

    for group in groups.values() {
        let count = group.coords.len();
        if count <= 1 {
            continue;
        }

        let mut sum_z: u64 = 0;
        let mut sum_y: u64 = 0;
        let mut sum_x: u64 = 0;
        for &(z, y, x) in &group.coords {
            sum_z += z as u64;
            sum_y += y as u64;
            sum_x += x as u64;
        }
        let mean_z = (sum_z as f64) / (count as f64);
        let mean_y = (sum_y as f64) / (count as f64);
        let mean_x = (sum_x as f64) / (count as f64);

        let mut med_z = group.coords[0].0;
        let mut med_y = group.coords[0].1;
        let mut med_x = group.coords[0].2;
        let mut best_d2 = f64::INFINITY;
        for &(z, y, x) in &group.coords {
            let dz = ((z as f64) - mean_z) * anisotropy_z;
            let dy = (y as f64) - mean_y;
            let dx = (x as f64) - mean_x;
            let d2 = dz * dz + dy * dy + dx * dx;
            if d2 < best_d2 {
                best_d2 = d2;
                med_z = z;
                med_y = y;
                med_x = x;
            }
        }

        let bd = group.max_z - group.min_z + 1;
        let bh = group.max_y - group.min_y + 1;
        let bw = group.max_x - group.min_x + 1;
        let pd = bd + 2;
        let ph = bh + 2;
        let pw = bw + 2;
        let pslice = ph * pw;
        let psize = pd * pslice;

        mu.clear();
        mu.resize(psize, 0.0_f64);
        mu_next.clear();
        mu_next.resize(psize, 0.0_f64);

        local_idx.clear();
        local_idx.reserve(count);
        for &(z, y, x) in &group.coords {
            let lz = (z - group.min_z) + 1;
            let ly = (y - group.min_y) + 1;
            let lx = (x - group.min_x) + 1;
            local_idx.push(lz * pslice + ly * pw + lx);
        }

        let med_local = ((med_z - group.min_z) + 1) * pslice
            + ((med_y - group.min_y) + 1) * pw
            + ((med_x - group.min_x) + 1);

        let aniso_z_iters = det_ceil(2.0 * (bd as f64) * anisotropy_z.max(1.0)) as usize;
        let base_iters = (2 * (bd + bh + bw)).max(aniso_z_iters).max(16);
        let max_iters = (2 * base_iters).max(32);

        for iter in 0..max_iters {
            mu[med_local] += 1.0;
            for &idx in &local_idx {
                let sum = mu[idx]
                    + mu[idx - pw]
                    + mu[idx + pw]
                    + mu[idx - 1]
                    + mu[idx + 1]
                    + w_z * (mu[idx - pslice] + mu[idx + pslice]);
                mu_next[idx] = sum * inv_denom;
            }
            for &idx in &local_idx {
                mu[idx] = mu_next[idx];
            }
            if iter + 1 >= base_iters {
                let all_positive = local_idx.iter().all(|&idx| mu[idx] > 0.0);
                if all_positive {
                    break;
                }
            }
        }

        for (&(z, y, x), &idx) in group.coords.iter().zip(local_idx.iter()) {
            let mut dz = (mu[idx + pslice] - mu[idx - pslice]) * inv_aniso;
            let mut dy = mu[idx + pw] - mu[idx - pw];
            let mut dx = mu[idx + 1] - mu[idx - 1];
            let mut norm = det_hypot(det_hypot(dz, dy), dx);
            if norm <= 1e-300 && (z != med_z || y != med_y || x != med_x) && mu[idx] == 0.0 {
                dz = ((med_z as f64) - (z as f64)) * anisotropy_z;
                dy = (med_y as f64) - (y as f64);
                dx = (med_x as f64) - (x as f64);
                norm = det_hypot(det_hypot(dz, dy), dx);
            }
            if norm > 1e-300 {
                let out_idx = z * slice_stride + y * width + x;
                flow_z[out_idx] = (dz / norm) as f32;
                flow_y[out_idx] = (dy / norm) as f32;
                flow_x[out_idx] = (dx / norm) as f32;
            }
        }
    }

    Ok(TargetFlows3D {
        depth,
        height,
        width,
        anisotropy_z,
        flow_z,
        flow_y,
        flow_x,
    })
}

// ---------------------------------------------------------------------------
// 5. Exact Cellpose Flow-Error Auditing (2D & 3D)
// ---------------------------------------------------------------------------

/// Compute per-instance Cellpose flow MSE (`mean((pred_y - target_y)^2 + (pred_x - target_x)^2)`)
/// comparing predicted 2D flows against heat-diffusion reference flows computed from `labels`.
///
/// Returns a deterministic `BTreeMap<u32, f64>` mapping each present instance ID (`> 0`) to its MSE.
pub fn compute_flow_error_2d(
    labels: &[u32],
    flow_y: &[f32],
    flow_x: &[f32],
    height: usize,
    width: usize,
) -> EngineResult<BTreeMap<u32, f64>> {
    let n = checked_size_2d(height, width)?;
    validate_slice_len("labels", labels.len(), n)?;
    validate_slice_len("flow_y", flow_y.len(), n)?;
    validate_slice_len("flow_x", flow_x.len(), n)?;
    validate_all_finite("flow_y", flow_y)?;
    validate_all_finite("flow_x", flow_x)?;

    let target = compute_target_flows_2d(labels, height, width)?;
    let mut acc: BTreeMap<u32, (NeumaierSum, usize)> = BTreeMap::new();

    for i in 0..n {
        let id = labels[i];
        if id == 0 {
            continue;
        }
        let dy = (flow_y[i] as f64) - (target.flow_y[i] as f64);
        let dx = (flow_x[i] as f64) - (target.flow_x[i] as f64);
        let err2 = dy * dy + dx * dx;
        let entry = acc.entry(id).or_insert_with(|| (NeumaierSum::new(), 0));
        entry.0.add(err2);
        entry.1 += 1;
    }

    let mut out = BTreeMap::new();
    for (id, (sum, count)) in acc {
        out.insert(id, sum.total() / (count as f64));
    }
    Ok(out)
}

/// Compute per-instance 3D Cellpose flow MSE
/// (`mean((pred_z - target_z)^2 + (pred_y - target_y)^2 + (pred_x - target_x)^2)`)
/// comparing predicted 3D flows against anisotropic heat-diffusion reference flows computed from `labels`.
#[allow(clippy::too_many_arguments)]
pub fn compute_flow_error_3d(
    labels: &[u32],
    flow_z: &[f32],
    flow_y: &[f32],
    flow_x: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    anisotropy_z: f64,
) -> EngineResult<BTreeMap<u32, f64>> {
    let n = checked_size_3d(depth, height, width)?;
    validate_slice_len("labels", labels.len(), n)?;
    validate_slice_len("flow_z", flow_z.len(), n)?;
    validate_slice_len("flow_y", flow_y.len(), n)?;
    validate_slice_len("flow_x", flow_x.len(), n)?;
    validate_all_finite("flow_z", flow_z)?;
    validate_all_finite("flow_y", flow_y)?;
    validate_all_finite("flow_x", flow_x)?;

    let target = compute_target_flows_3d(labels, depth, height, width, anisotropy_z)?;
    let mut acc: BTreeMap<u32, (NeumaierSum, usize)> = BTreeMap::new();

    for i in 0..n {
        let id = labels[i];
        if id == 0 {
            continue;
        }
        let dz = (flow_z[i] as f64) - (target.flow_z[i] as f64);
        let dy = (flow_y[i] as f64) - (target.flow_y[i] as f64);
        let dx = (flow_x[i] as f64) - (target.flow_x[i] as f64);
        let err2 = dz * dz + dy * dy + dx * dx;
        let entry = acc.entry(id).or_insert_with(|| (NeumaierSum::new(), 0));
        entry.0.add(err2);
        entry.1 += 1;
    }

    let mut out = BTreeMap::new();
    for (id, (sum, count)) in acc {
        out.insert(id, sum.total() / (count as f64));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 6. 2D Gradient-Flow Integration, Basin Clustering, Hole Filling & Decoder
// ---------------------------------------------------------------------------

#[inline]
fn sample_flow_2d(
    flow_y: &[f32],
    flow_x: &[f32],
    height: usize,
    width: usize,
    y: f64,
    x: f64,
    bilinear: bool,
) -> (f64, f64) {
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;
    let cy = y.clamp(0.0, max_y);
    let cx = x.clamp(0.0, max_x);

    if !bilinear {
        let yi = (det_round(cy) as usize).min(height - 1);
        let xi = (det_round(cx) as usize).min(width - 1);
        let idx = yi * width + xi;
        return (flow_y[idx] as f64, flow_x[idx] as f64);
    }

    let y0 = (det_floor(cy) as usize).min(height - 1);
    let x0 = (det_floor(cx) as usize).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);

    let wy = cy - (y0 as f64);
    let wx = cx - (x0 as f64);
    let wy0 = 1.0 - wy;
    let wx0 = 1.0 - wx;

    let i00 = y0 * width + x0;
    let i01 = y0 * width + x1;
    let i10 = y1 * width + x0;
    let i11 = y1 * width + x1;

    let w00 = wy0 * wx0;
    let w01 = wy0 * wx;
    let w10 = wy * wx0;
    let w11 = wy * wx;

    let fy = w00 * (flow_y[i00] as f64)
        + w01 * (flow_y[i01] as f64)
        + w10 * (flow_y[i10] as f64)
        + w11 * (flow_y[i11] as f64);
    let fx = w00 * (flow_x[i00] as f64)
        + w01 * (flow_x[i01] as f64)
        + w10 * (flow_x[i10] as f64)
        + w11 * (flow_x[i11] as f64);
    (fy, fx)
}

/// Integrate active 2D foreground pixels along `(flow_y, flow_x)` using RK2 midpoint or Euler.
/// Returns the converged integer bin indices (`by * width + bx`) for each active pixel.
#[allow(clippy::too_many_arguments)]
fn integrate_flows_2d(
    active_indices: &[usize],
    flow_y: &[f32],
    flow_x: &[f32],
    height: usize,
    width: usize,
    n_iter: usize,
    step_size: f64,
    use_rk2: bool,
    interp_bilinear: bool,
) -> Vec<usize> {
    let m = active_indices.len();
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;
    let half_step = 0.5 * step_size;

    let mut converged_bins = Vec::with_capacity(m);
    for &flat_idx in active_indices {
        let mut py = (flat_idx / width) as f64;
        let mut px = (flat_idx % width) as f64;

        if use_rk2 {
            for _ in 0..n_iter {
                let (k1_y, k1_x) =
                    sample_flow_2d(flow_y, flow_x, height, width, py, px, interp_bilinear);
                let mid_y = (py + half_step * k1_y).clamp(0.0, max_y);
                let mid_x = (px + half_step * k1_x).clamp(0.0, max_x);
                let (k2_y, k2_x) =
                    sample_flow_2d(flow_y, flow_x, height, width, mid_y, mid_x, interp_bilinear);
                py = (py + step_size * k2_y).clamp(0.0, max_y);
                px = (px + step_size * k2_x).clamp(0.0, max_x);
            }
        } else {
            for _ in 0..n_iter {
                let (fy, fx) =
                    sample_flow_2d(flow_y, flow_x, height, width, py, px, interp_bilinear);
                py = (py + step_size * fy).clamp(0.0, max_y);
                px = (px + step_size * fx).clamp(0.0, max_x);
            }
        }

        let by = (det_round(py) as usize).min(height - 1);
        let bx = (det_round(px) as usize).min(width - 1);
        converged_bins.push(by * width + bx);
    }

    converged_bins
}

/// 2D convergence histogram basin clustering:
/// 1. Accumulates converged particle counts on the `H x W` grid.
/// 2. Processes occupied bins in deterministic descending-count order (ties broken by ascending
///    linear index) to perform exact 8-connected steepest-ascent labeling with automatic flat-plateau
///    merging.
/// 3. Applies 3x3 morphological peak merging via Union-Find for peaks within Chebyshev distance `<= 2`
///    connected by a high-density saddle (`h[saddle] >= 0.25 * min(h[peak_a], h[peak_b])`), preventing
///    noisy sub-peak splits without merging distinct nearby cells separated by empty/low saddles.
fn cluster_convergence_basins_2d(
    active_indices: &[usize],
    converged_bins: &[usize],
    height: usize,
    width: usize,
) -> (Vec<u32>, u32) {
    let n = height * width;
    let mut hist = vec![0u32; n];
    let mut occupied: Vec<usize> = Vec::new();
    for &bin in converged_bins {
        if hist[bin] == 0 {
            occupied.push(bin);
        }
        hist[bin] = hist[bin].saturating_add(1);
    }

    // Sort occupied bins by descending count, tie-breaking by ascending linear index.
    occupied.sort_by(|&a, &b| hist[b].cmp(&hist[a]).then_with(|| a.cmp(&b)));

    let mut bin_basin = vec![0u32; n];
    let mut bin_is_peak_id = vec![0u32; n];
    let mut peak_heights: Vec<u32> = vec![0]; // 1-indexed

    for &idx in &occupied {
        let y = idx / width;
        let x = idx % width;
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(width - 1);

        let mut best_basin = 0u32;
        let mut best_h = 0u32;

        for ny in y0..=y1 {
            let row = ny * width;
            for nx in x0..=x1 {
                let nidx = row + nx;
                if nidx == idx {
                    continue;
                }
                let nb = bin_basin[nidx];
                if nb != 0 {
                    let nh = hist[nidx];
                    if nh > best_h || (nh == best_h && nb < best_basin) {
                        best_h = nh;
                        best_basin = nb;
                    }
                }
            }
        }

        if best_basin != 0 {
            bin_basin[idx] = best_basin;
        } else {
            let new_id = peak_heights.len() as u32;
            peak_heights.push(hist[idx]);
            bin_basin[idx] = new_id;
            bin_is_peak_id[idx] = new_id;
        }
    }

    let num_peaks = peak_heights.len();
    let mut dsu = DisjointSet::new(num_peaks);
    let mut neighbor_peaks: Vec<u32> = Vec::with_capacity(9);

    // 3x3 morphological peak merging across high-density saddles.
    for &idx in &occupied {
        let h_q = hist[idx] as u64;
        let y = idx / width;
        let x = idx % width;
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(height - 1);
        let x0 = x.saturating_sub(1);
        let x1 = (x + 1).min(width - 1);

        neighbor_peaks.clear();
        for ny in y0..=y1 {
            let row = ny * width;
            for nx in x0..=x1 {
                let pid = bin_is_peak_id[row + nx];
                if pid != 0 && !neighbor_peaks.contains(&pid) {
                    neighbor_peaks.push(pid);
                }
            }
        }

        if neighbor_peaks.len() >= 2 {
            for i in 0..neighbor_peaks.len() {
                let pa = neighbor_peaks[i];
                let ha = peak_heights[pa as usize] as u64;
                for &pb in &neighbor_peaks[(i + 1)..] {
                    let hb = peak_heights[pb as usize] as u64;
                    let min_peak = ha.min(hb);
                    // Equivalent to h_q >= 0.25 * min_peak in exact integer arithmetic.
                    if h_q * 4 >= min_peak {
                        dsu.union(pa, pb);
                    }
                }
            }
        }
    }

    // Compact merged roots into dense 1..=K raw labels.
    let mut root_to_raw = vec![0u32; num_peaks];
    let mut next_raw = 0u32;
    for pid in 1..num_peaks {
        let r = dsu.find(pid as u32) as usize;
        if root_to_raw[r] == 0 {
            next_raw += 1;
            root_to_raw[r] = next_raw;
        }
    }

    let mut labels = vec![0u32; n];
    for (&pix_idx, &bin_idx) in active_indices.iter().zip(converged_bins.iter()) {
        let raw_peak = bin_basin[bin_idx];
        let root = dsu.find(raw_peak) as usize;
        labels[pix_idx] = root_to_raw[root];
    }

    (labels, next_raw)
}

/// Fill interior background holes (`label == 0`) for each candidate instance in 2D via
/// 4-connected exterior BFS over each instance's tight padded bounding box.
/// Never overwrites another instance's pixels or fills open concavities.
fn fill_holes_2d(labels: &mut [u32], height: usize, width: usize) {
    let mut bboxes: BTreeMap<u32, FlowBBox2D> = BTreeMap::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let id = labels[row + x];
            if id == 0 {
                continue;
            }
            bboxes
                .entry(id)
                .and_modify(|b| {
                    if y < b.min_y {
                        b.min_y = y;
                    }
                    if x < b.min_x {
                        b.min_x = x;
                    }
                    if y + 1 > b.max_y {
                        b.max_y = y + 1;
                    }
                    if x + 1 > b.max_x {
                        b.max_x = x + 1;
                    }
                })
                .or_insert(FlowBBox2D {
                    min_y: y,
                    min_x: x,
                    max_y: y + 1,
                    max_x: x + 1,
                });
        }
    }

    let mut exterior: Vec<u8> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for (id, bbox) in bboxes {
        let bh = bbox.height();
        let bw = bbox.width();
        if bh < 3 || bw < 3 {
            // A 2D shape strictly narrower than 3 px cannot enclose a 4-connected interior hole.
            continue;
        }
        let ph = bh + 2;
        let pw = bw + 2;
        let psize = ph * pw;

        exterior.clear();
        exterior.resize(psize, 0u8);
        queue.clear();

        // Seed exterior BFS at padded corner (0, 0) (guaranteed outside the instance).
        exterior[0] = 1;
        queue.push_back(0);

        while let Some(cur) = queue.pop_front() {
            let py = cur / pw;
            let px = cur % pw;

            let neighbors: [(usize, usize, bool); 4] = [
                (py.wrapping_sub(1), px, py > 0),
                (py + 1, px, py + 1 < ph),
                (py, px.wrapping_sub(1), px > 0),
                (py, px + 1, px + 1 < pw),
            ];

            for (ny, nx, valid) in neighbors {
                if !valid {
                    continue;
                }
                let nidx = ny * pw + nx;
                if exterior[nidx] != 0 {
                    continue;
                }
                let is_instance = if ny >= 1 && ny <= bh && nx >= 1 && nx <= bw {
                    let gy = bbox.min_y + (ny - 1);
                    let gx = bbox.min_x + (nx - 1);
                    labels[gy * width + gx] == id
                } else {
                    false
                };
                if !is_instance {
                    exterior[nidx] = 1;
                    queue.push_back(nidx);
                }
            }
        }

        // Fill enclosed background pixels (`label == 0`) unreachable from exterior.
        for dy in 0..bh {
            let gy = bbox.min_y + dy;
            let prow = (dy + 1) * pw;
            let grow = gy * width;
            for dx in 0..bw {
                if exterior[prow + dx + 1] == 0 {
                    let gidx = grow + bbox.min_x + dx;
                    if labels[gidx] == 0 {
                        labels[gidx] = id;
                    }
                }
            }
        }
    }
}

/// Decode 2D predicted gradient flows `(flow_y, flow_x)` and cell probability/logit map `cellprob`
/// into deterministic non-overlapping 2D instance masks.
///
/// Pipeline:
/// 1. Validates dimensions, parameter ranges, and rejects any `NaN`/`Inf` values.
/// 2. Selects active foreground pixels (`cellprob >= params.cellprob_threshold`).
/// 3. Integrates particle trajectories via RK2 midpoint or Euler with bilinear or nearest-neighbor
///    flow interpolation.
/// 4. Clusters converged endpoints via deterministic convergence-histogram steepest ascent +
///    3x3 morphological peak merging.
/// 5. Filters basins smaller than `params.min_size_px`, fills enclosed interior holes (if enabled),
///    and rejects candidate masks whose heat-diffusion flow MSE exceeds `params.flow_error_threshold`.
/// 6. Enforces `params.max_instances` and assigns canonical scanline-ordered IDs `1..=object_count`
///    (top-to-bottom, left-to-right).
pub fn decode_gradient_flows_2d(
    flow_y: &[f32],
    flow_x: &[f32],
    cellprob: &[f32],
    height: usize,
    width: usize,
    params: &GradientFlowParams,
) -> EngineResult<GradientFlow2DResult> {
    let effective_iters = validate_params(params)?;
    let n = checked_size_2d(height, width)?;
    validate_slice_len("flow_y", flow_y.len(), n)?;
    validate_slice_len("flow_x", flow_x.len(), n)?;
    validate_slice_len("cellprob", cellprob.len(), n)?;
    validate_all_finite("flow_y", flow_y)?;
    validate_all_finite("flow_x", flow_x)?;
    validate_all_finite("cellprob", cellprob)?;

    // 1. Collect active foreground pixels in canonical row-major order.
    let mut active_indices: Vec<usize> = Vec::new();
    for (idx, &p) in cellprob.iter().enumerate() {
        if (p as f64) >= params.cellprob_threshold {
            active_indices.push(idx);
        }
    }

    if active_indices.is_empty() || params.max_instances == 0 {
        let labels = vec![0u32; n];
        let labels_sha256 = hash_u32_labels_sha256(&labels);
        return Ok(GradientFlow2DResult {
            height,
            width,
            labels,
            instances: Vec::new(),
            object_count: 0,
            rejected_min_size_count: 0,
            rejected_flow_error_count: 0,
            labels_sha256,
        });
    }

    // 2. ODE integration of foreground particles.
    let converged_bins = integrate_flows_2d(
        &active_indices,
        flow_y,
        flow_x,
        height,
        width,
        effective_iters,
        params.step_size,
        params.use_rk2,
        params.interp_bilinear,
    );

    // 3. Convergence histogram basin clustering.
    let (mut labels, num_raw) =
        cluster_convergence_basins_2d(&active_indices, &converged_bins, height, width);

    // 4. Min-size filtering before hole filling & flow-error evaluation.
    let mut raw_counts = vec![0usize; (num_raw as usize) + 1];
    for &lbl in &labels {
        if lbl != 0 {
            raw_counts[lbl as usize] += 1;
        }
    }

    let mut rejected_min_size_count = 0usize;
    let mut keep_raw = vec![false; (num_raw as usize) + 1];
    let mut any_kept = false;
    for raw_id in 1..=(num_raw as usize) {
        if raw_counts[raw_id] == 0 {
            continue;
        }
        if raw_counts[raw_id] < params.min_size_px {
            rejected_min_size_count += 1;
        } else {
            keep_raw[raw_id] = true;
            any_kept = true;
        }
    }

    if !any_kept {
        labels.fill(0);
        let labels_sha256 = hash_u32_labels_sha256(&labels);
        return Ok(GradientFlow2DResult {
            height,
            width,
            labels,
            instances: Vec::new(),
            object_count: 0,
            rejected_min_size_count,
            rejected_flow_error_count: 0,
            labels_sha256,
        });
    }

    for lbl in &mut labels {
        if *lbl != 0 && !keep_raw[*lbl as usize] {
            *lbl = 0;
        }
    }

    // 5. Interior hole filling per retained candidate instance.
    if params.fill_holes {
        fill_holes_2d(&mut labels, height, width);
    }

    // 6. Exact Cellpose flow-error computation & rejection.
    let flow_errors = compute_flow_error_2d(&labels, flow_y, flow_x, height, width)?;
    let mut rejected_flow_error_count = 0usize;
    let mut rejected_ids: BTreeSet<u32> = BTreeSet::new();
    if params.flow_error_threshold > 0.0 {
        for (&id, &mse) in &flow_errors {
            if !mse.is_finite() || mse > params.flow_error_threshold {
                rejected_ids.insert(id);
                rejected_flow_error_count += 1;
            }
        }
        if !rejected_ids.is_empty() {
            for lbl in &mut labels {
                if *lbl != 0 && rejected_ids.contains(lbl) {
                    *lbl = 0;
                }
            }
        }
    }

    // 7. Measure surviving candidates, enforce `max_instances`, and relabel canonically
    //    (top-to-bottom, left-to-right by first scanline pixel).
    struct CandidateSummary2D {
        raw_id: u32,
        first_pixel: usize,
        area_px: usize,
        sum_y: u64,
        sum_x: u64,
        bbox: FlowBBox2D,
        prob_sum: NeumaierSum,
        flow_mse: f64,
    }

    let mut summaries: BTreeMap<u32, CandidateSummary2D> = BTreeMap::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let raw_id = labels[idx];
            if raw_id == 0 {
                continue;
            }
            let prob = cellprob[idx] as f64;
            summaries
                .entry(raw_id)
                .and_modify(|s| {
                    s.area_px += 1;
                    s.sum_y += y as u64;
                    s.sum_x += x as u64;
                    if y < s.bbox.min_y {
                        s.bbox.min_y = y;
                    }
                    if x < s.bbox.min_x {
                        s.bbox.min_x = x;
                    }
                    if y + 1 > s.bbox.max_y {
                        s.bbox.max_y = y + 1;
                    }
                    if x + 1 > s.bbox.max_x {
                        s.bbox.max_x = x + 1;
                    }
                    s.prob_sum.add(prob);
                })
                .or_insert_with(|| {
                    let mut ps = NeumaierSum::new();
                    ps.add(prob);
                    CandidateSummary2D {
                        raw_id,
                        first_pixel: idx,
                        area_px: 1,
                        sum_y: y as u64,
                        sum_x: x as u64,
                        bbox: FlowBBox2D {
                            min_y: y,
                            min_x: x,
                            max_y: y + 1,
                            max_x: x + 1,
                        },
                        prob_sum: ps,
                        flow_mse: *flow_errors.get(&raw_id).unwrap_or(&0.0),
                    }
                });
        }
    }

    let mut candidates: Vec<CandidateSummary2D> = summaries.into_values().collect();
    if candidates.len() > params.max_instances {
        // Keep largest instances, breaking ties by mean_cellprob desc, then scanline order asc.
        candidates.sort_by(|a, b| {
            let ma = a.prob_sum.total() / (a.area_px as f64);
            let mb = b.prob_sum.total() / (b.area_px as f64);
            b.area_px
                .cmp(&a.area_px)
                .then_with(|| mb.total_cmp(&ma))
                .then_with(|| a.first_pixel.cmp(&b.first_pixel))
        });
        candidates.truncate(params.max_instances);
    }

    // Canonical top-to-bottom, left-to-right ordering.
    candidates.sort_by_key(|c| c.first_pixel);

    let mut raw_to_final = vec![0u32; (num_raw as usize) + 1];
    let mut instances = Vec::with_capacity(candidates.len());
    for (idx, c) in candidates.into_iter().enumerate() {
        let final_id = (idx + 1) as u32;
        raw_to_final[c.raw_id as usize] = final_id;
        let area_f = c.area_px as f64;
        instances.push(GradientFlow2DInstance {
            id: final_id,
            area_px: c.area_px,
            centroid_y: (c.sum_y as f64) / area_f,
            centroid_x: (c.sum_x as f64) / area_f,
            bbox: c.bbox,
            mean_cellprob: c.prob_sum.total() / area_f,
            flow_mse: c.flow_mse,
        });
    }

    for lbl in &mut labels {
        if *lbl != 0 {
            *lbl = raw_to_final[*lbl as usize];
        }
    }

    let object_count = instances.len() as u32;
    let labels_sha256 = hash_u32_labels_sha256(&labels);

    Ok(GradientFlow2DResult {
        height,
        width,
        labels,
        instances,
        object_count,
        rejected_min_size_count,
        rejected_flow_error_count,
        labels_sha256,
    })
}

// ---------------------------------------------------------------------------
// 7. 3D Anisotropic Gradient-Flow Integration, Basin Clustering & Decoder
// ---------------------------------------------------------------------------

#[inline]
#[allow(clippy::too_many_arguments)]
fn sample_flow_3d(
    flow_z: &[f32],
    flow_y: &[f32],
    flow_x: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    z: f64,
    y: f64,
    x: f64,
    trilinear: bool,
) -> (f64, f64, f64) {
    let max_z = (depth - 1) as f64;
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;
    let cz = z.clamp(0.0, max_z);
    let cy = y.clamp(0.0, max_y);
    let cx = x.clamp(0.0, max_x);
    let slice_stride = height * width;

    if !trilinear {
        let zi = (det_round(cz) as usize).min(depth - 1);
        let yi = (det_round(cy) as usize).min(height - 1);
        let xi = (det_round(cx) as usize).min(width - 1);
        let idx = zi * slice_stride + yi * width + xi;
        return (flow_z[idx] as f64, flow_y[idx] as f64, flow_x[idx] as f64);
    }

    let z0 = (det_floor(cz) as usize).min(depth - 1);
    let y0 = (det_floor(cy) as usize).min(height - 1);
    let x0 = (det_floor(cx) as usize).min(width - 1);
    let z1 = (z0 + 1).min(depth - 1);
    let y1 = (y0 + 1).min(height - 1);
    let x1 = (x0 + 1).min(width - 1);

    let wz = cz - (z0 as f64);
    let wy = cy - (y0 as f64);
    let wx = cx - (x0 as f64);
    let wz0 = 1.0 - wz;
    let wy0 = 1.0 - wy;
    let wx0 = 1.0 - wx;

    let z0_off = z0 * slice_stride;
    let z1_off = z1 * slice_stride;
    let y0_off = y0 * width;
    let y1_off = y1 * width;

    let i000 = z0_off + y0_off + x0;
    let i001 = z0_off + y0_off + x1;
    let i010 = z0_off + y1_off + x0;
    let i011 = z0_off + y1_off + x1;
    let i100 = z1_off + y0_off + x0;
    let i101 = z1_off + y0_off + x1;
    let i110 = z1_off + y1_off + x0;
    let i111 = z1_off + y1_off + x1;

    let w000 = wz0 * wy0 * wx0;
    let w001 = wz0 * wy0 * wx;
    let w010 = wz0 * wy * wx0;
    let w011 = wz0 * wy * wx;
    let w100 = wz * wy0 * wx0;
    let w101 = wz * wy0 * wx;
    let w110 = wz * wy * wx0;
    let w111 = wz * wy * wx;

    let fz = w000 * (flow_z[i000] as f64)
        + w001 * (flow_z[i001] as f64)
        + w010 * (flow_z[i010] as f64)
        + w011 * (flow_z[i011] as f64)
        + w100 * (flow_z[i100] as f64)
        + w101 * (flow_z[i101] as f64)
        + w110 * (flow_z[i110] as f64)
        + w111 * (flow_z[i111] as f64);

    let fy = w000 * (flow_y[i000] as f64)
        + w001 * (flow_y[i001] as f64)
        + w010 * (flow_y[i010] as f64)
        + w011 * (flow_y[i011] as f64)
        + w100 * (flow_y[i100] as f64)
        + w101 * (flow_y[i101] as f64)
        + w110 * (flow_y[i110] as f64)
        + w111 * (flow_y[i111] as f64);

    let fx = w000 * (flow_x[i000] as f64)
        + w001 * (flow_x[i001] as f64)
        + w010 * (flow_x[i010] as f64)
        + w011 * (flow_x[i011] as f64)
        + w100 * (flow_x[i100] as f64)
        + w101 * (flow_x[i101] as f64)
        + w110 * (flow_x[i110] as f64)
        + w111 * (flow_x[i111] as f64);

    (fz, fy, fx)
}

#[allow(clippy::too_many_arguments)]
fn integrate_flows_3d(
    active_indices: &[usize],
    flow_z: &[f32],
    flow_y: &[f32],
    flow_x: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    n_iter: usize,
    step_size: f64,
    anisotropy_z: f64,
    use_rk2: bool,
    interp_trilinear: bool,
) -> Vec<usize> {
    let m = active_indices.len();
    let slice_stride = height * width;
    let max_z = (depth - 1) as f64;
    let max_y = (height - 1) as f64;
    let max_x = (width - 1) as f64;
    let step_z = step_size / anisotropy_z;
    let half_step = 0.5 * step_size;
    let half_step_z = 0.5 * step_z;

    let mut converged_bins = Vec::with_capacity(m);
    for &flat_idx in active_indices {
        let mut pz = (flat_idx / slice_stride) as f64;
        let rem = flat_idx % slice_stride;
        let mut py = (rem / width) as f64;
        let mut px = (rem % width) as f64;

        if use_rk2 {
            for _ in 0..n_iter {
                let (k1_z, k1_y, k1_x) = sample_flow_3d(
                    flow_z,
                    flow_y,
                    flow_x,
                    depth,
                    height,
                    width,
                    pz,
                    py,
                    px,
                    interp_trilinear,
                );
                let mid_z = (pz + half_step_z * k1_z).clamp(0.0, max_z);
                let mid_y = (py + half_step * k1_y).clamp(0.0, max_y);
                let mid_x = (px + half_step * k1_x).clamp(0.0, max_x);
                let (k2_z, k2_y, k2_x) = sample_flow_3d(
                    flow_z,
                    flow_y,
                    flow_x,
                    depth,
                    height,
                    width,
                    mid_z,
                    mid_y,
                    mid_x,
                    interp_trilinear,
                );
                pz = (pz + step_z * k2_z).clamp(0.0, max_z);
                py = (py + step_size * k2_y).clamp(0.0, max_y);
                px = (px + step_size * k2_x).clamp(0.0, max_x);
            }
        } else {
            for _ in 0..n_iter {
                let (fz, fy, fx) = sample_flow_3d(
                    flow_z,
                    flow_y,
                    flow_x,
                    depth,
                    height,
                    width,
                    pz,
                    py,
                    px,
                    interp_trilinear,
                );
                pz = (pz + step_z * fz).clamp(0.0, max_z);
                py = (py + step_size * fy).clamp(0.0, max_y);
                px = (px + step_size * fx).clamp(0.0, max_x);
            }
        }

        let bz = (det_round(pz) as usize).min(depth - 1);
        let by = (det_round(py) as usize).min(height - 1);
        let bx = (det_round(px) as usize).min(width - 1);
        converged_bins.push(bz * slice_stride + by * width + bx);
    }

    converged_bins
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn for_each_neighbor_3d<F: FnMut(usize)>(
    z: usize,
    y: usize,
    x: usize,
    depth: usize,
    height: usize,
    width: usize,
    slice_stride: usize,
    connectivity: Connectivity3d,
    include_self: bool,
    mut f: F,
) {
    match connectivity {
        Connectivity3d::Six => {
            let idx = z * slice_stride + y * width + x;
            if include_self {
                f(idx);
            }
            if z > 0 {
                f(idx - slice_stride);
            }
            if z + 1 < depth {
                f(idx + slice_stride);
            }
            if y > 0 {
                f(idx - width);
            }
            if y + 1 < height {
                f(idx + width);
            }
            if x > 0 {
                f(idx - 1);
            }
            if x + 1 < width {
                f(idx + 1);
            }
        }
        Connectivity3d::TwentySix => {
            let z0 = z.saturating_sub(1);
            let z1 = (z + 1).min(depth - 1);
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(height - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(width - 1);
            let self_idx = z * slice_stride + y * width + x;

            for nz in z0..=z1 {
                let z_off = nz * slice_stride;
                for ny in y0..=y1 {
                    let y_off = z_off + ny * width;
                    for nx in x0..=x1 {
                        let nidx = y_off + nx;
                        if include_self || nidx != self_idx {
                            f(nidx);
                        }
                    }
                }
            }
        }
    }
}

/// 3D convergence-basin clustering with 6- or 26-connected steepest ascent and
/// morphological peak merging.
fn cluster_convergence_basins_3d(
    active_indices: &[usize],
    converged_bins: &[usize],
    depth: usize,
    height: usize,
    width: usize,
    connectivity: Connectivity3d,
) -> (Vec<u32>, u32) {
    let slice_stride = height * width;
    let n = depth * slice_stride;
    let mut hist = vec![0u32; n];
    let mut occupied: Vec<usize> = Vec::new();

    for &bin in converged_bins {
        if hist[bin] == 0 {
            occupied.push(bin);
        }
        hist[bin] = hist[bin].saturating_add(1);
    }

    occupied.sort_by(|&a, &b| hist[b].cmp(&hist[a]).then_with(|| a.cmp(&b)));

    let mut bin_basin = vec![0u32; n];
    let mut bin_is_peak_id = vec![0u32; n];
    let mut peak_heights: Vec<u32> = vec![0]; // 1-indexed

    for &idx in &occupied {
        let z = idx / slice_stride;
        let rem = idx % slice_stride;
        let y = rem / width;
        let x = rem % width;

        let mut best_basin = 0u32;
        let mut best_h = 0u32;

        for_each_neighbor_3d(
            z,
            y,
            x,
            depth,
            height,
            width,
            slice_stride,
            connectivity,
            false,
            |nidx| {
                let nb = bin_basin[nidx];
                if nb != 0 {
                    let nh = hist[nidx];
                    if nh > best_h || (nh == best_h && nb < best_basin) {
                        best_h = nh;
                        best_basin = nb;
                    }
                }
            },
        );

        if best_basin != 0 {
            bin_basin[idx] = best_basin;
        } else {
            let new_id = peak_heights.len() as u32;
            peak_heights.push(hist[idx]);
            bin_basin[idx] = new_id;
            bin_is_peak_id[idx] = new_id;
        }
    }

    let num_peaks = peak_heights.len();
    let mut dsu = DisjointSet::new(num_peaks);
    let mut neighbor_peaks: Vec<u32> = Vec::with_capacity(27);

    for &idx in &occupied {
        let h_q = hist[idx] as u64;
        let z = idx / slice_stride;
        let rem = idx % slice_stride;
        let y = rem / width;
        let x = rem % width;

        neighbor_peaks.clear();
        for_each_neighbor_3d(
            z,
            y,
            x,
            depth,
            height,
            width,
            slice_stride,
            connectivity,
            true,
            |nidx| {
                let pid = bin_is_peak_id[nidx];
                if pid != 0 && !neighbor_peaks.contains(&pid) {
                    neighbor_peaks.push(pid);
                }
            },
        );

        if neighbor_peaks.len() >= 2 {
            for i in 0..neighbor_peaks.len() {
                let pa = neighbor_peaks[i];
                let ha = peak_heights[pa as usize] as u64;
                for &pb in &neighbor_peaks[(i + 1)..] {
                    let hb = peak_heights[pb as usize] as u64;
                    let min_peak = ha.min(hb);
                    if h_q * 4 >= min_peak {
                        dsu.union(pa, pb);
                    }
                }
            }
        }
    }

    let mut root_to_raw = vec![0u32; num_peaks];
    let mut next_raw = 0u32;
    for pid in 1..num_peaks {
        let r = dsu.find(pid as u32) as usize;
        if root_to_raw[r] == 0 {
            next_raw += 1;
            root_to_raw[r] = next_raw;
        }
    }

    let mut labels = vec![0u32; n];
    for (&vox_idx, &bin_idx) in active_indices.iter().zip(converged_bins.iter()) {
        let raw_peak = bin_basin[bin_idx];
        let root = dsu.find(raw_peak) as usize;
        labels[vox_idx] = root_to_raw[root];
    }

    (labels, next_raw)
}

/// Fill enclosed 3D interior background holes (`label == 0`) per candidate instance via
/// 6-connected exterior BFS over each instance's tight padded 3D bounding box.
fn fill_holes_3d(labels: &mut [u32], depth: usize, height: usize, width: usize) {
    let slice_stride = height * width;
    let mut bboxes: BTreeMap<u32, FlowBBox3D> = BTreeMap::new();

    for z in 0..depth {
        let z_off = z * slice_stride;
        for y in 0..height {
            let y_off = z_off + y * width;
            for x in 0..width {
                let id = labels[y_off + x];
                if id == 0 {
                    continue;
                }
                bboxes
                    .entry(id)
                    .and_modify(|b| {
                        if z < b.min_z {
                            b.min_z = z;
                        }
                        if y < b.min_y {
                            b.min_y = y;
                        }
                        if x < b.min_x {
                            b.min_x = x;
                        }
                        if z + 1 > b.max_z {
                            b.max_z = z + 1;
                        }
                        if y + 1 > b.max_y {
                            b.max_y = y + 1;
                        }
                        if x + 1 > b.max_x {
                            b.max_x = x + 1;
                        }
                    })
                    .or_insert(FlowBBox3D {
                        min_z: z,
                        min_y: y,
                        min_x: x,
                        max_z: z + 1,
                        max_y: y + 1,
                        max_x: x + 1,
                    });
            }
        }
    }

    let mut exterior: Vec<u8> = Vec::new();
    let mut queue: VecDeque<usize> = VecDeque::new();

    for (id, bbox) in bboxes {
        let bd = bbox.depth();
        let bh = bbox.height();
        let bw = bbox.width();
        if bd < 3 || bh < 3 || bw < 3 {
            continue;
        }
        let pd = bd + 2;
        let ph = bh + 2;
        let pw = bw + 2;
        let pslice = ph * pw;
        let psize = pd * pslice;

        exterior.clear();
        exterior.resize(psize, 0u8);
        queue.clear();

        exterior[0] = 1;
        queue.push_back(0);

        while let Some(cur) = queue.pop_front() {
            let pz = cur / pslice;
            let rem = cur % pslice;
            let py = rem / pw;
            let px = rem % pw;

            let neighbors: [(usize, usize, usize, bool); 6] = [
                (pz.wrapping_sub(1), py, px, pz > 0),
                (pz + 1, py, px, pz + 1 < pd),
                (pz, py.wrapping_sub(1), px, py > 0),
                (pz, py + 1, px, py + 1 < ph),
                (pz, py, px.wrapping_sub(1), px > 0),
                (pz, py, px + 1, px + 1 < pw),
            ];

            for (nz, ny, nx, valid) in neighbors {
                if !valid {
                    continue;
                }
                let nidx = nz * pslice + ny * pw + nx;
                if exterior[nidx] != 0 {
                    continue;
                }
                let is_instance =
                    if nz >= 1 && nz <= bd && ny >= 1 && ny <= bh && nx >= 1 && nx <= bw {
                        let gz = bbox.min_z + (nz - 1);
                        let gy = bbox.min_y + (ny - 1);
                        let gx = bbox.min_x + (nx - 1);
                        labels[gz * slice_stride + gy * width + gx] == id
                    } else {
                        false
                    };
                if !is_instance {
                    exterior[nidx] = 1;
                    queue.push_back(nidx);
                }
            }
        }

        for dz in 0..bd {
            let gz = bbox.min_z + dz;
            let pz_off = (dz + 1) * pslice;
            let gz_off = gz * slice_stride;
            for dy in 0..bh {
                let gy = bbox.min_y + dy;
                let py_off = pz_off + (dy + 1) * pw;
                let gy_off = gz_off + gy * width;
                for dx in 0..bw {
                    if exterior[py_off + dx + 1] == 0 {
                        let gidx = gy_off + bbox.min_x + dx;
                        if labels[gidx] == 0 {
                            labels[gidx] = id;
                        }
                    }
                }
            }
        }
    }
}

/// Decode 3D predicted anisotropic gradient flows `(flow_z, flow_y, flow_x)` and cell
/// probability/logit volume `cellprob` into deterministic non-overlapping 3D instance masks.
///
/// Supports full anisotropic Z spacing (`params.anisotropy_z = dz / dxy`), RK2 midpoint or
/// Euler ODE integration, trilinear or nearest-neighbor interpolation, 6- or 26-connected 3D
/// convergence-basin clustering, min-volume filtering (`params.min_size_px`), 3D interior hole
/// filling, 3D Cellpose flow-error rejection, `max_instances` capping, and canonical scanline
/// `(z, y, x)` relabeling.
#[allow(clippy::too_many_arguments)]
pub fn decode_gradient_flows_3d(
    flow_z: &[f32],
    flow_y: &[f32],
    flow_x: &[f32],
    cellprob: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    params: &GradientFlowParams,
) -> EngineResult<GradientFlow3DResult> {
    let effective_iters = validate_params(params)?;
    let n = checked_size_3d(depth, height, width)?;
    validate_slice_len("flow_z", flow_z.len(), n)?;
    validate_slice_len("flow_y", flow_y.len(), n)?;
    validate_slice_len("flow_x", flow_x.len(), n)?;
    validate_slice_len("cellprob", cellprob.len(), n)?;
    validate_all_finite("flow_z", flow_z)?;
    validate_all_finite("flow_y", flow_y)?;
    validate_all_finite("flow_x", flow_x)?;
    validate_all_finite("cellprob", cellprob)?;

    // 1. Collect active foreground voxels in canonical (z, y, x) order.
    let mut active_indices: Vec<usize> = Vec::new();
    for (idx, &p) in cellprob.iter().enumerate() {
        if (p as f64) >= params.cellprob_threshold {
            active_indices.push(idx);
        }
    }

    if active_indices.is_empty() || params.max_instances == 0 {
        let labels = vec![0u32; n];
        let labels_sha256 = hash_u32_labels_sha256(&labels);
        return Ok(GradientFlow3DResult {
            depth,
            height,
            width,
            anisotropy_z: params.anisotropy_z,
            labels,
            instances: Vec::new(),
            object_count: 0,
            rejected_min_size_count: 0,
            rejected_flow_error_count: 0,
            labels_sha256,
        });
    }

    // 2. Anisotropic 3D ODE integration.
    let converged_bins = integrate_flows_3d(
        &active_indices,
        flow_z,
        flow_y,
        flow_x,
        depth,
        height,
        width,
        effective_iters,
        params.step_size,
        params.anisotropy_z,
        params.use_rk2,
        params.interp_bilinear,
    );

    // 3. 3D convergence-basin clustering (6- or 26-connected).
    let (mut labels, num_raw) = cluster_convergence_basins_3d(
        &active_indices,
        &converged_bins,
        depth,
        height,
        width,
        params.connectivity_3d,
    );

    // 4. Min-volume filtering (in voxels).
    let mut raw_counts = vec![0usize; (num_raw as usize) + 1];
    for &lbl in &labels {
        if lbl != 0 {
            raw_counts[lbl as usize] += 1;
        }
    }

    let mut rejected_min_size_count = 0usize;
    let mut keep_raw = vec![false; (num_raw as usize) + 1];
    let mut any_kept = false;
    for raw_id in 1..=(num_raw as usize) {
        if raw_counts[raw_id] == 0 {
            continue;
        }
        if raw_counts[raw_id] < params.min_size_px {
            rejected_min_size_count += 1;
        } else {
            keep_raw[raw_id] = true;
            any_kept = true;
        }
    }

    if !any_kept {
        labels.fill(0);
        let labels_sha256 = hash_u32_labels_sha256(&labels);
        return Ok(GradientFlow3DResult {
            depth,
            height,
            width,
            anisotropy_z: params.anisotropy_z,
            labels,
            instances: Vec::new(),
            object_count: 0,
            rejected_min_size_count,
            rejected_flow_error_count: 0,
            labels_sha256,
        });
    }

    for lbl in &mut labels {
        if *lbl != 0 && !keep_raw[*lbl as usize] {
            *lbl = 0;
        }
    }

    // 5. 3D interior hole filling.
    if params.fill_holes {
        fill_holes_3d(&mut labels, depth, height, width);
    }

    // 6. 3D anisotropic Cellpose flow-error computation & rejection.
    let flow_errors = compute_flow_error_3d(
        &labels,
        flow_z,
        flow_y,
        flow_x,
        depth,
        height,
        width,
        params.anisotropy_z,
    )?;
    let mut rejected_flow_error_count = 0usize;
    let mut rejected_ids: BTreeSet<u32> = BTreeSet::new();
    if params.flow_error_threshold > 0.0 {
        for (&id, &mse) in &flow_errors {
            if !mse.is_finite() || mse > params.flow_error_threshold {
                rejected_ids.insert(id);
                rejected_flow_error_count += 1;
            }
        }
        if !rejected_ids.is_empty() {
            for lbl in &mut labels {
                if *lbl != 0 && rejected_ids.contains(lbl) {
                    *lbl = 0;
                }
            }
        }
    }

    // 7. Measure surviving 3D candidates, enforce `max_instances`, and relabel canonically
    //    (front-to-back z, top-to-bottom y, left-to-right x).
    struct CandidateSummary3D {
        raw_id: u32,
        first_voxel: usize,
        volume_voxels: usize,
        sum_z: u64,
        sum_y: u64,
        sum_x: u64,
        bbox: FlowBBox3D,
        prob_sum: NeumaierSum,
        flow_mse: f64,
    }

    let slice_stride = height * width;
    let mut summaries: BTreeMap<u32, CandidateSummary3D> = BTreeMap::new();
    for z in 0..depth {
        let z_off = z * slice_stride;
        for y in 0..height {
            let y_off = z_off + y * width;
            for x in 0..width {
                let idx = y_off + x;
                let raw_id = labels[idx];
                if raw_id == 0 {
                    continue;
                }
                let prob = cellprob[idx] as f64;
                summaries
                    .entry(raw_id)
                    .and_modify(|s| {
                        s.volume_voxels += 1;
                        s.sum_z += z as u64;
                        s.sum_y += y as u64;
                        s.sum_x += x as u64;
                        if z < s.bbox.min_z {
                            s.bbox.min_z = z;
                        }
                        if y < s.bbox.min_y {
                            s.bbox.min_y = y;
                        }
                        if x < s.bbox.min_x {
                            s.bbox.min_x = x;
                        }
                        if z + 1 > s.bbox.max_z {
                            s.bbox.max_z = z + 1;
                        }
                        if y + 1 > s.bbox.max_y {
                            s.bbox.max_y = y + 1;
                        }
                        if x + 1 > s.bbox.max_x {
                            s.bbox.max_x = x + 1;
                        }
                        s.prob_sum.add(prob);
                    })
                    .or_insert_with(|| {
                        let mut ps = NeumaierSum::new();
                        ps.add(prob);
                        CandidateSummary3D {
                            raw_id,
                            first_voxel: idx,
                            volume_voxels: 1,
                            sum_z: z as u64,
                            sum_y: y as u64,
                            sum_x: x as u64,
                            bbox: FlowBBox3D {
                                min_z: z,
                                min_y: y,
                                min_x: x,
                                max_z: z + 1,
                                max_y: y + 1,
                                max_x: x + 1,
                            },
                            prob_sum: ps,
                            flow_mse: *flow_errors.get(&raw_id).unwrap_or(&0.0),
                        }
                    });
            }
        }
    }

    let mut candidates: Vec<CandidateSummary3D> = summaries.into_values().collect();
    if candidates.len() > params.max_instances {
        candidates.sort_by(|a, b| {
            let ma = a.prob_sum.total() / (a.volume_voxels as f64);
            let mb = b.prob_sum.total() / (b.volume_voxels as f64);
            b.volume_voxels
                .cmp(&a.volume_voxels)
                .then_with(|| match mb.total_cmp(&ma) {
                    Ordering::Equal => a.first_voxel.cmp(&b.first_voxel),
                    other => other,
                })
        });
        candidates.truncate(params.max_instances);
    }

    candidates.sort_by_key(|c| c.first_voxel);

    let mut raw_to_final = vec![0u32; (num_raw as usize) + 1];
    let mut instances = Vec::with_capacity(candidates.len());
    for (idx, c) in candidates.into_iter().enumerate() {
        let final_id = (idx + 1) as u32;
        raw_to_final[c.raw_id as usize] = final_id;
        let vol_f = c.volume_voxels as f64;
        instances.push(GradientFlow3DInstance {
            id: final_id,
            volume_voxels: c.volume_voxels,
            physical_volume_px3: vol_f * params.anisotropy_z,
            centroid_z: (c.sum_z as f64) / vol_f,
            centroid_y: (c.sum_y as f64) / vol_f,
            centroid_x: (c.sum_x as f64) / vol_f,
            bbox: c.bbox,
            mean_cellprob: c.prob_sum.total() / vol_f,
            flow_mse: c.flow_mse,
        });
    }

    for lbl in &mut labels {
        if *lbl != 0 {
            *lbl = raw_to_final[*lbl as usize];
        }
    }

    let object_count = instances.len() as u32;
    let labels_sha256 = hash_u32_labels_sha256(&labels);

    Ok(GradientFlow3DResult {
        depth,
        height,
        width,
        anisotropy_z: params.anisotropy_z,
        labels,
        instances,
        object_count,
        rejected_min_size_count,
        rejected_flow_error_count,
        labels_sha256,
    })
}

// ---------------------------------------------------------------------------
// 8. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_cos, det_sin, PI};

    fn mask_iou_for_id(gt: &[u32], gt_id: u32, pred: &[u32], pred_id: u32) -> f64 {
        let mut inter = 0usize;
        let mut union = 0usize;
        for (&g, &p) in gt.iter().zip(pred.iter()) {
            let gm = g == gt_id;
            let pm = p == pred_id;
            if gm && pm {
                inter += 1;
            }
            if gm || pm {
                union += 1;
            }
        }
        if union == 0 {
            1.0
        } else {
            (inter as f64) / (union as f64)
        }
    }

    fn paint_circle(labels: &mut [u32], h: usize, w: usize, cy: f64, cx: f64, r: f64, id: u32) {
        let r2 = r * r;
        for y in 0..h {
            for x in 0..w {
                let dy = (y as f64) - cy;
                let dx = (x as f64) - cx;
                if dy * dy + dx * dx <= r2 {
                    labels[y * w + x] = id;
                }
            }
        }
    }

    /// Paint a curved non-convex C-shaped / banana phantom via a circular arc of
    /// centerline radius `arc_r`, tube half-width `tube_r`, and angular span `[theta0, theta1]`.
    #[allow(clippy::too_many_arguments)]
    fn paint_banana_2d(
        labels: &mut [u32],
        h: usize,
        w: usize,
        cy: f64,
        cx: f64,
        arc_r: f64,
        tube_r: f64,
        theta0: f64,
        theta1: f64,
        id: u32,
    ) {
        let steps = 160;
        let tube_r2 = tube_r * tube_r;
        let mut spine = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let t = theta0 + (theta1 - theta0) * ((s as f64) / (steps as f64));
            spine.push((cy + arc_r * det_sin(t), cx + arc_r * det_cos(t)));
        }
        for y in 0..h {
            for x in 0..w {
                let fy = y as f64;
                let fx = x as f64;
                let mut inside = false;
                for &(sy, sx) in &spine {
                    let dy = fy - sy;
                    let dx = fx - sx;
                    if dy * dy + dx * dx <= tube_r2 {
                        inside = true;
                        break;
                    }
                }
                if inside {
                    labels[y * w + x] = id;
                }
            }
        }
    }

    fn make_cellprob_from_labels(labels: &[u32], fg_val: f32, bg_val: f32) -> Vec<f32> {
        labels
            .iter()
            .map(|&l| if l > 0 { fg_val } else { bg_val })
            .collect()
    }

    #[test]
    fn test_2d_overlapping_circles_exact_separation_and_canonical_order() {
        let h = 64;
        let w = 80;
        let mut gt = vec![0u32; h * w];
        // Two overlapping/touching circular cells (centers 15 px apart, radius 10 -> 5 px overlap).
        // Cell 1 (left) and Cell 2 (right), plus Cell 3 below.
        // Assign Voronoi partition in the overlap zone so ground-truth cells touch cleanly.
        let centers = [
            (20.0, 22.0, 10.0, 1u32),
            (20.0, 37.0, 10.0, 2u32),
            (46.0, 52.0, 9.0, 3u32),
        ];
        for y in 0..h {
            for x in 0..w {
                let mut best_id = 0u32;
                let mut best_d2 = f64::INFINITY;
                for &(cy, cx, r, id) in &centers {
                    let dy = (y as f64) - cy;
                    let dx = (x as f64) - cx;
                    let d2 = dy * dy + dx * dx;
                    if d2 <= r * r && d2 < best_d2 {
                        best_d2 = d2;
                        best_id = id;
                    }
                }
                gt[y * w + x] = best_id;
            }
        }

        let target = compute_target_flows_2d(&gt, h, w).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 3.0, -3.0);

        let params = GradientFlowParams::default();
        let res =
            decode_gradient_flows_2d(&target.flow_y, &target.flow_x, &cellprob, h, w, &params)
                .unwrap();

        assert_eq!(res.object_count, 3);
        assert_eq!(res.instances.len(), 3);
        assert_eq!(res.rejected_flow_error_count, 0);
        assert_eq!(res.rejected_min_size_count, 0);

        // Verify exact pixel-perfect IoU and canonical top-to-bottom, left-to-right IDs.
        for id in 1..=3u32 {
            let iou = mask_iou_for_id(&gt, id, &res.labels, id);
            assert!(
                iou > 0.999,
                "expected exact separation for cell {id}, got IoU={iou}"
            );
        }
        assert_eq!(res.instances[0].id, 1);
        assert_eq!(res.instances[1].id, 2);
        assert_eq!(res.instances[2].id, 3);
        assert!(res.instances[0].centroid_x < res.instances[1].centroid_x);
        assert!(res.instances[1].centroid_y < res.instances[2].centroid_y);
        for inst in &res.instances {
            assert!(
                inst.flow_mse < 1e-6,
                "expected ~0 flow_mse, got {}",
                inst.flow_mse
            );
            assert!((inst.mean_cellprob - 3.0).abs() < 1e-6);
            assert!(inst.area_px >= 200);
        }
    }

    #[test]
    fn test_2d_nonconvex_banana_and_elongated_cells_exact_separation() {
        // Strongly non-convex C-shaped banana wrapping around a circular cell sitting inside
        // its concavity, PLUS a long thin elongated rod cell (aspect ratio ~8:1).
        // Distance-transform watershed notoriously over-segments bananas and rods; gradient-flow
        // diffusion converges every pixel along the curved interior to its medoid.
        let h = 96;
        let w = 96;
        let mut gt = vec![0u32; h * w];

        // 1. C-shaped banana (top-most, centered at (40, 36), radius 20, thickness ~9 px).
        paint_banana_2d(
            &mut gt,
            h,
            w,
            40.0,
            36.0,
            20.0,
            4.5,
            0.35 * PI,
            1.65 * PI,
            1,
        );
        // 2. Circular cell nested directly inside the banana's concavity (touching or near-touching).
        paint_circle(&mut gt, h, w, 40.0, 42.0, 9.5, 2);
        // 3. Long thin elongated rod cell (length 50 px, width 7 px).
        for y in 74..81 {
            for x in 18..68 {
                gt[y * w + x] = 3;
            }
        }

        // Verify the banana's arithmetic centroid actually falls OUTSIDE the banana (truly non-convex).
        let (mut sy, mut sx, mut cnt) = (0usize, 0usize, 0usize);
        for y in 0..h {
            for x in 0..w {
                if gt[y * w + x] == 1 {
                    sy += y;
                    sx += x;
                    cnt += 1;
                }
            }
        }
        let cy_banana = sy / cnt;
        let cx_banana = sx / cnt;
        assert_ne!(
            gt[cy_banana * w + cx_banana],
            1,
            "banana phantom should be genuinely non-convex with centroid outside mask"
        );

        let target = compute_target_flows_2d(&gt, h, w).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 2.5, -2.5);

        let params = GradientFlowParams {
            n_iter: 240,
            use_rk2: true,
            interp_bilinear: true,
            ..Default::default()
        };
        let res =
            decode_gradient_flows_2d(&target.flow_y, &target.flow_x, &cellprob, h, w, &params)
                .unwrap();

        assert_eq!(
            res.object_count, 3,
            "banana, nested circle, and rod must remain 3 intact cells"
        );
        for id in 1..=3u32 {
            let iou = mask_iou_for_id(&gt, id, &res.labels, id);
            assert!(iou > 0.995, "non-convex cell {id} IoU={iou} should be ~1.0");
        }
        for inst in &res.instances {
            assert!(inst.flow_mse < 1e-4, "flow_mse={} too high", inst.flow_mse);
        }
    }

    #[test]
    fn test_2d_euler_vs_rk2_and_nearest_vs_bilinear_and_diameter_scaling() {
        let h = 64;
        let w = 64;
        let mut gt = vec![0u32; h * w];
        paint_banana_2d(
            &mut gt,
            h,
            w,
            32.0,
            32.0,
            16.0,
            4.5,
            0.25 * PI,
            1.35 * PI,
            1,
        );

        let target = compute_target_flows_2d(&gt, h, w).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 1.0, -1.0);

        for &use_rk2 in &[true, false] {
            for &interp_bilinear in &[true, false] {
                let params = GradientFlowParams {
                    use_rk2,
                    interp_bilinear,
                    n_iter: 100,
                    diameter_px: Some(36.0),
                    ..Default::default()
                };
                let res = decode_gradient_flows_2d(
                    &target.flow_y,
                    &target.flow_x,
                    &cellprob,
                    h,
                    w,
                    &params,
                )
                .unwrap();
                assert_eq!(
                    res.object_count, 1,
                    "failed for rk2={use_rk2}, bilinear={interp_bilinear}"
                );
                let iou = mask_iou_for_id(&gt, 1, &res.labels, 1);
                assert!(
                    iou > 0.98,
                    "IoU={iou} too low for rk2={use_rk2}, bilinear={interp_bilinear}"
                );
            }
        }
    }

    #[test]
    fn test_2d_hole_filling_and_min_size_filtering() {
        let h = 48;
        let w = 48;
        let mut gt = vec![0u32; h * w];
        paint_circle(&mut gt, h, w, 24.0, 24.0, 12.0, 1);
        // Add a tiny 6-pixel noise speck below `min_size_px = 15`.
        for y in 4..6 {
            for x in 4..7 {
                gt[y * w + x] = 2;
            }
        }

        let target = compute_target_flows_2d(&gt, h, w).unwrap();
        let mut cellprob = make_cellprob_from_labels(&gt, 2.0, -2.0);
        // Punch a 3x3 interior cellprob dropout hole inside cell 1.
        for y in 23..26 {
            for x in 23..26 {
                cellprob[y * w + x] = -2.0;
            }
        }

        let params = GradientFlowParams {
            min_size_px: 15,
            fill_holes: true,
            ..Default::default()
        };
        let res =
            decode_gradient_flows_2d(&target.flow_y, &target.flow_x, &cellprob, h, w, &params)
                .unwrap();

        assert_eq!(res.object_count, 1);
        assert_eq!(res.rejected_min_size_count, 1);
        // Interior hole pixels must be filled back to instance 1.
        for y in 23..26 {
            for x in 23..26 {
                assert_eq!(
                    res.labels[y * w + x],
                    1,
                    "hole pixel ({y},{x}) was not filled"
                );
            }
        }
        // Speck must be removed.
        assert_eq!(res.labels[4 * w + 4], 0);
    }

    #[test]
    fn test_2d_flow_error_rejection_corrupted_and_hallucinated_masks() {
        let h = 64;
        let w = 96;
        let mut gt = vec![0u32; h * w];
        // Cell 1: valid cell.
        paint_circle(&mut gt, h, w, 32.0, 22.0, 10.0, 1);
        // Cell 2: hallucinated blob with constant uniform flow pointing right -> drifts to wall.
        paint_circle(&mut gt, h, w, 32.0, 56.0, 10.0, 2);
        // Cell 3: corrupted flow (perpendicular/swirl flow with high MSE).
        paint_circle(&mut gt, h, w, 32.0, 82.0, 8.0, 3);

        let mut flows = compute_target_flows_2d(&gt, h, w).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 3.0, -3.0);

        // Corrupt Cell 2: uniform rightward flow (1.0, 0.0) everywhere in its region.
        for y in 0..h {
            for x in 0..w {
                if gt[y * w + x] == 2 {
                    flows.flow_y[y * w + x] = 0.0;
                    flows.flow_x[y * w + x] = 1.0;
                } else if gt[y * w + x] == 3 {
                    // Corrupt Cell 3: rotate inward flow by 75° (still converges slowly, but MSE >> 0.4).
                    let fy = flows.flow_y[y * w + x] as f64;
                    let fx = flows.flow_x[y * w + x] as f64;
                    let angle = 75.0 * PI / 180.0;
                    let c = det_cos(angle);
                    let s = det_sin(angle);
                    flows.flow_y[y * w + x] = (c * fy - s * fx) as f32;
                    flows.flow_x[y * w + x] = (s * fy + c * fx) as f32;
                }
            }
        }

        // Direct `compute_flow_error_2d` audit:
        let errs = compute_flow_error_2d(&gt, &flows.flow_y, &flows.flow_x, h, w).unwrap();
        assert!(
            errs[&1] < 1e-6,
            "clean cell MSE should be ~0, got {}",
            errs[&1]
        );
        assert!(
            errs[&2] > 1.5,
            "uniform hallucinated flow MSE should be >1.5, got {}",
            errs[&2]
        );
        assert!(
            errs[&3] > 1.0,
            "75-deg corrupted flow MSE should be >1.0, got {}",
            errs[&3]
        );

        // Decode with standard flow_error_threshold = 0.4 -> ONLY Cell 1 survives.
        let params = GradientFlowParams {
            flow_error_threshold: 0.4,
            ..Default::default()
        };
        let res = decode_gradient_flows_2d(&flows.flow_y, &flows.flow_x, &cellprob, h, w, &params)
            .unwrap();
        assert_eq!(
            res.object_count, 1,
            "only clean cell 1 should survive flow-error rejection"
        );
        assert!(res.rejected_flow_error_count >= 1);
        assert!(mask_iou_for_id(&gt, 1, &res.labels, 1) > 0.99);

        // With `flow_error_threshold: 0.0` (disabled), corrupted masks are NOT rejected by flow error.
        let no_reject = GradientFlowParams {
            flow_error_threshold: 0.0,
            ..Default::default()
        };
        let res_unfiltered =
            decode_gradient_flows_2d(&flows.flow_y, &flows.flow_x, &cellprob, h, w, &no_reject)
                .unwrap();
        assert_eq!(res_unfiltered.rejected_flow_error_count, 0);
        assert!(res_unfiltered.object_count >= 2);
    }

    #[test]
    fn test_2d_empty_and_blank_field_zero_fp() {
        let h = 32;
        let w = 32;
        let n = h * w;
        let zeros = vec![0.0_f32; n];
        let low_prob = vec![-2.0_f32; n];

        let params = GradientFlowParams::default();
        let res = decode_gradient_flows_2d(&zeros, &zeros, &low_prob, h, w, &params).unwrap();
        assert_eq!(res.object_count, 0);
        assert!(res.instances.is_empty());
        assert!(res.labels.iter().all(|&l| l == 0));

        // Even if cellprob is all high (`+2.0`), completely zero flow has flow_mse = 1.0 > 0.4 -> 0 FP!
        let high_prob = vec![2.0_f32; n];
        let res_zero_flow =
            decode_gradient_flows_2d(&zeros, &zeros, &high_prob, h, w, &params).unwrap();
        assert_eq!(res_zero_flow.object_count, 0);
        assert!(res_zero_flow.labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn test_2d_max_instances_cap_keeps_largest_in_canonical_order() {
        let h = 64;
        let w = 96;
        let mut gt = vec![0u32; h * w];
        paint_circle(&mut gt, h, w, 20.0, 20.0, 5.0, 1); // small
        paint_circle(&mut gt, h, w, 20.0, 55.0, 11.0, 2); // large
        paint_circle(&mut gt, h, w, 45.0, 35.0, 9.0, 3); // medium

        let target = compute_target_flows_2d(&gt, h, w).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 2.0, -2.0);
        let params = GradientFlowParams {
            max_instances: 2,
            ..Default::default()
        };
        let res =
            decode_gradient_flows_2d(&target.flow_y, &target.flow_x, &cellprob, h, w, &params)
                .unwrap();

        assert_eq!(res.object_count, 2);
        // Should retain large (row 20, col 55) as ID 1 and medium (row 45, col 35) as ID 2.
        assert!(mask_iou_for_id(&gt, 2, &res.labels, 1) > 0.99);
        assert!(mask_iou_for_id(&gt, 3, &res.labels, 2) > 0.99);
    }

    #[test]
    fn test_nan_inf_and_invalid_input_rejection() {
        let h = 16;
        let w = 16;
        let n = h * w;
        let zeros = vec![0.0_f32; n];
        let params = GradientFlowParams::default();

        // NaN in flow_y
        let mut bad_fy = zeros.clone();
        bad_fy[5] = f32::NAN;
        assert!(decode_gradient_flows_2d(&bad_fy, &zeros, &zeros, h, w, &params).is_err());

        // +Inf in flow_x
        let mut bad_fx = zeros.clone();
        bad_fx[10] = f32::INFINITY;
        assert!(decode_gradient_flows_2d(&zeros, &bad_fx, &zeros, h, w, &params).is_err());

        // -Inf in cellprob
        let mut bad_cp = zeros.clone();
        bad_cp[0] = f32::NEG_INFINITY;
        assert!(decode_gradient_flows_2d(&zeros, &zeros, &bad_cp, h, w, &params).is_err());

        // 3D NaN in flow_z
        let d = 4;
        let n3 = d * n;
        let z3 = vec![0.0_f32; n3];
        let mut bad_fz = z3.clone();
        bad_fz[3] = f32::NAN;
        assert!(decode_gradient_flows_3d(&bad_fz, &z3, &z3, &z3, d, h, w, &params).is_err());

        // Invalid parameters
        let bad_params_list = [
            GradientFlowParams {
                cellprob_threshold: f64::NAN,
                ..Default::default()
            },
            GradientFlowParams {
                flow_error_threshold: -0.1,
                ..Default::default()
            },
            GradientFlowParams {
                n_iter: 0,
                ..Default::default()
            },
            GradientFlowParams {
                step_size: 0.0,
                ..Default::default()
            },
            GradientFlowParams {
                anisotropy_z: -1.0,
                ..Default::default()
            },
            GradientFlowParams {
                diameter_px: Some(0.0),
                ..Default::default()
            },
        ];
        for bp in &bad_params_list {
            assert!(decode_gradient_flows_2d(&zeros, &zeros, &zeros, h, w, bp).is_err());
        }

        // Dimension mismatch & zero dimensions
        assert!(decode_gradient_flows_2d(&zeros[..n - 1], &zeros, &zeros, h, w, &params).is_err());
        assert!(decode_gradient_flows_2d(&[], &[], &[], 0, w, &params).is_err());
        assert!(compute_target_flows_3d(&[], 0, 4, 4, 1.0).is_err());
        assert!(compute_target_flows_3d(&[0u32; 16], 2, 2, 4, 0.0).is_err());
    }

    #[test]
    fn test_3d_overlapping_spheres_and_anisotropic_banana_6_and_26_connected() {
        // Test anisotropic 3D volume (anisotropy_z = 2.0, so Z voxels are 2x thicker than XY)
        // containing:
        //  1 & 2: Two overlapping physical spheres (Voronoi touching interface)
        //  3: A curved 3D banana/arc cell spanning multiple Z planes.
        let d = 20;
        let h = 44;
        let w = 48;
        let aniso = 2.0_f64;
        let slice_stride = h * w;
        let mut gt = vec![0u32; d * slice_stride];

        // Spheres in physical coordinates (z * aniso, y, x):
        // Sphere 1: center (6.0 * 2 = 12, 14, 15), physical radius 7.5
        // Sphere 2: center (6.0 * 2 = 12, 14, 26), physical radius 7.5 (overlap 4 px in x)
        let spheres = [(6.0, 14.0, 15.0, 7.5, 1u32), (6.0, 14.0, 26.0, 7.5, 2u32)];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let mut best_id = 0u32;
                    let mut best_d2 = f64::INFINITY;
                    for &(cz, cy, cx, r, id) in &spheres {
                        let dz = ((z as f64) - cz) * aniso;
                        let dy = (y as f64) - cy;
                        let dx = (x as f64) - cx;
                        let d2 = dz * dz + dy * dy + dx * dx;
                        if d2 <= r * r && d2 < best_d2 {
                            best_d2 = d2;
                            best_id = id;
                        }
                    }
                    if best_id != 0 {
                        gt[z * slice_stride + y * w + x] = best_id;
                    }
                }
            }
        }

        // 3D curved banana/crescent in lower half (z around 13, sweeping in y-x and tilting in z).
        let steps = 80;
        let mut spine = Vec::with_capacity(steps + 1);
        for s in 0..=steps {
            let frac = (s as f64) / (steps as f64);
            let t = 0.25 * PI + 0.9 * PI * frac;
            let sz = 11.5 + 3.0 * det_sin(PI * frac);
            let sy = 31.0 + 9.0 * det_sin(t);
            let sx = 24.0 + 11.0 * det_cos(t);
            spine.push((sz, sy, sx));
        }
        let tube_r2 = 4.2 * 4.2;
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let idx = z * slice_stride + y * w + x;
                    if gt[idx] != 0 {
                        continue;
                    }
                    for &(sz, sy, sx) in &spine {
                        let dz = ((z as f64) - sz) * aniso;
                        let dy = (y as f64) - sy;
                        let dx = (x as f64) - sx;
                        if dz * dz + dy * dy + dx * dx <= tube_r2 {
                            gt[idx] = 3;
                            break;
                        }
                    }
                }
            }
        }

        let target = compute_target_flows_3d(&gt, d, h, w, aniso).unwrap();
        let cellprob = make_cellprob_from_labels(&gt, 3.0, -3.0);

        for &conn in &[Connectivity3d::Six, Connectivity3d::TwentySix] {
            let params = GradientFlowParams {
                anisotropy_z: aniso,
                n_iter: 160,
                use_rk2: true,
                interp_bilinear: true,
                min_size_px: 20,
                connectivity_3d: conn,
                ..Default::default()
            };
            let res = decode_gradient_flows_3d(
                &target.flow_z,
                &target.flow_y,
                &target.flow_x,
                &cellprob,
                d,
                h,
                w,
                &params,
            )
            .unwrap();

            assert_eq!(
                res.object_count, 3,
                "expected 3 3D objects for conn={conn:?}"
            );
            assert_eq!(res.anisotropy_z, aniso);
            for id in 1..=3u32 {
                let iou = mask_iou_for_id(&gt, id, &res.labels, id);
                assert!(iou > 0.99, "3D object {id} IoU={iou} for conn={conn:?}");
            }
            for inst in &res.instances {
                assert!(
                    inst.flow_mse < 1e-5,
                    "3D flow_mse={} too high",
                    inst.flow_mse
                );
                assert!(
                    (inst.physical_volume_px3 - (inst.volume_voxels as f64) * aniso).abs() < 1e-9
                );
            }
        }

        // Verify 3D flow-error rejection on a corrupted volume (corrupt sphere 2).
        let mut bad_fz = target.flow_z.clone();
        let mut bad_fy = target.flow_y.clone();
        let mut bad_fx = target.flow_x.clone();
        for i in 0..gt.len() {
            if gt[i] == 2 {
                bad_fz[i] = 0.0;
                bad_fy[i] = 0.0;
                bad_fx[i] = 1.0; // uniform hallucinated drift
            }
        }
        let params = GradientFlowParams {
            anisotropy_z: aniso,
            n_iter: 120,
            min_size_px: 20,
            flow_error_threshold: 0.4,
            ..Default::default()
        };
        let res_rej =
            decode_gradient_flows_3d(&bad_fz, &bad_fy, &bad_fx, &cellprob, d, h, w, &params)
                .unwrap();
        assert_eq!(
            res_rej.object_count, 2,
            "corrupted sphere 2 must be rejected in 3D"
        );
        assert!(res_rej.rejected_flow_error_count >= 1);
    }

    #[test]
    fn test_3d_empty_field_zero_fp() {
        let (d, h, w) = (8, 16, 16);
        let n = d * h * w;
        let zeros = vec![0.0_f32; n];
        let low = vec![-1.0_f32; n];
        let params = GradientFlowParams::default();

        let res = decode_gradient_flows_3d(&zeros, &zeros, &zeros, &low, d, h, w, &params).unwrap();
        assert_eq!(res.object_count, 0);
        assert!(res.instances.is_empty());
        assert!(res.labels.iter().all(|&l| l == 0));
    }

    #[test]
    fn test_exact_bit_determinism_2d_and_3d() {
        let h = 48;
        let w = 48;
        let mut gt2 = vec![0u32; h * w];
        paint_circle(&mut gt2, h, w, 16.0, 16.0, 8.0, 1);
        paint_banana_2d(&mut gt2, h, w, 30.0, 30.0, 11.0, 3.5, 0.2 * PI, 1.2 * PI, 2);

        let f2_a = compute_target_flows_2d(&gt2, h, w).unwrap();
        let f2_b = compute_target_flows_2d(&gt2, h, w).unwrap();
        assert!(f2_a
            .flow_y
            .iter()
            .zip(f2_b.flow_y.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(f2_a
            .flow_x
            .iter()
            .zip(f2_b.flow_x.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let cp2 = make_cellprob_from_labels(&gt2, 2.0, -2.0);
        let params = GradientFlowParams::default();
        let r2_a =
            decode_gradient_flows_2d(&f2_a.flow_y, &f2_a.flow_x, &cp2, h, w, &params).unwrap();
        let r2_b =
            decode_gradient_flows_2d(&f2_b.flow_y, &f2_b.flow_x, &cp2, h, w, &params).unwrap();
        assert_eq!(r2_a.labels, r2_b.labels);
        assert_eq!(r2_a.labels_sha256, r2_b.labels_sha256);
        assert_eq!(r2_a.instances, r2_b.instances);

        // 3D exact bit determinism
        let (d3, h3, w3) = (10, 20, 20);
        let mut gt3 = vec![0u32; d3 * h3 * w3];
        for z in 2..8 {
            for y in 5..15 {
                for x in 5..15 {
                    let dz = (z as f64) - 5.0;
                    let dy = (y as f64) - 10.0;
                    let dx = (x as f64) - 10.0;
                    if dz * dz + dy * dy + dx * dx <= 16.0 {
                        gt3[z * h3 * w3 + y * w3 + x] = 1;
                    }
                }
            }
        }
        let f3_a = compute_target_flows_3d(&gt3, d3, h3, w3, 1.5).unwrap();
        let f3_b = compute_target_flows_3d(&gt3, d3, h3, w3, 1.5).unwrap();
        assert!(f3_a
            .flow_z
            .iter()
            .zip(f3_b.flow_z.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(f3_a
            .flow_y
            .iter()
            .zip(f3_b.flow_y.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        assert!(f3_a
            .flow_x
            .iter()
            .zip(f3_b.flow_x.iter())
            .all(|(a, b)| a.to_bits() == b.to_bits()));

        let cp3 = make_cellprob_from_labels(&gt3, 2.0, -2.0);
        let p3 = GradientFlowParams {
            anisotropy_z: 1.5,
            n_iter: 80,
            ..Default::default()
        };
        let r3_a = decode_gradient_flows_3d(
            &f3_a.flow_z,
            &f3_a.flow_y,
            &f3_a.flow_x,
            &cp3,
            d3,
            h3,
            w3,
            &p3,
        )
        .unwrap();
        let r3_b = decode_gradient_flows_3d(
            &f3_b.flow_z,
            &f3_b.flow_y,
            &f3_b.flow_x,
            &cp3,
            d3,
            h3,
            w3,
            &p3,
        )
        .unwrap();
        assert_eq!(r3_a.labels, r3_b.labels);
        assert_eq!(r3_a.labels_sha256, r3_b.labels_sha256);
        assert_eq!(r3_a.instances, r3_b.instances);
    }
}
