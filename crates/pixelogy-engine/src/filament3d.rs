//! 3D Filament, Vascular & Dendritic Spine Tracer with Exact 3D Sholl Analysis.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed, `BTreeMap`-ordered for
//! 0-bit deterministic parity between native desktop/HPC and `wasm32-unknown-unknown`.
//!
//! Features:
//! - Multi-scale 3D Frangi tubularity scoring + centerline-weighted 26-connected
//!   Dijkstra / Fast-Marching minimal-cost graph from physical soma seeds.
//! - APP2-style iterative farthest-tip extraction with volumetric tube-coverage
//!   suppression, length pruning, and degree-2 centerline smoothing (preserving exact
//!   roots, branch junctions, and endpoints while eliminating digital staircase bias).
//! - Directed `FilamentTree3D` with 3D physical `(x, y, z)` µm coordinates, local
//!   estimated lumen/neurite radius `r_um`, `parent_idx`, Horton–Strahler order,
//!   centrifugal branch order, per-branch length, tortuosity, total cable length,
//!   frustum volume, and lateral surface area.
//! - Exact concentric 3D Sholl analysis (`compute_sholl_3d`) with convexity-exact
//!   segment–sphere crossing counts, critical radius, max intersections, enclosing
//!   radius, and Schoenen ramification index.
//! - Imaris-class 3D dendritic spine morphology classifier (`classify_dendritic_spines_3d`)
//!   mapping 3D protrusions to `SpineClass::{Mushroom, Stubby, Thin, Filopodia}` with
//!   exact dendrite-tree attachment point, branch order, and geodesic soma distance.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_ceil, det_fabs, det_round, det_sqrt, NeumaierSum, PI};
use crate::microscopy::threshold_otsu;
use crate::objects3d::euclidean_distance_transform_3d;
use crate::vesselness::{frangi_vesselness_3d, FrangiParams, VesselPolarity};

// ---------------------------------------------------------------------------
// 1. Parameters & Output Types
// ---------------------------------------------------------------------------

fn default_filament_sigmas_um() -> Vec<f64> {
    vec![1.0, 1.5, 2.5]
}
fn default_tubularity_threshold() -> f64 {
    0.15
}
fn default_tubularity_weight() -> f64 {
    0.65
}
fn default_min_branch_length_um() -> f64 {
    3.0
}
fn default_coverage_radius_factor() -> f64 {
    1.5
}
fn default_smooth_iterations() -> usize {
    4
}
fn default_max_branches() -> usize {
    2048
}
fn default_bright_tubes() -> bool {
    true
}

/// Configuration parameters for 3D filament / neurite / vascular tracing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilamentTraceParams {
    /// Physical Gaussian scales $\sigma$ in µm for multi-scale 3D Frangi tubularity scoring.
    #[serde(default = "default_filament_sigmas_um")]
    pub sigmas_um: Vec<f64>,
    /// Optional explicit foreground intensity threshold. When `None`, auto-thresholds via Otsu.
    #[serde(default)]
    pub intensity_threshold: Option<f32>,
    /// Minimum Frangi vesselness response `[0, 1]` allowed to bridge dimly lit tubular voxels
    /// (default `0.15`).
    #[serde(default = "default_tubularity_threshold")]
    pub tubularity_threshold: f64,
    /// Relative weight of Frangi tubularity vs normalized intensity in the tracing speed field
    /// (`[0.0, 1.0]`, default `0.65`).
    #[serde(default = "default_tubularity_weight")]
    pub tubularity_weight: f64,
    /// Minimum physical branch length in µm required to retain a traced branch (default `3.0`).
    #[serde(default = "default_min_branch_length_um")]
    pub min_branch_length_um: f64,
    /// Multiplier on local tube radius `r_um` when marking traced volume as covered to suppress
    /// redundant parallel twigs (APP2 rule, default `1.5`).
    #[serde(default = "default_coverage_radius_factor")]
    pub coverage_radius_factor: f64,
    /// Number of degree-2 centerline Laplacian smoothing iterations (roots, branch points, and
    /// tips remain pinned; default `4`).
    #[serde(default = "default_smooth_iterations")]
    pub smooth_iterations: usize,
    /// Safety cap on the number of traced branches (default `2048`).
    #[serde(default = "default_max_branches")]
    pub max_branches: usize,
    /// `true` for bright fluorescence neurites/vessels on dark background (default); `false` for
    /// dark tubes on bright background.
    #[serde(default = "default_bright_tubes")]
    pub bright_tubes: bool,
}

impl Default for FilamentTraceParams {
    fn default() -> Self {
        Self {
            sigmas_um: default_filament_sigmas_um(),
            intensity_threshold: None,
            tubularity_threshold: default_tubularity_threshold(),
            tubularity_weight: default_tubularity_weight(),
            min_branch_length_um: default_min_branch_length_um(),
            coverage_radius_factor: default_coverage_radius_factor(),
            smooth_iterations: default_smooth_iterations(),
            max_branches: default_max_branches(),
            bright_tubes: default_bright_tubes(),
        }
    }
}

/// A single directed node along a traced 3D filament tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilamentNode3D {
    /// Zero-based index of this node in `FilamentTree3D::nodes`.
    pub id: usize,
    /// Physical 3D position `[x_um, y_um, z_um]` in µm.
    pub position_um: [f64; 3],
    /// Local estimated neurite / vessel lumen radius in µm.
    pub radius_um: f64,
    /// Parent node index (`None` for soma root nodes).
    pub parent_idx: Option<usize>,
    /// Deterministic sorted child node indices.
    pub children: Vec<usize>,
    /// Horton–Strahler order (`1` at terminal branches; increments when `>= 2` children share
    /// the maximum child order).
    pub strahler_order: u32,
    /// Centrifugal (Imaris / Uylings) branch order (`0` at soma root, `1` on primary neurites,
    /// incrementing by `+1` after each non-root bifurcation).
    pub centrifugal_order: u32,
    /// Cumulative physical geodesic path length along the tree from the soma root in µm.
    pub distance_from_soma_um: f64,
}

/// A maximal unbranched filament segment between two topological nodes (root, bifurcation, or tip).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilamentBranch3D {
    pub branch_id: usize,
    pub start_node_idx: usize,
    pub end_node_idx: usize,
    pub node_indices: Vec<usize>,
    /// Exact arc length along the segment edges in µm.
    pub length_um: f64,
    /// Straight-line Euclidean chord distance between `start_node_idx` and `end_node_idx` in µm.
    pub euclidean_length_um: f64,
    /// Tortuosity ratio `length_um / euclidean_length_um` (`>= 1.0`, `1.0` for straight segments).
    pub tortuosity: f64,
    /// Mean local radius along this branch in µm.
    pub mean_radius_um: f64,
    /// Horton–Strahler order of this branch segment.
    pub strahler_order: u32,
    /// Centrifugal branch order of this branch segment (`1` = primary trunk, `2` = secondary, ...).
    pub centrifugal_order: u32,
}

/// Complete traced 3D directed filament / neurite / vascular tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FilamentTree3D {
    pub nodes: Vec<FilamentNode3D>,
    pub branches: Vec<FilamentBranch3D>,
    pub root_indices: Vec<usize>,
    pub branch_point_indices: Vec<usize>,
    pub terminal_indices: Vec<usize>,
    /// Exact total cable length summed over all tree edges in µm.
    pub total_cable_length_um: f64,
    /// Length-weighted mean branch tortuosity (`>= 1.0`).
    pub mean_tortuosity: f64,
    pub max_strahler_order: u32,
    pub max_centrifugal_order: u32,
    pub mean_radius_um: f64,
    /// Exact conical-frustum filament volume summed across all tree edges in µm³.
    pub total_volume_um3: f64,
    /// Exact conical-frustum lateral surface area summed across all tree edges in µm².
    pub total_surface_area_um2: f64,
}

/// Single concentric 3D Sholl sphere measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sholl3DBin {
    pub radius_um: f64,
    pub intersections: usize,
}

/// Complete 3D Sholl morphometric profile.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sholl3DReport {
    pub origin_um: [f64; 3],
    pub bins: Vec<Sholl3DBin>,
    /// Peak intersection count $N_{\max}$ across all evaluated Sholl spheres.
    pub max_intersections: usize,
    /// Critical radius $r_c$ in µm achieving `max_intersections`.
    pub critical_radius_um: f64,
    /// Largest evaluated Sholl sphere radius with `intersections > 0` in µm.
    pub enclosing_radius_um: f64,
    /// Number of primary neurites emerging from the soma $N_{\text{primary}}$.
    pub primary_branches: usize,
    /// Schoenen ramification index $RI = N_{\max} / N_{\text{primary}}$.
    pub schoenen_ramification_index: f64,
    /// Sum of intersections across all evaluated radii.
    pub sum_intersections: usize,
}

/// Canonical 4-class 3D dendritic spine morphological taxonomy (Harris 1992 / Imaris).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpineClass {
    /// Bulbous head significantly wider than its constricted neck.
    Mushroom,
    /// Short, wide protrusion without a distinct constricted neck.
    Stubby,
    /// Elongated thin spine with a modest head, shorter than filopodia.
    Thin,
    /// Long, slender, headless motile protrusion.
    Filopodia,
}

/// Input 3D dendritic spine protrusion candidate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpineCandidate3D {
    pub id: u32,
    /// Physical base attachment coordinate `[x_um, y_um, z_um]` near the dendrite shaft.
    pub base_um: [f64; 3],
    /// Physical distal tip coordinate `[x_um, y_um, z_um]`.
    pub tip_um: [f64; 3],
    /// Physical spine head center coordinate `[x_um, y_um, z_um]`.
    pub head_center_um: [f64; 3],
    /// Measured spine length in µm (if `<= 0.0`, computed as `||tip_um - base_um||`).
    pub length_um: f64,
    /// Maximum spine head diameter in µm.
    pub head_diameter_um: f64,
    /// Minimum / mean spine neck diameter in µm.
    pub neck_diameter_um: f64,
    /// Optional measured 3D spine volume in µm³.
    #[serde(default)]
    pub volume_um3: Option<f64>,
}

fn default_mushroom_min_hn() -> f64 {
    1.5
}
fn default_mushroom_min_head() -> f64 {
    0.45
}
fn default_filopodia_min_len() -> f64 {
    2.0
}
fn default_filopodia_min_lh() -> f64 {
    3.0
}
fn default_stubby_max_lh() -> f64 {
    1.2
}
fn default_stubby_max_len() -> f64 {
    1.2
}

/// Threshold parameters for 3D dendritic spine classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpineClassificationParams {
    /// Minimum `head_diameter / neck_diameter` ratio for `Mushroom` (default `1.5`).
    #[serde(default = "default_mushroom_min_hn")]
    pub mushroom_min_head_to_neck_ratio: f64,
    /// Minimum head diameter in µm for `Mushroom` (default `0.45`).
    #[serde(default = "default_mushroom_min_head")]
    pub mushroom_min_head_diameter_um: f64,
    /// Minimum total spine length in µm for `Filopodia` (default `2.0`).
    #[serde(default = "default_filopodia_min_len")]
    pub filopodia_min_length_um: f64,
    /// Minimum `length / head_diameter` ratio for `Filopodia` (default `3.0`).
    #[serde(default = "default_filopodia_min_lh")]
    pub filopodia_min_length_to_head_ratio: f64,
    /// Maximum `length / head_diameter` ratio for `Stubby` (default `1.2`).
    #[serde(default = "default_stubby_max_lh")]
    pub stubby_max_length_to_head_ratio: f64,
    /// Maximum total length in µm for `Stubby` (default `1.2`).
    #[serde(default = "default_stubby_max_len")]
    pub stubby_max_length_um: f64,
}

impl Default for SpineClassificationParams {
    fn default() -> Self {
        Self {
            mushroom_min_head_to_neck_ratio: default_mushroom_min_hn(),
            mushroom_min_head_diameter_um: default_mushroom_min_head(),
            filopodia_min_length_um: default_filopodia_min_len(),
            filopodia_min_length_to_head_ratio: default_filopodia_min_lh(),
            stubby_max_length_to_head_ratio: default_stubby_max_lh(),
            stubby_max_length_um: default_stubby_max_len(),
        }
    }
}

/// Classified 3D dendritic spine with morphometric ratios and dendrite-tree attachment metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifiedSpine3D {
    pub id: u32,
    pub spine_class: SpineClass,
    pub length_um: f64,
    pub head_diameter_um: f64,
    pub neck_diameter_um: f64,
    pub head_to_neck_ratio: f64,
    pub length_to_head_ratio: f64,
    pub attachment_node_idx: usize,
    pub attachment_point_um: [f64; 3],
    pub attachment_branch_order: u32,
    pub distance_to_dendrite_um: f64,
    pub distance_from_soma_um: f64,
    pub volume_um3: Option<f64>,
}

/// Aggregate 3D dendritic spine classification summary over a dendrite tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpineClassificationSummary {
    pub spines: Vec<ClassifiedSpine3D>,
    pub counts_by_class: BTreeMap<SpineClass, usize>,
    pub total_spines: usize,
    /// Linear spine density (spines per 10 µm of dendrite cable length).
    pub spine_density_per_10um: f64,
}

// ---------------------------------------------------------------------------
// 2. Geometry & Validation Helpers
// ---------------------------------------------------------------------------

#[inline]
fn dist3(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    det_sqrt(dx * dx + dy * dy + dz * dz)
}

#[inline]
fn dist3_sq(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

fn validate_dims_3d(dims: [usize; 3], len: usize, label: &str) -> EngineResult<usize> {
    let [w, h, d] = dims;
    let total = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("{label}: invalid 3D dimensions {w}x{h}x{d}"))
        })?;
    if len != total {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{w}x{h}x{d} ({total})"),
            actual: len.to_string(),
        });
    }
    Ok(total)
}

fn validate_voxel_um(voxel_um: [f64; 3], label: &str) -> EngineResult<()> {
    for (axis, &v) in voxel_um.iter().enumerate() {
        if !v.is_finite() || v <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "{label}: voxel_um[{axis}] must be finite and > 0 (got {v})"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 3. Deterministic 26-Connected Dijkstra & APP2-Style Tree Extraction
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DijkstraEntry {
    cost_bits: u64,
    voxel_idx: usize,
}

impl Ord for DijkstraEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap via reversed comparison; tie-break deterministically by smallest voxel_idx.
        other
            .cost_bits
            .cmp(&self.cost_bits)
            .then_with(|| other.voxel_idx.cmp(&self.voxel_idx))
    }
}

impl PartialOrd for DijkstraEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[inline]
fn decode_xyz(idx: usize, w: usize, wh: usize) -> (usize, usize, usize) {
    let z = idx / wh;
    let rem = idx - z * wh;
    let y = rem / w;
    let x = rem - y * w;
    (x, y, z)
}

/// Mark all voxels inside the physical sphere of radius `radius_um` centered at voxel `center_idx`
/// as `covered`, updating `owner_node` whenever `node_id` is closer than the previous owner.
#[allow(clippy::too_many_arguments)]
fn mark_tube_coverage(
    center_idx: usize,
    node_id: usize,
    radius_um: f64,
    dims: [usize; 3],
    voxel_um: [f64; 3],
    covered: &mut [bool],
    owner_node: &mut [Option<usize>],
    owner_dist2: &mut [f64],
) {
    let [w, h, d] = dims;
    let wh = w * h;
    let [dx, dy, dz] = voxel_um;
    let (cx, cy, cz) = decode_xyz(center_idx, w, wh);

    let rx = (det_ceil(radius_um / dx) as isize).max(1);
    let ry = (det_ceil(radius_um / dy) as isize).max(1);
    let rz = (det_ceil(radius_um / dz) as isize).max(1);
    let r2 = radius_um * radius_um;

    let x0 = (cx as isize - rx).max(0) as usize;
    let x1 = (cx as isize + rx).min((w - 1) as isize) as usize;
    let y0 = (cy as isize - ry).max(0) as usize;
    let y1 = (cy as isize + ry).min((h - 1) as isize) as usize;
    let z0 = (cz as isize - rz).max(0) as usize;
    let z1 = (cz as isize + rz).min((d - 1) as isize) as usize;

    for z in z0..=z1 {
        let pz = ((z as f64) - (cz as f64)) * dz;
        let pz2 = pz * pz;
        let zb = z * wh;
        for y in y0..=y1 {
            let py = ((y as f64) - (cy as f64)) * dy;
            let pyz2 = pz2 + py * py;
            if pyz2 > r2 {
                continue;
            }
            let yb = zb + y * w;
            for x in x0..=x1 {
                let px = ((x as f64) - (cx as f64)) * dx;
                let d2 = pyz2 + px * px;
                if d2 <= r2 {
                    let idx = yb + x;
                    covered[idx] = true;
                    if d2 < owner_dist2[idx] - 1e-12
                        || (det_fabs(d2 - owner_dist2[idx]) <= 1e-12
                            && owner_node[idx].is_none_or(|prev| node_id < prev))
                    {
                        owner_dist2[idx] = d2;
                        owner_node[idx] = Some(node_id);
                    }
                }
            }
        }
    }
}

/// Internal raw node used during tree construction, pruning, and smoothing.
#[derive(Debug, Clone)]
struct RawNode {
    pos: [f64; 3],
    radius: f64,
    parent: Option<usize>,
    alive: bool,
}

/// Finalize a list of `RawNode`s (applying terminal branch pruning, topological compaction,
/// degree-2 centerline smoothing, Horton–Strahler & centrifugal order computation, and exact
/// branch / volume / surface area summaries) into a [`FilamentTree3D`].
fn finalize_filament_tree(
    mut raw: Vec<RawNode>,
    min_branch_length_um: f64,
    smooth_iterations: usize,
) -> FilamentTree3D {
    // 1. Iteratively prune any terminal branch (from a non-root branch point to a leaf)
    //    whose total arc length is shorter than `min_branch_length_um`.
    loop {
        let n = raw.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, node) in raw.iter().enumerate() {
            if !node.alive {
                continue;
            }
            if let Some(p) = node.parent {
                if raw[p].alive {
                    children[p].push(i);
                }
            }
        }

        // Find shortest prunable terminal twig originating at a branch point (degree >= 2).
        let mut shortest_twig: Option<(f64, Vec<usize>)> = None;
        for i in 0..n {
            if !raw[i].alive || raw[i].parent.is_none() || !children[i].is_empty() {
                continue;
            }
            // Walk up from leaf `i` until hitting a root or branch point (`children.len() >= 2`).
            let mut twig_nodes = Vec::new();
            let mut len = NeumaierSum::new();
            let mut cur = i;
            let mut hit_branch_point = false;
            while let Some(p) = raw[cur].parent {
                twig_nodes.push(cur);
                len.add(dist3(raw[cur].pos, raw[p].pos));
                if raw[p].parent.is_none() {
                    // Do not delete a primary root-to-tip branch if it's the only child of root.
                    if children[p].len() >= 2 {
                        hit_branch_point = true;
                    }
                    break;
                }
                if children[p].len() >= 2 {
                    hit_branch_point = true;
                    break;
                }
                cur = p;
            }
            let twig_len = len.total();
            if hit_branch_point && twig_len < min_branch_length_um {
                let replace = match &shortest_twig {
                    None => true,
                    Some((best_len, _)) => twig_len < *best_len - 1e-12,
                };
                if replace {
                    shortest_twig = Some((twig_len, twig_nodes));
                }
            }
        }

        match shortest_twig {
            Some((_, to_kill)) => {
                for idx in to_kill {
                    raw[idx].alive = false;
                }
            }
            None => break,
        }
    }

    // 2. Compact surviving nodes in deterministic pre-order traversal from roots.
    let n_raw = raw.len();
    let mut raw_children: Vec<Vec<usize>> = vec![Vec::new(); n_raw];
    let mut raw_roots = Vec::new();
    for (i, node) in raw.iter().enumerate() {
        if !node.alive {
            continue;
        }
        match node.parent {
            None => raw_roots.push(i),
            Some(p) if raw[p].alive => raw_children[p].push(i),
            Some(_) => {}
        }
    }
    for ch in &mut raw_children {
        ch.sort_unstable();
    }

    let mut old_to_new: Vec<Option<usize>> = vec![None; n_raw];
    let mut compact: Vec<RawNode> = Vec::new();
    let mut stack: Vec<(usize, Option<usize>)> = Vec::new();

    for &r in raw_roots.iter().rev() {
        stack.push((r, None));
    }
    while let Some((old_idx, new_parent)) = stack.pop() {
        let new_id = compact.len();
        old_to_new[old_idx] = Some(new_id);
        compact.push(RawNode {
            pos: raw[old_idx].pos,
            radius: raw[old_idx].radius,
            parent: new_parent,
            alive: true,
        });
        for &c in raw_children[old_idx].iter().rev() {
            stack.push((c, Some(new_id)));
        }
    }

    let n = compact.len();
    if n == 0 {
        return FilamentTree3D {
            nodes: Vec::new(),
            branches: Vec::new(),
            root_indices: Vec::new(),
            branch_point_indices: Vec::new(),
            terminal_indices: Vec::new(),
            total_cable_length_um: 0.0,
            mean_tortuosity: 1.0,
            max_strahler_order: 0,
            max_centrifugal_order: 0,
            mean_radius_um: 0.0,
            total_volume_um3: 0.0,
            total_surface_area_um2: 0.0,
        };
    }

    let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut root_indices = Vec::new();
    for (i, node) in compact.iter().enumerate() {
        match node.parent {
            None => root_indices.push(i),
            Some(p) => children[p].push(i),
        }
    }
    for ch in &mut children {
        ch.sort_unstable();
    }

    // 3. Degree-2 centerline smoothing (roots, branch points, and terminal tips stay pinned).
    if smooth_iterations > 0 {
        let mut scratch: Vec<[f64; 3]> = compact.iter().map(|node| node.pos).collect();
        for _ in 0..smooth_iterations {
            for i in 0..n {
                if let Some(p) = compact[i].parent {
                    if children[i].len() == 1 {
                        let c = children[i][0];
                        let cur = compact[i].pos;
                        let prev = compact[p].pos;
                        let next = compact[c].pos;
                        scratch[i] = [
                            0.5 * cur[0] + 0.25 * (prev[0] + next[0]),
                            0.5 * cur[1] + 0.25 * (prev[1] + next[1]),
                            0.5 * cur[2] + 0.25 * (prev[2] + next[2]),
                        ];
                    } else {
                        scratch[i] = compact[i].pos;
                    }
                } else {
                    scratch[i] = compact[i].pos;
                }
            }
            for i in 0..n {
                compact[i].pos = scratch[i];
            }
        }
    }

    // 4. Compute cumulative distance from soma & centrifugal order (top-down pre-order:
    //    because `compact` was built in pre-order, `parent < i` holds for every node!).
    let mut dist_soma = vec![0.0_f64; n];
    let mut centrifugal = vec![0u32; n];
    for i in 0..n {
        if let Some(p) = compact[i].parent {
            let step = dist3(compact[i].pos, compact[p].pos);
            dist_soma[i] = dist_soma[p] + step;
            centrifugal[i] = if compact[p].parent.is_none() {
                1
            } else if children[p].len() >= 2 {
                centrifugal[p] + 1
            } else {
                centrifugal[p]
            };
        } else {
            dist_soma[i] = 0.0;
            centrifugal[i] = 0;
        }
    }

    // 5. Compute Horton–Strahler order (bottom-up reverse pre-order: children always have idx > i!).
    let mut strahler = vec![1u32; n];
    for i in (0..n).rev() {
        if children[i].is_empty() {
            strahler[i] = 1;
        } else {
            let mut max_c = 0u32;
            let mut count_max = 0usize;
            for &c in &children[i] {
                let sc = strahler[c];
                if sc > max_c {
                    max_c = sc;
                    count_max = 1;
                } else if sc == max_c {
                    count_max += 1;
                }
            }
            strahler[i] = if count_max >= 2 { max_c + 1 } else { max_c };
        }
    }

    let mut branch_point_indices = Vec::new();
    let mut terminal_indices = Vec::new();
    let mut nodes = Vec::with_capacity(n);
    let mut radius_sum = NeumaierSum::new();
    let mut max_strahler_order = 0u32;
    let mut max_centrifugal_order = 0u32;

    for i in 0..n {
        if compact[i].parent.is_some() {
            if children[i].len() >= 2 {
                branch_point_indices.push(i);
            } else if children[i].is_empty() {
                terminal_indices.push(i);
            }
        }
        radius_sum.add(compact[i].radius);
        if strahler[i] > max_strahler_order {
            max_strahler_order = strahler[i];
        }
        if centrifugal[i] > max_centrifugal_order {
            max_centrifugal_order = centrifugal[i];
        }
        nodes.push(FilamentNode3D {
            id: i,
            position_um: compact[i].pos,
            radius_um: compact[i].radius,
            parent_idx: compact[i].parent,
            children: children[i].clone(),
            strahler_order: strahler[i],
            centrifugal_order: centrifugal[i],
            distance_from_soma_um: dist_soma[i],
        });
    }

    // 6. Compute exact total cable length, conical frustum volume & surface area over all edges.
    let mut total_cable = NeumaierSum::new();
    let mut total_vol = NeumaierSum::new();
    let mut total_area = NeumaierSum::new();
    for i in 0..n {
        if let Some(p) = nodes[i].parent_idx {
            let h = dist3(nodes[i].position_um, nodes[p].position_um);
            let r1 = nodes[p].radius_um.max(0.0);
            let r2 = nodes[i].radius_um.max(0.0);
            total_cable.add(h);
            total_vol.add((PI * h / 3.0) * (r1 * r1 + r1 * r2 + r2 * r2));
            let slant = det_sqrt(h * h + (r1 - r2) * (r1 - r2));
            total_area.add(PI * (r1 + r2) * slant);
        }
    }

    // 7. Decompose into maximal unbranched segments (`FilamentBranch3D`).
    let mut branches = Vec::new();
    let mut tort_num = NeumaierSum::new();
    let mut tort_den = NeumaierSum::new();

    for start in 0..n {
        let is_branch_origin =
            nodes[start].parent_idx.is_none() || nodes[start].children.len() >= 2;
        if !is_branch_origin {
            continue;
        }
        for &first_child in &nodes[start].children {
            let mut seg_nodes = vec![start, first_child];
            let mut cur = first_child;
            while nodes[cur].children.len() == 1 {
                let next = nodes[cur].children[0];
                seg_nodes.push(next);
                cur = next;
            }
            let end = cur;
            let mut seg_len = NeumaierSum::new();
            let mut seg_rad = NeumaierSum::new();
            seg_rad.add(nodes[start].radius_um);
            for win in seg_nodes.windows(2) {
                seg_len.add(dist3(nodes[win[0]].position_um, nodes[win[1]].position_um));
                seg_rad.add(nodes[win[1]].radius_um);
            }
            let length_um = seg_len.total();
            let euclidean_length_um = dist3(nodes[start].position_um, nodes[end].position_um);
            let tortuosity = if euclidean_length_um > 1e-12 {
                (length_um / euclidean_length_um).max(1.0)
            } else {
                1.0
            };
            tort_num.add(tortuosity * length_um);
            tort_den.add(length_um);

            let branch_id = branches.len();
            branches.push(FilamentBranch3D {
                branch_id,
                start_node_idx: start,
                end_node_idx: end,
                node_indices: seg_nodes.clone(),
                length_um,
                euclidean_length_um,
                tortuosity,
                mean_radius_um: seg_rad.total() / (seg_nodes.len() as f64),
                strahler_order: nodes[end].strahler_order,
                centrifugal_order: nodes[end].centrifugal_order,
            });
        }
    }

    let total_cable_length_um = total_cable.total();
    let mean_tortuosity = if tort_den.total() > 1e-12 {
        (tort_num.total() / tort_den.total()).max(1.0)
    } else {
        1.0
    };

    FilamentTree3D {
        nodes,
        branches,
        root_indices,
        branch_point_indices,
        terminal_indices,
        total_cable_length_um,
        mean_tortuosity,
        max_strahler_order,
        max_centrifugal_order,
        mean_radius_um: radius_sum.total() / (n as f64),
        total_volume_um3: total_vol.total(),
        total_surface_area_um2: total_area.total(),
    }
}

/// Trace 3D filaments, vasculature, or neurite trees from a scalar 3D volume (`f32`,
/// `dims = [width, height, depth]`, Z-major linear layout) starting from physical
/// `soma_seeds` (`[x_um, y_um, z_um]`).
///
/// Pipeline:
/// 1. Multi-scale 3D anisotropic Frangi tubularity scoring across `params.sigmas_um`
/// 2. Foreground mask + exact anisotropic 3D Euclidean Distance Transform for centerline
///    preference and local lumen/neurite radius estimation
/// 3. Multi-source 26-connected centerline-weighted Dijkstra minimal-cost path graph
/// 4. APP2-style iterative farthest-tip extraction with tube coverage suppression
/// 5. Short-twig pruning, degree-2 centerline smoothing, Horton–Strahler & centrifugal
///    branch ordering, and exact morphometrics.
pub fn trace_filaments_3d(
    volume: &[f32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
    soma_seeds: &[[f64; 3]],
    params: &FilamentTraceParams,
) -> EngineResult<FilamentTree3D> {
    let n = validate_dims_3d(dims, volume.len(), "trace_filaments_3d")?;
    validate_voxel_um(voxel_um, "trace_filaments_3d")?;
    if soma_seeds.is_empty() {
        return Err(EngineError::InvalidInput(
            "trace_filaments_3d: soma_seeds must contain at least one seed coordinate".into(),
        ));
    }
    for (i, s) in soma_seeds.iter().enumerate() {
        if !s[0].is_finite() || !s[1].is_finite() || !s[2].is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "trace_filaments_3d: soma_seeds[{i}] contains non-finite coordinate"
            )));
        }
    }
    if params.sigmas_um.is_empty() {
        return Err(EngineError::InvalidInput(
            "trace_filaments_3d: params.sigmas_um must not be empty".into(),
        ));
    }
    if !params.min_branch_length_um.is_finite() || params.min_branch_length_um < 0.0 {
        return Err(EngineError::InvalidInput(
            "trace_filaments_3d: min_branch_length_um must be finite and >= 0".into(),
        ));
    }
    if !params.coverage_radius_factor.is_finite() || params.coverage_radius_factor <= 0.0 {
        return Err(EngineError::InvalidInput(
            "trace_filaments_3d: coverage_radius_factor must be finite and > 0".into(),
        ));
    }

    let [w, h, d] = dims;
    let wh = w * h;
    let [dx, dy, dz] = voxel_um;
    let min_vox_um = dx.min(dy).min(dz);
    let max_vox_um = dx.max(dy).max(dz);

    // 1. Convert volume to finite `f64` and determine polarity-aligned intensity range.
    let mut vol_f64 = Vec::with_capacity(n);
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in volume {
        let vf = v as f64;
        if vf.is_finite() {
            if vf < min_v {
                min_v = vf;
            }
            if vf > max_v {
                max_v = vf;
            }
            vol_f64.push(vf);
        } else {
            vol_f64.push(0.0);
        }
    }

    if !min_v.is_finite() || max_v <= min_v {
        // Constant or empty volume: return root nodes only.
        let roots: Vec<RawNode> = soma_seeds
            .iter()
            .map(|&pos| RawNode {
                pos,
                radius: 0.5 * min_vox_um,
                parent: None,
                alive: true,
            })
            .collect();
        return Ok(finalize_filament_tree(
            roots,
            params.min_branch_length_um,
            0,
        ));
    }

    let polarity = if params.bright_tubes {
        VesselPolarity::BrightTubes
    } else {
        VesselPolarity::DarkTubes
    };

    // Multi-scale 3D Frangi vesselness / tubularity scoring.
    let frangi_params = FrangiParams {
        sigmas: params.sigmas_um.clone(),
        alpha: 0.5,
        beta: 0.5,
        gamma: None,
        polarity,
        voxel_size_um: voxel_um,
    };
    let vessel_res = frangi_vesselness_3d(&vol_f64, w, h, d, &frangi_params)?;

    // Build polarity-aligned intensity array (bright foreground = high value).
    let span = max_v - min_v;
    let aligned: Vec<f64> = if params.bright_tubes {
        vol_f64.clone()
    } else {
        vol_f64.iter().map(|&v| max_v - v + min_v).collect()
    };

    let thresh = match params.intensity_threshold {
        Some(t) if t.is_finite() => {
            if params.bright_tubes {
                t as f64
            } else {
                max_v - (t as f64) + min_v
            }
        }
        _ => threshold_otsu(&aligned).unwrap_or(min_v + 0.35 * span),
    };

    // Foreground mask: intensity above threshold OR strong Frangi tubularity on non-background.
    let soft_bg_floor = min_v + 0.15 * (thresh - min_v).max(0.0);
    let mut fg_mask = vec![false; n];
    let mut score = vec![0.0_f64; n];
    let w_tube = params.tubularity_weight.clamp(0.0, 1.0);
    let w_int = 1.0 - w_tube;
    let inv_span = 1.0 / span;

    for i in 0..n {
        let i_norm = ((aligned[i] - min_v) * inv_span).clamp(0.0, 1.0);
        let v_resp = (vessel_res.vesselness[i] as f64).clamp(0.0, 1.0);
        let s = (w_tube * v_resp + w_int * i_norm).clamp(0.0, 1.0);
        score[i] = s;
        if aligned[i] >= thresh
            || (v_resp >= params.tubularity_threshold && aligned[i] >= soft_bg_floor)
        {
            fg_mask[i] = true;
        }
    }

    // 2. Map physical soma seeds to foreground voxels (snapping within local radius if needed).
    let mut seed_voxels: Vec<(usize, [f64; 3])> = Vec::with_capacity(soma_seeds.len());
    let snap_r_um = 5.0 * max_vox_um;
    let snap_rx = (det_ceil(snap_r_um / dx) as isize).max(1);
    let snap_ry = (det_ceil(snap_r_um / dy) as isize).max(1);
    let snap_rz = (det_ceil(snap_r_um / dz) as isize).max(1);

    for &seed_pos in soma_seeds {
        let ix = (det_round(seed_pos[0] / dx) as isize).clamp(0, (w - 1) as isize) as usize;
        let iy = (det_round(seed_pos[1] / dy) as isize).clamp(0, (h - 1) as isize) as usize;
        let iz = (det_round(seed_pos[2] / dz) as isize).clamp(0, (d - 1) as isize) as usize;
        let raw_idx = iz * wh + iy * w + ix;

        let chosen_idx = if fg_mask[raw_idx] {
            raw_idx
        } else {
            let mut best_idx = raw_idx;
            let mut best_d2 = f64::INFINITY;
            let x0 = (ix as isize - snap_rx).max(0) as usize;
            let x1 = (ix as isize + snap_rx).min((w - 1) as isize) as usize;
            let y0 = (iy as isize - snap_ry).max(0) as usize;
            let y1 = (iy as isize + snap_ry).min((h - 1) as isize) as usize;
            let z0 = (iz as isize - snap_rz).max(0) as usize;
            let z1 = (iz as isize + snap_rz).min((d - 1) as isize) as usize;
            for nz in z0..=z1 {
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let cand = nz * wh + ny * w + nx;
                        if fg_mask[cand] {
                            let cpos = [(nx as f64) * dx, (ny as f64) * dy, (nz as f64) * dz];
                            let d2 = dist3_sq(cpos, seed_pos);
                            if d2 < best_d2 - 1e-12
                                || (det_fabs(d2 - best_d2) <= 1e-12 && cand < best_idx)
                            {
                                best_d2 = d2;
                                best_idx = cand;
                            }
                        }
                    }
                }
            }
            fg_mask[best_idx] = true;
            best_idx
        };

        if !seed_voxels.iter().any(|&(idx, _)| idx == chosen_idx) {
            seed_voxels.push((chosen_idx, seed_pos));
        }
    }

    // 3. Exact anisotropic 3D EDT on foreground mask for centerline speed & radius estimation.
    let edt_um = euclidean_distance_transform_3d(&fg_mask, w, h, d, voxel_um)?;
    let mut max_edt = 0.0_f64;
    for &e in &edt_um {
        if e > max_edt {
            max_edt = e;
        }
    }
    let inv_max_edt = if max_edt > 1e-9 { 1.0 / max_edt } else { 1.0 };

    // Centerline-peaked speed field: quadratic EDT weight strongly channels minimal-cost paths
    // down the exact medial axis of tubes while tubularity + intensity keep junctions connected.
    let mut speed = vec![0.0_f64; n];
    for i in 0..n {
        if fg_mask[i] {
            let e_norm = edt_um[i] * inv_max_edt;
            let medial_boost = (1.0 + 4.0 * e_norm) * (1.0 + 4.0 * e_norm);
            speed[i] = 1e-3 + (0.20 + 0.80 * score[i]) * medial_boost;
        }
    }

    // Precompute 26-neighbor offsets and exact physical step lengths.
    let mut neighbors_26: Vec<(isize, isize, isize, f64)> = Vec::with_capacity(26);
    for oz in -1isize..=1 {
        for oy in -1isize..=1 {
            for ox in -1isize..=1 {
                if ox == 0 && oy == 0 && oz == 0 {
                    continue;
                }
                let sx = (ox as f64) * dx;
                let sy = (oy as f64) * dy;
                let sz = (oz as f64) * dz;
                neighbors_26.push((ox, oy, oz, det_sqrt(sx * sx + sy * sy + sz * sz)));
            }
        }
    }

    // 4. Multi-source deterministic 26-connected Dijkstra from all soma seeds.
    let mut dist_cost = vec![f64::INFINITY; n];
    let mut geo_len_um = vec![0.0_f64; n];
    let mut parent_vox = vec![u32::MAX; n];
    let mut heap: BinaryHeap<DijkstraEntry> = BinaryHeap::new();

    for &(s_idx, _) in &seed_voxels {
        dist_cost[s_idx] = 0.0;
        geo_len_um[s_idx] = 0.0;
        parent_vox[s_idx] = u32::MAX;
        heap.push(DijkstraEntry {
            cost_bits: 0.0_f64.to_bits(),
            voxel_idx: s_idx,
        });
    }

    while let Some(entry) = heap.pop() {
        let u = entry.voxel_idx;
        let cur_cost = f64::from_bits(entry.cost_bits);
        if cur_cost > dist_cost[u] {
            continue;
        }
        let (ux, uy, uz) = decode_xyz(u, w, wh);
        let sp_u = speed[u];
        let cur_geo = geo_len_um[u];

        for &(ox, oy, oz, step_um) in &neighbors_26 {
            let nx = ux as isize + ox;
            let ny = uy as isize + oy;
            let nz = uz as isize + oz;
            if nx < 0
                || nx >= (w as isize)
                || ny < 0
                || ny >= (h as isize)
                || nz < 0
                || nz >= (d as isize)
            {
                continue;
            }
            let v = (nz as usize) * wh + (ny as usize) * w + (nx as usize);
            if !fg_mask[v] {
                continue;
            }
            let avg_sp = 0.5 * (sp_u + speed[v]);
            let new_cost = cur_cost + step_um / avg_sp;
            if new_cost < dist_cost[v] {
                dist_cost[v] = new_cost;
                geo_len_um[v] = cur_geo + step_um;
                parent_vox[v] = u as u32;
                heap.push(DijkstraEntry {
                    cost_bits: new_cost.to_bits(),
                    voxel_idx: v,
                });
            }
        }
    }

    // Helper: estimate local lumen/neurite radius in µm at a voxel.
    let estimate_radius_um = |idx: usize| -> f64 {
        let r_edt = edt_um[idx];
        let r_frangi = vessel_res.best_scale[idx] as f64;
        if r_edt > 1e-6 {
            r_edt
        } else if r_frangi > 1e-6 {
            r_frangi
        } else {
            0.5 * min_vox_um
        }
    };

    // 5. APP2-style iterative farthest-tip extraction with volumetric tube coverage suppression.
    let mut raw_nodes: Vec<RawNode> = Vec::new();
    let mut vox_to_node: Vec<Option<usize>> = vec![None; n];
    let mut covered = vec![false; n];
    let mut owner_node: Vec<Option<usize>> = vec![None; n];
    let mut owner_dist2 = vec![f64::INFINITY; n];

    let min_cover_r = 1.5 * max_vox_um;

    for &(s_idx, seed_pos) in &seed_voxels {
        let node_id = raw_nodes.len();
        let r_um = estimate_radius_um(s_idx);
        raw_nodes.push(RawNode {
            pos: seed_pos,
            radius: r_um,
            parent: None,
            alive: true,
        });
        vox_to_node[s_idx] = Some(node_id);
        let cover_r = (params.coverage_radius_factor * r_um).max(min_cover_r);
        mark_tube_coverage(
            s_idx,
            node_id,
            cover_r,
            dims,
            voxel_um,
            &mut covered,
            &mut owner_node,
            &mut owner_dist2,
        );
    }

    // Sort all reachable foreground voxels by descending geodesic length from soma.
    let mut candidates: Vec<usize> = (0..n)
        .filter(|&i| fg_mask[i] && dist_cost[i].is_finite() && vox_to_node[i].is_none())
        .collect();
    candidates.sort_by(|&a, &b| {
        geo_len_um[b]
            .total_cmp(&geo_len_um[a])
            .then_with(|| a.cmp(&b))
    });

    let mut extracted_branches = 0usize;
    let max_branches = params.max_branches.max(1);

    for tip_vox in candidates {
        if extracted_branches >= max_branches {
            break;
        }
        if covered[tip_vox] {
            continue;
        }

        // Backtrack from `tip_vox` toward root until reaching an existing tree node.
        let mut rev_path: Vec<usize> = Vec::new();
        let mut cur = tip_vox;
        let mut hit_tree_node: Option<usize> = None;
        let mut first_covered_pos: Option<usize> = None;
        let mut uncovered_len = NeumaierSum::new();
        let mut covered_walk_len = NeumaierSum::new();

        loop {
            if let Some(existing_node) = vox_to_node[cur] {
                hit_tree_node = Some(existing_node);
                break;
            }
            if first_covered_pos.is_none() && covered[cur] {
                first_covered_pos = Some(rev_path.len());
            }
            rev_path.push(cur);

            let pv = parent_vox[cur];
            if pv == u32::MAX {
                break;
            }
            let next_vox = pv as usize;
            let (cx, cy, cz) = decode_xyz(cur, w, wh);
            let (nx, ny, nz) = decode_xyz(next_vox, w, wh);
            let step = dist3(
                [(cx as f64) * dx, (cy as f64) * dy, (cz as f64) * dz],
                [(nx as f64) * dx, (ny as f64) * dy, (nz as f64) * dz],
            );
            if first_covered_pos.is_none() {
                uncovered_len.add(step);
            } else {
                covered_walk_len.add(step);
            }
            cur = next_vox;
        }

        let Some(mut attach_node) = hit_tree_node else {
            continue;
        };

        // If the backtracked path ran parallel inside an already-covered tube for > 3x local
        // radius before hitting an actual node, snap cleanly to the nearest owner node at entry.
        if let Some(entry_i) = first_covered_pos {
            let entry_vox = rev_path[entry_i];
            let entry_r = estimate_radius_um(entry_vox).max(max_vox_um);
            if covered_walk_len.total() > 3.0 * entry_r {
                if let Some(owner) = owner_node[entry_vox] {
                    attach_node = owner;
                    rev_path.truncate(entry_i);
                }
            }
        }

        if rev_path.is_empty() {
            continue;
        }

        // Reject short surface bumps / twigs whose uncovered protrusion is below threshold.
        if uncovered_len.total() < params.min_branch_length_um {
            for &v in &rev_path {
                if !covered[v] {
                    let r_um = estimate_radius_um(v);
                    let cover_r = (params.coverage_radius_factor * r_um).max(min_cover_r);
                    mark_tube_coverage(
                        v,
                        attach_node,
                        cover_r,
                        dims,
                        voxel_um,
                        &mut covered,
                        &mut owner_node,
                        &mut owner_dist2,
                    );
                }
            }
            continue;
        }

        // Trim outer hemispherical end-cap voxels at the branch tip where EDT increases
        // monotonically toward the medial axis endpoint (APP2 tip-to-medial-center retraction).
        let mut tip_trim = 0usize;
        while tip_trim + 2 < rev_path.len()
            && edt_um[rev_path[tip_trim + 1]] > edt_um[rev_path[tip_trim]] + 1e-6
        {
            tip_trim += 1;
        }
        if tip_trim > 0 {
            for &v in &rev_path[..tip_trim] {
                if !covered[v] {
                    let r_um = estimate_radius_um(v);
                    let cover_r = (params.coverage_radius_factor * r_um).max(min_cover_r);
                    mark_tube_coverage(
                        v,
                        attach_node,
                        cover_r,
                        dims,
                        voxel_um,
                        &mut covered,
                        &mut owner_node,
                        &mut owner_dist2,
                    );
                }
            }
            rev_path.drain(..tip_trim);
        }

        // Commit branch from parent attachment outward to `tip_vox`.
        let mut cur_parent = attach_node;
        for &v in rev_path.iter().rev() {
            if let Some(existing) = vox_to_node[v] {
                cur_parent = existing;
                continue;
            }
            let (vx, vy, vz) = decode_xyz(v, w, wh);
            let pos = [(vx as f64) * dx, (vy as f64) * dy, (vz as f64) * dz];
            let r_um = estimate_radius_um(v);
            let new_id = raw_nodes.len();
            raw_nodes.push(RawNode {
                pos,
                radius: r_um,
                parent: Some(cur_parent),
                alive: true,
            });
            vox_to_node[v] = Some(new_id);
            let cover_r = (params.coverage_radius_factor * r_um).max(min_cover_r);
            mark_tube_coverage(
                v,
                new_id,
                cover_r,
                dims,
                voxel_um,
                &mut covered,
                &mut owner_node,
                &mut owner_dist2,
            );
            cur_parent = new_id;
        }
        extracted_branches += 1;
    }

    Ok(finalize_filament_tree(
        raw_nodes,
        params.min_branch_length_um,
        params.smooth_iterations,
    ))
}

// ---------------------------------------------------------------------------
// 4. Exact Concentric 3D Sholl Analysis
// ---------------------------------------------------------------------------

/// Compute exact 3D concentric sphere Sholl analysis on `tree` centered at its primary soma
/// root (`tree.nodes[tree.root_indices[0]].position_um`) for every radius in `radii_um`.
pub fn compute_sholl_3d(tree: &FilamentTree3D, radii_um: &[f64]) -> EngineResult<Sholl3DReport> {
    if tree.nodes.is_empty() {
        return Err(EngineError::EmptyData(
            "compute_sholl_3d: filament tree has no nodes".into(),
        ));
    }
    let root_idx = tree.root_indices.first().copied().unwrap_or(0);
    if root_idx >= tree.nodes.len() {
        return Err(EngineError::InvalidInput(
            "compute_sholl_3d: invalid root index in filament tree".into(),
        ));
    }
    compute_sholl_3d_from_origin(tree, tree.nodes[root_idx].position_um, radii_um)
}

/// Compute exact 3D concentric sphere Sholl analysis on `tree` from an explicit physical
/// 3D `origin_um` (`[x_um, y_um, z_um]`) across `radii_um`.
///
/// Uses convexity-exact segment–sphere intersection counts (zero double-counting at shared
/// nodes lying on a Sholl sphere, exact 2-crossing chord detection when an edge pierces
/// through a sphere with both endpoints outside).
pub fn compute_sholl_3d_from_origin(
    tree: &FilamentTree3D,
    origin_um: [f64; 3],
    radii_um: &[f64],
) -> EngineResult<Sholl3DReport> {
    if tree.nodes.is_empty() {
        return Err(EngineError::EmptyData(
            "compute_sholl_3d: filament tree has no nodes".into(),
        ));
    }
    if radii_um.is_empty() {
        return Err(EngineError::InvalidInput(
            "compute_sholl_3d: radii_um must contain at least one positive radius".into(),
        ));
    }
    for (i, &c) in origin_um.iter().enumerate() {
        if !c.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "compute_sholl_3d: origin_um[{i}] must be finite"
            )));
        }
    }
    for (i, &r) in radii_um.iter().enumerate() {
        if !r.is_finite() || r <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "compute_sholl_3d: radii_um[{i}] must be finite and > 0 (got {r})"
            )));
        }
    }

    let n = tree.nodes.len();
    let node_dists: Vec<f64> = tree
        .nodes
        .iter()
        .map(|node| dist3(node.position_um, origin_um))
        .collect();

    // Collect directed tree edges `(parent, child)`.
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(n);
    for node in &tree.nodes {
        if let Some(p) = node.parent_idx {
            if p < n {
                edges.push((p, node.id));
            }
        }
    }

    let mut bins = Vec::with_capacity(radii_um.len());
    let mut max_intersections = 0usize;
    let mut critical_radius_um = 0.0_f64;
    let mut enclosing_radius_um = 0.0_f64;
    let mut sum_intersections = 0usize;

    for &r in radii_um {
        let mut hits = 0usize;
        for &(p, c) in &edges {
            let in_p = node_dists[p] < r;
            let in_c = node_dists[c] < r;
            if in_p != in_c {
                // One endpoint strictly inside, one on/outside -> guaranteed 1 exact crossing.
                hits += 1;
            } else if !in_p && !in_c {
                // Both endpoints >= r: check if the chord dips strictly inside the sphere.
                let a = tree.nodes[p].position_um;
                let b = tree.nodes[c].position_um;
                let dx = b[0] - a[0];
                let dy = b[1] - a[1];
                let dz = b[2] - a[2];
                let len2 = dx * dx + dy * dy + dz * dz;
                if len2 > 1e-24 {
                    let ux = a[0] - origin_um[0];
                    let uy = a[1] - origin_um[1];
                    let uz = a[2] - origin_um[2];
                    let t_star = -(ux * dx + uy * dy + uz * dz) / len2;
                    if t_star > 0.0 && t_star < 1.0 {
                        let px = a[0] + t_star * dx;
                        let py = a[1] + t_star * dy;
                        let pz = a[2] + t_star * dz;
                        if dist3([px, py, pz], origin_um) < r {
                            hits += 2;
                        }
                    }
                }
            }
        }

        if hits > max_intersections {
            max_intersections = hits;
            critical_radius_um = r;
        }
        if hits > 0 && r > enclosing_radius_um {
            enclosing_radius_um = r;
        }
        sum_intersections += hits;
        bins.push(Sholl3DBin {
            radius_um: r,
            intersections: hits,
        });
    }

    // Primary neurite count: total children emerging from soma root(s), falling back to the
    // first non-zero Sholl sphere crossing if root metadata is absent.
    let root_primary: usize = tree
        .root_indices
        .iter()
        .filter_map(|&ri| tree.nodes.get(ri))
        .map(|node| node.children.len())
        .sum();
    let primary_branches = if root_primary > 0 {
        root_primary
    } else {
        bins.iter()
            .find(|b| b.intersections > 0)
            .map(|b| b.intersections)
            .unwrap_or(0)
    };

    let schoenen_ramification_index = if primary_branches > 0 {
        (max_intersections as f64) / (primary_branches as f64)
    } else {
        0.0
    };

    Ok(Sholl3DReport {
        origin_um,
        bins,
        max_intersections,
        critical_radius_um,
        enclosing_radius_um,
        primary_branches,
        schoenen_ramification_index,
        sum_intersections,
    })
}

// ---------------------------------------------------------------------------
// 5. 3D Dendritic Spine Morphology Classification
// ---------------------------------------------------------------------------

/// Project a 3D point `pt` onto the closest point along any edge (or node) of `dendrite_tree`,
/// returning `(attachment_node_idx, closest_point_um, distance_to_dendrite_um, distance_from_soma_um, branch_order)`.
fn attach_point_to_dendrite_tree(
    pt: [f64; 3],
    tree: &FilamentTree3D,
) -> (usize, [f64; 3], f64, f64, u32) {
    let mut best_d2 = f64::INFINITY;
    let mut best_node = 0usize;
    let mut best_pt = tree.nodes[0].position_um;
    let mut best_soma_dist = tree.nodes[0].distance_from_soma_um;
    let mut best_order = tree.nodes[0].centrifugal_order;

    // Evaluate all tree nodes first (handles single-node trees too).
    for node in &tree.nodes {
        let d2 = dist3_sq(pt, node.position_um);
        if d2 < best_d2 - 1e-12 || (det_fabs(d2 - best_d2) <= 1e-12 && node.id < best_node) {
            best_d2 = d2;
            best_node = node.id;
            best_pt = node.position_um;
            best_soma_dist = node.distance_from_soma_um;
            best_order = node.centrifugal_order;
        }
    }

    // Evaluate all directed edges `(p -> c)` for exact sub-segment projection.
    for node in &tree.nodes {
        let Some(p_idx) = node.parent_idx else {
            continue;
        };
        let a = tree.nodes[p_idx].position_um;
        let b = node.position_um;
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let dz = b[2] - a[2];
        let len2 = dx * dx + dy * dy + dz * dz;
        if len2 <= 1e-24 {
            continue;
        }
        let t = (((pt[0] - a[0]) * dx + (pt[1] - a[1]) * dy + (pt[2] - a[2]) * dz) / len2)
            .clamp(0.0, 1.0);
        let proj = [a[0] + t * dx, a[1] + t * dy, a[2] + t * dz];
        let d2 = dist3_sq(pt, proj);
        if d2 < best_d2 - 1e-12 {
            best_d2 = d2;
            best_node = if t >= 0.5 { node.id } else { p_idx };
            best_pt = proj;
            best_soma_dist = tree.nodes[p_idx].distance_from_soma_um + t * det_sqrt(len2);
            best_order = node.centrifugal_order;
        }
    }

    (
        best_node,
        best_pt,
        det_sqrt(best_d2),
        best_soma_dist,
        best_order,
    )
}

/// Classify 3D dendritic spine candidates relative to a traced `dendrite_tree` using default
/// neuroanatomy / Imaris morphometric thresholds (`SpineClassificationParams::default()`).
pub fn classify_dendritic_spines_3d(
    spine_candidates: &[SpineCandidate3D],
    dendrite_tree: &FilamentTree3D,
) -> EngineResult<SpineClassificationSummary> {
    classify_dendritic_spines_3d_with_params(
        spine_candidates,
        dendrite_tree,
        &SpineClassificationParams::default(),
    )
}

/// Classify 3D dendritic spine candidates into `SpineClass::{Mushroom, Stubby, Thin, Filopodia}`
/// using head-to-neck diameter ratio (`head_diameter / neck_diameter`), length-to-head ratio
/// (`length / head_diameter`), and spine length, while projecting each spine onto `dendrite_tree`.
pub fn classify_dendritic_spines_3d_with_params(
    spine_candidates: &[SpineCandidate3D],
    dendrite_tree: &FilamentTree3D,
    params: &SpineClassificationParams,
) -> EngineResult<SpineClassificationSummary> {
    if dendrite_tree.nodes.is_empty() {
        return Err(EngineError::EmptyData(
            "classify_dendritic_spines_3d: dendrite_tree has no nodes".into(),
        ));
    }

    let mut counts_by_class: BTreeMap<SpineClass, usize> = BTreeMap::new();
    counts_by_class.insert(SpineClass::Mushroom, 0);
    counts_by_class.insert(SpineClass::Stubby, 0);
    counts_by_class.insert(SpineClass::Thin, 0);
    counts_by_class.insert(SpineClass::Filopodia, 0);

    let mut spines = Vec::with_capacity(spine_candidates.len());

    for cand in spine_candidates {
        if !cand.head_diameter_um.is_finite()
            || cand.head_diameter_um <= 0.0
            || !cand.neck_diameter_um.is_finite()
            || cand.neck_diameter_um <= 0.0
            || !cand.length_um.is_finite()
        {
            return Err(EngineError::InvalidInput(format!(
                "classify_dendritic_spines_3d: spine {} has non-positive or non-finite dimensions",
                cand.id
            )));
        }
        for pt in [cand.base_um, cand.tip_um, cand.head_center_um] {
            if !pt[0].is_finite() || !pt[1].is_finite() || !pt[2].is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "classify_dendritic_spines_3d: spine {} has non-finite coordinates",
                    cand.id
                )));
            }
        }

        let length_um = if cand.length_um > 0.0 {
            cand.length_um
        } else {
            dist3(cand.base_um, cand.tip_um)
        };
        let head_to_neck_ratio = cand.head_diameter_um / cand.neck_diameter_um;
        let length_to_head_ratio = length_um / cand.head_diameter_um;

        let spine_class = if head_to_neck_ratio >= params.mushroom_min_head_to_neck_ratio
            && cand.head_diameter_um >= params.mushroom_min_head_diameter_um
        {
            SpineClass::Mushroom
        } else if length_um >= params.filopodia_min_length_um
            && length_to_head_ratio >= params.filopodia_min_length_to_head_ratio
        {
            SpineClass::Filopodia
        } else if length_to_head_ratio <= params.stubby_max_length_to_head_ratio
            && length_um <= params.stubby_max_length_um
        {
            SpineClass::Stubby
        } else {
            SpineClass::Thin
        };

        let (
            attachment_node_idx,
            attachment_point_um,
            distance_to_dendrite_um,
            distance_from_soma_um,
            attachment_branch_order,
        ) = attach_point_to_dendrite_tree(cand.base_um, dendrite_tree);

        *counts_by_class.entry(spine_class).or_insert(0) += 1;

        spines.push(ClassifiedSpine3D {
            id: cand.id,
            spine_class,
            length_um,
            head_diameter_um: cand.head_diameter_um,
            neck_diameter_um: cand.neck_diameter_um,
            head_to_neck_ratio,
            length_to_head_ratio,
            attachment_node_idx,
            attachment_point_um,
            attachment_branch_order,
            distance_to_dendrite_um,
            distance_from_soma_um,
            volume_um3: cand.volume_um3,
        });
    }

    let total_spines = spines.len();
    let spine_density_per_10um = if dendrite_tree.total_cable_length_um > 1e-12 {
        (total_spines as f64) * 10.0 / dendrite_tree.total_cable_length_um
    } else {
        0.0
    };

    Ok(SpineClassificationSummary {
        spines,
        counts_by_class,
        total_spines,
        spine_density_per_10um,
    })
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::det_floor;

    /// Rasterize a smooth Gaussian-edged 3D cylindrical tube segment from `p0` to `p1`
    /// with physical radius `radius_um` into a `f32` volume.
    fn draw_tube_3d(
        vol: &mut [f32],
        dims: [usize; 3],
        voxel_um: [f64; 3],
        p0: [f64; 3],
        p1: [f64; 3],
        radius_um: f64,
        intensity: f32,
    ) {
        let [w, h, d] = dims;
        let wh = w * h;
        let [dx, dy, dz] = voxel_um;
        let vx = p1[0] - p0[0];
        let vy = p1[1] - p0[1];
        let vz = p1[2] - p0[2];
        let len2 = vx * vx + vy * vy + vz * vz;

        let margin = radius_um + 2.0 * dx.max(dy).max(dz);
        let min_x = (det_floor((p0[0].min(p1[0]) - margin) / dx) as isize).max(0) as usize;
        let max_x =
            (det_ceil((p0[0].max(p1[0]) + margin) / dx) as isize).min((w - 1) as isize) as usize;
        let min_y = (det_floor((p0[1].min(p1[1]) - margin) / dy) as isize).max(0) as usize;
        let max_y =
            (det_ceil((p0[1].max(p1[1]) + margin) / dy) as isize).min((h - 1) as isize) as usize;
        let min_z = (det_floor((p0[2].min(p1[2]) - margin) / dz) as isize).max(0) as usize;
        let max_z =
            (det_ceil((p0[2].max(p1[2]) + margin) / dz) as isize).min((d - 1) as isize) as usize;

        for z in min_z..=max_z {
            let pz = (z as f64) * dz;
            let zb = z * wh;
            for y in min_y..=max_y {
                let py = (y as f64) * dy;
                let yb = zb + y * w;
                for x in min_x..=max_x {
                    let px = (x as f64) * dx;
                    let t = if len2 > 1e-18 {
                        (((px - p0[0]) * vx + (py - p0[1]) * vy + (pz - p0[2]) * vz) / len2)
                            .clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let cx = p0[0] + t * vx;
                    let cy = p0[1] + t * vy;
                    let cz = p0[2] + t * vz;
                    let dist = dist3([px, py, pz], [cx, cy, cz]);
                    // Smooth super-Gaussian cross-section peaking on centerline.
                    let val = if dist <= radius_um {
                        let frac = dist / radius_um;
                        intensity * (1.0 - 0.35 * (frac * frac) as f32)
                    } else if dist <= radius_um + 1.2 {
                        let tail = (dist - radius_um) / 1.2;
                        intensity
                            * 0.65
                            * ((1.0 - tail).max(0.0) as f32)
                            * ((1.0 - tail).max(0.0) as f32)
                    } else {
                        0.0
                    };
                    let idx = yb + x;
                    if val > vol[idx] {
                        vol[idx] = val;
                    }
                }
            }
        }
    }

    #[test]
    fn test_synthetic_3d_y_branching_neurite_trace_order_length_sholl_and_spines() {
        let dims = [48usize, 48, 32];
        let voxel_um = [1.0_f64, 1.0, 1.0];
        let mut vol = vec![0.0_f32; dims[0] * dims[1] * dims[2]];

        let soma = [8.0, 24.0, 16.0];
        let junction = [22.0, 24.0, 16.0];
        let tip_a = [36.0, 36.0, 22.0];
        let tip_b = [36.0, 12.0, 10.0];

        // Soma bulb + trunk + two 3D diagonal daughter branches forming a 3D Y-tree.
        draw_tube_3d(&mut vol, dims, voxel_um, soma, soma, 3.0, 100.0);
        draw_tube_3d(&mut vol, dims, voxel_um, soma, junction, 2.2, 100.0);
        draw_tube_3d(&mut vol, dims, voxel_um, junction, tip_a, 1.8, 100.0);
        draw_tube_3d(&mut vol, dims, voxel_um, junction, tip_b, 1.8, 100.0);

        let params = FilamentTraceParams {
            sigmas_um: vec![1.0, 1.6, 2.2],
            intensity_threshold: Some(45.0),
            min_branch_length_um: 5.0,
            coverage_radius_factor: 1.8,
            smooth_iterations: 4,
            ..FilamentTraceParams::default()
        };

        let tree = trace_filaments_3d(&vol, dims, voxel_um, &[soma], &params)
            .expect("trace 3D Y-branching neurite");

        // Exact Y-tree topology: 1 root, 1 bifurcation, 2 terminal tips, 3 branches.
        assert_eq!(tree.root_indices.len(), 1, "expected 1 soma root");
        assert_eq!(
            tree.branch_point_indices.len(),
            1,
            "expected exactly 1 Y-bifurcation, got {}",
            tree.branch_point_indices.len()
        );
        assert_eq!(
            tree.terminal_indices.len(),
            2,
            "expected exactly 2 daughter tips, got {}",
            tree.terminal_indices.len()
        );
        assert_eq!(
            tree.branches.len(),
            3,
            "Y-tree must decompose into 3 branches"
        );

        // Exact Horton–Strahler and centrifugal branch orders!
        assert_eq!(
            tree.max_strahler_order, 2,
            "Y-tree max Strahler order must be 2"
        );
        assert_eq!(
            tree.max_centrifugal_order, 2,
            "Y-tree max centrifugal order must be 2"
        );
        let primary_branches: Vec<&FilamentBranch3D> = tree
            .branches
            .iter()
            .filter(|b| b.centrifugal_order == 1)
            .collect();
        let secondary_branches: Vec<&FilamentBranch3D> = tree
            .branches
            .iter()
            .filter(|b| b.centrifugal_order == 2)
            .collect();
        assert_eq!(primary_branches.len(), 1);
        assert_eq!(secondary_branches.len(), 2);
        assert_eq!(primary_branches[0].strahler_order, 2);
        assert_eq!(secondary_branches[0].strahler_order, 1);
        assert_eq!(secondary_branches[1].strahler_order, 1);

        // Exact total cable length within tight tolerance (trunk 14.0 + 2 * 19.391 = 52.78 um).
        let expected_len = dist3(soma, junction) + dist3(junction, tip_a) + dist3(junction, tip_b);
        let rel_len_err = det_fabs(tree.total_cable_length_um - expected_len) / expected_len;
        assert!(
            rel_len_err < 0.08,
            "traced cable length {:.2} um deviates > 8% from exact {:.2} um",
            tree.total_cable_length_um,
            expected_len
        );
        assert!(
            tree.mean_tortuosity >= 1.0 && tree.mean_tortuosity < 1.15,
            "straight Y-branches should have tortuosity ~1.0, got {:.3}",
            tree.mean_tortuosity
        );
        assert!(tree.mean_radius_um > 1.2 && tree.mean_radius_um < 3.2);
        assert!(tree.total_volume_um3 > 0.0);
        assert!(tree.total_surface_area_um2 > 0.0);

        // 3D Sholl analysis around soma:
        // - r = 6.0 um & 10.0 um cross only the trunk -> 1 intersection
        // - r = 20.0 um & 26.0 um cross both daughter arms -> 2 intersections
        // - r = 40.0 um is beyond both tips (~31.0 um from soma) -> 0 intersections
        let radii = [6.0, 10.0, 20.0, 26.0, 40.0];
        let sholl = compute_sholl_3d(&tree, &radii).expect("3D Sholl");
        assert_eq!(sholl.bins.len(), radii.len());
        assert_eq!(
            sholl.bins[0].intersections, 1,
            "r=6 um should cross trunk once"
        );
        assert_eq!(
            sholl.bins[1].intersections, 1,
            "r=10 um should cross trunk once"
        );
        assert_eq!(
            sholl.bins[2].intersections, 2,
            "r=20 um should cross both Y daughters"
        );
        assert_eq!(
            sholl.bins[3].intersections, 2,
            "r=26 um should cross both Y daughters"
        );
        assert_eq!(
            sholl.bins[4].intersections, 0,
            "r=40 um lies outside tree -> 0 crossings"
        );
        assert_eq!(sholl.max_intersections, 2);
        assert!((sholl.critical_radius_um - 20.0).abs() < 1e-9);
        assert!((sholl.enclosing_radius_um - 26.0).abs() < 1e-9);
        assert_eq!(sholl.primary_branches, 1);
        assert!((sholl.schoenen_ramification_index - 2.0).abs() < 1e-9);

        // Dendritic spine classification: all 4 canonical spine classes accurately classified!
        let spine_candidates = vec![
            // 1. Mushroom: large bulbous head (0.9 um), narrow neck (0.3 um) -> R_HN = 3.0 >= 1.5
            SpineCandidate3D {
                id: 1,
                base_um: [15.0, 24.0, 16.0],
                tip_um: [15.0, 25.3, 16.0],
                head_center_um: [15.0, 25.0, 16.0],
                length_um: 1.3,
                head_diameter_um: 0.90,
                neck_diameter_um: 0.30,
                volume_um3: Some(0.42),
            },
            // 2. Stubby: short, wide, no constricted neck (L=0.6, H=0.7, N=0.65 -> R_LH=0.86 <= 1.2)
            SpineCandidate3D {
                id: 2,
                base_um: [29.0, 30.0, 19.0],
                tip_um: [29.0, 30.6, 19.0],
                head_center_um: [29.0, 30.4, 19.0],
                length_um: 0.60,
                head_diameter_um: 0.70,
                neck_diameter_um: 0.65,
                volume_um3: Some(0.21),
            },
            // 3. Thin: elongated with modest head (L=1.4, H=0.42, N=0.35 -> R_HN=1.2, L < 2.0)
            SpineCandidate3D {
                id: 3,
                base_um: [29.0, 18.0, 13.0],
                tip_um: [29.0, 16.6, 13.0],
                head_center_um: [29.0, 16.9, 13.0],
                length_um: 1.40,
                head_diameter_um: 0.42,
                neck_diameter_um: 0.35,
                volume_um3: Some(0.14),
            },
            // 4. Filopodia: long slender headless protrusion (L=3.2, H=0.30, N=0.26 -> R_LH=10.7)
            SpineCandidate3D {
                id: 4,
                base_um: [32.0, 33.0, 20.5],
                tip_um: [32.0, 36.2, 20.5],
                head_center_um: [32.0, 35.8, 20.5],
                length_um: 3.20,
                head_diameter_um: 0.30,
                neck_diameter_um: 0.26,
                volume_um3: Some(0.18),
            },
        ];

        let summary = classify_dendritic_spines_3d(&spine_candidates, &tree)
            .expect("classify dendritic spines");
        assert_eq!(summary.total_spines, 4);
        assert_eq!(summary.spines[0].spine_class, SpineClass::Mushroom);
        assert_eq!(summary.spines[1].spine_class, SpineClass::Stubby);
        assert_eq!(summary.spines[2].spine_class, SpineClass::Thin);
        assert_eq!(summary.spines[3].spine_class, SpineClass::Filopodia);

        assert_eq!(summary.counts_by_class[&SpineClass::Mushroom], 1);
        assert_eq!(summary.counts_by_class[&SpineClass::Stubby], 1);
        assert_eq!(summary.counts_by_class[&SpineClass::Thin], 1);
        assert_eq!(summary.counts_by_class[&SpineClass::Filopodia], 1);

        // Verify dendrite attachment orders: spine 1 sits on primary trunk (order 1),
        // spines 2..4 sit on secondary daughter branches (order 2)!
        assert_eq!(summary.spines[0].attachment_branch_order, 1);
        assert!(summary.spines[0].distance_to_dendrite_um < 1.0);
        assert_eq!(summary.spines[1].attachment_branch_order, 2);
        assert_eq!(summary.spines[2].attachment_branch_order, 2);
        assert_eq!(summary.spines[3].attachment_branch_order, 2);
        assert!(summary.spine_density_per_10um > 0.5 && summary.spine_density_per_10um < 1.0);
    }

    #[test]
    fn test_sholl_3d_exact_chord_double_crossing_and_boundary_vertex_no_double_count() {
        // Construct an explicit minimal tree:
        // Root 0 at (0, 0, 0)
        // Node 1 at (10, 0, 0) -> lies EXACTLY on sphere r = 10
        // Node 2 at (20, 0, 0) -> outside r = 10
        // Node 3 at (-20, 5, 0) -> edge (2 -> 3) is a chord passing through (0, 5, 0) inside r = 10!
        let nodes = vec![
            FilamentNode3D {
                id: 0,
                position_um: [0.0, 0.0, 0.0],
                radius_um: 1.0,
                parent_idx: None,
                children: vec![1],
                strahler_order: 1,
                centrifugal_order: 0,
                distance_from_soma_um: 0.0,
            },
            FilamentNode3D {
                id: 1,
                position_um: [10.0, 0.0, 0.0],
                radius_um: 1.0,
                parent_idx: Some(0),
                children: vec![2],
                strahler_order: 1,
                centrifugal_order: 1,
                distance_from_soma_um: 10.0,
            },
            FilamentNode3D {
                id: 2,
                position_um: [20.0, 0.0, 0.0],
                radius_um: 1.0,
                parent_idx: Some(1),
                children: vec![3],
                strahler_order: 1,
                centrifugal_order: 1,
                distance_from_soma_um: 20.0,
            },
            FilamentNode3D {
                id: 3,
                position_um: [-20.0, 5.0, 0.0],
                radius_um: 1.0,
                parent_idx: Some(2),
                children: vec![],
                strahler_order: 1,
                centrifugal_order: 1,
                distance_from_soma_um: 60.3,
            },
        ];
        let tree = FilamentTree3D {
            nodes,
            branches: Vec::new(),
            root_indices: vec![0],
            branch_point_indices: Vec::new(),
            terminal_indices: vec![3],
            total_cable_length_um: 60.3,
            mean_tortuosity: 1.0,
            max_strahler_order: 1,
            max_centrifugal_order: 1,
            mean_radius_um: 1.0,
            total_volume_um3: 0.0,
            total_surface_area_um2: 0.0,
        };

        // At r = 10.0:
        // - Edge (0->1): 0 inside, 1 on boundary (>=10) -> 1 crossing
        // - Edge (1->2): both >= 10, moves outward -> 0 crossings
        // - Edge (2->3): both outside (20 & 20.6), closest point to origin is ~(0, 2.5, 0) < 10 -> 2 crossings!
        // Total = 3 exact crossings.
        let report = compute_sholl_3d(&tree, &[10.0]).expect("exact Sholl");
        assert_eq!(report.bins[0].intersections, 3);
    }

    #[test]
    fn test_anisotropic_3d_tracing_determinism() {
        let dims = [36usize, 36, 20];
        let voxel_um = [0.5_f64, 0.5, 1.0];
        let mut vol = vec![0.0_f32; dims[0] * dims[1] * dims[2]];
        let soma = [4.0, 9.0, 10.0];
        let tip = [15.0, 9.0, 10.0];
        draw_tube_3d(&mut vol, dims, voxel_um, soma, tip, 1.5, 80.0);

        let params = FilamentTraceParams {
            sigmas_um: vec![0.8, 1.4],
            intensity_threshold: Some(35.0),
            min_branch_length_um: 3.0,
            ..FilamentTraceParams::default()
        };
        let t1 = trace_filaments_3d(&vol, dims, voxel_um, &[soma], &params).unwrap();
        let t2 = trace_filaments_3d(&vol, dims, voxel_um, &[soma], &params).unwrap();
        assert_eq!(t1, t2, "tracing must be 0-bit deterministic across runs");
        assert_eq!(t1.branches.len(), 1);
        assert!(
            det_fabs(t1.total_cable_length_um - 11.0) < 1.2,
            "anisotropic straight neurite length should be ~11.0 um, got {:.2}",
            t1.total_cable_length_um
        );
    }
}
