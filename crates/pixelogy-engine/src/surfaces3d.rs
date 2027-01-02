//! Watertight 3D Marching-Tetrahedra Iso-Surface Extraction, STL/OBJ/glTF 2.0 Export,
//! and Exact Imaris-Class 3D Spatial Relations.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed, `BTreeMap`-ordered for
//! 0-bit deterministic parity between native desktop/HPC and `wasm32-unknown-unknown`.
//!
//! Features:
//! - Provably watertight 3D iso-surface extraction (`extract_surface_mesh_3d` for `f32`
//!   scalar fields and `extract_label_surface_mesh_3d` / `extract_all_label_surfaces_3d`
//!   for `u32` instance label volumes) using the Kuhn 6-tetrahedra cube decomposition
//!   with canonical edge vertex welding, guaranteed consistent outward winding, optional
//!   volume-preserving Taubin smoothing, smooth area-weighted vertex normals, exact mesh
//!   surface area (µm²), exact enclosed signed volume (µm³), and Wadell sphericity.
//! - Zero-dependency mesh exporters:
//!   - Wavefront OBJ (`export_mesh_obj`)
//!   - Binary STL (`export_mesh_stl_binary`)
//!   - Valid glTF 2.0 JSON with embedded RFC 4648 base64 binary buffer (`export_mesh_gltf_json`)
//! - Exact anisotropic 3D spatial relations:
//!   - Surface-to-surface signed Euclidean distances (`compute_surface_to_surface_distances`)
//!   - Spot-to-surface classification (`classify_spots_relative_to_surfaces`) with
//!     `inside_surface_id`, signed `shortest_distance_to_surface_um`, and `kiss_and_run_contact`.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_cbrt, det_fabs, det_floor, det_round, det_sqrt, median_f64, NeumaierSum, PI,
};
use crate::objects3d::euclidean_distance_transform_3d;

// ---------------------------------------------------------------------------
// 1. Core Types
// ---------------------------------------------------------------------------

/// Watertight 3D triangular surface mesh in physical micrometer coordinates `[x_um, y_um, z_um]`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceMesh3D {
    /// Vertex positions in physical µm `[x, y, z]`.
    pub vertices: Vec<[f32; 3]>,
    /// Area-weighted smooth outward unit vertex normals `[nx, ny, nz]`.
    pub normals: Vec<[f32; 3]>,
    /// Counter-clockwise outward-wound triangle vertex indices.
    pub indices: Vec<[u32; 3]>,
    /// Exact summed triangle surface area in µm².
    pub surface_area_um2: f64,
    /// Exact enclosed signed mesh volume in µm³ (positive for outward-wound closed meshes).
    pub volume_um3: f64,
    /// Wadell sphericity $\Psi = \pi^{1/3} (6 |V|)^{2/3} / A \in [0, 1]$.
    pub sphericity: f64,
    /// Physical axis-aligned bounding box minimum `[min_x, min_y, min_z]` in µm.
    pub bbox_min_um: [f64; 3],
    /// Physical axis-aligned bounding box maximum `[max_x, max_y, max_z]` in µm.
    pub bbox_max_um: [f64; 3],
    /// Volume-weighted centroid `[cx, cy, cz]` in µm (falls back to vertex mean if volume is 0).
    pub centroid_um: [f64; 3],
    /// `true` iff the mesh is non-empty and every directed half-edge has an exact opposite twin.
    pub is_watertight: bool,
    /// Optional instance label ID when extracted from a `u32` label volume.
    pub label_id: Option<u32>,
    /// Iso-value used during extraction.
    pub iso_value: f32,
}

impl SurfaceMesh3D {
    fn empty(label_id: Option<u32>, iso_value: f32) -> Self {
        Self {
            vertices: Vec::new(),
            normals: Vec::new(),
            indices: Vec::new(),
            surface_area_um2: 0.0,
            volume_um3: 0.0,
            sphericity: 0.0,
            bbox_min_um: [0.0, 0.0, 0.0],
            bbox_max_um: [0.0, 0.0, 0.0],
            centroid_um: [0.0, 0.0, 0.0],
            is_watertight: false,
            label_id,
            iso_value,
        }
    }
}

/// Unified source descriptor for [`extract_surface_mesh_3d_from_source`].
#[derive(Debug, Clone, Copy)]
pub enum SurfaceSource3D<'a> {
    /// Continuous scalar field extracted at `iso_value` (inside = `v >= iso_value`).
    ScalarField { values: &'a [f32], iso_value: f32 },
    /// Discrete `u32` instance label volume extracting a single `label_id` with optional
    /// volume-preserving Taubin smoothing passes.
    InstanceLabel {
        labels: &'a [u32],
        label_id: u32,
        smooth_iterations: usize,
    },
}

/// Per-object signed 3D surface-to-surface distance summary from an object in `labels_a`
/// to the surface set `labels_b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurfaceToSurfaceDistance {
    /// Object label ID in `labels_a`.
    pub label_a: u32,
    /// Nearest object label ID in `labels_b` (deterministic smallest ID on ties).
    pub nearest_label_b: u32,
    /// Number of voxels belonging to `label_a`.
    pub voxel_count_a: usize,
    /// Minimum signed distance from `label_a` to `labels_b` in µm (`< 0` when penetrating `B`).
    pub min_distance_um: f64,
    /// Median signed distance across all voxels of `label_a` to `labels_b` in µm.
    pub median_distance_um: f64,
    /// Maximum signed distance across all voxels of `label_a` to `labels_b` in µm.
    pub max_distance_um: f64,
    /// Arithmetic mean signed distance across all voxels of `label_a` to `labels_b` in µm.
    pub mean_distance_um: f64,
    /// Fraction of `label_a`'s voxels lying inside `labels_b` (`[0.0, 1.0]`).
    pub inside_fraction: f64,
    /// `true` iff any voxel of `label_a` lies inside `labels_b` (`min_distance_um < 0.0`).
    pub is_overlapping: bool,
}

/// Classification of a 3D spot relative to labeled 3D surfaces.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpotSurfaceRelation {
    /// Zero-based index of the spot in the input slice.
    pub spot_index: usize,
    /// Physical spot coordinates `[x_um, y_um, z_um]`.
    pub position_um: [f64; 3],
    /// Label ID of the enclosing surface if the spot lies inside one, otherwise `None`.
    pub inside_surface_id: Option<u32>,
    /// Label ID of the closest surface (equals `inside_surface_id` when inside).
    pub nearest_surface_id: Option<u32>,
    /// Signed shortest Euclidean distance to the surface boundary in µm
    /// (`< 0` inside surface, `>= 0` outside surface).
    pub shortest_distance_to_surface_um: f64,
    /// `true` iff `|shortest_distance_to_surface_um| <= contact_threshold_um`.
    pub kiss_and_run_contact: bool,
}

// ---------------------------------------------------------------------------
// 2. Validation Helpers
// ---------------------------------------------------------------------------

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
// 3. Watertight 3D Iso-Surface Extraction (Kuhn 6-Tetrahedra Marching)
// ---------------------------------------------------------------------------

/// 8 corners of the unit cube in `(dx, dy, dz)` order:
/// `c0=(0,0,0), c1=(1,0,0), c2=(0,1,0), c3=(1,1,0), c4=(0,0,1), c5=(1,0,1), c6=(0,1,1), c7=(1,1,1)`.
const CUBE_CORNERS: [[usize; 3]; 8] = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [1, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [0, 1, 1],
    [1, 1, 1],
];

/// Kuhn's 6-tetrahedra decomposition of the unit cube.
///
/// Every tetrahedron has positive orientation `det(p1-p0, p2-p0, p3-p0) = +1`,
/// and opposite cube faces share identical diagonal splits so adjacent cubes match
/// edge-for-edge with zero topological ambiguity (100% watertight 2-manifold).
const KUHN_TETS: [[usize; 4]; 6] = [
    [0, 1, 3, 7],
    [0, 1, 7, 5],
    [0, 2, 7, 3],
    [0, 2, 6, 7],
    [0, 4, 5, 7],
    [0, 4, 7, 6],
];

#[inline]
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn norm3(a: [f64; 3]) -> f64 {
    det_sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])
}

/// Check whether a triangle mesh is closed and consistently oriented:
/// non-empty, zero degenerate triangles, and every directed half-edge `(a, b)`
/// occurs exactly once and has an exact opposite half-edge `(b, a)` occurring once.
pub fn check_mesh_watertight(indices: &[[u32; 3]]) -> bool {
    if indices.is_empty() {
        return false;
    }
    let mut half_edges: BTreeMap<(u32, u32), u32> = BTreeMap::new();
    for &[a, b, c] in indices {
        if a == b || b == c || c == a {
            return false;
        }
        for edge in [(a, b), (b, c), (c, a)] {
            let count = half_edges.entry(edge).or_insert(0);
            *count += 1;
            if *count > 1 {
                return false;
            }
        }
    }
    for &(a, b) in half_edges.keys() {
        if half_edges.get(&(b, a)) != Some(&1) {
            return false;
        }
    }
    true
}

/// Recompute area-weighted smooth normals, surface area, signed volume, sphericity,
/// bounding box, centroid, and watertightness from raw `f64` vertex positions and triangles.
fn finalize_surface_mesh(
    verts_f64: &[[f64; 3]],
    indices: Vec<[u32; 3]>,
    label_id: Option<u32>,
    iso_value: f32,
) -> SurfaceMesh3D {
    if verts_f64.is_empty() || indices.is_empty() {
        return SurfaceMesh3D::empty(label_id, iso_value);
    }

    let n_verts = verts_f64.len();
    let mut bbox_min = [f64::INFINITY; 3];
    let mut bbox_max = [f64::NEG_INFINITY; 3];
    let mut sum_v = [NeumaierSum::new(), NeumaierSum::new(), NeumaierSum::new()];

    for v in verts_f64 {
        for k in 0..3 {
            if v[k] < bbox_min[k] {
                bbox_min[k] = v[k];
            }
            if v[k] > bbox_max[k] {
                bbox_max[k] = v[k];
            }
            sum_v[k].add(v[k]);
        }
    }

    // Shift coordinates by vertex mean before signed volume summation to avoid
    // catastrophic cancellation when meshes are far from the origin.
    let inv_nv = 1.0 / (n_verts as f64);
    let ref_origin = [
        sum_v[0].total() * inv_nv,
        sum_v[1].total() * inv_nv,
        sum_v[2].total() * inv_nv,
    ];

    let mut normal_acc = vec![[0.0_f64; 3]; n_verts];
    let mut area_sum = NeumaierSum::new();
    let mut vol6_sum = NeumaierSum::new();
    let mut cx_sum = NeumaierSum::new();
    let mut cy_sum = NeumaierSum::new();
    let mut cz_sum = NeumaierSum::new();

    for &[i0, i1, i2] in &indices {
        let p0 = verts_f64[i0 as usize];
        let p1 = verts_f64[i1 as usize];
        let p2 = verts_f64[i2 as usize];

        let e1 = sub3(p1, p0);
        let e2 = sub3(p2, p0);
        let fn_vec = cross3(e1, e2);
        let mag = norm3(fn_vec);
        area_sum.add(0.5 * mag);

        // Area-weighted smooth vertex normal accumulation (`|fn_vec| = 2 * area`).
        for &idx in &[i0 as usize, i1 as usize, i2 as usize] {
            normal_acc[idx][0] += fn_vec[0];
            normal_acc[idx][1] += fn_vec[1];
            normal_acc[idx][2] += fn_vec[2];
        }

        // Exact signed tetrahedron volume relative to `ref_origin`.
        let q0 = sub3(p0, ref_origin);
        let q1 = sub3(p1, ref_origin);
        let q2 = sub3(p2, ref_origin);
        let v6 = dot3(q0, cross3(q1, q2));
        vol6_sum.add(v6);
        // Volume-weighted centroid contribution: tet centroid = (q0 + q1 + q2) / 4.
        cx_sum.add(v6 * (q0[0] + q1[0] + q2[0]));
        cy_sum.add(v6 * (q0[1] + q1[1] + q2[1]));
        cz_sum.add(v6 * (q0[2] + q1[2] + q2[2]));
    }

    let surface_area_um2 = area_sum.total();
    let vol6 = vol6_sum.total();
    let volume_um3 = vol6 / 6.0;
    let abs_vol = det_fabs(volume_um3);

    let sphericity = if surface_area_um2 > 1e-15 && abs_vol > 1e-18 {
        (det_cbrt(PI * (6.0 * abs_vol) * (6.0 * abs_vol)) / surface_area_um2).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let centroid_um = if det_fabs(vol6) > 1e-15 {
        [
            ref_origin[0] + cx_sum.total() / (4.0 * vol6),
            ref_origin[1] + cy_sum.total() / (4.0 * vol6),
            ref_origin[2] + cz_sum.total() / (4.0 * vol6),
        ]
    } else {
        ref_origin
    };

    let vertices: Vec<[f32; 3]> = verts_f64
        .iter()
        .map(|p| [p[0] as f32, p[1] as f32, p[2] as f32])
        .collect();

    let normals: Vec<[f32; 3]> = normal_acc
        .iter()
        .map(|n| {
            let len = norm3(*n);
            if len > 1e-15 {
                let inv = 1.0 / len;
                [
                    (n[0] * inv) as f32,
                    (n[1] * inv) as f32,
                    (n[2] * inv) as f32,
                ]
            } else {
                [0.0, 0.0, 1.0]
            }
        })
        .collect();

    let is_watertight = check_mesh_watertight(&indices);

    SurfaceMesh3D {
        vertices,
        normals,
        indices,
        surface_area_um2,
        volume_um3,
        sphericity,
        bbox_min_um: bbox_min,
        bbox_max_um: bbox_max,
        centroid_um,
        is_watertight,
        label_id,
        iso_value,
    }
}

/// Volume-preserving Taubin $\lambda|\mu$ mesh smoothing on `f64` vertex coordinates.
/// Preserves exact mesh topology and watertightness while eliminating voxel staircase facets.
fn taubin_smooth_vertices(
    verts: &mut [[f64; 3]],
    indices: &[[u32; 3]],
    iterations: usize,
    lambda: f64,
    mu: f64,
) {
    if iterations == 0 || verts.is_empty() || indices.is_empty() {
        return;
    }
    let n = verts.len();
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n];
    for &[a, b, c] in indices {
        let (a, b, c) = (a as usize, b as usize, c as usize);
        adj[a].push(b);
        adj[a].push(c);
        adj[b].push(a);
        adj[b].push(c);
        adj[c].push(a);
        adj[c].push(b);
    }
    for nbrs in &mut adj {
        nbrs.sort_unstable();
        nbrs.dedup();
    }

    let mut scratch = vec![[0.0_f64; 3]; n];
    for _ in 0..iterations {
        for &weight in &[lambda, mu] {
            for (i, nbrs) in adj.iter().enumerate() {
                if nbrs.is_empty() {
                    scratch[i] = verts[i];
                    continue;
                }
                let mut sx = 0.0_f64;
                let mut sy = 0.0_f64;
                let mut sz = 0.0_f64;
                for &j in nbrs {
                    sx += verts[j][0];
                    sy += verts[j][1];
                    sz += verts[j][2];
                }
                let inv_k = 1.0 / (nbrs.len() as f64);
                let mx = sx * inv_k;
                let my = sy * inv_k;
                let mz = sz * inv_k;
                scratch[i] = [
                    verts[i][0] + weight * (mx - verts[i][0]),
                    verts[i][1] + weight * (my - verts[i][1]),
                    verts[i][2] + weight * (mz - verts[i][2]),
                ];
            }
            verts.copy_from_slice(&scratch);
        }
    }
}

/// Core watertight Marching-Tetrahedra extractor over a sub-box of a scalar field with
/// 1-voxel virtual exterior padding so objects touching volume borders remain closed.
#[allow(clippy::too_many_arguments)]
fn march_tetrahedra_subgrid<F>(
    sub_dims: [usize; 3],
    origin_vox: [usize; 3],
    voxel_um: [f64; 3],
    iso_value: f64,
    pad_value: f64,
    sample_local: F,
) -> (Vec<[f64; 3]>, Vec<[u32; 3]>)
where
    F: Fn(usize, usize, usize) -> f64,
{
    let [sw, sh, sd] = sub_dims;
    let pw = sw + 2;
    let ph = sh + 2;
    let pd = sd + 2;
    let p_wh = pw * ph;
    let [ox, oy, oz] = origin_vox;
    let [dx, dy, dz] = voxel_um;

    // Sample on padded coordinates `px in 0..pw, py in 0..ph, pz in 0..pd`.
    // Simulation of Simplicity (SoS): perturb exact ties `v == iso_value` strictly below
    // `iso_value` so no grid corner ever coincides with the iso-surface (eliminating
    // degenerate 1e-6 corner caps with skewed diagonal normals at sphere poles).
    let sample_padded = |px: usize, py: usize, pz: usize| -> f64 {
        if px == 0 || px > sw || py == 0 || py > sh || pz == 0 || pz > sd {
            pad_value
        } else {
            let v = sample_local(px - 1, py - 1, pz - 1);
            if !v.is_finite() {
                pad_value
            } else if det_fabs(v - iso_value) <= 1e-7 {
                iso_value - 1e-7
            } else {
                v
            }
        }
    };

    let corner_key = |px: usize, py: usize, pz: usize| -> u64 {
        (pz as u64) * (p_wh as u64) + (py as u64) * (pw as u64) + (px as u64)
    };

    let corner_pos = |px: usize, py: usize, pz: usize| -> [f64; 3] {
        [
            ((ox as isize) + (px as isize) - 1) as f64 * dx,
            ((oy as isize) + (py as isize) - 1) as f64 * dy,
            ((oz as isize) + (pz as isize) - 1) as f64 * dz,
        ]
    };

    let mut edge_to_vertex: BTreeMap<(u64, u64), u32> = BTreeMap::new();
    let mut vertices: Vec<[f64; 3]> = Vec::new();
    let mut indices: Vec<[u32; 3]> = Vec::new();

    let get_or_insert_edge_vertex = |k0: u64,
                                     p0: [f64; 3],
                                     v0: f64,
                                     k1: u64,
                                     p1: [f64; 3],
                                     v1: f64,
                                     edge_map: &mut BTreeMap<(u64, u64), u32>,
                                     verts: &mut Vec<[f64; 3]>|
     -> u32 {
        let (ea, eb, pa, pb, va, vb) = if k0 < k1 {
            (k0, k1, p0, p1, v0, v1)
        } else {
            (k1, k0, p1, p0, v1, v0)
        };
        if let Some(&idx) = edge_map.get(&(ea, eb)) {
            return idx;
        }
        let denom = vb - va;
        // Clamp t strictly inside `(0, 1)` (Simulation of Simplicity) so no two distinct
        // grid edges ever collapse onto a shared corner vertex or create degenerate faces.
        let t = if det_fabs(denom) > 1e-18 {
            ((iso_value - va) / denom).clamp(1e-6, 1.0 - 1e-6)
        } else {
            0.5
        };
        let pos = [
            pa[0] + t * (pb[0] - pa[0]),
            pa[1] + t * (pb[1] - pa[1]),
            pa[2] + t * (pb[2] - pa[2]),
        ];
        let idx = verts.len() as u32;
        verts.push(pos);
        edge_map.insert((ea, eb), idx);
        idx
    };

    let emit_oriented_tri = |i0: u32,
                             i1: u32,
                             i2: u32,
                             c_in: [f64; 3],
                             c_out: [f64; 3],
                             verts: &[[f64; 3]],
                             tris: &mut Vec<[u32; 3]>| {
        let v0 = verts[i0 as usize];
        let v1 = verts[i1 as usize];
        let v2 = verts[i2 as usize];
        let normal = cross3(sub3(v1, v0), sub3(v2, v0));
        let outward_hint = sub3(c_out, c_in);
        if dot3(normal, outward_hint) >= 0.0 {
            tris.push([i0, i1, i2]);
        } else {
            tris.push([i0, i2, i1]);
        }
    };

    // Iterate over all `(pw - 1) x (ph - 1) x (pd - 1)` unit cells.
    for pz in 0..(pd - 1) {
        for py in 0..(ph - 1) {
            for px in 0..(pw - 1) {
                let mut vals = [0.0_f64; 8];
                let mut inside_mask = 0u8;
                for (ci, &[cx, cy, cz]) in CUBE_CORNERS.iter().enumerate() {
                    let v = sample_padded(px + cx, py + cy, pz + cz);
                    vals[ci] = v;
                    if v >= iso_value {
                        inside_mask |= 1u8 << ci;
                    }
                }
                if inside_mask == 0 || inside_mask == 0xFF {
                    continue;
                }

                let mut keys = [0u64; 8];
                let mut pos = [[0.0_f64; 3]; 8];
                for (ci, &[cx, cy, cz]) in CUBE_CORNERS.iter().enumerate() {
                    keys[ci] = corner_key(px + cx, py + cy, pz + cz);
                    pos[ci] = corner_pos(px + cx, py + cy, pz + cz);
                }

                for &tet in &KUHN_TETS {
                    let mut inside_local = [0usize; 4];
                    let mut outside_local = [0usize; 4];
                    let mut n_in = 0usize;
                    let mut n_out = 0usize;
                    for &c in &tet {
                        if vals[c] >= iso_value {
                            inside_local[n_in] = c;
                            n_in += 1;
                        } else {
                            outside_local[n_out] = c;
                            n_out += 1;
                        }
                    }
                    if n_in == 0 || n_in == 4 {
                        continue;
                    }

                    let mut c_in = [0.0_f64; 3];
                    for &c in &inside_local[..n_in] {
                        c_in[0] += pos[c][0];
                        c_in[1] += pos[c][1];
                        c_in[2] += pos[c][2];
                    }
                    let inv_in = 1.0 / (n_in as f64);
                    c_in[0] *= inv_in;
                    c_in[1] *= inv_in;
                    c_in[2] *= inv_in;

                    let mut c_out = [0.0_f64; 3];
                    for &c in &outside_local[..n_out] {
                        c_out[0] += pos[c][0];
                        c_out[1] += pos[c][1];
                        c_out[2] += pos[c][2];
                    }
                    let inv_out = 1.0 / (n_out as f64);
                    c_out[0] *= inv_out;
                    c_out[1] *= inv_out;
                    c_out[2] *= inv_out;

                    match n_in {
                        1 => {
                            let i0 = inside_local[0];
                            let o0 = outside_local[0];
                            let o1 = outside_local[1];
                            let o2 = outside_local[2];
                            let va = get_or_insert_edge_vertex(
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vb = get_or_insert_edge_vertex(
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                keys[o1],
                                pos[o1],
                                vals[o1],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vc = get_or_insert_edge_vertex(
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                keys[o2],
                                pos[o2],
                                vals[o2],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            emit_oriented_tri(va, vb, vc, c_in, c_out, &vertices, &mut indices);
                        }
                        3 => {
                            let o0 = outside_local[0];
                            let i0 = inside_local[0];
                            let i1 = inside_local[1];
                            let i2 = inside_local[2];
                            let va = get_or_insert_edge_vertex(
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vb = get_or_insert_edge_vertex(
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                keys[i1],
                                pos[i1],
                                vals[i1],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vc = get_or_insert_edge_vertex(
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                keys[i2],
                                pos[i2],
                                vals[i2],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            emit_oriented_tri(va, vb, vc, c_in, c_out, &vertices, &mut indices);
                        }
                        2 => {
                            let i0 = inside_local[0];
                            let i1 = inside_local[1];
                            let o0 = outside_local[0];
                            let o1 = outside_local[1];
                            // Cyclic quad around the separating ribbon:
                            // a = (i0, o0), b = (i0, o1), c = (i1, o1), d = (i1, o0).
                            let va = get_or_insert_edge_vertex(
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vb = get_or_insert_edge_vertex(
                                keys[i0],
                                pos[i0],
                                vals[i0],
                                keys[o1],
                                pos[o1],
                                vals[o1],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vc = get_or_insert_edge_vertex(
                                keys[i1],
                                pos[i1],
                                vals[i1],
                                keys[o1],
                                pos[o1],
                                vals[o1],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            let vd = get_or_insert_edge_vertex(
                                keys[i1],
                                pos[i1],
                                vals[i1],
                                keys[o0],
                                pos[o0],
                                vals[o0],
                                &mut edge_to_vertex,
                                &mut vertices,
                            );
                            emit_oriented_tri(va, vb, vc, c_in, c_out, &vertices, &mut indices);
                            emit_oriented_tri(va, vc, vd, c_in, c_out, &vertices, &mut indices);
                        }
                        _ => {}
                    }
                }
            }
        }
    }

    (vertices, indices)
}

/// Extract a watertight 3D iso-surface mesh from a scalar `f32` volume (`dims = [width, height, depth]`,
/// Z-major linear layout `z * width * height + y * width + x`) at `iso_value`.
///
/// Regions with `field >= iso_value` are treated as interior; outward normals point toward
/// `field < iso_value`. Physical coordinates follow Pixelogy's `[x * dx, y * dy, z * dz]`
/// voxel-center convention.
pub fn extract_surface_mesh_3d(
    field: &[f32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
    iso_value: f32,
) -> EngineResult<SurfaceMesh3D> {
    let _total = validate_dims_3d(dims, field.len(), "extract_surface_mesh_3d")?;
    validate_voxel_um(voxel_um, "extract_surface_mesh_3d")?;
    if !iso_value.is_finite() {
        return Err(EngineError::InvalidInput(
            "extract_surface_mesh_3d: iso_value must be finite".into(),
        ));
    }

    let [w, h, d] = dims;
    let wh = w * h;
    let iso_f64 = iso_value as f64;

    // Locate tight bounding box of interior voxels (`>= iso_value`) so large sparse volumes
    // only march active cells while preserving exact interpolation with a 1-voxel margin.
    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut min_z = d;
    let mut max_z = 0usize;
    let mut any_inside = false;
    let mut min_finite = iso_f64;

    for z in 0..d {
        let zb = z * wh;
        for y in 0..h {
            let yb = zb + y * w;
            for x in 0..w {
                let v = field[yb + x] as f64;
                if v.is_finite() {
                    if v < min_finite {
                        min_finite = v;
                    }
                    if v >= iso_f64 {
                        any_inside = true;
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
                        if z < min_z {
                            min_z = z;
                        }
                        if z > max_z {
                            max_z = z;
                        }
                    }
                }
            }
        }
    }

    if !any_inside {
        return Ok(SurfaceMesh3D::empty(None, iso_value));
    }

    let bx0 = min_x.saturating_sub(1);
    let bx1 = (max_x + 2).min(w);
    let by0 = min_y.saturating_sub(1);
    let by1 = (max_y + 2).min(h);
    let bz0 = min_z.saturating_sub(1);
    let bz1 = (max_z + 2).min(d);

    let pad_value = (min_finite - 1.0).min(iso_f64 - 1.0);
    let (verts, indices) = march_tetrahedra_subgrid(
        [bx1 - bx0, by1 - by0, bz1 - bz0],
        [bx0, by0, bz0],
        voxel_um,
        iso_f64,
        pad_value,
        |lx, ly, lz| field[(bz0 + lz) * wh + (by0 + ly) * w + (bx0 + lx)] as f64,
    );

    Ok(finalize_surface_mesh(&verts, indices, None, iso_value))
}

/// Extract a watertight 3D surface mesh for a single integer instance `label_id` (`> 0`)
/// from a `u32` label volume, with optional volume-preserving Taubin smoothing (`smooth_iterations`,
/// recommended `6..=10` for smooth biological surfaces, or `0` for raw voxel-exact iso-surface).
pub fn extract_label_surface_mesh_3d(
    labels: &[u32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
    label_id: u32,
    smooth_iterations: usize,
) -> EngineResult<SurfaceMesh3D> {
    let _total = validate_dims_3d(dims, labels.len(), "extract_label_surface_mesh_3d")?;
    validate_voxel_um(voxel_um, "extract_label_surface_mesh_3d")?;
    if label_id == 0 {
        return Err(EngineError::InvalidInput(
            "extract_label_surface_mesh_3d: label_id must be > 0 (0 is background)".into(),
        ));
    }

    let [w, h, d] = dims;
    let wh = w * h;

    let mut min_x = w;
    let mut max_x = 0usize;
    let mut min_y = h;
    let mut max_y = 0usize;
    let mut min_z = d;
    let mut max_z = 0usize;
    let mut found = false;

    for z in 0..d {
        let zb = z * wh;
        for y in 0..h {
            let yb = zb + y * w;
            for x in 0..w {
                if labels[yb + x] == label_id {
                    found = true;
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
                    if z < min_z {
                        min_z = z;
                    }
                    if z > max_z {
                        max_z = z;
                    }
                }
            }
        }
    }

    if !found {
        return Ok(SurfaceMesh3D::empty(Some(label_id), 0.5));
    }

    let bx0 = min_x.saturating_sub(1);
    let bx1 = (max_x + 2).min(w);
    let by0 = min_y.saturating_sub(1);
    let by1 = (max_y + 2).min(h);
    let bz0 = min_z.saturating_sub(1);
    let bz1 = (max_z + 2).min(d);

    let sub_w = bx1 - bx0;
    let sub_h = by1 - by0;
    let sub_d = bz1 - bz0;
    let (mut verts, indices) = if smooth_iterations > 0 {
        // 1-pass separable 3D binomial [0.25, 0.5, 0.25] pre-filter on the binary indicator
        // eliminates voxel staircase facets while preserving exact 0.5 iso-surface volume.
        let sw = sub_w + 2;
        let sh = sub_h + 2;
        let sd = sub_d + 2;
        let swh = sw * sh;
        let mut f0 = vec![0.0_f64; sw * sh * sd];
        for lz in 0..sub_d {
            for ly in 0..sub_h {
                for lx in 0..sub_w {
                    if labels[(bz0 + lz) * wh + (by0 + ly) * w + (bx0 + lx)] == label_id {
                        f0[(lz + 1) * swh + (ly + 1) * sw + (lx + 1)] = 1.0;
                    }
                }
            }
        }
        let mut fx = vec![0.0_f64; f0.len()];
        for z in 0..sd {
            for y in 0..sh {
                let row = z * swh + y * sw;
                for x in 0..sw {
                    let l = if x > 0 { f0[row + x - 1] } else { 0.0 };
                    let r = if x + 1 < sw { f0[row + x + 1] } else { 0.0 };
                    fx[row + x] = 0.25 * l + 0.50 * f0[row + x] + 0.25 * r;
                }
            }
        }
        let mut fy = vec![0.0_f64; f0.len()];
        for z in 0..sd {
            for y in 0..sh {
                for x in 0..sw {
                    let u = if y > 0 {
                        fx[z * swh + (y - 1) * sw + x]
                    } else {
                        0.0
                    };
                    let dn = if y + 1 < sh {
                        fx[z * swh + (y + 1) * sw + x]
                    } else {
                        0.0
                    };
                    fy[z * swh + y * sw + x] =
                        0.25 * u + 0.50 * fx[z * swh + y * sw + x] + 0.25 * dn;
                }
            }
        }
        let mut fz = vec![0.0_f64; f0.len()];
        for z in 0..sd {
            for y in 0..sh {
                let off = y * sw;
                for x in 0..sw {
                    let b = if z > 0 {
                        fy[(z - 1) * swh + off + x]
                    } else {
                        0.0
                    };
                    let f = if z + 1 < sd {
                        fy[(z + 1) * swh + off + x]
                    } else {
                        0.0
                    };
                    fz[z * swh + off + x] = 0.25 * b + 0.50 * fy[z * swh + off + x] + 0.25 * f;
                }
            }
        }
        march_tetrahedra_subgrid(
            [sub_w, sub_h, sub_d],
            [bx0, by0, bz0],
            voxel_um,
            0.5,
            0.0,
            |lx, ly, lz| fz[(lz + 1) * swh + (ly + 1) * sw + (lx + 1)],
        )
    } else {
        march_tetrahedra_subgrid(
            [sub_w, sub_h, sub_d],
            [bx0, by0, bz0],
            voxel_um,
            0.5,
            0.0,
            |lx, ly, lz| {
                if labels[(bz0 + lz) * wh + (by0 + ly) * w + (bx0 + lx)] == label_id {
                    1.0
                } else {
                    0.0
                }
            },
        )
    };

    if smooth_iterations > 0 {
        taubin_smooth_vertices(&mut verts, &indices, smooth_iterations, 0.50, -0.53);
    }

    Ok(finalize_surface_mesh(&verts, indices, Some(label_id), 0.5))
}

/// Extract watertight 3D surface meshes for every distinct non-zero instance label ID
/// in `labels`, returned in deterministic ascending `label_id` order.
pub fn extract_all_label_surfaces_3d(
    labels: &[u32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
    smooth_iterations: usize,
) -> EngineResult<BTreeMap<u32, SurfaceMesh3D>> {
    let _total = validate_dims_3d(dims, labels.len(), "extract_all_label_surfaces_3d")?;
    validate_voxel_um(voxel_um, "extract_all_label_surfaces_3d")?;

    let [w, h, d] = dims;
    let wh = w * h;

    // Single pass to gather bounding boxes for all labels.
    let mut bboxes: BTreeMap<u32, [usize; 6]> = BTreeMap::new();
    for z in 0..d {
        let zb = z * wh;
        for y in 0..h {
            let yb = zb + y * w;
            for x in 0..w {
                let lbl = labels[yb + x];
                if lbl == 0 {
                    continue;
                }
                bboxes
                    .entry(lbl)
                    .and_modify(|bb| {
                        if x < bb[0] {
                            bb[0] = x;
                        }
                        if x > bb[3] {
                            bb[3] = x;
                        }
                        if y < bb[1] {
                            bb[1] = y;
                        }
                        if y > bb[4] {
                            bb[4] = y;
                        }
                        if z < bb[2] {
                            bb[2] = z;
                        }
                        if z > bb[5] {
                            bb[5] = z;
                        }
                    })
                    .or_insert([x, y, z, x, y, z]);
            }
        }
    }

    let mut meshes = BTreeMap::new();
    for (lbl, [min_x, min_y, min_z, max_x, max_y, max_z]) in bboxes {
        let bx0 = min_x.saturating_sub(1);
        let bx1 = (max_x + 2).min(w);
        let by0 = min_y.saturating_sub(1);
        let by1 = (max_y + 2).min(h);
        let bz0 = min_z.saturating_sub(1);
        let bz1 = (max_z + 2).min(d);

        let sub_w = bx1 - bx0;
        let sub_h = by1 - by0;
        let sub_d = bz1 - bz0;
        let (mut verts, indices) = if smooth_iterations > 0 {
            let sw = sub_w + 2;
            let sh = sub_h + 2;
            let sd = sub_d + 2;
            let swh = sw * sh;
            let mut f0 = vec![0.0_f64; sw * sh * sd];
            for lz in 0..sub_d {
                for ly in 0..sub_h {
                    for lx in 0..sub_w {
                        if labels[(bz0 + lz) * wh + (by0 + ly) * w + (bx0 + lx)] == lbl {
                            f0[(lz + 1) * swh + (ly + 1) * sw + (lx + 1)] = 1.0;
                        }
                    }
                }
            }
            let mut fx = vec![0.0_f64; f0.len()];
            for z in 0..sd {
                for y in 0..sh {
                    let row = z * swh + y * sw;
                    for x in 0..sw {
                        let l = if x > 0 { f0[row + x - 1] } else { 0.0 };
                        let r = if x + 1 < sw { f0[row + x + 1] } else { 0.0 };
                        fx[row + x] = 0.25 * l + 0.50 * f0[row + x] + 0.25 * r;
                    }
                }
            }
            let mut fy = vec![0.0_f64; f0.len()];
            for z in 0..sd {
                for y in 0..sh {
                    for x in 0..sw {
                        let u = if y > 0 {
                            fx[z * swh + (y - 1) * sw + x]
                        } else {
                            0.0
                        };
                        let dn = if y + 1 < sh {
                            fx[z * swh + (y + 1) * sw + x]
                        } else {
                            0.0
                        };
                        fy[z * swh + y * sw + x] =
                            0.25 * u + 0.50 * fx[z * swh + y * sw + x] + 0.25 * dn;
                    }
                }
            }
            let mut fz = vec![0.0_f64; f0.len()];
            for z in 0..sd {
                for y in 0..sh {
                    let off = y * sw;
                    for x in 0..sw {
                        let b = if z > 0 {
                            fy[(z - 1) * swh + off + x]
                        } else {
                            0.0
                        };
                        let f = if z + 1 < sd {
                            fy[(z + 1) * swh + off + x]
                        } else {
                            0.0
                        };
                        fz[z * swh + off + x] = 0.25 * b + 0.50 * fy[z * swh + off + x] + 0.25 * f;
                    }
                }
            }
            march_tetrahedra_subgrid(
                [sub_w, sub_h, sub_d],
                [bx0, by0, bz0],
                voxel_um,
                0.5,
                0.0,
                |lx, ly, lz| fz[(lz + 1) * swh + (ly + 1) * sw + (lx + 1)],
            )
        } else {
            march_tetrahedra_subgrid(
                [sub_w, sub_h, sub_d],
                [bx0, by0, bz0],
                voxel_um,
                0.5,
                0.0,
                |lx, ly, lz| {
                    if labels[(bz0 + lz) * wh + (by0 + ly) * w + (bx0 + lx)] == lbl {
                        1.0
                    } else {
                        0.0
                    }
                },
            )
        };
        if smooth_iterations > 0 {
            taubin_smooth_vertices(&mut verts, &indices, smooth_iterations, 0.50, -0.53);
        }
        meshes.insert(lbl, finalize_surface_mesh(&verts, indices, Some(lbl), 0.5));
    }

    Ok(meshes)
}

/// Dispatch iso-surface extraction from either a scalar `f32` field or a `u32` instance label volume.
pub fn extract_surface_mesh_3d_from_source(
    source: SurfaceSource3D<'_>,
    dims: [usize; 3],
    voxel_um: [f64; 3],
) -> EngineResult<SurfaceMesh3D> {
    match source {
        SurfaceSource3D::ScalarField { values, iso_value } => {
            extract_surface_mesh_3d(values, dims, voxel_um, iso_value)
        }
        SurfaceSource3D::InstanceLabel {
            labels,
            label_id,
            smooth_iterations,
        } => extract_label_surface_mesh_3d(labels, dims, voxel_um, label_id, smooth_iterations),
    }
}

// ---------------------------------------------------------------------------
// 4. Mesh Exporters: OBJ, Binary STL, Embedded-Base64 glTF 2.0 JSON
// ---------------------------------------------------------------------------

/// Export a [`SurfaceMesh3D`] to Wavefront OBJ text format (vertices, smooth vertex normals,
/// and 1-indexed `v//vn` triangular faces).
pub fn export_mesh_obj(mesh: &SurfaceMesh3D) -> String {
    let est_cap = 256 + mesh.vertices.len() * 64 + mesh.indices.len() * 32;
    let mut out = String::with_capacity(est_cap);
    let _ = writeln!(out, "# Pixelogy SurfaceMesh3D (Wavefront OBJ)");
    let _ = writeln!(
        out,
        "# vertices={} triangles={} area_um2={:.6} volume_um3={:.6} sphericity={:.6}",
        mesh.vertices.len(),
        mesh.indices.len(),
        mesh.surface_area_um2,
        mesh.volume_um3,
        mesh.sphericity
    );
    if let Some(id) = mesh.label_id {
        let _ = writeln!(out, "o surface_label_{id}");
    } else {
        let _ = writeln!(out, "o surface_mesh");
    }

    for v in &mesh.vertices {
        let _ = writeln!(out, "v {:.6} {:.6} {:.6}", v[0], v[1], v[2]);
    }
    let has_normals = mesh.normals.len() == mesh.vertices.len();
    if has_normals {
        for n in &mesh.normals {
            let _ = writeln!(out, "vn {:.6} {:.6} {:.6}", n[0], n[1], n[2]);
        }
    }
    for &[a, b, c] in &mesh.indices {
        let i0 = a + 1;
        let i1 = b + 1;
        let i2 = c + 1;
        if has_normals {
            let _ = writeln!(out, "f {i0}//{i0} {i1}//{i1} {i2}//{i2}");
        } else {
            let _ = writeln!(out, "f {i0} {i1} {i2}");
        }
    }
    out
}

/// Export a [`SurfaceMesh3D`] to standard binary STL (`80`-byte header + `u32` LE triangle count
/// + `50` bytes per triangle).
pub fn export_mesh_stl_binary(mesh: &SurfaceMesh3D) -> Vec<u8> {
    let tri_count = mesh.indices.len();
    let mut bytes = Vec::with_capacity(84 + tri_count * 50);

    // 80-byte binary header (intentionally does not begin with "solid" so parsers
    // unambiguously recognize binary STL format).
    let mut header = [0u8; 80];
    let tag = b"Pixelogy binary STL (units: um)";
    header[..tag.len()].copy_from_slice(tag);
    bytes.extend_from_slice(&header);

    bytes.extend_from_slice(&(tri_count as u32).to_le_bytes());

    for &[i0, i1, i2] in &mesh.indices {
        let p0 = mesh.vertices[i0 as usize];
        let p1 = mesh.vertices[i1 as usize];
        let p2 = mesh.vertices[i2 as usize];

        let v0 = [p0[0] as f64, p0[1] as f64, p0[2] as f64];
        let v1 = [p1[0] as f64, p1[1] as f64, p1[2] as f64];
        let v2 = [p2[0] as f64, p2[1] as f64, p2[2] as f64];
        let fn_vec = cross3(sub3(v1, v0), sub3(v2, v0));
        let len = norm3(fn_vec);
        let normal = if len > 1e-15 {
            let inv = 1.0 / len;
            [
                (fn_vec[0] * inv) as f32,
                (fn_vec[1] * inv) as f32,
                (fn_vec[2] * inv) as f32,
            ]
        } else {
            [0.0_f32, 0.0_f32, 1.0_f32]
        };

        for comp in normal {
            bytes.extend_from_slice(&comp.to_le_bytes());
        }
        for vert in [p0, p1, p2] {
            for comp in vert {
                bytes.extend_from_slice(&comp.to_le_bytes());
            }
        }
        bytes.extend_from_slice(&0u16.to_le_bytes());
    }

    bytes
}

/// Pure-Rust RFC 4648 standard Base64 encoder (zero external dependencies).
fn encode_base64(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0usize;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push(TABLE[(n & 0x3F) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3F) as usize] as char);
        out.push(TABLE[((n >> 6) & 0x3F) as usize] as char);
        out.push('=');
    }
    out
}

/// Export a [`SurfaceMesh3D`] to self-contained glTF 2.0 JSON with an embedded base64
/// `application/octet-stream` binary buffer containing `POSITION`, `NORMAL`, and `INDICES`.
pub fn export_mesh_gltf_json(mesh: &SurfaceMesh3D) -> String {
    if mesh.vertices.is_empty() || mesh.indices.is_empty() {
        let doc = json!({
            "asset": {
                "version": "2.0",
                "generator": "pixelogy-engine"
            },
            "scene": 0,
            "scenes": [{ "nodes": [] }],
            "nodes": [],
            "meshes": [],
            "buffers": [],
            "bufferViews": [],
            "accessors": []
        });
        return serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string());
    }

    let n_verts = mesh.vertices.len();
    let n_indices = mesh.indices.len() * 3;
    let pos_bytes = n_verts * 12;
    let norm_bytes = n_verts * 12;
    let idx_bytes = n_indices * 4;
    let total_bytes = pos_bytes + norm_bytes + idx_bytes;

    let mut bin = Vec::with_capacity(total_bytes);

    let mut min_p = [f32::INFINITY; 3];
    let mut max_p = [f32::NEG_INFINITY; 3];
    for v in &mesh.vertices {
        for k in 0..3 {
            if v[k] < min_p[k] {
                min_p[k] = v[k];
            }
            if v[k] > max_p[k] {
                max_p[k] = v[k];
            }
            bin.extend_from_slice(&v[k].to_le_bytes());
        }
    }

    let has_normals = mesh.normals.len() == n_verts;
    if has_normals {
        for &n in mesh.normals.iter().take(n_verts) {
            for comp in n {
                bin.extend_from_slice(&comp.to_le_bytes());
            }
        }
    } else {
        let default_n = [0.0_f32, 0.0_f32, 1.0_f32];
        for _ in 0..n_verts {
            for comp in default_n {
                bin.extend_from_slice(&comp.to_le_bytes());
            }
        }
    }

    let mut max_idx = 0u32;
    for &[a, b, c] in &mesh.indices {
        for idx in [a, b, c] {
            if idx > max_idx {
                max_idx = idx;
            }
            bin.extend_from_slice(&idx.to_le_bytes());
        }
    }

    let uri = format!(
        "data:application/octet-stream;base64,{}",
        encode_base64(&bin)
    );
    let mesh_name = match mesh.label_id {
        Some(id) => format!("surface_label_{id}"),
        None => "surface_mesh".to_string(),
    };

    let doc = json!({
        "asset": {
            "version": "2.0",
            "generator": "pixelogy-engine"
        },
        "scene": 0,
        "scenes": [
            {
                "name": "PixelogyScene",
                "nodes": [0]
            }
        ],
        "nodes": [
            {
                "name": mesh_name,
                "mesh": 0
            }
        ],
        "meshes": [
            {
                "name": mesh_name,
                "primitives": [
                    {
                        "attributes": {
                            "POSITION": 0,
                            "NORMAL": 1
                        },
                        "indices": 2,
                        "mode": 4
                    }
                ]
            }
        ],
        "buffers": [
            {
                "uri": uri,
                "byteLength": total_bytes
            }
        ],
        "bufferViews": [
            {
                "buffer": 0,
                "byteOffset": 0,
                "byteLength": pos_bytes,
                "target": 34962
            },
            {
                "buffer": 0,
                "byteOffset": pos_bytes,
                "byteLength": norm_bytes,
                "target": 34962
            },
            {
                "buffer": 0,
                "byteOffset": pos_bytes + norm_bytes,
                "byteLength": idx_bytes,
                "target": 34963
            }
        ],
        "accessors": [
            {
                "bufferView": 0,
                "byteOffset": 0,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3",
                "min": [min_p[0], min_p[1], min_p[2]],
                "max": [max_p[0], max_p[1], max_p[2]]
            },
            {
                "bufferView": 1,
                "byteOffset": 0,
                "componentType": 5126,
                "count": n_verts,
                "type": "VEC3"
            },
            {
                "bufferView": 2,
                "byteOffset": 0,
                "componentType": 5125,
                "count": n_indices,
                "type": "SCALAR",
                "min": [0],
                "max": [max_idx]
            }
        ]
    });

    serde_json::to_string_pretty(&doc).unwrap_or_else(|_| "{}".to_string())
}

// ---------------------------------------------------------------------------
// 5. Exact Imaris-Class 3D Spatial Relations
// ---------------------------------------------------------------------------

/// Collect all surface-boundary voxels `(x, y, z, label_id)` of non-zero objects in `labels`
/// (voxels with `label > 0` adjacent to a 6-neighbor of a different label or volume edge).
fn collect_surface_boundary_voxels(
    labels: &[u32],
    dims: [usize; 3],
) -> Vec<(usize, usize, usize, u32)> {
    let [w, h, d] = dims;
    let wh = w * h;
    let mut out = Vec::new();
    for z in 0..d {
        let zb = z * wh;
        for y in 0..h {
            let yb = zb + y * w;
            for x in 0..w {
                let lbl = labels[yb + x];
                if lbl == 0 {
                    continue;
                }
                let is_boundary = x == 0
                    || x + 1 == w
                    || y == 0
                    || y + 1 == h
                    || z == 0
                    || z + 1 == d
                    || labels[yb + x - 1] != lbl
                    || labels[yb + x + 1] != lbl
                    || labels[yb + x - w] != lbl
                    || labels[yb + x + w] != lbl
                    || labels[yb + x - wh] != lbl
                    || labels[yb + x + wh] != lbl;
                if is_boundary {
                    out.push((x, y, z, lbl));
                }
            }
        }
    }
    out
}

/// Find the closest boundary voxel in `boundary_b` to physical point `pt_um`,
/// returning `(distance_um, label_id)` with deterministic smallest-label tie-breaking.
fn nearest_boundary_voxel(
    pt_um: [f64; 3],
    boundary_b: &[(usize, usize, usize, u32)],
    voxel_um: [f64; 3],
) -> Option<(f64, u32)> {
    if boundary_b.is_empty() {
        return None;
    }
    let [dx, dy, dz] = voxel_um;
    let mut best_d2 = f64::INFINITY;
    let mut best_lbl = u32::MAX;
    for &(bx, by, bz, lbl) in boundary_b {
        let rx = (bx as f64) * dx - pt_um[0];
        let ry = (by as f64) * dy - pt_um[1];
        let rz = (bz as f64) * dz - pt_um[2];
        let d2 = rx * rx + ry * ry + rz * rz;
        if d2 < best_d2 - 1e-12 || (det_fabs(d2 - best_d2) <= 1e-12 && lbl < best_lbl) {
            best_d2 = d2;
            best_lbl = lbl;
        }
    }
    Some((det_sqrt(best_d2), best_lbl))
}

/// Compute exact signed anisotropic 3D Euclidean Distance Field for all surfaces in `labels`:
/// - Strictly positive (`+edt_out`) outside all surfaces (`labels == 0`)
/// - Strictly negative (`-edt_in`) inside surfaces (`labels > 0`), or `0.0` if the entire
///   volume is filled by surfaces.
type SignedEdt3d = (Vec<f64>, Vec<f64>, Vec<f64>, usize);

fn compute_signed_edt_3d(
    labels: &[u32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
) -> EngineResult<SignedEdt3d> {
    let [w, h, d] = dims;
    let n = labels.len();
    let mut in_surf = vec![false; n];
    let mut out_surf = vec![false; n];
    let mut fg_count = 0usize;
    for (i, &lbl) in labels.iter().enumerate() {
        if lbl > 0 {
            in_surf[i] = true;
            fg_count += 1;
        } else {
            out_surf[i] = true;
        }
    }
    if fg_count == 0 {
        return Ok((vec![0.0; n], vec![0.0; n], vec![0.0; n], 0));
    }

    let edt_out = euclidean_distance_transform_3d(&out_surf, w, h, d, voxel_um)?;
    let edt_in = euclidean_distance_transform_3d(&in_surf, w, h, d, voxel_um)?;

    let mut signed = vec![0.0_f64; n];
    for i in 0..n {
        if in_surf[i] {
            signed[i] = -edt_in[i];
        } else {
            signed[i] = edt_out[i];
        }
    }
    Ok((signed, edt_out, edt_in, fg_count))
}

/// Compute exact Imaris-class 3D surface-to-surface signed distances from each labeled object
/// in `labels_a` (`> 0`) to the labeled surface set `labels_b` (`> 0`).
///
/// Uses exact $O(W H D)$ separable anisotropic 3D Euclidean Distance Transforms on both
/// exterior (`+distance_um`) and interior (`-distance_um`) of `labels_b`, returning per-object
/// `min`, `median`, `max`, and `mean` signed distances in µm plus overlap fraction and
/// deterministic `nearest_label_b`.
pub fn compute_surface_to_surface_distances(
    labels_a: &[u32],
    labels_b: &[u32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
) -> EngineResult<Vec<SurfaceToSurfaceDistance>> {
    let _n_a = validate_dims_3d(
        dims,
        labels_a.len(),
        "compute_surface_to_surface_distances(a)",
    )?;
    let _n_b = validate_dims_3d(
        dims,
        labels_b.len(),
        "compute_surface_to_surface_distances(b)",
    )?;
    validate_voxel_um(voxel_um, "compute_surface_to_surface_distances")?;

    let [w, h, d] = dims;
    let wh = w * h;
    let [dx, dy, dz] = voxel_um;

    // Collect voxel indices per object A in deterministic ascending label_a order.
    let mut a_voxels: BTreeMap<u32, Vec<(usize, usize, usize, usize)>> = BTreeMap::new();
    for z in 0..d {
        let zb = z * wh;
        for y in 0..h {
            let yb = zb + y * w;
            for x in 0..w {
                let idx = yb + x;
                let la = labels_a[idx];
                if la > 0 {
                    a_voxels.entry(la).or_default().push((idx, x, y, z));
                }
            }
        }
    }

    if a_voxels.is_empty() {
        return Ok(Vec::new());
    }

    let (signed_b, _edt_out_b, _edt_in_b, fg_b_count) =
        compute_signed_edt_3d(labels_b, dims, voxel_um)?;
    if fg_b_count == 0 {
        return Err(EngineError::EmptyData(
            "compute_surface_to_surface_distances: labels_b contains no foreground surfaces".into(),
        ));
    }

    let boundary_b = collect_surface_boundary_voxels(labels_b, dims);
    let mut results = Vec::with_capacity(a_voxels.len());

    for (label_a, vox_list) in a_voxels {
        let mut dists = Vec::with_capacity(vox_list.len());
        let mut min_d = f64::INFINITY;
        let mut max_d = f64::NEG_INFINITY;
        let mut sum_d = NeumaierSum::new();
        let mut inside_cnt = 0usize;
        let mut min_vox = vox_list[0];

        for &(idx, x, y, z) in &vox_list {
            let sd = signed_b[idx];
            dists.push(sd);
            sum_d.add(sd);
            if labels_b[idx] > 0 {
                inside_cnt += 1;
            }
            if sd < min_d {
                min_d = sd;
                min_vox = (idx, x, y, z);
            }
            if sd > max_d {
                max_d = sd;
            }
        }

        let median_distance_um = median_f64(&dists).unwrap_or(min_d);
        let mean_distance_um = sum_d.total() / (vox_list.len() as f64);
        let inside_fraction = (inside_cnt as f64) / (vox_list.len() as f64);

        let nearest_label_b = if labels_b[min_vox.0] > 0 {
            labels_b[min_vox.0]
        } else {
            let pt_um = [
                (min_vox.1 as f64) * dx,
                (min_vox.2 as f64) * dy,
                (min_vox.3 as f64) * dz,
            ];
            nearest_boundary_voxel(pt_um, &boundary_b, voxel_um)
                .map(|(_, lbl)| lbl)
                .unwrap_or(0)
        };

        results.push(SurfaceToSurfaceDistance {
            label_a,
            nearest_label_b,
            voxel_count_a: vox_list.len(),
            min_distance_um: min_d,
            median_distance_um,
            max_distance_um: max_d,
            mean_distance_um,
            inside_fraction,
            is_overlapping: inside_cnt > 0,
        });
    }

    Ok(results)
}

/// Trilinearly interpolate a scalar 3D grid at continuous voxel coordinate `(fx, fy, fz)`
/// guaranteed inside `[0, w-1] x [0, h-1] x [0, d-1]`.
fn trilinear_sample(grid: &[f64], dims: [usize; 3], fx: f64, fy: f64, fz: f64) -> f64 {
    let [w, h, d] = dims;
    let wh = w * h;
    let x0 = (det_floor(fx) as isize).clamp(0, (w - 1) as isize) as usize;
    let y0 = (det_floor(fy) as isize).clamp(0, (h - 1) as isize) as usize;
    let z0 = (det_floor(fz) as isize).clamp(0, (d - 1) as isize) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let z1 = (z0 + 1).min(d - 1);

    let tx = (fx - (x0 as f64)).clamp(0.0, 1.0);
    let ty = (fy - (y0 as f64)).clamp(0.0, 1.0);
    let tz = (fz - (z0 as f64)).clamp(0.0, 1.0);

    let c000 = grid[z0 * wh + y0 * w + x0];
    let c100 = grid[z0 * wh + y0 * w + x1];
    let c010 = grid[z0 * wh + y1 * w + x0];
    let c110 = grid[z0 * wh + y1 * w + x1];
    let c001 = grid[z1 * wh + y0 * w + x0];
    let c101 = grid[z1 * wh + y0 * w + x1];
    let c011 = grid[z1 * wh + y1 * w + x0];
    let c111 = grid[z1 * wh + y1 * w + x1];

    let c00 = c000 + tx * (c100 - c000);
    let c10 = c010 + tx * (c110 - c010);
    let c01 = c001 + tx * (c101 - c001);
    let c11 = c011 + tx * (c111 - c011);

    let c0 = c00 + ty * (c10 - c00);
    let c1 = c01 + ty * (c11 - c01);
    c0 + tz * (c1 - c0)
}

/// Classify 3D spots (given in physical `[x_um, y_um, z_um]` coordinates) relative to
/// labeled 3D surfaces in `surface_labels`.
///
/// For each spot, reports:
/// - `inside_surface_id`: `Some(label_id)` if the spot falls inside a surface, else `None`
/// - `nearest_surface_id`: closest surface label ID
/// - `shortest_distance_to_surface_um`: signed anisotropic Euclidean distance (`< 0` inside,
///   `>= 0` outside) with sub-voxel precision
/// - `kiss_and_run_contact`: `true` when `|shortest_distance_to_surface_um| <= contact_threshold_um`
pub fn classify_spots_relative_to_surfaces(
    spots_um: &[[f64; 3]],
    surface_labels: &[u32],
    dims: [usize; 3],
    voxel_um: [f64; 3],
    contact_threshold_um: f64,
) -> EngineResult<Vec<SpotSurfaceRelation>> {
    let _total = validate_dims_3d(
        dims,
        surface_labels.len(),
        "classify_spots_relative_to_surfaces",
    )?;
    validate_voxel_um(voxel_um, "classify_spots_relative_to_surfaces")?;
    if !contact_threshold_um.is_finite() || contact_threshold_um < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "classify_spots_relative_to_surfaces: contact_threshold_um must be finite and >= 0 (got {contact_threshold_um})"
        )));
    }
    if spots_um.is_empty() {
        return Ok(Vec::new());
    }
    for (idx, sp) in spots_um.iter().enumerate() {
        if !sp[0].is_finite() || !sp[1].is_finite() || !sp[2].is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "classify_spots_relative_to_surfaces: spot[{idx}] contains non-finite coordinate"
            )));
        }
    }

    let [w, h, d] = dims;
    let wh = w * h;
    let [dx, dy, dz] = voxel_um;

    let (_signed, edt_out, edt_in, fg_count) =
        compute_signed_edt_3d(surface_labels, dims, voxel_um)?;
    if fg_count == 0 {
        return Err(EngineError::EmptyData(
            "classify_spots_relative_to_surfaces: surface_labels contains no foreground surfaces"
                .into(),
        ));
    }

    let boundary_voxels = collect_surface_boundary_voxels(surface_labels, dims);
    let mut results = Vec::with_capacity(spots_um.len());

    for (spot_index, &pos) in spots_um.iter().enumerate() {
        let fx = pos[0] / dx;
        let fy = pos[1] / dy;
        let fz = pos[2] / dz;

        let ix_i = det_round(fx) as isize;
        let iy_i = det_round(fy) as isize;
        let iz_i = det_round(fz) as isize;

        let in_grid = ix_i >= 0
            && (ix_i as usize) < w
            && iy_i >= 0
            && (iy_i as usize) < h
            && iz_i >= 0
            && (iz_i as usize) < d;

        let inside_surface_id = if in_grid {
            let lbl = surface_labels[(iz_i as usize) * wh + (iy_i as usize) * w + (ix_i as usize)];
            if lbl > 0 {
                Some(lbl)
            } else {
                None
            }
        } else {
            None
        };

        // Check whether all 8 corners of the enclosing voxel cell share the same inside/outside
        // phase so trilinear interpolation never crosses the +/- boundary jump.
        let within_interp_box = fx >= 0.0
            && fx <= ((w - 1) as f64)
            && fy >= 0.0
            && fy <= ((h - 1) as f64)
            && fz >= 0.0
            && fz <= ((d - 1) as f64);

        let (shortest_distance_to_surface_um, nearest_surface_id) =
            if let Some(in_lbl) = inside_surface_id {
                let mut all_in = within_interp_box;
                if all_in {
                    let x0 = (det_floor(fx) as usize).min(w - 1);
                    let y0 = (det_floor(fy) as usize).min(h - 1);
                    let z0 = (det_floor(fz) as usize).min(d - 1);
                    let x1 = (x0 + 1).min(w - 1);
                    let y1 = (y0 + 1).min(h - 1);
                    let z1 = (z0 + 1).min(d - 1);
                    'corner_in: for &cz in &[z0, z1] {
                        for &cy in &[y0, y1] {
                            for &cx in &[x0, x1] {
                                if surface_labels[cz * wh + cy * w + cx] == 0 {
                                    all_in = false;
                                    break 'corner_in;
                                }
                            }
                        }
                    }
                }
                let dist_in = if all_in {
                    trilinear_sample(&edt_in, dims, fx, fy, fz)
                } else {
                    // Spot is near the surface boundary: compute exact Euclidean distance
                    // to the nearest exterior voxel in the local 3x3x3 neighborhood.
                    let ix = ix_i as usize;
                    let iy = iy_i as usize;
                    let iz = iz_i as usize;
                    let mut best_d2 = f64::INFINITY;
                    let z_lo = iz.saturating_sub(1);
                    let z_hi = (iz + 1).min(d - 1);
                    let y_lo = iy.saturating_sub(1);
                    let y_hi = (iy + 1).min(h - 1);
                    let x_lo = ix.saturating_sub(1);
                    let x_hi = (ix + 1).min(w - 1);
                    for nz in z_lo..=z_hi {
                        for ny in y_lo..=y_hi {
                            for nx in x_lo..=x_hi {
                                if surface_labels[nz * wh + ny * w + nx] == 0 {
                                    let rx = (nx as f64) * dx - pos[0];
                                    let ry = (ny as f64) * dy - pos[1];
                                    let rz = (nz as f64) * dz - pos[2];
                                    let d2 = rx * rx + ry * ry + rz * rz;
                                    if d2 < best_d2 {
                                        best_d2 = d2;
                                    }
                                }
                            }
                        }
                    }
                    if best_d2.is_finite() {
                        det_sqrt(best_d2)
                    } else {
                        edt_in[iz * wh + iy * w + ix]
                    }
                };
                (-dist_in, Some(in_lbl))
            } else {
                // Exterior spot: compute exact Euclidean distance to nearest surface boundary voxel
                // (or trilinear exterior EDT when strictly inside the exterior grid interior).
                let nearest = nearest_boundary_voxel(pos, &boundary_voxels, voxel_um);
                let dist_out = match nearest {
                    Some((d_exact, _)) => d_exact,
                    None => {
                        if within_interp_box {
                            trilinear_sample(&edt_out, dims, fx, fy, fz)
                        } else {
                            0.0
                        }
                    }
                };
                (dist_out, nearest.map(|(_, lbl)| lbl))
            };

        let kiss_and_run_contact =
            det_fabs(shortest_distance_to_surface_um) <= contact_threshold_um;

        results.push(SpotSurfaceRelation {
            spot_index,
            position_um: pos,
            inside_surface_id,
            nearest_surface_id,
            shortest_distance_to_surface_um,
            kiss_and_run_contact,
        });
    }

    Ok(results)
}

// ---------------------------------------------------------------------------
// 6. Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_marching_sphere_area_volume_watertight_and_sphericity() {
        let dims = [40usize, 40, 40];
        let voxel_um = [0.5_f64, 0.5, 0.5];
        let radius_um = 6.0_f64;
        let center_um = [10.0_f64, 10.0, 10.0];

        let [w, h, d] = dims;
        let mut field = vec![0.0_f32; w * h * d];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let px = (x as f64) * voxel_um[0] - center_um[0];
                    let py = (y as f64) * voxel_um[1] - center_um[1];
                    let pz = (z as f64) * voxel_um[2] - center_um[2];
                    let r = det_sqrt(px * px + py * py + pz * pz);
                    field[z * w * h + y * w + x] = (radius_um - r) as f32;
                }
            }
        }

        let mesh = extract_surface_mesh_3d(&field, dims, voxel_um, 0.0).expect("extract sphere");
        assert!(
            mesh.is_watertight,
            "extracted sphere mesh must be watertight"
        );
        assert!(!mesh.vertices.is_empty());
        assert_eq!(mesh.vertices.len(), mesh.normals.len());
        assert!(!mesh.indices.is_empty());

        let exact_area = 4.0 * PI * radius_um * radius_um;
        let exact_vol = (4.0 / 3.0) * PI * radius_um * radius_um * radius_um;

        let area_rel_err = det_fabs(mesh.surface_area_um2 - exact_area) / exact_area;
        let vol_rel_err = det_fabs(mesh.volume_um3 - exact_vol) / exact_vol;

        assert!(
            area_rel_err < 0.03,
            "sphere area error {:.3}% exceeds 3% (got {:.3}, exact {:.3})",
            area_rel_err * 100.0,
            mesh.surface_area_um2,
            exact_area
        );
        assert!(
            vol_rel_err < 0.03,
            "sphere volume error {:.3}% exceeds 3% (got {:.3}, exact {:.3})",
            vol_rel_err * 100.0,
            mesh.volume_um3,
            exact_vol
        );
        assert!(
            mesh.sphericity > 0.98 && mesh.sphericity <= 1.0,
            "sphere sphericity should be ~1.0, got {:.4}",
            mesh.sphericity
        );

        // Verify centroid and outward unit normals.
        for k in 0..3 {
            assert!(
                det_fabs(mesh.centroid_um[k] - center_um[k]) < 0.05,
                "centroid[{k}] mismatch: got {}, expected {}",
                mesh.centroid_um[k],
                center_um[k]
            );
        }
        for (v, n) in mesh.vertices.iter().zip(mesh.normals.iter()) {
            let n_len = norm3([n[0] as f64, n[1] as f64, n[2] as f64]);
            assert!((n_len - 1.0).abs() < 1e-4, "normal must be unit length");
            let radial = [
                v[0] as f64 - center_um[0],
                v[1] as f64 - center_um[1],
                v[2] as f64 - center_um[2],
            ];
            let alignment = dot3([n[0] as f64, n[1] as f64, n[2] as f64], radial) / norm3(radial);
            assert!(
                alignment > 0.95,
                "vertex normal must point outward along radial vector (dot = {alignment})"
            );
        }
    }

    #[test]
    fn test_label_sphere_extraction_anisotropic_taubin_accuracy() {
        let dims = [36usize, 36, 24];
        let voxel_um = [0.5_f64, 0.5, 0.75];
        let radius_um = 5.5_f64;
        let center_um = [9.0_f64, 9.0, 9.0];

        let [w, h, d] = dims;
        let mut labels = vec![0u32; w * h * d];
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let px = (x as f64) * voxel_um[0] - center_um[0];
                    let py = (y as f64) * voxel_um[1] - center_um[1];
                    let pz = (z as f64) * voxel_um[2] - center_um[2];
                    if det_sqrt(px * px + py * py + pz * pz) <= radius_um {
                        labels[z * w * h + y * w + x] = 7;
                    }
                }
            }
        }

        let mesh = extract_label_surface_mesh_3d(&labels, dims, voxel_um, 7, 8)
            .expect("extract label sphere");
        assert_eq!(mesh.label_id, Some(7));
        assert!(
            mesh.is_watertight,
            "smoothed label mesh must stay watertight"
        );

        let exact_area = 4.0 * PI * radius_um * radius_um;
        let exact_vol = (4.0 / 3.0) * PI * radius_um * radius_um * radius_um;
        let area_rel_err = det_fabs(mesh.surface_area_um2 - exact_area) / exact_area;
        let vol_rel_err = det_fabs(mesh.volume_um3 - exact_vol) / exact_vol;

        assert!(
            area_rel_err < 0.03,
            "anisotropic label sphere area error {:.2}% >= 3% (got {:.2}, exact {:.2})",
            area_rel_err * 100.0,
            mesh.surface_area_um2,
            exact_area
        );
        assert!(
            vol_rel_err < 0.03,
            "anisotropic label sphere volume error {:.2}% >= 3% (got {:.2}, exact {:.2})",
            vol_rel_err * 100.0,
            mesh.volume_um3,
            exact_vol
        );
        assert!(mesh.sphericity > 0.96);

        // Also test extract_all_label_surfaces_3d and unified source dispatcher.
        let all = extract_all_label_surfaces_3d(&labels, dims, voxel_um, 8).unwrap();
        assert_eq!(all.len(), 1);
        assert_eq!(all[&7], mesh);

        let via_source = extract_surface_mesh_3d_from_source(
            SurfaceSource3D::InstanceLabel {
                labels: &labels,
                label_id: 7,
                smooth_iterations: 8,
            },
            dims,
            voxel_um,
        )
        .unwrap();
        assert_eq!(via_source, mesh);
    }

    #[test]
    fn test_mesh_exporters_obj_stl_binary_and_gltf_2_0() {
        let dims = [16usize, 16, 16];
        let voxel_um = [1.0, 1.0, 1.0];
        let mut field = vec![-1.0_f32; 16 * 16 * 16];
        for z in 4..12 {
            for y in 4..12 {
                for x in 4..12 {
                    let dx = x as f64 - 7.5;
                    let dy = y as f64 - 7.5;
                    let dz = z as f64 - 7.5;
                    field[z * 256 + y * 16 + x] =
                        (3.2 - det_sqrt(dx * dx + dy * dy + dz * dz)) as f32;
                }
            }
        }
        let mesh = extract_surface_mesh_3d(&field, dims, voxel_um, 0.0).unwrap();
        assert!(mesh.is_watertight);

        // 1. Wavefront OBJ validation
        let obj = export_mesh_obj(&mesh);
        let v_lines = obj.lines().filter(|l| l.starts_with("v ")).count();
        let vn_lines = obj.lines().filter(|l| l.starts_with("vn ")).count();
        let f_lines = obj.lines().filter(|l| l.starts_with("f ")).count();
        assert_eq!(v_lines, mesh.vertices.len());
        assert_eq!(vn_lines, mesh.normals.len());
        assert_eq!(f_lines, mesh.indices.len());

        // 2. Binary STL validation
        let stl = export_mesh_stl_binary(&mesh);
        assert_eq!(stl.len(), 84 + 50 * mesh.indices.len());
        assert!(
            !stl.starts_with(b"solid"),
            "binary STL header must not start with ASCII 'solid'"
        );
        let parsed_tris = u32::from_le_bytes([stl[80], stl[81], stl[82], stl[83]]) as usize;
        assert_eq!(parsed_tris, mesh.indices.len());
        // Check first triangle's vertex 0 matches mesh.vertices[mesh.indices[0][0]]
        let v0_idx = mesh.indices[0][0] as usize;
        let x0 = f32::from_le_bytes([stl[96], stl[97], stl[98], stl[99]]);
        let y0 = f32::from_le_bytes([stl[100], stl[101], stl[102], stl[103]]);
        let z0 = f32::from_le_bytes([stl[104], stl[105], stl[106], stl[107]]);
        assert_eq!([x0, y0, z0], mesh.vertices[v0_idx]);

        // 3. glTF 2.0 JSON structure & embedded base64 buffer validation
        let gltf_str = export_mesh_gltf_json(&mesh);
        let doc: serde_json::Value =
            serde_json::from_str(&gltf_str).expect("glTF output must be valid JSON");
        assert_eq!(doc["asset"]["version"], "2.0");
        assert_eq!(doc["scene"], 0);
        assert_eq!(doc["meshes"][0]["primitives"][0]["mode"], 4);
        assert_eq!(
            doc["meshes"][0]["primitives"][0]["attributes"]["POSITION"],
            0
        );
        assert_eq!(doc["meshes"][0]["primitives"][0]["attributes"]["NORMAL"], 1);
        assert_eq!(doc["meshes"][0]["primitives"][0]["indices"], 2);

        let expected_bytes = mesh.vertices.len() * 24 + mesh.indices.len() * 12;
        assert_eq!(doc["buffers"][0]["byteLength"], expected_bytes as u64);
        let uri = doc["buffers"][0]["uri"].as_str().unwrap();
        assert!(uri.starts_with("data:application/octet-stream;base64,"));
        let b64 = &uri["data:application/octet-stream;base64,".len()..];
        assert_eq!(b64.len() % 4, 0, "base64 length must be multiple of 4");
        assert_eq!(b64.len(), expected_bytes.div_ceil(3) * 4);

        // Verify glTF 2.0 required POSITION min/max bounds and accessor counts
        assert_eq!(doc["accessors"][0]["count"], mesh.vertices.len() as u64);
        assert_eq!(doc["accessors"][0]["type"], "VEC3");
        assert_eq!(doc["accessors"][0]["componentType"], 5126);
        assert_eq!(doc["accessors"][0]["min"].as_array().unwrap().len(), 3);
        assert_eq!(doc["accessors"][0]["max"].as_array().unwrap().len(), 3);
        assert_eq!(
            doc["accessors"][2]["count"],
            (mesh.indices.len() * 3) as u64
        );
        assert_eq!(doc["accessors"][2]["componentType"], 5125);
    }

    #[test]
    fn test_surface_to_surface_distances_exterior_and_signed_interior() {
        let dims = [32usize, 24, 24];
        let voxel_um = [0.5_f64, 1.0, 2.0]; // Anisotropic spacing!
        let [w, h, d] = dims;
        let wh = w * h;

        let mut labels_b = vec![0u32; w * h * d];
        // Surface B (label 10): box x in [4..15], y in [6..18], z in [6..18]
        for z in 6..18 {
            for y in 6..18 {
                for x in 4..15 {
                    labels_b[z * wh + y * w + x] = 10;
                }
            }
        }

        let mut labels_a = vec![0u32; w * h * d];
        // Object A1 (label 1): single voxel strictly OUTSIDE B at (22, 12, 12)
        // Nearest B voxel is (14, 12, 12) -> dx = 8 voxels * 0.5 um = +4.0 um
        labels_a[12 * wh + 12 * w + 22] = 1;

        // Object A2 (label 2): single voxel deeply INSIDE B at (9, 12, 12)
        // Nearest !B voxel in x is x=3 (dist = 6*0.5=3.0 um) or x=15 (dist = 6*0.5=3.0 um),
        // in y is y=5/18 (6*1.0=6.0 um), in z is z=5/18 (6*2.0=12.0 um) -> signed dist = -3.0 um!
        labels_a[12 * wh + 12 * w + 9] = 2;

        // Object A3 (label 3): straddling B along x in [13..17], y=12, z=12
        // x=13 (in B, nearest !B at x=15 -> -1.0 um)
        // x=14 (in B, nearest !B at x=15 -> -0.5 um)
        // x=15 (out B, nearest B at x=14 -> +0.5 um)
        // x=16 (out B, nearest B at x=14 -> +1.0 um)
        for x in 13..=16 {
            labels_a[12 * wh + 12 * w + x] = 3;
        }

        let dists = compute_surface_to_surface_distances(&labels_a, &labels_b, dims, voxel_um)
            .expect("surface distances");
        assert_eq!(dists.len(), 3);

        // Object 1: exterior
        assert_eq!(dists[0].label_a, 1);
        assert_eq!(dists[0].nearest_label_b, 10);
        assert!((dists[0].min_distance_um - 4.0).abs() < 1e-9);
        assert!((dists[0].median_distance_um - 4.0).abs() < 1e-9);
        assert!((dists[0].max_distance_um - 4.0).abs() < 1e-9);
        assert!(!dists[0].is_overlapping);
        assert_eq!(dists[0].inside_fraction, 0.0);

        // Object 2: signed interior
        assert_eq!(dists[1].label_a, 2);
        assert_eq!(dists[1].nearest_label_b, 10);
        assert!((dists[1].min_distance_um - (-3.0)).abs() < 1e-9);
        assert!((dists[1].median_distance_um - (-3.0)).abs() < 1e-9);
        assert!(dists[1].is_overlapping);
        assert_eq!(dists[1].inside_fraction, 1.0);

        // Object 3: straddling (-1.0, -0.5, +0.5, +1.0) -> min=-1.0, median=0.0, max=+1.0, inside=0.5
        assert_eq!(dists[2].label_a, 3);
        assert_eq!(dists[2].nearest_label_b, 10);
        assert!((dists[2].min_distance_um - (-1.0)).abs() < 1e-9);
        assert!((dists[2].median_distance_um - 0.0).abs() < 1e-9);
        assert!((dists[2].max_distance_um - 1.0).abs() < 1e-9);
        assert!(dists[2].is_overlapping);
        assert!((dists[2].inside_fraction - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_classify_spots_relative_to_surfaces_inside_contact_and_far() {
        let dims = [30usize, 30, 30];
        let voxel_um = [1.0_f64, 1.0, 1.0];
        let [w, h, d] = dims;
        let wh = w * h;

        let mut surface_labels = vec![0u32; w * h * d];
        // Sphere 1 (label 42) centered at (15, 15, 15), radius 6 um
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let rx = x as f64 - 15.0;
                    let ry = y as f64 - 15.0;
                    let rz = z as f64 - 15.0;
                    if det_sqrt(rx * rx + ry * ry + rz * rz) <= 6.0 {
                        surface_labels[z * wh + y * w + x] = 42;
                    }
                }
            }
        }

        let spots = vec![
            [15.0, 15.0, 15.0], // Deep inside sphere 42 (dist = -7.0 um)
            [22.0, 15.0, 15.0], // Just outside surface at x=21 (dist = +1.0 um -> kiss-and-run!)
            [27.0, 15.0, 15.0], // Far outside (dist = +6.0 um)
            [21.0, 15.0, 15.0], // Outer shell voxel inside sphere (dist = -1.0 um -> inside + contact)
        ];

        let rels =
            classify_spots_relative_to_surfaces(&spots, &surface_labels, dims, voxel_um, 1.5)
                .expect("classify spots");
        assert_eq!(rels.len(), 4);

        // Spot 0: deep inside
        assert_eq!(rels[0].inside_surface_id, Some(42));
        assert_eq!(rels[0].nearest_surface_id, Some(42));
        assert!(rels[0].shortest_distance_to_surface_um < -5.5);
        assert!(!rels[0].kiss_and_run_contact);

        // Spot 1: exterior kiss-and-run contact
        assert_eq!(rels[1].inside_surface_id, None);
        assert_eq!(rels[1].nearest_surface_id, Some(42));
        assert!((rels[1].shortest_distance_to_surface_um - 1.0).abs() < 1e-9);
        assert!(rels[1].kiss_and_run_contact);

        // Spot 2: far outside
        assert_eq!(rels[2].inside_surface_id, None);
        assert_eq!(rels[2].nearest_surface_id, Some(42));
        assert!((rels[2].shortest_distance_to_surface_um - 6.0).abs() < 1e-9);
        assert!(!rels[2].kiss_and_run_contact);

        // Spot 3: boundary inside voxel within contact threshold
        assert_eq!(rels[3].inside_surface_id, Some(42));
        assert_eq!(rels[3].nearest_surface_id, Some(42));
        assert!((rels[3].shortest_distance_to_surface_um - (-1.0)).abs() < 1e-9);
        assert!(rels[3].kiss_and_run_contact);
    }

    #[test]
    fn test_border_touching_object_remains_watertight() {
        let dims = [10usize, 10, 10];
        let mut labels = vec![0u32; 1000];
        // Cube touching x=0, y=0, z=0 border
        for z in 0..4 {
            for y in 0..4 {
                for x in 0..4 {
                    labels[z * 100 + y * 10 + x] = 1;
                }
            }
        }
        let mesh = extract_label_surface_mesh_3d(&labels, dims, [1.0, 1.0, 1.0], 1, 0).unwrap();
        assert!(
            mesh.is_watertight,
            "border-touching object must be closed & watertight"
        );
        // Exact Kuhn Marching-Tetrahedra volume on a binary 4x4x4 cube at iso=0.5 is 61.25 um^3
        // (12 chamfered convex edges lose 2.75 um^3 vs 64.0 um^3 voxel count).
        assert!(
            (mesh.volume_um3 - 64.0).abs() < 3.5 && mesh.volume_um3 > 60.0,
            "4x4x4 cube volume should be ~61.25-64 um^3, got {}",
            mesh.volume_um3
        );
    }
}
