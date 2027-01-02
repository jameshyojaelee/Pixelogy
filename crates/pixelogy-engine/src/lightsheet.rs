//! Production Tissue Prep — Pure-Rust Multi-View Light-Sheet (SPIM/LSFM) Bead
//! Registration and Content-Aware 3D Volume Fusion.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed, `BTreeMap`-ordered,
//! `ChaCha8Rng`-seeded (0-bit deterministic parity between native desktop/HPC and
//! `wasm32-unknown-unknown`, matching Preibisch et al. / BigStitcher physics without JVM):
//!
//! 1. **3D Multi-View Bead Registration** (`register_multiview_beads_3d`):
//!    - Rotation- and translation-invariant 3D local geometric triangle/constellation
//!      descriptors extracted over $k$-nearest bead neighborhoods.
//!    - Geometric descriptor matching + RANSAC consensus estimation with exact 3D Kabsch
//!      SVD (proper $SO(3)$ rigid transforms, including exact rank-2 triangle alignment)
//!      and $4 \times 4$ linear least-squares affine estimation.
//!    - Iterative mutual-nearest-neighbor inlier refinement and RMS alignment diagnostics in µm.
//! 2. **Multi-View 3D Content-Aware Fusion** (`fuse_multiview_volumes_3d`):
//!    - Exact inverse-transform trilinear resampling into a canonical isotropic target grid.
//!    - `FusionWeightMode::UniformAverage` and `FusionWeightMode::ContentAwareGradientEntropy`
//!      (separable 3D Gaussian-smoothed physical gradient energy modulated by local intensity
//!      histogram entropy, smoothly selecting the sharpest view at every 3D voxel).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_exp, det_fabs, det_floor, det_ln, det_sin, det_sqrt, deterministic_rng,
    next_u64_below, solve_linear_system, NeumaierSum,
};

// ---------------------------------------------------------------------------
// 1. Core 3D Geometry, Transform & Volume Types
// ---------------------------------------------------------------------------

/// A 3D fluorescent fiducial bead centroid in physical micrometer (µm) coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BeadPoint3d {
    pub x_um: f64,
    pub y_um: f64,
    pub z_um: f64,
    /// Optional bead peak or integrated intensity (default `1.0`).
    #[serde(default = "default_one")]
    pub intensity: f64,
}

fn default_one() -> f64 {
    1.0
}

impl BeadPoint3d {
    #[inline]
    pub const fn new(x_um: f64, y_um: f64, z_um: f64) -> Self {
        Self {
            x_um,
            y_um,
            z_um,
            intensity: 1.0,
        }
    }

    #[inline]
    pub const fn with_intensity(x_um: f64, y_um: f64, z_um: f64, intensity: f64) -> Self {
        Self {
            x_um,
            y_um,
            z_um,
            intensity,
        }
    }

    #[inline]
    pub const fn as_array(&self) -> [f64; 3] {
        [self.x_um, self.y_um, self.z_um]
    }
}

/// 3D geometric transformation family estimated from matched fiducial beads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TransformModel3d {
    /// Proper 3D rigid motion: rotation $R \in SO(3)$ ($\det R = +1$) + translation $t$ (6 DOF).
    #[default]
    Rigid,
    /// General 3D affine transformation $p' = A p + t$ (12 DOF).
    Affine,
}

/// Homogeneous 3D affine/rigid transform stored as a `3 x 4` row-major matrix
/// mapping moving physical coordinates `p` (µm) to reference physical coordinates:
/// `p_ref[r] = m[r][0]*p[0] + m[r][1]*p[1] + m[r][2]*p[2] + m[r][3]`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Transform3d {
    pub matrix: [[f64; 4]; 3],
}

impl Default for Transform3d {
    fn default() -> Self {
        Self::identity()
    }
}

impl Transform3d {
    #[inline]
    pub const fn identity() -> Self {
        Self {
            matrix: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
            ],
        }
    }

    /// Construct from a `3 x 3` linear/rotation matrix and translation vector `[tx, ty, tz]`.
    #[inline]
    pub const fn from_linear_translation(lin: [[f64; 3]; 3], trans: [f64; 3]) -> Self {
        Self {
            matrix: [
                [lin[0][0], lin[0][1], lin[0][2], trans[0]],
                [lin[1][0], lin[1][1], lin[1][2], trans[1]],
                [lin[2][0], lin[2][1], lin[2][2], trans[2]],
            ],
        }
    }

    /// Construct a proper rigid transform from extrinsic XYZ Euler angles (radians)
    /// `R = Rz(rz) * Ry(ry) * Rx(rx)` and translation `trans` (µm).
    pub fn from_euler_xyz_translation(
        rx_rad: f64,
        ry_rad: f64,
        rz_rad: f64,
        trans: [f64; 3],
    ) -> Self {
        let (sx, cx) = (det_sin(rx_rad), det_cos(rx_rad));
        let (sy, cy) = (det_sin(ry_rad), det_cos(ry_rad));
        let (sz, cz) = (det_sin(rz_rad), det_cos(rz_rad));

        let rot = [
            [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
            [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
            [-sy, cy * sx, cy * cx],
        ];
        Self::from_linear_translation(rot, trans)
    }

    /// Apply this 3D transform to physical point `p = [x, y, z]`.
    #[inline]
    pub fn apply(&self, p: [f64; 3]) -> [f64; 3] {
        let m = &self.matrix;
        [
            m[0][0] * p[0] + m[0][1] * p[1] + m[0][2] * p[2] + m[0][3],
            m[1][0] * p[0] + m[1][1] * p[1] + m[1][2] * p[2] + m[1][3],
            m[2][0] * p[0] + m[2][1] * p[1] + m[2][2] * p[2] + m[2][3],
        ]
    }

    /// Determinant of the `3 x 3` linear block.
    #[inline]
    pub fn linear_determinant(&self) -> f64 {
        let m = &self.matrix;
        m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
            - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
            + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
    }

    /// Compose `self(other(p))`.
    pub fn compose(&self, other: &Self) -> Self {
        let a = &self.matrix;
        let b = &other.matrix;
        let mut out = [[0.0_f64; 4]; 3];
        for r in 0..3 {
            for c in 0..3 {
                out[r][c] = a[r][0] * b[0][c] + a[r][1] * b[1][c] + a[r][2] * b[2][c];
            }
            out[r][3] = a[r][0] * b[0][3] + a[r][1] * b[1][3] + a[r][2] * b[2][3] + a[r][3];
        }
        Self { matrix: out }
    }

    /// Exact analytical inverse of the `3 x 4` affine/rigid transform.
    pub fn inverse(&self) -> EngineResult<Self> {
        let m = &self.matrix;
        for row in m {
            for &v in row {
                if !v.is_finite() {
                    return Err(EngineError::NumericalError(
                        "Transform3d contains non-finite entries".into(),
                    ));
                }
            }
        }
        let det = self.linear_determinant();
        if !det.is_finite() || det_fabs(det) < 1e-12 {
            return Err(EngineError::NumericalError(
                "Transform3d linear block is singular and cannot be inverted".into(),
            ));
        }
        let inv_det = 1.0 / det;
        let inv_lin = [
            [
                (m[1][1] * m[2][2] - m[1][2] * m[2][1]) * inv_det,
                (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * inv_det,
                (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * inv_det,
            ],
            [
                (m[1][2] * m[2][0] - m[1][0] * m[2][2]) * inv_det,
                (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * inv_det,
                (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * inv_det,
            ],
            [
                (m[1][0] * m[2][1] - m[1][1] * m[2][0]) * inv_det,
                (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * inv_det,
                (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * inv_det,
            ],
        ];
        let t = [m[0][3], m[1][3], m[2][3]];
        let inv_t = [
            -(inv_lin[0][0] * t[0] + inv_lin[0][1] * t[1] + inv_lin[0][2] * t[2]),
            -(inv_lin[1][0] * t[0] + inv_lin[1][1] * t[1] + inv_lin[1][2] * t[2]),
            -(inv_lin[2][0] * t[0] + inv_lin[2][1] * t[1] + inv_lin[2][2] * t[2]),
        ];
        Ok(Self::from_linear_translation(inv_lin, inv_t))
    }
}

/// A 3D scalar microscopy volume stored in row-major `(z, y, x)` order:
/// index = `z * (dims[1] * dims[0]) + y * dims[0] + x`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Volume3d {
    pub data: Vec<f64>,
    /// Voxel counts `[nx, ny, nz]`.
    pub dims: [usize; 3],
    /// Physical voxel spacing `[dx_um, dy_um, dz_um]` in µm.
    pub voxel_size_um: [f64; 3],
    /// Physical coordinate of voxel `(0, 0, 0)` in µm.
    #[serde(default)]
    pub origin_um: [f64; 3],
}

impl Volume3d {
    pub fn validate(&self) -> EngineResult<()> {
        let [nx, ny, nz] = self.dims;
        if nx == 0 || ny == 0 || nz == 0 {
            return Err(EngineError::EmptyData(
                "Volume3d dimensions must be >= 1".into(),
            ));
        }
        let Some(expected) = nx.checked_mul(ny).and_then(|v| v.checked_mul(nz)) else {
            return Err(EngineError::DimensionMismatch {
                expected: "non-overflowing nx*ny*nz".into(),
                actual: "overflow".into(),
            });
        };
        if self.data.len() != expected {
            return Err(EngineError::DimensionMismatch {
                expected: expected.to_string(),
                actual: self.data.len().to_string(),
            });
        }
        for &s in &self.voxel_size_um {
            if !s.is_finite() || s <= 0.0 {
                return Err(EngineError::InvalidInput(
                    "Volume3d voxel_size_um must be finite and > 0".into(),
                ));
            }
        }
        for &o in &self.origin_um {
            if !o.is_finite() {
                return Err(EngineError::InvalidInput(
                    "Volume3d origin_um must be finite".into(),
                ));
            }
        }
        if self.data.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(
                "Volume3d data contains non-finite values".into(),
            ));
        }
        Ok(())
    }

    #[inline]
    pub fn idx(&self, x: usize, y: usize, z: usize) -> usize {
        (z * self.dims[1] + y) * self.dims[0] + x
    }
}

// ---------------------------------------------------------------------------
// 2. Exact Pure-Rust 3x3 Symmetric Jacobi + Kabsch SVD & 3D Affine Solvers
// ---------------------------------------------------------------------------

#[inline]
fn vec3_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
fn vec3_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
fn vec3_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
fn vec3_norm(a: [f64; 3]) -> f64 {
    det_sqrt(vec3_dot(a, a))
}

#[inline]
fn vec3_dist(a: [f64; 3], b: [f64; 3]) -> f64 {
    vec3_norm(vec3_sub(a, b))
}

#[inline]
fn mat3_det(m: &[[f64; 3]; 3]) -> f64 {
    m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
        - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
}

#[inline]
fn mat3_mul_vec(m: &[[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Deterministic cyclic Jacobi eigendecomposition for a `3 x 3` real symmetric matrix `a`.
/// Returns `(eigenvalues_descending, eigenvectors_columns)` where `V[:, k]` is the unit
/// eigenvector for `eigenvalues_descending[k]`.
fn symmetric_jacobi_3x3(mut a: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

    for _sweep in 0..50 {
        // Find largest off-diagonal element
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = det_fabs(a[0][1]);
        if det_fabs(a[0][2]) > max_off {
            max_off = det_fabs(a[0][2]);
            p = 0;
            q = 2;
        }
        if det_fabs(a[1][2]) > max_off {
            max_off = det_fabs(a[1][2]);
            p = 1;
            q = 2;
        }
        if max_off < 1e-15 {
            break;
        }

        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + det_sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + det_sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / det_sqrt(1.0 + t * t);
        let s = t * c;

        // Rotate matrix A <- J^T A J
        a[p][p] = app - t * apq;
        a[q][q] = aqq + t * apq;
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        let r = 3 - p - q;
        let arp = a[r][p];
        let arq = a[r][q];
        a[r][p] = c * arp - s * arq;
        a[p][r] = a[r][p];
        a[r][q] = s * arp + c * arq;
        a[q][r] = a[r][q];

        // Accumulate eigenvectors V <- V J
        for v_row in &mut v {
            let vp = v_row[p];
            let vq = v_row[q];
            v_row[p] = c * vp - s * vq;
            v_row[q] = s * vp + c * vq;
        }
    }

    let mut evals = [a[0][0], a[1][1], a[2][2]];
    let mut order = [0usize, 1, 2];
    order.sort_by(|&i, &j| evals[j].total_cmp(&evals[i]));

    let mut sorted_evals = [0.0_f64; 3];
    let mut sorted_v = [[0.0_f64; 3]; 3];
    for (dst_col, &src_col) in order.iter().enumerate() {
        sorted_evals[dst_col] = evals[src_col];
        for row in 0..3 {
            sorted_v[row][dst_col] = v[row][src_col];
        }
    }
    evals = sorted_evals;
    (evals, sorted_v)
}

/// Exact Kabsch 3D proper rigid transform ($R \in SO(3), t \in \mathbb{R}^3$) minimizing
/// $\sum_i \|R \cdot \text{mov}_i + t - \text{ref}_i\|_2^2$ using pure-Rust 3x3 SVD.
/// Handles both full-rank clouds and exact rank-2 coplanar triangles (3 non-collinear beads).
pub fn fit_rigid_kabsch_3d(
    mov_pts: &[[f64; 3]],
    ref_pts: &[[f64; 3]],
) -> EngineResult<Transform3d> {
    let n = mov_pts.len();
    if n != ref_pts.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: ref_pts.len().to_string(),
        });
    }
    if n < 3 {
        return Err(EngineError::InvalidInput(
            "fit_rigid_kabsch_3d requires at least 3 point correspondences".into(),
        ));
    }

    // Centroids via Neumaier compensated summation
    let mut cm = [NeumaierSum::new(); 3];
    let mut cr = [NeumaierSum::new(); 3];
    for i in 0..n {
        for d in 0..3 {
            cm[d].add(mov_pts[i][d]);
            cr[d].add(ref_pts[i][d]);
        }
    }
    let inv_n = 1.0 / (n as f64);
    let mean_m = [
        cm[0].total() * inv_n,
        cm[1].total() * inv_n,
        cm[2].total() * inv_n,
    ];
    let mean_r = [
        cr[0].total() * inv_n,
        cr[1].total() * inv_n,
        cr[2].total() * inv_n,
    ];

    // Cross-covariance H = sum_i (mov_i - mean_m) * (ref_i - mean_r)^T
    let mut h = [[0.0_f64; 3]; 3];
    for i in 0..n {
        let pm = vec3_sub(mov_pts[i], mean_m);
        let pr = vec3_sub(ref_pts[i], mean_r);
        for r in 0..3 {
            for c in 0..3 {
                h[r][c] += pm[r] * pr[c];
            }
        }
    }

    // Symmetric matrix A = H^T H = V * Sigma^2 * V^T
    let mut ata = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            ata[r][c] = h[0][r] * h[0][c] + h[1][r] * h[1][c] + h[2][r] * h[2][c];
        }
    }

    let (evals, mut v_mat) = symmetric_jacobi_3x3(ata);
    let sigma0 = det_sqrt(evals[0].max(0.0));
    let sigma1 = det_sqrt(evals[1].max(0.0));
    let sigma2 = det_sqrt(evals[2].max(0.0));

    if sigma0 < 1e-12 || sigma1 < 1e-12 * sigma0 {
        return Err(EngineError::NumericalError(
            "degenerate/collinear point configuration in Kabsch 3D rigid fit".into(),
        ));
    }

    // Extract V columns and enforce right-handed det(V) = +1
    let mut v0 = [v_mat[0][0], v_mat[1][0], v_mat[2][0]];
    let mut v1 = [v_mat[0][1], v_mat[1][1], v_mat[2][1]];
    let v0_n = vec3_norm(v0);
    for val in &mut v0 {
        *val /= v0_n;
    }
    let proj01 = vec3_dot(v1, v0);
    for d in 0..3 {
        v1[d] -= proj01 * v0[d];
    }
    let v1_n = vec3_norm(v1);
    for val in &mut v1 {
        *val /= v1_n;
    }
    let mut v2 = vec3_cross(v0, v1); // guarantees det(V) = +1
    for r in 0..3 {
        v_mat[r][0] = v0[r];
        v_mat[r][1] = v1[r];
        v_mat[r][2] = v2[r];
    }

    // Compute U columns: u_k = H * v_k / sigma_k
    let mut u0 = mat3_mul_vec(&h, v0);
    let u0_n = vec3_norm(u0);
    if u0_n < 1e-12 {
        return Err(EngineError::NumericalError(
            "degenerate H*v0 in Kabsch SVD".into(),
        ));
    }
    for val in &mut u0 {
        *val /= u0_n;
    }

    let mut u1 = mat3_mul_vec(&h, v1);
    let proj_u = vec3_dot(u1, u0);
    for d in 0..3 {
        u1[d] -= proj_u * u0[d];
    }
    let u1_n = vec3_norm(u1);
    if u1_n < 1e-12 {
        return Err(EngineError::NumericalError(
            "degenerate H*v1 in Kabsch SVD".into(),
        ));
    }
    for val in &mut u1 {
        *val /= u1_n;
    }

    let u2 = if sigma2 > 1e-10 * sigma0 {
        let mut raw_u2 = mat3_mul_vec(&h, v2);
        let p0 = vec3_dot(raw_u2, u0);
        let p1 = vec3_dot(raw_u2, u1);
        for d in 0..3 {
            raw_u2[d] -= p0 * u0[d] + p1 * u1[d];
        }
        let n2 = vec3_norm(raw_u2);
        if n2 > 1e-12 {
            [raw_u2[0] / n2, raw_u2[1] / n2, raw_u2[2] / n2]
        } else {
            vec3_cross(u0, u1)
        }
    } else {
        // Exact rank-2 planar completion (triangles!): det(U) = +1 matches det(V) = +1 -> det(R) = +1
        vec3_cross(u0, u1)
    };

    let u_mat = [
        [u0[0], u1[0], u2[0]],
        [u0[1], u1[1], u2[1]],
        [u0[2], u1[2], u2[2]],
    ];

    // Check proper rotation det(V * U^T) = det(V) * det(U); since det(V) = +1, check det(U)
    if mat3_det(&u_mat) < 0.0 {
        // Flip smallest singular vector v2 to project onto proper SO(3)
        for d in 0..3 {
            v2[d] = -v2[d];
            v_mat[d][2] = v2[d];
        }
    }

    // R = V * U^T
    let mut rot = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            rot[r][c] =
                v_mat[r][0] * u_mat[c][0] + v_mat[r][1] * u_mat[c][1] + v_mat[r][2] * u_mat[c][2];
        }
    }

    // Translation t = mean_r - R * mean_m
    let rm = mat3_mul_vec(&rot, mean_m);
    let trans = vec3_sub(mean_r, rm);

    Ok(Transform3d::from_linear_translation(rot, trans))
}

/// Exact 3D affine transform ($p_{\text{ref}} = A p_{\text{mov}} + t$) via $4 \times 4$
/// normal-equation linear least squares across $K \ge 4$ non-coplanar correspondences.
pub fn fit_affine_3d(mov_pts: &[[f64; 3]], ref_pts: &[[f64; 3]]) -> EngineResult<Transform3d> {
    let n = mov_pts.len();
    if n != ref_pts.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: ref_pts.len().to_string(),
        });
    }
    if n < 4 {
        return Err(EngineError::InvalidInput(
            "fit_affine_3d requires at least 4 non-coplanar point correspondences".into(),
        ));
    }

    // Normal matrix P^T P (4 x 4) and 3 RHS vectors P^T q_d
    let mut ptp = [0.0_f64; 16];
    let mut rhs = [[0.0_f64; 4]; 3];
    for i in 0..n {
        let p = [mov_pts[i][0], mov_pts[i][1], mov_pts[i][2], 1.0];
        let q = ref_pts[i];
        for r in 0..4 {
            for c in 0..4 {
                ptp[r * 4 + c] += p[r] * p[c];
            }
            for d in 0..3 {
                rhs[d][r] += p[r] * q[d];
            }
        }
    }

    let mut mat = [[0.0_f64; 4]; 3];
    for d in 0..3 {
        let sol = solve_linear_system(&ptp, &rhs[d], 4).ok_or_else(|| {
            EngineError::NumericalError(
                "singular/coplanar point set in 3D affine least-squares fit".into(),
            )
        })?;
        mat[d].copy_from_slice(&sol[..4]);
    }
    let tr = Transform3d { matrix: mat };
    if det_fabs(tr.linear_determinant()) < 1e-10 {
        return Err(EngineError::NumericalError(
            "estimated 3D affine transform is degenerate".into(),
        ));
    }
    Ok(tr)
}

// ---------------------------------------------------------------------------
// 3. Multi-View 3D Bead Registration (Triangle Descriptors + RANSAC + Refinement)
// ---------------------------------------------------------------------------

/// Configuration parameters for `register_multiview_beads_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadRegistrationParams {
    /// Target transform family (`Rigid` or `Affine`). Default: `Rigid`.
    #[serde(default)]
    pub model: TransformModel3d,
    /// Number of nearest neighbors per bead used to construct local 3D triangle constellations
    /// (Preibisch et al. 2010). Default: `6`.
    #[serde(default = "default_k_neighbors")]
    pub k_neighbors: usize,
    /// Relative side-length tolerance for matching rotation-invariant 3D triangle descriptors.
    /// Default: `0.06`.
    #[serde(default = "default_descriptor_tol")]
    pub descriptor_ratio_tol: f64,
    /// Maximum Euclidean residual in µm for a transformed bead pair to count as an inlier.
    /// Default: `2.0`.
    #[serde(default = "default_inlier_threshold_um")]
    pub inlier_threshold_um: f64,
    /// Minimum consensus inlier count required to accept a registration. Default: `4`.
    #[serde(default = "default_min_inliers")]
    pub min_inliers: usize,
    /// Maximum top triangle-pair hypotheses directly evaluated via Kabsch SVD. Default: `600`.
    #[serde(default = "default_max_tri_hypotheses")]
    pub max_triangle_hypotheses: usize,
    /// Number of deterministic `ChaCha8Rng` RANSAC sampling trials over voted point pairs.
    /// Default: `1000`.
    #[serde(default = "default_ransac_iters")]
    pub ransac_iterations: usize,
    /// Perform iterative mutual-nearest-neighbor correspondence refinement after RANSAC.
    /// Default: `true`.
    #[serde(default = "default_true")]
    pub refine_with_icp: bool,
    /// Deterministic PRNG seed for RANSAC sampling. Default: `0x5EED_B3AD_3D01`.
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_k_neighbors() -> usize {
    6
}
fn default_descriptor_tol() -> f64 {
    0.06
}
fn default_inlier_threshold_um() -> f64 {
    2.0
}
fn default_min_inliers() -> usize {
    4
}
fn default_max_tri_hypotheses() -> usize {
    600
}
fn default_ransac_iters() -> usize {
    1000
}
fn default_true() -> bool {
    true
}
fn default_seed() -> u64 {
    0x5EED_B3AD_3D01
}

impl Default for BeadRegistrationParams {
    fn default() -> Self {
        Self {
            model: TransformModel3d::Rigid,
            k_neighbors: default_k_neighbors(),
            descriptor_ratio_tol: default_descriptor_tol(),
            inlier_threshold_um: default_inlier_threshold_um(),
            min_inliers: default_min_inliers(),
            max_triangle_hypotheses: default_max_tri_hypotheses(),
            ransac_iterations: default_ransac_iters(),
            refine_with_icp: true,
            seed: default_seed(),
        }
    }
}

/// Output of `register_multiview_beads_3d` with alignment accuracy diagnostics in µm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadRegistrationResult {
    /// Estimated 3D transform mapping `mov_beads` (µm) into `ref_beads` (µm) coordinates.
    pub transform: Transform3d,
    pub model: TransformModel3d,
    /// Matched one-to-one inlier bead index pairs `(ref_idx, mov_idx)`.
    pub inlier_pairs: Vec<(usize, usize)>,
    pub inlier_count: usize,
    /// Root-mean-square alignment residual across inlier pairs in µm.
    pub rms_error_um: f64,
    /// Maximum alignment residual across inlier pairs in µm.
    pub max_inlier_error_um: f64,
    /// Number of geometric triangle descriptor matches discovered.
    pub candidate_triangle_matches: usize,
    /// Total geometric hypotheses evaluated (triangle + RANSAC trials).
    pub hypotheses_evaluated: usize,
}

/// Canonical rotation- and translation-invariant 3D triangle constellation descriptor.
/// Vertices `verts = [v0, v1, v2]` are ordered by ascending opposite edge lengths
/// `edges = [l0, l1, l2]` where `l0 = dist(v1, v2) <= l1 = dist(v0, v2) <= l2 = dist(v0, v1)`.
#[derive(Debug, Clone, Copy)]
struct TriangleDescriptor {
    verts: [usize; 3],
    edges: [f64; 3],
}

fn build_local_triangles(pts: &[[f64; 3]], k_neighbors: usize) -> Vec<TriangleDescriptor> {
    let n = pts.len();
    if n < 3 {
        return Vec::new();
    }
    let k = k_neighbors.clamp(2, n - 1);
    let mut seen: BTreeSet<[usize; 3]> = BTreeSet::new();
    let mut tris = Vec::new();

    for i in 0..n {
        let mut dists: Vec<(usize, f64)> = (0..n)
            .filter(|&j| j != i)
            .map(|j| (j, vec3_dist(pts[i], pts[j])))
            .collect();
        dists.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
        let nbrs: Vec<usize> = dists.iter().take(k).map(|&(j, _)| j).collect();

        for a_idx in 0..nbrs.len() {
            for b_idx in (a_idx + 1)..nbrs.len() {
                let mut key = [i, nbrs[a_idx], nbrs[b_idx]];
                key.sort_unstable();
                if !seen.insert(key) {
                    continue;
                }
                let [p0, p1, p2] = [pts[key[0]], pts[key[1]], pts[key[2]]];
                let d12 = vec3_dist(p1, p2); // opposite key[0]
                let d02 = vec3_dist(p0, p2); // opposite key[1]
                let d01 = vec3_dist(p0, p1); // opposite key[2]
                                             // Reject degenerate or nearly collinear triangles
                let cross_area = vec3_norm(vec3_cross(vec3_sub(p1, p0), vec3_sub(p2, p0)));
                let max_e = d12.max(d02).max(d01);
                if max_e < 1e-6 || cross_area < 0.05 * max_e * max_e {
                    continue;
                }
                let mut pairs = [(d12, key[0]), (d02, key[1]), (d01, key[2])];
                pairs.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                tris.push(TriangleDescriptor {
                    verts: [pairs[0].1, pairs[1].1, pairs[2].1],
                    edges: [pairs[0].0, pairs[1].0, pairs[2].0],
                });
            }
        }
    }
    tris
}

/// Evaluate one-to-one consensus inliers for candidate transform `tr`, returning
/// `(inlier_pairs, rms_error_um, max_error_um)`.
fn evaluate_transform_inliers(
    tr: &Transform3d,
    ref_pts: &[[f64; 3]],
    mov_pts: &[[f64; 3]],
    inlier_thresh: f64,
) -> (Vec<(usize, usize)>, f64, f64) {
    let thresh_sq = inlier_thresh * inlier_thresh;
    // Collect all pairs within threshold, then greedily assign one-to-one by shortest distance
    let mut candidates: Vec<(f64, usize, usize)> = Vec::new();
    for (mi, &mp) in mov_pts.iter().enumerate() {
        let tp = tr.apply(mp);
        let mut best_ri = usize::MAX;
        let mut best_d2 = thresh_sq;
        for (ri, &rp) in ref_pts.iter().enumerate() {
            let dx = tp[0] - rp[0];
            let dy = tp[1] - rp[1];
            let dz = tp[2] - rp[2];
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= best_d2 {
                best_d2 = d2;
                best_ri = ri;
            }
        }
        if best_ri != usize::MAX {
            candidates.push((det_sqrt(best_d2), best_ri, mi));
        }
    }
    candidates.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });

    let mut used_ref = vec![false; ref_pts.len()];
    let mut used_mov = vec![false; mov_pts.len()];
    let mut pairs = Vec::new();
    let mut sq_sum = NeumaierSum::new();
    let mut max_err = 0.0_f64;

    for (d, ri, mi) in candidates {
        if !used_ref[ri] && !used_mov[mi] {
            used_ref[ri] = true;
            used_mov[mi] = true;
            pairs.push((ri, mi));
            sq_sum.add(d * d);
            if d > max_err {
                max_err = d;
            }
        }
    }
    pairs.sort_unstable();
    let rms = if pairs.is_empty() {
        f64::INFINITY
    } else {
        det_sqrt(sq_sum.total() / (pairs.len() as f64))
    };
    (pairs, rms, max_err)
}

/// Register a moving 3D light-sheet bead constellation onto a reference bead constellation
/// using rotation-invariant 3D geometric triangle descriptor matching + RANSAC + Kabsch SVD
/// (for `Rigid`) or $4 \times 4$ linear least squares (for `Affine`).
pub fn register_multiview_beads_3d(
    ref_beads: &[BeadPoint3d],
    mov_beads: &[BeadPoint3d],
    params: &BeadRegistrationParams,
) -> EngineResult<BeadRegistrationResult> {
    let min_req = match params.model {
        TransformModel3d::Rigid => 3usize,
        TransformModel3d::Affine => 4usize,
    };
    if ref_beads.len() < min_req || mov_beads.len() < min_req {
        return Err(EngineError::InvalidInput(format!(
            "register_multiview_beads_3d ({:?}) requires at least {} beads in both views (got ref={}, mov={})",
            params.model,
            min_req,
            ref_beads.len(),
            mov_beads.len()
        )));
    }
    if !params.descriptor_ratio_tol.is_finite()
        || params.descriptor_ratio_tol <= 0.0
        || !params.inlier_threshold_um.is_finite()
        || params.inlier_threshold_um <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "descriptor_ratio_tol and inlier_threshold_um must be finite and > 0".into(),
        ));
    }

    let ref_pts: Vec<[f64; 3]> = ref_beads.iter().map(BeadPoint3d::as_array).collect();
    let mov_pts: Vec<[f64; 3]> = mov_beads.iter().map(BeadPoint3d::as_array).collect();
    for (label, pts) in [("ref_beads", &ref_pts), ("mov_beads", &mov_pts)] {
        if pts.iter().any(|p| p.iter().any(|v| !v.is_finite())) {
            return Err(EngineError::NumericalError(format!(
                "{} contains non-finite coordinates",
                label
            )));
        }
    }

    let k_nbr = params.k_neighbors.max(3);
    let ref_tris = build_local_triangles(&ref_pts, k_nbr);
    let mov_tris = build_local_triangles(&mov_pts, k_nbr);

    // 1. Match 3D geometric triangle descriptors (sorted side-length invariants)
    let mut tri_matches: Vec<(f64, usize, usize)> = Vec::new();
    let mut pair_votes: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let abs_tol = 2.0 * params.inlier_threshold_um;

    for (ti, rt) in ref_tris.iter().enumerate() {
        for (tj, mt) in mov_tris.iter().enumerate() {
            let score = match params.model {
                TransformModel3d::Rigid => {
                    let mut ok = true;
                    let mut rel_sq = 0.0_f64;
                    for s in 0..3 {
                        let diff = det_fabs(rt.edges[s] - mt.edges[s]);
                        let tol = abs_tol.max(params.descriptor_ratio_tol * rt.edges[s]);
                        if diff > tol {
                            ok = false;
                            break;
                        }
                        let r = diff / rt.edges[s].max(1e-6);
                        rel_sq += r * r;
                    }
                    if ok {
                        Some(det_sqrt(rel_sq))
                    } else {
                        None
                    }
                }
                TransformModel3d::Affine => {
                    // Scale- and moderate-shear-tolerant triangle shape ratio matching
                    let scale_ratio = mt.edges[2] / rt.edges[2].max(1e-6);
                    if !(0.5..=2.0).contains(&scale_ratio) {
                        None
                    } else {
                        let r0 = det_fabs(rt.edges[0] / rt.edges[2] - mt.edges[0] / mt.edges[2]);
                        let r1 = det_fabs(rt.edges[1] / rt.edges[2] - mt.edges[1] / mt.edges[2]);
                        let tol = (params.descriptor_ratio_tol * 2.0).max(0.08);
                        if r0 <= tol && r1 <= tol {
                            Some(det_sqrt(r0 * r0 + r1 * r1))
                        } else {
                            None
                        }
                    }
                }
            };

            if let Some(sc) = score {
                tri_matches.push((sc, ti, tj));
                for s in 0..3 {
                    *pair_votes.entry((rt.verts[s], mt.verts[s])).or_insert(0) += 1;
                }
            }
        }
    }

    tri_matches.sort_by(|a, b| {
        a.0.total_cmp(&b.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let candidate_triangle_matches = tri_matches.len();

    let mut best_transform: Option<Transform3d> = None;
    let mut best_inliers: Vec<(usize, usize)> = Vec::new();
    let mut best_rms = f64::INFINITY;
    let mut best_max_err = f64::INFINITY;
    let mut hypotheses_evaluated = 0usize;

    let mut consider_candidate = |tr: Transform3d| {
        hypotheses_evaluated += 1;
        let (pairs, rms, max_err) =
            evaluate_transform_inliers(&tr, &ref_pts, &mov_pts, params.inlier_threshold_um);
        let better = pairs.len() > best_inliers.len()
            || (pairs.len() == best_inliers.len() && rms < best_rms);
        if better && !pairs.is_empty() {
            best_transform = Some(tr);
            best_inliers = pairs;
            best_rms = rms;
            best_max_err = max_err;
        }
    };

    // 2. Stage A: Direct geometric Kabsch hypotheses from top-scoring matched triangles
    //    (with automatic permutation checks for near-isosceles triangles!)
    let n_tri_eval = tri_matches.len().min(params.max_triangle_hypotheses);
    let iso_tol = (2.0 * params.descriptor_ratio_tol).max(0.08);
    let perms_all: [[usize; 3]; 6] = [
        [0, 1, 2],
        [1, 0, 2],
        [0, 2, 1],
        [2, 1, 0],
        [1, 2, 0],
        [2, 0, 1],
    ];

    for &(_, ti, tj) in tri_matches.iter().take(n_tri_eval) {
        let rt = &ref_tris[ti];
        let mt = &mov_tris[tj];
        let near_01 = det_fabs(rt.edges[1] - rt.edges[0]) / rt.edges[2] < iso_tol;
        let near_12 = det_fabs(rt.edges[2] - rt.edges[1]) / rt.edges[2] < iso_tol;

        let perm_indices: &[usize] = if near_01 && near_12 {
            &[0, 1, 2, 3, 4, 5]
        } else if near_01 {
            &[0, 1]
        } else if near_12 {
            &[0, 2]
        } else {
            &[0]
        };

        let r_tri = [
            ref_pts[rt.verts[0]],
            ref_pts[rt.verts[1]],
            ref_pts[rt.verts[2]],
        ];
        for &pi in perm_indices {
            let p = perms_all[pi];
            let m_tri = [
                mov_pts[mt.verts[p[0]]],
                mov_pts[mt.verts[p[1]]],
                mov_pts[mt.verts[p[2]]],
            ];
            if let Ok(tr) = fit_rigid_kabsch_3d(&m_tri, &r_tri) {
                consider_candidate(tr);
            }
        }
    }

    // 3. Stage B: Deterministic ChaCha8Rng RANSAC over top voted correspondences
    //    (essential for Affine models with shear/scale and high-outlier regimes)
    let mut voted_pairs: Vec<(usize, usize, usize)> = pair_votes
        .iter()
        .map(|(&(ri, mi), &votes)| (votes, ri, mi))
        .collect();
    voted_pairs.sort_by(|a, b| {
        b.0.cmp(&a.0)
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.2.cmp(&b.2))
    });
    let pool_cap = voted_pairs.len().min(64);
    let pool = &voted_pairs[..pool_cap];

    if pool.len() >= min_req {
        let mut rng = deterministic_rng(params.seed);
        let sample_k = min_req;
        let mut picked = vec![0usize; sample_k];
        let mut m_sub = vec![[0.0_f64; 3]; sample_k];
        let mut r_sub = vec![[0.0_f64; 3]; sample_k];

        for _ in 0..params.ransac_iterations {
            // Draw `sample_k` distinct correspondence indices with unique ref & mov beads
            let mut valid = true;
            for s in 0..sample_k {
                let mut chosen = 0usize;
                let mut found = false;
                for _attempt in 0..16 {
                    let cand = next_u64_below(&mut rng, pool.len() as u64) as usize;
                    let (_, cri, cmi) = pool[cand];
                    let clash = (0..s).any(|prev| {
                        let (_, pri, pmi) = pool[picked[prev]];
                        pri == cri || pmi == cmi
                    });
                    if !clash {
                        chosen = cand;
                        found = true;
                        break;
                    }
                }
                if !found {
                    valid = false;
                    break;
                }
                picked[s] = chosen;
                let (_, ri, mi) = pool[chosen];
                r_sub[s] = ref_pts[ri];
                m_sub[s] = mov_pts[mi];
            }
            if !valid {
                continue;
            }
            let fit_res = match params.model {
                TransformModel3d::Rigid => fit_rigid_kabsch_3d(&m_sub, &r_sub),
                TransformModel3d::Affine => fit_affine_3d(&m_sub, &r_sub),
            };
            if let Ok(tr) = fit_res {
                consider_candidate(tr);
            }
        }
    }

    let mut cur_transform = best_transform.ok_or_else(|| {
        EngineError::NumericalError(
            "no valid 3D geometric consensus transform found between bead sets".into(),
        )
    })?;

    // 4. Final refit on all inliers + optional iterative mutual-nearest-neighbor refinement
    let max_refine = if params.refine_with_icp {
        12usize
    } else {
        1usize
    };
    let mut cur_pairs = best_inliers;
    let mut cur_rms = best_rms;
    let mut cur_max = best_max_err;

    for _ in 0..max_refine {
        if cur_pairs.len() < min_req {
            break;
        }
        let m_in: Vec<[f64; 3]> = cur_pairs.iter().map(|&(_, mi)| mov_pts[mi]).collect();
        let r_in: Vec<[f64; 3]> = cur_pairs.iter().map(|&(ri, _)| ref_pts[ri]).collect();
        let refit = match params.model {
            TransformModel3d::Rigid => fit_rigid_kabsch_3d(&m_in, &r_in),
            TransformModel3d::Affine => fit_affine_3d(&m_in, &r_in),
        };
        let Ok(next_tr) = refit else {
            break;
        };
        let (next_pairs, next_rms, next_max) =
            evaluate_transform_inliers(&next_tr, &ref_pts, &mov_pts, params.inlier_threshold_um);
        let unchanged = next_pairs == cur_pairs;
        if next_pairs.len() >= cur_pairs.len()
            || (next_pairs.len() >= min_req && next_rms < cur_rms)
        {
            cur_transform = next_tr;
            cur_pairs = next_pairs;
            cur_rms = next_rms;
            cur_max = next_max;
        } else {
            break;
        }
        if unchanged {
            break;
        }
    }

    let required_inliers = params.min_inliers.max(min_req);
    if cur_pairs.len() < required_inliers {
        return Err(EngineError::NumericalError(format!(
            "insufficient consensus bead inliers: found {}, required {}",
            cur_pairs.len(),
            required_inliers
        )));
    }

    Ok(BeadRegistrationResult {
        transform: cur_transform,
        model: params.model,
        inlier_count: cur_pairs.len(),
        inlier_pairs: cur_pairs,
        rms_error_um: cur_rms,
        max_inlier_error_um: cur_max,
        candidate_triangle_matches,
        hypotheses_evaluated,
    })
}

// ---------------------------------------------------------------------------
// 4. Multi-View 3D Content-Aware Volume Fusion (Preibisch / BigStitcher)
// ---------------------------------------------------------------------------

/// Multi-view fusion weighting strategy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FusionWeightMode {
    /// Equal uniform weighting across all views covering each output voxel.
    UniformAverage,
    /// Preibisch / BigStitcher-style content-aware sharpness weighting combining
    /// Gaussian-smoothed 3D physical gradient energy with local intensity histogram entropy.
    #[default]
    ContentAwareGradientEntropy,
}

/// Explicit isotropic canonical target grid specification in physical µm coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct IsotropicGrid3d {
    pub dims: [usize; 3],
    pub voxel_size_um: f64,
    pub origin_um: [f64; 3],
}

/// Configuration parameters for `fuse_multiview_volumes_3d_with_params`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionParams {
    /// Optional isotropic target voxel spacing in µm. When `None`, defaults to the finest
    /// voxel spacing across all input views.
    #[serde(default)]
    pub target_voxel_size_um: Option<f64>,
    /// Separable 3D Gaussian smoothing $\sigma$ (in voxels) applied to local sharpness maps
    /// so view transitions are smooth and free of seam artifacts. Default: `2.0`.
    #[serde(default = "default_weight_sigma_vox")]
    pub weight_sigma_vox: f64,
    /// Sharpness contrast selectivity exponent $p > 0$ applied to content weights. Default: `1.5`.
    #[serde(default = "default_weight_exponent")]
    pub weight_exponent: f64,
    /// Number of histogram bins for local $3 \times 3 \times 3$ intensity entropy estimation.
    /// Default: `16`.
    #[serde(default = "default_entropy_bins")]
    pub entropy_bins: usize,
    /// Relative background weight floor so empty background regions smoothly average.
    /// Default: `1e-5`.
    #[serde(default = "default_weight_floor")]
    pub weight_floor_fraction: f64,
    /// Optional explicit canonical target grid (overrides automatic union bounding box).
    #[serde(default)]
    pub explicit_grid: Option<IsotropicGrid3d>,
}

fn default_weight_sigma_vox() -> f64 {
    2.0
}
fn default_weight_exponent() -> f64 {
    1.5
}
fn default_entropy_bins() -> usize {
    16
}
fn default_weight_floor() -> f64 {
    1e-5
}

impl Default for FusionParams {
    fn default() -> Self {
        Self {
            target_voxel_size_um: None,
            weight_sigma_vox: default_weight_sigma_vox(),
            weight_exponent: default_weight_exponent(),
            entropy_bins: default_entropy_bins(),
            weight_floor_fraction: default_weight_floor(),
            explicit_grid: None,
        }
    }
}

/// Fused canonical isotropic 3D volume plus per-voxel view coverage diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedVolume3d {
    pub volume: Volume3d,
    /// Number of views covering each output voxel.
    pub coverage_count: Vec<u16>,
    /// Total integrated weight contributed by each input view across the fused volume.
    pub view_weight_sums: Vec<f64>,
    pub mode: FusionWeightMode,
}

/// Separable 1D Gaussian kernel with deterministic normalization (`radius = ceil(3 * sigma)`).
fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    if sigma <= 1e-6 {
        return vec![1.0];
    }
    let radius = (det_ceil(3.0 * sigma) as usize).clamp(1, 32);
    let len = 2 * radius + 1;
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut k = vec![0.0_f64; len];
    let mut sum = NeumaierSum::new();
    for (i, slot) in k.iter_mut().enumerate().take(len) {
        let d = (i as f64) - (radius as f64);
        let v = det_exp(-(d * d) * inv_2s2);
        *slot = v;
        sum.add(v);
    }
    let inv_sum = 1.0 / sum.total();
    for v in &mut k {
        *v *= inv_sum;
    }
    k
}

/// Separable 3D Gaussian blur with clamp-to-edge boundary handling.
fn gaussian_blur_3d(data: &[f64], dims: [usize; 3], sigma: f64) -> Vec<f64> {
    let [nx, ny, nz] = dims;
    let n_vox = nx * ny * nz;
    if sigma <= 1e-6 || n_vox == 0 {
        return data.to_vec();
    }
    let kernel = gaussian_kernel_1d(sigma);
    let rad = (kernel.len() / 2) as isize;

    // Pass X
    let mut buf1 = vec![0.0_f64; n_vox];
    for z in 0..nz {
        for y in 0..ny {
            let row = (z * ny + y) * nx;
            for x in 0..nx {
                let mut acc = 0.0_f64;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx =
                        ((x as isize) + (ki as isize) - rad).clamp(0, (nx - 1) as isize) as usize;
                    acc += kw * data[row + sx];
                }
                buf1[row + x] = acc;
            }
        }
    }

    // Pass Y
    let mut buf2 = vec![0.0_f64; n_vox];
    for z in 0..nz {
        let z_off = z * ny * nx;
        for y in 0..ny {
            for x in 0..nx {
                let mut acc = 0.0_f64;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sy =
                        ((y as isize) + (ki as isize) - rad).clamp(0, (ny - 1) as isize) as usize;
                    acc += kw * buf1[z_off + sy * nx + x];
                }
                buf2[z_off + y * nx + x] = acc;
            }
        }
    }

    // Pass Z
    let mut out = vec![0.0_f64; n_vox];
    for z in 0..nz {
        for y in 0..ny {
            let yx = y * nx;
            for x in 0..nx {
                let mut acc = 0.0_f64;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sz =
                        ((z as isize) + (ki as isize) - rad).clamp(0, (nz - 1) as isize) as usize;
                    acc += kw * buf2[sz * ny * nx + yx + x];
                }
                out[(z * ny + y) * nx + x] = acc;
            }
        }
    }
    out
}

/// Compute physical-unit 3D gradient energy $\|\nabla I(x,y,z)\|_2^2$ at every voxel.
fn physical_gradient_energy_3d(vol: &Volume3d) -> Vec<f64> {
    let [nx, ny, nz] = vol.dims;
    let [dx_um, dy_um, dz_um] = vol.voxel_size_um;
    let mut energy = vec![0.0_f64; nx * ny * nz];

    for z in 0..nz {
        let zm = z.saturating_sub(1);
        let zp = (z + 1).min(nz - 1);
        let dz_span = ((zp - zm).max(1) as f64) * dz_um;
        for y in 0..ny {
            let ym = y.saturating_sub(1);
            let yp = (y + 1).min(ny - 1);
            let dy_span = ((yp - ym).max(1) as f64) * dy_um;
            for x in 0..nx {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(nx - 1);
                let dx_span = ((xp - xm).max(1) as f64) * dx_um;

                let gx = if nx > 1 {
                    (vol.data[vol.idx(xp, y, z)] - vol.data[vol.idx(xm, y, z)]) / dx_span
                } else {
                    0.0
                };
                let gy = if ny > 1 {
                    (vol.data[vol.idx(x, yp, z)] - vol.data[vol.idx(x, ym, z)]) / dy_span
                } else {
                    0.0
                };
                let gz = if nz > 1 {
                    (vol.data[vol.idx(x, y, zp)] - vol.data[vol.idx(x, y, zm)]) / dz_span
                } else {
                    0.0
                };
                energy[vol.idx(x, y, z)] = gx * gx + gy * gy + gz * gz;
            }
        }
    }
    energy
}

/// Compute local $3 \times 3 \times 3$ normalized intensity histogram entropy $\hat{H} \in [0, 1]$
/// per voxel, using a global dynamic range `[vmin, vmax]` so sharp structured regions span
/// multiple bins (high entropy) while blurred/uniform regions concentrate in 1-2 bins (low entropy).
fn local_intensity_entropy_3d(vol: &Volume3d, n_bins: usize) -> Vec<f64> {
    let [nx, ny, nz] = vol.dims;
    let n_vox = nx * ny * nz;
    let bins = n_bins.clamp(4, 64);

    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    for &v in &vol.data {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    }
    let span = vmax - vmin;
    if span <= 1e-12 {
        return vec![0.0_f64; n_vox];
    }

    let inv_span = (bins as f64) / span;
    let mut quantized = vec![0usize; n_vox];
    for i in 0..n_vox {
        let b = det_floor((vol.data[i] - vmin) * inv_span) as isize;
        quantized[i] = b.clamp(0, (bins - 1) as isize) as usize;
    }

    let inv_ln_bins = 1.0 / det_ln(bins as f64);
    let mut entropy = vec![0.0_f64; n_vox];
    let mut hist = vec![0u16; bins];

    for z in 0..nz {
        let z0 = z.saturating_sub(1);
        let z1 = (z + 1).min(nz - 1);
        for y in 0..ny {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(ny - 1);
            for x in 0..nx {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(nx - 1);
                hist.fill(0);
                let mut cnt = 0usize;
                for zz in z0..=z1 {
                    let z_off = zz * ny * nx;
                    for yy in y0..=y1 {
                        let row = z_off + yy * nx;
                        for xx in x0..=x1 {
                            hist[quantized[row + xx]] += 1;
                            cnt += 1;
                        }
                    }
                }
                let inv_cnt = 1.0 / (cnt as f64);
                let mut h = 0.0_f64;
                for &c in &hist {
                    if c > 0 {
                        let p = (c as f64) * inv_cnt;
                        h -= p * det_ln(p);
                    }
                }
                entropy[(z * ny + y) * nx + x] = (h * inv_ln_bins).clamp(0.0, 1.0);
            }
        }
    }
    entropy
}

/// Compute content-aware sharpness weight volume for a single view:
/// $W(x,y,z) = \left(G_\sigma(\|\nabla I\|^2) \cdot (0.25 + 0.75 \, G_\sigma(\hat{H}_{\text{loc}}))\right)^p + \epsilon_{\text{floor}}$.
fn compute_content_aware_weights_3d(vol: &Volume3d, params: &FusionParams) -> Vec<f64> {
    let grad_e = physical_gradient_energy_3d(vol);
    let smooth_e = gaussian_blur_3d(&grad_e, vol.dims, params.weight_sigma_vox);

    let local_h = local_intensity_entropy_3d(vol, params.entropy_bins);
    let smooth_h = gaussian_blur_3d(&local_h, vol.dims, params.weight_sigma_vox);

    let n_vox = smooth_e.len();
    let mut raw_w = vec![0.0_f64; n_vox];
    let mut w_sum = NeumaierSum::new();
    let p = params.weight_exponent;

    for i in 0..n_vox {
        let combined = (smooth_e[i] * (0.25 + 0.75 * smooth_h[i])).max(0.0);
        let w = if combined > 0.0 {
            crate::math::det_pow(combined, p)
        } else {
            0.0
        };
        raw_w[i] = w;
        w_sum.add(w);
    }
    let mean_w = w_sum.total() / (n_vox.max(1) as f64);
    let floor = (mean_w * params.weight_floor_fraction).max(1e-12);
    for w in &mut raw_w {
        *w += floor;
    }
    raw_w
}

/// Exact trilinear interpolation in a `Volume3d`-layout buffer at continuous voxel coordinates
/// `(vx, vy, vz)`. Returns `None` if outside `[0, nx - 1] x [0, ny - 1] x [0, nz - 1]`.
#[inline]
fn trilinear_sample_3d(data: &[f64], dims: [usize; 3], vx: f64, vy: f64, vz: f64) -> Option<f64> {
    let [nx, ny, nz] = dims;
    let max_x = (nx - 1) as f64;
    let max_y = (ny - 1) as f64;
    let max_z = (nz - 1) as f64;
    if vx < 0.0 || vy < 0.0 || vz < 0.0 || vx > max_x || vy > max_y || vz > max_z {
        return None;
    }

    let x0 = det_floor(vx) as usize;
    let y0 = det_floor(vy) as usize;
    let z0 = det_floor(vz) as usize;
    let x1 = (x0 + 1).min(nx - 1);
    let y1 = (y0 + 1).min(ny - 1);
    let z1 = (z0 + 1).min(nz - 1);

    let tx = vx - (x0 as f64);
    let ty = vy - (y0 as f64);
    let tz = vz - (z0 as f64);
    let wx0 = 1.0 - tx;
    let wy0 = 1.0 - ty;
    let wz0 = 1.0 - tz;

    let stride_z = ny * nx;
    let c000 = data[z0 * stride_z + y0 * nx + x0];
    let c100 = data[z0 * stride_z + y0 * nx + x1];
    let c010 = data[z0 * stride_z + y1 * nx + x0];
    let c110 = data[z0 * stride_z + y1 * nx + x1];
    let c001 = data[z1 * stride_z + y0 * nx + x0];
    let c101 = data[z1 * stride_z + y0 * nx + x1];
    let c011 = data[z1 * stride_z + y1 * nx + x0];
    let c111 = data[z1 * stride_z + y1 * nx + x1];

    let c00 = wx0 * c000 + tx * c100;
    let c10 = wx0 * c010 + tx * c110;
    let c01 = wx0 * c001 + tx * c101;
    let c11 = wx0 * c011 + tx * c111;

    let c0 = wy0 * c00 + ty * c10;
    let c1 = wy0 * c01 + ty * c11;
    Some(wz0 * c0 + tz * c1)
}

/// Compute global mean physical 3D gradient energy (Tenengrad sharpness metric) of a `Volume3d`.
pub fn compute_volume_sharpness_metric(vol: &Volume3d) -> EngineResult<f64> {
    vol.validate()?;
    let energy = physical_gradient_energy_3d(vol);
    let mut acc = NeumaierSum::new();
    for &e in &energy {
        acc.add(e);
    }
    Ok(acc.total() / (energy.len() as f64))
}

/// Fuse multiple registered 3D light-sheet views into a canonical isotropic target volume
/// using exact inverse-transform trilinear resampling and either `UniformAverage` or
/// `ContentAwareGradientEntropy` local sharpness weighting (default `FusionParams`).
pub fn fuse_multiview_volumes_3d(
    volumes: &[Volume3d],
    transforms: &[Transform3d],
    mode: FusionWeightMode,
) -> EngineResult<FusedVolume3d> {
    fuse_multiview_volumes_3d_with_params(volumes, transforms, mode, &FusionParams::default())
}

/// Fuse multiple registered 3D light-sheet views with explicit `FusionParams` (custom
/// isotropic voxel spacing, weight kernel sigma, sharpness exponent, or explicit target grid).
pub fn fuse_multiview_volumes_3d_with_params(
    volumes: &[Volume3d],
    transforms: &[Transform3d],
    mode: FusionWeightMode,
    params: &FusionParams,
) -> EngineResult<FusedVolume3d> {
    if volumes.is_empty() {
        return Err(EngineError::EmptyData(
            "fuse_multiview_volumes_3d requires at least one volume".into(),
        ));
    }
    if volumes.len() != transforms.len() {
        return Err(EngineError::DimensionMismatch {
            expected: volumes.len().to_string(),
            actual: transforms.len().to_string(),
        });
    }
    if !params.weight_sigma_vox.is_finite()
        || params.weight_sigma_vox < 0.0
        || !params.weight_exponent.is_finite()
        || params.weight_exponent <= 0.0
        || !params.weight_floor_fraction.is_finite()
        || params.weight_floor_fraction <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid FusionParams numeric parameters".into(),
        ));
    }

    for vol in volumes {
        vol.validate()?;
    }

    let inv_transforms: Vec<Transform3d> = transforms
        .iter()
        .map(Transform3d::inverse)
        .collect::<EngineResult<Vec<_>>>()?;

    // 1. Determine canonical isotropic target grid
    let grid = if let Some(explicit) = params.explicit_grid {
        if explicit.dims.contains(&0)
            || !explicit.voxel_size_um.is_finite()
            || explicit.voxel_size_um <= 0.0
            || explicit.origin_um.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidInput(
                "invalid explicit_grid in FusionParams".into(),
            ));
        }
        explicit
    } else {
        let target_vox = match params.target_voxel_size_um {
            Some(v) if v.is_finite() && v > 0.0 => v,
            Some(_) => {
                return Err(EngineError::InvalidInput(
                    "target_voxel_size_um must be finite and > 0".into(),
                ))
            }
            None => {
                let mut min_s = f64::INFINITY;
                for vol in volumes {
                    for &s in &vol.voxel_size_um {
                        if s < min_s {
                            min_s = s;
                        }
                    }
                }
                min_s
            }
        };

        // Union bounding box of all 8 transformed corners of every view
        let mut bb_min = [f64::INFINITY; 3];
        let mut bb_max = [f64::NEG_INFINITY; 3];
        for (vol, tr) in volumes.iter().zip(transforms.iter()) {
            let [nx, ny, nz] = vol.dims;
            let xs = [
                vol.origin_um[0],
                vol.origin_um[0] + ((nx - 1) as f64) * vol.voxel_size_um[0],
            ];
            let ys = [
                vol.origin_um[1],
                vol.origin_um[1] + ((ny - 1) as f64) * vol.voxel_size_um[1],
            ];
            let zs = [
                vol.origin_um[2],
                vol.origin_um[2] + ((nz - 1) as f64) * vol.voxel_size_um[2],
            ];
            for &x in &xs {
                for &y in &ys {
                    for &z in &zs {
                        let p = tr.apply([x, y, z]);
                        for d in 0..3 {
                            if p[d] < bb_min[d] {
                                bb_min[d] = p[d];
                            }
                            if p[d] > bb_max[d] {
                                bb_max[d] = p[d];
                            }
                        }
                    }
                }
            }
        }

        let mut dims = [0usize; 3];
        for d in 0..3 {
            let span = (bb_max[d] - bb_min[d]).max(0.0);
            dims[d] = (det_ceil(span / target_vox) as usize) + 1;
        }
        IsotropicGrid3d {
            dims,
            voxel_size_um: target_vox,
            origin_um: bb_min,
        }
    };

    let [onx, ony, onz] = grid.dims;
    let out_len = onx
        .checked_mul(ony)
        .and_then(|v| v.checked_mul(onz))
        .ok_or_else(|| EngineError::NumericalError("fused volume dimensions overflowed".into()))?;

    // 2. Precompute per-view content-aware weight maps if requested
    let weight_maps: Vec<Option<Vec<f64>>> = volumes
        .iter()
        .map(|vol| match mode {
            FusionWeightMode::UniformAverage => None,
            FusionWeightMode::ContentAwareGradientEntropy => {
                Some(compute_content_aware_weights_3d(vol, params))
            }
        })
        .collect();

    // 3. Inverse-transform trilinear resampling and weighted accumulation
    let mut acc_num = vec![0.0_f64; out_len];
    let mut acc_den = vec![0.0_f64; out_len];
    let mut coverage_count = vec![0u16; out_len];
    let mut view_weight_sums = vec![0.0_f64; volumes.len()];

    for (vi, ((vol, inv_tr), w_map)) in volumes
        .iter()
        .zip(inv_transforms.iter())
        .zip(weight_maps.iter())
        .enumerate()
    {
        let inv_dx = 1.0 / vol.voxel_size_um[0];
        let inv_dy = 1.0 / vol.voxel_size_um[1];
        let inv_dz = 1.0 / vol.voxel_size_um[2];
        let mut view_w_acc = NeumaierSum::new();

        for oz in 0..onz {
            let pz = grid.origin_um[2] + (oz as f64) * grid.voxel_size_um;
            let z_off = oz * ony * onx;
            for oy in 0..ony {
                let py = grid.origin_um[1] + (oy as f64) * grid.voxel_size_um;
                let row = z_off + oy * onx;
                for ox in 0..onx {
                    let px = grid.origin_um[0] + (ox as f64) * grid.voxel_size_um;
                    let pv = inv_tr.apply([px, py, pz]);
                    let vx = (pv[0] - vol.origin_um[0]) * inv_dx;
                    let vy = (pv[1] - vol.origin_um[1]) * inv_dy;
                    let vz = (pv[2] - vol.origin_um[2]) * inv_dz;

                    if let Some(val) = trilinear_sample_3d(&vol.data, vol.dims, vx, vy, vz) {
                        let w = match w_map {
                            None => 1.0,
                            Some(wm) => trilinear_sample_3d(wm, vol.dims, vx, vy, vz)
                                .unwrap_or(0.0)
                                .max(0.0),
                        };
                        let idx = row + ox;
                        acc_num[idx] += w * val;
                        acc_den[idx] += w;
                        coverage_count[idx] = coverage_count[idx].saturating_add(1);
                        view_w_acc.add(w);
                    }
                }
            }
        }
        view_weight_sums[vi] = view_w_acc.total();
    }

    let mut fused_data = vec![0.0_f64; out_len];
    for i in 0..out_len {
        if acc_den[i] > 0.0 {
            fused_data[i] = acc_num[i] / acc_den[i];
        }
    }

    let volume = Volume3d {
        data: fused_data,
        dims: grid.dims,
        voxel_size_um: [grid.voxel_size_um; 3],
        origin_um: grid.origin_um,
    };

    Ok(FusedVolume3d {
        volume,
        coverage_count,
        view_weight_sums,
        mode,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{next_f64_unit, next_normal_f64, PI};

    #[test]
    fn test_kabsch_svd_exact_on_3d_cloud_and_rank2_triangle() {
        let true_tr =
            Transform3d::from_euler_xyz_translation(0.42, -0.78, 1.15, [18.5, -24.2, 11.7]);
        // Rank-2 planar triangle (3 points)
        let mov_tri = [[0.0, 0.0, 0.0], [12.0, 2.0, -1.0], [3.0, 15.0, 4.0]];
        let ref_tri: Vec<[f64; 3]> = mov_tri.iter().map(|&p| true_tr.apply(p)).collect();
        let est_tri = fit_rigid_kabsch_3d(&mov_tri, &ref_tri).unwrap();
        assert!(det_fabs(est_tri.linear_determinant() - 1.0) < 1e-12);
        for i in 0..3 {
            let err = vec3_dist(est_tri.apply(mov_tri[i]), ref_tri[i]);
            assert!(err < 1e-11, "triangle Kabsch error = {}", err);
        }

        // Verify exact transform inverse roundtrip
        let inv = est_tri.inverse().unwrap();
        let comp = est_tri.compose(&inv);
        for (r, row) in comp.matrix.iter().enumerate() {
            for (c, &val) in row.iter().enumerate() {
                let target = if r == c { 1.0 } else { 0.0 };
                assert!(det_fabs(val - target) < 1e-11);
            }
        }
    }

    #[test]
    fn test_register_multiview_beads_3d_rigid_with_outliers_and_noise() {
        let mut rng = deterministic_rng(2026_0503);

        // Ground-truth rigid transform: ~90 deg Y-rotation (classic dual-view light-sheet)
        // plus small tilt and translation in um
        let true_tr = Transform3d::from_euler_xyz_translation(
            0.18,
            0.5 * PI + 0.07,
            -0.25,
            [42.0, -19.5, 31.2],
        );
        let true_inv = true_tr.inverse().unwrap();

        // 24 true shared fiducial beads inside [0, 120]^3 um
        let mut ref_beads = Vec::new();
        let mut mov_beads = Vec::new();
        for _ in 0..24 {
            let rp = [
                10.0 + next_f64_unit(&mut rng) * 100.0,
                10.0 + next_f64_unit(&mut rng) * 100.0,
                10.0 + next_f64_unit(&mut rng) * 100.0,
            ];
            let mp_clean = true_inv.apply(rp);
            // Add realistic 0.15 um centroid localization noise
            let mp_noisy = [
                mp_clean[0] + 0.15 * next_normal_f64(&mut rng),
                mp_clean[1] + 0.15 * next_normal_f64(&mut rng),
                mp_clean[2] + 0.15 * next_normal_f64(&mut rng),
            ];
            ref_beads.push(BeadPoint3d::new(rp[0], rp[1], rp[2]));
            mov_beads.push(BeadPoint3d::new(mp_noisy[0], mp_noisy[1], mp_noisy[2]));
        }

        // Inject 6 unmatched spurious outlier beads in each view (20% outlier contamination)
        for _ in 0..6 {
            ref_beads.push(BeadPoint3d::new(
                next_f64_unit(&mut rng) * 120.0,
                next_f64_unit(&mut rng) * 120.0,
                next_f64_unit(&mut rng) * 120.0,
            ));
            mov_beads.push(BeadPoint3d::new(
                next_f64_unit(&mut rng) * 120.0 - 40.0,
                next_f64_unit(&mut rng) * 120.0 - 40.0,
                next_f64_unit(&mut rng) * 120.0 - 40.0,
            ));
        }

        // Shuffle moving beads deterministically so indices do NOT correspond!
        crate::math::deterministic_shuffle(&mut rng, &mut mov_beads);

        let params = BeadRegistrationParams::default();
        let res = register_multiview_beads_3d(&ref_beads, &mov_beads, &params).unwrap();

        assert!(
            res.inlier_count >= 22,
            "expected >= 22/24 true inliers, got {}",
            res.inlier_count
        );
        assert!(
            res.rms_error_um < 0.5,
            "RMS alignment error {:.4} um too high",
            res.rms_error_um
        );
        assert!(det_fabs(res.transform.linear_determinant() - 1.0) < 1e-9);

        // Verify recovered transform accuracy on held-out corner points
        let test_pt = [55.0, 65.0, 45.0];
        let true_mapped = true_tr.apply(test_pt);
        let est_mapped = res.transform.apply(test_pt);
        let pt_err = vec3_dist(true_mapped, est_mapped);
        assert!(pt_err < 0.5, "recovered transform error = {:.4} um", pt_err);
    }

    #[test]
    fn test_register_multiview_beads_3d_affine_with_anisotropic_scale_and_shear() {
        let mut rng = deterministic_rng(2026_0504);

        // Affine transform: 35 deg rotation + anisotropic axial stretch (1.08x) + mild shear
        let rot = Transform3d::from_euler_xyz_translation(0.15, 0.61, -0.22, [0.0, 0.0, 0.0]);
        let shear_scale = Transform3d::from_linear_translation(
            [[1.02, 0.03, 0.0], [0.0, 0.98, 0.02], [0.0, 0.0, 1.08]],
            [15.0, -10.0, 8.0],
        );
        let true_tr = shear_scale.compose(&rot);
        let true_inv = true_tr.inverse().unwrap();

        let mut ref_beads = Vec::new();
        let mut mov_beads = Vec::new();
        for _ in 0..20 {
            let rp = [
                10.0 + next_f64_unit(&mut rng) * 90.0,
                10.0 + next_f64_unit(&mut rng) * 90.0,
                10.0 + next_f64_unit(&mut rng) * 90.0,
            ];
            let mp = true_inv.apply(rp);
            ref_beads.push(BeadPoint3d::new(rp[0], rp[1], rp[2]));
            mov_beads.push(BeadPoint3d::new(
                mp[0] + 0.08 * next_normal_f64(&mut rng),
                mp[1] + 0.08 * next_normal_f64(&mut rng),
                mp[2] + 0.08 * next_normal_f64(&mut rng),
            ));
        }
        crate::math::deterministic_shuffle(&mut rng, &mut mov_beads);

        let params = BeadRegistrationParams {
            model: TransformModel3d::Affine,
            descriptor_ratio_tol: 0.12,
            inlier_threshold_um: 2.0,
            ..BeadRegistrationParams::default()
        };
        let res = register_multiview_beads_3d(&ref_beads, &mov_beads, &params).unwrap();
        assert_eq!(res.inlier_count, 20);
        assert!(
            res.rms_error_um < 0.3,
            "affine RMS error = {:.4} um",
            res.rms_error_um
        );
    }

    #[test]
    fn test_two_view_rotated_lightsheet_opposing_blur_halves_content_aware_fusion() {
        // Synthetic 3D tissue volume with sharp 3D puncta/spheres across both x < 0 and x > 0 halves.
        // View 0 (0 deg): sharp on left half (x < 0), strongly blurred on right half (x >= 0).
        // View 1 (rotated 40 deg around Y + translated): blurred on left half (x < 0), sharp on right half (x >= 0).
        // We register View 1 -> View 0 using fiducial beads, then fuse with ContentAwareGradientEntropy
        // and verify:
        //   (1) Fused sharpness strictly exceeds BOTH individual resampled views and UniformAverage!
        //   (2) Fused volume closely matches the ground-truth all-sharp 3D specimen across BOTH halves!
        let n = 33usize; // coordinates in [-16, +16] um at 1.0 um isotropic
        let half = 16.0_f64;
        let origin = [-half, -half, -half];

        // Ground-truth 3D fluorescent structures symmetrically placed in left (x < 0) and right (x > 0) halves
        let features: Vec<([f64; 3], f64, f64)> = vec![
            // Left half (x < 0)
            ([-9.0, -6.0, -4.0], 1000.0, 1.3),
            ([-7.0, 5.0, 3.0], 950.0, 1.25),
            ([-10.0, 1.0, -2.0], 900.0, 1.35),
            ([-6.0, -3.0, 6.0], 920.0, 1.3),
            // Right half (x > 0)
            ([9.0, -6.0, -4.0], 1000.0, 1.3),
            ([7.0, 5.0, 3.0], 950.0, 1.25),
            ([10.0, 1.0, -2.0], 900.0, 1.35),
            ([6.0, -3.0, 6.0], 920.0, 1.3),
        ];

        // Analytical 3D Gaussian field with spatially varying blur sigma:
        // sharp sigma = s_obj; blurred sigma = sqrt(s_obj^2 + blur_sigma^2) with volume-preserving amplitude!
        let eval_specimen = |p: [f64; 3], blur_sigma: f64| -> f64 {
            let mut val = 20.0;
            for &(c, amp, s_obj) in &features {
                let s_eff = det_sqrt(s_obj * s_obj + blur_sigma * blur_sigma);
                let ratio = s_obj / s_eff;
                let amp_eff = amp * ratio * ratio * ratio; // exact 3D Gaussian convolution peak attenuation
                let d2 = (p[0] - c[0]).powi(2) + (p[1] - c[1]).powi(2) + (p[2] - c[2]).powi(2);
                val += amp_eff * det_exp(-d2 / (2.0 * s_eff * s_eff));
            }
            val
        };

        // Ground-truth all-sharp canonical volume
        let mut gt_data = vec![0.0_f64; n * n * n];
        // View 0: canonical frame, sharp on left (x < 0), blurred on right (x > 0)
        let mut v0_data = vec![0.0_f64; n * n * n];
        for z in 0..n {
            let pz = origin[2] + z as f64;
            for y in 0..n {
                let py = origin[1] + y as f64;
                for x in 0..n {
                    let px = origin[0] + x as f64;
                    let idx = (z * n + y) * n + x;
                    gt_data[idx] = eval_specimen([px, py, pz], 0.0);
                    // Smooth transition across x = 0: left half sharp (blur=0), right half blurred (blur=2.4 um)
                    let alpha_right = 1.0 / (1.0 + det_exp(-px * 0.8));
                    v0_data[idx] = eval_specimen([px, py, pz], 2.4 * alpha_right);
                }
            }
        }
        let vol0 = Volume3d {
            data: v0_data,
            dims: [n, n, n],
            voxel_size_um: [1.0, 1.0, 1.0],
            origin_um: origin,
        };

        // Known 3D rigid transform mapping View 1 -> Canonical View 0
        // (40 deg rotation around Y + 12 deg around X + translation)
        let true_t1 = Transform3d::from_euler_xyz_translation(0.21, 0.70, -0.14, [1.8, -1.2, 0.9]);
        let true_t1_inv = true_t1.inverse().unwrap();

        // Render View 1 on a slightly wider local box so rotated specimen sits cleanly inside View 1
        let n1 = 41usize;
        let orig1 = [-20.0, -20.0, -20.0];
        let mut v1_data = vec![0.0_f64; n1 * n1 * n1];
        for z in 0..n1 {
            let lz = orig1[2] + z as f64;
            for y in 0..n1 {
                let ly = orig1[1] + y as f64;
                for x in 0..n1 {
                    let lx = orig1[0] + x as f64;
                    // Map local View 1 point into canonical coordinates
                    let p_can = true_t1.apply([lx, ly, lz]);
                    // Opposing blur: blurred on left (x < 0), sharp on right (x > 0)
                    let alpha_left = 1.0 / (1.0 + det_exp(p_can[0] * 0.8));
                    v1_data[(z * n1 + y) * n1 + x] = eval_specimen(p_can, 2.4 * alpha_left);
                }
            }
        }
        let vol1 = Volume3d {
            data: v1_data,
            dims: [n1, n1, n1],
            voxel_size_um: [1.0, 1.0, 1.0],
            origin_um: orig1,
        };

        // Step 1: Register View 1 to View 0 from 16 fiducial beads
        let mut rng = deterministic_rng(2026_0505);
        let mut ref_beads = Vec::new();
        let mut mov_beads = Vec::new();
        for _ in 0..16 {
            let rp = [
                -14.0 + next_f64_unit(&mut rng) * 28.0,
                -14.0 + next_f64_unit(&mut rng) * 28.0,
                -14.0 + next_f64_unit(&mut rng) * 28.0,
            ];
            let mp = true_t1_inv.apply(rp);
            ref_beads.push(BeadPoint3d::new(rp[0], rp[1], rp[2]));
            mov_beads.push(BeadPoint3d::new(
                mp[0] + 0.05 * next_normal_f64(&mut rng),
                mp[1] + 0.05 * next_normal_f64(&mut rng),
                mp[2] + 0.05 * next_normal_f64(&mut rng),
            ));
        }
        crate::math::deterministic_shuffle(&mut rng, &mut mov_beads);
        let reg =
            register_multiview_beads_3d(&ref_beads, &mov_beads, &BeadRegistrationParams::default())
                .unwrap();
        assert_eq!(reg.inlier_count, 16);
        assert!(
            reg.rms_error_um < 0.2,
            "bead RMS = {:.4} um",
            reg.rms_error_um
        );

        // Step 2: Fuse on the canonical View 0 grid using both UniformAverage and ContentAwareGradientEntropy
        let target_grid = IsotropicGrid3d {
            dims: [n, n, n],
            voxel_size_um: 1.0,
            origin_um: origin,
        };
        let f_params = FusionParams {
            explicit_grid: Some(target_grid),
            ..FusionParams::default()
        };

        let fused_content = fuse_multiview_volumes_3d_with_params(
            &[vol0.clone(), vol1.clone()],
            &[Transform3d::identity(), reg.transform],
            FusionWeightMode::ContentAwareGradientEntropy,
            &f_params,
        )
        .unwrap();

        let fused_uniform = fuse_multiview_volumes_3d_with_params(
            &[vol0.clone(), vol1.clone()],
            &[Transform3d::identity(), reg.transform],
            FusionWeightMode::UniformAverage,
            &f_params,
        )
        .unwrap();

        // Resample view 1 alone onto canonical grid for apples-to-apples sharpness comparison
        let view1_canon = fuse_multiview_volumes_3d_with_params(
            std::slice::from_ref(&vol1),
            &[reg.transform],
            FusionWeightMode::UniformAverage,
            &f_params,
        )
        .unwrap();

        // Also smoke-test the default auto-grid 3-argument entrypoint `fuse_multiview_volumes_3d`
        let auto_fused = fuse_multiview_volumes_3d(
            &[vol0.clone(), vol1.clone()],
            &[Transform3d::identity(), reg.transform],
            FusionWeightMode::ContentAwareGradientEntropy,
        )
        .unwrap();
        assert!(auto_fused.volume.data.iter().all(|v| v.is_finite()));
        assert!(auto_fused.volume.dims[0] >= n);

        let sharp_v0 = compute_volume_sharpness_metric(&vol0).unwrap();
        let sharp_v1 = compute_volume_sharpness_metric(&view1_canon.volume).unwrap();
        let sharp_uniform = compute_volume_sharpness_metric(&fused_uniform.volume).unwrap();
        let sharp_content = compute_volume_sharpness_metric(&fused_content.volume).unwrap();

        assert!(
            sharp_content > sharp_v0 * 1.45,
            "content-aware fused sharpness ({:.2}) must strongly exceed View 0 ({:.2})",
            sharp_content,
            sharp_v0
        );
        assert!(
            sharp_content > sharp_v1 * 1.45,
            "content-aware fused sharpness ({:.2}) must strongly exceed View 1 ({:.2})",
            sharp_content,
            sharp_v1
        );
        assert!(
            sharp_content > sharp_uniform * 1.35,
            "content-aware fused sharpness ({:.2}) must strongly exceed UniformAverage ({:.2})",
            sharp_content,
            sharp_uniform
        );

        // Verify RMSE against all-sharp ground truth is substantially lower than either view or uniform fusion
        let rmse = |a: &[f64], b: &[f64]| -> f64 {
            let s: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
            det_sqrt(s / (a.len() as f64))
        };
        let err_v0 = rmse(&vol0.data, &gt_data);
        let err_v1 = rmse(&view1_canon.volume.data, &gt_data);
        let err_uniform = rmse(&fused_uniform.volume.data, &gt_data);
        let err_content = rmse(&fused_content.volume.data, &gt_data);

        assert!(
            err_content < err_v0 * 0.5
                && err_content < err_v1 * 0.5
                && err_content < err_uniform * 0.5,
            "expected content-aware RMSE ({:.2}) < 0.5x of v0 ({:.2}), v1 ({:.2}), uniform ({:.2})",
            err_content,
            err_v0,
            err_v1,
            err_uniform
        );
    }
}
