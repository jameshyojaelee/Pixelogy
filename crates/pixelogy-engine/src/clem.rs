//! Pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic **Correlative Light & Electron
//! Microscopy (CLEM) Nonlinear Registration & 3D Z-Slice Mask Interpolation Engine**.
//!
//! Provides:
//! 1. **2D & 3D Thin-Plate Spline (TPS) Nonlinear CLEM Registration**
//!    ([`fit_tps_2d`], [`fit_tps_3d`], [`warp_point_tps_2d`], [`warp_point_tps_3d`],
//!    [`warp_image_tps_2d`]): exact regularized radial-basis TPS (`U(r) = r^2 ln(r)` in 2D,
//!    `U(r) = |r|` in 3D) solved via `f64` Gaussian elimination with partial pivoting in
//!    scale-normalized coordinates for conditioning across nm, µm, and pixel scales.
//! 2. **Leave-One-Out Cross-Validation (LOOCV) Registration Error Ellipses & Spatial TRE Maps**
//!    ([`compute_clem_loocv_uncertainty`], [`compute_clem_loocv_uncertainty_3d`]): exact
//!    per-landmark LOO residual vectors, de-biased Fiducial Localization Error (FLE) covariance,
//!    95% confidence error ellipses/ellipsoids, and predicted Target Registration Error (TRE)
//!    at arbitrary query coordinates and regular spatial grids (in px, µm, and nm).
//! 3. **Interactive Z-Slice Mask Interpolation**
//!    ([`interpolate_masks_between_slices`], [`exact_signed_distance_field_2d`]): exact
//!    Felzenszwalb-Huttenlocher 2D signed distance fields per matched instance ID with
//!    centroid-shift compensation, smooth shape/area morphing, and deterministic non-overlapping
//!    tie-breaking across intermediate slices `z_a + 1 .. z_b`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_fabs, det_floor, det_hypot, det_ln, det_round, det_sqrt, median_f64,
    NeumaierSum,
};

const MAX_TPS_LANDMARKS: usize = 2_048;
const MAX_LOOCV_LANDMARKS: usize = 512;
const MAX_CLEM_PIXELS: usize = 67_108_864;
const MAX_INTERPOLATED_SLICES: usize = 4_096;
const PIVOT_EPS: f64 = 1e-12;

/// `sqrt(chi2_{df=2, p=0.95}) = sqrt(-2 * ln(0.05))` for 2D 95% confidence error ellipses.
const CHI2_2D_95_SCALE: f64 = 2.447_746_830_680_816;
/// `sqrt(chi2_{df=3, p=0.95})` (`chi2 = 7.814727903251179`) for 3D 95% confidence ellipsoids.
const CHI2_3D_95_SCALE: f64 = 2.795_483_482_915_107_3;

// ---------------------------------------------------------------------------
// TPS radial basis kernels & pivoted Gaussian elimination
// ---------------------------------------------------------------------------

/// Exact 2D Thin-Plate Spline radial basis function: `U(r) = r^2 * ln(r)` (`0` at `r = 0`).
#[inline]
pub fn tps_kernel_2d(r: f64) -> f64 {
    if r <= 0.0 {
        0.0
    } else {
        r * r * det_ln(r)
    }
}

/// Exact 3D Thin-Plate Spline radial basis function: `U(r) = |r|`.
#[inline]
pub fn tps_kernel_3d(r: f64) -> f64 {
    det_fabs(r)
}

/// Solve `A * X = B` for `A` (`n x n` row-major) and `B` (`n x rhs_cols` row-major)
/// via `f64` Gaussian elimination with partial pivoting and Neumaier back-substitution.
fn solve_linear_system_pivoted(
    a: &mut [f64],
    b: &mut [f64],
    n: usize,
    rhs_cols: usize,
) -> EngineResult<Vec<f64>> {
    if n == 0 || rhs_cols == 0 {
        return Err(EngineError::EmptyData(
            "linear system dimensions must be non-zero".to_string(),
        ));
    }
    if a.len() != n * n || b.len() != n * rhs_cols {
        return Err(EngineError::DimensionMismatch {
            expected: format!("A={}x{}, B={}x{}", n, n, n, rhs_cols),
            actual: format!("A.len()={}, B.len()={}", a.len(), b.len()),
        });
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_abs = det_fabs(a[col * n + col]);
        for row in (col + 1)..n {
            let v = det_fabs(a[row * n + col]);
            if v > max_abs {
                max_abs = v;
                pivot_row = row;
            }
        }
        if !max_abs.is_finite() || max_abs <= PIVOT_EPS {
            return Err(EngineError::NumericalError(
                "TPS linear system is singular or ill-conditioned (check for duplicate or collinear/coplanar landmarks)".to_string(),
            ));
        }

        if pivot_row != col {
            for c in col..n {
                a.swap(col * n + c, pivot_row * n + c);
            }
            for j in 0..rhs_cols {
                b.swap(col * rhs_cols + j, pivot_row * rhs_cols + j);
            }
        }

        let pivot = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / pivot;
            a[row * n + col] = 0.0;
            if factor == 0.0 {
                continue;
            }
            for c in (col + 1)..n {
                a[row * n + c] -= factor * a[col * n + c];
            }
            for j in 0..rhs_cols {
                b[row * rhs_cols + j] -= factor * b[col * rhs_cols + j];
            }
        }
    }

    let mut x = vec![0.0_f64; n * rhs_cols];
    for row in (0..n).rev() {
        let diag = a[row * n + row];
        if !diag.is_finite() || det_fabs(diag) <= PIVOT_EPS {
            return Err(EngineError::NumericalError(
                "TPS back-substitution encountered near-zero pivot".to_string(),
            ));
        }
        for j in 0..rhs_cols {
            let mut acc = NeumaierSum::new();
            for c in (row + 1)..n {
                acc.add(a[row * n + c] * x[c * rhs_cols + j]);
            }
            let val = (b[row * rhs_cols + j] - acc.total()) / diag;
            if !val.is_finite() {
                return Err(EngineError::NumericalError(
                    "TPS solution produced non-finite coefficient".to_string(),
                ));
            }
            x[row * rhs_cols + j] = val;
        }
    }

    Ok(x)
}

// ---------------------------------------------------------------------------
// 2D & 3D Thin-Plate Spline (TPS) Registration
// ---------------------------------------------------------------------------

/// Fitted 2D Thin-Plate Spline nonlinear coordinate transform (`src -> dst`).
///
/// Coordinates are centered at `center` and scaled by `scale` internally for numerical
/// conditioning, preserving the exact TPS interpolation and bending-energy space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TpsTransform2d {
    /// Source control points in original coordinate units.
    pub control_points: Vec<[f64; 2]>,
    /// Centroid of `control_points` used for internal normalization.
    pub center: [f64; 2],
    /// RMS radius of `control_points` around `center`.
    pub scale: f64,
    /// Radial-basis weights for target `x` (length `N`).
    pub weights_x: Vec<f64>,
    /// Radial-basis weights for target `y` (length `N`).
    pub weights_y: Vec<f64>,
    /// Affine coefficients `[a0, ax, ay]` for target `x` in normalized source frame.
    pub affine_x: [f64; 3],
    /// Affine coefficients `[a0, ax, ay]` for target `y` in normalized source frame.
    pub affine_y: [f64; 3],
    /// Dimensionless TPS smoothing regularization parameter `lambda >= 0`.
    pub regularization: f64,
    /// Total normalized TPS bending energy (`w_x^T K w_x + w_y^T K w_y >= 0`).
    pub bending_energy: f64,
    /// Root-mean-square residual on training landmarks (in destination units).
    pub fit_rmse: f64,
    /// Maximum Euclidean residual on training landmarks (in destination units).
    pub max_fit_error: f64,
}

impl TpsTransform2d {
    /// Validate internal dimensions and finiteness of a (possibly deserialized) 2D TPS.
    pub fn validate(&self) -> EngineResult<()> {
        let n = self.control_points.len();
        if n < 3 {
            return Err(EngineError::InvalidInput(
                "TpsTransform2d requires at least 3 control points".to_string(),
            ));
        }
        if self.weights_x.len() != n || self.weights_y.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: format!("wx={}, wy={}", self.weights_x.len(), self.weights_y.len()),
            });
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(EngineError::InvalidInput(
                "TpsTransform2d scale must be finite and > 0".to_string(),
            ));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(EngineError::InvalidInput(
                "TpsTransform2d regularization must be finite and >= 0".to_string(),
            ));
        }
        if !self.center.iter().all(|v| v.is_finite())
            || !self.affine_x.iter().all(|v| v.is_finite())
            || !self.affine_y.iter().all(|v| v.is_finite())
            || !self
                .control_points
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite())
            || !self.weights_x.iter().all(|v| v.is_finite())
            || !self.weights_y.iter().all(|v| v.is_finite())
        {
            return Err(EngineError::InvalidInput(
                "TpsTransform2d contains non-finite values".to_string(),
            ));
        }
        Ok(())
    }
}

/// Fitted 3D Thin-Plate Spline nonlinear coordinate transform (`src -> dst`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TpsTransform3d {
    /// Source 3D control points in original coordinate units.
    pub control_points: Vec<[f64; 3]>,
    /// Centroid of `control_points` used for internal normalization.
    pub center: [f64; 3],
    /// RMS radius of `control_points` around `center`.
    pub scale: f64,
    /// Radial-basis weights for target `x` (length `N`).
    pub weights_x: Vec<f64>,
    /// Radial-basis weights for target `y` (length `N`).
    pub weights_y: Vec<f64>,
    /// Radial-basis weights for target `z` (length `N`).
    pub weights_z: Vec<f64>,
    /// Affine coefficients `[a0, ax, ay, az]` for target `x` in normalized source frame.
    pub affine_x: [f64; 4],
    /// Affine coefficients `[a0, ax, ay, az]` for target `y` in normalized source frame.
    pub affine_y: [f64; 4],
    /// Affine coefficients `[a0, ax, ay, az]` for target `z` in normalized source frame.
    pub affine_z: [f64; 4],
    /// Dimensionless TPS smoothing regularization parameter `lambda >= 0`.
    pub regularization: f64,
    /// Total normalized 3D TPS bending energy (`-(w_x^T K w_x + w_y^T K w_y + w_z^T K w_z) >= 0`).
    pub bending_energy: f64,
    /// Root-mean-square residual on training landmarks (in destination units).
    pub fit_rmse: f64,
    /// Maximum Euclidean residual on training landmarks (in destination units).
    pub max_fit_error: f64,
}

impl TpsTransform3d {
    /// Validate internal dimensions and finiteness of a (possibly deserialized) 3D TPS.
    pub fn validate(&self) -> EngineResult<()> {
        let n = self.control_points.len();
        if n < 4 {
            return Err(EngineError::InvalidInput(
                "TpsTransform3d requires at least 4 control points".to_string(),
            ));
        }
        if self.weights_x.len() != n || self.weights_y.len() != n || self.weights_z.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: format!(
                    "wx={}, wy={}, wz={}",
                    self.weights_x.len(),
                    self.weights_y.len(),
                    self.weights_z.len()
                ),
            });
        }
        if !self.scale.is_finite() || self.scale <= 0.0 {
            return Err(EngineError::InvalidInput(
                "TpsTransform3d scale must be finite and > 0".to_string(),
            ));
        }
        if !self.regularization.is_finite() || self.regularization < 0.0 {
            return Err(EngineError::InvalidInput(
                "TpsTransform3d regularization must be finite and >= 0".to_string(),
            ));
        }
        if !self.center.iter().all(|v| v.is_finite())
            || !self.affine_x.iter().all(|v| v.is_finite())
            || !self.affine_y.iter().all(|v| v.is_finite())
            || !self.affine_z.iter().all(|v| v.is_finite())
            || !self
                .control_points
                .iter()
                .all(|p| p[0].is_finite() && p[1].is_finite() && p[2].is_finite())
            || !self.weights_x.iter().all(|v| v.is_finite())
            || !self.weights_y.iter().all(|v| v.is_finite())
            || !self.weights_z.iter().all(|v| v.is_finite())
        {
            return Err(EngineError::InvalidInput(
                "TpsTransform3d contains non-finite values".to_string(),
            ));
        }
        Ok(())
    }
}

/// Resampling kernel for 2D TPS image warping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum WarpInterpolation {
    /// Sub-pixel bilinear interpolation (recommended for fluorescence / EM intensity planes).
    Bilinear,
    /// Nearest-neighbor lookup (recommended for discrete integer label masks).
    Nearest,
}

fn normalize_points_2d(points: &[[f64; 2]]) -> EngineResult<([f64; 2], f64, Vec<[f64; 2]>)> {
    let n = points.len();
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(EngineError::InvalidInput(
                "2D landmark contains non-finite coordinate".to_string(),
            ));
        }
        sx.add(p[0]);
        sy.add(p[1]);
    }
    let cx = sx.total() / (n as f64);
    let cy = sy.total() / (n as f64);

    let mut sum_sq = NeumaierSum::new();
    for p in points {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        sum_sq.add(dx * dx + dy * dy);
    }
    let scale = det_sqrt(sum_sq.total() / (n as f64));
    if !scale.is_finite() || scale <= PIVOT_EPS {
        return Err(EngineError::InvalidInput(
            "2D source landmarks are degenerate (all points coincident)".to_string(),
        ));
    }

    let norm = points
        .iter()
        .map(|p| [(p[0] - cx) / scale, (p[1] - cy) / scale])
        .collect();
    Ok(([cx, cy], scale, norm))
}

fn normalize_points_3d(points: &[[f64; 3]]) -> EngineResult<([f64; 3], f64, Vec<[f64; 3]>)> {
    let n = points.len();
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    let mut sz = NeumaierSum::new();
    for p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(EngineError::InvalidInput(
                "3D landmark contains non-finite coordinate".to_string(),
            ));
        }
        sx.add(p[0]);
        sy.add(p[1]);
        sz.add(p[2]);
    }
    let cx = sx.total() / (n as f64);
    let cy = sy.total() / (n as f64);
    let cz = sz.total() / (n as f64);

    let mut sum_sq = NeumaierSum::new();
    for p in points {
        let dx = p[0] - cx;
        let dy = p[1] - cy;
        let dz = p[2] - cz;
        sum_sq.add(dx * dx + dy * dy + dz * dz);
    }
    let scale = det_sqrt(sum_sq.total() / (n as f64));
    if !scale.is_finite() || scale <= PIVOT_EPS {
        return Err(EngineError::InvalidInput(
            "3D source landmarks are degenerate (all points coincident)".to_string(),
        ));
    }

    let norm = points
        .iter()
        .map(|p| {
            [
                (p[0] - cx) / scale,
                (p[1] - cy) / scale,
                (p[2] - cz) / scale,
            ]
        })
        .collect();
    Ok(([cx, cy, cz], scale, norm))
}

fn build_tps_matrix_2d(norm_src: &[[f64; 2]], regularization: f64) -> EngineResult<Vec<f64>> {
    let n = norm_src.len();
    let m = n + 3;
    let mut a = vec![0.0_f64; m * m];

    for i in 0..n {
        // 2D kernel U(r) = r^2 ln(r) is conditionally positive definite on ker(P^T),
        // so smoothing regularization adds +lambda on the diagonal.
        a[i * m + i] = regularization;
        for j in (i + 1)..n {
            let r = det_hypot(
                norm_src[i][0] - norm_src[j][0],
                norm_src[i][1] - norm_src[j][1],
            );
            if regularization == 0.0 && r <= PIVOT_EPS {
                return Err(EngineError::InvalidInput(format!(
                    "duplicate 2D source landmarks at indices {} and {} with zero regularization",
                    i, j
                )));
            }
            let u = tps_kernel_2d(r);
            a[i * m + j] = u;
            a[j * m + i] = u;
        }
        a[i * m + n] = 1.0;
        a[i * m + n + 1] = norm_src[i][0];
        a[i * m + n + 2] = norm_src[i][1];

        a[n * m + i] = 1.0;
        a[(n + 1) * m + i] = norm_src[i][0];
        a[(n + 2) * m + i] = norm_src[i][1];
    }

    Ok(a)
}

fn build_tps_matrix_3d(norm_src: &[[f64; 3]], regularization: f64) -> EngineResult<Vec<f64>> {
    let n = norm_src.len();
    let m = n + 4;
    let mut a = vec![0.0_f64; m * m];

    for i in 0..n {
        // 3D kernel U(r) = +|r| satisfies Delta^2(|r|) = -8*pi*delta(r), so K is conditionally
        // negative definite on ker(P^T). Regularized smoothing therefore places -lambda on the
        // diagonal so (K - lambda*I) stays strictly nonsingular for all lambda >= 0 and smoothly
        // reduces bending energy toward the affine fit as lambda -> +infinity.
        a[i * m + i] = -regularization;
        for j in (i + 1)..n {
            let dx = norm_src[i][0] - norm_src[j][0];
            let dy = norm_src[i][1] - norm_src[j][1];
            let dz = norm_src[i][2] - norm_src[j][2];
            let r = det_sqrt(dx * dx + dy * dy + dz * dz);
            if regularization == 0.0 && r <= PIVOT_EPS {
                return Err(EngineError::InvalidInput(format!(
                    "duplicate 3D source landmarks at indices {} and {} with zero regularization",
                    i, j
                )));
            }
            let u = tps_kernel_3d(r);
            a[i * m + j] = u;
            a[j * m + i] = u;
        }
        a[i * m + n] = 1.0;
        a[i * m + n + 1] = norm_src[i][0];
        a[i * m + n + 2] = norm_src[i][1];
        a[i * m + n + 3] = norm_src[i][2];

        a[n * m + i] = 1.0;
        a[(n + 1) * m + i] = norm_src[i][0];
        a[(n + 2) * m + i] = norm_src[i][1];
        a[(n + 3) * m + i] = norm_src[i][2];
    }

    Ok(a)
}

#[inline]
fn eval_tps_2d_unchecked(tps: &TpsTransform2d, pt: [f64; 2]) -> [f64; 2] {
    let nx = (pt[0] - tps.center[0]) / tps.scale;
    let ny = (pt[1] - tps.center[1]) / tps.scale;

    let mut sum_x = NeumaierSum::new();
    let mut sum_y = NeumaierSum::new();
    sum_x.add(tps.affine_x[0]);
    sum_x.add(tps.affine_x[1] * nx);
    sum_x.add(tps.affine_x[2] * ny);

    sum_y.add(tps.affine_y[0]);
    sum_y.add(tps.affine_y[1] * nx);
    sum_y.add(tps.affine_y[2] * ny);

    let inv_scale = 1.0 / tps.scale;
    for (i, cp) in tps.control_points.iter().enumerate() {
        let cnx = (cp[0] - tps.center[0]) * inv_scale;
        let cny = (cp[1] - tps.center[1]) * inv_scale;
        let r = det_hypot(nx - cnx, ny - cny);
        let u = tps_kernel_2d(r);
        sum_x.add(tps.weights_x[i] * u);
        sum_y.add(tps.weights_y[i] * u);
    }

    [sum_x.total(), sum_y.total()]
}

#[inline]
fn eval_tps_3d_unchecked(tps: &TpsTransform3d, pt: [f64; 3]) -> [f64; 3] {
    let inv_scale = 1.0 / tps.scale;
    let nx = (pt[0] - tps.center[0]) * inv_scale;
    let ny = (pt[1] - tps.center[1]) * inv_scale;
    let nz = (pt[2] - tps.center[2]) * inv_scale;

    let mut sum_x = NeumaierSum::new();
    let mut sum_y = NeumaierSum::new();
    let mut sum_z = NeumaierSum::new();

    sum_x.add(tps.affine_x[0]);
    sum_x.add(tps.affine_x[1] * nx);
    sum_x.add(tps.affine_x[2] * ny);
    sum_x.add(tps.affine_x[3] * nz);

    sum_y.add(tps.affine_y[0]);
    sum_y.add(tps.affine_y[1] * nx);
    sum_y.add(tps.affine_y[2] * ny);
    sum_y.add(tps.affine_y[3] * nz);

    sum_z.add(tps.affine_z[0]);
    sum_z.add(tps.affine_z[1] * nx);
    sum_z.add(tps.affine_z[2] * ny);
    sum_z.add(tps.affine_z[3] * nz);

    for (i, cp) in tps.control_points.iter().enumerate() {
        let dx = nx - (cp[0] - tps.center[0]) * inv_scale;
        let dy = ny - (cp[1] - tps.center[1]) * inv_scale;
        let dz = nz - (cp[2] - tps.center[2]) * inv_scale;
        let r = det_sqrt(dx * dx + dy * dy + dz * dz);
        let u = tps_kernel_3d(r);
        sum_x.add(tps.weights_x[i] * u);
        sum_y.add(tps.weights_y[i] * u);
        sum_z.add(tps.weights_z[i] * u);
    }

    [sum_x.total(), sum_y.total(), sum_z.total()]
}

/// Fit an exact regularized 2D Thin-Plate Spline (`U(r) = r^2 ln(r)`) mapping `src_points` to
/// `dst_points` (e.g. fluorescence fiducials <-> TEM/SEM landmarks).
///
/// - Requires `src_points.len() == dst_points.len() >= 3` non-collinear landmarks.
/// - `regularization = 0.0` produces exact interpolation; positive values smoothly trade fit
///   residual for lower bending energy.
pub fn fit_tps_2d(
    src_points: &[[f64; 2]],
    dst_points: &[[f64; 2]],
    regularization: f64,
) -> EngineResult<TpsTransform2d> {
    let n = src_points.len();
    if n != dst_points.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: dst_points.len().to_string(),
        });
    }
    if n < 3 {
        return Err(EngineError::InvalidInput(
            "fit_tps_2d requires at least 3 paired landmarks".to_string(),
        ));
    }
    if n > MAX_TPS_LANDMARKS {
        return Err(EngineError::InvalidInput(format!(
            "fit_tps_2d supports at most {} landmarks, got {}",
            MAX_TPS_LANDMARKS, n
        )));
    }
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(EngineError::InvalidInput(
            "fit_tps_2d regularization must be finite and >= 0".to_string(),
        ));
    }
    for p in dst_points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(EngineError::InvalidInput(
                "2D destination landmark contains non-finite coordinate".to_string(),
            ));
        }
    }

    let (center, scale, norm_src) = normalize_points_2d(src_points)?;
    let mut a = build_tps_matrix_2d(&norm_src, regularization)?;
    let m = n + 3;
    let mut b = vec![0.0_f64; m * 2];
    for i in 0..n {
        b[i * 2] = dst_points[i][0];
        b[i * 2 + 1] = dst_points[i][1];
    }

    let sol = solve_linear_system_pivoted(&mut a, &mut b, m, 2)?;
    let mut weights_x = Vec::with_capacity(n);
    let mut weights_y = Vec::with_capacity(n);
    for i in 0..n {
        weights_x.push(sol[i * 2]);
        weights_y.push(sol[i * 2 + 1]);
    }
    let affine_x = [sol[n * 2], sol[(n + 1) * 2], sol[(n + 2) * 2]];
    let affine_y = [sol[n * 2 + 1], sol[(n + 1) * 2 + 1], sol[(n + 2) * 2 + 1]];

    // Compute normalized bending energy: w_x^T K_0 w_x + w_y^T K_0 w_y (>= 0).
    let mut energy = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let r = det_hypot(
                norm_src[i][0] - norm_src[j][0],
                norm_src[i][1] - norm_src[j][1],
            );
            let u = tps_kernel_2d(r);
            energy.add(2.0 * u * (weights_x[i] * weights_x[j] + weights_y[i] * weights_y[j]));
        }
    }
    let bending_energy = energy.total().max(0.0);

    let mut tps = TpsTransform2d {
        control_points: src_points.to_vec(),
        center,
        scale,
        weights_x,
        weights_y,
        affine_x,
        affine_y,
        regularization,
        bending_energy,
        fit_rmse: 0.0,
        max_fit_error: 0.0,
    };

    let mut sq_err = NeumaierSum::new();
    let mut max_err = 0.0_f64;
    for i in 0..n {
        let pred = eval_tps_2d_unchecked(&tps, src_points[i]);
        let err = det_hypot(pred[0] - dst_points[i][0], pred[1] - dst_points[i][1]);
        sq_err.add(err * err);
        if err > max_err {
            max_err = err;
        }
    }
    tps.fit_rmse = det_sqrt(sq_err.total() / (n as f64));
    tps.max_fit_error = max_err;

    Ok(tps)
}

/// Fit an exact regularized 3D Thin-Plate Spline (`U(r) = |r|`) mapping 3D `src_points` to
/// `dst_points` (e.g. 3D confocal/light-sheet fiducials <-> FIB-SEM/SBF-SEM landmarks).
///
/// - Requires `src_points.len() == dst_points.len() >= 4` non-coplanar landmarks.
/// - `regularization = 0.0` produces exact interpolation; positive values smoothly shrink
///   bending energy toward the best 3D affine mapping.
pub fn fit_tps_3d(
    src_points: &[[f64; 3]],
    dst_points: &[[f64; 3]],
    regularization: f64,
) -> EngineResult<TpsTransform3d> {
    let n = src_points.len();
    if n != dst_points.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: dst_points.len().to_string(),
        });
    }
    if n < 4 {
        return Err(EngineError::InvalidInput(
            "fit_tps_3d requires at least 4 paired landmarks".to_string(),
        ));
    }
    if n > MAX_TPS_LANDMARKS {
        return Err(EngineError::InvalidInput(format!(
            "fit_tps_3d supports at most {} landmarks, got {}",
            MAX_TPS_LANDMARKS, n
        )));
    }
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(EngineError::InvalidInput(
            "fit_tps_3d regularization must be finite and >= 0".to_string(),
        ));
    }
    for p in dst_points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(EngineError::InvalidInput(
                "3D destination landmark contains non-finite coordinate".to_string(),
            ));
        }
    }

    let (center, scale, norm_src) = normalize_points_3d(src_points)?;
    let mut a = build_tps_matrix_3d(&norm_src, regularization)?;
    let m = n + 4;
    let mut b = vec![0.0_f64; m * 3];
    for i in 0..n {
        b[i * 3] = dst_points[i][0];
        b[i * 3 + 1] = dst_points[i][1];
        b[i * 3 + 2] = dst_points[i][2];
    }

    let sol = solve_linear_system_pivoted(&mut a, &mut b, m, 3)?;
    let mut weights_x = Vec::with_capacity(n);
    let mut weights_y = Vec::with_capacity(n);
    let mut weights_z = Vec::with_capacity(n);
    for i in 0..n {
        weights_x.push(sol[i * 3]);
        weights_y.push(sol[i * 3 + 1]);
        weights_z.push(sol[i * 3 + 2]);
    }
    let affine_x = [
        sol[n * 3],
        sol[(n + 1) * 3],
        sol[(n + 2) * 3],
        sol[(n + 3) * 3],
    ];
    let affine_y = [
        sol[n * 3 + 1],
        sol[(n + 1) * 3 + 1],
        sol[(n + 2) * 3 + 1],
        sol[(n + 3) * 3 + 1],
    ];
    let affine_z = [
        sol[n * 3 + 2],
        sol[(n + 1) * 3 + 2],
        sol[(n + 2) * 3 + 2],
        sol[(n + 3) * 3 + 2],
    ];

    // 3D biharmonic bending energy is -(w^T K_0 w) >= 0 for U(r) = +|r|.
    let mut neg_energy = NeumaierSum::new();
    for i in 0..n {
        for j in (i + 1)..n {
            let dx = norm_src[i][0] - norm_src[j][0];
            let dy = norm_src[i][1] - norm_src[j][1];
            let dz = norm_src[i][2] - norm_src[j][2];
            let u = tps_kernel_3d(det_sqrt(dx * dx + dy * dy + dz * dz));
            neg_energy.add(
                2.0 * u
                    * (weights_x[i] * weights_x[j]
                        + weights_y[i] * weights_y[j]
                        + weights_z[i] * weights_z[j]),
            );
        }
    }
    let bending_energy = (-neg_energy.total()).max(0.0);

    let mut tps = TpsTransform3d {
        control_points: src_points.to_vec(),
        center,
        scale,
        weights_x,
        weights_y,
        weights_z,
        affine_x,
        affine_y,
        affine_z,
        regularization,
        bending_energy,
        fit_rmse: 0.0,
        max_fit_error: 0.0,
    };

    let mut sq_err = NeumaierSum::new();
    let mut max_err = 0.0_f64;
    for i in 0..n {
        let pred = eval_tps_3d_unchecked(&tps, src_points[i]);
        let dx = pred[0] - dst_points[i][0];
        let dy = pred[1] - dst_points[i][1];
        let dz = pred[2] - dst_points[i][2];
        let err = det_sqrt(dx * dx + dy * dy + dz * dz);
        sq_err.add(err * err);
        if err > max_err {
            max_err = err;
        }
    }
    tps.fit_rmse = det_sqrt(sq_err.total() / (n as f64));
    tps.max_fit_error = max_err;

    Ok(tps)
}

/// Evaluate a fitted 2D TPS transform at a single `[x, y]` coordinate.
pub fn warp_point_tps_2d(tps: &TpsTransform2d, point: [f64; 2]) -> EngineResult<[f64; 2]> {
    tps.validate()?;
    if !point[0].is_finite() || !point[1].is_finite() {
        return Err(EngineError::InvalidInput(
            "warp_point_tps_2d point contains non-finite coordinate".to_string(),
        ));
    }
    Ok(eval_tps_2d_unchecked(tps, point))
}

/// Evaluate a fitted 2D TPS transform across a batch of `[x, y]` coordinates.
pub fn warp_points_tps_2d(
    tps: &TpsTransform2d,
    points: &[[f64; 2]],
) -> EngineResult<Vec<[f64; 2]>> {
    tps.validate()?;
    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(EngineError::InvalidInput(
                "warp_points_tps_2d contains non-finite coordinate".to_string(),
            ));
        }
        out.push(eval_tps_2d_unchecked(tps, p));
    }
    Ok(out)
}

/// Evaluate a fitted 3D TPS transform at a single `[x, y, z]` coordinate.
pub fn warp_point_tps_3d(tps: &TpsTransform3d, point: [f64; 3]) -> EngineResult<[f64; 3]> {
    tps.validate()?;
    if !point[0].is_finite() || !point[1].is_finite() || !point[2].is_finite() {
        return Err(EngineError::InvalidInput(
            "warp_point_tps_3d point contains non-finite coordinate".to_string(),
        ));
    }
    Ok(eval_tps_3d_unchecked(tps, point))
}

/// Evaluate a fitted 3D TPS transform across a batch of `[x, y, z]` coordinates.
pub fn warp_points_tps_3d(
    tps: &TpsTransform3d,
    points: &[[f64; 3]],
) -> EngineResult<Vec<[f64; 3]>> {
    tps.validate()?;
    let mut out = Vec::with_capacity(points.len());
    for &p in points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(EngineError::InvalidInput(
                "warp_points_tps_3d contains non-finite coordinate".to_string(),
            ));
        }
        out.push(eval_tps_3d_unchecked(tps, p));
    }
    Ok(out)
}

#[inline]
fn sample_image_bilinear(img: &[f64], w: usize, h: usize, x: f64, y: f64, fill_value: f64) -> f64 {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x > (w - 1) as f64
        || y > (h - 1) as f64
    {
        return fill_value;
    }
    let x0 = det_floor(x) as usize;
    let y0 = det_floor(y) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - (x0 as f64);
    let fy = y - (y0 as f64);
    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

#[inline]
fn sample_image_nearest(img: &[f64], w: usize, h: usize, x: f64, y: f64, fill_value: f64) -> f64 {
    if !x.is_finite() || !y.is_finite() {
        return fill_value;
    }
    let ix = det_round(x);
    let iy = det_round(y);
    if ix < 0.0 || iy < 0.0 || ix > (w - 1) as f64 || iy > (h - 1) as f64 {
        return fill_value;
    }
    img[(iy as usize) * w + (ix as usize)]
}

/// Warp a 2D image (`src_width x src_height`) onto an output canvas (`out_width x out_height`)
/// via hole-free pull resampling using `target_to_source_tps`.
///
/// `target_to_source_tps` maps each output pixel `[x_out, y_out]` to its corresponding source
/// coordinate `[x_src, y_src]` (fitted via `fit_tps_2d(&target_landmarks, &source_landmarks, reg)`).
#[allow(clippy::too_many_arguments)]
pub fn warp_image_tps_2d(
    src_image: &[f64],
    src_width: usize,
    src_height: usize,
    out_width: usize,
    out_height: usize,
    target_to_source_tps: &TpsTransform2d,
    interpolation: WarpInterpolation,
    fill_value: f64,
) -> EngineResult<Vec<f64>> {
    target_to_source_tps.validate()?;
    if src_width == 0 || src_height == 0 || out_width == 0 || out_height == 0 {
        return Err(EngineError::InvalidInput(
            "warp_image_tps_2d requires non-zero source and output dimensions".to_string(),
        ));
    }
    let src_len = src_width
        .checked_mul(src_height)
        .ok_or_else(|| EngineError::InvalidInput("source dimensions overflow".to_string()))?;
    let out_len = out_width
        .checked_mul(out_height)
        .ok_or_else(|| EngineError::InvalidInput("output dimensions overflow".to_string()))?;
    if src_len > MAX_CLEM_PIXELS || out_len > MAX_CLEM_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "warp_image_tps_2d image exceeds {} pixel limit",
            MAX_CLEM_PIXELS
        )));
    }
    if src_image.len() != src_len {
        return Err(EngineError::DimensionMismatch {
            expected: src_len.to_string(),
            actual: src_image.len().to_string(),
        });
    }
    if !fill_value.is_finite() {
        return Err(EngineError::InvalidInput(
            "warp_image_tps_2d fill_value must be finite".to_string(),
        ));
    }

    // Precompute normalized control points once outside the pixel loop.
    let inv_scale = 1.0 / target_to_source_tps.scale;
    let cx = target_to_source_tps.center[0];
    let cy = target_to_source_tps.center[1];
    let norm_cps: Vec<[f64; 2]> = target_to_source_tps
        .control_points
        .iter()
        .map(|p| [(p[0] - cx) * inv_scale, (p[1] - cy) * inv_scale])
        .collect();
    let wx = &target_to_source_tps.weights_x;
    let wy = &target_to_source_tps.weights_y;
    let ax = target_to_source_tps.affine_x;
    let ay = target_to_source_tps.affine_y;

    let mut out = vec![fill_value; out_len];
    for y in 0..out_height {
        let ny = (y as f64 - cy) * inv_scale;
        let row_offset = y * out_width;
        for x in 0..out_width {
            let nx = (x as f64 - cx) * inv_scale;
            let mut sx_acc = NeumaierSum::new();
            let mut sy_acc = NeumaierSum::new();
            sx_acc.add(ax[0]);
            sx_acc.add(ax[1] * nx);
            sx_acc.add(ax[2] * ny);
            sy_acc.add(ay[0]);
            sy_acc.add(ay[1] * nx);
            sy_acc.add(ay[2] * ny);

            for (i, cp) in norm_cps.iter().enumerate() {
                let u = tps_kernel_2d(det_hypot(nx - cp[0], ny - cp[1]));
                sx_acc.add(wx[i] * u);
                sy_acc.add(wy[i] * u);
            }

            let sx = sx_acc.total();
            let sy = sy_acc.total();
            out[row_offset + x] = match interpolation {
                WarpInterpolation::Bilinear => {
                    sample_image_bilinear(src_image, src_width, src_height, sx, sy, fill_value)
                }
                WarpInterpolation::Nearest => {
                    sample_image_nearest(src_image, src_width, src_height, sx, sy, fill_value)
                }
            };
        }
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// LOOCV Registration Error Ellipses & Predicted TRE Maps (2D & 3D)
// ---------------------------------------------------------------------------

/// 2D registration uncertainty error ellipse derived from a `2 x 2` covariance matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ErrorEllipse2d {
    /// 95% confidence ellipse semi-major axis (`sqrt(chi2_{2, 0.95} * lambda_1)`).
    pub semi_major_95: f64,
    /// 95% confidence ellipse semi-minor axis (`sqrt(chi2_{2, 0.95} * lambda_2)`).
    pub semi_minor_95: f64,
    /// 1-sigma principal standard deviation along the major axis.
    pub sigma_major: f64,
    /// 1-sigma principal standard deviation along the minor axis.
    pub sigma_minor: f64,
    /// Orientation angle of the major axis in radians (CCW from `+x`).
    pub angle_rad: f64,
}

impl ErrorEllipse2d {
    fn from_covariance(s_xx: f64, s_xy: f64, s_yy: f64) -> Self {
        let half_trace = 0.5 * (s_xx + s_yy);
        let half_diff = 0.5 * (s_xx - s_yy);
        let disc = det_hypot(half_diff, s_xy);
        let lambda1 = (half_trace + disc).max(0.0);
        let lambda2 = (half_trace - disc).max(0.0);
        let sigma_major = det_sqrt(lambda1);
        let sigma_minor = det_sqrt(lambda2);
        let angle_rad = if disc <= 1e-18 {
            0.0
        } else {
            0.5 * det_atan2(2.0 * s_xy, s_xx - s_yy)
        };
        Self {
            semi_major_95: CHI2_2D_95_SCALE * sigma_major,
            semi_minor_95: CHI2_2D_95_SCALE * sigma_minor,
            sigma_major,
            sigma_minor,
            angle_rad,
        }
    }

    fn scaled(&self, factor: f64) -> Self {
        Self {
            semi_major_95: self.semi_major_95 * factor,
            semi_minor_95: self.semi_minor_95 * factor,
            sigma_major: self.sigma_major * factor,
            sigma_minor: self.sigma_minor * factor,
            angle_rad: self.angle_rad,
        }
    }
}

/// 3D registration uncertainty ellipsoid principal radii derived from a `3 x 3` covariance matrix.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ErrorEllipsoid3d {
    /// 95% confidence ellipsoid principal semi-axes sorted descending (`[a, b, c]`).
    pub semi_axes_95: [f64; 3],
    /// 1-sigma principal standard deviations sorted descending.
    pub sigmas: [f64; 3],
}

fn symmetric_3x3_eigenvalues_desc(mut m: [[f64; 3]; 3]) -> [f64; 3] {
    for _ in 0..50 {
        let mut p = 0usize;
        let mut q = 1usize;
        let mut max_off = det_fabs(m[0][1]);
        if det_fabs(m[0][2]) > max_off {
            max_off = det_fabs(m[0][2]);
            p = 0;
            q = 2;
        }
        if det_fabs(m[1][2]) > max_off {
            max_off = det_fabs(m[1][2]);
            p = 1;
            q = 2;
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = m[p][p];
        let aqq = m[q][q];
        let apq = m[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + det_sqrt(1.0 + tau * tau))
        } else {
            -1.0 / (-tau + det_sqrt(1.0 + tau * tau))
        };
        let c = 1.0 / det_sqrt(1.0 + t * t);
        let s = t * c;

        m[p][p] = app - t * apq;
        m[q][q] = aqq + t * apq;
        m[p][q] = 0.0;
        m[q][p] = 0.0;

        let r = 3 - p - q;
        let arp = m[r][p];
        let arq = m[r][q];
        m[r][p] = c * arp - s * arq;
        m[p][r] = m[r][p];
        m[r][q] = s * arp + c * arq;
        m[q][r] = m[r][q];
    }

    let mut ev = [m[0][0].max(0.0), m[1][1].max(0.0), m[2][2].max(0.0)];
    if ev[0] < ev[1] {
        ev.swap(0, 1);
    }
    if ev[1] < ev[2] {
        ev.swap(1, 2);
    }
    if ev[0] < ev[1] {
        ev.swap(0, 1);
    }
    ev
}

impl ErrorEllipsoid3d {
    fn from_covariance(cov: [[f64; 3]; 3]) -> Self {
        let ev = symmetric_3x3_eigenvalues_desc(cov);
        let sigmas = [det_sqrt(ev[0]), det_sqrt(ev[1]), det_sqrt(ev[2])];
        let semi_axes_95 = [
            CHI2_3D_95_SCALE * sigmas[0],
            CHI2_3D_95_SCALE * sigmas[1],
            CHI2_3D_95_SCALE * sigmas[2],
        ];
        Self {
            semi_axes_95,
            sigmas,
        }
    }

    fn scaled(&self, factor: f64) -> Self {
        Self {
            semi_axes_95: [
                self.semi_axes_95[0] * factor,
                self.semi_axes_95[1] * factor,
                self.semi_axes_95[2] * factor,
            ],
            sigmas: [
                self.sigmas[0] * factor,
                self.sigmas[1] * factor,
                self.sigmas[2] * factor,
            ],
        }
    }
}

/// Exact leave-one-out residual metrics for a single 2D CLEM fiducial landmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemLandmarkLoocv2d {
    pub index: usize,
    pub src_point: [f64; 2],
    pub dst_point: [f64; 2],
    pub predicted_point: [f64; 2],
    /// Signed LOO residual vector (`predicted - dst`) in coordinate units.
    pub residual_units: [f64; 2],
    /// Signed LOO residual vector in micrometers.
    pub residual_um: [f64; 2],
    /// Signed LOO residual vector in nanometers.
    pub residual_nm: [f64; 2],
    /// Euclidean LOO error magnitude in coordinate units.
    pub error_units: f64,
    /// Euclidean LOO error magnitude in micrometers.
    pub error_um: f64,
    /// Euclidean LOO error magnitude in nanometers.
    pub error_nm: f64,
    /// Squared Euclidean norm of the LOO TPS weight vector `||c^{(-i)}(p_i)||^2`.
    pub loo_leverage_norm_sq: f64,
}

/// Predicted Target Registration Error (TRE) and 95% error ellipse at a 2D query coordinate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemQueryUncertainty2d {
    pub query_point: [f64; 2],
    /// Squared norm of TPS influence weights `||c(x_*)||^2` (grows outside the landmark hull).
    pub leverage_norm_sq: f64,
    /// Predicted RMS Target Registration Error in coordinate units.
    pub predicted_tre_units: f64,
    /// Predicted RMS Target Registration Error in micrometers.
    pub predicted_tre_um: f64,
    /// Predicted RMS Target Registration Error in nanometers.
    pub predicted_tre_nm: f64,
    pub error_ellipse_units: ErrorEllipse2d,
    pub error_ellipse_um: ErrorEllipse2d,
    pub error_ellipse_nm: ErrorEllipse2d,
}

/// Grid specification for generating a 2D spatial CLEM TRE uncertainty map.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SpatialErrorMapSpec {
    pub width: usize,
    pub height: usize,
    pub origin_x: f64,
    pub origin_y: f64,
    pub step_x: f64,
    pub step_y: f64,
}

/// 2D spatial Target Registration Error (TRE) map over a regular grid (in units, µm, and nm).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemSpatialErrorMap {
    pub spec: SpatialErrorMapSpec,
    /// Flattened `height x width` predicted TRE map in coordinate units.
    pub tre_units: Vec<f64>,
    /// Flattened `height x width` predicted TRE map in micrometers.
    pub tre_um: Vec<f64>,
    /// Flattened `height x width` predicted TRE map in nanometers.
    pub tre_nm: Vec<f64>,
    pub min_tre_nm: f64,
    pub max_tre_nm: f64,
    pub mean_tre_nm: f64,
}

/// Complete 2D CLEM Leave-One-Out Cross-Validation (LOOCV) uncertainty & TRE report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemLoocvUncertaintyReport2d {
    pub landmark_count: usize,
    pub regularization: f64,
    pub um_per_unit: f64,
    pub per_landmark: Vec<ClemLandmarkLoocv2d>,
    pub loocv_rmse_units: f64,
    pub loocv_rmse_um: f64,
    pub loocv_rmse_nm: f64,
    pub loocv_mean_nm: f64,
    pub loocv_median_nm: f64,
    pub loocv_max_nm: f64,
    /// De-biased 2x2 Fiducial Localization Error (FLE) covariance `[s_xx, s_xy, s_yy]` in units^2.
    pub fle_covariance_units2: [f64; 3],
    pub fle_rmse_units: f64,
    pub fle_rmse_um: f64,
    pub fle_rmse_nm: f64,
    pub fle_ellipse_um: ErrorEllipse2d,
    pub fle_ellipse_nm: ErrorEllipse2d,
    pub query_predictions: Vec<ClemQueryUncertainty2d>,
    pub spatial_error_map: Option<ClemSpatialErrorMap>,
}

/// Compute exact 2D CLEM Leave-One-Out Cross-Validation (LOOCV) residuals, de-biased
/// Fiducial Localization Error (FLE) ellipses, predicted Target Registration Error (TRE) at
/// arbitrary `query_points`, and an optional 2D spatial TRE error map in µm and nm.
///
/// Requires `src_points.len() == dst_points.len() >= 4` so each leave-one-out fold has at least
/// 3 non-collinear landmarks for 2D TPS fitting.
pub fn compute_clem_loocv_uncertainty(
    src_points: &[[f64; 2]],
    dst_points: &[[f64; 2]],
    regularization: f64,
    um_per_unit: f64,
    query_points: &[[f64; 2]],
    error_map_spec: Option<&SpatialErrorMapSpec>,
) -> EngineResult<ClemLoocvUncertaintyReport2d> {
    let n = src_points.len();
    if n != dst_points.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: dst_points.len().to_string(),
        });
    }
    if n < 4 {
        return Err(EngineError::InvalidInput(
            "compute_clem_loocv_uncertainty requires at least 4 paired 2D landmarks".to_string(),
        ));
    }
    if n > MAX_LOOCV_LANDMARKS {
        return Err(EngineError::InvalidInput(format!(
            "compute_clem_loocv_uncertainty supports at most {} landmarks, got {}",
            MAX_LOOCV_LANDMARKS, n
        )));
    }
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(EngineError::InvalidInput(
            "regularization must be finite and >= 0".to_string(),
        ));
    }
    if !um_per_unit.is_finite() || um_per_unit <= 0.0 {
        return Err(EngineError::InvalidInput(
            "um_per_unit must be finite and > 0".to_string(),
        ));
    }
    for p in dst_points {
        if !p[0].is_finite() || !p[1].is_finite() {
            return Err(EngineError::InvalidInput(
                "2D destination landmark contains non-finite coordinate".to_string(),
            ));
        }
    }
    for q in query_points {
        if !q[0].is_finite() || !q[1].is_finite() {
            return Err(EngineError::InvalidInput(
                "2D query point contains non-finite coordinate".to_string(),
            ));
        }
    }

    let nm_per_unit = um_per_unit * 1_000.0;

    // Step 1: Exact Leave-One-Out Cross-Validation for every landmark i = 0..n.
    let mut per_landmark = Vec::with_capacity(n);
    let mut loocv_sq_sum = NeumaierSum::new();
    let mut loocv_err_sum_nm = NeumaierSum::new();
    let mut loocv_errors_nm = Vec::with_capacity(n);
    let mut max_err_nm = 0.0_f64;

    let mut fle_xx = NeumaierSum::new();
    let mut fle_xy = NeumaierSum::new();
    let mut fle_yy = NeumaierSum::new();

    let mut sub_src = Vec::with_capacity(n - 1);
    let mut sub_dst = Vec::with_capacity(n - 1);
    let sub_n = n - 1;
    let sub_m = sub_n + 3;

    for leave_out in 0..n {
        sub_src.clear();
        sub_dst.clear();
        for idx in 0..n {
            if idx != leave_out {
                sub_src.push(src_points[idx]);
                sub_dst.push(dst_points[idx]);
            }
        }

        let (sub_center, sub_scale, sub_norm) = normalize_points_2d(&sub_src)?;
        let mut a = build_tps_matrix_2d(&sub_norm, regularization)?;

        // Solve simultaneously for [dst_x, dst_y, v_leave_out] so we obtain both the LOO TPS
        // prediction and the exact LOO leverage vector c^{(-i)}(p_i) in one pivoted elimination.
        let p_norm = [
            (src_points[leave_out][0] - sub_center[0]) / sub_scale,
            (src_points[leave_out][1] - sub_center[1]) / sub_scale,
        ];
        let mut b = vec![0.0_f64; sub_m * 3];
        for j in 0..sub_n {
            b[j * 3] = sub_dst[j][0];
            b[j * 3 + 1] = sub_dst[j][1];
            let r = det_hypot(p_norm[0] - sub_norm[j][0], p_norm[1] - sub_norm[j][1]);
            b[j * 3 + 2] = tps_kernel_2d(r);
        }
        b[sub_n * 3 + 2] = 1.0;
        b[(sub_n + 1) * 3 + 2] = p_norm[0];
        b[(sub_n + 2) * 3 + 2] = p_norm[1];

        let sol = solve_linear_system_pivoted(&mut a, &mut b, sub_m, 3)?;

        // Evaluate prediction using TPS weights/affine (and compute leverage ||c^{(-i)}||^2).
        let mut pred_x = NeumaierSum::new();
        let mut pred_y = NeumaierSum::new();
        pred_x.add(sol[sub_n * 3]);
        pred_x.add(sol[(sub_n + 1) * 3] * p_norm[0]);
        pred_x.add(sol[(sub_n + 2) * 3] * p_norm[1]);
        pred_y.add(sol[sub_n * 3 + 1]);
        pred_y.add(sol[(sub_n + 1) * 3 + 1] * p_norm[0]);
        pred_y.add(sol[(sub_n + 2) * 3 + 1] * p_norm[1]);

        let mut lev_sq = NeumaierSum::new();
        for j in 0..sub_n {
            let r = det_hypot(p_norm[0] - sub_norm[j][0], p_norm[1] - sub_norm[j][1]);
            let u = tps_kernel_2d(r);
            pred_x.add(sol[j * 3] * u);
            pred_y.add(sol[j * 3 + 1] * u);
            let cj = sol[j * 3 + 2];
            lev_sq.add(cj * cj);
        }

        let predicted = [pred_x.total(), pred_y.total()];
        let rx = predicted[0] - dst_points[leave_out][0];
        let ry = predicted[1] - dst_points[leave_out][1];
        let err_u = det_hypot(rx, ry);
        let err_um = err_u * um_per_unit;
        let err_nm = err_u * nm_per_unit;
        let loo_lev = lev_sq.total().max(0.0);

        loocv_sq_sum.add(err_u * err_u);
        loocv_err_sum_nm.add(err_nm);
        loocv_errors_nm.push(err_nm);
        if err_nm > max_err_nm {
            max_err_nm = err_nm;
        }

        // De-bias LOO residual outer product by E[||e_i||^2] = (1 + ||c^{(-i)}(p_i)||^2) * FLE.
        let denom = 1.0 + loo_lev;
        fle_xx.add((rx * rx) / denom);
        fle_xy.add((rx * ry) / denom);
        fle_yy.add((ry * ry) / denom);

        per_landmark.push(ClemLandmarkLoocv2d {
            index: leave_out,
            src_point: src_points[leave_out],
            dst_point: dst_points[leave_out],
            predicted_point: predicted,
            residual_units: [rx, ry],
            residual_um: [rx * um_per_unit, ry * um_per_unit],
            residual_nm: [rx * nm_per_unit, ry * nm_per_unit],
            error_units: err_u,
            error_um: err_um,
            error_nm: err_nm,
            loo_leverage_norm_sq: loo_lev,
        });
    }

    let nf = n as f64;
    let loocv_rmse_units = det_sqrt(loocv_sq_sum.total() / nf);
    let loocv_rmse_um = loocv_rmse_units * um_per_unit;
    let loocv_rmse_nm = loocv_rmse_units * nm_per_unit;
    let loocv_mean_nm = loocv_err_sum_nm.total() / nf;
    let loocv_median_nm = median_f64(&loocv_errors_nm).unwrap_or(0.0);

    let s_xx = (fle_xx.total() / nf).max(0.0);
    let s_xy = fle_xy.total() / nf;
    let s_yy = (fle_yy.total() / nf).max(0.0);
    let fle_rmse_units = det_sqrt((s_xx + s_yy).max(0.0));
    let fle_rmse_um = fle_rmse_units * um_per_unit;
    let fle_rmse_nm = fle_rmse_units * nm_per_unit;
    let fle_ellipse_units = ErrorEllipse2d::from_covariance(s_xx, s_xy, s_yy);
    let fle_ellipse_um = fle_ellipse_units.scaled(um_per_unit);
    let fle_ellipse_nm = fle_ellipse_units.scaled(nm_per_unit);

    // Step 2: Invert the full TPS system A once to form the leverage Gram matrix G = M^T M,
    // where M = A^{-1}[0..n, 0..m]. Then for any query x_*, ||c(x_*)||^2 = v(x_*)^T G v(x_*).
    let (full_center, full_scale, full_norm) = normalize_points_2d(src_points)?;
    let mut full_a = build_tps_matrix_2d(&full_norm, regularization)?;
    let m = n + 3;
    let mut ident = vec![0.0_f64; m * m];
    for i in 0..m {
        ident[i * m + i] = 1.0;
    }
    let a_inv = solve_linear_system_pivoted(&mut full_a, &mut ident, m, m)?;

    // Build symmetric m x m Gram matrix G[r, c] = sum_{k=0..n} a_inv[k, r] * a_inv[k, c].
    let mut gram = vec![0.0_f64; m * m];
    for r in 0..m {
        for c in r..m {
            let mut acc = NeumaierSum::new();
            for k in 0..n {
                acc.add(a_inv[k * m + r] * a_inv[k * m + c]);
            }
            let v = acc.total();
            gram[r * m + c] = v;
            gram[c * m + r] = v;
        }
    }

    let inv_full_scale = 1.0 / full_scale;
    let mut v_buf = vec![0.0_f64; m];
    let eval_leverage_sq = |pt: [f64; 2], v: &mut [f64]| -> f64 {
        let nx = (pt[0] - full_center[0]) * inv_full_scale;
        let ny = (pt[1] - full_center[1]) * inv_full_scale;
        for j in 0..n {
            v[j] = tps_kernel_2d(det_hypot(nx - full_norm[j][0], ny - full_norm[j][1]));
        }
        v[n] = 1.0;
        v[n + 1] = nx;
        v[n + 2] = ny;

        let mut quad = NeumaierSum::new();
        for r in 0..m {
            let vr = v[r];
            let mut row_dot = NeumaierSum::new();
            let row_off = r * m;
            for c in 0..m {
                row_dot.add(gram[row_off + c] * v[c]);
            }
            quad.add(vr * row_dot.total());
        }
        quad.total().max(0.0)
    };

    // Step 3: Evaluate predicted TRE & 95% error ellipses at arbitrary query points.
    let mut query_predictions = Vec::with_capacity(query_points.len());
    for &qp in query_points {
        let lev_sq = eval_leverage_sq(qp, &mut v_buf);
        let lev = det_sqrt(lev_sq);
        let tre_units = lev * fle_rmse_units;
        let ellipse_units = fle_ellipse_units.scaled(lev);
        query_predictions.push(ClemQueryUncertainty2d {
            query_point: qp,
            leverage_norm_sq: lev_sq,
            predicted_tre_units: tre_units,
            predicted_tre_um: tre_units * um_per_unit,
            predicted_tre_nm: tre_units * nm_per_unit,
            error_ellipse_units: ellipse_units,
            error_ellipse_um: ellipse_units.scaled(um_per_unit),
            error_ellipse_nm: ellipse_units.scaled(nm_per_unit),
        });
    }

    // Step 4: Optional 2D spatial TRE error map.
    let spatial_error_map = if let Some(spec) = error_map_spec {
        if spec.width == 0 || spec.height == 0 {
            return Err(EngineError::InvalidInput(
                "SpatialErrorMapSpec requires non-zero width and height".to_string(),
            ));
        }
        if !spec.origin_x.is_finite()
            || !spec.origin_y.is_finite()
            || !spec.step_x.is_finite()
            || !spec.step_y.is_finite()
            || spec.step_x <= 0.0
            || spec.step_y <= 0.0
        {
            return Err(EngineError::InvalidInput(
                "SpatialErrorMapSpec origin must be finite and steps must be finite > 0"
                    .to_string(),
            ));
        }
        let map_len = spec.width.checked_mul(spec.height).ok_or_else(|| {
            EngineError::InvalidInput("SpatialErrorMapSpec dimensions overflow".to_string())
        })?;
        if map_len > MAX_CLEM_PIXELS {
            return Err(EngineError::InvalidInput(format!(
                "SpatialErrorMapSpec exceeds {} pixel limit",
                MAX_CLEM_PIXELS
            )));
        }

        let mut tre_units = vec![0.0_f64; map_len];
        let mut tre_um = vec![0.0_f64; map_len];
        let mut tre_nm = vec![0.0_f64; map_len];
        let mut min_nm = f64::INFINITY;
        let mut max_nm = 0.0_f64;
        let mut sum_nm = NeumaierSum::new();

        for gy in 0..spec.height {
            let py = spec.origin_y + (gy as f64) * spec.step_y;
            let row_off = gy * spec.width;
            for gx in 0..spec.width {
                let px = spec.origin_x + (gx as f64) * spec.step_x;
                let lev = det_sqrt(eval_leverage_sq([px, py], &mut v_buf));
                let u = lev * fle_rmse_units;
                let um = u * um_per_unit;
                let nm = u * nm_per_unit;
                tre_units[row_off + gx] = u;
                tre_um[row_off + gx] = um;
                tre_nm[row_off + gx] = nm;
                if nm < min_nm {
                    min_nm = nm;
                }
                if nm > max_nm {
                    max_nm = nm;
                }
                sum_nm.add(nm);
            }
        }

        Some(ClemSpatialErrorMap {
            spec: *spec,
            tre_units,
            tre_um,
            tre_nm,
            min_tre_nm: min_nm,
            max_tre_nm: max_nm,
            mean_tre_nm: sum_nm.total() / (map_len as f64),
        })
    } else {
        None
    };

    Ok(ClemLoocvUncertaintyReport2d {
        landmark_count: n,
        regularization,
        um_per_unit,
        per_landmark,
        loocv_rmse_units,
        loocv_rmse_um,
        loocv_rmse_nm,
        loocv_mean_nm,
        loocv_median_nm,
        loocv_max_nm: max_err_nm,
        fle_covariance_units2: [s_xx, s_xy, s_yy],
        fle_rmse_units,
        fle_rmse_um,
        fle_rmse_nm,
        fle_ellipse_um,
        fle_ellipse_nm,
        query_predictions,
        spatial_error_map,
    })
}

/// Exact leave-one-out residual metrics for a single 3D CLEM fiducial landmark.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemLandmarkLoocv3d {
    pub index: usize,
    pub src_point: [f64; 3],
    pub dst_point: [f64; 3],
    pub predicted_point: [f64; 3],
    pub residual_units: [f64; 3],
    pub residual_um: [f64; 3],
    pub residual_nm: [f64; 3],
    pub error_units: f64,
    pub error_um: f64,
    pub error_nm: f64,
    pub loo_leverage_norm_sq: f64,
}

/// Predicted 3D Target Registration Error (TRE) and 95% confidence ellipsoid at a query point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemQueryUncertainty3d {
    pub query_point: [f64; 3],
    pub leverage_norm_sq: f64,
    pub predicted_tre_units: f64,
    pub predicted_tre_um: f64,
    pub predicted_tre_nm: f64,
    pub error_ellipsoid_um: ErrorEllipsoid3d,
    pub error_ellipsoid_nm: ErrorEllipsoid3d,
}

/// Complete 3D CLEM Leave-One-Out Cross-Validation (LOOCV) uncertainty & TRE report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClemLoocvUncertaintyReport3d {
    pub landmark_count: usize,
    pub regularization: f64,
    pub um_per_unit: f64,
    pub per_landmark: Vec<ClemLandmarkLoocv3d>,
    pub loocv_rmse_units: f64,
    pub loocv_rmse_um: f64,
    pub loocv_rmse_nm: f64,
    pub loocv_max_nm: f64,
    pub fle_rmse_units: f64,
    pub fle_rmse_um: f64,
    pub fle_rmse_nm: f64,
    pub fle_ellipsoid_um: ErrorEllipsoid3d,
    pub fle_ellipsoid_nm: ErrorEllipsoid3d,
    pub query_predictions: Vec<ClemQueryUncertainty3d>,
}

/// Compute exact 3D CLEM Leave-One-Out Cross-Validation (LOOCV) residuals, de-biased
/// 3D Fiducial Localization Error (FLE) ellipsoids, and predicted 3D TRE at `query_points`.
///
/// Requires `src_points.len() == dst_points.len() >= 5` so each leave-one-out fold has at least
/// 4 non-coplanar landmarks for 3D TPS fitting.
pub fn compute_clem_loocv_uncertainty_3d(
    src_points: &[[f64; 3]],
    dst_points: &[[f64; 3]],
    regularization: f64,
    um_per_unit: f64,
    query_points: &[[f64; 3]],
) -> EngineResult<ClemLoocvUncertaintyReport3d> {
    let n = src_points.len();
    if n != dst_points.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: dst_points.len().to_string(),
        });
    }
    if n < 5 {
        return Err(EngineError::InvalidInput(
            "compute_clem_loocv_uncertainty_3d requires at least 5 paired 3D landmarks".to_string(),
        ));
    }
    if n > MAX_LOOCV_LANDMARKS {
        return Err(EngineError::InvalidInput(format!(
            "compute_clem_loocv_uncertainty_3d supports at most {} landmarks, got {}",
            MAX_LOOCV_LANDMARKS, n
        )));
    }
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(EngineError::InvalidInput(
            "regularization must be finite and >= 0".to_string(),
        ));
    }
    if !um_per_unit.is_finite() || um_per_unit <= 0.0 {
        return Err(EngineError::InvalidInput(
            "um_per_unit must be finite and > 0".to_string(),
        ));
    }
    for p in dst_points {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(EngineError::InvalidInput(
                "3D destination landmark contains non-finite coordinate".to_string(),
            ));
        }
    }
    for q in query_points {
        if !q[0].is_finite() || !q[1].is_finite() || !q[2].is_finite() {
            return Err(EngineError::InvalidInput(
                "3D query point contains non-finite coordinate".to_string(),
            ));
        }
    }

    let nm_per_unit = um_per_unit * 1_000.0;
    let mut per_landmark = Vec::with_capacity(n);
    let mut loocv_sq_sum = NeumaierSum::new();
    let mut max_err_nm = 0.0_f64;
    let mut fle_cov_sum = [[NeumaierSum::new(); 3]; 3];

    let sub_n = n - 1;
    let sub_m = sub_n + 4;
    let mut sub_src = Vec::with_capacity(sub_n);
    let mut sub_dst = Vec::with_capacity(sub_n);

    for leave_out in 0..n {
        sub_src.clear();
        sub_dst.clear();
        for idx in 0..n {
            if idx != leave_out {
                sub_src.push(src_points[idx]);
                sub_dst.push(dst_points[idx]);
            }
        }
        let (sub_center, sub_scale, sub_norm) = normalize_points_3d(&sub_src)?;
        let mut a = build_tps_matrix_3d(&sub_norm, regularization)?;
        let p_norm = [
            (src_points[leave_out][0] - sub_center[0]) / sub_scale,
            (src_points[leave_out][1] - sub_center[1]) / sub_scale,
            (src_points[leave_out][2] - sub_center[2]) / sub_scale,
        ];

        // 4 RHS columns: [dst_x, dst_y, dst_z, v_leave_out]
        let mut b = vec![0.0_f64; sub_m * 4];
        for j in 0..sub_n {
            b[j * 4] = sub_dst[j][0];
            b[j * 4 + 1] = sub_dst[j][1];
            b[j * 4 + 2] = sub_dst[j][2];
            let dx = p_norm[0] - sub_norm[j][0];
            let dy = p_norm[1] - sub_norm[j][1];
            let dz = p_norm[2] - sub_norm[j][2];
            b[j * 4 + 3] = tps_kernel_3d(det_sqrt(dx * dx + dy * dy + dz * dz));
        }
        b[sub_n * 4 + 3] = 1.0;
        b[(sub_n + 1) * 4 + 3] = p_norm[0];
        b[(sub_n + 2) * 4 + 3] = p_norm[1];
        b[(sub_n + 3) * 4 + 3] = p_norm[2];

        let sol = solve_linear_system_pivoted(&mut a, &mut b, sub_m, 4)?;
        let mut pred = [NeumaierSum::new(); 3];
        for d in 0..3 {
            pred[d].add(sol[sub_n * 4 + d]);
            pred[d].add(sol[(sub_n + 1) * 4 + d] * p_norm[0]);
            pred[d].add(sol[(sub_n + 2) * 4 + d] * p_norm[1]);
            pred[d].add(sol[(sub_n + 3) * 4 + d] * p_norm[2]);
        }
        let mut lev_sq = NeumaierSum::new();
        for j in 0..sub_n {
            let dx = p_norm[0] - sub_norm[j][0];
            let dy = p_norm[1] - sub_norm[j][1];
            let dz = p_norm[2] - sub_norm[j][2];
            let u = tps_kernel_3d(det_sqrt(dx * dx + dy * dy + dz * dz));
            for d in 0..3 {
                pred[d].add(sol[j * 4 + d] * u);
            }
            let cj = sol[j * 4 + 3];
            lev_sq.add(cj * cj);
        }

        let predicted = [pred[0].total(), pred[1].total(), pred[2].total()];
        let res = [
            predicted[0] - dst_points[leave_out][0],
            predicted[1] - dst_points[leave_out][1],
            predicted[2] - dst_points[leave_out][2],
        ];
        let err_u = det_sqrt(res[0] * res[0] + res[1] * res[1] + res[2] * res[2]);
        let err_um = err_u * um_per_unit;
        let err_nm = err_u * nm_per_unit;
        let loo_lev = lev_sq.total().max(0.0);

        loocv_sq_sum.add(err_u * err_u);
        if err_nm > max_err_nm {
            max_err_nm = err_nm;
        }
        let denom = 1.0 + loo_lev;
        for r in 0..3 {
            for c in 0..3 {
                fle_cov_sum[r][c].add((res[r] * res[c]) / denom);
            }
        }

        per_landmark.push(ClemLandmarkLoocv3d {
            index: leave_out,
            src_point: src_points[leave_out],
            dst_point: dst_points[leave_out],
            predicted_point: predicted,
            residual_units: res,
            residual_um: [
                res[0] * um_per_unit,
                res[1] * um_per_unit,
                res[2] * um_per_unit,
            ],
            residual_nm: [
                res[0] * nm_per_unit,
                res[1] * nm_per_unit,
                res[2] * nm_per_unit,
            ],
            error_units: err_u,
            error_um: err_um,
            error_nm: err_nm,
            loo_leverage_norm_sq: loo_lev,
        });
    }

    let nf = n as f64;
    let loocv_rmse_units = det_sqrt(loocv_sq_sum.total() / nf);
    let mut fle_cov = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            fle_cov[r][c] = fle_cov_sum[r][c].total() / nf;
        }
    }
    let fle_rmse_units = det_sqrt((fle_cov[0][0] + fle_cov[1][1] + fle_cov[2][2]).max(0.0));
    let fle_ellipsoid_units = ErrorEllipsoid3d::from_covariance(fle_cov);

    let (full_center, full_scale, full_norm) = normalize_points_3d(src_points)?;
    let mut full_a = build_tps_matrix_3d(&full_norm, regularization)?;
    let m = n + 4;
    let mut ident = vec![0.0_f64; m * m];
    for i in 0..m {
        ident[i * m + i] = 1.0;
    }
    let a_inv = solve_linear_system_pivoted(&mut full_a, &mut ident, m, m)?;

    let mut gram = vec![0.0_f64; m * m];
    for r in 0..m {
        for c in r..m {
            let mut acc = NeumaierSum::new();
            for k in 0..n {
                acc.add(a_inv[k * m + r] * a_inv[k * m + c]);
            }
            let v = acc.total();
            gram[r * m + c] = v;
            gram[c * m + r] = v;
        }
    }

    let inv_full_scale = 1.0 / full_scale;
    let mut v = vec![0.0_f64; m];
    let mut query_predictions = Vec::with_capacity(query_points.len());
    for &qp in query_points {
        let nx = (qp[0] - full_center[0]) * inv_full_scale;
        let ny = (qp[1] - full_center[1]) * inv_full_scale;
        let nz = (qp[2] - full_center[2]) * inv_full_scale;
        for j in 0..n {
            let dx = nx - full_norm[j][0];
            let dy = ny - full_norm[j][1];
            let dz = nz - full_norm[j][2];
            v[j] = tps_kernel_3d(det_sqrt(dx * dx + dy * dy + dz * dz));
        }
        v[n] = 1.0;
        v[n + 1] = nx;
        v[n + 2] = ny;
        v[n + 3] = nz;

        let mut quad = NeumaierSum::new();
        for r in 0..m {
            let mut row_dot = NeumaierSum::new();
            let row_off = r * m;
            for c in 0..m {
                row_dot.add(gram[row_off + c] * v[c]);
            }
            quad.add(v[r] * row_dot.total());
        }
        let lev_sq = quad.total().max(0.0);
        let lev = det_sqrt(lev_sq);
        let tre_units = lev * fle_rmse_units;
        let ell_units = fle_ellipsoid_units.scaled(lev);

        query_predictions.push(ClemQueryUncertainty3d {
            query_point: qp,
            leverage_norm_sq: lev_sq,
            predicted_tre_units: tre_units,
            predicted_tre_um: tre_units * um_per_unit,
            predicted_tre_nm: tre_units * nm_per_unit,
            error_ellipsoid_um: ell_units.scaled(um_per_unit),
            error_ellipsoid_nm: ell_units.scaled(nm_per_unit),
        });
    }

    Ok(ClemLoocvUncertaintyReport3d {
        landmark_count: n,
        regularization,
        um_per_unit,
        per_landmark,
        loocv_rmse_units,
        loocv_rmse_um: loocv_rmse_units * um_per_unit,
        loocv_rmse_nm: loocv_rmse_units * nm_per_unit,
        loocv_max_nm: max_err_nm,
        fle_rmse_units,
        fle_rmse_um: fle_rmse_units * um_per_unit,
        fle_rmse_nm: fle_rmse_units * nm_per_unit,
        fle_ellipsoid_um: fle_ellipsoid_units.scaled(um_per_unit),
        fle_ellipsoid_nm: fle_ellipsoid_units.scaled(nm_per_unit),
        query_predictions,
    })
}

// ---------------------------------------------------------------------------
// Exact 2D Signed Distance Field & Interactive Z-Slice Mask Interpolation
// ---------------------------------------------------------------------------

/// 1D Felzenszwalb-Huttenlocher exact squared Euclidean distance transform.
/// Entries `>= inf_threshold` represent non-target cells; finite entries hold squared distances.
fn edt_1d_parabolic(f: &[f64], out: &mut [f64], v: &mut [usize], z: &mut [f64], inf_val: f64) {
    let n = f.len();
    let inf_threshold = inf_val * 0.25;
    let mut k = 0usize;
    let mut has_any = false;

    for q in 0..n {
        let fq = f[q];
        if fq >= inf_threshold {
            continue;
        }
        if !has_any {
            v[0] = q;
            z[0] = f64::NEG_INFINITY;
            z[1] = f64::INFINITY;
            k = 0;
            has_any = true;
            continue;
        }
        let qf = q as f64;
        let q_sq = qf * qf;
        let mut s;
        loop {
            let vk = v[k];
            let vkf = vk as f64;
            s = ((fq + q_sq) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
            if s <= z[k] {
                if k == 0 {
                    break;
                }
                k -= 1;
            } else {
                break;
            }
        }
        k += 1;
        v[k] = q;
        z[k] = s;
        z[k + 1] = f64::INFINITY;
    }

    if !has_any {
        out.fill(inf_val);
        return;
    }

    let mut idx = 0usize;
    for (q, out_q) in out.iter_mut().enumerate().take(n) {
        let qf = q as f64;
        while z[idx + 1] < qf {
            idx += 1;
        }
        let vk = v[idx];
        let diff = qf - (vk as f64);
        *out_q = diff * diff + f[vk];
    }
}

/// Exact 2D Euclidean distance transform from `true` target pixels (`d = 0` on targets).
fn exact_edt_2d(targets: &[bool], width: usize, height: usize) -> Vec<f64> {
    let n = width * height;
    let max_dim = width.max(height);
    let inf_val =
        ((width as f64) * (width as f64) + (height as f64) * (height as f64)) * 4.0 + 1e12;

    let mut row_in = vec![0.0_f64; width];
    let mut row_out = vec![0.0_f64; width];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    let mut v = vec![0usize; max_dim];
    let mut z = vec![0.0_f64; max_dim + 1];

    let mut stage1 = vec![0.0_f64; n];
    for y in 0..height {
        let off = y * width;
        for x in 0..width {
            row_in[x] = if targets[off + x] { 0.0 } else { inf_val };
        }
        edt_1d_parabolic(
            &row_in,
            &mut row_out,
            &mut v[..width],
            &mut z[..=width],
            inf_val,
        );
        stage1[off..off + width].copy_from_slice(&row_out);
    }

    let mut dist = vec![0.0_f64; n];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = stage1[y * width + x];
        }
        edt_1d_parabolic(
            &col_in,
            &mut col_out,
            &mut v[..height],
            &mut z[..=height],
            inf_val,
        );
        for y in 0..height {
            dist[y * width + x] = det_sqrt(col_out[y].max(0.0));
        }
    }

    dist
}

/// Compute the exact 2D Signed Distance Field (SDF) of a binary foreground mask.
///
/// Convention (sub-pixel unbiased at the half-pixel boundary between foreground and background):
/// - Foreground pixels (`true`): `-(d_to_background - 0.5) <= -0.5 < 0.0`
/// - Background pixels (`false`): `+(d_to_foreground - 0.5) >= +0.5 > 0.0`
///
/// Thus linear interpolation across any foreground/background step edge crosses `0.0` at
/// exactly the pixel-center midpoint.
pub fn exact_signed_distance_field_2d(
    binary_mask: &[bool],
    width: usize,
    height: usize,
) -> EngineResult<Vec<f64>> {
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "exact_signed_distance_field_2d requires non-zero width and height".to_string(),
        ));
    }
    let n = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("2D mask dimensions overflow".to_string()))?;
    if binary_mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: binary_mask.len().to_string(),
        });
    }

    let fg_count = binary_mask.iter().filter(|&&m| m).count();
    let diag = det_hypot(width as f64, height as f64);
    if fg_count == 0 {
        return Ok(vec![diag; n]);
    }
    if fg_count == n {
        return Ok(vec![-diag; n]);
    }

    // Distance outside foreground: distance to nearest foreground pixel.
    let d_out = exact_edt_2d(binary_mask, width, height);
    // Distance inside foreground: distance to nearest background pixel.
    let bg_mask: Vec<bool> = binary_mask.iter().map(|&m| !m).collect();
    let d_in = exact_edt_2d(&bg_mask, width, height);

    let mut sdf = vec![0.0_f64; n];
    for i in 0..n {
        if binary_mask[i] {
            sdf[i] = -(d_in[i] - 0.5);
        } else {
            sdf[i] = d_out[i] - 0.5;
        }
    }
    Ok(sdf)
}

/// Bilinearly sample an SDF at continuous `(x, y)` with smooth Euclidean exterior extension
/// outside `[0, w - 1] x [0, h - 1]`.
#[inline]
fn sample_sdf_clamped_ext(sdf: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    let max_x = (w - 1) as f64;
    let max_y = (h - 1) as f64;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);
    let ext = det_hypot(x - cx, y - cy);

    let x0 = det_floor(cx) as usize;
    let y0 = det_floor(cy) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - (x0 as f64);
    let fy = cy - (y0 as f64);

    let v00 = sdf[y0 * w + x0];
    let v10 = sdf[y0 * w + x1];
    let v01 = sdf[y1 * w + x0];
    let v11 = sdf[y1 * w + x1];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    (top + fy * (bot - top)) + ext
}

#[derive(Debug, Clone, Copy)]
struct InstanceGeometry2d {
    count: usize,
    centroid: [f64; 2],
    min_x: usize,
    max_x: usize,
    min_y: usize,
    max_y: usize,
}

fn extract_instances_2d(
    mask: &[u32],
    width: usize,
    height: usize,
) -> BTreeMap<u32, InstanceGeometry2d> {
    struct Acc {
        count: usize,
        sum_x: u64,
        sum_y: u64,
        min_x: usize,
        max_x: usize,
        min_y: usize,
        max_y: usize,
    }
    let mut map: BTreeMap<u32, Acc> = BTreeMap::new();
    for y in 0..height {
        let off = y * width;
        for x in 0..width {
            let id = mask[off + x];
            if id == 0 {
                continue;
            }
            map.entry(id)
                .and_modify(|a| {
                    a.count += 1;
                    a.sum_x += x as u64;
                    a.sum_y += y as u64;
                    if x < a.min_x {
                        a.min_x = x;
                    }
                    if x > a.max_x {
                        a.max_x = x;
                    }
                    if y < a.min_y {
                        a.min_y = y;
                    }
                    if y > a.max_y {
                        a.max_y = y;
                    }
                })
                .or_insert(Acc {
                    count: 1,
                    sum_x: x as u64,
                    sum_y: y as u64,
                    min_x: x,
                    max_x: x,
                    min_y: y,
                    max_y: y,
                });
        }
    }

    map.into_iter()
        .map(|(id, a)| {
            let cf = a.count as f64;
            (
                id,
                InstanceGeometry2d {
                    count: a.count,
                    centroid: [(a.sum_x as f64) / cf, (a.sum_y as f64) / cf],
                    min_x: a.min_x,
                    max_x: a.max_x,
                    min_y: a.min_y,
                    max_y: a.max_y,
                },
            )
        })
        .collect()
}

/// One interpolated intermediate Z-slice label mask produced between key slices `z_a` and `z_b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterpolatedMaskSlice {
    /// Absolute Z index (`z_a < z < z_b`).
    pub z: usize,
    /// Interpolation fraction `(z - z_a) / (z_b - z_a)` in `(0.0, 1.0)`.
    pub fraction: f64,
    /// Flattened `height x width` interpolated instance label mask (`0` = background).
    pub labels: Vec<u32>,
    /// Foreground pixel area per interpolated instance ID.
    pub instance_areas_px: BTreeMap<u32, usize>,
}

/// Complete output of interactive Z-slice SDF mask interpolation between key slices `z_a` and `z_b`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskInterpolationReport {
    pub width: usize,
    pub height: usize,
    pub z_a: usize,
    pub z_b: usize,
    /// Instance IDs present in both `mask_a` and `mask_b` (interpolated smoothly).
    pub matched_ids: Vec<u32>,
    /// Instance IDs present only in `mask_a`.
    pub only_in_a_ids: Vec<u32>,
    /// Instance IDs present only in `mask_b`.
    pub only_in_b_ids: Vec<u32>,
    /// Interpolated slices for `z = z_a + 1 .. z_b` in ascending Z order.
    pub slices: Vec<InterpolatedMaskSlice>,
}

/// Interpolate 2D instance label masks smoothly across intermediate slices `z_a + 1 .. z_b`
/// given user-annotated key slices `mask_a` at `z_a` and `mask_b` at `z_b`.
///
/// For each matched instance ID (`> 0` present in both slices):
/// 1. Computes exact 2D signed distance fields (`sdf_a`, `sdf_b`).
/// 2. Aligns centroids linearly (`mu(t) = (1 - t) * mu_a + t * mu_b`) so translating/tilted
///    3D structures never pinch or vanish even when their 2D projections do not overlap.
/// 3. Morphs shape and area smoothly via `sdf(p; t) = (1 - t) * sdf_a(p - t * d) + t * sdf_b(p + (1 - t) * d)`.
/// 4. Resolves multi-instance overlap deterministically by assigning each foreground pixel to
///    the instance with the most negative interpolated SDF (smallest ID breaks exact ties).
pub fn interpolate_masks_between_slices(
    mask_a: &[u32],
    z_a: usize,
    mask_b: &[u32],
    z_b: usize,
    width: usize,
    height: usize,
) -> EngineResult<MaskInterpolationReport> {
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "interpolate_masks_between_slices requires non-zero width and height".to_string(),
        ));
    }
    if z_a >= z_b {
        return Err(EngineError::InvalidInput(format!(
            "interpolate_masks_between_slices requires z_a < z_b, got z_a={} and z_b={}",
            z_a, z_b
        )));
    }
    let n_pix = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("slice dimensions overflow".to_string()))?;
    if n_pix > MAX_CLEM_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "slice exceeds {} pixel limit",
            MAX_CLEM_PIXELS
        )));
    }
    if mask_a.len() != n_pix || mask_b.len() != n_pix {
        return Err(EngineError::DimensionMismatch {
            expected: n_pix.to_string(),
            actual: format!("mask_a={}, mask_b={}", mask_a.len(), mask_b.len()),
        });
    }

    let n_intermediate = z_b - z_a - 1;
    if n_intermediate > MAX_INTERPOLATED_SLICES {
        return Err(EngineError::InvalidInput(format!(
            "requested {} intermediate slices exceeds maximum {}",
            n_intermediate, MAX_INTERPOLATED_SLICES
        )));
    }

    let inst_a = extract_instances_2d(mask_a, width, height);
    let inst_b = extract_instances_2d(mask_b, width, height);

    let all_ids: BTreeSet<u32> = inst_a.keys().chain(inst_b.keys()).copied().collect();
    let mut matched_ids = Vec::new();
    let mut only_in_a_ids = Vec::new();
    let mut only_in_b_ids = Vec::new();
    for id in all_ids {
        match (inst_a.contains_key(&id), inst_b.contains_key(&id)) {
            (true, true) => matched_ids.push(id),
            (true, false) => only_in_a_ids.push(id),
            (false, true) => only_in_b_ids.push(id),
            (false, false) => {}
        }
    }

    if n_intermediate == 0 {
        return Ok(MaskInterpolationReport {
            width,
            height,
            z_a,
            z_b,
            matched_ids,
            only_in_a_ids,
            only_in_b_ids,
            slices: Vec::new(),
        });
    }

    let mut slice_labels: Vec<Vec<u32>> = (0..n_intermediate).map(|_| vec![0u32; n_pix]).collect();
    let mut slice_best_sdf: Vec<Vec<f64>> = (0..n_intermediate)
        .map(|_| vec![f64::INFINITY; n_pix])
        .collect();

    let mut bin_a = vec![false; n_pix];
    let mut bin_b = vec![false; n_pix];
    let dz_total = (z_b - z_a) as f64;

    // Process one matched instance at a time so peak memory stays O(n_intermediate * W * H),
    // independent of the total number of segmented instances.
    for &id in &matched_ids {
        let ga = inst_a[&id];
        let gb = inst_b[&id];
        if ga.count == 0 || gb.count == 0 {
            continue;
        }

        for i in 0..n_pix {
            bin_a[i] = mask_a[i] == id;
            bin_b[i] = mask_b[i] == id;
        }
        let sdf_a = exact_signed_distance_field_2d(&bin_a, width, height)?;
        let sdf_b = exact_signed_distance_field_2d(&bin_b, width, height)?;

        let dx = gb.centroid[0] - ga.centroid[0];
        let dy = gb.centroid[1] - ga.centroid[1];

        for s_idx in 0..n_intermediate {
            let t = ((s_idx + 1) as f64) / dz_total;
            let one_minus_t = 1.0 - t;
            let shift_a_x = t * dx;
            let shift_a_y = t * dy;
            let shift_b_x = -one_minus_t * dx;
            let shift_b_y = -one_minus_t * dy;

            // A convex combination (1-t)*sdf_a + t*sdf_b can be <= 0 only inside the union
            // of the shifted 1-px-padded bounding boxes of A and B (zero approximation).
            let x_lo_f = ((ga.min_x as f64) + shift_a_x).min((gb.min_x as f64) + shift_b_x) - 1.0;
            let x_hi_f = ((ga.max_x as f64) + shift_a_x).max((gb.max_x as f64) + shift_b_x) + 1.0;
            let y_lo_f = ((ga.min_y as f64) + shift_a_y).min((gb.min_y as f64) + shift_b_y) - 1.0;
            let y_hi_f = ((ga.max_y as f64) + shift_a_y).max((gb.max_y as f64) + shift_b_y) + 1.0;

            let x_start = det_floor(x_lo_f).max(0.0) as usize;
            let x_end = (det_ceil(x_hi_f).max(0.0) as usize).min(width - 1);
            let y_start = det_floor(y_lo_f).max(0.0) as usize;
            let y_end = (det_ceil(y_hi_f).max(0.0) as usize).min(height - 1);

            if x_start > x_end || y_start > y_end {
                continue;
            }

            let labels_out = &mut slice_labels[s_idx];
            let best_out = &mut slice_best_sdf[s_idx];

            for y in y_start..=y_end {
                let yf = y as f64;
                let ya = yf - shift_a_y;
                let yb = yf - shift_b_y;
                let row_off = y * width;
                for x in x_start..=x_end {
                    let xf = x as f64;
                    let xa = xf - shift_a_x;
                    let xb = xf - shift_b_x;
                    let sa = sample_sdf_clamped_ext(&sdf_a, width, height, xa, ya);
                    let sb = sample_sdf_clamped_ext(&sdf_b, width, height, xb, yb);
                    let blended = one_minus_t * sa + t * sb;
                    if blended <= 0.0 {
                        let idx = row_off + x;
                        // Strict `<` ensures deterministic tie-breaking in favor of the
                        // smaller instance ID (since `matched_ids` is sorted ascending).
                        if blended < best_out[idx] {
                            best_out[idx] = blended;
                            labels_out[idx] = id;
                        }
                    }
                }
            }
        }
    }

    let mut slices = Vec::with_capacity(n_intermediate);
    for (s_idx, labels) in slice_labels.into_iter().enumerate() {
        let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
        for &id in &labels {
            if id != 0 {
                *areas.entry(id).or_insert(0) += 1;
            }
        }
        slices.push(InterpolatedMaskSlice {
            z: z_a + 1 + s_idx,
            fraction: ((s_idx + 1) as f64) / dz_total,
            labels,
            instance_areas_px: areas,
        });
    }

    Ok(MaskInterpolationReport {
        width,
        height,
        z_a,
        z_b,
        matched_ids,
        only_in_a_ids,
        only_in_b_ids,
        slices,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{deterministic_rng, next_normal_f64};

    fn nonlinear_warp_2d(p: [f64; 2]) -> [f64; 2] {
        // Smooth nonlinear shear + quadratic bend + radial barrel distortion
        let x = p[0];
        let y = p[1];
        let nx = (x - 50.0) / 50.0;
        let ny = (y - 50.0) / 50.0;
        let u = x + 3.5 + 0.08 * y + 2.4 * ny * ny - 1.2 * nx * ny;
        let v = y - 2.2 - 0.05 * x + 1.8 * nx * nx + 0.9 * nx * ny;
        [u, v]
    }

    fn nonlinear_warp_3d(p: [f64; 3]) -> [f64; 3] {
        // Smooth 3D nonlinear shear + bend distortion (FIB-SEM <-> confocal warp)
        let x = p[0];
        let y = p[1];
        let z = p[2];
        let nx = (x - 40.0) / 40.0;
        let ny = (y - 40.0) / 40.0;
        let nz = (z - 20.0) / 20.0;
        let u = x + 2.5 + 0.06 * y - 0.04 * z + 1.5 * ny * ny + 0.8 * ny * nz;
        let v = y - 1.8 - 0.05 * x + 0.07 * z + 1.2 * nx * nx - 0.6 * nx * nz;
        let w = z + 1.1 + 0.03 * x + 0.04 * y + 0.9 * nx * ny + 0.5 * nz * nz;
        [u, v, w]
    }

    #[test]
    fn tps_2d_recovers_nonlinear_shear_and_bend_below_0_1_px() {
        // 5x5 grid of fiducial landmarks spanning [10, 90]^2
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                let p = [10.0 + (ix as f64) * 20.0, 10.0 + (iy as f64) * 20.0];
                src.push(p);
                dst.push(nonlinear_warp_2d(p));
            }
        }

        let tps = fit_tps_2d(&src, &dst, 0.0).expect("fit_tps_2d");
        assert!(tps.fit_rmse < 1e-10, "training RMSE={}", tps.fit_rmse);
        assert!(tps.bending_energy > 0.0);

        // Evaluate on 16 held-out interior test points midway between fiducials
        let mut max_err = 0.0_f64;
        for iy in 0..4 {
            for ix in 0..4 {
                let q = [20.0 + (ix as f64) * 20.0, 20.0 + (iy as f64) * 20.0];
                let expected = nonlinear_warp_2d(q);
                let pred = warp_point_tps_2d(&tps, q).expect("warp_point_tps_2d");
                let err = det_hypot(pred[0] - expected[0], pred[1] - expected[1]);
                if err > max_err {
                    max_err = err;
                }
            }
        }
        assert!(
            max_err < 0.1,
            "2D TPS held-out max nonlinear recovery error {} px >= 0.1 px",
            max_err
        );

        // Increasing regularization smoothly decreases bending energy
        let tps_reg = fit_tps_2d(&src, &dst, 1.0).expect("fit_tps_2d regularized");
        assert!(tps_reg.bending_energy < tps.bending_energy);
        assert!(tps_reg.fit_rmse > tps.fit_rmse);
    }

    #[test]
    fn tps_3d_recovers_nonlinear_shear_and_bend_below_0_1_px() {
        // 5x5x5 grid of 3D fiducials spanning [10, 70] x [10, 70] x [5, 35]
        let mut src = Vec::new();
        let mut dst = Vec::new();
        for iz in 0..5 {
            for iy in 0..5 {
                for ix in 0..5 {
                    let p = [
                        10.0 + (ix as f64) * 15.0,
                        10.0 + (iy as f64) * 15.0,
                        5.0 + (iz as f64) * 7.5,
                    ];
                    src.push(p);
                    dst.push(nonlinear_warp_3d(p));
                }
            }
        }

        let tps = fit_tps_3d(&src, &dst, 0.0).expect("fit_tps_3d");
        assert!(tps.fit_rmse < 1e-10, "3D training RMSE={}", tps.fit_rmse);
        assert!(tps.bending_energy > 0.0);

        // Evaluate on 18 held-out interior 3D test coordinates
        let mut max_err = 0.0_f64;
        for iz in 0..2 {
            for iy in 0..3 {
                for ix in 0..3 {
                    let q = [
                        20.0 + (ix as f64) * 20.0,
                        20.0 + (iy as f64) * 20.0,
                        12.5 + (iz as f64) * 15.0,
                    ];
                    let expected = nonlinear_warp_3d(q);
                    let pred = warp_point_tps_3d(&tps, q).expect("warp_point_tps_3d");
                    let err = det_sqrt(
                        (pred[0] - expected[0]).powi(2)
                            + (pred[1] - expected[1]).powi(2)
                            + (pred[2] - expected[2]).powi(2),
                    );
                    if err > max_err {
                        max_err = err;
                    }
                }
            }
        }
        assert!(
            max_err < 0.1,
            "3D TPS held-out max nonlinear recovery error {} px >= 0.1 px",
            max_err
        );

        // Verify 3D regularization sign: positive lambda stays nonsingular and reduces bending energy
        let tps_reg = fit_tps_3d(&src, &dst, 2.0).expect("fit_tps_3d regularized");
        assert!(tps_reg.bending_energy < tps.bending_energy);
        assert!(tps_reg.fit_rmse > tps.fit_rmse);
    }

    #[test]
    fn tps_2d_image_warp_aligns_distorted_fluorescence_beads_to_em_frame() {
        let w = 64usize;
        let h = 64usize;

        // Ground-truth EM reference beads at known locations
        let beads_em: [[f64; 2]; 5] = [
            [18.0, 20.0],
            [44.0, 18.0],
            [32.0, 34.0],
            [20.0, 46.0],
            [46.0, 44.0],
        ];
        let warp_em_to_fl = |p: [f64; 2]| -> [f64; 2] {
            let nx = (p[0] - 32.0) / 32.0;
            let ny = (p[1] - 32.0) / 32.0;
            [
                p[0] + 2.2 + 0.06 * (p[1] - 32.0) + 1.1 * ny * ny,
                p[1] - 1.7 - 0.04 * (p[0] - 32.0) + 0.9 * nx * nx,
            ]
        };

        // Synthesize distorted fluorescence image (Gaussian spots at warped bead coords)
        let mut fl_img = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut val = 0.0;
                for &b in &beads_em {
                    let fb = warp_em_to_fl(b);
                    let d2 = (x as f64 - fb[0]).powi(2) + (y as f64 - fb[1]).powi(2);
                    val += crate::math::det_exp(-d2 / (2.0 * 2.0 * 2.0));
                }
                fl_img[y * w + x] = val;
            }
        }

        // Fit target(EM) -> source(FL) pull TPS from a 4x4 fiducial grid
        let mut em_pts = Vec::new();
        let mut fl_pts = Vec::new();
        for iy in 0..4 {
            for ix in 0..4 {
                let p = [8.0 + (ix as f64) * 16.0, 8.0 + (iy as f64) * 16.0];
                em_pts.push(p);
                fl_pts.push(warp_em_to_fl(p));
            }
        }
        let inv_tps = fit_tps_2d(&em_pts, &fl_pts, 0.0).expect("fit inv tps");
        let warped = warp_image_tps_2d(
            &fl_img,
            w,
            h,
            w,
            h,
            &inv_tps,
            WarpInterpolation::Bilinear,
            0.0,
        )
        .expect("warp_image_tps_2d");

        // Each warped bead peak must land within 0.15 px of the reference EM coordinate
        for &b in &beads_em {
            let cx0 = b[0] as usize;
            let cy0 = b[1] as usize;
            let mut sum_w = 0.0;
            let mut sum_x = 0.0;
            let mut sum_y = 0.0;
            for dy in -4isize..=4 {
                for dx in -4isize..=4 {
                    let xx = (cx0 as isize + dx) as usize;
                    let yy = (cy0 as isize + dy) as usize;
                    let v = warped[yy * w + xx];
                    sum_w += v;
                    sum_x += (xx as f64) * v;
                    sum_y += (yy as f64) * v;
                }
            }
            let est_x = sum_x / sum_w;
            let est_y = sum_y / sum_w;
            let err = det_hypot(est_x - b[0], est_y - b[1]);
            assert!(
                err < 0.15,
                "warped bead centroid error {} px at {:?}",
                err,
                b
            );
        }
    }

    #[test]
    fn loocv_uncertainty_reflects_injected_landmark_noise_and_extrapolation_tre() {
        // 5x5 landmarks on [0, 100]^2 with affine transform + controlled Gaussian fiducial noise
        let mut src = Vec::new();
        for iy in 0..5 {
            for ix in 0..5 {
                src.push([(ix as f64) * 25.0, (iy as f64) * 25.0]);
            }
        }
        let make_noisy_dst = |sigma_px: f64, seed: u64| -> Vec<[f64; 2]> {
            let mut rng = deterministic_rng(seed);
            src.iter()
                .map(|p| {
                    let base = [
                        1.05 * p[0] + 0.03 * p[1] + 5.0,
                        -0.02 * p[0] + 0.98 * p[1] - 3.0,
                    ];
                    [
                        base[0] + sigma_px * next_normal_f64(&mut rng),
                        base[1] + sigma_px * next_normal_f64(&mut rng),
                    ]
                })
                .collect()
        };

        let um_per_px = 0.05; // 50 nm/px
        let queries = vec![
            [50.0, 50.0],   // well-supported interior center
            [160.0, 160.0], // far outside convex hull (extrapolation)
        ];
        let map_spec = SpatialErrorMapSpec {
            width: 11,
            height: 11,
            origin_x: 0.0,
            origin_y: 0.0,
            step_x: 10.0,
            step_y: 10.0,
        };

        let low_dst = make_noisy_dst(0.2, 42);
        let high_dst = make_noisy_dst(1.2, 42);

        let rep_low = compute_clem_loocv_uncertainty(
            &src,
            &low_dst,
            0.01,
            um_per_px,
            &queries,
            Some(&map_spec),
        )
        .expect("loocv low noise");
        let rep_high = compute_clem_loocv_uncertainty(
            &src,
            &high_dst,
            0.01,
            um_per_px,
            &queries,
            Some(&map_spec),
        )
        .expect("loocv high noise");

        // Exact 6x noise injection should scale LOOCV RMSE & estimated FLE by ~6x
        let ratio_loocv = rep_high.loocv_rmse_nm / rep_low.loocv_rmse_nm;
        let ratio_fle = rep_high.fle_rmse_nm / rep_low.fle_rmse_nm;
        assert!(
            (ratio_loocv - 6.0).abs() < 1e-6,
            "expected exact linear noise scaling 6.0, got {}",
            ratio_loocv
        );
        assert!(
            (ratio_fle - 6.0).abs() < 1e-6,
            "expected exact FLE scaling 6.0, got {}",
            ratio_fle
        );

        // True 2D RMS FLE for sigma=1.2 px is sqrt(2)*1.2 = 1.697 px (~84.9 nm)
        assert!(
            rep_high.fle_rmse_units > 1.0 && rep_high.fle_rmse_units < 2.5,
            "FLE RMSE {} px out of expected range around 1.70 px",
            rep_high.fle_rmse_units
        );

        // Extrapolated query outside landmark hull must have much higher predicted TRE than center
        let tre_center = rep_high.query_predictions[0].predicted_tre_nm;
        let tre_extrap = rep_high.query_predictions[1].predicted_tre_nm;
        assert!(
            tre_extrap > 3.0 * tre_center,
            "extrapolation TRE ({} nm) should greatly exceed center TRE ({} nm)",
            tre_extrap,
            tre_center
        );
        assert!(rep_high.query_predictions[0].error_ellipse_nm.semi_major_95 > 0.0);

        let smap = rep_high.spatial_error_map.as_ref().expect("spatial map");
        assert_eq!(smap.tre_nm.len(), 121);
        assert!(smap.max_tre_nm > smap.min_tre_nm);

        // Also test 3D LOOCV uncertainty
        let mut src3 = Vec::new();
        for iz in 0..3 {
            for iy in 0..3 {
                for ix in 0..3 {
                    src3.push([(ix as f64) * 20.0, (iy as f64) * 20.0, (iz as f64) * 15.0]);
                }
            }
        }
        let mut rng3 = deterministic_rng(99);
        let dst3: Vec<[f64; 3]> = src3
            .iter()
            .map(|p| {
                [
                    p[0] + 1.0 + 0.5 * next_normal_f64(&mut rng3),
                    p[1] - 0.5 + 0.5 * next_normal_f64(&mut rng3),
                    p[2] + 0.3 + 0.5 * next_normal_f64(&mut rng3),
                ]
            })
            .collect();
        let rep3 = compute_clem_loocv_uncertainty_3d(
            &src3,
            &dst3,
            0.05,
            0.05,
            &[[20.0, 20.0, 15.0], [100.0, 100.0, 75.0]],
        )
        .expect("3D loocv");
        assert!(rep3.fle_rmse_units > 0.4 && rep3.fle_rmse_units < 1.6);
        assert!(
            rep3.query_predictions[1].predicted_tre_nm
                > 2.0 * rep3.query_predictions[0].predicted_tre_nm
        );
    }

    #[test]
    fn z_slice_mask_interpolation_morphs_offset_shrinking_ellipsoid_with_dice_above_0_95() {
        let w = 96usize;
        let h = 96usize;
        let z_a = 10usize;
        let z_b = 20usize;

        // Ground-truth tilted/offset shrinking 3D ellipsoid cross-sections across z = 10..=20:
        // center shifts linearly by (+18 px in x, -12 px in y) while semi-axes shrink smoothly
        // following an ellipsoid profile (r_z = 24 centered at z_c = 10).
        let ellipsoid_slice = |z: usize| -> Vec<u32> {
            let t = ((z - z_a) as f64) / ((z_b - z_a) as f64);
            let cx = 34.0 + 18.0 * t;
            let cy = 54.0 - 12.0 * t;
            let dz = (z as f64 - 10.0) / 24.0;
            let scale = det_sqrt((1.0 - dz * dz).max(0.0));
            let rx = 22.0 * scale;
            let ry = 16.0 * scale;

            let mut mask = vec![0u32; w * h];
            for y in 0..h {
                for x in 0..w {
                    let nx = (x as f64 - cx) / rx;
                    let ny = (y as f64 - cy) / ry;
                    if nx * nx + ny * ny <= 1.0 {
                        mask[y * w + x] = 7;
                    }
                }
            }
            mask
        };

        let mask_a = ellipsoid_slice(z_a);
        let mask_b = ellipsoid_slice(z_b);

        let report = interpolate_masks_between_slices(&mask_a, z_a, &mask_b, z_b, w, h)
            .expect("interpolate_masks_between_slices");

        assert_eq!(report.matched_ids, vec![7]);
        assert!(report.only_in_a_ids.is_empty());
        assert!(report.only_in_b_ids.is_empty());
        assert_eq!(report.slices.len(), 9); // Z = 11..=19

        let mut total_inter = 0usize;
        let mut total_gt = 0usize;
        let mut total_pred = 0usize;
        let mut min_slice_dice = 1.0_f64;

        for slice in &report.slices {
            let gt = ellipsoid_slice(slice.z);
            let mut inter = 0usize;
            let mut gt_cnt = 0usize;
            let mut pred_cnt = 0usize;
            for i in 0..(w * h) {
                let g = gt[i] == 7;
                let p = slice.labels[i] == 7;
                if g {
                    gt_cnt += 1;
                }
                if p {
                    pred_cnt += 1;
                }
                if g && p {
                    inter += 1;
                }
            }
            let dice = (2.0 * inter as f64) / ((gt_cnt + pred_cnt) as f64);
            if dice < min_slice_dice {
                min_slice_dice = dice;
            }
            total_inter += inter;
            total_gt += gt_cnt;
            total_pred += pred_cnt;
        }

        let volume_dice = (2.0 * total_inter as f64) / ((total_gt + total_pred) as f64);
        assert!(
            volume_dice > 0.95 && min_slice_dice > 0.95,
            "expected Dice > 0.95 across all 9 interpolated slices, got volume_dice={:.4}, min_slice_dice={:.4}",
            volume_dice,
            min_slice_dice
        );
    }

    #[test]
    fn z_slice_interpolation_handles_multi_instance_non_overlapping_tie_breaking() {
        let w = 48usize;
        let h = 48usize;
        let mut mask_a = vec![0u32; w * h];
        let mut mask_b = vec![0u32; w * h];

        // Two adjacent disks moving toward each other so their interpolated SDFs touch;
        // output must remain clean non-overlapping labels with both IDs preserved.
        for y in 0..h {
            for x in 0..w {
                let d1a = det_hypot(x as f64 - 14.0, y as f64 - 24.0);
                let d2a = det_hypot(x as f64 - 34.0, y as f64 - 24.0);
                if d1a <= 7.0 {
                    mask_a[y * w + x] = 1;
                } else if d2a <= 7.0 {
                    mask_a[y * w + x] = 2;
                }

                let d1b = det_hypot(x as f64 - 19.0, y as f64 - 24.0);
                let d2b = det_hypot(x as f64 - 29.0, y as f64 - 24.0);
                if d1b <= 8.0 {
                    mask_b[y * w + x] = 1;
                } else if d2b <= 8.0 {
                    mask_b[y * w + x] = 2;
                }
            }
        }
        // Unmatched ID 9 only in slice A
        mask_a[2 * w + 2] = 9;

        let rep = interpolate_masks_between_slices(&mask_a, 0, &mask_b, 4, w, h)
            .expect("multi-instance interpolation");
        assert_eq!(rep.matched_ids, vec![1, 2]);
        assert_eq!(rep.only_in_a_ids, vec![9]);
        assert_eq!(rep.slices.len(), 3);
        for s in &rep.slices {
            assert!(s.instance_areas_px.get(&1).copied().unwrap_or(0) > 120);
            assert!(s.instance_areas_px.get(&2).copied().unwrap_or(0) > 120);
            assert!(!s.instance_areas_px.contains_key(&9));
        }
    }

    #[test]
    fn tps_rejects_degenerate_and_invalid_inputs() {
        // Collinear 2D landmarks must fail cleanly
        let col_src = [[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]];
        let col_dst = [[0.0, 1.0], [1.0, 2.0], [2.0, 3.0], [3.0, 4.0]];
        assert!(fit_tps_2d(&col_src, &col_dst, 0.0).is_err());

        // Coplanar 3D landmarks must fail cleanly
        let cop_src = [
            [0.0, 0.0, 5.0],
            [1.0, 0.0, 5.0],
            [0.0, 1.0, 5.0],
            [1.0, 1.0, 5.0],
        ];
        assert!(fit_tps_3d(&cop_src, &cop_src, 0.0).is_err());

        // Negative regularization rejected
        let ok_src = [[0.0, 0.0], [10.0, 0.0], [0.0, 10.0]];
        assert!(fit_tps_2d(&ok_src, &ok_src, -0.1).is_err());
    }
}
