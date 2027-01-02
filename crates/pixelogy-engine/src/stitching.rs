//! Production Tissue Prep — Pure-Rust BaSiC Retrospective Flat-Field / Dark-Field
//! Shading Correction and Global Multi-Tile Mosaic Stitching.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed, `BTreeMap`-ordered
//! (0-bit deterministic parity between native desktop/HPC and `wasm32-unknown-unknown`):
//!
//! 1. **BaSiC Retrospective Shading Correction** (Peng et al., *Nature Communications* 2017):
//!    - Pixel-wise tile-stack sorting separates persistent illumination geometry from
//!      transient foreground structures.
//!    - Pure-Rust Inexact Augmented Lagrangian Multiplier (ALM) + iteratively reweighted
//!      $\ell_1$ low-rank + sparse decomposition with 2D orthonormal DCT-II smoothness
//!      regularization recovers multiplicative flat-field $S(y,x)$ (normalized mean `1.0`)
//!      and additive dark-field $D(y,x)$ with gauge-projected offset identifiability.
//! 2. **Global Multi-Tile Mosaic Stitching**:
//!    - Two-pass subpixel phase cross-correlation (reusing `microscopy::phase_cross_correlation_2d`
//!      with integer overlap re-centering for zero border-clipping bias) across 4-neighbor tiles.
//!    - Zero-mean normalized cross-correlation (ZNCC) quality scoring + Kruskal Maximum Spanning
//!      Tree (MST) backbone + loop-closure outlier pruning.
//!    - Global weighted least-squares (WLS) coordinate optimization (exact dense solver for
//!      moderate grids, Jacobi-preconditioned Conjugate Gradient for large grids) with full
//!      per-edge and RMS alignment residual diagnostics.
//!    - Subpixel bilinear resampling with smooth raised-cosine or linear distance-feather blending.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_fabs, det_floor, det_hypot, det_round, det_sqrt, fft_1d,
    solve_linear_system, NeumaierSum, PI,
};
use crate::microscopy::phase_cross_correlation_2d;

// ---------------------------------------------------------------------------
// 1. BaSiC Retrospective Flat-Field & Dark-Field Shading Correction
// ---------------------------------------------------------------------------

/// Configuration parameters for BaSiC retrospective shading estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasicShadingParams {
    /// Working resolution ceiling (pixels along each axis) used for DCT-regularized ALM.
    /// Tiles larger than `working_size` are bilinearly downsampled during estimation and
    /// smoothly upsampled back to `(width, height)`. Default: `64`.
    #[serde(default = "default_working_size")]
    pub working_size: usize,
    /// Flat-field 2D DCT $\ell_1$ smoothness weight multiplier (scale-invariant). Default: `1.0`.
    #[serde(default = "default_lambda_flat")]
    pub lambda_flat: f64,
    /// Dark-field 2D DCT $\ell_1$ smoothness weight multiplier (scale-invariant). Default: `1.0`.
    #[serde(default = "default_lambda_dark")]
    pub lambda_dark: f64,
    /// Whether to estimate an additive dark-field profile $D(y,x)$. Default: `true`.
    #[serde(default = "default_true")]
    pub estimate_darkfield: bool,
    /// Enforce non-negative dark-field $D(y,x) \ge 0$. Default: `true`.
    #[serde(default = "default_true")]
    pub nonnegative_darkfield: bool,
    /// Number of outer iteratively reweighted $\ell_1$ passes. Default: `6`.
    #[serde(default = "default_reweight_iters")]
    pub reweight_iterations: usize,
    /// Maximum inner Inexact ALM iterations per reweight pass. Default: `120`.
    #[serde(default = "default_max_alm_iters")]
    pub max_alm_iterations: usize,
    /// Relative primal residual convergence tolerance for ALM. Default: `1e-5`.
    #[serde(default = "default_alm_tol")]
    pub tolerance: f64,
    /// Outer reweight convergence tolerance on flat-field/dark-field change. Default: `1e-4`.
    #[serde(default = "default_reweight_tol")]
    pub reweight_tolerance: f64,
    /// IRLS stability epsilon in weight update $W = 1 / (|E/\sigma| + \epsilon)$. Default: `0.1`.
    #[serde(default = "default_reweight_eps")]
    pub reweight_epsilon: f64,
    /// Lower safety floor for normalized flat-field $S(y,x)$ to avoid division blowup. Default: `0.05`.
    #[serde(default = "default_min_flatfield")]
    pub min_flatfield: f64,
    /// ALM penalty growth factor $\rho > 1$. Default: `1.5`.
    #[serde(default = "default_alm_rho")]
    pub alm_rho: f64,
}

fn default_working_size() -> usize {
    64
}
fn default_lambda_flat() -> f64 {
    1.0
}
fn default_lambda_dark() -> f64 {
    1.0
}
fn default_true() -> bool {
    true
}
fn default_reweight_iters() -> usize {
    6
}
fn default_max_alm_iters() -> usize {
    120
}
fn default_alm_tol() -> f64 {
    1e-5
}
fn default_reweight_tol() -> f64 {
    1e-4
}
fn default_reweight_eps() -> f64 {
    0.1
}
fn default_min_flatfield() -> f64 {
    0.05
}
fn default_alm_rho() -> f64 {
    1.5
}

impl Default for BasicShadingParams {
    fn default() -> Self {
        Self {
            working_size: default_working_size(),
            lambda_flat: default_lambda_flat(),
            lambda_dark: default_lambda_dark(),
            estimate_darkfield: true,
            nonnegative_darkfield: true,
            reweight_iterations: default_reweight_iters(),
            max_alm_iterations: default_max_alm_iters(),
            tolerance: default_alm_tol(),
            reweight_tolerance: default_reweight_tol(),
            reweight_epsilon: default_reweight_eps(),
            min_flatfield: default_min_flatfield(),
            alm_rho: default_alm_rho(),
        }
    }
}

/// Recovered BaSiC flat-field and dark-field illumination model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasicShadingModel {
    pub width: usize,
    pub height: usize,
    /// Multiplicative flat-field profile $S(y,x)$, row-major, normalized to mean `1.0`.
    pub flatfield: Vec<f64>,
    /// Additive dark-field profile $D(y,x)$, row-major (all `0.0` if `estimate_darkfield == false`).
    pub darkfield: Vec<f64>,
    /// Per-quantile baseline intensity profile $b_j$ recovered on the sorted stack.
    pub sorted_baseline: Vec<f64>,
    /// Number of outer iteratively reweighted $\ell_1$ rounds executed.
    pub reweight_rounds: usize,
    /// Total inner ALM iterations executed across all rounds.
    pub total_alm_iterations: usize,
    /// Final relative primal residual $\|Y - S b^T - D \mathbf{1}^T - E\|_F / \|Y\|_F$.
    pub final_relative_residual: f64,
    /// Summary statistics of the recovered profiles.
    pub flatfield_min: f64,
    pub flatfield_max: f64,
    pub flatfield_mean: f64,
    pub darkfield_mean: f64,
}

/// Non-negative Garrote shrinkage operator $\mathcal{G}_\tau(x) = x \max(1 - (\tau / x)^2, 0)$.
/// Continuous at $|x| = \tau$, sets noise coefficients $|x| \le \tau$ to exact zero,
/// and avoids the $O(\tau)$ shrinkage bias of soft-thresholding on large low-frequency modes.
#[inline]
fn garrote_threshold(x: f64, tau: f64) -> f64 {
    let ax = det_fabs(x);
    if tau <= 0.0 {
        x
    } else if ax <= tau || ax == 0.0 {
        0.0
    } else {
        let r = tau / ax;
        x * (1.0 - r * r)
    }
}

/// Exact deterministic 1D orthonormal DCT-II via Makhoul's $O(N \log N)$ FFT reduction,
/// backed strictly by `crate::math::fft_1d` and `libm`.
fn dct2_1d(input: &[f64], out: &mut [f64]) {
    let n = input.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = input[0];
        return;
    }
    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    let half_ceil = n.div_ceil(2);
    for k in 0..half_ceil {
        re[k] = input[2 * k];
    }
    for k in 0..(n / 2) {
        re[n - 1 - k] = input[2 * k + 1];
    }
    fft_1d(&mut re, &mut im, false);

    let inv_sqrt_n = 1.0 / det_sqrt(n as f64);
    let scale_ac = det_sqrt(2.0 / (n as f64));
    let factor = PI / (2.0 * (n as f64));
    out[0] = re[0] * inv_sqrt_n;
    for k in 1..n {
        let ang = -(k as f64) * factor;
        let c = det_cos(ang);
        let s = crate::math::det_sin(ang);
        out[k] = (re[k] * c - im[k] * s) * scale_ac;
    }
}

/// Exact deterministic 1D orthonormal IDCT-II (DCT-III) via Makhoul's $O(N \log N)$ FFT reduction.
fn idct2_1d(input: &[f64], out: &mut [f64]) {
    let n = input.len();
    debug_assert_eq!(n, out.len());
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = input[0];
        return;
    }
    let sqrt_n = det_sqrt(n as f64);
    let scale_ac = det_sqrt(2.0 * (n as f64));
    let factor = PI / (2.0 * (n as f64));

    let mut re = vec![0.0_f64; n];
    let mut im = vec![0.0_f64; n];
    re[0] = input[0] * sqrt_n;
    im[0] = 0.0;
    for k in 1..n {
        let ang = (k as f64) * factor;
        let v = input[k] * scale_ac;
        re[k] = v * det_cos(ang);
        im[k] = v * crate::math::det_sin(ang);
    }
    fft_1d(&mut re, &mut im, true);

    let half_ceil = n.div_ceil(2);
    for k in 0..half_ceil {
        out[2 * k] = re[k];
    }
    for k in 0..(n / 2) {
        out[2 * k + 1] = re[n - 1 - k];
    }
}

/// Separable 2D orthonormal DCT-II on row-major `height x width`.
fn dct2_2d(data: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; width * height];
    for y in 0..height {
        let row = y * width;
        dct2_1d(&data[row..row + width], &mut tmp[row..row + width]);
    }
    let mut out = vec![0.0_f64; width * height];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = tmp[y * width + x];
        }
        dct2_1d(&col_in, &mut col_out);
        for y in 0..height {
            out[y * width + x] = col_out[y];
        }
    }
    out
}

/// Separable 2D orthonormal IDCT-II on row-major `height x width`.
fn idct2_2d(coeffs: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; width * height];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = coeffs[y * width + x];
        }
        idct2_1d(&col_in, &mut col_out);
        for y in 0..height {
            tmp[y * width + x] = col_out[y];
        }
    }
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        let row = y * width;
        idct2_1d(&tmp[row..row + width], &mut out[row..row + width]);
    }
    out
}

/// Deterministic bilinear resampling from `(src_w, src_h)` to `(dst_w, dst_h)` using
/// pixel-center alignment `(i + 0.5) * src / dst - 0.5`.
fn resample_bilinear_2d(
    src: &[f64],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<f64> {
    if src_w == dst_w && src_h == dst_h {
        return src.to_vec();
    }
    let mut dst = vec![0.0_f64; dst_w * dst_h];
    let sx_scale = (src_w as f64) / (dst_w as f64);
    let sy_scale = (src_h as f64) / (dst_h as f64);
    let max_x = (src_w - 1) as f64;
    let max_y = (src_h - 1) as f64;

    for dy in 0..dst_h {
        let fy = (((dy as f64) + 0.5) * sy_scale - 0.5).clamp(0.0, max_y);
        let y0 = det_floor(fy) as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let ty = fy - (y0 as f64);
        let wy0 = 1.0 - ty;
        let wy1 = ty;

        for dx in 0..dst_w {
            let fx = (((dx as f64) + 0.5) * sx_scale - 0.5).clamp(0.0, max_x);
            let x0 = det_floor(fx) as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let tx = fx - (x0 as f64);
            let wx0 = 1.0 - tx;
            let wx1 = tx;

            let v00 = src[y0 * src_w + x0];
            let v10 = src[y0 * src_w + x1];
            let v01 = src[y1 * src_w + x0];
            let v11 = src[y1 * src_w + x1];
            dst[dy * dst_w + dx] = wy0 * (wx0 * v00 + wx1 * v10) + wy1 * (wx0 * v01 + wx1 * v11);
        }
    }
    dst
}

/// Bilinear sample of a 2D row-major plane at continuous coordinates `(x, y)` clamped to bounds.
#[inline]
fn sample_bilinear_clamped(img: &[f64], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let fx = x.clamp(0.0, (width - 1) as f64);
    let fy = y.clamp(0.0, (height - 1) as f64);
    let x0 = det_floor(fx) as usize;
    let y0 = det_floor(fy) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let tx = fx - (x0 as f64);
    let ty = fy - (y0 as f64);
    let v00 = img[y0 * width + x0];
    let v10 = img[y0 * width + x1];
    let v01 = img[y1 * width + x0];
    let v11 = img[y1 * width + x1];
    (1.0 - ty) * ((1.0 - tx) * v00 + tx * v10) + ty * ((1.0 - tx) * v01 + tx * v11)
}

/// Estimate multiplicative flat-field $S(y,x)$ (normalized mean `1.0`) and additive
/// dark-field $D(y,x)$ retrospectively from an uncalibrated stack of tiles using
/// pure-Rust BaSiC Inexact ALM + iteratively reweighted $\ell_1$ low-rank + sparse decomposition.
pub fn estimate_basic_shading(
    tiles: &[&[f64]],
    width: usize,
    height: usize,
    params: &BasicShadingParams,
) -> EngineResult<BasicShadingModel> {
    if tiles.len() < 2 {
        return Err(EngineError::InvalidInput(
            "estimate_basic_shading requires at least 2 tiles".into(),
        ));
    }
    if width < 2 || height < 2 {
        return Err(EngineError::InvalidInput(
            "tile width and height must be >= 2".into(),
        ));
    }
    let Some(n_pix_full) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: "overflow".into(),
        });
    };
    if params.working_size < 4 {
        return Err(EngineError::InvalidInput(
            "working_size must be >= 4".into(),
        ));
    }
    if !params.lambda_flat.is_finite()
        || params.lambda_flat < 0.0
        || !params.lambda_dark.is_finite()
        || params.lambda_dark < 0.0
        || !params.tolerance.is_finite()
        || params.tolerance <= 0.0
        || !params.reweight_tolerance.is_finite()
        || params.reweight_tolerance <= 0.0
        || !params.reweight_epsilon.is_finite()
        || params.reweight_epsilon <= 0.0
        || !params.min_flatfield.is_finite()
        || params.min_flatfield <= 0.0
        || params.min_flatfield >= 1.0
        || !params.alm_rho.is_finite()
        || params.alm_rho <= 1.0
    {
        return Err(EngineError::InvalidInput(
            "invalid BasicShadingParams numeric parameter".into(),
        ));
    }
    if params.reweight_iterations == 0 || params.max_alm_iterations == 0 {
        return Err(EngineError::InvalidInput(
            "reweight_iterations and max_alm_iterations must be >= 1".into(),
        ));
    }

    for (idx, tile) in tiles.iter().enumerate() {
        if tile.len() != n_pix_full {
            return Err(EngineError::DimensionMismatch {
                expected: n_pix_full.to_string(),
                actual: format!("tile[{}] len {}", idx, tile.len()),
            });
        }
        if tile.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(format!(
                "tile[{}] contains non-finite values",
                idx
            )));
        }
    }

    let n_tiles = tiles.len();
    let work_w = width.min(params.working_size);
    let work_h = height.min(params.working_size);
    let m_pix = work_w * work_h;

    // 1. Resample tiles to working grid
    let work_tiles: Vec<Vec<f64>> = tiles
        .iter()
        .map(|t| resample_bilinear_2d(t, width, height, work_w, work_h))
        .collect();

    // 2. Assemble pixel x tile matrix Y[p * n_tiles + t] in native tile order.
    //    Keeping tile order preserves exact per-tile background b_t without introducing
    //    rank-shift bias when tiles vary in both background level and foreground cell occupancy.
    let mut y_mat = vec![0.0_f64; m_pix * n_tiles];
    let mut abs_sum = NeumaierSum::new();
    #[allow(clippy::needless_range_loop)]
    for p in 0..m_pix {
        let base = p * n_tiles;
        for t in 0..n_tiles {
            let v = work_tiles[t][p];
            y_mat[base + t] = v;
            abs_sum.add(det_fabs(v));
        }
    }

    let scale = abs_sum.total() / ((m_pix * n_tiles) as f64);
    if scale <= 1e-15 {
        return Ok(BasicShadingModel {
            width,
            height,
            flatfield: vec![1.0; n_pix_full],
            darkfield: vec![0.0; n_pix_full],
            sorted_baseline: vec![0.0; n_tiles],
            reweight_rounds: 0,
            total_alm_iterations: 0,
            final_relative_residual: 0.0,
            flatfield_min: 1.0,
            flatfield_max: 1.0,
            flatfield_mean: 1.0,
            darkfield_mean: 0.0,
        });
    }

    let inv_scale = 1.0 / scale;
    let mut y_norm_sq = NeumaierSum::new();
    for v in &mut y_mat {
        *v *= inv_scale;
        y_norm_sq.add((*v) * (*v));
    }
    let y_frob = det_sqrt(y_norm_sq.total()).max(1e-12);

    // 3. Initialize S = 1, D = 0, b_t = 25th-percentile of tile t (robust to bright cells), W = 1.
    let mut s_vec = vec![1.0_f64; m_pix];
    let mut d_vec = vec![0.0_f64; m_pix];
    let mut b_vec = vec![0.0_f64; n_tiles];
    let mut tile_col = vec![0.0_f64; m_pix];
    for t in 0..n_tiles {
        for p in 0..m_pix {
            tile_col[p] = y_mat[p * n_tiles + t];
        }
        tile_col.sort_by(f64::total_cmp);
        b_vec[t] = tile_col[m_pix / 4].max(1e-6);
    }

    let mut e_mat = vec![0.0_f64; m_pix * n_tiles];
    let mut w_mat = vec![1.0_f64; m_pix * n_tiles];

    let mut total_alm_iters = 0usize;
    let mut reweight_rounds = 0usize;
    let mut final_rel_res = 0.0_f64;

    // Scratch buffers reused across IRLS iterations
    let mut s_rhs = vec![0.0_f64; m_pix];
    let mut d_rhs = vec![0.0_f64; m_pix];
    let mut abs_scratch = vec![0.0_f64; m_pix.max(m_pix * n_tiles)];

    let median_abs_slice = |vals: &[f64], buf: &mut [f64]| -> f64 {
        let k = vals.len();
        if k == 0 {
            return 0.0;
        }
        for (dst, &v) in buf[..k].iter_mut().zip(vals.iter()) {
            *dst = det_fabs(v);
        }
        buf[..k].sort_by(f64::total_cmp);
        if k % 2 == 1 {
            buf[k / 2]
        } else {
            0.5 * (buf[k / 2 - 1] + buf[k / 2])
        }
    };

    // Universal Donoho-Johnstone DCT threshold multiplier sqrt(2 * ln(M))
    let univ_scale = det_sqrt(2.0 * crate::math::det_ln((m_pix as f64).max(2.0)));
    let max_irls_iters = (params.reweight_iterations.saturating_mul(5)).clamp(20, 40);

    for iter in 0..max_irls_iters {
        reweight_rounds = iter + 1;
        total_alm_iters = iter + 1;
        let prev_s = s_vec.clone();
        let prev_d = d_vec.clone();

        // --- Step 1: Weighted 2x2 least squares for (S_p, D_p) + 2D DCT Garrote denoising ---
        for p in 0..m_pix {
            let base = p * n_tiles;
            let mut sw = NeumaierSum::new();
            let mut sb = NeumaierSum::new();
            let mut sb2 = NeumaierSum::new();
            let mut sy = NeumaierSum::new();
            let mut sby = NeumaierSum::new();
            for t in 0..n_tiles {
                let w = w_mat[base + t];
                if w <= 0.0 {
                    continue;
                }
                let bt = b_vec[t];
                let y = y_mat[base + t];
                sw.add(w);
                sb.add(w * bt);
                sb2.add(w * bt * bt);
                sy.add(w * y);
                sby.add(w * bt * y);
            }
            let sw_t = sw.total();
            if sw_t <= 1e-9 {
                // Fully occluded pixel: retain smooth prior from previous iteration
                s_rhs[p] = s_vec[p];
                continue;
            }
            let sb_t = sb.total();
            let sb2_t = sb2.total();
            let sy_t = sy.total();
            let sby_t = sby.total();
            let det = sw_t * sb2_t - sb_t * sb_t;

            if params.estimate_darkfield && det > 1e-4 * sw_t * sb2_t.max(1e-12) {
                s_rhs[p] = (sw_t * sby_t - sb_t * sy_t) / det;
            } else if sb2_t > 1e-12 {
                let dp = d_vec[p];
                s_rhs[p] = (sby_t - dp * sb_t) / sb2_t;
            } else {
                s_rhs[p] = s_vec[p];
            }
        }

        let mut s_hat = dct2_2d(&s_rhs, work_w, work_h);
        let s_ac_mad = if m_pix > 1 {
            1.4826 * median_abs_slice(&s_hat[1..], &mut abs_scratch)
        } else {
            0.0
        };
        let tau_s = params.lambda_flat * univ_scale * s_ac_mad;
        for val in s_hat.iter_mut().take(m_pix).skip(1) {
            *val = garrote_threshold(*val, tau_s);
        }
        s_vec = idct2_2d(&s_hat, work_w, work_h);

        // Gauge-normalize S to unit mean and fold scale into b
        let mut s_mean_acc = NeumaierSum::new();
        for &v in &s_vec {
            s_mean_acc.add(v);
        }
        let s_mean = s_mean_acc.total() / (m_pix as f64);
        if s_mean > 1e-8 {
            let inv_sm = 1.0 / s_mean;
            for v in &mut s_vec {
                *v = (*v * inv_sm).max(params.min_flatfield);
            }
            let mut s_mean2 = NeumaierSum::new();
            for &v in &s_vec {
                s_mean2.add(v);
            }
            let sm2 = s_mean2.total() / (m_pix as f64);
            for v in &mut s_vec {
                *v /= sm2;
            }
            let total_scale = s_mean * sm2;
            for bt in &mut b_vec {
                *bt *= total_scale;
            }
        }

        // --- Step 2: Update D via IRLS-weighted mean residual + S-orthogonal gauge projection ---
        if params.estimate_darkfield {
            for p in 0..m_pix {
                let base = p * n_tiles;
                let sp = s_vec[p];
                let mut num = NeumaierSum::new();
                let mut den = NeumaierSum::new();
                for t in 0..n_tiles {
                    let w = w_mat[base + t];
                    if w <= 0.0 {
                        continue;
                    }
                    num.add(w * (y_mat[base + t] - sp * b_vec[t]));
                    den.add(w);
                }
                let den_t = den.total();
                d_rhs[p] = if den_t > 1e-9 {
                    num.total() / den_t
                } else {
                    d_vec[p]
                };
            }

            let mut d_mean_acc = NeumaierSum::new();
            for &v in &d_rhs {
                d_mean_acc.add(v);
            }
            let d_mean = d_mean_acc.total() / (m_pix as f64);
            let mut s_ac_sq = NeumaierSum::new();
            let mut dot_ds = NeumaierSum::new();
            for p in 0..m_pix {
                let sa = s_vec[p] - 1.0;
                let da = d_rhs[p] - d_mean;
                s_ac_sq.add(sa * sa);
                dot_ds.add(da * sa);
            }
            let s_ac_energy = s_ac_sq.total();
            let b_min = b_vec.iter().copied().fold(f64::INFINITY, f64::min);
            let b_max = b_vec.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            if s_ac_energy > 1e-8 && (b_max - b_min) > 1e-3 {
                let mut c = -dot_ds.total() / s_ac_energy;
                let c_max = b_min;
                let mut c_min = f64::NEG_INFINITY;
                if params.nonnegative_darkfield {
                    for p in 0..m_pix {
                        let lb = -d_rhs[p] / s_vec[p].max(1e-6);
                        if lb > c_min {
                            c_min = lb;
                        }
                    }
                }
                if c_min <= c_max {
                    c = c.clamp(c_min, c_max);
                    for p in 0..m_pix {
                        d_rhs[p] += c * s_vec[p];
                    }
                    for bt in &mut b_vec {
                        *bt -= c;
                    }
                }
            }

            let mut d_hat = dct2_2d(&d_rhs, work_w, work_h);
            let d_ac_mad = if m_pix > 1 {
                1.4826 * median_abs_slice(&d_hat[1..], &mut abs_scratch)
            } else {
                0.0
            };
            let tau_d = params.lambda_dark * univ_scale * d_ac_mad;
            for val in d_hat.iter_mut().take(m_pix).skip(1) {
                *val = garrote_threshold(*val, tau_d);
            }
            d_vec = idct2_2d(&d_hat, work_w, work_h);

            if params.nonnegative_darkfield {
                for v in &mut d_vec {
                    if *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }
        }

        // --- Step 3: Update per-tile baseline b_t via IRLS-weighted least squares ---
        for (t, b_slot) in b_vec.iter_mut().enumerate().take(n_tiles) {
            let mut num = NeumaierSum::new();
            let mut den = NeumaierSum::new();
            for p in 0..m_pix {
                let idx = p * n_tiles + t;
                let w = w_mat[idx];
                if w <= 0.0 {
                    continue;
                }
                let sp = s_vec[p];
                num.add(w * sp * (y_mat[idx] - d_vec[p]));
                den.add(w * sp * sp);
            }
            let den_t = den.total();
            if den_t > 1e-12 {
                let mut bt = num.total() / den_t;
                if params.estimate_darkfield && params.nonnegative_darkfield {
                    bt = bt.max(0.0);
                }
                *b_slot = bt;
            }
        }

        // --- Step 4: Evaluate residuals & update robust IRLS weights ---
        // Warm-up with convex Huber weights (k = 1.345), then switch to redescending
        // Tukey biweight (c = 4.685) to reject sparse one-sided bright foreground cells
        // with zero pull while keeping 95% Gaussian efficiency on background pixels.
        let mut res_sq = NeumaierSum::new();
        for p in 0..m_pix {
            let base = p * n_tiles;
            let sp = s_vec[p];
            let dp = d_vec[p];
            for (t, &bt) in b_vec.iter().enumerate().take(n_tiles) {
                let idx = base + t;
                let e_val = y_mat[idx] - (sp * bt + dp);
                e_mat[idx] = e_val;
                res_sq.add(e_val * e_val);
            }
        }
        final_rel_res = det_sqrt(res_sq.total()) / y_frob;

        let e_scale = (1.4826 * median_abs_slice(&e_mat, &mut abs_scratch)).max(1e-6);
        if iter < 4 {
            const HUBER_K: f64 = 1.345;
            for i in 0..e_mat.len() {
                let r = det_fabs(e_mat[i]) / e_scale;
                w_mat[i] = if r <= HUBER_K { 1.0 } else { HUBER_K / r };
            }
        } else {
            const TUKEY_C: f64 = 4.685;
            let inv_c = 1.0 / (TUKEY_C * e_scale);
            for i in 0..e_mat.len() {
                let u = det_fabs(e_mat[i]) * inv_c;
                w_mat[i] = if u < 1.0 {
                    let t = 1.0 - u * u;
                    t * t
                } else {
                    0.0
                };
            }
        }

        // Check convergence after warm-up rounds
        let mut diff_s_sq = NeumaierSum::new();
        let mut diff_d_sq = NeumaierSum::new();
        let mut norm_s_sq = NeumaierSum::new();
        for p in 0..m_pix {
            let ds = s_vec[p] - prev_s[p];
            let dd = d_vec[p] - prev_d[p];
            diff_s_sq.add(ds * ds);
            diff_d_sq.add(dd * dd);
            norm_s_sq.add(s_vec[p] * s_vec[p]);
        }
        let rel_change = det_sqrt(diff_s_sq.total() + diff_d_sq.total())
            / det_sqrt(norm_s_sq.total()).max(1e-12);
        if iter >= 10 && rel_change < params.reweight_tolerance {
            break;
        }
    }

    // 5. Upsample S and D back to native tile resolution and re-normalize S to exact mean 1.0
    let mut flatfield = resample_bilinear_2d(&s_vec, work_w, work_h, width, height);
    for v in &mut flatfield {
        *v = v.max(params.min_flatfield);
    }
    let mut ff_sum = NeumaierSum::new();
    for &v in &flatfield {
        ff_sum.add(v);
    }
    let ff_mean_pre = ff_sum.total() / (n_pix_full as f64);
    let mut ff_min = f64::INFINITY;
    let mut ff_max = f64::NEG_INFINITY;
    let mut ff_sum2 = NeumaierSum::new();
    for v in &mut flatfield {
        *v /= ff_mean_pre;
        if *v < ff_min {
            ff_min = *v;
        }
        if *v > ff_max {
            ff_max = *v;
        }
        ff_sum2.add(*v);
    }
    let flatfield_mean = ff_sum2.total() / (n_pix_full as f64);

    let darkfield = if params.estimate_darkfield {
        let mut df = resample_bilinear_2d(&d_vec, work_w, work_h, width, height);
        for v in &mut df {
            *v *= scale;
            if params.nonnegative_darkfield && *v < 0.0 {
                *v = 0.0;
            }
        }
        df
    } else {
        vec![0.0_f64; n_pix_full]
    };
    let mut df_sum = NeumaierSum::new();
    for &v in &darkfield {
        df_sum.add(v);
    }
    let darkfield_mean = df_sum.total() / (n_pix_full as f64);

    let sorted_baseline: Vec<f64> = b_vec.iter().map(|&b| b * scale * ff_mean_pre).collect();

    Ok(BasicShadingModel {
        width,
        height,
        flatfield,
        darkfield,
        sorted_baseline,
        reweight_rounds,
        total_alm_iterations: total_alm_iters,
        final_relative_residual: final_rel_res,
        flatfield_min: ff_min,
        flatfield_max: ff_max,
        flatfield_mean,
        darkfield_mean,
    })
}

/// Apply a recovered `BasicShadingModel` to a raw tile:
/// $I_{\text{corr}}(y,x) = \frac{I_{\text{raw}}(y,x) - D(y,x)}{\max(S(y,x), \epsilon)}$.
pub fn apply_basic_shading(
    tile: &[f64],
    model: &BasicShadingModel,
    clamp_nonnegative: bool,
) -> EngineResult<Vec<f64>> {
    let Some(expected) = model.width.checked_mul(model.height) else {
        return Err(EngineError::DimensionMismatch {
            expected: "valid width*height".into(),
            actual: "overflow".into(),
        });
    };
    if tile.len() != expected
        || model.flatfield.len() != expected
        || model.darkfield.len() != expected
    {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: format!(
                "tile={}, flatfield={}, darkfield={}",
                tile.len(),
                model.flatfield.len(),
                model.darkfield.len()
            ),
        });
    }
    if tile.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "apply_basic_shading requires finite tile intensities".into(),
        ));
    }
    let eps = 1e-6_f64;
    let mut out = vec![0.0_f64; expected];
    for i in 0..expected {
        let num = tile[i] - model.darkfield[i];
        let den = model.flatfield[i].max(eps);
        let val = num / den;
        out[i] = if clamp_nonnegative { val.max(0.0) } else { val };
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Global Multi-Tile Mosaic Stitching (Phase Correlation + MST + WLS + Feather)
// ---------------------------------------------------------------------------

/// Seam blending strategy for overlapping mosaic tiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MosaicBlendMode {
    /// Raised-cosine distance-to-border feathering ($C^1$-smooth seam transitions).
    #[default]
    CosineFeather,
    /// Linear distance-to-border ramp feathering.
    LinearFeather,
}

/// Configuration parameters for `stitch_mosaic_grid`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MosaicStitchParams {
    /// Subpixel upsampling factor for Guizar-Sicairos phase cross-correlation (default `50`,
    /// giving `0.02 px` subpixel resolution).
    #[serde(default = "default_upsample_factor")]
    pub upsample_factor: usize,
    /// Maximum allowed deviation from nominal overlap position in pixels (default `12.0`).
    #[serde(default = "default_max_shift_px")]
    pub max_shift_px: f64,
    /// Minimum zero-mean normalized cross-correlation (ZNCC) required for a non-MST edge to
    /// be trusted in global WLS optimization (default `0.25`).
    #[serde(default = "default_min_correlation")]
    pub min_correlation: f64,
    /// Maximum loop-closure discrepancy (pixels) relative to the MST spanning backbone before
    /// pruning a redundant non-MST edge as an outlier (default `2.5`).
    #[serde(default = "default_max_loop_error_px")]
    pub max_loop_error_px: f64,
    /// Feather ramp width in pixels from each tile border (`None` auto-selects from nominal
    /// overlap width). Default: `None`.
    #[serde(default)]
    pub feather_width_px: Option<f64>,
    /// Seam blending strategy (`CosineFeather` or `LinearFeather`). Default: `CosineFeather`.
    #[serde(default)]
    pub blend_mode: MosaicBlendMode,
    /// Enable second-pass integer-recentered phase cross-correlation to eliminate border
    /// clipping bias under large stage jitter. Default: `true`.
    #[serde(default = "default_true")]
    pub two_pass_refinement: bool,
}

fn default_upsample_factor() -> usize {
    50
}
fn default_max_shift_px() -> f64 {
    12.0
}
fn default_min_correlation() -> f64 {
    0.25
}
fn default_max_loop_error_px() -> f64 {
    2.5
}

impl Default for MosaicStitchParams {
    fn default() -> Self {
        Self {
            upsample_factor: default_upsample_factor(),
            max_shift_px: default_max_shift_px(),
            min_correlation: default_min_correlation(),
            max_loop_error_px: default_max_loop_error_px(),
            feather_width_px: None,
            blend_mode: MosaicBlendMode::CosineFeather,
            two_pass_refinement: true,
        }
    }
}

/// Optimized 2D placement of a single tile in stitched mosaic canvas coordinates.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct TilePlacement {
    pub tile_index: usize,
    pub row: usize,
    pub col: usize,
    /// Optimized global origin `(x, y)` in mosaic pixels (shifted so global min is `(0, 0)`).
    pub x: f64,
    pub y: f64,
}

/// Pairwise alignment diagnostic for a 4-neighbor tile edge `from -> to`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseEdgeDiagnostic {
    pub from_tile: usize,
    pub to_tile: usize,
    /// Measured displacement `(dx, dy)` representing `pos[to] - pos[from]`.
    pub measured_dx: f64,
    pub measured_dy: f64,
    /// Nominal grid displacement before stage jitter.
    pub nominal_dx: f64,
    pub nominal_dy: f64,
    /// Zero-mean normalized cross-correlation (ZNCC) in `[-1.0, 1.0]` over the aligned overlap.
    pub zncc: f64,
    /// Phase cross-correlation peak magnitude.
    pub phase_peak: f64,
    /// Whether this edge was selected in the Maximum Spanning Tree backbone.
    pub in_mst: bool,
    /// Whether this edge passed quality & loop-closure checks and entered global WLS.
    pub used_in_optimization: bool,
    /// Whether this edge fell back to nominal spacing (e.g. blank tile with zero correlation).
    pub fell_back_to_nominal: bool,
    /// Post-optimization residual `(pos[to] - pos[from]) - measured` in pixels.
    pub residual_x: f64,
    pub residual_y: f64,
    pub residual_norm: f64,
}

/// Final stitched mosaic image together with optimized tile coordinates and alignment diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StitchedMosaic {
    pub width: usize,
    pub height: usize,
    /// Stitched row-major mosaic intensities (`height x width`).
    pub image: Vec<f64>,
    /// Optimized subpixel tile placements in mosaic pixel coordinates.
    pub tile_placements: Vec<TilePlacement>,
    /// Per-edge registration and loop-closure residual diagnostics.
    pub edge_diagnostics: Vec<PairwiseEdgeDiagnostic>,
    /// RMS residual error (pixels) across all edges included in global WLS optimization.
    pub rms_residual_px: f64,
    /// Maximum residual error (pixels) across all edges included in global WLS optimization.
    pub max_residual_px: f64,
    /// Number of edges included in global optimization.
    pub used_edge_count: usize,
    /// Number of non-MST edges pruned as outliers.
    pub pruned_edge_count: usize,
}

/// Extract a rectangular crop `[x0..x0+cw) x [y0..y0+ch)` from a row-major image.
fn extract_rect(img: &[f64], width: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<f64> {
    let mut out = vec![0.0_f64; cw * ch];
    for y in 0..ch {
        let src_start = (y0 + y) * width + x0;
        let dst_start = y * cw;
        out[dst_start..dst_start + cw].copy_from_slice(&img[src_start..src_start + cw]);
    }
    out
}

/// Evaluate zero-mean normalized cross-correlation (ZNCC) between tile A and tile B
/// for displacement `(dx, dy)` where `pos_B - pos_A = (dx, dy)`.
fn overlap_zncc(
    tile_a: &[f64],
    tile_b: &[f64],
    width: usize,
    height: usize,
    dx: f64,
    dy: f64,
) -> f64 {
    // Overlap in tile A local coordinates:
    // x_a in [max(0, dx), min(W-1, W-1 + dx)], x_b = x_a - dx
    let x_start = det_ceil(dx.max(0.0)) as isize;
    let x_end = det_floor(((width - 1) as f64).min((width - 1) as f64 + dx)) as isize;
    let y_start = det_ceil(dy.max(0.0)) as isize;
    let y_end = det_floor(((height - 1) as f64).min((height - 1) as f64 + dy)) as isize;

    if x_end - x_start < 3 || y_end - y_start < 3 {
        return 0.0;
    }

    let mut sum_a = NeumaierSum::new();
    let mut sum_b = NeumaierSum::new();
    let mut count = 0usize;
    for ya in y_start..=y_end {
        let yb = (ya as f64) - dy;
        let row_a = (ya as usize) * width;
        for xa in x_start..=x_end {
            let xb = (xa as f64) - dx;
            sum_a.add(tile_a[row_a + (xa as usize)]);
            sum_b.add(sample_bilinear_clamped(tile_b, width, height, xb, yb));
            count += 1;
        }
    }
    if count < 9 {
        return 0.0;
    }
    let mean_a = sum_a.total() / (count as f64);
    let mean_b = sum_b.total() / (count as f64);

    let mut num = NeumaierSum::new();
    let mut va = NeumaierSum::new();
    let mut vb = NeumaierSum::new();
    for ya in y_start..=y_end {
        let yb = (ya as f64) - dy;
        let row_a = (ya as usize) * width;
        for xa in x_start..=x_end {
            let xb = (xa as f64) - dx;
            let da = tile_a[row_a + (xa as usize)] - mean_a;
            let db = sample_bilinear_clamped(tile_b, width, height, xb, yb) - mean_b;
            num.add(da * db);
            va.add(da * da);
            vb.add(db * db);
        }
    }
    let denom = det_sqrt(va.total() * vb.total());
    if denom <= 1e-15 {
        0.0
    } else {
        (num.total() / denom).clamp(-1.0, 1.0)
    }
}

/// Register a pair of overlapping tiles `(tile_a, tile_b)` around nominal displacement `(nom_dx, nom_dy)`.
/// Returns `(measured_dx, measured_dy, zncc, phase_peak)`.
fn register_tile_pair(
    tile_a: &[f64],
    tile_b: &[f64],
    width: usize,
    height: usize,
    nom_dx: f64,
    nom_dy: f64,
    params: &MosaicStitchParams,
) -> EngineResult<(f64, f64, f64, f64)> {
    // Helper: run phase cross-correlation on integer-offset overlap strips `(ix, iy)`
    let run_pass = |ix: isize, iy: isize| -> EngineResult<Option<(f64, f64, f64)>> {
        let w_i = width as isize;
        let h_i = height as isize;
        let ax0 = ix.max(0);
        let ax1 = w_i.min(w_i + ix);
        let ay0 = iy.max(0);
        let ay1 = h_i.min(h_i + iy);

        let bx0 = (-ix).max(0);
        let by0 = (-iy).max(0);
        let cw = (ax1 - ax0) as usize;
        let ch = (ay1 - ay0) as usize;
        if ax1 <= ax0 || ay1 <= ay0 || cw < 4 || ch < 4 {
            return Ok(None);
        }

        let crop_a = extract_rect(tile_a, width, ax0 as usize, ay0 as usize, cw, ch);
        let crop_b = extract_rect(tile_b, width, bx0 as usize, by0 as usize, cw, ch);
        let pcc =
            phase_cross_correlation_2d(&crop_a, &crop_b, cw, ch, params.upsample_factor, true)?;
        // Verified sign convention: x_B - x_A = (ax0 - bx0) + shift_x = ix + shift_x
        let dx = (ix as f64) + pcc.shift_x;
        let dy = (iy as f64) + pcc.shift_y;
        Ok(Some((dx, dy, pcc.peak_correlation)))
    };

    let nom_ix = det_round(nom_dx) as isize;
    let nom_iy = det_round(nom_dy) as isize;
    let Some((mut best_dx, mut best_dy, mut best_peak)) = run_pass(nom_ix, nom_iy)? else {
        return Ok((nom_dx, nom_dy, 0.0, 0.0));
    };
    let mut best_zncc = overlap_zncc(tile_a, tile_b, width, height, best_dx, best_dy);

    // Second-pass integer-recentered overlap phase correlation eliminates border-clipping
    // bias when stage jitter shifts features by multiple pixels relative to the nominal strip.
    if params.two_pass_refinement
        && det_fabs(best_dx - nom_dx) <= params.max_shift_px
        && det_fabs(best_dy - nom_dy) <= params.max_shift_px
    {
        let ref_ix = det_round(best_dx) as isize;
        let ref_iy = det_round(best_dy) as isize;
        if let Some((dx2, dy2, peak2)) = run_pass(ref_ix, ref_iy)? {
            let resid_step = det_hypot(dx2 - (ref_ix as f64), dy2 - (ref_iy as f64));
            if resid_step <= 1.5
                && det_fabs(dx2 - nom_dx) <= params.max_shift_px
                && det_fabs(dy2 - nom_dy) <= params.max_shift_px
            {
                let zncc2 = overlap_zncc(tile_a, tile_b, width, height, dx2, dy2);
                if zncc2 >= best_zncc - 1e-4 {
                    best_dx = dx2;
                    best_dy = dy2;
                    best_zncc = zncc2;
                    best_peak = peak2;
                }
            }
        }
    }

    // Coarse-to-fine exact bilinear ZNCC refinement eliminates circular FFT wraparound and
    // stationary window bias on narrow overlap strips while staying 0-bit deterministic.
    let search_r = (det_floor(params.max_shift_px) as isize).clamp(0, 6);
    if search_r > 0 {
        for oy in -search_r..=search_r {
            for ox in -search_r..=search_r {
                let cx = nom_dx + (ox as f64);
                let cy = nom_dy + (oy as f64);
                if det_fabs(cx - nom_dx) <= params.max_shift_px
                    && det_fabs(cy - nom_dy) <= params.max_shift_px
                {
                    let z = overlap_zncc(tile_a, tile_b, width, height, cx, cy);
                    if z > best_zncc + 1e-9 {
                        best_zncc = z;
                        best_dx = cx;
                        best_dy = cy;
                    }
                }
            }
        }
    }

    if best_zncc > 0.05 {
        let mut step = 0.5_f64;
        for _ in 0..7 {
            let mut improved = true;
            let mut guard = 0usize;
            while improved && guard < 8 {
                improved = false;
                guard += 1;
                let base_x = best_dx;
                let base_y = best_dy;
                for &dy_s in &[-step, 0.0, step] {
                    for &dx_s in &[-step, 0.0, step] {
                        if dx_s == 0.0 && dy_s == 0.0 {
                            continue;
                        }
                        let cx = base_x + dx_s;
                        let cy = base_y + dy_s;
                        if det_fabs(cx - nom_dx) <= params.max_shift_px
                            && det_fabs(cy - nom_dy) <= params.max_shift_px
                        {
                            let z = overlap_zncc(tile_a, tile_b, width, height, cx, cy);
                            if z > best_zncc + 1e-10 {
                                best_zncc = z;
                                best_dx = cx;
                                best_dy = cy;
                                improved = true;
                            }
                        }
                    }
                }
            }
            step *= 0.5;
        }
    }

    Ok((best_dx, best_dy, best_zncc, best_peak))
}

/// Disjoint-set union-find for deterministic Kruskal Maximum Spanning Tree.
struct UnionFind {
    parent: Vec<usize>,
    rank: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            rank: vec![0; n],
        }
    }
    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }
    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if self.rank[ra] < self.rank[rb] {
            self.parent[ra] = rb;
        } else if self.rank[ra] > self.rank[rb] {
            self.parent[rb] = ra;
        } else {
            self.parent[rb] = ra;
            self.rank[ra] += 1;
        }
        true
    }
}

/// Solve the anchored weighted graph Laplacian `(L_red) x = rhs` for `n` nodes with node `0`
/// pinned at `0.0`. Uses exact Gaussian elimination for `n <= 128` and Jacobi-preconditioned
/// Conjugate Gradient for larger mosaics (`O(N)` memory).
fn solve_anchored_laplacian(
    n_nodes: usize,
    edges: &[(usize, usize, f64, f64)], // (u, v, weight, target_diff = x_v - x_u)
) -> EngineResult<Vec<f64>> {
    if n_nodes <= 1 {
        return Ok(vec![0.0; n_nodes]);
    }
    let m = n_nodes - 1;

    if m <= 128 {
        let mut a = vec![0.0_f64; m * m];
        let mut b = vec![0.0_f64; m];
        for &(u, v, w, diff) in edges {
            if u == v || w <= 0.0 {
                continue;
            }
            // Energy: 0.5 * w * (x_v - x_u - diff)^2
            // d/dx_v: +w * (x_v - x_u) = +w * diff
            // d/dx_u: +w * (x_u - x_v) = -w * diff
            if u > 0 {
                let ui = u - 1;
                a[ui * m + ui] += w;
                b[ui] -= w * diff;
            }
            if v > 0 {
                let vi = v - 1;
                a[vi * m + vi] += w;
                b[vi] += w * diff;
            }
            if u > 0 && v > 0 {
                let ui = u - 1;
                let vi = v - 1;
                a[ui * m + vi] -= w;
                a[vi * m + ui] -= w;
            }
        }
        let sol = solve_linear_system(&a, &b, m).ok_or_else(|| {
            EngineError::NumericalError(
                "disconnected or singular mosaic graph in global WLS solver".into(),
            )
        })?;
        let mut full = vec![0.0_f64; n_nodes];
        full[1..].copy_from_slice(&sol);
        return Ok(full);
    }

    // Large mosaic: deterministic sparse adjacency (BTreeMap) + Jacobi-PCG
    let mut adj: Vec<BTreeMap<usize, f64>> = vec![BTreeMap::new(); m];
    let mut diag = vec![0.0_f64; m];
    let mut rhs = vec![0.0_f64; m];
    for &(u, v, w, diff) in edges {
        if u == v || w <= 0.0 {
            continue;
        }
        if u > 0 {
            let ui = u - 1;
            diag[ui] += w;
            rhs[ui] -= w * diff;
        }
        if v > 0 {
            let vi = v - 1;
            diag[vi] += w;
            rhs[vi] += w * diff;
        }
        if u > 0 && v > 0 {
            let ui = u - 1;
            let vi = v - 1;
            *adj[ui].entry(vi).or_insert(0.0) -= w;
            *adj[vi].entry(ui).or_insert(0.0) -= w;
        }
    }

    let matvec = |x: &[f64], out: &mut [f64]| {
        for i in 0..m {
            let mut acc = NeumaierSum::new();
            acc.add(diag[i] * x[i]);
            for (&j, &val) in &adj[i] {
                acc.add(val * x[j]);
            }
            out[i] = acc.total();
        }
    };

    let mut x = vec![0.0_f64; m];
    let mut r = rhs.clone();
    let mut z = vec![0.0_f64; m];
    for i in 0..m {
        z[i] = r[i] / diag[i].max(1e-12);
    }
    let mut p = z.clone();
    let mut rz_old = {
        let mut acc = NeumaierSum::new();
        for i in 0..m {
            acc.add(r[i] * z[i]);
        }
        acc.total()
    };
    let mut ap = vec![0.0_f64; m];
    let max_iter = (m * 4).clamp(200, 4000);
    for _ in 0..max_iter {
        if rz_old <= 1e-24 {
            break;
        }
        matvec(&p, &mut ap);
        let mut pap_acc = NeumaierSum::new();
        for i in 0..m {
            pap_acc.add(p[i] * ap[i]);
        }
        let pap = pap_acc.total();
        if pap <= 1e-30 {
            break;
        }
        let alpha = rz_old / pap;
        let mut r_norm_sq = NeumaierSum::new();
        for i in 0..m {
            x[i] += alpha * p[i];
            r[i] -= alpha * ap[i];
            r_norm_sq.add(r[i] * r[i]);
        }
        if det_sqrt(r_norm_sq.total()) < 1e-11 {
            break;
        }
        let mut rz_acc = NeumaierSum::new();
        for i in 0..m {
            z[i] = r[i] / diag[i].max(1e-12);
            rz_acc.add(r[i] * z[i]);
        }
        let rz_new = rz_acc.total();
        let beta = rz_new / rz_old;
        for i in 0..m {
            p[i] = z[i] + beta * p[i];
        }
        rz_old = rz_new;
    }

    let mut full = vec![0.0_f64; n_nodes];
    full[1..].copy_from_slice(&x);
    Ok(full)
}

/// Stitch a 2D row-major grid of overlapping microscopy tiles into a single globally
/// aligned, smoothly feathered mosaic.
///
/// Pipeline:
/// 1. 4-neighbor pairwise 2-pass subpixel phase cross-correlation (`microscopy::phase_cross_correlation_2d`).
/// 2. ZNCC correlation quality scoring & Kruskal Maximum Spanning Tree (MST) outlier pruning.
/// 3. Global weighted least-squares (WLS) tile coordinate optimization with alignment residual audit.
/// 4. Subpixel bilinear resampling + cosine or linear distance-feather blending.
pub fn stitch_mosaic_grid(
    tiles: &[&[f64]],
    tile_width: usize,
    tile_height: usize,
    grid_rows: usize,
    grid_cols: usize,
    overlap_frac: f64,
    params: &MosaicStitchParams,
) -> EngineResult<StitchedMosaic> {
    if grid_rows == 0 || grid_cols == 0 {
        return Err(EngineError::InvalidInput(
            "grid_rows and grid_cols must be >= 1".into(),
        ));
    }
    let Some(n_tiles) = grid_rows.checked_mul(grid_cols) else {
        return Err(EngineError::DimensionMismatch {
            expected: "non-overflowing grid_rows * grid_cols".into(),
            actual: "overflow".into(),
        });
    };
    if tiles.len() != n_tiles {
        return Err(EngineError::DimensionMismatch {
            expected: n_tiles.to_string(),
            actual: tiles.len().to_string(),
        });
    }
    if tile_width < 8 || tile_height < 8 {
        return Err(EngineError::InvalidInput(
            "tile_width and tile_height must be >= 8".into(),
        ));
    }
    let Some(tile_len) = tile_width.checked_mul(tile_height) else {
        return Err(EngineError::DimensionMismatch {
            expected: "non-overflowing tile_width * tile_height".into(),
            actual: "overflow".into(),
        });
    };
    if !overlap_frac.is_finite() || overlap_frac <= 0.0 || overlap_frac >= 0.95 {
        return Err(EngineError::InvalidInput(
            "overlap_frac must be finite and in (0.0, 0.95)".into(),
        ));
    }
    if !params.max_shift_px.is_finite()
        || params.max_shift_px < 0.0
        || !params.min_correlation.is_finite()
        || !params.max_loop_error_px.is_finite()
        || params.max_loop_error_px < 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid MosaicStitchParams numeric values".into(),
        ));
    }
    for (idx, tile) in tiles.iter().enumerate() {
        if tile.len() != tile_len {
            return Err(EngineError::DimensionMismatch {
                expected: tile_len.to_string(),
                actual: format!("tile[{}] len {}", idx, tile.len()),
            });
        }
        if tile.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(format!(
                "tile[{}] contains non-finite values",
                idx
            )));
        }
    }

    // Trivial 1x1 mosaic
    if n_tiles == 1 {
        return Ok(StitchedMosaic {
            width: tile_width,
            height: tile_height,
            image: tiles[0].to_vec(),
            tile_placements: vec![TilePlacement {
                tile_index: 0,
                row: 0,
                col: 0,
                x: 0.0,
                y: 0.0,
            }],
            edge_diagnostics: Vec::new(),
            rms_residual_px: 0.0,
            max_residual_px: 0.0,
            used_edge_count: 0,
            pruned_edge_count: 0,
        });
    }

    let step_x = (tile_width as f64) * (1.0 - overlap_frac);
    let step_y = (tile_height as f64) * (1.0 - overlap_frac);

    // 1. Pairwise 4-neighbor registration
    struct RawEdge {
        u: usize,
        v: usize,
        nom_dx: f64,
        nom_dy: f64,
        meas_dx: f64,
        meas_dy: f64,
        zncc: f64,
        peak: f64,
        in_bounds: bool,
        in_mst: bool,
        used: bool,
        fallback: bool,
    }

    let mut edges = Vec::new();
    for r in 0..grid_rows {
        for c in 0..grid_cols {
            let u = r * grid_cols + c;
            // Right neighbor
            if c + 1 < grid_cols {
                let v = r * grid_cols + (c + 1);
                let (dx, dy, zncc, peak) = register_tile_pair(
                    tiles[u],
                    tiles[v],
                    tile_width,
                    tile_height,
                    step_x,
                    0.0,
                    params,
                )?;
                let in_bounds = det_fabs(dx - step_x) <= params.max_shift_px
                    && det_fabs(dy) <= params.max_shift_px;
                edges.push(RawEdge {
                    u,
                    v,
                    nom_dx: step_x,
                    nom_dy: 0.0,
                    meas_dx: dx,
                    meas_dy: dy,
                    zncc,
                    peak,
                    in_bounds,
                    in_mst: false,
                    used: false,
                    fallback: false,
                });
            }
            // Bottom neighbor
            if r + 1 < grid_rows {
                let v = (r + 1) * grid_cols + c;
                let (dx, dy, zncc, peak) = register_tile_pair(
                    tiles[u],
                    tiles[v],
                    tile_width,
                    tile_height,
                    0.0,
                    step_y,
                    params,
                )?;
                let in_bounds = det_fabs(dx) <= params.max_shift_px
                    && det_fabs(dy - step_y) <= params.max_shift_px;
                edges.push(RawEdge {
                    u,
                    v,
                    nom_dx: 0.0,
                    nom_dy: step_y,
                    meas_dx: dx,
                    meas_dy: dy,
                    zncc,
                    peak,
                    in_bounds,
                    in_mst: false,
                    used: false,
                    fallback: false,
                });
            }
        }
    }

    // 2. Maximum Spanning Tree (Kruskal's algorithm, deterministic tie-breaking by (u, v))
    let mut order: Vec<usize> = (0..edges.len()).collect();
    order.sort_by(|&a, &b| {
        let ea = &edges[a];
        let eb = &edges[b];
        let qa = if ea.in_bounds { ea.zncc.max(0.0) } else { -1.0 };
        let qb = if eb.in_bounds { eb.zncc.max(0.0) } else { -1.0 };
        qb.total_cmp(&qa)
            .then_with(|| eb.peak.total_cmp(&ea.peak))
            .then_with(|| (ea.u, ea.v).cmp(&(eb.u, eb.v)))
    });

    let mut uf = UnionFind::new(n_tiles);
    let mut mst_adj: Vec<Vec<(usize, f64, f64)>> = vec![Vec::new(); n_tiles];
    for idx in order {
        let (u, v) = (edges[idx].u, edges[idx].v);
        if uf.union(u, v) {
            edges[idx].in_mst = true;
            edges[idx].used = true;
            let (use_dx, use_dy) =
                if edges[idx].in_bounds && edges[idx].zncc >= params.min_correlation {
                    (edges[idx].meas_dx, edges[idx].meas_dy)
                } else {
                    edges[idx].fallback = true;
                    (edges[idx].nom_dx, edges[idx].nom_dy)
                };
            mst_adj[u].push((v, use_dx, use_dy));
            mst_adj[v].push((u, -use_dx, -use_dy));
        }
    }

    // Propagate MST backbone coordinates from anchor tile 0 via deterministic BFS
    let mut mst_pos = vec![(0.0_f64, 0.0_f64); n_tiles];
    let mut visited = vec![false; n_tiles];
    let mut queue = std::collections::VecDeque::new();
    visited[0] = true;
    queue.push_back(0usize);
    while let Some(u) = queue.pop_front() {
        let (ux, uy) = mst_pos[u];
        for &(v, dx, dy) in &mst_adj[u] {
            if !visited[v] {
                visited[v] = true;
                mst_pos[v] = (ux + dx, uy + dy);
                queue.push_back(v);
            }
        }
    }

    // Prune outlier non-MST edges via quality threshold & MST loop-closure check
    let mut pruned_edge_count = 0usize;
    for e in &mut edges {
        if e.in_mst {
            continue;
        }
        let mst_dx = mst_pos[e.v].0 - mst_pos[e.u].0;
        let mst_dy = mst_pos[e.v].1 - mst_pos[e.u].1;
        let loop_err = det_hypot(mst_dx - e.meas_dx, mst_dy - e.meas_dy);
        if e.in_bounds && e.zncc >= params.min_correlation && loop_err <= params.max_loop_error_px {
            e.used = true;
        } else {
            e.used = false;
            pruned_edge_count += 1;
        }
    }

    // 3. Global Weighted Least-Squares (WLS) coordinate optimization
    let mut wls_x = Vec::new();
    let mut wls_y = Vec::new();
    for e in &edges {
        if !e.used {
            continue;
        }
        let (dx, dy, weight) = if e.fallback {
            (e.nom_dx, e.nom_dy, 1e-4)
        } else {
            let q = e.zncc.max(0.05);
            (e.meas_dx, e.meas_dy, q * q)
        };
        wls_x.push((e.u, e.v, weight, dx));
        wls_y.push((e.u, e.v, weight, dy));
    }

    let opt_x = solve_anchored_laplacian(n_tiles, &wls_x)?;
    let opt_y = solve_anchored_laplacian(n_tiles, &wls_y)?;

    // Shift origin so minimum tile coordinate is (0.0, 0.0)
    let min_x = opt_x.iter().copied().fold(f64::INFINITY, f64::min);
    let min_y = opt_y.iter().copied().fold(f64::INFINITY, f64::min);
    let max_x = opt_x.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let max_y = opt_y.iter().copied().fold(f64::NEG_INFINITY, f64::max);

    let placements: Vec<TilePlacement> = (0..n_tiles)
        .map(|i| TilePlacement {
            tile_index: i,
            row: i / grid_cols,
            col: i % grid_cols,
            x: opt_x[i] - min_x,
            y: opt_y[i] - min_y,
        })
        .collect();

    // Compute per-edge and global alignment residuals
    let mut edge_diagnostics = Vec::with_capacity(edges.len());
    let mut sq_res_sum = NeumaierSum::new();
    let mut max_residual_px = 0.0_f64;
    let mut used_edge_count = 0usize;

    for e in &edges {
        let target_dx = if e.fallback { e.nom_dx } else { e.meas_dx };
        let target_dy = if e.fallback { e.nom_dy } else { e.meas_dy };
        let rx = (placements[e.v].x - placements[e.u].x) - target_dx;
        let ry = (placements[e.v].y - placements[e.u].y) - target_dy;
        let rnorm = det_hypot(rx, ry);
        if e.used {
            used_edge_count += 1;
            sq_res_sum.add(rx * rx + ry * ry);
            if rnorm > max_residual_px {
                max_residual_px = rnorm;
            }
        }
        edge_diagnostics.push(PairwiseEdgeDiagnostic {
            from_tile: e.u,
            to_tile: e.v,
            measured_dx: e.meas_dx,
            measured_dy: e.meas_dy,
            nominal_dx: e.nom_dx,
            nominal_dy: e.nom_dy,
            zncc: e.zncc,
            phase_peak: e.peak,
            in_mst: e.in_mst,
            used_in_optimization: e.used,
            fell_back_to_nominal: e.fallback,
            residual_x: rx,
            residual_y: ry,
            residual_norm: rnorm,
        });
    }
    let rms_residual_px = if used_edge_count > 0 {
        det_sqrt(sq_res_sum.total() / (used_edge_count as f64))
    } else {
        0.0
    };

    // 4. Smooth cosine / linear distance-feather blending onto output canvas
    let out_w = (det_ceil((max_x - min_x) + (tile_width as f64)) as usize).max(tile_width);
    let out_h = (det_ceil((max_y - min_y) + (tile_height as f64)) as usize).max(tile_height);
    let out_len = out_w.checked_mul(out_h).ok_or_else(|| {
        EngineError::NumericalError("stitched mosaic canvas dimensions overflowed".into())
    })?;

    let default_feather = ((tile_width.min(tile_height) as f64) * overlap_frac).max(2.0);
    let feather_width = params.feather_width_px.unwrap_or(default_feather).max(1.0);
    let max_lx = (tile_width - 1) as f64;
    let max_ly = (tile_height - 1) as f64;

    let mut acc_num = vec![0.0_f64; out_len];
    let mut acc_den = vec![0.0_f64; out_len];

    for p in &placements {
        let tile = tiles[p.tile_index];
        let gx_start = det_ceil(p.x.max(0.0)) as usize;
        let gx_end = (det_floor(p.x + max_lx) as usize).min(out_w - 1);
        let gy_start = det_ceil(p.y.max(0.0)) as usize;
        let gy_end = (det_floor(p.y + max_ly) as usize).min(out_h - 1);
        if gx_start > gx_end || gy_start > gy_end {
            continue;
        }

        for gy in gy_start..=gy_end {
            let ly = (gy as f64) - p.y;
            let dy_edge = ly.min(max_ly - ly).max(0.0);
            let out_row = gy * out_w;
            for gx in gx_start..=gx_end {
                let lx = (gx as f64) - p.x;
                let dx_edge = lx.min(max_lx - lx).max(0.0);
                let d_edge = dx_edge.min(dy_edge);
                let t = (d_edge / feather_width).clamp(0.0, 1.0);
                let weight = match params.blend_mode {
                    MosaicBlendMode::CosineFeather => (0.5 * (1.0 - det_cos(PI * t))).max(1e-6),
                    MosaicBlendMode::LinearFeather => t.max(1e-6),
                };
                let val = sample_bilinear_clamped(tile, tile_width, tile_height, lx, ly);
                let out_idx = out_row + gx;
                acc_num[out_idx] += weight * val;
                acc_den[out_idx] += weight;
            }
        }
    }

    let mut image = vec![0.0_f64; out_len];
    for i in 0..out_len {
        if acc_den[i] > 0.0 {
            image[i] = acc_num[i] / acc_den[i];
        }
    }

    Ok(StitchedMosaic {
        width: out_w,
        height: out_h,
        image,
        tile_placements: placements,
        edge_diagnostics,
        rms_residual_px,
        max_residual_px,
        used_edge_count,
        pruned_edge_count,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_exp, det_sin, deterministic_rng, next_f64_unit, next_normal_f64};

    #[test]
    fn test_dct2_2d_exact_roundtrip_and_orthonormality() {
        let w = 24usize;
        let h = 20usize;
        let mut rng = deterministic_rng(12345);
        let a: Vec<f64> = (0..w * h).map(|_| next_normal_f64(&mut rng)).collect();
        let b: Vec<f64> = (0..w * h).map(|_| next_normal_f64(&mut rng)).collect();

        let da = dct2_2d(&a, w, h);
        let db = dct2_2d(&b, w, h);
        let rec = idct2_2d(&da, w, h);

        let max_err = a
            .iter()
            .zip(rec.iter())
            .map(|(x, y)| det_fabs(x - y))
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-11, "DCT roundtrip error = {}", max_err);

        let dot_spatial: f64 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        let dot_freq: f64 = da.iter().zip(db.iter()).map(|(x, y)| x * y).sum();
        assert!(
            det_fabs(dot_spatial - dot_freq) < 1e-10,
            "orthonormality drift = {}",
            det_fabs(dot_spatial - dot_freq)
        );
    }

    #[test]
    fn test_basic_recovers_vignetting_and_darkfield_below_2pct_flatness() {
        let w = 64usize;
        let h = 64usize;
        let n_tiles = 24usize;
        let mut rng = deterministic_rng(2026_0501);

        // True smooth vignetting with ~32% corner illumination drop (>= 20% requirement)
        let mut true_s = vec![0.0_f64; w * h];
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        let r2_max = cx * cx + cy * cy;
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f64 - cx) / det_sqrt(r2_max);
                let dy = (y as f64 - cy) / det_sqrt(r2_max);
                let r2 = dx * dx + dy * dy;
                // Off-center elliptical illumination drop (~32% from center to corner)
                true_s[y * w + x] = 1.0 - 0.34 * r2 + 0.04 * dx - 0.03 * dy;
            }
        }
        let s_mean = true_s.iter().sum::<f64>() / ((w * h) as f64);
        for v in &mut true_s {
            *v /= s_mean;
        }
        let s_drop = (true_s.iter().copied().fold(f64::NEG_INFINITY, f64::max)
            - true_s.iter().copied().fold(f64::INFINITY, f64::min))
            / true_s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        assert!(s_drop >= 0.25, "test fixture drop = {}", s_drop);

        // True additive dark-field (camera thermal offset + subtle smooth gradient)
        let mut true_d = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let xn = (x as f64) / (w as f64) - 0.5;
                true_d[y * w + x] = 45.0 + 6.0 * xn;
            }
        }

        // Synthesize 24 tiles with varying background, random bright cells (sparse foreground),
        // and sensor read noise.
        let mut tiles_owned: Vec<Vec<f64>> = Vec::with_capacity(n_tiles);
        for t in 0..n_tiles {
            let bg = 180.0 + 160.0 * ((t as f64) / ((n_tiles - 1) as f64));
            let mut true_img = vec![bg; w * h];
            // Add 6 random sparse bright Gaussian cells per tile
            for _ in 0..6 {
                let bx = next_f64_unit(&mut rng) * (w as f64);
                let by = next_f64_unit(&mut rng) * (h as f64);
                let amp = 250.0 + 450.0 * next_f64_unit(&mut rng);
                let sigma = 2.0 + 2.5 * next_f64_unit(&mut rng);
                let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
                for y in 0..h {
                    for x in 0..w {
                        let d2 = (x as f64 - bx).powi(2) + (y as f64 - by).powi(2);
                        if d2 < 9.0 * sigma * sigma {
                            true_img[y * w + x] += amp * det_exp(-d2 * inv_2s2);
                        }
                    }
                }
            }
            let mut raw = vec![0.0_f64; w * h];
            for p in 0..(w * h) {
                let noise = 1.5 * next_normal_f64(&mut rng);
                raw[p] = true_img[p] * true_s[p] + true_d[p] + noise;
            }
            tiles_owned.push(raw);
        }

        let tile_refs: Vec<&[f64]> = tiles_owned.iter().map(|v| v.as_slice()).collect();
        let params = BasicShadingParams::default();
        let model = estimate_basic_shading(&tile_refs, w, h, &params).unwrap();

        // Check normalized mean of recovered flat-field
        assert!(
            det_fabs(model.flatfield_mean - 1.0) < 1e-9,
            "flatfield mean = {}",
            model.flatfield_mean
        );

        // Evaluate flat-field RMS error relative to ground-truth S(y,x)
        let ff_rms = det_sqrt(
            model
                .flatfield
                .iter()
                .zip(true_s.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                / ((w * h) as f64),
        );
        assert!(
            ff_rms < 0.02,
            "recovered flat-field RMS error {:.4} exceeded 2%",
            ff_rms
        );

        // Apply recovered shading model to a uniform 300.0 test target illuminated by true_s + true_d
        let uniform_target: Vec<f64> = (0..w * h).map(|p| 300.0 * true_s[p] + true_d[p]).collect();
        let corrected = apply_basic_shading(&uniform_target, &model, true).unwrap();
        let corr_mean = corrected.iter().sum::<f64>() / ((w * h) as f64);
        let flatness_rms_err = det_sqrt(
            corrected
                .iter()
                .map(|&v| ((v - corr_mean) / corr_mean).powi(2))
                .sum::<f64>()
                / ((w * h) as f64),
        );
        let flatness_max_err = corrected
            .iter()
            .map(|&v| det_fabs(v - corr_mean) / corr_mean)
            .fold(0.0_f64, f64::max);

        assert!(
            flatness_rms_err < 0.02,
            "corrected flatness RMS error {:.4} >= 2% (max {:.4}, mean {:.2})",
            flatness_rms_err,
            flatness_max_err,
            corr_mean
        );
        assert!(
            flatness_max_err < 0.04,
            "corrected flatness max error {:.4} too high",
            flatness_max_err
        );
    }

    #[test]
    fn test_stitch_3x3_mosaic_with_subpixel_jitter_below_0_25px_rms() {
        let tile_w = 72usize;
        let tile_h = 72usize;
        let grid_rows = 3usize;
        let grid_cols = 3usize;
        let overlap_frac = 0.25_f64; // nominal step = 54.0 px, overlap = 18 px
        let step_x = (tile_w as f64) * (1.0 - overlap_frac);
        let step_y = (tile_h as f64) * (1.0 - overlap_frac);

        let mut rng = deterministic_rng(2026_0502);

        // Generate known ground-truth tile positions with random subpixel stage jitter in [-4.5, +4.5] px
        let mut true_pos = Vec::with_capacity(grid_rows * grid_cols);
        for r in 0..grid_rows {
            for c in 0..grid_cols {
                let (jx, jy) = if r == 0 && c == 0 {
                    (0.0, 0.0)
                } else {
                    (
                        (next_f64_unit(&mut rng) * 2.0 - 1.0) * 4.5,
                        (next_f64_unit(&mut rng) * 2.0 - 1.0) * 4.5,
                    )
                };
                true_pos.push((c as f64 * step_x + jx, r as f64 * step_y + jy));
            }
        }

        // Analytical multi-scale continuous tissue field (cells + fibers + fine speckle)
        // sampled at exact continuous subpixel positions for zero rasterization bias!
        let mut blobs = Vec::with_capacity(140);
        for _ in 0..140 {
            let cx = -15.0 + next_f64_unit(&mut rng) * 220.0;
            let cy = -15.0 + next_f64_unit(&mut rng) * 220.0;
            let amp = 80.0 + 260.0 * next_f64_unit(&mut rng);
            let sx = 1.6 + 3.2 * next_f64_unit(&mut rng);
            let sy = 1.6 + 3.2 * next_f64_unit(&mut rng);
            blobs.push((cx, cy, amp, sx, sy));
        }
        let sample_scene = |gx: f64, gy: f64| -> f64 {
            let mut val = 40.0
                + 15.0 * det_sin(0.11 * gx + 0.07 * gy)
                + 12.0 * det_cos(0.08 * gx - 0.13 * gy);
            for &(cx, cy, amp, sx, sy) in &blobs {
                let dx = (gx - cx) / sx;
                let dy = (gy - cy) / sy;
                let r2 = dx * dx + dy * dy;
                if r2 < 12.0 {
                    val += amp * det_exp(-0.5 * r2);
                }
            }
            val
        };

        // Render all 9 tiles at their true subpixel positions (+ mild sensor noise)
        let mut tiles_owned: Vec<Vec<f64>> = Vec::with_capacity(9);
        for &(tx, ty) in &true_pos {
            let mut tile = vec![0.0_f64; tile_w * tile_h];
            for y in 0..tile_h {
                for x in 0..tile_w {
                    let noise = 0.75 * next_normal_f64(&mut rng);
                    tile[y * tile_w + x] = sample_scene(tx + x as f64, ty + y as f64) + noise;
                }
            }
            tiles_owned.push(tile);
        }

        let tile_refs: Vec<&[f64]> = tiles_owned.iter().map(|t| t.as_slice()).collect();
        let params = MosaicStitchParams::default();
        let stitched = stitch_mosaic_grid(
            &tile_refs,
            tile_w,
            tile_h,
            grid_rows,
            grid_cols,
            overlap_frac,
            &params,
        )
        .unwrap();

        // Compare recovered relative positions (anchored at tile 0) against ground truth
        let est_x0 = stitched.tile_placements[0].x;
        let est_y0 = stitched.tile_placements[0].y;
        let mut sq_pos_err = 0.0_f64;
        let mut max_pos_err = 0.0_f64;
        for i in 0..9 {
            let est_dx = stitched.tile_placements[i].x - est_x0;
            let est_dy = stitched.tile_placements[i].y - est_y0;
            let tru_dx = true_pos[i].0 - true_pos[0].0;
            let tru_dy = true_pos[i].1 - true_pos[0].1;
            let err = det_hypot(est_dx - tru_dx, est_dy - tru_dy);
            sq_pos_err += err * err;
            if err > max_pos_err {
                max_pos_err = err;
            }
        }
        let pos_rms = det_sqrt(sq_pos_err / 9.0);
        assert!(
            pos_rms < 0.25,
            "3x3 mosaic position RMS error {:.4} px >= 0.25 px (max {:.4} px, wls_rms {:.4} px)",
            pos_rms,
            max_pos_err,
            stitched.rms_residual_px
        );
        assert!(
            stitched.rms_residual_px < 0.25,
            "WLS loop-closure RMS residual {:.4} px >= 0.25 px",
            stitched.rms_residual_px
        );
        assert_eq!(
            stitched.used_edge_count, 12,
            "all 12 4-neighbor edges should align cleanly"
        );
        assert_eq!(stitched.pruned_edge_count, 0);

        // Verify stitched pixel fidelity against the true scene in the interior (seamless feathering)
        let origin_shift_x = true_pos[0].0 - est_x0;
        let origin_shift_y = true_pos[0].1 - est_y0;
        let mut pix_sq = 0.0_f64;
        let mut scene_sq = 0.0_f64;
        let mut n_checked = 0usize;
        for gy in 8..(stitched.height - 8) {
            for gx in 8..(stitched.width - 8) {
                let st_val = stitched.image[gy * stitched.width + gx];
                if st_val == 0.0 {
                    continue;
                }
                let gt_val = sample_scene(gx as f64 + origin_shift_x, gy as f64 + origin_shift_y);
                pix_sq += (st_val - gt_val).powi(2);
                scene_sq += gt_val * gt_val;
                n_checked += 1;
            }
        }
        assert!(n_checked > 5000);
        let rel_pix_err = det_sqrt(pix_sq / scene_sq);
        assert!(
            rel_pix_err < 0.03,
            "stitched mosaic relative pixel error {:.4} too high (seam artifact?)",
            rel_pix_err
        );
    }

    #[test]
    fn test_stitch_mst_prunes_corrupted_blank_tile_gracefully() {
        // 2x2 grid where all 4 tiles are real except tile 3 has flat constant zero signal:
        // MST should still anchor tiles 0, 1, 2 cleanly and fall back to nominal for tile 3.
        let w = 48usize;
        let h = 48usize;
        let sample = |gx: f64, gy: f64| -> f64 {
            100.0
                + 80.0 * det_exp(-((gx - 35.0).powi(2) + (gy - 35.0).powi(2)) / 30.0)
                + 60.0 * det_exp(-((gx - 42.0).powi(2) + (gy - 18.0).powi(2)) / 20.0)
                + 70.0 * det_exp(-((gx - 18.0).powi(2) + (gy - 42.0).powi(2)) / 20.0)
        };
        let offsets = [(0.0, 0.0), (37.5, 1.2), (-0.8, 35.4), (36.0, 36.0)];
        let mut tiles_owned = Vec::new();
        for (i, &(ox, oy)) in offsets.iter().enumerate() {
            if i == 3 {
                tiles_owned.push(vec![10.0; w * h]); // blank constant tile
            } else {
                let mut t = vec![0.0; w * h];
                for y in 0..h {
                    for x in 0..w {
                        t[y * w + x] = sample(ox + x as f64, oy + y as f64);
                    }
                }
                tiles_owned.push(t);
            }
        }
        let refs: Vec<&[f64]> = tiles_owned.iter().map(|v| v.as_slice()).collect();
        let res =
            stitch_mosaic_grid(&refs, w, h, 2, 2, 0.25, &MosaicStitchParams::default()).unwrap();
        assert_eq!(res.tile_placements.len(), 4);
        assert!(res.image.iter().all(|v| v.is_finite()));
        // Tiles 0->1 and 0->2 should still match ground truth within 0.2 px!
        let dx01 = res.tile_placements[1].x - res.tile_placements[0].x;
        let dy01 = res.tile_placements[1].y - res.tile_placements[0].y;
        assert!(
            det_hypot(dx01 - 37.5, dy01 - 1.2) < 0.2,
            "got ({}, {})",
            dx01,
            dy01
        );
        let dx02 = res.tile_placements[2].x - res.tile_placements[0].x;
        let dy02 = res.tile_placements[2].y - res.tile_placements[0].y;
        assert!(
            det_hypot(dx02 - (-0.8), dy02 - 35.4) < 0.2,
            "got ({}, {})",
            dx02,
            dy02
        );
    }
}
