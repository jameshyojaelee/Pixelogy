//! Pure-Rust, `libm`-deterministic Multi-Scale 2D & 3D Frangi Vesselness / Tubeness Filter.
//!
//! Implements Frangi et al. (1998, MICCAI, LNCS 1496:130–137) multiscale Hessian vessel
//! enhancement for both 2D planes and anisotropic 3D volumes:
//! - Separable physical-coordinate Gaussian & Gaussian derivative kernels (0th, 1st, 2nd order)
//!   with Lindeberg $\sigma^2$ scale normalization across user-specified `sigmas`.
//! - Analytic closed-form 2×2 and 3×3 symmetric Hessian eigenvalue solvers strictly backed by
//!   `libm` (`sqrt`, `hypot`, `acos`, `cos`) for 0-bit native <-> WASM parity.
//! - Full Frangi parameterization (`alpha`, `beta`, `gamma` / per-scale auto-`c`, bright vs dark
//!   tubes), emitting continuous vesselness in `[0, 1]` (`Vec<f32>`) and a per-voxel best-scale map.

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_ceil, det_cos, det_exp, det_fabs, det_hypot, det_sqrt, NeumaierSum, TAU};

// ---------------------------------------------------------------------------
// 1. Analytic 2x2 & 3x3 Symmetric Eigenvalue Solvers (100% `libm`)
// ---------------------------------------------------------------------------

/// Analytic eigenvalues of a 2×2 symmetric matrix `[[hxx, hxy], [hxy, hyy]]`,
/// sorted by ascending absolute value: `|lambda_1| <= |lambda_2|`.
#[inline]
pub fn symmetric_eigenvalues_2x2(hxx: f64, hxy: f64, hyy: f64) -> [f64; 2] {
    let trace = hxx + hyy;
    let diff = hxx - hyy;
    let disc = det_hypot(diff, 2.0 * hxy);
    let e1 = 0.5 * (trace - disc);
    let e2 = 0.5 * (trace + disc);
    if det_fabs(e1) <= det_fabs(e2) {
        [e1, e2]
    } else {
        [e2, e1]
    }
}

/// Analytic eigenvalues of a 3×3 symmetric matrix
/// `[[a00, a01, a02], [a01, a11, a12], [a02, a12, a22]]` via Smith (1961) / Kopp (2008)
/// trigonometric Cardano formula, sorted descending: `e1 >= e2 >= e3`.
#[inline]
pub fn symmetric_eigenvalues_3x3_descending(
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
) -> [f64; 3] {
    let p1 = a01 * a01 + a02 * a02 + a12 * a12;
    let diag_sq = a00 * a00 + a11 * a11 + a22 * a22;
    if p1 <= 1e-30 * diag_sq.max(1e-300) {
        let mut ev = [a00, a11, a22];
        sort_3_descending(&mut ev);
        return ev;
    }

    let q = (a00 + a11 + a22) / 3.0;
    let d0 = a00 - q;
    let d1 = a11 - q;
    let d2 = a22 - q;
    let p2 = d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * p1;
    let p = det_sqrt(p2 / 6.0);
    if !p.is_finite() || p <= 1e-300 {
        return [q, q, q];
    }

    let inv_p = 1.0 / p;
    let b00 = d0 * inv_p;
    let b11 = d1 * inv_p;
    let b22 = d2 * inv_p;
    let b01 = a01 * inv_p;
    let b02 = a02 * inv_p;
    let b12 = a12 * inv_p;

    let det_b = b00 * (b11 * b22 - b12 * b12) - b01 * (b01 * b22 - b12 * b02)
        + b02 * (b01 * b12 - b11 * b02);
    let r = (0.5 * det_b).clamp(-1.0, 1.0);
    let phi = libm::acos(r) / 3.0;

    let e1 = q + 2.0 * p * det_cos(phi);
    let e3 = q + 2.0 * p * det_cos(phi + TAU / 3.0);
    let e2 = 3.0 * q - e1 - e3;

    let mut ev = [e1, e2, e3];
    sort_3_descending(&mut ev);
    ev
}

/// Analytic eigenvalues of a 3×3 symmetric matrix sorted by ascending absolute value:
/// `|lambda_1| <= |lambda_2| <= |lambda_3|` (Frangi 1998 convention).
#[inline]
pub fn symmetric_eigenvalues_3x3(
    a00: f64,
    a01: f64,
    a02: f64,
    a11: f64,
    a12: f64,
    a22: f64,
) -> [f64; 3] {
    let mut ev = symmetric_eigenvalues_3x3_descending(a00, a01, a02, a11, a12, a22);
    if det_fabs(ev[0]) > det_fabs(ev[1]) {
        ev.swap(0, 1);
    }
    if det_fabs(ev[1]) > det_fabs(ev[2]) {
        ev.swap(1, 2);
    }
    if det_fabs(ev[0]) > det_fabs(ev[1]) {
        ev.swap(0, 1);
    }
    ev
}

#[inline]
fn sort_3_descending(v: &mut [f64; 3]) {
    if v[0] < v[1] {
        v.swap(0, 1);
    }
    if v[1] < v[2] {
        v.swap(1, 2);
    }
    if v[0] < v[1] {
        v.swap(0, 1);
    }
}

// ---------------------------------------------------------------------------
// 2. Separable Gaussian & Derivative Kernels + 3D/2D Convolutions
// ---------------------------------------------------------------------------

struct GaussianDerivKernels {
    g0: Vec<f64>,
    g1: Vec<f64>,
    g2: Vec<f64>,
}

/// Build physical-coordinate 1D Gaussian (0th, 1st, 2nd derivative) correlation kernels
/// for physical scale `sigma` and voxel pitch `spacing`.
fn build_gaussian_deriv_kernels(sigma: f64, spacing: f64) -> GaussianDerivKernels {
    let sigma_v = sigma / spacing;
    if sigma_v < 0.35 {
        // Exact discrete finite-difference fallback when spacing >> sigma
        let inv_d = 1.0 / spacing;
        let inv_d2 = inv_d * inv_d;
        return GaussianDerivKernels {
            g0: vec![0.0, 1.0, 0.0],
            g1: vec![-0.5 * inv_d, 0.0, 0.5 * inv_d],
            g2: vec![inv_d2, -2.0 * inv_d2, inv_d2],
        };
    }

    let r = (det_ceil(3.5 * sigma_v) as usize).max(2);
    let len = 2 * r + 1;
    let s2 = sigma_v * sigma_v;
    let inv_2s2 = 1.0 / (2.0 * s2);

    let mut g0 = vec![0.0_f64; len];
    let mut sum0 = NeumaierSum::new();
    for (idx, slot) in g0.iter_mut().enumerate() {
        let x = (idx as isize - r as isize) as f64;
        let w = det_exp(-x * x * inv_2s2);
        *slot = w;
        sum0.add(w);
    }
    let inv_sum0 = 1.0 / sum0.total();
    for w in &mut g0 {
        *w *= inv_sum0;
    }

    // 1st derivative correlation kernel: positive on +x so corr(f(x)=x_phys, g1) == +1.
    let mut g1 = vec![0.0_f64; len];
    let mut mom1 = NeumaierSum::new();
    for idx in 0..len {
        let x = (idx as isize - r as isize) as f64;
        let w = (x / (s2 * spacing)) * g0[idx];
        g1[idx] = w;
        mom1.add((x * spacing) * w);
    }
    let m1 = mom1.total();
    if det_fabs(m1) > 1e-15 {
        let inv_m1 = 1.0 / m1;
        for w in &mut g1 {
            *w *= inv_m1;
        }
    }

    // 2nd derivative correlation kernel: zero DC + exact unit response on 0.5 * x_phys^2.
    let mut g2 = vec![0.0_f64; len];
    let mut mean2 = NeumaierSum::new();
    let s4_d2 = s2 * s2 * spacing * spacing;
    for idx in 0..len {
        let x = (idx as isize - r as isize) as f64;
        let w = ((x * x - s2) / s4_d2) * g0[idx];
        g2[idx] = w;
        mean2.add(w);
    }
    let dc = mean2.total() / (len as f64);
    let mut mom2 = NeumaierSum::new();
    for (idx, w) in g2.iter_mut().enumerate() {
        *w -= dc;
        let x_phys = ((idx as isize - r as isize) as f64) * spacing;
        mom2.add(0.5 * x_phys * x_phys * (*w));
    }
    let m2 = mom2.total();
    if det_fabs(m2) > 1e-15 {
        let inv_m2 = 1.0 / m2;
        for w in &mut g2 {
            *w *= inv_m2;
        }
    }

    GaussianDerivKernels { g0, g1, g2 }
}

#[inline]
fn clamp_reflect_index(i: isize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    if i < 0 {
        (-i).min((len - 1) as isize) as usize
    } else if (i as usize) >= len {
        let excess = (i as usize) - (len - 1);
        (len - 1).saturating_sub(excess)
    } else {
        i as usize
    }
}

fn convolve_x_3d(src: &[f64], w: usize, h: usize, d: usize, kernel: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; w * h * d];
    let r = (kernel.len() / 2) as isize;
    let slice_stride = w * h;
    for z in 0..d {
        let z_base = z * slice_stride;
        for y in 0..h {
            let row = z_base + y * w;
            for x in 0..w {
                let mut acc = 0.0_f64;
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx = clamp_reflect_index(x as isize + (ki as isize) - r, w);
                    acc += src[row + sx] * kw;
                }
                out[row + x] = acc;
            }
        }
    }
    out
}

fn convolve_y_3d(src: &[f64], w: usize, h: usize, d: usize, kernel: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; w * h * d];
    let r = (kernel.len() / 2) as isize;
    let slice_stride = w * h;
    for z in 0..d {
        let z_base = z * slice_stride;
        for y in 0..h {
            let dst_row = z_base + y * w;
            for (ki, &kw) in kernel.iter().enumerate() {
                if kw == 0.0 {
                    continue;
                }
                let sy = clamp_reflect_index(y as isize + (ki as isize) - r, h);
                let src_row = z_base + sy * w;
                for x in 0..w {
                    out[dst_row + x] += src[src_row + x] * kw;
                }
            }
        }
    }
    out
}

fn convolve_z_3d(src: &[f64], w: usize, h: usize, d: usize, kernel: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0_f64; w * h * d];
    let r = (kernel.len() / 2) as isize;
    let slice_stride = w * h;
    for z in 0..d {
        let dst_z = z * slice_stride;
        for (ki, &kw) in kernel.iter().enumerate() {
            if kw == 0.0 {
                continue;
            }
            let sz = clamp_reflect_index(z as isize + (ki as isize) - r, d);
            let src_z = sz * slice_stride;
            for xy in 0..slice_stride {
                out[dst_z + xy] += src[src_z + xy] * kw;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// 3. Frangi Parameters, Polarity & Output Types
// ---------------------------------------------------------------------------

/// Contrast polarity for vessel / filament detection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VesselPolarity {
    /// Bright tubular structures on a dark background (fluorescence vessels, neurites, actin).
    #[default]
    BrightTubes,
    /// Dark tubular structures on a bright background (brightfield angiography, dark filaments).
    DarkTubes,
}

/// Multi-scale 2D / 3D Frangi vesselness configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FrangiParams {
    /// Physical scales $\sigma$ (in the same units as `voxel_size_um`, default `[1.0, 2.0, 3.0]`).
    #[serde(default = "default_sigmas")]
    pub sigmas: Vec<f64>,
    /// Plate-vs-line sensitivity parameter $\alpha$ (3D only, default `0.5`).
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    /// Blob-vs-line sensitivity parameter $\beta$ (2D & 3D, default `0.5`).
    #[serde(default = "default_beta")]
    pub beta: f64,
    /// Optional fixed structureness threshold $c$ (`gamma`); when `None` (default),
    /// auto-calibrates $c = 0.5 \max_\mathbf{x} \|H_\sigma(\mathbf{x})\|_F$ per scale.
    #[serde(default)]
    pub gamma: Option<f64>,
    /// Target tube contrast polarity (default `BrightTubes`).
    #[serde(default)]
    pub polarity: VesselPolarity,
    /// Physical voxel size `[dx_um, dy_um, dz_um]` (default `[1.0, 1.0, 1.0]`).
    #[serde(default = "default_voxel_size")]
    pub voxel_size_um: [f64; 3],
}

fn default_sigmas() -> Vec<f64> {
    vec![1.0, 2.0, 3.0]
}
fn default_alpha() -> f64 {
    0.5
}
fn default_beta() -> f64 {
    0.5
}
fn default_voxel_size() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for FrangiParams {
    fn default() -> Self {
        Self {
            sigmas: default_sigmas(),
            alpha: default_alpha(),
            beta: default_beta(),
            gamma: None,
            polarity: VesselPolarity::BrightTubes,
            voxel_size_um: default_voxel_size(),
        }
    }
}

/// Continuous multi-scale Frangi vesselness output with per-voxel winning scale map.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VesselnessResult {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    /// Continuous vesselness response in `[0.0, 1.0]` per pixel/voxel.
    pub vesselness: Vec<f32>,
    /// Winning physical scale $\sigma$ achieving the maximum response (`0.0` where response is 0).
    pub best_scale: Vec<f32>,
    pub scales_evaluated: Vec<f64>,
    pub auto_c_per_scale: Vec<f64>,
    pub max_response: f64,
    pub mean_response: f64,
}

/// Maximum voxel-space Gaussian scale `sigma / voxel_size_um[axis]` allowed in Frangi filtering
/// (caps 1D kernel length `2 * ceil(3.5 * sigma_v) + 1 <= 897`, preventing OOM / `usize::MAX` panic).
const MAX_FRANGI_SIGMA_VOXELS: f64 = 128.0;
const MAX_FRANGI_SCALES: usize = 64;

fn validate_frangi_params(params: &FrangiParams, is_3d: bool) -> EngineResult<()> {
    if params.sigmas.is_empty() {
        return Err(EngineError::InvalidInput(
            "Frangi `sigmas` must contain at least one positive scale".into(),
        ));
    }
    if params.sigmas.len() > MAX_FRANGI_SCALES {
        return Err(EngineError::InvalidInput(format!(
            "Frangi `sigmas` length ({}) exceeds maximum {MAX_FRANGI_SCALES}",
            params.sigmas.len()
        )));
    }
    for &s in &params.sigmas {
        if !s.is_finite() || s <= 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "all Frangi sigmas must be finite and > 0 (got {s})"
            )));
        }
    }
    if !params.alpha.is_finite() || params.alpha <= 0.0 {
        return Err(EngineError::InvalidInput(
            "Frangi `alpha` must be finite and > 0".into(),
        ));
    }
    if !params.beta.is_finite() || params.beta <= 0.0 {
        return Err(EngineError::InvalidInput(
            "Frangi `beta` must be finite and > 0".into(),
        ));
    }
    if let Some(c) = params.gamma {
        if !c.is_finite() || c <= 0.0 {
            return Err(EngineError::InvalidInput(
                "Frangi `gamma` (c) must be finite and > 0 when specified".into(),
            ));
        }
    }
    let axes = if is_3d { 3 } else { 2 };
    for &d in &params.voxel_size_um[..axes] {
        if !d.is_finite() || d <= 0.0 {
            return Err(EngineError::CalibrationError(
                "voxel_size_um entries must be finite and > 0".into(),
            ));
        }
    }
    for &s in &params.sigmas {
        for &d in &params.voxel_size_um[..axes] {
            let sigma_v = s / d;
            if !sigma_v.is_finite() || sigma_v > MAX_FRANGI_SIGMA_VOXELS {
                return Err(EngineError::InvalidInput(format!(
                    "Frangi voxel-space sigma ({s} / {d} = {sigma_v}) exceeds max {MAX_FRANGI_SIGMA_VOXELS}"
                )));
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 4. Multi-Scale 2D & 3D Frangi Vesselness Computation
// ---------------------------------------------------------------------------

/// Compute multi-scale 2D Frangi vesselness / tubeness over a row-major `height x width` plane.
pub fn frangi_vesselness_2d(
    image: &[f64],
    width: usize,
    height: usize,
    params: &FrangiParams,
) -> EngineResult<VesselnessResult> {
    let n = width
        .checked_mul(height)
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 2D dimensions {width}x{height}"))
        })?;
    if image.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: image.len().to_string(),
        });
    }
    validate_frangi_params(params, false)?;

    let mut has_finite = false;
    let clean: Vec<f64> = image
        .iter()
        .map(|&v| {
            if v.is_finite() {
                has_finite = true;
                v
            } else {
                0.0
            }
        })
        .collect();
    if !has_finite {
        return Err(EngineError::InvalidInput(
            "frangi_vesselness_2d: input image contains no finite values".into(),
        ));
    }

    let mut best_v = vec![0.0_f64; n];
    let mut best_s = vec![0.0_f64; n];
    let mut auto_c_per_scale = Vec::with_capacity(params.sigmas.len());

    let inv_2beta2 = 1.0 / (2.0 * params.beta * params.beta);
    let dx = params.voxel_size_um[0];
    let dy = params.voxel_size_um[1];

    for &sigma in &params.sigmas {
        let kx = build_gaussian_deriv_kernels(sigma, dx);
        let ky = build_gaussian_deriv_kernels(sigma, dy);
        let scale2 = sigma * sigma;

        let x2 = convolve_x_3d(&clean, width, height, 1, &kx.g2);
        let mut hxx = convolve_y_3d(&x2, width, height, 1, &ky.g0);
        drop(x2);

        let x1 = convolve_x_3d(&clean, width, height, 1, &kx.g1);
        let mut hxy = convolve_y_3d(&x1, width, height, 1, &ky.g1);
        drop(x1);

        let x0 = convolve_x_3d(&clean, width, height, 1, &kx.g0);
        let mut hyy = convolve_y_3d(&x0, width, height, 1, &ky.g2);
        drop(x0);

        // Reuse `hxx -> l1`, `hxy -> l2`, `hyy -> s_norm` in place to eliminate 3*N extra heap buffers.
        let mut max_s = 0.0_f64;
        for i in 0..n {
            let [l1, l2] =
                symmetric_eigenvalues_2x2(hxx[i] * scale2, hxy[i] * scale2, hyy[i] * scale2);
            let s_norm = det_hypot(l1, l2);
            hxx[i] = l1;
            hxy[i] = l2;
            hyy[i] = s_norm;
            if s_norm > max_s {
                max_s = s_norm;
            }
        }

        let c_val = params.gamma.unwrap_or(0.5 * max_s);
        auto_c_per_scale.push(c_val);
        if c_val <= 1e-15 || max_s <= 1e-15 {
            continue;
        }
        let inv_2c2 = 1.0 / (2.0 * c_val * c_val);

        for i in 0..n {
            let l1 = hxx[i];
            let l2 = hxy[i];
            let valid_sign = match params.polarity {
                VesselPolarity::BrightTubes => l2 < 0.0,
                VesselPolarity::DarkTubes => l2 > 0.0,
            };
            if !valid_sign {
                continue;
            }
            let abs_l2 = det_fabs(l2);
            if abs_l2 <= 1e-15 {
                continue;
            }
            let rb = det_fabs(l1) / abs_l2;
            let s_norm = hyy[i];
            let v =
                det_exp(-(rb * rb) * inv_2beta2) * (1.0 - det_exp(-(s_norm * s_norm) * inv_2c2));
            if v.is_finite() && v > best_v[i] {
                best_v[i] = v.clamp(0.0, 1.0);
                best_s[i] = sigma;
            }
        }
    }

    let mut sum = NeumaierSum::new();
    let mut max_resp = 0.0_f64;
    let mut vesselness = Vec::with_capacity(n);
    let mut best_scale = Vec::with_capacity(n);
    for i in 0..n {
        let v = best_v[i];
        sum.add(v);
        if v > max_resp {
            max_resp = v;
        }
        vesselness.push(v as f32);
        best_scale.push(best_s[i] as f32);
    }

    Ok(VesselnessResult {
        width,
        height,
        depth: 1,
        vesselness,
        best_scale,
        scales_evaluated: params.sigmas.clone(),
        auto_c_per_scale,
        max_response: max_resp,
        mean_response: sum.total() / (n as f64),
    })
}

/// Compute multi-scale 3D Frangi vesselness / tubeness over an anisotropic `depth x height x width` volume.
pub fn frangi_vesselness_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    params: &FrangiParams,
) -> EngineResult<VesselnessResult> {
    if depth == 1 {
        return frangi_vesselness_2d(volume, width, height, params);
    }
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 3D dimensions {width}x{height}x{depth}"))
        })?;
    if volume.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: volume.len().to_string(),
        });
    }
    validate_frangi_params(params, true)?;

    let mut has_finite = false;
    let clean: Vec<f64> = volume
        .iter()
        .map(|&v| {
            if v.is_finite() {
                has_finite = true;
                v
            } else {
                0.0
            }
        })
        .collect();
    if !has_finite {
        return Err(EngineError::InvalidInput(
            "frangi_vesselness_3d: input volume contains no finite values".into(),
        ));
    }

    let mut best_v = vec![0.0_f64; n];
    let mut best_s = vec![0.0_f64; n];
    let mut auto_c_per_scale = Vec::with_capacity(params.sigmas.len());

    let inv_2alpha2 = 1.0 / (2.0 * params.alpha * params.alpha);
    let inv_2beta2 = 1.0 / (2.0 * params.beta * params.beta);
    let [dx, dy, dz] = params.voxel_size_um;

    for &sigma in &params.sigmas {
        let kx = build_gaussian_deriv_kernels(sigma, dx);
        let ky = build_gaussian_deriv_kernels(sigma, dy);
        let kz = build_gaussian_deriv_kernels(sigma, dz);
        let scale2 = sigma * sigma;

        // Factored 15-pass separable 3D Hessian, computing one Z-derivative branch at a time
        // so `z2`, `z1`, `z0` are never simultaneously live in RAM.
        let hzz = {
            let z2 = convolve_z_3d(&clean, width, height, depth, &kz.g2);
            let z2_x0 = convolve_x_3d(&z2, width, height, depth, &kx.g0);
            drop(z2);
            convolve_y_3d(&z2_x0, width, height, depth, &ky.g0)
        };

        let (hyz, mut hxz) = {
            let z1 = convolve_z_3d(&clean, width, height, depth, &kz.g1);
            let z1_x0 = convolve_x_3d(&z1, width, height, depth, &kx.g0);
            let hyz = convolve_y_3d(&z1_x0, width, height, depth, &ky.g1);
            drop(z1_x0);
            let z1_x1 = convolve_x_3d(&z1, width, height, depth, &kx.g1);
            drop(z1);
            let hxz = convolve_y_3d(&z1_x1, width, height, depth, &ky.g0);
            (hyz, hxz)
        };

        let (mut hyy, mut hxy, mut hxx) = {
            let z0 = convolve_z_3d(&clean, width, height, depth, &kz.g0);
            let z0_x0 = convolve_x_3d(&z0, width, height, depth, &kx.g0);
            let hyy = convolve_y_3d(&z0_x0, width, height, depth, &ky.g2);
            drop(z0_x0);
            let z0_x1 = convolve_x_3d(&z0, width, height, depth, &kx.g1);
            let hxy = convolve_y_3d(&z0_x1, width, height, depth, &ky.g1);
            drop(z0_x1);
            let z0_x2 = convolve_x_3d(&z0, width, height, depth, &kx.g2);
            drop(z0);
            let hxx = convolve_y_3d(&z0_x2, width, height, depth, &ky.g0);
            (hyy, hxy, hxx)
        };

        // Store `(l1, l2, l3, s_norm)` in-place into `(hxx, hxy, hxz, hyy)` and drop `(hyz, hzz)`
        // immediately, saving 4*N f64 buffers (>40% peak RAM reduction) with 0-bit identical math.
        let mut max_s = 0.0_f64;
        for i in 0..n {
            let [l1, l2, l3] = symmetric_eigenvalues_3x3(
                hxx[i] * scale2,
                hxy[i] * scale2,
                hxz[i] * scale2,
                hyy[i] * scale2,
                hyz[i] * scale2,
                hzz[i] * scale2,
            );
            let s_norm = det_sqrt(l1 * l1 + l2 * l2 + l3 * l3);
            hxx[i] = l1;
            hxy[i] = l2;
            hxz[i] = l3;
            hyy[i] = s_norm;
            if s_norm > max_s {
                max_s = s_norm;
            }
        }
        drop(hyz);
        drop(hzz);

        let c_val = params.gamma.unwrap_or(0.5 * max_s);
        auto_c_per_scale.push(c_val);
        if c_val <= 1e-15 || max_s <= 1e-15 {
            continue;
        }
        let inv_2c2 = 1.0 / (2.0 * c_val * c_val);

        for i in 0..n {
            let l1 = hxx[i];
            let l2 = hxy[i];
            let l3 = hxz[i];
            let valid_sign = match params.polarity {
                VesselPolarity::BrightTubes => l2 < 0.0 && l3 < 0.0,
                VesselPolarity::DarkTubes => l2 > 0.0 && l3 > 0.0,
            };
            if !valid_sign {
                continue;
            }
            let abs_l2 = det_fabs(l2);
            let abs_l3 = det_fabs(l3);
            if abs_l3 <= 1e-15 || abs_l2 <= 1e-15 {
                continue;
            }
            let ra = abs_l2 / abs_l3;
            let rb = det_fabs(l1) / det_sqrt(abs_l2 * abs_l3);
            let s_norm = hyy[i];
            let term_plate = 1.0 - det_exp(-(ra * ra) * inv_2alpha2);
            let term_blob = det_exp(-(rb * rb) * inv_2beta2);
            let term_struct = 1.0 - det_exp(-(s_norm * s_norm) * inv_2c2);
            let v = term_plate * term_blob * term_struct;
            if v.is_finite() && v > best_v[i] {
                best_v[i] = v.clamp(0.0, 1.0);
                best_s[i] = sigma;
            }
        }
    }

    let mut sum = NeumaierSum::new();
    let mut max_resp = 0.0_f64;
    let mut vesselness = Vec::with_capacity(n);
    let mut best_scale = Vec::with_capacity(n);
    for i in 0..n {
        let v = best_v[i];
        sum.add(v);
        if v > max_resp {
            max_resp = v;
        }
        vesselness.push(v as f32);
        best_scale.push(best_s[i] as f32);
    }

    Ok(VesselnessResult {
        width,
        height,
        depth,
        vesselness,
        best_scale,
        scales_evaluated: params.sigmas.clone(),
        auto_c_per_scale,
        max_response: max_resp,
        mean_response: sum.total() / (n as f64),
    })
}
