//! 3D separable Gaussian Hessian + analytical 3x3 Frangi vesselness filter types,
//! Gaussian derivative kernel builder (matching `pixelogy-engine/src/vesselness.rs`),
//! and deterministic CPU fallback.

use crate::error::{WgpuError, WgpuResult};
use pixelogy_engine::vesselness::{frangi_vesselness_3d, FrangiParams, VesselPolarity};
use serde::{Deserialize, Serialize};

/// Configuration for 3D Hessian + Frangi vesselness filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hessian3dFrangiConfig {
    /// Physical scales `sigma` in the same units as `voxel_size_um`.
    pub sigmas: Vec<f32>,
    /// Plate-vs-line sensitivity parameter `alpha` (default `0.5`).
    pub alpha: f32,
    /// Blob-vs-line sensitivity parameter `beta` (default `0.5`).
    pub beta: f32,
    /// Optional fixed structureness threshold `c`; `None` auto-calibrates `0.5 * max(S)` per scale.
    pub gamma: Option<f32>,
    /// Tube contrast polarity (`BrightTubes` or `DarkTubes`).
    pub polarity: VesselPolarity,
    /// Physical voxel pitch `[dx, dy, dz]`.
    pub voxel_size_um: [f32; 3],
}

impl Default for Hessian3dFrangiConfig {
    fn default() -> Self {
        Self {
            sigmas: vec![1.0, 2.0],
            alpha: 0.5,
            beta: 0.5,
            gamma: None,
            polarity: VesselPolarity::BrightTubes,
            voxel_size_um: [1.0, 1.0, 1.0],
        }
    }
}

/// Output volume and summary metrics from 3D Frangi vesselness filtering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hessian3dFrangiOutput {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub vesselness: Vec<f32>,
    pub max_response: f64,
    pub mean_response: f64,
    pub executed_on_gpu: bool,
}

/// 1D physical-coordinate Gaussian 0th, 1st, and 2nd derivative kernels.
#[derive(Debug, Clone)]
pub(crate) struct GaussianDerivKernelsF32 {
    pub radius: u32,
    pub g0: Vec<f32>,
    pub g1: Vec<f32>,
    pub g2: Vec<f32>,
}

/// Build physical-coordinate 1D Gaussian (0th, 1st, 2nd derivative) correlation kernels
/// identical to `pixelogy-engine/src/vesselness.rs::build_gaussian_deriv_kernels`.
pub(crate) fn build_gaussian_deriv_kernels_f32(
    sigma: f64,
    spacing: f64,
) -> GaussianDerivKernelsF32 {
    let sigma_v = sigma / spacing;
    if sigma_v < 0.35 {
        let inv_d = 1.0 / spacing;
        let inv_d2 = inv_d * inv_d;
        return GaussianDerivKernelsF32 {
            radius: 1,
            g0: vec![0.0, 1.0, 0.0],
            g1: vec![(-0.5 * inv_d) as f32, 0.0, (0.5 * inv_d) as f32],
            g2: vec![inv_d2 as f32, (-2.0 * inv_d2) as f32, inv_d2 as f32],
        };
    }

    let r = ((3.5 * sigma_v).ceil() as usize).max(2);
    let len = 2 * r + 1;
    let s2 = sigma_v * sigma_v;
    let inv_2s2 = 1.0 / (2.0 * s2);

    let mut g0 = vec![0.0_f64; len];
    let mut sum0 = 0.0_f64;
    for (idx, slot) in g0.iter_mut().enumerate() {
        let x = (idx as isize - r as isize) as f64;
        let w = (-x * x * inv_2s2).exp();
        *slot = w;
        sum0 += w;
    }
    let inv_sum0 = 1.0 / sum0;
    for w in &mut g0 {
        *w *= inv_sum0;
    }

    let mut g1 = vec![0.0_f64; len];
    let mut mom1 = 0.0_f64;
    for idx in 0..len {
        let x = (idx as isize - r as isize) as f64;
        let w = (x / (s2 * spacing)) * g0[idx];
        g1[idx] = w;
        mom1 += (x * spacing) * w;
    }
    if mom1.abs() > 1e-15 {
        let inv_m1 = 1.0 / mom1;
        for w in &mut g1 {
            *w *= inv_m1;
        }
    }

    let mut g2 = vec![0.0_f64; len];
    let mut mean2 = 0.0_f64;
    let s4_d2 = s2 * s2 * spacing * spacing;
    for idx in 0..len {
        let x = (idx as isize - r as isize) as f64;
        let w = ((x * x - s2) / s4_d2) * g0[idx];
        g2[idx] = w;
        mean2 += w;
    }
    let dc = mean2 / (len as f64);
    let mut mom2 = 0.0_f64;
    for (idx, w) in g2.iter_mut().enumerate() {
        *w -= dc;
        let x_phys = ((idx as isize - r as isize) as f64) * spacing;
        mom2 += 0.5 * x_phys * x_phys * (*w);
    }
    if mom2.abs() > 1e-15 {
        let inv_m2 = 1.0 / mom2;
        for w in &mut g2 {
            *w *= inv_m2;
        }
    }

    GaussianDerivKernelsF32 {
        radius: r as u32,
        g0: g0.into_iter().map(|v| v as f32).collect(),
        g1: g1.into_iter().map(|v| v as f32).collect(),
        g2: g2.into_iter().map(|v| v as f32).collect(),
    }
}

/// Validate inputs for 3D Hessian Frangi vesselness filtering.
pub fn validate_hessian3d_frangi_inputs(
    volume: &[f32],
    dims: [usize; 3],
    config: &Hessian3dFrangiConfig,
) -> WgpuResult<()> {
    let [w, h, d] = dims;
    let n = w
        .checked_mul(h)
        .and_then(|v| v.checked_mul(d))
        .filter(|&v| v > 0)
        .ok_or_else(|| WgpuError::InvalidInput(format!("invalid 3D dims {w}x{h}x{d}")))?;
    if volume.len() != n {
        return Err(WgpuError::InvalidInput(format!(
            "volume length {} != {w}*{h}*{d} ({n})",
            volume.len()
        )));
    }
    if config.sigmas.is_empty() || config.sigmas.iter().any(|&s| !s.is_finite() || s <= 0.0) {
        return Err(WgpuError::InvalidInput(
            "Hessian3dFrangiConfig::sigmas must be non-empty, finite, and > 0".into(),
        ));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "Hessian3dFrangiConfig::alpha must be finite and > 0".into(),
        ));
    }
    if !config.beta.is_finite() || config.beta <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "Hessian3dFrangiConfig::beta must be finite and > 0".into(),
        ));
    }
    if let Some(g) = config.gamma {
        if !g.is_finite() || g <= 0.0 {
            return Err(WgpuError::InvalidInput(
                "Hessian3dFrangiConfig::gamma must be finite and > 0".into(),
            ));
        }
    }
    if config
        .voxel_size_um
        .iter()
        .any(|&v| !v.is_finite() || v <= 0.0)
    {
        return Err(WgpuError::InvalidInput(
            "Hessian3dFrangiConfig::voxel_size_um entries must be finite and > 0".into(),
        ));
    }
    Ok(())
}

/// Deterministic CPU fallback backed directly by `pixelogy_engine::vesselness::frangi_vesselness_3d`.
pub fn run_hessian3d_frangi_cpu(
    volume: &[f32],
    dims: [usize; 3],
    config: &Hessian3dFrangiConfig,
) -> WgpuResult<Hessian3dFrangiOutput> {
    validate_hessian3d_frangi_inputs(volume, dims, config)?;
    let vol_f64: Vec<f64> = volume.iter().map(|&v| f64::from(v)).collect();
    let params = FrangiParams {
        sigmas: config.sigmas.iter().map(|&s| f64::from(s)).collect(),
        alpha: f64::from(config.alpha),
        beta: f64::from(config.beta),
        gamma: config.gamma.map(f64::from),
        polarity: config.polarity,
        voxel_size_um: [
            f64::from(config.voxel_size_um[0]),
            f64::from(config.voxel_size_um[1]),
            f64::from(config.voxel_size_um[2]),
        ],
    };
    let res = frangi_vesselness_3d(&vol_f64, dims[0], dims[1], dims[2], &params)?;
    Ok(Hessian3dFrangiOutput {
        width: res.width,
        height: res.height,
        depth: res.depth,
        vesselness: res.vesselness,
        max_response: res.max_response,
        mean_response: res.mean_response,
        executed_on_gpu: false,
    })
}
