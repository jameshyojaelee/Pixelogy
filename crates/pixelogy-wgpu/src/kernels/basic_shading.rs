//! BaSiC retrospective shading correction (Peng et al., Nat. Commun. 2017) residual,
//! IRLS reweighted L1 soft-thresholding shrinkage, and normal-equation flat/dark-field
//! update kernel + prospective calibration integration with `pixelogy-engine`.

use crate::error::{WgpuError, WgpuResult};
use pixelogy_engine::microscopy::flat_field_correct;
use serde::{Deserialize, Serialize};

/// Configuration for BaSiC retrospective shading ADMM/IALM steps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasicShadingConfig {
    /// ADMM / IALM penalty parameter `mu > 0` (default `1.0`).
    pub mu: f32,
    /// L1 sparsity regularization weight `lambda_residual >= 0` (default `0.1`).
    pub lambda_residual: f32,
    /// IRLS reweighting denominator floor `weight_eps > 0` (default `0.05`).
    pub weight_eps: f32,
    /// Flat-field denominator floor `flat_eps > 0` (default `1e-6`).
    pub flat_eps: f32,
    /// Whether to estimate additive dark-field `D(p)` alongside multiplicative flat-field `S(p)`.
    pub estimate_darkfield: bool,
    /// Number of coupled (residual shrinkage + field update) ADMM iterations to run.
    pub iterations: usize,
}

impl Default for BasicShadingConfig {
    fn default() -> Self {
        Self {
            mu: 1.0,
            lambda_residual: 0.1,
            weight_eps: 0.05,
            flat_eps: 1e-6,
            estimate_darkfield: true,
            iterations: 8,
        }
    }
}

/// Mutable state for BaSiC retrospective shading estimation on a stack of `num_frames`
/// frames of size `width x height` (flat row-major: `frame * width * height + y * width + x`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasicShadingState {
    pub width: usize,
    pub height: usize,
    pub num_frames: usize,
    /// Per-frame scalar baseline modulation `B_t` (length `num_frames`).
    pub frame_baseline: Vec<f32>,
    /// Multiplicative flat-field profile `S(p)` (length `width * height`).
    pub flat_field: Vec<f32>,
    /// Additive dark-field offset `D(p)` (length `width * height`).
    pub dark_field: Vec<f32>,
    /// Sparse foreground residual `R_t(p)` (length `num_frames * width * height`).
    pub residual: Vec<f32>,
    /// Scaled ADMM Lagrange dual variable `Y_t(p)` (length `num_frames * width * height`).
    pub dual_y: Vec<f32>,
    /// IRLS weights `W_t(p)` (length `num_frames * width * height`).
    pub weights: Vec<f32>,
}

impl BasicShadingState {
    /// Initialize BaSiC shading state from an input image stack with uniform flat-field,
    /// zero dark-field/residual/dual, unit weights, and per-frame mean baselines.
    pub fn initialized_from_stack(
        stack: &[f32],
        width: usize,
        height: usize,
        num_frames: usize,
    ) -> WgpuResult<Self> {
        let n_pix = width
            .checked_mul(height)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                WgpuError::InvalidInput(format!("invalid image dims {width}x{height}"))
            })?;
        let total = n_pix
            .checked_mul(num_frames)
            .filter(|&v| v > 0)
            .ok_or_else(|| WgpuError::InvalidInput("num_frames must be > 0".into()))?;
        if stack.len() != total {
            return Err(WgpuError::InvalidInput(format!(
                "stack length {} != {num_frames}*{width}*{height} ({total})",
                stack.len()
            )));
        }
        if stack.iter().any(|v| !v.is_finite()) {
            return Err(WgpuError::InvalidInput(
                "BaSiC input stack contains non-finite values".into(),
            ));
        }

        let mut frame_baseline = Vec::with_capacity(num_frames);
        let mut global_sum = 0.0_f64;
        for t in 0..num_frames {
            let slice = &stack[t * n_pix..(t + 1) * n_pix];
            let mean = slice.iter().map(|&v| f64::from(v)).sum::<f64>() / (n_pix as f64);
            frame_baseline.push(mean.max(1e-6) as f32);
            global_sum += mean;
        }
        let global_mean = (global_sum / (num_frames as f64)).max(1e-6);
        for b in &mut frame_baseline {
            *b = (f64::from(*b) / global_mean) as f32;
        }

        // Initial flat-field estimate: per-pixel median-like / mean across frames.
        let mut flat_field = vec![0.0_f32; n_pix];
        for p in 0..n_pix {
            let mut acc = 0.0_f64;
            for t in 0..num_frames {
                acc += f64::from(stack[t * n_pix + p]);
            }
            flat_field[p] = (acc / (num_frames as f64)).max(1e-6) as f32;
        }

        Ok(Self {
            width,
            height,
            num_frames,
            frame_baseline,
            flat_field,
            dark_field: vec![0.0_f32; n_pix],
            residual: vec![0.0_f32; total],
            dual_y: vec![0.0_f32; total],
            weights: vec![1.0_f32; total],
        })
    }

    pub fn validate(&self, stack_len: usize, config: &BasicShadingConfig) -> WgpuResult<()> {
        let n_pix = self
            .width
            .checked_mul(self.height)
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                WgpuError::InvalidInput(format!(
                    "invalid image dims {}x{}",
                    self.width, self.height
                ))
            })?;
        let total = n_pix
            .checked_mul(self.num_frames)
            .filter(|&v| v > 0)
            .ok_or_else(|| WgpuError::InvalidInput("num_frames must be > 0".into()))?;
        if stack_len != total {
            return Err(WgpuError::InvalidInput(format!(
                "stack length {stack_len} != {total}"
            )));
        }
        if self.frame_baseline.len() != self.num_frames
            || self.flat_field.len() != n_pix
            || self.dark_field.len() != n_pix
            || self.residual.len() != total
            || self.dual_y.len() != total
            || self.weights.len() != total
        {
            return Err(WgpuError::InvalidInput(
                "BasicShadingState buffer lengths do not match width*height*num_frames".into(),
            ));
        }
        if !config.mu.is_finite() || config.mu <= 0.0 {
            return Err(WgpuError::InvalidInput(
                "BasicShadingConfig::mu must be finite and > 0".into(),
            ));
        }
        if !config.lambda_residual.is_finite() || config.lambda_residual < 0.0 {
            return Err(WgpuError::InvalidInput(
                "BasicShadingConfig::lambda_residual must be finite and >= 0".into(),
            ));
        }
        if !config.weight_eps.is_finite() || config.weight_eps <= 0.0 {
            return Err(WgpuError::InvalidInput(
                "BasicShadingConfig::weight_eps must be finite and > 0".into(),
            ));
        }
        if !config.flat_eps.is_finite() || config.flat_eps <= 0.0 {
            return Err(WgpuError::InvalidInput(
                "BasicShadingConfig::flat_eps must be finite and > 0".into(),
            ));
        }
        Ok(())
    }
}

/// Output of `basic_shading_step` containing updated fields, residuals, and corrected stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BasicShadingOutput {
    pub state: BasicShadingState,
    pub corrected_stack: Vec<f32>,
    pub mean_flat: f32,
    pub executed_on_gpu: bool,
}

#[inline]
pub(crate) fn soft_threshold_f32(u: f32, tau: f32) -> f32 {
    if u > tau {
        u - tau
    } else if u < -tau {
        u + tau
    } else {
        0.0
    }
}

/// Deterministic CPU implementation mirroring `shaders/basic_shading.wgsl` exactly.
pub fn run_basic_shading_step_cpu(
    stack: &[f32],
    initial_state: &BasicShadingState,
    config: &BasicShadingConfig,
) -> WgpuResult<BasicShadingOutput> {
    initial_state.validate(stack.len(), config)?;
    let mut state = initial_state.clone();
    let n_pix = state.width * state.height;
    let total = n_pix * state.num_frames;
    let inv_mu = 1.0_f32 / config.mu.max(1e-8);
    let weight_eps = config.weight_eps.max(1e-6);
    let flat_eps = config.flat_eps.max(1e-9);

    for _ in 0..config.iterations {
        // 1. Residual & soft-thresholding shrinkage + dual & IRLS weight update
        for idx in 0..total {
            let frame = idx / n_pix;
            let pix = idx - frame * n_pix;
            let b_t = state.frame_baseline[frame];
            let s_p = state.flat_field[pix];
            let d_p = if config.estimate_darkfield {
                state.dark_field[pix]
            } else {
                0.0
            };
            let recon = s_p * b_t + d_p;
            let y_old = state.dual_y[idx];
            let u = stack[idx] - recon + y_old * inv_mu;
            let tau = (config.lambda_residual * state.weights[idx].max(0.0)) * inv_mu;
            let r_new = soft_threshold_f32(u, tau);

            state.residual[idx] = r_new;
            state.dual_y[idx] = y_old + config.mu * (stack[idx] - recon - r_new);
            state.weights[idx] = 1.0 / (r_new.abs() + weight_eps);
        }

        // 2. Closed-form per-pixel flat-field / dark-field normal-equation update
        for pix in 0..n_pix {
            let mut sum_b = 0.0_f32;
            let mut sum_b2 = 0.0_f32;
            let mut sum_z = 0.0_f32;
            let mut sum_bz = 0.0_f32;
            for t in 0..state.num_frames {
                let idx = t * n_pix + pix;
                let b_t = state.frame_baseline[t];
                let z_t = stack[idx] - state.residual[idx] + state.dual_y[idx] * inv_mu;
                sum_b += b_t;
                sum_b2 += b_t * b_t;
                sum_z += z_t;
                sum_bz += b_t * z_t;
            }
            if !config.estimate_darkfield {
                state.flat_field[pix] = (sum_bz / sum_b2.max(flat_eps)).max(flat_eps);
                state.dark_field[pix] = 0.0;
            } else {
                let tf = state.num_frames as f32;
                let det = tf * sum_b2 - sum_b * sum_b;
                if det.abs() > 1e-6 {
                    let s_new = (tf * sum_bz - sum_b * sum_z) / det;
                    let d_new = (sum_b2 * sum_z - sum_b * sum_bz) / det;
                    state.flat_field[pix] = s_new.max(flat_eps);
                    state.dark_field[pix] = d_new;
                } else {
                    state.flat_field[pix] = (sum_bz / sum_b2.max(flat_eps)).max(flat_eps);
                    state.dark_field[pix] = 0.0;
                }
            }
        }
    }

    let mean_flat = (state
        .flat_field
        .iter()
        .map(|&v| f64::from(v.max(flat_eps)))
        .sum::<f64>()
        / (n_pix as f64)) as f32;

    let mut corrected_stack = vec![0.0_f32; total];
    for idx in 0..total {
        let pix = idx % n_pix;
        let d_p = if config.estimate_darkfield {
            state.dark_field[pix]
        } else {
            0.0
        };
        let num = (stack[idx] - d_p).max(0.0);
        let den = state.flat_field[pix].max(flat_eps);
        corrected_stack[idx] = (num / den) * mean_flat;
    }

    Ok(BasicShadingOutput {
        state,
        corrected_stack,
        mean_flat,
        executed_on_gpu: false,
    })
}

/// Prospective flat-field & dark-field illumination correction backed by
/// `pixelogy_engine::microscopy::flat_field_correct`.
pub fn apply_prospective_flat_field_cpu(
    raw: &[f32],
    flat_field: &[f32],
    dark_frame: Option<&[f32]>,
    eps: f32,
) -> WgpuResult<Vec<f32>> {
    let raw_f64: Vec<f64> = raw.iter().map(|&v| f64::from(v)).collect();
    let flat_f64: Vec<f64> = flat_field.iter().map(|&v| f64::from(v)).collect();
    let dark_f64: Option<Vec<f64>> = dark_frame.map(|d| d.iter().map(|&v| f64::from(v)).collect());
    let corrected = flat_field_correct(&raw_f64, &flat_f64, dark_f64.as_deref(), f64::from(eps))?;
    Ok(corrected.into_iter().map(|v| v as f32).collect())
}
