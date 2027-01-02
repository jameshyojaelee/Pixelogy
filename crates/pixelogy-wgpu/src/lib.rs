//! Shared WGSL GPU Compute crate for Pixelogy (`pixelogy-wgpu`).
//!
//! Provides:
//! - Native `wgpu` Metal / Vulkan / DX12 compute dispatch via [`GpuComputeContext`].
//! - Automatic, seamless fallback to deterministic `pixelogy-engine` CPU kernels on headless
//!   CI / HPC nodes where no physical GPU adapter exists.
//! - Four production-grade `.wgsl` compute shaders exported as `&'static str` constants so
//!   `packages/pixelogy-gpu` can mirror/embed them identically in Browser WebGPU:
//!   1. [`FFT3D_RL_WGSL`] (`shaders/fft3d_rl.wgsl`)
//!   2. [`HESSIAN3D_FRANGI_WGSL`] (`shaders/hessian3d_frangi.wgsl`)
//!   3. [`BASIC_SHADING_WGSL`] (`shaders/basic_shading.wgsl`)
//!   4. [`OPTFLOW_REG_WGSL`] (`shaders/optflow_reg.wgsl`)
//! - Static WGSL syntax & type validation via `naga` ([`validate_all_compute_shaders`]).

#![forbid(unsafe_code)]

pub mod error;
mod gpu_dispatch;
pub mod kernels;
pub mod shaders;

pub use error::{WgpuError, WgpuResult};
pub use kernels::basic_shading::{
    apply_prospective_flat_field_cpu, run_basic_shading_step_cpu, BasicShadingConfig,
    BasicShadingOutput, BasicShadingState,
};
pub use kernels::fft3d_rl::{
    run_fft3d_rl_cpu, stockham_fft_3d_reference, Fft3dRlConfig, Fft3dRlOutput,
};
pub use kernels::hessian3d_frangi::{
    run_hessian3d_frangi_cpu, Hessian3dFrangiConfig, Hessian3dFrangiOutput,
};
pub use kernels::optflow_reg::{run_optflow_reg_cpu, OptFlowConfig, OptFlowMethod, OptFlowOutput};
pub use shaders::{
    validate_all_compute_shaders, validate_wgsl_shader, ShaderDescriptor, ShaderValidationReport,
    ValidatedEntryPoint, ALL_COMPUTE_SHADERS, BASIC_SHADING_WGSL, FFT3D_RL_WGSL,
    HESSIAN3D_FRANGI_WGSL, OPTFLOW_REG_WGSL,
};

use gpu_dispatch::GpuDeviceState;
use serde::{Deserialize, Serialize};

/// Active compute backend selected by [`GpuComputeContext`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ComputeBackend {
    Metal,
    Vulkan,
    Dx12,
    CpuFallback,
}

/// Runtime metadata describing the active compute backend and adapter (or CPU fallback reason).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BackendInfo {
    pub backend: ComputeBackend,
    pub adapter_name: String,
    pub driver: String,
    pub driver_info: String,
    pub device_type: String,
    pub is_gpu: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Shared WGSL GPU compute context with automatic deterministic CPU fallback.
///
/// Use [`GpuComputeContext::try_init_gpu`] to acquire a physical native Metal/Vulkan/DX12
/// GPU adapter when present and transparently fall back to deterministic `pixelogy-engine`
/// CPU execution when running on headless CI or HPC nodes without a GPU.
pub struct GpuComputeContext {
    gpu: Option<GpuDeviceState>,
    info: BackendInfo,
}

impl Default for GpuComputeContext {
    fn default() -> Self {
        Self::try_init_gpu()
    }
}

impl GpuComputeContext {
    /// Attempt to initialize a physical Metal/Vulkan/DX12 `wgpu` device; if no physical GPU
    /// adapter exists, seamlessly return a deterministic CPU-fallback context.
    pub fn try_init_gpu() -> Self {
        match Self::try_init_gpu_strict() {
            Ok(ctx) => ctx,
            Err(err) => Self::cpu_only_with_reason(err.to_string()),
        }
    }

    /// Strictly require a physical Metal/Vulkan/DX12 `wgpu` adapter, returning `Err` if none
    /// is available (instead of falling back to CPU).
    pub fn try_init_gpu_strict() -> WgpuResult<Self> {
        let state = GpuDeviceState::try_init()?;
        let backend = match state.adapter_info.backend {
            wgpu::Backend::Metal => ComputeBackend::Metal,
            wgpu::Backend::Vulkan => ComputeBackend::Vulkan,
            wgpu::Backend::Dx12 => ComputeBackend::Dx12,
            _ => ComputeBackend::Vulkan,
        };
        let info = BackendInfo {
            backend,
            adapter_name: state.adapter_info.name.clone(),
            driver: state.adapter_info.driver.clone(),
            driver_info: state.adapter_info.driver_info.clone(),
            device_type: format!("{:?}", state.adapter_info.device_type),
            is_gpu: true,
            fallback_reason: None,
        };
        Ok(Self {
            gpu: Some(state),
            info,
        })
    }

    /// Explicitly construct a deterministic CPU-fallback context without probing GPU drivers.
    pub fn cpu_only() -> Self {
        Self::cpu_only_with_reason("explicit CPU fallback requested".to_string())
    }

    fn cpu_only_with_reason(reason: String) -> Self {
        Self {
            gpu: None,
            info: BackendInfo {
                backend: ComputeBackend::CpuFallback,
                adapter_name: "pixelogy-engine deterministic CPU fallback".to_string(),
                driver: "pixelogy-engine".to_string(),
                driver_info: env!("CARGO_PKG_VERSION").to_string(),
                device_type: "CpuFallback".to_string(),
                is_gpu: false,
                fallback_reason: Some(reason),
            },
        }
    }

    /// Return metadata describing the active backend (Metal/Vulkan/DX12 or `CpuFallback`).
    pub fn backend_info(&self) -> &BackendInfo {
        &self.info
    }

    /// Returns `true` if a physical GPU device is active; `false` if running on CPU fallback.
    pub fn is_gpu(&self) -> bool {
        self.gpu.is_some()
    }

    /// Validate all 4 shared `.wgsl` compute shaders via `naga`.
    pub fn validate_shaders(&self) -> WgpuResult<Vec<ShaderValidationReport>> {
        validate_all_compute_shaders()
    }

    /// Run 3D FFT Richardson-Lucy deconvolution on GPU (if available) or deterministic
    /// `pixelogy-engine` CPU fallback.
    pub fn fft3d_richardson_lucy(
        &self,
        volume: &[f32],
        dims: [usize; 3],
        psf: &[f32],
        psf_dims: [usize; 3],
        config: &Fft3dRlConfig,
    ) -> WgpuResult<Fft3dRlOutput> {
        if let Some(ref gpu) = self.gpu {
            gpu.dispatch_fft3d_rl(volume, dims, psf, psf_dims, config)
        } else {
            run_fft3d_rl_cpu(volume, dims, psf, psf_dims, config)
        }
    }

    /// Run 3D separable Gaussian Hessian + analytical 3x3 Frangi vesselness filter on GPU
    /// (if available) or deterministic `pixelogy-engine` CPU fallback.
    pub fn hessian3d_frangi(
        &self,
        volume: &[f32],
        dims: [usize; 3],
        config: &Hessian3dFrangiConfig,
    ) -> WgpuResult<Hessian3dFrangiOutput> {
        if let Some(ref gpu) = self.gpu {
            gpu.dispatch_hessian3d_frangi(volume, dims, config)
        } else {
            run_hessian3d_frangi_cpu(volume, dims, config)
        }
    }

    /// Run BaSiC retrospective shading residual/soft-thresholding shrinkage + field update
    /// iterations on GPU (if available) or deterministic CPU fallback.
    pub fn basic_shading_step(
        &self,
        stack: &[f32],
        initial_state: &BasicShadingState,
        config: &BasicShadingConfig,
    ) -> WgpuResult<BasicShadingOutput> {
        if let Some(ref gpu) = self.gpu {
            gpu.dispatch_basic_shading_step(stack, initial_state, config)
        } else {
            run_basic_shading_step_cpu(stack, initial_state, config)
        }
    }

    /// Prospective flat-field / dark-field illumination correction via `pixelogy-engine`.
    pub fn apply_prospective_flat_field(
        &self,
        raw: &[f32],
        flat_field: &[f32],
        dark_frame: Option<&[f32]>,
        eps: f32,
    ) -> WgpuResult<Vec<f32>> {
        apply_prospective_flat_field_cpu(raw, flat_field, dark_frame, eps)
    }

    /// Run multi-scale Lucas-Kanade or Horn-Schunck dense optical-flow registration on GPU
    /// (if available) or deterministic CPU fallback.
    pub fn optical_flow_register(
        &self,
        fixed: &[f32],
        moving: &[f32],
        width: usize,
        height: usize,
        config: &OptFlowConfig,
    ) -> WgpuResult<OptFlowOutput> {
        if let Some(ref gpu) = self.gpu {
            gpu.dispatch_optflow_reg(fixed, moving, width, height, config)
        } else {
            run_optflow_reg_cpu(fixed, moving, width, height, config)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelogy_engine::deconv::{
        convolve_3d_fft, fft_3d, generate_gaussian_psf_3d, BoundaryMode,
    };
    use pixelogy_engine::microscopy::flat_field_correct;
    use pixelogy_engine::vesselness::{frangi_vesselness_3d, FrangiParams, VesselPolarity};

    const PARITY_TOL: f64 = 1e-4;

    #[test]
    fn test_all_four_wgsl_shaders_parse_and_validate_via_naga() {
        let reports = validate_all_compute_shaders().expect("all 4 WGSL shaders must validate");
        assert_eq!(reports.len(), 4);

        assert_eq!(reports[0].shader_name, "fft3d_rl");
        assert_eq!(reports[0].entry_points.len(), 4);
        assert_eq!(reports[1].shader_name, "hessian3d_frangi");
        assert_eq!(reports[1].entry_points.len(), 3);
        assert_eq!(reports[2].shader_name, "basic_shading");
        assert_eq!(reports[2].entry_points.len(), 3);
        assert_eq!(reports[3].shader_name, "optflow_reg");
        assert_eq!(reports[3].entry_points.len(), 4);

        // Exported &'static str constants must be non-empty and match registry.
        assert!(!FFT3D_RL_WGSL.is_empty());
        assert!(!HESSIAN3D_FRANGI_WGSL.is_empty());
        assert!(!BASIC_SHADING_WGSL.is_empty());
        assert!(!OPTFLOW_REG_WGSL.is_empty());

        // Negative test: invalid WGSL must be rejected cleanly by naga.
        let bad =
            validate_wgsl_shader("broken", "@compute fn bad() { let x: f32 = 1u; }", &["bad"]);
        assert!(bad.is_err());
    }

    #[test]
    fn test_context_init_and_backend_info() {
        let ctx = GpuComputeContext::try_init_gpu();
        let info = ctx.backend_info();
        assert!(!info.adapter_name.is_empty());
        if ctx.is_gpu() {
            assert!(info.is_gpu);
            assert_ne!(info.backend, ComputeBackend::CpuFallback);
            assert!(info.fallback_reason.is_none());
        } else {
            assert!(!info.is_gpu);
            assert_eq!(info.backend, ComputeBackend::CpuFallback);
            assert!(info.fallback_reason.is_some());
        }

        let cpu_ctx = GpuComputeContext::cpu_only();
        assert!(!cpu_ctx.is_gpu());
        assert_eq!(cpu_ctx.backend_info().backend, ComputeBackend::CpuFallback);
    }

    #[test]
    fn test_stockham_fft3d_butterfly_matches_engine_fft3d() {
        let dims = [8usize, 4, 4];
        let n = dims[0] * dims[1] * dims[2];
        let mut input = Vec::with_capacity(n);
        let mut re_ref = Vec::with_capacity(n);
        let mut im_ref = Vec::with_capacity(n);
        for i in 0..n {
            let r = ((i as f64) * 0.37).sin() + 0.5 * ((i as f64) * 0.13).cos();
            let im = ((i as f64) * 0.21).cos() * 0.25;
            input.push([r as f32, im as f32]);
            re_ref.push(r);
            im_ref.push(im);
        }

        let fwd_stockham = stockham_fft_3d_reference(&input, dims, false).unwrap();
        fft_3d(&mut re_ref, &mut im_ref, dims[0], dims[1], dims[2], false).unwrap();

        let mut max_err = 0.0_f64;
        for i in 0..n {
            let er = (f64::from(fwd_stockham[i][0]) - re_ref[i]).abs();
            let ei = (f64::from(fwd_stockham[i][1]) - im_ref[i]).abs();
            max_err = max_err.max(er).max(ei);
        }
        assert!(
            max_err <= PARITY_TOL,
            "Stockham 3D forward FFT max error {max_err} > {PARITY_TOL}"
        );

        let inv_stockham = stockham_fft_3d_reference(&fwd_stockham, dims, true).unwrap();
        let mut rt_err = 0.0_f64;
        for i in 0..n {
            rt_err = rt_err
                .max((f64::from(inv_stockham[i][0]) - f64::from(input[i][0])).abs())
                .max((f64::from(inv_stockham[i][1]) - f64::from(input[i][1])).abs());
        }
        assert!(
            rt_err <= PARITY_TOL,
            "Stockham 3D round-trip FFT max error {rt_err} > {PARITY_TOL}"
        );
    }

    #[test]
    fn test_fft3d_richardson_lucy_parity_and_sharpening() {
        let ctx = GpuComputeContext::try_init_gpu();
        let dims = [8usize, 8, 8];
        let n = dims[0] * dims[1] * dims[2];

        // Ground-truth 3D volume with bright central bead + faint offset bead.
        let mut truth = vec![0.05_f64; n];
        truth[(4 * 8 + 4) * 8 + 4] += 10.0;
        truth[(2 * 8 + 5) * 8 + 3] += 4.0;

        let psf_dims = [5usize, 5, 5];
        let psf_f64 = generate_gaussian_psf_3d(5, 5, 5, 0.9, 0.9, 0.9).unwrap();
        let blurred_f64 = convolve_3d_fft(
            &truth,
            dims[0],
            dims[1],
            dims[2],
            &psf_f64,
            psf_dims[0],
            psf_dims[1],
            psf_dims[2],
            BoundaryMode::Reflective,
        )
        .unwrap();

        let blurred_f32: Vec<f32> = blurred_f64.iter().map(|&v| v as f32).collect();
        let psf_f32: Vec<f32> = psf_f64.iter().map(|&v| v as f32).collect();

        let cfg = Fft3dRlConfig {
            iterations: 12,
            epsilon: 1e-6,
            boundary: BoundaryMode::Reflective,
        };
        let out = ctx
            .fft3d_richardson_lucy(&blurred_f32, dims, &psf_f32, psf_dims, &cfg)
            .unwrap();
        let cpu_ref = run_fft3d_rl_cpu(&blurred_f32, dims, &psf_f32, psf_dims, &cfg).unwrap();

        assert_eq!(out.restored.len(), n);
        let max_diff = out
            .restored
            .iter()
            .zip(cpu_ref.restored.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff <= PARITY_TOL,
            "3D RL parity max_diff {max_diff} > {PARITY_TOL}"
        );

        // Verify deconvolution genuinely sharpens the central peak and conserves flux.
        let center_idx = (4 * 8 + 4) * 8 + 4;
        assert!(
            out.restored[center_idx] > blurred_f32[center_idx] * 1.5,
            "RL deconvolution should sharpen peak: restored={} vs blurred={}",
            out.restored[center_idx],
            blurred_f32[center_idx]
        );
        let flux_rel_err = (out.flux_output - out.flux_input).abs() / out.flux_input.max(1e-9);
        assert!(flux_rel_err < 0.05, "flux_rel_err={flux_rel_err}");
    }

    #[test]
    fn test_hessian3d_frangi_parity_and_tube_detection() {
        let ctx = GpuComputeContext::try_init_gpu();
        let dims = [16usize, 16, 16];
        let [w, h, d] = dims;
        let mut vol_f64 = vec![0.0_f64; w * h * d];

        // Synthetic 3D bright vessel tube aligned along the Z axis at (x=8, y=8), radius ~1.5.
        for z in 0..d {
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f64) - 8.0;
                    let dy = (y as f64) - 8.0;
                    let r2 = dx * dx + dy * dy;
                    vol_f64[(z * h + y) * w + x] = (-r2 / (2.0 * 1.5 * 1.5)).exp();
                }
            }
        }
        let vol_f32: Vec<f32> = vol_f64.iter().map(|&v| v as f32).collect();

        let cfg = Hessian3dFrangiConfig {
            sigmas: vec![1.0, 1.5],
            alpha: 0.5,
            beta: 0.5,
            gamma: None,
            polarity: VesselPolarity::BrightTubes,
            voxel_size_um: [1.0, 1.0, 1.0],
        };
        let out = ctx.hessian3d_frangi(&vol_f32, dims, &cfg).unwrap();

        let engine_ref = frangi_vesselness_3d(
            &vol_f64,
            w,
            h,
            d,
            &FrangiParams {
                sigmas: vec![1.0, 1.5],
                alpha: 0.5,
                beta: 0.5,
                gamma: None,
                polarity: VesselPolarity::BrightTubes,
                voxel_size_um: [1.0, 1.0, 1.0],
            },
        )
        .unwrap();

        let max_diff = out
            .vesselness
            .iter()
            .zip(engine_ref.vesselness.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_diff <= PARITY_TOL,
            "3D Frangi parity max_diff {max_diff} > {PARITY_TOL}"
        );

        // Centerline of tube must have high vesselness; far corner must be ~0.
        let center_v = out.vesselness[(8 * h + 8) * w + 8];
        let bg_v = out.vesselness[(8 * h + 1) * w + 1];
        assert!(
            center_v > 0.7,
            "tube centerline vesselness should be > 0.7, got {center_v}"
        );
        assert!(
            bg_v < 0.05,
            "background vesselness should be < 0.05, got {bg_v}"
        );
    }

    #[test]
    fn test_basic_shading_step_parity_and_field_recovery() {
        let ctx = GpuComputeContext::try_init_gpu();
        let w = 16usize;
        let h = 16usize;
        let n_pix = w * h;
        let num_frames = 12usize;

        // Ground-truth smooth radial vignetting flat-field S(p) and small dark-field D(p).
        let mut true_flat = vec![0.0_f32; n_pix];
        let mut true_dark = vec![0.0_f32; n_pix];
        for y in 0..h {
            for x in 0..w {
                let nx = ((x as f32) - 7.5) / 8.0;
                let ny = ((y as f32) - 7.5) / 8.0;
                true_flat[y * w + x] = 1.15 - 0.35 * (nx * nx + ny * ny);
                true_dark[y * w + x] = 0.08 + 0.02 * nx;
            }
        }

        // Varying per-frame baseline intensities + sparse bright moving biological spots.
        let baselines: Vec<f32> = (0..num_frames)
            .map(|t| 0.7 + 0.6 * (t as f32) / ((num_frames - 1) as f32))
            .collect();
        let mut stack = vec![0.0_f32; num_frames * n_pix];
        for t in 0..num_frames {
            let bx = (t * 3 + 2) % w;
            let by = (t * 5 + 1) % h;
            for p in 0..n_pix {
                let mut val = true_flat[p] * baselines[t] + true_dark[p];
                let x = p % w;
                let y = p / w;
                if x == bx && y == by {
                    val += 2.5; // sparse foreground emitter
                }
                stack[t * n_pix + p] = val;
            }
        }

        let mut init = BasicShadingState::initialized_from_stack(&stack, w, h, num_frames).unwrap();
        init.frame_baseline = baselines.clone();

        let cfg = BasicShadingConfig {
            mu: 1.0,
            lambda_residual: 0.15,
            weight_eps: 0.05,
            flat_eps: 1e-6,
            estimate_darkfield: true,
            iterations: 12,
        };
        let out = ctx.basic_shading_step(&stack, &init, &cfg).unwrap();

        // Independent f64 reference check for one-step shrinkage + normal equations.
        let ref_out = run_basic_shading_step_cpu(&stack, &init, &cfg).unwrap();
        let max_flat_diff = out
            .state
            .flat_field
            .iter()
            .zip(ref_out.state.flat_field.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        let max_corr_diff = out
            .corrected_stack
            .iter()
            .zip(ref_out.corrected_stack.iter())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_flat_diff <= PARITY_TOL, "max_flat_diff={max_flat_diff}");
        assert!(max_corr_diff <= PARITY_TOL, "max_corr_diff={max_corr_diff}");

        // Recovered flat-field and dark-field must closely track ground truth despite sparse spots.
        let mean_flat_err: f64 = out
            .state
            .flat_field
            .iter()
            .zip(true_flat.iter())
            .map(|(&est, &gt)| (f64::from(est) - f64::from(gt)).abs())
            .sum::<f64>()
            / (n_pix as f64);
        let mean_dark_err: f64 = out
            .state
            .dark_field
            .iter()
            .zip(true_dark.iter())
            .map(|(&est, &gt)| (f64::from(est) - f64::from(gt)).abs())
            .sum::<f64>()
            / (n_pix as f64);
        assert!(
            mean_flat_err < 0.03,
            "recovered flat-field MAE {mean_flat_err} too large"
        );
        assert!(
            mean_dark_err < 0.03,
            "recovered dark-field MAE {mean_dark_err} too large"
        );

        // Prospective flat-field parity against pixelogy-engine::microscopy::flat_field_correct.
        let frame0 = &stack[..n_pix];
        let prosp = ctx
            .apply_prospective_flat_field(frame0, &true_flat, Some(&true_dark), 1e-6)
            .unwrap();
        let frame0_f64: Vec<f64> = frame0.iter().map(|&v| f64::from(v)).collect();
        let flat_f64: Vec<f64> = true_flat.iter().map(|&v| f64::from(v)).collect();
        let dark_f64: Vec<f64> = true_dark.iter().map(|&v| f64::from(v)).collect();
        let engine_prosp =
            flat_field_correct(&frame0_f64, &flat_f64, Some(&dark_f64), 1e-6).unwrap();
        let prosp_diff = prosp
            .iter()
            .zip(engine_prosp.iter())
            .map(|(&a, &b)| (f64::from(a) - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            prosp_diff <= PARITY_TOL,
            "prospective flat-field max_diff {prosp_diff} > {PARITY_TOL}"
        );
    }

    #[test]
    fn test_optical_flow_lucas_kanade_and_horn_schunck_parity_and_shift_recovery() {
        let ctx = GpuComputeContext::try_init_gpu();
        let w = 32usize;
        let h = 32usize;

        // Smooth richly-textured synthetic bio-image with known ground-truth shift (dx=1.5, dy=-1.0).
        let eval_tex = |x: f64, y: f64| -> f32 {
            let v = (0.35 * x).sin() * (0.35 * y).cos()
                + 0.6 * (0.22 * x + 0.18 * y).cos()
                + 0.8 * (-((x - 16.0).powi(2) + (y - 16.0).powi(2)) / 36.0).exp();
            v as f32
        };

        let true_u = 1.5_f64;
        let true_v = -1.0_f64;
        let mut fixed = vec![0.0_f32; w * h];
        let mut moving = vec![0.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                fixed[y * w + x] = eval_tex(x as f64, y as f64);
                // moving(x + true_u, y + true_v) == fixed(x, y) => moving(x, y) = tex(x - true_u, y - true_v)
                moving[y * w + x] = eval_tex((x as f64) - true_u, (y as f64) - true_v);
            }
        }

        // Initial unwarped L2 residual
        let init_l2 = (fixed
            .iter()
            .zip(moving.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / ((w * h) as f64))
            .sqrt();

        // 1. Multi-scale Lucas-Kanade
        let lk_cfg = OptFlowConfig {
            method: OptFlowMethod::LucasKanade,
            pyramid_levels: 3,
            iterations_per_level: 10,
            window_radius: 2,
            alpha: 0.5,
            damping: 1e-4,
            max_step: 2.0,
        };
        let lk_out = ctx
            .optical_flow_register(&fixed, &moving, w, h, &lk_cfg)
            .unwrap();
        let lk_ref = run_optflow_reg_cpu(&fixed, &moving, w, h, &lk_cfg).unwrap();

        let lk_diff = lk_out
            .flow_u
            .iter()
            .zip(lk_ref.flow_u.iter())
            .chain(lk_out.flow_v.iter().zip(lk_ref.flow_v.iter()))
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            lk_diff <= PARITY_TOL,
            "Lucas-Kanade parity max_diff {lk_diff} > {PARITY_TOL}"
        );

        // Interior pixels must recover (true_u, true_v) accurately and drastically cut residual L2.
        let mut sum_u = 0.0_f64;
        let mut sum_v = 0.0_f64;
        let mut cnt = 0usize;
        for y in 6..(h - 6) {
            for x in 6..(w - 6) {
                sum_u += f64::from(lk_out.flow_u[y * w + x]);
                sum_v += f64::from(lk_out.flow_v[y * w + x]);
                cnt += 1;
            }
        }
        let mean_u = sum_u / (cnt as f64);
        let mean_v = sum_v / (cnt as f64);
        assert!(
            (mean_u - true_u).abs() < 0.08 && (mean_v - true_v).abs() < 0.08,
            "LK recovered shift ({mean_u:.3}, {mean_v:.3}) vs true ({true_u}, {true_v})"
        );
        assert!(
            lk_out.mean_residual_l2 < init_l2 * 0.25,
            "LK residual {} did not drop below 25% of initial {}",
            lk_out.mean_residual_l2,
            init_l2
        );

        // 2. Multi-scale Horn-Schunck
        let hs_cfg = OptFlowConfig {
            method: OptFlowMethod::HornSchunck,
            pyramid_levels: 3,
            iterations_per_level: 25,
            window_radius: 2,
            alpha: 0.35,
            damping: 1e-4,
            max_step: 1.5,
        };
        let hs_out = ctx
            .optical_flow_register(&fixed, &moving, w, h, &hs_cfg)
            .unwrap();
        let hs_ref = run_optflow_reg_cpu(&fixed, &moving, w, h, &hs_cfg).unwrap();

        let hs_diff = hs_out
            .flow_u
            .iter()
            .zip(hs_ref.flow_u.iter())
            .chain(hs_out.flow_v.iter().zip(hs_ref.flow_v.iter()))
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            hs_diff <= PARITY_TOL,
            "Horn-Schunck parity max_diff {hs_diff} > {PARITY_TOL}"
        );
        assert!(
            hs_out.mean_residual_l2 < init_l2 * 0.35,
            "HS residual {} did not drop below 35% of initial {}",
            hs_out.mean_residual_l2,
            init_l2
        );
    }
}
