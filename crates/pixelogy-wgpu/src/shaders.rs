//! Exported `.wgsl` compute shader sources (shared verbatim with Browser WebGPU
//! in `packages/pixelogy-gpu`) and `naga` static WGSL parser + type validator.

use crate::error::{WgpuError, WgpuResult};
use naga::valid::{Capabilities, ValidationFlags, Validator};
use serde::{Deserialize, Serialize};

/// Separable 3D radix-2 Stockham FFT + complex OTF multiply + Richardson-Lucy update shader.
pub const FFT3D_RL_WGSL: &str = include_str!("../shaders/fft3d_rl.wgsl");

/// Separable 3D Gaussian 0th/1st/2nd derivatives + analytical 3x3 symmetric eigenvalue Frangi filter.
pub const HESSIAN3D_FRANGI_WGSL: &str = include_str!("../shaders/hessian3d_frangi.wgsl");

/// Parallel per-pixel flat-field/dark-field residual & soft-thresholding shrinkage step for BaSiC.
pub const BASIC_SHADING_WGSL: &str = include_str!("../shaders/basic_shading.wgsl");

/// Multi-scale Lucas-Kanade / Horn-Schunck dense optical-flow warp & Jacobian update kernel.
pub const OPTFLOW_REG_WGSL: &str = include_str!("../shaders/optflow_reg.wgsl");

/// Metadata describing one shared `.wgsl` compute shader module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShaderDescriptor {
    pub name: &'static str,
    pub relative_path: &'static str,
    pub source: &'static str,
    pub entry_points: &'static [&'static str],
}

/// Complete registry of all 4 shared WGSL compute shaders exported by `pixelogy-wgpu`.
pub const ALL_COMPUTE_SHADERS: &[ShaderDescriptor] = &[
    ShaderDescriptor {
        name: "fft3d_rl",
        relative_path: "shaders/fft3d_rl.wgsl",
        source: FFT3D_RL_WGSL,
        entry_points: &[
            "stockham_fft_stage",
            "complex_mul_otf",
            "rl_ratio",
            "rl_update",
        ],
    },
    ShaderDescriptor {
        name: "hessian3d_frangi",
        relative_path: "shaders/hessian3d_frangi.wgsl",
        source: HESSIAN3D_FRANGI_WGSL,
        entry_points: &[
            "convolve_axis_3d",
            "hessian_eigenvalues_3d",
            "frangi_vesselness_3d",
        ],
    },
    ShaderDescriptor {
        name: "basic_shading",
        relative_path: "shaders/basic_shading.wgsl",
        source: BASIC_SHADING_WGSL,
        entry_points: &[
            "basic_residual_shrinkage",
            "basic_update_fields",
            "apply_shading_correction",
        ],
    },
    ShaderDescriptor {
        name: "optflow_reg",
        relative_path: "shaders/optflow_reg.wgsl",
        source: OPTFLOW_REG_WGSL,
        entry_points: &[
            "warp_and_gradients",
            "lucas_kanade_update",
            "horn_schunck_update",
            "upsample_flow_2x",
        ],
    },
];

/// Validated metadata for a single `@compute` entry point verified by `naga`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValidatedEntryPoint {
    pub name: String,
    pub workgroup_size: [u32; 3],
}

/// Report produced by `validate_wgsl_shader` after full `naga` parse & type validation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ShaderValidationReport {
    pub shader_name: String,
    pub entry_points: Vec<ValidatedEntryPoint>,
    pub global_variable_count: usize,
    pub function_count: usize,
}

/// Parse and strictly type-validate a WGSL compute shader source using `naga`
/// (with WebGPU base capabilities so shaders are guaranteed portable to Browser WebGPU
/// as well as native Metal/Vulkan/DX12).
pub fn validate_wgsl_shader(
    shader_name: &str,
    source: &str,
    expected_entry_points: &[&str],
) -> WgpuResult<ShaderValidationReport> {
    let module =
        naga::front::wgsl::parse_str(source).map_err(|err| WgpuError::ShaderParseError {
            shader: shader_name.to_string(),
            detail: err.emit_to_string(source),
        })?;

    let mut validator = Validator::new(ValidationFlags::all(), Capabilities::empty());
    validator
        .validate(&module)
        .map_err(|err| WgpuError::ShaderValidationError {
            shader: shader_name.to_string(),
            detail: err.emit_to_string(source),
        })?;

    let mut entry_points = Vec::with_capacity(module.entry_points.len());
    for ep in &module.entry_points {
        if ep.stage != naga::ShaderStage::Compute {
            return Err(WgpuError::ShaderValidationError {
                shader: shader_name.to_string(),
                detail: format!(
                    "entry point '{}' has stage {:?}, expected Compute",
                    ep.name, ep.stage
                ),
            });
        }
        let wg = ep.workgroup_size;
        let invocations = wg[0].saturating_mul(wg[1]).saturating_mul(wg[2]);
        if invocations == 0 || invocations > 256 {
            return Err(WgpuError::ShaderValidationError {
                shader: shader_name.to_string(),
                detail: format!(
                    "entry point '{}' workgroup_size {:?} ({invocations} invocations) outside WebGPU base range 1..=256",
                    ep.name, wg
                ),
            });
        }
        entry_points.push(ValidatedEntryPoint {
            name: ep.name.clone(),
            workgroup_size: wg,
        });
    }

    for &expected in expected_entry_points {
        if !entry_points.iter().any(|ep| ep.name == expected) {
            return Err(WgpuError::ShaderValidationError {
                shader: shader_name.to_string(),
                detail: format!("missing expected @compute entry point '{expected}'"),
            });
        }
    }

    Ok(ShaderValidationReport {
        shader_name: shader_name.to_string(),
        entry_points,
        global_variable_count: module.global_variables.len(),
        function_count: module.functions.len(),
    })
}

/// Parse and validate all 4 bundled `.wgsl` compute shaders via `naga`.
pub fn validate_all_compute_shaders() -> WgpuResult<Vec<ShaderValidationReport>> {
    let mut reports = Vec::with_capacity(ALL_COMPUTE_SHADERS.len());
    for desc in ALL_COMPUTE_SHADERS {
        reports.push(validate_wgsl_shader(
            desc.name,
            desc.source,
            desc.entry_points,
        )?);
    }
    Ok(reports)
}
