use pixelogy_engine::error::EngineError;
use thiserror::Error;

/// Structured errors returned by `pixelogy-wgpu`.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum WgpuError {
    #[error("WGPU_NO_ADAPTER: {0}")]
    NoAdapter(String),

    #[error("WGPU_DEVICE_ERROR: {0}")]
    DeviceError(String),

    #[error("WGPU_SHADER_PARSE_ERROR ({shader}): {detail}")]
    ShaderParseError { shader: String, detail: String },

    #[error("WGPU_SHADER_VALIDATION_ERROR ({shader}): {detail}")]
    ShaderValidationError { shader: String, detail: String },

    #[error("WGPU_INVALID_INPUT: {0}")]
    InvalidInput(String),

    #[error("WGPU_EXECUTION_ERROR: {0}")]
    ExecutionError(String),

    #[error("WGPU_ENGINE_ERROR: {0}")]
    Engine(#[from] EngineError),
}

pub type WgpuResult<T> = Result<T, WgpuError>;
