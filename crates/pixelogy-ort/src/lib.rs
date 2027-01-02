//! Verified dynamic ONNX Runtime (`libonnxruntime`) execution provider bridge for Pixelogy.
//!
//! Security & licensing invariants:
//! - `#![forbid(unsafe_code)]` across the entire crate.
//! - Zero bundled C/C++ ONNX Runtime binaries: loads user-installed `libonnxruntime.{dylib,so,dll}`
//!   dynamically via `ort` `load-dynamic` ONLY after enforcing owner-only permissions, `O_NOFOLLOW`
//!   symlink refusal, and constant-time SHA-256 verification against the `.sha256` sidecar file.
//! - Kept strictly outside `pixelogy-engine` and `pixelogy-wasm` so `wasm32-unknown-unknown`
//!   remains 100% pure Rust with zero native FFI dependencies.
//! - Gracefully reports `ORT_RUNTIME_NOT_INSTALLED` when the optional shared library is absent
//!   so callers fall back cleanly to pure-Rust `tract-onnx`.

#![forbid(unsafe_code)]

use pixelogy_engine::error::{EngineError, EngineResult};
use pixelogy_engine::onnx::{
    constant_time_eq, verify_model_manifest_and_bytes, OnnxModelManifest, OnnxTensorOutput,
    MAX_ONNX_3D_VOXELS, MAX_ONNX_BATCH_CHANNELS, SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use thiserror::Error;

/// Maximum accepted `.sha256` sidecar byte length (guards against memory abuse).
const MAX_SIDECAR_BYTES: usize = 4096;

/// Maximum accepted `libonnxruntime` shared library size (2 GiB safety ceiling).
const MAX_DYLIB_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Maximum total scalar elements allowed in a single `NamedInputTensor`.
pub const MAX_ORT_INPUT_ELEMENTS: usize = MAX_ONNX_3D_VOXELS * MAX_ONNX_BATCH_CHANNELS;

/// Structured errors returned by the verified dynamic ONNX Runtime bridge.
#[derive(Debug, Error, Clone, PartialEq)]
pub enum OrtError {
    #[error("ORT_RUNTIME_NOT_INSTALLED: ONNX Runtime shared library not found in '{path}' ({detail}); fall back to pure-Rust tract-onnx")]
    RuntimeNotInstalled { path: String, detail: String },

    #[error("ORT_SIDECAR_MISSING: required SHA-256 sidecar '{sidecar_path}' is missing for '{dylib_path}'")]
    SidecarMissing {
        dylib_path: String,
        sidecar_path: String,
    },

    #[error("ORT_SECURITY_VIOLATION: {0}")]
    SecurityViolation(String),

    #[error("ORT_INTEGRITY_MISMATCH: SHA-256 verification failed for '{dylib_path}' (expected {expected}, got {actual})")]
    IntegrityMismatch {
        dylib_path: String,
        expected: String,
        actual: String,
    },

    #[error("AIRGAPPED_MODE_BLOCKED: {0}")]
    AirgappedBlocked(String),

    #[error("ORT_INIT_FAILED: {0}")]
    InitializationFailed(String),

    #[error("ORT_SESSION_ERROR: {0}")]
    SessionError(String),

    #[error("ORT_INFERENCE_ERROR: {0}")]
    InferenceError(String),

    #[error("ORT_ENGINE_ERROR: {0}")]
    Engine(#[from] EngineError),
}

impl OrtError {
    /// Stable machine-readable error code for CLI / UI / fallback routing.
    pub fn code(&self) -> &'static str {
        match self {
            OrtError::RuntimeNotInstalled { .. } => "ORT_RUNTIME_NOT_INSTALLED",
            OrtError::SidecarMissing { .. } => "ORT_SIDECAR_MISSING",
            OrtError::SecurityViolation(_) => "ORT_SECURITY_VIOLATION",
            OrtError::IntegrityMismatch { .. } => "ORT_INTEGRITY_MISMATCH",
            OrtError::AirgappedBlocked(_) => "AIRGAPPED_MODE_BLOCKED",
            OrtError::InitializationFailed(_) => "ORT_INIT_FAILED",
            OrtError::SessionError(_) => "ORT_SESSION_ERROR",
            OrtError::InferenceError(_) => "ORT_INFERENCE_ERROR",
            OrtError::Engine(_) => "ORT_ENGINE_ERROR",
        }
    }

    /// Returns `true` when the optional `libonnxruntime` dylib is absent and callers should
    /// fall back cleanly to pure-Rust `tract-onnx`.
    pub fn should_fallback_to_tract(&self) -> bool {
        matches!(self, OrtError::RuntimeNotInstalled { .. })
    }
}

impl From<OrtError> for EngineError {
    fn from(err: OrtError) -> Self {
        match err {
            OrtError::Engine(inner) => inner,
            OrtError::SecurityViolation(msg) => {
                EngineError::ForbiddenOperation(format!("ORT_SECURITY_VIOLATION: {msg}"))
            }
            OrtError::IntegrityMismatch { .. } | OrtError::AirgappedBlocked(_) => {
                EngineError::ForbiddenOperation(err.to_string())
            }
            OrtError::RuntimeNotInstalled { .. } | OrtError::SidecarMissing { .. } => {
                EngineError::InvalidInput(err.to_string())
            }
            OrtError::InitializationFailed(_)
            | OrtError::SessionError(_)
            | OrtError::InferenceError(_) => EngineError::NumericalError(err.to_string()),
        }
    }
}

/// Named `f32` tensor input supporting 4D (`NCHW`), 5D (`NCDHW`), and multi-input ONNX graphs
/// (such as interactive SAM2 prompt decoders and Trackastra linkers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NamedInputTensor {
    pub name: String,
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

impl NamedInputTensor {
    /// Construct and validate a named `f32` tensor.
    pub fn new(name: impl Into<String>, shape: Vec<usize>, data: Vec<f32>) -> EngineResult<Self> {
        let tensor = Self {
            name: name.into(),
            shape,
            data,
        };
        tensor.validate()?;
        Ok(tensor)
    }

    /// Validate non-empty name, non-zero dimensions, bounded element count, and exact length match.
    pub fn validate(&self) -> EngineResult<()> {
        if self.name.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "NamedInputTensor name must not be empty".to_string(),
            ));
        }
        if self.shape.is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "NamedInputTensor '{}' shape must not be empty",
                self.name
            )));
        }
        let mut total: usize = 1;
        for &dim in &self.shape {
            if dim == 0 {
                return Err(EngineError::InvalidInput(format!(
                    "NamedInputTensor '{}' shape {:?} must have all dimensions > 0",
                    self.name, self.shape
                )));
            }
            total = total.checked_mul(dim).ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "NamedInputTensor '{}' shape {:?} overflows usize",
                    self.name, self.shape
                ))
            })?;
        }
        if total > MAX_ORT_INPUT_ELEMENTS {
            return Err(EngineError::InvalidInput(format!(
                "NamedInputTensor '{}' element count {total} exceeds maximum {MAX_ORT_INPUT_ELEMENTS}",
                self.name
            )));
        }
        if self.data.len() != total {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{:?} ({total})", self.shape),
                actual: self.data.len().to_string(),
            });
        }
        Ok(())
    }
}

/// Execution provider preference for verified dynamic ONNX Runtime sessions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OrtExecutionProviderPreference {
    #[default]
    Auto,
    Cpu,
    CoreMl,
    DirectMl,
    Cuda {
        device_id: i32,
    },
    TensorRt {
        device_id: i32,
    },
}

impl OrtExecutionProviderPreference {
    /// Parse a CLI/config provider name (`auto`, `cpu`, `coreml`, `directml`, `cuda`, `tensorrt`)
    /// with an optional GPU `device_id` for CUDA/TensorRT.
    pub fn from_cli_str(raw: &str, device_id: i32) -> Result<Self, OrtError> {
        let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
        match norm.as_str() {
            "auto" => Ok(Self::Auto),
            "cpu" | "cpuexecutionprovider" => Ok(Self::Cpu),
            "coreml" | "core_ml" | "coremlexecutionprovider" => Ok(Self::CoreMl),
            "directml" | "direct_ml" | "dml" | "dmlexecutionprovider" => Ok(Self::DirectMl),
            "cuda" | "cudaexecutionprovider" => Ok(Self::Cuda { device_id }),
            "tensorrt" | "tensor_rt" | "trt" | "tensorrtexecutionprovider" => {
                Ok(Self::TensorRt { device_id })
            }
            other => Err(OrtError::InitializationFailed(format!(
                "Unsupported execution provider '{other}'. Expected one of: auto, cpu, coreml, directml, cuda, tensorrt"
            ))),
        }
    }

    /// Canonical ONNX Runtime execution provider identifier.
    pub fn canonical_ep_name(&self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::Cpu => "CPUExecutionProvider",
            Self::CoreMl => "CoreMLExecutionProvider",
            Self::DirectMl => "DmlExecutionProvider",
            Self::Cuda { .. } => "CUDAExecutionProvider",
            Self::TensorRt { .. } => "TensorrtExecutionProvider",
        }
    }

    /// Short CLI-friendly provider slug.
    pub fn as_cli_name(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::CoreMl => "coreml",
            Self::DirectMl => "directml",
            Self::Cuda { .. } => "cuda",
            Self::TensorRt { .. } => "tensorrt",
        }
    }

    /// Returns `true` when this preference explicitly targets a GPU / accelerator EP.
    pub fn is_explicit_gpu(&self) -> bool {
        matches!(
            self,
            Self::CoreMl | Self::DirectMl | Self::Cuda { .. } | Self::TensorRt { .. }
        )
    }

    /// Optional GPU device ordinal for CUDA / TensorRT preferences.
    pub fn device_id(&self) -> Option<i32> {
        match self {
            Self::Cuda { device_id } | Self::TensorRt { device_id } => Some(*device_id),
            _ => None,
        }
    }

    /// Deterministic cache-key fragment so sessions compiled under different EP preferences
    /// are isolated inside `OrtSessionPool`.
    fn cache_key_suffix(&self) -> String {
        match self {
            Self::Auto => "auto".to_string(),
            Self::Cpu => "cpu".to_string(),
            Self::CoreMl => "coreml".to_string(),
            Self::DirectMl => "directml".to_string(),
            Self::Cuda { device_id } => format!("cuda:{device_id}"),
            Self::TensorRt { device_id } => format!("tensorrt:{device_id}"),
        }
    }
}

/// Returns `true` when the named ONNX Runtime execution provider supports hardware FP16 execution.
pub fn is_fp16_capable_provider(provider_name: &str) -> bool {
    let norm = provider_name.trim().to_ascii_lowercase();
    matches!(
        norm.as_str(),
        "coremlexecutionprovider"
            | "coreml"
            | "dmlexecutionprovider"
            | "directml"
            | "dml"
            | "cudaexecutionprovider"
            | "cuda"
            | "tensorrtexecutionprovider"
            | "tensorrt"
            | "trt"
    )
}

/// Structured runtime diagnostic & activation report for `pixelogy-ort`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrtRuntimeReport {
    pub active_provider: String,
    pub available_providers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dylib_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dylib_sha256: Option<String>,
    pub fp16_capable: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fallback_reason: Option<String>,
}

/// Precision variant for verified ONNX model weights.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelPrecisionVariant {
    #[default]
    Fp32,
    Fp16,
    Int8,
}

impl ModelPrecisionVariant {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp32 => "fp32",
            Self::Fp16 => "fp16",
            Self::Int8 => "int8",
        }
    }
}

/// Verified model precision selection result produced by `select_best_variant_for_provider`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectedModelVariant {
    pub variant: ModelPrecisionVariant,
    pub model_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_sha256: Option<String>,
    pub reason: String,
}

/// Pinned official ONNX Runtime release specification for deterministic, verified staging.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PinnedOrtReleaseSpec {
    pub id: String,
    pub version: String,
    pub target_os: String,
    pub target_arch: String,
    pub provider_profile: String,
    pub supported_providers: Vec<String>,
    pub fp16_capable: bool,
    pub archive_url: String,
    pub archive_sha256: String,
    pub archive_bytes: u64,
    pub dylib_filename: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub archive_member_path: Option<String>,
    pub license: String,
}

impl PinnedOrtReleaseSpec {
    /// Verify downloaded archive bytes against this release spec's pinned SHA-256 digest
    /// using constant-time digest comparison.
    pub fn verify_archive_bytes_constant_time(
        &self,
        archive_bytes: &[u8],
    ) -> Result<String, OrtError> {
        let expected = parse_sha256_sidecar_text(&self.archive_sha256, Path::new(&self.id))?;
        let actual = bytes_to_hex_lower(Sha256::digest(archive_bytes).as_slice());
        if !constant_time_eq(actual.as_bytes(), expected.as_bytes()) {
            return Err(OrtError::IntegrityMismatch {
                dylib_path: self.archive_url.clone(),
                expected,
                actual,
            });
        }
        Ok(actual)
    }

    /// Verify a candidate 64-character hex digest against this spec's pinned archive SHA-256
    /// using constant-time comparison.
    pub fn verify_archive_digest_constant_time(
        &self,
        candidate_sha256: &str,
    ) -> Result<(), OrtError> {
        let expected = parse_sha256_sidecar_text(&self.archive_sha256, Path::new(&self.id))?;
        let actual = parse_sha256_sidecar_text(candidate_sha256, Path::new("candidate.sha256"))?;
        if !constant_time_eq(actual.as_bytes(), expected.as_bytes()) {
            return Err(OrtError::IntegrityMismatch {
                dylib_path: self.archive_url.clone(),
                expected,
                actual,
            });
        }
        Ok(())
    }

    /// Verify an extracted runtime dylib and its `.sha256` sidecar on disk using `O_NOFOLLOW`,
    /// owner-only permission checks, and constant-time SHA-256 comparison.
    pub fn verify_installed_sidecar_in_dir(
        &self,
        runtimes_dir: &Path,
    ) -> Result<VerifiedOrtRuntime, OrtError> {
        let verified = verify_ort_runtime_in_dir(runtimes_dir)?;
        let actual_name = verified
            .dylib_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        if actual_name != self.dylib_filename {
            return Err(OrtError::SecurityViolation(format!(
                "Verified dylib filename '{actual_name}' does not match pinned spec '{}' expected filename '{}'",
                self.id, self.dylib_filename
            )));
        }
        Ok(verified)
    }
}

/// Pinned official Microsoft ONNX Runtime v1.20.1 release manifest registry covering
/// macOS arm64 (CoreML + CPU), Linux x86_64 (CPU & CUDA/TensorRT), and Windows x86_64 (DirectML).
pub fn pinned_ort_release_registry() -> Vec<PinnedOrtReleaseSpec> {
    vec![
        PinnedOrtReleaseSpec {
            id: "ort-1.20.1-macos-arm64-coreml".to_string(),
            version: "1.20.1".to_string(),
            target_os: "macos".to_string(),
            target_arch: "aarch64".to_string(),
            provider_profile: "coreml".to_string(),
            supported_providers: vec![
                "CoreMLExecutionProvider".to_string(),
                "CPUExecutionProvider".to_string(),
            ],
            fp16_capable: true,
            archive_url: "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-osx-arm64-1.20.1.tgz".to_string(),
            archive_sha256: "b678fc3c2354c771fea4fba420edeccfba205140088334df801e7fc40e83a57a".to_string(),
            archive_bytes: 7_878_242,
            dylib_filename: "libonnxruntime.dylib".to_string(),
            archive_member_path: None,
            license: "MIT".to_string(),
        },
        PinnedOrtReleaseSpec {
            id: "ort-1.20.1-linux-x86_64-cpu".to_string(),
            version: "1.20.1".to_string(),
            target_os: "linux".to_string(),
            target_arch: "x86_64".to_string(),
            provider_profile: "cpu".to_string(),
            supported_providers: vec!["CPUExecutionProvider".to_string()],
            fp16_capable: false,
            archive_url: "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz".to_string(),
            archive_sha256: "67db4dc1561f1e3fd42e619575c82c601ef89849afc7ea85a003abbac1a1a105".to_string(),
            archive_bytes: 6_191_581,
            dylib_filename: "libonnxruntime.so".to_string(),
            archive_member_path: None,
            license: "MIT".to_string(),
        },
        PinnedOrtReleaseSpec {
            id: "ort-1.20.1-linux-x86_64-cuda".to_string(),
            version: "1.20.1".to_string(),
            target_os: "linux".to_string(),
            target_arch: "x86_64".to_string(),
            provider_profile: "cuda".to_string(),
            supported_providers: vec![
                "CUDAExecutionProvider".to_string(),
                "TensorrtExecutionProvider".to_string(),
                "CPUExecutionProvider".to_string(),
            ],
            fp16_capable: true,
            archive_url: "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-gpu-1.20.1.tgz".to_string(),
            archive_sha256: "6bfb87c6ebe55367a94509b8ef062239e188dccf8d5caac8d6909b2344893bf0".to_string(),
            archive_bytes: 258_487_100,
            dylib_filename: "libonnxruntime.so".to_string(),
            archive_member_path: None,
            license: "MIT".to_string(),
        },
        PinnedOrtReleaseSpec {
            id: "ort-1.20.1-windows-x86_64-directml".to_string(),
            version: "1.20.1".to_string(),
            target_os: "windows".to_string(),
            target_arch: "x86_64".to_string(),
            provider_profile: "directml".to_string(),
            supported_providers: vec![
                "DmlExecutionProvider".to_string(),
                "CPUExecutionProvider".to_string(),
            ],
            fp16_capable: true,
            archive_url: "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.20.1/microsoft.ml.onnxruntime.directml.1.20.1.nupkg".to_string(),
            archive_sha256: "6763468507b7cfc777b1334b3e174c11a540ddacb7bd4354bc2e0ec89e56eec2".to_string(),
            archive_bytes: 15_844_459,
            dylib_filename: "onnxruntime.dll".to_string(),
            archive_member_path: Some("runtimes/win-x64/native/onnxruntime.dll".to_string()),
            license: "MIT".to_string(),
        },
    ]
}

/// Resolve a pinned ONNX Runtime release manifest for an explicit `(target_os, target_arch, provider)`.
/// Refuses resolution immediately with `OrtError::AirgappedBlocked` when `airgapped == true`.
pub fn resolve_pinned_ort_release_for_target(
    target_os: &str,
    target_arch: &str,
    provider: OrtExecutionProviderPreference,
    airgapped: bool,
) -> Result<PinnedOrtReleaseSpec, OrtError> {
    if airgapped {
        return Err(OrtError::AirgappedBlocked(
            "Refusing remote ONNX Runtime release resolution in --airgapped mode. Stage a verified local libonnxruntime binary and .sha256 sidecar instead.".to_string(),
        ));
    }

    let os = target_os.trim().to_ascii_lowercase();
    let arch = match target_arch.trim().to_ascii_lowercase().as_str() {
        "arm64" => "aarch64".to_string(),
        "x64" | "amd64" => "x86_64".to_string(),
        other => other.to_string(),
    };

    let desired_profile = match (os.as_str(), arch.as_str(), provider) {
        (
            "macos",
            "aarch64",
            OrtExecutionProviderPreference::Auto
            | OrtExecutionProviderPreference::CoreMl
            | OrtExecutionProviderPreference::Cpu,
        ) => "coreml",
        ("linux", "x86_64", OrtExecutionProviderPreference::Cpu) => "cpu",
        (
            "linux",
            "x86_64",
            OrtExecutionProviderPreference::Auto
            | OrtExecutionProviderPreference::Cuda { .. }
            | OrtExecutionProviderPreference::TensorRt { .. },
        ) => "cuda",
        (
            "windows",
            "x86_64",
            OrtExecutionProviderPreference::Auto
            | OrtExecutionProviderPreference::DirectMl
            | OrtExecutionProviderPreference::Cpu,
        ) => "directml",
        _ => {
            return Err(OrtError::InitializationFailed(format!(
                "No pinned ONNX Runtime release spec registered for target '{os}/{arch}' and provider '{}'",
                provider.as_cli_name()
            )));
        }
    };

    pinned_ort_release_registry()
        .into_iter()
        .find(|spec| {
            spec.target_os == os
                && spec.target_arch == arch
                && spec.provider_profile == desired_profile
        })
        .ok_or_else(|| {
            OrtError::InitializationFailed(format!(
                "Pinned ONNX Runtime release spec missing for '{os}/{arch}' profile '{desired_profile}'"
            ))
        })
}

/// Resolve a pinned ONNX Runtime release manifest for the current host OS and architecture.
/// Refuses immediately when `airgapped == true`.
pub fn resolve_pinned_ort_release_for_host(
    provider: OrtExecutionProviderPreference,
    airgapped: bool,
) -> Result<PinnedOrtReleaseSpec, OrtError> {
    resolve_pinned_ort_release_for_target(
        std::env::consts::OS,
        std::env::consts::ARCH,
        provider,
        airgapped,
    )
}

/// Verified on-disk metadata for `libonnxruntime.{dylib,so,dll}` after security & SHA-256 checks.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VerifiedOrtRuntime {
    pub dylib_path: PathBuf,
    pub sidecar_path: PathBuf,
    pub sha256: String,
    pub byte_len: u64,
}

/// Live probe status of the optional dynamic ONNX Runtime shared library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrtRuntimeStatus {
    pub available: bool,
    pub verified: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dylib_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    pub execution_providers: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    pub fallback_to_tract: bool,
    pub message: String,
}

/// Composite cache key for cached SAM2 image encoder embeddings (`(model_sha256, plane_blake3)`).
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct CachedEmbeddingKey {
    pub model_sha256: String,
    pub plane_blake3: String,
}

/// Handle to cached SAM2 image-encoder output tensors stored inside `OrtSessionPool`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CachedEmbeddingHandle {
    pub key: CachedEmbeddingKey,
    pub tensors: Vec<OnnxTensorOutput>,
    pub byte_size: usize,
}

/// Resolve the default per-user Pixelogy runtimes directory (`~/.pixelogy/runtimes`).
pub fn default_runtimes_dir() -> PathBuf {
    #[cfg(unix)]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".pixelogy").join("runtimes");
            }
        }
    }
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile).join(".pixelogy").join("runtimes");
            }
        }
    }
    PathBuf::from(".pixelogy").join("runtimes")
}

/// Platform-specific `libonnxruntime` filename candidates inside the runtimes directory.
pub fn platform_ort_dylib_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["libonnxruntime.dylib"]
    }
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll", "libonnxruntime.dll"]
    }
    #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
    {
        &["libonnxruntime.so"]
    }
}

/// Execution providers configured by this build target (in priority order, falling back to CPU).
pub fn compiled_execution_providers() -> Vec<String> {
    #[allow(unused_mut)]
    let mut eps = Vec::new();
    #[cfg(target_os = "macos")]
    {
        eps.push("CoreMLExecutionProvider".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        eps.push("DmlExecutionProvider".to_string());
        eps.push("CUDAExecutionProvider".to_string());
        eps.push("TensorrtExecutionProvider".to_string());
    }
    #[cfg(target_os = "linux")]
    {
        eps.push("CUDAExecutionProvider".to_string());
        eps.push("TensorrtExecutionProvider".to_string());
    }
    eps.push("CPUExecutionProvider".to_string());
    eps
}

/// Plan the expected active execution provider and any fallback reason given a requested
/// `OrtExecutionProviderPreference` and the set of available EPs.
pub fn plan_execution_provider_fallback(
    preference: OrtExecutionProviderPreference,
    available_providers: &[String],
    dylib_path: Option<String>,
    dylib_sha256: Option<String>,
    runtime_error: Option<String>,
) -> OrtRuntimeReport {
    let has_ep = |name: &str| available_providers.iter().any(|p| p == name);

    if let Some(err_msg) = runtime_error {
        return OrtRuntimeReport {
            active_provider: "CPUExecutionProvider".to_string(),
            available_providers: available_providers.to_vec(),
            dylib_path,
            dylib_sha256,
            fp16_capable: false,
            fallback_reason: Some(err_msg),
        };
    }

    match preference {
        OrtExecutionProviderPreference::Cpu => OrtRuntimeReport {
            active_provider: "CPUExecutionProvider".to_string(),
            available_providers: available_providers.to_vec(),
            dylib_path,
            dylib_sha256,
            fp16_capable: false,
            fallback_reason: None,
        },
        OrtExecutionProviderPreference::CoreMl => {
            if has_ep("CoreMLExecutionProvider") {
                OrtRuntimeReport {
                    active_provider: "CoreMLExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: true,
                    fallback_reason: None,
                }
            } else {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Requested CoreMLExecutionProvider is unavailable (available: {:?}); fell back to CPUExecutionProvider",
                        available_providers
                    )),
                }
            }
        }
        OrtExecutionProviderPreference::DirectMl => {
            if has_ep("DmlExecutionProvider") {
                OrtRuntimeReport {
                    active_provider: "DmlExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: true,
                    fallback_reason: None,
                }
            } else {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Requested DmlExecutionProvider is unavailable (available: {:?}); fell back to CPUExecutionProvider",
                        available_providers
                    )),
                }
            }
        }
        OrtExecutionProviderPreference::Cuda { device_id } => {
            if device_id < 0 {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Invalid CUDA device_id={device_id} (must be >= 0); fell back to CPUExecutionProvider"
                    )),
                }
            } else if has_ep("CUDAExecutionProvider") {
                OrtRuntimeReport {
                    active_provider: "CUDAExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: true,
                    fallback_reason: None,
                }
            } else {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Requested CUDAExecutionProvider (device_id={device_id}) is unavailable (available: {:?}); fell back to CPUExecutionProvider",
                        available_providers
                    )),
                }
            }
        }
        OrtExecutionProviderPreference::TensorRt { device_id } => {
            if device_id < 0 {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Invalid TensorRT device_id={device_id} (must be >= 0); fell back to CPUExecutionProvider"
                    )),
                }
            } else if has_ep("TensorrtExecutionProvider") {
                OrtRuntimeReport {
                    active_provider: "TensorrtExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: true,
                    fallback_reason: None,
                }
            } else if has_ep("CUDAExecutionProvider") {
                OrtRuntimeReport {
                    active_provider: "CUDAExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: true,
                    fallback_reason: Some(format!(
                        "Requested TensorrtExecutionProvider (device_id={device_id}) is unavailable; fell back to CUDAExecutionProvider"
                    )),
                }
            } else {
                OrtRuntimeReport {
                    active_provider: "CPUExecutionProvider".to_string(),
                    available_providers: available_providers.to_vec(),
                    dylib_path,
                    dylib_sha256,
                    fp16_capable: false,
                    fallback_reason: Some(format!(
                        "Requested TensorrtExecutionProvider (device_id={device_id}) is unavailable (available: {:?}); fell back to CPUExecutionProvider",
                        available_providers
                    )),
                }
            }
        }
        OrtExecutionProviderPreference::Auto => {
            let gpu_priority = [
                "CoreMLExecutionProvider",
                "DmlExecutionProvider",
                "CUDAExecutionProvider",
                "TensorrtExecutionProvider",
            ];
            for ep_name in gpu_priority {
                if has_ep(ep_name) {
                    return OrtRuntimeReport {
                        active_provider: ep_name.to_string(),
                        available_providers: available_providers.to_vec(),
                        dylib_path,
                        dylib_sha256,
                        fp16_capable: true,
                        fallback_reason: None,
                    };
                }
            }
            OrtRuntimeReport {
                active_provider: "CPUExecutionProvider".to_string(),
                available_providers: available_providers.to_vec(),
                dylib_path,
                dylib_sha256,
                fp16_capable: false,
                fallback_reason: Some(
                    "No GPU execution provider available in runtime; fell back to CPUExecutionProvider"
                        .to_string(),
                ),
            }
        }
    }
}

fn bytes_to_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn is_valid_sha256_hex(hex: &str) -> bool {
    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn parse_sha256_sidecar_text(raw: &str, sidecar_path: &Path) -> Result<String, OrtError> {
    let first_token = raw
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .and_then(|line| line.split_whitespace().next())
        .ok_or_else(|| {
            OrtError::SecurityViolation(format!(
                "SHA-256 sidecar '{}' is empty or contains no digest",
                sidecar_path.display()
            ))
        })?;

    if !is_valid_sha256_hex(first_token) {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' does not contain a valid 64-character hex digest",
            sidecar_path.display()
        )));
    }

    let lower = first_token.to_ascii_lowercase();
    let all_zero = lower.bytes().all(|b| b == b'0');
    let all_ff = lower.bytes().all(|b| b == b'f');
    if all_zero
        || all_ff
        || SYNTHETIC_PLACEHOLDER_MODEL_SHA256S
            .iter()
            .any(|p| constant_time_eq(lower.as_bytes(), p.as_bytes()))
    {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' contains a rejected placeholder digest",
            sidecar_path.display()
        )));
    }
    Ok(lower)
}

#[cfg(unix)]
fn current_process_uid_safe() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;
    #[cfg(target_os = "linux")]
    {
        if let Ok(meta) = std::fs::metadata("/proc/self") {
            return Some(meta.uid());
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if let Ok(meta) = std::fs::metadata(home) {
            return Some(meta.uid());
        }
    }
    None
}

#[cfg(unix)]
fn verify_unix_owner_and_mode(
    meta: &std::fs::Metadata,
    path: &Path,
    expected_uid: Option<u32>,
    label: &str,
) -> Result<u32, OrtError> {
    use std::os::unix::fs::MetadataExt;
    let mode = meta.mode();
    // Reject group-writable (0o020) and world-writable (0o002) permissions.
    if (mode & 0o022) != 0 {
        return Err(OrtError::SecurityViolation(format!(
            "{label} '{}' has unsafe group/world-writable permissions (mode {:o}); require owner-only write permissions",
            path.display(),
            mode & 0o7777
        )));
    }
    let uid = meta.uid();
    if let Some(exp) = expected_uid {
        if uid != exp {
            return Err(OrtError::SecurityViolation(format!(
                "{label} '{}' is owned by uid {uid}, expected current user uid {exp}",
                path.display()
            )));
        }
    }
    Ok(uid)
}

fn open_file_nofollow_checked(path: &Path, label: &str) -> Result<File, OrtError> {
    let lmeta = std::fs::symlink_metadata(path).map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to inspect {label} '{}': {e}",
            path.display()
        ))
    })?;
    if lmeta.file_type().is_symlink() {
        return Err(OrtError::SecurityViolation(format!(
            "Refusing symlink for {label} '{}'",
            path.display()
        )));
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;
        if (lmeta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0 {
            return Err(OrtError::SecurityViolation(format!(
                "Refusing Windows reparse point / junction for {label} '{}'",
                path.display()
            )));
        }
    }
    if !lmeta.file_type().is_file() {
        return Err(OrtError::SecurityViolation(format!(
            "{label} '{}' must be a regular file",
            path.display()
        )));
    }

    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.custom_flags(libc::O_NOFOLLOW);
    }
    opts.open(path).map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Refused to open {label} '{}' with O_NOFOLLOW: {e}",
            path.display()
        ))
    })
}

/// Enforce owner-only permissions, `O_NOFOLLOW` symlink refusal, and constant-time SHA-256
/// verification of `libonnxruntime.{dylib,so,dll}` against its `.sha256` sidecar BEFORE
/// calling `ort::init_from(...)`.
pub fn verify_ort_runtime_in_dir(runtimes_dir: &Path) -> Result<VerifiedOrtRuntime, OrtError> {
    let dir_lmeta = match std::fs::symlink_metadata(runtimes_dir) {
        Ok(m) => m,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(OrtError::RuntimeNotInstalled {
                path: runtimes_dir.display().to_string(),
                detail: "runtimes directory does not exist".to_string(),
            });
        }
        Err(e) => {
            return Err(OrtError::SecurityViolation(format!(
                "Failed to inspect runtimes directory '{}': {e}",
                runtimes_dir.display()
            )));
        }
    };
    if dir_lmeta.file_type().is_symlink() {
        return Err(OrtError::SecurityViolation(format!(
            "Refusing symlinked runtimes directory '{}'",
            runtimes_dir.display()
        )));
    }
    if !dir_lmeta.file_type().is_dir() {
        return Err(OrtError::SecurityViolation(format!(
            "Runtimes path '{}' is not a directory",
            runtimes_dir.display()
        )));
    }

    #[cfg(unix)]
    let expected_uid = {
        let proc_uid = current_process_uid_safe();
        let dir_uid =
            verify_unix_owner_and_mode(&dir_lmeta, runtimes_dir, proc_uid, "runtimes directory")?;
        Some(dir_uid)
    };

    // Locate platform dylib inside runtimes_dir without following symlinks.
    let candidates = platform_ort_dylib_candidates();
    let mut found_dylib: Option<PathBuf> = None;
    for &name in candidates {
        let cand = runtimes_dir.join(name);
        match std::fs::symlink_metadata(&cand) {
            Ok(_) => {
                found_dylib = Some(cand);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                return Err(OrtError::SecurityViolation(format!(
                    "Failed to inspect ONNX Runtime library '{}': {e}",
                    cand.display()
                )));
            }
        }
    }

    let dylib_path = found_dylib.ok_or_else(|| OrtError::RuntimeNotInstalled {
        path: runtimes_dir.display().to_string(),
        detail: format!("none of {:?} found", candidates),
    })?;

    let sidecar_name = format!(
        "{}.sha256",
        dylib_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("libonnxruntime")
    );
    let sidecar_path = runtimes_dir.join(&sidecar_name);
    if let Err(e) = std::fs::symlink_metadata(&sidecar_path) {
        if e.kind() == std::io::ErrorKind::NotFound {
            return Err(OrtError::SidecarMissing {
                dylib_path: dylib_path.display().to_string(),
                sidecar_path: sidecar_path.display().to_string(),
            });
        }
        return Err(OrtError::SecurityViolation(format!(
            "Failed to inspect SHA-256 sidecar '{}': {e}",
            sidecar_path.display()
        )));
    }

    // Open and verify sidecar with O_NOFOLLOW + owner-only check.
    let mut sidecar_file = open_file_nofollow_checked(&sidecar_path, "SHA-256 sidecar")?;
    let sidecar_meta = sidecar_file.metadata().map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to stat opened SHA-256 sidecar '{}': {e}",
            sidecar_path.display()
        ))
    })?;
    if !sidecar_meta.is_file() {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' is not a regular file",
            sidecar_path.display()
        )));
    }
    if sidecar_meta.len() > MAX_SIDECAR_BYTES as u64 {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' exceeds {} bytes",
            sidecar_path.display(),
            MAX_SIDECAR_BYTES
        )));
    }
    #[cfg(unix)]
    {
        verify_unix_owner_and_mode(
            &sidecar_meta,
            &sidecar_path,
            expected_uid,
            "SHA-256 sidecar",
        )?;
    }

    let mut sidecar_buf = Vec::with_capacity(sidecar_meta.len() as usize);
    sidecar_file
        .by_ref()
        .take((MAX_SIDECAR_BYTES + 1) as u64)
        .read_to_end(&mut sidecar_buf)
        .map_err(|e| {
            OrtError::SecurityViolation(format!(
                "Failed to read SHA-256 sidecar '{}': {e}",
                sidecar_path.display()
            ))
        })?;
    if sidecar_buf.len() > MAX_SIDECAR_BYTES {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' exceeds {} bytes",
            sidecar_path.display(),
            MAX_SIDECAR_BYTES
        )));
    }
    let sidecar_str = std::str::from_utf8(&sidecar_buf).map_err(|_| {
        OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' is not valid UTF-8",
            sidecar_path.display()
        ))
    })?;
    let expected_sha256 = parse_sha256_sidecar_text(sidecar_str, &sidecar_path)?;

    // Open and verify dylib with O_NOFOLLOW + owner-only check + streaming SHA-256.
    let mut dylib_file = open_file_nofollow_checked(&dylib_path, "ONNX Runtime library")?;
    let dylib_meta = dylib_file.metadata().map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to stat opened ONNX Runtime library '{}': {e}",
            dylib_path.display()
        ))
    })?;
    if !dylib_meta.is_file() {
        return Err(OrtError::SecurityViolation(format!(
            "ONNX Runtime library '{}' is not a regular file",
            dylib_path.display()
        )));
    }
    let byte_len = dylib_meta.len();
    if byte_len == 0 || byte_len > MAX_DYLIB_BYTES {
        return Err(OrtError::SecurityViolation(format!(
            "ONNX Runtime library '{}' has invalid byte length {byte_len}",
            dylib_path.display()
        )));
    }
    #[cfg(unix)]
    {
        verify_unix_owner_and_mode(
            &dylib_meta,
            &dylib_path,
            expected_uid,
            "ONNX Runtime library",
        )?;
    }

    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 65_536];
    let mut total_read: u64 = 0;
    loop {
        let n = dylib_file.read(&mut chunk).map_err(|e| {
            OrtError::SecurityViolation(format!(
                "Failed to read ONNX Runtime library '{}' for SHA-256 verification: {e}",
                dylib_path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        total_read = total_read.saturating_add(n as u64);
        if total_read > MAX_DYLIB_BYTES {
            return Err(OrtError::SecurityViolation(format!(
                "ONNX Runtime library '{}' exceeded maximum size during hashing",
                dylib_path.display()
            )));
        }
        hasher.update(&chunk[..n]);
    }

    let actual_sha256 = bytes_to_hex_lower(hasher.finalize().as_slice());
    if !constant_time_eq(actual_sha256.as_bytes(), expected_sha256.as_bytes()) {
        return Err(OrtError::IntegrityMismatch {
            dylib_path: dylib_path.display().to_string(),
            expected: expected_sha256,
            actual: actual_sha256,
        });
    }

    // Re-check path identity against the opened descriptor to catch concurrent file swaps.
    let post_lmeta = std::fs::symlink_metadata(&dylib_path).map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed post-hash check on '{}': {e}",
            dylib_path.display()
        ))
    })?;
    if post_lmeta.file_type().is_symlink() || post_lmeta.len() != total_read {
        return Err(OrtError::SecurityViolation(format!(
            "ONNX Runtime library '{}' changed on disk during SHA-256 verification",
            dylib_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if post_lmeta.dev() != dylib_meta.dev() || post_lmeta.ino() != dylib_meta.ino() {
            return Err(OrtError::SecurityViolation(format!(
                "ONNX Runtime library '{}' inode changed during SHA-256 verification",
                dylib_path.display()
            )));
        }
    }

    Ok(VerifiedOrtRuntime {
        dylib_path,
        sidecar_path,
        sha256: actual_sha256,
        byte_len: total_read,
    })
}

/// Verify an arbitrary file against its `.sha256` sidecar enforcing `O_NOFOLLOW` symlink refusal,
/// owner-only write permissions, placeholder-digest refusal, streaming constant-time SHA-256
/// comparison, and post-hash inode stability.
fn verify_file_with_sidecar_checked(
    file_path: &Path,
    sidecar_path: &Path,
    max_file_bytes: u64,
    file_label: &str,
) -> Result<(String, u64), OrtError> {
    let parent_dir = file_path.parent().ok_or_else(|| {
        OrtError::SecurityViolation(format!(
            "{file_label} '{}' has no parent directory",
            file_path.display()
        ))
    })?;
    let dir_lmeta = std::fs::symlink_metadata(parent_dir).map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to inspect parent directory '{}' for {file_label}: {e}",
            parent_dir.display()
        ))
    })?;
    if dir_lmeta.file_type().is_symlink() || !dir_lmeta.file_type().is_dir() {
        return Err(OrtError::SecurityViolation(format!(
            "Refusing symlinked or non-directory parent '{}' for {file_label}",
            parent_dir.display()
        )));
    }
    #[cfg(unix)]
    let expected_uid = {
        let proc_uid = current_process_uid_safe();
        let dir_uid =
            verify_unix_owner_and_mode(&dir_lmeta, parent_dir, proc_uid, "artifact directory")?;
        Some(dir_uid)
    };

    if let Err(e) = std::fs::symlink_metadata(sidecar_path) {
        if e.kind() == std::io::ErrorKind::NotFound {
            return Err(OrtError::SidecarMissing {
                dylib_path: file_path.display().to_string(),
                sidecar_path: sidecar_path.display().to_string(),
            });
        }
        return Err(OrtError::SecurityViolation(format!(
            "Failed to inspect SHA-256 sidecar '{}': {e}",
            sidecar_path.display()
        )));
    }

    let mut sidecar_file = open_file_nofollow_checked(sidecar_path, "SHA-256 sidecar")?;
    let sidecar_meta = sidecar_file.metadata().map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to stat opened SHA-256 sidecar '{}': {e}",
            sidecar_path.display()
        ))
    })?;
    if !sidecar_meta.is_file() {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' is not a regular file",
            sidecar_path.display()
        )));
    }
    if sidecar_meta.len() > MAX_SIDECAR_BYTES as u64 {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' exceeds {} bytes",
            sidecar_path.display(),
            MAX_SIDECAR_BYTES
        )));
    }
    #[cfg(unix)]
    {
        verify_unix_owner_and_mode(&sidecar_meta, sidecar_path, expected_uid, "SHA-256 sidecar")?;
    }

    let mut sidecar_buf = Vec::with_capacity(sidecar_meta.len() as usize);
    sidecar_file
        .by_ref()
        .take((MAX_SIDECAR_BYTES + 1) as u64)
        .read_to_end(&mut sidecar_buf)
        .map_err(|e| {
            OrtError::SecurityViolation(format!(
                "Failed to read SHA-256 sidecar '{}': {e}",
                sidecar_path.display()
            ))
        })?;
    if sidecar_buf.len() > MAX_SIDECAR_BYTES {
        return Err(OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' exceeds {} bytes",
            sidecar_path.display(),
            MAX_SIDECAR_BYTES
        )));
    }
    let sidecar_str = std::str::from_utf8(&sidecar_buf).map_err(|_| {
        OrtError::SecurityViolation(format!(
            "SHA-256 sidecar '{}' is not valid UTF-8",
            sidecar_path.display()
        ))
    })?;
    let expected_sha256 = parse_sha256_sidecar_text(sidecar_str, sidecar_path)?;

    let mut target_file = open_file_nofollow_checked(file_path, file_label)?;
    let target_meta = target_file.metadata().map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed to stat opened {file_label} '{}': {e}",
            file_path.display()
        ))
    })?;
    if !target_meta.is_file() {
        return Err(OrtError::SecurityViolation(format!(
            "{file_label} '{}' is not a regular file",
            file_path.display()
        )));
    }
    let byte_len = target_meta.len();
    if byte_len == 0 || byte_len > max_file_bytes {
        return Err(OrtError::SecurityViolation(format!(
            "{file_label} '{}' has invalid byte length {byte_len}",
            file_path.display()
        )));
    }
    #[cfg(unix)]
    {
        verify_unix_owner_and_mode(&target_meta, file_path, expected_uid, file_label)?;
    }

    let mut hasher = Sha256::new();
    let mut chunk = [0u8; 65_536];
    let mut total_read: u64 = 0;
    loop {
        let n = target_file.read(&mut chunk).map_err(|e| {
            OrtError::SecurityViolation(format!(
                "Failed to read {file_label} '{}' for SHA-256 verification: {e}",
                file_path.display()
            ))
        })?;
        if n == 0 {
            break;
        }
        total_read = total_read.saturating_add(n as u64);
        if total_read > max_file_bytes {
            return Err(OrtError::SecurityViolation(format!(
                "{file_label} '{}' exceeded maximum size during hashing",
                file_path.display()
            )));
        }
        hasher.update(&chunk[..n]);
    }

    let actual_sha256 = bytes_to_hex_lower(hasher.finalize().as_slice());
    if !constant_time_eq(actual_sha256.as_bytes(), expected_sha256.as_bytes()) {
        return Err(OrtError::IntegrityMismatch {
            dylib_path: file_path.display().to_string(),
            expected: expected_sha256,
            actual: actual_sha256,
        });
    }

    let post_lmeta = std::fs::symlink_metadata(file_path).map_err(|e| {
        OrtError::SecurityViolation(format!(
            "Failed post-hash check on '{}': {e}",
            file_path.display()
        ))
    })?;
    if post_lmeta.file_type().is_symlink() || post_lmeta.len() != total_read {
        return Err(OrtError::SecurityViolation(format!(
            "{file_label} '{}' changed on disk during SHA-256 verification",
            file_path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if post_lmeta.dev() != target_meta.dev() || post_lmeta.ino() != target_meta.ino() {
            return Err(OrtError::SecurityViolation(format!(
                "{file_label} '{}' inode changed during SHA-256 verification",
                file_path.display()
            )));
        }
    }

    Ok((actual_sha256, total_read))
}

fn candidate_precision_variant_paths(base_model_path: &Path, suffix: &str) -> Vec<PathBuf> {
    let parent = base_model_path.parent().unwrap_or_else(|| Path::new("."));
    let fname = base_model_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("model.onnx");
    let stem = fname.strip_suffix(".onnx").unwrap_or(fname);
    vec![
        parent.join(format!("{stem}.{suffix}.onnx")),
        parent.join(format!("{stem}_{suffix}.onnx")),
    ]
}

fn try_verify_precision_variant(
    base_model_path: &Path,
    variant: ModelPrecisionVariant,
) -> Result<(PathBuf, PathBuf, String), String> {
    let suffix = variant.as_str();
    let candidates = candidate_precision_variant_paths(base_model_path, suffix);
    let mut last_failure: Option<String> = None;

    for cand in candidates {
        match std::fs::symlink_metadata(&cand) {
            Ok(_) => {
                let sidecar = PathBuf::from(format!("{}.sha256", cand.display()));
                match verify_file_with_sidecar_checked(
                    &cand,
                    &sidecar,
                    MAX_DYLIB_BYTES,
                    "ONNX precision variant",
                ) {
                    Ok((sha, _bytes)) => return Ok((cand, sidecar, sha)),
                    Err(err) => {
                        last_failure = Some(format!("{} rejected: {err}", cand.display()));
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => {
                last_failure = Some(format!("{} inspect error: {e}", cand.display()));
            }
        }
    }

    Err(last_failure.unwrap_or_else(|| {
        format!(
            "no verified {suffix} variant sidecar found beside '{}'",
            base_model_path.display()
        )
    }))
}

/// Select the best verified ONNX model precision variant (`Fp16`, `Int8`, or `Fp32`) for a given
/// execution provider preference:
/// - Picks `Fp16` on GPU EPs when a verified `.fp16.onnx` + `.sha256` sidecar exists (`O_NOFOLLOW`,
///   owner-only permissions, constant-time SHA-256).
/// - Picks `Int8` on CPU when `opt_in_int8 == true` and a verified `.int8.onnx` + `.sha256` sidecar exists.
/// - Otherwise safely returns `Fp32` pointing at `base_model_path`.
pub fn select_best_variant_for_provider(
    base_model_path: &Path,
    provider: OrtExecutionProviderPreference,
    opt_in_int8: bool,
) -> SelectedModelVariant {
    let gpu_capable = match provider {
        OrtExecutionProviderPreference::CoreMl
        | OrtExecutionProviderPreference::DirectMl
        | OrtExecutionProviderPreference::Cuda { .. }
        | OrtExecutionProviderPreference::TensorRt { .. } => true,
        OrtExecutionProviderPreference::Cpu => false,
        OrtExecutionProviderPreference::Auto => compiled_execution_providers()
            .iter()
            .any(|p| is_fp16_capable_provider(p)),
    };

    if gpu_capable {
        match try_verify_precision_variant(base_model_path, ModelPrecisionVariant::Fp16) {
            Ok((model_path, sidecar_path, sha)) => {
                return SelectedModelVariant {
                    variant: ModelPrecisionVariant::Fp16,
                    model_path,
                    sidecar_path: Some(sidecar_path),
                    verified_sha256: Some(sha),
                    reason: format!(
                        "Selected verified FP16 variant for GPU provider '{}'",
                        provider.canonical_ep_name()
                    ),
                };
            }
            Err(fp16_err) => {
                if provider == OrtExecutionProviderPreference::Auto && opt_in_int8 {
                    if let Ok((model_path, sidecar_path, sha)) =
                        try_verify_precision_variant(base_model_path, ModelPrecisionVariant::Int8)
                    {
                        return SelectedModelVariant {
                            variant: ModelPrecisionVariant::Int8,
                            model_path,
                            sidecar_path: Some(sidecar_path),
                            verified_sha256: Some(sha),
                            reason: format!(
                                "FP16 unavailable ({fp16_err}); selected opted-in verified INT8 variant"
                            ),
                        };
                    }
                }
                return SelectedModelVariant {
                    variant: ModelPrecisionVariant::Fp32,
                    model_path: base_model_path.to_path_buf(),
                    sidecar_path: None,
                    verified_sha256: None,
                    reason: format!("FP16 unavailable ({fp16_err}); falling back to FP32"),
                };
            }
        }
    }

    if opt_in_int8 {
        match try_verify_precision_variant(base_model_path, ModelPrecisionVariant::Int8) {
            Ok((model_path, sidecar_path, sha)) => SelectedModelVariant {
                variant: ModelPrecisionVariant::Int8,
                model_path,
                sidecar_path: Some(sidecar_path),
                verified_sha256: Some(sha),
                reason: "Selected opted-in verified INT8 variant for CPU provider".to_string(),
            },
            Err(int8_err) => SelectedModelVariant {
                variant: ModelPrecisionVariant::Fp32,
                model_path: base_model_path.to_path_buf(),
                sidecar_path: None,
                verified_sha256: None,
                reason: format!("INT8 unavailable ({int8_err}); falling back to FP32"),
            },
        }
    } else {
        SelectedModelVariant {
            variant: ModelPrecisionVariant::Fp32,
            model_path: base_model_path.to_path_buf(),
            sidecar_path: None,
            verified_sha256: None,
            reason: "CPU provider without INT8 opt-in; using FP32".to_string(),
        }
    }
}

/// Select the best verified precision variant using a live `OrtRuntimeReport` (honoring any
/// runtime fallback to CPU where `report.fp16_capable == false`).
pub fn select_best_variant_for_report(
    base_model_path: &Path,
    report: &OrtRuntimeReport,
    opt_in_int8: bool,
) -> SelectedModelVariant {
    let effective_pref = if report.fp16_capable && is_fp16_capable_provider(&report.active_provider)
    {
        OrtExecutionProviderPreference::from_cli_str(&report.active_provider, 0)
            .unwrap_or(OrtExecutionProviderPreference::Cpu)
    } else {
        OrtExecutionProviderPreference::Cpu
    };
    select_best_variant_for_provider(base_model_path, effective_pref, opt_in_int8)
}

/// Probe the optional ONNX Runtime installation without loading the dylib into memory.
pub fn probe_ort_runtime(runtimes_dir: Option<&Path>) -> OrtRuntimeStatus {
    let dir = runtimes_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_runtimes_dir);
    match verify_ort_runtime_in_dir(&dir) {
        Ok(verified) => OrtRuntimeStatus {
            available: true,
            verified: true,
            dylib_path: Some(verified.dylib_path.display().to_string()),
            sha256: Some(verified.sha256),
            execution_providers: compiled_execution_providers(),
            error_code: None,
            fallback_to_tract: false,
            message: "Verified ONNX Runtime shared library is ready".to_string(),
        },
        Err(err) => OrtRuntimeStatus {
            available: false,
            verified: false,
            dylib_path: None,
            sha256: None,
            execution_providers: compiled_execution_providers(),
            error_code: Some(err.code().to_string()),
            fallback_to_tract: err.should_fallback_to_tract(),
            message: err.to_string(),
        },
    }
}

#[cfg(not(target_arch = "wasm32"))]
mod native_ort {
    use super::*;
    use ort::environment::Environment;
    use ort::ep::{self, ExecutionProvider};
    use ort::session::{Session, SessionInputValue, SessionInputs};
    use ort::value::{DynValue, Tensor, TensorElementType, ValueType};
    use std::borrow::Cow;
    use std::sync::OnceLock;

    struct InitializedEnv {
        env: Environment,
        dylib_sha256: String,
    }

    static GLOBAL_ORT_ENV: OnceLock<Mutex<Option<InitializedEnv>>> = OnceLock::new();

    fn global_env_slot() -> &'static Mutex<Option<InitializedEnv>> {
        GLOBAL_ORT_ENV.get_or_init(|| Mutex::new(None))
    }

    /// Query execution providers reported as available by the dynamically loaded `libonnxruntime`.
    /// Never panics even if an EP availability probe fails.
    pub(super) fn query_live_available_providers() -> Vec<String> {
        let mut available = Vec::new();
        if ep::CoreML::is_available().unwrap_or(false) {
            available.push("CoreMLExecutionProvider".to_string());
        }
        if ep::DirectML::is_available().unwrap_or(false) {
            available.push("DmlExecutionProvider".to_string());
        }
        if ep::CUDA::is_available().unwrap_or(false) {
            available.push("CUDAExecutionProvider".to_string());
        }
        if ep::TensorRT::is_available().unwrap_or(false) {
            available.push("TensorrtExecutionProvider".to_string());
        }
        if ep::CPU::is_available().unwrap_or(true) || available.is_empty() {
            available.push("CPUExecutionProvider".to_string());
        }
        available
    }

    /// Initialize (or reuse) the process-global verified ONNX Runtime `Environment`.
    /// MUST ONLY be called with a `VerifiedOrtRuntime` returned by `verify_ort_runtime_in_dir`.
    /// Does not pin failing GPU EPs globally so every session can perform isolated EP activation
    /// with deterministic CPU fallback.
    pub(super) fn ensure_initialized_env(
        verified: &VerifiedOrtRuntime,
    ) -> Result<Environment, OrtError> {
        let mut guard = global_env_slot().lock().map_err(|_| {
            OrtError::InitializationFailed("ORT environment mutex poisoned".to_string())
        })?;
        if let Some(ref existing) = *guard {
            if !constant_time_eq(existing.dylib_sha256.as_bytes(), verified.sha256.as_bytes()) {
                return Err(OrtError::SecurityViolation(
                    "ONNX Runtime process environment is already bound to a different verified dylib SHA-256"
                        .to_string(),
                ));
            }
            return Ok(existing.env.clone());
        }

        let env = ort::init_from(&verified.dylib_path)
            .map_err(|e| {
                OrtError::InitializationFailed(format!(
                    "Failed to dynamically load verified ONNX Runtime '{}': {e}",
                    verified.dylib_path.display()
                ))
            })?
            .with_name("pixelogy-ort")
            .build()
            .map_err(|e| {
                OrtError::InitializationFailed(format!(
                    "Failed to build ONNX Runtime environment: {e}"
                ))
            })?;

        *guard = Some(InitializedEnv {
            env: env.clone(),
            dylib_sha256: verified.sha256.clone(),
        });
        Ok(env)
    }

    fn try_commit_with_single_ep(
        env: &Environment,
        model_bytes: &[u8],
        ep_dispatch: ep::ExecutionProviderDispatch,
    ) -> Result<Session, String> {
        let mut builder = Session::builder(env)
            .map_err(|e| format!("session builder init failed: {e}"))?
            .with_no_environment_execution_providers()
            .map_err(|e| format!("disable env EPs failed: {e}"))?
            .with_execution_providers([ep_dispatch])
            .map_err(|e| format!("EP registration failed: {e}"))?;

        builder
            .commit_from_memory(model_bytes)
            .map_err(|e| format!("session commit failed: {e}"))
    }

    fn candidate_gpu_dispatches(
        preference: OrtExecutionProviderPreference,
        available_providers: &[String],
    ) -> (
        Vec<(&'static str, ep::ExecutionProviderDispatch)>,
        Vec<String>,
    ) {
        let has_ep = |name: &str| available_providers.iter().any(|p| p == name);
        let mut attempts: Vec<(&'static str, ep::ExecutionProviderDispatch)> = Vec::new();
        let mut pre_reasons: Vec<String> = Vec::new();

        match preference {
            OrtExecutionProviderPreference::Cpu => {}
            OrtExecutionProviderPreference::CoreMl => {
                if has_ep("CoreMLExecutionProvider") {
                    attempts.push((
                        "CoreMLExecutionProvider",
                        ep::CoreML::default().build().error_on_failure(),
                    ));
                } else {
                    pre_reasons.push(format!(
                        "CoreMLExecutionProvider is not available in loaded runtime (available: {:?})",
                        available_providers
                    ));
                }
            }
            OrtExecutionProviderPreference::DirectMl => {
                if has_ep("DmlExecutionProvider") {
                    attempts.push((
                        "DmlExecutionProvider",
                        ep::DirectML::default().build().error_on_failure(),
                    ));
                } else {
                    pre_reasons.push(format!(
                        "DmlExecutionProvider is not available in loaded runtime (available: {:?})",
                        available_providers
                    ));
                }
            }
            OrtExecutionProviderPreference::Cuda { device_id } => {
                if device_id < 0 {
                    pre_reasons.push(format!("Invalid CUDA device_id={device_id} (must be >= 0)"));
                } else if has_ep("CUDAExecutionProvider") {
                    attempts.push((
                        "CUDAExecutionProvider",
                        ep::CUDA::default()
                            .with_device_id(device_id)
                            .build()
                            .error_on_failure(),
                    ));
                } else {
                    pre_reasons.push(format!(
                        "CUDAExecutionProvider (device_id={device_id}) is not available in loaded runtime (available: {:?})",
                        available_providers
                    ));
                }
            }
            OrtExecutionProviderPreference::TensorRt { device_id } => {
                if device_id < 0 {
                    pre_reasons.push(format!(
                        "Invalid TensorRT device_id={device_id} (must be >= 0)"
                    ));
                } else {
                    if has_ep("TensorrtExecutionProvider") {
                        attempts.push((
                            "TensorrtExecutionProvider",
                            ep::TensorRT::default()
                                .with_device_id(device_id)
                                .with_fp16(true)
                                .build()
                                .error_on_failure(),
                        ));
                    } else {
                        pre_reasons.push(format!(
                            "TensorrtExecutionProvider (device_id={device_id}) is not available in loaded runtime"
                        ));
                    }
                    if has_ep("CUDAExecutionProvider") {
                        attempts.push((
                            "CUDAExecutionProvider",
                            ep::CUDA::default()
                                .with_device_id(device_id)
                                .build()
                                .error_on_failure(),
                        ));
                    }
                }
            }
            OrtExecutionProviderPreference::Auto => {
                #[cfg(target_os = "macos")]
                if has_ep("CoreMLExecutionProvider") {
                    attempts.push((
                        "CoreMLExecutionProvider",
                        ep::CoreML::default().build().error_on_failure(),
                    ));
                }
                #[cfg(target_os = "windows")]
                {
                    if has_ep("DmlExecutionProvider") {
                        attempts.push((
                            "DmlExecutionProvider",
                            ep::DirectML::default().build().error_on_failure(),
                        ));
                    }
                    if has_ep("CUDAExecutionProvider") {
                        attempts.push((
                            "CUDAExecutionProvider",
                            ep::CUDA::default()
                                .with_device_id(0)
                                .build()
                                .error_on_failure(),
                        ));
                    }
                }
                #[cfg(target_os = "linux")]
                {
                    if has_ep("CUDAExecutionProvider") {
                        attempts.push((
                            "CUDAExecutionProvider",
                            ep::CUDA::default()
                                .with_device_id(0)
                                .build()
                                .error_on_failure(),
                        ));
                    }
                    if has_ep("TensorrtExecutionProvider") {
                        attempts.push((
                            "TensorrtExecutionProvider",
                            ep::TensorRT::default()
                                .with_device_id(0)
                                .with_fp16(true)
                                .build()
                                .error_on_failure(),
                        ));
                    }
                }
                if attempts.is_empty() {
                    pre_reasons.push(format!(
                        "No platform GPU execution provider available in loaded runtime (available: {:?})",
                        available_providers
                    ));
                }
            }
        }

        (attempts, pre_reasons)
    }

    pub(super) fn compile_session_with_preference(
        env: &Environment,
        model_bytes: &[u8],
        preference: OrtExecutionProviderPreference,
        verified: &VerifiedOrtRuntime,
    ) -> Result<(Session, OrtRuntimeReport), OrtError> {
        let available_providers = query_live_available_providers();
        let dylib_path = Some(verified.dylib_path.display().to_string());
        let dylib_sha256 = Some(verified.sha256.clone());

        let (gpu_attempts, mut reasons) =
            candidate_gpu_dispatches(preference, &available_providers);

        for (ep_name, ep_dispatch) in gpu_attempts {
            match try_commit_with_single_ep(env, model_bytes, ep_dispatch) {
                Ok(session) => {
                    let fallback_reason = if reasons.is_empty() {
                        None
                    } else {
                        Some(format!("{}; activated {ep_name}", reasons.join("; ")))
                    };
                    let report = OrtRuntimeReport {
                        active_provider: ep_name.to_string(),
                        available_providers,
                        dylib_path,
                        dylib_sha256,
                        fp16_capable: is_fp16_capable_provider(ep_name),
                        fallback_reason,
                    };
                    return Ok((session, report));
                }
                Err(err_msg) => {
                    reasons.push(format!("{ep_name} initialization failed ({err_msg})"));
                }
            }
        }

        // Clean automatic fallback to CPU EP (never crashing if GPU EP init failed).
        let cpu_session = try_commit_with_single_ep(env, model_bytes, ep::CPU::default().build())
            .map_err(|e| {
            OrtError::SessionError(format!("Failed to load ONNX model on CPU EP: {e}"))
        })?;

        let fallback_reason = if preference == OrtExecutionProviderPreference::Cpu {
            None
        } else if reasons.is_empty() {
            Some("Fell back to CPUExecutionProvider".to_string())
        } else {
            Some(format!(
                "{}; fell back to CPUExecutionProvider",
                reasons.join("; ")
            ))
        };

        let report = OrtRuntimeReport {
            active_provider: "CPUExecutionProvider".to_string(),
            available_providers,
            dylib_path,
            dylib_sha256,
            fp16_capable: false,
            fallback_reason,
        };
        Ok((cpu_session, report))
    }

    fn extract_output_as_f32(name: &str, val: &DynValue) -> Result<OnnxTensorOutput, OrtError> {
        let elem_ty = match val.dtype() {
            ValueType::Tensor { ty, .. } => ty,
            other => {
                return Err(OrtError::InferenceError(format!(
                    "ORT output '{name}' is not a tensor (got {other:?})"
                )));
            }
        };

        let to_usize_shape = |shape: &ort::value::Shape| -> Result<Vec<usize>, OrtError> {
            shape
                .iter()
                .map(|&d| {
                    usize::try_from(d).map_err(|_| {
                        OrtError::InferenceError(format!(
                            "ORT output '{name}' has negative dimension {d}"
                        ))
                    })
                })
                .collect()
        };

        match elem_ty {
            TensorElementType::Float32 => {
                let (shape, slice) = val.try_extract_tensor::<f32>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract f32 output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.to_vec(),
                })
            }
            TensorElementType::Float64 => {
                let (shape, slice) = val.try_extract_tensor::<f64>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract f64 output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.iter().map(|&v| v as f32).collect(),
                })
            }
            TensorElementType::Int64 => {
                let (shape, slice) = val.try_extract_tensor::<i64>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract i64 output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.iter().map(|&v| v as f32).collect(),
                })
            }
            TensorElementType::Int32 => {
                let (shape, slice) = val.try_extract_tensor::<i32>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract i32 output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.iter().map(|&v| v as f32).collect(),
                })
            }
            TensorElementType::Uint8 => {
                let (shape, slice) = val.try_extract_tensor::<u8>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract u8 output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.iter().map(|&v| f32::from(v)).collect(),
                })
            }
            TensorElementType::Bool => {
                let (shape, slice) = val.try_extract_tensor::<bool>().map_err(|e| {
                    OrtError::InferenceError(format!("Failed to extract bool output '{name}': {e}"))
                })?;
                Ok(OnnxTensorOutput {
                    name: name.to_string(),
                    shape: to_usize_shape(shape)?,
                    data: slice.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect(),
                })
            }
            other => Err(OrtError::InferenceError(format!(
                "Unsupported ORT output tensor element type {other:?} for '{name}'"
            ))),
        }
    }

    pub(super) fn execute_session(
        session: &mut Session,
        inputs: &[NamedInputTensor],
    ) -> Result<Vec<OnnxTensorOutput>, OrtError> {
        let mut ort_inputs: Vec<(Cow<'_, str>, SessionInputValue<'_>)> =
            Vec::with_capacity(inputs.len());
        for inp in inputs {
            let shape_i64: Vec<i64> = inp
                .shape
                .iter()
                .map(|&d| {
                    i64::try_from(d).map_err(|_| {
                        OrtError::InferenceError(format!(
                            "Input '{}' dimension {d} overflows i64",
                            inp.name
                        ))
                    })
                })
                .collect::<Result<_, _>>()?;
            let tensor = Tensor::<f32>::from_array((shape_i64, inp.data.clone())).map_err(|e| {
                OrtError::InferenceError(format!(
                    "Failed to construct ORT input tensor '{}': {e}",
                    inp.name
                ))
            })?;
            ort_inputs.push((Cow::Borrowed(inp.name.as_str()), tensor.into()));
        }

        let outputs = session
            .run(SessionInputs::from(ort_inputs))
            .map_err(|e| OrtError::InferenceError(format!("ORT session.run failed: {e}")))?;

        let mut extracted = Vec::with_capacity(outputs.len());
        for (name, val) in outputs.iter() {
            extracted.push(extract_output_as_f32(name, &val)?);
        }
        Ok(extracted)
    }

    pub(super) type CachedSession = Session;
}

#[cfg(target_arch = "wasm32")]
mod native_ort {
    use super::*;

    pub(super) struct CachedSession;
}

struct SessionEntry {
    #[allow(dead_code)]
    session: native_ort::CachedSession,
    #[allow(dead_code)]
    report: OrtRuntimeReport,
    last_used_tick: u64,
}

struct EmbeddingEntry {
    handle: CachedEmbeddingHandle,
    last_used_tick: u64,
}

struct PoolState {
    tick: u64,
    provider_preference: OrtExecutionProviderPreference,
    last_runtime_report: Option<OrtRuntimeReport>,
    sessions: BTreeMap<String, SessionEntry>,
    embeddings: BTreeMap<CachedEmbeddingKey, EmbeddingEntry>,
}

/// Thread-safe LRU pool for compiled ONNX Runtime sessions (keyed by `(model_sha256, provider)`)
/// and cached SAM2 image-encoder embeddings (keyed by `(model_sha256, plane_blake3)`).
pub struct OrtSessionPool {
    runtimes_dir: PathBuf,
    max_sessions: usize,
    max_embeddings: usize,
    state: Mutex<PoolState>,
}

impl Default for OrtSessionPool {
    fn default() -> Self {
        Self::new(4, 16)
    }
}

impl OrtSessionPool {
    /// Create a session pool using `~/.pixelogy/runtimes` with bounded LRU capacities.
    pub fn new(max_sessions: usize, max_embeddings: usize) -> Self {
        Self::with_runtimes_dir(default_runtimes_dir(), max_sessions, max_embeddings)
    }

    /// Create a session pool pointing at an explicit runtimes directory (useful for tests & CLI).
    pub fn with_runtimes_dir(
        runtimes_dir: PathBuf,
        max_sessions: usize,
        max_embeddings: usize,
    ) -> Self {
        Self::with_runtimes_dir_and_provider(
            runtimes_dir,
            OrtExecutionProviderPreference::Auto,
            max_sessions,
            max_embeddings,
        )
    }

    /// Create a session pool pointing at an explicit runtimes directory and execution provider preference.
    pub fn with_runtimes_dir_and_provider(
        runtimes_dir: PathBuf,
        provider_preference: OrtExecutionProviderPreference,
        max_sessions: usize,
        max_embeddings: usize,
    ) -> Self {
        Self {
            runtimes_dir,
            max_sessions: max_sessions.max(1),
            max_embeddings: max_embeddings.max(1),
            state: Mutex::new(PoolState {
                tick: 0,
                provider_preference,
                last_runtime_report: None,
                sessions: BTreeMap::new(),
                embeddings: BTreeMap::new(),
            }),
        }
    }

    /// Builder-style helper to set execution provider preference on a pool.
    pub fn with_provider_preference(self, preference: OrtExecutionProviderPreference) -> Self {
        self.set_provider_preference(preference);
        self
    }

    /// Currently configured execution provider preference.
    pub fn provider_preference(&self) -> OrtExecutionProviderPreference {
        self.state
            .lock()
            .map(|st| st.provider_preference)
            .unwrap_or_default()
    }

    /// Update the execution provider preference for subsequent session compilations.
    pub fn set_provider_preference(&self, preference: OrtExecutionProviderPreference) {
        if let Ok(mut st) = self.state.lock() {
            st.provider_preference = preference;
        }
    }

    /// Return the most recent `OrtRuntimeReport` recorded during live session compilation, if any.
    pub fn last_runtime_report(&self) -> Option<OrtRuntimeReport> {
        self.state
            .lock()
            .ok()
            .and_then(|st| st.last_runtime_report.clone())
    }

    /// Return a structured `OrtRuntimeReport` for this pool, preferring live session diagnostics
    /// when a session has been compiled and otherwise probing the verified on-disk runtime without
    /// loading the dylib into memory.
    pub fn runtime_report(&self) -> OrtRuntimeReport {
        if let Some(live) = self.last_runtime_report() {
            return live;
        }
        let pref = self.provider_preference();
        let compiled_eps = compiled_execution_providers();
        match verify_ort_runtime_in_dir(&self.runtimes_dir) {
            Ok(verified) => plan_execution_provider_fallback(
                pref,
                &compiled_eps,
                Some(verified.dylib_path.display().to_string()),
                Some(verified.sha256),
                None,
            ),
            Err(err) => plan_execution_provider_fallback(
                pref,
                &compiled_eps,
                None,
                None,
                Some(err.to_string()),
            ),
        }
    }

    /// Configured runtimes directory inspected for `libonnxruntime.{dylib,so,dll}` and `.sha256`.
    pub fn runtimes_dir(&self) -> &Path {
        &self.runtimes_dir
    }

    /// Probe runtime availability & integrity without loading the shared library.
    pub fn status(&self) -> OrtRuntimeStatus {
        probe_ort_runtime(Some(&self.runtimes_dir))
    }

    /// Enforce owner-only, `O_NOFOLLOW`, symlink-refusing, constant-time SHA-256 verification
    /// of the configured ONNX Runtime dylib.
    pub fn verify_runtime(&self) -> Result<VerifiedOrtRuntime, OrtError> {
        verify_ort_runtime_in_dir(&self.runtimes_dir)
    }

    /// Insert (or refresh) cached SAM2 image-encoder embeddings keyed by `(model_sha256, plane_blake3)`
    /// with deterministic LRU eviction once `max_embeddings` is exceeded.
    pub fn put_embedding(
        &self,
        model_sha256: &str,
        plane_blake3: &str,
        tensors: Vec<OnnxTensorOutput>,
    ) -> CachedEmbeddingHandle {
        let byte_size: usize = tensors
            .iter()
            .map(|t| t.data.len().saturating_mul(std::mem::size_of::<f32>()))
            .sum();
        let key = CachedEmbeddingKey {
            model_sha256: model_sha256.to_ascii_lowercase(),
            plane_blake3: plane_blake3.to_ascii_lowercase(),
        };
        let handle = CachedEmbeddingHandle {
            key: key.clone(),
            tensors,
            byte_size,
        };

        if let Ok(mut st) = self.state.lock() {
            st.tick = st.tick.saturating_add(1);
            let tick = st.tick;
            if !st.embeddings.contains_key(&key) && st.embeddings.len() >= self.max_embeddings {
                if let Some(evict_key) = st
                    .embeddings
                    .iter()
                    .min_by_key(|(_, entry)| entry.last_used_tick)
                    .map(|(k, _)| k.clone())
                {
                    st.embeddings.remove(&evict_key);
                }
            }
            st.embeddings.insert(
                key,
                EmbeddingEntry {
                    handle: handle.clone(),
                    last_used_tick: tick,
                },
            );
        }
        handle
    }

    /// Look up cached SAM2 embeddings by `(model_sha256, plane_blake3)` and update LRU recency.
    pub fn get_embedding(
        &self,
        model_sha256: &str,
        plane_blake3: &str,
    ) -> Option<CachedEmbeddingHandle> {
        let key = CachedEmbeddingKey {
            model_sha256: model_sha256.to_ascii_lowercase(),
            plane_blake3: plane_blake3.to_ascii_lowercase(),
        };
        let mut st = self.state.lock().ok()?;
        st.tick = st.tick.saturating_add(1);
        let tick = st.tick;
        let entry = st.embeddings.get_mut(&key)?;
        entry.last_used_tick = tick;
        Some(entry.handle.clone())
    }

    /// Remove a cached embedding entry by `(model_sha256, plane_blake3)`.
    pub fn remove_embedding(&self, model_sha256: &str, plane_blake3: &str) -> bool {
        let key = CachedEmbeddingKey {
            model_sha256: model_sha256.to_ascii_lowercase(),
            plane_blake3: plane_blake3.to_ascii_lowercase(),
        };
        self.state
            .lock()
            .map(|mut st| st.embeddings.remove(&key).is_some())
            .unwrap_or(false)
    }

    /// Clear all cached embeddings.
    pub fn clear_embeddings(&self) {
        if let Ok(mut st) = self.state.lock() {
            st.embeddings.clear();
        }
    }

    /// Number of currently cached compiled ORT sessions.
    pub fn cached_session_count(&self) -> usize {
        self.state.lock().map(|st| st.sessions.len()).unwrap_or(0)
    }

    /// Number of currently cached SAM2 embedding entries.
    pub fn cached_embedding_count(&self) -> usize {
        self.state.lock().map(|st| st.embeddings.len()).unwrap_or(0)
    }

    /// Execute a verified ONNX model on named `f32` input tensors (supporting 4D `NCHW`,
    /// 5D `NCDHW`, and multi-input graphs) with typed `OrtError` reporting.
    pub fn run_tensors_ort(
        &self,
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        inputs: &[NamedInputTensor],
    ) -> Result<Vec<OnnxTensorOutput>, OrtError> {
        let verified_model = verify_model_manifest_and_bytes(manifest, model_bytes)?;
        if inputs.is_empty() {
            return Err(OrtError::Engine(EngineError::InvalidInput(
                "run_ort_tensors requires at least one NamedInputTensor".to_string(),
            )));
        }
        for inp in inputs {
            inp.validate()?;
        }

        let verified_rt = self.verify_runtime()?;

        #[cfg(target_arch = "wasm32")]
        {
            let _ = (verified_model, verified_rt);
            Err(OrtError::RuntimeNotInstalled {
                path: self.runtimes_dir.display().to_string(),
                detail: "dynamic ONNX Runtime is unavailable on wasm32".to_string(),
            })
        }

        #[cfg(not(target_arch = "wasm32"))]
        {
            let env = native_ort::ensure_initialized_env(&verified_rt)?;
            let mut st = self.state.lock().map_err(|_| {
                OrtError::SessionError("ORT session pool mutex poisoned".to_string())
            })?;
            st.tick = st.tick.saturating_add(1);
            let tick = st.tick;
            let pref = st.provider_preference;
            let session_key = format!("{}::{}", verified_model.sha256, pref.cache_key_suffix());

            if !st.sessions.contains_key(&session_key) {
                if st.sessions.len() >= self.max_sessions {
                    if let Some(evict_key) = st
                        .sessions
                        .iter()
                        .min_by_key(|(_, entry)| entry.last_used_tick)
                        .map(|(k, _)| k.clone())
                    {
                        st.sessions.remove(&evict_key);
                    }
                }
                let (session, report) = native_ort::compile_session_with_preference(
                    &env,
                    model_bytes,
                    pref,
                    &verified_rt,
                )?;
                st.last_runtime_report = Some(report.clone());
                st.sessions.insert(
                    session_key.clone(),
                    SessionEntry {
                        session,
                        report,
                        last_used_tick: tick,
                    },
                );
            }

            let entry = st.sessions.get_mut(&session_key).ok_or_else(|| {
                OrtError::SessionError("Compiled ORT session disappeared from LRU pool".to_string())
            })?;
            entry.last_used_tick = tick;
            let entry_report = entry.report.clone();
            let outputs = native_ort::execute_session(&mut entry.session, inputs)?;
            st.last_runtime_report = Some(entry_report);
            Ok(outputs)
        }
    }

    /// Execute a verified ONNX model on named `f32` input tensors returning `EngineResult`.
    pub fn run_tensors(
        &self,
        model_bytes: &[u8],
        manifest: &OnnxModelManifest,
        inputs: &[NamedInputTensor],
    ) -> EngineResult<Vec<OnnxTensorOutput>> {
        self.run_tensors_ort(model_bytes, manifest, inputs)
            .map_err(EngineError::from)
    }
}

/// Convenience entrypoint executing a verified ONNX model through an `OrtSessionPool` on
/// arbitrary named `f32` inputs (4D `NCHW`, 5D `NCDHW`, or multi-input SAM2/Trackastra graphs).
pub fn run_ort_tensors(
    pool: &OrtSessionPool,
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    inputs: &[NamedInputTensor],
) -> EngineResult<Vec<OnnxTensorOutput>> {
    pool.run_tensors(model_bytes, manifest, inputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "pixelogy_ort_test_{tag}_{}_{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o700))
                .expect("chmod 0700");
        }
        dir
    }

    fn write_owner_only(path: &Path, bytes: &[u8]) {
        std::fs::write(path, bytes).expect("write file");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600))
                .expect("chmod 0600");
        }
    }

    #[test]
    fn missing_dylib_reports_graceful_fallback_to_tract() {
        let dir = make_temp_dir("missing");
        let status = probe_ort_runtime(Some(&dir));
        assert!(!status.available);
        assert!(!status.verified);
        assert!(status.fallback_to_tract);
        assert_eq!(
            status.error_code.as_deref(),
            Some("ORT_RUNTIME_NOT_INSTALLED")
        );

        let err = verify_ort_runtime_in_dir(&dir).unwrap_err();
        assert_eq!(err.code(), "ORT_RUNTIME_NOT_INSTALLED");
        assert!(err.should_fallback_to_tract());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn valid_dylib_and_sidecar_pass_constant_time_sha256_verification() {
        let dir = make_temp_dir("valid");
        let dylib_name = platform_ort_dylib_candidates()[0];
        let dylib_path = dir.join(dylib_name);
        let sidecar_path = dir.join(format!("{dylib_name}.sha256"));
        let payload = b"clean-room-synthetic-dylib-bytes-for-hash-verification";
        let digest = bytes_to_hex_lower(Sha256::digest(payload).as_slice());

        write_owner_only(&dylib_path, payload);
        write_owner_only(
            &sidecar_path,
            format!("{digest}  {dylib_name}\n").as_bytes(),
        );

        let verified = verify_ort_runtime_in_dir(&dir).expect("valid dylib should verify");
        assert_eq!(verified.sha256, digest);
        assert_eq!(verified.byte_len, payload.len() as u64);

        let status = probe_ort_runtime(Some(&dir));
        assert!(status.available);
        assert!(status.verified);
        assert!(!status.fallback_to_tract);
        assert_eq!(status.sha256.as_deref(), Some(digest.as_str()));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn tampered_dylib_is_refused_with_integrity_mismatch() {
        let dir = make_temp_dir("tamper");
        let dylib_name = platform_ort_dylib_candidates()[0];
        let dylib_path = dir.join(dylib_name);
        let sidecar_path = dir.join(format!("{dylib_name}.sha256"));
        let original = b"original-verified-dylib-payload";
        let digest = bytes_to_hex_lower(Sha256::digest(original).as_slice());

        write_owner_only(&dylib_path, b"tampered-dylib-payload-bytes!!");
        write_owner_only(&sidecar_path, digest.as_bytes());

        let err = verify_ort_runtime_in_dir(&dir).unwrap_err();
        assert_eq!(err.code(), "ORT_INTEGRITY_MISMATCH");
        assert!(!err.should_fallback_to_tract());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn missing_sidecar_is_refused() {
        let dir = make_temp_dir("no_sidecar");
        let dylib_name = platform_ort_dylib_candidates()[0];
        write_owner_only(&dir.join(dylib_name), b"payload-without-sidecar");

        let err = verify_ort_runtime_in_dir(&dir).unwrap_err();
        assert_eq!(err.code(), "ORT_SIDECAR_MISSING");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn symlink_dylib_and_group_writable_permissions_are_refused() {
        use std::os::unix::fs::{symlink, PermissionsExt};

        // 1. Symlinked dylib refused before hashing or loading.
        let dir = make_temp_dir("symlink");
        let target = dir.join("real_target.bin");
        let dylib_name = platform_ort_dylib_candidates()[0];
        let dylib_link = dir.join(dylib_name);
        let sidecar_path = dir.join(format!("{dylib_name}.sha256"));
        let payload = b"symlink-target-payload";
        let digest = bytes_to_hex_lower(Sha256::digest(payload).as_slice());

        write_owner_only(&target, payload);
        symlink(&target, &dylib_link).expect("create symlink");
        write_owner_only(&sidecar_path, digest.as_bytes());

        let err = verify_ort_runtime_in_dir(&dir).unwrap_err();
        assert_eq!(err.code(), "ORT_SECURITY_VIOLATION");
        assert!(err.to_string().contains("symlink"));
        let _ = std::fs::remove_dir_all(&dir);

        // 2. Group/world-writable dylib refused.
        let dir2 = make_temp_dir("bad_perm");
        let dylib_path = dir2.join(dylib_name);
        let sidecar_path2 = dir2.join(format!("{dylib_name}.sha256"));
        write_owner_only(&dylib_path, payload);
        write_owner_only(&sidecar_path2, digest.as_bytes());
        std::fs::set_permissions(&dylib_path, std::fs::Permissions::from_mode(0o664))
            .expect("chmod 0664");

        let err2 = verify_ort_runtime_in_dir(&dir2).unwrap_err();
        assert_eq!(err2.code(), "ORT_SECURITY_VIOLATION");
        assert!(err2.to_string().contains("permissions"));
        let _ = std::fs::remove_dir_all(&dir2);
    }

    #[test]
    fn embedding_cache_lru_eviction_and_keying() {
        let dir = make_temp_dir("embed_lru");
        let pool = OrtSessionPool::with_runtimes_dir(dir.clone(), 2, 2);

        let t1 = vec![OnnxTensorOutput {
            name: "image_embed".to_string(),
            shape: vec![1, 2, 2, 2],
            data: vec![1.0; 8],
        }];
        let t2 = vec![OnnxTensorOutput {
            name: "image_embed".to_string(),
            shape: vec![1, 2, 2, 2],
            data: vec![2.0; 8],
        }];
        let t3 = vec![OnnxTensorOutput {
            name: "image_embed".to_string(),
            shape: vec![1, 2, 2, 2],
            data: vec![3.0; 8],
        }];

        let h1 = pool.put_embedding("aaaa", "plane1", t1);
        assert_eq!(h1.byte_size, 32);
        let _h2 = pool.put_embedding("aaaa", "plane2", t2);
        assert_eq!(pool.cached_embedding_count(), 2);

        // Touch plane1 so plane2 becomes LRU.
        assert!(pool.get_embedding("aaaa", "plane1").is_some());

        // Inserting plane3 evicts plane2 while retaining plane1.
        let _h3 = pool.put_embedding("aaaa", "plane3", t3);
        assert_eq!(pool.cached_embedding_count(), 2);
        assert!(pool.get_embedding("aaaa", "plane1").is_some());
        assert!(pool.get_embedding("aaaa", "plane2").is_none());
        assert!(pool.get_embedding("aaaa", "plane3").is_some());

        assert!(pool.remove_embedding("aaaa", "plane1"));
        assert_eq!(pool.cached_embedding_count(), 1);
        pool.clear_embeddings();
        assert_eq!(pool.cached_embedding_count(), 0);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn named_input_tensor_validation_catches_shape_mismatch_and_zero_dims() {
        assert!(NamedInputTensor::new("", vec![1, 1, 2, 2], vec![0.0; 4]).is_err());
        assert!(NamedInputTensor::new("x", vec![1, 0, 2, 2], vec![]).is_err());
        assert!(NamedInputTensor::new("x", vec![1, 1, 2, 2], vec![0.0; 3]).is_err());
        let ok = NamedInputTensor::new("x", vec![1, 1, 2, 2, 2], vec![1.0; 8]).expect("5D valid");
        assert_eq!(ok.shape, vec![1, 1, 2, 2, 2]);
    }

    #[test]
    fn provider_preference_parsing_and_fallback_planning_cover_all_eps() {
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("auto", 0).unwrap(),
            OrtExecutionProviderPreference::Auto
        );
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("cpu", 0).unwrap(),
            OrtExecutionProviderPreference::Cpu
        );
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("coreml", 0).unwrap(),
            OrtExecutionProviderPreference::CoreMl
        );
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("directml", 0).unwrap(),
            OrtExecutionProviderPreference::DirectMl
        );
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("cuda", 2).unwrap(),
            OrtExecutionProviderPreference::Cuda { device_id: 2 }
        );
        assert_eq!(
            OrtExecutionProviderPreference::from_cli_str("tensorrt", 1).unwrap(),
            OrtExecutionProviderPreference::TensorRt { device_id: 1 }
        );
        assert!(OrtExecutionProviderPreference::from_cli_str("unknown-ep", 0).is_err());

        // CPU-only runtime falls back cleanly from CUDA/CoreML/DirectML/TensorRT with exact reason.
        let cpu_only = vec!["CPUExecutionProvider".to_string()];
        let cuda_fb = plan_execution_provider_fallback(
            OrtExecutionProviderPreference::Cuda { device_id: 0 },
            &cpu_only,
            Some("/tmp/libonnxruntime.so".to_string()),
            Some("a".repeat(64)),
            None,
        );
        assert_eq!(cuda_fb.active_provider, "CPUExecutionProvider");
        assert!(!cuda_fb.fp16_capable);
        assert!(cuda_fb
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("CUDAExecutionProvider"));

        // Negative device_id never crashes and records clean fallback to CPU.
        let cuda_and_cpu = vec![
            "CUDAExecutionProvider".to_string(),
            "CPUExecutionProvider".to_string(),
        ];
        let bad_dev = plan_execution_provider_fallback(
            OrtExecutionProviderPreference::Cuda { device_id: -1 },
            &cuda_and_cpu,
            None,
            None,
            None,
        );
        assert_eq!(bad_dev.active_provider, "CPUExecutionProvider");
        assert!(!bad_dev.fp16_capable);
        assert!(bad_dev
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("device_id=-1"));

        // TensorRT falls back cleanly to CUDA when TRT is unavailable but CUDA is available.
        let trt_fb = plan_execution_provider_fallback(
            OrtExecutionProviderPreference::TensorRt { device_id: 0 },
            &cuda_and_cpu,
            None,
            None,
            None,
        );
        assert_eq!(trt_fb.active_provider, "CUDAExecutionProvider");
        assert!(trt_fb.fp16_capable);
        assert!(trt_fb
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("TensorrtExecutionProvider"));

        // Auto picks GPU EP when available.
        let auto_gpu = plan_execution_provider_fallback(
            OrtExecutionProviderPreference::Auto,
            &cuda_and_cpu,
            None,
            None,
            None,
        );
        assert_eq!(auto_gpu.active_provider, "CUDAExecutionProvider");
        assert!(auto_gpu.fp16_capable);
        assert!(auto_gpu.fallback_reason.is_none());
    }

    #[test]
    fn select_best_variant_for_provider_enforces_verified_sidecars_and_cpu_int8_opt_in() {
        let dir = make_temp_dir("precision_variant");
        let base_model = dir.join("pixelogy-denoise-2d.onnx");
        let fp16_model = dir.join("pixelogy-denoise-2d.fp16.onnx");
        let fp16_sidecar = dir.join("pixelogy-denoise-2d.fp16.onnx.sha256");
        let int8_model = dir.join("pixelogy-denoise-2d.int8.onnx");
        let int8_sidecar = dir.join("pixelogy-denoise-2d.int8.onnx.sha256");

        let base_bytes = b"base-fp32-onnx-bytes";
        let fp16_bytes = b"verified-fp16-onnx-bytes";
        let int8_bytes = b"verified-int8-onnx-bytes";
        let fp16_sha = bytes_to_hex_lower(Sha256::digest(fp16_bytes).as_slice());
        let int8_sha = bytes_to_hex_lower(Sha256::digest(int8_bytes).as_slice());

        write_owner_only(&base_model, base_bytes);

        // 1. Without sidecar files, GPU and CPU both choose FP32.
        let sel_no_fp16 = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::Cuda { device_id: 0 },
            false,
        );
        assert_eq!(sel_no_fp16.variant, ModelPrecisionVariant::Fp32);
        assert_eq!(sel_no_fp16.model_path, base_model);

        // 2. With verified FP16 sidecar, GPU EPs select FP16; CPU still selects FP32.
        write_owner_only(&fp16_model, fp16_bytes);
        write_owner_only(
            &fp16_sidecar,
            format!("{fp16_sha}  pixelogy-denoise-2d.fp16.onnx\n").as_bytes(),
        );
        let sel_gpu = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::CoreMl,
            false,
        );
        assert_eq!(sel_gpu.variant, ModelPrecisionVariant::Fp16);
        assert_eq!(sel_gpu.model_path, fp16_model);
        assert_eq!(sel_gpu.verified_sha256.as_deref(), Some(fp16_sha.as_str()));

        let sel_cpu_default = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::Cpu,
            false,
        );
        assert_eq!(sel_cpu_default.variant, ModelPrecisionVariant::Fp32);

        // 3. With verified INT8 sidecar, CPU selects INT8 ONLY when opted in.
        write_owner_only(&int8_model, int8_bytes);
        write_owner_only(&int8_sidecar, int8_sha.as_bytes());
        let sel_cpu_no_opt = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::Cpu,
            false,
        );
        assert_eq!(sel_cpu_no_opt.variant, ModelPrecisionVariant::Fp32);

        let sel_cpu_int8 = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::Cpu,
            true,
        );
        assert_eq!(sel_cpu_int8.variant, ModelPrecisionVariant::Int8);
        assert_eq!(sel_cpu_int8.model_path, int8_model);
        assert_eq!(
            sel_cpu_int8.verified_sha256.as_deref(),
            Some(int8_sha.as_str())
        );

        // 4. Tampered FP16 weights are refused and safely fall back to FP32.
        write_owner_only(&fp16_model, b"tampered-fp16-onnx-bytes!!");
        let sel_gpu_tampered = select_best_variant_for_provider(
            &base_model,
            OrtExecutionProviderPreference::DirectMl,
            false,
        );
        assert_eq!(sel_gpu_tampered.variant, ModelPrecisionVariant::Fp32);
        assert!(sel_gpu_tampered.reason.contains("ORT_INTEGRITY_MISMATCH"));

        // 5. Runtime report fallback to CPU overrides FP16 selection.
        write_owner_only(&fp16_model, fp16_bytes);
        let cpu_fallback_report = OrtRuntimeReport {
            active_provider: "CPUExecutionProvider".to_string(),
            available_providers: vec!["CPUExecutionProvider".to_string()],
            dylib_path: None,
            dylib_sha256: None,
            fp16_capable: false,
            fallback_reason: Some("CUDA init failed".to_string()),
        };
        let sel_from_report =
            select_best_variant_for_report(&base_model, &cpu_fallback_report, false);
        assert_eq!(sel_from_report.variant, ModelPrecisionVariant::Fp32);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn pinned_ort_release_registry_enforces_airgapped_and_constant_time_sha256() {
        let reg = pinned_ort_release_registry();
        assert_eq!(reg.len(), 4);
        for spec in &reg {
            assert!(spec.archive_url.starts_with("https://"));
            assert!(is_valid_sha256_hex(&spec.archive_sha256));
            assert!(spec.archive_bytes > 0);
        }

        // Target resolution covers macOS arm64, Linux x86_64 (CPU & CUDA), and Windows x86_64 (DirectML).
        let mac = resolve_pinned_ort_release_for_target(
            "macos",
            "aarch64",
            OrtExecutionProviderPreference::CoreMl,
            false,
        )
        .expect("macos arm64 spec");
        assert_eq!(mac.id, "ort-1.20.1-macos-arm64-coreml");
        assert!(mac.fp16_capable);

        let lin_cpu = resolve_pinned_ort_release_for_target(
            "linux",
            "x86_64",
            OrtExecutionProviderPreference::Cpu,
            false,
        )
        .expect("linux cpu spec");
        assert_eq!(lin_cpu.id, "ort-1.20.1-linux-x86_64-cpu");
        assert!(!lin_cpu.fp16_capable);

        let lin_cuda = resolve_pinned_ort_release_for_target(
            "linux",
            "x86_64",
            OrtExecutionProviderPreference::Cuda { device_id: 0 },
            false,
        )
        .expect("linux cuda spec");
        assert_eq!(lin_cuda.id, "ort-1.20.1-linux-x86_64-cuda");
        assert!(lin_cuda.fp16_capable);

        let win_dml = resolve_pinned_ort_release_for_target(
            "windows",
            "x86_64",
            OrtExecutionProviderPreference::DirectMl,
            false,
        )
        .expect("windows directml spec");
        assert_eq!(win_dml.id, "ort-1.20.1-windows-x86_64-directml");
        assert_eq!(
            win_dml.archive_member_path.as_deref(),
            Some("runtimes/win-x64/native/onnxruntime.dll")
        );

        // Air-gapped mode blocks release resolution unconditionally.
        let airgap_err = resolve_pinned_ort_release_for_target(
            "linux",
            "x86_64",
            OrtExecutionProviderPreference::Auto,
            true,
        )
        .unwrap_err();
        assert_eq!(airgap_err.code(), "AIRGAPPED_MODE_BLOCKED");

        // Constant-time digest verification catches mismatch and passes exact digest.
        assert!(lin_cuda
            .verify_archive_digest_constant_time(&lin_cuda.archive_sha256)
            .is_ok());
        let bad_digest = "a".repeat(64);
        assert_eq!(
            lin_cuda
                .verify_archive_digest_constant_time(&bad_digest)
                .unwrap_err()
                .code(),
            "ORT_INTEGRITY_MISMATCH"
        );
        assert_eq!(
            lin_cuda
                .verify_archive_bytes_constant_time(b"not-the-real-archive")
                .unwrap_err()
                .code(),
            "ORT_INTEGRITY_MISMATCH"
        );
    }

    #[test]
    fn session_pool_runtime_report_and_provider_preference_work_without_installed_dylib() {
        let dir = make_temp_dir("pool_report");
        let pool = OrtSessionPool::with_runtimes_dir_and_provider(
            dir.clone(),
            OrtExecutionProviderPreference::Cuda { device_id: 0 },
            2,
            2,
        );
        assert_eq!(
            pool.provider_preference(),
            OrtExecutionProviderPreference::Cuda { device_id: 0 }
        );
        let report = pool.runtime_report();
        assert_eq!(report.active_provider, "CPUExecutionProvider");
        assert!(!report.fp16_capable);
        assert!(report
            .fallback_reason
            .as_deref()
            .unwrap_or("")
            .contains("ORT_RUNTIME_NOT_INSTALLED"));

        // Verify valid local dylib updates runtime_report() with sha256 + dylib_path.
        let dylib_name = platform_ort_dylib_candidates()[0];
        let payload = b"synthetic-verified-dylib-for-runtime-report";
        let digest = bytes_to_hex_lower(Sha256::digest(payload).as_slice());
        write_owner_only(&dir.join(dylib_name), payload);
        write_owner_only(&dir.join(format!("{dylib_name}.sha256")), digest.as_bytes());

        let report_verified = pool.runtime_report();
        assert_eq!(
            report_verified.dylib_sha256.as_deref(),
            Some(digest.as_str())
        );
        assert!(report_verified.dylib_path.is_some());

        pool.set_provider_preference(OrtExecutionProviderPreference::Cpu);
        let cpu_report = pool.runtime_report();
        assert_eq!(cpu_report.active_provider, "CPUExecutionProvider");
        assert!(!cpu_report.fp16_capable);
        assert!(cpu_report.fallback_reason.is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }
}
