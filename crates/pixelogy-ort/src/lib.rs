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
            OrtError::IntegrityMismatch { .. } => EngineError::ForbiddenOperation(err.to_string()),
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
    }
    #[cfg(target_os = "linux")]
    {
        eps.push("CUDAExecutionProvider".to_string());
    }
    eps.push("CPUExecutionProvider".to_string());
    eps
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
    use ort::ep;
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

    fn build_platform_eps() -> Vec<ep::ExecutionProviderDispatch> {
        #[allow(unused_mut)]
        let mut eps: Vec<ep::ExecutionProviderDispatch> = Vec::new();
        #[cfg(target_os = "macos")]
        {
            eps.push(ep::CoreML::default().build());
        }
        #[cfg(target_os = "windows")]
        {
            eps.push(ep::DirectML::default().build());
            eps.push(ep::CUDA::default().build());
        }
        #[cfg(target_os = "linux")]
        {
            eps.push(ep::CUDA::default().build());
        }
        eps.push(ep::CPU::default().build());
        eps
    }

    /// Initialize (or reuse) the process-global verified ONNX Runtime `Environment`.
    /// MUST ONLY be called with a `VerifiedOrtRuntime` returned by `verify_ort_runtime_in_dir`.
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
            .with_execution_providers(build_platform_eps())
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

    pub(super) fn compile_session(
        env: &Environment,
        model_bytes: &[u8],
    ) -> Result<Session, OrtError> {
        let mut builder = Session::builder(env)
            .map_err(|e| OrtError::SessionError(format!("Failed to create session builder: {e}")))?
            .with_execution_providers(build_platform_eps())
            .map_err(|e| {
                OrtError::SessionError(format!("Failed to configure execution providers: {e}"))
            })?;

        builder
            .commit_from_memory(model_bytes)
            .map_err(|e| OrtError::SessionError(format!("Failed to load ONNX model bytes: {e}")))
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
    last_used_tick: u64,
}

struct EmbeddingEntry {
    handle: CachedEmbeddingHandle,
    last_used_tick: u64,
}

struct PoolState {
    tick: u64,
    sessions: BTreeMap<String, SessionEntry>,
    embeddings: BTreeMap<CachedEmbeddingKey, EmbeddingEntry>,
}

/// Thread-safe LRU pool for compiled ONNX Runtime sessions (keyed by `model_sha256`)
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
        Self {
            runtimes_dir,
            max_sessions: max_sessions.max(1),
            max_embeddings: max_embeddings.max(1),
            state: Mutex::new(PoolState {
                tick: 0,
                sessions: BTreeMap::new(),
                embeddings: BTreeMap::new(),
            }),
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

            if !st.sessions.contains_key(&verified_model.sha256) {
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
                let session = native_ort::compile_session(&env, model_bytes)?;
                st.sessions.insert(
                    verified_model.sha256.clone(),
                    SessionEntry {
                        session,
                        last_used_tick: tick,
                    },
                );
            }

            let entry = st.sessions.get_mut(&verified_model.sha256).ok_or_else(|| {
                OrtError::SessionError("Compiled ORT session disappeared from LRU pool".to_string())
            })?;
            entry.last_used_tick = tick;
            native_ort::execute_session(&mut entry.session, inputs)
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
}
