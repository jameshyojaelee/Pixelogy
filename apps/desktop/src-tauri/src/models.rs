//! Local opt-in ONNX model manager (`~/.pixelogy/models/`) with strict safe model-ID
//! sanitization, mandatory SPDX + constant-time SHA-256 verification before install and
//! before every execution, atomic file persistence, and live `tract-onnx` inference.

use crate::bridge::default_pixelogy_dir;
use crate::error::DesktopError;
use pixelogy_engine::onnx::{
    is_safe_model_id, run_onnx_segmentation_from_bytes, validate_model_manifest,
    verify_model_manifest_and_bytes, BoundaryWatershed2DParams, BoundaryWatershed2DResult,
    InstanSeg2DParams, InstanSeg2DResult, MicroSamMaskResult, MicroSamParams, OnnxModelManifest,
    OnnxSegmentationParams, OnnxSegmentationTask, Spotiflow2DParams, SpotiflowSpot,
    StarDist2DParams, StarDist2DResult, VerifiedModelDigest,
};
use pixelogy_engine::provenance::{bytes_to_hex, hash_bytes_sha256};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

/// Safety limit for a single local ONNX model weight file (1 GiB).
pub const MAX_ONNX_MODEL_BYTES: u64 = 1024 * 1024 * 1024;
/// Safety limit for a sidecar ONNX manifest JSON file (1 MiB).
pub const MAX_ONNX_MANIFEST_BYTES: u64 = 1024 * 1024;
/// Maximum output segmentation pixel budget (`target_height * target_width <= 64,000,000`).
pub const MAX_ONNX_TARGET_PIXELS: usize = 64_000_000;
/// Explicit provenance label for locally installed bring-your-own ONNX models.
pub const BYO_PROVENANCE_KIND: &str = "byo_user_supplied";
/// Explicit disclosure attached to BYO-ONNX manifests so caller-supplied claims are never mistaken
/// for an officially signed catalog entry.
pub const BYO_ONNX_DISCLOSURE: &str =
    "[BYO-ONNX: user-supplied local model and self-attested license manifest; not signed by an official Pixelogy registry]";

const SYNTHETIC_PLACEHOLDER_SHA256S: &[&str] = &[
    "4b9c3e2f7a1d8056c2e4198b0f7d3a5e6c9120ab4f8e7d6c5b4a3928171605f4",
    "8d1f6a3c9e2b4075f1a82d6c3e9b5047a2f1e8d7c6b5a4938271605f4e3d2c1b",
    "c7e2a94b6f1d3850e4c9b2a7d6f50183b4e9c8d7a6f5e4d3c2b1a0987654321f",
];

fn default_byo_provenance_kind() -> String {
    BYO_PROVENANCE_KIND.to_string()
}

fn default_user_attested_manifest() -> bool {
    true
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= std::hint::black_box(x ^ y);
    }
    std::hint::black_box(diff) == 0
}

fn open_regular_file_nofollow(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "arm", target_arch = "aarch64"))
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const NOFOLLOW_NONBLOCK: i32 = 0x10000 | 0x0800;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        const NOFOLLOW_NONBLOCK: i32 = 0;
        opts.custom_flags(NOFOLLOW_NONBLOCK);
    }
    opts.open(path)
}

fn read_regular_file_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, DesktopError> {
    // Pre-check symlink_metadata before opening to refuse symlinks and avoid blocking on FIFOs/special files.
    let pre_meta = fs::symlink_metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            DesktopError::NotFound(format!("{label} not found: {}", path.display()))
        } else {
            DesktopError::Io(err)
        }
    })?;
    if pre_meta.file_type().is_symlink() {
        return Err(DesktopError::BadRequest(format!(
            "Refusing symlinked {label}: {}",
            path.display()
        )));
    }
    if !pre_meta.is_file() {
        return Err(DesktopError::BadRequest(format!(
            "{label} is not a regular file: {}",
            path.display()
        )));
    }
    if pre_meta.len() > max_bytes {
        return Err(DesktopError::BadRequest(format!(
            "{label} exceeds maximum supported size of {max_bytes} bytes"
        )));
    }

    // Open once with O_NOFOLLOW|O_NONBLOCK on Unix, inspect `fstat` on the open descriptor,
    // and cap the read with `.take(max + 1)` to eliminate symlink/size/file-swap TOCTOU races.
    let file = open_regular_file_nofollow(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            DesktopError::NotFound(format!("{label} not found: {}", path.display()))
        } else {
            DesktopError::Io(err)
        }
    })?;
    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(DesktopError::BadRequest(format!(
            "{label} is not a regular file: {}",
            path.display()
        )));
    }
    if fd_meta.len() > max_bytes {
        return Err(DesktopError::BadRequest(format!(
            "{label} exceeds maximum supported size of {max_bytes} bytes"
        )));
    }

    let cap = usize::try_from(fd_meta.len())
        .unwrap_or(0)
        .min(64 * 1024 * 1024);
    let mut bytes = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() as u64 > max_bytes {
        return Err(DesktopError::BadRequest(format!(
            "{label} exceeds maximum supported size of {max_bytes} bytes"
        )));
    }
    Ok(bytes)
}

fn validate_target_dimensions(height: usize, width: usize) -> Result<(), DesktopError> {
    if height == 0 || width == 0 {
        return Err(DesktopError::BadRequest(format!(
            "Invalid ONNX target dimensions {width}x{height}: must be positive"
        )));
    }
    let total = height.checked_mul(width).ok_or_else(|| {
        DesktopError::BadRequest(format!(
            "ONNX target dimensions {width}x{height} overflow pixel count"
        ))
    })?;
    if total > MAX_ONNX_TARGET_PIXELS {
        return Err(DesktopError::BadRequest(format!(
            "ONNX target dimensions {width}x{height} ({total} px) exceed maximum limit of {MAX_ONNX_TARGET_PIXELS} pixels"
        )));
    }
    Ok(())
}

fn contains_token_stem_with_version_suffix(haystack_lower: &str, stem: &str) -> bool {
    let hb = haystack_lower.as_bytes();
    let sb = stem.as_bytes();
    if sb.is_empty() || hb.len() < sb.len() {
        return false;
    }
    let mut offset = 0usize;
    while let Some(rel) = haystack_lower[offset..].find(stem) {
        let start = offset + rel;
        let end = start + sb.len();
        let left_ok = start == 0 || !hb[start - 1].is_ascii_alphanumeric();
        let right_ok = end == hb.len()
            || !hb[end].is_ascii_alphabetic()
            || (hb[end] == b'v' && end + 1 < hb.len() && hb[end + 1].is_ascii_digit());
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
    }
    false
}

fn validate_byo_manifest_extra_policy(manifest: &OnnxModelManifest) -> Result<(), DesktopError> {
    let expected_lower = manifest
        .expected_sha256
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            DesktopError::BadRequest(
                "BYO-ONNX manifest requires a non-empty 64-char hex expected_sha256 digest"
                    .to_string(),
            )
        })?;
    if SYNTHETIC_PLACEHOLDER_SHA256S
        .iter()
        .any(|p| constant_time_eq_bytes(expected_lower.as_bytes(), p.as_bytes()))
    {
        return Err(DesktopError::BadRequest(
            "Refusing placeholder catalog SHA-256 digest; provide the actual SHA-256 of your local BYO-ONNX file"
                .to_string(),
        ));
    }

    let mut fields: Vec<&str> = vec![
        &manifest.id,
        &manifest.name,
        &manifest.license,
        &manifest.spdx_id,
        &manifest.citation,
        &manifest.source_url,
    ];
    if let Some(ref notes) = manifest.notes {
        fields.push(notes);
    }
    for ds in &manifest.training_datasets {
        fields.push(ds);
    }

    for field in fields {
        let lower = field.to_ascii_lowercase();
        for stem in [
            "gpl",
            "lgpl",
            "agpl",
            "tissuenet",
            "monuseg",
            "livecell",
            "pannuke",
            "deepcell",
            "dynamicnuclearnet",
            "cellpose",
            "embedseg",
            "neurips-cellseg",
            "neurips_cellseg",
            "neurips cellseg",
            "cc-by-nc-nd",
            "cc by-nc-nd",
            "laminar-b",
        ] {
            if contains_token_stem_with_version_suffix(&lower, stem) {
                return Err(DesktopError::BadRequest(format!(
                    "ONNX manifest blocked by permissive license/dataset policy (matched '{stem}')"
                )));
            }
        }
        for phrase in [
            "cc by-nc",
            "cc-by-nc",
            "cc by-nc-nd",
            "cc-by-nc-nd",
            "cc by-sa",
            "cc-by-sa",
            "non-commercial",
            "noncommercial",
            "research-use-only",
            "research use only",
            "commons clause",
            "commons-clause",
        ] {
            if lower.contains(phrase) {
                return Err(DesktopError::BadRequest(format!(
                    "ONNX manifest blocked by permissive license/dataset policy (matched '{phrase}')"
                )));
            }
        }
    }
    Ok(())
}

fn annotate_byo_manifest_notes(existing: Option<&str>) -> Option<String> {
    match existing.map(str::trim).filter(|s| !s.is_empty()) {
        Some(notes) if notes.contains(BYO_ONNX_DISCLOSURE) => Some(notes.to_string()),
        Some(notes) => Some(format!("{BYO_ONNX_DISCLOSURE} {notes}")),
        None => Some(BYO_ONNX_DISCLOSURE.to_string()),
    }
}

/// Resolve `~/.pixelogy/models`.
pub fn default_models_dir() -> Result<PathBuf, DesktopError> {
    Ok(default_pixelogy_dir()?.join("models"))
}

/// Resolve `~/.pixelogy/runtimes` (opt-in Tier B external shared libraries).
pub fn default_runtimes_dir() -> Result<PathBuf, DesktopError> {
    Ok(default_pixelogy_dir()?.join("runtimes"))
}

/// Capability report for a built-in Tier A or opt-in Tier B ONNX execution runtime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxRuntimeDescriptor {
    pub id: String,
    pub name: String,
    pub tier: String,
    pub license: String,
    pub available: bool,
    pub execution_providers: Vec<String>,
    pub supported_tasks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_verified: Option<bool>,
    pub notes: String,
}

fn platform_ort_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["libonnxruntime.dylib"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libonnxruntime.so"]
    }
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll", "libonnxruntime.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        &[
            "libonnxruntime.so",
            "libonnxruntime.dylib",
            "onnxruntime.dll",
        ]
    }
}

fn platform_ort_execution_providers() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        vec!["CoreML".to_string(), "CPU".to_string()]
    }
    #[cfg(target_os = "windows")]
    {
        vec![
            "DirectML".to_string(),
            "CUDA".to_string(),
            "CPU".to_string(),
        ]
    }
    #[cfg(target_os = "linux")]
    {
        vec!["CUDA".to_string(), "CPU".to_string()]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        vec!["CPU".to_string()]
    }
}

fn verify_owner_only_no_symlink(
    path: &Path,
    expect_dir: bool,
    label: &str,
) -> Result<(), DesktopError> {
    let meta = fs::symlink_metadata(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            DesktopError::NotFound(format!("{label} not found: {}", path.display()))
        } else {
            DesktopError::Io(err)
        }
    })?;
    if meta.file_type().is_symlink() {
        return Err(DesktopError::BadRequest(format!(
            "Refusing symlinked {label}: {}",
            path.display()
        )));
    }
    if expect_dir && !meta.is_dir() {
        return Err(DesktopError::BadRequest(format!(
            "{label} is not a directory: {}",
            path.display()
        )));
    }
    if !expect_dir && !meta.is_file() {
        return Err(DesktopError::BadRequest(format!(
            "{label} is not a regular file: {}",
            path.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode() & 0o777;
        if (mode & 0o022) != 0 {
            return Err(DesktopError::BadRequest(format!(
                "Insecure permissions ({mode:04o}) on {label} {}: group/world write bits must be cleared",
                path.display()
            )));
        }
    }
    Ok(())
}

/// Stream a regular file's SHA-256 digest in 64 KiB chunks without loading up to 1 GiB into RAM.
fn stream_file_sha256(path: &Path, max_bytes: u64, label: &str) -> Result<String, DesktopError> {
    verify_owner_only_no_symlink(path, false, label)?;
    let mut file = fs::File::open(path).map_err(|err| {
        if err.kind() == std::io::ErrorKind::NotFound {
            DesktopError::NotFound(format!("{label} not found: {}", path.display()))
        } else {
            DesktopError::Io(err)
        }
    })?;
    let fd_meta = file.metadata()?;
    if !fd_meta.is_file() {
        return Err(DesktopError::BadRequest(format!(
            "{label} is not a regular file: {}",
            path.display()
        )));
    }
    if fd_meta.len() > max_bytes {
        return Err(DesktopError::BadRequest(format!(
            "{label} exceeds maximum supported size of {max_bytes} bytes"
        )));
    }
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            return Err(DesktopError::BadRequest(format!(
                "{label} exceeds maximum supported size of {max_bytes} bytes"
            )));
        }
        hasher.update(&buf[..n]);
    }
    Ok(bytes_to_hex(hasher.finalize().as_slice()))
}

fn read_expected_runtime_sha256(
    runtimes_dir: &Path,
    lib_name: &str,
) -> Result<Option<String>, String> {
    let candidates = [
        runtimes_dir.join(format!("{lib_name}.sha256")),
        runtimes_dir.join("onnxruntime.sha256"),
    ];
    for sidecar in candidates {
        if fs::symlink_metadata(&sidecar).is_err() {
            continue;
        }
        verify_owner_only_no_symlink(&sidecar, false, "Runtime SHA-256 sidecar")
            .map_err(|e| e.to_string())?;
        if let Ok(bytes) = read_regular_file_bounded(&sidecar, 4096, "Runtime SHA-256 sidecar") {
            if let Ok(text) = String::from_utf8(bytes) {
                if let Some(first_tok) = text.split_whitespace().next() {
                    let hex = first_tok.trim().to_ascii_lowercase();
                    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
                        return Ok(Some(hex));
                    }
                }
            }
        }
    }
    Ok(None)
}

/// Inspect built-in Tier A (`tract_onnx_cpu`) and opt-in Tier B (`ort_dynamic_gpu` inside
/// `runtimes_dir`) without statically linking ONNX Runtime.
pub fn list_onnx_runtimes_in(
    runtimes_dir: &Path,
) -> Result<Vec<OnnxRuntimeDescriptor>, DesktopError> {
    let tier_a_tasks = vec![
        "stardist_2d".to_string(),
        "microsam".to_string(),
        "instanseg_2d".to_string(),
        "spotiflow_2d".to_string(),
        "image_to_image_2d".to_string(),
        "boundary_watershed_2d".to_string(),
    ];

    let tract_runtime = OnnxRuntimeDescriptor {
        id: "tract_onnx_cpu".to_string(),
        name: "tract-onnx (Built-in Pure-Rust CPU)".to_string(),
        tier: "tier_a_builtin".to_string(),
        license: "Apache-2.0 / MIT".to_string(),
        available: true,
        execution_providers: vec!["CPU".to_string()],
        supported_tasks: tier_a_tasks.clone(),
        library_path: None,
        library_sha256: None,
        sha256_verified: None,
        notes: "Always-available built-in pure-Rust ONNX runtime with zero C++ dependencies and 0-bit deterministic post-processing.".to_string(),
    };

    let tier_b_tasks = tier_a_tasks;

    let mut ort_library_path: Option<String> = None;
    let mut ort_sha256: Option<String> = None;
    let mut ort_verified: Option<bool> = None;
    let ort_available = false;
    let mut ort_notes = format!(
        "Opt-in external ONNX Runtime shared library not installed in {}. Dynamic native GPU execution is planned (dylib verification staging only).",
        runtimes_dir.display()
    );

    if fs::symlink_metadata(runtimes_dir).is_ok() {
        match verify_owner_only_no_symlink(runtimes_dir, true, "ORT runtimes directory") {
            Err(err) => {
                ort_verified = Some(false);
                ort_notes = format!(
                    "Blocked external ONNX Runtime directory: {err} (dynamic native GPU execution is planned; dylib verification staging only)."
                );
            }
            Ok(()) => {
                for &candidate_name in platform_ort_library_candidates() {
                    let candidate_path = runtimes_dir.join(candidate_name);
                    if fs::symlink_metadata(&candidate_path).is_err() {
                        continue;
                    }
                    ort_library_path = Some(candidate_path.to_string_lossy().to_string());
                    match stream_file_sha256(&candidate_path, MAX_ONNX_MODEL_BYTES, "ORT runtime") {
                        Err(err) => {
                            ort_verified = Some(false);
                            ort_notes = format!(
                                "Blocked external ONNX Runtime ({candidate_name}): {err} (dynamic native GPU execution is planned; dylib verification staging only)."
                            );
                        }
                        Ok(actual_sha) => {
                            ort_sha256 = Some(actual_sha.clone());
                            match read_expected_runtime_sha256(runtimes_dir, candidate_name) {
                                Err(err) => {
                                    ort_verified = Some(false);
                                    ort_notes = format!(
                                        "Blocked external ONNX Runtime ({candidate_name}): {err} (dynamic native GPU execution is planned; dylib verification staging only)."
                                    );
                                }
                                Ok(Some(expected_sha)) => {
                                    if constant_time_eq_bytes(
                                        actual_sha.as_bytes(),
                                        expected_sha.as_bytes(),
                                    ) {
                                        ort_verified = Some(true);
                                        ort_notes = format!(
                                            "Verified opt-in external ONNX Runtime ({candidate_name}) SHA-256 digest (dylib verification staging only; dynamic native GPU execution is planned)."
                                        );
                                    } else {
                                        ort_verified = Some(false);
                                        ort_notes = format!(
                                            "Blocked external ONNX Runtime ({candidate_name}): SHA-256 sidecar mismatch (dynamic native GPU execution is planned; dylib verification staging only)."
                                        );
                                    }
                                }
                                Ok(None) => {
                                    ort_verified = Some(false);
                                    ort_notes = format!(
                                        "Detected external ONNX Runtime ({candidate_name}) without .sha256 sidecar; add {candidate_name}.sha256 for verified staging (dynamic native GPU execution is planned)."
                                    );
                                }
                            }
                        }
                    }
                    break;
                }
            }
        }
    }

    let ort_runtime = OnnxRuntimeDescriptor {
        id: "ort_dynamic_gpu".to_string(),
        name: "ONNX Runtime (Opt-in External GPU/CPU - Planned)".to_string(),
        tier: "tier_b_opt_in".to_string(),
        license: "MIT".to_string(),
        available: ort_available,
        execution_providers: platform_ort_execution_providers(),
        supported_tasks: tier_b_tasks,
        library_path: ort_library_path,
        library_sha256: ort_sha256,
        sha256_verified: ort_verified,
        notes: ort_notes,
    };

    Ok(vec![tract_runtime, ort_runtime])
}

/// Strictly validate a model ID so path traversal (`..`, `/`, `\`, leading `.`) is impossible.
pub fn sanitize_and_validate_model_id(raw_id: &str) -> Result<String, DesktopError> {
    let trimmed = raw_id.trim();
    if !is_safe_model_id(trimmed) {
        return Err(DesktopError::BadRequest(format!(
            "Unsafe or invalid ONNX model ID '{raw_id}': must match [A-Za-z0-9._-] (1..=128 chars) without '..' or path separators"
        )));
    }
    Ok(trimmed.to_string())
}

fn model_onnx_path(models_dir: &Path, safe_id: &str) -> PathBuf {
    models_dir.join(format!("{safe_id}.onnx"))
}

fn model_manifest_path(models_dir: &Path, safe_id: &str) -> PathBuf {
    models_dir.join(format!("{safe_id}.manifest.json"))
}

#[cfg(unix)]
fn set_file_mode_0600(path: &Path) -> Result<(), DesktopError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_file_mode_0600(_path: &Path) -> Result<(), DesktopError> {
    Ok(())
}

#[cfg(unix)]
fn set_dir_mode_0700(path: &Path) -> Result<(), DesktopError> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(path, fs::Permissions::from_mode(0o700))?;
    Ok(())
}

#[cfg(not(unix))]
fn set_dir_mode_0700(_path: &Path) -> Result<(), DesktopError> {
    Ok(())
}

fn create_dir_0700(dir: &Path) -> Result<(), DesktopError> {
    let mut builder = DirBuilder::new();
    builder.recursive(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        builder.mode(0o700);
    }
    builder.create(dir)?;
    set_dir_mode_0700(dir)?;
    Ok(())
}

fn open_file_0600_create_new(path: &Path) -> std::io::Result<fs::File> {
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    opts.open(path)
}

fn write_atomic_0600(path: &Path, content: &[u8]) -> Result<(), DesktopError> {
    let parent = path
        .parent()
        .ok_or_else(|| DesktopError::BadRequest("Path missing parent directory".to_string()))?;
    crate::bridge::reject_symlink_dir_chain(parent)?;
    create_dir_0700(parent)?;
    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(DesktopError::BadRequest(format!(
                "Refusing to overwrite symlink or non-regular file at {}",
                path.display()
            )));
        }
    }

    let mut nonce = [0u8; 12];
    getrandom::fill(&mut nonce)
        .map_err(|e| DesktopError::ToolError(format!("OS CSPRNG failed: {e}")))?;
    let nonce_hex = pixelogy_engine::provenance::bytes_to_hex(&nonce);
    let tmp = parent.join(format!(
        ".{}.tmp.{}.{}",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("model"),
        std::process::id(),
        nonce_hex
    ));

    let write_res: Result<(), DesktopError> = (|| {
        let mut f = open_file_0600_create_new(&tmp)?;
        f.write_all(content)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(err);
    }

    if let Ok(meta) = fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&tmp);
            return Err(DesktopError::BadRequest(format!(
                "Refusing to overwrite symlink at {}",
                path.display()
            )));
        }
    }

    if let Err(err) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(err.into());
    }
    set_file_mode_0600(path)?;
    Ok(())
}

/// Summary of a bring-your-own ONNX model installed in `~/.pixelogy/models/`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstalledOnnxModel {
    pub id: String,
    pub manifest: OnnxModelManifest,
    pub onnx_path: String,
    pub manifest_path: String,
    pub byte_len: u64,
    pub license_valid: bool,
    /// Explicitly records that this local model uses a user-supplied BYO-ONNX manifest
    /// rather than an officially signed/bundled catalog entry.
    #[serde(default = "default_byo_provenance_kind")]
    pub provenance_kind: String,
    /// True whenever the manifest metadata was supplied by the local caller rather than
    /// verified against a signed registry.
    #[serde(default = "default_user_attested_manifest")]
    pub user_attested_manifest: bool,
}

/// Request payload for `run_onnx_segmentation`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxSegmentationRequest {
    pub model_id: String,
    pub task: OnnxSegmentationTask,
    /// Flattened `f32` NCHW input tensor.
    pub input_nchw: Vec<f32>,
    /// `[N, C, H, W]` shape matching `input_nchw`.
    pub shape: [usize; 4],
    /// Optional caller-pinned SHA-256 digest enforced in constant time against verified ONNX bytes.
    #[serde(default, alias = "expectedSha256")]
    pub expected_sha256: Option<String>,
    #[serde(default)]
    pub target_height: Option<usize>,
    #[serde(default)]
    pub target_width: Option<usize>,
    #[serde(default)]
    pub stardist_params: Option<StarDist2DParams>,
    #[serde(default)]
    pub microsam_params: Option<MicroSamParams>,
    #[serde(default)]
    pub instanseg_params: Option<InstanSeg2DParams>,
    #[serde(default)]
    pub spotiflow_params: Option<Spotiflow2DParams>,
    #[serde(default)]
    pub boundary_watershed_params: Option<BoundaryWatershed2DParams>,
}

/// Response payload returned by `run_onnx_segmentation`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OnnxSegmentationResponse {
    pub runtime: String,
    pub task: OnnxSegmentationTask,
    pub verified: VerifiedModelDigest,
    pub width: usize,
    pub height: usize,
    pub object_count: u32,
    pub labels: Vec<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub spots: Vec<SpotiflowSpot>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_plane: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_snr_delta_db: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stardist: Option<StarDist2DResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub microsam: Option<MicroSamMaskResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub instanseg: Option<InstanSeg2DResult>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub boundary_watershed: Option<BoundaryWatershed2DResult>,
}

/// List all installed ONNX models inside `models_dir`.
pub fn list_installed_onnx_models_in(
    models_dir: &Path,
) -> Result<Vec<InstalledOnnxModel>, DesktopError> {
    if !models_dir.exists() {
        return Ok(Vec::new());
    }
    let mut models = Vec::new();
    for entry in fs::read_dir(models_dir)? {
        let entry = entry?;
        let path = entry.path();
        let Some(file_name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Some(model_id) = file_name.strip_suffix(".manifest.json") else {
            continue;
        };
        if !is_safe_model_id(model_id) {
            continue;
        }
        let onnx_path = model_onnx_path(models_dir, model_id);
        let Ok(meta) = fs::metadata(&onnx_path) else {
            continue;
        };
        if !meta.is_file() {
            continue;
        }
        let Ok(raw_manifest_bytes) =
            read_regular_file_bounded(&path, MAX_ONNX_MANIFEST_BYTES, "ONNX manifest")
        else {
            continue;
        };
        let Ok(raw_manifest) = String::from_utf8(raw_manifest_bytes) else {
            continue;
        };
        let Ok(manifest) = serde_json::from_str::<OnnxModelManifest>(&raw_manifest) else {
            continue;
        };
        if manifest.id != model_id {
            continue;
        }
        let license_valid = validate_model_manifest(&manifest).valid
            && validate_byo_manifest_extra_policy(&manifest).is_ok();
        models.push(InstalledOnnxModel {
            id: model_id.to_string(),
            manifest,
            onnx_path: onnx_path.to_string_lossy().to_string(),
            manifest_path: path.to_string_lossy().to_string(),
            byte_len: meta.len(),
            license_valid,
            provenance_kind: BYO_PROVENANCE_KIND.to_string(),
            user_attested_manifest: true,
        });
    }
    models.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(models)
}

/// Verify a bring-your-own ONNX model file against its user-supplied manifest (SPDX allowlist +
/// constant-time SHA-256) and atomically install `<id>.onnx` + `<id>.manifest.json` into `models_dir`.
pub fn install_onnx_model_from_file_in(
    models_dir: &Path,
    source_path: &Path,
    manifest: &OnnxModelManifest,
) -> Result<InstalledOnnxModel, DesktopError> {
    let safe_id = sanitize_and_validate_model_id(&manifest.id)?;
    validate_byo_manifest_extra_policy(manifest)?;

    let bytes = read_regular_file_bounded(source_path, MAX_ONNX_MODEL_BYTES, "ONNX model source")?;
    // Mandatory license + constant-time SHA-256 verification BEFORE touching `models_dir`.
    // Redact the computed SHA-256 on mismatch so WebView callers cannot oracle arbitrary local file hashes.
    let verified = verify_model_manifest_and_bytes(manifest, &bytes).map_err(|err| {
        let msg = err.to_string();
        if msg.contains("SHA-256") {
            DesktopError::BadRequest(format!("ONNX model '{safe_id}' SHA-256 mismatch"))
        } else {
            DesktopError::from(err)
        }
    })?;

    let mut normalized_manifest = manifest.clone();
    normalized_manifest.id = safe_id.clone();
    normalized_manifest.expected_sha256 = Some(verified.sha256);
    normalized_manifest.notes = annotate_byo_manifest_notes(normalized_manifest.notes.as_deref());

    let onnx_dest = model_onnx_path(models_dir, &safe_id);
    let manifest_dest = model_manifest_path(models_dir, &safe_id);
    let manifest_bytes = serde_json::to_vec_pretty(&normalized_manifest)?;

    create_dir_0700(models_dir)?;
    write_atomic_0600(&onnx_dest, &bytes)?;
    if let Err(err) = write_atomic_0600(&manifest_dest, &manifest_bytes) {
        let _ = fs::remove_file(&onnx_dest);
        return Err(err);
    }

    Ok(InstalledOnnxModel {
        id: safe_id,
        manifest: normalized_manifest,
        onnx_path: onnx_dest.to_string_lossy().to_string(),
        manifest_path: manifest_dest.to_string_lossy().to_string(),
        byte_len: bytes.len() as u64,
        license_valid: true,
        provenance_kind: BYO_PROVENANCE_KIND.to_string(),
        user_attested_manifest: true,
    })
}

const ALLOWED_MODEL_DOWNLOAD_PREFIXES: &[&str] = &[
    "https://github.com/jameshyojaelee/Pixelogy/releases/download/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
    "https://huggingface.co/",
    "https://cdn-lfs.hf.co/",
    "https://cdn-lfs-us-1.hf.co/",
    "https://cas-bridge.xethub.hf.co/",
];

const MAX_MODEL_REDIRECT_HOPS: usize = 5;
const MAX_REDIRECT_HEADER_BYTES: u64 = 64 * 1024;

/// Returns true for any non-public IP address (loopback, private RFC1918/ULA, link-local,
/// CGNAT 100.64/10, multicast, broadcast, unspecified, or IPv4-mapped non-public IPv6).
pub fn is_disallowed_download_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_disallowed_ipv4(v4),
        IpAddr::V6(v6) => is_disallowed_ipv6(v6),
    }
}

fn is_disallowed_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64) // 100.64.0.0/10 CGNAT
        || o[0] == 0 // 0.0.0.0/8 "this network"
        || o[0] >= 240 // 240.0.0.0/4 reserved
}

fn is_disallowed_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_disallowed_ipv4(mapped);
    }
    let segs = v6.segments();
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || (segs[0] & 0xfe00) == 0xfc00 // fc00::/7 Unique Local
        || (segs[0] & 0xffc0) == 0xfe80 // fe80::/10 Link-local
        || (segs[0] == 0x2001 && segs[1] == 0x0db8) // documentation
}

/// Extract `(host, port)` from an already-validated `https://...` URL.
pub(crate) fn extract_https_host_port(url: &str) -> Result<(String, u16), DesktopError> {
    let after_scheme = url
        .strip_prefix("https://")
        .ok_or_else(|| DesktopError::BadRequest("Download URL must use https://".to_string()))?;
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    if authority.is_empty() || authority.contains('@') {
        return Err(DesktopError::BadRequest(
            "Model download URL has an invalid host authority".to_string(),
        ));
    }
    if let Some((host, port_str)) = authority.rsplit_once(':') {
        let port = port_str.parse::<u16>().map_err(|_| {
            DesktopError::BadRequest("Model download URL has an invalid port".to_string())
        })?;
        if port != 443 {
            return Err(DesktopError::BadRequest(
                "Model download URL must use standard HTTPS port 443".to_string(),
            ));
        }
        Ok((host.to_string(), port))
    } else {
        Ok((authority.to_string(), 443))
    }
}

fn resolve_and_verify_public_https_host(url: &str) -> Result<(), DesktopError> {
    let (host, port) = extract_https_host_port(url)?;
    let addrs: Vec<std::net::SocketAddr> = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|e| {
            DesktopError::ToolError(format!("Failed to resolve model host '{host}': {e}"))
        })?
        .collect();
    if addrs.is_empty() {
        return Err(DesktopError::ToolError(format!(
            "Model host '{host}' resolved to no IP addresses"
        )));
    }
    for addr in addrs {
        if is_disallowed_download_ip(addr.ip()) {
            return Err(DesktopError::BadRequest(format!(
                "Refusing model download from disallowed non-public IP address for host '{host}'"
            )));
        }
    }
    Ok(())
}

/// Parse final HTTP status code and optional `Location` header from a curl `-D` header dump.
pub(crate) fn parse_http_status_and_location(raw_headers: &str) -> Option<(u16, Option<String>)> {
    let mut status: Option<u16> = None;
    let mut location: Option<String> = None;
    for line in raw_headers.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("HTTP/") {
            let code = trimmed
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u16>().ok());
            if code.is_some() {
                status = code;
                location = None;
            }
            continue;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("location") {
                let loc = val.trim();
                if !loc.is_empty() {
                    location = Some(loc.to_string());
                }
            }
        }
    }
    status.map(|s| (s, location))
}

/// Stream bytes from `reader` into a `0600` file using a hard Rust byte cap (`max_bytes`).
/// Returns `Ok(bytes_written)` or `Err(DesktopError::BadRequest)` if stream exceeds `max_bytes`.
pub(crate) fn stream_reader_bounded_to_file<R: Read>(
    reader: R,
    dest_path: &Path,
    max_bytes: u64,
) -> Result<u64, DesktopError> {
    let mut file = open_file_0600_create_new(dest_path)?;
    let mut limited = reader.take(max_bytes.saturating_add(1));
    let mut buf = [0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = limited.read(&mut buf)?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > max_bytes {
            drop(file);
            let _ = fs::remove_file(dest_path);
            return Err(DesktopError::BadRequest(format!(
                "Downloaded ONNX model exceeds maximum supported size of {max_bytes} bytes"
            )));
        }
        file.write_all(&buf[..n])?;
    }
    file.sync_all()?;
    Ok(total)
}

/// Strictly validate an opt-in ONNX model download URL (HTTPS only, allowlisted hosts,
/// no whitespace/control chars/credentials).
pub fn validate_permissive_model_download_url(raw_url: &str) -> Result<String, DesktopError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty()
        || trimmed.len() > 2048
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
    {
        return Err(DesktopError::BadRequest(
            "Model download URL must be a valid HTTPS URL with no control characters or spaces"
                .to_string(),
        ));
    }
    if trimmed.contains('@') {
        return Err(DesktopError::BadRequest(
            "Model download URL must not embed userinfo credentials".to_string(),
        ));
    }
    let allowed = ALLOWED_MODEL_DOWNLOAD_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix));
    if !allowed {
        return Err(DesktopError::BadRequest(
            "Model download URL must point to an allowlisted HTTPS mirror (Pixelogy GitHub Releases or Hugging Face)"
                .to_string(),
        ));
    }
    let _ = extract_https_host_port(trimmed)?;
    Ok(trimmed.to_string())
}

/// Opt-in 1-click download and verified installation of a permissive ONNX model from an
/// allowlisted HTTPS mirror. Strictly blocked in `AirgappedLocalOnly` mode and requires both
/// a valid permissive SPDX manifest and a pinned expected SHA-256 digest before persisting.
/// Disables curl auto-redirects and manually resolves up to 5 HTTPS-only redirect hops,
/// re-validating every `Location` against the URL allowlist and public IP check, while
/// streaming stdout through a hard Rust `.take(MAX_ONNX_MODEL_BYTES + 1)` cap.
pub fn install_onnx_model_from_url_in(
    models_dir: &Path,
    raw_url: &str,
    manifest: &OnnxModelManifest,
    privacy_tier: crate::bridge::PrivacyTier,
) -> Result<InstalledOnnxModel, DesktopError> {
    if privacy_tier == crate::bridge::PrivacyTier::AirgappedLocalOnly {
        return Err(DesktopError::PrivacyBlocked {
            code: "PRIVACY_AIRGAPPED_BLOCKED".to_string(),
            message:
                "Air-Gapped mode blocks remote ONNX model downloads. Import a local .onnx file instead."
                    .to_string(),
        });
    }
    let mut current_url = validate_permissive_model_download_url(raw_url)?;
    let safe_id = sanitize_and_validate_model_id(&manifest.id)?;
    validate_byo_manifest_extra_policy(manifest)?;
    let _expected = manifest
        .expected_sha256
        .as_deref()
        .map(str::trim)
        .filter(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
        .ok_or_else(|| {
            DesktopError::BadRequest(
                "Remote ONNX model installation requires a pinned 64-hex expected_sha256 digest"
                    .to_string(),
            )
        })?;

    crate::bridge::reject_symlink_dir_chain(models_dir)?;
    create_dir_0700(models_dir)?;

    for hop in 0..=MAX_MODEL_REDIRECT_HOPS {
        current_url = validate_permissive_model_download_url(&current_url)?;
        resolve_and_verify_public_https_host(&current_url)?;

        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce)
            .map_err(|e| DesktopError::ToolError(format!("CSPRNG error: {e}")))?;
        let tag = bytes_to_hex(&nonce);
        let body_tmp = models_dir.join(format!(".dl-{safe_id}-{tag}.tmp"));
        let hdr_tmp = models_dir.join(format!(".dl-{safe_id}-{tag}.hdr"));
        // Pre-create 0600 header dump file so curl writes to an owner-only file.
        drop(open_file_0600_create_new(&hdr_tmp)?);

        let mut cmd = Command::new("curl");
        cmd.args([
            "-sS",
            "--proto",
            "=https",
            "--proto-redir",
            "=https",
            "--max-redirs",
            "0",
            "--max-time",
            "180",
            "--max-filesize",
            &MAX_ONNX_MODEL_BYTES.to_string(),
            "-D",
        ])
        .arg(&hdr_tmp)
        .arg(&current_url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
        #[cfg(target_os = "windows")]
        {
            use std::os::windows::process::CommandExt;
            cmd.creation_flags(0x0800_0000);
        }

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = fs::remove_file(&hdr_tmp);
                return Err(DesktopError::ToolError(format!(
                    "Failed to launch curl for model download: {e}"
                )));
            }
        };

        let stderr_handle = child.stderr.take().map(|err_pipe| {
            std::thread::spawn(move || {
                let mut err_buf = Vec::new();
                let _ = err_pipe.take(8192).read_to_end(&mut err_buf);
                String::from_utf8_lossy(&err_buf).trim().to_string()
            })
        });

        let stream_res = match child.stdout.take() {
            Some(stdout_pipe) => {
                stream_reader_bounded_to_file(stdout_pipe, &body_tmp, MAX_ONNX_MODEL_BYTES)
            }
            None => Err(DesktopError::ToolError(
                "Failed to capture curl stdout stream".to_string(),
            )),
        };

        if let Err(err) = stream_res {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            let _ = fs::remove_file(&body_tmp);
            let _ = fs::remove_file(&hdr_tmp);
            return Err(err);
        }

        let status = child.wait().map_err(|e| {
            let _ = fs::remove_file(&body_tmp);
            let _ = fs::remove_file(&hdr_tmp);
            DesktopError::ToolError(format!("Failed waiting for curl process: {e}"))
        })?;
        let stderr_text = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();

        let header_bytes =
            read_regular_file_bounded(&hdr_tmp, MAX_REDIRECT_HEADER_BYTES, "HTTP response headers")
                .unwrap_or_default();
        let _ = fs::remove_file(&hdr_tmp);
        let header_text = String::from_utf8_lossy(&header_bytes);
        let parsed_http = parse_http_status_and_location(&header_text);

        if let Some((code @ (301 | 302 | 303 | 307 | 308), location)) = parsed_http {
            let _ = fs::remove_file(&body_tmp);
            if hop >= MAX_MODEL_REDIRECT_HOPS {
                return Err(DesktopError::BadRequest(format!(
                    "Model download exceeded maximum redirect limit ({MAX_MODEL_REDIRECT_HOPS} hops)"
                )));
            }
            let next_loc = location.ok_or_else(|| {
                DesktopError::ToolError(format!(
                    "Model download received HTTP {code} redirect without Location header"
                ))
            })?;
            current_url = validate_permissive_model_download_url(&next_loc)?;
            continue;
        }

        if !status.success() {
            let _ = fs::remove_file(&body_tmp);
            return Err(DesktopError::ToolError(format!(
                "Model download failed: {}",
                stderr_text
            )));
        }

        if let Some((code, _)) = parsed_http {
            if !(200..300).contains(&code) {
                let _ = fs::remove_file(&body_tmp);
                return Err(DesktopError::ToolError(format!(
                    "Model download failed with HTTP status {code}"
                )));
            }
        }

        let result = install_onnx_model_from_file_in(models_dir, &body_tmp, manifest);
        let _ = fs::remove_file(&body_tmp);
        return result;
    }

    Err(DesktopError::BadRequest(format!(
        "Model download exceeded maximum redirect limit ({MAX_MODEL_REDIRECT_HOPS} hops)"
    )))
}

/// Remove an installed ONNX model and its sidecar manifest from `models_dir`.
pub fn remove_onnx_model_in(models_dir: &Path, model_id: &str) -> Result<bool, DesktopError> {
    let safe_id = sanitize_and_validate_model_id(model_id)?;
    let onnx_path = model_onnx_path(models_dir, &safe_id);
    let manifest_path = model_manifest_path(models_dir, &safe_id);

    let mut removed = false;
    if onnx_path.exists() {
        fs::remove_file(&onnx_path)?;
        removed = true;
    }
    if manifest_path.exists() {
        fs::remove_file(&manifest_path)?;
        removed = true;
    }
    Ok(removed)
}

/// Load a verified ONNX model from `models_dir`, re-verify its SPDX license & SHA-256 digest
/// (including optional caller-pinned `expected_sha256`), and execute StarDist 2D or micro-SAM
/// segmentation through `pixelogy_engine::onnx`.
pub fn run_onnx_segmentation_in(
    models_dir: &Path,
    request: &OnnxSegmentationRequest,
) -> Result<OnnxSegmentationResponse, DesktopError> {
    let safe_id = sanitize_and_validate_model_id(&request.model_id)?;

    if request.target_height.is_some() || request.target_width.is_some() {
        let target_h = request.target_height.unwrap_or(request.shape[2]);
        let target_w = request.target_width.unwrap_or(request.shape[3]);
        validate_target_dimensions(target_h, target_w)?;
    }

    let onnx_path = model_onnx_path(models_dir, &safe_id);
    let manifest_path = model_manifest_path(models_dir, &safe_id);

    let manifest_bytes =
        read_regular_file_bounded(&manifest_path, MAX_ONNX_MANIFEST_BYTES, "ONNX manifest")
            .map_err(|err| match err {
                DesktopError::NotFound(_) => DesktopError::NotFound(format!(
                    "Installed ONNX model '{safe_id}' not found in {}",
                    models_dir.display()
                )),
                other => other,
            })?;
    let manifest_raw = String::from_utf8(manifest_bytes).map_err(|e| {
        DesktopError::BadRequest(format!("Installed ONNX manifest is not valid UTF-8: {e}"))
    })?;
    let manifest: OnnxModelManifest = serde_json::from_str(&manifest_raw)?;
    if manifest.id != safe_id {
        return Err(DesktopError::BadRequest(format!(
            "Manifest ID '{}' does not match requested model ID '{safe_id}'",
            manifest.id
        )));
    }
    validate_byo_manifest_extra_policy(&manifest)?;

    let model_bytes =
        read_regular_file_bounded(&onnx_path, MAX_ONNX_MODEL_BYTES, "Installed ONNX model")
            .map_err(|err| match err {
                DesktopError::NotFound(_) => DesktopError::NotFound(format!(
                    "Installed ONNX model '{safe_id}' not found in {}",
                    models_dir.display()
                )),
                other => other,
            })?;

    // If the caller pinned an expected SHA-256 digest, verify it in constant time against the
    // exact in-memory model bytes BEFORE invoking `tract-onnx`.
    if let Some(ref raw_expected) = request.expected_sha256 {
        let normalized_pin = raw_expected.trim().to_ascii_lowercase();
        if normalized_pin.len() != 64 || !normalized_pin.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Err(DesktopError::BadRequest(
                "Invalid expected_sha256 pin: must be a 64-character hexadecimal SHA-256 digest"
                    .to_string(),
            ));
        }
        let actual_sha = hash_bytes_sha256(&model_bytes);
        if !constant_time_eq_bytes(actual_sha.as_bytes(), normalized_pin.as_bytes()) {
            return Err(DesktopError::BadRequest(format!(
                "ONNX SHA-256 pin mismatch for '{safe_id}': expected {normalized_pin}, got {actual_sha}"
            )));
        }
    }

    if request.task == OnnxSegmentationTask::MicroSamMask {
        let target_h = request.target_height.unwrap_or(request.shape[2]);
        let target_w = request.target_width.unwrap_or(request.shape[3]);
        validate_target_dimensions(target_h, target_w)?;
    }

    let params = OnnxSegmentationParams {
        target_height: request.target_height,
        target_width: request.target_width,
        stardist: request.stardist_params.clone(),
        microsam: request.microsam_params.clone(),
        instanseg: request.instanseg_params.clone(),
        spotiflow: request.spotiflow_params.clone(),
        boundary_watershed: request.boundary_watershed_params.clone(),
    };

    let output = run_onnx_segmentation_from_bytes(
        &model_bytes,
        &manifest,
        request.task,
        &request.input_nchw,
        request.shape,
        &params,
    )?;

    Ok(OnnxSegmentationResponse {
        runtime: "tract-onnx".to_string(),
        task: output.task,
        verified: output.verified,
        width: output.width,
        height: output.height,
        object_count: output.object_count,
        labels: output.label_map,
        spots: output.spots,
        restored_plane: output.restored_plane,
        restored_snr_delta_db: output.restored_snr_delta_db,
        stardist: output.stardist,
        microsam: output.microsam,
        instanseg: output.instanseg,
        boundary_watershed: output.boundary_watershed,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use pixelogy_engine::onnx::MicroSamPointPrompt;
    use pixelogy_engine::provenance::hash_bytes_sha256;

    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            } else {
                out.push(byte | 0x80);
            }
        }
    }

    fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(out, ((field as u64) << 3) | (wire as u64));
    }

    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(out, field, 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }

    fn pb_str(out: &mut Vec<u8>, field: u32, s: &str) {
        pb_bytes(out, field, s.as_bytes());
    }

    fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(out, field, 0);
        pb_varint(out, v as u64);
    }

    fn make_value_info_f32(name: &str, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dim_msg = Vec::new();
            pb_int64(&mut dim_msg, 1, d);
            pb_bytes(&mut shape, 1, &dim_msg);
        }
        let mut tensor_type = Vec::new();
        pb_int64(&mut tensor_type, 1, 1); // FLOAT
        pb_bytes(&mut tensor_type, 2, &shape);

        let mut type_proto = Vec::new();
        pb_bytes(&mut type_proto, 1, &tensor_type);

        let mut vi = Vec::new();
        pb_str(&mut vi, 1, name);
        pb_bytes(&mut vi, 2, &type_proto);
        vi
    }

    /// Minimal valid ONNX opset-13 identity graph: `output = Identity(input)` for `[1, 1, 8, 8]`.
    fn build_minimal_microsam_identity_onnx() -> Vec<u8> {
        let mut node = Vec::new();
        pb_str(&mut node, 1, "input");
        pb_str(&mut node, 2, "logits");
        pb_str(&mut node, 4, "Identity");

        let mut graph = Vec::new();
        pb_bytes(&mut graph, 1, &node);
        pb_str(&mut graph, 2, "microsam_identity_test");
        pb_bytes(&mut graph, 11, &make_value_info_f32("input", &[1, 1, 8, 8]));
        pb_bytes(
            &mut graph,
            12,
            &make_value_info_f32("logits", &[1, 1, 8, 8]),
        );

        let mut opset = Vec::new();
        pb_str(&mut opset, 1, "");
        pb_int64(&mut opset, 2, 13);

        let mut model = Vec::new();
        pb_int64(&mut model, 1, 7); // ir_version
        pb_bytes(&mut model, 7, &graph);
        pb_bytes(&mut model, 8, &opset);
        model
    }

    fn temp_models_dir(tag: &str) -> PathBuf {
        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce).expect("csprng");
        let dir = std::env::temp_dir().join(format!(
            "pixelogy-models-test-{tag}-{}-{}",
            std::process::id(),
            pixelogy_engine::provenance::bytes_to_hex(&nonce)
        ));
        fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn rejects_path_traversal_and_unsafe_model_ids() {
        for bad in [
            "",
            ".",
            "..",
            "../evil",
            "foo/bar",
            "foo\\bar",
            ".hidden",
            "a..b",
            "bad id with space",
            "id:colon",
        ] {
            assert!(
                sanitize_and_validate_model_id(bad).is_err(),
                "expected '{bad}' to be rejected"
            );
        }
        assert_eq!(
            sanitize_and_validate_model_id("microsam-vit-b_v1.0").unwrap(),
            "microsam-vit-b_v1.0"
        );
    }

    #[test]
    fn install_list_execute_tamper_reject_and_remove_lifecycle() {
        let base = temp_models_dir("lifecycle");
        let models_dir = base.join("models");
        let src_file = base.join("source.onnx");

        let onnx_bytes = build_minimal_microsam_identity_onnx();
        fs::write(&src_file, &onnx_bytes).expect("write source onnx");
        let sha = hash_bytes_sha256(&onnx_bytes);

        let good_manifest = OnnxModelManifest {
            id: "microsam-synthetic-test".to_string(),
            name: "Synthetic micro-SAM Test".to_string(),
            version: "1.0.0".to_string(),
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            expected_sha256: Some(sha.clone()),
            size_mb: 0.01,
            tasks: vec!["cell_segmentation_interactive".to_string()],
            training_datasets: vec!["Synthetic CC0".to_string()],
            citation: "Pixelogy Test".to_string(),
            source_url: "https://example.org/microsam.onnx".to_string(),
            notes: None,
        };

        // 1. Reject bad SHA-256 before writing anything.
        let mut bad_hash_manifest = good_manifest.clone();
        bad_hash_manifest.expected_sha256 = Some("0".repeat(64));
        assert!(
            install_onnx_model_from_file_in(&models_dir, &src_file, &bad_hash_manifest).is_err()
        );
        assert!(list_installed_onnx_models_in(&models_dir)
            .unwrap()
            .is_empty());

        // 2. Reject GPL/CC-BY-NC/TissueNet manifest before writing anything.
        let mut forbidden_manifest = good_manifest.clone();
        forbidden_manifest.training_datasets = vec!["TissueNet v1.1".to_string()];
        assert!(
            install_onnx_model_from_file_in(&models_dir, &src_file, &forbidden_manifest).is_err()
        );

        // 3. Install valid model cleanly.
        let installed =
            install_onnx_model_from_file_in(&models_dir, &src_file, &good_manifest).unwrap();
        assert_eq!(installed.id, "microsam-synthetic-test");
        assert_eq!(installed.byte_len, onnx_bytes.len() as u64);
        assert!(installed.license_valid);

        let listed = list_installed_onnx_models_in(&models_dir).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "microsam-synthetic-test");

        // 4. Execute live inference through `tract-onnx` via `run_onnx_segmentation_in`.
        let mut input = vec![-2.0f32; 64];
        for y in 2..6 {
            for x in 2..6 {
                input[y * 8 + x] = 3.0;
            }
        }
        let resp = run_onnx_segmentation_in(
            &models_dir,
            &OnnxSegmentationRequest {
                model_id: "microsam-synthetic-test".to_string(),
                task: OnnxSegmentationTask::MicroSamMask,
                input_nchw: input.clone(),
                shape: [1, 1, 8, 8],
                expected_sha256: Some(sha.clone()),
                target_height: Some(16),
                target_width: Some(16),
                stardist_params: None,
                microsam_params: Some(MicroSamParams {
                    points: vec![MicroSamPointPrompt {
                        x: 7.5,
                        y: 7.5,
                        positive: true,
                    }],
                    ..MicroSamParams::default()
                }),
                instanseg_params: None,
                spotiflow_params: None,
                boundary_watershed_params: None,
            },
        )
        .unwrap();
        assert_eq!(resp.runtime, "tract-onnx");
        assert_eq!(resp.verified.sha256, sha);
        assert_eq!(resp.object_count, 1);
        assert_eq!(resp.width, 16);
        assert_eq!(resp.height, 16);
        assert!(resp.microsam.as_ref().unwrap().area_px >= 48);
        assert_eq!(installed.provenance_kind, BYO_PROVENANCE_KIND);
        assert!(installed.user_attested_manifest);
        assert!(installed
            .manifest
            .notes
            .as_deref()
            .unwrap_or("")
            .contains(BYO_ONNX_DISCLOSURE));

        // 4a. Execute ImageToImage2d restoration task cleanly on the same verified identity graph.
        let i2i_resp = run_onnx_segmentation_in(
            &models_dir,
            &OnnxSegmentationRequest {
                model_id: "microsam-synthetic-test".to_string(),
                task: OnnxSegmentationTask::ImageToImage2d,
                input_nchw: input.clone(),
                shape: [1, 1, 8, 8],
                expected_sha256: Some(sha.clone()),
                target_height: None,
                target_width: None,
                stardist_params: None,
                microsam_params: None,
                instanseg_params: None,
                spotiflow_params: None,
                boundary_watershed_params: None,
            },
        )
        .unwrap();
        assert_eq!(i2i_resp.task, OnnxSegmentationTask::ImageToImage2d);
        assert!(i2i_resp.labels.is_empty());
        assert_eq!(i2i_resp.restored_plane.as_ref().unwrap().len(), 64);
        assert!(i2i_resp.restored_snr_delta_db.unwrap().abs() < 1e-6);

        // 4b. Mismatched caller expected_sha256 pin MUST refuse execution even when disk matches manifest!
        let bad_pin = run_onnx_segmentation_in(
            &models_dir,
            &OnnxSegmentationRequest {
                model_id: "microsam-synthetic-test".to_string(),
                task: OnnxSegmentationTask::MicroSamMask,
                input_nchw: input.clone(),
                shape: [1, 1, 8, 8],
                expected_sha256: Some("f".repeat(64)),
                target_height: Some(16),
                target_width: Some(16),
                stardist_params: None,
                microsam_params: None,
                instanseg_params: None,
                spotiflow_params: None,
                boundary_watershed_params: None,
            },
        );
        assert!(matches!(bad_pin, Err(DesktopError::BadRequest(_))));

        // 4c. Oversized target_height * target_width (> 64M pixels) MUST refuse cleanly before OOM!
        let oom_target = run_onnx_segmentation_in(
            &models_dir,
            &OnnxSegmentationRequest {
                model_id: "microsam-synthetic-test".to_string(),
                task: OnnxSegmentationTask::MicroSamMask,
                input_nchw: input.clone(),
                shape: [1, 1, 8, 8],
                expected_sha256: Some(sha.clone()),
                target_height: Some(10_000),
                target_width: Some(10_000),
                stardist_params: None,
                microsam_params: None,
                instanseg_params: None,
                spotiflow_params: None,
                boundary_watershed_params: None,
            },
        );
        assert!(matches!(oom_target, Err(DesktopError::BadRequest(_))));

        // 5. Tamper with installed `.onnx` on disk -> execution MUST refuse!
        let mut tampered = onnx_bytes.clone();
        tampered[0] ^= 0xff;
        fs::write(
            model_onnx_path(&models_dir, "microsam-synthetic-test"),
            tampered,
        )
        .unwrap();
        assert!(run_onnx_segmentation_in(
            &models_dir,
            &OnnxSegmentationRequest {
                model_id: "microsam-synthetic-test".to_string(),
                task: OnnxSegmentationTask::MicroSamMask,
                input_nchw: input,
                shape: [1, 1, 8, 8],
                expected_sha256: None,
                target_height: Some(16),
                target_width: Some(16),
                stardist_params: None,
                microsam_params: None,
                instanseg_params: None,
                spotiflow_params: None,
                boundary_watershed_params: None,
            },
        )
        .is_err());

        // 6. Remove cleanly.
        assert!(remove_onnx_model_in(&models_dir, "microsam-synthetic-test").unwrap());
        assert!(!remove_onnx_model_in(&models_dir, "microsam-synthetic-test").unwrap());
        assert!(list_installed_onnx_models_in(&models_dir)
            .unwrap()
            .is_empty());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn stardist_2d_serde_wire_compat_and_byo_policy_gates() {
        // Wire compatibility across all 6 Tier A tasks + legacy aliases.
        for (task, canonical, alias) in [
            (
                OnnxSegmentationTask::StarDist2d,
                "\"stardist_2d\"",
                "\"stardist2d\"",
            ),
            (
                OnnxSegmentationTask::MicroSamMask,
                "\"microsam\"",
                "\"microsam_mask\"",
            ),
            (
                OnnxSegmentationTask::InstanSeg2d,
                "\"instanseg_2d\"",
                "\"instanseg2d\"",
            ),
            (
                OnnxSegmentationTask::Spotiflow2d,
                "\"spotiflow_2d\"",
                "\"spotiflow2d\"",
            ),
            (
                OnnxSegmentationTask::ImageToImage2d,
                "\"image_to_image_2d\"",
                "\"careamics_2d\"",
            ),
            (
                OnnxSegmentationTask::BoundaryWatershed2d,
                "\"boundary_watershed_2d\"",
                "\"panseg_2d\"",
            ),
        ] {
            assert_eq!(serde_json::to_string(&task).unwrap(), canonical);
            assert_eq!(
                serde_json::from_str::<OnnxSegmentationTask>(canonical).unwrap(),
                task
            );
            assert_eq!(
                serde_json::from_str::<OnnxSegmentationTask>(alias).unwrap(),
                task
            );
        }

        let base = temp_models_dir("byo_policy");
        let models_dir = base.join("models");
        let src_file = base.join("source.onnx");
        let onnx_bytes = build_minimal_microsam_identity_onnx();
        fs::write(&src_file, &onnx_bytes).unwrap();
        let sha = hash_bytes_sha256(&onnx_bytes);

        // Hardened firewall blocks restricted datasets, weights, and non-commercial / RUO licenses.
        for (license, datasets) in [
            ("MIT", vec!["MoNuSeg2018".to_string()]),
            ("MIT", vec!["TissueNet1.0".to_string()]),
            ("MIT", vec!["LIVECell2021".to_string()]),
            ("MIT", vec!["PanNuke2020".to_string()]),
            ("MIT", vec!["DeepCell Mesmer".to_string()]),
            ("MIT", vec!["DynamicNuclearNet".to_string()]),
            ("MIT", vec!["Cellpose cyto3".to_string()]),
            ("MIT", vec!["EmbedSeg 2D".to_string()]),
            ("MIT", vec!["NeurIPS-CellSeg 2022".to_string()]),
            ("MIT", vec!["neurips_cellseg".to_string()]),
            ("MIT", vec!["NeurIPS CellSeg".to_string()]),
            ("MIT", vec!["Laminar-B".to_string()]),
            ("CC BY-NC 4.0", vec!["Synthetic CC0".to_string()]),
            ("CC-BY-NC-ND 4.0", vec!["Synthetic CC0".to_string()]),
            ("CC BY-NC-ND 4.0", vec!["Synthetic CC0".to_string()]),
            ("Research-Use-Only", vec!["Synthetic CC0".to_string()]),
            ("Research use only", vec!["Synthetic CC0".to_string()]),
            ("GPLv3", vec!["Synthetic CC0".to_string()]),
        ] {
            let manifest = OnnxModelManifest {
                id: "blocked-byo-test".to_string(),
                name: "Blocked Test".to_string(),
                version: "1.0.0".to_string(),
                license: license.to_string(),
                spdx_id: "MIT".to_string(),
                commercial_safe: true,
                expected_sha256: Some(sha.clone()),
                size_mb: 0.01,
                tasks: vec!["nuclei_segmentation_fluo".to_string()],
                training_datasets: datasets.clone(),
                citation: "Test".to_string(),
                source_url: "https://example.org/model.onnx".to_string(),
                notes: None,
            };
            assert!(
                install_onnx_model_from_file_in(&models_dir, &src_file, &manifest).is_err(),
                "expected license={license} datasets={datasets:?} to be rejected"
            );
        }

        // Placeholder fake catalog SHA-256 rejected explicitly
        let placeholder_manifest = OnnxModelManifest {
            id: "placeholder-sha-test".to_string(),
            name: "Placeholder".to_string(),
            version: "1.0.0".to_string(),
            license: "MIT".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            expected_sha256: Some(SYNTHETIC_PLACEHOLDER_SHA256S[0].to_string()),
            size_mb: 0.01,
            tasks: vec!["nuclei_segmentation_fluo".to_string()],
            training_datasets: vec!["Synthetic CC0".to_string()],
            citation: "Test".to_string(),
            source_url: "https://example.org/model.onnx".to_string(),
            notes: None,
        };
        assert!(
            install_onnx_model_from_file_in(&models_dir, &src_file, &placeholder_manifest).is_err()
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn runtime_registry_inspects_tier_a_and_opt_in_tier_b_sha256_gate() {
        let base = temp_models_dir("runtimes");
        let runtimes_dir = base.join("runtimes");
        fs::create_dir_all(&runtimes_dir).unwrap();

        // 1. Empty runtimes dir -> tract_onnx_cpu available, ort_dynamic_gpu not installed.
        let r0 = list_onnx_runtimes_in(&runtimes_dir).unwrap();
        assert_eq!(r0.len(), 2);
        assert_eq!(r0[0].id, "tract_onnx_cpu");
        assert!(r0[0].available);
        assert!(r0[0].supported_tasks.contains(&"instanseg_2d".to_string()));
        assert!(r0[0].supported_tasks.contains(&"spotiflow_2d".to_string()));
        assert!(r0[0]
            .supported_tasks
            .contains(&"image_to_image_2d".to_string()));
        assert!(r0[0]
            .supported_tasks
            .contains(&"boundary_watershed_2d".to_string()));
        assert_eq!(r0[1].id, "ort_dynamic_gpu");
        assert!(!r0[1].available);
        assert!(r0[1].library_path.is_none());

        // 2. Drop platform library without .sha256 sidecar -> detected but fail-closed.
        let lib_name = platform_ort_library_candidates()[0];
        let lib_path = runtimes_dir.join(lib_name);
        let dummy_lib = b"synthetic-ort-shared-lib-payload";
        fs::write(&lib_path, dummy_lib).unwrap();
        let expected_sha = hash_bytes_sha256(dummy_lib);

        let r1 = list_onnx_runtimes_in(&runtimes_dir).unwrap();
        assert!(!r1[1].available);
        assert_eq!(r1[1].sha256_verified, Some(false));
        assert_eq!(r1[1].library_sha256.as_deref(), Some(expected_sha.as_str()));

        // 3. Add matching .sha256 sidecar -> SHA-256 verified for staging (native dynamic GPU execution planned)!
        let sidecar = runtimes_dir.join(format!("{lib_name}.sha256"));
        fs::write(&sidecar, format!("{expected_sha}  {lib_name}\n")).unwrap();
        let r2 = list_onnx_runtimes_in(&runtimes_dir).unwrap();
        assert!(!r2[1].available);
        assert_eq!(r2[1].sha256_verified, Some(true));
        assert!(r2[1].notes.contains("planned"));
        assert!(!r2[1].supported_tasks.contains(&"sam2_hvit_t".to_string()));
        assert!(!r2[1]
            .supported_tasks
            .contains(&"cellseg3d_wnet3d".to_string()));
        assert!(!r2[1].execution_providers.is_empty());

        // 4. Tamper with library -> SHA-256 mismatch blocks runtime!
        fs::write(&lib_path, b"tampered-ort-shared-lib-payload").unwrap();
        let r3 = list_onnx_runtimes_in(&runtimes_dir).unwrap();
        assert!(!r3[1].available);
        assert_eq!(r3[1].sha256_verified, Some(false));

        // 5. Reject symlinked library or group/world-writable permissions on Unix
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::write(&lib_path, dummy_lib).unwrap();
            fs::set_permissions(&lib_path, fs::Permissions::from_mode(0o666)).unwrap();
            let r_perm = list_onnx_runtimes_in(&runtimes_dir).unwrap();
            assert_eq!(r_perm[1].sha256_verified, Some(false));
            assert!(r_perm[1].notes.contains("Insecure permissions"));

            fs::remove_file(&lib_path).unwrap();
            let real_outside = base.join("outside.dylib");
            fs::write(&real_outside, dummy_lib).unwrap();
            std::os::unix::fs::symlink(&real_outside, &lib_path).unwrap();
            let r_sym = list_onnx_runtimes_in(&runtimes_dir).unwrap();
            assert_eq!(r_sym[1].sha256_verified, Some(false));
            assert!(r_sym[1].notes.contains("symlinked"));
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn remote_model_installer_enforces_https_allowlist_sha_pin_and_airgap() {
        let base =
            std::env::temp_dir().join(format!("pixelogy_remote_model_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        assert!(validate_permissive_model_download_url(
            "https://github.com/jameshyojaelee/Pixelogy/releases/download/v0.2.2/instanseg.onnx"
        )
        .is_ok());
        assert!(validate_permissive_model_download_url(
            "https://huggingface.co/instanseg/instanseg-brightfield/resolve/main/model.onnx"
        )
        .is_ok());
        // Reject HTTP, untrusted hosts, embedded credentials, and spaces
        assert!(
            validate_permissive_model_download_url("http://huggingface.co/model.onnx").is_err()
        );
        assert!(
            validate_permissive_model_download_url("https://evil.example.com/model.onnx").is_err()
        );
        assert!(
            validate_permissive_model_download_url("https://user@huggingface.co/model.onnx")
                .is_err()
        );

        let manifest = OnnxModelManifest {
            id: "instanseg-brightfield-test".to_string(),
            name: "InstanSeg 2D Brightfield".to_string(),
            version: "1.0.0".to_string(),
            license: "Apache-2.0".to_string(),
            spdx_id: "Apache-2.0".to_string(),
            commercial_safe: true,
            expected_sha256: Some("a".repeat(64)),
            size_mb: 15.0,
            tasks: vec!["instanseg_2d".to_string()],
            training_datasets: vec!["public_cc0".to_string()],
            citation: "InstanSeg".to_string(),
            source_url: "https://huggingface.co/instanseg".to_string(),
            notes: None,
        };

        // Air-gapped mode MUST hard-block remote downloads
        let blocked = install_onnx_model_from_url_in(
            &base,
            "https://huggingface.co/instanseg/model.onnx",
            &manifest,
            crate::bridge::PrivacyTier::AirgappedLocalOnly,
        );
        assert!(matches!(blocked, Err(DesktopError::PrivacyBlocked { .. })));

        // Missing SHA-256 pin MUST refuse even in open local mode
        let mut unpinned = manifest.clone();
        unpinned.expected_sha256 = None;
        let err_unpinned = install_onnx_model_from_url_in(
            &base,
            "https://huggingface.co/instanseg/model.onnx",
            &unpinned,
            crate::bridge::PrivacyTier::OpenLocalDefault,
        );
        assert!(matches!(err_unpinned, Err(DesktopError::BadRequest(_))));

        // D4B-03: non-public IPs (loopback, private, link-local, CGNAT, ULA, IPv4-mapped) rejected
        assert!(is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            127, 0, 0, 1
        ))));
        assert!(is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            10, 0, 0, 1
        ))));
        assert!(is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            192, 168, 1, 10
        ))));
        assert!(is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            169, 254, 169, 254
        ))));
        assert!(is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            100, 64, 0, 1
        ))));
        assert!(is_disallowed_download_ip(IpAddr::V6(Ipv6Addr::LOCALHOST)));
        assert!(!is_disallowed_download_ip(IpAddr::V4(Ipv4Addr::new(
            140, 82, 112, 4
        ))));

        // D4B-03: redirect header parser extracts status + Location cleanly
        let (code, loc) = parse_http_status_and_location(
            "HTTP/2 302\r\nlocation: https://objects.githubusercontent.com/model.onnx\r\n\r\n",
        )
        .unwrap();
        assert_eq!(code, 302);
        assert_eq!(
            loc.as_deref(),
            Some("https://objects.githubusercontent.com/model.onnx")
        );

        // D4B-03: streaming reader hard byte-cap aborts and deletes partial temp file
        let capped_dest = base.join("capped.tmp");
        let oversized = vec![0x42u8; 1025];
        let cap_err =
            stream_reader_bounded_to_file(std::io::Cursor::new(oversized), &capped_dest, 1024);
        assert!(matches!(cap_err, Err(DesktopError::BadRequest(_))));
        assert!(!capped_dest.exists());

        // D4B-07: install_onnx_model_from_file_in redacts computed SHA-256 on mismatch & rejects symlinks
        let local_secret = base.join("secret.bin");
        let secret_payload = b"sensitive-local-file-contents";
        fs::write(&local_secret, secret_payload).unwrap();
        let actual_secret_hash = hash_bytes_sha256(secret_payload);
        let mismatch_err = install_onnx_model_from_file_in(&base, &local_secret, &manifest)
            .expect_err("expected SHA-256 mismatch");
        let mismatch_msg = mismatch_err.to_string();
        assert!(mismatch_msg.contains("SHA-256 mismatch"));
        assert!(!mismatch_msg.contains(&actual_secret_hash));

        #[cfg(unix)]
        {
            let sym_src = base.join("sym-model.onnx");
            std::os::unix::fs::symlink(&local_secret, &sym_src).unwrap();
            let sym_err = read_regular_file_bounded(&sym_src, 1024, "ONNX model source")
                .expect_err("symlink must be rejected");
            assert!(sym_err.to_string().contains("symlink"));
        }

        let _ = fs::remove_dir_all(&base);
    }
}
