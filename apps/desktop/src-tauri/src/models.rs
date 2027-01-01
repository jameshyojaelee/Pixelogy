//! Local opt-in ONNX model manager (`~/.pixelogy/models/`) with strict safe model-ID
//! sanitization, mandatory SPDX + constant-time SHA-256 verification before install and
//! before every execution, atomic file persistence, and live `tract-onnx` inference.

use crate::bridge::default_pixelogy_dir;
use crate::error::DesktopError;
use flate2::read::GzDecoder;
use pixelogy_codecs::spatial_omics::{
    is_10x_feature_h5, is_spatialdata_zarr_dir, is_visium_cytassist_dir, load_10x_h5_bytes,
    load_h5ad_path, load_spatialdata_zarr_path, load_visium_cytassist_path, query_gene_expression,
    SpatialGeneVector, SpatialOmicsDataset,
};
use pixelogy_engine::objects3d::measure_objects_3d;
use pixelogy_engine::onnx::{
    blend_image_to_image_tiles_3d, decode_boundary_watershed_2d_with_interior,
    decode_nuclei_3d_boundary_offset, decode_sam2_prompt, decode_spotiflow_3d,
    estimate_snr_delta_db, is_safe_model_id, normalize_nchw_percentile, parse_bioimageio_rdf_yaml,
    plan_overlap_tiles_3d, run_onnx_f32_ncdhw, run_onnx_f32_nchw, run_onnx_segmentation_from_bytes,
    segment_3d_25d_ortho_stitch, stitch_tile_instances_3d,
    validate_bioimageio_relative_onnx_source, validate_model_manifest,
    verify_model_manifest_and_bytes, BioImageIoRdfSummary, BoundaryWatershed2DParams,
    BoundaryWatershed2DResult, ImageToImageTile3d, InstanSeg2DParams, InstanSeg2DResult,
    MicroSamMaskResult, MicroSamParams, Nuclei3dBoundaryOffsetParams, OnnxModelManifest,
    OnnxSegmentationParams, OnnxSegmentationTask, OnnxTensorOutput, OrthoStitchParams,
    Sam2MaskResult, Sam2PromptBox, Sam2PromptParams, Sam2PromptPoint, Spotiflow2DParams,
    Spotiflow3dParams, SpotiflowSpot, StarDist2DParams, StarDist2DResult, TileInstanceLabels3d,
    VerifiedModelDigest,
};
use pixelogy_engine::provenance::{bytes_to_hex, hash_bytes_sha256};
use pixelogy_engine::study::{
    load_study, save_study_atomic, summarize_study, verify_study_integrity, StudyBundle,
    StudyExportPayload, StudyIntegrityReport, StudyManifest, StudyMaskPayload, StudyMaskPixels,
    StudySummary, StudyTablePayload,
};
use pixelogy_ort::{
    probe_ort_runtime, verify_ort_runtime_in_dir, NamedInputTensor, OrtSessionPool,
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::{self, DirBuilder, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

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
/// `runtimes_dir`) with live dynamic execution via `pixelogy-ort` (CoreML / DirectML / CUDA / CPU).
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
        "gel_bands_2d".to_string(),
        "scratch_wound_2d".to_string(),
        "virtual_stain_2d".to_string(),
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

    let mut tier_b_tasks = tier_a_tasks;
    for extra in [
        "nuclei_25d_ortho_stitch",
        "nuclei_3d_boundary_offset",
        "spotiflow_3d",
        "image_to_image_3d",
        "sam2_interactive_prompt",
        "trackastra_link",
    ] {
        tier_b_tasks.push(extra.to_string());
    }

    let mut ort_library_path: Option<String> = None;
    let mut ort_sha256: Option<String> = None;
    let mut ort_verified: Option<bool> = None;
    let mut ort_available = false;
    let mut ort_notes = format!(
        "Opt-in external ONNX Runtime shared library not installed in {}. Falling back cleanly to built-in tract-onnx.",
        runtimes_dir.display()
    );

    if fs::symlink_metadata(runtimes_dir).is_ok() {
        match verify_owner_only_no_symlink(runtimes_dir, true, "ORT runtimes directory") {
            Err(err) => {
                ort_verified = Some(false);
                ort_notes = format!(
                    "Blocked external ONNX Runtime directory: {err}. Falling back to tract-onnx."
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
                                "Blocked external ONNX Runtime ({candidate_name}): {err}. Falling back to tract-onnx."
                            );
                        }
                        Ok(actual_sha) => {
                            ort_sha256 = Some(actual_sha.clone());
                            match read_expected_runtime_sha256(runtimes_dir, candidate_name) {
                                Err(err) => {
                                    ort_verified = Some(false);
                                    ort_notes = format!(
                                        "Blocked external ONNX Runtime ({candidate_name}): {err}. Falling back to tract-onnx."
                                    );
                                }
                                Ok(Some(expected_sha)) => {
                                    if constant_time_eq_bytes(
                                        actual_sha.as_bytes(),
                                        expected_sha.as_bytes(),
                                    ) {
                                        let probe = probe_ort_runtime(Some(runtimes_dir));
                                        ort_verified = Some(probe.verified);
                                        ort_available = probe.available && probe.verified;
                                        ort_notes = if ort_available {
                                            format!(
                                                "Verified ONNX Runtime ({candidate_name}) active via pixelogy-ort ({}).",
                                                probe.execution_providers.join(", ")
                                            )
                                        } else {
                                            probe.message
                                        };
                                    } else {
                                        ort_verified = Some(false);
                                        ort_notes = format!(
                                            "Blocked external ONNX Runtime ({candidate_name}): SHA-256 sidecar mismatch. Falling back to tract-onnx."
                                        );
                                    }
                                }
                                Ok(None) => {
                                    ort_verified = Some(false);
                                    ort_notes = format!(
                                        "Detected external ONNX Runtime ({candidate_name}) without .sha256 sidecar; add {candidate_name}.sha256 before dynamic loading."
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
        name: "ONNX Runtime (Dynamic GPU/CPU via pixelogy-ort)".to_string(),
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
        || trimmed.len() > 4096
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
    let (host, _) = extract_https_host_port(trimmed)?;
    let after_scheme = trimmed.strip_prefix("https://").unwrap_or_default();
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let allowed = ALLOWED_MODEL_DOWNLOAD_PREFIXES
        .iter()
        .any(|prefix| trimmed.starts_with(prefix))
        || (is_allowed_hf_cdn_host(&host)
            && after_scheme.len() > authority.len()
            && after_scheme.as_bytes()[authority.len()] == b'/');
    if !allowed {
        return Err(DesktopError::BadRequest(
            "Model download URL must point to an allowlisted HTTPS mirror (Pixelogy GitHub Releases or Hugging Face)"
                .to_string(),
        ));
    }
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

// ---------------------------------------------------------------------------
// Resumable Range Downloads, Live ORT Execution, SAM2, 3D Volumes, BioImage.IO,
// `.pixelogy-study`, and Spatial Omics Desktop Contracts
// ---------------------------------------------------------------------------

/// Tauri event name emitted during resumable model/runtime downloads.
pub const ONNX_DOWNLOAD_PROGRESS_EVENT: &str = "onnx-download-progress";

/// Allowlisted HTTPS prefixes for official Microsoft ONNX Runtime shared libraries.
const ALLOWED_ORT_RUNTIME_DOWNLOAD_PREFIXES: &[&str] = &[
    "https://github.com/microsoft/onnxruntime/releases/download/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
    "https://huggingface.co/jameshyojaelee/pixelogy-models/",
    "https://cdn-lfs.hf.co/",
    "https://cdn-lfs-us-1.hf.co/",
    "https://cas-bridge.xethub.hf.co/",
];

/// Structured Tauri progress event payload for `onnx-download-progress`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OnnxDownloadProgressEvent {
    pub download_id: String,
    pub model_id: String,
    pub phase: String,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    pub resumed: bool,
    pub cancelled: bool,
}

/// Thread-safe registry allowing the Web Studio UI to cancel in-flight resumable downloads.
#[derive(Debug, Default, Clone)]
pub struct DownloadCancelRegistry {
    flags: Arc<Mutex<HashMap<String, Arc<AtomicBool>>>>,
}

impl DownloadCancelRegistry {
    pub fn register(&self, download_id: &str) -> Arc<AtomicBool> {
        let flag = Arc::new(AtomicBool::new(false));
        if let Ok(mut guard) = self.flags.lock() {
            guard.insert(download_id.to_string(), flag.clone());
        }
        flag
    }

    pub fn cancel(&self, download_id: &str) -> bool {
        if let Ok(guard) = self.flags.lock() {
            if let Some(flag) = guard.get(download_id) {
                flag.store(true, Ordering::SeqCst);
                return true;
            }
        }
        false
    }

    pub fn finish(&self, download_id: &str) {
        if let Ok(mut guard) = self.flags.lock() {
            guard.remove(download_id);
        }
    }
}

/// Result returned by `install_ort_runtime`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OrtRuntimeInstallResponse {
    pub installed: bool,
    pub dylib_path: String,
    pub sidecar_path: String,
    pub sha256: String,
    pub byte_len: u64,
    pub execution_providers: Vec<String>,
}

/// Result returned by `encode_sam2_plane`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Sam2EncodeReply {
    pub embedding_handle: String,
    pub width: usize,
    pub height: usize,
    pub elapsed_ms: f64,
    pub execution_provider: String,
}

/// Result returned by `run_onnx_3d_volume`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Onnx3dVolumeResponse {
    pub runtime: String,
    pub execution_provider: String,
    pub task: String,
    pub verified: VerifiedModelDigest,
    pub depth: usize,
    pub height: usize,
    pub width: usize,
    pub voxel_size_um: [f64; 3],
    pub object_count: u32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub labels: Vec<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub objects_3d: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub spots_3d: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_volume: Option<Vec<f32>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub restored_snr_delta_db: Option<f64>,
}

/// Result returned by `import_bioimageio_package`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BioImageIoImportResponse {
    pub summary: BioImageIoRdfSummary,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_onnx_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_manifest_path: Option<String>,
}

/// Result returned by `open_pixelogy_study`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpenStudyResponse {
    pub dir_path: String,
    pub manifest: StudyManifest,
    pub summary: StudySummary,
    pub integrity: StudyIntegrityReport,
}

fn is_safe_dns_subdomain_prefix(prefix: &str) -> bool {
    !prefix.is_empty()
        && prefix.split('.').all(|label| {
            !label.is_empty()
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        })
}

fn is_allowed_hf_cdn_host(host: &str) -> bool {
    if host == "cdn-lfs.hf.co" || host == "cas-bridge.xethub.hf.co" {
        return true;
    }
    if let Some(mid) = host
        .strip_prefix("cdn-lfs-")
        .and_then(|s| s.strip_suffix(".hf.co"))
    {
        return !mid.is_empty()
            && mid
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    }
    if let Some(sub) = host.strip_suffix(".cdn.hf.co") {
        return is_safe_dns_subdomain_prefix(sub);
    }
    if let Some(sub) = host.strip_suffix(".xethub.hf.co") {
        return is_safe_dns_subdomain_prefix(sub);
    }
    false
}

fn validate_url_against_prefixes(
    raw_url: &str,
    prefixes: &[&str],
    label: &str,
) -> Result<String, DesktopError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty()
        || trimmed.len() > 4096
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
    {
        return Err(DesktopError::BadRequest(format!(
            "{label} URL must be a valid HTTPS URL with no spaces or control characters"
        )));
    }
    if trimmed.contains('@') {
        return Err(DesktopError::BadRequest(format!(
            "{label} URL must not embed userinfo credentials"
        )));
    }
    let (host, _) = extract_https_host_port(trimmed)?;
    let allows_hf_cdn = prefixes.iter().any(|p| p.contains(".hf.co/"));
    let after_scheme = trimmed.strip_prefix("https://").unwrap_or_default();
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let prefix_ok = prefixes.iter().any(|p| trimmed.starts_with(p))
        || (allows_hf_cdn
            && is_allowed_hf_cdn_host(&host)
            && after_scheme.len() > authority.len()
            && after_scheme.as_bytes()[authority.len()] == b'/');
    if !prefix_ok {
        return Err(DesktopError::BadRequest(format!(
            "{label} URL is not in the verified HTTPS allowlist"
        )));
    }
    Ok(trimmed.to_string())
}

pub(crate) fn resolve_redirect_url_against_prefixes(
    current_url: &str,
    location: &str,
    prefixes: &[&str],
) -> Result<String, DesktopError> {
    let loc = location.trim();
    if loc.is_empty() || loc.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'\\') {
        return Err(DesktopError::BadRequest(
            "Redirect Location header is empty or contains invalid characters".to_string(),
        ));
    }
    let candidate = if loc.starts_with('/') && !loc.starts_with("//") {
        let after = current_url
            .strip_prefix("https://")
            .ok_or_else(|| DesktopError::BadRequest("Current URL must use https://".to_string()))?;
        let authority = after.split(['/', '?', '#']).next().unwrap_or_default();
        if authority.is_empty() {
            return Err(DesktopError::BadRequest(
                "Current URL missing authority for relative redirect".to_string(),
            ));
        }
        format!("https://{authority}{loc}")
    } else {
        loc.to_string()
    };
    validate_url_against_prefixes(&candidate, prefixes, "Redirect")
}

/// Roll back any 3xx redirect body bytes written into `part_path` by `curl -C - -o part_path`
/// before continuing to the redirected CDN URL. Deletes `part_path` when `pre_len == 0` and
/// truncates back to `pre_len` when resuming an existing partial download.
pub(crate) fn rollback_part_file_after_redirect(
    part_path: &Path,
    pre_len: u64,
) -> Result<(), DesktopError> {
    match fs::symlink_metadata(part_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_file() {
                return Err(DesktopError::BadRequest(format!(
                    "Refusing symlink or non-regular partial download file '{}'",
                    part_path.display()
                )));
            }
            if pre_len == 0 {
                let _ = fs::remove_file(part_path);
            } else if meta.len() != pre_len {
                let file = OpenOptions::new().write(true).open(part_path)?;
                file.set_len(pre_len)?;
                file.sync_all()?;
            }
            Ok(())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(e) => Err(DesktopError::Io(e)),
    }
}

fn parse_content_length_from_headers(raw_headers: &str) -> Option<u64> {
    let mut len: Option<u64> = None;
    for line in raw_headers.lines() {
        if let Some((name, val)) = line.trim().split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                if let Ok(n) = val.trim().parse::<u64>() {
                    len = Some(n);
                }
            }
        }
    }
    len
}

/// Build the `curl` arguments used for resumable HTTP Range downloads (`-C -`) with strict HTTPS.
pub(crate) fn build_resumable_curl_args(
    hdr_path: &Path,
    part_path: &Path,
    url: &str,
    max_bytes: u64,
) -> Vec<String> {
    vec![
        "-sS".to_string(),
        "--proto".to_string(),
        "=https".to_string(),
        "--tlsv1.2".to_string(),
        "--proto-redir".to_string(),
        "=https".to_string(),
        "--max-redirs".to_string(),
        "0".to_string(),
        "--max-time".to_string(),
        "300".to_string(),
        "--max-filesize".to_string(),
        max_bytes.to_string(),
        "-C".to_string(),
        "-".to_string(),
        "-D".to_string(),
        hdr_path.to_string_lossy().to_string(),
        "-o".to_string(),
        part_path.to_string_lossy().to_string(),
        url.to_string(),
    ]
}

/// Resumable HTTPS download (`curl -C -`) with SSRF private-IP pre-resolution guard across every
/// redirect hop, progress callbacks, cancellation support, and hard byte ceiling.
#[allow(clippy::too_many_arguments)]
fn download_resumable_https_to_part(
    dest_dir: &Path,
    part_name: &str,
    download_id: &str,
    model_id: &str,
    raw_url: &str,
    allowed_prefixes: &[&str],
    max_bytes: u64,
    privacy_tier: crate::bridge::PrivacyTier,
    on_progress: Option<&(dyn Fn(OnnxDownloadProgressEvent) + Send + Sync)>,
    cancel_flag: Option<&AtomicBool>,
) -> Result<PathBuf, DesktopError> {
    if privacy_tier == crate::bridge::PrivacyTier::AirgappedLocalOnly {
        return Err(DesktopError::PrivacyBlocked {
            code: "PRIVACY_AIRGAPPED_BLOCKED".to_string(),
            message: "Air-Gapped mode blocks remote ONNX downloads. Import a local file instead."
                .to_string(),
        });
    }

    crate::bridge::reject_symlink_dir_chain(dest_dir)?;
    create_dir_0700(dest_dir)?;

    let part_path = dest_dir.join(part_name);
    if let Ok(meta) = fs::symlink_metadata(&part_path) {
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Err(DesktopError::BadRequest(format!(
                "Refusing symlink or non-regular partial download file '{}'",
                part_path.display()
            )));
        }
        if meta.len() > max_bytes {
            let _ = fs::remove_file(&part_path);
        }
    }

    let resumed = part_path.is_file()
        && fs::metadata(&part_path)
            .map(|m| m.len() > 0)
            .unwrap_or(false);

    if let Some(cb) = on_progress {
        cb(OnnxDownloadProgressEvent {
            download_id: download_id.to_string(),
            model_id: model_id.to_string(),
            phase: "started".to_string(),
            downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
            total_bytes: None,
            resumed,
            cancelled: false,
        });
    }

    let mut current_url = validate_url_against_prefixes(raw_url, allowed_prefixes, "Download")?;
    for hop in 0..=MAX_MODEL_REDIRECT_HOPS {
        if cancel_flag.is_some_and(|f| f.load(Ordering::SeqCst)) {
            if let Some(cb) = on_progress {
                cb(OnnxDownloadProgressEvent {
                    download_id: download_id.to_string(),
                    model_id: model_id.to_string(),
                    phase: "cancelled".to_string(),
                    downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
                    total_bytes: None,
                    resumed,
                    cancelled: true,
                });
            }
            return Err(DesktopError::ToolError(
                "DOWNLOAD_CANCELLED: Download cancelled by user".to_string(),
            ));
        }

        current_url = validate_url_against_prefixes(&current_url, allowed_prefixes, "Download")?;
        resolve_and_verify_public_https_host(&current_url)?;

        // Record pre-hop `.part` byte length so any 3xx redirect body written by curl can be
        // cleanly rolled back before continuing to the redirected CDN URL.
        let pre_len: u64 = match fs::symlink_metadata(&part_path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() || !meta.is_file() {
                    return Err(DesktopError::BadRequest(format!(
                        "Refusing symlink or non-regular partial download file '{}'",
                        part_path.display()
                    )));
                }
                meta.len()
            }
            Err(_) => 0,
        };

        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce)
            .map_err(|e| DesktopError::ToolError(format!("CSPRNG error: {e}")))?;
        let hdr_tmp = dest_dir.join(format!(".dl-hdr-{}.hdr", bytes_to_hex(&nonce)));
        drop(open_file_0600_create_new(&hdr_tmp)?);

        let args = build_resumable_curl_args(&hdr_tmp, &part_path, &current_url, max_bytes);
        let mut cmd = Command::new("curl");
        cmd.args(&args).stdout(Stdio::null()).stderr(Stdio::piped());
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
                    "Failed to launch curl for resumable download: {e}"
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

        let status = loop {
            if cancel_flag.is_some_and(|f| f.load(Ordering::SeqCst)) {
                let _ = child.kill();
                let _ = child.wait();
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                let _ = fs::remove_file(&hdr_tmp);
                if let Some(cb) = on_progress {
                    cb(OnnxDownloadProgressEvent {
                        download_id: download_id.to_string(),
                        model_id: model_id.to_string(),
                        phase: "cancelled".to_string(),
                        downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
                        total_bytes: None,
                        resumed,
                        cancelled: true,
                    });
                }
                return Err(DesktopError::ToolError(
                    "DOWNLOAD_CANCELLED: Download cancelled by user".to_string(),
                ));
            }
            if let Ok(meta) = fs::symlink_metadata(&part_path) {
                let cur_bytes = meta.len();
                if cur_bytes > max_bytes {
                    let _ = child.kill();
                    let _ = child.wait();
                    let _ = fs::remove_file(&hdr_tmp);
                    let _ = fs::remove_file(&part_path);
                    return Err(DesktopError::BadRequest(format!(
                        "Resumable download exceeded maximum cap of {max_bytes} bytes"
                    )));
                }
                if let Some(cb) = on_progress {
                    let total = fs::read_to_string(&hdr_tmp)
                        .ok()
                        .and_then(|h| parse_content_length_from_headers(&h));
                    cb(OnnxDownloadProgressEvent {
                        download_id: download_id.to_string(),
                        model_id: model_id.to_string(),
                        phase: "progress".to_string(),
                        downloaded_bytes: cur_bytes,
                        total_bytes: total,
                        resumed,
                        cancelled: false,
                    });
                }
            }
            match child.try_wait()? {
                Some(st) => break st,
                None => std::thread::sleep(std::time::Duration::from_millis(80)),
            }
        };

        let stderr_text = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let header_bytes =
            read_regular_file_bounded(&hdr_tmp, MAX_REDIRECT_HEADER_BYTES, "HTTP headers")
                .unwrap_or_default();
        let _ = fs::remove_file(&hdr_tmp);
        let header_text = String::from_utf8_lossy(&header_bytes);
        let parsed_http = parse_http_status_and_location(&header_text);

        if let Some((code @ (301 | 302 | 303 | 307 | 308), location)) = parsed_http {
            rollback_part_file_after_redirect(&part_path, pre_len)?;
            if hop >= MAX_MODEL_REDIRECT_HOPS {
                return Err(DesktopError::BadRequest(format!(
                    "Download exceeded maximum redirect limit ({MAX_MODEL_REDIRECT_HOPS} hops)"
                )));
            }
            let next_loc = location.ok_or_else(|| {
                DesktopError::ToolError(format!(
                    "Download received HTTP {code} redirect without Location header"
                ))
            })?;
            current_url =
                resolve_redirect_url_against_prefixes(&current_url, &next_loc, allowed_prefixes)?;
            continue;
        }

        if !status.success() {
            return Err(DesktopError::ToolError(format!(
                "Resumable download failed: {stderr_text}"
            )));
        }
        if let Some((code, _)) = parsed_http {
            if !(200..300).contains(&code) && code != 416 {
                return Err(DesktopError::ToolError(format!(
                    "Resumable download failed with HTTP status {code}"
                )));
            }
        }
        set_file_mode_0600(&part_path)?;
        return Ok(part_path);
    }

    Err(DesktopError::BadRequest(format!(
        "Download exceeded maximum redirect limit ({MAX_MODEL_REDIRECT_HOPS} hops)"
    )))
}

/// Resumable catalog model installer with mandatory constant-time SHA-256 + SPDX verification.
#[allow(clippy::too_many_arguments)]
pub fn install_catalog_model_in(
    models_dir: &Path,
    model_id: &str,
    url: &str,
    expected_sha256: &str,
    manifest_json: &str,
    privacy_tier: crate::bridge::PrivacyTier,
    on_progress: Option<&(dyn Fn(OnnxDownloadProgressEvent) + Send + Sync)>,
    cancel_flag: Option<&AtomicBool>,
) -> Result<InstalledOnnxModel, DesktopError> {
    let safe_id = sanitize_and_validate_model_id(model_id)?;
    let normalized_sha = expected_sha256.trim().to_ascii_lowercase();
    if normalized_sha.len() != 64 || !normalized_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DesktopError::BadRequest(
            "expected_sha256 must be a valid 64-character hexadecimal SHA-256 digest".to_string(),
        ));
    }

    let mut manifest: OnnxModelManifest = serde_json::from_str(manifest_json)?;
    manifest.id = safe_id.clone();
    manifest.expected_sha256 = Some(normalized_sha.clone());
    validate_byo_manifest_extra_policy(&manifest)?;
    let report = validate_model_manifest(&manifest);
    if !report.valid {
        return Err(DesktopError::BadRequest(format!(
            "Model manifest blocked by license/provenance gate: {}",
            report.reasons.join("; ")
        )));
    }

    let part_name = format!("{safe_id}.onnx.part");
    let part_path = download_resumable_https_to_part(
        models_dir,
        &part_name,
        &safe_id,
        &safe_id,
        url,
        ALLOWED_MODEL_DOWNLOAD_PREFIXES,
        MAX_ONNX_MODEL_BYTES,
        privacy_tier,
        on_progress,
        cancel_flag,
    )?;

    if let Some(cb) = on_progress {
        cb(OnnxDownloadProgressEvent {
            download_id: safe_id.clone(),
            model_id: safe_id.clone(),
            phase: "verifying".to_string(),
            downloaded_bytes: fs::metadata(&part_path).map(|m| m.len()).unwrap_or(0),
            total_bytes: fs::metadata(&part_path).map(|m| m.len()).ok(),
            resumed: false,
            cancelled: false,
        });
    }

    let installed = install_onnx_model_from_file_in(models_dir, &part_path, &manifest);
    let _ = fs::remove_file(&part_path);
    let installed = installed?;

    if let Some(cb) = on_progress {
        cb(OnnxDownloadProgressEvent {
            download_id: safe_id.clone(),
            model_id: safe_id,
            phase: "completed".to_string(),
            downloaded_bytes: installed.byte_len,
            total_bytes: Some(installed.byte_len),
            resumed: false,
            cancelled: false,
        });
    }
    Ok(installed)
}

/// Resumable installer for the opt-in Microsoft ONNX Runtime shared library in `~/.pixelogy/runtimes/`.
pub fn install_ort_runtime_in(
    runtimes_dir: &Path,
    url: &str,
    expected_sha256: &str,
    privacy_tier: crate::bridge::PrivacyTier,
    on_progress: Option<&(dyn Fn(OnnxDownloadProgressEvent) + Send + Sync)>,
    cancel_flag: Option<&AtomicBool>,
) -> Result<OrtRuntimeInstallResponse, DesktopError> {
    let normalized_sha = expected_sha256.trim().to_ascii_lowercase();
    if normalized_sha.len() != 64 || !normalized_sha.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(DesktopError::BadRequest(
            "expected_sha256 must be a valid 64-character hexadecimal SHA-256 digest".to_string(),
        ));
    }
    if normalized_sha.bytes().all(|b| b == b'0') || normalized_sha.bytes().all(|b| b == b'f') {
        return Err(DesktopError::BadRequest(
            "Refusing placeholder expected_sha256 digest for ONNX Runtime".to_string(),
        ));
    }

    let part_path = download_resumable_https_to_part(
        runtimes_dir,
        "ort-runtime.download.part",
        "ort-runtime",
        "ort_dynamic_gpu",
        url,
        ALLOWED_ORT_RUNTIME_DOWNLOAD_PREFIXES,
        MAX_ONNX_MODEL_BYTES,
        privacy_tier,
        on_progress,
        cancel_flag,
    )?;

    let actual_sha = stream_file_sha256(&part_path, MAX_ONNX_MODEL_BYTES, "ORT runtime download")?;
    if !constant_time_eq_bytes(actual_sha.as_bytes(), normalized_sha.as_bytes()) {
        let _ = fs::remove_file(&part_path);
        return Err(DesktopError::BadRequest(
            "ONNX Runtime download SHA-256 mismatch".to_string(),
        ));
    }

    let dylib_name = platform_ort_library_candidates()[0];
    let raw_bytes =
        read_regular_file_bounded(&part_path, MAX_ONNX_MODEL_BYTES, "ORT runtime download")?;
    let _ = fs::remove_file(&part_path);

    let lower_url = url.to_ascii_lowercase();
    let is_tgz = lower_url.ends_with(".tgz")
        || lower_url.ends_with(".tar.gz")
        || (raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b);
    let dylib_bytes = if lower_url.ends_with(".zip") {
        let mut archive = zip::ZipArchive::new(Cursor::new(&raw_bytes))
            .map_err(|e| DesktopError::BadRequest(format!("Invalid ONNX Runtime ZIP: {e}")))?;
        let mut extracted = None;
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .map_err(|e| DesktopError::ToolError(format!("ZIP read error: {e}")))?;
            let Some(enclosed) = entry.enclosed_name() else {
                continue;
            };
            if enclosed.file_name().and_then(|s| s.to_str()) == Some(dylib_name) {
                let mut buf = Vec::new();
                entry
                    .by_ref()
                    .take(MAX_ONNX_MODEL_BYTES.saturating_add(1))
                    .read_to_end(&mut buf)?;
                if buf.len() as u64 > MAX_ONNX_MODEL_BYTES {
                    return Err(DesktopError::BadRequest(
                        "Extracted ONNX Runtime library exceeds maximum size".to_string(),
                    ));
                }
                extracted = Some(buf);
                break;
            }
        }
        extracted.ok_or_else(|| {
            DesktopError::BadRequest(format!(
                "ONNX Runtime ZIP archive did not contain '{dylib_name}'"
            ))
        })?
    } else if is_tgz {
        extract_ort_dylib_from_tgz(&raw_bytes, MAX_ONNX_MODEL_BYTES)?
    } else {
        raw_bytes
    };

    let dylib_sha = hash_bytes_sha256(&dylib_bytes);
    let dylib_dest = runtimes_dir.join(dylib_name);
    let sidecar_dest = runtimes_dir.join(format!("{dylib_name}.sha256"));
    write_atomic_0600(&dylib_dest, &dylib_bytes)?;
    write_atomic_0600(
        &sidecar_dest,
        format!("{dylib_sha}  {dylib_name}\n").as_bytes(),
    )?;

    let verified = verify_ort_runtime_in_dir(runtimes_dir)
        .map_err(|e| DesktopError::ToolError(e.to_string()))?;

    Ok(OrtRuntimeInstallResponse {
        installed: true,
        dylib_path: verified.dylib_path.to_string_lossy().to_string(),
        sidecar_path: verified.sidecar_path.to_string_lossy().to_string(),
        sha256: verified.sha256,
        byte_len: verified.byte_len,
        execution_providers: pixelogy_ort::compiled_execution_providers(),
    })
}

fn parse_tar_octal_or_base256(field: &[u8]) -> Result<u64, DesktopError> {
    if field.is_empty() {
        return Ok(0);
    }
    if (field[0] & 0x80) != 0 {
        let mut val: u64 = u64::from(field[0] & 0x7f);
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .ok_or_else(|| DesktopError::BadRequest("TAR entry size overflow".to_string()))?
                | u64::from(b);
        }
        return Ok(val);
    }
    let s = std::str::from_utf8(field)
        .map_err(|_| DesktopError::BadRequest("Invalid UTF-8 in TAR octal field".to_string()))?;
    let trimmed = s.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8)
        .map_err(|_| DesktopError::BadRequest(format!("Invalid TAR octal number '{trimmed}'")))
}

fn tar_header_checksum_valid(hdr: &[u8; 512]) -> bool {
    let Ok(expected) = parse_tar_octal_or_base256(&hdr[148..156]) else {
        return false;
    };
    let mut sum: u64 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        if (148..156).contains(&i) {
            sum += u64::from(b' ');
        } else {
            sum += u64::from(b);
        }
    }
    sum == expected
}

fn tar_cstr(field: &[u8]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).to_string()
}

fn is_ort_shared_library_basename(basename: &str) -> bool {
    basename == "libonnxruntime.dylib"
        || (basename.starts_with("libonnxruntime.") && basename.ends_with(".dylib"))
        || basename == "libonnxruntime.so"
        || basename.starts_with("libonnxruntime.so.")
        || basename == "onnxruntime.dll"
}

fn is_safe_tar_entry_path(entry_path: &str) -> bool {
    if entry_path.is_empty()
        || entry_path.starts_with('/')
        || entry_path.contains('\\')
        || entry_path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    !entry_path.split('/').any(|seg| seg == "..")
}

/// Clean-room `#![forbid(unsafe_code)]` bounded POSIX/USTAR `.tgz`/`.tar.gz` extractor for
/// official ONNX Runtime shared libraries (`libonnxruntime.{dylib,so}*`).
pub(crate) fn extract_ort_dylib_from_tgz(
    tgz_bytes: &[u8],
    max_bytes: u64,
) -> Result<Vec<u8>, DesktopError> {
    let max_stream_bytes = max_bytes.saturating_mul(2).max(64 * 1024 * 1024);
    let mut dec = GzDecoder::new(Cursor::new(tgz_bytes)).take(max_stream_bytes.saturating_add(1));
    let mut hdr = [0u8; 512];
    let mut next_long_name: Option<String> = None;
    let mut saw_symlink_match = false;
    let mut zero_blocks = 0usize;

    loop {
        let mut read_so_far = 0usize;
        while read_so_far < 512 {
            let n = dec.read(&mut hdr[read_so_far..])?;
            if n == 0 {
                break;
            }
            read_so_far += n;
        }
        if read_so_far == 0 {
            break;
        }
        if read_so_far < 512 {
            return Err(DesktopError::BadRequest(
                "Truncated TAR header inside ONNX Runtime .tgz archive".to_string(),
            ));
        }
        if hdr.iter().all(|&b| b == 0) {
            zero_blocks += 1;
            if zero_blocks >= 2 {
                break;
            }
            continue;
        }
        zero_blocks = 0;

        if !tar_header_checksum_valid(&hdr) {
            return Err(DesktopError::BadRequest(
                "Invalid POSIX/USTAR TAR header checksum in ONNX Runtime .tgz archive".to_string(),
            ));
        }

        let size = parse_tar_octal_or_base256(&hdr[124..136])?;
        if size > max_bytes {
            return Err(DesktopError::BadRequest(format!(
                "TAR entry size ({size} bytes) exceeds maximum limit {max_bytes}"
            )));
        }
        let padded_size = size
            .checked_add(511)
            .map(|v| (v / 512) * 512)
            .ok_or_else(|| {
                DesktopError::BadRequest("TAR entry padded size overflow".to_string())
            })?;

        let typeflag = hdr[156];
        let name_part = tar_cstr(&hdr[0..100]);
        let prefix_part = tar_cstr(&hdr[345..500]);
        let raw_path = if let Some(long_name) = next_long_name.take() {
            long_name
        } else if !prefix_part.is_empty() {
            format!("{prefix_part}/{name_part}")
        } else {
            name_part
        };

        if typeflag == b'L' {
            if size > 16 * 1024 {
                return Err(DesktopError::BadRequest(
                    "TAR GNU LongName entry exceeds 16 KiB limit".to_string(),
                ));
            }
            let mut name_buf = vec![0u8; size as usize];
            dec.read_exact(&mut name_buf)?;
            let pad = padded_size - size;
            if pad > 0 {
                std::io::copy(&mut dec.by_ref().take(pad), &mut std::io::sink())?;
            }
            let end = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            next_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).to_string());
            continue;
        }
        if typeflag == b'x' || typeflag == b'g' {
            if size > 64 * 1024 {
                return Err(DesktopError::BadRequest(
                    "TAR PAX extended header exceeds 64 KiB limit".to_string(),
                ));
            }
            let mut pax_buf = vec![0u8; size as usize];
            dec.read_exact(&mut pax_buf)?;
            let pad = padded_size - size;
            if pad > 0 {
                std::io::copy(&mut dec.by_ref().take(pad), &mut std::io::sink())?;
            }
            if typeflag == b'x' {
                if let Ok(pax_text) = std::str::from_utf8(&pax_buf) {
                    for line in pax_text.lines() {
                        if let Some((_, rest)) = line.split_once(' ') {
                            if let Some(path_val) = rest.strip_prefix("path=") {
                                next_long_name = Some(path_val.to_string());
                            }
                        }
                    }
                }
            }
            continue;
        }

        let basename = raw_path.rsplit('/').next().unwrap_or("");
        if is_ort_shared_library_basename(basename) {
            if !is_safe_tar_entry_path(&raw_path) {
                return Err(DesktopError::BadRequest(format!(
                    "Refusing unsafe TAR entry path '{raw_path}' in ONNX Runtime .tgz archive"
                )));
            }
            if typeflag == b'1' || typeflag == b'2' {
                saw_symlink_match = true;
                if padded_size > 0 {
                    std::io::copy(&mut dec.by_ref().take(padded_size), &mut std::io::sink())?;
                }
                continue;
            }
            if typeflag == b'0' || typeflag == b'\0' {
                let mut out = Vec::with_capacity((size as usize).min(64 * 1024 * 1024));
                dec.by_ref().take(size).read_to_end(&mut out)?;
                if out.len() as u64 != size || out.len() as u64 > max_bytes {
                    return Err(DesktopError::BadRequest(
                        "Truncated or oversized ONNX Runtime shared library in .tgz archive"
                            .to_string(),
                    ));
                }
                return Ok(out);
            }
        }

        if padded_size > 0 {
            let skipped = std::io::copy(&mut dec.by_ref().take(padded_size), &mut std::io::sink())?;
            if skipped != padded_size {
                return Err(DesktopError::BadRequest(
                    "Truncated TAR entry payload in ONNX Runtime .tgz archive".to_string(),
                ));
            }
        }
    }

    if saw_symlink_match {
        return Err(DesktopError::BadRequest(
            "Refusing symlink/hardlink-only ONNX Runtime entry inside .tgz archive".to_string(),
        ));
    }
    Err(DesktopError::BadRequest(
        "ONNX Runtime .tgz archive did not contain a regular libonnxruntime.{dylib,so}* library"
            .to_string(),
    ))
}

fn load_verified_installed_model(
    models_dir: &Path,
    model_id: &str,
) -> Result<(OnnxModelManifest, Vec<u8>, VerifiedModelDigest), DesktopError> {
    let safe_id = sanitize_and_validate_model_id(model_id)?;
    let onnx_path = model_onnx_path(models_dir, &safe_id);
    let manifest_path = model_manifest_path(models_dir, &safe_id);
    let manifest_bytes =
        read_regular_file_bounded(&manifest_path, MAX_ONNX_MANIFEST_BYTES, "ONNX manifest")?;
    let manifest_raw = String::from_utf8(manifest_bytes)
        .map_err(|e| DesktopError::BadRequest(format!("Invalid UTF-8 manifest: {e}")))?;
    let manifest: OnnxModelManifest = serde_json::from_str(&manifest_raw)?;
    if manifest.id != safe_id {
        return Err(DesktopError::BadRequest(format!(
            "Manifest ID '{}' does not match '{safe_id}'",
            manifest.id
        )));
    }
    validate_byo_manifest_extra_policy(&manifest)?;
    let model_bytes =
        read_regular_file_bounded(&onnx_path, MAX_ONNX_MODEL_BYTES, "Installed ONNX model")?;
    let verified = verify_model_manifest_and_bytes(&manifest, &model_bytes)?;
    Ok((manifest, model_bytes, verified))
}

fn execute_tensors_ort_or_tract_nchw(
    pool: &OrtSessionPool,
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    input: &[f32],
    shape: [usize; 4],
) -> Result<(String, String, Vec<OnnxTensorOutput>), DesktopError> {
    let probe = pool.status();
    if probe.available && probe.verified {
        let tensor = NamedInputTensor::new("input", shape.to_vec(), input.to_vec())?;
        if let Ok(outs) = pool.run_tensors_ort(model_bytes, manifest, &[tensor]) {
            let ep = probe
                .execution_providers
                .first()
                .cloned()
                .unwrap_or_else(|| "CPUExecutionProvider".to_string());
            return Ok(("ort_dynamic_gpu".to_string(), ep, outs));
        }
    }
    let rep = run_onnx_f32_nchw(model_bytes, manifest, input, shape)?;
    Ok((
        "tract-onnx".to_string(),
        "CPUExecutionProvider".to_string(),
        rep.outputs,
    ))
}

fn execute_tensors_ort_or_tract_ncdhw(
    pool: &OrtSessionPool,
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    input: &[f32],
    shape: [usize; 5],
) -> Result<(String, String, Vec<OnnxTensorOutput>), DesktopError> {
    let probe = pool.status();
    if probe.available && probe.verified {
        let tensor = NamedInputTensor::new("input", shape.to_vec(), input.to_vec())?;
        if let Ok(outs) = pool.run_tensors_ort(model_bytes, manifest, &[tensor]) {
            let ep = probe
                .execution_providers
                .first()
                .cloned()
                .unwrap_or_else(|| "CPUExecutionProvider".to_string());
            return Ok(("ort_dynamic_gpu".to_string(), ep, outs));
        }
    }
    let rep = run_onnx_f32_ncdhw(model_bytes, manifest, input, shape)?;
    Ok((
        "tract-onnx".to_string(),
        "CPUExecutionProvider".to_string(),
        rep.outputs,
    ))
}

fn hash_f32_plane_blake3(plane: &[f32]) -> String {
    let mut hasher = blake3::Hasher::new();
    for &v in plane {
        hasher.update(&v.to_le_bytes());
    }
    hasher.finalize().to_hex().to_string()
}

/// Encode a 2D image plane with a verified SAM2 encoder model and cache the output embedding
/// tensors inside `OrtSessionPool` keyed by `(model_sha256, plane_blake3)`.
pub fn encode_sam2_plane_in(
    models_dir: &Path,
    pool: &OrtSessionPool,
    model_id: &str,
    plane_f32: &[f32],
    height: usize,
    width: usize,
) -> Result<Sam2EncodeReply, DesktopError> {
    validate_target_dimensions(height, width)?;
    let expected = height
        .checked_mul(width)
        .ok_or_else(|| DesktopError::BadRequest("SAM2 plane dimension overflow".to_string()))?;
    if plane_f32.len() != expected {
        return Err(DesktopError::BadRequest(format!(
            "SAM2 plane_f32 length {} does not match {height}x{width} ({expected})",
            plane_f32.len()
        )));
    }
    let start = Instant::now();
    let (manifest, model_bytes, verified) = load_verified_installed_model(models_dir, model_id)?;
    let plane_hash = hash_f32_plane_blake3(plane_f32);
    let handle_str = format!("{}:{plane_hash}", verified.sha256);

    if pool.get_embedding(&verified.sha256, &plane_hash).is_some() {
        let ep = if pool.status().available {
            pool.status()
                .execution_providers
                .first()
                .cloned()
                .unwrap_or_else(|| "CPUExecutionProvider".to_string())
        } else {
            "CachedEmbedding".to_string()
        };
        return Ok(Sam2EncodeReply {
            embedding_handle: handle_str,
            width,
            height,
            elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
            execution_provider: ep,
        });
    }

    let (_runtime, ep, outputs) = execute_tensors_ort_or_tract_nchw(
        pool,
        &model_bytes,
        &manifest,
        plane_f32,
        [1, 1, height, width],
    )?;
    let _ = pool.put_embedding(&verified.sha256, &plane_hash, outputs);

    Ok(Sam2EncodeReply {
        embedding_handle: handle_str,
        width,
        height,
        elapsed_ms: start.elapsed().as_secs_f64() * 1000.0,
        execution_provider: ep,
    })
}

/// Predict interactive SAM2 mask + contours from a cached `embedding_handle` and point/box prompts.
#[allow(clippy::too_many_arguments)]
pub fn predict_sam2_prompt_in(
    models_dir: &Path,
    pool: &OrtSessionPool,
    model_id: &str,
    embedding_handle: &str,
    points: Vec<Sam2PromptPoint>,
    box_prompt: Option<Sam2PromptBox>,
    target_height: usize,
    target_width: usize,
) -> Result<Sam2MaskResult, DesktopError> {
    validate_target_dimensions(target_height, target_width)?;
    let (_manifest, _model_bytes, verified) = load_verified_installed_model(models_dir, model_id)?;
    let (handle_model_sha, plane_hash) = embedding_handle.split_once(':').ok_or_else(|| {
        DesktopError::BadRequest(
            "Invalid SAM2 embedding_handle format (expected '<model_sha256>:<plane_blake3>')"
                .to_string(),
        )
    })?;
    if !constant_time_eq_bytes(
        handle_model_sha.to_ascii_lowercase().as_bytes(),
        verified.sha256.as_bytes(),
    ) {
        return Err(DesktopError::BadRequest(
            "SAM2 embedding_handle does not match the verified SHA-256 of the requested model"
                .to_string(),
        ));
    }

    let cached = pool
        .get_embedding(&verified.sha256, plane_hash)
        .ok_or_else(|| {
            DesktopError::NotFound(format!(
                "SAM2 embedding handle '{embedding_handle}' not found in session pool cache; re-encode plane first"
            ))
        })?;

    let out0 = cached.tensors.first().ok_or_else(|| {
        DesktopError::ToolError("Cached SAM2 embedding contains zero tensors".to_string())
    })?;
    let (n_masks, lh, lw) = if out0.shape.len() == 4 {
        (out0.shape[1], out0.shape[2], out0.shape[3])
    } else if out0.shape.len() == 3 {
        (out0.shape[0], out0.shape[1], out0.shape[2])
    } else if out0.shape.len() == 2 {
        (1, out0.shape[0], out0.shape[1])
    } else {
        return Err(DesktopError::ToolError(format!(
            "Unsupported cached SAM2 tensor shape {:?}",
            out0.shape
        )));
    };
    let iou_preds = cached
        .tensors
        .get(1)
        .filter(|t| t.data.len() == n_masks)
        .map(|t| t.data.clone())
        .unwrap_or_else(|| vec![0.95f32; n_masks]);

    let params = Sam2PromptParams {
        points,
        box_prompt,
        ..Sam2PromptParams::default()
    };
    let decoded = decode_sam2_prompt(
        &out0.data,
        &iou_preds,
        n_masks,
        lh,
        lw,
        target_height,
        target_width,
        &params,
    )?;
    Ok(decoded)
}

fn sigmoid_desktop_f32(v: f32) -> f32 {
    if (0.0..=1.0).contains(&v) {
        v
    } else {
        1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
    }
}

/// Run a verified 2.5D/3D ONNX model across a 3D volume (`nuclei_25d_ortho_stitch`,
/// `nuclei_3d_boundary_offset`, `spotiflow_3d`, or `image_to_image_3d`) via `OrtSessionPool`
/// with automatic `tract-onnx` fallback.
#[allow(clippy::too_many_arguments)]
pub fn run_onnx_3d_volume_in(
    models_dir: &Path,
    pool: &OrtSessionPool,
    model_id: &str,
    task: &str,
    volume_f32: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    voxel_size_um: [f64; 3],
    params_json: Option<&str>,
) -> Result<Onnx3dVolumeResponse, DesktopError> {
    if depth == 0 || height == 0 || width == 0 {
        return Err(DesktopError::BadRequest(
            "3D volume dimensions depth, height, and width must be > 0".to_string(),
        ));
    }
    let dhw = depth
        .checked_mul(height)
        .and_then(|v| v.checked_mul(width))
        .ok_or_else(|| DesktopError::BadRequest("3D volume dimensions overflow".to_string()))?;
    if volume_f32.len() != dhw {
        return Err(DesktopError::BadRequest(format!(
            "volume_f32 length {} does not match {depth}x{height}x{width} ({dhw})",
            volume_f32.len()
        )));
    }
    for &sp in &voxel_size_um {
        if !sp.is_finite() || sp <= 0.0 {
            return Err(DesktopError::BadRequest(format!(
                "voxel_size_um entries must be finite and > 0 (got {voxel_size_um:?})"
            )));
        }
    }

    let (manifest, model_bytes, verified) = load_verified_installed_model(models_dir, model_id)?;
    let norm_task = task.trim().to_ascii_lowercase().replace('-', "_");
    let parsed_params: Option<serde_json::Value> = match params_json {
        Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str(raw)?),
        _ => None,
    };

    match norm_task.as_str() {
        "nuclei_25d_ortho_stitch" | "nuclei25d_ortho_stitch" => {
            let stitch_p: OrthoStitchParams = parsed_params
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let bw_p = BoundaryWatershed2DParams::default();
            let hw = height * width;
            let mut xy_labels = Vec::with_capacity(dhw);
            let mut runtime_used = "tract-onnx".to_string();
            let mut ep_used = "CPUExecutionProvider".to_string();

            for z in 0..depth {
                let slice = &volume_f32[z * hw..(z + 1) * hw];
                let norm_slice = normalize_nchw_percentile(slice, [1, 1, height, width], 0.1, 99.9)
                    .unwrap_or_else(|_| slice.to_vec());
                let (rt, ep, outs) = execute_tensors_ort_or_tract_nchw(
                    pool,
                    &model_bytes,
                    &manifest,
                    &norm_slice,
                    [1, 1, height, width],
                )?;
                runtime_used = rt;
                ep_used = ep;
                let out0 = outs.first().ok_or_else(|| {
                    DesktopError::ToolError("2.5D model returned zero outputs".to_string())
                })?;
                let fg: Vec<f32> = out0
                    .data
                    .iter()
                    .take(hw)
                    .map(|&v| sigmoid_desktop_f32(v))
                    .collect();
                let bd: Vec<f32> = fg.iter().map(|&p| (1.0 - p).clamp(0.0, 1.0)).collect();
                let seg =
                    decode_boundary_watershed_2d_with_interior(&fg, &fg, &bd, height, width, &bw_p)?;
                xy_labels.extend_from_slice(&seg.labels);
            }
            let stitched = segment_3d_25d_ortho_stitch(
                &xy_labels,
                None,
                None,
                depth,
                height,
                width,
                &stitch_p,
            )?;
            let vol_f64: Vec<f64> = volume_f32.iter().map(|&v| f64::from(v)).collect();
            let objs = measure_objects_3d(
                &stitched.labels,
                Some(&vol_f64),
                width,
                height,
                depth,
                voxel_size_um,
            )?;
            Ok(Onnx3dVolumeResponse {
                runtime: runtime_used,
                execution_provider: ep_used,
                task: "nuclei_25d_ortho_stitch".to_string(),
                verified,
                depth,
                height,
                width,
                voxel_size_um,
                object_count: stitched.object_count,
                labels: stitched.labels,
                objects_3d: Some(serde_json::to_value(objs)?),
                spots_3d: None,
                restored_volume: None,
                restored_snr_delta_db: None,
            })
        }
        "nuclei_3d_boundary_offset" | "nuclei3d_boundary_offset" => {
            let p: Nuclei3dBoundaryOffsetParams = parsed_params
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let tile_d = 64usize.min(depth);
            let tile_xy = 128usize.min(width.max(height));
            let ov_d = if depth > tile_d { 8 } else { 0 };
            let ov_xy = if width > tile_xy || height > tile_xy { 16 } else { 0 };
            let specs = plan_overlap_tiles_3d(
                depth,
                height,
                width,
                [tile_d, tile_xy, tile_xy],
                [ov_d, ov_xy, ov_xy],
            )?;
            let mut tiles = Vec::with_capacity(specs.len());
            let mut runtime_used = "tract-onnx".to_string();
            let mut ep_used = "CPUExecutionProvider".to_string();

            for spec in &specs {
                let (td, th, tw) = (spec.depth, spec.height, spec.width);
                let mut patch = Vec::with_capacity(td * th * tw);
                for z in 0..td {
                    for y in 0..th {
                        let row = ((spec.z0 + z) * height + (spec.y0 + y)) * width + spec.x0;
                        patch.extend_from_slice(&volume_f32[row..row + tw]);
                    }
                }
                let (rt, ep, outs) = execute_tensors_ort_or_tract_ncdhw(
                    pool,
                    &model_bytes,
                    &manifest,
                    &patch,
                    [1, 1, td, th, tw],
                )?;
                runtime_used = rt;
                ep_used = ep;
                let out0 = outs.first().ok_or_else(|| {
                    DesktopError::ToolError("3D nuclei model returned zero outputs".to_string())
                })?;
                let tdhw = td * th * tw;
                let (buf, ch) = if out0.data.len() == 5 * tdhw {
                    (out0.data.clone(), 5usize)
                } else if out0.data.len() == 2 * tdhw {
                    (out0.data.clone(), 2usize)
                } else {
                    let mut two = Vec::with_capacity(2 * tdhw);
                    for &v in out0.data.iter().take(tdhw) {
                        two.push(sigmoid_desktop_f32(v));
                    }
                    for &v in out0.data.iter().take(tdhw) {
                        two.push((1.0 - sigmoid_desktop_f32(v)).clamp(0.0, 1.0));
                    }
                    (two, 2usize)
                };
                let dec =
                    decode_nuclei_3d_boundary_offset(&buf, ch, td, th, tw, voxel_size_um, &p)?;
                tiles.push(TileInstanceLabels3d {
                    tile: spec.clone(),
                    labels: dec.labels,
                });
            }

            let (labels, object_count) = if tiles.len() == 1
                && tiles[0].tile.depth == depth
                && tiles[0].tile.height == height
                && tiles[0].tile.width == width
            {
                let lbls = tiles.remove(0).labels;
                let cnt = lbls.iter().copied().max().unwrap_or(0);
                (lbls, cnt)
            } else {
                let st = stitch_tile_instances_3d(depth, height, width, &tiles, 0.25)?;
                (st.labels, st.object_count)
            };
            let vol_f64: Vec<f64> = volume_f32.iter().map(|&v| f64::from(v)).collect();
            let objs = measure_objects_3d(
                &labels,
                Some(&vol_f64),
                width,
                height,
                depth,
                voxel_size_um,
            )?;
            Ok(Onnx3dVolumeResponse {
                runtime: runtime_used,
                execution_provider: ep_used,
                task: "nuclei_3d_boundary_offset".to_string(),
                verified,
                depth,
                height,
                width,
                voxel_size_um,
                object_count,
                labels,
                objects_3d: Some(serde_json::to_value(objs)?),
                spots_3d: None,
                restored_volume: None,
                restored_snr_delta_db: None,
            })
        }
        "spotiflow_3d" | "spotiflow3d" => {
            let p: Spotiflow3dParams = parsed_params
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let (rt, ep, outs) = execute_tensors_ort_or_tract_ncdhw(
                pool,
                &model_bytes,
                &manifest,
                volume_f32,
                [1, 1, depth, height, width],
            )?;
            let (prob, flow): (Vec<f32>, Vec<f32>) = if outs.len() >= 2
                && outs[0].data.len() == dhw
                && outs[1].data.len() == 4 * dhw
            {
                (outs[0].data.clone(), outs[1].data.clone())
            } else if let Some(out0) = outs.first() {
                if out0.data.len() == 5 * dhw {
                    (out0.data[..dhw].to_vec(), out0.data[dhw..5 * dhw].to_vec())
                } else {
                    let mut fl = vec![0.0f32; 4 * dhw];
                    for v in &mut fl[..dhw] {
                        *v = 1.0;
                    }
                    (
                        out0.data
                            .iter()
                            .take(dhw)
                            .map(|&v| sigmoid_desktop_f32(v))
                            .collect(),
                        fl,
                    )
                }
            } else {
                return Err(DesktopError::ToolError(
                    "spotiflow_3d model returned zero outputs".to_string(),
                ));
            };
            let det = decode_spotiflow_3d(&prob, &flow, depth, height, width, &p)?;
            Ok(Onnx3dVolumeResponse {
                runtime: rt,
                execution_provider: ep,
                task: "spotiflow_3d".to_string(),
                verified,
                depth,
                height,
                width,
                voxel_size_um,
                object_count: det.spot_count,
                labels: Vec::new(),
                objects_3d: None,
                spots_3d: Some(serde_json::to_value(det.spots)?),
                restored_volume: None,
                restored_snr_delta_db: None,
            })
        }
        "image_to_image_3d" | "careamics_3d" => {
            let tile_d = 64usize.min(depth);
            let tile_xy = 128usize.min(width.max(height));
            let ov_d = if depth > tile_d { 8 } else { 0 };
            let ov_xy = if width > tile_xy || height > tile_xy { 16 } else { 0 };
            let specs = plan_overlap_tiles_3d(
                depth,
                height,
                width,
                [tile_d, tile_xy, tile_xy],
                [ov_d, ov_xy, ov_xy],
            )?;
            let mut tiles = Vec::with_capacity(specs.len());
            let mut runtime_used = "tract-onnx".to_string();
            let mut ep_used = "CPUExecutionProvider".to_string();

            for spec in &specs {
                let (td, th, tw) = (spec.depth, spec.height, spec.width);
                let mut patch = Vec::with_capacity(td * th * tw);
                for z in 0..td {
                    for y in 0..th {
                        let row = ((spec.z0 + z) * height + (spec.y0 + y)) * width + spec.x0;
                        patch.extend_from_slice(&volume_f32[row..row + tw]);
                    }
                }
                let (rt, ep, outs) = execute_tensors_ort_or_tract_ncdhw(
                    pool,
                    &model_bytes,
                    &manifest,
                    &patch,
                    [1, 1, td, th, tw],
                )?;
                runtime_used = rt;
                ep_used = ep;
                let out0 = outs.first().ok_or_else(|| {
                    DesktopError::ToolError("image_to_image_3d returned zero outputs".to_string())
                })?;
                tiles.push(ImageToImageTile3d {
                    tile: spec.clone(),
                    volume: out0.data.iter().take(td * th * tw).copied().collect(),
                });
            }

            let restored = if tiles.len() == 1
                && tiles[0].tile.depth == depth
                && tiles[0].tile.height == height
                && tiles[0].tile.width == width
            {
                tiles.remove(0).volume
            } else {
                blend_image_to_image_tiles_3d(&tiles, depth, height, width)?
            };
            let mid = depth / 2;
            let hw = height * width;
            let snr = estimate_snr_delta_db(
                &volume_f32[mid * hw..(mid + 1) * hw],
                &restored[mid * hw..(mid + 1) * hw],
                height,
                width,
            );
            Ok(Onnx3dVolumeResponse {
                runtime: runtime_used,
                execution_provider: ep_used,
                task: "image_to_image_3d".to_string(),
                verified,
                depth,
                height,
                width,
                voxel_size_um,
                object_count: 0,
                labels: Vec::new(),
                objects_3d: None,
                spots_3d: None,
                restored_volume: Some(restored),
                restored_snr_delta_db: Some(snr),
            })
        }
        other => Err(DesktopError::BadRequest(format!(
            "Unsupported 3D ONNX task '{other}'. Expected nuclei_25d_ortho_stitch, nuclei_3d_boundary_offset, spotiflow_3d, or image_to_image_3d"
        ))),
    }
}

/// Import and validate a BioImage.IO `rdf.yaml` or `.zip` archive (optionally installing local
/// SHA-256-verified `.onnx` weights into `models_dir`).
pub fn import_bioimageio_package_in(
    models_dir: &Path,
    path: &Path,
    allow_research_only: bool,
) -> Result<BioImageIoImportResponse, DesktopError> {
    let lower = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (summary, embedded_onnx): (BioImageIoRdfSummary, Option<Vec<u8>>) = if lower
        .ends_with(".zip")
    {
        let zip_bytes =
            read_regular_file_bounded(path, MAX_ONNX_MODEL_BYTES, "BioImage.IO ZIP package")?;
        let mut archive = zip::ZipArchive::new(Cursor::new(&zip_bytes))
            .map_err(|e| DesktopError::BadRequest(format!("Invalid BioImage.IO ZIP: {e}")))?;

        // Pass 1: reject traversal entries and read ONLY `rdf.yaml` (<= 1 MiB).
        let mut yaml_found = None;
        for i in 0..archive.len() {
            let mut entry = archive
                .by_index(i)
                .map_err(|e| DesktopError::ToolError(format!("ZIP read error: {e}")))?;
            let Some(enclosed) = entry.enclosed_name() else {
                return Err(DesktopError::BadRequest(
                    "Refusing unsafe path traversal entry inside BioImage.IO ZIP".to_string(),
                ));
            };
            let fname = enclosed
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            if yaml_found.is_none()
                && (fname == "rdf.yaml" || fname == "rdf.yml" || fname == "bioimageio.yaml")
            {
                if entry.size() > MAX_ONNX_MANIFEST_BYTES {
                    return Err(DesktopError::BadRequest(
                        "BioImage.IO rdf.yaml exceeds 1 MiB limit".to_string(),
                    ));
                }
                let mut buf = Vec::new();
                entry
                    .by_ref()
                    .take(MAX_ONNX_MANIFEST_BYTES.saturating_add(1))
                    .read_to_end(&mut buf)?;
                if buf.len() as u64 > MAX_ONNX_MANIFEST_BYTES {
                    return Err(DesktopError::BadRequest(
                        "BioImage.IO rdf.yaml exceeds 1 MiB limit".to_string(),
                    ));
                }
                yaml_found = Some(String::from_utf8(buf).map_err(|e| {
                    DesktopError::BadRequest(format!("BioImage.IO rdf.yaml is not UTF-8: {e}"))
                })?);
            }
        }
        let yaml = yaml_found.ok_or_else(|| {
            DesktopError::BadRequest("BioImage.IO ZIP archive missing rdf.yaml".to_string())
        })?;
        let summary = parse_bioimageio_rdf_yaml(&yaml, allow_research_only)?;

        // Pass 2: extract ONLY the single ONNX entry matching validated `summary.onnx_source`.
        let mut matched = None;
        if !summary.onnx_source.starts_with("https://") {
            validate_bioimageio_relative_onnx_source(&summary.onnx_source)?;
            let target_rel = Path::new(&summary.onnx_source);
            for i in 0..archive.len() {
                let mut entry = archive
                    .by_index(i)
                    .map_err(|e| DesktopError::ToolError(format!("ZIP read error: {e}")))?;
                let Some(enclosed) = entry.enclosed_name() else {
                    continue;
                };
                let mut stripped = enclosed.components();
                let matches_entry = enclosed == target_rel
                    || (stripped.next().is_some() && stripped.as_path() == target_rel);
                if matches_entry {
                    if entry.size() > MAX_ONNX_MODEL_BYTES {
                        return Err(DesktopError::BadRequest(
                            "ONNX file inside BioImage.IO ZIP exceeds 1 GiB limit".to_string(),
                        ));
                    }
                    let mut buf = Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
                    entry
                        .by_ref()
                        .take(MAX_ONNX_MODEL_BYTES.saturating_add(1))
                        .read_to_end(&mut buf)?;
                    if buf.len() as u64 > MAX_ONNX_MODEL_BYTES {
                        return Err(DesktopError::BadRequest(
                            "ONNX file inside BioImage.IO ZIP exceeded 1 GiB limit during read"
                                .to_string(),
                        ));
                    }
                    matched = Some(buf);
                    break;
                }
            }
        }
        (summary, matched)
    } else {
        let raw = read_regular_file_bounded(path, MAX_ONNX_MANIFEST_BYTES, "BioImage.IO rdf.yaml")?;
        let yaml = String::from_utf8(raw).map_err(|e| {
            DesktopError::BadRequest(format!("BioImage.IO rdf.yaml is not UTF-8: {e}"))
        })?;
        let summary = parse_bioimageio_rdf_yaml(&yaml, allow_research_only)?;
        (summary, None)
    };

    let mut installed = false;
    let mut installed_onnx_path = None;
    let mut installed_manifest_path = None;

    let candidate_onnx = if let Some(b) = embedded_onnx {
        Some(b)
    } else if !summary.onnx_source.starts_with("https://") {
        validate_bioimageio_relative_onnx_source(&summary.onnx_source)?;
        if let Some(parent) = path.parent() {
            let parent_meta = fs::symlink_metadata(parent)?;
            if parent_meta.file_type().is_symlink() || !parent_meta.is_dir() {
                return Err(DesktopError::BadRequest(format!(
                    "Refusing symlink or non-directory BioImage.IO package parent '{}'",
                    parent.display()
                )));
            }
            let rel = Path::new(&summary.onnx_source);
            let mut cur = parent.to_path_buf();
            for comp in rel.components() {
                match comp {
                    std::path::Component::Normal(seg) => {
                        cur.push(seg);
                        if let Ok(m) = fs::symlink_metadata(&cur) {
                            if m.file_type().is_symlink() {
                                return Err(DesktopError::BadRequest(format!(
                                    "Refusing symlink component '{}' inside BioImage.IO package",
                                    cur.display()
                                )));
                            }
                        }
                    }
                    _ => {
                        return Err(DesktopError::BadRequest(format!(
                            "Refusing non-relative BioImage.IO ONNX path '{}'",
                            summary.onnx_source
                        )));
                    }
                }
            }
            let candidate = parent.join(rel);
            match fs::symlink_metadata(&candidate) {
                Ok(meta) => {
                    if meta.file_type().is_symlink() || !meta.is_file() {
                        return Err(DesktopError::BadRequest(format!(
                            "Refusing symlink or non-regular BioImage.IO ONNX weights '{}'",
                            candidate.display()
                        )));
                    }
                    let canon_parent = fs::canonicalize(parent)?;
                    let canon_target = fs::canonicalize(&candidate)?;
                    if !canon_target.starts_with(&canon_parent) || canon_target == canon_parent {
                        return Err(DesktopError::BadRequest(format!(
                            "Refusing BioImage.IO ONNX path escaping package directory '{}'",
                            candidate.display()
                        )));
                    }
                    Some(read_regular_file_bounded(
                        &canon_target,
                        MAX_ONNX_MODEL_BYTES,
                        "BioImage.IO ONNX weights",
                    )?)
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                Err(e) => return Err(DesktopError::Io(e)),
            }
        } else {
            None
        }
    } else {
        None
    };

    if let Some(onnx_bytes) = candidate_onnx {
        let actual_sha = hash_bytes_sha256(&onnx_bytes);
        if !constant_time_eq_bytes(actual_sha.as_bytes(), summary.onnx_sha256.as_bytes()) {
            return Err(DesktopError::BadRequest(
                "BioImage.IO ONNX SHA-256 mismatch".to_string(),
            ));
        }
        let safe_id = sanitize_and_validate_model_id(&summary.id)?;
        let onnx_dest = model_onnx_path(models_dir, &safe_id);
        let manifest_dest = model_manifest_path(models_dir, &safe_id);
        create_dir_0700(models_dir)?;
        write_atomic_0600(&onnx_dest, &onnx_bytes)?;
        write_atomic_0600(
            &manifest_dest,
            &serde_json::to_vec_pretty(&summary.manifest)?,
        )?;
        installed = true;
        installed_onnx_path = Some(onnx_dest.to_string_lossy().to_string());
        installed_manifest_path = Some(manifest_dest.to_string_lossy().to_string());
    }

    Ok(BioImageIoImportResponse {
        summary,
        installed,
        installed_onnx_path,
        installed_manifest_path,
    })
}

#[derive(Debug, Deserialize)]
struct StudyMaskPayloadJson {
    mask_id: String,
    source_id: String,
    width: u32,
    height: u32,
    #[serde(default)]
    pixels_u8: Option<Vec<u8>>,
    #[serde(default)]
    pixels_u16: Option<Vec<u16>>,
}

#[derive(Debug, Deserialize)]
struct StudyTablePayloadJson {
    table_id: String,
    name: String,
    columns: Vec<String>,
    rows: Vec<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct StudyExportPayloadJson {
    name: String,
    media_type: String,
    bytes_base64: String,
}

#[derive(Debug, Deserialize)]
struct SaveStudyPayloadJson {
    manifest: StudyManifest,
    #[serde(default)]
    masks: Vec<StudyMaskPayloadJson>,
    #[serde(default)]
    tables: Vec<StudyTablePayloadJson>,
    #[serde(default)]
    exports: Vec<StudyExportPayloadJson>,
}

/// Atomically persist a `.pixelogy-study` bundle from Web Studio JSON payload.
pub fn save_pixelogy_study_in(
    dir_path: &Path,
    study_payload_json: &str,
) -> Result<StudyManifest, DesktopError> {
    use base64::Engine as _;
    let bundle = if let Ok(full) = serde_json::from_str::<SaveStudyPayloadJson>(study_payload_json)
    {
        let mut masks = Vec::with_capacity(full.masks.len());
        for m in full.masks {
            let pixels = if let Some(u16s) = m.pixels_u16 {
                StudyMaskPixels::U16 {
                    width: m.width,
                    height: m.height,
                    pixels: u16s,
                }
            } else {
                StudyMaskPixels::U8 {
                    width: m.width,
                    height: m.height,
                    pixels: m.pixels_u8.unwrap_or_default(),
                }
            };
            masks.push(StudyMaskPayload {
                mask_id: m.mask_id,
                source_id: m.source_id,
                pixels,
            });
        }
        let tables = full
            .tables
            .into_iter()
            .map(|t| StudyTablePayload {
                table_id: t.table_id,
                name: t.name,
                columns: t.columns,
                rows: t.rows,
            })
            .collect();
        let mut exports = Vec::with_capacity(full.exports.len());
        for e in full.exports {
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(e.bytes_base64.trim())
                .map_err(|err| {
                    DesktopError::BadRequest(format!("Invalid study export base64: {err}"))
                })?;
            exports.push(StudyExportPayload {
                name: e.name,
                media_type: e.media_type,
                bytes,
            });
        }
        StudyBundle {
            manifest: full.manifest,
            masks,
            tables,
            exports,
        }
    } else {
        let manifest: StudyManifest = serde_json::from_str(study_payload_json)?;
        StudyBundle {
            manifest,
            masks: Vec::new(),
            tables: Vec::new(),
            exports: Vec::new(),
        }
    };

    let saved = save_study_atomic(dir_path, &bundle)?;
    Ok(saved)
}

/// Open, summarize, and cryptographically verify a `.pixelogy-study` directory.
pub fn open_pixelogy_study_in(dir_path: &Path) -> Result<OpenStudyResponse, DesktopError> {
    let manifest = load_study(dir_path)?;
    let summary = summarize_study(&manifest);
    let integrity = verify_study_integrity(dir_path)?;
    Ok(OpenStudyResponse {
        dir_path: dir_path.to_string_lossy().to_string(),
        manifest,
        summary,
        integrity,
    })
}

fn load_spatial_omics_dataset(path: &Path) -> Result<SpatialOmicsDataset, DesktopError> {
    if !path.exists() {
        return Err(DesktopError::NotFound(format!(
            "Spatial omics path not found: {}",
            path.display()
        )));
    }
    if is_visium_cytassist_dir(path) {
        return Ok(load_visium_cytassist_path(path)?);
    }
    if is_spatialdata_zarr_dir(path) {
        return Ok(load_spatialdata_zarr_path(path)?);
    }
    if path.is_file() {
        let lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".h5ad") {
            return Ok(load_h5ad_path(path)?);
        }
        let bytes = read_regular_file_bounded(path, MAX_ONNX_MODEL_BYTES, "Spatial omics HDF5")?;
        if is_10x_feature_h5(&bytes) {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset.h5");
            return Ok(load_10x_h5_bytes(&bytes, name)?);
        }
        return Ok(load_h5ad_path(path)?);
    }
    Err(DesktopError::BadRequest(format!(
        "Unrecognized spatial omics format at '{}'",
        path.display()
    )))
}

/// Inspect a local Visium CytAssist, `.h5ad`, or SpatialData `.zarr` spatial omics dataset.
pub fn inspect_spatial_omics_in(path: &Path) -> Result<serde_json::Value, DesktopError> {
    let ds = load_spatial_omics_dataset(path)?;
    let layer_names: Vec<String> = ds.layers.keys().cloned().collect();
    let obs_columns: Vec<String> = ds.obs_columns.keys().cloned().collect();
    let sample_genes: Vec<String> = ds.var_names.iter().take(25).cloned().collect();
    Ok(serde_json::json!({
        "name": ds.name,
        "modality": ds.modality,
        "n_obs": ds.n_obs,
        "n_vars": ds.n_vars,
        "spot_count": ds.spots.len(),
        "polygon_count": ds.polygons.len(),
        "has_primary_matrix": ds.primary_matrix.is_some(),
        "primary_matrix_is_raw_counts": ds.primary_matrix.as_ref().map(|m| m.is_raw_counts),
        "has_raw_counts": ds.raw_counts.is_some(),
        "layer_names": layer_names,
        "obs_columns": obs_columns,
        "scale_factors": ds.scale_factors,
        "sample_genes": sample_genes,
        "metadata": ds.metadata,
    }))
}

/// Query expression values for a target gene across spots/cells in a spatial omics dataset.
pub fn query_spatial_omics_gene_in(
    path: &Path,
    gene: &str,
    layer: Option<&str>,
) -> Result<SpatialGeneVector, DesktopError> {
    let ds = load_spatial_omics_dataset(path)?;
    Ok(query_gene_expression(&ds, gene, layer)?)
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

        // 3. Add matching .sha256 sidecar -> SHA-256 verified and live via pixelogy-ort!
        let sidecar = runtimes_dir.join(format!("{lib_name}.sha256"));
        fs::write(&sidecar, format!("{expected_sha}  {lib_name}\n")).unwrap();
        let r2 = list_onnx_runtimes_in(&runtimes_dir).unwrap();
        assert!(r2[1].available);
        assert_eq!(r2[1].sha256_verified, Some(true));
        assert!(r2[1].notes.contains("pixelogy-ort"));
        assert!(r2[1]
            .supported_tasks
            .contains(&"sam2_interactive_prompt".to_string()));
        assert!(r2[1]
            .supported_tasks
            .contains(&"nuclei_3d_boundary_offset".to_string()));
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

        // Non-public IPs (loopback, private, link-local, CGNAT, ULA, IPv4-mapped) rejected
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

        // Redirect header parser extracts status + Location cleanly
        let (code, loc) = parse_http_status_and_location(
            "HTTP/2 302\r\nlocation: https://objects.githubusercontent.com/model.onnx\r\n\r\n",
        )
        .unwrap();
        assert_eq!(code, 302);
        assert_eq!(
            loc.as_deref(),
            Some("https://objects.githubusercontent.com/model.onnx")
        );

        // Streaming reader hard byte-cap aborts and deletes partial temp file
        let capped_dest = base.join("capped.tmp");
        let oversized = vec![0x42u8; 1025];
        let cap_err =
            stream_reader_bounded_to_file(std::io::Cursor::new(oversized), &capped_dest, 1024);
        assert!(matches!(cap_err, Err(DesktopError::BadRequest(_))));
        assert!(!capped_dest.exists());

        // install_onnx_model_from_file_in redacts computed SHA-256 on mismatch & rejects symlinks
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

    #[test]
    fn desktop_sam2_3d_bioimageio_study_spatial_and_resumable_contracts() {
        let base = temp_models_dir("v03_contracts");
        let models_dir = base.join("models");
        let runtimes_dir = base.join("runtimes");
        fs::create_dir_all(&models_dir).unwrap();
        fs::create_dir_all(&runtimes_dir).unwrap();

        // 1. Resumable curl args include `-C -` and strict HTTPS/TLS 1.2
        let args = build_resumable_curl_args(
            &base.join("h.hdr"),
            &base.join("m.part"),
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            1024 * 1024,
        );
        assert!(args.windows(2).any(|w| w == ["-C", "-"]));
        assert!(args.windows(2).any(|w| w == ["--proto", "=https"]));
        assert!(args.contains(&"--tlsv1.2".to_string()));

        // Air-gapped blocks install_catalog_model_in and install_ort_runtime_in
        let onnx_bytes = build_minimal_microsam_identity_onnx();
        let sha = hash_bytes_sha256(&onnx_bytes);
        let manifest_json = serde_json::json!({
            "id": "sam2-test",
            "name": "SAM2 Synthetic Test",
            "version": "1.0.0",
            "license": "MIT License",
            "spdx_id": "MIT",
            "commercial_safe": true,
            "expected_sha256": sha,
            "size_mb": 0.01,
            "tasks": ["sam2_interactive_prompt"],
            "training_datasets": ["Synthetic CC0"],
            "citation": "Test",
            "source_url": "https://huggingface.co/jameshyojaelee/pixelogy-models",
        })
        .to_string();
        assert!(matches!(
            install_catalog_model_in(
                &models_dir,
                "sam2-test",
                "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/sam2.onnx",
                &sha,
                &manifest_json,
                crate::bridge::PrivacyTier::AirgappedLocalOnly,
                None,
                None,
            ),
            Err(DesktopError::PrivacyBlocked { .. })
        ));
        assert!(matches!(
            install_ort_runtime_in(
                &runtimes_dir,
                "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz",
                &sha,
                crate::bridge::PrivacyTier::AirgappedLocalOnly,
                None,
                None,
            ),
            Err(DesktopError::PrivacyBlocked { .. })
        ));

        // 2. SAM2 encode + prompt prediction round-trip with OrtSessionPool embedding cache
        let src = base.join("sam2.onnx");
        fs::write(&src, &onnx_bytes).unwrap();
        let manifest: OnnxModelManifest = serde_json::from_str(&manifest_json).unwrap();
        install_onnx_model_from_file_in(&models_dir, &src, &manifest).unwrap();

        let pool = OrtSessionPool::with_runtimes_dir(runtimes_dir.clone(), 2, 4);
        let mut plane = vec![-2.0f32; 64];
        for y in 2..6 {
            for x in 2..6 {
                plane[y * 8 + x] = 3.0;
            }
        }
        let enc = encode_sam2_plane_in(&models_dir, &pool, "sam2-test", &plane, 8, 8).unwrap();
        assert_eq!(enc.width, 8);
        assert_eq!(enc.height, 8);
        assert!(enc.embedding_handle.contains(':'));
        assert_eq!(pool.cached_embedding_count(), 1);

        let pred = predict_sam2_prompt_in(
            &models_dir,
            &pool,
            "sam2-test",
            &enc.embedding_handle,
            vec![Sam2PromptPoint {
                x: 7.5,
                y: 7.5,
                positive: true,
            }],
            None,
            16,
            16,
        )
        .unwrap();
        assert_eq!(pred.width, 16);
        assert_eq!(pred.height, 16);
        assert!(pred.area_px >= 48);
        assert!(!pred.contours.is_empty());

        // 3. 2.5D ortho stitch on 2-slice volume
        let mut vol = Vec::with_capacity(128);
        vol.extend_from_slice(&plane);
        vol.extend_from_slice(&plane);
        let vol_res = run_onnx_3d_volume_in(
            &models_dir,
            &pool,
            "sam2-test",
            "nuclei_25d_ortho_stitch",
            &vol,
            2,
            8,
            8,
            [0.5, 0.5, 1.0],
            None,
        )
        .unwrap();
        assert_eq!(vol_res.depth, 2);
        assert_eq!(vol_res.labels.len(), 128);

        // 4. BioImage.IO rdf.yaml import
        let rdf_path = base.join("rdf.yaml");
        let rdf_txt = format!(
            "id: bio-test\nname: Bio Test\nlicense: MIT\ninputs:\n  - name: input\n    axes: bcyx\noutputs:\n  - name: output\n    axes: bcyx\nweights:\n  onnx:\n    source: sam2.onnx\n    sha256: {sha}\n"
        );
        fs::write(&rdf_path, rdf_txt).unwrap();
        let imported = import_bioimageio_package_in(&models_dir, &rdf_path, false).unwrap();
        assert!(imported.installed);
        assert_eq!(
            imported.summary.provenance_tier,
            "commercial_permissive_verified"
        );

        // 5. `.pixelogy-study` save + open round-trip
        let study_dir = base.join("desktop_demo.pixelogy-study");
        let study_payload = serde_json::json!({
            "manifest": StudyManifest::new("desk_demo", "Desktop Study", "2026-12-31T00:00:00Z").unwrap(),
            "tables": [{
                "table_id": "metrics",
                "name": "Metrics",
                "columns": ["id", "area"],
                "rows": [["1", "42"]]
            }]
        })
        .to_string();
        let saved_manifest = save_pixelogy_study_in(&study_dir, &study_payload).unwrap();
        assert_eq!(saved_manifest.study_id, "desk_demo");
        let opened = open_pixelogy_study_in(&study_dir).unwrap();
        assert!(opened.integrity.valid);
        assert_eq!(opened.summary.total_table_rows, 1);

        // 6. Spatial omics inspect + query_gene on Visium CytAssist folder
        let visium = base.join("visium_desktop");
        fs::create_dir_all(visium.join("spatial")).unwrap();
        fs::create_dir_all(visium.join("filtered_feature_bc_matrix")).unwrap();
        fs::write(
            visium.join("spatial/tissue_positions.csv"),
            "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\nS1,1,0,0,10.0,20.0\n",
        )
        .unwrap();
        fs::write(
            visium.join("spatial/scalefactors_json.json"),
            r#"{"spot_diameter_fullres":55.0}"#,
        )
        .unwrap();
        fs::write(
            visium.join("filtered_feature_bc_matrix/barcodes.tsv"),
            "S1\n",
        )
        .unwrap();
        fs::write(
            visium.join("filtered_feature_bc_matrix/features.tsv"),
            "G1\tTP53\tGene Expression\n",
        )
        .unwrap();
        fs::write(
            visium.join("filtered_feature_bc_matrix/matrix.mtx"),
            "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 9\n",
        )
        .unwrap();
        let sp = inspect_spatial_omics_in(&visium).unwrap();
        assert_eq!(sp["n_obs"], 1);
        let gv = query_spatial_omics_gene_in(&visium, "TP53", Some("raw")).unwrap();
        assert_eq!(gv.values, vec![9.0]);

        let _ = fs::remove_dir_all(&base);
    }

    fn build_in_memory_tgz(entries: &[(&str, u8, &[u8])]) -> Vec<u8> {
        use flate2::write::GzEncoder;
        use flate2::Compression;

        let mut tar = Vec::new();
        for &(name, typeflag, payload) in entries {
            let mut hdr = [0u8; 512];
            let name_bytes = name.as_bytes();
            assert!(name_bytes.len() <= 100);
            hdr[..name_bytes.len()].copy_from_slice(name_bytes);
            hdr[100..108].copy_from_slice(b"0000644\0");
            hdr[108..116].copy_from_slice(b"0000000\0");
            hdr[116..124].copy_from_slice(b"0000000\0");
            let size_oct = format!("{:011o}\0", payload.len());
            hdr[124..136].copy_from_slice(size_oct.as_bytes());
            hdr[136..148].copy_from_slice(b"00000000000\0");
            hdr[148..156].copy_from_slice(b"        ");
            hdr[156] = typeflag;
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");
            let chksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
            let chk_oct = format!("{chksum:06o}\0 ");
            hdr[148..156].copy_from_slice(chk_oct.as_bytes());
            tar.extend_from_slice(&hdr);
            tar.extend_from_slice(payload);
            let rem = payload.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }
        }
        // Two 512-byte zero blocks terminate a POSIX/USTAR archive.
        tar.resize(tar.len() + 1024, 0);

        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&tar).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn desktop_redirect_part_rollback_tgz_ort_extract_and_bioimageio_traversal_guards() {
        let base = temp_models_dir("p0_p1_regressions");
        let models_dir = base.join("models");
        fs::create_dir_all(&models_dir).unwrap();

        // 1. [P0-2] Simulated 302 redirect body must NOT corrupt `.part` file!
        let part_fresh = base.join("fresh.onnx.part");
        // Fresh download (pre_len == 0): curl writes a 302 HTML redirect body into part_path
        fs::write(
            &part_fresh,
            b"Found. Redirecting to https://cas-bridge.xethub.hf.co/obj",
        )
        .unwrap();
        rollback_part_file_after_redirect(&part_fresh, 0).unwrap();
        assert!(
            !part_fresh.exists(),
            "fresh .part file must be removed after 302 redirect body so hop 2 starts at byte 0"
        );

        // Resumed download (pre_len > 0): curl appends a 302 body onto valid prefix bytes
        let part_resumed = base.join("resumed.onnx.part");
        let valid_prefix = b"VALID_ONNX_PREFIX_BYTES_0123456789";
        let mut corrupted = valid_prefix.to_vec();
        corrupted.extend_from_slice(b"<html>302 Found</html>");
        fs::write(&part_resumed, &corrupted).unwrap();
        rollback_part_file_after_redirect(&part_resumed, valid_prefix.len() as u64).unwrap();
        assert_eq!(
            fs::read(&part_resumed).unwrap(),
            valid_prefix,
            "resumed .part file must be truncated back to exact pre_len after 302 redirect"
        );

        // Redirect allowlist accepts relative HF redirects and cdn-lfs-*.hf.co while rejecting evil hosts
        let rel_next = resolve_redirect_url_against_prefixes(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "/api/resolve-cache/models/abc",
            ALLOWED_MODEL_DOWNLOAD_PREFIXES,
        )
        .unwrap();
        assert_eq!(
            rel_next,
            "https://huggingface.co/api/resolve-cache/models/abc"
        );
        assert!(resolve_redirect_url_against_prefixes(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://cdn-lfs-eu-1.hf.co/repos/abc",
            ALLOWED_MODEL_DOWNLOAD_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_url_against_prefixes(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://us.aws.cdn.hf.co/xet-bridge-us/abc/model.onnx",
            ALLOWED_MODEL_DOWNLOAD_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_url_against_prefixes(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://evil.example.com/payload.onnx",
            ALLOWED_MODEL_DOWNLOAD_PREFIXES,
        )
        .is_err());

        // 2. [P0-3] BioImage.IO rdf.yaml rejects `/etc/passwd` and `../secret.onnx`
        let dummy_sha = hash_bytes_sha256(b"dummy");
        for bad_src in ["/etc/passwd", "../secret.onnx"] {
            let bad_rdf = base.join("bad_rdf.yaml");
            fs::write(
                &bad_rdf,
                format!(
                    "id: bad-trav\nname: Bad Trav\nlicense: MIT\ninputs:\n  - name: input\n    axes: bcyx\noutputs:\n  - name: output\n    axes: bcyx\nweights:\n  onnx:\n    source: \"{bad_src}\"\n    sha256: {dummy_sha}\n"
                ),
            )
            .unwrap();
            assert!(
                import_bioimageio_package_in(&models_dir, &bad_rdf, false).is_err(),
                "Desktop BioImage.IO importer must reject {bad_src}"
            );
        }

        // 3. [P1-1] In-memory `.tgz` extracts regular `libonnxruntime.1.20.1.dylib` and skips symlink alias
        let expected_dylib = b"\xCF\xFA\xED\xFEfake-macho-onnxruntime-1.20.1-dylib-payload-bytes";
        let expected_sha = hash_bytes_sha256(expected_dylib);
        let tgz = build_in_memory_tgz(&[
            (
                "onnxruntime-osx-arm64/README.md",
                b'0',
                b"Microsoft ONNX Runtime",
            ),
            ("onnxruntime-osx-arm64/lib/libonnxruntime.dylib", b'2', b""),
            (
                "onnxruntime-osx-arm64/lib/libonnxruntime.1.20.1.dylib",
                b'0',
                expected_dylib,
            ),
        ]);
        let extracted = extract_ort_dylib_from_tgz(&tgz, MAX_ONNX_MODEL_BYTES).unwrap();
        assert_eq!(extracted, expected_dylib);
        assert_eq!(hash_bytes_sha256(&extracted), expected_sha);

        // Symlink-only `.tgz` must be rejected
        let sym_only_tgz =
            build_in_memory_tgz(&[("onnxruntime-osx-arm64/lib/libonnxruntime.dylib", b'2', b"")]);
        assert!(extract_ort_dylib_from_tgz(&sym_only_tgz, MAX_ONNX_MODEL_BYTES).is_err());

        let _ = fs::remove_dir_all(&base);
    }
}
