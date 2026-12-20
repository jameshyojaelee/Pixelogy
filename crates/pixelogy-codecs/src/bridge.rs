#[cfg(not(target_arch = "wasm32"))]
use crate::error::CodecError;
use crate::types::DetectedFormat;
use serde::{Deserialize, Serialize};

pub fn bridge_recommendation_for(format: DetectedFormat) -> String {
    match format {
        DetectedFormat::BioRadScn => {
            "This Bio-Rad Image Lab .scn sub-variant is not natively decodable. Export as raw 16-bit TIFF from Image Lab ('Export for Analysis -> Raw 16-bit TIFF'), or install external `bioformats2raw` to convert out-of-process to OME-Zarr.".to_string()
        }
        DetectedFormat::LeicaScn => {
            "Leica .scn whole-slide pyramids are supported via external user-installed `bioformats2raw` -> OME-Zarr v0.5 conversion (zero GPL code is bundled in Pixelogy).".to_string()
        }
        DetectedFormat::ZeissCzi => {
            "Legacy JPEG-XR compressed Zeiss .czi subblocks require JPEG-XR support (scheduled for V2) or external user-installed `bioformats2raw` -> OME-Zarr conversion. Uncompressed, LZW, Zstd0, and Zstd1 .czi files decode natively in V1.".to_string()
        }
        DetectedFormat::ZeissLsm => {
            "This Zeiss .lsm file uses an unsupported TIFF compression scheme. Export as uncompressed/LZW OME-TIFF from ZEN or install external `bioformats2raw` to convert out-of-process to OME-Zarr.".to_string()
        }
        DetectedFormat::NikonNd2 => {
            "This Nikon .nd2 file uses a lossy or unsupported sub-variant compression. Export as lossless .nd2 or OME-TIFF from NIS-Elements, or install external `bioformats2raw` to convert out-of-process to OME-Zarr.".to_string()
        }
        DetectedFormat::LeicaLif => {
            "This Leica .lif series uses an unsupported encoding or memory layout. Export as OME-TIFF from LAS X or install external `bioformats2raw` to convert out-of-process to OME-Zarr.".to_string()
        }
        DetectedFormat::OlympusVsi | DetectedFormat::OlympusOib | DetectedFormat::OlympusOir => {
            "This Olympus/Evident container uses an unsupported proprietary compression or sub-variant. Export 16-bit OME-TIFF from cellSens/FluoView or install external `bioformats2raw` to convert out-of-process to OME-Zarr.".to_string()
        }
        _ => {
            "Export as uncompressed/LZW 16-bit TIFF, OME-TIFF, or OME-Zarr, or convert via user-installed `bioformats2raw`.".to_string()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExternalBridgeStatus {
    pub tool: String,
    pub available: bool,
    pub resolved_path: Option<String>,
    pub version: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
pub fn detect_bioformats2raw(override_path: Option<&std::path::Path>) -> ExternalBridgeStatus {
    let candidate = if let Some(p) = override_path {
        if p.is_file() {
            Some(p.to_path_buf())
        } else {
            None
        }
    } else {
        find_on_path("bioformats2raw")
    };

    if let Some(bin) = candidate {
        let version = std::process::Command::new(&bin)
            .arg("--version")
            .output()
            .ok()
            .and_then(|out| {
                let s = String::from_utf8_lossy(&out.stdout).trim().to_string();
                if s.is_empty() {
                    let e = String::from_utf8_lossy(&out.stderr).trim().to_string();
                    (!e.is_empty()).then_some(e)
                } else {
                    Some(s)
                }
            });
        ExternalBridgeStatus {
            tool: "bioformats2raw".to_string(),
            available: true,
            resolved_path: Some(bin.to_string_lossy().to_string()),
            version,
        }
    } else {
        ExternalBridgeStatus {
            tool: "bioformats2raw".to_string(),
            available: false,
            resolved_path: None,
            version: None,
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn is_windows_batch_script(path: &std::path::Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("bat") || ext.eq_ignore_ascii_case("cmd"))
}

#[cfg(not(target_arch = "wasm32"))]
fn validate_os_str_chars(val: &std::ffi::OsStr, reject_batch_meta: bool) -> Result<(), CodecError> {
    if val.is_empty() {
        return Err(CodecError::MalformedHeader(
            "External bridge path argument cannot be empty".to_string(),
        ));
    }

    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        for &b in val.as_bytes() {
            if matches!(b, b'\0' | b'\r' | b'\n') {
                return Err(CodecError::MalformedHeader(
                    "External bridge path contains forbidden control character".to_string(),
                ));
            }
            if reject_batch_meta && matches!(b, b'%' | b'&' | b'|' | b'^' | b'"') {
                return Err(CodecError::MalformedHeader(
                    "External bridge path contains forbidden Windows batch metacharacter"
                        .to_string(),
                ));
            }
        }
    }

    #[cfg(not(unix))]
    {
        let lossy = val.to_string_lossy();
        for ch in lossy.chars() {
            if matches!(ch, '\0' | '\r' | '\n') {
                return Err(CodecError::MalformedHeader(
                    "External bridge path contains forbidden control character".to_string(),
                ));
            }
            if reject_batch_meta && matches!(ch, '%' | '&' | '|' | '^' | '"') {
                return Err(CodecError::MalformedHeader(
                    "External bridge path contains forbidden Windows batch metacharacter"
                        .to_string(),
                ));
            }
        }
    }

    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn os_str_starts_with_dash(val: &std::ffi::OsStr) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        val.as_bytes().first() == Some(&b'-')
    }
    #[cfg(not(unix))]
    {
        val.to_string_lossy().starts_with('-')
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn sanitize_bioformats2raw_path(
    path: &std::path::Path,
    reject_batch_meta: bool,
) -> Result<std::ffi::OsString, CodecError> {
    validate_os_str_chars(path.as_os_str(), reject_batch_meta)?;

    let resolved: std::path::PathBuf = if let Ok(canon) = std::fs::canonicalize(path) {
        canon
    } else if !path.is_absolute() {
        if let Some(file_name) = path.file_name() {
            let parent = path.parent().filter(|p| !p.as_os_str().is_empty());
            if let Some(canon_parent) = parent.and_then(|p| std::fs::canonicalize(p).ok()) {
                canon_parent.join(file_name)
            } else if os_str_starts_with_dash(path.as_os_str()) {
                std::path::Path::new(".").join(path)
            } else {
                path.to_path_buf()
            }
        } else if os_str_starts_with_dash(path.as_os_str()) {
            std::path::Path::new(".").join(path)
        } else {
            path.to_path_buf()
        }
    } else {
        path.to_path_buf()
    };

    let os = resolved.into_os_string();
    validate_os_str_chars(&os, reject_batch_meta)?;
    Ok(os)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn build_bioformats2raw_args_for_binary(
    binary: Option<&std::path::Path>,
    input: &std::path::Path,
    output_ome_zarr: &std::path::Path,
    zarr_version_3: bool,
) -> Result<Vec<std::ffi::OsString>, CodecError> {
    let reject_batch_meta =
        binary.is_some_and(is_windows_batch_script) || (binary.is_none() && cfg!(windows));
    if let Some(bin) = binary {
        validate_os_str_chars(bin.as_os_str(), false)?;
    }

    let safe_input = sanitize_bioformats2raw_path(input, reject_batch_meta)?;
    let safe_output = sanitize_bioformats2raw_path(output_ome_zarr, reject_batch_meta)?;

    let mut args = vec![std::ffi::OsString::from("--file_type=zarr")];
    if zarr_version_3 {
        args.push(std::ffi::OsString::from("--target-nested"));
    }
    args.push(std::ffi::OsString::from("--"));
    args.push(safe_input);
    args.push(safe_output);
    Ok(args)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn build_bioformats2raw_args(
    input: &std::path::Path,
    output_ome_zarr: &std::path::Path,
    zarr_version_3: bool,
) -> Result<Vec<std::ffi::OsString>, CodecError> {
    build_bioformats2raw_args_for_binary(None, input, output_ome_zarr, zarr_version_3)
}

#[cfg(not(target_arch = "wasm32"))]
pub fn convert_via_bioformats2raw(
    binary: &std::path::Path,
    input: &std::path::Path,
    output_ome_zarr: &std::path::Path,
) -> Result<(), CodecError> {
    validate_os_str_chars(binary.as_os_str(), false)?;
    if !binary.is_file() {
        return Err(CodecError::UnsupportedFormat(format!(
            "Configured bioformats2raw binary not found: {}",
            binary.display()
        )));
    }
    let args = build_bioformats2raw_args_for_binary(Some(binary), input, output_ome_zarr, false)?;
    let status = std::process::Command::new(binary).args(&args).status()?;
    if !status.success() {
        return Err(CodecError::UnsupportedFormat(format!(
            "External bioformats2raw exited with status {status}"
        )));
    }
    Ok(())
}

#[cfg(not(target_arch = "wasm32"))]
fn find_on_path(exe_name: &str) -> Option<std::path::PathBuf> {
    let path_var = std::env::var_os("PATH")?;
    for dir in std::env::split_paths(&path_var) {
        let full = dir.join(exe_name);
        if full.is_file() {
            return Some(full);
        }
        #[cfg(windows)]
        {
            for ext in ["exe", "cmd", "bat"] {
                let candidate = dir.join(format!("{exe_name}.{ext}"));
                if candidate.is_file() {
                    return Some(candidate);
                }
            }
        }
    }
    None
}
