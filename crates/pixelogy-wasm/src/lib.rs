#![forbid(unsafe_code)]

pub mod roi_interop;
pub mod v2_3d;
pub mod v2_cellbio;
pub mod v2_classifier;
pub mod v2_em_physio;
pub mod v2_integrity;
pub mod v2_micro_path;
pub mod v2_molbio;
pub mod v2_onnx;
pub mod v2_pathology_ai;
pub mod v2_preclinical_biophys;
pub mod v4_engines;

use js_sys::{Float32Array, Int16Array, Uint16Array, Uint32Array, Uint8Array};
use pixelogy_codecs::{
    decode_bytes, decode_bytes_with_png_alpha, sniff_format, DecodedImage, ImagePlane, PixelBuffer,
};
use pixelogy_engine::assays::{
    quantify_clonogenic_plate, quantify_clonogenic_plate_with_mask, quantify_scratch_wound_series,
    quantify_scratch_wound_series_with_masks, quantify_spheroid, quantify_spheroid_with_mask,
    ColonyAssayParams, ColonyPlateReport, ScratchWoundParams, ScratchWoundSeriesReport,
    SpheroidResult, WellSpec,
};
use pixelogy_engine::blot::{
    deconvolve_lane_peaks, detect_blot_polarity, fit_standard_curve_linear, normalize_blot,
    resolve_light_background, sliding_paraboloid_background, track_curved_lanes, BlotLaneInput,
    DeconvolvedPeak, LaneTrackingParams, NormalizationMode, PeakDeconvParams, PolarityMode,
    TrackedLane,
};
use pixelogy_engine::fixtures::{
    generate_fixture, list_fixtures, FixtureDescriptor, GeneratedFixture,
};
use pixelogy_engine::hcs::{analyze_dna_cell_cycle, compute_hcs_plate_qc, HcsWellInput};
use pixelogy_engine::histogram::{
    auto_contrast_bounds, compute_histogram, detect_saturation, AutoContrastBounds, Histogram,
    SaturationReport,
};
use pixelogy_engine::histology::{
    analyze_histology_interleaved_rgb, analyze_histology_rgb, estimate_stain_vectors_from_rgb,
    HistologyAnalysisResult, HistologyParams,
};
use pixelogy_engine::integrity::{
    generate_methods_boilerplate, run_integrity_audit, IntegrityAuditInput, MethodsBoilerplateInput,
};
use pixelogy_engine::kinetics::{
    analyze_df_f0_series, compute_ratiometric_plane, KineticsParams, RoiTraceInput,
};
use pixelogy_engine::microscopy::{
    compute_colocalization, compute_cytofluorogram_2d, compute_nc_translocation, detect_puncta_dog,
    detect_puncta_log, flat_field_correct, magic_wand_flood_fill, phase_cross_correlation_2d,
    segment_nuclei_watershed, spectral_unmix_nnls, voronoi_cytoplasmic_rings, ColocalizationParams,
    ColocalizationResult, MagicWandResult, NucleiWatershedParams, PunctaDetectParams,
};
use pixelogy_engine::onnx::{
    blend_image_to_image_tiles, decode_boundary_watershed_2d, decode_instanseg_2d,
    decode_spotiflow_2d, validate_model_manifest, ImageToImageTile, InstanSeg2DParams,
    OnnxModelManifest,
};
use pixelogy_engine::provenance::{
    hash_bytes_blake3, hash_bytes_sha256, hash_decoded_image, RawProvenance,
};
use pixelogy_engine::skeleton::{analyze_skeleton_sholl, SkeletonParams, SkeletonReport};
use pixelogy_engine::spatial::{
    compute_cross_nnd, compute_ripley_k_l, extract_cell_table, SpatialPoint,
};
use pixelogy_engine::tracking::{track_objects_lap, TrackedDetection, TrackingParams};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

/// Safe decoded byte ceiling inside 32-bit WebAssembly linear memory (96 MiB raw pixels).
/// Prevents `RuntimeError: unreachable` OOM traps when large images (e.g. 8000x6000 RGB = 144 MiB
/// raw / >1.1 GiB f64 working buffers) are passed into browser/Node WASM.
pub const MAX_WASM_DECODED_BYTES: u64 = 96 * 1024 * 1024;
/// Safe single-plane pixel ceiling for WASM 2D analysis kernels (32M pixels).
pub const MAX_WASM_ANALYSIS_PIXELS: u64 = 32_000_000;

/// Pure-Rust check verifying that a 2D image buffer fits within safe WebAssembly memory bounds.
pub fn check_wasm_buffer_budget(
    width: usize,
    height: usize,
    samples_per_pixel: usize,
    bytes_per_sample: usize,
) -> Result<(), String> {
    let pixels = (width as u64).checked_mul(height as u64).ok_or_else(|| {
        format!("WASM_MEMORY_LIMIT_EXCEEDED: image dimensions {width}x{height} overflow u64")
    })?;
    let spp = samples_per_pixel.max(1) as u64;
    let bps = bytes_per_sample.max(1) as u64;
    let raw_bytes = pixels
        .checked_mul(spp)
        .and_then(|v| v.checked_mul(bps))
        .ok_or_else(|| {
            format!("WASM_MEMORY_LIMIT_EXCEEDED: image byte size {width}x{height}x{spp}x{bps} overflows u64")
        })?;
    if pixels > MAX_WASM_ANALYSIS_PIXELS || raw_bytes > MAX_WASM_DECODED_BYTES {
        let mib = (raw_bytes as f64) / (1024.0 * 1024.0);
        return Err(format!(
            "WASM_MEMORY_LIMIT_EXCEEDED: image {width}x{height} ({pixels} px, ~{mib:.1} MiB raw) exceeds WebAssembly safe ceiling ({MAX_WASM_ANALYSIS_PIXELS} px / {} MiB). Use native Desktop, pixelogy-hpc, or tiled pyramid streaming.",
            MAX_WASM_DECODED_BYTES / (1024 * 1024)
        ));
    }
    Ok(())
}

/// Inspect image container header dimensions before decoding so oversized inputs fail cleanly
/// with a structured `WASM_MEMORY_LIMIT_EXCEEDED` error rather than triggering a WASM `unreachable` OOM trap.
pub fn preflight_decode_bytes_budget(bytes: &[u8]) -> Result<(), String> {
    preflight_decode_bytes_budget_with_hint(bytes, None)
}

/// Format-aware preflight memory budget inspector covering PNG (including indexed palette
/// expansion), JPEG SOF headers, BMP DIB/CORE headers, single- & multi-frame GIF streams,
/// NIfTI-1/2 (`.nii` & `.nii.gz`), multi-page Classic TIFF / BigTIFF / OME-TIFF / ImageJ
/// contiguous stacks, and structural WSI pyramid level selection for `.svs` & `.ndpi`.
pub fn preflight_decode_bytes_budget_with_hint(
    bytes: &[u8],
    filename_hint: Option<&str>,
) -> Result<(), String> {
    // 1. PNG IHDR header: signature (8) + length (4) + "IHDR" (4) + width (4) + height (4) + depth (1) + color_type (1)
    if bytes.len() >= 26
        && bytes[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
        && &bytes[12..16] == b"IHDR"
    {
        let width = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]) as usize;
        let height = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]) as usize;
        if width > 0 && height > 0 {
            let bit_depth = bytes[24];
            let color_type = bytes[25];
            // Note: ColorType::Indexed (3) expands palette indices to 3-channel RGB (plus separate display alpha if tRNS).
            let spp = match color_type {
                0 => 1usize,
                4 => 2usize,
                2 | 3 => 3usize,
                6 => 4usize,
                _ => 3usize,
            };
            let bps = if bit_depth > 8 { 2usize } else { 1usize };
            return check_wasm_buffer_budget(width, height, spp, bps);
        }
        return Ok(());
    }

    // 2. JPEG SOF0..SOF15 header inspection (excluding DHT 0xC4, JPG 0xC8, DAC 0xCC)
    if bytes.len() >= 4 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return preflight_jpeg_budget(bytes);
    }

    // 3. BMP BITMAPCOREHEADER (12-byte) & BITMAPINFOHEADER+ (>=40-byte) inspection
    if bytes.len() >= 26 && &bytes[0..2] == b"BM" {
        return preflight_bmp_budget(bytes);
    }

    // 4. GIF87a / GIF89a logical screen & multi-frame image descriptor inspection
    if bytes.len() >= 13 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return preflight_gif_budget(bytes);
    }

    // 5. NIfTI-1 (348-byte) & NIfTI-2 (540-byte) raw `.nii` and gzipped `.nii.gz`
    if pixelogy_codecs::medical::is_nifti_raw_magic(bytes) {
        return preflight_nifti_header_budget(bytes);
    }
    if bytes.len() >= 18
        && bytes[0] == 0x1F
        && bytes[1] == 0x8B
        && pixelogy_codecs::medical::is_nifti_magic(bytes)
    {
        if let Some(hdr) = inflate_gzip_prefix(bytes, 544) {
            if pixelogy_codecs::medical::is_nifti_raw_magic(&hdr) {
                preflight_nifti_header_budget(&hdr)?;
            }
        }
        let isize_off = bytes.len() - 4;
        let gz_isize = u32::from_le_bytes([
            bytes[isize_off],
            bytes[isize_off + 1],
            bytes[isize_off + 2],
            bytes[isize_off + 3],
        ]) as u64;
        if gz_isize > MAX_WASM_DECODED_BYTES + 65_536 {
            let mib = (gz_isize as f64) / (1024.0 * 1024.0);
            return Err(format!(
                "WASM_MEMORY_LIMIT_EXCEEDED: gzipped NIfTI stream (~{mib:.1} MiB uncompressed) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
                MAX_WASM_DECODED_BYTES / (1024 * 1024)
            ));
        }
        return Ok(());
    }

    // 6. Classic TIFF / BigTIFF / OME-TIFF / ImageJ TIFF / SVS / NDPI multi-IFD inspection
    if bytes.len() >= 8 && (&bytes[0..2] == b"II" || &bytes[0..2] == b"MM") {
        let ver = if &bytes[0..2] == b"II" {
            u16::from_le_bytes([bytes[2], bytes[3]])
        } else {
            u16::from_be_bytes([bytes[2], bytes[3]])
        };
        if ver == 42 || ver == 43 {
            return preflight_tiff_family_budget(bytes, filename_hint);
        }
    }

    Ok(())
}

fn preflight_jpeg_budget(bytes: &[u8]) -> Result<(), String> {
    let mut pos = 2usize;
    while pos < bytes.len() {
        if bytes[pos] != 0xFF {
            pos += 1;
            continue;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if marker == 0x00 || marker == 0x01 || marker == 0xD8 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        let is_sof = matches!(
            marker,
            0xC0..=0xC3 | 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF
        );
        if is_sof && seg_len >= 8 {
            let precision = bytes[pos + 2];
            let height = u16::from_be_bytes([bytes[pos + 3], bytes[pos + 4]]) as usize;
            let width = u16::from_be_bytes([bytes[pos + 5], bytes[pos + 6]]) as usize;
            let components = bytes[pos + 7] as usize;
            if width > 0 && height > 0 {
                // `decode_jpeg` outputs 1-channel grayscale or 3-channel RGB.
                let spp = if components <= 1 { 1usize } else { 3usize };
                let bps = if precision > 8 { 2usize } else { 1usize };
                return check_wasm_buffer_budget(width, height, spp, bps);
            }
            return Ok(());
        }
        pos += seg_len;
    }
    Ok(())
}

fn preflight_bmp_budget(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 26 {
        return Ok(());
    }
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]);
    let (width, height, bpp) = if dib_size == 12 {
        let w = u16::from_le_bytes([bytes[18], bytes[19]]) as usize;
        let h = u16::from_le_bytes([bytes[20], bytes[21]]) as usize;
        let b = u16::from_le_bytes([bytes[24], bytes[25]]);
        (w, h, b)
    } else if dib_size >= 40 && bytes.len() >= 30 {
        let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
        let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
        let b = u16::from_le_bytes([bytes[28], bytes[29]]);
        if raw_w <= 0 || raw_h == 0 {
            return Ok(());
        }
        (raw_w as usize, raw_h.unsigned_abs() as usize, b)
    } else {
        return Ok(());
    };
    if width > 0 && height > 0 {
        let spp = if bpp >= 16 { 3usize } else { 1usize };
        check_wasm_buffer_budget(width, height, spp, 1)?;
    }
    Ok(())
}

fn preflight_gif_budget(bytes: &[u8]) -> Result<(), String> {
    let width = u16::from_le_bytes([bytes[6], bytes[7]]) as usize;
    let height = u16::from_le_bytes([bytes[8], bytes[9]]) as usize;
    if width == 0 || height == 0 {
        return Ok(());
    }
    // `decode_gif` allocates a full `width * height * 4` RGBA compositing canvas.
    check_wasm_buffer_budget(width, height, 4, 1)?;

    let packed = bytes[10];
    let mut pos = 13usize;
    let mut gct_is_gray = true;
    if (packed & 0x80) != 0 {
        let gct_entries = 1usize << ((packed & 0x07) + 1);
        let gct_bytes = gct_entries.saturating_mul(3);
        if pos + gct_bytes > bytes.len() {
            return Ok(());
        }
        for rgb in bytes[pos..pos + gct_bytes].chunks_exact(3) {
            if rgb[0] != rgb[1] || rgb[1] != rgb[2] {
                gct_is_gray = false;
                break;
            }
        }
        pos += gct_bytes;
    } else {
        gct_is_gray = false;
    }

    let mut total_plane_bytes = 0u64;
    let mut frame_count = 0usize;
    while pos < bytes.len() {
        let introducer = bytes[pos];
        pos += 1;
        match introducer {
            0x3B => break,
            0x21 => {
                if pos >= bytes.len() {
                    break;
                }
                pos += 1; // extension label
                while pos < bytes.len() {
                    let sub_len = bytes[pos] as usize;
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sub_len);
                }
            }
            0x2C => {
                if pos + 9 > bytes.len() {
                    break;
                }
                let flags = bytes[pos + 8];
                pos += 9;
                let mut frame_gray = gct_is_gray;
                if (flags & 0x80) != 0 {
                    let lct_entries = 1usize << ((flags & 0x07) + 1);
                    let lct_bytes = lct_entries.saturating_mul(3);
                    if pos + lct_bytes > bytes.len() {
                        break;
                    }
                    frame_gray = true;
                    for rgb in bytes[pos..pos + lct_bytes].chunks_exact(3) {
                        if rgb[0] != rgb[1] || rgb[1] != rgb[2] {
                            frame_gray = false;
                            break;
                        }
                    }
                    pos += lct_bytes;
                }
                frame_count += 1;
                let spp = if frame_gray { 1u64 } else { 3u64 };
                let frame_bytes = (width as u64)
                    .saturating_mul(height as u64)
                    .saturating_mul(spp);
                total_plane_bytes = total_plane_bytes.saturating_add(frame_bytes);
                if total_plane_bytes > MAX_WASM_DECODED_BYTES {
                    let mib = (total_plane_bytes as f64) / (1024.0 * 1024.0);
                    return Err(format!(
                        "WASM_MEMORY_LIMIT_EXCEEDED: multi-frame GIF {width}x{height} ({frame_count}+ frames, ~{mib:.1} MiB raw) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
                        MAX_WASM_DECODED_BYTES / (1024 * 1024)
                    ));
                }
                if pos >= bytes.len() {
                    break;
                }
                pos += 1; // LZW minimum code size
                while pos < bytes.len() {
                    let sub_len = bytes[pos] as usize;
                    pos += 1;
                    if sub_len == 0 {
                        break;
                    }
                    pos = pos.saturating_add(sub_len);
                }
            }
            _ => break,
        }
    }
    Ok(())
}

fn read_nifti_i16(bytes: &[u8], off: usize, be: bool) -> Option<i16> {
    let s = bytes.get(off..off + 2)?;
    Some(if be {
        i16::from_be_bytes([s[0], s[1]])
    } else {
        i16::from_le_bytes([s[0], s[1]])
    })
}

fn read_nifti_i64(bytes: &[u8], off: usize, be: bool) -> Option<i64> {
    let s = bytes.get(off..off + 8)?;
    Some(if be {
        i64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    } else {
        i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn read_nifti_f32(bytes: &[u8], off: usize, be: bool) -> Option<f32> {
    let s = bytes.get(off..off + 4)?;
    Some(if be {
        f32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        f32::from_le_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_nifti_f64(bytes: &[u8], off: usize, be: bool) -> Option<f64> {
    let s = bytes.get(off..off + 8)?;
    Some(if be {
        f64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    } else {
        f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn preflight_nifti_header_budget(bytes: &[u8]) -> Result<(), String> {
    if bytes.len() < 348 {
        return Ok(());
    }
    let sz_le = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let sz_be = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let (dim, datatype, scl_slope, scl_inter) = if sz_le == 348 || sz_be == 348 {
        let be = sz_be == 348;
        let mut d = [0i64; 8];
        for (i, slot) in d.iter_mut().enumerate() {
            let Some(v) = read_nifti_i16(bytes, 40 + i * 2, be) else {
                return Ok(());
            };
            *slot = i64::from(v);
        }
        let Some(dt) = read_nifti_i16(bytes, 70, be) else {
            return Ok(());
        };
        let slope = f64::from(read_nifti_f32(bytes, 112, be).unwrap_or(0.0));
        let inter = f64::from(read_nifti_f32(bytes, 116, be).unwrap_or(0.0));
        (d, dt, slope, inter)
    } else if (sz_le == 540 || sz_be == 540) && bytes.len() >= 540 {
        let be = sz_be == 540;
        let Some(dt) = read_nifti_i16(bytes, 12, be) else {
            return Ok(());
        };
        let mut d = [0i64; 8];
        for (i, slot) in d.iter_mut().enumerate() {
            let Some(v) = read_nifti_i64(bytes, 16 + i * 8, be) else {
                return Ok(());
            };
            *slot = v;
        }
        let slope = read_nifti_f64(bytes, 176, be).unwrap_or(0.0);
        let inter = read_nifti_f64(bytes, 184, be).unwrap_or(0.0);
        (d, dt, slope, inter)
    } else {
        return Ok(());
    };

    let ndim = dim[0];
    if !(2..=7).contains(&ndim) || dim[1] <= 0 || dim[2] <= 0 {
        return Ok(());
    }
    let map_overflow = |_: std::num::TryFromIntError| {
        "WASM_MEMORY_LIMIT_EXCEEDED: NIfTI dimension overflows WebAssembly usize".to_string()
    };
    let dim_x = usize::try_from(dim[1]).map_err(map_overflow)?;
    let dim_y = usize::try_from(dim[2]).map_err(map_overflow)?;
    let dim_z = if ndim >= 3 && dim[3] > 0 {
        usize::try_from(dim[3]).map_err(map_overflow)?
    } else {
        1
    };
    let dim_t = if ndim >= 4 && dim[4] > 0 {
        usize::try_from(dim[4]).map_err(map_overflow)?
    } else {
        1
    };
    let dim_c = if ndim >= 5 && dim[5] > 0 {
        usize::try_from(dim[5]).map_err(map_overflow)?
    } else {
        1
    };

    let apply_scaling = datatype != 128
        && scl_slope.is_finite()
        && scl_inter.is_finite()
        && scl_slope != 0.0
        && ((scl_slope - 1.0).abs() > 1e-12 || scl_inter.abs() > 1e-12);
    let (spp, out_bps): (usize, usize) = match datatype {
        128 => (3, 1),                             // RGB24
        2 if !apply_scaling => (1, 1),             // UINT8
        256 | 4 | 512 if !apply_scaling => (1, 2), // INT8 (-> I16), INT16, UINT16
        _ => (1, 4), // INT32, UINT32, FLOAT32, FLOAT64, or scaled -> F32
    };

    check_wasm_buffer_budget(dim_x, dim_y, spp, out_bps)?;
    let total_planes = (dim_z as u64)
        .checked_mul(dim_t as u64)
        .and_then(|v| v.checked_mul(dim_c as u64))
        .ok_or_else(|| "WASM_MEMORY_LIMIT_EXCEEDED: NIfTI plane count overflows u64".to_string())?;
    let total_bytes = (dim_x as u64)
        .checked_mul(dim_y as u64)
        .and_then(|v| v.checked_mul(total_planes))
        .and_then(|v| v.checked_mul(spp as u64))
        .and_then(|v| v.checked_mul(out_bps as u64))
        .ok_or_else(|| {
            "WASM_MEMORY_LIMIT_EXCEEDED: NIfTI volume byte size overflows u64".to_string()
        })?;
    if total_bytes > MAX_WASM_DECODED_BYTES {
        let mib = (total_bytes as f64) / (1024.0 * 1024.0);
        return Err(format!(
            "WASM_MEMORY_LIMIT_EXCEEDED: NIfTI volume {dim_x}x{dim_y}x{total_planes} (~{mib:.1} MiB decoded) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
            MAX_WASM_DECODED_BYTES / (1024 * 1024)
        ));
    }
    Ok(())
}

/// Pure-Rust RFC 1952 / RFC 1951 prefix inflater that extracts up to `max_out` uncompressed bytes
/// from a gzip stream (used to inspect `.nii.gz` NIfTI-1/2 headers before full decompression).
fn inflate_gzip_prefix(gz: &[u8], max_out: usize) -> Option<Vec<u8>> {
    if gz.len() < 18 || gz[0] != 0x1F || gz[1] != 0x8B || gz[2] != 8 {
        return None;
    }
    let flg = gz[3];
    if (flg & 0xE0) != 0 {
        return None;
    }
    let mut pos = 10usize;
    if (flg & 0x04) != 0 {
        let xlen = u16::from_le_bytes([*gz.get(pos)?, *gz.get(pos + 1)?]) as usize;
        pos = pos.checked_add(2)?.checked_add(xlen)?;
    }
    if (flg & 0x08) != 0 {
        while *gz.get(pos)? != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x10) != 0 {
        while *gz.get(pos)? != 0 {
            pos += 1;
        }
        pos += 1;
    }
    if (flg & 0x02) != 0 {
        pos = pos.checked_add(2)?;
    }
    let deflate = gz.get(pos..gz.len().saturating_sub(8))?;
    inflate_raw_deflate_prefix(deflate, max_out)
}

struct DeflateBitReader<'a> {
    data: &'a [u8],
    byte_pos: usize,
    bit_buf: u64,
    bit_cnt: u32,
}

impl<'a> DeflateBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            byte_pos: 0,
            bit_buf: 0,
            bit_cnt: 0,
        }
    }

    fn ensure(&mut self, n: u32) -> bool {
        while self.bit_cnt < n {
            let Some(&b) = self.data.get(self.byte_pos) else {
                return false;
            };
            self.byte_pos += 1;
            self.bit_buf |= u64::from(b) << self.bit_cnt;
            self.bit_cnt += 8;
        }
        true
    }

    fn read_bits(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        if !self.ensure(n) {
            return None;
        }
        let val = (self.bit_buf & ((1u64 << n) - 1)) as u32;
        self.bit_buf >>= n;
        self.bit_cnt -= n;
        Some(val)
    }

    fn align_byte(&mut self) {
        let drop = self.bit_cnt & 7;
        self.bit_buf >>= drop;
        self.bit_cnt -= drop;
    }
}

struct HuffTable {
    counts: [u16; 16],
    symbols: Vec<u16>,
}

impl HuffTable {
    fn build(lengths: &[u8]) -> Option<Self> {
        let mut counts = [0u16; 16];
        for &len in lengths {
            if len as usize >= 16 {
                return None;
            }
            if len > 0 {
                counts[len as usize] = counts[len as usize].checked_add(1)?;
            }
        }
        let mut offsets = [0u16; 16];
        let mut total = 0u16;
        for bits in 1..16 {
            offsets[bits] = total;
            total = total.checked_add(counts[bits])?;
        }
        let mut symbols = vec![0u16; usize::from(total)];
        for (sym, &len) in lengths.iter().enumerate() {
            if len > 0 {
                let idx = usize::from(offsets[len as usize]);
                offsets[len as usize] += 1;
                symbols[idx] = u16::try_from(sym).ok()?;
            }
        }
        Some(Self { counts, symbols })
    }

    fn decode(&self, br: &mut DeflateBitReader<'_>) -> Option<u16> {
        let mut code = 0i32;
        let mut first = 0i32;
        let mut index = 0i32;
        for bits in 1..16 {
            let bit = br.read_bits(1)? as i32;
            code = (code << 1) | bit;
            let count = i32::from(self.counts[bits]);
            if code - count < first {
                let sym_idx = usize::try_from(index + (code - first)).ok()?;
                return self.symbols.get(sym_idx).copied();
            }
            index += count;
            first = (first + count) << 1;
        }
        None
    }
}

fn inflate_raw_deflate_prefix(deflate: &[u8], max_out: usize) -> Option<Vec<u8>> {
    const LEN_BASE: [usize; 29] = [
        3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115,
        131, 163, 195, 227, 258,
    ];
    const LEN_EXTRA: [u32; 29] = [
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
    ];
    const DIST_BASE: [usize; 30] = [
        1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
        2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
    ];
    const DIST_EXTRA: [u32; 30] = [
        0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12,
        13, 13,
    ];
    const CL_ORDER: [usize; 19] = [
        16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
    ];

    let mut br = DeflateBitReader::new(deflate);
    // Keep a sliding window large enough for 32 KiB back-references plus `max_out`.
    let mut out = Vec::with_capacity(max_out.min(4096));
    loop {
        if out.len() >= max_out {
            out.truncate(max_out);
            return Some(out);
        }
        let bfinal = br.read_bits(1)?;
        let btype = br.read_bits(2)?;
        match btype {
            0 => {
                br.align_byte();
                let len = br.read_bits(16)? as usize;
                let nlen = br.read_bits(16)? as usize;
                if (len ^ 0xFFFF) != nlen {
                    return None;
                }
                for _ in 0..len {
                    let b = br.read_bits(8)? as u8;
                    out.push(b);
                    if out.len() >= max_out {
                        return Some(out);
                    }
                }
            }
            1 | 2 => {
                let (lit_table, dist_table) = if btype == 1 {
                    let mut lit_lens = [0u8; 288];
                    lit_lens[0..144].fill(8);
                    lit_lens[144..256].fill(9);
                    lit_lens[256..280].fill(7);
                    lit_lens[280..288].fill(8);
                    let dist_lens = [5u8; 32];
                    (HuffTable::build(&lit_lens)?, HuffTable::build(&dist_lens)?)
                } else {
                    let hlit = (br.read_bits(5)? as usize) + 257;
                    let hdist = (br.read_bits(5)? as usize) + 1;
                    let hclen = (br.read_bits(4)? as usize) + 4;
                    if hlit > 286 || hdist > 30 {
                        return None;
                    }
                    let mut cl_lens = [0u8; 19];
                    for &ord in CL_ORDER.iter().take(hclen) {
                        cl_lens[ord] = br.read_bits(3)? as u8;
                    }
                    let cl_table = HuffTable::build(&cl_lens)?;
                    let total_codes = hlit + hdist;
                    let mut code_lens = Vec::with_capacity(total_codes);
                    while code_lens.len() < total_codes {
                        let sym = cl_table.decode(&mut br)?;
                        match sym {
                            0..=15 => code_lens.push(sym as u8),
                            16 => {
                                let prev = *code_lens.last()?;
                                let rep = ((br.read_bits(2)? as usize) + 3)
                                    .min(total_codes - code_lens.len());
                                code_lens.resize(code_lens.len() + rep, prev);
                            }
                            17 => {
                                let rep = ((br.read_bits(3)? as usize) + 3)
                                    .min(total_codes - code_lens.len());
                                code_lens.resize(code_lens.len() + rep, 0);
                            }
                            18 => {
                                let rep = ((br.read_bits(7)? as usize) + 11)
                                    .min(total_codes - code_lens.len());
                                code_lens.resize(code_lens.len() + rep, 0);
                            }
                            _ => return None,
                        }
                    }
                    (
                        HuffTable::build(&code_lens[..hlit])?,
                        HuffTable::build(&code_lens[hlit..])?,
                    )
                };

                loop {
                    let sym = lit_table.decode(&mut br)?;
                    if sym < 256 {
                        out.push(sym as u8);
                        if out.len() >= max_out {
                            return Some(out);
                        }
                    } else if sym == 256 {
                        break;
                    } else {
                        let l_idx = usize::from(sym - 257);
                        if l_idx >= LEN_BASE.len() {
                            return None;
                        }
                        let length = LEN_BASE[l_idx] + (br.read_bits(LEN_EXTRA[l_idx])? as usize);
                        let d_sym = usize::from(dist_table.decode(&mut br)?);
                        if d_sym >= DIST_BASE.len() {
                            return None;
                        }
                        let dist = DIST_BASE[d_sym] + (br.read_bits(DIST_EXTRA[d_sym])? as usize);
                        if dist == 0 || dist > out.len() {
                            return None;
                        }
                        for _ in 0..length {
                            let b = out[out.len() - dist];
                            out.push(b);
                            if out.len() >= max_out {
                                return Some(out);
                            }
                        }
                    }
                }
            }
            _ => return None,
        }
        if bfinal == 1 {
            break;
        }
    }
    Some(out)
}

fn is_wsi_structural_pyramid_ifd(
    bytes: &[u8],
    base: &pixelogy_codecs::tiff_io::TiffIfd,
    ifd: &pixelogy_codecs::tiff_io::TiffIfd,
    idx: usize,
    is_ndpi: bool,
) -> bool {
    let desc_lower = ifd
        .tag_ascii(bytes, pixelogy_codecs::tiff_io::TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default()
        .to_ascii_lowercase();
    if desc_lower.contains("label")
        || desc_lower.contains("macro")
        || desc_lower.contains("overview")
        || desc_lower.contains("thumbnail")
        || (is_ndpi && desc_lower.contains("map"))
    {
        return false;
    }
    if is_ndpi {
        if let Some(lens) = ifd.tag_f64(bytes, pixelogy_codecs::tiff_io::TAG_NDPI_SOURCE_LENS) {
            if lens <= 0.0 {
                return false;
            }
        }
    }
    if idx == 1 && !ifd.is_tiled() {
        return false;
    }
    if ifd.width == 0 || ifd.height == 0 || ifd.width >= base.width || ifd.height >= base.height {
        return false;
    }
    if (base.width > 512 || base.height > 512) && !ifd.is_tiled() {
        return false;
    }
    let expected_w_from_y =
        f64::from(base.width) * (f64::from(ifd.height) / f64::from(base.height));
    let expected_h_from_x = f64::from(base.height) * (f64::from(ifd.width) / f64::from(base.width));
    if !expected_w_from_y.is_finite() || !expected_h_from_x.is_finite() {
        return false;
    }
    let w_ok =
        (f64::from(ifd.width) - expected_w_from_y).abs() <= (expected_w_from_y * 0.05).max(1.5);
    let h_ok =
        (f64::from(ifd.height) - expected_h_from_x).abs() <= (expected_h_from_x * 0.05).max(1.5);
    w_ok && h_ok
}

fn ifd_sample_bytes(
    ifd: &pixelogy_codecs::tiff_io::TiffIfd,
    format: pixelogy_codecs::DetectedFormat,
) -> usize {
    if format == pixelogy_codecs::DetectedFormat::CytivaGel {
        return 4; // MD square-root compressed 16-bit decodes to f32
    }
    let bps = usize::from(ifd.primary_bits_per_sample())
        .max(8)
        .div_ceil(8);
    if ifd.is_signed_8bit() {
        bps.max(2)
    } else {
        bps
    }
}

fn parse_imagej_kv_usize(desc: &str, key: &str) -> Option<usize> {
    for line in desc.lines() {
        if let Some((k, v)) = line.trim().split_once('=') {
            if k.trim() == key {
                return v.trim().parse::<usize>().ok();
            }
        }
    }
    None
}

fn preflight_tiff_family_budget(bytes: &[u8], filename_hint: Option<&str>) -> Result<(), String> {
    let Ok(doc) = pixelogy_codecs::tiff_io::TiffDocument::parse(bytes) else {
        return Ok(());
    };
    if doc.ifds.is_empty() {
        return Ok(());
    }
    let sniff = sniff_format(bytes, filename_hint);

    // Whole-slide Aperio SVS & Hamamatsu NDPI select the highest-resolution structural pyramid
    // IFD that fits within `MAX_DECODED_IMAGE_BYTES` (512 MiB). Validate that exact chosen IFD
    // against the WASM budget so fake single-IFD `"Aperio Image Library"` files cannot bypass it.
    if matches!(
        sniff.format,
        pixelogy_codecs::DetectedFormat::AperioSvs | pixelogy_codecs::DetectedFormat::HamamatsuNdpi
    ) {
        let is_ndpi = sniff.format == pixelogy_codecs::DetectedFormat::HamamatsuNdpi;
        let base = &doc.ifds[0];
        let mut candidates: Vec<(usize, usize, u64)> = vec![(
            0usize,
            0usize,
            u64::from(base.width).saturating_mul(u64::from(base.height)),
        )];
        let mut level_counter = 1usize;
        for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
            if is_wsi_structural_pyramid_ifd(bytes, base, ifd, idx, is_ndpi) {
                let area = u64::from(ifd.width).saturating_mul(u64::from(ifd.height));
                candidates.push((level_counter, idx, area));
                level_counter += 1;
            }
        }
        candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

        let selected = candidates.iter().find(|&&(_, ifd_idx, _)| {
            doc.ifds
                .get(ifd_idx)
                .and_then(pixelogy_codecs::tiff_io::estimate_ifd_decoded_bytes)
                .is_some_and(|b| b <= pixelogy_codecs::tiff_io::MAX_DECODED_IMAGE_BYTES)
        });
        let Some(&(_, chosen_ifd_idx, _)) = selected else {
            return Err(format!(
                "WASM_MEMORY_LIMIT_EXCEEDED: WSI slide {}x{} has no pyramid tier within WebAssembly safe ceiling ({} MiB). Use native Desktop, pixelogy-hpc, or tiled pyramid streaming.",
                base.width,
                base.height,
                MAX_WASM_DECODED_BYTES / (1024 * 1024)
            ));
        };
        let chosen = &doc.ifds[chosen_ifd_idx];
        let bps = ifd_sample_bytes(chosen, sniff.format);
        return check_wasm_buffer_budget(
            chosen.width as usize,
            chosen.height as usize,
            usize::from(chosen.samples_per_pixel.max(1)),
            bps,
        );
    }

    // OME-XML logical dimension & total hyperstack volume budget check
    let ifd0 = &doc.ifds[0];
    if let Some(desc0) = ifd0.tag_ascii(bytes, pixelogy_codecs::tiff_io::TAG_IMAGE_DESCRIPTION) {
        if (desc0.contains("<OME") || sniff.format == pixelogy_codecs::DetectedFormat::OmeTiff)
            && desc0.contains("Pixels")
        {
            if let Ok(ome) = pixelogy_codecs::ome::parse_ome_xml(&desc0) {
                if ome.size_x > 0 && ome.size_y > 0 {
                    let ome_bps = match ome.pixel_type {
                        Some(pixelogy_codecs::PixelType::U8) => 1usize,
                        Some(
                            pixelogy_codecs::PixelType::U12
                            | pixelogy_codecs::PixelType::U16
                            | pixelogy_codecs::PixelType::I16,
                        ) => 2usize,
                        Some(
                            pixelogy_codecs::PixelType::F16
                            | pixelogy_codecs::PixelType::F32
                            | pixelogy_codecs::PixelType::F64,
                        ) => 4usize,
                        None => ifd_sample_bytes(ifd0, sniff.format),
                    };
                    check_wasm_buffer_budget(ome.size_x as usize, ome.size_y as usize, 1, ome_bps)?;
                    let total_planes = (ome.size_z.max(1) as u64)
                        .checked_mul(ome.size_c.max(1) as u64)
                        .and_then(|v| v.checked_mul(ome.size_t.max(1) as u64))
                        .ok_or_else(|| {
                            "WASM_MEMORY_LIMIT_EXCEEDED: OME-TIFF plane count overflows u64"
                                .to_string()
                        })?;
                    let total_ome_bytes = (ome.size_x as u64)
                        .checked_mul(ome.size_y as u64)
                        .and_then(|v| v.checked_mul(total_planes))
                        .and_then(|v| v.checked_mul(ome_bps as u64))
                        .ok_or_else(|| {
                            "WASM_MEMORY_LIMIT_EXCEEDED: OME-TIFF total byte size overflows u64"
                                .to_string()
                        })?;
                    if total_ome_bytes > MAX_WASM_DECODED_BYTES {
                        let mib = (total_ome_bytes as f64) / (1024.0 * 1024.0);
                        return Err(format!(
                            "WASM_MEMORY_LIMIT_EXCEEDED: OME-TIFF hyperstack {}x{} ({total_planes} planes, ~{mib:.1} MiB raw) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
                            ome.size_x,
                            ome.size_y,
                            MAX_WASM_DECODED_BYTES / (1024 * 1024)
                        ));
                    }
                }
            }
        }

        // ImageJ single-IFD contiguous raw stack check (`ImageJ=...\nimages=N`)
        if doc.ifds.len() == 1
            && (desc0.starts_with("ImageJ=")
                || sniff.format == pixelogy_codecs::DetectedFormat::ImageJTiff)
        {
            let ij_images = parse_imagej_kv_usize(&desc0, "images").unwrap_or_else(|| {
                let c = parse_imagej_kv_usize(&desc0, "channels").unwrap_or(1);
                let z = parse_imagej_kv_usize(&desc0, "slices").unwrap_or(1);
                let t = parse_imagej_kv_usize(&desc0, "frames").unwrap_or(1);
                c.saturating_mul(z).saturating_mul(t)
            });
            if ij_images > 1 {
                let bps = ifd_sample_bytes(ifd0, sniff.format);
                let spp = usize::from(ifd0.samples_per_pixel.max(1));
                check_wasm_buffer_budget(ifd0.width as usize, ifd0.height as usize, spp, bps)?;
                let stack_bytes = (ifd0.width as u64)
                    .checked_mul(ifd0.height as u64)
                    .and_then(|v| v.checked_mul(spp as u64))
                    .and_then(|v| v.checked_mul(bps as u64))
                    .and_then(|v| v.checked_mul(ij_images as u64))
                    .ok_or_else(|| {
                        "WASM_MEMORY_LIMIT_EXCEEDED: ImageJ stack byte size overflows u64"
                            .to_string()
                    })?;
                if stack_bytes > MAX_WASM_DECODED_BYTES {
                    let mib = (stack_bytes as f64) / (1024.0 * 1024.0);
                    return Err(format!(
                        "WASM_MEMORY_LIMIT_EXCEEDED: ImageJ stack {}x{}x{ij_images} (~{mib:.1} MiB raw) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
                        ifd0.width,
                        ifd0.height,
                        MAX_WASM_DECODED_BYTES / (1024 * 1024)
                    ));
                }
            }
        }
    }

    // Per-IFD and cumulative multi-page TIFF / BigTIFF decoded byte ceiling
    let has_full_res = doc.ifds.iter().any(|i| (i.new_subfile_type & 1) == 0);
    let mut cumulative_bytes = 0u64;
    let mut active_ifd_count = 0usize;
    for ifd in &doc.ifds {
        if has_full_res && (ifd.new_subfile_type & 1) != 0 {
            continue;
        }
        let spp = usize::from(ifd.samples_per_pixel.max(1));
        let bps = ifd_sample_bytes(ifd, sniff.format);
        check_wasm_buffer_budget(ifd.width as usize, ifd.height as usize, spp, bps)?;
        let plane_bytes = (ifd.width as u64)
            .checked_mul(ifd.height as u64)
            .and_then(|v| v.checked_mul(spp as u64))
            .and_then(|v| v.checked_mul(bps as u64))
            .ok_or_else(|| {
                "WASM_MEMORY_LIMIT_EXCEEDED: TIFF IFD byte size overflows u64".to_string()
            })?;
        cumulative_bytes = cumulative_bytes.checked_add(plane_bytes).ok_or_else(|| {
            "WASM_MEMORY_LIMIT_EXCEEDED: multi-page TIFF byte size overflows u64".to_string()
        })?;
        active_ifd_count += 1;
        if cumulative_bytes > MAX_WASM_DECODED_BYTES {
            let mib = (cumulative_bytes as f64) / (1024.0 * 1024.0);
            return Err(format!(
                "WASM_MEMORY_LIMIT_EXCEEDED: multi-page TIFF ({active_ifd_count}+ pages, ~{mib:.1} MiB raw) exceeds WebAssembly safe ceiling ({} MiB). Use native Desktop or pixelogy-hpc.",
                MAX_WASM_DECODED_BYTES / (1024 * 1024)
            ));
        }
    }

    Ok(())
}

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn validate_2d_len(width: usize, height: usize, actual_len: usize) -> Result<usize, JsValue> {
    let expected = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid 2D dimensions {width}x{height}")))?;
    if (expected as u64) > MAX_WASM_ANALYSIS_PIXELS {
        return Err(JsValue::from_str(&format!(
            "WASM_MEMORY_LIMIT_EXCEEDED: 2D plane {width}x{height} ({expected} px) exceeds WebAssembly safe ceiling ({MAX_WASM_ANALYSIS_PIXELS} px). Use tiled analysis or pixelogy-hpc."
        )));
    }
    if actual_len != expected {
        return Err(JsValue::from_str(&format!(
            "buffer length {actual_len} does not match {width}x{height} ({expected})"
        )));
    }
    Ok(expected)
}

fn deep_merge_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base_map), serde_json::Value::Object(overlay_map)) => {
            for (k, v) in overlay_map {
                match base_map.get_mut(&k) {
                    Some(existing) => deep_merge_json(existing, v),
                    None => {
                        base_map.insert(k, v);
                    }
                }
            }
        }
        (slot, value) => {
            *slot = value;
        }
    }
}

fn parse_partial_params<T>(raw: Option<String>) -> Result<T, JsValue>
where
    T: Serialize + serde::de::DeserializeOwned + Default,
{
    let mut base = serde_json::to_value(T::default()).map_err(to_js_err)?;
    if let Some(text) = raw {
        if !text.trim().is_empty() {
            let overlay: serde_json::Value = serde_json::from_str(&text).map_err(to_js_err)?;
            deep_merge_json(&mut base, overlay);
        }
    }
    serde_json::from_value(base).map_err(to_js_err)
}

fn plane_meta_value(index: usize, p: &ImagePlane) -> serde_json::Value {
    serde_json::json!({
        "index": index,
        "c": p.c,
        "z": p.z,
        "t": p.t,
        "width": p.width,
        "height": p.height,
        "samples_per_pixel": p.samples_per_pixel,
        "source_pixel_type": p.source_pixel_type,
        "effective_bit_depth": p.effective_bit_depth,
        "dtype": p.pixels.dtype_name(),
        "len": p.pixels.len(),
        "label": p.label,
    })
}

fn pixel_buffer_to_js_typed_array(buf: &PixelBuffer) -> JsValue {
    match buf {
        PixelBuffer::U8(v) => Uint8Array::from(v.as_slice()).into(),
        PixelBuffer::U16(v) => Uint16Array::from(v.as_slice()).into(),
        PixelBuffer::I16(v) => Int16Array::from(v.as_slice()).into(),
        PixelBuffer::F32(v) => Float32Array::from(v.as_slice()).into(),
    }
}

fn pixel_buffer_to_f64(buf: &PixelBuffer) -> Vec<f64> {
    match buf {
        PixelBuffer::U8(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PixelBuffer::U16(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PixelBuffer::I16(v) => v.iter().map(|&x| f64::from(x)).collect(),
        PixelBuffer::F32(v) => v.iter().map(|&x| f64::from(x)).collect(),
    }
}

fn compute_histogram_u8_rebinned(pixels: &[u8], num_bins: usize) -> Histogram {
    let mut hist = compute_histogram(&PixelBuffer::U8(pixels.to_vec()), 256);
    let nb = num_bins.clamp(2, 256);
    if nb == 256 {
        return hist;
    }
    if hist.count == 0 {
        hist.bins = vec![0u64; nb];
        hist.bin_edges = (0..=nb).map(|i| (i as f64) * 256.0 / (nb as f64)).collect();
        return hist;
    }
    let mut bins = vec![0u64; nb];
    let lo = hist.min;
    let hi = if hist.max > hist.min {
        hist.max
    } else {
        lo + 1.0
    };
    let span = hi - lo;
    for (v, &c) in hist.bins.iter().enumerate() {
        if c == 0 {
            continue;
        }
        let frac = ((v as f64) - lo) / span;
        let idx = ((frac * (nb as f64)).floor() as usize).min(nb - 1);
        bins[idx] += c;
    }
    let edges: Vec<f64> = (0..=nb)
        .map(|i| lo + span * (i as f64) / (nb as f64))
        .collect();
    hist.bins = bins;
    hist.bin_edges = edges;
    hist
}

fn plane_histogram_json(
    img: &DecodedImage,
    plane_index: usize,
    num_bins: usize,
) -> Result<String, JsValue> {
    let p = img
        .planes
        .get(plane_index)
        .ok_or_else(|| JsValue::from_str(&format!("plane index {plane_index} out of bounds")))?;
    let bins = num_bins.max(2);
    let hist = match &p.pixels {
        PixelBuffer::U8(v) => compute_histogram_u8_rebinned(v, bins),
        other => compute_histogram(other, bins),
    };
    serde_json::to_string(&hist).map_err(to_js_err)
}

fn plane_auto_contrast_json(
    img: &DecodedImage,
    plane_index: usize,
    low_pct: f64,
    high_pct: f64,
) -> Result<String, JsValue> {
    let p = img
        .planes
        .get(plane_index)
        .ok_or_else(|| JsValue::from_str(&format!("plane index {plane_index} out of bounds")))?;
    let bounds = auto_contrast_bounds(&p.pixels, low_pct, high_pct);
    serde_json::to_string(&bounds).map_err(to_js_err)
}

fn extract_interleaved_sample(buf: &PixelBuffer, spp: usize, sample: usize) -> PixelBuffer {
    match buf {
        PixelBuffer::U8(v) => {
            PixelBuffer::U8(v.chunks_exact(spp).map(|chunk| chunk[sample]).collect())
        }
        PixelBuffer::U16(v) => {
            PixelBuffer::U16(v.chunks_exact(spp).map(|chunk| chunk[sample]).collect())
        }
        PixelBuffer::I16(v) => {
            PixelBuffer::I16(v.chunks_exact(spp).map(|chunk| chunk[sample]).collect())
        }
        PixelBuffer::F32(v) => {
            PixelBuffer::F32(v.chunks_exact(spp).map(|chunk| chunk[sample]).collect())
        }
    }
}

fn detect_plane_saturation(p: &ImagePlane) -> SaturationReport {
    let w = p.width as usize;
    let h = p.height as usize;
    let spp = usize::from(p.samples_per_pixel.max(1));
    let expected_multi = w.checked_mul(h).and_then(|n| n.checked_mul(spp));
    if spp <= 1 || expected_multi != Some(p.pixels.len()) {
        return detect_saturation(&p.pixels, w, h, p.effective_bit_depth);
    }

    let mut combined: Option<SaturationReport> = None;
    for s in 0..spp {
        let ch_buf = extract_interleaved_sample(&p.pixels, spp, s);
        let mut rep = detect_saturation(&ch_buf, w, h, p.effective_bit_depth);
        if !rep.flat_top_plateau_detected && rep.saturated_pixel_count == 0 {
            rep.max_contiguous_plateau = 0;
        }
        combined = Some(match combined {
            None => rep,
            Some(mut acc) => {
                acc.total_pixels = acc.total_pixels.saturating_add(rep.total_pixels);
                acc.zero_pixel_count = acc.zero_pixel_count.saturating_add(rep.zero_pixel_count);
                acc.near_saturated_count = acc
                    .near_saturated_count
                    .saturating_add(rep.near_saturated_count);
                acc.saturated_pixel_count = acc
                    .saturated_pixel_count
                    .saturating_add(rep.saturated_pixel_count);
                acc.saturated_fraction = if acc.total_pixels > 0 {
                    (acc.saturated_pixel_count as f64) / (acc.total_pixels as f64)
                } else {
                    0.0
                };
                acc.max_value = acc.max_value.max(rep.max_value);
                acc.detector_ceiling = acc.detector_ceiling.min(rep.detector_ceiling);
                acc.inferred_effective_bit_depth = acc
                    .inferred_effective_bit_depth
                    .min(rep.inferred_effective_bit_depth);
                acc.max_contiguous_plateau =
                    acc.max_contiguous_plateau.max(rep.max_contiguous_plateau);
                acc.flat_top_plateau_detected |= rep.flat_top_plateau_detected;
                acc.severity = match (acc.severity, rep.severity) {
                    (pixelogy_engine::histogram::SaturationSeverity::Saturated, _)
                    | (_, pixelogy_engine::histogram::SaturationSeverity::Saturated) => {
                        pixelogy_engine::histogram::SaturationSeverity::Saturated
                    }
                    (pixelogy_engine::histogram::SaturationSeverity::NearSaturated, _)
                    | (_, pixelogy_engine::histogram::SaturationSeverity::NearSaturated) => {
                        pixelogy_engine::histogram::SaturationSeverity::NearSaturated
                    }
                    _ => pixelogy_engine::histogram::SaturationSeverity::None,
                };
                acc
            }
        });
    }
    combined.unwrap_or_else(|| detect_saturation(&p.pixels, w, h, p.effective_bit_depth))
}

fn plane_saturation_json(img: &DecodedImage, plane_index: usize) -> Result<String, JsValue> {
    let p = img
        .planes
        .get(plane_index)
        .ok_or_else(|| JsValue::from_str(&format!("plane index {plane_index} out of bounds")))?;
    let rep = detect_plane_saturation(p);
    serde_json::to_string(&rep).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Zero-Base64 Decoded Image & Generated Fixture Handles
// ---------------------------------------------------------------------------

/// Zero-base64 handle to a decoded multi-plane scientific image in WASM memory.
#[wasm_bindgen]
pub struct WasmDecodedImage {
    inner: DecodedImage,
    provenance: RawProvenance,
    png_alpha: Vec<u8>,
}

#[wasm_bindgen]
impl WasmDecodedImage {
    /// JSON-serialized `DecodedImageSummary`.
    pub fn summary_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.summary()).map_err(to_js_err)
    }

    /// JSON-serialized `RawProvenance` (SHA-256 + BLAKE3 overall & per-plane hashes).
    pub fn provenance_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.provenance).map_err(to_js_err)
    }

    /// Number of decoded 2D planes.
    pub fn plane_count(&self) -> usize {
        self.inner.planes.len()
    }

    /// Display opacity, separate from the raw planes and their provenance.
    pub fn png_display_alpha(&self) -> Uint8Array {
        Uint8Array::from(self.png_alpha.as_slice())
    }

    /// Plane dimensions & coordinates metadata JSON for plane `index`.
    pub fn plane_meta_json(&self, index: usize) -> Result<String, JsValue> {
        let p = self
            .inner
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        serde_json::to_string(&plane_meta_value(index, p)).map_err(to_js_err)
    }

    /// Extract raw pixels of plane `index` as a native JS TypedArray (`Uint8Array`, `Uint16Array`,
    /// `Int16Array`, or `Float32Array`) without base64 encoding.
    pub fn plane_pixels(&self, index: usize) -> Result<JsValue, JsValue> {
        let p = self
            .inner
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        Ok(pixel_buffer_to_js_typed_array(&p.pixels))
    }

    /// Extract canonical little-endian bytes for plane `index` (for WebGPU upload or hashing).
    pub fn plane_le_bytes(&self, index: usize) -> Result<Uint8Array, JsValue> {
        let p = self
            .inner
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        Ok(Uint8Array::from(p.pixels.to_le_bytes().as_slice()))
    }

    /// Compute exact histogram JSON for plane `plane_index`.
    pub fn histogram_json(&self, plane_index: usize, num_bins: usize) -> Result<String, JsValue> {
        plane_histogram_json(&self.inner, plane_index, num_bins)
    }

    /// Compute auto-contrast percentile bounds JSON for plane `plane_index`.
    pub fn auto_contrast_json(
        &self,
        plane_index: usize,
        low_pct: f64,
        high_pct: f64,
    ) -> Result<String, JsValue> {
        plane_auto_contrast_json(&self.inner, plane_index, low_pct, high_pct)
    }

    /// Run HiLo saturation detection JSON for plane `plane_index`.
    pub fn detect_saturation_json(&self, plane_index: usize) -> Result<String, JsValue> {
        plane_saturation_json(&self.inner, plane_index)
    }
}

/// Zero-base64 handle to a deterministically generated synthetic starter fixture.
#[wasm_bindgen]
pub struct WasmGeneratedFixture {
    inner: GeneratedFixture,
}

#[wasm_bindgen]
impl WasmGeneratedFixture {
    pub fn descriptor_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.descriptor).map_err(to_js_err)
    }

    pub fn summary_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.image.summary()).map_err(to_js_err)
    }

    pub fn provenance_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.provenance).map_err(to_js_err)
    }

    pub fn ground_truth_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.ground_truth).map_err(to_js_err)
    }

    pub fn plane_count(&self) -> usize {
        self.inner.image.planes.len()
    }

    pub fn plane_meta_json(&self, index: usize) -> Result<String, JsValue> {
        let p = self
            .inner
            .image
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        serde_json::to_string(&plane_meta_value(index, p)).map_err(to_js_err)
    }

    pub fn plane_pixels(&self, index: usize) -> Result<JsValue, JsValue> {
        let p = self
            .inner
            .image
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        Ok(pixel_buffer_to_js_typed_array(&p.pixels))
    }

    pub fn plane_le_bytes(&self, index: usize) -> Result<Uint8Array, JsValue> {
        let p = self
            .inner
            .image
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("plane index {index} out of bounds")))?;
        Ok(Uint8Array::from(p.pixels.to_le_bytes().as_slice()))
    }

    pub fn companion_count(&self) -> usize {
        self.inner.companion_images.len()
    }

    pub fn companion_summary_json(&self, companion_index: usize) -> Result<String, JsValue> {
        let c = self
            .inner
            .companion_images
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        serde_json::to_string(&c.summary()).map_err(to_js_err)
    }

    pub fn companion_provenance_json(&self, companion_index: usize) -> Result<String, JsValue> {
        let p = self
            .inner
            .companion_provenances
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        serde_json::to_string(p).map_err(to_js_err)
    }

    pub fn companion_plane_count(&self, companion_index: usize) -> Result<usize, JsValue> {
        let c = self
            .inner
            .companion_images
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        Ok(c.planes.len())
    }

    pub fn companion_plane_meta_json(
        &self,
        companion_index: usize,
        plane_index: usize,
    ) -> Result<String, JsValue> {
        let c = self
            .inner
            .companion_images
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        let p = c.planes.get(plane_index).ok_or_else(|| {
            JsValue::from_str(&format!(
                "companion plane index {plane_index} out of bounds"
            ))
        })?;
        serde_json::to_string(&plane_meta_value(plane_index, p)).map_err(to_js_err)
    }

    pub fn companion_plane_pixels(
        &self,
        companion_index: usize,
        plane_index: usize,
    ) -> Result<JsValue, JsValue> {
        let c = self
            .inner
            .companion_images
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        let p = c.planes.get(plane_index).ok_or_else(|| {
            JsValue::from_str(&format!(
                "companion plane index {plane_index} out of bounds"
            ))
        })?;
        Ok(pixel_buffer_to_js_typed_array(&p.pixels))
    }

    pub fn companion_plane_le_bytes(
        &self,
        companion_index: usize,
        plane_index: usize,
    ) -> Result<Uint8Array, JsValue> {
        let c = self
            .inner
            .companion_images
            .get(companion_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!("companion index {companion_index} out of bounds"))
            })?;
        let p = c.planes.get(plane_index).ok_or_else(|| {
            JsValue::from_str(&format!(
                "companion plane index {plane_index} out of bounds"
            ))
        })?;
        Ok(Uint8Array::from(p.pixels.to_le_bytes().as_slice()))
    }

    pub fn histogram_json(&self, plane_index: usize, num_bins: usize) -> Result<String, JsValue> {
        plane_histogram_json(&self.inner.image, plane_index, num_bins)
    }

    pub fn auto_contrast_json(
        &self,
        plane_index: usize,
        low_pct: f64,
        high_pct: f64,
    ) -> Result<String, JsValue> {
        plane_auto_contrast_json(&self.inner.image, plane_index, low_pct, high_pct)
    }

    pub fn detect_saturation_json(&self, plane_index: usize) -> Result<String, JsValue> {
        plane_saturation_json(&self.inner.image, plane_index)
    }
}

/// Zero-base64 handle to nuclear watershed (+ optional Voronoi cytoplasmic ring) label masks.
#[wasm_bindgen]
pub struct WasmSegmentationResult {
    width: usize,
    height: usize,
    object_count: u32,
    nuclei_labels: Vec<u32>,
    whole_cell_labels: Option<Vec<u32>>,
    cytoplasm_ring_labels: Option<Vec<u32>>,
}

#[wasm_bindgen]
impl WasmSegmentationResult {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn object_count(&self) -> u32 {
        self.object_count
    }

    pub fn nuclei_labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.nuclei_labels.as_slice())
    }

    pub fn whole_cell_labels_u32(&self) -> Option<Uint32Array> {
        self.whole_cell_labels
            .as_ref()
            .map(|v| Uint32Array::from(v.as_slice()))
    }

    pub fn cytoplasm_ring_labels_u32(&self) -> Option<Uint32Array> {
        self.cytoplasm_ring_labels
            .as_ref()
            .map(|v| Uint32Array::from(v.as_slice()))
    }

    pub fn summary_json(&self) -> Result<String, JsValue> {
        let mut le_bytes = Vec::with_capacity(self.nuclei_labels.len() * 4);
        for &l in &self.nuclei_labels {
            le_bytes.extend_from_slice(&l.to_le_bytes());
        }
        let summary = serde_json::json!({
            "width": self.width,
            "height": self.height,
            "object_count": self.object_count,
            "has_cytoplasm_rings": self.cytoplasm_ring_labels.is_some(),
            "labels_sha256": hash_bytes_sha256(&le_bytes),
        });
        serde_json::to_string(&summary).map_err(to_js_err)
    }
}

// ---------------------------------------------------------------------------
// Top-Level Codecs, Fixtures & Provenance Functions
// ---------------------------------------------------------------------------

/// Sniff format from magic bytes and optional filename hint, returning JSON `SniffResult`.
#[wasm_bindgen]
pub fn sniff_format_json(bytes: &[u8], filename_hint: Option<String>) -> Result<String, JsValue> {
    let result = sniff_format(bytes, filename_hint.as_deref());
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Sniff format returning a direct JS object via `serde-wasm-bindgen`.
#[wasm_bindgen]
pub fn sniff_format_js(bytes: &[u8], filename_hint: Option<String>) -> Result<JsValue, JsValue> {
    let result = sniff_format(bytes, filename_hint.as_deref());
    serde_wasm_bindgen::to_value(&result).map_err(to_js_err)
}

/// Decode raw bytes of any supported Tier-1 format into a `WasmDecodedImage` handle.
#[wasm_bindgen]
pub fn decode_bytes_wasm(
    bytes: &[u8],
    filename_hint: Option<String>,
) -> Result<WasmDecodedImage, JsValue> {
    preflight_decode_bytes_budget_with_hint(bytes, filename_hint.as_deref()).map_err(to_js_err)?;
    let inner = decode_bytes(bytes, filename_hint.as_deref()).map_err(to_js_err)?;
    let provenance = hash_decoded_image(&inner);
    Ok(WasmDecodedImage {
        inner,
        provenance,
        png_alpha: Vec::new(),
    })
}

/// Decode image bytes with a separate display mask for transparent PNGs.
#[wasm_bindgen]
pub fn decode_bytes_for_display_wasm(
    bytes: &[u8],
    filename_hint: Option<String>,
) -> Result<WasmDecodedImage, JsValue> {
    preflight_decode_bytes_budget_with_hint(bytes, filename_hint.as_deref()).map_err(to_js_err)?;
    let (inner, png_alpha) =
        decode_bytes_with_png_alpha(bytes, filename_hint.as_deref()).map_err(to_js_err)?;
    let provenance = hash_decoded_image(&inner);
    Ok(WasmDecodedImage {
        inner,
        provenance,
        png_alpha,
    })
}

/// List metadata descriptors for all 5 bundled deterministic starter fixtures as JSON.
#[wasm_bindgen]
pub fn list_fixtures_json() -> Result<String, JsValue> {
    let fixtures = list_fixtures();
    serde_json::to_string(&fixtures).map_err(to_js_err)
}

/// Generate any of the 5 deterministic starter fixtures by ID.
#[wasm_bindgen]
pub fn generate_fixture_wasm(id: &str) -> Result<WasmGeneratedFixture, JsValue> {
    let inner = generate_fixture(id).map_err(to_js_err)?;
    Ok(WasmGeneratedFixture { inner })
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct BytesProvenance {
    pub sha256: String,
    pub blake3: String,
    pub byte_len: usize,
}

/// Compute dual SHA-256 and BLAKE3 provenance digests over arbitrary raw bytes.
#[wasm_bindgen]
pub fn compute_bytes_provenance_json(bytes: &[u8]) -> Result<String, JsValue> {
    let prov = BytesProvenance {
        sha256: hash_bytes_sha256(bytes),
        blake3: hash_bytes_blake3(bytes),
        byte_len: bytes.len(),
    };
    serde_json::to_string(&prov).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Histograms, Auto-Contrast & HiLo Saturation
// ---------------------------------------------------------------------------

#[wasm_bindgen]
pub fn compute_histogram_u8_json(
    pixels: &[u8],
    num_bins: Option<usize>,
) -> Result<String, JsValue> {
    let hist = compute_histogram_u8_rebinned(pixels, num_bins.unwrap_or(256));
    serde_json::to_string(&hist).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn compute_histogram_u16_json(pixels: &[u16], num_bins: usize) -> Result<String, JsValue> {
    let buf = PixelBuffer::U16(pixels.to_vec());
    serde_json::to_string(&compute_histogram(&buf, num_bins.max(2))).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn compute_histogram_f32_json(pixels: &[f32], num_bins: usize) -> Result<String, JsValue> {
    let buf = PixelBuffer::F32(pixels.to_vec());
    serde_json::to_string(&compute_histogram(&buf, num_bins.max(2))).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn detect_saturation_u8_json(
    pixels: &[u8],
    width: usize,
    height: usize,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels.len())?;
    let buf = PixelBuffer::U8(pixels.to_vec());
    let rep = detect_saturation(&buf, width, height, 8);
    serde_json::to_string(&rep).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn detect_saturation_u16_json(
    pixels: &[u16],
    width: usize,
    height: usize,
    declared_bit_depth: u8,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels.len())?;
    let buf = PixelBuffer::U16(pixels.to_vec());
    let rep = detect_saturation(&buf, width, height, declared_bit_depth);
    serde_json::to_string(&rep).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn detect_saturation_i16_json(
    pixels: &[i16],
    width: usize,
    height: usize,
    declared_bit_depth: u8,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels.len())?;
    let buf = PixelBuffer::I16(pixels.to_vec());
    let rep = detect_saturation(&buf, width, height, declared_bit_depth);
    serde_json::to_string(&rep).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn detect_saturation_f32_json(
    pixels: &[f32],
    width: usize,
    height: usize,
    declared_bit_depth: u8,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels.len())?;
    let buf = PixelBuffer::F32(pixels.to_vec());
    let rep = detect_saturation(&buf, width, height, declared_bit_depth);
    serde_json::to_string(&rep).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Western Blot Densitometry & Normalization
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlotDensitometryParams {
    #[serde(default = "default_bg_radius")]
    pub background_radius_px: f64,
    #[serde(default)]
    pub light_background: bool,
    #[serde(default)]
    pub polarity: Option<PolarityMode>,
    #[serde(default = "default_true")]
    pub presmooth: bool,
    #[serde(default)]
    pub lane_tracking: LaneTrackingParams,
    #[serde(default)]
    pub peak_deconv: PeakDeconvParams,
}

fn default_bg_radius() -> f64 {
    50.0
}

fn default_true() -> bool {
    true
}

impl Default for BlotDensitometryParams {
    fn default() -> Self {
        Self {
            background_radius_px: 50.0,
            light_background: false,
            polarity: None,
            presmooth: true,
            lane_tracking: LaneTrackingParams::default(),
            peak_deconv: PeakDeconvParams::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LaneDensitometryOutput {
    pub lane: TrackedLane,
    pub peaks: Vec<DeconvolvedPeak>,
    pub total_integrated_area: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct BlotDensitometryReport {
    pub width: usize,
    pub height: usize,
    pub background_radius_px: f64,
    pub lane_count: usize,
    pub lanes: Vec<LaneDensitometryOutput>,
}

/// Pure-Rust Western blot densitometry pipeline shared between native & WASM:
/// sliding-paraboloid background subtraction -> Viterbi curved-lane tracking -> BIC-gated peak deconvolution.
pub fn execute_blot_densitometry(
    pixels: &[f64],
    width: usize,
    height: usize,
    params: &BlotDensitometryParams,
) -> Result<BlotDensitometryReport, String> {
    let light_bg = match params.polarity {
        Some(mode) => {
            resolve_light_background(pixels, width, height, mode).map_err(|e| e.to_string())?
        }
        None => params.light_background,
    };
    let (corrected, _bg) = sliding_paraboloid_background(
        pixels,
        width,
        height,
        params.background_radius_px,
        light_bg,
        params.presmooth,
    )
    .map_err(|e| e.to_string())?;

    let tracked = track_curved_lanes(&corrected, width, height, &params.lane_tracking)
        .map_err(|e| e.to_string())?;

    let mut lanes = Vec::with_capacity(tracked.len());
    for lane in tracked {
        let peaks =
            deconvolve_lane_peaks(&lane.profile, &params.peak_deconv).map_err(|e| e.to_string())?;
        let total_integrated_area: f64 = peaks.iter().map(|p| p.area).sum();
        lanes.push(LaneDensitometryOutput {
            lane,
            peaks,
            total_integrated_area,
        });
    }

    Ok(BlotDensitometryReport {
        width,
        height,
        background_radius_px: params.background_radius_px,
        lane_count: lanes.len(),
        lanes,
    })
}

#[wasm_bindgen]
pub fn run_blot_densitometry_json(
    pixels_f64: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels_f64.len())?;
    let params: BlotDensitometryParams = parse_partial_params(params_json)?;
    let report =
        execute_blot_densitometry(pixels_f64, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn detect_blot_polarity_json(
    pixels_f64: &[f64],
    width: usize,
    height: usize,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, pixels_f64.len())?;
    let report = detect_blot_polarity(pixels_f64, width, height).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_blot_normalization_json(
    lanes_json: &str,
    mode_json: Option<String>,
) -> Result<String, JsValue> {
    let lanes: Vec<BlotLaneInput> = serde_json::from_str(lanes_json).map_err(to_js_err)?;
    let mode: NormalizationMode = match mode_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).map_err(to_js_err)?,
        _ => NormalizationMode::default(),
    };
    let report = normalize_blot(&lanes, mode).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Reviewer #2 Integrity Auditor & Methods Boilerplate
// ---------------------------------------------------------------------------

#[wasm_bindgen]
pub fn run_reviewer2_audit_json(input_json: &str) -> Result<String, JsValue> {
    let input: IntegrityAuditInput = serde_json::from_str(input_json).map_err(to_js_err)?;
    let report = run_integrity_audit(&input);
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn generate_methods_boilerplate_wasm(input_json: &str) -> Result<String, JsValue> {
    let input: MethodsBoilerplateInput = serde_json::from_str(input_json).map_err(to_js_err)?;
    Ok(generate_methods_boilerplate(&input))
}

// ---------------------------------------------------------------------------
// Colocalization, Segmentation, Spatial Metrics & Assays
// ---------------------------------------------------------------------------

#[wasm_bindgen]
pub fn run_colocalization_json(
    channel_a: &[f64],
    channel_b: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
    roi_mask: Option<Vec<u8>>,
) -> Result<String, JsValue> {
    let n = validate_2d_len(width, height, channel_a.len())?;
    validate_2d_len(width, height, channel_b.len())?;
    let mask_bool: Option<Vec<bool>> = match roi_mask {
        Some(m) => {
            if m.len() != n {
                return Err(JsValue::from_str(&format!(
                    "roi_mask length {} does not match {}x{} ({n})",
                    m.len(),
                    width,
                    height
                )));
            }
            Some(m.into_iter().map(|b| b != 0).collect())
        }
        None => None,
    };
    let params: ColocalizationParams = parse_partial_params(params_json)?;
    let result = compute_colocalization(
        channel_a,
        channel_b,
        width,
        height,
        mask_bool.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_cytofluorogram_2d(
    channel_a: &[f64],
    channel_b: &[f64],
    width: usize,
    height: usize,
    bins: usize,
    roi_mask: Option<Vec<u8>>,
    costes_overlay_json: Option<String>,
) -> Result<String, JsValue> {
    let n = validate_2d_len(width, height, channel_a.len())?;
    validate_2d_len(width, height, channel_b.len())?;
    let mask_bool: Option<Vec<bool>> = match roi_mask {
        Some(m) => {
            if m.len() != n {
                return Err(JsValue::from_str(&format!(
                    "roi_mask length {} does not match {}x{} ({n})",
                    m.len(),
                    width,
                    height
                )));
            }
            Some(m.into_iter().map(|b| b != 0).collect())
        }
        None => None,
    };
    let costes_overlay: Option<ColocalizationResult> = match costes_overlay_json {
        Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str(&raw).map_err(to_js_err)?),
        _ => None,
    };
    let result = compute_cytofluorogram_2d(
        channel_a,
        channel_b,
        mask_bool.as_deref(),
        bins.clamp(8, 256),
        costes_overlay.as_ref(),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Zero-base64 handle to Ruifrok & Johnston Beer-Lambert OD histology deconvolution & H-Score results.
#[wasm_bindgen]
pub struct WasmHistologyResult {
    inner: HistologyAnalysisResult,
}

#[wasm_bindgen]
impl WasmHistologyResult {
    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.inner.report).map_err(to_js_err)
    }

    pub fn stain1_od_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.stain1_od.as_slice())
    }

    pub fn stain2_od_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.stain2_od.as_slice())
    }

    pub fn stain3_od_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.stain3_od.as_slice())
    }

    pub fn tissue_mask_u8(&self) -> Uint8Array {
        Uint8Array::from(self.inner.tissue_mask.as_slice())
    }

    pub fn nuclei_labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.nuclei_labels.as_slice())
    }

    pub fn tier_mask_u8(&self) -> Uint8Array {
        Uint8Array::from(self.inner.tier_mask.as_slice())
    }
}

#[wasm_bindgen]
pub fn run_histology_deconvolution(
    r: &[f64],
    g: &[f64],
    b: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmHistologyResult, JsValue> {
    validate_2d_len(width, height, r.len())?;
    validate_2d_len(width, height, g.len())?;
    validate_2d_len(width, height, b.len())?;
    let params: HistologyParams = parse_partial_params(params_json)?;
    let inner = analyze_histology_rgb(r, g, b, width, height, &params).map_err(to_js_err)?;
    Ok(WasmHistologyResult { inner })
}

#[wasm_bindgen]
pub fn run_histology_deconvolution_interleaved(
    rgb: &[f64],
    samples_per_pixel: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmHistologyResult, JsValue> {
    let expected = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(samples_per_pixel))
        .filter(|&n| n > 0 && samples_per_pixel >= 3)
        .ok_or_else(|| {
            JsValue::from_str(&format!(
                "invalid interleaved RGB dimensions {width}x{height}x{samples_per_pixel}"
            ))
        })?;
    if rgb.len() != expected {
        return Err(JsValue::from_str(&format!(
            "rgb buffer length {} does not match {width}x{height}x{samples_per_pixel} ({expected})",
            rgb.len()
        )));
    }
    check_wasm_buffer_budget(width, height, samples_per_pixel, 1).map_err(to_js_err)?;
    let params: HistologyParams = parse_partial_params(params_json)?;
    let inner = analyze_histology_interleaved_rgb(rgb, samples_per_pixel, width, height, &params)
        .map_err(to_js_err)?;
    Ok(WasmHistologyResult { inner })
}

#[wasm_bindgen]
pub fn run_detect_puncta_json(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
    use_dog: Option<bool>,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, image.len())?;
    let params: PunctaDetectParams = parse_partial_params(params_json)?;
    let puncta = if use_dog.unwrap_or(false) {
        detect_puncta_dog(image, width, height, &params)
    } else {
        detect_puncta_log(image, width, height, &params)
    }
    .map_err(to_js_err)?;
    serde_json::to_string(&puncta).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_nc_translocation_json(
    signal: &[f64],
    nuc_labels: &[u32],
    cyto_labels: &[u32],
    local_bg: f64,
) -> Result<String, JsValue> {
    if signal.is_empty() || nuc_labels.len() != signal.len() || cyto_labels.len() != signal.len() {
        return Err(JsValue::from_str(&format!(
            "buffer lengths mismatch: signal={}, nuc_labels={}, cyto_labels={}",
            signal.len(),
            nuc_labels.len(),
            cyto_labels.len()
        )));
    }
    let cells =
        compute_nc_translocation(signal, nuc_labels, cyto_labels, local_bg).map_err(to_js_err)?;
    serde_json::to_string(&cells).map_err(to_js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationWasmParams {
    #[serde(default)]
    pub watershed: NucleiWatershedParams,
    #[serde(default)]
    pub compute_cytoplasm_rings: bool,
    #[serde(default = "default_pixel_size")]
    pub pixel_size_um: f64,
    #[serde(default)]
    pub ring_gap_um: f64,
    #[serde(default = "default_ring_width")]
    pub ring_width_um: f64,
}

fn default_pixel_size() -> f64 {
    0.5
}

fn default_ring_width() -> f64 {
    3.0
}

impl Default for SegmentationWasmParams {
    fn default() -> Self {
        Self {
            watershed: NucleiWatershedParams::default(),
            compute_cytoplasm_rings: false,
            pixel_size_um: default_pixel_size(),
            ring_gap_um: 0.0,
            ring_width_um: default_ring_width(),
        }
    }
}

#[wasm_bindgen]
pub fn run_segmentation_wasm(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmSegmentationResult, JsValue> {
    validate_2d_len(width, height, image.len())?;
    let params: SegmentationWasmParams = parse_partial_params(params_json)?;
    let (nuclei_labels, object_count) =
        segment_nuclei_watershed(image, width, height, &params.watershed).map_err(to_js_err)?;

    let (whole_cell_labels, cytoplasm_ring_labels) = if params.compute_cytoplasm_rings {
        let (whole, rings) = voronoi_cytoplasmic_rings(
            &nuclei_labels,
            width,
            height,
            params.pixel_size_um,
            params.ring_gap_um,
            params.ring_width_um,
            None,
        )
        .map_err(to_js_err)?;
        (Some(whole), Some(rings))
    } else {
        (None, None)
    };

    Ok(WasmSegmentationResult {
        width,
        height,
        object_count,
        nuclei_labels,
        whole_cell_labels,
        cytoplasm_ring_labels,
    })
}

#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn run_extract_cell_table_json(
    nuc_labels: &[u32],
    whole_cell_labels: Option<Vec<u32>>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
    channel_names_json: &str,
    flat_channels_f64: &[f64],
    experiment_id: Option<String>,
    biological_replicate_id: Option<String>,
    technical_replicate_id: Option<String>,
) -> Result<String, JsValue> {
    let n = validate_2d_len(width, height, nuc_labels.len())?;
    if let Some(ref wc) = whole_cell_labels {
        validate_2d_len(width, height, wc.len())?;
    }
    let channel_names: Vec<String> = serde_json::from_str(channel_names_json).map_err(to_js_err)?;
    let expected_ch_len = channel_names
        .len()
        .checked_mul(n)
        .ok_or_else(|| JsValue::from_str("channel buffer size overflow"))?;
    if flat_channels_f64.len() != expected_ch_len {
        return Err(JsValue::from_str(&format!(
            "flat_channels_f64 length {} does not match {} channels x {n}",
            flat_channels_f64.len(),
            channel_names.len()
        )));
    }
    let ch_pairs: Vec<(&str, &[f64])> = channel_names
        .iter()
        .enumerate()
        .map(|(i, name)| (name.as_str(), &flat_channels_f64[i * n..(i + 1) * n]))
        .collect();
    let records = extract_cell_table(
        nuc_labels,
        whole_cell_labels.as_deref(),
        width,
        height,
        pixel_size_um,
        &ch_pairs,
        experiment_id.as_deref().unwrap_or("exp_1"),
        biological_replicate_id.as_deref().unwrap_or("bio_rep_1"),
        technical_replicate_id.as_deref().unwrap_or("tech_rep_1"),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&records).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_cross_nnd_json(sources_json: &str, targets_json: &str) -> Result<String, JsValue> {
    let sources: Vec<SpatialPoint> = serde_json::from_str(sources_json).map_err(to_js_err)?;
    let targets: Vec<SpatialPoint> = serde_json::from_str(targets_json).map_err(to_js_err)?;
    let summary = compute_cross_nnd(&sources, &targets).map_err(to_js_err)?;
    serde_json::to_string(&summary).map_err(to_js_err)
}

#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn run_spatial_ripley_json(
    points_a_json: &str,
    points_b_json: Option<String>,
    tissue_mask: &[u8],
    mask_width: usize,
    mask_height: usize,
    pixel_size_um: f64,
    radii_um: &[f64],
    n_permutations: usize,
    seed: u64,
    all_points_json: Option<String>,
) -> Result<String, JsValue> {
    validate_2d_len(mask_width, mask_height, tissue_mask.len())?;
    let points_a: Vec<(f64, f64)> = serde_json::from_str(points_a_json).map_err(to_js_err)?;
    let points_b: Option<Vec<(f64, f64)>> = match points_b_json {
        Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str(&raw).map_err(to_js_err)?),
        _ => None,
    };
    let all_points: Option<Vec<(f64, f64)>> = match all_points_json {
        Some(raw) if !raw.trim().is_empty() => Some(serde_json::from_str(&raw).map_err(to_js_err)?),
        _ => None,
    };
    let mask_bool: Vec<bool> = tissue_mask.iter().map(|&b| b != 0).collect();
    let result = compute_ripley_k_l(
        &points_a,
        points_b.as_deref(),
        &mask_bool,
        mask_width,
        mask_height,
        pixel_size_um,
        radii_um,
        all_points.as_deref(),
        n_permutations,
        seed,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Zero-base64 handle to clonogenic colony assay results + exact watershed label mask.
#[wasm_bindgen]
pub struct WasmColonyAssayResult {
    width: usize,
    height: usize,
    report: ColonyPlateReport,
    labels: Vec<u32>,
}

#[wasm_bindgen]
impl WasmColonyAssayResult {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.report).map_err(to_js_err)
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.labels.as_slice())
    }
}

#[wasm_bindgen]
pub fn run_colony_assay_with_mask(
    image: &[f64],
    width: usize,
    height: usize,
    wells_json: Option<String>,
    params_json: Option<String>,
) -> Result<WasmColonyAssayResult, JsValue> {
    validate_2d_len(width, height, image.len())?;
    let wells: Vec<WellSpec> = match wells_json {
        Some(raw) if !raw.trim().is_empty() => serde_json::from_str(&raw).map_err(to_js_err)?,
        _ => Vec::new(),
    };
    let params: ColonyAssayParams = parse_partial_params(params_json)?;
    let (report, labels) =
        quantify_clonogenic_plate_with_mask(image, width, height, &wells, &params)
            .map_err(to_js_err)?;
    Ok(WasmColonyAssayResult {
        width,
        height,
        report,
        labels,
    })
}

/// Zero-base64 handle to spheroid morphometry + rim/necrotic-core label mask (`1=viable, 2=core`).
#[wasm_bindgen]
pub struct WasmSpheroidAssayResult {
    width: usize,
    height: usize,
    report: SpheroidResult,
    labels: Vec<u32>,
}

#[wasm_bindgen]
impl WasmSpheroidAssayResult {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.report).map_err(to_js_err)
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.labels.as_slice())
    }
}

#[wasm_bindgen]
pub fn run_spheroid_assay_with_mask(
    brightfield: &[f64],
    live_fluo: Option<Vec<f64>>,
    dead_fluo: Option<Vec<f64>>,
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> Result<WasmSpheroidAssayResult, JsValue> {
    validate_2d_len(width, height, brightfield.len())?;
    if let Some(ref live) = live_fluo {
        validate_2d_len(width, height, live.len())?;
    }
    if let Some(ref dead) = dead_fluo {
        validate_2d_len(width, height, dead.len())?;
    }
    let (report, labels) = quantify_spheroid_with_mask(
        brightfield,
        live_fluo.as_deref(),
        dead_fluo.as_deref(),
        width,
        height,
        pixel_size_um,
    )
    .map_err(to_js_err)?;
    Ok(WasmSpheroidAssayResult {
        width,
        height,
        report,
        labels,
    })
}

/// Zero-base64 handle to time-lapse scratch-wound kinetics + per-frame wound gap masks.
#[wasm_bindgen]
pub struct WasmScratchWoundResult {
    width: usize,
    height: usize,
    report: ScratchWoundSeriesReport,
    frame_masks: Vec<Vec<u8>>,
}

#[wasm_bindgen]
impl WasmScratchWoundResult {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn frame_count(&self) -> usize {
        self.frame_masks.len()
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.report).map_err(to_js_err)
    }

    pub fn frame_mask_u8(&self, frame_index: usize) -> Result<Uint8Array, JsValue> {
        let mask = self.frame_masks.get(frame_index).ok_or_else(|| {
            JsValue::from_str(&format!(
                "wound frame mask index {frame_index} out of bounds"
            ))
        })?;
        Ok(Uint8Array::from(mask.as_slice()))
    }
}

#[wasm_bindgen]
pub fn run_scratch_wound_with_masks(
    flat_frames: &[f64],
    frame_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmScratchWoundResult, JsValue> {
    let frame_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid frame dimensions {width}x{height}")))?;
    let total_expected = frame_count.checked_mul(frame_len).filter(|&n| n > 0);
    if total_expected != Some(flat_frames.len()) {
        return Err(JsValue::from_str(&format!(
            "flat_frames length {} does not match {}x{}x{}",
            flat_frames.len(),
            frame_count,
            width,
            height
        )));
    }
    let params: ScratchWoundParams = parse_partial_params(params_json)?;
    let slices: Vec<&[f64]> = (0..frame_count)
        .map(|i| &flat_frames[i * frame_len..(i + 1) * frame_len])
        .collect();
    let (report, frame_masks) =
        quantify_scratch_wound_series_with_masks(&slices, width, height, &params)
            .map_err(to_js_err)?;
    Ok(WasmScratchWoundResult {
        width,
        height,
        report,
        frame_masks,
    })
}

#[wasm_bindgen]
pub fn run_colony_assay_json(
    image: &[f64],
    width: usize,
    height: usize,
    wells_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, image.len())?;
    let wells: Vec<WellSpec> = serde_json::from_str(wells_json).map_err(to_js_err)?;
    let params: ColonyAssayParams = parse_partial_params(params_json)?;
    let report =
        quantify_clonogenic_plate(image, width, height, &wells, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_spheroid_assay_json(
    brightfield: &[f64],
    width: usize,
    height: usize,
    pixel_size_um: f64,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, brightfield.len())?;
    let report = quantify_spheroid(brightfield, None, None, width, height, pixel_size_um)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_scratch_wound_assay_json(
    flat_frames: &[f64],
    frame_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let frame_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid frame dimensions {width}x{height}")))?;
    let total_expected = frame_count.checked_mul(frame_len).filter(|&n| n > 0);
    if total_expected != Some(flat_frames.len()) {
        return Err(JsValue::from_str(&format!(
            "flat_frames length {} does not match {}x{}x{}",
            flat_frames.len(),
            frame_count,
            width,
            height
        )));
    }
    let params: ScratchWoundParams = parse_partial_params(params_json)?;
    let slices: Vec<&[f64]> = (0..frame_count)
        .map(|i| &flat_frames[i * frame_len..(i + 1) * frame_len])
        .collect();
    let report =
        quantify_scratch_wound_series(&slices, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Track A: Drift, Flat-Field, Spectral Unmixing, Standard Curve,
// Stain Vectors, Magic Wand, Tracking, Skeleton/Sholl, Kinetics/FRET, HCS/Cell-Cycle
// ---------------------------------------------------------------------------

/// Zero-base64 handle to Lawson-Hanson NNLS spectrally unmixed fluorophore planes.
#[wasm_bindgen]
pub struct WasmSpectralUnmixResult {
    width: usize,
    height: usize,
    planes: Vec<Vec<f32>>,
    condition_number: f64,
    conditioning_warning: Option<String>,
}

#[wasm_bindgen]
impl WasmSpectralUnmixResult {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn channel_count(&self) -> usize {
        self.planes.len()
    }

    pub fn condition_number(&self) -> f64 {
        self.condition_number
    }

    pub fn conditioning_warning(&self) -> Option<String> {
        self.conditioning_warning.clone()
    }

    pub fn channel_f32(&self, index: usize) -> Result<Float32Array, JsValue> {
        let ch = self
            .planes
            .get(index)
            .ok_or_else(|| JsValue::from_str(&format!("unmixed channel {index} out of bounds")))?;
        Ok(Float32Array::from(ch.as_slice()))
    }
}

/// Zero-base64 handle to magic-wand flood-fill mask & outer contour.
#[wasm_bindgen]
pub struct WasmMagicWandResult {
    inner: MagicWandResult,
}

#[wasm_bindgen]
impl WasmMagicWandResult {
    pub fn mask_u8(&self) -> Uint8Array {
        Uint8Array::from(self.inner.mask.as_slice())
    }

    pub fn meta_json(&self) -> Result<String, JsValue> {
        let meta = serde_json::json!({
            "width": self.inner.width,
            "height": self.inner.height,
            "area_px": self.inner.area_px,
            "bbox": self.inner.bbox,
            "contour": self.inner.contour,
        });
        serde_json::to_string(&meta).map_err(to_js_err)
    }
}

/// Zero-base64 handle to skeletonization mask + topology & Sholl profile.
#[wasm_bindgen]
pub struct WasmSkeletonResult {
    skeleton_mask: Vec<u8>,
    report_json: String,
}

#[wasm_bindgen]
impl WasmSkeletonResult {
    pub fn skeleton_mask_u8(&self) -> Uint8Array {
        Uint8Array::from(self.skeleton_mask.as_slice())
    }

    pub fn report_json(&self) -> String {
        self.report_json.clone()
    }
}

#[wasm_bindgen]
pub fn run_drift_correct_2d_json(
    ref_plane: &[f64],
    moving_plane: &[f64],
    width: usize,
    height: usize,
    upsample_factor: Option<usize>,
    apply_hann_window: Option<bool>,
) -> Result<String, JsValue> {
    validate_2d_len(width, height, ref_plane.len())?;
    validate_2d_len(width, height, moving_plane.len())?;
    let res = phase_cross_correlation_2d(
        ref_plane,
        moving_plane,
        width,
        height,
        upsample_factor.unwrap_or(10),
        apply_hann_window.unwrap_or(true),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_flat_field_correct_f32(
    plane: &[f64],
    dark: Option<Vec<f64>>,
    flat: &[f64],
    width: usize,
    height: usize,
    eps: Option<f64>,
) -> Result<Float32Array, JsValue> {
    validate_2d_len(width, height, plane.len())?;
    validate_2d_len(width, height, flat.len())?;
    if let Some(ref d) = dark {
        validate_2d_len(width, height, d.len())?;
    }
    let out =
        flat_field_correct(plane, flat, dark.as_deref(), eps.unwrap_or(1e-6)).map_err(to_js_err)?;
    let f32s: Vec<f32> = out
        .into_iter()
        .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
        .collect();
    Ok(Float32Array::from(f32s.as_slice()))
}

#[wasm_bindgen]
pub fn run_spectral_unmix_wasm(
    flat_planes: &[f64],
    channel_count: usize,
    mixing_matrix: &[f64],
    num_fluorophores: usize,
    width: usize,
    height: usize,
) -> Result<WasmSpectralUnmixResult, JsValue> {
    let n = width
        .checked_mul(height)
        .filter(|&v| v > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid dimensions {width}x{height}")))?;
    if channel_count == 0 || flat_planes.len() != channel_count.saturating_mul(n) {
        return Err(JsValue::from_str(&format!(
            "flat_planes length {} does not match {}x{}x{}",
            flat_planes.len(),
            channel_count,
            width,
            height
        )));
    }
    let slices: Vec<&[f64]> = (0..channel_count)
        .map(|c| &flat_planes[c * n..(c + 1) * n])
        .collect();
    let res =
        spectral_unmix_nnls(&slices, mixing_matrix, num_fluorophores, None).map_err(to_js_err)?;
    let planes: Vec<Vec<f32>> = res
        .unmixed_channels
        .into_iter()
        .map(|ch| {
            ch.into_iter()
                .map(|v| if v.is_finite() { v as f32 } else { 0.0 })
                .collect()
        })
        .collect();
    Ok(WasmSpectralUnmixResult {
        width,
        height,
        planes,
        condition_number: res.condition_number,
        conditioning_warning: res.conditioning_warning,
    })
}

#[wasm_bindgen]
pub fn run_standard_curve_json(xs: &[f64], ys: &[f64]) -> Result<String, JsValue> {
    let res = fit_standard_curve_linear(xs, ys).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_estimate_stain_vectors_json(
    stain1_rgb: &[f64],
    stain2_rgb: &[f64],
    white_point_rgb: Option<Vec<f64>>,
) -> Result<String, JsValue> {
    if stain1_rgb.len() != 3 || stain2_rgb.len() != 3 {
        return Err(JsValue::from_str(
            "stain1_rgb and stain2_rgb must each have length 3",
        ));
    }
    let wp = match white_point_rgb {
        Some(v) => {
            if v.len() != 3 {
                return Err(JsValue::from_str("white_point_rgb must have length 3"));
            }
            Some([v[0], v[1], v[2]])
        }
        None => None,
    };
    let mat = estimate_stain_vectors_from_rgb(
        [stain1_rgb[0], stain1_rgb[1], stain1_rgb[2]],
        [stain2_rgb[0], stain2_rgb[1], stain2_rgb[2]],
        wp,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&mat).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_magic_wand_wasm(
    plane: &[f64],
    width: usize,
    height: usize,
    seed_x: usize,
    seed_y: usize,
    tolerance: f64,
) -> Result<WasmMagicWandResult, JsValue> {
    validate_2d_len(width, height, plane.len())?;
    let inner = magic_wand_flood_fill(plane, width, height, seed_x, seed_y, tolerance)
        .map_err(to_js_err)?;
    Ok(WasmMagicWandResult { inner })
}

#[wasm_bindgen]
pub fn run_track_objects_json(
    frames_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let frames: Vec<Vec<TrackedDetection>> =
        serde_json::from_str(frames_json).map_err(to_js_err)?;
    let params: TrackingParams = parse_partial_params(params_json)?;
    let report = track_objects_lap(&frames, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_skeleton_sholl_wasm(
    plane: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmSkeletonResult, JsValue> {
    validate_2d_len(width, height, plane.len())?;
    let params: SkeletonParams = parse_partial_params(params_json)?;
    let rep: SkeletonReport =
        analyze_skeleton_sholl(plane, width, height, &params).map_err(to_js_err)?;
    let skeleton_mask = rep.skeleton_mask;
    let summary = serde_json::json!({
        "width": rep.width,
        "height": rep.height,
        "threshold_used": rep.threshold_used,
        "skeleton_pixel_count": rep.skeleton_pixel_count,
        "total_length_px": rep.total_length_px,
        "total_length_um": rep.total_length_um,
        "branch_points": rep.branch_points,
        "endpoints": rep.endpoints,
        "enclosed_loops_count": rep.enclosed_loops_count,
        "seed_x_px": rep.seed_x_px,
        "seed_y_px": rep.seed_y_px,
        "sholl_profile": rep.sholl_profile,
        "critical_radius_um": rep.critical_radius_um,
        "max_intersections": rep.max_intersections,
    });
    let report_json = serde_json::to_string(&summary).map_err(to_js_err)?;
    Ok(WasmSkeletonResult {
        skeleton_mask,
        report_json,
    })
}

#[wasm_bindgen]
pub fn run_kinetics_df_f0_json(
    roi_traces_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let traces: Vec<RoiTraceInput> = serde_json::from_str(roi_traces_json).map_err(to_js_err)?;
    let params: KineticsParams = parse_partial_params(params_json)?;
    let report = analyze_df_f0_series(&traces, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_ratiometric_plane_f32(
    numerator: &[f64],
    denominator: &[f64],
    denom_floor: f64,
) -> Result<Float32Array, JsValue> {
    if numerator.len() != denominator.len() || numerator.is_empty() {
        return Err(JsValue::from_str(&format!(
            "numerator ({}) and denominator ({}) must be non-empty and equal length",
            numerator.len(),
            denominator.len()
        )));
    }
    let ratio = compute_ratiometric_plane(numerator, denominator, denom_floor);
    Ok(Float32Array::from(ratio.as_slice()))
}

#[wasm_bindgen]
pub fn run_cell_cycle_dna_json(
    integrated_dapi: &[f64],
    areas_px: &[f64],
) -> Result<String, JsValue> {
    let report = analyze_dna_cell_cycle(integrated_dapi, areas_px).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[wasm_bindgen]
pub fn run_hcs_plate_qc_json(wells_json: &str) -> Result<String, JsValue> {
    let wells: Vec<HcsWellInput> = serde_json::from_str(wells_json).map_err(to_js_err)?;
    let report = compute_hcs_plate_qc(&wells).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Tier A ONNX Manifest Firewall & Pure-Rust Decoders (0-Bit Native <-> WASM Parity)
// ---------------------------------------------------------------------------

/// Pure-Rust helper backing `validate_onnx_manifest_wasm` and `validate_onnx_model_manifest_json`.
pub(crate) fn validate_onnx_manifest_str(manifest_json: &str) -> Result<String, String> {
    let manifest: OnnxModelManifest =
        serde_json::from_str(manifest_json).map_err(|e| e.to_string())?;
    let report = validate_model_manifest(&manifest);
    serde_json::to_string(&report).map_err(|e| e.to_string())
}

/// Validate an ONNX model manifest JSON against Pixelogy's strict permissive SPDX allowlist
/// and non-commercial / copyleft dataset provenance firewall.
#[wasm_bindgen]
pub fn validate_onnx_manifest_wasm(manifest_json: &str) -> Result<String, JsValue> {
    validate_onnx_manifest_str(manifest_json).map_err(to_js_err)
}

/// Pure-Rust InstanSeg 2D post-processor returning JSON `InstanSeg2DResult`.
#[wasm_bindgen]
pub fn decode_instanseg_2d_wasm(
    seed_map: &[f32],
    offset_y: &[f32],
    offset_x: &[f32],
    sigma_map: &[f32],
    height: usize,
    width: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    check_wasm_buffer_budget(width, height, 4, 1).map_err(to_js_err)?;
    let params: InstanSeg2DParams = if params_json.trim().is_empty() {
        InstanSeg2DParams::default()
    } else {
        parse_partial_params(Some(params_json.to_string()))?
    };
    let result = decode_instanseg_2d(
        seed_map, offset_y, offset_x, sigma_map, height, width, &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Pure-Rust Spotiflow 2D post-processor returning JSON `Spotiflow2DResult`.
#[allow(clippy::too_many_arguments)]
#[wasm_bindgen]
pub fn decode_spotiflow_2d_wasm(
    prob_map: &[f32],
    flow_s0: &[f32],
    flow_s1: &[f32],
    flow_s2: &[f32],
    height: usize,
    width: usize,
    prob_thresh: f32,
    min_distance_px: usize,
) -> Result<String, JsValue> {
    check_wasm_buffer_budget(width, height, 4, 1).map_err(to_js_err)?;
    let result = decode_spotiflow_2d(
        prob_map,
        flow_s0,
        flow_s1,
        flow_s2,
        height,
        width,
        prob_thresh,
        min_distance_px,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Deterministic 2D raised-cosine Hann-window tile blender for image-to-image restoration.
#[wasm_bindgen]
pub fn blend_image_to_image_tiles_wasm(
    tiles_json: &str,
    full_height: usize,
    full_width: usize,
) -> Result<Vec<f32>, JsValue> {
    check_wasm_buffer_budget(full_width, full_height, 1, 4).map_err(to_js_err)?;
    let tiles: Vec<ImageToImageTile> = serde_json::from_str(tiles_json).map_err(to_js_err)?;
    blend_image_to_image_tiles(&tiles, full_height, full_width).map_err(to_js_err)
}

/// Pure-Rust Boundary-Watershed 2D post-processor returning JSON `BoundaryWatershed2DResult`.
#[wasm_bindgen]
pub fn decode_boundary_watershed_2d_wasm(
    fg_prob: &[f32],
    boundary_prob: &[f32],
    height: usize,
    width: usize,
    fg_thresh: f32,
    min_area_px: usize,
) -> Result<String, JsValue> {
    check_wasm_buffer_budget(width, height, 2, 1).map_err(to_js_err)?;
    let result = decode_boundary_watershed_2d(
        fg_prob,
        boundary_prob,
        height,
        width,
        fg_thresh,
        min_area_px,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// 0-Bit Native <-> WASM Parity Digest (Shared Pure-Rust Kernel)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FixtureParityDigest {
    pub descriptor: FixtureDescriptor,
    pub provenance: RawProvenance,
    pub companion_provenances: Vec<RawProvenance>,
    pub plane0_histogram: Histogram,
    pub plane0_auto_contrast: AutoContrastBounds,
    pub plane0_saturation: SaturationReport,
    pub quant_probe: serde_json::Value,
}

/// Deterministic parity probe executed identically in native Rust and WASM across
/// all 5 synthetic fixtures to prove 0-bit drift in pixel generation, hashing,
/// histograms, saturation, and quantitative algorithms.
pub fn compute_fixture_parity_digest(id: &str) -> Result<FixtureParityDigest, String> {
    let fx = generate_fixture(id).map_err(|e| e.to_string())?;
    let p0 = fx
        .image
        .planes
        .first()
        .ok_or_else(|| "fixture generated zero planes".to_string())?;
    let plane0_histogram = compute_histogram(&p0.pixels, 256);
    let plane0_auto_contrast = auto_contrast_bounds(&p0.pixels, 0.1, 99.9);
    let plane0_saturation = detect_saturation(
        &p0.pixels,
        p0.width as usize,
        p0.height as usize,
        p0.effective_bit_depth,
    );

    let quant_probe = match id {
        "western_blot_dilution_v1" => {
            let f64_p0 = pixel_buffer_to_f64(&p0.pixels);
            let params = BlotDensitometryParams {
                background_radius_px: 40.0,
                lane_tracking: LaneTrackingParams {
                    initial_centers_x: Some(vec![
                        110.0, 224.0, 338.0, 452.0, 566.0, 680.0, 794.0, 908.0,
                    ]),
                    lane_width_px: 76.0,
                    ..LaneTrackingParams::default()
                },
                ..BlotDensitometryParams::default()
            };
            let blot =
                execute_blot_densitometry(&f64_p0, p0.width as usize, p0.height as usize, &params)?;
            let lane_areas: Vec<f64> = blot.lanes.iter().map(|l| l.total_integrated_area).collect();
            serde_json::json!({
                "kind": "blot_densitometry",
                "lane_count": blot.lane_count,
                "lane_areas": lane_areas,
            })
        }
        "dna_gel_digest_v1" => {
            let f64_p0 = pixel_buffer_to_f64(&p0.pixels);
            let params = BlotDensitometryParams {
                background_radius_px: 35.0,
                lane_tracking: LaneTrackingParams {
                    lane_width_px: 64.0,
                    ..LaneTrackingParams::default()
                },
                ..BlotDensitometryParams::default()
            };
            let gel =
                execute_blot_densitometry(&f64_p0, p0.width as usize, p0.height as usize, &params)?;
            let peak_counts: Vec<usize> = gel.lanes.iter().map(|l| l.peaks.len()).collect();
            serde_json::json!({
                "kind": "dna_gel_lanes",
                "lane_count": gel.lane_count,
                "peak_counts": peak_counts,
            })
        }
        "confocal_4ch_3d_v1" => {
            // Mid-Z (z=8) GFP (c=1) vs mCherry (c=2) colocalization
            let gfp = fx
                .image
                .planes
                .iter()
                .find(|p| p.c == 1 && p.z == 8)
                .ok_or_else(|| "missing confocal c=1 z=8 plane".to_string())?;
            let mcherry = fx
                .image
                .planes
                .iter()
                .find(|p| p.c == 2 && p.z == 8)
                .ok_or_else(|| "missing confocal c=2 z=8 plane".to_string())?;
            let a = pixel_buffer_to_f64(&gfp.pixels);
            let b = pixel_buffer_to_f64(&mcherry.pixels);
            let params = ColocalizationParams {
                n_permutations: 25,
                seed: 42,
                ..ColocalizationParams::default()
            };
            let coloc = compute_colocalization(
                &a,
                &b,
                gfp.width as usize,
                gfp.height as usize,
                None,
                &params,
            )
            .map_err(|e| e.to_string())?;
            serde_json::to_value(&coloc).map_err(|e| e.to_string())?
        }
        "multiplex_12plex_roi_v1" => {
            // DAPI (c=0) nuclear watershed segmentation
            let dapi = pixel_buffer_to_f64(&p0.pixels);
            let (labels, count) = segment_nuclei_watershed(
                &dapi,
                p0.width as usize,
                p0.height as usize,
                &NucleiWatershedParams::default(),
            )
            .map_err(|e| e.to_string())?;
            let mut le = Vec::with_capacity(labels.len() * 4);
            for &l in &labels {
                le.extend_from_slice(&l.to_le_bytes());
            }
            serde_json::json!({
                "kind": "multiplex_watershed",
                "object_count": count,
                "labels_sha256": hash_bytes_sha256(&le),
            })
        }
        "assays_colony_wound_v1" => {
            let frames_owned: Vec<Vec<f64>> = fx
                .image
                .planes
                .iter()
                .map(|p| pixel_buffer_to_f64(&p.pixels))
                .collect();
            let frame_refs: Vec<&[f64]> = frames_owned.iter().map(Vec::as_slice).collect();
            let wound = quantify_scratch_wound_series(
                &frame_refs,
                p0.width as usize,
                p0.height as usize,
                &ScratchWoundParams::default(),
            )
            .map_err(|e| e.to_string())?;
            serde_json::to_value(&wound).map_err(|e| e.to_string())?
        }
        _ => serde_json::Value::Null,
    };

    Ok(FixtureParityDigest {
        descriptor: fx.descriptor,
        provenance: fx.provenance,
        companion_provenances: fx.companion_provenances,
        plane0_histogram,
        plane0_auto_contrast,
        plane0_saturation,
        quant_probe,
    })
}

/// WASM entrypoint returning the exact JSON `FixtureParityDigest` for any of the 5 fixtures.
#[wasm_bindgen]
pub fn compute_fixture_parity_digest_json(id: &str) -> Result<String, JsValue> {
    let digest = compute_fixture_parity_digest(id).map_err(to_js_err)?;
    serde_json::to_string(&digest).map_err(to_js_err)
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod native_tests {
    use super::*;

    #[test]
    fn native_all_five_fixture_parity_digests_are_deterministic() {
        let fixtures = list_fixtures();
        assert_eq!(fixtures.len(), 5);
        for desc in &fixtures {
            let d1 = compute_fixture_parity_digest(&desc.id).expect("digest 1");
            let d2 = compute_fixture_parity_digest(&desc.id).expect("digest 2");
            assert_eq!(d1, d2, "non-deterministic digest for {}", desc.id);
            assert_eq!(d1.provenance.sha256.len(), 64);
            assert_eq!(d1.provenance.blake3.len(), 64);
        }
    }

    #[test]
    fn segmentation_params_default_uses_positive_calibration() {
        let d = SegmentationWasmParams::default();
        assert!((d.pixel_size_um - 0.5).abs() < 1e-12);
        assert!((d.ring_width_um - 3.0).abs() < 1e-12);
    }

    #[test]
    fn rgb_multi_sample_plane_detects_flat_top_saturation_plateau() {
        let mut rgb = vec![100u16; 16 * 16 * 3];
        // 3x3 flat-top plateau at an arbitrary non-standard ADC ceiling (50000) on R channel only
        for y in 4..7 {
            for x in 4..7 {
                rgb[(y * 16 + x) * 3] = 50000;
            }
        }
        let plane = ImagePlane {
            c: 0,
            z: 0,
            t: 0,
            width: 16,
            height: 16,
            samples_per_pixel: 3,
            source_pixel_type: pixelogy_codecs::PixelType::U16,
            effective_bit_depth: 16,
            pixels: PixelBuffer::U16(rgb),
            label: None,
        };
        let rep = detect_plane_saturation(&plane);
        assert!(rep.flat_top_plateau_detected);
        assert_eq!(rep.max_contiguous_plateau, 9);
        assert_eq!(rep.saturated_pixel_count, 9);
    }

    #[test]
    fn wasm_manifest_validation_accepts_null_expected_sha256_template_and_blocks_placeholders() {
        let template_json = serde_json::json!({
            "id": "instanseg-2d-fluo-template",
            "name": "InstanSeg 2D Template",
            "version": "1.0.0",
            "license": "Apache License 2.0",
            "spdxId": "Apache-2.0",
            "commercialSafe": true,
            "expectedSha256": null,
            "sizeMb": 15.8,
            "tasks": ["nuclei_segmentation_fluo"],
            "trainingDatasets": ["CPDMI 2023 (CC-BY-4.0)"],
            "citation": "Goldsborough et al. 2024",
            "sourceUrl": "https://github.com/instanseg/instanseg"
        })
        .to_string();

        let out = validate_onnx_manifest_str(&template_json)
            .expect("null expectedSha256 catalog template must deserialize cleanly");
        let parsed: serde_json::Value = serde_json::from_str(&out).expect("valid report JSON");
        assert_eq!(parsed["valid"], serde_json::Value::Bool(true));
        assert!(parsed["reasons"].as_array().unwrap().is_empty());

        // Placeholder SHA-256 must be rejected.
        let placeholder_json = serde_json::json!({
            "id": "instanseg-placeholder",
            "name": "InstanSeg Placeholder",
            "version": "1.0.0",
            "license": "Apache License 2.0",
            "spdxId": "Apache-2.0",
            "commercialSafe": true,
            "expectedSha256": "4b9c3e2f7a1d8056c2e4198b0f7d3a5e6c9120ab4f8e7d6c5b4a3928171605f4",
            "sizeMb": 15.8,
            "tasks": ["nuclei_segmentation_fluo"],
            "trainingDatasets": ["CPDMI 2023 (CC-BY-4.0)"]
        })
        .to_string();
        let ph_out = validate_onnx_manifest_str(&placeholder_json).expect("returns JSON report");
        let ph_parsed: serde_json::Value = serde_json::from_str(&ph_out).unwrap();
        assert_eq!(ph_parsed["valid"], serde_json::Value::Bool(false));

        // Verify-bytes MUST still reject expectedSha256: null!
        let m: OnnxModelManifest = serde_json::from_str(&template_json).unwrap();
        assert!(pixelogy_engine::onnx::verify_model_manifest_and_bytes(&m, b"dummy").is_err());
    }

    #[test]
    fn wasm_memory_budget_rejects_oversized_8000x6000_cleanly_without_panic() {
        let err = check_wasm_buffer_budget(8000, 6000, 3, 1).unwrap_err();
        assert!(err.contains("WASM_MEMORY_LIMIT_EXCEEDED"), "err={err}");

        // Valid 2048x2048 RGB8 (12 MiB, 4.19M px) must pass
        assert!(check_wasm_buffer_budget(2048, 2048, 3, 1).is_ok());

        // Synthetic PNG IHDR declaring 8000x6000 8-bit RGB must fail preflight cleanly
        let mut fake_png = vec![0u8; 32];
        fake_png[0..8].copy_from_slice(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        fake_png[12..16].copy_from_slice(b"IHDR");
        fake_png[16..20].copy_from_slice(&8000u32.to_be_bytes());
        fake_png[20..24].copy_from_slice(&6000u32.to_be_bytes());
        fake_png[24] = 8; // bit depth
        fake_png[25] = 2; // RGB
        let png_err = preflight_decode_bytes_budget(&fake_png).unwrap_err();
        assert!(
            png_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "png_err={png_err}"
        );
    }

    #[test]
    fn preflight_blocks_fake_svs_multipage_tiff_ome_jpeg_bmp_gif_and_nifti_bombs() {
        // 1. Fake SVS: single-IFD TIFF declaring 8000x6000 RGB with "Aperio Image Library" must NOT bypass preflight!
        let mut fake_svs = Vec::new();
        let desc = b"Aperio Image Library v12.0.15\n8000x6000|AppMag = 20|MPP = 0.50\0";
        fake_svs.extend_from_slice(b"II");
        fake_svs.extend_from_slice(&42u16.to_le_bytes());
        fake_svs.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at offset 8
        fake_svs.extend_from_slice(&5u16.to_le_bytes()); // 5 tags
        let desc_offset = 8u32 + 2 + 5 * 12 + 4;
        // Tag 256 ImageWidth = 8000
        fake_svs.extend_from_slice(&256u16.to_le_bytes());
        fake_svs.extend_from_slice(&4u16.to_le_bytes());
        fake_svs.extend_from_slice(&1u32.to_le_bytes());
        fake_svs.extend_from_slice(&8000u32.to_le_bytes());
        // Tag 257 ImageLength = 6000
        fake_svs.extend_from_slice(&257u16.to_le_bytes());
        fake_svs.extend_from_slice(&4u16.to_le_bytes());
        fake_svs.extend_from_slice(&1u32.to_le_bytes());
        fake_svs.extend_from_slice(&6000u32.to_le_bytes());
        // Tag 258 BitsPerSample = 8
        fake_svs.extend_from_slice(&258u16.to_le_bytes());
        fake_svs.extend_from_slice(&3u16.to_le_bytes());
        fake_svs.extend_from_slice(&1u32.to_le_bytes());
        fake_svs.extend_from_slice(&8u16.to_le_bytes());
        fake_svs.extend_from_slice(&0u16.to_le_bytes());
        // Tag 270 ImageDescription
        fake_svs.extend_from_slice(&270u16.to_le_bytes());
        fake_svs.extend_from_slice(&2u16.to_le_bytes());
        fake_svs.extend_from_slice(&(desc.len() as u32).to_le_bytes());
        fake_svs.extend_from_slice(&desc_offset.to_le_bytes());
        // Tag 277 SamplesPerPixel = 3
        fake_svs.extend_from_slice(&277u16.to_le_bytes());
        fake_svs.extend_from_slice(&3u16.to_le_bytes());
        fake_svs.extend_from_slice(&1u32.to_le_bytes());
        fake_svs.extend_from_slice(&3u16.to_le_bytes());
        fake_svs.extend_from_slice(&0u16.to_le_bytes());
        // next_ifd = 0
        fake_svs.extend_from_slice(&0u32.to_le_bytes());
        fake_svs.extend_from_slice(desc);
        let svs_err =
            preflight_decode_bytes_budget_with_hint(&fake_svs, Some("fake.svs")).unwrap_err();
        assert!(
            svs_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "svs_err={svs_err}"
        );

        // 2. Multi-page TIFF where IFD0 is tiny (64x64) but IFD1 is 8000x6000 must fail preflight!
        let mut mp_tiff = Vec::new();
        mp_tiff.extend_from_slice(b"II");
        mp_tiff.extend_from_slice(&42u16.to_le_bytes());
        mp_tiff.extend_from_slice(&8u32.to_le_bytes()); // IFD0 at 8
        let ifd1_offset = 8u32 + 2 + 2 * 12 + 4;
        // IFD0: 64x64
        mp_tiff.extend_from_slice(&2u16.to_le_bytes());
        mp_tiff.extend_from_slice(&256u16.to_le_bytes());
        mp_tiff.extend_from_slice(&4u16.to_le_bytes());
        mp_tiff.extend_from_slice(&1u32.to_le_bytes());
        mp_tiff.extend_from_slice(&64u32.to_le_bytes());
        mp_tiff.extend_from_slice(&257u16.to_le_bytes());
        mp_tiff.extend_from_slice(&4u16.to_le_bytes());
        mp_tiff.extend_from_slice(&1u32.to_le_bytes());
        mp_tiff.extend_from_slice(&64u32.to_le_bytes());
        mp_tiff.extend_from_slice(&ifd1_offset.to_le_bytes());
        // IFD1: 8000x6000
        mp_tiff.extend_from_slice(&2u16.to_le_bytes());
        mp_tiff.extend_from_slice(&256u16.to_le_bytes());
        mp_tiff.extend_from_slice(&4u16.to_le_bytes());
        mp_tiff.extend_from_slice(&1u32.to_le_bytes());
        mp_tiff.extend_from_slice(&8000u32.to_le_bytes());
        mp_tiff.extend_from_slice(&257u16.to_le_bytes());
        mp_tiff.extend_from_slice(&4u16.to_le_bytes());
        mp_tiff.extend_from_slice(&1u32.to_le_bytes());
        mp_tiff.extend_from_slice(&6000u32.to_le_bytes());
        mp_tiff.extend_from_slice(&0u32.to_le_bytes());
        let mp_err = preflight_decode_bytes_budget(&mp_tiff).unwrap_err();
        assert!(
            mp_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "mp_err={mp_err}"
        );

        // 3. JPEG SOF0 declaring 8000x6000 RGB must fail preflight cleanly
        let fake_jpeg = vec![
            0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 0x08, 0x17, 0x70, // height = 6000
            0x1F, 0x40, // width = 8000
            0x03, // 3 components
            0x01, 0x11, 0x00, 0x02, 0x11, 0x00, 0x03, 0x11, 0x00, 0xFF, 0xD9,
        ];
        let jpg_err = preflight_decode_bytes_budget(&fake_jpeg).unwrap_err();
        assert!(
            jpg_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "jpg_err={jpg_err}"
        );

        // 4. BMP header declaring 8000x6000 24-bit RGB must fail preflight cleanly
        let mut fake_bmp = vec![0u8; 54];
        fake_bmp[0..2].copy_from_slice(b"BM");
        fake_bmp[10..14].copy_from_slice(&54u32.to_le_bytes());
        fake_bmp[14..18].copy_from_slice(&40u32.to_le_bytes()); // BITMAPINFOHEADER
        fake_bmp[18..22].copy_from_slice(&8000i32.to_le_bytes());
        fake_bmp[22..26].copy_from_slice(&6000i32.to_le_bytes());
        fake_bmp[26..28].copy_from_slice(&1u16.to_le_bytes());
        fake_bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        let bmp_err = preflight_decode_bytes_budget(&fake_bmp).unwrap_err();
        assert!(
            bmp_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "bmp_err={bmp_err}"
        );

        // 5. GIF89a header declaring 6000x6000 (36M px * 4 RGBA = 144 MiB) must fail preflight cleanly
        let mut fake_gif = vec![0u8; 16];
        fake_gif[0..6].copy_from_slice(b"GIF89a");
        fake_gif[6..8].copy_from_slice(&6000u16.to_le_bytes());
        fake_gif[8..10].copy_from_slice(&6000u16.to_le_bytes());
        fake_gif[13] = 0x3B;
        let gif_err = preflight_decode_bytes_budget(&fake_gif).unwrap_err();
        assert!(
            gif_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "gif_err={gif_err}"
        );

        // 6. NIfTI-1 header declaring 512x512x256 float32 (256 MiB > 96 MiB) must fail preflight cleanly
        let mut fake_nii = vec![0u8; 352];
        fake_nii[0..4].copy_from_slice(&348i32.to_le_bytes());
        fake_nii[40..42].copy_from_slice(&3i16.to_le_bytes()); // ndim = 3
        fake_nii[42..44].copy_from_slice(&512i16.to_le_bytes()); // X
        fake_nii[44..46].copy_from_slice(&512i16.to_le_bytes()); // Y
        fake_nii[46..48].copy_from_slice(&256i16.to_le_bytes()); // Z
        fake_nii[70..72].copy_from_slice(&16i16.to_le_bytes()); // FLOAT32
        fake_nii[72..74].copy_from_slice(&32i16.to_le_bytes());
        fake_nii[344..348].copy_from_slice(b"n+1\0");
        let nii_err = preflight_decode_bytes_budget(&fake_nii).unwrap_err();
        assert!(
            nii_err.contains("WASM_MEMORY_LIMIT_EXCEEDED"),
            "nii_err={nii_err}"
        );
    }
}
