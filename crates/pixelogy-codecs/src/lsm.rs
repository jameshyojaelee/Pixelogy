//! Clean-room pure-Rust decoder for Zeiss Confocal `.lsm` (LSM 510/710/780/880) files.
//!
//! Builds directly on `tiff_io.rs` and parses Zeiss private TIFF tag `34412` (`CZ-LSMINFO`):
//! - Voxel dimensions (`voxel_size_x/y/z` in meters -> `µm`) and `time_interval` / `timestamps`
//! - `ChannelColors` block (channel names & `#RRGGBB` colors)
//! - `ChannelWavelength` block (spectral emission ranges -> midpoint nm)
//! - Hierarchical `ScanInformation` block (objective, dye/fluorophore names, excitation wavelengths,
//!   detection filters, pinhole diameters)
//! - Skips interleaved reduced-resolution thumbnail IFDs (`NewSubfileType & 1 != 0`)
//! - Splits multi-sample fluorescence IFDs into lossless per-channel `(C, Z, T)` planes
//!   preserving 8-bit, 12-bit (`PixelType::U12` in `U16`), 16-bit, and 32-bit float precision

use crate::bridge::bridge_recommendation_for;
use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, TiffDocument, MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES,
    TAG_CZ_LSMINFO, TAG_IMAGE_DESCRIPTION, TAG_SOFTWARE,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use std::collections::BTreeMap;

pub const LSM_MAGIC_V1: u32 = 0x0300_494C;
pub const LSM_MAGIC_V2: u32 = 0x0400_494C;

// ScanInformation entry types
pub const LSM_ENTRY_TYPE_SUBBLOCK: u32 = 0;
pub const LSM_ENTRY_TYPE_LONG: u32 = 2;
pub const LSM_ENTRY_TYPE_RATIONAL: u32 = 4;
pub const LSM_ENTRY_TYPE_ASCII: u32 = 5;

// ScanInformation entry IDs
pub const LSM_SUBBLOCK_RECORDING: u32 = 0x0100_0000;
pub const LSM_RECORDING_NAME: u32 = 0x0100_0001;
pub const LSM_RECORDING_OBJECTIVE: u32 = 0x0100_0004;
pub const LSM_SUBBLOCK_DETECTION_CHANNEL: u32 = 0x0700_0000;
pub const LSM_DETECTION_PINHOLE: u32 = 0x0700_000B;
pub const LSM_DETECTION_FILTER_NAME: u32 = 0x0700_000E;
pub const LSM_DETECTION_CHANNEL_NAME: u32 = 0x0700_0014;
pub const LSM_DETECTION_DYE_NAME: u32 = 0x0700_0017;
pub const LSM_DETECTION_SPI_START: u32 = 0x0700_0023;
pub const LSM_DETECTION_SPI_END: u32 = 0x0700_0024;
pub const LSM_SUBBLOCK_ILLUMINATION_CHANNEL: u32 = 0x0900_0000;
pub const LSM_ILLUM_NAME: u32 = 0x0900_0001;
pub const LSM_ILLUM_POWER: u32 = 0x0900_0002;
pub const LSM_ILLUM_WAVELENGTH: u32 = 0x0900_0003;
pub const LSM_ILLUM_ACQUIRE: u32 = 0x0900_0004;
pub const LSM_SUBBLOCK_END: u32 = 0xFFFF_FFFF;

const MAX_SCAN_ENTRIES: usize = 65_536;
const MAX_SCAN_DEPTH: usize = 32;

/// Parsed fields from Zeiss private TIFF tag `34412` (`CZ-LSMINFO`).
#[derive(Debug, Clone)]
pub struct CzLsmInfo {
    pub magic_number: u32,
    pub structure_size: i32,
    pub dimension_x: usize,
    pub dimension_y: usize,
    pub dimension_z: usize,
    pub dimension_channels: usize,
    pub dimension_time: usize,
    pub data_type: i32,
    pub voxel_size_x_m: f64,
    pub voxel_size_y_m: f64,
    pub voxel_size_z_m: f64,
    pub scan_type: u16,
    pub spectral_scan: u16,
    pub offset_channel_colors: u32,
    pub time_interval_s: f64,
    pub offset_channel_data_types: u32,
    pub offset_scan_information: u32,
    pub offset_timestamps: u32,
    pub offset_channel_wavelength: u32,
}

#[derive(Debug, Default)]
struct LsmDetectionChannelInfo {
    name: Option<String>,
    dye_name: Option<String>,
    filter_name: Option<String>,
    pinhole_um: Option<f64>,
    spi_start_nm: Option<f64>,
    spi_end_nm: Option<f64>,
}

#[derive(Debug, Default)]
struct LsmIllumChannelInfo {
    name: Option<String>,
    wavelength_nm: Option<f64>,
    power: Option<f64>,
    acquire: bool,
}

#[derive(Debug, Default)]
struct LsmScanInfo {
    recording_name: Option<String>,
    objective: Option<String>,
    detection_channels: Vec<LsmDetectionChannelInfo>,
    illumination_channels: Vec<LsmIllumChannelInfo>,
}

fn read_u16(bytes: &[u8], off: usize, le: bool) -> Result<u16, CodecError> {
    let end = off.checked_add(2).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(if le {
        u16::from_le_bytes([b[0], b[1]])
    } else {
        u16::from_be_bytes([b[0], b[1]])
    })
}

fn read_u32(bytes: &[u8], off: usize, le: bool) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(if le {
        u32::from_le_bytes([b[0], b[1], b[2], b[3]])
    } else {
        u32::from_be_bytes([b[0], b[1], b[2], b[3]])
    })
}

fn read_i32(bytes: &[u8], off: usize, le: bool) -> Result<i32, CodecError> {
    Ok(read_u32(bytes, off, le)? as i32)
}

fn read_f64(bytes: &[u8], off: usize, le: bool) -> Result<f64, CodecError> {
    let end = off.checked_add(8).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    let bits = if le {
        u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    } else {
        u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
    };
    Ok(f64::from_bits(bits))
}

fn trim_ascii(raw: &[u8]) -> String {
    let slice = match raw.iter().position(|&b| b == 0) {
        Some(nul) => &raw[..nul],
        None => raw,
    };
    String::from_utf8_lossy(slice).trim().to_string()
}

fn bgr_u32_to_hex(bgr: u32) -> String {
    let r = (bgr & 0xFF) as u8;
    let g = ((bgr >> 8) & 0xFF) as u8;
    let b = ((bgr >> 16) & 0xFF) as u8;
    format!("#{r:02X}{g:02X}{b:02X}")
}

/// Parse Zeiss `CZ-LSMINFO` binary struct from TIFF tag `34412`.
pub fn parse_cz_lsminfo(raw: &[u8], little_endian: bool) -> Result<CzLsmInfo, CodecError> {
    if raw.len() < 92 {
        return Err(CodecError::MalformedHeader(format!(
            "Truncated CZ-LSMINFO tag ({} bytes, need >= 92)",
            raw.len()
        )));
    }
    let magic_number = read_u32(raw, 0, little_endian)?;
    if magic_number != LSM_MAGIC_V1 && magic_number != LSM_MAGIC_V2 {
        return Err(CodecError::MalformedHeader(format!(
            "Unexpected CZ-LSMINFO magic 0x{magic_number:08X}"
        )));
    }
    let structure_size = read_i32(raw, 4, little_endian)?;
    let dim_x = read_i32(raw, 8, little_endian)?.max(0) as usize;
    let dim_y = read_i32(raw, 12, little_endian)?.max(0) as usize;
    let dim_z = read_i32(raw, 16, little_endian)?.max(1) as usize;
    let dim_c = read_i32(raw, 20, little_endian)?.max(1) as usize;
    let dim_t = read_i32(raw, 24, little_endian)?.max(1) as usize;
    let data_type = read_i32(raw, 28, little_endian)?;

    let voxel_size_x_m = read_f64(raw, 40, little_endian)?;
    let voxel_size_y_m = read_f64(raw, 48, little_endian)?;
    let voxel_size_z_m = read_f64(raw, 56, little_endian)?;

    let scan_type = read_u16(raw, 88, little_endian)?;
    let spectral_scan = read_u16(raw, 90, little_endian)?;

    let offset_channel_colors = if raw.len() >= 112 {
        read_u32(raw, 108, little_endian)?
    } else {
        0
    };
    let time_interval_s = if raw.len() >= 120 {
        read_f64(raw, 112, little_endian)?
    } else {
        0.0
    };
    let offset_channel_data_types = if raw.len() >= 124 {
        read_u32(raw, 120, little_endian)?
    } else {
        0
    };
    let offset_scan_information = if raw.len() >= 128 {
        read_u32(raw, 124, little_endian)?
    } else {
        0
    };
    let offset_timestamps = if raw.len() >= 136 {
        read_u32(raw, 132, little_endian)?
    } else {
        0
    };
    let offset_channel_wavelength = if raw.len() >= 208 {
        read_u32(raw, 204, little_endian)?
    } else {
        0
    };

    Ok(CzLsmInfo {
        magic_number,
        structure_size,
        dimension_x: dim_x,
        dimension_y: dim_y,
        dimension_z: dim_z,
        dimension_channels: dim_c,
        dimension_time: dim_t,
        data_type,
        voxel_size_x_m,
        voxel_size_y_m,
        voxel_size_z_m,
        scan_type,
        spectral_scan,
        offset_channel_colors,
        time_interval_s,
        offset_channel_data_types,
        offset_scan_information,
        offset_timestamps,
        offset_channel_wavelength,
    })
}

fn parse_channel_colors(bytes: &[u8], offset: u32, le: bool) -> (Vec<Option<String>>, Vec<String>) {
    let off = offset as usize;
    if off == 0 || off.checked_add(24).is_none_or(|e| e > bytes.len()) {
        return (Vec::new(), Vec::new());
    }
    let Ok(num_colors_raw) = read_i32(bytes, off + 4, le) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(num_names_raw) = read_i32(bytes, off + 8, le) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(colors_rel_raw) = read_i32(bytes, off + 12, le) else {
        return (Vec::new(), Vec::new());
    };
    let Ok(names_rel_raw) = read_i32(bytes, off + 16, le) else {
        return (Vec::new(), Vec::new());
    };

    let num_colors = num_colors_raw.clamp(0, MAX_CHANNELS as i32) as usize;
    let num_names = num_names_raw.clamp(0, MAX_CHANNELS as i32) as usize;

    let mut colors = Vec::with_capacity(num_colors.min(bytes.len() / 4));
    if colors_rel_raw >= 0 {
        if let Some(c_base) = off.checked_add(colors_rel_raw as usize) {
            for i in 0..num_colors {
                if let Some(p) = i.checked_mul(4).and_then(|d| c_base.checked_add(d)) {
                    if let Ok(bgr) = read_u32(bytes, p, le) {
                        colors.push(Some(bgr_u32_to_hex(bgr)));
                    }
                }
            }
        }
    }

    let mut names = Vec::with_capacity(num_names.min(bytes.len() / 4));
    if names_rel_raw >= 0 {
        if let Some(mut pos) = off.checked_add(names_rel_raw as usize) {
            for _ in 0..num_names {
                let Ok(len_u32) = read_u32(bytes, pos, le) else {
                    break;
                };
                let len = (len_u32 as usize).min(4096);
                let Some(str_start) = pos.checked_add(4) else {
                    break;
                };
                let Some(str_end) = str_start.checked_add(len) else {
                    break;
                };
                let Some(raw) = bytes.get(str_start..str_end) else {
                    break;
                };
                names.push(trim_ascii(raw));
                pos = str_end;
            }
        }
    }

    (colors, names)
}

fn parse_channel_wavelengths(bytes: &[u8], offset: u32, le: bool) -> Vec<(f64, f64)> {
    let off = offset as usize;
    if off == 0 || off.checked_add(4).is_none_or(|e| e > bytes.len()) {
        return Vec::new();
    }
    let Ok(count_raw) = read_i32(bytes, off, le) else {
        return Vec::new();
    };
    let count = count_raw.clamp(0, MAX_CHANNELS as i32) as usize;
    let mut out = Vec::with_capacity(count.min(bytes.len() / 16));
    for i in 0..count {
        let Some(p) = i
            .checked_mul(16)
            .and_then(|d| off.checked_add(4)?.checked_add(d))
        else {
            break;
        };
        let Some(p_end) = p.checked_add(8) else {
            break;
        };
        let (Ok(s), Ok(e)) = (read_f64(bytes, p, le), read_f64(bytes, p_end, le)) else {
            break;
        };
        if s.is_finite() && e.is_finite() && s > 0.0 && e > 0.0 {
            // Standard Zeiss stores wavelength in meters (e.g. 510e-9); convert to nm
            let s_nm = if s < 1e-3 { s * 1e9 } else { s };
            let e_nm = if e < 1e-3 { e * 1e9 } else { e };
            out.push((s_nm, e_nm));
        }
    }
    out
}

fn parse_timestamps(bytes: &[u8], offset: u32, le: bool) -> Vec<f64> {
    let off = offset as usize;
    if off == 0 || off.checked_add(8).is_none_or(|e| e > bytes.len()) {
        return Vec::new();
    }
    let Ok(count_raw) = read_i32(bytes, off + 4, le) else {
        return Vec::new();
    };
    let count = count_raw.clamp(0, MAX_PLANES as i32) as usize;
    let mut out = Vec::with_capacity(count.min(bytes.len() / 8));
    for i in 0..count {
        let Some(p) = i
            .checked_mul(8)
            .and_then(|d| off.checked_add(8)?.checked_add(d))
        else {
            break;
        };
        if let Ok(ts) = read_f64(bytes, p, le) {
            if ts.is_finite() {
                out.push(ts);
            }
        } else {
            break;
        }
    }
    out
}

fn parse_scan_information(bytes: &[u8], offset: u32, le: bool) -> LsmScanInfo {
    let mut info = LsmScanInfo::default();
    let mut pos = offset as usize;
    if pos == 0 || pos >= bytes.len() {
        return info;
    }

    let mut depth = 0usize;
    let mut in_detection = false;
    let mut in_illum = false;
    let mut entries_seen = 0usize;

    while pos.checked_add(12).is_some_and(|e| e <= bytes.len()) && entries_seen < MAX_SCAN_ENTRIES {
        let Ok(entry_id) = read_u32(bytes, pos, le) else {
            break;
        };
        let Ok(entry_type) = read_u32(bytes, pos + 4, le) else {
            break;
        };
        let Ok(data_size_u32) = read_u32(bytes, pos + 8, le) else {
            break;
        };
        pos += 12;
        entries_seen += 1;

        let data_size = data_size_u32 as usize;
        let Some(data_end) = pos.checked_add(data_size) else {
            break;
        };
        if data_end > bytes.len() {
            break;
        }
        let payload = &bytes[pos..data_end];
        pos = data_end;

        if entry_id == LSM_SUBBLOCK_END {
            if in_detection {
                in_detection = false;
            }
            if in_illum {
                in_illum = false;
            }
            if depth == 0 {
                break;
            }
            depth -= 1;
            if depth == 0 {
                break;
            }
            continue;
        }

        if entry_type == LSM_ENTRY_TYPE_SUBBLOCK {
            if depth >= MAX_SCAN_DEPTH {
                break;
            }
            depth += 1;
            if entry_id == LSM_SUBBLOCK_DETECTION_CHANNEL
                && info.detection_channels.len() < MAX_CHANNELS
            {
                info.detection_channels
                    .push(LsmDetectionChannelInfo::default());
                in_detection = true;
            } else if entry_id == LSM_SUBBLOCK_ILLUMINATION_CHANNEL
                && info.illumination_channels.len() < MAX_CHANNELS
            {
                info.illumination_channels
                    .push(LsmIllumChannelInfo::default());
                in_illum = true;
            }
            continue;
        }

        match (entry_id, entry_type) {
            (LSM_RECORDING_NAME, LSM_ENTRY_TYPE_ASCII) => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    info.recording_name = Some(s);
                }
            }
            (LSM_RECORDING_OBJECTIVE, LSM_ENTRY_TYPE_ASCII) => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    info.objective = Some(s);
                }
            }
            (LSM_DETECTION_CHANNEL_NAME, LSM_ENTRY_TYPE_ASCII) if in_detection => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    if let Some(ch) = info.detection_channels.last_mut() {
                        ch.name = Some(s);
                    }
                }
            }
            (LSM_DETECTION_DYE_NAME, LSM_ENTRY_TYPE_ASCII) if in_detection => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    if let Some(ch) = info.detection_channels.last_mut() {
                        ch.dye_name = Some(s);
                    }
                }
            }
            (LSM_DETECTION_FILTER_NAME, LSM_ENTRY_TYPE_ASCII) if in_detection => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    if let Some(ch) = info.detection_channels.last_mut() {
                        ch.filter_name = Some(s);
                    }
                }
            }
            (LSM_DETECTION_PINHOLE, LSM_ENTRY_TYPE_RATIONAL)
                if in_detection && payload.len() >= 8 =>
            {
                if let Ok(v) = read_f64(payload, 0, le) {
                    if v.is_finite() && v > 0.0 {
                        if let Some(ch) = info.detection_channels.last_mut() {
                            ch.pinhole_um = Some(v);
                        }
                    }
                }
            }
            (LSM_DETECTION_SPI_START, LSM_ENTRY_TYPE_RATIONAL)
                if in_detection && payload.len() >= 8 =>
            {
                if let Ok(v) = read_f64(payload, 0, le) {
                    if v.is_finite() && v > 0.0 {
                        if let Some(ch) = info.detection_channels.last_mut() {
                            ch.spi_start_nm = Some(v);
                        }
                    }
                }
            }
            (LSM_DETECTION_SPI_END, LSM_ENTRY_TYPE_RATIONAL)
                if in_detection && payload.len() >= 8 =>
            {
                if let Ok(v) = read_f64(payload, 0, le) {
                    if v.is_finite() && v > 0.0 {
                        if let Some(ch) = info.detection_channels.last_mut() {
                            ch.spi_end_nm = Some(v);
                        }
                    }
                }
            }
            (LSM_ILLUM_NAME, LSM_ENTRY_TYPE_ASCII) if in_illum => {
                let s = trim_ascii(payload);
                if !s.is_empty() {
                    if let Some(ic) = info.illumination_channels.last_mut() {
                        ic.name = Some(s);
                    }
                }
            }
            (LSM_ILLUM_POWER, LSM_ENTRY_TYPE_RATIONAL) if in_illum && payload.len() >= 8 => {
                if let Ok(v) = read_f64(payload, 0, le) {
                    if v.is_finite() {
                        if let Some(ic) = info.illumination_channels.last_mut() {
                            ic.power = Some(v);
                        }
                    }
                }
            }
            (LSM_ILLUM_WAVELENGTH, LSM_ENTRY_TYPE_RATIONAL) if in_illum && payload.len() >= 8 => {
                if let Ok(v) = read_f64(payload, 0, le) {
                    if v.is_finite() && v > 0.0 {
                        if let Some(ic) = info.illumination_channels.last_mut() {
                            ic.wavelength_nm = Some(v);
                        }
                    }
                }
            }
            (LSM_ILLUM_ACQUIRE, LSM_ENTRY_TYPE_LONG) if in_illum && payload.len() >= 4 => {
                if let Ok(v) = read_i32(payload, 0, le) {
                    if let Some(ic) = info.illumination_channels.last_mut() {
                        ic.acquire = v != 0;
                    }
                }
            }
            _ => {}
        }
    }

    info
}

fn split_interleaved_plane(
    plane: ImagePlane,
    z: usize,
    t: usize,
    override_pixel_type: Option<PixelType>,
    override_bit_depth: Option<u8>,
) -> Result<Vec<ImagePlane>, CodecError> {
    let spp = usize::from(plane.samples_per_pixel);
    let source_pixel_type = override_pixel_type.unwrap_or(plane.source_pixel_type);
    let effective_bit_depth = override_bit_depth.unwrap_or(plane.effective_bit_depth);

    if spp <= 1 {
        let mut p = plane;
        p.z = z;
        p.t = t;
        p.source_pixel_type = source_pixel_type;
        p.effective_bit_depth = effective_bit_depth;
        return Ok(vec![p]);
    }

    let pixel_count = (plane.width as usize)
        .checked_mul(plane.height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let expected = pixel_count
        .checked_mul(spp)
        .ok_or(CodecError::OutOfBounds)?;
    if plane.pixels.len() != expected {
        return Err(CodecError::OutOfBounds);
    }

    let mut out = Vec::with_capacity(spp);
    for c in 0..spp {
        let ch_pixels = match &plane.pixels {
            PixelBuffer::U8(v) => {
                let mut buf = Vec::with_capacity(pixel_count);
                for i in 0..pixel_count {
                    buf.push(v[i * spp + c]);
                }
                PixelBuffer::U8(buf)
            }
            PixelBuffer::U16(v) => {
                let mut buf = Vec::with_capacity(pixel_count);
                for i in 0..pixel_count {
                    buf.push(v[i * spp + c]);
                }
                PixelBuffer::U16(buf)
            }
            PixelBuffer::I16(v) => {
                let mut buf = Vec::with_capacity(pixel_count);
                for i in 0..pixel_count {
                    buf.push(v[i * spp + c]);
                }
                PixelBuffer::I16(buf)
            }
            PixelBuffer::F32(v) => {
                let mut buf = Vec::with_capacity(pixel_count);
                for i in 0..pixel_count {
                    buf.push(v[i * spp + c]);
                }
                PixelBuffer::F32(buf)
            }
        };
        out.push(ImagePlane {
            c,
            z,
            t,
            width: plane.width,
            height: plane.height,
            samples_per_pixel: 1,
            source_pixel_type,
            effective_bit_depth,
            pixels: ch_pixels,
            label: None,
        });
    }
    Ok(out)
}

/// Decode a Zeiss `.lsm` confocal microscopy TIFF container into a normalized `DecodedImage`.
pub fn decode_lsm(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let first = &doc.ifds[0];

    let lsm_info = first
        .tag_raw_bytes(bytes, TAG_CZ_LSMINFO)
        .map(|raw| parse_cz_lsminfo(raw, doc.little_endian))
        .transpose()?;

    // Collect full-resolution IFDs matching IFD0 dimensions (skip Zeiss thumbnail IFDs)
    let mut full_res_ifds = Vec::new();
    let mut thumbnail_count = 0usize;
    for (idx, ifd) in doc.ifds.iter().enumerate() {
        let is_thumb = idx > 0
            && ((ifd.new_subfile_type & 1) != 0
                || ifd.width != first.width
                || ifd.height != first.height);
        if !is_thumb {
            full_res_ifds.push(idx);
        } else {
            thumbnail_count += 1;
        }
    }

    if full_res_ifds.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Zeiss .lsm contains no full-resolution IFDs".to_string(),
        ));
    }

    // Parse auxiliary Zeiss metadata blocks referenced by CZ-LSMINFO
    let (ch_colors, ch_names) = lsm_info
        .as_ref()
        .map(|info| parse_channel_colors(bytes, info.offset_channel_colors, doc.little_endian))
        .unwrap_or_default();
    let ch_wavelengths = lsm_info
        .as_ref()
        .map(|info| {
            parse_channel_wavelengths(bytes, info.offset_channel_wavelength, doc.little_endian)
        })
        .unwrap_or_default();
    let timestamps = lsm_info
        .as_ref()
        .map(|info| parse_timestamps(bytes, info.offset_timestamps, doc.little_endian))
        .unwrap_or_default();
    let scan_info = lsm_info
        .as_ref()
        .map(|info| parse_scan_information(bytes, info.offset_scan_information, doc.little_endian))
        .unwrap_or_default();

    // Determine effective pixel type override for 12-bit Zeiss LSM (data_type == 2 stored in 16-bit)
    let (override_pt, override_bd) = match lsm_info.as_ref().map(|i| i.data_type) {
        Some(2) if first.primary_bits_per_sample() == 16 => (Some(PixelType::U12), Some(12u8)),
        _ => (None, None),
    };

    let declared_z = lsm_info.as_ref().map(|i| i.dimension_z).unwrap_or(1).max(1);
    let declared_c = lsm_info
        .as_ref()
        .map(|i| i.dimension_channels)
        .unwrap_or_else(|| usize::from(first.samples_per_pixel))
        .max(1);
    let declared_t = lsm_info
        .as_ref()
        .map(|i| i.dimension_time)
        .unwrap_or(1)
        .max(1);

    let mut planes = Vec::new();
    let mut cumulative_bytes = 0usize;
    let first_spp = usize::from(first.samples_per_pixel);

    for (slice_idx, &ifd_idx) in full_res_ifds.iter().enumerate() {
        let ifd = &doc.ifds[ifd_idx];
        let decoded = match decode_ifd_plane(bytes, ifd, 0, slice_idx, 0, None) {
            Ok(p) => p,
            Err(CodecError::UnsupportedCompression(_)) => {
                return Err(CodecError::ExternalBridgeRequired {
                    format: DetectedFormat::ZeissLsm,
                    recommendation: bridge_recommendation_for(DetectedFormat::ZeissLsm),
                });
            }
            Err(e) => return Err(e),
        };

        cumulative_bytes = cumulative_bytes
            .checked_add(decoded.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        if first_spp > 1 {
            // Each IFD holds all C channels for a single (Z, T) slice
            let z = slice_idx % declared_z;
            let t = slice_idx / declared_z;
            let split = split_interleaved_plane(decoded, z, t, override_pt, override_bd)?;
            planes.extend(split);
        } else if declared_c > 1 && full_res_ifds.len() >= declared_c {
            // One channel per IFD
            let c = slice_idx % declared_c;
            let zt = slice_idx / declared_c;
            let z = zt % declared_z;
            let t = zt / declared_z;
            let mut p = decoded;
            p.c = c;
            p.z = z;
            p.t = t;
            if let Some(pt) = override_pt {
                p.source_pixel_type = pt;
            }
            if let Some(bd) = override_bd {
                p.effective_bit_depth = bd;
            }
            planes.push(p);
        } else {
            let z = slice_idx % declared_z;
            let t = slice_idx / declared_z;
            let mut p = decoded;
            p.c = 0;
            p.z = z;
            p.t = t;
            if let Some(pt) = override_pt {
                p.source_pixel_type = pt;
            }
            if let Some(bd) = override_bd {
                p.effective_bit_depth = bd;
            }
            planes.push(p);
        }

        if planes.len() > MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }
    }

    let size_c = planes
        .iter()
        .map(|p| p.c + 1)
        .max()
        .unwrap_or(1)
        .max(declared_c.min(MAX_CHANNELS));
    let size_z = planes.iter().map(|p| p.z + 1).max().unwrap_or(1);
    let size_t = planes.iter().map(|p| p.t + 1).max().unwrap_or(1);

    let active_illums: Vec<&LsmIllumChannelInfo> = {
        let acquired: Vec<_> = scan_info
            .illumination_channels
            .iter()
            .filter(|ic| ic.acquire && ic.wavelength_nm.is_some())
            .collect();
        if !acquired.is_empty() {
            acquired
        } else {
            scan_info
                .illumination_channels
                .iter()
                .filter(|ic| ic.wavelength_nm.is_some())
                .collect()
        }
    };

    let mut channels = Vec::with_capacity(size_c);
    for c in 0..size_c {
        let det = scan_info.detection_channels.get(c);
        let ch_name = ch_names
            .get(c)
            .filter(|s| !s.is_empty())
            .cloned()
            .or_else(|| det.and_then(|d| d.name.clone()))
            .unwrap_or_else(|| format!("Channel {c}"));
        let color_hex = ch_colors.get(c).and_then(|o| o.clone());
        let emission_nm = ch_wavelengths
            .get(c)
            .map(|(s, e)| 0.5 * (s + e))
            .or_else(|| {
                det.and_then(|d| match (d.spi_start_nm, d.spi_end_nm) {
                    (Some(s), Some(e)) => Some(0.5 * (s + e)),
                    (Some(s), None) => Some(s),
                    (None, Some(e)) => Some(e),
                    (None, None) => None,
                })
            });
        let excitation_nm = active_illums.get(c).and_then(|ic| ic.wavelength_nm);
        let fluorophore = det.and_then(|d| d.dye_name.clone());

        channels.push(ChannelMeta {
            index: c,
            id: format!("LSM:Channel:{c}"),
            name: ch_name,
            color_hex,
            excitation_nm,
            emission_nm,
            fluorophore,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    for plane in &mut planes {
        if let Some(ch) = channels.get(plane.c) {
            plane.label = Some(ch.name.clone());
        }
    }

    let calibration = if let Some(info) = &lsm_info {
        let sx = (info.voxel_size_x_m.is_finite() && info.voxel_size_x_m > 0.0)
            .then_some(info.voxel_size_x_m * 1_000_000.0);
        let sy = (info.voxel_size_y_m.is_finite() && info.voxel_size_y_m > 0.0)
            .then_some(info.voxel_size_y_m * 1_000_000.0);
        let sz = (info.voxel_size_z_m.is_finite() && info.voxel_size_z_m > 0.0)
            .then_some(info.voxel_size_z_m * 1_000_000.0);
        let dt = if info.time_interval_s.is_finite() && info.time_interval_s > 0.0 {
            Some(info.time_interval_s)
        } else if timestamps.len() >= 2 {
            let diff = timestamps[1] - timestamps[0];
            (diff.is_finite() && diff > 0.0).then_some(diff)
        } else {
            None
        };
        if sx.is_some() || sy.is_some() || sz.is_some() || dt.is_some() {
            PhysicalCalibration {
                size_x: sx,
                size_y: sy,
                size_z: sz,
                unit: if sx.is_some() || sy.is_some() || sz.is_some() {
                    "µm".to_string()
                } else {
                    "px".to_string()
                },
                time_increment_s: dt,
                source: "zeiss_lsm_info".to_string(),
            }
        } else {
            first.calibration_from_resolution(bytes)
        }
    } else {
        first.calibration_from_resolution(bytes)
    };

    let first_plane = &planes[0];
    let mut metadata = BTreeMap::new();
    if let Some(info) = &lsm_info {
        metadata.insert(
            "lsm.magic".to_string(),
            format!("0x{:08X}", info.magic_number),
        );
        metadata.insert("lsm.scan_type".to_string(), info.scan_type.to_string());
        metadata.insert(
            "lsm.spectral_scan".to_string(),
            info.spectral_scan.to_string(),
        );
        metadata.insert("lsm.data_type".to_string(), info.data_type.to_string());
        metadata.insert("lsm.declared_t".to_string(), declared_t.to_string());
    }
    if let Some(rec) = scan_info.recording_name {
        metadata.insert("lsm.recording_name".to_string(), rec);
    }
    if let Some(obj) = scan_info.objective {
        metadata.insert("lsm.objective".to_string(), obj);
    }
    for (idx, det) in scan_info.detection_channels.iter().enumerate() {
        if let Some(pin) = det.pinhole_um {
            metadata.insert(format!("lsm.ch{idx}.pinhole_um"), format!("{pin:.2}"));
        }
        if let Some(flt) = &det.filter_name {
            metadata.insert(format!("lsm.ch{idx}.filter"), flt.clone());
        }
    }
    if let Some(sw) = first.tag_ascii(bytes, TAG_SOFTWARE) {
        metadata.insert("software".to_string(), sw);
    }
    if let Some(desc) = first.tag_ascii(bytes, TAG_IMAGE_DESCRIPTION) {
        metadata.insert("image_description".to_string(), desc);
    }
    metadata.insert(
        "lsm.thumbnail_ifds".to_string(),
        thumbnail_count.to_string(),
    );
    metadata.insert("lsm.ifd_count".to_string(), doc.ifds.len().to_string());

    Ok(DecodedImage {
        format: DetectedFormat::ZeissLsm,
        name: name.to_string(),
        size_x: first.width,
        size_y: first.height,
        size_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: first_plane.source_pixel_type,
        effective_bit_depth: first_plane.effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
