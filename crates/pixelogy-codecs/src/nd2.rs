//! Clean-room pure-Rust decoder for Nikon NIS-Elements `.nd2` (v2/v3 chunked binary container).
//!
//! Supports:
//! - ND2 v2/v3 chunk headers (`0x0ABECEDA`) and trailing chunk map directory
//!   (`ND2 CHUNK MAP SIGNATURE 0000001!`) with sequential chunk-walk fallback
//! - XML, JSON, and CLX LiteVariant (`LV`) binary metadata parsing
//! - Uncompressed, zlib (`miniz_oxide`), and Zstd (`ruzstd`) frame payloads
//! - Lossless 8/12/14/16-bit unsigned integer and 32-bit float pixel buffers
//! - Graceful `ExternalBridgeRequired` fallback for lossy or unsupported compressions

use crate::bridge::bridge_recommendation_for;
use crate::error::CodecError;
use crate::tiff_io::{decode_zstd_bounded, MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use serde_json::Value as JsonValue;
use std::collections::{BTreeMap, HashSet};

pub const ND2_CHUNK_MAGIC: [u8; 4] = [0xDA, 0xCE, 0xBE, 0x0A];
pub const ND2_FILE_SIGNATURE_NAME: &str = "ND2 FILE SIGNATURE CHUNK NAME01!";
pub const ND2_CHUNK_MAP_SIGNATURE: &[u8; 32] = b"ND2 CHUNK MAP SIGNATURE 0000001!";

// Real Nikon ND2 `eCompression` enum: 0 = lossless (zlib), 1 = lossy, 2 = none (uncompressed).
pub const ND2_COMPRESSION_ZLIB: u32 = 0;
pub const ND2_COMPRESSION_LOSSY: u32 = 1;
pub const ND2_COMPRESSION_NONE: u32 = 2;
pub const ND2_COMPRESSION_ZSTD: u32 = 4;

const MAX_CHUNKS: usize = 131_072;
const MAX_CHUNK_NAME_LEN: usize = 65_536;
const MAX_METADATA_BYTES: usize = 64 * 1024 * 1024;
const MAX_CLX_DEPTH: usize = 32;
const MAX_CLX_COMPRESS_DEPTH: usize = 8;
const MAX_CLX_ITEMS: usize = 65_536;

// CLX LiteVariant type tags
const CLX_BOOL: u8 = 1;
const CLX_INT32: u8 = 2;
const CLX_UINT32: u8 = 3;
const CLX_INT64: u8 = 4;
const CLX_UINT64: u8 = 5;
const CLX_DOUBLE: u8 = 6;
const CLX_VOIDPOINTER: u8 = 7;
const CLX_STRING: u8 = 8;
const CLX_BYTEARRAY: u8 = 9;
const CLX_DEPRECATED: u8 = 10;
const CLX_LEVEL: u8 = 11;
const CLX_COMPRESS: u8 = 12;

#[derive(Debug, Clone)]
struct Nd2ChunkRef {
    name: String,
    data_start: usize,
    data_len: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nd2PixelFormat {
    Signed,   // ePixelType = 0
    Unsigned, // ePixelType = 1 (default)
    Float,    // ePixelType = 2
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Nd2SampleEncoding {
    U8,
    I8,
    U12,
    U16,
    I16,
    U32,
    I32,
    F32,
}

impl Nd2SampleEncoding {
    fn source_pixel_type(self) -> PixelType {
        match self {
            Self::U8 => PixelType::U8,
            Self::U12 => PixelType::U12,
            Self::U16 => PixelType::U16,
            Self::I8 | Self::I16 => PixelType::I16,
            Self::U32 | Self::I32 | Self::F32 => PixelType::F32,
        }
    }

    fn raw_bytes_per_sample(self) -> usize {
        match self {
            Self::U8 | Self::I8 => 1,
            Self::U12 | Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
        }
    }

    fn out_bytes_per_sample(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::I8 | Self::U12 | Self::U16 | Self::I16 => 2,
            Self::U32 | Self::I32 | Self::F32 => 4,
        }
    }

    fn source_dtype_label(self) -> Option<&'static str> {
        match self {
            Self::I8 => Some("int8"),
            Self::U32 => Some("uint32"),
            Self::I32 => Some("int32"),
            _ => None,
        }
    }
}

#[derive(Debug, Default)]
struct Nd2Metadata {
    version: Option<String>,
    width: Option<u32>,
    height: Option<u32>,
    width_bytes: Option<usize>,
    comps: Option<usize>,
    bpc_in_memory: Option<u8>,
    bpc_significant: Option<u8>,
    pixel_format: Option<Nd2PixelFormat>,
    sequence_count: Option<usize>,
    compression: Option<u32>,
    size_z: Option<usize>,
    size_t: Option<usize>,
    calibration_x_um: Option<f64>,
    calibration_y_um: Option<f64>,
    z_step_um: Option<f64>,
    time_increment_s: Option<f64>,
    channels: Vec<ChannelMeta>,
    plane_comp_counts: Vec<usize>,
    kv: BTreeMap<String, String>,
}

fn le_u16(bytes: &[u8], off: usize) -> Result<u16, CodecError> {
    let end = off.checked_add(2).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u16::from_le_bytes([b[0], b[1]]))
}

fn le_u32(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
}

fn le_i32(bytes: &[u8], off: usize) -> Result<i32, CodecError> {
    Ok(le_u32(bytes, off)? as i32)
}

fn le_u64(bytes: &[u8], off: usize) -> Result<u64, CodecError> {
    let end = off.checked_add(8).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn le_i64(bytes: &[u8], off: usize) -> Result<i64, CodecError> {
    Ok(le_u64(bytes, off)? as i64)
}

fn le_f64(bytes: &[u8], off: usize) -> Result<f64, CodecError> {
    Ok(f64::from_bits(le_u64(bytes, off)?))
}

fn bgr_u32_to_hex(bgr: u32) -> String {
    let r = (bgr & 0xFF) as u8;
    let g = ((bgr >> 8) & 0xFF) as u8;
    let b = ((bgr >> 16) & 0xFF) as u8;
    format!("#{r:02X}{g:02X}{b:02X}")
}

fn parse_chunk_header(bytes: &[u8], offset: usize) -> Result<(Nd2ChunkRef, usize), CodecError> {
    let hdr_end = offset.checked_add(16).ok_or(CodecError::OutOfBounds)?;
    let hdr = bytes.get(offset..hdr_end).ok_or(CodecError::OutOfBounds)?;
    if hdr[0..4] != ND2_CHUNK_MAGIC {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid ND2 chunk magic at offset {offset}"
        )));
    }
    let name_len = usize::try_from(le_u32(hdr, 4)?).map_err(|_| CodecError::OutOfBounds)?;
    if name_len > MAX_CHUNK_NAME_LEN {
        return Err(CodecError::OutOfBounds);
    }
    let data_len_u64 = le_u64(hdr, 8)?;
    let data_len = usize::try_from(data_len_u64).map_err(|_| CodecError::OutOfBounds)?;

    let name_end = hdr_end
        .checked_add(name_len)
        .ok_or(CodecError::OutOfBounds)?;
    let data_end = name_end
        .checked_add(data_len)
        .ok_or(CodecError::OutOfBounds)?;
    if data_end > bytes.len() {
        return Err(CodecError::OutOfBounds);
    }

    let raw_name = &bytes[hdr_end..name_end];
    let trimmed = match raw_name.iter().position(|&b| b == 0) {
        Some(nul) => &raw_name[..nul],
        None => raw_name,
    };
    let name = String::from_utf8_lossy(trimmed).into_owned();

    Ok((
        Nd2ChunkRef {
            name,
            data_start: name_end,
            data_len,
        },
        data_end,
    ))
}

fn parse_chunk_map(bytes: &[u8]) -> Option<Vec<Nd2ChunkRef>> {
    if bytes.len() < 40 {
        return None;
    }
    let footer_start = bytes.len() - 40;
    if &bytes[footer_start..footer_start + 32] != ND2_CHUNK_MAP_SIGNATURE {
        return None;
    }
    let map_off_u64 = le_u64(bytes, footer_start + 32).ok()?;
    let map_off = usize::try_from(map_off_u64).ok()?;
    let (map_chunk, _) = parse_chunk_header(bytes, map_off).ok()?;
    let payload = bytes.get(map_chunk.data_start..map_chunk.data_start + map_chunk.data_len)?;

    let mut chunks = Vec::new();
    let mut visited_offsets = HashSet::new();
    let mut pos = 0usize;

    while pos < payload.len() && chunks.len() < MAX_CHUNKS {
        // Find terminating '!' of the ND2 chunk name
        let Some(rel_bang) = payload[pos..].iter().position(|&b| b == b'!') else {
            break;
        };
        let bang_idx = pos + rel_bang;
        let name_bytes = &payload[pos..=bang_idx];
        if name_bytes == ND2_CHUNK_MAP_SIGNATURE {
            break;
        }
        let name = String::from_utf8_lossy(name_bytes).into_owned();

        // Standard ND2 chunk map places (offset: u64 LE, size: u64 LE) immediately after '!',
        // while some variants include a NUL terminator between '!' and offset. Verify magic.
        let mut cursor = bang_idx
            .checked_add(1)
            .ok_or(CodecError::OutOfBounds)
            .ok()?;
        let candidate_a_off = le_u64(payload, cursor)
            .ok()
            .and_then(|v| usize::try_from(v).ok());
        let a_valid = candidate_a_off.is_some_and(|off| {
            off.checked_add(4)
                .and_then(|end| bytes.get(off..end))
                .is_some_and(|m| m == ND2_CHUNK_MAGIC)
        });
        if !a_valid && payload.get(cursor) == Some(&0) {
            if let Some(next_cursor) = cursor.checked_add(1) {
                let candidate_b_off = le_u64(payload, next_cursor)
                    .ok()
                    .and_then(|v| usize::try_from(v).ok());
                let b_valid = candidate_b_off.is_some_and(|off| {
                    off.checked_add(4)
                        .and_then(|end| bytes.get(off..end))
                        .is_some_and(|m| m == ND2_CHUNK_MAGIC)
                });
                if b_valid {
                    cursor = next_cursor;
                }
            }
        }

        let Some(off_u64) = le_u64(payload, cursor).ok() else {
            break;
        };
        let Some(sz_off) = cursor.checked_add(8) else {
            break;
        };
        let Some(_size_u64) = le_u64(payload, sz_off).ok() else {
            break;
        };
        let Some(next_pos) = cursor.checked_add(16) else {
            break;
        };
        pos = next_pos;

        if let Ok(off) = usize::try_from(off_u64) {
            if visited_offsets.insert(off) {
                if let Ok((mut chunk_ref, _)) = parse_chunk_header(bytes, off) {
                    if chunk_ref.name.is_empty() {
                        chunk_ref.name = name;
                    }
                    chunks.push(chunk_ref);
                }
            }
        }
    }

    (!chunks.is_empty()).then_some(chunks)
}

fn scan_chunks_sequentially(bytes: &[u8]) -> Result<Vec<Nd2ChunkRef>, CodecError> {
    let mut chunks = Vec::new();
    let mut pos = 0usize;

    while pos.checked_add(16).is_some_and(|end| end <= bytes.len()) && chunks.len() < MAX_CHUNKS {
        if bytes.get(pos..pos + 4) != Some(&ND2_CHUNK_MAGIC) {
            // ND2 v2/v3 aligns chunks to 16-byte or 4096-byte boundaries
            let next_16 = (pos.saturating_add(15)) & !15;
            let next_4096 = (pos.saturating_add(4095)) & !4095;
            if next_16 > pos
                && next_16.checked_add(4).is_some_and(|e| e <= bytes.len())
                && bytes[next_16..next_16 + 4] == ND2_CHUNK_MAGIC
            {
                pos = next_16;
            } else if next_4096 > pos
                && next_4096.checked_add(4).is_some_and(|e| e <= bytes.len())
                && bytes[next_4096..next_4096 + 4] == ND2_CHUNK_MAGIC
            {
                pos = next_4096;
            } else {
                break;
            }
        }

        let Ok((chunk, next_pos)) = parse_chunk_header(bytes, pos) else {
            break;
        };
        chunks.push(chunk);
        if next_pos <= pos {
            break;
        }
        pos = next_pos;
    }

    if chunks.is_empty() {
        return Err(CodecError::MalformedHeader(
            "ND2 container has no valid chunks".to_string(),
        ));
    }
    Ok(chunks)
}

fn is_direct_channel_context(context: &[String]) -> bool {
    let Some(last) = context.last().map(String::as_str) else {
        return false;
    };
    if last.eq_ignore_ascii_case("Channel")
        || last.starts_with("Plane")
        || last.starts_with("aPlane")
    {
        return true;
    }
    // Real ND2 CLX layout: SLxPictureMetadata -> sPicturePlanes -> sPlaneNew -> a0, a1, ...
    let len = context.len();
    len >= 3
        && context[len - 3].eq_ignore_ascii_case("sPicturePlanes")
        && context[len - 2].eq_ignore_ascii_case("sPlaneNew")
        && last.starts_with('a')
}

fn apply_nd2_scalar(
    meta: &mut Nd2Metadata,
    context: &[String],
    exp_loop_type: Option<u32>,
    key: &str,
    val_num: f64,
) {
    if !val_num.is_finite() {
        return;
    }
    let in_z_loop = context
        .iter()
        .any(|c| c.eq_ignore_ascii_case("ZStackLoop") || c.eq_ignore_ascii_case("pZStackLoop"))
        || exp_loop_type == Some(4);
    let in_t_loop = context
        .iter()
        .any(|c| c.eq_ignore_ascii_case("TimeLoop") || c.eq_ignore_ascii_case("pTimeLoop"))
        || matches!(exp_loop_type, Some(1 | 8));
    let in_u_loop_pars = context
        .last()
        .is_some_and(|c| c.eq_ignore_ascii_case("uLoopPars"));
    let in_focus = context
        .iter()
        .any(|c| c.eq_ignore_ascii_case("sAutoFocusBeforeCapture"));
    let in_period = context.iter().any(|c| c.eq_ignore_ascii_case("pPeriod"));
    let in_camera_or_sample_desc = context.iter().any(|c| {
        c.eq_ignore_ascii_case("pCameraSetting")
            || c.eq_ignore_ascii_case("fmtDesc")
            || c.eq_ignore_ascii_case("sSampleSetting")
            || c.eq_ignore_ascii_case("FormatFast")
            || c.eq_ignore_ascii_case("FormatQuality")
    });
    let in_picture_meta = context
        .iter()
        .any(|c| c.eq_ignore_ascii_case("SLxPictureMetadata"));
    let in_channel = is_direct_channel_context(context);

    match key {
        "uiWidth" | "width" if !in_camera_or_sample_desc => {
            if val_num >= 1.0 && val_num <= f64::from(u32::MAX) {
                meta.width = Some(val_num as u32);
            }
        }
        "uiHeight" | "height" if !in_camera_or_sample_desc => {
            if val_num >= 1.0 && val_num <= f64::from(u32::MAX) {
                meta.height = Some(val_num as u32);
            }
        }
        "uiWidthBytes" | "widthBytes" if !in_camera_or_sample_desc => {
            if val_num >= 1.0 && val_num <= (MAX_DECODED_IMAGE_BYTES as f64) {
                meta.width_bytes = Some(val_num as usize);
            }
        }
        "uiComp" | "components" | "channels" if !in_camera_or_sample_desc => {
            if val_num >= 1.0 && val_num <= (MAX_CHANNELS as f64) {
                meta.comps = Some(val_num as usize);
            }
        }
        "uiVirtualComponents" if !in_camera_or_sample_desc => {
            // Never let uiVirtualComponents overwrite an explicit uiComp count.
            if meta.comps.is_none() && val_num >= 1.0 && val_num <= (MAX_CHANNELS as f64) {
                meta.comps = Some(val_num as usize);
            }
        }
        "uiCompCount" if in_channel => {
            if val_num >= 1.0 && val_num <= (MAX_CHANNELS as f64) {
                meta.plane_comp_counts.push(val_num as usize);
            }
        }
        "uiBpcInMemory" | "bitsPerComponentInMemory" if !in_camera_or_sample_desc => {
            if matches!(val_num as u8, 8 | 16 | 32) {
                meta.bpc_in_memory = Some(val_num as u8);
            }
        }
        "uiBpcSignificant" | "bitsPerComponentSignificant" if !in_camera_or_sample_desc => {
            if (1.0..=32.0).contains(&val_num) {
                meta.bpc_significant = Some(val_num as u8);
            }
        }
        "ePixelType" if !in_camera_or_sample_desc => {
            // Nikon ND2 SLxImageAttributes.ePixelType: 0 = signed, 1 = unsigned, 2 = float
            if val_num == 0.0 {
                meta.pixel_format = Some(Nd2PixelFormat::Signed);
            } else if val_num == 1.0 {
                meta.pixel_format = Some(Nd2PixelFormat::Unsigned);
            } else if val_num == 2.0 {
                meta.pixel_format = Some(Nd2PixelFormat::Float);
            }
        }
        "uiSequenceCount" | "sequenceCount" if !in_camera_or_sample_desc => {
            if val_num >= 1.0 && val_num <= (MAX_PLANES as f64) {
                meta.sequence_count = Some(val_num as usize);
            }
        }
        "eCompression" | "compression" if !in_camera_or_sample_desc => {
            if val_num == -1.0 {
                meta.compression = Some(ND2_COMPRESSION_NONE);
            } else if val_num >= 0.0 && val_num <= f64::from(u32::MAX) {
                meta.compression = Some(val_num as u32);
            }
        }
        "dCalibration" | "pixelSizeUm" | "pixelSizeXUm" => {
            if val_num > 0.0 {
                meta.calibration_x_um = Some(val_num);
                if meta.calibration_y_um.is_none() {
                    meta.calibration_y_um = Some(val_num);
                }
            }
        }
        "pixelSizeYUm" | "dCalibrationY" => {
            if val_num > 0.0 {
                meta.calibration_y_um = Some(val_num);
            }
        }
        "dZStep" | "zStepUm" if !in_focus => {
            if val_num > 0.0 {
                meta.z_step_um = Some(val_num);
            }
        }
        "dStep" if in_z_loop && !in_focus => {
            if val_num > 0.0 {
                meta.z_step_um = Some(val_num);
            }
        }
        "dTimeMSec" if !in_picture_meta => {
            if val_num > 0.0 {
                meta.time_increment_s = Some(val_num / 1000.0);
            }
        }
        "timeIntervalMs" => {
            if val_num > 0.0 {
                meta.time_increment_s = Some(val_num / 1000.0);
            }
        }
        "dPeriod" if (in_t_loop || in_period) && !in_z_loop && !in_focus => {
            if val_num > 0.0 && meta.time_increment_s.is_none() {
                meta.time_increment_s = Some(val_num / 1000.0);
            }
        }
        "timeIncrementS" => {
            if val_num > 0.0 {
                meta.time_increment_s = Some(val_num);
            }
        }
        "uiCount" => {
            if val_num >= 1.0 && val_num <= (MAX_PLANES as f64) {
                let in_named_z = context.iter().any(|c| {
                    c.eq_ignore_ascii_case("ZStackLoop") || c.eq_ignore_ascii_case("pZStackLoop")
                });
                let in_named_t = context.iter().any(|c| {
                    c.eq_ignore_ascii_case("TimeLoop") || c.eq_ignore_ascii_case("pTimeLoop")
                });
                if in_named_z || (in_u_loop_pars && exp_loop_type == Some(4)) {
                    meta.size_z = Some(val_num as usize);
                } else if (in_named_t && !in_period)
                    || (in_u_loop_pars && matches!(exp_loop_type, Some(1 | 8)))
                {
                    meta.size_t = Some(val_num as usize);
                }
            }
        }
        "sizeZ" | "zCount" => {
            if val_num >= 1.0 && val_num <= (MAX_PLANES as f64) {
                meta.size_z = Some(val_num as usize);
            }
        }
        "sizeT" | "tCount" => {
            if val_num >= 1.0 && val_num <= (MAX_PLANES as f64) {
                meta.size_t = Some(val_num as usize);
            }
        }
        "uiColor" if in_channel => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.color_hex = Some(bgr_u32_to_hex(val_num as u32));
            }
        }
        "dEmissionWavelength" | "emissionWavelengthNm" if in_channel && val_num > 0.0 => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.emission_nm = Some(val_num);
            }
        }
        "dExcitationWavelength" | "excitationWavelengthNm" if in_channel && val_num > 0.0 => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.excitation_nm = Some(val_num);
            }
        }
        "dExposureTime" | "exposureMs" if in_channel && val_num > 0.0 => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.exposure_ms = Some(val_num);
            }
        }
        _ => {}
    }
}

fn apply_nd2_string(
    meta: &mut Nd2Metadata,
    context: &[String],
    exp_loop_type: Option<u32>,
    key: &str,
    val: &str,
) {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return;
    }
    let in_channel = is_direct_channel_context(context);
    match key {
        "eCompression" | "compression" => match trimmed.to_ascii_lowercase().as_str() {
            "zlib" | "lossless" | "0" => meta.compression = Some(ND2_COMPRESSION_ZLIB),
            "lossy" | "1" => meta.compression = Some(ND2_COMPRESSION_LOSSY),
            "none" | "uncompressed" | "2" => meta.compression = Some(ND2_COMPRESSION_NONE),
            "zstd" | "4" => meta.compression = Some(ND2_COMPRESSION_ZSTD),
            other => {
                if let Ok(code) = other.parse::<u32>() {
                    meta.compression = Some(code);
                }
            }
        },
        "sPixelDataType" | "pixelType" => match trimmed.to_ascii_lowercase().as_str() {
            "float" | "float32" | "f32" => meta.pixel_format = Some(Nd2PixelFormat::Float),
            "signed" | "int" | "int8" | "int16" | "int32" => {
                meta.pixel_format = Some(Nd2PixelFormat::Signed);
            }
            "unsigned" | "uint" | "uint8" | "uint16" | "uint32" => {
                meta.pixel_format = Some(Nd2PixelFormat::Unsigned);
            }
            _ => {}
        },
        "sName" | "sDescription" | "name" if in_channel => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.name = trimmed.to_string();
            }
        }
        "sFluorophore" | "fluorophore" if in_channel => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.fluorophore = Some(trimmed.to_string());
            }
        }
        "color" | "colorHex" if in_channel => {
            if let Some(ch) = meta.channels.last_mut() {
                ch.color_hex = Some(trimmed.to_string());
            }
        }
        "sObjective" | "sMicroscope" | "sCamera" | "sDescription" | "sCapturing" => {
            meta.kv.insert(format!("nd2.{key}"), trimmed.to_string());
        }
        _ => {
            if let Ok(num) = trimmed.parse::<f64>() {
                apply_nd2_scalar(meta, context, exp_loop_type, key, num);
            }
        }
    }
}

fn ensure_channel_slot(meta: &mut Nd2Metadata, name_hint: &str) {
    if meta.channels.len() >= MAX_CHANNELS {
        return;
    }
    let idx = meta.channels.len();
    meta.channels.push(ChannelMeta {
        index: idx,
        id: format!("ND2:Channel:{idx}"),
        name: if name_hint.is_empty() {
            format!("Channel {idx}")
        } else {
            name_hint.to_string()
        },
        color_hex: None,
        excitation_nm: None,
        emission_nm: None,
        fluorophore: None,
        exposure_ms: None,
        display_min: None,
        display_max: None,
    });
}

fn read_utf16le_slice(bytes: &[u8]) -> String {
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let u = u16::from_le_bytes([pair[0], pair[1]]);
        if u == 0 {
            break;
        }
        units.push(u);
    }
    String::from_utf16_lossy(&units)
}

struct ClxParseState<'a> {
    items_seen: usize,
    compress_depth: usize,
    inflated_bytes: &'a mut usize,
    context: Vec<String>,
    meta: &'a mut Nd2Metadata,
}

fn is_experiment_level_context(context: &[String]) -> bool {
    let len = context.len();
    if len == 0 {
        return false;
    }
    if context[len - 1].eq_ignore_ascii_case("SLxExperiment") {
        return true;
    }
    len >= 2
        && context[len - 2].eq_ignore_ascii_case("ppNextLevelEx")
        && context[len - 1].is_empty()
}

fn parse_clx_items(
    bytes: &[u8],
    range: std::ops::Range<usize>,
    max_count: usize,
    depth: usize,
    enclosing_exp_type: Option<u32>,
    state: &mut ClxParseState<'_>,
) -> usize {
    let std::ops::Range { start, end } = range;
    if depth > MAX_CLX_DEPTH || start >= end {
        return start;
    }
    let mut pos = start;
    let mut count = 0usize;
    let mut local_exp_type: Option<u32> = None;

    while pos < end && count < max_count && state.items_seen < MAX_CLX_ITEMS {
        let item_start = pos;
        if pos.checked_add(2).is_none_or(|e| e > end) {
            break;
        }
        let type_id = bytes[pos];
        let name_units = usize::from(bytes[pos + 1]);
        pos += 2;

        let Some(name_bytes_len) = name_units.checked_mul(2) else {
            break;
        };
        let Some(name_end) = pos.checked_add(name_bytes_len) else {
            break;
        };
        if name_end > end {
            break;
        }
        let name = read_utf16le_slice(&bytes[pos..name_end]);
        pos = name_end;
        state.items_seen += 1;
        count += 1;

        match type_id {
            CLX_BOOL => {
                if pos + 1 > end {
                    break;
                }
                let v = bytes[pos];
                pos += 1;
                apply_nd2_scalar(
                    state.meta,
                    &state.context,
                    enclosing_exp_type,
                    &name,
                    f64::from(v),
                );
            }
            CLX_INT32 => {
                let Ok(v) = le_i32(bytes, pos) else {
                    break;
                };
                if pos + 4 > end {
                    break;
                }
                pos += 4;
                if name == "eType" && v >= 0 && is_experiment_level_context(&state.context) {
                    local_exp_type = Some(v as u32);
                }
                apply_nd2_scalar(
                    state.meta,
                    &state.context,
                    enclosing_exp_type,
                    &name,
                    f64::from(v),
                );
            }
            CLX_UINT32 => {
                let Ok(v) = le_u32(bytes, pos) else {
                    break;
                };
                if pos + 4 > end {
                    break;
                }
                pos += 4;
                if name == "eType" && is_experiment_level_context(&state.context) {
                    local_exp_type = Some(v);
                }
                apply_nd2_scalar(
                    state.meta,
                    &state.context,
                    enclosing_exp_type,
                    &name,
                    f64::from(v),
                );
            }
            CLX_INT64 => {
                let Ok(v) = le_i64(bytes, pos) else {
                    break;
                };
                if pos + 8 > end {
                    break;
                }
                pos += 8;
                apply_nd2_scalar(
                    state.meta,
                    &state.context,
                    enclosing_exp_type,
                    &name,
                    v as f64,
                );
            }
            CLX_UINT64 | CLX_VOIDPOINTER => {
                let Ok(v) = le_u64(bytes, pos) else {
                    break;
                };
                if pos + 8 > end {
                    break;
                }
                pos += 8;
                apply_nd2_scalar(
                    state.meta,
                    &state.context,
                    enclosing_exp_type,
                    &name,
                    v as f64,
                );
            }
            CLX_DOUBLE => {
                let Ok(v) = le_f64(bytes, pos) else {
                    break;
                };
                if pos + 8 > end {
                    break;
                }
                pos += 8;
                apply_nd2_scalar(state.meta, &state.context, enclosing_exp_type, &name, v);
            }
            CLX_STRING => {
                let str_start = pos;
                let mut units = Vec::new();
                while pos.checked_add(2).is_some_and(|e| e <= end) {
                    let u = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
                    pos += 2;
                    if u == 0 {
                        break;
                    }
                    units.push(u);
                }
                if pos == str_start {
                    break;
                }
                let s = String::from_utf16_lossy(&units);
                apply_nd2_string(state.meta, &state.context, enclosing_exp_type, &name, &s);
            }
            CLX_BYTEARRAY => {
                let Ok(len_u64) = le_u64(bytes, pos) else {
                    break;
                };
                let Ok(len) = usize::try_from(len_u64) else {
                    break;
                };
                let Some(next) = pos.checked_add(8).and_then(|p| p.checked_add(len)) else {
                    break;
                };
                if next > end {
                    break;
                }
                pos = next;
            }
            CLX_DEPRECATED => {
                // Skip legacy 4-byte count + skip cleanly
                break;
            }
            CLX_LEVEL => {
                if pos.checked_add(12).is_none_or(|e| e > end) {
                    break;
                }
                let Ok(child_count_u32) = le_u32(bytes, pos) else {
                    break;
                };
                let Ok(level_size_u64) = le_u64(bytes, pos + 4) else {
                    break;
                };
                let child_start = pos + 12;
                let Ok(level_size) = usize::try_from(level_size_u64) else {
                    break;
                };
                let synth_end = child_start.checked_add(level_size).unwrap_or(end).min(end);
                // Real Nikon ND2 CLX_LEVEL stores `level_size` measured from `item_start`
                // (including the level header) followed by a `child_count * 8` byte offset table.
                let real_children_end = item_start.checked_add(level_size);
                let real_total_end = real_children_end.and_then(|ce| {
                    (child_count_u32 as usize)
                        .checked_mul(8)
                        .and_then(|tbl| ce.checked_add(tbl))
                });

                let in_picture_planes_new = state.context.len() >= 2
                    && state.context[state.context.len() - 2]
                        .eq_ignore_ascii_case("sPicturePlanes")
                    && state.context[state.context.len() - 1].eq_ignore_ascii_case("sPlaneNew");
                let is_plane_node = name.starts_with("Plane")
                    || name.starts_with("aPlane")
                    || name.eq_ignore_ascii_case("Channel")
                    || (in_picture_planes_new && name.starts_with('a'));
                if is_plane_node {
                    ensure_channel_slot(state.meta, "");
                }

                let child_exp_type = if name.eq_ignore_ascii_case("uLoopPars") {
                    local_exp_type
                } else if name.eq_ignore_ascii_case("ppNextLevelEx")
                    || name.eq_ignore_ascii_case("SLxExperiment")
                {
                    None
                } else {
                    enclosing_exp_type
                };

                state.context.push(name);
                let after_children = parse_clx_items(
                    bytes,
                    child_start..synth_end,
                    (child_count_u32 as usize).min(MAX_CLX_ITEMS),
                    depth + 1,
                    child_exp_type,
                    state,
                );
                state.context.pop();

                if real_children_end == Some(after_children)
                    && real_total_end.is_some_and(|tot| tot <= end)
                {
                    pos = real_total_end.unwrap();
                } else if after_children == synth_end {
                    pos = synth_end;
                } else if real_children_end.is_some_and(|ce| ce >= child_start)
                    && real_total_end.is_some_and(|tot| tot <= end)
                {
                    pos = real_total_end.unwrap();
                } else {
                    pos = synth_end;
                }
            }
            CLX_COMPRESS => {
                if pos.checked_add(8).is_none_or(|e| e > end) {
                    break;
                }
                let Ok(comp_len_u64) = le_u64(bytes, pos) else {
                    break;
                };
                let Ok(comp_len) = usize::try_from(comp_len_u64) else {
                    break;
                };
                let Some(comp_end) = pos.checked_add(8).and_then(|p| p.checked_add(comp_len))
                else {
                    break;
                };
                if comp_end > end {
                    break;
                }
                if state.compress_depth < MAX_CLX_COMPRESS_DEPTH {
                    let remaining = MAX_METADATA_BYTES.saturating_sub(*state.inflated_bytes);
                    if remaining > 0 {
                        if let Ok(uncompressed) =
                            miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                                &bytes[pos + 8..comp_end],
                                remaining,
                            )
                        {
                            *state.inflated_bytes =
                                state.inflated_bytes.saturating_add(uncompressed.len());
                            state.compress_depth += 1;
                            state.context.push(name);
                            let _ = parse_clx_items(
                                &uncompressed,
                                0..uncompressed.len(),
                                MAX_CLX_ITEMS,
                                depth + 1,
                                None,
                                state,
                            );
                            state.context.pop();
                            state.compress_depth -= 1;
                        }
                    }
                }
                pos = comp_end;
            }
            _ => break,
        }
    }

    pos
}

fn parse_nd2_xml(xml: &str, meta: &mut Nd2Metadata) {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut stack: Vec<String> = Vec::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_string();
                let mut attrs = BTreeMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        attrs.insert(k, v.into_owned());
                    }
                }
                if local.eq_ignore_ascii_case("Channel") || local.starts_with("Plane") {
                    let name_hint = attrs.get("name").or_else(|| attrs.get("Name")).cloned();
                    ensure_channel_slot(meta, name_hint.as_deref().unwrap_or(""));
                }
                stack.push(local.clone());
                if let Some(val) = attrs.get("value").or_else(|| attrs.get("Value")) {
                    apply_nd2_string(meta, &stack, None, &local, val);
                }
                for (k, v) in &attrs {
                    if k != "value" && k != "Value" && k != "runtype" {
                        apply_nd2_string(meta, &stack, None, k, v);
                    }
                }
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name().into_inner().to_string();
                let mut attrs = BTreeMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        attrs.insert(k, v.into_owned());
                    }
                }
                if local.eq_ignore_ascii_case("Channel") || local.starts_with("Plane") {
                    let name_hint = attrs.get("name").or_else(|| attrs.get("Name")).cloned();
                    ensure_channel_slot(meta, name_hint.as_deref().unwrap_or(""));
                }
                stack.push(local.clone());
                if let Some(val) = attrs.get("value").or_else(|| attrs.get("Value")) {
                    apply_nd2_string(meta, &stack, None, &local, val);
                }
                for (k, v) in &attrs {
                    if k != "value" && k != "Value" && k != "runtype" {
                        apply_nd2_string(meta, &stack, None, k, v);
                    }
                }
                stack.pop();
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if !txt.is_empty() {
                    if let Some(cur) = stack.last().cloned() {
                        apply_nd2_string(meta, &stack, None, &cur, &txt);
                    }
                }
            }
            Ok(Event::End(_)) => {
                stack.pop();
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
}

fn walk_nd2_json(val: &JsonValue, context: &mut Vec<String>, meta: &mut Nd2Metadata, depth: usize) {
    if depth > MAX_CLX_DEPTH {
        return;
    }
    match val {
        JsonValue::Object(map) => {
            for (k, v) in map {
                match v {
                    JsonValue::Number(n) => {
                        if let Some(f) = n.as_f64() {
                            apply_nd2_scalar(meta, context, None, k, f);
                        }
                    }
                    JsonValue::String(s) => {
                        apply_nd2_string(meta, context, None, k, s);
                    }
                    JsonValue::Bool(b) => {
                        apply_nd2_scalar(meta, context, None, k, if *b { 1.0 } else { 0.0 });
                    }
                    JsonValue::Array(arr) => {
                        if k.eq_ignore_ascii_case("channels")
                            || k.eq_ignore_ascii_case("sPicturePlanes")
                        {
                            for item in arr.iter().take(MAX_CHANNELS) {
                                ensure_channel_slot(meta, "");
                                context.push("Channel".to_string());
                                walk_nd2_json(item, context, meta, depth + 1);
                                context.pop();
                            }
                        } else {
                            context.push(k.clone());
                            for item in arr.iter().take(MAX_CHANNELS) {
                                walk_nd2_json(item, context, meta, depth + 1);
                            }
                            context.pop();
                        }
                    }
                    JsonValue::Object(_) => {
                        if k.starts_with("Plane") || k.eq_ignore_ascii_case("Channel") {
                            ensure_channel_slot(meta, "");
                        }
                        context.push(k.clone());
                        walk_nd2_json(v, context, meta, depth + 1);
                        context.pop();
                    }
                    JsonValue::Null => {}
                }
            }
        }
        JsonValue::Array(arr) => {
            for item in arr.iter().take(MAX_CHANNELS) {
                walk_nd2_json(item, context, meta, depth + 1);
            }
        }
        _ => {}
    }
}

fn parse_metadata_chunk(data: &[u8], meta: &mut Nd2Metadata, inflated_bytes: &mut usize) {
    if data.is_empty() || data.len() > MAX_METADATA_BYTES {
        return;
    }
    let stripped = data.strip_prefix(&[0xEF, 0xBB, 0xBF]).unwrap_or(data);
    let first_non_ws = stripped
        .iter()
        .copied()
        .find(|b| !b.is_ascii_whitespace() && *b != 0);

    match first_non_ws {
        Some(b'{') => {
            if let Ok(json_val) = serde_json::from_slice::<JsonValue>(stripped) {
                let mut ctx = Vec::new();
                walk_nd2_json(&json_val, &mut ctx, meta, 0);
            }
        }
        Some(b'<') => {
            let xml = String::from_utf8_lossy(stripped);
            parse_nd2_xml(&xml, meta);
        }
        _ => {
            let mut state = ClxParseState {
                items_seen: 0,
                compress_depth: 0,
                inflated_bytes,
                context: Vec::new(),
                meta,
            };
            let _ = parse_clx_items(data, 0..data.len(), MAX_CLX_ITEMS, 0, None, &mut state);
        }
    }
}

fn decompress_nd2_frame(
    raw: &[u8],
    compression: Option<u32>,
    expected_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    if expected_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let scheme = match compression {
        Some(c) => c,
        None => {
            // Auto-detect stream compression when metadata omits `eCompression`
            if raw.len() >= 4 && raw[0..4] == [0x28, 0xB5, 0x2F, 0xFD] {
                ND2_COMPRESSION_ZSTD
            } else if raw.len() >= 2
                && raw[0] == 0x78
                && matches!(raw[1], 0x01 | 0x5E | 0x9C | 0xDA)
                && raw.len() < expected_bytes
            {
                ND2_COMPRESSION_ZLIB
            } else {
                ND2_COMPRESSION_NONE
            }
        }
    };

    match scheme {
        ND2_COMPRESSION_NONE => {
            if raw.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(raw[..expected_bytes].to_vec())
        }
        ND2_COMPRESSION_ZLIB => {
            let inflated =
                miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(raw, expected_bytes)
                    .map_err(|e| {
                        CodecError::MalformedHeader(format!("ND2 zlib inflate failed: {e:?}"))
                    })?;
            if inflated.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(inflated)
        }
        ND2_COMPRESSION_ZSTD => {
            let inflated = decode_zstd_bounded(raw, expected_bytes)?;
            if inflated.len() < expected_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(inflated)
        }
        ND2_COMPRESSION_LOSSY => Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::NikonNd2,
            recommendation: bridge_recommendation_for(DetectedFormat::NikonNd2),
        }),
        _ => Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::NikonNd2,
            recommendation: bridge_recommendation_for(DetectedFormat::NikonNd2),
        }),
    }
}

fn parse_seq_index(name: &str) -> Option<usize> {
    let rest = name
        .strip_prefix("ImageDataSeq|")
        .or_else(|| name.strip_prefix("ImageData|"))?;
    let trimmed = rest.trim_end_matches('!');
    trimmed.parse::<usize>().ok()
}

/// Require sorted frames to be numbered 0, 1, 2, ... without repeats or gaps. Z and T positions
/// come from the frame number, so either defect would shift every later plane.
fn validate_frame_sequence(frames: &[(usize, &Nd2ChunkRef)]) -> Result<(), CodecError> {
    for (expected, (seq_idx, _)) in frames.iter().enumerate() {
        if *seq_idx < expected {
            return Err(CodecError::MalformedHeader(format!(
                "ND2 image sequence index {seq_idx} appears more than once"
            )));
        }
        if *seq_idx > expected {
            return Err(CodecError::MalformedHeader(format!(
                "ND2 image sequence index {expected} is missing (next index is {seq_idx})"
            )));
        }
    }
    Ok(())
}

/// Time step between consecutive T positions at the same Z, from per-frame timestamps.
/// Frames are ordered Z-fastest and every frame holds all channels, so frame `i` and
/// `i + size_z` differ only in T.
fn fallback_time_increment_s(timestamps_ms: &[Option<f64>], size_z: usize) -> Option<f64> {
    timestamps_ms
        .iter()
        .zip(timestamps_ms.iter().skip(size_z))
        .find_map(|(a, b)| {
            let dt = ((*b)? - (*a)?) / 1000.0;
            (dt.is_finite() && dt > 0.0).then_some(dt)
        })
}

/// Decode a Nikon NIS-Elements `.nd2` (v2/v3) binary container into a normalized `DecodedImage`.
pub fn decode_nd2(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() < 16 || bytes[0..4] != ND2_CHUNK_MAGIC {
        return Err(CodecError::InvalidMagic);
    }

    let chunks = parse_chunk_map(bytes)
        .map(Ok)
        .unwrap_or_else(|| scan_chunks_sequentially(bytes))?;

    let mut meta = Nd2Metadata::default();
    let mut frame_chunks: Vec<(usize, &Nd2ChunkRef)> = Vec::new();
    let mut metadata_inflated_bytes = 0usize;

    if let Ok((sig_chunk, _)) = parse_chunk_header(bytes, 0) {
        if sig_chunk.name == ND2_FILE_SIGNATURE_NAME {
            if let Some(sig_data) =
                bytes.get(sig_chunk.data_start..sig_chunk.data_start + sig_chunk.data_len)
            {
                let sig = String::from_utf8_lossy(sig_data)
                    .trim_end_matches('\0')
                    .to_string();
                meta.version = Some(sig.clone());
                meta.kv.insert("nd2.signature".to_string(), sig);
            }
        }
    }

    for chunk in &chunks {
        let Some(data_end) = chunk.data_start.checked_add(chunk.data_len) else {
            return Err(CodecError::OutOfBounds);
        };
        let Some(data) = bytes.get(chunk.data_start..data_end) else {
            return Err(CodecError::OutOfBounds);
        };

        if chunk.name == ND2_FILE_SIGNATURE_NAME {
            let sig = String::from_utf8_lossy(data)
                .trim_end_matches('\0')
                .to_string();
            meta.version = Some(sig.clone());
            meta.kv.insert("nd2.signature".to_string(), sig);
        } else if let Some(seq_idx) = parse_seq_index(&chunk.name) {
            frame_chunks.push((seq_idx, chunk));
        } else if chunk.name.starts_with("ImageAttributes")
            || chunk.name.starts_with("ImageMetadata")
            || chunk.name.starts_with("ImageTextInfo")
            || chunk.name.starts_with("ImageCalibration")
            || chunk.name.starts_with("CustomData")
        {
            parse_metadata_chunk(data, &mut meta, &mut metadata_inflated_bytes);
        }
    }

    if frame_chunks.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::NikonNd2,
            recommendation: bridge_recommendation_for(DetectedFormat::NikonNd2),
        });
    }
    frame_chunks.sort_by_key(|(idx, _)| *idx);
    validate_frame_sequence(&frame_chunks)?;

    // Check early for unsupported compression declared in metadata
    if let Some(comp) = meta.compression {
        if !matches!(
            comp,
            ND2_COMPRESSION_NONE | ND2_COMPRESSION_ZLIB | ND2_COMPRESSION_ZSTD
        ) {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::NikonNd2,
                recommendation: bridge_recommendation_for(DetectedFormat::NikonNd2),
            });
        }
    }

    let width = meta.width.ok_or_else(|| {
        CodecError::MalformedHeader("ND2 metadata missing image width".to_string())
    })?;
    let height = meta.height.ok_or_else(|| {
        CodecError::MalformedHeader("ND2 metadata missing image height".to_string())
    })?;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "ND2 image dimensions cannot be zero".to_string(),
        ));
    }

    let comps = meta.comps.unwrap_or_else(|| meta.channels.len().max(1));
    if comps == 0 || comps > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let bpc_mem = meta.bpc_in_memory.unwrap_or(16);
    let bpc_sig = meta.bpc_significant.unwrap_or(bpc_mem).min(bpc_mem);
    let pixel_format = meta.pixel_format.unwrap_or(Nd2PixelFormat::Unsigned);
    let sample_encoding = match (pixel_format, bpc_mem) {
        (Nd2PixelFormat::Float, 32) => Nd2SampleEncoding::F32,
        (Nd2PixelFormat::Unsigned, 8) => Nd2SampleEncoding::U8,
        (Nd2PixelFormat::Signed, 8) => Nd2SampleEncoding::I8,
        (Nd2PixelFormat::Unsigned, 16) if bpc_sig == 12 => Nd2SampleEncoding::U12,
        (Nd2PixelFormat::Unsigned, 16) => Nd2SampleEncoding::U16,
        (Nd2PixelFormat::Signed, 16) => Nd2SampleEncoding::I16,
        (Nd2PixelFormat::Unsigned, 32) => Nd2SampleEncoding::U32,
        (Nd2PixelFormat::Signed, 32) => Nd2SampleEncoding::I32,
        _ => {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::NikonNd2,
                recommendation: bridge_recommendation_for(DetectedFormat::NikonNd2),
            });
        }
    };
    let source_pixel_type = sample_encoding.source_pixel_type();
    let bytes_per_sample = sample_encoding.raw_bytes_per_sample();
    let out_bytes_per_sample = sample_encoding.out_bytes_per_sample();

    let min_row_bytes = (width as usize)
        .checked_mul(comps)
        .and_then(|n| n.checked_mul(bytes_per_sample))
        .ok_or(CodecError::OutOfBounds)?;
    let row_stride = meta.width_bytes.unwrap_or(min_row_bytes).max(min_row_bytes);
    let max_row_stride = min_row_bytes
        .checked_mul(4)
        .and_then(|n| n.checked_add(4096))
        .ok_or(CodecError::OutOfBounds)?;
    if row_stride > max_row_stride {
        return Err(CodecError::OutOfBounds);
    }
    let expected_frame_bytes = row_stride
        .checked_mul(height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    if expected_frame_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let frame_count = frame_chunks.len();
    let total_decompressed_frame_bytes = frame_count
        .checked_mul(expected_frame_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if total_decompressed_frame_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let total_planes = frame_count
        .checked_mul(comps)
        .ok_or(CodecError::OutOfBounds)?;
    if total_planes > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let (size_z, size_t) = match (meta.size_z, meta.size_t) {
        (Some(z), Some(t)) if z > 0 && t > 0 && z.saturating_mul(t) == frame_count => (z, t),
        (Some(z), _) if z > 0 && z <= frame_count => (z, frame_count.div_ceil(z).max(1)),
        (_, Some(t)) if t > 0 && t <= frame_count => (frame_count.div_ceil(t).max(1), t),
        _ => (1, frame_count),
    };

    // Nikon ND2 color camera frames (single picture plane with 3 components) are stored BGR.
    let is_bgr_rgb = comps == 3 && meta.plane_comp_counts == [3];

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let total_output_bytes = pixel_count
        .checked_mul(out_bytes_per_sample)
        .and_then(|n| n.checked_mul(total_planes))
        .ok_or(CodecError::OutOfBounds)?;
    if total_output_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(total_planes);
    let mut timestamps_ms = Vec::with_capacity(frame_count);
    let mut cumulative_bytes = 0usize;

    for (frame_pos, (_, chunk)) in frame_chunks.iter().enumerate() {
        let data_end = chunk
            .data_start
            .checked_add(chunk.data_len)
            .ok_or(CodecError::OutOfBounds)?;
        let chunk_data = bytes
            .get(chunk.data_start..data_end)
            .ok_or(CodecError::OutOfBounds)?;

        // Standard ND2 ImageDataSeq chunks prepend an 8-byte f64 timestamp (ms) before pixel data
        let mut timestamp_ms = None;
        let payload = if meta.compression == Some(ND2_COMPRESSION_NONE)
            && chunk_data.len() == expected_frame_bytes
        {
            chunk_data
        } else if chunk_data.len() >= 8 {
            let ts = le_f64(chunk_data, 0)?;
            timestamp_ms = (ts.is_finite() && ts >= 0.0).then_some(ts);
            &chunk_data[8..]
        } else {
            return Err(CodecError::OutOfBounds);
        };
        timestamps_ms.push(timestamp_ms);

        let raw_frame = decompress_nd2_frame(payload, meta.compression, expected_frame_bytes)?;
        let z = frame_pos % size_z;
        let t = frame_pos / size_z;

        for c in 0..comps {
            let src_comp = if is_bgr_rgb { 2 - c } else { c };
            let plane_bytes = pixel_count
                .checked_mul(out_bytes_per_sample)
                .ok_or(CodecError::OutOfBounds)?;
            cumulative_bytes = cumulative_bytes
                .checked_add(plane_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }

            let pixels = match sample_encoding {
                Nd2SampleEncoding::U8 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp);
                            out.push(*raw_frame.get(idx).ok_or(CodecError::OutOfBounds)?);
                        }
                    }
                    PixelBuffer::U8(out)
                }
                Nd2SampleEncoding::I8 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp);
                            let b = *raw_frame.get(idx).ok_or(CodecError::OutOfBounds)?;
                            out.push(i16::from(b as i8));
                        }
                    }
                    PixelBuffer::I16(out)
                }
                Nd2SampleEncoding::U12 | Nd2SampleEncoding::U16 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp) * 2;
                            out.push(le_u16(&raw_frame, idx)?);
                        }
                    }
                    PixelBuffer::U16(out)
                }
                Nd2SampleEncoding::I16 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp) * 2;
                            out.push(le_u16(&raw_frame, idx)? as i16);
                        }
                    }
                    PixelBuffer::I16(out)
                }
                Nd2SampleEncoding::U32 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp) * 4;
                            out.push(le_u32(&raw_frame, idx)? as f32);
                        }
                    }
                    PixelBuffer::F32(out)
                }
                Nd2SampleEncoding::I32 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp) * 4;
                            out.push(le_i32(&raw_frame, idx)? as f32);
                        }
                    }
                    PixelBuffer::F32(out)
                }
                Nd2SampleEncoding::F32 => {
                    let mut out = Vec::with_capacity(pixel_count);
                    for y in 0..(height as usize) {
                        let row_off = y * row_stride;
                        for x in 0..(width as usize) {
                            let idx = row_off + (x * comps + src_comp) * 4;
                            let bits = le_u32(&raw_frame, idx)?;
                            out.push(f32::from_bits(bits));
                        }
                    }
                    PixelBuffer::F32(out)
                }
            };

            let label = if is_bgr_rgb {
                Some(["Red", "Green", "Blue"][c].to_string())
            } else {
                meta.channels.get(c).map(|ch| ch.name.clone())
            };
            planes.push(ImagePlane {
                c,
                z,
                t,
                width,
                height,
                samples_per_pixel: 1,
                source_pixel_type,
                effective_bit_depth: bpc_sig,
                pixels,
                label,
            });
        }
    }

    let time_increment_s = if size_t > 1 {
        meta.time_increment_s
            .or_else(|| fallback_time_increment_s(&timestamps_ms, size_z))
    } else {
        meta.time_increment_s
    };

    let calibration = PhysicalCalibration {
        size_x: meta.calibration_x_um,
        size_y: meta.calibration_y_um.or(meta.calibration_x_um),
        size_z: meta.z_step_um,
        unit: if meta.calibration_x_um.is_some() || meta.z_step_um.is_some() {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s,
        source: if meta.calibration_x_um.is_some() {
            "nikon_nd2".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let mut channels = if is_bgr_rgb {
        [
            ("Red", "#FF0000"),
            ("Green", "#00FF00"),
            ("Blue", "#0000FF"),
        ]
        .iter()
        .enumerate()
        .map(|(idx, (ch_name, hex))| ChannelMeta {
            index: idx,
            id: format!("ND2:Channel:{idx}"),
            name: (*ch_name).to_string(),
            color_hex: Some((*hex).to_string()),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect()
    } else {
        meta.channels
    };
    channels.truncate(comps);
    while channels.len() < comps {
        let idx = channels.len();
        channels.push(ChannelMeta {
            index: idx,
            id: format!("ND2:Channel:{idx}"),
            name: format!("Channel {idx}"),
            color_hex: None,
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    let mut metadata = meta.kv;
    metadata.insert("nd2.chunk_count".to_string(), chunks.len().to_string());
    metadata.insert("nd2.frame_count".to_string(), frame_count.to_string());
    metadata.insert(
        "nd2.compression".to_string(),
        meta.compression.unwrap_or(ND2_COMPRESSION_NONE).to_string(),
    );
    metadata.insert("nd2.bpc_significant".to_string(), bpc_sig.to_string());
    if let Some(dtype_label) = sample_encoding.source_dtype_label() {
        metadata.insert("nd2.source_dtype".to_string(), dtype_label.to_string());
    }

    Ok(DecodedImage {
        format: DetectedFormat::NikonNd2,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z,
        size_c: comps,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth: bpc_sig,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
