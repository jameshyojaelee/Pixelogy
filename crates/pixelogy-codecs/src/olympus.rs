//! Clean-room pure-Rust decoders for Olympus / Evident microscopy containers:
//! - `.oir` (FluoView FV3000/FV4000 structured block container: XML metadata + raw/zlib/zstd frames)
//! - `.vsi` (Virtual Slide Image: TIFF/BigTIFF pyramid + clean-room ETS `SIS\0`/`ETS\0` tile storage)
//! - `.oib` (FluoView FV1000: clean-room OLE2/CFBF compound binary parser + OIF INI + embedded TIFF planes)
//!
//! All parsers are `#![forbid(unsafe_code)]`, bounds-checked, cycle-checked, and fall back
//! gracefully to `CodecError::ExternalBridgeRequired` for unsupported sub-variants/compressions.

use crate::bridge::bridge_recommendation_for;
use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, decode_ifd_tile, decode_jpeg2000_chunk_bounded, decode_jpeg_chunk_bounded,
    decode_zstd_bounded, estimate_ifd_decoded_bytes, TiffDocument, MAX_CHANNELS,
    MAX_DECODED_IMAGE_BYTES, MAX_PLANES, TAG_IMAGE_DESCRIPTION, TAG_SOFTWARE,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use std::collections::{BTreeMap, HashSet};
use std::io::Cursor;

// ============================================================================
// Constants
// ============================================================================

pub const OIR_MAGIC: &[u8; 16] = b"OLYMPUSRAWFORMAT";
pub const OIR_BLOCK_XML: u32 = 0;
pub const OIR_BLOCK_PIXEL_FRAME: u32 = 1;
pub const OIR_BLOCK_INDEX: u32 = 2;

pub const OIR_COMP_NONE: u32 = 0;
pub const OIR_COMP_ZLIB: u32 = 1;
pub const OIR_COMP_ZSTD: u32 = 2;

pub const ETS_SIS_MAGIC: &[u8; 4] = b"SIS\0";
pub const ETS_HEADER_MAGIC: &[u8; 4] = b"ETS\0";
pub const TAG_VSI_ETS_DATA: u16 = 65001;

pub const ETS_PIXEL_U8: u32 = 2;
pub const ETS_PIXEL_I16: u32 = 3;
pub const ETS_PIXEL_U16: u32 = 4;
pub const ETS_PIXEL_F32: u32 = 8;

pub const ETS_COMP_RAW: u32 = 0;
pub const ETS_COMP_JPEG: u32 = 2;
pub const ETS_COMP_JPEG2000: u32 = 3;
pub const ETS_COMP_JPEG_LOSSLESS: u32 = 5;
pub const ETS_COMP_PNG: u32 = 8;
pub const ETS_COMP_DEFLATE: u32 = 9;

pub const OLE2_MAGIC: [u8; 8] = [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1];
const OLE2_FREESECT: u32 = 0xFFFF_FFFF;
const OLE2_ENDOFCHAIN: u32 = 0xFFFF_FFFE;
const OLE2_FATSECT: u32 = 0xFFFF_FFFD;
const OLE2_DIFSECT: u32 = 0xFFFF_FFFC;
const OLE2_MAX_SECTORS: usize = 262_144;
const OLE2_MAX_DIR_ENTRIES: usize = 65_536;

const MAX_OIR_BLOCKS: usize = 131_072;
const MAX_ETS_TILES: usize = 262_144;

// ============================================================================
// Little-Endian Checked Helpers
// ============================================================================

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

fn le_u64(bytes: &[u8], off: usize) -> Result<u64, CodecError> {
    let end = off.checked_add(8).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn le_f64(bytes: &[u8], off: usize) -> Result<f64, CodecError> {
    Ok(f64::from_bits(le_u64(bytes, off)?))
}

fn has_tiff_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 4
        && matches!(
            &bytes[0..4],
            [b'I', b'I', 42, 0] | [b'M', b'M', 0, 42] | [b'I', b'I', 43, 0] | [b'M', b'M', 0, 43]
        )
}

fn bytes_to_pixel_buffer(
    raw: &[u8],
    pixel_type: PixelType,
    sample_count: usize,
) -> Result<PixelBuffer, CodecError> {
    match pixel_type {
        PixelType::U8 => {
            if raw.len() < sample_count {
                return Err(CodecError::OutOfBounds);
            }
            Ok(PixelBuffer::U8(raw[..sample_count].to_vec()))
        }
        PixelType::U12 | PixelType::U16 => {
            let need = sample_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for pair in raw[..need].chunks_exact(2) {
                out.push(u16::from_le_bytes([pair[0], pair[1]]));
            }
            Ok(PixelBuffer::U16(out))
        }
        PixelType::I16 => {
            let need = sample_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for pair in raw[..need].chunks_exact(2) {
                out.push(i16::from_le_bytes([pair[0], pair[1]]));
            }
            Ok(PixelBuffer::I16(out))
        }
        PixelType::F32 => {
            let need = sample_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(sample_count);
            for quad in raw[..need].chunks_exact(4) {
                out.push(f32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
            }
            Ok(PixelBuffer::F32(out))
        }
        _ => Err(CodecError::OutOfBounds),
    }
}

// ============================================================================
// 1. Olympus / Evident `.oir` (Structured Block Container)
// ============================================================================

#[derive(Debug, Default)]
struct OirXmlMeta {
    width: Option<u32>,
    height: Option<u32>,
    bit_counts: Option<u8>,
    bytes_per_sample: Option<usize>,
    is_float: bool,
    size_c: Option<usize>,
    size_z: Option<usize>,
    size_t: Option<usize>,
    pixel_size_x_um: Option<f64>,
    pixel_size_y_um: Option<f64>,
    z_step_um: Option<f64>,
    time_increment_s: Option<f64>,
    channels: Vec<ChannelMeta>,
    kv: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct OirPixelFrame<'a> {
    uid: String,
    compression: u32,
    payload: &'a [u8],
}

fn parse_oir_xml(xml: &str, meta: &mut OirXmlMeta) {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut stack: Vec<String> = Vec::new();
    let mut current_axis: Option<String> = None;
    let mut in_channel = false;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_string();
                let lower = local.to_ascii_lowercase();
                let mut attrs = BTreeMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        attrs.insert(k, v.into_owned());
                    }
                }
                if lower == "channel" && meta.channels.len() < MAX_CHANNELS {
                    let idx = meta.channels.len();
                    let ch_name = attrs
                        .get("name")
                        .or_else(|| attrs.get("Name"))
                        .cloned()
                        .unwrap_or_else(|| format!("Channel {idx}"));
                    meta.channels.push(ChannelMeta {
                        index: idx,
                        id: attrs
                            .get("id")
                            .cloned()
                            .unwrap_or_else(|| format!("OIR:Channel:{idx}")),
                        name: ch_name,
                        color_hex: attrs.get("color").cloned(),
                        excitation_nm: attrs
                            .get("excitationWavelength")
                            .and_then(|s| s.parse::<f64>().ok()),
                        emission_nm: attrs
                            .get("emissionWavelength")
                            .and_then(|s| s.parse::<f64>().ok()),
                        fluorophore: attrs.get("dyeName").cloned(),
                        exposure_ms: None,
                        display_min: None,
                        display_max: None,
                    });
                    in_channel = true;
                } else if lower == "axis" {
                    current_axis = attrs
                        .get("paramName")
                        .or_else(|| attrs.get("name"))
                        .or_else(|| attrs.get("type"))
                        .map(|s| s.to_ascii_uppercase());
                }
                for (k, v) in &attrs {
                    apply_oir_field(meta, k, v, current_axis.as_deref(), in_channel);
                }
                stack.push(local);
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name().into_inner().to_string();
                let lower = local.to_ascii_lowercase();
                let mut attrs = BTreeMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        attrs.insert(k, v.into_owned());
                    }
                }
                let prev_ch = in_channel;
                let prev_ax = current_axis.clone();
                if lower == "channel" && meta.channels.len() < MAX_CHANNELS {
                    let idx = meta.channels.len();
                    meta.channels.push(ChannelMeta {
                        index: idx,
                        id: attrs
                            .get("id")
                            .cloned()
                            .unwrap_or_else(|| format!("OIR:Channel:{idx}")),
                        name: attrs
                            .get("name")
                            .cloned()
                            .unwrap_or_else(|| format!("Channel {idx}")),
                        color_hex: attrs.get("color").cloned(),
                        excitation_nm: attrs
                            .get("excitationWavelength")
                            .and_then(|s| s.parse::<f64>().ok()),
                        emission_nm: attrs
                            .get("emissionWavelength")
                            .and_then(|s| s.parse::<f64>().ok()),
                        fluorophore: attrs.get("dyeName").cloned(),
                        exposure_ms: None,
                        display_min: None,
                        display_max: None,
                    });
                    in_channel = true;
                } else if lower == "axis" {
                    current_axis = attrs
                        .get("paramName")
                        .or_else(|| attrs.get("name"))
                        .or_else(|| attrs.get("type"))
                        .map(|s| s.to_ascii_uppercase());
                }
                for (k, v) in &attrs {
                    apply_oir_field(meta, k, v, current_axis.as_deref(), in_channel);
                }
                in_channel = prev_ch;
                current_axis = prev_ax;
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if !txt.is_empty() {
                    if let Some(cur) = stack.last().cloned() {
                        apply_oir_field(meta, &cur, &txt, current_axis.as_deref(), in_channel);
                    }
                }
            }
            Ok(Event::End(e)) => {
                let lower = e.local_name().into_inner().to_ascii_lowercase();
                if lower == "channel" {
                    in_channel = false;
                } else if lower == "axis" {
                    current_axis = None;
                }
                stack.pop();
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
}

fn apply_oir_field(
    meta: &mut OirXmlMeta,
    key: &str,
    val: &str,
    axis: Option<&str>,
    in_channel: bool,
) {
    let v = val.trim();
    if v.is_empty() {
        return;
    }
    let key_l = key.to_ascii_lowercase();
    if in_channel {
        if let Some(ch) = meta.channels.last_mut() {
            match key_l.as_str() {
                "name" | "channelname" => ch.name = v.to_string(),
                "dyename" | "fluorophore" => ch.fluorophore = Some(v.to_string()),
                "color" | "colorhex" => ch.color_hex = Some(v.to_string()),
                "excitationwavelength" | "excitationnm" => {
                    ch.excitation_nm = v.parse::<f64>().ok();
                }
                "emissionwavelength" | "emissionnm" => {
                    ch.emission_nm = v.parse::<f64>().ok();
                }
                "exposurems" => ch.exposure_ms = v.parse::<f64>().ok(),
                _ => {}
            }
        }
    }

    match key_l.as_str() {
        "width" => {
            if let Ok(n) = v.parse::<u32>() {
                meta.width = Some(n);
            }
        }
        "height" => {
            if let Ok(n) = v.parse::<u32>() {
                meta.height = Some(n);
            }
        }
        "bitcounts" | "bitdepth" | "significantbits" => {
            if let Ok(n) = v.parse::<u8>() {
                meta.bit_counts = Some(n);
            }
        }
        "depth" | "bytesperpixel" => {
            if let Ok(n) = v.parse::<usize>() {
                if matches!(n, 1 | 2 | 4) {
                    meta.bytes_per_sample = Some(n);
                }
            }
        }
        "pixeltype" | "datatype" => {
            if v.eq_ignore_ascii_case("float") || v.eq_ignore_ascii_case("float32") {
                meta.is_float = true;
            }
        }
        "ccount" | "channelcount" => {
            if let Ok(n) = v.parse::<usize>() {
                meta.size_c = Some(n);
            }
        }
        "zcount" | "sizez" => {
            if let Ok(n) = v.parse::<usize>() {
                meta.size_z = Some(n);
            }
        }
        "tcount" | "sizet" => {
            if let Ok(n) = v.parse::<usize>() {
                meta.size_t = Some(n);
            }
        }
        "pixelsizexum" | "lengthx" => {
            if let Ok(um) = v.parse::<f64>() {
                if um.is_finite() && um > 0.0 {
                    meta.pixel_size_x_um = Some(um);
                }
            }
        }
        "pixelsizeyum" | "lengthy" => {
            if let Ok(um) = v.parse::<f64>() {
                if um.is_finite() && um > 0.0 {
                    meta.pixel_size_y_um = Some(um);
                }
            }
        }
        "zstepum" | "stepz" => {
            if let Ok(um) = v.parse::<f64>() {
                if um.is_finite() && um > 0.0 {
                    meta.z_step_um = Some(um);
                }
            }
        }
        "timeincrements" | "timeintervals" => {
            if let Ok(s) = v.parse::<f64>() {
                if s.is_finite() && s > 0.0 {
                    meta.time_increment_s = Some(s);
                }
            }
        }
        "step" | "length" => {
            if let Ok(num) = v.parse::<f64>() {
                if num.is_finite() && num > 0.0 {
                    match axis {
                        Some("X") => meta.pixel_size_x_um = Some(num),
                        Some("Y") => meta.pixel_size_y_um = Some(num),
                        Some("Z") => meta.z_step_um = Some(num),
                        Some("T") => meta.time_increment_s = Some(num),
                        _ => {}
                    }
                }
            }
        }
        "maxsize" => {
            if let Ok(n) = v.parse::<usize>() {
                match axis {
                    Some("X") => meta.width = u32::try_from(n).ok(),
                    Some("Y") => meta.height = u32::try_from(n).ok(),
                    Some("C") => meta.size_c = Some(n),
                    Some("Z") => meta.size_z = Some(n),
                    Some("T") => meta.size_t = Some(n),
                    _ => {}
                }
            }
        }
        "microscope" | "objective" | "scanner" | "software" | "systemname" => {
            meta.kv.insert(format!("oir.{key_l}"), v.to_string());
        }
        _ => {}
    }
}

fn parse_uid_coord(uid: &str, prefix: char) -> Option<usize> {
    let lower = uid.to_ascii_lowercase();
    for token in lower.split(['_', '-', '/', '.']) {
        if let Some(rest) = token.strip_prefix(prefix) {
            if !rest.is_empty() && rest.chars().all(|c| c.is_ascii_digit()) {
                if let Ok(v) = rest.parse::<usize>() {
                    return Some(v);
                }
            }
        }
    }
    None
}

fn parse_oir_block<'a>(
    bytes: &'a [u8],
    pos: usize,
    meta: &mut OirXmlMeta,
    frames: &mut Vec<OirPixelFrame<'a>>,
) -> Result<usize, CodecError> {
    let hdr_end = pos.checked_add(8).ok_or(CodecError::OutOfBounds)?;
    if hdr_end > bytes.len() {
        return Err(CodecError::OutOfBounds);
    }
    let block_type = le_u32(bytes, pos)?;
    let block_size =
        usize::try_from(le_u32(bytes, pos + 4)?).map_err(|_| CodecError::OutOfBounds)?;
    let block_end = hdr_end
        .checked_add(block_size)
        .ok_or(CodecError::OutOfBounds)?;
    let payload = bytes
        .get(hdr_end..block_end)
        .ok_or(CodecError::OutOfBounds)?;

    match block_type {
        OIR_BLOCK_XML => {
            let xml = String::from_utf8_lossy(payload);
            parse_oir_xml(&xml, meta);
        }
        OIR_BLOCK_PIXEL_FRAME => {
            if payload.len() < 12 {
                return Err(CodecError::MalformedHeader(
                    "Truncated OIR pixel frame block".to_string(),
                ));
            }
            let uid_len =
                usize::try_from(le_u32(payload, 0)?).map_err(|_| CodecError::OutOfBounds)?;
            let uid_end = 4usize.checked_add(uid_len).ok_or(CodecError::OutOfBounds)?;
            let meta_end = uid_end.checked_add(8).ok_or(CodecError::OutOfBounds)?;
            if meta_end > payload.len() {
                return Err(CodecError::OutOfBounds);
            }
            let uid = String::from_utf8_lossy(&payload[4..uid_end])
                .trim_end_matches('\0')
                .to_string();
            let compression = le_u32(payload, uid_end)?;
            let data_len = usize::try_from(le_u32(payload, uid_end + 4)?)
                .map_err(|_| CodecError::OutOfBounds)?;
            let data_end = meta_end
                .checked_add(data_len)
                .ok_or(CodecError::OutOfBounds)?;
            let px_payload = payload
                .get(meta_end..data_end)
                .ok_or(CodecError::OutOfBounds)?;
            frames.push(OirPixelFrame {
                uid,
                compression,
                payload: px_payload,
            });
        }
        OIR_BLOCK_INDEX => {}
        _ => {}
    }

    Ok(block_end)
}

fn is_fluoview_v2_oir(bytes: &[u8]) -> bool {
    if bytes.len() >= 96 && &bytes[72..80] == b"FLUOVIEW" {
        return true;
    }
    if bytes.len() >= 96 {
        if let Ok(index_off) = le_u64(bytes, 40) {
            if let Ok(idx) = usize::try_from(index_off) {
                if idx >= 96
                    && idx.checked_add(4).is_some_and(|e| e <= bytes.len())
                    && le_u32(bytes, idx).ok() == Some(0xFFFF_FFFF)
                {
                    return true;
                }
            }
        }
    }
    false
}

#[derive(Debug, Default, Clone)]
struct Fv2ChannelInfo {
    order: Option<usize>,
    name: Option<String>,
    dye_name: Option<String>,
    start_wl_nm: Option<f64>,
    end_wl_nm: Option<f64>,
    excitation_nm: Option<f64>,
    display_min: Option<f64>,
    display_max: Option<f64>,
    bit_counts: Option<u8>,
}

#[derive(Debug, Default)]
struct Fv2Meta {
    width: Option<u32>,
    height: Option<u32>,
    depth_bytes: Option<usize>,
    bit_counts: Option<u8>,
    pixel_size_x_um: Option<f64>,
    pixel_size_y_um: Option<f64>,
    pixel_size_z_um: Option<f64>,
    z_step_um: Option<f64>,
    z_axis_enabled: bool,
    unit_x: Option<String>,
    unit_y: Option<String>,
    unit_z: Option<String>,
    channels_by_id: BTreeMap<String, Fv2ChannelInfo>,
    channel_order: Vec<String>,
    kv: BTreeMap<String, String>,
}

fn oir_unit_to_um_factor(unit: &str) -> f64 {
    match unit.trim().to_ascii_uppercase().as_str() {
        "NANO_METER" | "NM" => 1e-3,
        "MICRO_METER" | "UM" | "µM" => 1.0,
        "MILLI_METER" | "MM" => 1e3,
        "METER" | "M" => 1e6,
        _ => 1.0,
    }
}

fn parse_fv2_xml_doc(xml: &str, meta: &mut Fv2Meta) {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut stack: Vec<String> = Vec::new();
    let mut cur_channel_id: Option<String> = None;
    let mut cur_axis_enabled = false;
    let mut cur_axis_is_z = false;
    let mut in_length = false;
    let mut in_pixel_unit = false;
    let mut in_wavelength_range = false;
    let mut in_hist_range = false;
    let mut in_image_def = false;
    let mut cur_frame_ch_id: Option<String> = None;

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_string();
                let lower = local.to_ascii_lowercase();
                let mut attrs = BTreeMap::new();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        attrs.insert(k, v.into_owned());
                    }
                }
                match lower.as_str() {
                    "channel" => {
                        if let Some(id) = attrs.get("id").cloned() {
                            let is_lambda = attrs
                                .get("type")
                                .is_some_and(|t| t.to_ascii_lowercase().contains("lambda"));
                            if !is_lambda {
                                let order =
                                    attrs.get("order").and_then(|s| s.parse::<usize>().ok());
                                let entry = meta.channels_by_id.entry(id.clone()).or_default();
                                if entry.order.is_none() {
                                    entry.order = order;
                                }
                                if !meta.channel_order.contains(&id) {
                                    meta.channel_order.push(id.clone());
                                }
                                cur_channel_id = Some(id);
                            }
                        }
                    }
                    "channelimagedefinition" => {
                        if let Some(id) = attrs.get("channelId").cloned() {
                            meta.channels_by_id.entry(id.clone()).or_default();
                            if !meta.channel_order.contains(&id) {
                                meta.channel_order.push(id.clone());
                            }
                            cur_frame_ch_id = Some(id);
                        }
                    }
                    "imagedefinition" => in_image_def = true,
                    "length" => in_length = true,
                    "pixelunit" => in_pixel_unit = true,
                    "wavelengthrange" => in_wavelength_range = true,
                    "histogramdisplayrangeparam" => in_hist_range = true,
                    "axis" if attrs.contains_key("enable") => {
                        let param_ok = attrs
                            .get("paramEnable")
                            .is_none_or(|v| v.eq_ignore_ascii_case("true"));
                        cur_axis_enabled = param_ok
                            && attrs
                                .get("enable")
                                .is_some_and(|v| v.eq_ignore_ascii_case("true"));
                        cur_axis_is_z = attrs
                            .get("type")
                            .is_some_and(|v| v.to_ascii_lowercase().contains("zaxis"));
                    }
                    _ => {}
                }
                stack.push(lower);
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if txt.is_empty() {
                    continue;
                }
                let Some(cur) = stack.last().map(String::as_str) else {
                    continue;
                };
                if in_image_def {
                    match cur {
                        "width" => {
                            if let Ok(v) = txt.parse::<u32>() {
                                if v > 0 {
                                    meta.width = Some(v);
                                }
                            }
                        }
                        "height" => {
                            if let Ok(v) = txt.parse::<u32>() {
                                if v > 0 {
                                    meta.height = Some(v);
                                }
                            }
                        }
                        "depth" => {
                            if let Ok(v) = txt.parse::<usize>() {
                                if matches!(v, 1 | 2 | 4) {
                                    meta.depth_bytes = Some(v);
                                }
                            }
                        }
                        "bitcounts" => {
                            if let Ok(v) = txt.parse::<u8>() {
                                if v > 0 {
                                    meta.bit_counts = Some(v);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if let Some(ref fcid) = cur_frame_ch_id {
                    if cur == "bitcounts" {
                        if let Ok(v) = txt.parse::<u8>() {
                            if let Some(ch) = meta.channels_by_id.get_mut(fcid) {
                                ch.bit_counts = Some(v);
                            }
                        }
                    }
                }
                if in_length {
                    if let Ok(val) = txt.parse::<f64>() {
                        if val.is_finite() && val > 0.0 {
                            match cur {
                                "x" if meta.pixel_size_x_um.is_none() => {
                                    meta.pixel_size_x_um = Some(val);
                                }
                                "y" if meta.pixel_size_y_um.is_none() => {
                                    meta.pixel_size_y_um = Some(val);
                                }
                                "z" if meta.pixel_size_z_um.is_none() => {
                                    meta.pixel_size_z_um = Some(val);
                                }
                                _ => {}
                            }
                        }
                    }
                }
                if in_pixel_unit {
                    match cur {
                        "x" if meta.unit_x.is_none() => meta.unit_x = Some(txt.clone()),
                        "y" if meta.unit_y.is_none() => meta.unit_y = Some(txt.clone()),
                        "z" if meta.unit_z.is_none() => meta.unit_z = Some(txt.clone()),
                        _ => {}
                    }
                }
                if cur == "axis" && txt.eq_ignore_ascii_case("ZSTACK") {
                    cur_axis_is_z = true;
                }
                if cur == "step" && cur_axis_is_z && cur_axis_enabled && meta.z_step_um.is_none() {
                    if let Ok(step) = txt.parse::<f64>() {
                        if step.is_finite() && step > 0.0 {
                            meta.z_step_um = Some(step);
                            meta.z_axis_enabled = true;
                        }
                    }
                }
                if let Some(ref cid) = cur_channel_id {
                    if let Some(ch) = meta.channels_by_id.get_mut(cid) {
                        match cur {
                            "name" if stack.len() >= 2 && stack[stack.len() - 2] == "channel" => {
                                if ch.name.is_none() {
                                    ch.name = Some(txt.clone());
                                }
                            }
                            "dyename" => {
                                ch.dye_name = Some(txt.clone());
                            }
                            "startwavelength" if in_wavelength_range => {
                                if let Ok(wl) = txt.parse::<f64>() {
                                    if wl.is_finite() && wl > 0.0 && ch.start_wl_nm.is_none() {
                                        ch.start_wl_nm = Some(wl);
                                    }
                                }
                            }
                            "endwavelength" if in_wavelength_range => {
                                if let Ok(wl) = txt.parse::<f64>() {
                                    if wl.is_finite() && wl > 0.0 && ch.end_wl_nm.is_none() {
                                        ch.end_wl_nm = Some(wl);
                                    }
                                }
                            }
                            "wavelength" if !in_wavelength_range => {
                                if let Ok(wl) = txt.parse::<f64>() {
                                    if wl.is_finite() && wl > 0.0 && ch.excitation_nm.is_none() {
                                        ch.excitation_nm = Some(wl);
                                    }
                                }
                            }
                            "startintensity" if in_hist_range => {
                                if let Ok(v) = txt.parse::<f64>() {
                                    if v.is_finite() {
                                        ch.display_min = Some(v);
                                    }
                                }
                            }
                            "endintensity" if in_hist_range => {
                                if let Ok(v) = txt.parse::<f64>() {
                                    if v.is_finite() {
                                        ch.display_max = Some(v);
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
                match cur {
                    "systemname" | "systemversion" | "creationdatetime" => {
                        meta.kv.entry(format!("oir.{cur}")).or_insert(txt);
                    }
                    _ => {}
                }
            }
            Ok(Event::End(e)) => {
                let lower = e.local_name().into_inner().to_ascii_lowercase();
                match lower.as_str() {
                    "channel" => cur_channel_id = None,
                    "channelimagedefinition" => cur_frame_ch_id = None,
                    "imagedefinition" => in_image_def = false,
                    "length" => in_length = false,
                    "pixelunit" => in_pixel_unit = false,
                    "wavelengthrange" => in_wavelength_range = false,
                    "histogramdisplayrangeparam" => in_hist_range = false,
                    "axis" if stack.len() >= 2 && stack[stack.len() - 2] != "axis" => {
                        cur_axis_enabled = false;
                        cur_axis_is_z = false;
                    }
                    _ => {}
                }
                stack.pop();
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
}

fn extract_embedded_xml_docs(payload: &[u8], meta: &mut Fv2Meta) {
    // Scan for `<lsmimage:imageProperties` and `<lsmframe:frameProperties` blocks directly
    for (open_tag, close_tag) in [
        (
            b"<lsmimage:imageProperties".as_slice(),
            b"</lsmimage:imageProperties>".as_slice(),
        ),
        (
            b"<lsmframe:frameProperties".as_slice(),
            b"</lsmframe:frameProperties>".as_slice(),
        ),
    ] {
        let mut search = 0usize;
        while search < payload.len() {
            let Some(rel_s) = payload[search..]
                .windows(open_tag.len())
                .position(|w| w == open_tag)
            else {
                break;
            };
            let start = search + rel_s;
            let Some(rel_e) = payload[start..]
                .windows(close_tag.len())
                .position(|w| w == close_tag)
            else {
                break;
            };
            let end = start + rel_e + close_tag.len();
            if let Ok(xml_str) = std::str::from_utf8(&payload[start..end]) {
                parse_fv2_xml_doc(xml_str, meta);
            }
            search = end;
            // Only need first imageProperties and first few frameProperties
            if open_tag == b"<lsmimage:imageProperties" {
                break;
            }
        }
    }
}

fn parse_fv2_uid_parts(uid: &str) -> (bool, String, String) {
    // Strip trailing chunk index `_<digits>`
    let without_chunk = match uid.rsplit_once('_') {
        Some((head, tail)) if !tail.is_empty() && tail.bytes().all(|b| b.is_ascii_digit()) => head,
        _ => uid,
    };
    let is_ref = without_chunk.starts_with("REF_");
    let (frame_key, channel_id) = match without_chunk.rsplit_once('_') {
        Some((fk, cid)) if !cid.is_empty() => (fk.to_string(), cid.to_string()),
        _ => (without_chunk.to_string(), "default".to_string()),
    };
    (is_ref, frame_key, channel_id)
}

fn parse_fv2_axis_number(frame_key: &str, prefix: char) -> Option<usize> {
    let lower = frame_key.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let target = prefix as u8;
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == target && (i == 0 || !bytes[i - 1].is_ascii_alphabetic()) {
            let start = i + 1;
            let mut end = start;
            while end < bytes.len() && bytes[end].is_ascii_digit() {
                end += 1;
            }
            if end > start {
                if let Ok(v) = lower[start..end].parse::<usize>() {
                    return Some(v);
                }
            }
        }
        i += 1;
    }
    None
}

fn decode_oir_fluoview_v2(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let index_offset = usize::try_from(le_u64(bytes, 40)?).map_err(|_| CodecError::OutOfBounds)?;
    let index_count = usize::try_from(le_u64(bytes, 48)?).map_err(|_| CodecError::OutOfBounds)?;

    // Gather block offsets either from the trailing 0xFFFFFFFF offset table or sequential walk
    let mut block_offsets: Vec<usize> = Vec::new();
    if index_offset >= 96
        && index_offset
            .checked_add(4)
            .is_some_and(|e| e <= bytes.len())
        && le_u32(bytes, index_offset).ok() == Some(0xFFFF_FFFF)
    {
        let capped = index_count.min(MAX_OIR_BLOCKS);
        let table_start = index_offset + 4;
        block_offsets.reserve(capped);
        for i in 0..capped {
            let Some(off_pos) = i.checked_mul(8).and_then(|d| table_start.checked_add(d)) else {
                break;
            };
            if off_pos.checked_add(8).is_none_or(|e| e > bytes.len()) {
                break;
            }
            let bo =
                usize::try_from(le_u64(bytes, off_pos)?).map_err(|_| CodecError::OutOfBounds)?;
            if bo >= 96 && bo.checked_add(8).is_some_and(|e| e <= bytes.len()) {
                block_offsets.push(bo);
            }
        }
    }

    if block_offsets.is_empty() {
        // Sequential fallback starting at byte 96
        let mut pos = 96usize;
        while pos.checked_add(8).is_some_and(|e| e <= bytes.len())
            && block_offsets.len() < MAX_OIR_BLOCKS
        {
            let bsize =
                usize::try_from(le_u32(bytes, pos)?).map_err(|_| CodecError::OutOfBounds)?;
            let btype = le_u32(bytes, pos + 4)?;
            let next = pos
                .checked_add(8)
                .and_then(|v| v.checked_add(bsize))
                .ok_or(CodecError::OutOfBounds)?;
            if next > bytes.len() || btype > 16 {
                break;
            }
            block_offsets.push(pos);
            if next <= pos {
                break;
            }
            pos = next;
        }
    }

    let mut meta = Fv2Meta::default();
    // Map (is_ref, frame_key, channel_id) -> Vec<(byte_offset, payload_slice)>
    type PlaneChunks<'a> = Vec<(usize, &'a [u8])>;
    let mut non_ref_planes: BTreeMap<(String, String), PlaneChunks<'_>> = BTreeMap::new();
    let mut ref_planes: BTreeMap<(String, String), PlaneChunks<'_>> = BTreeMap::new();

    let mut pending_uid: Option<(bool, String, String, usize)> = None;
    let mut parsed_type0 = false;
    let mut parsed_type1_count = 0usize;

    for &off in &block_offsets {
        let Some(hdr_end) = off.checked_add(8) else {
            continue;
        };
        if hdr_end > bytes.len() {
            continue;
        }
        let bsize = usize::try_from(le_u32(bytes, off)?).map_err(|_| CodecError::OutOfBounds)?;
        let btype = le_u32(bytes, off + 4)?;
        let Some(blk_end) = hdr_end.checked_add(bsize) else {
            continue;
        };
        let Some(payload) = bytes.get(hdr_end..blk_end) else {
            continue;
        };

        match btype {
            0 => {
                if !parsed_type0 {
                    extract_embedded_xml_docs(payload, &mut meta);
                    parsed_type0 = true;
                }
                pending_uid = None;
            }
            1 => {
                if parsed_type1_count < 4 {
                    extract_embedded_xml_docs(payload, &mut meta);
                    parsed_type1_count += 1;
                }
                pending_uid = None;
            }
            3 => {
                if payload.len() >= 12 {
                    let byte_off = usize::try_from(le_u32(payload, 0)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                    let _chunk_len = le_u32(payload, 4)?;
                    let uid_len = usize::try_from(le_u32(payload, 8)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                    if let Some(uid_end) = 12usize.checked_add(uid_len) {
                        if let Some(uid_bytes) = payload.get(12..uid_end) {
                            let uid = String::from_utf8_lossy(uid_bytes)
                                .trim_end_matches('\0')
                                .to_string();
                            let (is_ref, frame_key, ch_id) = parse_fv2_uid_parts(&uid);
                            pending_uid = Some((is_ref, frame_key, ch_id, byte_off));
                        }
                    }
                }
            }
            4 => {
                if let Some((is_ref, frame_key, ch_id, byte_off)) = pending_uid.take() {
                    let target = if is_ref {
                        &mut ref_planes
                    } else {
                        &mut non_ref_planes
                    };
                    target
                        .entry((frame_key, ch_id))
                        .or_default()
                        .push((byte_off, payload));
                }
            }
            _ => {
                pending_uid = None;
            }
        }
    }

    let ref_plane_count = ref_planes.len();
    let active_planes = if !non_ref_planes.is_empty() {
        non_ref_planes
    } else {
        ref_planes
    };

    if active_planes.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusOir,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
        });
    }

    let width = meta.width.ok_or_else(|| {
        CodecError::MalformedHeader("OIR FluoView v2 metadata missing image width".to_string())
    })?;
    let height = meta.height.ok_or_else(|| {
        CodecError::MalformedHeader("OIR FluoView v2 metadata missing image height".to_string())
    })?;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "OIR image dimensions cannot be zero".to_string(),
        ));
    }

    let bit_counts = meta.bit_counts.unwrap_or(16);
    let bps_bytes = meta.depth_bytes.unwrap_or(if bit_counts <= 8 {
        1
    } else if bit_counts <= 16 {
        2
    } else {
        4
    });
    let source_pixel_type = match (bps_bytes, bit_counts) {
        (1, _) => PixelType::U8,
        (2, 12) => PixelType::U12,
        (2, _) => PixelType::U16,
        (4, _) => PixelType::F32,
        _ => {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::OlympusOir,
                recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
            });
        }
    };
    let effective_bit_depth = bit_counts.clamp(1, (bps_bytes * 8) as u8);

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let expected_plane_bytes = pixel_count
        .checked_mul(bps_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if expected_plane_bytes > MAX_DECODED_IMAGE_BYTES || active_planes.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    // Build deterministic channel index map ordered by XML channel order
    let mut seen_ch_ids: Vec<String> = Vec::new();
    for (_fk, cid) in active_planes.keys() {
        if !seen_ch_ids.contains(cid) {
            seen_ch_ids.push(cid.clone());
        }
    }
    seen_ch_ids.sort_by_key(|cid| {
        let xml_ord = meta
            .channels_by_id
            .get(cid)
            .and_then(|c| c.order)
            .unwrap_or(usize::MAX);
        let pos_ord = meta
            .channel_order
            .iter()
            .position(|x| x == cid)
            .unwrap_or(usize::MAX);
        (xml_ord, pos_ord, cid.clone())
    });
    let ch_id_to_idx: BTreeMap<String, usize> = seen_ch_ids
        .iter()
        .enumerate()
        .map(|(i, cid)| (cid.clone(), i))
        .collect();

    // Build normalized Z and T coordinate mappings from frame keys
    let mut raw_zs: Vec<usize> = Vec::new();
    let mut raw_ts: Vec<usize> = Vec::new();
    for (fk, _cid) in active_planes.keys() {
        let rz = parse_fv2_axis_number(fk, 'z').unwrap_or(0);
        let rt = parse_fv2_axis_number(fk, 't').unwrap_or(0);
        raw_zs.push(rz);
        raw_ts.push(rt);
    }
    raw_zs.sort_unstable();
    raw_zs.dedup();
    raw_ts.sort_unstable();
    raw_ts.dedup();

    let size_c = seen_ch_ids.len().clamp(1, MAX_CHANNELS);
    let size_z = raw_zs.len().max(1);
    let size_t = raw_ts.len().max(1);

    // Build channel metadata
    let mut channels = Vec::with_capacity(size_c);
    for (idx, cid) in seen_ch_ids.iter().take(MAX_CHANNELS).enumerate() {
        let info = meta.channels_by_id.get(cid);
        let ch_name = info
            .and_then(|c| c.name.clone())
            .unwrap_or_else(|| format!("Channel {idx}"));
        let emission_nm = info.and_then(|c| match (c.start_wl_nm, c.end_wl_nm) {
            (Some(s), Some(e)) => Some((s + e) * 0.5),
            (Some(s), None) => Some(s),
            (None, Some(e)) => Some(e),
            _ => None,
        });
        channels.push(ChannelMeta {
            index: idx,
            id: cid.clone(),
            name: ch_name,
            color_hex: None,
            excitation_nm: info.and_then(|c| c.excitation_nm),
            emission_nm,
            fluorophore: info.and_then(|c| c.dye_name.clone()),
            exposure_ms: None,
            display_min: info.and_then(|c| c.display_min),
            display_max: info.and_then(|c| c.display_max),
        });
    }

    // Reconstruct each plane by scattering chunks to their exact byte_offset
    let mut planes = Vec::with_capacity(active_planes.len());
    let mut cumulative_bytes = 0usize;

    for ((frame_key, ch_id), chunks) in &active_planes {
        cumulative_bytes = cumulative_bytes
            .checked_add(expected_plane_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        let mut plane_raw = vec![0u8; expected_plane_bytes];
        for &(byte_off, chunk_bytes) in chunks {
            if byte_off >= expected_plane_bytes {
                continue;
            }
            let copy_len = chunk_bytes.len().min(expected_plane_bytes - byte_off);
            plane_raw[byte_off..byte_off + copy_len].copy_from_slice(&chunk_bytes[..copy_len]);
        }

        let c = ch_id_to_idx.get(ch_id).copied().unwrap_or(0);
        let rz = parse_fv2_axis_number(frame_key, 'z').unwrap_or(0);
        let rt = parse_fv2_axis_number(frame_key, 't').unwrap_or(0);
        let z = raw_zs.binary_search(&rz).unwrap_or(0);
        let t = raw_ts.binary_search(&rt).unwrap_or(0);
        let pixels = bytes_to_pixel_buffer(&plane_raw, source_pixel_type, pixel_count)?;
        let label = channels.get(c).map(|ch| ch.name.clone());

        planes.push(ImagePlane {
            c,
            z,
            t,
            width,
            height,
            samples_per_pixel: 1,
            source_pixel_type,
            effective_bit_depth,
            pixels,
            label,
        });
    }

    planes.sort_by_key(|p| (p.t, p.z, p.c));

    let fx = meta
        .unit_x
        .as_deref()
        .map(oir_unit_to_um_factor)
        .unwrap_or(1.0);
    let fy = meta
        .unit_y
        .as_deref()
        .map(oir_unit_to_um_factor)
        .unwrap_or(fx);
    let fz = meta
        .unit_z
        .as_deref()
        .map(oir_unit_to_um_factor)
        .unwrap_or(1.0);

    let cal_x = meta.pixel_size_x_um.map(|v| v * fx);
    let cal_y = meta.pixel_size_y_um.map(|v| v * fy).or(cal_x);
    let cal_z = if size_z > 1 {
        meta.z_step_um
            .or_else(|| meta.pixel_size_z_um.map(|v| v * fz))
    } else if meta.z_axis_enabled {
        meta.z_step_um
    } else {
        None
    };

    let calibration = PhysicalCalibration {
        size_x: cal_x,
        size_y: cal_y,
        size_z: cal_z,
        unit: if cal_x.is_some() || cal_z.is_some() {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s: None,
        source: if cal_x.is_some() {
            "olympus_oir_fv2_xml".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let mut metadata = meta.kv;
    metadata.insert("oir.container".to_string(), "fluoview_v2".to_string());
    metadata.insert("oir.plane_count".to_string(), planes.len().to_string());
    metadata.insert(
        "oir.ref_plane_count".to_string(),
        ref_plane_count.to_string(),
    );
    metadata.insert(
        "oir.bit_counts".to_string(),
        effective_bit_depth.to_string(),
    );

    Ok(DecodedImage {
        format: DetectedFormat::OlympusOir,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode an Olympus/Evident FluoView `.oir` structured block container.
///
/// Supports both:
/// 1. Native FluoView FV3000/FV4000 `.oir` v2 containers (`FLUOVIEW` header, `0xFFFFFFFF`
///    offset index, block types 0=XML metadata, 1=frameProperties, 3=UID chunk header,
///    4=raw strip pixel payload, 5=section marker; handles `REF_LSM*` and `z*/t*` frames).
/// 2. Compact structured block `.oir` containers (raw, zlib, or zstd compressed frames).
pub fn decode_oir(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() < 16 || &bytes[0..16] != OIR_MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    if bytes.len() < 56 {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusOir,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
        });
    }

    if is_fluoview_v2_oir(bytes) {
        return decode_oir_fluoview_v2(bytes, name);
    }

    let index_offset = usize::try_from(le_u64(bytes, 40)?).map_err(|_| CodecError::OutOfBounds)?;
    let block_start = usize::try_from(le_u64(bytes, 48)?).map_err(|_| CodecError::OutOfBounds)?;

    let mut meta = OirXmlMeta::default();
    let mut frames: Vec<OirPixelFrame<'_>> = Vec::new();
    let mut parsed_via_index = false;

    if index_offset >= 56
        && index_offset
            .checked_add(12)
            .is_some_and(|e| e <= bytes.len())
        && le_u32(bytes, index_offset).ok() == Some(OIR_BLOCK_INDEX)
    {
        let idx_size = usize::try_from(le_u32(bytes, index_offset + 4)?)
            .map_err(|_| CodecError::OutOfBounds)?;
        let idx_start = index_offset + 8;
        if let Some(idx_end) = idx_start.checked_add(idx_size) {
            if idx_end <= bytes.len() && idx_size >= 4 {
                let count = usize::try_from(le_u32(bytes, idx_start)?)
                    .unwrap_or(0)
                    .min(MAX_OIR_BLOCKS);
                let mut visited = HashSet::new();
                for i in 0..count {
                    let Some(entry_off) = i
                        .checked_mul(8)
                        .and_then(|d| idx_start.checked_add(4)?.checked_add(d))
                    else {
                        break;
                    };
                    if entry_off.checked_add(8).is_none_or(|e| e > idx_end) {
                        break;
                    }
                    let blk_off = usize::try_from(le_u64(bytes, entry_off)?)
                        .map_err(|_| CodecError::OutOfBounds)?;
                    if visited.insert(blk_off) && blk_off >= 56 && blk_off < bytes.len() {
                        let _ = parse_oir_block(bytes, blk_off, &mut meta, &mut frames);
                    }
                }
                parsed_via_index = !frames.is_empty();
            }
        }
    }

    if !parsed_via_index {
        let mut pos = if block_start >= 56 && block_start < bytes.len() {
            block_start
        } else {
            56
        };
        let mut count = 0usize;
        while pos.checked_add(8).is_some_and(|e| e <= bytes.len()) && count < MAX_OIR_BLOCKS {
            let Ok(next) = parse_oir_block(bytes, pos, &mut meta, &mut frames) else {
                break;
            };
            if next <= pos {
                break;
            }
            pos = next;
            count += 1;
        }
    }

    if frames.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusOir,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
        });
    }

    let width = meta.width.ok_or_else(|| {
        CodecError::MalformedHeader("OIR metadata missing image width".to_string())
    })?;
    let height = meta.height.ok_or_else(|| {
        CodecError::MalformedHeader("OIR metadata missing image height".to_string())
    })?;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "OIR image dimensions cannot be zero".to_string(),
        ));
    }

    let bit_counts = meta.bit_counts.unwrap_or(16);
    let bps_bytes = meta.bytes_per_sample.unwrap_or(if meta.is_float {
        4
    } else if bit_counts <= 8 {
        1
    } else if bit_counts <= 16 {
        2
    } else {
        4
    });
    let source_pixel_type = match (meta.is_float, bps_bytes, bit_counts) {
        (true, 4, _) => PixelType::F32,
        (false, 1, _) => PixelType::U8,
        (false, 2, 12) => PixelType::U12,
        (false, 2, _) => PixelType::U16,
        (false, 4, _) => PixelType::F32,
        _ => {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::OlympusOir,
                recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
            });
        }
    };
    let effective_bit_depth = bit_counts.clamp(1, (bps_bytes * 8) as u8);

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let expected_plane_bytes = pixel_count
        .checked_mul(bps_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if expected_plane_bytes > MAX_DECODED_IMAGE_BYTES || frames.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(frames.len());
    let mut cumulative_bytes = 0usize;
    let mut max_c = 0usize;
    let mut max_z = 0usize;
    let mut max_t = 0usize;

    for (idx, frame) in frames.iter().enumerate() {
        let raw_bytes = match frame.compression {
            OIR_COMP_NONE => {
                if frame.payload.len() < expected_plane_bytes {
                    return Err(CodecError::OutOfBounds);
                }
                frame.payload[..expected_plane_bytes].to_vec()
            }
            OIR_COMP_ZLIB => miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                frame.payload,
                expected_plane_bytes,
            )
            .map_err(|e| CodecError::MalformedHeader(format!("OIR zlib inflate failed: {e:?}")))?,
            OIR_COMP_ZSTD => decode_zstd_bounded(frame.payload, expected_plane_bytes)?,
            _ => {
                return Err(CodecError::ExternalBridgeRequired {
                    format: DetectedFormat::OlympusOir,
                    recommendation: bridge_recommendation_for(DetectedFormat::OlympusOir),
                });
            }
        };

        cumulative_bytes = cumulative_bytes
            .checked_add(expected_plane_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        let c = parse_uid_coord(&frame.uid, 'c').unwrap_or(idx % meta.size_c.unwrap_or(1).max(1));
        let z = parse_uid_coord(&frame.uid, 'z')
            .unwrap_or((idx / meta.size_c.unwrap_or(1).max(1)) % meta.size_z.unwrap_or(1).max(1));
        let t = parse_uid_coord(&frame.uid, 't').unwrap_or(0);
        if c >= MAX_CHANNELS || z >= MAX_PLANES || t >= MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }
        max_c = max_c.max(c);
        max_z = max_z.max(z);
        max_t = max_t.max(t);

        let pixels = bytes_to_pixel_buffer(&raw_bytes, source_pixel_type, pixel_count)?;
        let label = meta.channels.get(c).map(|ch| ch.name.clone());

        planes.push(ImagePlane {
            c,
            z,
            t,
            width,
            height,
            samples_per_pixel: 1,
            source_pixel_type,
            effective_bit_depth,
            pixels,
            label,
        });
    }

    let size_c = (max_c + 1).max(meta.size_c.unwrap_or(1)).min(MAX_CHANNELS);
    let size_z = (max_z + 1).max(meta.size_z.unwrap_or(1));
    let size_t = (max_t + 1).max(meta.size_t.unwrap_or(1));

    let mut channels = meta.channels;
    channels.truncate(size_c);
    while channels.len() < size_c {
        let idx = channels.len();
        channels.push(ChannelMeta {
            index: idx,
            id: format!("OIR:Channel:{idx}"),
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

    let calibration = PhysicalCalibration {
        size_x: meta.pixel_size_x_um,
        size_y: meta.pixel_size_y_um.or(meta.pixel_size_x_um),
        size_z: meta.z_step_um,
        unit: if meta.pixel_size_x_um.is_some() || meta.z_step_um.is_some() {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s: meta.time_increment_s,
        source: if meta.pixel_size_x_um.is_some() {
            "olympus_oir_xml".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let mut metadata = meta.kv;
    metadata.insert("oir.frame_count".to_string(), frames.len().to_string());
    metadata.insert(
        "oir.bit_counts".to_string(),
        effective_bit_depth.to_string(),
    );

    Ok(DecodedImage {
        format: DetectedFormat::OlympusOir,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

// ============================================================================
// 2. Olympus / Evident `.vsi` (TIFF/BigTIFF Pyramid + ETS Tile Storage)
// ============================================================================

#[derive(Debug, Clone)]
struct EtsHeader {
    version: u32,
    pixel_type_code: u32,
    size_c: u32,
    colorspace: u32,
    compression: u32,
    tile_x: u32,
    tile_y: u32,
    image_width: Option<u32>,
    image_height: Option<u32>,
    pixel_size_x_um: Option<f64>,
    pixel_size_y_um: Option<f64>,
}

#[derive(Debug, Clone)]
struct EtsTileEntry {
    coord_x: u32,
    coord_y: u32,
    coord_z: u32,
    coord_c: u32,
    offset: usize,
    num_bytes: usize,
    level: u32,
}

fn parse_ets_structure(bytes: &[u8]) -> Result<(EtsHeader, Vec<EtsTileEntry>), CodecError> {
    if bytes.len() < 64 || &bytes[0..4] != ETS_SIS_MAGIC {
        return Err(CodecError::InvalidMagic);
    }
    let _sis_hdr_size = le_u32(bytes, 4)?;
    let _sis_version = le_u32(bytes, 8)?;
    let n_dims = le_u32(bytes, 12)?;
    let add_off = usize::try_from(le_u64(bytes, 16)?).map_err(|_| CodecError::OutOfBounds)?;
    let add_size = usize::try_from(le_u32(bytes, 24)?).map_err(|_| CodecError::OutOfBounds)?;
    let chunks_off = usize::try_from(le_u64(bytes, 32)?).map_err(|_| CodecError::OutOfBounds)?;
    let n_chunks = usize::try_from(le_u32(bytes, 40)?).map_err(|_| CodecError::OutOfBounds)?;

    if n_chunks > MAX_ETS_TILES {
        return Err(CodecError::OutOfBounds);
    }
    let add_end = add_off
        .checked_add(add_size)
        .ok_or(CodecError::OutOfBounds)?;
    let add = bytes.get(add_off..add_end).ok_or(CodecError::OutOfBounds)?;
    if add.len() < 40 || &add[0..4] != ETS_HEADER_MAGIC {
        return Err(CodecError::MalformedHeader(
            "Invalid ETS additional header magic".to_string(),
        ));
    }

    let version = le_u32(add, 4)?;
    let pixel_type_code = le_u32(add, 8)?;
    let size_c = le_u32(add, 12)?;
    let colorspace = le_u32(add, 16)?;
    let compression = le_u32(add, 20)?;
    let tile_x = le_u32(add, 28)?;
    let tile_y = le_u32(add, 32)?;

    let (mut image_width, mut image_height, pixel_size_x_um, pixel_size_y_um) = if add.len() >= 64 {
        let w = le_u32(add, 40)?;
        let h = le_u32(add, 44)?;
        let sx = le_f64(add, 48)?;
        let sy = le_f64(add, 56)?;
        (
            (w > 0).then_some(w),
            (h > 0).then_some(h),
            (sx.is_finite() && sx > 0.0).then_some(sx),
            (sy.is_finite() && sy > 0.0).then_some(sy),
        )
    } else {
        (None, None, None, None)
    };
    // Real Olympus CellSens v3 ETS headers (228 bytes) leave bytes 40..64 zeroed and store
    // full-resolution extents at bytes 184..204: [ext_dims, width, height, ...].
    if image_width.is_none() && image_height.is_none() && add.len() >= 196 {
        let ext_dims = le_u32(add, 184)?;
        if (2..=8).contains(&ext_dims) {
            let w = le_u32(add, 188)?;
            let h = le_u32(add, 192)?;
            if w > 0 && h > 0 {
                image_width = Some(w);
                image_height = Some(h);
            }
        }
    }

    let hdr = EtsHeader {
        version,
        pixel_type_code,
        size_c,
        colorspace,
        compression,
        tile_x,
        tile_y,
        image_width,
        image_height,
        pixel_size_x_um,
        pixel_size_y_um,
    };

    let remaining = bytes
        .len()
        .checked_sub(chunks_off)
        .ok_or(CodecError::OutOfBounds)?;
    let spec_stride = usize::try_from(n_dims)
        .ok()
        .and_then(|d| d.checked_mul(4))
        .and_then(|n| n.checked_add(20));
    let (entry_stride, coord_count, use_ndims_layout) = if n_chunks == 0 {
        (36usize, 4usize, false)
    } else if (4..=16).contains(&n_dims)
        && spec_stride
            .and_then(|s| n_chunks.checked_mul(s))
            .is_some_and(|tb| tb <= remaining)
    {
        (spec_stride.unwrap(), n_dims as usize, true)
    } else if n_chunks.checked_mul(36).is_some_and(|tb| tb <= remaining) {
        (36usize, 4usize, false)
    } else if (1..=16).contains(&n_dims)
        && spec_stride
            .and_then(|s| n_chunks.checked_mul(s))
            .is_some_and(|tb| tb <= remaining)
    {
        (spec_stride.unwrap(), n_dims as usize, true)
    } else {
        return Err(CodecError::OutOfBounds);
    };

    let table_bytes = n_chunks
        .checked_mul(entry_stride)
        .ok_or(CodecError::OutOfBounds)?;
    let table_end = chunks_off
        .checked_add(table_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if table_end > bytes.len() {
        return Err(CodecError::OutOfBounds);
    }

    let mut tiles = Vec::with_capacity(n_chunks);
    for i in 0..n_chunks {
        let base = chunks_off
            .checked_add(i.checked_mul(entry_stride).ok_or(CodecError::OutOfBounds)?)
            .ok_or(CodecError::OutOfBounds)?;
        let u0 = le_u32(bytes, base)?;
        let coord_x = if coord_count >= 1 {
            le_u32(bytes, base + 4)?
        } else {
            0
        };
        let coord_y = if coord_count >= 2 {
            le_u32(bytes, base + 8)?
        } else {
            0
        };
        let off_pos = base
            .checked_add(4)
            .and_then(|p| p.checked_add(coord_count.checked_mul(4)?))
            .ok_or(CodecError::OutOfBounds)?;
        let offset =
            usize::try_from(le_u64(bytes, off_pos)?).map_err(|_| CodecError::OutOfBounds)?;
        let num_bytes =
            usize::try_from(le_u32(bytes, off_pos + 8)?).map_err(|_| CodecError::OutOfBounds)?;
        let tail = le_u32(bytes, off_pos + 12)?;

        let (coord_z, coord_c, level) = if use_ndims_layout && coord_count >= 6 {
            // Real Olympus CellSens 6D ETS: coords = [x, y, z_tile, z, c, level]; tail = chunk id.
            let c2 = le_u32(bytes, base + 12)?;
            let c3 = le_u32(bytes, base + 16)?;
            let c4 = le_u32(bytes, base + 20)?;
            let c5 = le_u32(bytes, base + 24)?;
            let z = if c3 > 0 || c2 == 0 { c3 } else { c2 };
            (z, c4, c5)
        } else if use_ndims_layout && coord_count == 4 && u0 == n_dims {
            // Real Olympus CellSens 4D ETS: coords = [x, y, z, level]; tail = chunk id.
            let c2 = le_u32(bytes, base + 12)?;
            let c3 = le_u32(bytes, base + 16)?;
            (c2, 0, c3)
        } else {
            // Legacy/synthetic 36-byte chunk table: coords = [x, y, z, t], tail = level.
            let c2 = if coord_count >= 3 {
                le_u32(bytes, base + 12)?
            } else {
                0
            };
            (c2, 0, tail)
        };
        let end = offset
            .checked_add(num_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if end > bytes.len() {
            return Err(CodecError::OutOfBounds);
        }
        tiles.push(EtsTileEntry {
            coord_x,
            coord_y,
            coord_z,
            coord_c,
            offset,
            num_bytes,
            level,
        });
    }

    Ok((hdr, tiles))
}

fn ets_pixel_type(code: u32) -> Result<(PixelType, usize), CodecError> {
    match code {
        1 | ETS_PIXEL_U8 => Ok((PixelType::U8, 1)),
        ETS_PIXEL_I16 => Ok((PixelType::I16, 2)),
        ETS_PIXEL_U16 => Ok((PixelType::U16, 2)),
        ETS_PIXEL_F32 => Ok((PixelType::F32, 4)),
        _ => Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusVsi,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
        }),
    }
}

fn decode_ets_tile_bytes(
    hdr: &EtsHeader,
    raw: &[u8],
    expected_tile_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    if expected_tile_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    match hdr.compression {
        ETS_COMP_RAW => {
            if raw.len() < expected_tile_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(raw[..expected_tile_bytes].to_vec())
        }
        ETS_COMP_DEFLATE => {
            let inflated = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                raw,
                expected_tile_bytes,
            )
            .map_err(|e| CodecError::MalformedHeader(format!("ETS deflate failed: {e:?}")))?;
            if inflated.len() < expected_tile_bytes {
                return Err(CodecError::OutOfBounds);
            }
            Ok(inflated)
        }
        ETS_COMP_JPEG => {
            if !matches!(hdr.pixel_type_code, 1 | ETS_PIXEL_U8) {
                return Err(CodecError::MalformedHeader(
                    "ETS Baseline JPEG requires 8-bit unsigned pixel type".to_string(),
                ));
            }
            let decoded = decode_jpeg_chunk_bounded(
                raw,
                None,
                expected_tile_bytes.min(MAX_DECODED_IMAGE_BYTES),
            )?;
            if decoded.len() != expected_tile_bytes {
                return Err(CodecError::MalformedHeader(
                    "ETS JPEG decoded byte count does not match tile dimensions".to_string(),
                ));
            }
            Ok(decoded)
        }
        ETS_COMP_JPEG2000 => match hdr.pixel_type_code {
            1 | ETS_PIXEL_U8 => {
                let decoded = decode_jpeg2000_chunk_bounded(
                    raw,
                    hdr.colorspace == 3,
                    expected_tile_bytes.min(MAX_DECODED_IMAGE_BYTES),
                )?;
                if decoded.len() != expected_tile_bytes {
                    return Err(CodecError::MalformedHeader(
                        "ETS JPEG 2000 decoded byte count does not match tile dimensions"
                            .to_string(),
                    ));
                }
                Ok(decoded)
            }
            ETS_PIXEL_U16 | ETS_PIXEL_I16 => {
                let settings = hayro_jpeg2000::DecodeSettings::default();
                let image = hayro_jpeg2000::Image::new(raw, &settings).map_err(|e| {
                    CodecError::MalformedHeader(format!("ETS JPEG 2000 header failed: {e:?}"))
                })?;
                let j2k_w = usize::try_from(image.width()).map_err(|_| CodecError::OutOfBounds)?;
                let j2k_h = usize::try_from(image.height()).map_err(|_| CodecError::OutOfBounds)?;
                if image.width() != hdr.tile_x || image.height() != hdr.tile_y {
                    return Err(CodecError::MalformedHeader(
                        "ETS JPEG 2000 dimensions do not match tile size".to_string(),
                    ));
                }
                let j2k_comps = usize::from(image.color_space().num_channels())
                    .saturating_add(usize::from(image.has_alpha()))
                    .max(1);
                let limit = expected_tile_bytes.min(MAX_DECODED_IMAGE_BYTES);
                let j2k_bytes = j2k_w
                    .checked_mul(j2k_h)
                    .and_then(|px| px.checked_mul(j2k_comps))
                    .and_then(|s| s.checked_mul(2))
                    .ok_or(CodecError::OutOfBounds)?;
                if j2k_bytes > limit {
                    return Err(CodecError::OutOfBounds);
                }
                let mut ctx = hayro_jpeg2000::DecoderContext::default();
                let decoded = image.decode(&mut ctx).map_err(|e| {
                    CodecError::MalformedHeader(format!("ETS JPEG 2000 decode failed: {e:?}"))
                })?;
                let comps = decoded.components();
                let expected_c = hdr.size_c as usize;
                if comps.len() != expected_c || comps.is_empty() {
                    return Err(CodecError::MalformedHeader(
                        "ETS JPEG 2000 component count mismatch".to_string(),
                    ));
                }
                let px_count = (hdr.tile_x as usize)
                    .checked_mul(hdr.tile_y as usize)
                    .ok_or(CodecError::OutOfBounds)?;
                if comps.iter().any(|c| c.samples().len() != px_count) {
                    return Err(CodecError::MalformedHeader(
                        "ETS JPEG 2000 component dimensions do not match tile size".to_string(),
                    ));
                }
                let mut out = Vec::with_capacity(expected_tile_bytes);
                let signed = hdr.pixel_type_code == ETS_PIXEL_I16;
                for i in 0..px_count {
                    for comp in comps {
                        let s = comp.samples()[i];
                        if signed {
                            let bd = comp.bit_depth().clamp(1, 16);
                            let dc_shift = 1i32 << (bd - 1);
                            let v = ((s.round() as i32) - dc_shift)
                                .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                                as i16;
                            out.extend_from_slice(&v.to_le_bytes());
                        } else {
                            let v = s.round().clamp(0.0, f32::from(u16::MAX)) as u16;
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                }
                if out.len() != expected_tile_bytes {
                    return Err(CodecError::MalformedHeader(
                        "ETS JPEG 2000 16-bit byte count mismatch".to_string(),
                    ));
                }
                Ok(out)
            }
            _ => Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::OlympusVsi,
                recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
            }),
        },
        ETS_COMP_PNG => {
            if !matches!(
                hdr.pixel_type_code,
                1 | ETS_PIXEL_U8 | ETS_PIXEL_I16 | ETS_PIXEL_U16
            ) {
                return Err(CodecError::ExternalBridgeRequired {
                    format: DetectedFormat::OlympusVsi,
                    recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
                });
            }
            let mut dec = png::Decoder::new(Cursor::new(raw));
            dec.set_transformations(png::Transformations::EXPAND);
            dec.set_limits(png::Limits {
                bytes: expected_tile_bytes.min(MAX_DECODED_IMAGE_BYTES),
            });
            let mut reader = dec
                .read_info()
                .map_err(|e| CodecError::MalformedHeader(format!("ETS PNG error: {e}")))?;
            let out_len = reader.output_buffer_size().ok_or(CodecError::OutOfBounds)?;
            if out_len > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let mut buf = vec![0u8; out_len];
            let info = reader
                .next_frame(&mut buf)
                .map_err(|e| CodecError::MalformedHeader(format!("ETS PNG frame error: {e}")))?;
            buf.truncate(info.buffer_size());
            let expect_16 = matches!(hdr.pixel_type_code, ETS_PIXEL_U16 | ETS_PIXEL_I16);
            match (expect_16, info.bit_depth) {
                (true, png::BitDepth::Sixteen) => {
                    // PNG stores 16-bit samples big-endian; convert to little-endian for ETS buffers
                    for pair in buf.chunks_exact_mut(2) {
                        pair.swap(0, 1);
                    }
                }
                (false, png::BitDepth::Eight) => {}
                _ => {
                    return Err(CodecError::MalformedHeader(
                        "ETS PNG bit depth does not match ETS pixel type".to_string(),
                    ));
                }
            }
            if buf.len() != expected_tile_bytes {
                return Err(CodecError::MalformedHeader(
                    "ETS PNG decoded byte count does not match tile dimensions".to_string(),
                ));
            }
            Ok(buf)
        }
        ETS_COMP_JPEG_LOSSLESS => Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusVsi,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
        }),
        _ => Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusVsi,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
        }),
    }
}

/// Decode a single tile from an Olympus `.vsi` ETS (`SIS\0`/`ETS\0`) tile container.
pub fn decode_ets_tile(
    bytes: &[u8],
    level: u32,
    tile_x: u32,
    tile_y: u32,
) -> Result<ImagePlane, CodecError> {
    let (hdr, tiles) = parse_ets_structure(bytes)?;
    if hdr.tile_x == 0 || hdr.tile_y == 0 || hdr.size_c == 0 || hdr.size_c as usize > MAX_CHANNELS {
        return Err(CodecError::MalformedHeader(
            "Invalid ETS tile dimensions".to_string(),
        ));
    }
    let (pt, bps) = ets_pixel_type(hdr.pixel_type_code)?;
    let entry = tiles
        .iter()
        .find(|t| t.level == level && t.coord_x == tile_x && t.coord_y == tile_y)
        .ok_or(CodecError::OutOfBounds)?;

    let samples = (hdr.tile_x as usize)
        .checked_mul(hdr.tile_y as usize)
        .and_then(|n| n.checked_mul(hdr.size_c as usize))
        .ok_or(CodecError::OutOfBounds)?;
    let expected_bytes = samples.checked_mul(bps).ok_or(CodecError::OutOfBounds)?;
    let raw = bytes
        .get(entry.offset..entry.offset + entry.num_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    let decoded = decode_ets_tile_bytes(&hdr, raw, expected_bytes)?;
    let pixels = bytes_to_pixel_buffer(&decoded, pt, samples)?;

    Ok(ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: hdr.tile_x,
        height: hdr.tile_y,
        samples_per_pixel: hdr.size_c as u16,
        source_pixel_type: pt,
        effective_bit_depth: pt.default_effective_bit_depth(),
        pixels,
        label: Some(format!("ETS L{level} ({tile_x},{tile_y})")),
    })
}

/// Decode a standalone or embedded Olympus ETS (`SIS\0`/`ETS\0`) tile pyramid container.
pub fn decode_ets_container(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let (hdr, tiles) = parse_ets_structure(bytes)?;
    if hdr.tile_x == 0 || hdr.tile_y == 0 || hdr.size_c == 0 || hdr.size_c as usize > MAX_CHANNELS {
        return Err(CodecError::MalformedHeader(
            "Invalid ETS header dimensions".to_string(),
        ));
    }
    if tiles.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusVsi,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
        });
    }

    let (source_pixel_type, bps) = ets_pixel_type(hdr.pixel_type_code)?;
    let spp = hdr.size_c as usize;

    let mut level_tiles: BTreeMap<u32, Vec<&EtsTileEntry>> = BTreeMap::new();
    for tile in &tiles {
        level_tiles.entry(tile.level).or_default().push(tile);
    }

    let mut pyramid_levels = Vec::new();
    for (&lvl, list) in &level_tiles {
        let max_tx = list.iter().map(|t| t.coord_x).max().unwrap_or(0);
        let max_ty = list.iter().map(|t| t.coord_y).max().unwrap_or(0);
        let grid_w = max_tx
            .checked_add(1)
            .and_then(|n| n.checked_mul(hdr.tile_x))
            .ok_or(CodecError::OutOfBounds)?;
        let grid_h = max_ty
            .checked_add(1)
            .and_then(|n| n.checked_mul(hdr.tile_y))
            .ok_or(CodecError::OutOfBounds)?;
        let w = if lvl == 0 {
            hdr.image_width.unwrap_or(grid_w).min(grid_w)
        } else {
            grid_w
        };
        let h = if lvl == 0 {
            hdr.image_height.unwrap_or(grid_h).min(grid_h)
        } else {
            grid_h
        };
        pyramid_levels.push(PyramidLevelMeta {
            level: lvl as usize,
            width: w,
            height: h,
            tile_width: Some(hdr.tile_x),
            tile_height: Some(hdr.tile_y),
            ifd_index: None,
        });
    }

    // Choose highest-resolution level whose full plane stack fits within MAX_DECODED_IMAGE_BYTES
    let chosen = pyramid_levels
        .iter()
        .find(|pl| {
            let plane_count = level_tiles
                .get(&(pl.level as u32))
                .map(|list| {
                    let mut uniq: HashSet<(u32, u32)> = HashSet::new();
                    for t in list {
                        uniq.insert((t.coord_z, t.coord_c));
                    }
                    uniq.len().max(1)
                })
                .unwrap_or(1);
            (pl.width as usize)
                .checked_mul(pl.height as usize)
                .and_then(|n| n.checked_mul(spp))
                .and_then(|n| n.checked_mul(bps))
                .and_then(|n| n.checked_mul(plane_count))
                .is_some_and(|b| b <= MAX_DECODED_IMAGE_BYTES)
        })
        .ok_or(CodecError::OutOfBounds)?;

    let out_w = chosen.width as usize;
    let out_h = chosen.height as usize;
    let out_samples = out_w
        .checked_mul(out_h)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes_len = out_samples
        .checked_mul(bps)
        .ok_or(CodecError::OutOfBounds)?;

    let tile_samples = (hdr.tile_x as usize)
        .checked_mul(hdr.tile_y as usize)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let expected_tile_bytes = tile_samples
        .checked_mul(bps)
        .ok_or(CodecError::OutOfBounds)?;
    let px_stride = spp.checked_mul(bps).ok_or(CodecError::OutOfBounds)?;
    let tile_row_bytes = (hdr.tile_x as usize)
        .checked_mul(px_stride)
        .ok_or(CodecError::OutOfBounds)?;
    let out_row_bytes = out_w
        .checked_mul(px_stride)
        .ok_or(CodecError::OutOfBounds)?;

    let chosen_tiles = level_tiles
        .get(&(chosen.level as u32))
        .ok_or(CodecError::OutOfBounds)?;
    // Group tiles at the chosen level by `(z, c)` so multi-Z / multi-C ETS stacks emit all planes.
    let mut plane_groups: BTreeMap<(usize, usize), Vec<&EtsTileEntry>> = BTreeMap::new();
    let mut max_z = 0usize;
    let mut max_c = 0usize;
    for entry in chosen_tiles {
        let z = usize::try_from(entry.coord_z).map_err(|_| CodecError::OutOfBounds)?;
        let c = usize::try_from(entry.coord_c).map_err(|_| CodecError::OutOfBounds)?;
        if z >= MAX_PLANES || c >= MAX_CHANNELS {
            return Err(CodecError::OutOfBounds);
        }
        max_z = max_z.max(z);
        max_c = max_c.max(c);
        plane_groups.entry((z, c)).or_default().push(entry);
    }
    if plane_groups.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }
    let total_out_bytes = plane_groups
        .len()
        .checked_mul(out_bytes_len)
        .ok_or(CodecError::OutOfBounds)?;
    if total_out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(plane_groups.len());
    let mut cumulative_decompressed_bytes = 0usize;
    for ((z, c), group_tiles) in &plane_groups {
        let mut canvas = vec![0u8; out_bytes_len];
        for entry in group_tiles {
            let origin_x = (entry.coord_x as usize)
                .checked_mul(hdr.tile_x as usize)
                .ok_or(CodecError::OutOfBounds)?;
            let origin_y = (entry.coord_y as usize)
                .checked_mul(hdr.tile_y as usize)
                .ok_or(CodecError::OutOfBounds)?;
            if origin_x >= out_w || origin_y >= out_h {
                continue;
            }
            cumulative_decompressed_bytes = cumulative_decompressed_bytes
                .checked_add(expected_tile_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            if cumulative_decompressed_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let raw = bytes
                .get(entry.offset..entry.offset + entry.num_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let decoded = decode_ets_tile_bytes(&hdr, raw, expected_tile_bytes)?;
            let copy_w = (hdr.tile_x as usize).min(out_w - origin_x);
            let copy_h = (hdr.tile_y as usize).min(out_h - origin_y);
            let copy_bytes = copy_w
                .checked_mul(px_stride)
                .ok_or(CodecError::OutOfBounds)?;

            for row in 0..copy_h {
                let src_start = row * tile_row_bytes;
                let dst_start = (origin_y + row) * out_row_bytes + origin_x * px_stride;
                if let (Some(src), Some(dst)) = (
                    decoded.get(src_start..src_start + copy_bytes),
                    canvas.get_mut(dst_start..dst_start + copy_bytes),
                ) {
                    dst.copy_from_slice(src);
                }
            }
        }
        let pixels = bytes_to_pixel_buffer(&canvas, source_pixel_type, out_samples)?;
        planes.push(ImagePlane {
            c: *c,
            z: *z,
            t: 0,
            width: chosen.width,
            height: chosen.height,
            samples_per_pixel: spp as u16,
            source_pixel_type,
            effective_bit_depth: source_pixel_type.default_effective_bit_depth(),
            pixels,
            label: Some(if plane_groups.len() == 1 {
                format!("VSI ETS Level {}", chosen.level)
            } else {
                format!("VSI ETS L{} C{} Z{}", chosen.level, c, z)
            }),
        });
    }

    let size_z = max_z + 1;
    let total_c = if spp > 1 { spp } else { (max_c + 1).max(1) };
    if total_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let channels = (0..total_c)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("VSI:Channel:{i}"),
            name: if spp >= 3 {
                match i {
                    0 => "Red".to_string(),
                    1 => "Green".to_string(),
                    2 => "Blue".to_string(),
                    _ => format!("Channel {i}"),
                }
            } else if total_c == 1 {
                "Gray".to_string()
            } else {
                format!("Channel {i}")
            },
            color_hex: if spp >= 3 {
                match i {
                    0 => Some("#FF0000".to_string()),
                    1 => Some("#00FF00".to_string()),
                    2 => Some("#0000FF".to_string()),
                    _ => Some("#FFFFFF".to_string()),
                }
            } else {
                Some("#FFFFFF".to_string())
            },
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect();

    let calibration = PhysicalCalibration {
        size_x: hdr.pixel_size_x_um,
        size_y: hdr.pixel_size_y_um.or(hdr.pixel_size_x_um),
        size_z: None,
        unit: if hdr.pixel_size_x_um.is_some() {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s: None,
        source: if hdr.pixel_size_x_um.is_some() {
            "olympus_vsi_ets".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("vsi.container".to_string(), "ets".to_string());
    metadata.insert("vsi.ets_version".to_string(), hdr.version.to_string());
    metadata.insert(
        "vsi.ets_compression".to_string(),
        hdr.compression.to_string(),
    );
    metadata.insert("vsi.tile_count".to_string(), tiles.len().to_string());
    metadata.insert(
        "vsi.decoded_pyramid_level".to_string(),
        chosen.level.to_string(),
    );

    Ok(DecodedImage {
        format: DetectedFormat::OlympusVsi,
        name: name.to_string(),
        size_x: chosen.width,
        size_y: chosen.height,
        size_z,
        size_c: total_c,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth: source_pixel_type.default_effective_bit_depth(),
        calibration,
        channels,
        pyramid_levels,
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode a single tile from an Olympus `.vsi` TIFF IFD.
pub fn decode_vsi_tile(
    bytes: &[u8],
    ifd_index: usize,
    tile_index: usize,
) -> Result<ImagePlane, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd = doc.ifds.get(ifd_index).ok_or(CodecError::OutOfBounds)?;
    decode_ifd_tile(bytes, ifd, tile_index)
}

fn parse_vsi_xml_calibration(desc: &str) -> (Option<f64>, Option<f64>, BTreeMap<String, String>) {
    let mut sx = None;
    let mut sy = None;
    let mut kv = BTreeMap::new();
    let trimmed = desc.trim_start();
    if !trimmed.starts_with('<') || trimmed.starts_with("<OME-metadata") {
        return (sx, sy, kv);
    }
    let mut reader = Reader::from_str(trimmed);
    reader.config_mut().trim_text(true);
    reader.config_mut().check_end_names = false;
    let mut stack = Vec::new();
    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_string();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_ascii_lowercase();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        if k == "pixelsizex" || k == "pixelsizexum" || k == "mpp" {
                            if let Ok(num) = v.parse::<f64>() {
                                if num.is_finite() && num > 0.0 {
                                    sx = Some(num);
                                }
                            }
                        } else if k == "pixelsizey" || k == "pixelsizeyum" {
                            if let Ok(num) = v.parse::<f64>() {
                                if num.is_finite() && num > 0.0 {
                                    sy = Some(num);
                                }
                            }
                        } else if k == "magnification" || k == "objective" {
                            kv.insert(format!("vsi.{k}"), v.into_owned());
                        }
                    }
                }
                stack.push(local);
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if let Some(cur) = stack.last() {
                    match cur.to_ascii_lowercase().as_str() {
                        "pixelsizex" | "pixelsizexum" | "mpp" => {
                            if let Ok(num) = txt.parse::<f64>() {
                                if num.is_finite() && num > 0.0 {
                                    sx = Some(num);
                                }
                            }
                        }
                        "pixelsizey" | "pixelsizeyum" => {
                            if let Ok(num) = txt.parse::<f64>() {
                                if num.is_finite() && num > 0.0 {
                                    sy = Some(num);
                                }
                            }
                        }
                        "magnification" | "objective" | "scanner" => {
                            kv.insert(format!("vsi.{}", cur.to_ascii_lowercase()), txt);
                        }
                        _ => {}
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
    (sx, sy.or(sx), kv)
}

/// Decode an Olympus/Evident `.vsi` virtual slide container (TIFF/BigTIFF pyramid or ETS stream).
pub fn decode_vsi(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() >= 4 && &bytes[0..4] == ETS_SIS_MAGIC {
        return decode_ets_container(bytes, name);
    }
    if !has_tiff_magic(bytes) {
        return Err(CodecError::InvalidMagic);
    }

    let doc = TiffDocument::parse(bytes)?;
    let base = &doc.ifds[0];
    let desc0 = base
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default();
    let (xml_sx, xml_sy, xml_kv) = parse_vsi_xml_calibration(&desc0);

    // If IFD0 embeds an ETS tile stream via TAG_VSI_ETS_DATA, decode the ETS pyramid directly
    if let Some(ets_raw) = base.tag_raw_bytes(bytes, TAG_VSI_ETS_DATA) {
        if ets_raw.len() >= 64 && &ets_raw[0..4] == ETS_SIS_MAGIC {
            let mut decoded = decode_ets_container(ets_raw, name)?;
            if decoded.calibration.size_x.is_none() && xml_sx.is_some() {
                decoded.calibration.size_x = xml_sx;
                decoded.calibration.size_y = xml_sy;
                decoded.calibration.unit = "µm".to_string();
                decoded.calibration.source = "olympus_vsi_xml".to_string();
            }
            for (k, v) in xml_kv {
                decoded.metadata.insert(k, v);
            }
            return Ok(decoded);
        }
    }

    // Build TIFF/BigTIFF pyramid levels + associated images (macro/label/overview)
    let mut pyramid_levels = vec![PyramidLevelMeta {
        level: 0,
        width: base.width,
        height: base.height,
        tile_width: base.tile_width,
        tile_height: base.tile_height,
        ifd_index: Some(0),
    }];
    let mut associated = Vec::new();

    if let Some(subs) = doc.sub_ifds.get(&0) {
        for sub in subs {
            let level = pyramid_levels.len();
            pyramid_levels.push(PyramidLevelMeta {
                level,
                width: sub.width,
                height: sub.height,
                tile_width: sub.tile_width,
                tile_height: sub.tile_height,
                ifd_index: None,
            });
        }
    }

    for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
        let d = ifd
            .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if d.contains("label") {
            associated.push(format!("label({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if d.contains("macro") || d.contains("overview") {
            associated.push(format!("overview({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if ifd.width < base.width && ifd.height < base.height {
            let level = pyramid_levels.len();
            pyramid_levels.push(PyramidLevelMeta {
                level,
                width: ifd.width,
                height: ifd.height,
                tile_width: ifd.tile_width,
                tile_height: ifd.tile_height,
                ifd_index: Some(idx),
            });
        }
    }

    // Select highest-resolution IFD fitting within MAX_DECODED_IMAGE_BYTES
    let chosen_ifd_idx = pyramid_levels
        .iter()
        .filter_map(|pl| pl.ifd_index.map(|i| (pl.level, i)))
        .find(|&(_, idx)| {
            doc.ifds
                .get(idx)
                .and_then(estimate_ifd_decoded_bytes)
                .is_some_and(|b| b <= MAX_DECODED_IMAGE_BYTES)
        })
        .map(|(_, i)| i)
        .ok_or(CodecError::OutOfBounds)?;

    let chosen_ifd = &doc.ifds[chosen_ifd_idx];
    let plane = match decode_ifd_plane(bytes, chosen_ifd, 0, 0, 0, Some("VSI Level 0".to_string()))
    {
        Ok(p) => p,
        Err(CodecError::UnsupportedCompression(_)) => {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::OlympusVsi,
                recommendation: bridge_recommendation_for(DetectedFormat::OlympusVsi),
            });
        }
        Err(e) => return Err(e),
    };

    let mut calibration = if xml_sx.is_some() || xml_sy.is_some() {
        PhysicalCalibration {
            size_x: xml_sx,
            size_y: xml_sy,
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "olympus_vsi_xml".to_string(),
        }
    } else {
        base.calibration_from_resolution(bytes)
    };
    if chosen_ifd.width != base.width && chosen_ifd.width > 0 {
        if let Some(sx) = calibration.size_x {
            calibration.size_x = Some(sx * (f64::from(base.width) / f64::from(chosen_ifd.width)));
        }
    }
    if chosen_ifd.height != base.height && chosen_ifd.height > 0 {
        if let Some(sy) = calibration.size_y {
            calibration.size_y = Some(sy * (f64::from(base.height) / f64::from(chosen_ifd.height)));
        }
    }

    let spp = usize::from(plane.samples_per_pixel);
    let channels = (0..spp)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("VSI:Channel:{i}"),
            name: match (spp, i) {
                (1, 0) => "Gray".to_string(),
                (_, 0) => "Red".to_string(),
                (_, 1) => "Green".to_string(),
                (_, 2) => "Blue".to_string(),
                _ => format!("Channel {i}"),
            },
            color_hex: match (spp, i) {
                (_, 0) if spp >= 3 => Some("#FF0000".to_string()),
                (_, 1) if spp >= 3 => Some("#00FF00".to_string()),
                (_, 2) if spp >= 3 => Some("#0000FF".to_string()),
                _ => Some("#FFFFFF".to_string()),
            },
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect();

    let mut metadata = xml_kv;
    metadata.insert("vsi.container".to_string(), "tiff_pyramid".to_string());
    metadata.insert("vsi.ifd_count".to_string(), doc.ifds.len().to_string());
    metadata.insert(
        "vsi.decoded_ifd_index".to_string(),
        chosen_ifd_idx.to_string(),
    );
    if let Some(sw) = base.tag_ascii(bytes, TAG_SOFTWARE) {
        metadata.insert("software".to_string(), sw);
    }
    if !associated.is_empty() {
        metadata.insert("vsi.associated_images".to_string(), associated.join("; "));
    }

    Ok(DecodedImage {
        format: DetectedFormat::OlympusVsi,
        name: name.to_string(),
        size_x: chosen_ifd.width,
        size_y: chosen_ifd.height,
        size_z: 1,
        size_c: spp,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: plane.source_pixel_type,
        effective_bit_depth: plane.effective_bit_depth,
        calibration,
        channels,
        pyramid_levels,
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Maximum size for loading an Olympus `.vsi` / companion `.ets` container from disk (2 GiB - 1).
#[cfg(not(target_arch = "wasm32"))]
const MAX_VSI_ETS_FILE_BYTES: usize = 2 * 1024 * 1024 * 1024 - 1;

/// Find companion `_{stem}_/stack*/frame_t*.ets` files adjacent to a `.vsi` file with strict
/// `symlink_metadata` + canonical parent-directory confinement.
#[cfg(not(target_arch = "wasm32"))]
fn find_vsi_companion_ets(
    vsi_path: &std::path::Path,
) -> Result<Option<std::path::PathBuf>, CodecError> {
    let Some(stem) = vsi_path.file_stem().and_then(|s| s.to_str()) else {
        return Ok(None);
    };
    if stem.is_empty() || stem.contains('/') || stem.contains('\\') || stem.contains('\0') {
        return Ok(None);
    }
    let parent = vsi_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| std::path::Path::new("."));
    let parent_canon = std::fs::canonicalize(parent)?;
    let comp_dir = parent.join(format!("_{stem}_"));
    let comp_lmeta = match std::fs::symlink_metadata(&comp_dir) {
        Ok(m) => m,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(err) => return Err(err.into()),
    };
    if comp_lmeta.file_type().is_symlink() {
        return Err(CodecError::MalformedHeader(format!(
            "SYMLINK_REFUSED: Olympus .vsi companion directory cannot be a symlink: {}",
            comp_dir.display()
        )));
    }
    if !comp_lmeta.file_type().is_dir() {
        return Ok(None);
    }
    let comp_canon = std::fs::canonicalize(&comp_dir)?;
    if !comp_canon.starts_with(&parent_canon) {
        return Err(CodecError::MalformedHeader(
            "Olympus .vsi companion directory escapes slide parent directory".to_string(),
        ));
    }

    let mut stack_dirs: Vec<(u64, String, std::path::PathBuf)> = Vec::new();
    for entry in std::fs::read_dir(&comp_canon)? {
        let entry = entry?;
        let fname = entry.file_name();
        let Some(fname_str) = fname.to_str() else {
            continue;
        };
        let lower = fname_str.to_ascii_lowercase();
        if !lower.starts_with("stack") {
            continue;
        }
        let sub_path = entry.path();
        let sub_lmeta = std::fs::symlink_metadata(&sub_path)?;
        if sub_lmeta.file_type().is_symlink() {
            return Err(CodecError::MalformedHeader(format!(
                "SYMLINK_REFUSED: Olympus .vsi stack directory cannot be a symlink: {}",
                sub_path.display()
            )));
        }
        if !sub_lmeta.file_type().is_dir() {
            continue;
        }
        let sub_canon = std::fs::canonicalize(&sub_path)?;
        if !sub_canon.starts_with(&comp_canon) {
            return Err(CodecError::MalformedHeader(
                "Olympus .vsi stack directory escapes companion directory".to_string(),
            ));
        }
        let num = lower
            .strip_prefix("stack")
            .and_then(|s| s.parse::<u64>().ok())
            .unwrap_or(u64::MAX);
        stack_dirs.push((num, lower, sub_canon));
    }
    stack_dirs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let mut candidates: Vec<(u64, u64, std::path::PathBuf)> = Vec::new();
    for (stack_num, _, stack_dir) in stack_dirs {
        let mut ets_files: Vec<(String, std::path::PathBuf)> = Vec::new();
        for entry in std::fs::read_dir(&stack_dir)? {
            let entry = entry?;
            let fname = entry.file_name();
            let Some(fname_str) = fname.to_str() else {
                continue;
            };
            let lower = fname_str.to_ascii_lowercase();
            if !(lower.starts_with("frame_t") && lower.ends_with(".ets")) {
                continue;
            }
            let fpath = entry.path();
            let flmeta = std::fs::symlink_metadata(&fpath)?;
            if flmeta.file_type().is_symlink() {
                return Err(CodecError::MalformedHeader(format!(
                    "SYMLINK_REFUSED: Olympus .vsi ETS file cannot be a symlink: {}",
                    fpath.display()
                )));
            }
            if !flmeta.file_type().is_file() {
                continue;
            }
            let fcanon = std::fs::canonicalize(&fpath)?;
            if !fcanon.starts_with(&stack_dir) {
                return Err(CodecError::MalformedHeader(
                    "Olympus .vsi ETS file escapes stack directory".to_string(),
                ));
            }
            ets_files.push((lower, fcanon));
        }
        ets_files.sort_by(|a, b| a.0.cmp(&b.0));
        for (_, ets_path) in ets_files {
            // Score by tile area * chunk count from the SIS/ETS header so full-res image stacks
            // take priority over tiny overview/macro stacks if multiple exist.
            let score = peek_ets_resolution_score(&ets_path).unwrap_or(0);
            candidates.push((score, stack_num, ets_path));
        }
    }

    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    Ok(candidates.into_iter().next().map(|(_, _, p)| p))
}

#[cfg(not(target_arch = "wasm32"))]
fn peek_ets_resolution_score(ets_path: &std::path::Path) -> Option<u64> {
    use std::io::Read;
    let (mut file, _) = crate::ome::open_regular_file_no_follow(ets_path).ok()?;
    let mut head = [0u8; 512];
    let n = file.read(&mut head).ok()?;
    if n < 64 || &head[0..4] != ETS_SIS_MAGIC {
        return None;
    }
    let add_off = usize::try_from(le_u64(&head[..n], 16).ok()?).ok()?;
    let add_sz = usize::try_from(le_u32(&head[..n], 24).ok()?).ok()?;
    let n_chunks = u64::from(le_u32(&head[..n], 40).ok()?);
    let add_end = add_off.checked_add(add_sz)?;
    let add = head.get(add_off..add_end.min(n))?;
    if add.len() < 36 || &add[0..4] != ETS_HEADER_MAGIC {
        return None;
    }
    let tx = u64::from(le_u32(add, 28).ok()?);
    let ty = u64::from(le_u32(add, 32).ok()?);
    Some(tx.saturating_mul(ty).saturating_mul(n_chunks.max(1)))
}

/// Decode an Olympus/Evident `.vsi` or `.ets` file from disk, automatically loading its
/// companion `_{name}_/stack*/frame_t*.ets` full-resolution stack when present.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_vsi_path(path: &std::path::Path) -> Result<DecodedImage, CodecError> {
    let resolved = std::fs::canonicalize(path)?;
    let bytes = crate::ome::read_bounded_regular_file(&resolved, MAX_VSI_ETS_FILE_BYTES)?;
    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("slide.vsi");

    if bytes.len() >= 4 && &bytes[0..4] == ETS_SIS_MAGIC {
        return decode_ets_container(&bytes, name);
    }

    if let Some(ets_path) = find_vsi_companion_ets(&resolved)? {
        let ets_bytes = crate::ome::read_bounded_regular_file(&ets_path, MAX_VSI_ETS_FILE_BYTES)?;
        let mut decoded = decode_ets_container(&ets_bytes, name)?;
        if let Ok(rel) = ets_path.strip_prefix(
            resolved
                .parent()
                .unwrap_or_else(|| std::path::Path::new(".")),
        ) {
            decoded.metadata.insert(
                "vsi.companion_ets".to_string(),
                rel.to_string_lossy().into_owned(),
            );
        }
        if has_tiff_magic(&bytes) {
            if let Ok(doc) = TiffDocument::parse(&bytes) {
                if let Some(base) = doc.ifds.first() {
                    let desc0 = base
                        .tag_ascii(&bytes, TAG_IMAGE_DESCRIPTION)
                        .unwrap_or_default();
                    let (xml_sx, xml_sy, xml_kv) = parse_vsi_xml_calibration(&desc0);
                    if decoded.calibration.size_x.is_none() && xml_sx.is_some() {
                        decoded.calibration.size_x = xml_sx;
                        decoded.calibration.size_y = xml_sy;
                        decoded.calibration.unit = "µm".to_string();
                        decoded.calibration.source = "olympus_vsi_xml".to_string();
                    }
                    for (k, v) in xml_kv {
                        decoded.metadata.insert(k, v);
                    }
                    if let Some(sw) = base.tag_ascii(&bytes, TAG_SOFTWARE) {
                        decoded.metadata.insert("software".to_string(), sw);
                    }
                }
            }
        }
        return Ok(decoded);
    }

    decode_vsi(&bytes, name)
}

// ============================================================================
// 3. Olympus / Evident `.oib` (Clean-Room OLE2 / CFBF Compound Binary Parser)
// ============================================================================

#[derive(Debug, Clone)]
struct Ole2DirEntry {
    name: String,
    obj_type: u8, // 1 = storage, 2 = stream, 5 = root
    start_sector: u32,
    stream_size: usize,
}

#[derive(Debug)]
struct Ole2Container<'a> {
    bytes: &'a [u8],
    sector_size: usize,
    mini_sector_size: usize,
    mini_stream_cutoff: usize,
    fat: Vec<u32>,
    mini_fat: Vec<u32>,
    mini_stream: Vec<u8>,
    entries: Vec<Ole2DirEntry>,
}

impl<'a> Ole2Container<'a> {
    fn sector_slice(
        bytes: &'a [u8],
        sector_size: usize,
        sector_id: u32,
    ) -> Result<&'a [u8], CodecError> {
        let idx = usize::try_from(sector_id)
            .ok()
            .and_then(|s| s.checked_add(1))
            .ok_or(CodecError::OutOfBounds)?;
        let off = idx
            .checked_mul(sector_size)
            .ok_or(CodecError::OutOfBounds)?;
        let end = off
            .checked_add(sector_size)
            .ok_or(CodecError::OutOfBounds)?;
        bytes.get(off..end).ok_or(CodecError::OutOfBounds)
    }

    fn read_chain(
        bytes: &'a [u8],
        fat: &[u32],
        sector_size: usize,
        start_sector: u32,
        max_bytes: usize,
    ) -> Result<Vec<u8>, CodecError> {
        let mut out = Vec::new();
        let mut visited = HashSet::new();
        let mut cur = start_sector;

        while cur != OLE2_ENDOFCHAIN && cur != OLE2_FREESECT {
            if !visited.insert(cur) {
                return Err(CodecError::MalformedHeader(
                    "Cycle detected in OLE2 FAT sector chain".to_string(),
                ));
            }
            let slice = Self::sector_slice(bytes, sector_size, cur)?;
            if out.len().saturating_add(slice.len()) > max_bytes {
                let remain = max_bytes.saturating_sub(out.len());
                out.extend_from_slice(&slice[..remain]);
                break;
            }
            out.extend_from_slice(slice);
            let Some(&next) = fat.get(cur as usize) else {
                break;
            };
            cur = next;
        }
        Ok(out)
    }

    fn parse(bytes: &'a [u8]) -> Result<Self, CodecError> {
        if bytes.len() < 512 || bytes[0..8] != OLE2_MAGIC {
            return Err(CodecError::InvalidMagic);
        }
        let major_ver = le_u16(bytes, 0x1A)?;
        let byte_order = le_u16(bytes, 0x1C)?;
        if byte_order != 0xFFFE {
            return Err(CodecError::MalformedHeader(
                "Invalid OLE2 byte order marker".to_string(),
            ));
        }
        let sector_shift = le_u16(bytes, 0x1E)?;
        let mini_shift = le_u16(bytes, 0x20)?;
        if !matches!(sector_shift, 9 | 12) || mini_shift > sector_shift || mini_shift < 4 {
            return Err(CodecError::MalformedHeader(format!(
                "Invalid OLE2 sector shift ({sector_shift}/{mini_shift})"
            )));
        }
        let sector_size = 1usize << sector_shift;
        let mini_sector_size = 1usize << mini_shift;
        if bytes.len() < sector_size {
            return Err(CodecError::OutOfBounds);
        }

        let num_fat_sectors =
            usize::try_from(le_u32(bytes, 0x2C)?).map_err(|_| CodecError::OutOfBounds)?;
        let first_dir_sector = le_u32(bytes, 0x30)?;
        let mini_stream_cutoff =
            usize::try_from(le_u32(bytes, 0x38)?).map_err(|_| CodecError::OutOfBounds)?;
        let first_minifat_sector = le_u32(bytes, 0x3C)?;
        let num_minifat_sectors =
            usize::try_from(le_u32(bytes, 0x40)?).map_err(|_| CodecError::OutOfBounds)?;
        let first_difat_sector = le_u32(bytes, 0x44)?;
        let num_difat_sectors =
            usize::try_from(le_u32(bytes, 0x48)?).map_err(|_| CodecError::OutOfBounds)?;

        if num_fat_sectors > OLE2_MAX_SECTORS || num_difat_sectors > OLE2_MAX_SECTORS {
            return Err(CodecError::OutOfBounds);
        }

        // Gather unique FAT sector IDs from the 109 inline DIFAT slots + optional DIFAT chain
        let mut fat_sector_ids = Vec::new();
        let mut fat_sector_seen = HashSet::new();
        for i in 0..109 {
            let sid = le_u32(bytes, 0x4C + i * 4)?;
            if sid != OLE2_FREESECT && sid != OLE2_ENDOFCHAIN && fat_sector_seen.insert(sid) {
                fat_sector_ids.push(sid);
            }
        }
        let entries_per_sector = sector_size / 4;
        let max_fat_sectors = OLE2_MAX_SECTORS / entries_per_sector.max(1);
        let mut difat_cur = first_difat_sector;
        let mut difat_visited = HashSet::new();
        let mut difat_steps = 0usize;
        while difat_cur != OLE2_ENDOFCHAIN
            && difat_cur != OLE2_FREESECT
            && difat_steps < num_difat_sectors
            && fat_sector_ids.len() < max_fat_sectors
        {
            if !difat_visited.insert(difat_cur) {
                return Err(CodecError::MalformedHeader(
                    "Cycle detected in OLE2 DIFAT chain".to_string(),
                ));
            }
            let sec = Self::sector_slice(bytes, sector_size, difat_cur)?;
            for i in 0..(entries_per_sector - 1) {
                let sid = le_u32(sec, i * 4)?;
                if sid != OLE2_FREESECT && sid != OLE2_ENDOFCHAIN && fat_sector_seen.insert(sid) {
                    fat_sector_ids.push(sid);
                    if fat_sector_ids.len() >= max_fat_sectors {
                        break;
                    }
                }
            }
            difat_cur = le_u32(sec, (entries_per_sector - 1) * 4)?;
            difat_steps += 1;
        }
        if num_fat_sectors > 0 && fat_sector_ids.len() > num_fat_sectors {
            fat_sector_ids.truncate(num_fat_sectors);
        }

        // Build FAT table with bounded capacity
        let fat_cap = fat_sector_ids
            .len()
            .checked_mul(entries_per_sector)
            .ok_or(CodecError::OutOfBounds)?;
        if fat_cap > OLE2_MAX_SECTORS {
            return Err(CodecError::OutOfBounds);
        }
        let mut fat = Vec::with_capacity(fat_cap);
        for &sid in &fat_sector_ids {
            let sec = Self::sector_slice(bytes, sector_size, sid)?;
            for i in 0..entries_per_sector {
                fat.push(le_u32(sec, i * 4)?);
            }
            if fat.len() > OLE2_MAX_SECTORS {
                return Err(CodecError::OutOfBounds);
            }
        }

        // Read directory entries
        let max_dir_bytes = OLE2_MAX_DIR_ENTRIES * 128;
        let dir_raw = Self::read_chain(bytes, &fat, sector_size, first_dir_sector, max_dir_bytes)?;
        let mut entries = Vec::new();
        for chunk in dir_raw.chunks_exact(128).take(OLE2_MAX_DIR_ENTRIES) {
            let obj_type = chunk[0x42];
            if obj_type == 0 {
                continue;
            }
            let name_bytes_len = usize::from(le_u16(chunk, 0x40)?).min(64);
            let mut units = Vec::with_capacity(name_bytes_len / 2);
            for pair in chunk[0..name_bytes_len].chunks_exact(2) {
                let u = u16::from_le_bytes([pair[0], pair[1]]);
                if u == 0 {
                    break;
                }
                units.push(u);
            }
            let name = String::from_utf16_lossy(&units);
            let start_sector = le_u32(chunk, 0x74)?;
            let stream_size_u64 = if major_ver >= 4 {
                le_u64(chunk, 0x78)?
            } else {
                u64::from(le_u32(chunk, 0x78)?)
            };
            let stream_size = usize::try_from(stream_size_u64).unwrap_or(usize::MAX);
            entries.push(Ole2DirEntry {
                name,
                obj_type,
                start_sector,
                stream_size,
            });
        }

        // Build Mini-FAT & Mini-Stream from Root Entry (obj_type == 5)
        let mut mini_fat = Vec::new();
        if first_minifat_sector != OLE2_ENDOFCHAIN
            && first_minifat_sector != OLE2_FREESECT
            && num_minifat_sectors > 0
        {
            let mf_max = num_minifat_sectors
                .min(16_384)
                .checked_mul(sector_size)
                .ok_or(CodecError::OutOfBounds)?;
            let mf_raw = Self::read_chain(bytes, &fat, sector_size, first_minifat_sector, mf_max)?;
            for quad in mf_raw.chunks_exact(4) {
                mini_fat.push(u32::from_le_bytes([quad[0], quad[1], quad[2], quad[3]]));
            }
        }

        let mini_stream = if let Some(root) = entries.iter().find(|e| e.obj_type == 5) {
            if root.start_sector != OLE2_ENDOFCHAIN
                && root.start_sector != OLE2_FREESECT
                && root.stream_size > 0
            {
                let cap = root.stream_size.min(MAX_DECODED_IMAGE_BYTES);
                let mut raw = Self::read_chain(bytes, &fat, sector_size, root.start_sector, cap)?;
                raw.truncate(cap);
                raw
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };

        // Sanity check unused constants
        let _ = (OLE2_FATSECT, OLE2_DIFSECT);

        Ok(Self {
            bytes,
            sector_size,
            mini_sector_size,
            mini_stream_cutoff,
            fat,
            mini_fat,
            mini_stream,
            entries,
        })
    }

    fn read_stream(&self, entry: &Ole2DirEntry) -> Result<Vec<u8>, CodecError> {
        if entry.stream_size > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        if entry.stream_size == 0
            || entry.start_sector == OLE2_ENDOFCHAIN
            || entry.start_sector == OLE2_FREESECT
        {
            return Ok(Vec::new());
        }

        if entry.stream_size < self.mini_stream_cutoff
            && !self.mini_stream.is_empty()
            && !self.mini_fat.is_empty()
        {
            let mut out = Vec::with_capacity(entry.stream_size.min(self.mini_stream.len()));
            let mut visited = HashSet::new();
            let mut cur = entry.start_sector;
            while cur != OLE2_ENDOFCHAIN && cur != OLE2_FREESECT && out.len() < entry.stream_size {
                if !visited.insert(cur) {
                    return Err(CodecError::MalformedHeader(
                        "Cycle detected in OLE2 Mini-FAT chain".to_string(),
                    ));
                }
                let off = (cur as usize)
                    .checked_mul(self.mini_sector_size)
                    .ok_or(CodecError::OutOfBounds)?;
                if off >= self.mini_stream.len() {
                    return Err(CodecError::OutOfBounds);
                }
                let end = off
                    .checked_add(self.mini_sector_size)
                    .ok_or(CodecError::OutOfBounds)?
                    .min(self.mini_stream.len());
                let chunk = &self.mini_stream[off..end];
                let take = (entry.stream_size - out.len()).min(chunk.len());
                out.extend_from_slice(&chunk[..take]);
                let Some(&next) = self.mini_fat.get(cur as usize) else {
                    break;
                };
                cur = next;
            }
            return Ok(out);
        }

        let mut raw = Self::read_chain(
            self.bytes,
            &self.fat,
            self.sector_size,
            entry.start_sector,
            entry.stream_size,
        )?;
        raw.truncate(entry.stream_size);
        Ok(raw)
    }
}

fn decode_ole2_text(raw: &[u8]) -> String {
    if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
        let mut units = Vec::with_capacity((raw.len() - 2) / 2);
        for pair in raw[2..].chunks_exact(2) {
            let u = u16::from_le_bytes([pair[0], pair[1]]);
            if u != 0 {
                units.push(u);
            }
        }
        return String::from_utf16_lossy(&units);
    }
    // Heuristic: UTF-16LE without BOM (alternating NUL high bytes for ASCII INI text)
    if raw.len() >= 8 && raw.len() % 2 == 0 {
        let sample = raw.len().min(64);
        let odd_zeros = raw[..sample]
            .iter()
            .skip(1)
            .step_by(2)
            .filter(|&&b| b == 0)
            .count();
        if odd_zeros * 4 >= sample {
            let mut units = Vec::with_capacity(raw.len() / 2);
            for pair in raw.chunks_exact(2) {
                let u = u16::from_le_bytes([pair[0], pair[1]]);
                if u != 0 {
                    units.push(u);
                }
            }
            return String::from_utf16_lossy(&units);
        }
    }
    String::from_utf8_lossy(raw).into_owned()
}

fn parse_ini_sections(text: &str) -> BTreeMap<String, BTreeMap<String, String>> {
    let mut sections: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut current = String::new();
    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') && line.len() >= 2 {
            current = line[1..line.len() - 1].trim().to_string();
        } else if let Some((k, v)) = line.split_once('=') {
            let key = k.trim().to_string();
            let val = v.trim().trim_matches('"').to_string();
            sections
                .entry(current.clone())
                .or_default()
                .insert(key, val);
        }
    }
    sections
}

fn oib_unit_to_um(val: f64, unit: &str) -> Option<f64> {
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let factor = match unit.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => 1_000_000.0,
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => 10_000.0,
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => 1_000.0,
        "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" | "micrometre"
        | "micrometres" => 1.0,
        "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => 0.001,
        _ => return None,
    };
    let um = val * factor;
    (um.is_finite() && um > 0.0).then_some(um)
}

fn oib_unit_to_s(val: f64, unit: &str) -> Option<f64> {
    if !val.is_finite() || val <= 0.0 {
        return None;
    }
    let factor = match unit.trim().to_ascii_lowercase().as_str() {
        "s" | "sec" | "second" | "seconds" => 1.0,
        "ms" | "msec" | "millisecond" | "milliseconds" => 0.001,
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => 1e-6,
        "ns" | "nanosecond" | "nanoseconds" => 1e-9,
        "min" | "minute" | "minutes" => 60.0,
        "h" | "hr" | "hour" | "hours" => 3_600.0,
        _ => return None,
    };
    let secs = val * factor;
    (secs.is_finite() && secs > 0.0).then_some(secs)
}

fn parse_oib_czt_from_name(logical_name: &str) -> (Option<usize>, Option<usize>, Option<usize>) {
    let upper = logical_name.to_ascii_uppercase();
    let extract = |marker: char| -> Option<usize> {
        let bytes = upper.as_bytes();
        for i in 0..bytes.len() {
            if bytes[i] == marker as u8 {
                let start = i + 1;
                let mut end = start;
                while end < bytes.len() && bytes[end].is_ascii_digit() {
                    end += 1;
                }
                if end > start {
                    if let Ok(n) = upper[start..end].parse::<usize>() {
                        // Olympus OIF filenames are 1-indexed (C001, Z001, T001)
                        return Some(n.saturating_sub(1));
                    }
                }
            }
        }
        None
    };
    (extract('C'), extract('Z'), extract('T'))
}

/// Decode an Olympus/Evident FluoView `.oib` OLE2/CFBF compound binary container.
pub fn decode_oib(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let ole = Ole2Container::parse(bytes)?;

    // 1. Parse `OibInfo.txt` mapping OLE2 stream names -> logical OIF filenames
    let mut logical_names: BTreeMap<String, String> = BTreeMap::new();
    for entry in &ole.entries {
        if entry.obj_type == 2 && entry.name.eq_ignore_ascii_case("OibInfo.txt") {
            if let Ok(raw) = ole.read_stream(entry) {
                let text = decode_ole2_text(&raw);
                let sections = parse_ini_sections(&text);
                for map in sections.values() {
                    for (k, v) in map {
                        logical_names.insert(k.clone(), v.clone());
                    }
                }
            }
        }
    }

    // 2. Parse `.oif` metadata INI streams and collect `.tif` plane streams
    let mut size_x_um: Option<f64> = None;
    let mut size_y_um: Option<f64> = None;
    let mut size_z_um: Option<f64> = None;
    let mut time_increment_s: Option<f64> = None;
    let mut oif_bit_depth: Option<u8> = None;
    let mut channels_map: BTreeMap<usize, ChannelMeta> = BTreeMap::new();
    let mut metadata = BTreeMap::new();

    let mut tiff_streams: Vec<(String, Vec<u8>)> = Vec::new();
    let mut total_ole_bytes = 0usize;

    for entry in &ole.entries {
        if entry.obj_type != 2 {
            continue;
        }
        let logical = logical_names
            .get(&entry.name)
            .cloned()
            .unwrap_or_else(|| entry.name.clone());
        let logical_l = logical.to_ascii_lowercase();

        if logical_l.ends_with(".oif") {
            let remaining = MAX_DECODED_IMAGE_BYTES.saturating_sub(total_ole_bytes);
            if entry.stream_size > remaining {
                return Err(CodecError::OutOfBounds);
            }
            if let Ok(raw) = ole.read_stream(entry) {
                total_ole_bytes = total_ole_bytes
                    .checked_add(raw.len())
                    .ok_or(CodecError::OutOfBounds)?;
                if total_ole_bytes > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let text = decode_ole2_text(&raw);
                let sections = parse_ini_sections(&text);
                for (sec_name, kv) in &sections {
                    if sec_name.starts_with("Axis ") && sec_name.contains("Parameters Common") {
                        let code = kv.get("AxisCode").map(String::as_str).unwrap_or("");
                        let max_sz = kv.get("MaxSize").and_then(|s| s.parse::<usize>().ok());
                        let start_p = kv.get("StartPosition").and_then(|s| s.parse::<f64>().ok());
                        let end_p = kv.get("EndPosition").and_then(|s| s.parse::<f64>().ok());
                        let unit = kv.get("UnitName").map(String::as_str).unwrap_or("");
                        if let (Some(n), Some(s0), Some(s1)) = (max_sz, start_p, end_p) {
                            let span = (s1 - s0).abs();
                            let step = if n > 1 { span / ((n - 1) as f64) } else { span };
                            if step.is_finite() && step > 0.0 {
                                match code {
                                    "X" => {
                                        if let Some(um) = oib_unit_to_um(step, unit) {
                                            size_x_um = Some(um);
                                        }
                                    }
                                    "Y" => {
                                        if let Some(um) = oib_unit_to_um(step, unit) {
                                            size_y_um = Some(um);
                                        }
                                    }
                                    "Z" => {
                                        if let Some(um) = oib_unit_to_um(step, unit) {
                                            size_z_um = Some(um);
                                        }
                                    }
                                    "T" => {
                                        if let Some(s) = oib_unit_to_s(step, unit) {
                                            time_increment_s = Some(s);
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    } else if sec_name == "Reference Image Parameter" {
                        if let Some(d) = kv.get("ImageDepth").and_then(|s| s.parse::<u8>().ok()) {
                            oif_bit_depth = Some(d);
                        }
                        if size_x_um.is_none() {
                            if let (Some(w), Some(u)) = (
                                kv.get("WidthConvertValue")
                                    .and_then(|s| s.parse::<f64>().ok())
                                    .filter(|&v| v.is_finite() && v > 0.0),
                                kv.get("WidthUnit").map(String::as_str),
                            ) {
                                size_x_um = oib_unit_to_um(w, u);
                            }
                        }
                        if size_y_um.is_none() {
                            if let (Some(h), Some(u)) = (
                                kv.get("HeightConvertValue")
                                    .and_then(|s| s.parse::<f64>().ok())
                                    .filter(|&v| v.is_finite() && v > 0.0),
                                kv.get("HeightUnit").map(String::as_str),
                            ) {
                                size_y_um = oib_unit_to_um(h, u);
                            }
                        }
                    } else if sec_name.starts_with("Channel ") && sec_name.contains("Parameters") {
                        let ch_idx = sec_name
                            .split_whitespace()
                            .nth(1)
                            .and_then(|s| s.parse::<usize>().ok())
                            .map(|n| n.saturating_sub(1))
                            .unwrap_or(channels_map.len());
                        if ch_idx < MAX_CHANNELS {
                            channels_map.insert(
                                ch_idx,
                                ChannelMeta {
                                    index: ch_idx,
                                    id: format!("OIB:Channel:{ch_idx}"),
                                    name: kv
                                        .get("ChannelName")
                                        .or_else(|| kv.get("DyeName"))
                                        .cloned()
                                        .unwrap_or_else(|| format!("Channel {ch_idx}")),
                                    color_hex: None,
                                    excitation_nm: kv
                                        .get("ExcitationWavelength")
                                        .and_then(|s| s.parse::<f64>().ok()),
                                    emission_nm: kv
                                        .get("EmissionWavelength")
                                        .and_then(|s| s.parse::<f64>().ok()),
                                    fluorophore: kv.get("DyeName").cloned(),
                                    exposure_ms: None,
                                    display_min: None,
                                    display_max: None,
                                },
                            );
                        }
                    } else if sec_name == "Acquisition Parameters Common" {
                        for k in ["ObjectiveLens", "Microscope", "ScanMode"] {
                            if let Some(v) = kv.get(k) {
                                metadata.insert(format!("oib.{k}"), v.clone());
                            }
                        }
                    }
                }
            }
        } else if logical_l.ends_with(".tif") || logical_l.ends_with(".tiff") {
            if tiff_streams.len() >= MAX_PLANES {
                return Err(CodecError::OutOfBounds);
            }
            let remaining = MAX_DECODED_IMAGE_BYTES.saturating_sub(total_ole_bytes);
            if entry.stream_size > remaining {
                return Err(CodecError::OutOfBounds);
            }
            let raw = ole.read_stream(entry)?;
            total_ole_bytes = total_ole_bytes
                .checked_add(raw.len())
                .ok_or(CodecError::OutOfBounds)?;
            if total_ole_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            if has_tiff_magic(&raw) {
                tiff_streams.push((logical, raw));
            }
        } else if !logical_l.ends_with(".txt")
            && !logical_l.ends_with(".pty")
            && !logical_l.ends_with(".lut")
        {
            // Fallback: detect unlabeled embedded TIFF stream by magic bytes
            let remaining = MAX_DECODED_IMAGE_BYTES.saturating_sub(total_ole_bytes);
            if entry.stream_size >= 16 && entry.stream_size <= remaining {
                if tiff_streams.len() >= MAX_PLANES {
                    return Err(CodecError::OutOfBounds);
                }
                if let Ok(raw) = ole.read_stream(entry) {
                    total_ole_bytes = total_ole_bytes
                        .checked_add(raw.len())
                        .ok_or(CodecError::OutOfBounds)?;
                    if total_ole_bytes > MAX_DECODED_IMAGE_BYTES {
                        return Err(CodecError::OutOfBounds);
                    }
                    if has_tiff_magic(&raw) {
                        tiff_streams.push((logical, raw));
                    }
                }
            }
        }
    }

    if tiff_streams.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::OlympusOib,
            recommendation: bridge_recommendation_for(DetectedFormat::OlympusOib),
        });
    }

    // Sort deterministically by (t, z, c, logical_name)
    tiff_streams.sort_by(|(a, _), (b, _)| {
        let (ca, za, ta) = parse_oib_czt_from_name(a);
        let (cb, zb, tb) = parse_oib_czt_from_name(b);
        (
            ta.unwrap_or(0),
            za.unwrap_or(0),
            ca.unwrap_or(0),
            a.as_str(),
        )
            .cmp(&(
                tb.unwrap_or(0),
                zb.unwrap_or(0),
                cb.unwrap_or(0),
                b.as_str(),
            ))
    });

    if tiff_streams.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(tiff_streams.len());
    let mut cumulative_bytes = 0usize;
    let mut size_x = 0u32;
    let mut size_y = 0u32;
    let mut max_c = 0usize;
    let mut max_z = 0usize;
    let mut max_t = 0usize;

    for (idx, (logical, raw_tif)) in tiff_streams.iter().enumerate() {
        let doc = TiffDocument::parse(raw_tif)?;
        let ifd0 = &doc.ifds[0];
        let (c_opt, z_opt, t_opt) = parse_oib_czt_from_name(logical);
        let c = c_opt.unwrap_or(idx);
        let z = z_opt.unwrap_or(0);
        let t = t_opt.unwrap_or(0);
        if c >= MAX_CHANNELS || z >= MAX_PLANES || t >= MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }

        let est = estimate_ifd_decoded_bytes(ifd0).ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes
            .checked_add(est)
            .is_none_or(|tot| tot > MAX_DECODED_IMAGE_BYTES)
        {
            return Err(CodecError::OutOfBounds);
        }

        let mut plane = match decode_ifd_plane(raw_tif, ifd0, c, z, t, Some(logical.clone())) {
            Ok(p) => p,
            Err(CodecError::UnsupportedCompression(_)) => {
                return Err(CodecError::ExternalBridgeRequired {
                    format: DetectedFormat::OlympusOib,
                    recommendation: bridge_recommendation_for(DetectedFormat::OlympusOib),
                });
            }
            Err(e) => return Err(e),
        };
        if oif_bit_depth == Some(12) && plane.source_pixel_type == PixelType::U16 {
            plane.source_pixel_type = PixelType::U12;
            plane.effective_bit_depth = 12;
        }
        cumulative_bytes = cumulative_bytes
            .checked_add(plane.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        size_x = size_x.max(plane.width);
        size_y = size_y.max(plane.height);
        max_c = max_c.max(c);
        max_z = max_z.max(z);
        max_t = max_t.max(t);
        planes.push(plane);
    }

    let size_c = (max_c + 1).max(channels_map.len()).min(MAX_CHANNELS);
    let size_z = max_z + 1;
    let size_t = max_t + 1;

    let channels = (0..size_c)
        .map(|i| {
            channels_map.remove(&i).unwrap_or_else(|| ChannelMeta {
                index: i,
                id: format!("OIB:Channel:{i}"),
                name: format!("Channel {i}"),
                color_hex: None,
                excitation_nm: None,
                emission_nm: None,
                fluorophore: None,
                exposure_ms: None,
                display_min: None,
                display_max: None,
            })
        })
        .collect();

    let is_calibrated = size_x_um.is_some() || size_y_um.is_some() || size_z_um.is_some();
    let calibration = PhysicalCalibration {
        size_x: size_x_um,
        size_y: size_y_um.or(size_x_um),
        size_z: size_z_um,
        unit: if is_calibrated {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s,
        source: if is_calibrated {
            "olympus_oib_oif".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let first_plane = &planes[0];
    metadata.insert(
        "oib.ole2_stream_count".to_string(),
        ole.entries
            .iter()
            .filter(|e| e.obj_type == 2)
            .count()
            .to_string(),
    );
    metadata.insert("oib.tiff_plane_count".to_string(), planes.len().to_string());

    Ok(DecodedImage {
        format: DetectedFormat::OlympusOib,
        name: name.to_string(),
        size_x,
        size_y,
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
