use crate::bridge::bridge_recommendation_for;
use crate::error::CodecError;
use crate::tiff_io::{
    decode_jpeg_chunk_bounded, decode_lzw_bounded, decode_zstd_bounded, MAX_CHANNELS,
    MAX_DECODED_IMAGE_BYTES, MAX_PLANES,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use std::collections::{BTreeMap, BTreeSet};

pub const CZI_COMPRESSION_UNCOMPRESSED: i32 = 0;
pub const CZI_COMPRESSION_JPEG: i32 = 1;
pub const CZI_COMPRESSION_LZW: i32 = 2;
pub const CZI_COMPRESSION_JPEGXR: i32 = 4;
pub const CZI_COMPRESSION_ZSTD0: i32 = 5;
pub const CZI_COMPRESSION_ZSTD1: i32 = 6;

pub const CZI_PIXEL_GRAY8: i32 = 0;
pub const CZI_PIXEL_GRAY16: i32 = 1;
pub const CZI_PIXEL_GRAY32FLOAT: i32 = 2;
pub const CZI_PIXEL_BGR24: i32 = 3;
pub const CZI_PIXEL_BGR48: i32 = 4;
pub const CZI_PIXEL_BGR96FLOAT: i32 = 8;

#[derive(Debug, Clone)]
struct CziDimEntry {
    name: String,
    start: i32,
    size: i32,
    stored_size: i32,
}

#[derive(Debug, Clone)]
struct CziDirEntry {
    pixel_type: i32,
    file_position: u64,
    compression: i32,
    dims: Vec<CziDimEntry>,
}

#[derive(Debug, Default)]
struct CziXmlMeta {
    calibration: PhysicalCalibration,
    channels: Vec<ChannelMeta>,
    kv: BTreeMap<String, String>,
}

fn le_i32(bytes: &[u8], off: usize) -> Result<i32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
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

fn read_segment_header(bytes: &[u8], offset: usize) -> Result<(String, u64, u64), CodecError> {
    let end = offset.checked_add(32).ok_or(CodecError::OutOfBounds)?;
    let hdr = bytes.get(offset..end).ok_or(CodecError::OutOfBounds)?;
    let id_slice = match hdr[0..16].iter().position(|&b| b == 0) {
        Some(n) => &hdr[0..n],
        None => &hdr[0..16],
    };
    let id = String::from_utf8_lossy(id_slice).into_owned();
    let allocated = le_u64(hdr, 16)?;
    let used = le_u64(hdr, 24)?;
    Ok((id, allocated, used))
}

fn parse_directory_entry(bytes: &[u8], offset: usize) -> Result<(CziDirEntry, usize), CodecError> {
    let hdr_end = offset.checked_add(32).ok_or(CodecError::OutOfBounds)?;
    let header = bytes.get(offset..hdr_end).ok_or(CodecError::OutOfBounds)?;
    if &header[0..2] != b"DV" {
        return Err(CodecError::MalformedHeader(
            "Invalid CZI DirectoryEntryDV schema".to_string(),
        ));
    }
    let pixel_type = le_i32(header, 2)?;
    let file_position = le_u64(header, 6)?;
    let compression = le_i32(header, 18)?;
    let dim_count = usize::try_from(le_u32(header, 28)?).map_err(|_| CodecError::OutOfBounds)?;

    let dims_bytes = dim_count.checked_mul(20).ok_or(CodecError::OutOfBounds)?;
    let entry_end = hdr_end
        .checked_add(dims_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if entry_end > bytes.len() {
        return Err(CodecError::OutOfBounds);
    }

    let mut pos = hdr_end;
    let mut dims = Vec::with_capacity(dim_count);
    for _ in 0..dim_count {
        let d = bytes.get(pos..pos + 20).ok_or(CodecError::OutOfBounds)?;
        let n_end = d[0..4].iter().position(|&b| b == 0).unwrap_or(4);
        let name = String::from_utf8_lossy(&d[0..n_end]).into_owned();
        let start = le_i32(d, 4)?;
        let size = le_i32(d, 8)?;
        let stored_size = le_i32(d, 16)?;
        dims.push(CziDimEntry {
            name,
            start,
            size,
            stored_size,
        });
        pos += 20;
    }

    Ok((
        CziDirEntry {
            pixel_type,
            file_position,
            compression,
            dims,
        },
        pos - offset,
    ))
}

fn czi_color_to_hex(txt: &str) -> String {
    if txt.starts_with('#') && txt.is_ascii() && txt.len() == 9 {
        // CZI stores #AARRGGBB -> convert to #RRGGBB
        format!("#{}", txt[3..9].to_ascii_uppercase())
    } else if txt.starts_with('#') && txt.is_ascii() && txt.len() == 7 {
        txt.to_ascii_uppercase()
    } else {
        txt.to_string()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CziChannelScope {
    Info,
    Display,
}

fn czi_channel_scope(stack: &[String]) -> Option<CziChannelScope> {
    if stack.iter().any(|s| s == "Experiment") {
        return None;
    }
    if stack.iter().any(|s| s == "DisplaySetting") {
        return Some(CziChannelScope::Display);
    }
    // Authoritative acquired channels live under Information/Image/Dimensions/Channels
    // (or top-level Channels in minimal synthetic XML).
    Some(CziChannelScope::Info)
}

fn parse_czi_xml(xml: &str) -> CziXmlMeta {
    let mut out = CziXmlMeta {
        calibration: PhysicalCalibration {
            unit: "µm".to_string(),
            source: "czi_xml".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: Vec::new(),
        kv: BTreeMap::new(),
    };

    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut stack: Vec<String> = Vec::new();
    let mut current_distance_id: Option<String> = None;
    let mut current_channel: Option<(CziChannelScope, ChannelMeta)> = None;
    let mut display_channels: Vec<ChannelMeta> = Vec::new();

    let build_channel = |idx: usize, attrs: &BTreeMap<String, String>| ChannelMeta {
        index: idx,
        id: attrs
            .get("Id")
            .cloned()
            .unwrap_or_else(|| format!("CZI:Channel:{idx}")),
        name: attrs
            .get("Name")
            .cloned()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Channel {idx}")),
        color_hex: None,
        excitation_nm: None,
        emission_nm: None,
        fluorophore: None,
        exposure_ms: None,
        display_min: None,
        display_max: None,
    };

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
                if local == "Distance" && !stack.iter().any(|s| s == "Experiment") {
                    current_distance_id = attrs.get("Id").cloned();
                } else if local == "Channel" {
                    if let Some(scope) = czi_channel_scope(&stack) {
                        let idx = match scope {
                            CziChannelScope::Info => out.channels.len(),
                            CziChannelScope::Display => display_channels.len(),
                        };
                        if idx < MAX_CHANNELS {
                            current_channel = Some((scope, build_channel(idx, &attrs)));
                        }
                    }
                }
                stack.push(local);
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name().into_inner().to_string();
                if local == "Channel" {
                    if let Some(scope) = czi_channel_scope(&stack) {
                        let mut attrs = BTreeMap::new();
                        for attr in e.attributes().flatten() {
                            let k = attr.key.local_name().into_inner().to_string();
                            if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                                attrs.insert(k, v.into_owned());
                            }
                        }
                        match scope {
                            CziChannelScope::Info => {
                                if out.channels.len() < MAX_CHANNELS {
                                    let idx = out.channels.len();
                                    out.channels.push(build_channel(idx, &attrs));
                                }
                            }
                            CziChannelScope::Display => {
                                if display_channels.len() < MAX_CHANNELS {
                                    let idx = display_channels.len();
                                    display_channels.push(build_channel(idx, &attrs));
                                }
                            }
                        }
                    }
                }
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if txt.is_empty() {
                    continue;
                }
                let cur = stack.last().map(String::as_str).unwrap_or("");
                if cur == "Value" {
                    if let (Some(axis_id), Ok(meters)) = (&current_distance_id, txt.parse::<f64>())
                    {
                        if meters.is_finite() && meters > 0.0 {
                            let um = meters * 1_000_000.0;
                            match axis_id.as_str() {
                                "X" => out.calibration.size_x = Some(um),
                                "Y" => out.calibration.size_y = Some(um),
                                "Z" => out.calibration.size_z = Some(um),
                                _ => {}
                            }
                        }
                    }
                } else if let Some((_, ref mut ch)) = current_channel {
                    match cur {
                        "Fluor" => ch.fluorophore = Some(txt),
                        "DyeName" => {
                            if ch.fluorophore.is_none() {
                                ch.fluorophore = Some(txt);
                            }
                        }
                        "ExcitationWavelength" => ch.excitation_nm = txt.parse::<f64>().ok(),
                        "EmissionWavelength" => ch.emission_nm = txt.parse::<f64>().ok(),
                        "Color" => {
                            ch.color_hex = Some(czi_color_to_hex(&txt));
                        }
                        "ExposureTime" => {
                            if let Ok(v) = txt.parse::<f64>() {
                                // Zeiss CZI XML records ExposureTime in nanoseconds
                                ch.exposure_ms = Some(v / 1_000_000.0);
                            }
                        }
                        _ => {}
                    }
                } else if cur == "Instrument" || cur == "Model" || cur == "Objective" {
                    out.kv.insert(format!("czi.{cur}"), txt);
                }
            }
            Ok(Event::End(e)) => {
                let local = e.local_name().into_inner();
                if local == "Distance" {
                    current_distance_id = None;
                } else if local == "Channel" {
                    if let Some((scope, ch)) = current_channel.take() {
                        match scope {
                            CziChannelScope::Info => {
                                if out.channels.len() < MAX_CHANNELS {
                                    out.channels.push(ch);
                                }
                            }
                            CziChannelScope::Display => {
                                if display_channels.len() < MAX_CHANNELS {
                                    display_channels.push(ch);
                                }
                            }
                        }
                    }
                }
                stack.pop();
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }

    // Merge DisplaySetting channel attributes (such as Color and DyeName) onto the
    // authoritative Information/Image/Dimensions/Channels entries without duplicating channels.
    if out.channels.is_empty() {
        out.channels = display_channels;
    } else {
        for (disp_idx, disp) in display_channels.into_iter().enumerate() {
            let target_idx = out
                .channels
                .iter()
                .position(|ch| ch.id == disp.id)
                .or_else(|| out.channels.iter().position(|ch| ch.name == disp.name))
                .or_else(|| (disp_idx < out.channels.len()).then_some(disp_idx));
            if let Some(ch) = target_idx.and_then(|idx| out.channels.get_mut(idx)) {
                if ch.color_hex.is_none() {
                    ch.color_hex = disp.color_hex;
                }
                if ch.fluorophore.is_none() {
                    ch.fluorophore = disp.fluorophore;
                }
            }
        }
    }

    out
}

fn czi_bytes_per_pixel(pixel_type: i32) -> Result<usize, CodecError> {
    match pixel_type {
        CZI_PIXEL_GRAY8 => Ok(1),
        CZI_PIXEL_GRAY16 => Ok(2),
        CZI_PIXEL_GRAY32FLOAT => Ok(4),
        CZI_PIXEL_BGR24 => Ok(3),
        CZI_PIXEL_BGR48 => Ok(6),
        CZI_PIXEL_BGR96FLOAT => Ok(12),
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported CZI PixelType {other}"
        ))),
    }
}

/// Undo Zeiss CZI `Zstd1` HiLoByteUnpack preprocessing:
/// restores `[lo_0..lo_{N-1}, hi_0..hi_{N-1}]` back into little-endian `[lo_0, hi_0, lo_1, hi_1, ...]`.
pub fn undo_czi_hilo_byte_unpack(src: &[u8]) -> Vec<u8> {
    if src.len() % 2 != 0 {
        return src.to_vec();
    }
    let half = src.len() / 2;
    let mut out = vec![0u8; src.len()];
    for i in 0..half {
        out[2 * i] = src[i];
        out[2 * i + 1] = src[half + i];
    }
    out
}

/// Apply Zeiss CZI `Zstd1` HiLoByteUnpack preprocessing for encoding synthetic Zstd1 streams.
pub fn apply_czi_hilo_byte_pack(src: &[u8]) -> Vec<u8> {
    if src.len() % 2 != 0 {
        return src.to_vec();
    }
    let half = src.len() / 2;
    let mut out = vec![0u8; src.len()];
    for i in 0..half {
        out[i] = src[2 * i];
        out[half + i] = src[2 * i + 1];
    }
    out
}

fn decompress_czi_subblock(
    compression: i32,
    raw: &[u8],
    max_output_bytes: usize,
) -> Result<Vec<u8>, CodecError> {
    let limit = max_output_bytes.min(MAX_DECODED_IMAGE_BYTES);
    match compression {
        CZI_COMPRESSION_UNCOMPRESSED => {
            if raw.len() > limit {
                return Err(CodecError::OutOfBounds);
            }
            Ok(raw.to_vec())
        }
        CZI_COMPRESSION_JPEG => decode_jpeg_chunk_bounded(raw, None, limit),
        CZI_COMPRESSION_LZW => match decode_lzw_bounded(raw, true, limit) {
            Ok(v) => Ok(v),
            Err(CodecError::OutOfBounds) => Err(CodecError::OutOfBounds),
            Err(_) => decode_lzw_bounded(raw, false, limit),
        },
        CZI_COMPRESSION_JPEGXR => Err(external_bridge_required()),
        CZI_COMPRESSION_ZSTD0 => decode_zstd_bounded(raw, limit),
        CZI_COMPRESSION_ZSTD1 => {
            if raw.is_empty() {
                return Err(CodecError::MalformedHeader(
                    "Empty CZI Zstd1 subblock payload".to_string(),
                ));
            }
            let header_size = usize::from(raw[0]);
            if header_size == 0 || header_size > raw.len() {
                return Err(CodecError::MalformedHeader(format!(
                    "Invalid CZI Zstd1 header size {header_size}"
                )));
            }
            let mut hi_lo_unpack = false;
            let mut pos = 1usize;
            while pos + 1 < header_size {
                let chunk_type = raw[pos];
                let flag = raw[pos + 1];
                if chunk_type == 1 {
                    hi_lo_unpack = (flag & 1) != 0;
                    pos += 2;
                } else {
                    break;
                }
            }
            let decompressed = decode_zstd_bounded(&raw[header_size..], limit)?;
            if hi_lo_unpack {
                Ok(undo_czi_hilo_byte_unpack(&decompressed))
            } else {
                Ok(decompressed)
            }
        }
        other => Err(CodecError::UnsupportedCompression(other as u16)),
    }
}

fn czi_bytes_to_buffer(
    pixel_type: i32,
    compression: i32,
    raw: &[u8],
    pixel_count: usize,
) -> Result<(PixelType, u16, PixelBuffer), CodecError> {
    let bpp = czi_bytes_per_pixel(pixel_type)?;
    let need = pixel_count
        .checked_mul(bpp)
        .ok_or(CodecError::OutOfBounds)?;
    if need > MAX_DECODED_IMAGE_BYTES || raw.len() < need {
        return Err(CodecError::OutOfBounds);
    }
    match pixel_type {
        CZI_PIXEL_GRAY8 => Ok((PixelType::U8, 1, PixelBuffer::U8(raw[..need].to_vec()))),
        CZI_PIXEL_GRAY16 => {
            let vals: Vec<u16> = raw[..need]
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect();
            Ok((PixelType::U16, 1, PixelBuffer::U16(vals)))
        }
        CZI_PIXEL_GRAY32FLOAT => {
            let vals: Vec<f32> = raw[..need]
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            Ok((PixelType::F32, 1, PixelBuffer::F32(vals)))
        }
        CZI_PIXEL_BGR24 => {
            if compression == CZI_COMPRESSION_JPEG {
                // `decode_jpeg_chunk_bounded` already yields RGB order.
                Ok((PixelType::U8, 3, PixelBuffer::U8(raw[..need].to_vec())))
            } else {
                let mut rgb = Vec::with_capacity(need);
                for px in raw[..need].chunks_exact(3) {
                    rgb.push(px[2]);
                    rgb.push(px[1]);
                    rgb.push(px[0]);
                }
                Ok((PixelType::U8, 3, PixelBuffer::U8(rgb)))
            }
        }
        CZI_PIXEL_BGR48 => {
            let cap = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            let mut rgb = Vec::with_capacity(cap);
            for px in raw[..need].chunks_exact(6) {
                let b = u16::from_le_bytes([px[0], px[1]]);
                let g = u16::from_le_bytes([px[2], px[3]]);
                let r = u16::from_le_bytes([px[4], px[5]]);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
            Ok((PixelType::U16, 3, PixelBuffer::U16(rgb)))
        }
        CZI_PIXEL_BGR96FLOAT => {
            let cap = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            let mut rgb = Vec::with_capacity(cap);
            for px in raw[..need].chunks_exact(12) {
                let b = f32::from_le_bytes([px[0], px[1], px[2], px[3]]);
                let g = f32::from_le_bytes([px[4], px[5], px[6], px[7]]);
                let r = f32::from_le_bytes([px[8], px[9], px[10], px[11]]);
                rgb.push(r);
                rgb.push(g);
                rgb.push(b);
            }
            Ok((PixelType::F32, 3, PixelBuffer::F32(rgb)))
        }
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported CZI PixelType {other}"
        ))),
    }
}

fn external_bridge_required() -> CodecError {
    CodecError::ExternalBridgeRequired {
        format: DetectedFormat::ZeissCzi,
        recommendation: bridge_recommendation_for(DetectedFormat::ZeissCzi),
    }
}

/// Subblock group identity for layout validation: scene, mosaic tile, XY origin/resolution, and
/// any non-`(C, Z, T)` extra dimension starts.
#[derive(Debug, Clone, PartialEq, Eq)]
struct CziPlaneGroup {
    scene: i32,
    mosaic: i32,
    x_origin: i32,
    y_origin: i32,
    x_logical: i32,
    y_logical: i32,
    x_stored: i32,
    y_stored: i32,
    extra_dims: Vec<(String, i32)>,
}

fn czi_plane_group_and_czt(dims: &[CziDimEntry]) -> (CziPlaneGroup, (i32, i32, i32)) {
    let find = |name: &str| dims.iter().find(|d| d.name == name);
    let start = |name: &str| find(name).map_or(0, |d| d.start);
    let size = |name: &str| find(name).map_or(0, |d| d.size);
    let stored = |name: &str| {
        find(name).map_or(0, |d| {
            if d.stored_size > 0 {
                d.stored_size
            } else {
                d.size
            }
        })
    };
    let mut extra_dims: Vec<(String, i32)> = dims
        .iter()
        .filter(|d| !matches!(d.name.as_str(), "X" | "Y" | "C" | "Z" | "T" | "S" | "M"))
        .map(|d| (d.name.clone(), d.start))
        .collect();
    extra_dims.sort();
    let group = CziPlaneGroup {
        scene: start("S"),
        mosaic: start("M"),
        x_origin: start("X"),
        y_origin: start("Y"),
        x_logical: size("X"),
        y_logical: size("Y"),
        x_stored: stored("X"),
        y_stored: stored("Y"),
        extra_dims,
    };
    let czt = (start("C"), start("Z"), start("T"));
    (group, czt)
}

/// Check that all subblocks belong to one scene, one spatial origin/resolution, and unique `(C, Z, T)`.
///
/// `DecodedImage` holds a single XY plane per `(C, Z, T)` coordinate, so mosaic tiles, multiple
/// scenes, mixed-resolution pyramid acquisitions, or extra varying dimensions (views, phases, ...)
/// require stitching or selection that this decoder does not perform. Those files are referred to
/// an external bridge.
fn require_single_plane_layout<'a>(
    dims_per_subblock: impl Iterator<Item = &'a [CziDimEntry]>,
) -> Result<(), CodecError> {
    let mut expected_group: Option<CziPlaneGroup> = None;
    let mut seen_planes = BTreeSet::new();
    for dims in dims_per_subblock {
        let (group, czt) = czi_plane_group_and_czt(dims);
        let same_group = *expected_group.get_or_insert_with(|| group.clone()) == group;
        let new_plane = seen_planes.insert(czt);
        if !same_group || !new_plane {
            return Err(external_bridge_required());
        }
    }
    Ok(())
}

/// Clean-room pure-Rust Zeiss ZISRAW `.czi` decoder supporting uncompressed, JPEG, LZW, Zstd0,
/// and Zstd1 subblocks; returns `CodecError::ExternalBridgeRequired` on legacy JPEG-XR subblocks
/// and on mosaic, multi-scene, or mixed-resolution acquisitions.
pub fn decode_czi(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() < 112 || &bytes[0..10] != b"ZISRAWFILE" {
        return Err(CodecError::InvalidMagic);
    }

    let (seg_id, _, _) = read_segment_header(bytes, 0)?;
    if seg_id != "ZISRAWFILE" {
        return Err(CodecError::InvalidMagic);
    }
    let file_hdr = bytes.get(32..112).ok_or(CodecError::OutOfBounds)?;
    let major = le_i32(file_hdr, 0)?;
    let minor = le_i32(file_hdr, 4)?;
    let dir_pos = le_u64(file_hdr, 52)?;
    let meta_pos = le_u64(file_hdr, 60)?;

    // Parse optional ZISRAWMETADATA segment
    let xml_meta = if meta_pos > 0 {
        let off = usize::try_from(meta_pos).map_err(|_| CodecError::OutOfBounds)?;
        let (mid, _, _) = read_segment_header(bytes, off)?;
        if mid == "ZISRAWMETADATA" {
            let payload_start = off.checked_add(32).ok_or(CodecError::OutOfBounds)?;
            let xml_size = le_u32(bytes, payload_start)? as usize;
            let xml_start = payload_start
                .checked_add(256)
                .ok_or(CodecError::OutOfBounds)?;
            let xml_end = xml_start
                .checked_add(xml_size)
                .ok_or(CodecError::OutOfBounds)?;
            if let Some(xml_bytes) = bytes.get(xml_start..xml_end) {
                let xml_str = String::from_utf8_lossy(xml_bytes);
                parse_czi_xml(&xml_str)
            } else {
                CziXmlMeta::default()
            }
        } else {
            CziXmlMeta::default()
        }
    } else {
        CziXmlMeta::default()
    };

    // Parse ZISRAWDIRECTORY (real ZEISS spec) or legacy synthetic ZISRAWDIR directory entries
    let mut entries = Vec::new();
    if dir_pos > 0 {
        let off = usize::try_from(dir_pos).map_err(|_| CodecError::OutOfBounds)?;
        let (did, _, _) = read_segment_header(bytes, off)?;
        if did != "ZISRAWDIRECTORY" && did != "ZISRAWDIR" {
            return Err(CodecError::MalformedHeader(format!(
                "Expected ZISRAWDIRECTORY segment at offset {dir_pos}, found {did}"
            )));
        }
        let dir_payload = off.checked_add(32).ok_or(CodecError::OutOfBounds)?;
        let entry_count = le_u32(bytes, dir_payload)? as usize;
        if entry_count > MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }
        let mut cursor = dir_payload
            .checked_add(128)
            .ok_or(CodecError::OutOfBounds)?;
        let min_dir_bytes = entry_count.checked_mul(32).ok_or(CodecError::OutOfBounds)?;
        if cursor
            .checked_add(min_dir_bytes)
            .is_none_or(|end| end > bytes.len())
        {
            return Err(CodecError::OutOfBounds);
        }
        entries.reserve(entry_count);
        for _ in 0..entry_count {
            let (entry, consumed) = parse_directory_entry(bytes, cursor)?;
            entries.push(entry);
            cursor = cursor
                .checked_add(consumed)
                .ok_or(CodecError::OutOfBounds)?;
        }
    }

    if entries.is_empty() {
        return Err(CodecError::MalformedHeader(
            "CZI directory contains zero subblocks".to_string(),
        ));
    }

    require_single_plane_layout(entries.iter().map(|e| e.dims.as_slice()))?;

    let mut planes = Vec::with_capacity(entries.len());
    let mut sb_group: Option<CziPlaneGroup> = None;
    let mut sb_seen_planes = BTreeSet::new();
    let mut max_c = 0usize;
    let mut max_z = 0usize;
    let mut max_t = 0usize;
    let mut size_x = 0u32;
    let mut size_y = 0u32;
    let mut compression_tag = 0i32;
    let mut cumulative_bytes = 0usize;

    for entry in &entries {
        let sb_off = usize::try_from(entry.file_position).map_err(|_| CodecError::OutOfBounds)?;
        let (sbid, _, _) = read_segment_header(bytes, sb_off)?;
        if sbid != "ZISRAWSUBBLOCK" {
            return Err(CodecError::MalformedHeader(format!(
                "Expected ZISRAWSUBBLOCK at {}, found {sbid}",
                entry.file_position
            )));
        }
        let sb_payload = sb_off.checked_add(32).ok_or(CodecError::OutOfBounds)?;
        let meta_size = le_u32(bytes, sb_payload)? as usize;
        let data_size_off = sb_payload.checked_add(8).ok_or(CodecError::OutOfBounds)?;
        let data_size =
            usize::try_from(le_u64(bytes, data_size_off)?).map_err(|_| CodecError::OutOfBounds)?;
        let dv_off = sb_payload.checked_add(16).ok_or(CodecError::OutOfBounds)?;
        let (sb_dv, dv_len) = parse_directory_entry(bytes, dv_off)?;
        let (group, czt) = czi_plane_group_and_czt(&sb_dv.dims);
        let same_group = *sb_group.get_or_insert_with(|| group.clone()) == group;
        let new_plane = sb_seen_planes.insert(czt);
        if !same_group || !new_plane {
            return Err(external_bridge_required());
        }
        let header_padded = 16usize
            .checked_add(dv_len)
            .ok_or(CodecError::OutOfBounds)?
            .max(256);
        let data_start = sb_payload
            .checked_add(header_padded)
            .and_then(|v| v.checked_add(meta_size))
            .ok_or(CodecError::OutOfBounds)?;
        let data_end = data_start
            .checked_add(data_size)
            .ok_or(CodecError::OutOfBounds)?;
        let raw_data = bytes
            .get(data_start..data_end)
            .ok_or(CodecError::OutOfBounds)?;

        let mut w = 0u32;
        let mut h = 0u32;
        let mut c = 0usize;
        let mut z = 0usize;
        let mut t = 0usize;
        for dim in &sb_dv.dims {
            match dim.name.as_str() {
                "X" => {
                    w = if dim.stored_size > 0 {
                        dim.stored_size
                    } else {
                        dim.size
                    }
                    .max(0) as u32;
                }
                "Y" => {
                    h = if dim.stored_size > 0 {
                        dim.stored_size
                    } else {
                        dim.size
                    }
                    .max(0) as u32;
                }
                "C" => c = dim.start.max(0) as usize,
                "Z" => z = dim.start.max(0) as usize,
                "T" => t = dim.start.max(0) as usize,
                _ => {}
            }
        }
        if w == 0 || h == 0 {
            return Err(CodecError::MalformedHeader(
                "CZI subblock has zero X or Y dimension".to_string(),
            ));
        }
        if c >= MAX_CHANNELS {
            return Err(CodecError::OutOfBounds);
        }

        let pixel_count = (w as usize)
            .checked_mul(h as usize)
            .ok_or(CodecError::OutOfBounds)?;
        let bpp = czi_bytes_per_pixel(sb_dv.pixel_type)?;
        let expected_raw_bytes = pixel_count
            .checked_mul(bpp)
            .ok_or(CodecError::OutOfBounds)?;
        if expected_raw_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        compression_tag = sb_dv.compression;
        let decompressed =
            decompress_czi_subblock(sb_dv.compression, raw_data, expected_raw_bytes)?;

        let (pixel_type, spp, pixels) = czi_bytes_to_buffer(
            sb_dv.pixel_type,
            sb_dv.compression,
            &decompressed,
            pixel_count,
        )?;
        cumulative_bytes = cumulative_bytes
            .checked_add(pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        size_x = size_x.max(w);
        size_y = size_y.max(h);
        max_c = max_c.max(c);
        max_z = max_z.max(z);
        max_t = max_t.max(t);

        let label = xml_meta.channels.get(c).map(|ch| ch.name.clone());
        planes.push(ImagePlane {
            c,
            z,
            t,
            width: w,
            height: h,
            samples_per_pixel: spp,
            source_pixel_type: pixel_type,
            effective_bit_depth: pixel_type.default_effective_bit_depth(),
            pixels,
            label,
        });
    }

    let mut channels = xml_meta.channels;
    channels.truncate(MAX_CHANNELS);
    let size_c = (max_c + 1).max(channels.len()).max(1);
    if size_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }
    let size_z = max_z + 1;
    let size_t = max_t + 1;

    while channels.len() < size_c {
        let idx = channels.len();
        channels.push(ChannelMeta {
            index: idx,
            id: format!("CZI:Channel:{idx}"),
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

    let first_plane = &planes[0];
    let mut metadata = xml_meta.kv;
    metadata.insert("czi.version".to_string(), format!("{major}.{minor}"));
    metadata.insert("czi.compression".to_string(), compression_tag.to_string());
    metadata.insert("czi.subblock_count".to_string(), planes.len().to_string());

    Ok(DecodedImage {
        format: DetectedFormat::ZeissCzi,
        name: name.to_string(),
        size_x,
        size_y,
        size_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: first_plane.source_pixel_type,
        effective_bit_depth: first_plane.effective_bit_depth,
        calibration: xml_meta.calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Specification for a single subblock used by `encode_synthetic_czi`.
#[derive(Debug, Clone)]
pub struct SyntheticCziSubblock {
    pub width: u32,
    pub height: u32,
    pub c: i32,
    pub z: i32,
    pub t: i32,
    pub pixel_type: i32,
    pub compression: i32,
    pub payload: Vec<u8>,
}

fn push_segment_header(buf: &mut Vec<u8>, id: &str, allocated: u64, used: u64) {
    let mut id_bytes = [0u8; 16];
    let raw = id.as_bytes();
    let n = raw.len().min(16);
    id_bytes[..n].copy_from_slice(&raw[..n]);
    buf.extend_from_slice(&id_bytes);
    buf.extend_from_slice(&allocated.to_le_bytes());
    buf.extend_from_slice(&used.to_le_bytes());
}

fn encode_dv_bytes(sb: &SyntheticCziSubblock, file_position: u64) -> Vec<u8> {
    let dims = [
        ("X", 0i32, sb.width as i32),
        ("Y", 0i32, sb.height as i32),
        ("C", sb.c, 1i32),
        ("Z", sb.z, 1i32),
        ("T", sb.t, 1i32),
    ];
    let mut dv = Vec::with_capacity(32 + dims.len() * 20);
    dv.extend_from_slice(b"DV");
    dv.extend_from_slice(&sb.pixel_type.to_le_bytes());
    dv.extend_from_slice(&file_position.to_le_bytes());
    dv.extend_from_slice(&0i32.to_le_bytes()); // file_part
    dv.extend_from_slice(&sb.compression.to_le_bytes());
    dv.push(0u8); // pyramid_type
    dv.extend_from_slice(&[0u8; 5]); // reserved
    dv.extend_from_slice(&(dims.len() as u32).to_le_bytes());
    for (name, start, size) in dims {
        let mut nm = [0u8; 4];
        nm[..name.len()].copy_from_slice(name.as_bytes());
        dv.extend_from_slice(&nm);
        dv.extend_from_slice(&start.to_le_bytes());
        dv.extend_from_slice(&size.to_le_bytes());
        dv.extend_from_slice(&0.0f32.to_le_bytes());
        dv.extend_from_slice(&size.to_le_bytes());
    }
    dv
}

/// Encode a clean-room synthetic Zeiss ZISRAW `.czi` container for tests and fixtures.
pub fn encode_synthetic_czi(
    subblocks: &[SyntheticCziSubblock],
    metadata_xml: Option<&str>,
) -> Vec<u8> {
    let mut buf = Vec::new();
    // Reserve 32-byte segment header + 512-byte ZISRAWFILE payload
    push_segment_header(&mut buf, "ZISRAWFILE", 512, 512);
    let file_hdr_start = buf.len();
    buf.resize(file_hdr_start + 512, 0);
    buf[file_hdr_start..file_hdr_start + 4].copy_from_slice(&1i32.to_le_bytes()); // major=1
    buf[file_hdr_start + 4..file_hdr_start + 8].copy_from_slice(&0i32.to_le_bytes()); // minor=0

    // Write ZISRAWMETADATA if provided
    let meta_pos = if let Some(xml) = metadata_xml {
        let pos = buf.len() as u64;
        let xml_bytes = xml.as_bytes();
        let payload_len = (256 + xml_bytes.len()) as u64;
        push_segment_header(&mut buf, "ZISRAWMETADATA", payload_len, payload_len);
        buf.extend_from_slice(&(xml_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // attachment_size
        buf.resize(buf.len() + 248, 0);
        buf.extend_from_slice(xml_bytes);
        pos
    } else {
        0u64
    };

    // Write ZISRAWSUBBLOCK segments
    let mut sb_positions = Vec::with_capacity(subblocks.len());
    for sb in subblocks {
        let sb_pos = buf.len() as u64;
        sb_positions.push(sb_pos);
        let dv = encode_dv_bytes(sb, sb_pos);
        let hdr_len = (16 + dv.len()).max(256);
        let payload_len = (hdr_len + sb.payload.len()) as u64;
        push_segment_header(&mut buf, "ZISRAWSUBBLOCK", payload_len, payload_len);
        let sb_start = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes()); // metadata_size
        buf.extend_from_slice(&0u32.to_le_bytes()); // attachment_size
        buf.extend_from_slice(&(sb.payload.len() as u64).to_le_bytes());
        buf.extend_from_slice(&dv);
        buf.resize(sb_start + hdr_len, 0);
        buf.extend_from_slice(&sb.payload);
    }

    // Write ZISRAWDIRECTORY segment (real ZEISS ZISRAW spec: 15 bytes + NUL padding)
    let dir_pos = buf.len() as u64;
    let mut dir_entries_bytes = Vec::new();
    for (sb, &pos) in subblocks.iter().zip(sb_positions.iter()) {
        dir_entries_bytes.extend_from_slice(&encode_dv_bytes(sb, pos));
    }
    let dir_payload_len = (128 + dir_entries_bytes.len()) as u64;
    push_segment_header(
        &mut buf,
        "ZISRAWDIRECTORY",
        dir_payload_len,
        dir_payload_len,
    );
    buf.extend_from_slice(&(subblocks.len() as u32).to_le_bytes());
    buf.resize(buf.len() + 124, 0);
    buf.extend_from_slice(&dir_entries_bytes);

    // Patch ZISRAWFILE directory_position (offset 52) and metadata_position (offset 60)
    buf[file_hdr_start + 52..file_hdr_start + 60].copy_from_slice(&dir_pos.to_le_bytes());
    buf[file_hdr_start + 60..file_hdr_start + 68].copy_from_slice(&meta_pos.to_le_bytes());

    buf
}
