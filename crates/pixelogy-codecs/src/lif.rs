//! Clean-room pure-Rust decoder for Leica LAS X / LAS AF `.lif` containers.
//!
//! Supports:
//! - Little-endian `0x70` block framing + `0x2A` markers (LIF v1 and v2)
//! - UTF-16LE XML scene tree parsing via `quick-xml`
//! - Sequential raw memory blocks with exact `BytesInc` stride addressing
//!   (both pixel-interleaved and planar multi-channel/Z/T stacks)
//! - Physical voxel calibration (`m` / `mm` / `µm` / `nm` -> `µm`, `s` / `ms` -> `s`)
//! - Lossless 8/12/14/16-bit integer and 32-bit float pixel buffers
//! - Graceful `ExternalBridgeRequired` fallback for unsupported sub-variants

use crate::bridge::bridge_recommendation_for;
use crate::error::CodecError;
use crate::tiff_io::{MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use std::collections::BTreeMap;

pub const LIF_TEST_CODE: u32 = 0x70;
pub const LIF_MARKER: u8 = 0x2A;

const MAX_XML_BYTES: usize = 64 * 1024 * 1024;
const MAX_MEM_BLOCKS: usize = 65_536;
const MAX_SERIES: usize = 4_096;

#[derive(Debug, Clone)]
struct LifMemoryBlock {
    id: String,
    data_start: usize,
    data_len: usize,
}

#[derive(Debug, Clone, Default)]
struct LifChannelDesc {
    data_type: u32,   // 0 = uint, 1 = float
    channel_tag: u32, // 0 = gray, 1 = red, 2 = green, 3 = blue
    resolution: u8,   // effective bit depth (8, 12, 14, 16, 32)
    name: String,
    lut_name: String,
    min: Option<f64>,
    max: Option<f64>,
    bytes_inc: Option<usize>,
}

#[derive(Debug, Clone, Default)]
struct LifDimDesc {
    dim_id: u32, // 1=X, 2=Y, 3=Z, 4=T, 5=Lambda, 10=Tile
    num_elements: usize,
    length: f64,
    unit: String,
    bytes_inc: Option<usize>,
}

#[derive(Debug, Clone, Default)]
struct LifImageElement {
    name: String,
    channels: Vec<LifChannelDesc>,
    dimensions: Vec<LifDimDesc>,
    memory_block_id: Option<String>,
    memory_size: Option<u64>,
    metadata: BTreeMap<String, String>,
}

#[derive(Debug, Default)]
struct LifXmlCatalog {
    version: u32,
    images: Vec<LifImageElement>,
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

fn le_u64(bytes: &[u8], off: usize) -> Result<u64, CodecError> {
    let end = off.checked_add(8).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u64::from_le_bytes([
        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
    ]))
}

fn decode_utf16le(bytes: &[u8]) -> Result<String, CodecError> {
    if bytes.len() % 2 != 0 {
        return Err(CodecError::MalformedHeader(
            "Odd byte length for UTF-16LE string in LIF".to_string(),
        ));
    }
    let mut units = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let u = u16::from_le_bytes([pair[0], pair[1]]);
        if u != 0 {
            units.push(u);
        }
    }
    Ok(String::from_utf16_lossy(&units))
}

fn parse_lif_header_xml(bytes: &[u8]) -> Result<(String, usize), CodecError> {
    if bytes.len() < 13 {
        return Err(CodecError::InvalidMagic);
    }
    let test_code = le_u32(bytes, 0)?;
    if test_code != LIF_TEST_CODE || bytes[8] != LIF_MARKER {
        return Err(CodecError::InvalidMagic);
    }
    let block_len = usize::try_from(le_u32(bytes, 4)?).map_err(|_| CodecError::OutOfBounds)?;
    let xml_chars = usize::try_from(le_u32(bytes, 9)?).map_err(|_| CodecError::OutOfBounds)?;
    let xml_byte_len = xml_chars.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
    if xml_byte_len == 0 || xml_byte_len > MAX_XML_BYTES {
        return Err(CodecError::MalformedHeader(
            "LIF XML header length out of bounds".to_string(),
        ));
    }

    let xml_end = 13usize
        .checked_add(xml_byte_len)
        .ok_or(CodecError::OutOfBounds)?;
    let xml_bytes = bytes.get(13..xml_end).ok_or(CodecError::OutOfBounds)?;
    let xml_str = decode_utf16le(xml_bytes)?;

    let block_end = 8usize
        .checked_add(block_len)
        .ok_or(CodecError::OutOfBounds)?;
    let next_pos = if block_end >= xml_end && block_end <= bytes.len() {
        block_end
    } else {
        xml_end
    };

    Ok((xml_str, next_pos))
}

struct LifElementFrame {
    xml_depth: usize,
    order: usize,
    name: String,
    memory_block_id: Option<String>,
    memory_size: Option<u64>,
    image: Option<LifImageElement>,
    in_image_desc: bool,
}

struct LifXmlParserState {
    catalog: LifXmlCatalog,
    tag_stack: Vec<String>,
    elem_stack: Vec<LifElementFrame>,
    ordered_images: Vec<(usize, LifImageElement)>,
    next_order: usize,
}

fn parse_lif_xml(xml: &str) -> Result<LifXmlCatalog, CodecError> {
    let mut state = LifXmlParserState {
        catalog: LifXmlCatalog {
            version: 2,
            images: Vec::new(),
        },
        tag_stack: Vec::new(),
        elem_stack: Vec::new(),
        ordered_images: Vec::new(),
        next_order: 0,
    };
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);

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
                handle_lif_xml_tag(&local, &attrs, false, &mut state);
                state.tag_stack.push(local);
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
                handle_lif_xml_tag(&local, &attrs, true, &mut state);
            }
            Ok(Event::End(e)) => {
                let local = e.local_name().into_inner();
                let closing_depth = state.tag_stack.len();
                if local == "ImageDescription" {
                    if let Some(frame) = state.elem_stack.last_mut() {
                        if closing_depth == frame.xml_depth + 3 {
                            frame.in_image_desc = false;
                        }
                    }
                } else if local == "Element"
                    && state
                        .elem_stack
                        .last()
                        .is_some_and(|f| f.xml_depth == closing_depth)
                {
                    if let Some(frame) = state.elem_stack.pop() {
                        if let Some(mut img) = frame.image {
                            if img.memory_block_id.is_none() {
                                img.memory_block_id = frame.memory_block_id;
                            }
                            if img.memory_size.is_none() {
                                img.memory_size = frame.memory_size;
                            }
                            if !img.dimensions.is_empty() && state.ordered_images.len() < MAX_SERIES
                            {
                                state.ordered_images.push((frame.order, img));
                            }
                        }
                    }
                }
                state.tag_stack.pop();
            }
            Ok(Event::Eof) => break,
            Err(err) => {
                return Err(CodecError::XmlParse(format!(
                    "Failed to parse LIF XML header: {err}"
                )));
            }
            _ => {}
        }
    }

    state.ordered_images.sort_by_key(|(order, _)| *order);
    state.catalog.images = state
        .ordered_images
        .into_iter()
        .map(|(_, img)| img)
        .collect();
    Ok(state.catalog)
}

fn handle_lif_xml_tag(
    local: &str,
    attrs: &BTreeMap<String, String>,
    is_empty: bool,
    state: &mut LifXmlParserState,
) {
    let cur_depth = state.tag_stack.len();
    match local {
        "LMSDataContainerHeader" => {
            if let Some(v) = attrs.get("Version").and_then(|s| s.parse::<u32>().ok()) {
                state.catalog.version = v;
            }
        }
        "Element" => {
            if !is_empty {
                let order = state.next_order;
                state.next_order += 1;
                let name = attrs
                    .get("Name")
                    .cloned()
                    .unwrap_or_else(|| format!("Series_{order}"));
                state.elem_stack.push(LifElementFrame {
                    xml_depth: cur_depth + 1,
                    order,
                    name,
                    memory_block_id: None,
                    memory_size: None,
                    image: None,
                    in_image_desc: false,
                });
            }
        }
        "Image" => {
            // Only bind <Image> that is a direct <Element>/<Data>/<Image> child.
            if let Some(frame) = state.elem_stack.last_mut() {
                let is_direct_data_image = cur_depth == frame.xml_depth + 1
                    && state.tag_stack.last().map(String::as_str) == Some("Data");
                if is_direct_data_image && frame.image.is_none() {
                    frame.image = Some(LifImageElement {
                        name: frame.name.clone(),
                        memory_block_id: frame.memory_block_id.clone(),
                        memory_size: frame.memory_size,
                        ..LifImageElement::default()
                    });
                }
            }
        }
        "ImageDescription" => {
            if !is_empty {
                if let Some(frame) = state.elem_stack.last_mut() {
                    let is_direct_img_desc = frame.image.is_some()
                        && cur_depth == frame.xml_depth + 2
                        && state.tag_stack.last().map(String::as_str) == Some("Image");
                    if is_direct_img_desc {
                        frame.in_image_desc = true;
                    }
                }
            }
        }
        "ChannelDescription" => {
            if let Some(frame) = state.elem_stack.last_mut() {
                if frame.in_image_desc {
                    if let Some(img) = frame.image.as_mut() {
                        if img.channels.len() < MAX_CHANNELS {
                            let ch = LifChannelDesc {
                                data_type: attrs
                                    .get("DataType")
                                    .and_then(|s| s.parse::<u32>().ok())
                                    .unwrap_or(0),
                                channel_tag: attrs
                                    .get("ChannelTag")
                                    .and_then(|s| s.parse::<u32>().ok())
                                    .unwrap_or(0),
                                resolution: attrs
                                    .get("Resolution")
                                    .and_then(|s| s.parse::<u8>().ok())
                                    .unwrap_or(8),
                                name: attrs
                                    .get("NameOfMeasuredQuantity")
                                    .or_else(|| attrs.get("Name"))
                                    .cloned()
                                    .unwrap_or_default(),
                                lut_name: attrs.get("LUTName").cloned().unwrap_or_default(),
                                min: attrs.get("Min").and_then(|s| s.parse::<f64>().ok()),
                                max: attrs.get("Max").and_then(|s| s.parse::<f64>().ok()),
                                bytes_inc: attrs
                                    .get("BytesInc")
                                    .and_then(|s| s.parse::<usize>().ok()),
                            };
                            img.channels.push(ch);
                        }
                    }
                }
            }
        }
        "DimensionDescription" => {
            if let Some(frame) = state.elem_stack.last_mut() {
                if frame.in_image_desc {
                    if let Some(img) = frame.image.as_mut() {
                        let dim = LifDimDesc {
                            dim_id: attrs
                                .get("DimID")
                                .and_then(|s| s.parse::<u32>().ok())
                                .unwrap_or(0),
                            num_elements: attrs
                                .get("NumberOfElements")
                                .and_then(|s| s.parse::<usize>().ok())
                                .unwrap_or(0),
                            length: attrs
                                .get("Length")
                                .and_then(|s| s.parse::<f64>().ok())
                                .unwrap_or(0.0),
                            unit: attrs.get("Unit").cloned().unwrap_or_default(),
                            bytes_inc: attrs.get("BytesInc").and_then(|s| s.parse::<usize>().ok()),
                        };
                        img.dimensions.push(dim);
                    }
                }
            }
        }
        "Memory" => {
            // Only bind <Memory> that is a direct child of the current <Element>, so nested
            // <Data>/<Image>/<Attachment>/<Element>/<Memory> or <Children>/<Element>/<Memory>
            // elements never overwrite the parent image's MemoryBlockID.
            if let Some(frame) = state.elem_stack.last_mut() {
                let is_direct_elem_memory = cur_depth == frame.xml_depth
                    && state.tag_stack.last().map(String::as_str) == Some("Element");
                if is_direct_elem_memory {
                    let mem_id = attrs.get("MemoryBlockID").cloned();
                    let mem_sz = attrs.get("Size").and_then(|s| s.parse::<u64>().ok());
                    if let Some(id) = mem_id {
                        frame.memory_block_id = Some(id.clone());
                        if let Some(img) = frame.image.as_mut() {
                            img.memory_block_id = Some(id);
                        }
                    }
                    if let Some(sz) = mem_sz {
                        frame.memory_size = Some(sz);
                        if let Some(img) = frame.image.as_mut() {
                            img.memory_size = Some(sz);
                        }
                    }
                }
            }
        }
        "ATLConfocalSettingDefinition" => {
            if let Some(img) = state
                .elem_stack
                .iter_mut()
                .rev()
                .find_map(|f| f.image.as_mut())
            {
                for key in ["ObjectiveName", "NumericalAperture", "Magnification"] {
                    if let Some(v) = attrs.get(key) {
                        img.metadata.insert(format!("lif.{key}"), v.clone());
                    }
                }
            }
        }
        _ => {}
    }
}

fn parse_memory_blocks(
    bytes: &[u8],
    start_pos: usize,
    version: u32,
) -> Result<Vec<LifMemoryBlock>, CodecError> {
    let mut blocks = Vec::new();
    let mut pos = start_pos;

    while pos.checked_add(14).is_some_and(|e| e <= bytes.len()) && blocks.len() < MAX_MEM_BLOCKS {
        if le_u32(bytes, pos)? != LIF_TEST_CODE {
            break;
        }
        let header_len = usize::try_from(le_u32(bytes, pos + 4)?).unwrap_or(0);
        if bytes[pos + 8] != LIF_MARKER {
            return Err(CodecError::MalformedHeader(format!(
                "Missing LIF 0x2A marker in memory block at offset {pos}"
            )));
        }

        // LIF v2 uses u64 memory size followed by 0x2A at +17; LIF v1 uses u32 followed by 0x2A at +13
        let use_v2 = if version >= 2 {
            bytes.get(pos + 17) == Some(&LIF_MARKER)
        } else {
            false
        };
        let use_v1 = !use_v2 && bytes.get(pos + 13) == Some(&LIF_MARKER);
        if !use_v2 && !use_v1 {
            return Err(CodecError::MalformedHeader(format!(
                "Missing secondary LIF 0x2A marker in memory block at offset {pos}"
            )));
        }

        let (mem_size_u64, desc_chars_off) = if use_v2 {
            (le_u64(bytes, pos + 9)?, pos + 18)
        } else {
            (u64::from(le_u32(bytes, pos + 9)?), pos + 14)
        };
        let mem_size = usize::try_from(mem_size_u64).map_err(|_| CodecError::OutOfBounds)?;
        let desc_chars =
            usize::try_from(le_u32(bytes, desc_chars_off)?).map_err(|_| CodecError::OutOfBounds)?;
        let desc_bytes_len = desc_chars.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
        let desc_start = desc_chars_off
            .checked_add(4)
            .ok_or(CodecError::OutOfBounds)?;
        let desc_end = desc_start
            .checked_add(desc_bytes_len)
            .ok_or(CodecError::OutOfBounds)?;
        let desc_raw = bytes
            .get(desc_start..desc_end)
            .ok_or(CodecError::OutOfBounds)?;
        let block_id = decode_utf16le(desc_raw)?;

        let declared_hdr_end = pos
            .checked_add(8)
            .and_then(|p| p.checked_add(header_len))
            .unwrap_or(desc_end);
        let data_start = if declared_hdr_end >= desc_end && declared_hdr_end <= bytes.len() {
            declared_hdr_end
        } else {
            desc_end
        };
        let data_end = data_start
            .checked_add(mem_size)
            .ok_or(CodecError::OutOfBounds)?;
        if data_end > bytes.len() {
            return Err(CodecError::OutOfBounds);
        }

        blocks.push(LifMemoryBlock {
            id: block_id,
            data_start,
            data_len: mem_size,
        });
        pos = data_end;
    }

    Ok(blocks)
}

fn lif_spatial_step_um(dim: &LifDimDesc) -> Option<f64> {
    if dim.num_elements == 0 || !dim.length.is_finite() || dim.length <= 0.0 {
        return None;
    }
    let step = if dim.num_elements > 1 {
        dim.length / ((dim.num_elements - 1) as f64)
    } else {
        dim.length
    };
    let factor = match dim.unit.trim().to_ascii_lowercase().as_str() {
        "m" | "meter" | "meters" | "metre" | "metres" => 1_000_000.0,
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => 10_000.0,
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => 1_000.0,
        "µm" | "μm" | "um" | "µ" | "μ" | "micrometer" | "micrometers" | "micrometre"
        | "micrometres" | "micron" | "microns" => 1.0,
        "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => 0.001,
        _ => return None,
    };
    let um = step * factor;
    (um.is_finite() && um > 0.0).then_some(um)
}

fn lif_time_step_s(dim: &LifDimDesc) -> Option<f64> {
    if dim.num_elements <= 1 || !dim.length.is_finite() || dim.length <= 0.0 {
        return None;
    }
    let step = dim.length / ((dim.num_elements - 1) as f64);
    let factor = match dim.unit.trim().to_ascii_lowercase().as_str() {
        "s" | "sec" | "second" | "seconds" => 1.0,
        "ms" | "msec" | "millisecond" | "milliseconds" => 0.001,
        "µs" | "μs" | "us" | "microsecond" | "microseconds" => 1e-6,
        "min" | "minute" | "minutes" => 60.0,
        _ => return None,
    };
    let secs = step * factor;
    (secs.is_finite() && secs > 0.0).then_some(secs)
}

fn lif_channel_color(ch: &LifChannelDesc) -> Option<String> {
    match ch.lut_name.to_ascii_lowercase().as_str() {
        "red" | "r" => return Some("#FF0000".to_string()),
        "green" | "g" => return Some("#00FF00".to_string()),
        "blue" | "b" => return Some("#0000FF".to_string()),
        "cyan" | "c" => return Some("#00FFFF".to_string()),
        "magenta" | "m" => return Some("#FF00FF".to_string()),
        "yellow" | "y" => return Some("#FFFF00".to_string()),
        "gray" | "grey" => return Some("#FFFFFF".to_string()),
        _ => {}
    }
    match ch.channel_tag {
        1 => Some("#FF0000".to_string()),
        2 => Some("#00FF00".to_string()),
        3 => Some("#0000FF".to_string()),
        _ => Some("#FFFFFF".to_string()),
    }
}

/// Find the memory block holding a series' pixels, never borrowing another series' block.
///
/// A declared `MemoryBlockID` must match exactly one block and belong to exactly one series.
/// Without a declared id the pairing is only unambiguous for one series and one block.
fn resolve_series_block<'a>(
    catalog: &LifXmlCatalog,
    img: &LifImageElement,
    blocks: &'a [LifMemoryBlock],
    block_map: &BTreeMap<&str, &'a LifMemoryBlock>,
) -> Result<&'a LifMemoryBlock, CodecError> {
    let Some(id) = img.memory_block_id.as_deref().filter(|id| !id.is_empty()) else {
        return match blocks {
            [] => Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::LeicaLif,
                recommendation: bridge_recommendation_for(DetectedFormat::LeicaLif),
            }),
            [only] if catalog.images.len() == 1 => Ok(only),
            _ => Err(CodecError::MalformedHeader(format!(
                "LIF series '{}' declares no MemoryBlockID and cannot be paired with one of {} memory blocks",
                img.name,
                blocks.len()
            ))),
        };
    };
    let claims = catalog
        .images
        .iter()
        .filter(|other| other.memory_block_id.as_deref() == Some(id))
        .count();
    if claims > 1 {
        return Err(CodecError::MalformedHeader(format!(
            "LIF memory block id '{id}' is declared by {claims} series"
        )));
    }
    block_map.get(id).copied().ok_or_else(|| {
        CodecError::MalformedHeader(format!(
            "LIF series '{}' declares memory block '{id}', which is not present in the file",
            img.name
        ))
    })
}

/// Decode a specific series index from a Leica `.lif` container.
pub fn decode_lif_series(
    bytes: &[u8],
    name: &str,
    series_index: usize,
) -> Result<DecodedImage, CodecError> {
    let (xml_str, mem_start) = parse_lif_header_xml(bytes)?;
    let catalog = parse_lif_xml(&xml_str)?;
    let blocks = parse_memory_blocks(bytes, mem_start, catalog.version)?;

    // Block ids are the only link between a series and its pixels, so a repeated id is ambiguous.
    let mut block_map: BTreeMap<&str, &LifMemoryBlock> = BTreeMap::new();
    for blk in blocks.iter().filter(|b| !b.id.is_empty()) {
        if block_map.insert(blk.id.as_str(), blk).is_some() {
            return Err(CodecError::MalformedHeader(format!(
                "Duplicate LIF memory block id '{}'",
                blk.id
            )));
        }
    }

    if catalog.images.is_empty() {
        return Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::LeicaLif,
            recommendation: bridge_recommendation_for(DetectedFormat::LeicaLif),
        });
    }

    let img = catalog
        .images
        .get(series_index)
        .ok_or(CodecError::OutOfBounds)?;

    let block = resolve_series_block(&catalog, img, &blocks, &block_map)?;

    let block_end = block
        .data_start
        .checked_add(block.data_len)
        .ok_or(CodecError::OutOfBounds)?;
    let mem = bytes
        .get(block.data_start..block_end)
        .ok_or(CodecError::OutOfBounds)?;

    let dim_x = img.dimensions.iter().find(|d| d.dim_id == 1);
    let dim_y = img.dimensions.iter().find(|d| d.dim_id == 2);
    let dim_z = img.dimensions.iter().find(|d| d.dim_id == 3);
    let dim_t = img.dimensions.iter().find(|d| d.dim_id == 4);

    let width = dim_x
        .map(|d| u32::try_from(d.num_elements).map_err(|_| CodecError::OutOfBounds))
        .transpose()?
        .unwrap_or(0);
    let height = dim_y
        .map(|d| u32::try_from(d.num_elements).map_err(|_| CodecError::OutOfBounds))
        .transpose()?
        .unwrap_or(0);
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "LIF image series missing X/Y dimensions".to_string(),
        ));
    }

    let size_z = dim_z.map(|d| d.num_elements.max(1)).unwrap_or(1);
    let size_t = dim_t.map(|d| d.num_elements.max(1)).unwrap_or(1);
    let size_c = img.channels.len().max(1);
    if size_c > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let total_planes = size_c
        .checked_mul(size_z)
        .and_then(|n| n.checked_mul(size_t))
        .ok_or(CodecError::OutOfBounds)?;
    if total_planes > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let primary_ch = img.channels.first().cloned().unwrap_or(LifChannelDesc {
        data_type: 0,
        channel_tag: 0,
        resolution: 8,
        name: "Channel 0".to_string(),
        lut_name: "Gray".to_string(),
        min: None,
        max: None,
        bytes_inc: Some(0),
    });

    let (source_pixel_type, bytes_per_sample, effective_bit_depth) =
        match (primary_ch.data_type, primary_ch.resolution) {
            (0, 1..=8) => (PixelType::U8, 1usize, primary_ch.resolution),
            (0, 12) => (PixelType::U12, 2usize, 12u8),
            (0, 9..=16) => (PixelType::U16, 2usize, primary_ch.resolution),
            (1, 16) => (PixelType::F16, 2usize, 16u8),
            (1, 32) => (PixelType::F32, 4usize, 32u8),
            _ => {
                return Err(CodecError::ExternalBridgeRequired {
                    format: DetectedFormat::LeicaLif,
                    recommendation: bridge_recommendation_for(DetectedFormat::LeicaLif),
                });
            }
        };

    // Reject heterogeneous channel data types/resolutions gracefully
    for ch in img.channels.iter().skip(1) {
        if ch.data_type != primary_ch.data_type || ch.resolution != primary_ch.resolution {
            return Err(CodecError::ExternalBridgeRequired {
                format: DetectedFormat::LeicaLif,
                recommendation: bridge_recommendation_for(DetectedFormat::LeicaLif),
            });
        }
    }

    // Determine exact byte strides from LIF DimensionDescription/ChannelDescription `BytesInc`
    // with tight planar fallback when `BytesInc` is omitted.
    let stride_x = dim_x
        .and_then(|d| d.bytes_inc)
        .filter(|&v| v > 0)
        .unwrap_or(bytes_per_sample);
    let stride_y = match dim_y.and_then(|d| d.bytes_inc).filter(|&v| v > 0) {
        Some(v) => v,
        None => (width as usize)
            .checked_mul(stride_x)
            .ok_or(CodecError::OutOfBounds)?,
    };

    let plane_tight_bytes = (height as usize)
        .checked_mul(stride_y)
        .ok_or(CodecError::OutOfBounds)?;

    let mut ch_offsets = Vec::with_capacity(size_c);
    for c in 0..size_c {
        let off = match img.channels.get(c).and_then(|ch| ch.bytes_inc) {
            Some(v) => v,
            None => c
                .checked_mul(plane_tight_bytes)
                .ok_or(CodecError::OutOfBounds)?,
        };
        ch_offsets.push(off);
    }
    // If every channel declared BytesInc=0 while size_c > 1 and stride_x == bytes_per_sample,
    // fall back to sequential planar channel offsets.
    if size_c > 1 && ch_offsets.iter().all(|&o| o == 0) && stride_x == bytes_per_sample {
        for (c, slot) in ch_offsets.iter_mut().enumerate() {
            *slot = c
                .checked_mul(plane_tight_bytes)
                .ok_or(CodecError::OutOfBounds)?;
        }
    }

    let max_ch_span = ch_offsets.iter().copied().max().unwrap_or(0);
    let default_stride_z = if max_ch_span >= plane_tight_bytes {
        max_ch_span
            .checked_add(plane_tight_bytes)
            .ok_or(CodecError::OutOfBounds)?
    } else {
        plane_tight_bytes
    };
    let stride_z = dim_z
        .and_then(|d| d.bytes_inc)
        .filter(|&v| v > 0)
        .unwrap_or(default_stride_z);
    let stride_t = match dim_t.and_then(|d| d.bytes_inc).filter(|&v| v > 0) {
        Some(v) => v,
        None => size_z
            .checked_mul(stride_z)
            .ok_or(CodecError::OutOfBounds)?,
    };

    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes_per_sample = match source_pixel_type {
        PixelType::U8 => 1usize,
        PixelType::U12 | PixelType::U16 | PixelType::I16 => 2usize,
        PixelType::F16 | PixelType::F32 | PixelType::F64 => 4usize,
    };
    let plane_out_bytes = pixel_count
        .checked_mul(out_bytes_per_sample)
        .ok_or(CodecError::OutOfBounds)?;
    let total_out_bytes = plane_out_bytes
        .checked_mul(total_planes)
        .ok_or(CodecError::OutOfBounds)?;
    if plane_out_bytes > MAX_DECODED_IMAGE_BYTES || total_out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(total_planes);
    let mut cumulative_bytes = 0usize;

    for t in 0..size_t {
        let t_off = t.checked_mul(stride_t).ok_or(CodecError::OutOfBounds)?;
        for z in 0..size_z {
            let z_off = z.checked_mul(stride_z).ok_or(CodecError::OutOfBounds)?;
            let tz_off = t_off.checked_add(z_off).ok_or(CodecError::OutOfBounds)?;
            for (c, &ch_off) in ch_offsets.iter().enumerate() {
                cumulative_bytes = cumulative_bytes
                    .checked_add(plane_out_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }

                let base_off = tz_off.checked_add(ch_off).ok_or(CodecError::OutOfBounds)?;
                // Verify furthest sample lies within the memory block before iterating
                let max_y_off = ((height as usize) - 1)
                    .checked_mul(stride_y)
                    .ok_or(CodecError::OutOfBounds)?;
                let max_x_off = ((width as usize) - 1)
                    .checked_mul(stride_x)
                    .ok_or(CodecError::OutOfBounds)?;
                let furthest_end = base_off
                    .checked_add(max_y_off)
                    .and_then(|v| v.checked_add(max_x_off))
                    .and_then(|v| v.checked_add(bytes_per_sample))
                    .ok_or(CodecError::OutOfBounds)?;
                if furthest_end > mem.len() {
                    return Err(CodecError::OutOfBounds);
                }

                let pixels = match source_pixel_type {
                    PixelType::U8 => {
                        let mut out = Vec::with_capacity(pixel_count);
                        for y in 0..(height as usize) {
                            let row_base = base_off + y * stride_y;
                            if stride_x == 1 {
                                out.extend_from_slice(&mem[row_base..row_base + width as usize]);
                            } else {
                                for x in 0..(width as usize) {
                                    out.push(mem[row_base + x * stride_x]);
                                }
                            }
                        }
                        PixelBuffer::U8(out)
                    }
                    PixelType::U12 | PixelType::U16 => {
                        let mut out = Vec::with_capacity(pixel_count);
                        for y in 0..(height as usize) {
                            let row_base = base_off + y * stride_y;
                            for x in 0..(width as usize) {
                                out.push(le_u16(mem, row_base + x * stride_x)?);
                            }
                        }
                        PixelBuffer::U16(out)
                    }
                    PixelType::F16 => {
                        let mut out = Vec::with_capacity(pixel_count);
                        for y in 0..(height as usize) {
                            let row_base = base_off + y * stride_y;
                            for x in 0..(width as usize) {
                                let bits = le_u16(mem, row_base + x * stride_x)?;
                                out.push(half::f16::from_bits(bits).to_f32());
                            }
                        }
                        PixelBuffer::F32(out)
                    }
                    PixelType::F32 => {
                        let mut out = Vec::with_capacity(pixel_count);
                        for y in 0..(height as usize) {
                            let row_base = base_off + y * stride_y;
                            for x in 0..(width as usize) {
                                out.push(f32::from_bits(le_u32(mem, row_base + x * stride_x)?));
                            }
                        }
                        PixelBuffer::F32(out)
                    }
                    _ => return Err(CodecError::OutOfBounds),
                };

                let label = img.channels.get(c).map(|ch| {
                    if !ch.name.is_empty() {
                        ch.name.clone()
                    } else if !ch.lut_name.is_empty() {
                        ch.lut_name.clone()
                    } else {
                        format!("Channel {c}")
                    }
                });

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
        }
    }

    let size_x_um = dim_x.and_then(lif_spatial_step_um);
    let size_y_um = dim_y.and_then(lif_spatial_step_um);
    let size_z_um = dim_z.and_then(lif_spatial_step_um);
    let time_increment_s = dim_t.and_then(lif_time_step_s);

    let calibration = PhysicalCalibration {
        size_x: size_x_um,
        size_y: size_y_um,
        size_z: size_z_um,
        unit: if size_x_um.is_some() || size_y_um.is_some() || size_z_um.is_some() {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s,
        source: if size_x_um.is_some() {
            "leica_lif_xml".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    let channels = (0..size_c)
        .map(|i| {
            if let Some(ch) = img.channels.get(i) {
                let ch_name = if !ch.name.is_empty() {
                    ch.name.clone()
                } else if !ch.lut_name.is_empty() {
                    ch.lut_name.clone()
                } else {
                    format!("Channel {i}")
                };
                ChannelMeta {
                    index: i,
                    id: format!("LIF:Channel:{i}"),
                    name: ch_name,
                    color_hex: lif_channel_color(ch),
                    excitation_nm: None,
                    emission_nm: None,
                    fluorophore: None,
                    exposure_ms: None,
                    display_min: ch.min,
                    display_max: ch.max,
                }
            } else {
                ChannelMeta {
                    index: i,
                    id: format!("LIF:Channel:{i}"),
                    name: format!("Channel {i}"),
                    color_hex: Some("#FFFFFF".to_string()),
                    excitation_nm: None,
                    emission_nm: None,
                    fluorophore: None,
                    exposure_ms: None,
                    display_min: None,
                    display_max: None,
                }
            }
        })
        .collect();

    let mut metadata = img.metadata.clone();
    metadata.insert("lif.version".to_string(), catalog.version.to_string());
    metadata.insert(
        "lif.series_count".to_string(),
        catalog.images.len().to_string(),
    );
    metadata.insert("lif.selected_series".to_string(), img.name.clone());
    metadata.insert(
        "lif.series_names".to_string(),
        catalog
            .images
            .iter()
            .map(|s| s.name.as_str())
            .collect::<Vec<_>>()
            .join("; "),
    );
    metadata.insert("lif.memory_block_id".to_string(), block.id.clone());
    metadata.insert(
        "lif.memory_block_count".to_string(),
        blocks.len().to_string(),
    );

    Ok(DecodedImage {
        format: DetectedFormat::LeicaLif,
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

/// Decode the primary (first) image series from a Leica `.lif` container.
pub fn decode_lif(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    decode_lif_series(bytes, name, 0)
}
