use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, estimate_ifd_decoded_bytes, TiffDocument, MAX_DECODED_IMAGE_BYTES,
    MAX_PLANES, TAG_IMAGE_DESCRIPTION, TAG_SOFTWARE,
};
use crate::types::{ChannelMeta, DecodedImage, DetectedFormat, PhysicalCalibration, PixelType};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use quick_xml::XmlVersion;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

const MAX_LICOR_XML_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Default)]
struct LicorXmlMeta {
    instrument: Option<String>,
    resolution_um: Option<f64>,
    wavelengths: Vec<f64>,
    channel_names: Vec<String>,
    kv: BTreeMap<String, String>,
}

fn parse_licor_xml(xml: &str) -> LicorXmlMeta {
    let mut out = LicorXmlMeta::default();
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut current_tag = String::new();

    loop {
        match reader.read_event() {
            Ok(Event::Start(e)) => {
                let local = e.local_name().into_inner().to_string();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        let vs = v.into_owned();
                        out.kv.insert(format!("{local}.{k}"), vs.clone());
                        let kl = k.to_ascii_lowercase();
                        if kl.contains("wavelength") {
                            if let Ok(wl) = vs.parse::<f64>() {
                                out.wavelengths.push(wl);
                            }
                        } else if kl.contains("resolution") {
                            if let Ok(res) = vs.parse::<f64>() {
                                out.resolution_um = Some(res);
                            }
                        } else if kl == "name" && local.eq_ignore_ascii_case("channel") {
                            out.channel_names.push(vs);
                        }
                    }
                }
                current_tag = local;
            }
            Ok(Event::Empty(e)) => {
                let local = e.local_name().into_inner().to_string();
                for attr in e.attributes().flatten() {
                    let k = attr.key.local_name().into_inner().to_string();
                    if let Ok(v) = attr.normalized_value(XmlVersion::Implicit1_0) {
                        let vs = v.into_owned();
                        out.kv.insert(format!("{local}.{k}"), vs.clone());
                        let kl = k.to_ascii_lowercase();
                        if kl.contains("wavelength") {
                            if let Ok(wl) = vs.parse::<f64>() {
                                out.wavelengths.push(wl);
                            }
                        } else if kl.contains("resolution") {
                            if let Ok(res) = vs.parse::<f64>() {
                                out.resolution_um = Some(res);
                            }
                        } else if kl == "name" && local.eq_ignore_ascii_case("channel") {
                            out.channel_names.push(vs);
                        }
                    }
                }
            }
            Ok(Event::Text(t)) => {
                let txt = t.into_inner().trim().to_string();
                if !txt.is_empty() && !current_tag.is_empty() {
                    let tl = current_tag.to_ascii_lowercase();
                    out.kv.insert(current_tag.clone(), txt.clone());
                    if tl.contains("instrument") || tl.contains("model") {
                        out.instrument = Some(txt.clone());
                    } else if tl.contains("resolution") {
                        if let Ok(r) = txt
                            .trim_end_matches("um")
                            .trim_end_matches("µm")
                            .trim()
                            .parse::<f64>()
                        {
                            out.resolution_um = Some(r);
                        }
                    } else if tl.contains("wavelength") {
                        if let Ok(wl) = txt.trim_end_matches("nm").trim().parse::<f64>() {
                            out.wavelengths.push(wl);
                        }
                    } else if tl == "channelname" {
                        out.channel_names.push(txt);
                    }
                }
            }
            Ok(Event::End(_)) => current_tag.clear(),
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
    }
    out
}

fn infer_licor_wavelength(hint: &str) -> Option<f64> {
    let lower = hint.to_ascii_lowercase();
    if lower.contains("800") {
        Some(800.0)
    } else if lower.contains("700") {
        Some(700.0)
    } else if lower.contains("680") {
        Some(680.0)
    } else {
        None
    }
}

fn color_for_wavelength(wl: Option<f64>) -> Option<String> {
    match wl {
        Some(w) if w >= 750.0 => Some("#00FF00".to_string()),
        Some(w) if w >= 650.0 => Some("#FF0000".to_string()),
        _ => Some("#FFFFFF".to_string()),
    }
}

/// Decode a LI-COR Odyssey `.tif` file supporting IEEE-754 `f16` (`SampleFormat=3, BitsPerSample=16`),
/// `u16`, and `f32` channels.
pub fn decode_licor_tiff(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    decode_licor_tiff_with_budget(bytes, name, MAX_DECODED_IMAGE_BYTES, MAX_PLANES)
}

fn decode_licor_tiff_with_budget(
    bytes: &[u8],
    name: &str,
    max_decoded_bytes: usize,
    max_planes: usize,
) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd0 = &doc.ifds[0];
    let desc = ifd0
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default();
    let sw = ifd0.tag_ascii(bytes, TAG_SOFTWARE).unwrap_or_default();

    let xml_meta = if desc.contains('<') && desc.contains('>') {
        parse_licor_xml(&desc)
    } else {
        LicorXmlMeta::default()
    };

    let mut planes = Vec::new();
    let mut channels = Vec::new();
    let mut cumulative_bytes = 0usize;

    for (idx, ifd) in doc.ifds.iter().enumerate() {
        // Skip reduced-resolution pyramid/thumbnail IFDs so multi-page pyramids do not inflate channels
        if idx > 0 && (ifd.new_subfile_type & 1) != 0 {
            continue;
        }
        if planes.len() >= max_planes {
            return Err(CodecError::OutOfBounds);
        }
        let est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes
            .checked_add(est)
            .is_none_or(|tot| tot > max_decoded_bytes)
        {
            return Err(CodecError::OutOfBounds);
        }
        let c_idx = planes.len();
        let page_desc = ifd
            .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
            .unwrap_or_default();
        let wl = xml_meta
            .wavelengths
            .get(c_idx)
            .copied()
            .or_else(|| infer_licor_wavelength(&page_desc))
            .or_else(|| infer_licor_wavelength(name));
        let ch_name = xml_meta
            .channel_names
            .get(c_idx)
            .cloned()
            .unwrap_or_else(|| match wl {
                Some(w) => format!("Odyssey {} nm", w as u32),
                None => format!("LI-COR Channel {}", c_idx + 1),
            });
        let plane = decode_ifd_plane(bytes, ifd, c_idx, 0, 0, Some(ch_name.clone()))?;
        cumulative_bytes = cumulative_bytes
            .checked_add(plane.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > max_decoded_bytes {
            return Err(CodecError::OutOfBounds);
        }
        planes.push(plane);
        channels.push(ChannelMeta {
            index: c_idx,
            id: format!("LICOR:Channel:{c_idx}"),
            name: ch_name,
            color_hex: color_for_wavelength(wl),
            excitation_nm: wl,
            emission_nm: wl,
            fluorophore: wl.map(|w| format!("IRDye {}", w as u32)),
            exposure_ms: None,
            display_min: None,
            display_max: None,
        });
    }

    let first_plane = &planes[0];
    let mut calibration = ifd0.calibration_from_resolution(bytes);
    if let Some(res_um) = xml_meta.resolution_um {
        calibration = PhysicalCalibration {
            size_x: Some(res_um),
            size_y: Some(res_um),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "licor_xml".to_string(),
        };
    }

    let mut metadata = BTreeMap::new();
    if !desc.is_empty() {
        metadata.insert("image_description".to_string(), desc);
    }
    if !sw.is_empty() {
        metadata.insert("software".to_string(), sw);
    }
    if let Some(inst) = xml_meta.instrument {
        metadata.insert("licor.instrument".to_string(), inst);
    }
    for (k, v) in xml_meta.kv {
        metadata.insert(format!("licor.{k}"), v);
    }

    Ok(DecodedImage {
        format: DetectedFormat::LicorTiff,
        name: name.to_string(),
        size_x: ifd0.width,
        size_y: ifd0.height,
        size_z: 1,
        size_c: planes.len(),
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: first_plane.source_pixel_type,
        effective_bit_depth: first_plane.effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: doc.inspect_pyramid_levels(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode a LI-COR Image Studio `.zip` archive containing embedded TIFF channel(s) and XML metadata.
pub fn decode_licor_zip(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| CodecError::Zip(e.to_string()))?;

    let mut tif_entries: Vec<(String, Vec<u8>)> = Vec::new();
    let mut xml_docs: Vec<(String, String)> = Vec::new();
    let mut total_extracted_bytes = 0usize;

    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| CodecError::Zip(e.to_string()))?;
        let entry_name = entry
            .name()
            .map_err(|e| CodecError::Zip(e.to_string()))?
            .into_owned();
        let lower = entry_name.to_ascii_lowercase();
        if lower.ends_with(".tif") || lower.ends_with(".tiff") {
            let remaining = MAX_DECODED_IMAGE_BYTES.saturating_sub(total_extracted_bytes);
            let mut data = Vec::new();
            entry
                .take((remaining as u64).saturating_add(1))
                .read_to_end(&mut data)
                .map_err(|e| CodecError::Zip(e.to_string()))?;
            if data.len() > remaining {
                return Err(CodecError::OutOfBounds);
            }
            total_extracted_bytes += data.len();
            tif_entries.push((entry_name, data));
        } else if lower.ends_with(".xml") {
            let remaining = MAX_LICOR_XML_BYTES
                .min(MAX_DECODED_IMAGE_BYTES.saturating_sub(total_extracted_bytes));
            let mut raw_xml = Vec::new();
            entry
                .take((remaining as u64).saturating_add(1))
                .read_to_end(&mut raw_xml)
                .map_err(|e| CodecError::Zip(e.to_string()))?;
            if raw_xml.len() > remaining {
                return Err(CodecError::OutOfBounds);
            }
            total_extracted_bytes += raw_xml.len();
            let text = String::from_utf8(raw_xml).map_err(|e| CodecError::Zip(e.to_string()))?;
            xml_docs.push((entry_name, text));
        }
    }

    if tif_entries.is_empty() {
        return Err(CodecError::Zip(
            "LI-COR .zip archive contains no embedded TIFF files".to_string(),
        ));
    }

    // Deterministic ordering across platforms
    tif_entries.sort_by(|a, b| a.0.cmp(&b.0));
    xml_docs.sort_by(|a, b| a.0.cmp(&b.0));

    let mut merged_meta = BTreeMap::new();
    let mut resolution_um: Option<f64> = None;
    let mut xml_wavelengths = Vec::new();
    let mut xml_channel_names = Vec::new();
    for (xml_name, xml_str) in &xml_docs {
        let parsed = parse_licor_xml(xml_str);
        if resolution_um.is_none() {
            resolution_um = parsed.resolution_um;
        }
        xml_wavelengths.extend(parsed.wavelengths);
        xml_channel_names.extend(parsed.channel_names);
        merged_meta.insert(format!("zip.xml.{xml_name}"), "parsed".to_string());
        for (k, v) in parsed.kv {
            merged_meta.insert(format!("licor.{k}"), v);
        }
    }

    let mut planes = Vec::new();
    let mut channels = Vec::new();
    let mut size_x = 0u32;
    let mut size_y = 0u32;
    let mut source_pixel_type = PixelType::U16;
    let mut effective_bit_depth = 16u8;
    let mut fallback_calibration = PhysicalCalibration::default();
    let mut cumulative_decoded_bytes = 0usize;

    for (entry_name, tif_bytes) in &tif_entries {
        let remaining_bytes = MAX_DECODED_IMAGE_BYTES.saturating_sub(cumulative_decoded_bytes);
        let remaining_planes = MAX_PLANES.saturating_sub(planes.len());
        if remaining_planes == 0 {
            return Err(CodecError::OutOfBounds);
        }
        let decoded = decode_licor_tiff_with_budget(
            tif_bytes,
            entry_name,
            remaining_bytes,
            remaining_planes,
        )?;
        if size_x == 0 {
            size_x = decoded.size_x;
            size_y = decoded.size_y;
            source_pixel_type = decoded.source_pixel_type;
            effective_bit_depth = decoded.effective_bit_depth;
            fallback_calibration = decoded.calibration;
        }
        for mut plane in decoded.planes {
            if planes.len() >= MAX_PLANES {
                return Err(CodecError::OutOfBounds);
            }
            cumulative_decoded_bytes = cumulative_decoded_bytes
                .checked_add(plane.pixels.byte_len())
                .ok_or(CodecError::OutOfBounds)?;
            if cumulative_decoded_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let c_idx = planes.len();
            plane.c = c_idx;
            plane.z = 0;
            plane.t = 0;
            let wl = xml_wavelengths
                .get(c_idx)
                .copied()
                .or_else(|| infer_licor_wavelength(entry_name));
            let ch_name = xml_channel_names
                .get(c_idx)
                .cloned()
                .or_else(|| plane.label.clone())
                .unwrap_or_else(|| entry_name.clone());
            plane.label = Some(ch_name.clone());
            channels.push(ChannelMeta {
                index: c_idx,
                id: format!("LICOR:ZIP:Channel:{c_idx}"),
                name: ch_name,
                color_hex: color_for_wavelength(wl),
                excitation_nm: wl,
                emission_nm: wl,
                fluorophore: wl.map(|w| format!("IRDye {}", w as u32)),
                exposure_ms: None,
                display_min: None,
                display_max: None,
            });
            planes.push(plane);
        }
    }

    let calibration = if let Some(res) = resolution_um {
        PhysicalCalibration {
            size_x: Some(res),
            size_y: Some(res),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "licor_zip_xml".to_string(),
        }
    } else {
        fallback_calibration
    };

    merged_meta.insert("zip.tiff_count".to_string(), tif_entries.len().to_string());
    merged_meta.insert("zip.xml_count".to_string(), xml_docs.len().to_string());

    Ok(DecodedImage {
        format: DetectedFormat::LicorZip,
        name: name.to_string(),
        size_x,
        size_y,
        size_z: 1,
        size_c: planes.len(),
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata: merged_meta,
        embedded_rois: Vec::new(),
    })
}
