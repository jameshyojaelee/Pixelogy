use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, estimate_ifd_decoded_bytes, TiffDocument, MAX_DECODED_IMAGE_BYTES,
    MAX_PLANES, TAG_IMAGE_DESCRIPTION,
};
use crate::types::{ChannelMeta, DecodedImage, DetectedFormat, PyramidLevelMeta};
use quick_xml::events::Event;
use quick_xml::reader::Reader;
use std::collections::BTreeMap;

#[derive(Debug, Clone, Default)]
pub struct QpiPageMeta {
    pub image_type: String,
    pub name: Option<String>,
    pub biomarker: Option<String>,
    pub fluorophore: Option<String>,
    pub color_hex: Option<String>,
    pub excitation_nm: Option<f64>,
    pub emission_nm: Option<f64>,
    pub exposure_ms: Option<f64>,
    pub signal_units: Option<String>,
}

fn parse_qpi_color(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.starts_with('#') && trimmed.len() == 7 {
        return Some(trimmed.to_ascii_uppercase());
    }
    let parts: Vec<u8> = trimmed
        .split(',')
        .filter_map(|p| p.trim().parse::<u8>().ok())
        .collect();
    if parts.len() >= 3 {
        Some(format!("#{:02X}{:02X}{:02X}", parts[0], parts[1], parts[2]))
    } else {
        None
    }
}

/// Parse Akoya / PerkinElmer `<PerkinElmer-QPI-ImageDescription>` per-page XML metadata.
pub fn parse_qpi_xml(xml: &str) -> Result<QpiPageMeta, CodecError> {
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut meta = QpiPageMeta::default();
    let mut stack: Vec<String> = Vec::new();

    loop {
        match reader
            .read_event()
            .map_err(|e| CodecError::XmlParse(e.to_string()))?
        {
            Event::Start(e) => {
                stack.push(e.local_name().into_inner().to_string());
            }
            Event::Text(t) => {
                let txt = t.into_inner().trim().to_string();
                if txt.is_empty() {
                    continue;
                }
                let current_tag = stack.last().map(String::as_str).unwrap_or("");
                let parent_tag = if stack.len() >= 2 {
                    stack[stack.len() - 2].as_str()
                } else {
                    ""
                };
                let is_top_level = parent_tag == "PerkinElmer-QPI-ImageDescription";
                match current_tag {
                    "ImageType" if is_top_level => meta.image_type = txt,
                    "Name" if is_top_level => meta.name = Some(txt),
                    "Biomarker" if is_top_level || meta.biomarker.is_none() => {
                        meta.biomarker = Some(txt);
                    }
                    "Fluorophore" | "Fluorescence"
                        if is_top_level || meta.fluorophore.is_none() =>
                    {
                        meta.fluorophore = Some(txt);
                    }
                    "Color" if is_top_level || meta.color_hex.is_none() => {
                        meta.color_hex = parse_qpi_color(&txt);
                    }
                    "ExcitationWavelength" | "Excitation"
                        if is_top_level || meta.excitation_nm.is_none() =>
                    {
                        meta.excitation_nm = txt.parse::<f64>().ok();
                    }
                    "EmissionWavelength" | "Emission" | "Wavelength"
                        if is_top_level || meta.emission_nm.is_none() =>
                    {
                        meta.emission_nm = txt.parse::<f64>().ok();
                    }
                    "ExposureTime" if is_top_level || meta.exposure_ms.is_none() => {
                        // Akoya/PerkinElmer QPTIFF stores ExposureTime consistently in microseconds.
                        if let Ok(us) = txt.parse::<f64>() {
                            meta.exposure_ms = Some(us / 1_000.0);
                        }
                    }
                    "SignalUnits" if is_top_level || meta.signal_units.is_none() => {
                        meta.signal_units = Some(txt);
                    }
                    _ => {}
                }
            }
            Event::End(_) => {
                stack.pop();
            }
            Event::Eof => break,
            _ => {}
        }
    }

    Ok(meta)
}

/// Decode an Akoya / PerkinElmer `.qptiff` multiplex BigTIFF slide.
pub fn decode_qptiff(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let base_w = doc.ifds[0].width;
    let base_h = doc.ifds[0].height;

    let mut full_res_pages: Vec<(usize, QpiPageMeta)> = Vec::new();
    let mut pyramid_levels: Vec<PyramidLevelMeta> = Vec::new();
    let mut seen_pyramid_dims = Vec::new();
    let mut associated_images = Vec::new();

    for (idx, ifd) in doc.ifds.iter().enumerate() {
        let qpi = ifd
            .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
            .and_then(|xml| parse_qpi_xml(&xml).ok())
            .unwrap_or_default();

        let img_type_lower = qpi.image_type.to_ascii_lowercase();
        let is_associated = matches!(
            img_type_lower.as_str(),
            "thumbnail" | "macro" | "label" | "overview"
        );
        let is_reduced = img_type_lower == "reducedresolution"
            || (ifd.new_subfile_type & 1) != 0
            || (!is_associated && (ifd.width < base_w || ifd.height < base_h));

        if is_associated {
            associated_images.push(format!(
                "{}({}x{},ifd={idx})",
                qpi.image_type, ifd.width, ifd.height
            ));
        } else if is_reduced {
            if !seen_pyramid_dims.contains(&(ifd.width, ifd.height)) {
                seen_pyramid_dims.push((ifd.width, ifd.height));
                pyramid_levels.push(PyramidLevelMeta {
                    level: pyramid_levels.len() + 1,
                    width: ifd.width,
                    height: ifd.height,
                    tile_width: ifd.tile_width,
                    tile_height: ifd.tile_height,
                    ifd_index: Some(idx),
                });
            }
        } else {
            full_res_pages.push((idx, qpi));
        }
    }

    // Ensure level 0 is at the front of pyramid_levels
    pyramid_levels.insert(
        0,
        PyramidLevelMeta {
            level: 0,
            width: base_w,
            height: base_h,
            tile_width: doc.ifds[0].tile_width,
            tile_height: doc.ifds[0].tile_height,
            ifd_index: Some(0),
        },
    );

    // Also attach SubIFDs from IFD0 if present
    if let Some(subs) = doc.sub_ifds.get(&0) {
        for sub in subs {
            if !seen_pyramid_dims.contains(&(sub.width, sub.height)) {
                seen_pyramid_dims.push((sub.width, sub.height));
                pyramid_levels.push(PyramidLevelMeta {
                    level: pyramid_levels.len(),
                    width: sub.width,
                    height: sub.height,
                    tile_width: sub.tile_width,
                    tile_height: sub.tile_height,
                    ifd_index: None,
                });
            }
        }
    }

    if full_res_pages.is_empty() {
        full_res_pages.push((0, QpiPageMeta::default()));
    }
    if full_res_pages.len() > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let mut planes = Vec::with_capacity(full_res_pages.len());
    let mut channels = Vec::with_capacity(full_res_pages.len());
    let mut cumulative_bytes = 0usize;

    for (c_idx, (ifd_idx, qpi)) in full_res_pages.into_iter().enumerate() {
        let ifd = &doc.ifds[ifd_idx];
        let est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes
            .checked_add(est)
            .is_none_or(|tot| tot > MAX_DECODED_IMAGE_BYTES)
        {
            return Err(CodecError::OutOfBounds);
        }
        let marker_name = qpi
            .biomarker
            .clone()
            .or(qpi.name.clone())
            .unwrap_or_else(|| format!("Marker {}", c_idx + 1));
        let plane = decode_ifd_plane(bytes, ifd, c_idx, 0, 0, Some(marker_name.clone()))?;
        cumulative_bytes = cumulative_bytes
            .checked_add(plane.pixels.byte_len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        planes.push(plane);
        channels.push(ChannelMeta {
            index: c_idx,
            id: format!("QPTIFF:Channel:{c_idx}"),
            name: marker_name,
            color_hex: qpi.color_hex,
            excitation_nm: qpi.excitation_nm,
            emission_nm: qpi.emission_nm,
            fluorophore: qpi.fluorophore,
            exposure_ms: qpi.exposure_ms,
            display_min: None,
            display_max: None,
        });
    }

    let first_plane = &planes[0];
    let mut metadata = BTreeMap::new();
    metadata.insert("is_bigtiff".to_string(), doc.is_bigtiff.to_string());
    metadata.insert("ifd_count".to_string(), doc.ifds.len().to_string());
    if !associated_images.is_empty() {
        metadata.insert(
            "qptiff.associated_images".to_string(),
            associated_images.join("; "),
        );
    }

    Ok(DecodedImage {
        format: DetectedFormat::AkoyaQpTiff,
        name: name.to_string(),
        size_x: base_w,
        size_y: base_h,
        size_z: 1,
        size_c: planes.len(),
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: first_plane.source_pixel_type,
        effective_bit_depth: first_plane.effective_bit_depth,
        calibration: doc.ifds[0].calibration_from_resolution(bytes),
        channels,
        pyramid_levels,
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
