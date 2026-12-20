use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, decode_ifd_tile, estimate_ifd_decoded_bytes, TiffDocument,
    MAX_DECODED_IMAGE_BYTES, TAG_IMAGE_DESCRIPTION,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PyramidLevelMeta,
};
use std::collections::BTreeMap;

/// Parse Aperio `.svs` pipe-delimited `ImageDescription` metadata into a sorted key-value map.
pub fn parse_aperio_description(desc: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    let mut parts = desc.split('|');
    if let Some(header) = parts.next() {
        let trimmed = header.trim();
        if !trimmed.is_empty() {
            map.insert("header".to_string(), trimmed.to_string());
        }
    }
    for part in parts {
        if let Some((k, v)) = part.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() {
                map.insert(key.to_string(), val.to_string());
            }
        }
    }
    map
}

/// Decode a single tile from an Aperio `.svs` IFD (supports JPEG `Compression=7` via `zune-jpeg`
/// and Aperio JPEG 2000 `33003` YCbCr / `33005` RGB via `hayro-jpeg2000`, with zero LGPL OpenSlide).
pub fn decode_svs_tile(
    bytes: &[u8],
    ifd_index: usize,
    tile_index: usize,
) -> Result<ImagePlane, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd = doc.ifds.get(ifd_index).ok_or(CodecError::OutOfBounds)?;
    decode_ifd_tile(bytes, ifd, tile_index)
}

/// Decode an Aperio `.svs` whole-slide pathology TIFF (metadata, pyramid levels, and baseline image).
pub fn decode_svs(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let base = &doc.ifds[0];
    let desc0 = base
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default();
    let aperio_kv = parse_aperio_description(&desc0);

    let mut calibration = if let Some(mpp) = aperio_kv
        .get("MPP")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0)
    {
        PhysicalCalibration {
            size_x: Some(mpp),
            size_y: Some(mpp),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "aperio_svs_mpp".to_string(),
        }
    } else {
        base.calibration_from_resolution(bytes)
    };

    let mut pyramid_levels = vec![PyramidLevelMeta {
        level: 0,
        width: base.width,
        height: base.height,
        tile_width: base.tile_width,
        tile_height: base.tile_height,
        ifd_index: Some(0),
    }];
    let mut associated = Vec::new();
    let mut thumbnail_ifd_index: Option<usize> = None;

    for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
        let d = ifd
            .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
            .unwrap_or_default()
            .to_ascii_lowercase();
        if d.contains("label") {
            associated.push(format!("label({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if d.contains("macro") {
            associated.push(format!("macro({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if idx == 1 && !ifd.is_tiled() {
            thumbnail_ifd_index = Some(idx);
            associated.push(format!("thumbnail({}x{},ifd={idx})", ifd.width, ifd.height));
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

    // Select the highest-resolution pyramid IFD that fits within MAX_DECODED_IMAGE_BYTES.
    // Level 0 is always tried first when it fits; gigapixel slides (>512 MiB at Level 0)
    // automatically fall back to the highest-resolution pyramid level (or thumbnail) that fits.
    let mut candidates: Vec<(Option<usize>, usize, u64)> = pyramid_levels
        .iter()
        .filter_map(|pl| {
            let ifd_idx = pl.ifd_index?;
            let area = u64::from(pl.width).saturating_mul(u64::from(pl.height));
            Some((Some(pl.level), ifd_idx, area))
        })
        .collect();
    candidates.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let selected = candidates
        .iter()
        .find(|&&(_, ifd_idx, _)| {
            doc.ifds
                .get(ifd_idx)
                .and_then(estimate_ifd_decoded_bytes)
                .is_some_and(|b| b <= MAX_DECODED_IMAGE_BYTES)
        })
        .map(|&(lvl, ifd_idx, _)| (lvl, ifd_idx))
        .or_else(|| {
            thumbnail_ifd_index.and_then(|ifd_idx| {
                doc.ifds
                    .get(ifd_idx)
                    .and_then(estimate_ifd_decoded_bytes)
                    .filter(|&b| b <= MAX_DECODED_IMAGE_BYTES)
                    .map(|_| (None, ifd_idx))
            })
        });

    let (chosen_level, chosen_ifd_idx) = selected.ok_or(CodecError::OutOfBounds)?;
    let chosen_ifd = &doc.ifds[chosen_ifd_idx];
    let plane_label = match chosen_level {
        Some(lvl) => format!("SVS Level {lvl}"),
        None => "SVS Thumbnail Fallback".to_string(),
    };
    let baseline_plane = decode_ifd_plane(bytes, chosen_ifd, 0, 0, 0, Some(plane_label))?;

    if chosen_ifd.width != base.width || chosen_ifd.height != base.height {
        if let (Some(sx), true) = (calibration.size_x, chosen_ifd.width > 0) {
            calibration.size_x = Some(sx * (f64::from(base.width) / f64::from(chosen_ifd.width)));
        }
        if let (Some(sy), true) = (calibration.size_y, chosen_ifd.height > 0) {
            calibration.size_y = Some(sy * (f64::from(base.height) / f64::from(chosen_ifd.height)));
        }
    }

    let source_pixel_type = baseline_plane.source_pixel_type;
    let effective_bit_depth = baseline_plane.effective_bit_depth;
    let spp = usize::from(baseline_plane.samples_per_pixel);

    let channels = (0..spp)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("SVS:Channel:{i}"),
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

    let mut metadata = BTreeMap::new();
    for (k, v) in aperio_kv {
        metadata.insert(format!("aperio.{k}"), v);
    }
    metadata.insert("svs.compression".to_string(), base.compression.to_string());
    metadata.insert("svs.ifd_count".to_string(), doc.ifds.len().to_string());
    metadata.insert(
        "svs.decoded_pyramid_level".to_string(),
        match chosen_level {
            Some(lvl) => lvl.to_string(),
            None => "thumbnail".to_string(),
        },
    );
    metadata.insert(
        "svs.decoded_ifd_index".to_string(),
        chosen_ifd_idx.to_string(),
    );
    metadata.insert("svs.full_res_width".to_string(), base.width.to_string());
    metadata.insert("svs.full_res_height".to_string(), base.height.to_string());
    if !associated.is_empty() {
        metadata.insert("svs.associated_images".to_string(), associated.join("; "));
    }

    Ok(DecodedImage {
        format: DetectedFormat::AperioSvs,
        name: name.to_string(),
        size_x: chosen_ifd.width,
        size_y: chosen_ifd.height,
        size_z: 1,
        size_c: spp,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels,
        pyramid_levels,
        planes: vec![baseline_plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
