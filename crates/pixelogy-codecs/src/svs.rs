use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_tile, estimate_ifd_decoded_bytes, physical_um_per_px, TiffBytesSource, TiffDocument,
    TiffIfd, TiffSource, MAX_DECODED_IMAGE_BYTES, TAG_IMAGE_DESCRIPTION,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PyramidLevelMeta,
};
use std::collections::BTreeMap;

/// Structural WSI pyramid level classification for Aperio `.svs` IFDs.
///
/// Rejects associated images (`label`, `macro`, `overview`, `thumbnail`), untiled IFDs on
/// real whole-slide images (`base > 512 px`), and any IFD whose aspect ratio deviates by more
/// than 5% from Level 0 (catching blank-description barcode/macro pages).
pub(crate) fn is_structural_svs_pyramid_level(
    base: &TiffIfd,
    ifd: &TiffIfd,
    idx: usize,
    desc_lower: &str,
) -> bool {
    if desc_lower.contains("label")
        || desc_lower.contains("macro")
        || desc_lower.contains("overview")
        || desc_lower.contains("thumbnail")
    {
        return false;
    }
    if idx == 1 && !ifd.is_tiled() {
        return false;
    }
    if ifd.width == 0 || ifd.height == 0 || ifd.width >= base.width || ifd.height >= base.height {
        return false;
    }
    // Real whole-slide pathology images (>512px) store pyramid tiers strictly as tiled IFDs.
    // Untiled pages on WSI slides are associated images (label/macro/thumbnail), even when
    // ImageDescription is blank or stripped.
    if (base.width > 512 || base.height > 512) && !ifd.is_tiled() {
        return false;
    }
    // Aspect ratio parity against Level 0 (<= 5% relative tolerance or <= 1.5 px integer-rounding slack).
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
    decode_svs_source(&mut TiffBytesSource(bytes), &doc, name)
}

/// Decode SVS from any TIFF source, reading only headers and the chosen pyramid level.
pub(crate) fn decode_svs_source(
    source: &mut impl TiffSource,
    doc: &TiffDocument,
    name: &str,
) -> Result<DecodedImage, CodecError> {
    let base = &doc.ifds[0];
    let desc0 = source
        .ascii(base, TAG_IMAGE_DESCRIPTION)?
        .unwrap_or_default();
    let aperio_kv = parse_aperio_description(&desc0);

    let mut calibration = if let Some(mpp) = aperio_kv
        .get("MPP")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|&v| v > 0.0 && v.is_finite())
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
        source.calibration(base)?
    };

    let base_calibration_um = physical_um_per_px(&calibration);
    let mut pyramid_levels = vec![PyramidLevelMeta {
        level: 0,
        width: base.width,
        height: base.height,
        tile_width: base.tile_width,
        tile_height: base.tile_height,
        ifd_index: Some(0),
    }];
    let mut associated = Vec::new();

    for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
        let d = source
            .ascii(ifd, TAG_IMAGE_DESCRIPTION)?
            .unwrap_or_default()
            .to_ascii_lowercase();
        if d.contains("label") {
            associated.push(format!("label({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if d.contains("macro") {
            associated.push(format!("macro({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if d.contains("overview") {
            associated.push(format!("overview({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if d.contains("thumbnail") || (idx == 1 && !ifd.is_tiled()) {
            associated.push(format!("thumbnail({}x{},ifd={idx})", ifd.width, ifd.height));
        } else if is_structural_svs_pyramid_level(base, ifd, idx, &d) {
            let level = pyramid_levels.len();
            pyramid_levels.push(PyramidLevelMeta {
                level,
                width: ifd.width,
                height: ifd.height,
                tile_width: ifd.tile_width,
                tile_height: ifd.tile_height,
                ifd_index: Some(idx),
            });
        } else {
            associated.push(format!(
                "unclassified_associated({}x{},ifd={idx})",
                ifd.width, ifd.height
            ));
        }
    }

    // Select the highest-resolution validated pyramid IFD that fits within MAX_DECODED_IMAGE_BYTES.
    // Never fall back to untiled thumbnail/associated images.
    let mut candidates: Vec<(usize, usize, u64)> = pyramid_levels
        .iter()
        .filter_map(|pl| {
            let ifd_idx = pl.ifd_index?;
            let area = u64::from(pl.width).saturating_mul(u64::from(pl.height));
            Some((pl.level, ifd_idx, area))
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
        .map(|&(lvl, ifd_idx, _)| (lvl, ifd_idx));

    let (chosen_level, chosen_ifd_idx) = selected.ok_or_else(|| {
        CodecError::UnsupportedFormat(
            "SVS pyramid levels exceed single-plane decode limit (512 MiB) and no valid reduced pyramid level fits; use tiled read_pyramid_tile_path on Level 0".to_string(),
        )
    })?;
    let chosen_ifd = &doc.ifds[chosen_ifd_idx];
    let plane_label = format!("SVS Level {chosen_level}");
    let baseline_plane = source.plane(chosen_ifd, 0, Some(plane_label))?;

    let downsample_factor = if chosen_ifd.width > 0 {
        (f64::from(base.width) / f64::from(chosen_ifd.width)).max(1.0)
    } else {
        1.0
    };
    let downsampled_fallback =
        chosen_level > 0 || chosen_ifd.width != base.width || chosen_ifd.height != base.height;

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
        chosen_level.to_string(),
    );
    metadata.insert(
        "svs.decoded_ifd_index".to_string(),
        chosen_ifd_idx.to_string(),
    );
    metadata.insert(
        "svs.downsample_factor".to_string(),
        format!("{downsample_factor:.6}"),
    );
    metadata.insert(
        "svs.downsampled_fallback".to_string(),
        if downsampled_fallback {
            "true"
        } else {
            "false"
        }
        .to_string(),
    );
    if let Some(base_um) = base_calibration_um {
        metadata.insert(
            "svs.full_res_um_per_px".to_string(),
            format!("{base_um:.6}"),
        );
    }
    if let Some(eff_um) = physical_um_per_px(&calibration) {
        metadata.insert(
            "svs.effective_um_per_px".to_string(),
            format!("{eff_um:.6}"),
        );
    }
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
