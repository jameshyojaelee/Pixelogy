//! Pure-Rust clean-room Hamamatsu NanoZoomer `.ndpi` whole-slide pathology decoder.
//!
//! `.ndpi` slides are Classic TIFF / BigTIFF containers with Hamamatsu private tags
//! (`65420` format flag, `65421` source lens magnification, `65422..65424` stage offsets in nm,
//! `65449` key=value slide metadata) and JPEG-compressed pyramid levels alongside macro/map
//! associated images. Decodes pyramids and on-demand tiles with zero LGPL OpenSlide linkage.

use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_tile, estimate_ifd_decoded_bytes, physical_um_per_px, TiffBytesSource, TiffDocument,
    TiffIfd, TiffSource, MAX_DECODED_IMAGE_BYTES, TAG_IMAGE_DESCRIPTION,
};
use crate::types::{ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PyramidLevelMeta};
use std::collections::BTreeMap;

/// Hamamatsu private TIFF tags.
pub const TAG_NDPI_FORMAT_FLAG: u16 = 65420;
pub const TAG_NDPI_SOURCE_LENS: u16 = 65421;
pub const TAG_NDPI_X_OFFSET_NM: u16 = 65422;
pub const TAG_NDPI_Y_OFFSET_NM: u16 = 65423;
pub const TAG_NDPI_Z_OFFSET_NM: u16 = 65424;
pub const TAG_NDPI_REFERENCE: u16 = 65427;
pub const TAG_NDPI_METADATA_STR: u16 = 65449;

fn parse_ndpi_kv(raw: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim();
            let val = v.trim();
            if !key.is_empty() && !val.is_empty() {
                map.insert(key.to_string(), val.to_string());
            }
        }
    }
    map
}

/// Structural WSI pyramid level classification for Hamamatsu `.ndpi` IFDs.
///
/// Unlike Aperio `.svs`, real Hamamatsu `.ndpi` slides routinely store pyramid tiers as stripped
/// (non-tiled) JPEG/TIFF IFDs alongside tiled levels, distinguished from macro/map/label pages by
/// positive `SourceLens` (`65421`), `NewSubfileType & 1`, and Level-0 aspect-ratio parity.
pub(crate) fn is_structural_ndpi_pyramid_level(
    base: &TiffIfd,
    ifd: &TiffIfd,
    desc_lower: &str,
    source_lens: Option<f64>,
) -> bool {
    if desc_lower.contains("label")
        || desc_lower.contains("macro")
        || desc_lower.contains("map")
        || desc_lower.contains("overview")
        || desc_lower.contains("thumbnail")
    {
        return false;
    }
    if let Some(lens) = source_lens {
        if !lens.is_finite() || lens <= 0.0 {
            return false;
        }
    }
    if ifd.width == 0 || ifd.height == 0 || ifd.width >= base.width || ifd.height >= base.height {
        return false;
    }
    let has_pyramid_signal = ifd.is_tiled()
        || (ifd.new_subfile_type & 1) != 0
        || source_lens.is_some_and(|l| l.is_finite() && l > 0.0);
    if !has_pyramid_signal {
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

fn is_ndpi_associated_ifd(
    source: &mut impl TiffSource,
    base: &TiffIfd,
    ifd: &TiffIfd,
    _idx: usize,
) -> Result<Option<&'static str>, CodecError> {
    let desc_lower = source
        .ascii(ifd, TAG_IMAGE_DESCRIPTION)?
        .unwrap_or_default()
        .to_ascii_lowercase();
    if desc_lower.contains("macro") {
        return Ok(Some("macro"));
    }
    if desc_lower.contains("label") {
        return Ok(Some("label"));
    }
    if desc_lower.contains("map") || desc_lower.contains("overview") {
        return Ok(Some("map"));
    }
    if desc_lower.contains("thumbnail") {
        return Ok(Some("thumbnail"));
    }
    let source_lens = source.number(ifd, TAG_NDPI_SOURCE_LENS)?;
    if let Some(lens) = source_lens {
        // Hamamatsu convention: -1.0 = macro image, -2.0 = map image, <= 0 = non-pyramid associated.
        if (lens + 1.0).abs() < 1e-6 {
            return Ok(Some("macro"));
        }
        if (lens + 2.0).abs() < 1e-6 {
            return Ok(Some("map"));
        }
        if lens <= 0.0 {
            return Ok(Some("associated"));
        }
    }
    if !is_structural_ndpi_pyramid_level(base, ifd, &desc_lower, source_lens) {
        return Ok(Some("unclassified_associated"));
    }
    Ok(None)
}

/// Decode a single tile from a Hamamatsu `.ndpi` IFD.
pub fn decode_ndpi_tile(
    bytes: &[u8],
    ifd_index: usize,
    tile_index: usize,
) -> Result<ImagePlane, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd = doc.ifds.get(ifd_index).ok_or(CodecError::OutOfBounds)?;
    decode_ifd_tile(bytes, ifd, tile_index)
}

/// Decode a Hamamatsu `.ndpi` whole-slide pathology TIFF (metadata, pyramid tiers, and bounded baseline plane).
pub fn decode_ndpi(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    decode_ndpi_source(&mut TiffBytesSource(bytes), &doc, name)
}

/// Decode NDPI from any TIFF source, reading only headers and the chosen pyramid level.
pub(crate) fn decode_ndpi_source(
    source: &mut impl TiffSource,
    doc: &TiffDocument,
    name: &str,
) -> Result<DecodedImage, CodecError> {
    let base = &doc.ifds[0];

    let mut calibration = source.calibration(base)?;
    if physical_um_per_px(&calibration).is_some() {
        calibration.source = "hamamatsu_ndpi_resolution".to_string();
    }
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
        if let Some(kind) = is_ndpi_associated_ifd(source, base, ifd, idx)? {
            associated.push(format!("{kind}({}x{},ifd={idx})", ifd.width, ifd.height));
        } else {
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
            "NDPI pyramid levels exceed single-plane decode limit (512 MiB) and no valid reduced pyramid level fits; use tiled read_pyramid_tile_path on Level 0"
                .to_string(),
        )
    })?;
    let chosen_ifd = &doc.ifds[chosen_ifd_idx];
    let plane_label = format!("NDPI Level {chosen_level}");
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
            id: format!("NDPI:Channel:{i}"),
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
    if let Some(lens) = source.number(base, TAG_NDPI_SOURCE_LENS)? {
        if lens > 0.0 && lens.is_finite() {
            metadata.insert("ndpi.source_lens".to_string(), format!("{lens:.2}"));
        }
    }
    if let Some(meta_raw) = source.ascii(base, TAG_NDPI_METADATA_STR)? {
        for (k, v) in parse_ndpi_kv(&meta_raw) {
            // Keep technical optics fields only (never pass raw patient/reference strings blindly).
            let kl = k.to_ascii_lowercase();
            if kl.contains("objective")
                || kl.contains("lens")
                || kl.contains("scanner")
                || kl.contains("model")
            {
                metadata.insert(format!("ndpi.{k}"), v);
            }
        }
    }
    metadata.insert("ndpi.compression".to_string(), base.compression.to_string());
    metadata.insert("ndpi.ifd_count".to_string(), doc.ifds.len().to_string());
    metadata.insert(
        "ndpi.decoded_pyramid_level".to_string(),
        chosen_level.to_string(),
    );
    metadata.insert(
        "ndpi.decoded_ifd_index".to_string(),
        chosen_ifd_idx.to_string(),
    );
    metadata.insert(
        "ndpi.downsample_factor".to_string(),
        format!("{downsample_factor:.6}"),
    );
    metadata.insert(
        "ndpi.downsampled_fallback".to_string(),
        if downsampled_fallback {
            "true"
        } else {
            "false"
        }
        .to_string(),
    );
    if let Some(base_um) = base_calibration_um {
        metadata.insert(
            "ndpi.full_res_um_per_px".to_string(),
            format!("{base_um:.6}"),
        );
    }
    if let Some(eff_um) = physical_um_per_px(&calibration) {
        metadata.insert(
            "ndpi.effective_um_per_px".to_string(),
            format!("{eff_um:.6}"),
        );
    }
    metadata.insert("ndpi.full_res_width".to_string(), base.width.to_string());
    metadata.insert("ndpi.full_res_height".to_string(), base.height.to_string());
    if !associated.is_empty() {
        metadata.insert("ndpi.associated_images".to_string(), associated.join("; "));
    }

    Ok(DecodedImage {
        format: DetectedFormat::HamamatsuNdpi,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sniff_format;
    use crate::tiff_io::{
        COMPRESSION_NONE, TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
        TAG_PHOTOMETRIC, TAG_RESOLUTION_UNIT, TAG_ROWS_PER_STRIP, TAG_SAMPLES_PER_PIXEL,
        TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_X_RESOLUTION, TAG_Y_RESOLUTION, TYPE_FLOAT,
        TYPE_LONG, TYPE_RATIONAL, TYPE_SHORT,
    };

    fn build_synthetic_ndpi(width: u32, height: u32, include_macro: bool) -> Vec<u8> {
        // Minimal Little-Endian Classic TIFF with Hamamatsu NDPI tags + cm resolution (40000 px/cm = 0.25 um/px).
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset = 8

        let pixel_bytes = vec![180u8; (width * height * 3) as usize];
        let macro_w = 16u32;
        let macro_h = 8u32;
        let macro_bytes = vec![42u8; (macro_w * macro_h * 3) as usize];

        let num_entries: u16 = 14;
        let ifd0_size = 2 + usize::from(num_entries) * 12 + 4;
        let extra_off = 8 + ifd0_size;

        let bps_off = extra_off as u32; // 6 bytes
        let xres_off = bps_off + 8; // 8 bytes
        let yres_off = xres_off + 8; // 8 bytes
        let data0_off = yres_off + 8;
        let ifd1_off = if include_macro {
            data0_off + pixel_bytes.len() as u32
        } else {
            0
        };

        out.extend_from_slice(&num_entries.to_le_bytes());
        let mut write_entry = |tag: u16, ty: u16, cnt: u32, val: u32| {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&cnt.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        };
        write_entry(TAG_IMAGE_WIDTH, TYPE_LONG, 1, width);
        write_entry(TAG_IMAGE_LENGTH, TYPE_LONG, 1, height);
        write_entry(TAG_BITS_PER_SAMPLE, TYPE_SHORT, 3, bps_off);
        write_entry(TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(COMPRESSION_NONE));
        write_entry(TAG_PHOTOMETRIC, TYPE_SHORT, 1, 2); // RGB
        write_entry(TAG_STRIP_OFFSETS, TYPE_LONG, 1, data0_off);
        write_entry(TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 3);
        write_entry(TAG_ROWS_PER_STRIP, TYPE_LONG, 1, height);
        write_entry(
            TAG_STRIP_BYTE_COUNTS,
            TYPE_LONG,
            1,
            pixel_bytes.len() as u32,
        );
        write_entry(TAG_X_RESOLUTION, TYPE_RATIONAL, 1, xres_off);
        write_entry(TAG_Y_RESOLUTION, TYPE_RATIONAL, 1, yres_off);
        write_entry(TAG_RESOLUTION_UNIT, TYPE_SHORT, 1, 3); // cm
        write_entry(TAG_NDPI_FORMAT_FLAG, TYPE_LONG, 1, 1);
        write_entry(TAG_NDPI_SOURCE_LENS, TYPE_FLOAT, 1, 40.0f32.to_bits());
        out.extend_from_slice(&ifd1_off.to_le_bytes());

        // Extra values
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // pad to 8
        out.extend_from_slice(&40_000u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&40_000u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&pixel_bytes);

        if include_macro {
            let m_entries: u16 = 10;
            let m_size = 2 + usize::from(m_entries) * 12 + 4;
            let m_bps_off = ifd1_off + m_size as u32;
            let m_data_off = m_bps_off + 8;
            out.extend_from_slice(&m_entries.to_le_bytes());
            let mut we2 = |tag: u16, ty: u16, cnt: u32, val: u32| {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            };
            we2(TAG_IMAGE_WIDTH, TYPE_LONG, 1, macro_w);
            we2(TAG_IMAGE_LENGTH, TYPE_LONG, 1, macro_h);
            we2(TAG_BITS_PER_SAMPLE, TYPE_SHORT, 3, m_bps_off);
            we2(TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(COMPRESSION_NONE));
            we2(TAG_PHOTOMETRIC, TYPE_SHORT, 1, 2);
            we2(TAG_STRIP_OFFSETS, TYPE_LONG, 1, m_data_off);
            we2(TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 3);
            we2(TAG_ROWS_PER_STRIP, TYPE_LONG, 1, macro_h);
            we2(
                TAG_STRIP_BYTE_COUNTS,
                TYPE_LONG,
                1,
                macro_bytes.len() as u32,
            );
            we2(TAG_NDPI_SOURCE_LENS, TYPE_FLOAT, 1, (-1.0f32).to_bits());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&8u16.to_le_bytes());
            out.extend_from_slice(&8u16.to_le_bytes());
            out.extend_from_slice(&8u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&macro_bytes);
        }
        out
    }

    #[test]
    fn sniffs_and_decodes_hamamatsu_ndpi_with_calibration_and_filters_macro_ifd() {
        let bytes = build_synthetic_ndpi(32, 24, true);
        let sniff = sniff_format(&bytes, Some("slide.ndpi"));
        assert_eq!(sniff.format, DetectedFormat::HamamatsuNdpi);
        assert!(!sniff.requires_external_bridge);

        let img = decode_ndpi(&bytes, "slide.ndpi").expect("decode_ndpi");
        assert_eq!(img.format, DetectedFormat::HamamatsuNdpi);
        assert_eq!(img.size_x, 32);
        assert_eq!(img.size_y, 24);
        assert_eq!(img.size_c, 3);
        assert_eq!(img.pyramid_levels.len(), 1);
        assert!((img.calibration.size_x.unwrap() - 0.25).abs() < 1e-6);
        assert_eq!(
            img.metadata.get("ndpi.source_lens").map(String::as_str),
            Some("40.00")
        );
        assert!(img
            .metadata
            .get("ndpi.associated_images")
            .is_some_and(|s| s.contains("macro(16x8,ifd=1)")));
    }
}
