//! Dynamic multi-resolution WSI pyramid inspection and bounded on-demand tile streaming
//! for Classic TIFF, BigTIFF, OME-TIFF (`SubIFDs`), Aperio `.svs`, and Akoya `.qptiff`.
//!
//! For tiled multi-resolution pyramids (e.g. gigapixel Aperio `.svs` Level 0 > 512 MiB),
//! `read_pyramid_tile_bytes` / `read_pyramid_tile_path` decodes ONLY the intersecting
//! native TIFF tiles without ever allocating the full Level-0 image buffer.

use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, decode_ifd_tile_with_offset, estimate_ifd_decoded_bytes, TiffDocument,
    TiffIfd, MAX_DECODED_IMAGE_BYTES, TAG_IMAGE_DESCRIPTION, TAG_JPEG_TABLES, TAG_TILE_BYTE_COUNTS,
    TAG_TILE_OFFSETS,
};
#[cfg(not(target_arch = "wasm32"))]
use crate::tiff_io::{decode_ifd_plane_reader, decode_ifd_tile_reader, MAX_SNIFF_DESC_BYTES};
use crate::types::{PixelBuffer, PixelType};
use serde::{Deserialize, Serialize};
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Read, Seek, SeekFrom};

/// Maximum tile width/height allowed per on-demand pyramid tile request.
pub const MAX_PYRAMID_TILE_SIZE: u32 = 4096;

/// Maximum number of native TIFF tiles allowed to intersect a single pyramid crop request.
pub const MAX_PYRAMID_INTERSECTING_TILES: usize = 65_536;

/// Metadata for a single resolution level in a multi-resolution image pyramid.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PyramidLevelInfo {
    pub level: usize,
    pub width: u32,
    pub height: u32,
    pub downsample: f64,
    pub tile_width: u32,
    pub tile_height: u32,
    pub tile_size: u32,
    pub samples_per_pixel: u16,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub ifd_index: Option<usize>,
    pub sub_ifd_index: Option<usize>,
}

/// Decoded bounded pixel tile returned by `read_pyramid_tile_*`.
#[derive(Debug, Clone)]
pub struct PyramidTileData {
    pub level: usize,
    pub tile_x: u32,
    pub tile_y: u32,
    pub width: u32,
    pub height: u32,
    pub downsample: f64,
    pub samples_per_pixel: u16,
    pub source_pixel_type: PixelType,
    pub effective_bit_depth: u8,
    pub pixels: PixelBuffer,
}

#[derive(Debug, Clone, Copy)]
enum IfdLocator {
    Main(usize),
    SubOf0(usize),
}

fn is_tiff_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 4 {
        return false;
    }
    match &bytes[0..2] {
        b"II" => {
            let v = u16::from_le_bytes([bytes[2], bytes[3]]);
            v == 42 || v == 43
        }
        b"MM" => {
            let v = u16::from_be_bytes([bytes[2], bytes[3]]);
            v == 42 || v == 43
        }
        _ => false,
    }
}

fn is_associated_non_pyramid_desc(
    desc_lower: &str,
    ifd: &TiffIfd,
    idx: usize,
    is_aperio: bool,
) -> bool {
    if desc_lower.contains("label")
        || desc_lower.contains("macro")
        || desc_lower.contains("overview")
        || desc_lower.contains("thumbnail")
    {
        return true;
    }
    if is_aperio && idx == 1 && !ifd.is_tiled() {
        return true;
    }
    false
}

fn is_associated_non_pyramid_ifd(bytes: &[u8], ifd: &TiffIfd, idx: usize, is_aperio: bool) -> bool {
    let d = ifd
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default()
        .to_ascii_lowercase();
    is_associated_non_pyramid_desc(&d, ifd, idx, is_aperio)
}

fn ifd_pixel_info(ifd: &TiffIfd) -> Result<(PixelType, u8), CodecError> {
    let predecoded = matches!(
        ifd.compression,
        crate::tiff_io::COMPRESSION_JPEG
            | crate::tiff_io::COMPRESSION_APERIO_J2K_YCBCR
            | crate::tiff_io::COMPRESSION_APERIO_J2K_RGB
    );
    if predecoded {
        Ok((PixelType::U8, 8))
    } else {
        let pt = ifd.pixel_type()?;
        let bd = ifd.effective_bit_depth()?;
        Ok((pt, bd))
    }
}

fn collect_tiff_pyramid_levels(
    bytes: &[u8],
    doc: &TiffDocument,
) -> Result<Vec<(PyramidLevelInfo, IfdLocator)>, CodecError> {
    let base = doc
        .ifds
        .first()
        .ok_or_else(|| CodecError::MalformedHeader("TIFF contains zero IFDs".to_string()))?;
    if base.width == 0 || base.height == 0 {
        return Err(CodecError::MalformedHeader(
            "TIFF IFD0 has zero dimensions".to_string(),
        ));
    }

    let desc0 = base
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_aperio = desc0.starts_with("aperio");
    let is_qptiff = desc0.contains("perkinelmer-qpi-imagedescription");
    let is_ndpi = base.has_tag(crate::ndpi::TAG_NDPI_FORMAT_FLAG)
        || base.has_tag(crate::ndpi::TAG_NDPI_SOURCE_LENS);

    let mut raw_levels: Vec<(&TiffIfd, IfdLocator)> = vec![(base, IfdLocator::Main(0))];

    // 1. Bio-Formats / OME-TIFF SubIFDs pyramid under IFD 0
    if let Some(subs) = doc.sub_ifds.get(&0) {
        for (sub_idx, sub) in subs.iter().enumerate() {
            if sub.width > 0 && sub.height > 0 && sub.width < base.width && sub.height < base.height
            {
                raw_levels.push((sub, IfdLocator::SubOf0(sub_idx)));
            }
        }
    } else {
        // 2. Main-chain pyramidal IFDs (Aperio SVS, Akoya QPTIFF, or NewSubfileType bit 0)
        for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
            if ifd.width == 0 || ifd.height == 0 {
                continue;
            }
            if ifd.width >= base.width || ifd.height >= base.height {
                continue;
            }
            if is_associated_non_pyramid_ifd(bytes, ifd, idx, is_aperio) {
                continue;
            }
            let is_reduced = (ifd.new_subfile_type & 1) != 0;
            let include = if is_aperio {
                // Aperio SVS pyramid levels must pass structural aspect-ratio & WSI tiling checks
                // so blank-description label/macro/overview pages are never exposed as pyramid levels.
                let d = ifd
                    .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                crate::svs::is_structural_svs_pyramid_level(base, ifd, idx, &d)
            } else if is_ndpi {
                let d = ifd
                    .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                let lens = ifd.tag_f64(bytes, crate::ndpi::TAG_NDPI_SOURCE_LENS);
                crate::ndpi::is_structural_ndpi_pyramid_level(base, ifd, &d, lens)
            } else if is_qptiff {
                let d = ifd
                    .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
                    .unwrap_or_default()
                    .to_ascii_lowercase();
                is_reduced || d.contains("reducedresolution")
            } else {
                is_reduced
            };
            if include {
                // Deduplicate identical dimensions (e.g., multi-channel QPTIFF reduced-resolution pages)
                let dup_dim = raw_levels.iter().any(|(existing, _)| {
                    existing.width == ifd.width && existing.height == ifd.height
                });
                if !dup_dim {
                    raw_levels.push((ifd, IfdLocator::Main(idx)));
                }
            }
        }
    }

    finalize_tiff_pyramid_levels(base, raw_levels)
}

fn finalize_tiff_pyramid_levels(
    base: &TiffIfd,
    mut raw_levels: Vec<(&TiffIfd, IfdLocator)>,
) -> Result<Vec<(PyramidLevelInfo, IfdLocator)>, CodecError> {
    // Sort pyramid levels strictly descending by pixel area so Level 0 is highest resolution.
    raw_levels.sort_by(|a, b| {
        let area_a = u64::from(a.0.width).saturating_mul(u64::from(a.0.height));
        let area_b = u64::from(b.0.width).saturating_mul(u64::from(b.0.height));
        area_b.cmp(&area_a)
    });

    let base_w = f64::from(base.width);
    let mut out = Vec::with_capacity(raw_levels.len());
    for (level, (ifd, loc)) in raw_levels.into_iter().enumerate() {
        let (source_pixel_type, effective_bit_depth) = ifd_pixel_info(ifd)?;
        let tw = ifd
            .tile_width
            .unwrap_or(512)
            .clamp(1, MAX_PYRAMID_TILE_SIZE);
        let th = ifd
            .tile_height
            .unwrap_or(512)
            .clamp(1, MAX_PYRAMID_TILE_SIZE);
        let downsample = if level == 0 {
            1.0
        } else {
            (base_w / f64::from(ifd.width.max(1))).max(1.0)
        };
        let (ifd_index, sub_ifd_index) = match loc {
            IfdLocator::Main(i) => (Some(i), None),
            IfdLocator::SubOf0(s) => (None, Some(s)),
        };
        out.push((
            PyramidLevelInfo {
                level,
                width: ifd.width,
                height: ifd.height,
                downsample,
                tile_width: tw,
                tile_height: th,
                tile_size: tw.max(th),
                samples_per_pixel: ifd.samples_per_pixel.max(1),
                source_pixel_type,
                effective_bit_depth,
                ifd_index,
                sub_ifd_index,
            },
            loc,
        ));
    }

    Ok(out)
}

#[cfg(not(target_arch = "wasm32"))]
fn collect_tiff_pyramid_levels_reader<R: Read + Seek>(
    reader: &mut R,
    doc: &TiffDocument,
) -> Result<Vec<(PyramidLevelInfo, IfdLocator)>, CodecError> {
    let base = doc
        .ifds
        .first()
        .ok_or_else(|| CodecError::MalformedHeader("TIFF contains zero IFDs".to_string()))?;
    if base.width == 0 || base.height == 0 {
        return Err(CodecError::MalformedHeader(
            "TIFF IFD0 has zero dimensions".to_string(),
        ));
    }

    let desc0 = base
        .tag_ascii_reader(reader, TAG_IMAGE_DESCRIPTION, MAX_SNIFF_DESC_BYTES)?
        .unwrap_or_default()
        .to_ascii_lowercase();
    let is_aperio = desc0.starts_with("aperio");
    let is_qptiff = desc0.contains("perkinelmer-qpi-imagedescription");
    let is_ndpi = base.has_tag(crate::ndpi::TAG_NDPI_FORMAT_FLAG)
        || base.has_tag(crate::ndpi::TAG_NDPI_SOURCE_LENS);

    let mut raw_levels: Vec<(&TiffIfd, IfdLocator)> = vec![(base, IfdLocator::Main(0))];

    if let Some(subs) = doc.sub_ifds.get(&0) {
        for (sub_idx, sub) in subs.iter().enumerate() {
            if sub.width > 0 && sub.height > 0 && sub.width < base.width && sub.height < base.height
            {
                raw_levels.push((sub, IfdLocator::SubOf0(sub_idx)));
            }
        }
    } else {
        for (idx, ifd) in doc.ifds.iter().enumerate().skip(1) {
            if ifd.width == 0 || ifd.height == 0 {
                continue;
            }
            if ifd.width >= base.width || ifd.height >= base.height {
                continue;
            }
            let d = ifd
                .tag_ascii_reader(reader, TAG_IMAGE_DESCRIPTION, MAX_SNIFF_DESC_BYTES)?
                .unwrap_or_default()
                .to_ascii_lowercase();
            if is_associated_non_pyramid_desc(&d, ifd, idx, is_aperio) {
                continue;
            }
            let is_reduced = (ifd.new_subfile_type & 1) != 0;
            let include = if is_aperio {
                crate::svs::is_structural_svs_pyramid_level(base, ifd, idx, &d)
            } else if is_ndpi {
                let lens_raw =
                    ifd.tag_raw_bytes_reader(reader, crate::ndpi::TAG_NDPI_SOURCE_LENS, 8)?;
                let lens = lens_raw
                    .and_then(|raw| ifd.decode_tag_f64(crate::ndpi::TAG_NDPI_SOURCE_LENS, &raw));
                crate::ndpi::is_structural_ndpi_pyramid_level(base, ifd, &d, lens)
            } else if is_qptiff {
                is_reduced || d.contains("reducedresolution")
            } else {
                is_reduced
            };
            if include {
                let dup_dim = raw_levels.iter().any(|(existing, _)| {
                    existing.width == ifd.width && existing.height == ifd.height
                });
                if !dup_dim {
                    raw_levels.push((ifd, IfdLocator::Main(idx)));
                }
            }
        }
    }

    finalize_tiff_pyramid_levels(base, raw_levels)
}

/// Inspect available multi-resolution pyramid levels from raw image bytes.
pub fn inspect_pyramid_levels_bytes(
    bytes: &[u8],
    filename_hint: Option<&str>,
) -> Result<Vec<PyramidLevelInfo>, CodecError> {
    if is_tiff_magic(bytes) {
        let doc = TiffDocument::parse(bytes)?;
        let levels = collect_tiff_pyramid_levels(bytes, &doc)?;
        return Ok(levels.into_iter().map(|(info, _)| info).collect());
    }
    if crate::ims::is_ims_hdf5(bytes) {
        return crate::ims::inspect_ims_pyramid_levels(bytes);
    }

    // Fallback for non-TIFF single-resolution formats (PNG, JPEG, GIF, CZI, etc.)
    let decoded = crate::decode_bytes(bytes, filename_hint)?;
    let plane = decoded
        .planes
        .first()
        .ok_or_else(|| CodecError::MalformedHeader("Image has no pixel planes".to_string()))?;
    Ok(vec![PyramidLevelInfo {
        level: 0,
        width: plane.width,
        height: plane.height,
        downsample: 1.0,
        tile_width: 512,
        tile_height: 512,
        tile_size: 512,
        samples_per_pixel: plane.samples_per_pixel.max(1),
        source_pixel_type: plane.source_pixel_type,
        effective_bit_depth: plane.effective_bit_depth,
        ifd_index: Some(0),
        sub_ifd_index: None,
    }])
}

/// Inspect available multi-resolution pyramid levels from a local file path.
///
/// Uses seek-based `File` random I/O for TIFF/BigTIFF/SVS/QPTIFF pyramids so multi-GB slides
/// never load their raw file bytes into RAM.
#[cfg(not(target_arch = "wasm32"))]
pub fn inspect_pyramid_levels_path(
    path: &std::path::Path,
) -> Result<Vec<PyramidLevelInfo>, CodecError> {
    let (mut file, _) = crate::ome::open_regular_file_no_follow(path)?;
    let mut magic = [0u8; 16];
    let n = file.read(&mut magic)?;
    if is_tiff_magic(&magic[..n]) {
        let (doc, _file_len) = TiffDocument::parse_reader(&mut file)?;
        let levels = collect_tiff_pyramid_levels_reader(&mut file, &doc)?;
        return Ok(levels.into_iter().map(|(info, _)| info).collect());
    }

    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let hint = path.file_name().and_then(|s| s.to_str());
    inspect_pyramid_levels_bytes(&bytes, hint)
}

fn alloc_buffer(pixel_type: PixelType, len: usize) -> PixelBuffer {
    match pixel_type {
        PixelType::U8 => PixelBuffer::U8(vec![0u8; len]),
        PixelType::U12 | PixelType::U16 => PixelBuffer::U16(vec![0u16; len]),
        PixelType::I16 => PixelBuffer::I16(vec![0i16; len]),
        PixelType::F16 | PixelType::F32 | PixelType::F64 => PixelBuffer::F32(vec![0.0f32; len]),
    }
}

fn elem_byte_size(pixel_type: PixelType) -> usize {
    match pixel_type {
        PixelType::U8 => 1,
        PixelType::U12 | PixelType::U16 | PixelType::I16 => 2,
        PixelType::F16 | PixelType::F32 | PixelType::F64 => 4,
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_region_typed<T: Copy>(
    dst: &mut [T],
    dst_w: usize,
    dst_spp: usize,
    dst_x: usize,
    dst_y: usize,
    src: &[T],
    src_w: usize,
    src_spp: usize,
    src_x: usize,
    src_y: usize,
    copy_w: usize,
    copy_h: usize,
    planar_target_ch: Option<usize>,
) {
    for row in 0..copy_h {
        let sy = src_y + row;
        let dy = dst_y + row;
        if let Some(ch) = planar_target_ch {
            let s_row = sy * src_w + src_x;
            let d_row = (dy * dst_w + dst_x) * dst_spp;
            for col in 0..copy_w {
                if let Some(&v) = src.get(s_row + col) {
                    if let Some(slot) = dst.get_mut(d_row + col * dst_spp + ch) {
                        *slot = v;
                    }
                }
            }
        } else {
            let s_off = (sy * src_w + src_x) * src_spp;
            let d_off = (dy * dst_w + dst_x) * dst_spp;
            let count = copy_w * dst_spp;
            if src_spp == dst_spp {
                if let (Some(d_slice), Some(s_slice)) = (
                    dst.get_mut(d_off..d_off + count),
                    src.get(s_off..s_off + count),
                ) {
                    d_slice.copy_from_slice(s_slice);
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn blit_buffer_region(
    dst: &mut PixelBuffer,
    dst_w: usize,
    dst_spp: usize,
    dst_x: usize,
    dst_y: usize,
    src: &PixelBuffer,
    src_w: usize,
    src_spp: usize,
    src_x: usize,
    src_y: usize,
    copy_w: usize,
    copy_h: usize,
    planar_target_ch: Option<usize>,
) {
    match (dst, src) {
        (PixelBuffer::U8(d), PixelBuffer::U8(s)) => blit_region_typed(
            d,
            dst_w,
            dst_spp,
            dst_x,
            dst_y,
            s,
            src_w,
            src_spp,
            src_x,
            src_y,
            copy_w,
            copy_h,
            planar_target_ch,
        ),
        (PixelBuffer::U16(d), PixelBuffer::U16(s)) => blit_region_typed(
            d,
            dst_w,
            dst_spp,
            dst_x,
            dst_y,
            s,
            src_w,
            src_spp,
            src_x,
            src_y,
            copy_w,
            copy_h,
            planar_target_ch,
        ),
        (PixelBuffer::I16(d), PixelBuffer::I16(s)) => blit_region_typed(
            d,
            dst_w,
            dst_spp,
            dst_x,
            dst_y,
            s,
            src_w,
            src_spp,
            src_x,
            src_y,
            copy_w,
            copy_h,
            planar_target_ch,
        ),
        (PixelBuffer::F32(d), PixelBuffer::F32(s)) => blit_region_typed(
            d,
            dst_w,
            dst_spp,
            dst_x,
            dst_y,
            s,
            src_w,
            src_spp,
            src_x,
            src_y,
            copy_w,
            copy_h,
            planar_target_ch,
        ),
        _ => {}
    }
}

fn read_tiled_ifd_crop(
    bytes: &[u8],
    ifd: &TiffIfd,
    x0: u32,
    y0: u32,
    crop_w: u32,
    crop_h: u32,
    source_pixel_type: PixelType,
) -> Result<PixelBuffer, CodecError> {
    let tw = ifd.tile_width.ok_or(CodecError::OutOfBounds)?;
    let th = ifd.tile_height.ok_or(CodecError::OutOfBounds)?;
    if tw == 0 || th == 0 {
        return Err(CodecError::MalformedHeader(
            "Invalid TIFF tile dimensions".to_string(),
        ));
    }

    let spp = usize::from(ifd.samples_per_pixel.max(1));
    let dst_w = usize::try_from(crop_w).map_err(|_| CodecError::OutOfBounds)?;
    let dst_h = usize::try_from(crop_h).map_err(|_| CodecError::OutOfBounds)?;
    let total_samples = dst_w
        .checked_mul(dst_h)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes = total_samples
        .checked_mul(elem_byte_size(source_pixel_type))
        .ok_or(CodecError::OutOfBounds)?;
    if out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let tiles_across = ifd.width.div_ceil(tw);
    let tiles_down = ifd.height.div_ceil(th);
    let tiles_per_plane = (tiles_across as usize)
        .checked_mul(tiles_down as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let planes = if ifd.planar_config == 2 { spp } else { 1 };

    let x1 = x0.checked_add(crop_w).ok_or(CodecError::OutOfBounds)?;
    let y1 = y0.checked_add(crop_h).ok_or(CodecError::OutOfBounds)?;
    let tx_start = x0 / tw;
    let tx_end = (x1 - 1) / tw;
    let ty_start = y0 / th;
    let ty_end = (y1 - 1) / th;

    let inter_tx = usize::try_from(tx_end - tx_start + 1).map_err(|_| CodecError::OutOfBounds)?;
    let inter_ty = usize::try_from(ty_end - ty_start + 1).map_err(|_| CodecError::OutOfBounds)?;
    let total_intersecting = planes
        .checked_mul(inter_tx)
        .and_then(|n| n.checked_mul(inter_ty))
        .ok_or(CodecError::OutOfBounds)?;
    if total_intersecting > MAX_PYRAMID_INTERSECTING_TILES {
        return Err(CodecError::OutOfBounds);
    }

    let jpeg_tables = ifd.tag_raw_bytes(bytes, TAG_JPEG_TABLES);
    let mut output = alloc_buffer(source_pixel_type, total_samples);

    for plane_s in 0..planes {
        let planar_ch = (ifd.planar_config == 2).then_some(plane_s);
        let plane_base = plane_s
            .checked_mul(tiles_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        for nty in ty_start..=ty_end {
            let tile_y0 = nty.checked_mul(th).ok_or(CodecError::OutOfBounds)?;
            let tile_y1 = tile_y0.saturating_add(th).min(ifd.height);
            let inter_y0 = y0.max(tile_y0);
            let inter_y1 = y1.min(tile_y1);
            if inter_y0 >= inter_y1 {
                continue;
            }
            let row_base = (nty as usize)
                .checked_mul(tiles_across as usize)
                .and_then(|v| plane_base.checked_add(v))
                .ok_or(CodecError::OutOfBounds)?;
            for ntx in tx_start..=tx_end {
                let tile_x0 = ntx.checked_mul(tw).ok_or(CodecError::OutOfBounds)?;
                let tile_x1 = tile_x0.saturating_add(tw).min(ifd.width);
                let inter_x0 = x0.max(tile_x0);
                let inter_x1 = x1.min(tile_x1);
                if inter_x0 >= inter_x1 {
                    continue;
                }
                let tile_idx = row_base
                    .checked_add(ntx as usize)
                    .ok_or(CodecError::OutOfBounds)?;
                let off = ifd
                    .tag_u64_at(bytes, TAG_TILE_OFFSETS, tile_idx)
                    .ok_or(CodecError::OutOfBounds)?;
                let cnt = ifd
                    .tag_u64_at(bytes, TAG_TILE_BYTE_COUNTS, tile_idx)
                    .ok_or(CodecError::OutOfBounds)?;
                let decoded_tile =
                    decode_ifd_tile_with_offset(bytes, ifd, tile_idx, off, cnt, jpeg_tables)?;
                blit_buffer_region(
                    &mut output,
                    dst_w,
                    spp,
                    (inter_x0 - x0) as usize,
                    (inter_y0 - y0) as usize,
                    &decoded_tile.pixels,
                    decoded_tile.width as usize,
                    usize::from(decoded_tile.samples_per_pixel.max(1)),
                    (inter_x0 - tile_x0) as usize,
                    (inter_y0 - tile_y0) as usize,
                    (inter_x1 - inter_x0) as usize,
                    (inter_y1 - inter_y0) as usize,
                    planar_ch,
                );
            }
        }
    }

    Ok(output)
}

#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::too_many_arguments)]
fn read_tiled_ifd_crop_reader<R: Read + Seek>(
    reader: &mut R,
    file_len: u64,
    ifd: &TiffIfd,
    x0: u32,
    y0: u32,
    crop_w: u32,
    crop_h: u32,
    source_pixel_type: PixelType,
) -> Result<PixelBuffer, CodecError> {
    let tw = ifd.tile_width.ok_or(CodecError::OutOfBounds)?;
    let th = ifd.tile_height.ok_or(CodecError::OutOfBounds)?;
    if tw == 0 || th == 0 {
        return Err(CodecError::MalformedHeader(
            "Invalid TIFF tile dimensions".to_string(),
        ));
    }

    let spp = usize::from(ifd.samples_per_pixel.max(1));
    let dst_w = usize::try_from(crop_w).map_err(|_| CodecError::OutOfBounds)?;
    let dst_h = usize::try_from(crop_h).map_err(|_| CodecError::OutOfBounds)?;
    let total_samples = dst_w
        .checked_mul(dst_h)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes = total_samples
        .checked_mul(elem_byte_size(source_pixel_type))
        .ok_or(CodecError::OutOfBounds)?;
    if out_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let tiles_across = ifd.width.div_ceil(tw);
    let tiles_down = ifd.height.div_ceil(th);
    let tiles_per_plane = (tiles_across as usize)
        .checked_mul(tiles_down as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let planes = if ifd.planar_config == 2 { spp } else { 1 };

    let x1 = x0.checked_add(crop_w).ok_or(CodecError::OutOfBounds)?;
    let y1 = y0.checked_add(crop_h).ok_or(CodecError::OutOfBounds)?;
    let tx_start = x0 / tw;
    let tx_end = (x1 - 1) / tw;
    let ty_start = y0 / th;
    let ty_end = (y1 - 1) / th;

    let inter_tx = usize::try_from(tx_end - tx_start + 1).map_err(|_| CodecError::OutOfBounds)?;
    let inter_ty = usize::try_from(ty_end - ty_start + 1).map_err(|_| CodecError::OutOfBounds)?;
    let total_intersecting = planes
        .checked_mul(inter_tx)
        .and_then(|n| n.checked_mul(inter_ty))
        .ok_or(CodecError::OutOfBounds)?;
    if total_intersecting > MAX_PYRAMID_INTERSECTING_TILES {
        return Err(CodecError::OutOfBounds);
    }

    let jpeg_tables = ifd.tag_raw_bytes_reader(reader, TAG_JPEG_TABLES, 1024 * 1024)?;
    let mut output = alloc_buffer(source_pixel_type, total_samples);

    for plane_s in 0..planes {
        let planar_ch = (ifd.planar_config == 2).then_some(plane_s);
        let plane_base = plane_s
            .checked_mul(tiles_per_plane)
            .ok_or(CodecError::OutOfBounds)?;
        for nty in ty_start..=ty_end {
            let tile_y0 = nty.checked_mul(th).ok_or(CodecError::OutOfBounds)?;
            let tile_y1 = tile_y0.saturating_add(th).min(ifd.height);
            let inter_y0 = y0.max(tile_y0);
            let inter_y1 = y1.min(tile_y1);
            if inter_y0 >= inter_y1 {
                continue;
            }
            let row_start_idx = (nty as usize)
                .checked_mul(tiles_across as usize)
                .and_then(|v| plane_base.checked_add(v))
                .and_then(|v| v.checked_add(tx_start as usize))
                .ok_or(CodecError::OutOfBounds)?;
            let row_offsets =
                ifd.tag_u64_range_reader(reader, TAG_TILE_OFFSETS, row_start_idx, inter_tx)?;
            let row_counts =
                ifd.tag_u64_range_reader(reader, TAG_TILE_BYTE_COUNTS, row_start_idx, inter_tx)?;
            if row_offsets.len() < inter_tx || row_counts.len() < inter_tx {
                return Err(CodecError::OutOfBounds);
            }

            for (dx, ntx) in (tx_start..=tx_end).enumerate() {
                let tile_x0 = ntx.checked_mul(tw).ok_or(CodecError::OutOfBounds)?;
                let tile_x1 = tile_x0.saturating_add(tw).min(ifd.width);
                let inter_x0 = x0.max(tile_x0);
                let inter_x1 = x1.min(tile_x1);
                if inter_x0 >= inter_x1 {
                    continue;
                }
                let tile_idx = row_start_idx
                    .checked_add(dx)
                    .ok_or(CodecError::OutOfBounds)?;
                let decoded_tile = decode_ifd_tile_reader(
                    reader,
                    file_len,
                    ifd,
                    tile_idx,
                    row_offsets[dx],
                    row_counts[dx],
                    jpeg_tables.as_deref(),
                )?;
                blit_buffer_region(
                    &mut output,
                    dst_w,
                    spp,
                    (inter_x0 - x0) as usize,
                    (inter_y0 - y0) as usize,
                    &decoded_tile.pixels,
                    decoded_tile.width as usize,
                    usize::from(decoded_tile.samples_per_pixel.max(1)),
                    (inter_x0 - tile_x0) as usize,
                    (inter_y0 - tile_y0) as usize,
                    (inter_x1 - inter_x0) as usize,
                    (inter_y1 - inter_y0) as usize,
                    planar_ch,
                );
            }
        }
    }

    Ok(output)
}

/// Read a single bounded `(tile_x, tile_y)` tile of side `tile_size` from pyramid `level`.
///
/// For tiled TIFF/BigTIFF/SVS/QPTIFF pyramids, decodes ONLY the native tiles overlapping the
/// requested rectangle (never allocating full Level 0).
pub fn read_pyramid_tile_bytes(
    bytes: &[u8],
    filename_hint: Option<&str>,
    level: usize,
    tile_x: u32,
    tile_y: u32,
    tile_size: u32,
) -> Result<PyramidTileData, CodecError> {
    if tile_size == 0 || tile_size > MAX_PYRAMID_TILE_SIZE {
        return Err(CodecError::OutOfBounds);
    }

    if is_tiff_magic(bytes) {
        let doc = TiffDocument::parse(bytes)?;
        let levels = collect_tiff_pyramid_levels(bytes, &doc)?;
        let (info, loc) = levels.get(level).ok_or(CodecError::OutOfBounds)?;
        let ifd = match *loc {
            IfdLocator::Main(i) => doc.ifds.get(i).ok_or(CodecError::OutOfBounds)?,
            IfdLocator::SubOf0(s) => doc
                .sub_ifds
                .get(&0)
                .and_then(|v| v.get(s))
                .ok_or(CodecError::OutOfBounds)?,
        };

        let x0 = tile_x
            .checked_mul(tile_size)
            .ok_or(CodecError::OutOfBounds)?;
        let y0 = tile_y
            .checked_mul(tile_size)
            .ok_or(CodecError::OutOfBounds)?;
        if x0 >= ifd.width || y0 >= ifd.height {
            return Err(CodecError::OutOfBounds);
        }
        let crop_w = tile_size.min(ifd.width - x0);
        let crop_h = tile_size.min(ifd.height - y0);

        let pixels = if ifd.is_tiled() {
            read_tiled_ifd_crop(bytes, ifd, x0, y0, crop_w, crop_h, info.source_pixel_type)?
        } else {
            let est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
            if est > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let plane = decode_ifd_plane(bytes, ifd, 0, 0, 0, None)?;
            let spp = usize::from(plane.samples_per_pixel.max(1));
            let total_samples = (crop_w as usize)
                .checked_mul(crop_h as usize)
                .and_then(|n| n.checked_mul(spp))
                .ok_or(CodecError::OutOfBounds)?;
            let mut out = alloc_buffer(plane.source_pixel_type, total_samples);
            blit_buffer_region(
                &mut out,
                crop_w as usize,
                spp,
                0,
                0,
                &plane.pixels,
                plane.width as usize,
                spp,
                x0 as usize,
                y0 as usize,
                crop_w as usize,
                crop_h as usize,
                None,
            );
            out
        };

        return Ok(PyramidTileData {
            level: info.level,
            tile_x,
            tile_y,
            width: crop_w,
            height: crop_h,
            downsample: info.downsample,
            samples_per_pixel: info.samples_per_pixel,
            source_pixel_type: info.source_pixel_type,
            effective_bit_depth: info.effective_bit_depth,
            pixels,
        });
    }

    // Single-level / non-TIFF pyramid formats
    if crate::ims::is_ims_hdf5(bytes) {
        return crate::ims::read_ims_pyramid_tile(bytes, level, tile_x, tile_y, tile_size);
    }
    if level != 0 {
        return Err(CodecError::OutOfBounds);
    }
    let decoded = crate::decode_bytes(bytes, filename_hint)?;
    let plane = decoded
        .planes
        .first()
        .ok_or_else(|| CodecError::MalformedHeader("Image has no pixel planes".to_string()))?;
    let x0 = tile_x
        .checked_mul(tile_size)
        .ok_or(CodecError::OutOfBounds)?;
    let y0 = tile_y
        .checked_mul(tile_size)
        .ok_or(CodecError::OutOfBounds)?;
    if x0 >= plane.width || y0 >= plane.height {
        return Err(CodecError::OutOfBounds);
    }
    let crop_w = tile_size.min(plane.width - x0);
    let crop_h = tile_size.min(plane.height - y0);
    let spp = usize::from(plane.samples_per_pixel.max(1));
    let total_samples = (crop_w as usize)
        .checked_mul(crop_h as usize)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    let mut out = alloc_buffer(plane.source_pixel_type, total_samples);
    blit_buffer_region(
        &mut out,
        crop_w as usize,
        spp,
        0,
        0,
        &plane.pixels,
        plane.width as usize,
        spp,
        x0 as usize,
        y0 as usize,
        crop_w as usize,
        crop_h as usize,
        None,
    );
    Ok(PyramidTileData {
        level: 0,
        tile_x,
        tile_y,
        width: crop_w,
        height: crop_h,
        downsample: 1.0,
        samples_per_pixel: plane.samples_per_pixel.max(1),
        source_pixel_type: plane.source_pixel_type,
        effective_bit_depth: plane.effective_bit_depth,
        pixels: out,
    })
}

/// Read a single bounded `(tile_x, tile_y)` tile of side `tile_size` from pyramid `level` on disk.
///
/// Uses seek-based `File` random I/O for TIFF/BigTIFF/SVS/QPTIFF pyramids so multi-GB slides
/// read ONLY IFD headers and intersecting native tiles without ever calling full-file `fs::read`.
#[cfg(not(target_arch = "wasm32"))]
pub fn read_pyramid_tile_path(
    path: &std::path::Path,
    level: usize,
    tile_x: u32,
    tile_y: u32,
    tile_size: u32,
) -> Result<PyramidTileData, CodecError> {
    if tile_size == 0 || tile_size > MAX_PYRAMID_TILE_SIZE {
        return Err(CodecError::OutOfBounds);
    }

    let (mut file, _) = crate::ome::open_regular_file_no_follow(path)?;
    let mut magic = [0u8; 16];
    let n = file.read(&mut magic)?;
    if is_tiff_magic(&magic[..n]) {
        let (doc, file_len) = TiffDocument::parse_reader(&mut file)?;
        let levels = collect_tiff_pyramid_levels_reader(&mut file, &doc)?;
        let (info, loc) = levels.get(level).ok_or(CodecError::OutOfBounds)?;
        let ifd = match *loc {
            IfdLocator::Main(i) => doc.ifds.get(i).ok_or(CodecError::OutOfBounds)?,
            IfdLocator::SubOf0(s) => doc
                .sub_ifds
                .get(&0)
                .and_then(|v| v.get(s))
                .ok_or(CodecError::OutOfBounds)?,
        };

        let x0 = tile_x
            .checked_mul(tile_size)
            .ok_or(CodecError::OutOfBounds)?;
        let y0 = tile_y
            .checked_mul(tile_size)
            .ok_or(CodecError::OutOfBounds)?;
        if x0 >= ifd.width || y0 >= ifd.height {
            return Err(CodecError::OutOfBounds);
        }
        let crop_w = tile_size.min(ifd.width - x0);
        let crop_h = tile_size.min(ifd.height - y0);

        let pixels = if ifd.is_tiled() {
            read_tiled_ifd_crop_reader(
                &mut file,
                file_len,
                ifd,
                x0,
                y0,
                crop_w,
                crop_h,
                info.source_pixel_type,
            )?
        } else {
            let est = estimate_ifd_decoded_bytes(ifd).ok_or(CodecError::OutOfBounds)?;
            if est > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let plane = decode_ifd_plane_reader(&mut file, file_len, ifd, 0, 0, 0, None)?;
            let spp = usize::from(plane.samples_per_pixel.max(1));
            let total_samples = (crop_w as usize)
                .checked_mul(crop_h as usize)
                .and_then(|n| n.checked_mul(spp))
                .ok_or(CodecError::OutOfBounds)?;
            let mut out = alloc_buffer(plane.source_pixel_type, total_samples);
            blit_buffer_region(
                &mut out,
                crop_w as usize,
                spp,
                0,
                0,
                &plane.pixels,
                plane.width as usize,
                spp,
                x0 as usize,
                y0 as usize,
                crop_w as usize,
                crop_h as usize,
                None,
            );
            out
        };

        return Ok(PyramidTileData {
            level: info.level,
            tile_x,
            tile_y,
            width: crop_w,
            height: crop_h,
            downsample: info.downsample,
            samples_per_pixel: info.samples_per_pixel,
            source_pixel_type: info.source_pixel_type,
            effective_bit_depth: info.effective_bit_depth,
            pixels,
        });
    }

    if level != 0 && !crate::hdf5::is_hdf5_magic(&magic[..n]) {
        return Err(CodecError::OutOfBounds);
    }
    file.seek(SeekFrom::Start(0))?;
    let mut bytes = Vec::new();
    file.take((MAX_DECODED_IMAGE_BYTES as u64).saturating_add(1))
        .read_to_end(&mut bytes)?;
    if bytes.len() > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let hint = path.file_name().and_then(|s| s.to_str());
    read_pyramid_tile_bytes(&bytes, hint, level, tile_x, tile_y, tile_size)
}
