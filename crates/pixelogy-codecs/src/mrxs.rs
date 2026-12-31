//! Pure-Rust clean-room 3DHISTECH MIRAX `.mrxs` whole-slide pathology decoder.
//!
//! Reads the MIRAX slide directory (`Slidedat.ini`, `Index.dat`, and `DataXXXX.dat` tile
//! containers) with strict path confinement, bounded memory limits (`MAX_DECODED_IMAGE_BYTES`),
//! and zero LGPL OpenSlide linkage.

use crate::error::CodecError;
#[cfg(not(target_arch = "wasm32"))]
use crate::ome::{open_regular_file_no_follow, read_bounded_regular_file};
use crate::raster::{decode_jpeg, decode_png};
use crate::tiff_io::MAX_DECODED_IMAGE_BYTES;
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
#[cfg(not(target_arch = "wasm32"))]
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
#[cfg(not(target_arch = "wasm32"))]
use std::fs;
use std::io::Read;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{Seek, SeekFrom};
#[cfg(not(target_arch = "wasm32"))]
use std::path::{Path, PathBuf};

const MAX_MRXS_LEVELS: usize = 32;
const MAX_MRXS_TILES_PER_LEVEL: usize = 65_536;
const MAX_MRXS_INI_BYTES: usize = 2 * 1024 * 1024;
const MAX_MRXS_INDEX_BYTES: usize = 64 * 1024 * 1024;
const MAX_MRXS_TILE_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct MrxsLevelSpec {
    pub level: usize,
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub grid_cols: u32,
    pub grid_rows: u32,
    pub um_per_px_x: Option<f64>,
    pub um_per_px_y: Option<f64>,
    pub image_format: String,
}

#[derive(Debug, Clone)]
pub struct MrxsSlideConfig {
    pub slide_id: String,
    pub slide_version: String,
    pub objective_magnification: Option<f64>,
    pub image_number_x: u32,
    pub image_number_y: u32,
    pub divisions_per_side: u32,
    pub data_files: Vec<String>,
    pub levels: Vec<MrxsLevelSpec>,
}

#[derive(Debug, Clone, Copy)]
pub struct MrxsTileRecord {
    pub image_index: u32,
    pub data_offset: u32,
    pub data_length: u32,
    pub file_number: u32,
}

/// Parse a MIRAX `Slidedat.ini` text document (UTF-8 / UTF-16LE / Latin-1 tolerant).
pub fn parse_slidedat_ini(raw: &[u8]) -> Result<MrxsSlideConfig, CodecError> {
    if raw.len() > MAX_MRXS_INI_BYTES {
        return Err(CodecError::MalformedHeader(
            "MRXS Slidedat.ini exceeds 2 MiB safety limit".to_string(),
        ));
    }
    let text = decode_ini_text(raw);
    let mut sections: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
    let mut current_section = String::new();

    for line in text.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}');
        if trimmed.is_empty() || trimmed.starts_with(';') || trimmed.starts_with('#') {
            continue;
        }
        if trimmed.starts_with('[') && trimmed.ends_with(']') && trimmed.len() >= 2 {
            current_section = trimmed[1..trimmed.len() - 1].trim().to_ascii_uppercase();
            continue;
        }
        if let Some((k, v)) = trimmed.split_once('=') {
            let key = k.trim().to_ascii_uppercase();
            let val = v.trim().to_string();
            if !key.is_empty() {
                sections
                    .entry(current_section.clone())
                    .or_default()
                    .insert(key, val);
            }
        }
    }

    let general = sections.get("GENERAL").ok_or_else(|| {
        CodecError::MalformedHeader("MRXS Slidedat.ini missing [GENERAL] section".to_string())
    })?;

    let slide_id = general.get("SLIDE_ID").cloned().unwrap_or_default();
    let slide_version = general
        .get("SLIDE_VERSION")
        .cloned()
        .unwrap_or_else(|| "01.02".to_string());
    let objective_magnification = general
        .get("OBJECTIVE_MAGNIFICATION")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let image_number_x = general
        .get("IMAGENUMBER_X")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let image_number_y = general
        .get("IMAGENUMBER_Y")
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(0);
    let divisions_per_side = general
        .get("CAMERA_IMAGE_DIVISIONS_PER_SIDE")
        .and_then(|s| s.parse::<u32>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(1);

    if image_number_x == 0 || image_number_y == 0 {
        return Err(CodecError::MalformedHeader(
            "MRXS Slidedat.ini missing positive IMAGENUMBER_X/Y".to_string(),
        ));
    }

    let mut data_files = Vec::new();
    if let Some(df) = sections.get("DATAFILE") {
        let count = df
            .get("FILE_COUNT")
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0)
            .min(4096);
        for i in 0..count {
            if let Some(fname) = df.get(&format!("FILE_{i}")) {
                data_files.push(fname.clone());
            }
        }
    }

    let hier = sections.get("HIERARCHICAL").ok_or_else(|| {
        CodecError::MalformedHeader("MRXS Slidedat.ini missing [HIERARCHICAL] section".to_string())
    })?;
    let level_count = hier
        .get("HIER_0_COUNT")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0)
        .min(MAX_MRXS_LEVELS);
    if level_count == 0 {
        return Err(CodecError::MalformedHeader(
            "MRXS Slidedat.ini declares 0 zoom levels".to_string(),
        ));
    }

    let mut levels = Vec::with_capacity(level_count);
    for lvl in 0..level_count {
        let section_name = hier
            .get(&format!("HIER_0_VAL_{lvl}_SECTION"))
            .map(|s| s.to_ascii_uppercase())
            .unwrap_or_else(|| format!("LAYER_0_LEVEL_{lvl}_SECTION"));
        let sec = sections.get(&section_name).ok_or_else(|| {
            CodecError::MalformedHeader(format!("MRXS missing level section [{section_name}]"))
        })?;
        let tile_w = sec
            .get("DIGITIZER_WIDTH")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                CodecError::MalformedHeader(format!("MRXS level {lvl} missing DIGITIZER_WIDTH"))
            })?;
        let tile_h = sec
            .get("DIGITIZER_HEIGHT")
            .and_then(|s| s.parse::<u32>().ok())
            .filter(|&v| v > 0)
            .ok_or_else(|| {
                CodecError::MalformedHeader(format!("MRXS level {lvl} missing DIGITIZER_HEIGHT"))
            })?;
        let downsample_pow = u32::try_from(lvl)
            .ok()
            .and_then(|s| 1u32.checked_shl(s))
            .ok_or(CodecError::OutOfBounds)?;
        let grid_cols = image_number_x.div_ceil(downsample_pow).max(1);
        let grid_rows = image_number_y.div_ceil(downsample_pow).max(1);
        let width = grid_cols
            .checked_mul(tile_w)
            .ok_or(CodecError::OutOfBounds)?;
        let height = grid_rows
            .checked_mul(tile_h)
            .ok_or(CodecError::OutOfBounds)?;
        let um_x = sec
            .get("MICROMETER_PER_PIXEL_X")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let um_y = sec
            .get("MICROMETER_PER_PIXEL_Y")
            .and_then(|s| s.parse::<f64>().ok())
            .filter(|v| v.is_finite() && *v > 0.0);
        let image_format = sec
            .get("IMAGE_FORMAT")
            .cloned()
            .unwrap_or_else(|| "JPEG".to_string());

        levels.push(MrxsLevelSpec {
            level: lvl,
            width,
            height,
            tile_width: tile_w,
            tile_height: tile_h,
            grid_cols,
            grid_rows,
            um_per_px_x: um_x,
            um_per_px_y: um_y,
            image_format,
        });
    }

    Ok(MrxsSlideConfig {
        slide_id,
        slide_version,
        objective_magnification,
        image_number_x,
        image_number_y,
        divisions_per_side,
        data_files,
        levels,
    })
}

fn decode_ini_text(raw: &[u8]) -> String {
    if raw.len() >= 2 && raw[0] == 0xFF && raw[1] == 0xFE {
        let u16s: Vec<u16> = raw[2..]
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        return String::from_utf16_lossy(&u16s);
    }
    String::from_utf8_lossy(raw).into_owned()
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let slice = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

/// Parse MIRAX `Index.dat` hierarchical tile records for a requested zoom level.
///
/// Zero-length records mark sparse absent tiles and are skipped. Every other record is returned,
/// including oversized ones, so that a tile the index promises is never dropped silently.
pub fn parse_index_dat_level(
    index_bytes: &[u8],
    config: &MrxsSlideConfig,
    level: usize,
) -> Result<Vec<MrxsTileRecord>, CodecError> {
    if index_bytes.len() > MAX_MRXS_INDEX_BYTES {
        return Err(CodecError::MalformedHeader(
            "MRXS Index.dat exceeds 64 MiB safety limit".to_string(),
        ));
    }
    if level >= config.levels.len() {
        return Err(CodecError::OutOfBounds);
    }
    let header_len = config
        .slide_version
        .len()
        .checked_add(config.slide_id.len())
        .ok_or(CodecError::OutOfBounds)?;
    let hier_root_ptr_off = header_len;
    let hier_root = usize::try_from(read_u32_le(index_bytes, hier_root_ptr_off)?)
        .map_err(|_| CodecError::OutOfBounds)?;
    let level_ptr_off = hier_root
        .checked_add(level.checked_mul(4).ok_or(CodecError::OutOfBounds)?)
        .ok_or(CodecError::OutOfBounds)?;
    let mut page_off = usize::try_from(read_u32_le(index_bytes, level_ptr_off)?)
        .map_err(|_| CodecError::OutOfBounds)?;

    let mut records = Vec::new();
    let mut visited_pages = 0usize;
    while page_off != 0 && page_off < index_bytes.len() {
        visited_pages += 1;
        if visited_pages > 4096 {
            return Err(CodecError::MalformedHeader(
                "MRXS Index.dat page chain exceeded loop guard".to_string(),
            ));
        }
        let count = usize::try_from(read_u32_le(index_bytes, page_off)?)
            .map_err(|_| CodecError::OutOfBounds)?;
        let next_off = page_off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
        let next_page = usize::try_from(read_u32_le(index_bytes, next_off)?)
            .map_err(|_| CodecError::OutOfBounds)?;
        let mut cursor = page_off.checked_add(8).ok_or(CodecError::OutOfBounds)?;
        for _ in 0..count {
            if records.len() >= MAX_MRXS_TILES_PER_LEVEL {
                return Err(CodecError::MalformedHeader(
                    "MRXS tile count exceeds safety cap".to_string(),
                ));
            }
            let image_index = read_u32_le(index_bytes, cursor)?;
            let c4 = cursor.checked_add(4).ok_or(CodecError::OutOfBounds)?;
            let c8 = cursor.checked_add(8).ok_or(CodecError::OutOfBounds)?;
            let c12 = cursor.checked_add(12).ok_or(CodecError::OutOfBounds)?;
            let data_offset = read_u32_le(index_bytes, c4)?;
            let data_length = read_u32_le(index_bytes, c8)?;
            let file_number = read_u32_le(index_bytes, c12)?;
            cursor = cursor.checked_add(16).ok_or(CodecError::OutOfBounds)?;
            if data_length > 0 {
                records.push(MrxsTileRecord {
                    image_index,
                    data_offset,
                    data_length,
                    file_number,
                });
            }
        }
        if next_page == page_off {
            break;
        }
        page_off = next_page;
    }

    Ok(records)
}

fn decode_mrxs_tile_bytes(tile_bytes: &[u8]) -> Result<ImagePlane, CodecError> {
    if tile_bytes.len() >= 3 && tile_bytes[0..3] == [0xFF, 0xD8, 0xFF] {
        let img = decode_jpeg(tile_bytes, "mrxs_tile.jpg")?;
        return img
            .planes
            .into_iter()
            .next()
            .ok_or_else(|| CodecError::MalformedHeader("Empty MRXS JPEG tile".to_string()));
    }
    if tile_bytes.len() >= 8 && tile_bytes[0..8] == [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]
    {
        let img = decode_png(tile_bytes, "mrxs_tile.png")?;
        return img
            .planes
            .into_iter()
            .next()
            .ok_or_else(|| CodecError::MalformedHeader("Empty MRXS PNG tile".to_string()));
    }
    Err(CodecError::UnsupportedFormat(
        "Unsupported MRXS tile encoding (expected JPEG or PNG)".to_string(),
    ))
}

/// Copy an 8-bit gray or RGB(A) tile onto the RGB canvas, failing if nothing valid can be drawn.
fn blit_rgb_tile(
    canvas: &mut [u8],
    canvas_w: usize,
    canvas_h: usize,
    dst_x: usize,
    dst_y: usize,
    tile: &ImagePlane,
) -> Result<(), CodecError> {
    let tw = tile.width as usize;
    let th = tile.height as usize;
    let spp = usize::from(tile.samples_per_pixel);
    let PixelBuffer::U8(ref src) = tile.pixels else {
        return Err(CodecError::UnsupportedFormat(
            "MRXS tile is not 8-bit".to_string(),
        ));
    };
    if spp != 1 && spp < 3 {
        return Err(CodecError::UnsupportedFormat(format!(
            "MRXS tile has {spp} samples per pixel (expected gray or RGB)"
        )));
    }
    let needed = tw
        .checked_mul(th)
        .and_then(|n| n.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    if needed == 0 || src.len() < needed || dst_x >= canvas_w || dst_y >= canvas_h {
        return Err(CodecError::OutOfBounds);
    }
    let copy_w = tw.min(canvas_w - dst_x);
    let copy_h = th.min(canvas_h - dst_y);
    for row in 0..copy_h {
        let dy = dst_y + row;
        for col in 0..copy_w {
            let dst_off = (dy * canvas_w + dst_x + col) * 3;
            let src_off = (row * tw + col) * spp;
            if spp >= 3 {
                canvas[dst_off..dst_off + 3].copy_from_slice(&src[src_off..src_off + 3]);
            } else {
                canvas[dst_off..dst_off + 3].fill(src[src_off]);
            }
        }
    }
    Ok(())
}

/// Outcome of compositing one zoom level. `failed` counts indexed records that could not be read
/// or drawn; `absent` counts grid cells the index never mentions (normal for sparse slides).
#[derive(Debug, Default)]
struct MrxsTileStats {
    decoded: usize,
    failed: usize,
    absent: u64,
    first_failure: Option<String>,
}

/// Composite every indexed tile of `chosen` onto a white canvas, reading tile bytes via `fetch`.
///
/// Fails when no indexed tile decodes, so a blank canvas is never returned as slide content.
fn composite_mrxs_tiles(
    config: &MrxsSlideConfig,
    chosen: &MrxsLevelSpec,
    records: &[MrxsTileRecord],
    mut fetch: impl FnMut(&MrxsTileRecord) -> Result<Vec<u8>, CodecError>,
) -> Result<(Vec<u8>, MrxsTileStats), CodecError> {
    let w = usize::try_from(chosen.width).map_err(|_| CodecError::OutOfBounds)?;
    let h = usize::try_from(chosen.height).map_err(|_| CodecError::OutOfBounds)?;
    let canvas_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(3))
        .ok_or(CodecError::OutOfBounds)?;
    if canvas_bytes == 0 || canvas_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let mut canvas = vec![255u8; canvas_bytes];
    let step = u32::try_from(chosen.level)
        .ok()
        .and_then(|s| 1u32.checked_shl(s))
        .unwrap_or(1);
    let mut stats = MrxsTileStats::default();
    let mut indexed_cells: BTreeSet<(usize, usize)> = BTreeSet::new();

    for rec in records {
        let tile_col = (rec.image_index % config.image_number_x / step) as usize;
        let tile_row = (rec.image_index / config.image_number_x / step) as usize;
        if tile_col < chosen.grid_cols as usize && tile_row < chosen.grid_rows as usize {
            indexed_cells.insert((tile_col, tile_row));
        }
        let outcome = if rec.data_length as usize > MAX_MRXS_TILE_BYTES {
            Err(CodecError::MalformedHeader(format!(
                "tile payload of {} bytes exceeds the 16 MiB limit",
                rec.data_length
            )))
        } else {
            fetch(rec)
                .and_then(|raw| decode_mrxs_tile_bytes(&raw))
                .and_then(|tile| {
                    let dst_x = tile_col
                        .checked_mul(chosen.tile_width as usize)
                        .ok_or(CodecError::OutOfBounds)?;
                    let dst_y = tile_row
                        .checked_mul(chosen.tile_height as usize)
                        .ok_or(CodecError::OutOfBounds)?;
                    blit_rgb_tile(&mut canvas, w, h, dst_x, dst_y, &tile)
                })
        };
        match outcome {
            Ok(()) => stats.decoded += 1,
            Err(err) => {
                stats.failed += 1;
                stats
                    .first_failure
                    .get_or_insert_with(|| format!("tile {}: {err}", rec.image_index));
            }
        }
    }

    if stats.decoded == 0 {
        return Err(CodecError::MalformedHeader(format!(
            "MRXS level {} decoded 0 of {} indexed tiles ({})",
            chosen.level,
            records.len(),
            stats
                .first_failure
                .as_deref()
                .unwrap_or("the index lists no tiles")
        )));
    }
    stats.absent = (u64::from(chosen.grid_cols) * u64::from(chosen.grid_rows))
        .saturating_sub(indexed_cells.len() as u64);
    Ok((canvas, stats))
}

fn select_bounded_level(levels: &[MrxsLevelSpec]) -> Result<&MrxsLevelSpec, CodecError> {
    levels
        .iter()
        .find(|lvl| {
            let bytes = (lvl.width as u64)
                .saturating_mul(lvl.height as u64)
                .saturating_mul(3);
            bytes > 0 && bytes <= MAX_DECODED_IMAGE_BYTES as u64
        })
        .ok_or_else(|| {
            CodecError::UnsupportedFormat(
                "All MRXS pyramid levels exceed 512 MiB single-plane decode limit".to_string(),
            )
        })
}

fn build_mrxs_decoded_image(
    name: &str,
    config: &MrxsSlideConfig,
    chosen: &MrxsLevelSpec,
    canvas: Vec<u8>,
    stats: MrxsTileStats,
) -> DecodedImage {
    let base = &config.levels[0];
    let downsample_factor = if chosen.width > 0 {
        (f64::from(base.width) / f64::from(chosen.width)).max(1.0)
    } else {
        1.0
    };
    let downsampled_fallback = chosen.level > 0;

    let calibration = match (chosen.um_per_px_x, chosen.um_per_px_y) {
        (Some(sx), Some(sy)) => PhysicalCalibration {
            size_x: Some(sx),
            size_y: Some(sy),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "mirax_mrxs_slidedat".to_string(),
        },
        (Some(sx), None) => PhysicalCalibration {
            size_x: Some(sx),
            size_y: Some(sx),
            size_z: None,
            unit: "µm".to_string(),
            time_increment_s: None,
            source: "mirax_mrxs_slidedat".to_string(),
        },
        _ => PhysicalCalibration {
            size_x: None,
            size_y: None,
            size_z: None,
            unit: "px".to_string(),
            time_increment_s: None,
            source: "uncalibrated".to_string(),
        },
    };

    let pyramid_levels = config
        .levels
        .iter()
        .map(|l| PyramidLevelMeta {
            level: l.level,
            width: l.width,
            height: l.height,
            tile_width: Some(l.tile_width),
            tile_height: Some(l.tile_height),
            ifd_index: None,
        })
        .collect();

    let channels = ["Red", "Green", "Blue"]
        .iter()
        .enumerate()
        .map(|(i, cname)| ChannelMeta {
            index: i,
            id: format!("MRXS:Channel:{i}"),
            name: (*cname).to_string(),
            color_hex: Some(match i {
                0 => "#FF0000".to_string(),
                1 => "#00FF00".to_string(),
                _ => "#0000FF".to_string(),
            }),
            excitation_nm: None,
            emission_nm: None,
            fluorophore: None,
            exposure_ms: None,
            display_min: None,
            display_max: None,
        })
        .collect();

    let plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: chosen.width,
        height: chosen.height,
        samples_per_pixel: 3,
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        pixels: PixelBuffer::U8(canvas),
        label: Some(format!("MRXS Level {}", chosen.level)),
    };

    let mut metadata = BTreeMap::new();
    metadata.insert(
        "mrxs.slide_version".to_string(),
        config.slide_version.clone(),
    );
    if let Some(mag) = config.objective_magnification {
        metadata.insert(
            "mrxs.objective_magnification".to_string(),
            format!("{mag:.2}"),
        );
    }
    metadata.insert(
        "mrxs.decoded_pyramid_level".to_string(),
        chosen.level.to_string(),
    );
    metadata.insert(
        "mrxs.downsample_factor".to_string(),
        format!("{downsample_factor:.6}"),
    );
    metadata.insert(
        "mrxs.downsampled_fallback".to_string(),
        if downsampled_fallback {
            "true"
        } else {
            "false"
        }
        .to_string(),
    );
    metadata.insert("mrxs.tiles_decoded".to_string(), stats.decoded.to_string());
    metadata.insert("mrxs.tiles_failed".to_string(), stats.failed.to_string());
    metadata.insert("mrxs.tiles_absent".to_string(), stats.absent.to_string());
    if let Some(reason) = stats.first_failure {
        metadata.insert("mrxs.first_tile_failure".to_string(), reason);
    }
    metadata.insert("mrxs.full_res_width".to_string(), base.width.to_string());
    metadata.insert("mrxs.full_res_height".to_string(), base.height.to_string());
    metadata.insert("mrxs.image_format".to_string(), chosen.image_format.clone());

    DecodedImage {
        format: DetectedFormat::MiraxMrxs,
        name: name.to_string(),
        size_x: chosen.width,
        size_y: chosen.height,
        size_z: 1,
        size_c: 3,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration,
        channels,
        pyramid_levels,
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    }
}

/// Decode a MIRAX `.mrxs` slide from an in-memory map of `(relative_filename -> bytes)`
/// (used by tests and bundled ZIP `.mrxs` archives).
pub fn decode_mrxs_from_files(
    name: &str,
    files: &BTreeMap<String, Vec<u8>>,
) -> Result<DecodedImage, CodecError> {
    let slidedat = files
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("Slidedat.ini"))
        .map(|(_, v)| v.as_slice())
        .ok_or_else(|| {
            CodecError::MalformedHeader("MRXS archive missing Slidedat.ini".to_string())
        })?;
    let index_dat = files
        .iter()
        .find(|(k, _)| k.eq_ignore_ascii_case("Index.dat"))
        .map(|(_, v)| v.as_slice())
        .ok_or_else(|| CodecError::MalformedHeader("MRXS archive missing Index.dat".to_string()))?;

    let config = parse_slidedat_ini(slidedat)?;
    let chosen = select_bounded_level(&config.levels)?;
    let records = parse_index_dat_level(index_dat, &config, chosen.level)?;

    let (canvas, stats) = composite_mrxs_tiles(&config, chosen, &records, |rec| {
        let fname = tile_data_file(&config, rec)?;
        let (_, data) = files
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(fname))
            .ok_or_else(|| {
                CodecError::MalformedHeader(format!("MRXS archive missing data file {fname}"))
            })?;
        let start = rec.data_offset as usize;
        let end = start
            .checked_add(rec.data_length as usize)
            .ok_or(CodecError::OutOfBounds)?;
        Ok(data
            .get(start..end)
            .ok_or(CodecError::OutOfBounds)?
            .to_vec())
    })?;

    Ok(build_mrxs_decoded_image(
        name, &config, chosen, canvas, stats,
    ))
}

fn tile_data_file<'a>(
    config: &'a MrxsSlideConfig,
    rec: &MrxsTileRecord,
) -> Result<&'a str, CodecError> {
    config
        .data_files
        .get(rec.file_number as usize)
        .map(String::as_str)
        .ok_or_else(|| {
            CodecError::MalformedHeader(format!(
                "MRXS tile references undeclared data file {}",
                rec.file_number
            ))
        })
}

/// Decode a standalone `.mrxs` stub (returns a clear error explaining that the companion
/// MIRAX data directory is required via `decode_path`, unless packaged as a ZIP).
pub fn decode_mrxs_bytes(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04" {
        let mut archive = zip::ZipArchive::new(std::io::Cursor::new(bytes))
            .map_err(|e| CodecError::MalformedHeader(format!("Invalid MRXS ZIP: {e}")))?;
        let mut files = BTreeMap::new();
        let mut total_bytes = 0usize;
        for i in 0..archive.len().min(512) {
            let entry = archive
                .by_index(i)
                .map_err(|e| CodecError::MalformedHeader(format!("MRXS ZIP entry error: {e}")))?;
            if entry.is_dir() {
                continue;
            }
            let raw_name = entry
                .name()
                .map_err(|e| CodecError::MalformedHeader(format!("Invalid MRXS ZIP name: {e}")))?;
            let base_name = raw_name
                .rsplit(['/', '\\'])
                .next()
                .unwrap_or("")
                .to_string();
            if base_name.is_empty() {
                continue;
            }
            let remaining = MAX_DECODED_IMAGE_BYTES - total_bytes;
            let limit = if base_name.eq_ignore_ascii_case("Slidedat.ini") {
                MAX_MRXS_INI_BYTES
            } else if base_name.eq_ignore_ascii_case("Index.dat") {
                MAX_MRXS_INDEX_BYTES
            } else {
                remaining
            }
            .min(remaining);
            // One byte past the limit is enough for the size checks to reject the entry.
            let mut buf = Vec::new();
            entry.take(limit as u64 + 1).read_to_end(&mut buf)?;
            total_bytes = total_bytes
                .checked_add(buf.len())
                .ok_or(CodecError::OutOfBounds)?;
            if total_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::UnsupportedFormat(
                    "MRXS ZIP archive exceeds 512 MiB safety limit".to_string(),
                ));
            }
            files.insert(base_name, buf);
        }
        return decode_mrxs_from_files(name, &files);
    }

    Err(CodecError::UnsupportedFormat(
        "3DHISTECH .mrxs slides require their companion directory (Slidedat.ini, Index.dat, Data*.dat); open the .mrxs file or slide folder from disk (decode_path) or a zipped .mrxs bundle".to_string(),
    ))
}

#[cfg(not(target_arch = "wasm32"))]
fn resolve_mrxs_dir(path: &Path) -> Result<PathBuf, CodecError> {
    let path_lmeta = fs::symlink_metadata(path)?;
    if path_lmeta.file_type().is_symlink() {
        return Err(CodecError::MalformedHeader(format!(
            "SYMLINK_REFUSED: MRXS path cannot be a symlink: {}",
            path.display()
        )));
    }
    if path_lmeta.file_type().is_dir() {
        return Ok(fs::canonicalize(path)?);
    }
    let stem = path
        .file_stem()
        .ok_or_else(|| CodecError::MalformedHeader("Invalid .mrxs file path".to_string()))?;
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let parent_canon = fs::canonicalize(parent)?;
    let candidate = parent.join(stem);
    let cand_lmeta = fs::symlink_metadata(&candidate).map_err(|_| {
        CodecError::MalformedHeader(format!(
            "3DHISTECH .mrxs companion folder not found at {}",
            candidate.display()
        ))
    })?;
    if cand_lmeta.file_type().is_symlink() {
        return Err(CodecError::MalformedHeader(format!(
            "SYMLINK_REFUSED: MRXS companion directory cannot be a symlink: {}",
            candidate.display()
        )));
    }
    if !cand_lmeta.file_type().is_dir() {
        return Err(CodecError::MalformedHeader(format!(
            "3DHISTECH .mrxs companion folder is not a directory at {}",
            candidate.display()
        )));
    }
    let dir_canon = fs::canonicalize(&candidate)?;
    if !dir_canon.starts_with(&parent_canon) {
        return Err(CodecError::MalformedHeader(
            "MRXS companion directory escapes slide parent directory".to_string(),
        ));
    }
    Ok(dir_canon)
}

#[cfg(not(target_arch = "wasm32"))]
fn safe_companion_file(dir_canon: &Path, filename: &str) -> Result<PathBuf, CodecError> {
    if filename.is_empty()
        || filename.contains('/')
        || filename.contains('\\')
        || filename.contains('\0')
        || filename == "."
        || filename == ".."
    {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid MRXS companion filename: {filename}"
        )));
    }
    let mut comps = Path::new(filename).components();
    match (comps.next(), comps.next()) {
        (Some(std::path::Component::Normal(_)), None) => {}
        _ => {
            return Err(CodecError::MalformedHeader(format!(
                "Invalid MRXS companion filename: {filename}"
            )));
        }
    }
    let joined = dir_canon.join(filename);
    let lmeta = fs::symlink_metadata(&joined)?;
    if lmeta.file_type().is_symlink() {
        return Err(CodecError::MalformedHeader(format!(
            "SYMLINK_REFUSED: MRXS companion file cannot be a symlink: {filename}"
        )));
    }
    if !lmeta.file_type().is_file() {
        return Err(CodecError::MalformedHeader(format!(
            "MRXS companion entry is not a regular file: {filename}"
        )));
    }
    let canon = fs::canonicalize(&joined)?;
    if !canon.starts_with(dir_canon) {
        return Err(CodecError::MalformedHeader(
            "MRXS companion file escapes slide directory".to_string(),
        ));
    }
    Ok(canon)
}

/// Read a companion file, checking its size limit before and during the read.
#[cfg(not(target_arch = "wasm32"))]
fn read_mrxs_companion(
    path: &Path,
    max_bytes: usize,
    label: &str,
    limit_label: &str,
) -> Result<Vec<u8>, CodecError> {
    read_bounded_regular_file(path, max_bytes).map_err(|err| match err {
        CodecError::OutOfBounds => {
            CodecError::MalformedHeader(format!("MRXS {label} exceeds {limit_label} safety limit"))
        }
        other => other,
    })
}

/// Decode a local 3DHISTECH `.mrxs` file (with companion directory) or slide folder.
#[cfg(not(target_arch = "wasm32"))]
pub fn decode_mrxs_path(path: &Path) -> Result<DecodedImage, CodecError> {
    let dir_canon = resolve_mrxs_dir(path)?;
    let slidedat_path = safe_companion_file(&dir_canon, "Slidedat.ini")?;
    let index_path = safe_companion_file(&dir_canon, "Index.dat")?;

    let slidedat_bytes =
        read_mrxs_companion(&slidedat_path, MAX_MRXS_INI_BYTES, "Slidedat.ini", "2 MiB")?;
    let index_bytes =
        read_mrxs_companion(&index_path, MAX_MRXS_INDEX_BYTES, "Index.dat", "64 MiB")?;
    let config = parse_slidedat_ini(&slidedat_bytes)?;
    let chosen = select_bounded_level(&config.levels)?;
    let records = parse_index_dat_level(&index_bytes, &config, chosen.level)?;

    let mut open_handles: BTreeMap<u32, fs::File> = BTreeMap::new();
    let (canvas, stats) = composite_mrxs_tiles(&config, chosen, &records, |rec| {
        let file = match open_handles.entry(rec.file_number) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => {
                let data_path = safe_companion_file(&dir_canon, tile_data_file(&config, rec)?)?;
                e.insert(open_regular_file_no_follow(&data_path)?.0)
            }
        };
        file.seek(SeekFrom::Start(u64::from(rec.data_offset)))?;
        let mut tile_buf = vec![0u8; rec.data_length as usize];
        file.read_exact(&mut tile_buf)?;
        Ok(tile_buf)
    })?;

    let name = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("slide.mrxs");
    Ok(build_mrxs_decoded_image(
        name, &config, chosen, canvas, stats,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn minimal_png_tile(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, w, h);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut writer = enc.write_header().unwrap();
            let mut pixels = Vec::with_capacity((w * h * 3) as usize);
            for _ in 0..(w * h) {
                pixels.extend_from_slice(&rgb);
            }
            writer.write_image_data(&pixels).unwrap();
        }
        buf
    }

    #[test]
    fn parses_slidedat_and_decodes_synthetic_mrxs_tile_pyramid() {
        let slidedat = concat!(
            "[GENERAL]\n",
            "SLIDE_VERSION = 01.02\n",
            "SLIDE_ID = TESTSLIDE01\n",
            "OBJECTIVE_MAGNIFICATION = 40\n",
            "IMAGENUMBER_X = 2\n",
            "IMAGENUMBER_Y = 1\n",
            "CAMERA_IMAGE_DIVISIONS_PER_SIDE = 1\n",
            "[HIERARCHICAL]\n",
            "HIER_0_COUNT = 1\n",
            "HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n",
            "[LAYER_0_LEVEL_0_SECTION]\n",
            "DIGITIZER_WIDTH = 8\n",
            "DIGITIZER_HEIGHT = 8\n",
            "MICROMETER_PER_PIXEL_X = 0.2425\n",
            "MICROMETER_PER_PIXEL_Y = 0.2425\n",
            "IMAGE_FORMAT = PNG\n",
            "[DATAFILE]\n",
            "FILE_COUNT = 1\n",
            "FILE_0 = Data0000.dat\n"
        );
        let tile0 = minimal_png_tile(8, 8, [220, 40, 60]);
        let tile1 = minimal_png_tile(8, 8, [30, 140, 210]);
        let mut data0 = Vec::new();
        let off0 = data0.len() as u32;
        data0.extend_from_slice(&tile0);
        let off1 = data0.len() as u32;
        data0.extend_from_slice(&tile1);

        // Build Index.dat: header ("01.02" + "TESTSLIDE01") + root_ptr + level0_ptr + page(2 records)
        let mut idx = Vec::new();
        idx.extend_from_slice(b"01.02TESTSLIDE01");
        let root_off = (idx.len() + 4) as u32;
        idx.extend_from_slice(&root_off.to_le_bytes());
        let page_off = (idx.len() + 4) as u32;
        idx.extend_from_slice(&page_off.to_le_bytes());
        // Page: count=2, next_page=0
        idx.extend_from_slice(&2u32.to_le_bytes());
        idx.extend_from_slice(&0u32.to_le_bytes());
        // Record 0 (x=0, y=0)
        idx.extend_from_slice(&0u32.to_le_bytes());
        idx.extend_from_slice(&off0.to_le_bytes());
        idx.extend_from_slice(&(tile0.len() as u32).to_le_bytes());
        idx.extend_from_slice(&0u32.to_le_bytes());
        // Record 1 (x=1, y=0)
        idx.extend_from_slice(&1u32.to_le_bytes());
        idx.extend_from_slice(&off1.to_le_bytes());
        idx.extend_from_slice(&(tile1.len() as u32).to_le_bytes());
        idx.extend_from_slice(&0u32.to_le_bytes());

        let mut files = BTreeMap::new();
        files.insert("Slidedat.ini".to_string(), slidedat.as_bytes().to_vec());
        files.insert("Index.dat".to_string(), idx);
        files.insert("Data0000.dat".to_string(), data0);

        let img = decode_mrxs_from_files("sample.mrxs", &files).expect("decode_mrxs_from_files");
        assert_eq!(img.format, DetectedFormat::MiraxMrxs);
        assert_eq!(img.size_x, 16);
        assert_eq!(img.size_y, 8);
        assert_eq!(img.size_c, 3);
        assert!((img.calibration.size_x.unwrap() - 0.2425).abs() < 1e-6);
        assert_eq!(
            img.metadata.get("mrxs.tiles_decoded").map(String::as_str),
            Some("2")
        );
        let PixelBuffer::U8(ref px) = img.planes[0].pixels else {
            panic!("expected u8 RGB plane");
        };
        assert_eq!(&px[0..3], &[220, 40, 60]);
        assert_eq!(&px[8 * 3..8 * 3 + 3], &[30, 140, 210]);
    }
}
