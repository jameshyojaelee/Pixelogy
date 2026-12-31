//! Clean-room pure-Rust decoder and lazy multi-resolution pyramid streamer for
//! Bitplane / Oxford Instruments Imaris `.ims` (HDF5) containers.
//!
//! Structure decoded via `crate::hdf5`:
//! - `DataSet/ResolutionLevel <r>/TimePoint <t>/Channel <c>/Data`
//! - `DataSetInfo/Image` (`X`, `Y`, `Z`, `ExtMin0/1/2`, `ExtMax0/1/2`, `Unit`)
//! - `DataSetInfo/Channel <c>` (`Name`, `Color`, `ColorMode`, `ColorRange`,
//!   `LSMEmissionWavelength`, `LSMExcitationWavelength`)

use crate::error::CodecError;
use crate::hdf5::{self, Hdf5ByteOrder, Hdf5Datatype, Hdf5File};
use crate::pyramid::{PyramidLevelInfo, PyramidTileData, MAX_PYRAMID_TILE_SIZE};
use crate::tiff_io::{MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType, PyramidLevelMeta,
};
use half::f16;
use std::collections::BTreeMap;

/// Returns `true` if `bytes` is an HDF5 container matching Imaris `.ims` layout
/// (`DataSet` and `DataSetInfo` groups or `ImarisDataSet` root attribute).
pub fn is_ims_hdf5(bytes: &[u8]) -> bool {
    if !hdf5::is_hdf5_magic(bytes) {
        return false;
    }
    let Ok(h5) = Hdf5File::open(bytes) else {
        return false;
    };
    let Ok(children) = h5.list_children("/") else {
        return false;
    };
    let has_dataset = children.iter().any(|c| c == "DataSet");
    let has_info = children.iter().any(|c| c == "DataSetInfo");
    if has_dataset && has_info {
        return true;
    }
    h5.read_attr_string("/", "ImarisDataSet")
        .ok()
        .flatten()
        .is_some()
}

#[derive(Debug, Clone)]
struct ImsLevelDescriptor {
    level_num: usize,
    level_name: String,
    first_tp_name: String,
    first_ch_name: String,
    width: u32,
    height: u32,
    depth: usize,
    tile_width: u32,
    tile_height: u32,
    source_pixel_type: PixelType,
    effective_bit_depth: u8,
}

fn parse_numbered_children(children: Vec<String>, prefix: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for name in children {
        if let Some(rest) = name.strip_prefix(prefix) {
            if let Ok(idx) = rest.trim().parse::<usize>() {
                out.push((idx, name));
            }
        }
    }
    out.sort_by_key(|(idx, _)| *idx);
    out
}

fn unit_to_um_factor(unit: &str) -> (f64, String) {
    match unit.trim().to_ascii_lowercase().as_str() {
        "" | "um" | "µm" | "μm" | "micron" | "microns" | "micrometer" | "micrometers" => {
            (1.0, "µm".to_string())
        }
        "nm" | "nanometer" | "nanometers" => (1e-3, "µm".to_string()),
        "mm" | "millimeter" | "millimeters" => (1e3, "µm".to_string()),
        "cm" | "centimeter" | "centimeters" => (1e4, "µm".to_string()),
        "m" | "meter" | "meters" => (1e6, "µm".to_string()),
        other => (1.0, other.to_string()),
    }
}

fn parse_imaris_color(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(hex) = s.strip_prefix('#') {
        if hex.len() == 6 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            return Some(format!("#{}", hex.to_ascii_uppercase()));
        }
    }
    let parts: Vec<f64> = s
        .split_whitespace()
        .filter_map(|tok| tok.parse::<f64>().ok())
        .collect();
    if parts.len() >= 3 && parts.iter().all(|v| v.is_finite()) {
        let scale = if parts[0] <= 1.0 && parts[1] <= 1.0 && parts[2] <= 1.0 {
            255.0
        } else {
            1.0
        };
        let r = (parts[0] * scale).round().clamp(0.0, 255.0) as u8;
        let g = (parts[1] * scale).round().clamp(0.0, 255.0) as u8;
        let b = (parts[2] * scale).round().clamp(0.0, 255.0) as u8;
        return Some(format!("#{r:02X}{g:02X}{b:02X}"));
    }
    None
}

fn hdf5_dtype_to_pixel_type(dt: &Hdf5Datatype) -> Result<(PixelType, u8), CodecError> {
    match dt {
        Hdf5Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => Ok((PixelType::U8, 8)),
        Hdf5Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => Ok((PixelType::I16, 8)),
        Hdf5Datatype::FixedPoint {
            size: 2,
            signed: false,
            bit_precision,
            ..
        } => {
            if *bit_precision == 12 {
                Ok((PixelType::U12, 12))
            } else {
                Ok((PixelType::U16, 16))
            }
        }
        Hdf5Datatype::FixedPoint {
            size: 2,
            signed: true,
            ..
        } => Ok((PixelType::I16, 16)),
        Hdf5Datatype::FixedPoint { size: 4 | 8, .. } => Ok((PixelType::F32, 32)),
        Hdf5Datatype::Float { size: 2, .. } => Ok((PixelType::F16, 16)),
        Hdf5Datatype::Float { size: 4, .. } => Ok((PixelType::F32, 32)),
        Hdf5Datatype::Float { size: 8, .. } => Ok((PixelType::F64, 64)),
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported Imaris HDF5 pixel datatype: {other:?}"
        ))),
    }
}

fn raw_slice_to_pixel_buffer(
    raw: &[u8],
    dt: &Hdf5Datatype,
    pixel_count: usize,
) -> Result<PixelBuffer, CodecError> {
    match dt {
        Hdf5Datatype::FixedPoint {
            size: 1,
            signed: false,
            ..
        } => {
            if raw.len() < pixel_count {
                return Err(CodecError::OutOfBounds);
            }
            Ok(PixelBuffer::U8(raw[..pixel_count].to_vec()))
        }
        Hdf5Datatype::FixedPoint {
            size: 1,
            signed: true,
            ..
        } => {
            if raw.len() < pixel_count {
                return Err(CodecError::OutOfBounds);
            }
            Ok(PixelBuffer::I16(
                raw[..pixel_count]
                    .iter()
                    .map(|&b| i16::from(b as i8))
                    .collect(),
            ))
        }
        Hdf5Datatype::FixedPoint {
            size: 2,
            signed: false,
            byte_order,
            ..
        } => {
            let need = pixel_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(2) {
                out.push(if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::U16(out))
        }
        Hdf5Datatype::FixedPoint {
            size: 2,
            signed: true,
            byte_order,
            ..
        } => {
            let need = pixel_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(2) {
                out.push(if le {
                    i16::from_le_bytes([c[0], c[1]])
                } else {
                    i16::from_be_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::I16(out))
        }
        Hdf5Datatype::FixedPoint {
            size: 4,
            signed,
            byte_order,
            ..
        } => {
            let need = pixel_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(4) {
                let v = if *signed {
                    let i = if le {
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    };
                    i as f32
                } else {
                    let u = if le {
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    };
                    u as f32
                };
                out.push(v);
            }
            Ok(PixelBuffer::F32(out))
        }
        Hdf5Datatype::Float {
            size: 2,
            byte_order,
        } => {
            let need = pixel_count.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(2) {
                let bits = if le {
                    u16::from_le_bytes([c[0], c[1]])
                } else {
                    u16::from_be_bytes([c[0], c[1]])
                };
                out.push(f16::from_bits(bits).to_f32());
            }
            Ok(PixelBuffer::F32(out))
        }
        Hdf5Datatype::Float {
            size: 4,
            byte_order,
        } => {
            let need = pixel_count.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(4) {
                out.push(if le {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                });
            }
            Ok(PixelBuffer::F32(out))
        }
        Hdf5Datatype::Float {
            size: 8,
            byte_order,
        } => {
            let need = pixel_count.checked_mul(8).ok_or(CodecError::OutOfBounds)?;
            if raw.len() < need {
                return Err(CodecError::OutOfBounds);
            }
            let le = *byte_order == Hdf5ByteOrder::Little;
            let mut out = Vec::with_capacity(pixel_count);
            for c in raw[..need].chunks_exact(8) {
                let v = if le {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                } else {
                    f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported Imaris pixel buffer datatype: {other:?}"
        ))),
    }
}

fn read_ims_attr_usize(h5: &Hdf5File<'_>, path: &str, name: &str) -> Option<usize> {
    if let Ok(Some(v)) = h5.read_attr_f64(path, name) {
        if v.is_finite() && v >= 0.0 {
            return Some(v.round() as usize);
        }
    }
    h5.read_attr_string(path, name)
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<usize>().ok())
}

fn read_ims_attr_f64(h5: &Hdf5File<'_>, path: &str, name: &str) -> Option<f64> {
    if let Ok(Some(v)) = h5.read_attr_f64(path, name) {
        if v.is_finite() {
            return Some(v);
        }
    }
    h5.read_attr_string(path, name)
        .ok()
        .flatten()
        .and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn collect_ims_levels(h5: &Hdf5File<'_>) -> Result<Vec<ImsLevelDescriptor>, CodecError> {
    let ds_children = h5.list_children("/DataSet")?;
    let res_levels = parse_numbered_children(ds_children, "ResolutionLevel");
    if res_levels.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Imaris .ims file has no DataSet/ResolutionLevel groups".to_string(),
        ));
    }

    let info_x = read_ims_attr_usize(h5, "/DataSetInfo/Image", "X");
    let info_y = read_ims_attr_usize(h5, "/DataSetInfo/Image", "Y");
    let info_z = read_ims_attr_usize(h5, "/DataSetInfo/Image", "Z");

    let mut out = Vec::with_capacity(res_levels.len());
    for (level_num, level_name) in res_levels {
        let level_path = format!("/DataSet/{level_name}");
        let tp_list = parse_numbered_children(h5.list_children(&level_path)?, "TimePoint");
        let Some((_, first_tp_name)) = tp_list.into_iter().next() else {
            continue;
        };
        let tp_path = format!("{level_path}/{first_tp_name}");
        let ch_list = parse_numbered_children(h5.list_children(&tp_path)?, "Channel");
        let Some((_, first_ch_name)) = ch_list.into_iter().next() else {
            continue;
        };
        let ch_path = format!("{tp_path}/{first_ch_name}");
        let data_path = format!("{ch_path}/Data");
        let Ok(info) = h5.dataset_info(&data_path) else {
            continue;
        };
        if info.shape.len() != 3 {
            continue;
        }
        let (ds_z, ds_y, ds_x) = (info.shape[0], info.shape[1], info.shape[2]);

        let ch_x = read_ims_attr_usize(h5, &ch_path, "ImageSizeX");
        let ch_y = read_ims_attr_usize(h5, &ch_path, "ImageSizeY");
        let ch_z = read_ims_attr_usize(h5, &ch_path, "ImageSizeZ");

        let eff_x = ch_x
            .or(if level_num == 0 { info_x } else { None })
            .map(|v| (v as u64).min(ds_x))
            .unwrap_or(ds_x);
        let eff_y = ch_y
            .or(if level_num == 0 { info_y } else { None })
            .map(|v| (v as u64).min(ds_y))
            .unwrap_or(ds_y);
        let eff_z = ch_z
            .or(if level_num == 0 { info_z } else { None })
            .map(|v| (v as u64).min(ds_z))
            .unwrap_or(ds_z);

        let width = u32::try_from(eff_x).map_err(|_| CodecError::OutOfBounds)?;
        let height = u32::try_from(eff_y).map_err(|_| CodecError::OutOfBounds)?;
        let depth = usize::try_from(eff_z).map_err(|_| CodecError::OutOfBounds)?;
        if width == 0 || height == 0 || depth == 0 {
            continue;
        }

        let (tile_width, tile_height) = match &info.chunk_shape {
            Some(cs) if cs.len() == 3 => (
                u32::try_from(cs[2])
                    .unwrap_or(512)
                    .clamp(1, MAX_PYRAMID_TILE_SIZE),
                u32::try_from(cs[1])
                    .unwrap_or(512)
                    .clamp(1, MAX_PYRAMID_TILE_SIZE),
            ),
            _ => (
                width.min(512).clamp(1, MAX_PYRAMID_TILE_SIZE),
                height.min(512).clamp(1, MAX_PYRAMID_TILE_SIZE),
            ),
        };

        let (source_pixel_type, effective_bit_depth) = hdf5_dtype_to_pixel_type(&info.datatype)?;

        out.push(ImsLevelDescriptor {
            level_num,
            level_name,
            first_tp_name,
            first_ch_name,
            width,
            height,
            depth,
            tile_width,
            tile_height,
            source_pixel_type,
            effective_bit_depth,
        });
    }

    if out.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Imaris .ims contains no readable 3D Data datasets".to_string(),
        ));
    }

    // Sort strictly descending by pixel area so Level 0 is highest resolution
    out.sort_by(|a, b| {
        let area_a = u64::from(a.width).saturating_mul(u64::from(a.height));
        let area_b = u64::from(b.width).saturating_mul(u64::from(b.height));
        area_b
            .cmp(&area_a)
            .then_with(|| a.level_num.cmp(&b.level_num))
    });

    Ok(out)
}

/// Inspect multi-resolution pyramid levels inside an Imaris `.ims` file without decoding pixels.
pub fn inspect_ims_pyramid_levels(bytes: &[u8]) -> Result<Vec<PyramidLevelInfo>, CodecError> {
    let h5 = Hdf5File::open(bytes)?;
    let levels = collect_ims_levels(&h5)?;
    let base_w = f64::from(levels[0].width.max(1));

    Ok(levels
        .into_iter()
        .enumerate()
        .map(|(idx, lv)| PyramidLevelInfo {
            level: idx,
            width: lv.width,
            height: lv.height,
            downsample: if idx == 0 {
                1.0
            } else {
                (base_w / f64::from(lv.width.max(1))).max(1.0)
            },
            tile_width: lv.tile_width,
            tile_height: lv.tile_height,
            tile_size: lv.tile_width.max(lv.tile_height),
            samples_per_pixel: 1,
            source_pixel_type: lv.source_pixel_type,
            effective_bit_depth: lv.effective_bit_depth,
            ifd_index: Some(lv.level_num),
            sub_ifd_index: None,
        })
        .collect())
}

/// Read a single bounded 2D tile `(tile_x, tile_y)` at `level` from an Imaris `.ims` pyramid,
/// decompressing only the HDF5 chunks intersecting that tile (Z=0, T=0, C=0).
pub fn read_ims_pyramid_tile(
    bytes: &[u8],
    level: usize,
    tile_x: u32,
    tile_y: u32,
    tile_size: u32,
) -> Result<PyramidTileData, CodecError> {
    if tile_size == 0 || tile_size > MAX_PYRAMID_TILE_SIZE {
        return Err(CodecError::OutOfBounds);
    }
    let h5 = Hdf5File::open(bytes)?;
    let levels = collect_ims_levels(&h5)?;
    let base_w = f64::from(levels[0].width.max(1));
    let lv = levels.get(level).ok_or(CodecError::OutOfBounds)?;

    let x0 = tile_x
        .checked_mul(tile_size)
        .ok_or(CodecError::OutOfBounds)?;
    let y0 = tile_y
        .checked_mul(tile_size)
        .ok_or(CodecError::OutOfBounds)?;
    if x0 >= lv.width || y0 >= lv.height {
        return Err(CodecError::OutOfBounds);
    }
    let crop_w = tile_size.min(lv.width - x0);
    let crop_h = tile_size.min(lv.height - y0);

    let data_path = format!(
        "/DataSet/{}/{}/{}/Data",
        lv.level_name, lv.first_tp_name, lv.first_ch_name
    );
    let (dt, raw) = h5.read_dataset_slice_3d(
        &data_path,
        0..1,
        u64::from(y0)..u64::from(y0 + crop_h),
        u64::from(x0)..u64::from(x0 + crop_w),
    )?;
    let pixel_count = (crop_w as usize)
        .checked_mul(crop_h as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let pixels = raw_slice_to_pixel_buffer(&raw, &dt, pixel_count)?;

    let downsample = if level == 0 {
        1.0
    } else {
        (base_w / f64::from(lv.width.max(1))).max(1.0)
    };

    Ok(PyramidTileData {
        level,
        tile_x,
        tile_y,
        width: crop_w,
        height: crop_h,
        downsample,
        samples_per_pixel: 1,
        source_pixel_type: lv.source_pixel_type,
        effective_bit_depth: lv.effective_bit_depth,
        pixels,
    })
}

/// Decode a Bitplane / Oxford Instruments Imaris `.ims` file at full resolution (`ResolutionLevel 0`)
/// while populating pyramid level metadata across all resolution levels.
pub fn decode_ims(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let h5 = Hdf5File::open(bytes)?;
    let levels = collect_ims_levels(&h5)?;
    let base = &levels[0];

    let level0_path = format!("/DataSet/{}", base.level_name);
    let timepoints = parse_numbered_children(h5.list_children(&level0_path)?, "TimePoint");
    if timepoints.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Imaris .ims ResolutionLevel 0 has no TimePoint groups".to_string(),
        ));
    }
    let first_tp_path = format!("{level0_path}/{}", timepoints[0].1);
    let channels_found = parse_numbered_children(h5.list_children(&first_tp_path)?, "Channel");
    if channels_found.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Imaris .ims TimePoint 0 has no Channel groups".to_string(),
        ));
    }
    if channels_found.len() > MAX_CHANNELS {
        return Err(CodecError::OutOfBounds);
    }

    let size_x = base.width;
    let size_y = base.height;
    let size_z = base.depth;
    let size_c = channels_found.len();
    let size_t = timepoints.len();

    let total_planes = size_z
        .checked_mul(size_c)
        .and_then(|v| v.checked_mul(size_t))
        .ok_or(CodecError::OutOfBounds)?;
    if total_planes > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    // Physical calibration from DataSetInfo/Image
    let img_info_path = "/DataSetInfo/Image";
    let unit_raw = h5
        .read_attr_string(img_info_path, "Unit")
        .ok()
        .flatten()
        .unwrap_or_else(|| "um".to_string());
    let (unit_factor, unit_label) = unit_to_um_factor(&unit_raw);

    let ext_min0 = read_ims_attr_f64(&h5, img_info_path, "ExtMin0");
    let ext_max0 = read_ims_attr_f64(&h5, img_info_path, "ExtMax0");
    let ext_min1 = read_ims_attr_f64(&h5, img_info_path, "ExtMin1");
    let ext_max1 = read_ims_attr_f64(&h5, img_info_path, "ExtMax1");
    let ext_min2 = read_ims_attr_f64(&h5, img_info_path, "ExtMin2");
    let ext_max2 = read_ims_attr_f64(&h5, img_info_path, "ExtMax2");

    let dx = match (ext_min0, ext_max0) {
        (Some(mn), Some(mx)) if (mx - mn).abs() > 0.0 && size_x > 0 => {
            Some(((mx - mn).abs() / f64::from(size_x)) * unit_factor)
        }
        _ => None,
    };
    let dy = match (ext_min1, ext_max1) {
        (Some(mn), Some(mx)) if (mx - mn).abs() > 0.0 && size_y > 0 => {
            Some(((mx - mn).abs() / f64::from(size_y)) * unit_factor)
        }
        _ => None,
    };
    let dz = match (ext_min2, ext_max2) {
        (Some(mn), Some(mx)) if (mx - mn).abs() > 0.0 && size_z > 0 => {
            Some(((mx - mn).abs() / (size_z as f64)) * unit_factor)
        }
        _ => None,
    };

    let calibration = PhysicalCalibration {
        size_x: dx,
        size_y: dy.or(dx),
        size_z: dz,
        unit: if dx.is_some() || dy.is_some() || dz.is_some() {
            unit_label
        } else {
            "px".to_string()
        },
        time_increment_s: None,
        source: if dx.is_some() || dy.is_some() || dz.is_some() {
            "imaris_dataset_info".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    // Parse DataSetInfo/Channel <c> metadata
    let mut channels = Vec::with_capacity(size_c);
    let mut metadata = BTreeMap::new();
    for (idx, (ch_num, _)) in channels_found.iter().enumerate() {
        let info_ch_path = format!("/DataSetInfo/Channel {ch_num}");
        let ch_name = h5
            .read_attr_string(&info_ch_path, "Name")
            .ok()
            .flatten()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Channel {ch_num}"));
        let color_hex = h5
            .read_attr_string(&info_ch_path, "Color")
            .ok()
            .flatten()
            .and_then(|s| parse_imaris_color(&s));
        if let Ok(Some(color_mode)) = h5.read_attr_string(&info_ch_path, "ColorMode") {
            metadata.insert(format!("ims.channel.{idx}.color_mode"), color_mode);
        }
        let emission_nm =
            read_ims_attr_f64(&h5, &info_ch_path, "LSMEmissionWavelength").filter(|&v| v > 0.0);
        let excitation_nm =
            read_ims_attr_f64(&h5, &info_ch_path, "LSMExcitationWavelength").filter(|&v| v > 0.0);
        let (display_min, display_max) = h5
            .read_attr_string(&info_ch_path, "ColorRange")
            .ok()
            .flatten()
            .and_then(|s| {
                let parts: Vec<f64> = s
                    .split_whitespace()
                    .filter_map(|t| t.parse::<f64>().ok())
                    .collect();
                if parts.len() >= 2 && parts[0].is_finite() && parts[1].is_finite() {
                    Some((Some(parts[0]), Some(parts[1])))
                } else {
                    None
                }
            })
            .unwrap_or((None, None));

        channels.push(ChannelMeta {
            index: idx,
            id: format!("IMS:Channel:{ch_num}"),
            name: ch_name,
            color_hex,
            excitation_nm,
            emission_nm,
            fluorophore: None,
            exposure_ms: None,
            display_min,
            display_max,
        });
    }

    if let Ok(Some(ver)) = h5.read_attr_string("/", "ImarisVersion") {
        metadata.insert("ims.version".to_string(), ver);
    }
    metadata.insert(
        "ims.resolution_levels".to_string(),
        levels.len().to_string(),
    );

    // Decode all Level 0 planes (T, C, Z)
    let pixel_count = (size_x as usize)
        .checked_mul(size_y as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let mut planes = Vec::with_capacity(total_planes);
    let mut cumulative_bytes = 0usize;

    for (t_idx, (_tp_num, tp_name)) in timepoints.iter().enumerate() {
        for (c_idx, (_ch_num, ch_name)) in channels_found.iter().enumerate() {
            let data_path = format!("{level0_path}/{tp_name}/{ch_name}/Data");
            let (dt, raw_vol) = h5.read_dataset_slice_3d(
                &data_path,
                0..(size_z as u64),
                0..u64::from(size_y),
                0..u64::from(size_x),
            )?;
            let (plane_pt, plane_bd) = hdf5_dtype_to_pixel_type(&dt)?;
            let elem_size = dt.element_size(8);
            let plane_raw_bytes = pixel_count
                .checked_mul(elem_size)
                .ok_or(CodecError::OutOfBounds)?;

            for z_idx in 0..size_z {
                let start = z_idx
                    .checked_mul(plane_raw_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let end = start
                    .checked_add(plane_raw_bytes)
                    .ok_or(CodecError::OutOfBounds)?;
                let slice = raw_vol.get(start..end).ok_or(CodecError::OutOfBounds)?;
                let pixels = raw_slice_to_pixel_buffer(slice, &dt, pixel_count)?;
                cumulative_bytes = cumulative_bytes
                    .checked_add(pixels.byte_len())
                    .ok_or(CodecError::OutOfBounds)?;
                if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                planes.push(ImagePlane {
                    c: c_idx,
                    z: z_idx,
                    t: t_idx,
                    width: size_x,
                    height: size_y,
                    samples_per_pixel: 1,
                    source_pixel_type: plane_pt,
                    effective_bit_depth: plane_bd,
                    pixels,
                    label: channels.get(c_idx).map(|ch| ch.name.clone()),
                });
            }
        }
    }

    let pyramid_levels: Vec<PyramidLevelMeta> = levels
        .iter()
        .enumerate()
        .map(|(idx, lv)| PyramidLevelMeta {
            level: idx,
            width: lv.width,
            height: lv.height,
            tile_width: Some(lv.tile_width),
            tile_height: Some(lv.tile_height),
            ifd_index: Some(lv.level_num),
        })
        .collect();

    Ok(DecodedImage {
        format: DetectedFormat::ImarisIms,
        name: name.to_string(),
        size_x,
        size_y,
        size_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: base.source_pixel_type,
        effective_bit_depth: base.effective_bit_depth,
        calibration,
        channels,
        pyramid_levels,
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
