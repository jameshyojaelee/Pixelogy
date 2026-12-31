use crate::error::CodecError;
use crate::tiff_io::{
    decode_ifd_plane, TiffDocument, MAX_CHANNELS, MAX_DECODED_IMAGE_BYTES, MAX_PLANES,
    TAG_IJ_METADATA, TAG_IJ_METADATA_BYTE_COUNTS, TAG_IMAGE_DESCRIPTION, TAG_STRIP_OFFSETS,
    TAG_X_RESOLUTION, TAG_Y_RESOLUTION,
};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::io::{Cursor, Read, Write};

const MAX_ROI_ENTRY_BYTES: usize = 16 * 1024 * 1024;
/// Most ROIs accepted from one `RoiSet.zip`.
pub const MAX_ROI_ZIP_ROIS: usize = 65_536;

/// ImageJ reads a 16-bit ROI field below -5000 as unsigned, so a field can hold this range.
const IJ_SHORT_MIN: i32 = -5_000;
const IJ_SHORT_MAX: i32 = 60_535;
/// Largest magnitude for which every whole pixel is exact in `f32`.
const MAX_EXACT_F32: f32 = 16_777_216.0;

pub const ROI_OPTION_SPLINE_FIT: u16 = 1;
pub const ROI_OPTION_DOUBLE_HEADED: u16 = 2;
pub const ROI_OPTION_OUTLINE: u16 = 4;
pub const ROI_OPTION_OVERLAY_LABELS: u16 = 8;
pub const ROI_OPTION_OVERLAY_NAMES: u16 = 16;
pub const ROI_OPTION_OVERLAY_BACKGROUNDS: u16 = 32;
pub const ROI_OPTION_OVERLAY_BOLD: u16 = 64;
pub const ROI_OPTION_SUB_PIXEL_RESOLUTION: u16 = 128;
pub const ROI_OPTION_DRAW_OFFSET: u16 = 256;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[repr(u8)]
pub enum RoiType {
    Polygon = 0,
    Rect = 1,
    Oval = 2,
    Line = 3,
    FreeLine = 4,
    PolyLine = 5,
    NoRoi = 6,
    Freehand = 7,
    Traced = 8,
    Angle = 9,
    Point = 10,
}

impl RoiType {
    pub fn from_u8(val: u8) -> Result<Self, CodecError> {
        match val {
            0 => Ok(Self::Polygon),
            1 => Ok(Self::Rect),
            2 => Ok(Self::Oval),
            3 => Ok(Self::Line),
            4 => Ok(Self::FreeLine),
            5 => Ok(Self::PolyLine),
            6 => Ok(Self::NoRoi),
            7 => Ok(Self::Freehand),
            8 => Ok(Self::Traced),
            9 => Ok(Self::Angle),
            10 => Ok(Self::Point),
            other => Err(CodecError::MalformedHeader(format!(
                "Unknown ImageJ ROI type: {other}"
            ))),
        }
    }
}

/// Bidirectional ImageJ/Fiji `"Iout"` binary ROI representation with 0.0 px pixel-corner parity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageJRoi {
    pub name: String,
    pub roi_type: RoiType,
    pub version: i16,
    pub top: i32,
    pub left: i32,
    pub bottom: i32,
    pub right: i32,
    /// Pixel-corner `[0..W, 0..H]` coordinates (absolute X, Y).
    /// For `Line`, contains `[(x1, y1), (x2, y2)]`.
    pub coordinates: Vec<(f32, f32)>,
    /// Optional subpixel bounds `(xd, yd, widthd, heightd)` for `Rect`/`Oval`.
    pub bounds_f32: Option<(f32, f32, f32, f32)>,
    pub subpixel_resolution: bool,
    pub draw_offset: bool,
    pub stroke_width: f32,
    pub stroke_color: u32,
    pub fill_color: u32,
    pub subtype: i16,
    pub options: u16,
    pub position: i32,
    pub c_position: i32,
    pub z_position: i32,
    pub t_position: i32,
    pub shape_roi_path: Option<Vec<f32>>,
}

impl Default for ImageJRoi {
    fn default() -> Self {
        Self {
            name: String::new(),
            roi_type: RoiType::Rect,
            version: 228,
            top: 0,
            left: 0,
            bottom: 0,
            right: 0,
            coordinates: Vec::new(),
            bounds_f32: None,
            subpixel_resolution: false,
            draw_offset: false,
            stroke_width: 0.0,
            stroke_color: 0,
            fill_color: 0,
            subtype: 0,
            options: 0,
            position: 0,
            c_position: 0,
            z_position: 0,
            t_position: 0,
            shape_roi_path: None,
        }
    }
}

fn be_i16(bytes: &[u8], off: usize) -> Result<i16, CodecError> {
    let end = off.checked_add(2).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(i16::from_be_bytes([b[0], b[1]]))
}

/// Read a 16-bit coordinate the way ImageJ `RoiDecoder.getShort` does.
fn be_ij_short(bytes: &[u8], off: usize) -> Result<i32, CodecError> {
    let raw = be_i16(bytes, off)?;
    Ok(if i32::from(raw) < IJ_SHORT_MIN {
        i32::from(raw as u16)
    } else {
        i32::from(raw)
    })
}

/// Integer field stored next to authoritative `f32` coordinates. It saturates only
/// when the `f32` values carry the real position.
fn ij_short_field(v: i32) -> i16 {
    v.clamp(IJ_SHORT_MIN, IJ_SHORT_MAX) as i16
}

fn fits_i16_field(v: i32) -> bool {
    (IJ_SHORT_MIN..=i32::from(i16::MAX)).contains(&v)
}

/// Integer `(top, left, bottom, right)` box enclosing `points`.
fn enclosing_bounds(points: &[(f32, f32)]) -> (i32, i32, i32, i32) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for &(x, y) in points {
        min_x = min_x.min(x);
        min_y = min_y.min(y);
        max_x = max_x.max(x);
        max_y = max_y.max(y);
    }
    (
        min_y.floor() as i32,
        min_x.floor() as i32,
        max_y.ceil() as i32,
        max_x.ceil() as i32,
    )
}

fn rect_corners((x, y, w, h): (f32, f32, f32, f32)) -> [(f32, f32); 2] {
    [(x, y), (x + w, y + h)]
}

fn check_encodable(values: impl IntoIterator<Item = f32>) -> Result<(), CodecError> {
    for v in values {
        if !v.is_finite() || v.abs() > MAX_EXACT_F32 {
            return Err(CodecError::MalformedHeader(format!(
                "ROI coordinate {v} cannot be stored exactly in an ImageJ .roi file"
            )));
        }
    }
    Ok(())
}

fn be_u16(bytes: &[u8], off: usize) -> Result<u16, CodecError> {
    let end = off.checked_add(2).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u16::from_be_bytes([b[0], b[1]]))
}

fn be_i32(bytes: &[u8], off: usize) -> Result<i32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(i32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn be_u32(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn be_f32(bytes: &[u8], off: usize) -> Result<f32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let b = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(f32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Decode a big-endian ImageJ `"Iout"` `.roi` binary payload.
pub fn decode_roi(bytes: &[u8]) -> Result<ImageJRoi, CodecError> {
    if bytes.len() < 64 || &bytes[0..4] != b"Iout" {
        return Err(CodecError::InvalidMagic);
    }

    let version = be_i16(bytes, 4)?;
    if version < 217 {
        return Err(CodecError::MalformedHeader(format!(
            "Unsupported ImageJ ROI version {version} (< 217)"
        )));
    }

    let raw_type = bytes[6];
    let roi_type = RoiType::from_u8(raw_type)?;

    let mut top = be_ij_short(bytes, 8)?;
    let mut left = be_ij_short(bytes, 10)?;
    let mut bottom = be_ij_short(bytes, 12)?;
    let mut right = be_ij_short(bytes, 14)?;
    let mut n_coords = usize::from(be_u16(bytes, 16)?);
    if n_coords == 0 && roi_type == RoiType::Point {
        // ImageJ stores counts above 65,535 points in the 32-bit SIZE field.
        n_coords = usize::try_from(be_i32(bytes, 18)?).unwrap_or(0);
    }
    let f0 = be_f32(bytes, 18)?;
    let f1 = be_f32(bytes, 22)?;
    let f2 = be_f32(bytes, 26)?;
    let f3 = be_f32(bytes, 30)?;
    let stroke_width_i16 = be_i16(bytes, 34)?;
    let shape_roi_size = be_i32(bytes, 36)?;
    let stroke_color = be_u32(bytes, 40)?;
    let fill_color = be_u32(bytes, 44)?;
    let subtype = be_i16(bytes, 48)?;
    let options = be_u16(bytes, 50)?;
    let position = be_i32(bytes, 56)?;
    let header2_offset = be_i32(bytes, 60)?;

    let subpixel_resolution = (options & ROI_OPTION_SUB_PIXEL_RESOLUTION) != 0;
    let draw_offset = (options & ROI_OPTION_DRAW_OFFSET) != 0;

    let mut coordinates = Vec::new();
    let mut bounds_f32 = None;
    let mut shape_roi_path = None;

    if roi_type == RoiType::Rect && shape_roi_size > 0 {
        let count = usize::try_from(shape_roi_size).map_err(|_| CodecError::OutOfBounds)?;
        let payload_end = count
            .checked_mul(4)
            .and_then(|n| 64usize.checked_add(n))
            .ok_or(CodecError::OutOfBounds)?;
        if payload_end > bytes.len() {
            return Err(CodecError::OutOfBounds);
        }
        let mut path = Vec::with_capacity(count);
        for i in 0..count {
            path.push(be_f32(bytes, 64 + i * 4)?);
        }
        shape_roi_path = Some(path);
    } else if roi_type == RoiType::Line {
        coordinates.push((f0, f1));
        coordinates.push((f2, f3));
    } else if matches!(roi_type, RoiType::Rect | RoiType::Oval) {
        if subpixel_resolution && (f2 > 0.0 || f3 > 0.0) {
            bounds_f32 = Some((f0, f1, f2, f3));
        }
    } else if n_coords > 0 {
        let base_x_off = 64usize;
        let i16_axis_bytes = n_coords.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
        let f32_axis_bytes = n_coords.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
        let base_y_off = base_x_off
            .checked_add(i16_axis_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let subpix_x_off = base_y_off
            .checked_add(i16_axis_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        let subpix_y_off = subpix_x_off
            .checked_add(f32_axis_bytes)
            .ok_or(CodecError::OutOfBounds)?;

        if subpix_x_off > bytes.len() {
            return Err(CodecError::OutOfBounds);
        }

        let has_subpix_payload = subpixel_resolution
            && subpix_y_off.checked_add(f32_axis_bytes).is_some_and(|end| {
                end <= bytes.len() && (header2_offset <= 0 || end <= header2_offset as usize)
            });

        coordinates.reserve(n_coords);
        if has_subpix_payload {
            for i in 0..n_coords {
                let x = be_f32(bytes, subpix_x_off + i * 4)?;
                let y = be_f32(bytes, subpix_y_off + i * 4)?;
                coordinates.push((x, y));
            }
        } else {
            for i in 0..n_coords {
                let dx = be_ij_short(bytes, base_x_off + i * 2)?;
                let dy = be_ij_short(bytes, base_y_off + i * 2)?;
                coordinates.push(((left + dx) as f32, (top + dy) as f32));
            }
        }
    }

    // 16-bit bounds cannot describe positions past 60,535 px. The f32 payload can.
    let float_bounds = match bounds_f32 {
        Some(b) => Some(enclosing_bounds(&rect_corners(b))),
        None if !coordinates.is_empty() => Some(enclosing_bounds(&coordinates)),
        None => None,
    };
    if let Some((t, l, b, r)) = float_bounds {
        if [t, l, b, r]
            .iter()
            .any(|v| !(IJ_SHORT_MIN..=IJ_SHORT_MAX).contains(v))
        {
            (top, left, bottom, right) = (t, l, b, r);
        }
    }

    let mut c_position = 0i32;
    let mut z_position = 0i32;
    let mut t_position = 0i32;
    let mut name = String::new();
    let mut stroke_width = f32::from(stroke_width_i16);

    if header2_offset > 0 {
        let h2 = usize::try_from(header2_offset).map_err(|_| CodecError::OutOfBounds)?;
        if h2.checked_add(24).is_some_and(|end| end <= bytes.len()) {
            c_position = be_i32(bytes, h2 + 4)?;
            z_position = be_i32(bytes, h2 + 8)?;
            t_position = be_i32(bytes, h2 + 12)?;
            let name_offset = be_i32(bytes, h2 + 16)?;
            let name_len = be_i32(bytes, h2 + 20)?;
            if name_offset > 0 && name_len > 0 {
                let noff = name_offset as usize;
                let nchars = name_len as usize;
                let byte_len = nchars.checked_mul(2).ok_or(CodecError::OutOfBounds)?;
                if let Some(nend) = noff.checked_add(byte_len) {
                    if let Some(raw_name) = bytes.get(noff..nend) {
                        let units: Vec<u16> = raw_name
                            .chunks_exact(2)
                            .map(|c| u16::from_be_bytes([c[0], c[1]]))
                            .collect();
                        name = String::from_utf16_lossy(&units);
                    }
                }
            }
            if h2.checked_add(40).is_some_and(|end| end <= bytes.len()) {
                let fsw = be_f32(bytes, h2 + 36)?;
                if fsw > 0.0 {
                    stroke_width = fsw;
                }
            }
        }
    }

    Ok(ImageJRoi {
        name,
        roi_type,
        version,
        top,
        left,
        bottom,
        right,
        coordinates,
        bounds_f32,
        subpixel_resolution,
        draw_offset,
        stroke_width,
        stroke_color,
        fill_color,
        subtype,
        options,
        position,
        c_position,
        z_position,
        t_position,
        shape_roi_path,
    })
}

/// Encode an `ImageJRoi` to a big-endian ImageJ/Fiji `"Iout"` `.roi` binary buffer.
pub fn encode_roi(roi: &ImageJRoi) -> Result<Vec<u8>, CodecError> {
    let mut options = roi.options;
    if roi.subpixel_resolution || roi.bounds_f32.is_some() {
        options |= ROI_OPTION_SUB_PIXEL_RESOLUTION;
    }
    if roi.draw_offset {
        options |= ROI_OPTION_DRAW_OFFSET;
    }

    check_encodable(roi.coordinates.iter().flat_map(|&(x, y)| [x, y]))?;
    check_encodable(roi.shape_roi_path.iter().flatten().copied())?;
    if let Some((x, y, w, h)) = roi.bounds_f32 {
        check_encodable([x, y, w, h, x + w, y + h])?;
    }
    check_encodable([roi.top, roi.left, roi.bottom, roi.right].map(|v| v as f32))?;

    // Derive integer bounding box from coordinates if needed while preserving explicit bounds
    let explicit = (roi.top, roi.left, roi.bottom, roi.right);
    let (top, left, bottom, right) = if explicit != (0, 0, 0, 0) {
        explicit
    } else if !roi.coordinates.is_empty() {
        enclosing_bounds(&roi.coordinates)
    } else if let Some(b) = roi.bounds_f32 {
        enclosing_bounds(&rect_corners(b))
    } else {
        explicit
    };
    let bounds_fit = [top, left, bottom, right].into_iter().all(fits_i16_field);

    // ImageJ writes closed outlines with more vertices than the u16 count allows as a ShapeRoi.
    let mut roi_type = roi.roi_type;
    let mut long_outline = Vec::new();
    if roi.coordinates.len() > usize::from(u16::MAX)
        && matches!(
            roi_type,
            RoiType::Polygon | RoiType::Freehand | RoiType::Traced
        )
    {
        roi_type = RoiType::Rect;
        long_outline.reserve(roi.coordinates.len() * 3 + 1);
        for (i, &(x, y)) in roi.coordinates.iter().enumerate() {
            long_outline.extend_from_slice(&[if i == 0 { 0.0 } else { 1.0 }, x, y]);
        }
        long_outline.push(4.0);
        options &= !(ROI_OPTION_SUB_PIXEL_RESOLUTION | ROI_OPTION_DRAW_OFFSET);
    }

    let mut payload = Vec::new();
    let mut n_coords = 0u16;
    let mut shape_roi_size = 0i32;
    let mut f_vals = [0.0f32; 4];

    let path = if long_outline.is_empty() {
        roi.shape_roi_path.as_deref().unwrap_or(&[])
    } else {
        &long_outline
    };
    if roi_type == RoiType::Rect && !path.is_empty() {
        shape_roi_size = i32::try_from(path.len()).map_err(|_| CodecError::OutOfBounds)?;
        for &v in path {
            payload.extend_from_slice(&v.to_be_bytes());
        }
    } else if roi_type == RoiType::Line {
        if roi.coordinates.len() >= 2 {
            f_vals[0] = roi.coordinates[0].0;
            f_vals[1] = roi.coordinates[0].1;
            f_vals[2] = roi.coordinates[1].0;
            f_vals[3] = roi.coordinates[1].1;
        }
    } else if matches!(roi_type, RoiType::Rect | RoiType::Oval) {
        if let Some((xd, yd, wd, hd)) = roi.bounds_f32 {
            f_vals = [xd, yd, wd, hd];
        } else if !bounds_fit {
            f_vals = [left, top, right - left, bottom - top].map(|v| v as f32);
            options |= ROI_OPTION_SUB_PIXEL_RESOLUTION;
        }
    } else if !roi.coordinates.is_empty() {
        match u16::try_from(roi.coordinates.len()) {
            Ok(n) => n_coords = n,
            Err(_) if roi_type == RoiType::Point => {
                let n =
                    i32::try_from(roi.coordinates.len()).map_err(|_| CodecError::OutOfBounds)?;
                f_vals[0] = f32::from_bits(n as u32); // SIZE shares the X1 field
            }
            Err(_) => {
                return Err(CodecError::MalformedHeader(
                    "Open ImageJ paths can hold at most 65,535 points".to_string(),
                ))
            }
        }
        // Whole-pixel offsets are lossless only when non-negative and within i16.
        let integer_safe = |v: f32, origin: i32| {
            v.fract() == 0.0 && (0..=i32::from(i16::MAX)).contains(&(v as i32 - origin))
        };
        if !bounds_fit
            || !roi
                .coordinates
                .iter()
                .all(|&(x, y)| integer_safe(x, left) && integer_safe(y, top))
        {
            options |= ROI_OPTION_SUB_PIXEL_RESOLUTION;
        }
        for &(x, _) in &roi.coordinates {
            let dx = ij_short_field(x.round() as i32 - left);
            payload.extend_from_slice(&dx.to_be_bytes());
        }
        for &(_, y) in &roi.coordinates {
            let dy = ij_short_field(y.round() as i32 - top);
            payload.extend_from_slice(&dy.to_be_bytes());
        }
        if (options & ROI_OPTION_SUB_PIXEL_RESOLUTION) != 0 {
            for &(x, _) in &roi.coordinates {
                payload.extend_from_slice(&x.to_be_bytes());
            }
            for &(_, y) in &roi.coordinates {
                payload.extend_from_slice(&y.to_be_bytes());
            }
        }
    }

    let header2_offset =
        64i32 + i32::try_from(payload.len()).map_err(|_| CodecError::OutOfBounds)?;
    let name_units: Vec<u16> = roi.name.encode_utf16().collect();
    let name_offset = if name_units.is_empty() {
        0i32
    } else {
        header2_offset + 64
    };
    let name_len = i32::try_from(name_units.len()).map_err(|_| CodecError::OutOfBounds)?;

    let mut out = Vec::with_capacity(64 + payload.len() + 64 + name_units.len() * 2);
    // Primary 64-byte header
    out.extend_from_slice(b"Iout");
    out.extend_from_slice(&roi.version.max(228).to_be_bytes());
    out.push(roi_type as u8);
    out.push(0u8);
    out.extend_from_slice(&ij_short_field(top).to_be_bytes());
    out.extend_from_slice(&ij_short_field(left).to_be_bytes());
    out.extend_from_slice(&ij_short_field(bottom).to_be_bytes());
    out.extend_from_slice(&ij_short_field(right).to_be_bytes());
    out.extend_from_slice(&n_coords.to_be_bytes());
    for f in f_vals {
        out.extend_from_slice(&f.to_be_bytes());
    }
    out.extend_from_slice(&(roi.stroke_width.round() as i16).to_be_bytes());
    out.extend_from_slice(&shape_roi_size.to_be_bytes());
    out.extend_from_slice(&roi.stroke_color.to_be_bytes());
    out.extend_from_slice(&roi.fill_color.to_be_bytes());
    // Text, image, ellipse and rotated-rectangle subtypes need extra payloads that this
    // struct does not hold. Fiji would misread them, so only the arrow subtype is kept.
    let subtype = if roi_type == RoiType::Line {
        roi.subtype
    } else {
        0
    };
    out.extend_from_slice(&subtype.to_be_bytes());
    out.extend_from_slice(&options.to_be_bytes());
    out.push(0u8); // arrow_style
    out.push(0u8); // arrow_head_size
    out.extend_from_slice(&0i16.to_be_bytes()); // rounded_rect_arc_size
    out.extend_from_slice(&roi.position.to_be_bytes());
    out.extend_from_slice(&header2_offset.to_be_bytes());
    debug_assert_eq!(out.len(), 64);

    // Coordinate / ShapeROI payload
    out.extend_from_slice(&payload);

    // Header2 (64 bytes)
    let mut h2 = [0u8; 64];
    h2[4..8].copy_from_slice(&roi.c_position.to_be_bytes());
    h2[8..12].copy_from_slice(&roi.z_position.to_be_bytes());
    h2[12..16].copy_from_slice(&roi.t_position.to_be_bytes());
    h2[16..20].copy_from_slice(&name_offset.to_be_bytes());
    h2[20..24].copy_from_slice(&name_len.to_be_bytes());
    h2[36..40].copy_from_slice(&roi.stroke_width.to_be_bytes());
    out.extend_from_slice(&h2);

    // UTF-16BE ROI Name
    for u in name_units {
        out.extend_from_slice(&u.to_be_bytes());
    }

    Ok(out)
}

/// Decode an ImageJ/Fiji `.zip` ROI set archive.
pub fn decode_roi_zip(bytes: &[u8]) -> Result<Vec<ImageJRoi>, CodecError> {
    let mut archive =
        zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| CodecError::Zip(e.to_string()))?;
    if archive.len() > MAX_ROI_ZIP_ROIS {
        return Err(CodecError::OutOfBounds);
    }
    let mut rois = Vec::new();
    let mut total_read = 0usize;
    for i in 0..archive.len() {
        let entry = archive
            .by_index(i)
            .map_err(|e| CodecError::Zip(e.to_string()))?;
        let entry_name = entry
            .name()
            .map_err(|e| CodecError::Zip(e.to_string()))?
            .into_owned();
        let base = entry_name.rsplit('/').next().unwrap_or(&entry_name);
        // macOS adds `._name.roi` resource forks that are not ROIs.
        if !base.to_ascii_lowercase().ends_with(".roi") || base.starts_with("._") {
            continue;
        }
        let remaining = MAX_ROI_ENTRY_BYTES.min(MAX_DECODED_IMAGE_BYTES.saturating_sub(total_read));
        let mut buf = Vec::new();
        entry
            .take((remaining as u64).saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| CodecError::Zip(e.to_string()))?;
        if buf.len() > remaining {
            return Err(CodecError::OutOfBounds);
        }
        total_read += buf.len();
        let mut roi = decode_roi(&buf)?;
        if roi.name.is_empty() {
            let stem = base.trim_end_matches(".roi").trim_end_matches(".ROI");
            roi.name = stem.to_string();
        }
        rois.push(roi);
    }
    Ok(rois)
}

/// ROI name as a flat, portable archive entry name without the `.roi` suffix.
fn zip_entry_stem(name: &str) -> Option<String> {
    let stem = match name.len().checked_sub(4).and_then(|i| name.get(i..)) {
        Some(ext) if ext.eq_ignore_ascii_case(".roi") => &name[..name.len() - 4],
        _ => name,
    };
    let safe: String = stem
        .chars()
        .take(120)
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' => '-',
            c if c.is_control() => '-',
            c => c,
        })
        .collect();
    let safe = safe.trim().trim_start_matches('.');
    (!safe.is_empty()).then(|| safe.to_string())
}

/// Encode a slice of `ImageJRoi` objects into an ImageJ/Fiji `.zip` ROI set archive.
pub fn encode_roi_zip(rois: &[ImageJRoi]) -> Result<Vec<u8>, CodecError> {
    let mut cursor = Cursor::new(Vec::new());
    {
        let mut writer = zip::ZipWriter::new(&mut cursor);
        let options = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let mut used = BTreeSet::new();
        for (idx, roi) in rois.iter().enumerate() {
            let stem = zip_entry_stem(&roi.name).unwrap_or_else(|| format!("roi_{idx:04}"));
            // Entry names must be unique. The ROI keeps its own name inside the file.
            let mut unique = stem.clone();
            if used.contains(&unique) {
                unique = format!("{stem}-{:04}", idx + 1);
                while used.contains(&unique) {
                    unique.push('_');
                }
            }
            let filename = format!("{unique}.roi");
            used.insert(unique);
            writer
                .start_file(filename, options)
                .map_err(|e| CodecError::Zip(e.to_string()))?;
            let encoded = encode_roi(roi)?;
            writer
                .write_all(&encoded)
                .map_err(|e| CodecError::Zip(e.to_string()))?;
        }
        writer
            .finish()
            .map_err(|e| CodecError::Zip(e.to_string()))?;
    }
    Ok(cursor.into_inner())
}

// ============================================================================
// ImageJ/Fiji Hyperstack TIFF Metadata (`ImageJ=` + `"IJIJ"` tags 50838/50839)
// ============================================================================

#[derive(Debug, Default)]
struct IJMetadataParsed {
    info: Option<String>,
    labels: Vec<String>,
    luts: Vec<Vec<u8>>,
    ranges: Vec<(f64, f64)>,
    rois: Vec<ImageJRoi>,
}

fn decode_utf16_bytes(raw: &[u8], big_endian: bool) -> String {
    let units: Vec<u16> = raw
        .chunks_exact(2)
        .map(|c| {
            if big_endian {
                u16::from_be_bytes([c[0], c[1]])
            } else {
                u16::from_le_bytes([c[0], c[1]])
            }
        })
        .collect();
    String::from_utf16_lossy(&units)
        .trim_end_matches('\0')
        .to_string()
}

fn parse_ij_metadata_blocks(byte_counts: &[u32], meta: &[u8]) -> IJMetadataParsed {
    let mut out = IJMetadataParsed::default();
    if byte_counts.is_empty() || meta.len() < 12 {
        return out;
    }
    let big_endian = match &meta[0..4] {
        b"IJIJ" => true,
        b"JIJI" => false,
        _ => return out,
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b = meta.get(off..off + 4)?;
        Some(if big_endian {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        })
    };
    let read_f64 = |off: usize| -> Option<f64> {
        let b = meta.get(off..off + 8)?;
        Some(if big_endian {
            f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        })
    };

    let header_len = byte_counts[0] as usize;
    if header_len < 12 || header_len > meta.len() {
        return out;
    }

    let n_types = (header_len - 4) / 8;
    let mut types: Vec<([u8; 4], usize)> = Vec::with_capacity(n_types);
    for i in 0..n_types {
        let off = 4 + i * 8;
        let Some(tag_slice) = meta.get(off..off + 4) else {
            break;
        };
        let mut tag = [tag_slice[0], tag_slice[1], tag_slice[2], tag_slice[3]];
        if !big_endian {
            tag.reverse();
        }
        let count = read_u32(off + 4).unwrap_or(0) as usize;
        types.push((tag, count));
    }

    let mut block_idx = 1usize;
    let mut data_off = header_len;
    for (tag, count) in types {
        for _ in 0..count {
            let Some(&sz) = byte_counts.get(block_idx) else {
                break;
            };
            block_idx += 1;
            let sz_usize = sz as usize;
            let Some(block_end) = data_off.checked_add(sz_usize) else {
                break;
            };
            let Some(block) = meta.get(data_off..block_end) else {
                break;
            };
            let block_start = data_off;
            data_off = block_end;
            match &tag {
                b"info" => {
                    out.info = Some(decode_utf16_bytes(block, big_endian));
                }
                b"labl" => {
                    out.labels.push(decode_utf16_bytes(block, big_endian));
                }
                b"luts" => {
                    if block.len() >= 768 {
                        out.luts.push(block[..768].to_vec());
                    }
                }
                b"rang" => {
                    let mut p = 0;
                    while p + 16 <= block.len() {
                        if let (Some(mn), Some(mx)) =
                            (read_f64(block_start + p), read_f64(block_start + p + 8))
                        {
                            out.ranges.push((mn, mx));
                        }
                        p += 16;
                    }
                }
                b"roi " | b"over" => {
                    if let Ok(roi) = decode_roi(block) {
                        out.rois.push(roi);
                    }
                }
                _ => {}
            }
        }
    }

    out
}

fn lut_primary_color_hex(lut: &[u8]) -> Option<String> {
    if lut.len() < 768 {
        return None;
    }
    let r = lut[255];
    let g = lut[511];
    let b = lut[767];
    Some(format!("#{r:02X}{g:02X}{b:02X}"))
}

fn parse_ij_description(desc: &str) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    for line in desc.lines() {
        if let Some((k, v)) = line.split_once('=') {
            map.insert(k.trim().to_string(), v.trim().to_string());
        }
    }
    map
}

fn ij_unit_to_um_factor(unit: &str) -> Option<f64> {
    match unit.trim().to_ascii_lowercase().as_str() {
        "micron" | "microns" | "um" | "µm" | "μm" | "µ" | "μ" | "micrometer" | "micrometers"
        | "micrometre" | "micrometres" | "\\u00b5m" | "\\u03bcm" => Some(1.0),
        "nm" | "nanometer" | "nanometers" | "nanometre" | "nanometres" => Some(1e-3),
        "mm" | "millimeter" | "millimeters" | "millimetre" | "millimetres" => Some(1e3),
        "cm" | "centimeter" | "centimeters" | "centimetre" | "centimetres" => Some(1e4),
        "m" | "meter" | "meters" | "metre" | "metres" => Some(1e6),
        "in" | "inch" | "inches" => Some(25_400.0),
        "å" | "angstrom" | "angstroms" => Some(1e-4),
        _ => None,
    }
}

fn split_interleaved_plane_by_channel(
    plane: ImagePlane,
    num_channels: usize,
) -> Result<Vec<ImagePlane>, CodecError> {
    let spp = usize::from(plane.samples_per_pixel);
    if spp != num_channels || num_channels <= 1 {
        return Ok(vec![plane]);
    }
    let pixel_count = (plane.width as usize)
        .checked_mul(plane.height as usize)
        .ok_or(CodecError::OutOfBounds)?;
    let mut out = Vec::with_capacity(num_channels);
    for ch in 0..num_channels {
        let pixels = match &plane.pixels {
            PixelBuffer::U8(v) => {
                let mut ch_buf = Vec::with_capacity(pixel_count);
                for px in v.chunks_exact(spp) {
                    ch_buf.push(px[ch]);
                }
                PixelBuffer::U8(ch_buf)
            }
            PixelBuffer::U16(v) => {
                let mut ch_buf = Vec::with_capacity(pixel_count);
                for px in v.chunks_exact(spp) {
                    ch_buf.push(px[ch]);
                }
                PixelBuffer::U16(ch_buf)
            }
            PixelBuffer::I16(v) => {
                let mut ch_buf = Vec::with_capacity(pixel_count);
                for px in v.chunks_exact(spp) {
                    ch_buf.push(px[ch]);
                }
                PixelBuffer::I16(ch_buf)
            }
            PixelBuffer::F32(v) => {
                let mut ch_buf = Vec::with_capacity(pixel_count);
                for px in v.chunks_exact(spp) {
                    ch_buf.push(px[ch]);
                }
                PixelBuffer::F32(ch_buf)
            }
        };
        out.push(ImagePlane {
            c: ch,
            z: plane.z,
            t: plane.t,
            width: plane.width,
            height: plane.height,
            samples_per_pixel: 1,
            source_pixel_type: plane.source_pixel_type,
            effective_bit_depth: plane.effective_bit_depth,
            pixels,
            label: plane.label.clone(),
        });
    }
    Ok(out)
}

/// Decode an ImageJ/Fiji TIFF hyperstack (supports both multi-IFD and contiguous single-IFD raw stacks).
pub fn decode_imagej_tiff(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let doc = TiffDocument::parse(bytes)?;
    let ifd0 = &doc.ifds[0];
    if ifd0.width == 0 || ifd0.height == 0 || ifd0.samples_per_pixel == 0 {
        return Err(CodecError::MalformedHeader(
            "ImageJ TIFF has zero width, height, or samples_per_pixel".to_string(),
        ));
    }
    let desc = ifd0
        .tag_ascii(bytes, TAG_IMAGE_DESCRIPTION)
        .unwrap_or_default();
    let kv = parse_ij_description(&desc);

    let size_c = kv
        .get("channels")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(usize::from(ifd0.samples_per_pixel))
        .max(1);
    let size_z = kv
        .get("slices")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let size_t = kv
        .get("frames")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(1)
        .max(1);
    let total_images = kv
        .get("images")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(doc.ifds.len())
        .max(1);

    if size_c > MAX_CHANNELS || total_images > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }
    let spp0 = usize::from(ifd0.samples_per_pixel);
    let plane_c_stride = if size_c > 1 && spp0 == 1 { size_c } else { 1 };
    let cz_planes = plane_c_stride
        .checked_mul(size_z)
        .ok_or(CodecError::OutOfBounds)?;
    let expected_plane_count = cz_planes
        .checked_mul(size_t)
        .ok_or(CodecError::OutOfBounds)?;

    let ij_counts = ifd0.tag_u32_vec(bytes, TAG_IJ_METADATA_BYTE_COUNTS);
    let ij_meta_raw = ifd0.tag_raw_bytes(bytes, TAG_IJ_METADATA).unwrap_or(&[]);
    let ij_parsed = parse_ij_metadata_blocks(&ij_counts, ij_meta_raw);

    let mut planes = Vec::new();

    if doc.ifds.len() == 1 && total_images > 1 && ifd0.compression == 1 && !ifd0.is_tiled() {
        // Contiguous "ImageJ big raw" hyperstack: all planes laid out sequentially from StripOffsets[0]
        let pixel_type = ifd0.pixel_type()?;
        let bps0 = ifd0.primary_bits_per_sample();
        let sf0 = ifd0.primary_sample_format();
        let is_signed_8bit = ifd0.is_signed_8bit();
        let is_bilevel_1bit = sf0 == 1 && bps0 == 1;
        let is_u32 = sf0 == 1 && bps0 == 32;
        let is_i32 = sf0 == 2 && bps0 == 32;
        let effective_bit_depth = if is_bilevel_1bit {
            1
        } else if is_signed_8bit {
            8
        } else {
            pixel_type.default_effective_bit_depth()
        };
        let spp = spp0;
        let plane_samples = (ifd0.width as usize)
            .checked_mul(ifd0.height as usize)
            .and_then(|px| px.checked_mul(spp))
            .ok_or(CodecError::OutOfBounds)?;
        let out_elem_bytes = match pixel_type {
            PixelType::U8 => 1usize,
            PixelType::U12 | PixelType::U16 | PixelType::I16 => 2usize,
            PixelType::F16 | PixelType::F32 | PixelType::F64 => 4usize,
        };
        let total_out_bytes = total_images
            .checked_mul(plane_samples)
            .and_then(|n| n.checked_mul(out_elem_bytes))
            .ok_or(CodecError::OutOfBounds)?;
        if total_out_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let plane_bytes = if is_bilevel_1bit {
            let row_bits = (ifd0.width as usize)
                .checked_mul(spp)
                .ok_or(CodecError::OutOfBounds)?;
            let row_bytes = row_bits
                .checked_add(7)
                .map(|b| b / 8)
                .ok_or(CodecError::OutOfBounds)?;
            row_bytes
                .checked_mul(ifd0.height as usize)
                .ok_or(CodecError::OutOfBounds)?
        } else {
            let bytes_per_sample = if is_signed_8bit {
                1usize
            } else if is_u32 || is_i32 {
                4usize
            } else {
                match pixel_type {
                    PixelType::U8 => 1usize,
                    PixelType::U16 | PixelType::I16 | PixelType::F16 => 2usize,
                    PixelType::F32 => 4usize,
                    PixelType::F64 => 8usize,
                    PixelType::U12 => {
                        return Err(CodecError::UnsupportedFormat(
                            "Contiguous ImageJ stack unsupported for 12-bit packed".to_string(),
                        ))
                    }
                }
            };
            plane_samples
                .checked_mul(bytes_per_sample)
                .ok_or(CodecError::OutOfBounds)?
        };
        let total_raw_bytes = total_images
            .checked_mul(plane_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if total_raw_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let base_off = usize::try_from(
            ifd0.tag_u64(bytes, TAG_STRIP_OFFSETS)
                .ok_or(CodecError::OutOfBounds)?,
        )
        .map_err(|_| CodecError::OutOfBounds)?;
        let total_end = base_off
            .checked_add(total_raw_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if total_end > bytes.len() {
            return Err(CodecError::OutOfBounds);
        }

        let eff_z_for_idx = if expected_plane_count == 1 && total_images > 1 {
            total_images
        } else {
            size_z
        };
        let cz_for_idx = plane_c_stride
            .checked_mul(eff_z_for_idx)
            .ok_or(CodecError::OutOfBounds)?;

        planes.reserve(total_images);
        for idx in 0..total_images {
            let start = idx
                .checked_mul(plane_bytes)
                .and_then(|off| base_off.checked_add(off))
                .ok_or(CodecError::OutOfBounds)?;
            let end = start
                .checked_add(plane_bytes)
                .ok_or(CodecError::OutOfBounds)?;
            let slice = bytes.get(start..end).ok_or(CodecError::OutOfBounds)?;
            let c = idx % plane_c_stride;
            let z = (idx / plane_c_stride) % eff_z_for_idx;
            let t = idx / cz_for_idx;
            let buf = if is_bilevel_1bit {
                let row_samples = (ifd0.width as usize)
                    .checked_mul(spp)
                    .ok_or(CodecError::OutOfBounds)?;
                let row_bytes = row_samples.div_ceil(8);
                let lsb_first = ifd0.fill_order == 2;
                let mut out = Vec::with_capacity(plane_samples);
                for r in 0..(ifd0.height as usize) {
                    let row = &slice[r * row_bytes..(r + 1) * row_bytes];
                    for s in 0..row_samples {
                        let byte = row[s / 8];
                        let bit = if lsb_first {
                            (byte >> (s & 7)) & 1
                        } else {
                            (byte >> (7 - (s & 7))) & 1
                        };
                        out.push(bit);
                    }
                }
                PixelBuffer::U8(out)
            } else if is_u32 {
                PixelBuffer::F32(
                    slice
                        .chunks_exact(4)
                        .map(|b| {
                            let v = if ifd0.little_endian {
                                u32::from_le_bytes([b[0], b[1], b[2], b[3]])
                            } else {
                                u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                            };
                            v as f32
                        })
                        .collect(),
                )
            } else if is_i32 {
                PixelBuffer::F32(
                    slice
                        .chunks_exact(4)
                        .map(|b| {
                            let v = if ifd0.little_endian {
                                i32::from_le_bytes([b[0], b[1], b[2], b[3]])
                            } else {
                                i32::from_be_bytes([b[0], b[1], b[2], b[3]])
                            };
                            v as f32
                        })
                        .collect(),
                )
            } else {
                match pixel_type {
                    PixelType::U8 => PixelBuffer::U8(slice.to_vec()),
                    PixelType::U16 => PixelBuffer::U16(
                        slice
                            .chunks_exact(2)
                            .map(|b| {
                                if ifd0.little_endian {
                                    u16::from_le_bytes([b[0], b[1]])
                                } else {
                                    u16::from_be_bytes([b[0], b[1]])
                                }
                            })
                            .collect(),
                    ),
                    PixelType::I16 if is_signed_8bit => {
                        PixelBuffer::I16(slice.iter().map(|&b| i16::from(b as i8)).collect())
                    }
                    PixelType::I16 => PixelBuffer::I16(
                        slice
                            .chunks_exact(2)
                            .map(|b| {
                                if ifd0.little_endian {
                                    i16::from_le_bytes([b[0], b[1]])
                                } else {
                                    i16::from_be_bytes([b[0], b[1]])
                                }
                            })
                            .collect(),
                    ),
                    PixelType::F16 => PixelBuffer::F32(
                        slice
                            .chunks_exact(2)
                            .map(|b| {
                                let bits = if ifd0.little_endian {
                                    u16::from_le_bytes([b[0], b[1]])
                                } else {
                                    u16::from_be_bytes([b[0], b[1]])
                                };
                                half::f16::from_bits(bits).to_f32()
                            })
                            .collect(),
                    ),
                    PixelType::F32 => PixelBuffer::F32(
                        slice
                            .chunks_exact(4)
                            .map(|b| {
                                if ifd0.little_endian {
                                    f32::from_le_bytes([b[0], b[1], b[2], b[3]])
                                } else {
                                    f32::from_be_bytes([b[0], b[1], b[2], b[3]])
                                }
                            })
                            .collect(),
                    ),
                    PixelType::F64 => PixelBuffer::F32(
                        slice
                            .chunks_exact(8)
                            .map(|b| {
                                let v = if ifd0.little_endian {
                                    f64::from_le_bytes([
                                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                                    ])
                                } else {
                                    f64::from_be_bytes([
                                        b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
                                    ])
                                };
                                v as f32
                            })
                            .collect(),
                    ),
                    PixelType::U12 => unreachable!(),
                }
            };
            planes.push(ImagePlane {
                c,
                z,
                t,
                width: ifd0.width,
                height: ifd0.height,
                samples_per_pixel: ifd0.samples_per_pixel,
                source_pixel_type: pixel_type,
                effective_bit_depth,
                pixels: buf,
                label: ij_parsed.labels.get(idx).cloned(),
            });
        }
    } else {
        // Multi-IFD ImageJ hyperstack (XYCZT order in ImageJ) or single-IFD planar composite
        if doc.ifds.len() > MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }
        let eff_z_for_idx = if expected_plane_count == 1 && doc.ifds.len() > 1 {
            doc.ifds.len()
        } else {
            size_z
        };
        let cz_for_idx = plane_c_stride
            .checked_mul(eff_z_for_idx)
            .ok_or(CodecError::OutOfBounds)?;
        let mut cumulative_bytes = 0usize;
        for (idx, ifd) in doc.ifds.iter().enumerate() {
            let spp = usize::from(ifd.samples_per_pixel);
            let split_planar_composite =
                spp == size_c && size_c > 1 && ifd.photometric != 2 && ifd.planar_config == 2;
            let c = if size_c > 1 && spp == 1 {
                idx % size_c
            } else {
                0
            };
            let z = if size_c > 1 && spp == 1 {
                (idx / size_c) % eff_z_for_idx
            } else {
                idx % eff_z_for_idx
            };
            let t = if size_c > 1 && spp == 1 {
                idx / cz_for_idx
            } else {
                idx / eff_z_for_idx
            };
            let label = ij_parsed.labels.get(idx).cloned();
            let plane = decode_ifd_plane(bytes, ifd, c, z, t, label)?;
            cumulative_bytes = cumulative_bytes
                .checked_add(plane.pixels.byte_len())
                .ok_or(CodecError::OutOfBounds)?;
            if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            if split_planar_composite {
                for mut ch_plane in split_interleaved_plane_by_channel(plane, size_c)? {
                    if let Some(ch_lbl) = ij_parsed.labels.get(ch_plane.c).cloned() {
                        ch_plane.label = Some(ch_lbl);
                    }
                    planes.push(ch_plane);
                }
            } else {
                planes.push(plane);
            }
        }
    }

    let eff_z = if expected_plane_count == 1 && planes.len() > 1 && size_c <= 1 {
        planes.len()
    } else if expected_plane_count == 1 && doc.ifds.len() > 1 {
        doc.ifds.len()
    } else if expected_plane_count == 1 && total_images > 1 && doc.ifds.len() == 1 {
        total_images
    } else {
        size_z
    };

    // Calibration: ImageJ puts XResolution/YResolution as pixels-per-<unit>.
    // Normalize physical length units (mm, nm, cm, m, inch, µm) to canonical `µm`,
    // reject non-positive Z spacing, and leave non-physical units (`pixel`/`px`) uncalibrated.
    let time_inc = kv
        .get("finterval")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);
    let raw_spacing = kv
        .get("spacing")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v > 0.0);

    let calibration = if let Some(unit_raw) = kv.get("unit") {
        if let Some(factor) = ij_unit_to_um_factor(unit_raw) {
            let size_x = ifd0
                .tag_rational(bytes, TAG_X_RESOLUTION)
                .and_then(|(n, d)| {
                    (n > 0 && d > 0).then_some((f64::from(d) / f64::from(n)) * factor)
                })
                .filter(|v| v.is_finite() && *v > 0.0);
            let size_y = ifd0
                .tag_rational(bytes, TAG_Y_RESOLUTION)
                .and_then(|(n, d)| {
                    (n > 0 && d > 0).then_some((f64::from(d) / f64::from(n)) * factor)
                })
                .filter(|v| v.is_finite() && *v > 0.0);
            let size_z_phys = raw_spacing
                .map(|sp| sp * factor)
                .filter(|v| v.is_finite() && *v > 0.0);
            let is_cal = size_x.is_some() || size_y.is_some() || size_z_phys.is_some();
            PhysicalCalibration {
                size_x,
                size_y,
                size_z: size_z_phys,
                unit: if is_cal {
                    "µm".to_string()
                } else {
                    "px".to_string()
                },
                time_increment_s: time_inc,
                source: if is_cal {
                    "imagej_hyperstack".to_string()
                } else {
                    "uncalibrated".to_string()
                },
            }
        } else {
            PhysicalCalibration {
                size_x: None,
                size_y: None,
                size_z: None,
                unit: "px".to_string(),
                time_increment_s: time_inc,
                source: "uncalibrated".to_string(),
            }
        }
    } else {
        let mut cal = ifd0.calibration_from_resolution(bytes);
        cal.time_increment_s = time_inc;
        cal
    };

    let channels = (0..size_c)
        .map(|c| {
            let color_hex = ij_parsed
                .luts
                .get(c)
                .and_then(|lut| lut_primary_color_hex(lut));
            let (display_min, display_max) = ij_parsed
                .ranges
                .get(c)
                .map(|&(mn, mx)| (Some(mn), Some(mx)))
                .unwrap_or_else(|| {
                    (
                        kv.get("min").and_then(|s| s.parse::<f64>().ok()),
                        kv.get("max").and_then(|s| s.parse::<f64>().ok()),
                    )
                });
            ChannelMeta {
                index: c,
                id: format!("IJ:Channel:{c}"),
                name: format!("C{}", c + 1),
                color_hex,
                excitation_nm: None,
                emission_nm: None,
                fluorophore: None,
                exposure_ms: None,
                display_min,
                display_max,
            }
        })
        .collect();

    let first_plane = &planes[0];
    let mut metadata = BTreeMap::new();
    for (k, v) in kv {
        metadata.insert(format!("imagej.{k}"), v);
    }
    if let Some(info) = ij_parsed.info {
        metadata.insert("imagej.info".to_string(), info);
    }

    Ok(DecodedImage {
        format: DetectedFormat::ImageJTiff,
        name: name.to_string(),
        size_x: ifd0.width,
        size_y: ifd0.height,
        size_z: eff_z,
        size_c,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: first_plane.source_pixel_type,
        effective_bit_depth: first_plane.effective_bit_depth,
        calibration,
        channels,
        pyramid_levels: doc.inspect_pyramid_levels(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: ij_parsed.rois,
    })
}

/// Wrap a standalone ImageJ `.roi` binary file as a `DecodedImage` container with `embedded_rois`.
pub fn decode_roi_as_image(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let roi = decode_roi(bytes)?;
    let width = (roi.right - roi.left).max(0) as u32;
    let height = (roi.bottom - roi.top).max(0) as u32;
    let mut metadata = BTreeMap::new();
    metadata.insert("roi_count".to_string(), "1".to_string());
    Ok(DecodedImage {
        format: DetectedFormat::ImageJRoi,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: 0,
        size_c: 0,
        size_t: 0,
        dimension_order: "XY".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            unit: "px".to_string(),
            source: "imagej_roi".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: Vec::new(),
        pyramid_levels: Vec::new(),
        planes: Vec::new(),
        linearization_applied: None,
        metadata,
        embedded_rois: vec![roi],
    })
}

/// Wrap an ImageJ `.zip` ROI set archive as a `DecodedImage` container with `embedded_rois`.
pub fn decode_roi_zip_as_image(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let rois = decode_roi_zip(bytes)?;
    let mut metadata = BTreeMap::new();
    metadata.insert("roi_count".to_string(), rois.len().to_string());
    Ok(DecodedImage {
        format: DetectedFormat::ImageJRoiZip,
        name: name.to_string(),
        size_x: 0,
        size_y: 0,
        size_z: 0,
        size_c: 0,
        size_t: 0,
        dimension_order: "XY".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            unit: "px".to_string(),
            source: "imagej_roi_zip".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: Vec::new(),
        pyramid_levels: Vec::new(),
        planes: Vec::new(),
        linearization_applied: None,
        metadata,
        embedded_rois: rois,
    })
}
