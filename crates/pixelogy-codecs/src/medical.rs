//! Clean-room, MIT-licensed, `#![forbid(unsafe_code)]` pure-Rust medical imaging codecs:
//!
//! 1. **DICOM PS3.10 (`.dcm`)**:
//!    - 128-byte preamble + `"DICM"` magic
//!    - Group `0x0002` Explicit VR Little Endian File Meta Information
//!    - Dataset parsing in Explicit VR Little Endian, Implicit VR Little Endian,
//!      and Explicit VR Big Endian
//!    - 8/16-bit unsigned & signed pixels, multi-frame volumes (`size_z`)
//!    - Transfer Syntaxes: Uncompressed, RLE Lossless (`1.2.840.10008.1.2.5`),
//!      Baseline JPEG (`1.2.840.10008.1.2.4.50` via `zune-jpeg`), and
//!      JPEG 2000 (`1.2.840.10008.1.2.4.90` / `.91` via `hayro-jpeg2000`)
//!    - Research Use Only (RUO) provenance metadata tags
//!
//! 2. **NIfTI-1 (348-byte header) & NIfTI-2 (540-byte header) (`.nii` & `.nii.gz`)**:
//!    - Transparent bounded gzip decompression via `flate2`
//!    - Automatic little- and big-endian detection
//!    - 2D / 3D / 4D `dim[]`, `pixdim[]` physical calibration (`mm` -> `µm`),
//!      `scl_slope` / `scl_inter` scaling
//!    - Datatypes: `u8`, `i8`, `i16`, `u16`, `i32`, `u32`, `f32`, `f64`, `rgb24`

use crate::error::CodecError;
use crate::tiff_io::{MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use flate2::read::GzDecoder;
use std::collections::BTreeMap;
use std::io::{Cursor, Read};

pub const RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

// DICOM Transfer Syntax UIDs
pub const TS_IMPLICIT_VR_LE: &str = "1.2.840.10008.1.2";
pub const TS_EXPLICIT_VR_LE: &str = "1.2.840.10008.1.2.1";
pub const TS_EXPLICIT_VR_BE: &str = "1.2.840.10008.1.2.2";
pub const TS_RLE_LOSSLESS: &str = "1.2.840.10008.1.2.5";
pub const TS_JPEG_BASELINE: &str = "1.2.840.10008.1.2.4.50";
pub const TS_JPEG2000_LOSSLESS: &str = "1.2.840.10008.1.2.4.90";
pub const TS_JPEG2000: &str = "1.2.840.10008.1.2.4.91";

const DICOM_MAX_SEQ_DEPTH: usize = 32;
const DICOM_MAX_ELEMENTS: usize = 1_000_000;
const DICOM_UNDEFINED_LENGTH: u32 = 0xFFFF_FFFF;

// ============================================================================
// Public Sniff Helpers
// ============================================================================

/// Returns `true` if `bytes` begins with a valid DICOM PS3.10 header
/// (128-byte preamble followed by `"DICM"`).
pub fn is_dicom_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 132 && &bytes[128..132] == b"DICM"
}

/// Returns `true` if `bytes` begins with a raw (uncompressed) NIfTI-1 or NIfTI-2 header.
pub fn is_nifti_raw_magic(bytes: &[u8]) -> bool {
    if bytes.len() >= 348 {
        let sz_le = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let sz_be = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if (sz_le == 348 || sz_be == 348)
            && (&bytes[344..348] == b"n+1\0" || &bytes[344..348] == b"ni1\0")
        {
            return true;
        }
    }
    if bytes.len() >= 12 {
        let sz_le = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        let sz_be = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        if (sz_le == 540 || sz_be == 540) && (&bytes[4..8] == b"n+2\0" || &bytes[4..8] == b"ni2\0")
        {
            return true;
        }
    }
    false
}

/// Returns `true` if `bytes` is either an uncompressed NIfTI-1/2 file or a gzip stream
/// whose decompressed header matches NIfTI-1/2 magic.
pub fn is_nifti_magic(bytes: &[u8]) -> bool {
    if is_nifti_raw_magic(bytes) {
        return true;
    }
    if bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B {
        let mut decoder = GzDecoder::new(Cursor::new(bytes)).take(544);
        let mut header = Vec::with_capacity(544);
        if decoder.read_to_end(&mut header).is_ok() || header.len() >= 12 {
            return is_nifti_raw_magic(&header);
        }
    }
    false
}

// ============================================================================
// Clean-Room DICOM PS3.10 Decoder
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DicomTransferSyntax {
    ImplicitVrLe,
    ExplicitVrLe,
    ExplicitVrBe,
    RleLossless,
    JpegBaseline,
    Jpeg2000Lossless,
    Jpeg2000,
}

impl DicomTransferSyntax {
    fn from_uid(uid: &str) -> Result<Self, CodecError> {
        match uid.trim_matches(['\0', ' ']) {
            "" | TS_EXPLICIT_VR_LE => Ok(Self::ExplicitVrLe),
            TS_IMPLICIT_VR_LE => Ok(Self::ImplicitVrLe),
            TS_EXPLICIT_VR_BE => Ok(Self::ExplicitVrBe),
            TS_RLE_LOSSLESS => Ok(Self::RleLossless),
            TS_JPEG_BASELINE => Ok(Self::JpegBaseline),
            TS_JPEG2000_LOSSLESS => Ok(Self::Jpeg2000Lossless),
            TS_JPEG2000 => Ok(Self::Jpeg2000),
            other => Err(CodecError::UnsupportedFormat(format!(
                "Unsupported DICOM Transfer Syntax UID: {other}"
            ))),
        }
    }

    fn is_explicit_vr(self) -> bool {
        !matches!(self, Self::ImplicitVrLe)
    }

    fn is_big_endian(self) -> bool {
        matches!(self, Self::ExplicitVrBe)
    }

    fn is_encapsulated(self) -> bool {
        matches!(
            self,
            Self::RleLossless | Self::JpegBaseline | Self::Jpeg2000Lossless | Self::Jpeg2000
        )
    }
}

#[derive(Debug, Default)]
struct DicomParsedDataset<'a> {
    transfer_syntax_uid: String,
    patient_name: Option<String>,
    patient_id: Option<String>,
    study_instance_uid: Option<String>,
    study_description: Option<String>,
    series_instance_uid: Option<String>,
    series_description: Option<String>,
    instance_number: Option<String>,
    modality: Option<String>,
    photometric: Option<String>,
    pixel_spacing_raw: Option<String>,
    slice_thickness_raw: Option<String>,
    spacing_between_slices_raw: Option<String>,
    rescale_slope_raw: Option<String>,
    rescale_intercept_raw: Option<String>,
    rescale_type: Option<String>,
    window_center_raw: Option<String>,
    window_width_raw: Option<String>,
    rows: Option<u16>,
    columns: Option<u16>,
    samples_per_pixel: Option<u16>,
    planar_configuration: Option<u16>,
    bits_allocated: Option<u16>,
    bits_stored: Option<u16>,
    high_bit: Option<u16>,
    pixel_representation: Option<u16>,
    number_of_frames: Option<usize>,
    pixel_data_native: Option<&'a [u8]>,
    pixel_data_bot: Vec<u32>,
    pixel_data_fragments: Vec<&'a [u8]>,
}

fn read_u16(bytes: &[u8], pos: usize, big_endian: bool) -> Result<u16, CodecError> {
    let slice = bytes
        .get(pos..pos.checked_add(2).ok_or(CodecError::OutOfBounds)?)
        .ok_or(CodecError::OutOfBounds)?;
    Ok(if big_endian {
        u16::from_be_bytes([slice[0], slice[1]])
    } else {
        u16::from_le_bytes([slice[0], slice[1]])
    })
}

fn read_u32(bytes: &[u8], pos: usize, big_endian: bool) -> Result<u32, CodecError> {
    let slice = bytes
        .get(pos..pos.checked_add(4).ok_or(CodecError::OutOfBounds)?)
        .ok_or(CodecError::OutOfBounds)?;
    Ok(if big_endian {
        u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
    } else {
        u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
    })
}

fn is_long_explicit_vr(vr: [u8; 2]) -> bool {
    matches!(
        &vr,
        b"OB"
            | b"OD"
            | b"OF"
            | b"OL"
            | b"OV"
            | b"OW"
            | b"SQ"
            | b"SV"
            | b"UC"
            | b"UN"
            | b"UR"
            | b"UT"
            | b"UV"
    )
}

fn decode_dicom_str(raw: &[u8]) -> String {
    let trimmed = raw
        .iter()
        .rev()
        .skip_while(|&&b| b == 0 || b == b' ')
        .count();
    let s = String::from_utf8_lossy(&raw[..trimmed]);
    s.trim().to_string()
}

fn parse_first_f64(raw: &str) -> Option<f64> {
    raw.split('\\')
        .next()
        .map(str::trim)
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

fn parse_pair_f64(raw: &str) -> Option<(f64, f64)> {
    let mut parts = raw.split('\\').map(str::trim);
    let first = parts.next()?.parse::<f64>().ok()?;
    let second = parts.next()?.parse::<f64>().ok()?;
    if first.is_finite() && second.is_finite() && first > 0.0 && second > 0.0 {
        Some((first, second))
    } else {
        None
    }
}

/// Skip an undefined-length DICOM sequence (`SQ` or implicit-VR sequence) safely with bounded depth.
fn skip_undefined_sequence(
    bytes: &[u8],
    pos: &mut usize,
    explicit_vr: bool,
    big_endian: bool,
    depth: usize,
) -> Result<(), CodecError> {
    if depth >= DICOM_MAX_SEQ_DEPTH {
        return Err(CodecError::MalformedHeader(
            "DICOM sequence nesting depth exceeded".to_string(),
        ));
    }
    let mut item_guard = 0usize;
    while *pos + 8 <= bytes.len() {
        item_guard += 1;
        if item_guard > DICOM_MAX_ELEMENTS {
            return Err(CodecError::MalformedHeader(
                "DICOM sequence item count exceeded limit".to_string(),
            ));
        }
        let group = read_u16(bytes, *pos, big_endian)?;
        let element = read_u16(bytes, *pos + 2, big_endian)?;
        let len = read_u32(bytes, *pos + 4, big_endian)?;
        *pos += 8;

        if group == 0xFFFE && element == 0xE0DD {
            // Sequence Delimitation Item
            return Ok(());
        }
        if group == 0xFFFE && element == 0xE000 {
            if len == DICOM_UNDEFINED_LENGTH {
                skip_undefined_item(bytes, pos, explicit_vr, big_endian, depth + 1)?;
            } else {
                let end = pos
                    .checked_add(len as usize)
                    .ok_or(CodecError::OutOfBounds)?;
                if end > bytes.len() {
                    return Err(CodecError::MalformedHeader(
                        "Truncated DICOM sequence item".to_string(),
                    ));
                }
                *pos = end;
            }
        } else {
            return Err(CodecError::MalformedHeader(format!(
                "Unexpected tag ({group:#06x},{element:#06x}) inside DICOM sequence"
            )));
        }
    }
    Err(CodecError::MalformedHeader(
        "Unterminated DICOM sequence".to_string(),
    ))
}

fn skip_undefined_item(
    bytes: &[u8],
    pos: &mut usize,
    explicit_vr: bool,
    big_endian: bool,
    depth: usize,
) -> Result<(), CodecError> {
    if depth >= DICOM_MAX_SEQ_DEPTH {
        return Err(CodecError::MalformedHeader(
            "DICOM item nesting depth exceeded".to_string(),
        ));
    }
    let mut elem_guard = 0usize;
    while *pos + 8 <= bytes.len() {
        elem_guard += 1;
        if elem_guard > DICOM_MAX_ELEMENTS {
            return Err(CodecError::MalformedHeader(
                "DICOM item element count exceeded limit".to_string(),
            ));
        }
        let group = read_u16(bytes, *pos, big_endian)?;
        let element = read_u16(bytes, *pos + 2, big_endian)?;
        if group == 0xFFFE && element == 0xE00D {
            // Item Delimitation Item
            *pos += 8;
            return Ok(());
        }
        if group == 0xFFFE && element == 0xE0DD {
            // Unexpected sequence end directly closing item
            *pos += 8;
            return Ok(());
        }
        let (_, len) = read_element_header(bytes, pos, explicit_vr, big_endian)?;
        if len == DICOM_UNDEFINED_LENGTH {
            skip_undefined_sequence(bytes, pos, explicit_vr, big_endian, depth + 1)?;
        } else {
            let end = pos
                .checked_add(len as usize)
                .ok_or(CodecError::OutOfBounds)?;
            if end > bytes.len() {
                return Err(CodecError::MalformedHeader(
                    "Truncated element inside DICOM sequence item".to_string(),
                ));
            }
            *pos = end;
        }
    }
    Err(CodecError::MalformedHeader(
        "Unterminated DICOM sequence item".to_string(),
    ))
}

fn read_element_header(
    bytes: &[u8],
    pos: &mut usize,
    explicit_vr: bool,
    big_endian: bool,
) -> Result<(Option<[u8; 2]>, u32), CodecError> {
    if *pos + 8 > bytes.len() {
        return Err(CodecError::MalformedHeader(
            "Truncated DICOM element header".to_string(),
        ));
    }
    let group = read_u16(bytes, *pos, big_endian)?;
    let element = read_u16(bytes, *pos + 2, big_endian)?;
    *pos += 4;

    // Delimitation/Item tags never carry VR
    if group == 0xFFFE && matches!(element, 0xE000 | 0xE00D | 0xE0DD) {
        let len = read_u32(bytes, *pos, big_endian)?;
        *pos += 4;
        return Ok((None, len));
    }

    if explicit_vr {
        let vr = [bytes[*pos], bytes[*pos + 1]];
        *pos += 2;
        if is_long_explicit_vr(vr) {
            if *pos + 6 > bytes.len() {
                return Err(CodecError::MalformedHeader(
                    "Truncated DICOM long-VR element header".to_string(),
                ));
            }
            *pos += 2; // reserved 2 bytes
            let len = read_u32(bytes, *pos, big_endian)?;
            *pos += 4;
            Ok((Some(vr), len))
        } else {
            let len = u32::from(read_u16(bytes, *pos, big_endian)?);
            *pos += 2;
            Ok((Some(vr), len))
        }
    } else {
        let len = read_u32(bytes, *pos, big_endian)?;
        *pos += 4;
        Ok((None, len))
    }
}

fn parse_encapsulated_pixel_data<'a>(
    bytes: &'a [u8],
    pos: &mut usize,
    big_endian: bool,
    out_bot: &mut Vec<u32>,
    out_fragments: &mut Vec<&'a [u8]>,
) -> Result<(), CodecError> {
    let mut is_first_item = true;
    let mut item_count = 0usize;

    while *pos + 8 <= bytes.len() {
        item_count += 1;
        if item_count > MAX_PLANES.saturating_mul(16) + 16 {
            return Err(CodecError::OutOfBounds);
        }
        let group = read_u16(bytes, *pos, big_endian)?;
        let element = read_u16(bytes, *pos + 2, big_endian)?;
        let len = read_u32(bytes, *pos + 4, big_endian)?;
        *pos += 8;

        if group == 0xFFFE && element == 0xE0DD {
            return Ok(());
        }
        if group != 0xFFFE || element != 0xE000 {
            return Err(CodecError::MalformedHeader(format!(
                "Unexpected tag ({group:#06x},{element:#06x}) in encapsulated DICOM PixelData"
            )));
        }
        if len == DICOM_UNDEFINED_LENGTH {
            return Err(CodecError::MalformedHeader(
                "Encapsulated DICOM PixelData fragment has undefined length".to_string(),
            ));
        }
        let end = pos
            .checked_add(len as usize)
            .ok_or(CodecError::OutOfBounds)?;
        if end > bytes.len() {
            return Err(CodecError::MalformedHeader(
                "Truncated encapsulated DICOM PixelData fragment".to_string(),
            ));
        }
        let payload = &bytes[*pos..end];
        *pos = end;

        if is_first_item {
            is_first_item = false;
            if payload.len() % 4 != 0 {
                return Err(CodecError::MalformedHeader(
                    "DICOM Basic Offset Table length is not a multiple of 4".to_string(),
                ));
            }
            for chunk in payload.chunks_exact(4) {
                let off = if big_endian {
                    u32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                } else {
                    u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                };
                out_bot.push(off);
            }
        } else {
            out_fragments.push(payload);
        }
    }

    // Some encoders omit trailing Sequence Delimitation Item at EOF; accept if we have fragments.
    if !out_fragments.is_empty() {
        Ok(())
    } else {
        Err(CodecError::MalformedHeader(
            "Encapsulated DICOM PixelData contains no fragments".to_string(),
        ))
    }
}

fn assemble_encapsulated_frames(
    fragments: &[&[u8]],
    bot: &[u32],
    num_frames: usize,
) -> Result<Vec<Vec<u8>>, CodecError> {
    if fragments.is_empty() {
        return Err(CodecError::MalformedHeader(
            "Encapsulated DICOM PixelData has zero fragments".to_string(),
        ));
    }

    if num_frames == 1 {
        let total: usize = fragments
            .iter()
            .try_fold(0usize, |acc, f| acc.checked_add(f.len()))
            .ok_or(CodecError::OutOfBounds)?;
        if total > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        let mut combined = Vec::with_capacity(total);
        for f in fragments {
            combined.extend_from_slice(f);
        }
        return Ok(vec![combined]);
    }

    // Multi-frame with Basic Offset Table
    if bot.len() == num_frames {
        // Compute starting byte offset of each fragment item relative to first fragment
        // (each item has an 8-byte item tag+length header in the DICOM stream).
        let mut frag_offsets = Vec::with_capacity(fragments.len());
        let mut running = 0u64;
        for f in fragments {
            frag_offsets.push(running);
            running = running
                .checked_add(8)
                .and_then(|v| v.checked_add(f.len() as u64))
                .ok_or(CodecError::OutOfBounds)?;
        }

        let mut frame_frag_starts = Vec::with_capacity(num_frames);
        let mut bot_valid = true;
        for &target_off in bot {
            if let Some(idx) = frag_offsets
                .iter()
                .position(|&o| o == u64::from(target_off))
            {
                frame_frag_starts.push(idx);
            } else {
                bot_valid = false;
                break;
            }
        }
        if bot_valid && frame_frag_starts.windows(2).all(|w| w[0] < w[1]) {
            let mut frames = Vec::with_capacity(num_frames);
            for i in 0..num_frames {
                let start_idx = frame_frag_starts[i];
                let end_idx = if i + 1 < num_frames {
                    frame_frag_starts[i + 1]
                } else {
                    fragments.len()
                };
                let frame_len: usize = fragments[start_idx..end_idx]
                    .iter()
                    .try_fold(0usize, |acc, f| acc.checked_add(f.len()))
                    .ok_or(CodecError::OutOfBounds)?;
                if frame_len > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut buf = Vec::with_capacity(frame_len);
                for f in &fragments[start_idx..end_idx] {
                    buf.extend_from_slice(f);
                }
                frames.push(buf);
            }
            return Ok(frames);
        }
    }

    // Fallback: 1 fragment per frame
    if fragments.len() >= num_frames {
        let mut frames = Vec::with_capacity(num_frames);
        for f in fragments.iter().take(num_frames) {
            if f.len() > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            frames.push((*f).to_vec());
        }
        return Ok(frames);
    }

    Err(CodecError::MalformedHeader(format!(
        "Encapsulated DICOM has {} fragments for {} frames without valid Basic Offset Table",
        fragments.len(),
        num_frames
    )))
}

/// Decode a DICOM PS3.5 Annex G RLE Lossless segment (PackBits variant).
fn decode_dicom_rle_segment(raw: &[u8], expected_len: usize) -> Result<Vec<u8>, CodecError> {
    if expected_len > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }
    let mut out = Vec::with_capacity(expected_len);
    let mut i = 0usize;
    while i < raw.len() && out.len() < expected_len {
        let header = raw[i] as i8;
        i += 1;
        if header >= 0 {
            let count = (header as usize) + 1;
            let end = i.checked_add(count).ok_or(CodecError::OutOfBounds)?;
            if end > raw.len() {
                return Err(CodecError::MalformedHeader(
                    "Truncated DICOM RLE literal run".to_string(),
                ));
            }
            let take = count.min(expected_len - out.len());
            out.extend_from_slice(&raw[i..i + take]);
            i = end;
        } else if header != -128 {
            let count = (-(i16::from(header)) + 1) as usize;
            let val = *raw.get(i).ok_or_else(|| {
                CodecError::MalformedHeader("Truncated DICOM RLE repeat byte".to_string())
            })?;
            i += 1;
            let take = count.min(expected_len - out.len());
            out.resize(out.len() + take, val);
        }
    }
    if out.len() != expected_len {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM RLE segment decoded {} bytes, expected {}",
            out.len(),
            expected_len
        )));
    }
    Ok(out)
}

fn decode_dicom_rle_frame(
    frame_bytes: &[u8],
    pixel_count: usize,
    spp: usize,
    bits_allocated: u16,
    bits_stored: u16,
    bit_shift: u16,
    pixel_representation: u16,
) -> Result<PixelBuffer, CodecError> {
    if frame_bytes.len() < 64 {
        return Err(CodecError::MalformedHeader(
            "DICOM RLE frame shorter than 64-byte header".to_string(),
        ));
    }
    let num_segments = u32::from_le_bytes([
        frame_bytes[0],
        frame_bytes[1],
        frame_bytes[2],
        frame_bytes[3],
    ]) as usize;
    let bytes_per_sample = usize::from(bits_allocated / 8);
    let expected_segments = spp
        .checked_mul(bytes_per_sample)
        .ok_or(CodecError::OutOfBounds)?;
    if num_segments == 0 || num_segments > 15 || num_segments != expected_segments {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM RLE segment count {num_segments} does not match expected {expected_segments}"
        )));
    }

    let mut offsets = Vec::with_capacity(num_segments);
    for s in 0..num_segments {
        let base = 4 + s * 4;
        let off = u32::from_le_bytes([
            frame_bytes[base],
            frame_bytes[base + 1],
            frame_bytes[base + 2],
            frame_bytes[base + 3],
        ]) as usize;
        if off < 64 || off >= frame_bytes.len() {
            return Err(CodecError::MalformedHeader(
                "DICOM RLE segment offset out of bounds".to_string(),
            ));
        }
        offsets.push(off);
    }

    let mut segments = Vec::with_capacity(num_segments);
    for s in 0..num_segments {
        let start = offsets[s];
        let end = if s + 1 < num_segments {
            let next = offsets[s + 1];
            if next < start {
                return Err(CodecError::MalformedHeader(
                    "DICOM RLE segment offsets are not monotonically increasing".to_string(),
                ));
            }
            next
        } else {
            frame_bytes.len()
        };
        segments.push(decode_dicom_rle_segment(
            &frame_bytes[start..end],
            pixel_count,
        )?);
    }

    let total_samples = pixel_count
        .checked_mul(spp)
        .ok_or(CodecError::OutOfBounds)?;
    if bytes_per_sample == 1 {
        let mask8 = mask_for_bits_stored(bits_stored) as u8;
        if pixel_representation == 1 {
            let mut out = Vec::with_capacity(total_samples);
            for i in 0..pixel_count {
                for seg in &segments {
                    let shifted = u16::from(seg[i] >> bit_shift);
                    out.push(sign_extend_u16(shifted, bits_stored));
                }
            }
            Ok(PixelBuffer::I16(out))
        } else {
            let mut out = Vec::with_capacity(total_samples);
            for i in 0..pixel_count {
                for seg in &segments {
                    out.push((seg[i] >> bit_shift) & mask8);
                }
            }
            Ok(PixelBuffer::U8(out))
        }
    } else if bytes_per_sample == 2 {
        // DICOM RLE stores MSB segment first, then LSB segment, per color sample
        if pixel_representation == 1 {
            let mut out = Vec::with_capacity(total_samples);
            for i in 0..pixel_count {
                for c in 0..spp {
                    let hi = segments[c * 2][i];
                    let lo = segments[c * 2 + 1][i];
                    let raw_u16 = u16::from_be_bytes([hi, lo]) >> bit_shift;
                    out.push(sign_extend_u16(raw_u16, bits_stored));
                }
            }
            Ok(PixelBuffer::I16(out))
        } else {
            let mask = mask_for_bits_stored(bits_stored);
            let mut out = Vec::with_capacity(total_samples);
            for i in 0..pixel_count {
                for c in 0..spp {
                    let hi = segments[c * 2][i];
                    let lo = segments[c * 2 + 1][i];
                    let raw_u16 = (u16::from_be_bytes([hi, lo]) >> bit_shift) & mask;
                    out.push(raw_u16);
                }
            }
            Ok(PixelBuffer::U16(out))
        }
    } else {
        Err(CodecError::UnsupportedFormat(format!(
            "Unsupported DICOM RLE BitsAllocated={bits_allocated}"
        )))
    }
}

fn decode_dicom_jpeg_frame(
    frame_bytes: &[u8],
    width: usize,
    height: usize,
    spp: usize,
) -> Result<PixelBuffer, CodecError> {
    let mut probe = zune_jpeg::JpegDecoder::new(Cursor::new(frame_bytes));
    probe
        .decode_headers()
        .map_err(|e| CodecError::MalformedHeader(format!("DICOM JPEG header error: {e}")))?;

    let (jw, jh) = probe
        .dimensions()
        .ok_or_else(|| CodecError::MalformedHeader("DICOM JPEG missing dimensions".to_string()))?;
    if jw != width || jh != height {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM JPEG frame dimensions {jw}x{jh} do not match header {width}x{height}"
        )));
    }

    if spp == 3
        && probe.input_colorspace() == Some(zune_jpeg::zune_core::colorspace::ColorSpace::Luma)
    {
        return Err(CodecError::MalformedHeader(
            "DICOM header declares SamplesPerPixel=3 but JPEG frame is 1-channel Luma".to_string(),
        ));
    }

    let out_cs = if spp == 1 {
        zune_jpeg::zune_core::colorspace::ColorSpace::Luma
    } else {
        zune_jpeg::zune_core::colorspace::ColorSpace::RGB
    };
    let expected_bytes = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(spp))
        .ok_or(CodecError::OutOfBounds)?;
    if expected_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .jpeg_set_out_colorspace(out_cs)
        .set_max_width(65_536)
        .set_max_height(65_536);
    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(frame_bytes), options);
    let raw = decoder
        .decode()
        .map_err(|e| CodecError::MalformedHeader(format!("DICOM JPEG decode failed: {e}")))?;
    if raw.len() != expected_bytes {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM JPEG decoded {} bytes, expected {} for {}x{}x{}",
            raw.len(),
            expected_bytes,
            width,
            height,
            spp
        )));
    }
    Ok(PixelBuffer::U8(raw))
}

fn j2k_codestream_is_signed(raw: &[u8]) -> bool {
    // Raw J2K codestream starts with SOC (FF 4F) + SIZ (FF 51).
    // Component 0 Ssiz is at byte offset 42; bit 7 indicates signed component.
    raw.len() >= 43 && raw[0..4] == [0xFF, 0x4F, 0xFF, 0x51] && (raw[42] & 0x80) != 0
}

fn decode_dicom_j2k_frame(
    frame_bytes: &[u8],
    width: usize,
    height: usize,
    spp: usize,
    bits_allocated: u16,
    bits_stored: u16,
    pixel_representation: u16,
) -> Result<PixelBuffer, CodecError> {
    let settings = hayro_jpeg2000::DecodeSettings::default();
    let image = hayro_jpeg2000::Image::new(frame_bytes, &settings).map_err(|e| {
        CodecError::MalformedHeader(format!("DICOM JPEG 2000 header failed: {e:?}"))
    })?;
    if image.width() as usize != width || image.height() as usize != height {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM JPEG 2000 frame dimensions {}x{} do not match header {}x{}",
            image.width(),
            image.height(),
            width,
            height
        )));
    }
    let pixel_count = width.checked_mul(height).ok_or(CodecError::OutOfBounds)?;
    let total_samples = pixel_count
        .checked_mul(spp)
        .ok_or(CodecError::OutOfBounds)?;
    let byte_size = total_samples
        .checked_mul(if bits_allocated <= 8 && pixel_representation == 0 {
            1
        } else {
            2
        })
        .ok_or(CodecError::OutOfBounds)?;
    if byte_size > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut ctx = hayro_jpeg2000::DecoderContext::default();
    let decoded = image.decode(&mut ctx).map_err(|e| {
        CodecError::MalformedHeader(format!("DICOM JPEG 2000 decode failed: {e:?}"))
    })?;
    let comps = decoded.components();
    if comps.len() < spp {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM JPEG 2000 decoded {} components, expected at least {}",
            comps.len(),
            spp
        )));
    }
    for comp in comps.iter().take(spp) {
        if comp.samples().len() < pixel_count {
            return Err(CodecError::OutOfBounds);
        }
    }

    let j2k_signed = j2k_codestream_is_signed(frame_bytes);
    let comp_bits = comps[0].bit_depth().clamp(1, 16);

    if bits_allocated <= 8 && pixel_representation == 0 {
        let mut out = Vec::with_capacity(total_samples);
        for i in 0..pixel_count {
            for comp in comps.iter().take(spp) {
                let v = comp.samples()[i].round().clamp(0.0, 255.0) as u8;
                out.push(v);
            }
        }
        Ok(PixelBuffer::U8(out))
    } else if pixel_representation == 1 {
        let dc_shift = f32::from(1u16 << (comp_bits - 1));
        let mut out = Vec::with_capacity(total_samples);
        for i in 0..pixel_count {
            for comp in comps.iter().take(spp) {
                let s = comp.samples()[i];
                let val = if j2k_signed {
                    (s - dc_shift)
                        .round()
                        .clamp(f32::from(i16::MIN), f32::from(i16::MAX)) as i16
                } else {
                    let u = s.round().clamp(0.0, 65535.0) as u16;
                    sign_extend_u16(u, bits_stored)
                };
                out.push(val);
            }
        }
        Ok(PixelBuffer::I16(out))
    } else {
        let max_val = f32::from(mask_for_bits_stored(bits_stored));
        let mut out = Vec::with_capacity(total_samples);
        for i in 0..pixel_count {
            for comp in comps.iter().take(spp) {
                let v = comp.samples()[i].round().clamp(0.0, max_val) as u16;
                out.push(v);
            }
        }
        Ok(PixelBuffer::U16(out))
    }
}

fn mask_for_bits_stored(bits_stored: u16) -> u16 {
    if bits_stored == 0 || bits_stored >= 16 {
        u16::MAX
    } else {
        (1u16 << bits_stored) - 1
    }
}

fn sign_extend_u16(raw: u16, bits_stored: u16) -> i16 {
    if bits_stored == 0 || bits_stored >= 16 {
        raw as i16
    } else {
        let shift = 16 - bits_stored;
        ((raw << shift) as i16) >> shift
    }
}

#[derive(Debug, Clone, Copy)]
struct DicomNativeFrameSpec {
    pixel_count: usize,
    spp: usize,
    planar_config: u16,
    bits_allocated: u16,
    bits_stored: u16,
    bit_shift: u16,
    pixel_representation: u16,
    big_endian: bool,
}

fn decode_dicom_native_frame(
    frame_bytes: &[u8],
    spec: DicomNativeFrameSpec,
) -> Result<PixelBuffer, CodecError> {
    let DicomNativeFrameSpec {
        pixel_count,
        spp,
        planar_config,
        bits_allocated,
        bits_stored,
        bit_shift,
        pixel_representation,
        big_endian,
    } = spec;
    let total_samples = pixel_count
        .checked_mul(spp)
        .ok_or(CodecError::OutOfBounds)?;
    let bytes_per_sample = usize::from(bits_allocated / 8);
    let expected_bytes = total_samples
        .checked_mul(bytes_per_sample)
        .ok_or(CodecError::OutOfBounds)?;
    if frame_bytes.len() < expected_bytes {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM native frame truncated: got {} bytes, expected {}",
            frame_bytes.len(),
            expected_bytes
        )));
    }
    let slice = &frame_bytes[..expected_bytes];

    if bytes_per_sample == 1 {
        let ordered: Vec<u8> = if spp > 1 && planar_config == 1 {
            let mut out = Vec::with_capacity(total_samples);
            for i in 0..pixel_count {
                for c in 0..spp {
                    out.push(slice[c * pixel_count + i]);
                }
            }
            out
        } else {
            slice.to_vec()
        };

        let mask8 = mask_for_bits_stored(bits_stored) as u8;
        if pixel_representation == 1 {
            Ok(PixelBuffer::I16(
                ordered
                    .into_iter()
                    .map(|b| sign_extend_u16(u16::from(b >> bit_shift), bits_stored))
                    .collect(),
            ))
        } else if bit_shift > 0 || bits_stored < 8 {
            Ok(PixelBuffer::U8(
                ordered
                    .into_iter()
                    .map(|b| (b >> bit_shift) & mask8)
                    .collect(),
            ))
        } else {
            Ok(PixelBuffer::U8(ordered))
        }
    } else if bytes_per_sample == 2 {
        let read_sample = |idx: usize| -> u16 {
            let off = idx * 2;
            let raw = if big_endian {
                u16::from_be_bytes([slice[off], slice[off + 1]])
            } else {
                u16::from_le_bytes([slice[off], slice[off + 1]])
            };
            raw >> bit_shift
        };

        if pixel_representation == 1 {
            let mut out = Vec::with_capacity(total_samples);
            if spp > 1 && planar_config == 1 {
                for i in 0..pixel_count {
                    for c in 0..spp {
                        out.push(sign_extend_u16(
                            read_sample(c * pixel_count + i),
                            bits_stored,
                        ));
                    }
                }
            } else {
                for i in 0..total_samples {
                    out.push(sign_extend_u16(read_sample(i), bits_stored));
                }
            }
            Ok(PixelBuffer::I16(out))
        } else {
            let mask = mask_for_bits_stored(bits_stored);
            let mut out = Vec::with_capacity(total_samples);
            if spp > 1 && planar_config == 1 {
                for i in 0..pixel_count {
                    for c in 0..spp {
                        out.push(read_sample(c * pixel_count + i) & mask);
                    }
                }
            } else {
                for i in 0..total_samples {
                    out.push(read_sample(i) & mask);
                }
            }
            Ok(PixelBuffer::U16(out))
        }
    } else {
        Err(CodecError::UnsupportedFormat(format!(
            "Unsupported DICOM BitsAllocated={bits_allocated}"
        )))
    }
}

fn dicom_channels(
    spp: usize,
    display_min: Option<f64>,
    display_max: Option<f64>,
    modality: Option<&str>,
) -> Vec<ChannelMeta> {
    (0..spp)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("DICOM:Channel:{i}"),
            name: match (spp, i) {
                (1, 0) => modality.unwrap_or("Gray").to_string(),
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
            display_min: if spp == 1 { display_min } else { None },
            display_max: if spp == 1 { display_max } else { None },
        })
        .collect()
}

/// Decode a DICOM PS3.10 (`.dcm`) byte stream into a normalized `DecodedImage`.
pub fn decode_dicom(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if !is_dicom_magic(bytes) {
        return Err(CodecError::InvalidMagic);
    }

    let mut parsed = DicomParsedDataset::default();
    let mut pos = 132usize;

    // 1. Parse Group 0x0002 File Meta Information (always Explicit VR Little Endian).
    let mut meta_end: Option<usize> = None;
    let mut elem_guard = 0usize;
    while pos + 8 <= bytes.len() {
        if let Some(end) = meta_end {
            if pos >= end {
                break;
            }
        }
        let group = read_u16(bytes, pos, false)?;
        if group != 0x0002 {
            break;
        }
        elem_guard += 1;
        if elem_guard > DICOM_MAX_ELEMENTS {
            return Err(CodecError::MalformedHeader(
                "DICOM meta header exceeded element limit".to_string(),
            ));
        }
        let element = read_u16(bytes, pos + 2, false)?;
        let (_vr, len) = read_element_header(bytes, &mut pos, true, false)?;
        if len == DICOM_UNDEFINED_LENGTH {
            return Err(CodecError::MalformedHeader(
                "DICOM File Meta element has undefined length".to_string(),
            ));
        }
        let end = pos
            .checked_add(len as usize)
            .ok_or(CodecError::OutOfBounds)?;
        if end > bytes.len() {
            return Err(CodecError::MalformedHeader(
                "Truncated DICOM File Meta element".to_string(),
            ));
        }
        let val = &bytes[pos..end];
        pos = end;

        match element {
            0x0000 if val.len() >= 4 => {
                let group_len = u32::from_le_bytes([val[0], val[1], val[2], val[3]]) as usize;
                if let Some(target) = pos.checked_add(group_len) {
                    if target <= bytes.len() {
                        meta_end = Some(target);
                    }
                }
            }
            0x0010 => {
                parsed.transfer_syntax_uid = decode_dicom_str(val);
            }
            _ => {}
        }
    }

    if parsed.transfer_syntax_uid.is_empty() {
        parsed.transfer_syntax_uid = TS_EXPLICIT_VR_LE.to_string();
    }
    let ts = DicomTransferSyntax::from_uid(&parsed.transfer_syntax_uid)?;
    let explicit_vr = ts.is_explicit_vr();
    let big_endian = ts.is_big_endian();

    // 2. Parse main dataset elements.
    while pos + 8 <= bytes.len() {
        elem_guard += 1;
        if elem_guard > DICOM_MAX_ELEMENTS {
            return Err(CodecError::MalformedHeader(
                "DICOM dataset exceeded element limit".to_string(),
            ));
        }
        let group = read_u16(bytes, pos, big_endian)?;
        let element = read_u16(bytes, pos + 2, big_endian)?;
        let (vr, len) = read_element_header(bytes, &mut pos, explicit_vr, big_endian)?;

        if (group, element) == (0x7FE0, 0x0010) {
            if len == DICOM_UNDEFINED_LENGTH {
                parse_encapsulated_pixel_data(
                    bytes,
                    &mut pos,
                    big_endian,
                    &mut parsed.pixel_data_bot,
                    &mut parsed.pixel_data_fragments,
                )?;
            } else {
                let end = pos
                    .checked_add(len as usize)
                    .ok_or(CodecError::OutOfBounds)?;
                if end > bytes.len() {
                    return Err(CodecError::MalformedHeader(
                        "Truncated DICOM PixelData payload".to_string(),
                    ));
                }
                parsed.pixel_data_native = Some(&bytes[pos..end]);
            }
            break;
        }

        if len == DICOM_UNDEFINED_LENGTH {
            skip_undefined_sequence(bytes, &mut pos, explicit_vr, big_endian, 0)?;
            continue;
        }

        let end = pos
            .checked_add(len as usize)
            .ok_or(CodecError::OutOfBounds)?;
        if end > bytes.len() {
            return Err(CodecError::MalformedHeader(format!(
                "Truncated DICOM element ({group:#06x},{element:#06x})"
            )));
        }
        let val = &bytes[pos..end];
        pos = end;

        // Skip sequence bodies with explicit defined lengths cleanly
        if vr == Some(*b"SQ") {
            continue;
        }

        match (group, element) {
            (0x0008, 0x0060) => parsed.modality = Some(decode_dicom_str(val)),
            (0x0008, 0x1030) => parsed.study_description = Some(decode_dicom_str(val)),
            (0x0008, 0x103E) => parsed.series_description = Some(decode_dicom_str(val)),
            (0x0010, 0x0010) => parsed.patient_name = Some(decode_dicom_str(val)),
            (0x0010, 0x0020) => parsed.patient_id = Some(decode_dicom_str(val)),
            (0x0018, 0x0050) => parsed.slice_thickness_raw = Some(decode_dicom_str(val)),
            (0x0018, 0x0088) => parsed.spacing_between_slices_raw = Some(decode_dicom_str(val)),
            (0x0020, 0x000D) => parsed.study_instance_uid = Some(decode_dicom_str(val)),
            (0x0020, 0x000E) => parsed.series_instance_uid = Some(decode_dicom_str(val)),
            (0x0020, 0x0013) => parsed.instance_number = Some(decode_dicom_str(val)),
            (0x0028, 0x0002) if val.len() >= 2 => {
                parsed.samples_per_pixel = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0004) => parsed.photometric = Some(decode_dicom_str(val)),
            (0x0028, 0x0006) if val.len() >= 2 => {
                parsed.planar_configuration = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0008) => {
                let s = decode_dicom_str(val);
                if let Ok(n) = s.parse::<usize>() {
                    parsed.number_of_frames = Some(n);
                }
            }
            (0x0028, 0x0010) if val.len() >= 2 => {
                parsed.rows = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0011) if val.len() >= 2 => {
                parsed.columns = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0030) => parsed.pixel_spacing_raw = Some(decode_dicom_str(val)),
            (0x0028, 0x0100) if val.len() >= 2 => {
                parsed.bits_allocated = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0101) if val.len() >= 2 => {
                parsed.bits_stored = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0102) if val.len() >= 2 => {
                parsed.high_bit = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x0103) if val.len() >= 2 => {
                parsed.pixel_representation = Some(read_u16(val, 0, big_endian)?);
            }
            (0x0028, 0x1050) => parsed.window_center_raw = Some(decode_dicom_str(val)),
            (0x0028, 0x1051) => parsed.window_width_raw = Some(decode_dicom_str(val)),
            (0x0028, 0x1052) => parsed.rescale_intercept_raw = Some(decode_dicom_str(val)),
            (0x0028, 0x1053) => parsed.rescale_slope_raw = Some(decode_dicom_str(val)),
            (0x0028, 0x1054) => parsed.rescale_type = Some(decode_dicom_str(val)),
            _ => {}
        }
    }

    let height = u32::from(parsed.rows.ok_or_else(|| {
        CodecError::MalformedHeader("DICOM missing required Rows (0028,0010)".to_string())
    })?);
    let width = u32::from(parsed.columns.ok_or_else(|| {
        CodecError::MalformedHeader("DICOM missing required Columns (0028,0011)".to_string())
    })?);
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "DICOM has zero width or height".to_string(),
        ));
    }

    let spp = usize::from(parsed.samples_per_pixel.unwrap_or(1));
    if spp != 1 && spp != 3 {
        return Err(CodecError::UnsupportedFormat(format!(
            "Unsupported DICOM SamplesPerPixel={spp}"
        )));
    }
    let planar_config = parsed.planar_configuration.unwrap_or(0);
    let bits_allocated = parsed.bits_allocated.unwrap_or(8);
    if bits_allocated != 8 && bits_allocated != 16 {
        return Err(CodecError::UnsupportedFormat(format!(
            "Unsupported DICOM BitsAllocated={bits_allocated} (expected 8 or 16)"
        )));
    }
    let bits_stored = parsed
        .bits_stored
        .unwrap_or(bits_allocated)
        .clamp(1, bits_allocated);
    let high_bit = parsed.high_bit.unwrap_or(bits_stored - 1);
    if high_bit >= bits_allocated || high_bit + 1 < bits_stored {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid DICOM HighBit={high_bit} for BitsAllocated={bits_allocated}, BitsStored={bits_stored}"
        )));
    }
    let bit_shift = high_bit + 1 - bits_stored;
    let pixel_representation = parsed.pixel_representation.unwrap_or(0);
    if pixel_representation > 1 {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid DICOM PixelRepresentation={pixel_representation}"
        )));
    }

    let num_frames = parsed.number_of_frames.unwrap_or(1);
    if num_frames == 0 || num_frames > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let w_usize = width as usize;
    let h_usize = height as usize;
    let pixel_count = w_usize
        .checked_mul(h_usize)
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes_per_sample = if bits_allocated == 8 && pixel_representation == 0 {
        1usize
    } else {
        2usize
    };
    let total_decoded_bytes = pixel_count
        .checked_mul(spp)
        .and_then(|v| v.checked_mul(out_bytes_per_sample))
        .and_then(|v| v.checked_mul(num_frames))
        .ok_or(CodecError::OutOfBounds)?;
    if total_decoded_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    if ts == DicomTransferSyntax::JpegBaseline && (bits_allocated != 8 || pixel_representation != 0)
    {
        return Err(CodecError::MalformedHeader(format!(
            "DICOM Baseline JPEG (1.2.840.10008.1.2.4.50) requires 8-bit unsigned samples (got BitsAllocated={bits_allocated}, PixelRepresentation={pixel_representation})"
        )));
    }

    let (source_pixel_type, effective_bit_depth) = match (bits_allocated, pixel_representation) {
        (8, 0) => (PixelType::U8, bits_stored as u8),
        (_, 1) => (PixelType::I16, bits_stored as u8),
        (16, 0) => (PixelType::U16, bits_stored as u8),
        _ => unreachable!(),
    };

    // 3. Decode frames according to Transfer Syntax.
    let mut planes = Vec::with_capacity(num_frames);
    if ts.is_encapsulated() {
        let frames = assemble_encapsulated_frames(
            &parsed.pixel_data_fragments,
            &parsed.pixel_data_bot,
            num_frames,
        )?;
        for (z, frame_bytes) in frames.iter().enumerate() {
            let pixels = match ts {
                DicomTransferSyntax::RleLossless => decode_dicom_rle_frame(
                    frame_bytes,
                    pixel_count,
                    spp,
                    bits_allocated,
                    bits_stored,
                    bit_shift,
                    pixel_representation,
                )?,
                DicomTransferSyntax::JpegBaseline => {
                    decode_dicom_jpeg_frame(frame_bytes, w_usize, h_usize, spp)?
                }
                DicomTransferSyntax::Jpeg2000Lossless | DicomTransferSyntax::Jpeg2000 => {
                    decode_dicom_j2k_frame(
                        frame_bytes,
                        w_usize,
                        h_usize,
                        spp,
                        bits_allocated,
                        bits_stored,
                        pixel_representation,
                    )?
                }
                _ => unreachable!(),
            };
            planes.push(ImagePlane {
                c: 0,
                z,
                t: 0,
                width,
                height,
                samples_per_pixel: spp as u16,
                source_pixel_type,
                effective_bit_depth,
                pixels,
                label: Some(if num_frames > 1 {
                    format!("Slice {}", z + 1)
                } else if spp == 1 {
                    parsed
                        .modality
                        .clone()
                        .unwrap_or_else(|| "Gray".to_string())
                } else {
                    "RGB".to_string()
                }),
            });
        }
    } else {
        let native = parsed.pixel_data_native.ok_or_else(|| {
            CodecError::MalformedHeader("DICOM missing PixelData (7FE0,0010)".to_string())
        })?;
        let frame_byte_len = pixel_count
            .checked_mul(spp)
            .and_then(|v| v.checked_mul(usize::from(bits_allocated / 8)))
            .ok_or(CodecError::OutOfBounds)?;
        let required_len = frame_byte_len
            .checked_mul(num_frames)
            .ok_or(CodecError::OutOfBounds)?;
        if native.len() < required_len {
            return Err(CodecError::MalformedHeader(format!(
                "DICOM native PixelData truncated: got {} bytes, expected {}",
                native.len(),
                required_len
            )));
        }
        for z in 0..num_frames {
            let start = z * frame_byte_len;
            let pixels = decode_dicom_native_frame(
                &native[start..start + frame_byte_len],
                DicomNativeFrameSpec {
                    pixel_count,
                    spp,
                    planar_config,
                    bits_allocated,
                    bits_stored,
                    bit_shift,
                    pixel_representation,
                    big_endian,
                },
            )?;
            planes.push(ImagePlane {
                c: 0,
                z,
                t: 0,
                width,
                height,
                samples_per_pixel: spp as u16,
                source_pixel_type,
                effective_bit_depth,
                pixels,
                label: Some(if num_frames > 1 {
                    format!("Slice {}", z + 1)
                } else if spp == 1 {
                    parsed
                        .modality
                        .clone()
                        .unwrap_or_else(|| "Gray".to_string())
                } else {
                    "RGB".to_string()
                }),
            });
        }
    }

    // 4. Physical calibration (mm -> µm).
    // Per DICOM PS3.3, PixelSpacing (0028,0030) is [row_spacing_mm, col_spacing_mm] = [size_y, size_x].
    let (size_y_um, size_x_um) = parsed
        .pixel_spacing_raw
        .as_deref()
        .and_then(parse_pair_f64)
        .map(|(row_mm, col_mm)| (Some(row_mm * 1000.0), Some(col_mm * 1000.0)))
        .unwrap_or((None, None));
    let size_z_um = parsed
        .slice_thickness_raw
        .as_deref()
        .or(parsed.spacing_between_slices_raw.as_deref())
        .and_then(parse_first_f64)
        .filter(|&v| v > 0.0)
        .map(|mm| mm * 1000.0);

    let has_cal = size_x_um.is_some() || size_y_um.is_some() || size_z_um.is_some();
    let calibration = PhysicalCalibration {
        size_x: size_x_um,
        size_y: size_y_um,
        size_z: size_z_um,
        unit: if has_cal {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s: None,
        source: if has_cal {
            "dicom_pixel_spacing".to_string()
        } else {
            "uncalibrated".to_string()
        },
    };

    // Compute stored-value display window from WindowCenter/WindowWidth + RescaleSlope/Intercept
    let slope = parsed
        .rescale_slope_raw
        .as_deref()
        .and_then(parse_first_f64)
        .filter(|&s| s.abs() > 1e-12)
        .unwrap_or(1.0);
    let intercept = parsed
        .rescale_intercept_raw
        .as_deref()
        .and_then(parse_first_f64)
        .unwrap_or(0.0);
    let (display_min, display_max) = match (
        parsed
            .window_center_raw
            .as_deref()
            .and_then(parse_first_f64),
        parsed
            .window_width_raw
            .as_deref()
            .and_then(parse_first_f64)
            .filter(|&w| w > 0.0),
    ) {
        (Some(wc), Some(ww)) => {
            let lo_rescaled = wc - ww * 0.5;
            let hi_rescaled = wc + ww * 0.5;
            let lo_stored = (lo_rescaled - intercept) / slope;
            let hi_stored = (hi_rescaled - intercept) / slope;
            (
                Some(lo_stored.min(hi_stored)),
                Some(lo_stored.max(hi_stored)),
            )
        }
        _ => (None, None),
    };

    // 5. Metadata with mandatory Research Use Only (RUO) provenance tags.
    let mut metadata = BTreeMap::new();
    metadata.insert(
        "pixelogy.regulatory_notice".to_string(),
        RUO_NOTICE.to_string(),
    );
    metadata.insert("dicom.research_use_only".to_string(), "true".to_string());
    metadata.insert(
        "dicom.transfer_syntax_uid".to_string(),
        parsed.transfer_syntax_uid.clone(),
    );
    metadata.insert(
        "dicom.bits_allocated".to_string(),
        bits_allocated.to_string(),
    );
    metadata.insert("dicom.bits_stored".to_string(), bits_stored.to_string());
    if let Some(hb) = parsed.high_bit {
        metadata.insert("dicom.high_bit".to_string(), hb.to_string());
    }
    metadata.insert(
        "dicom.pixel_representation".to_string(),
        pixel_representation.to_string(),
    );
    metadata.insert("dicom.number_of_frames".to_string(), num_frames.to_string());

    let insert_opt = |map: &mut BTreeMap<String, String>, key: &str, val: Option<String>| {
        if let Some(v) = val {
            if !v.is_empty() {
                map.insert(key.to_string(), v);
            }
        }
    };
    insert_opt(&mut metadata, "dicom.patient_name", parsed.patient_name);
    insert_opt(&mut metadata, "dicom.patient_id", parsed.patient_id);
    insert_opt(
        &mut metadata,
        "dicom.study_instance_uid",
        parsed.study_instance_uid,
    );
    insert_opt(
        &mut metadata,
        "dicom.study_description",
        parsed.study_description,
    );
    insert_opt(
        &mut metadata,
        "dicom.series_instance_uid",
        parsed.series_instance_uid,
    );
    insert_opt(
        &mut metadata,
        "dicom.series_description",
        parsed.series_description,
    );
    insert_opt(
        &mut metadata,
        "dicom.instance_number",
        parsed.instance_number,
    );
    insert_opt(&mut metadata, "dicom.modality", parsed.modality.clone());
    insert_opt(
        &mut metadata,
        "dicom.photometric_interpretation",
        parsed.photometric,
    );
    insert_opt(
        &mut metadata,
        "dicom.pixel_spacing_mm",
        parsed.pixel_spacing_raw,
    );
    insert_opt(
        &mut metadata,
        "dicom.slice_thickness_mm",
        parsed.slice_thickness_raw,
    );
    insert_opt(
        &mut metadata,
        "dicom.rescale_slope",
        parsed.rescale_slope_raw,
    );
    insert_opt(
        &mut metadata,
        "dicom.rescale_intercept",
        parsed.rescale_intercept_raw,
    );
    insert_opt(&mut metadata, "dicom.rescale_type", parsed.rescale_type);
    insert_opt(
        &mut metadata,
        "dicom.window_center",
        parsed.window_center_raw,
    );
    insert_opt(&mut metadata, "dicom.window_width", parsed.window_width_raw);

    let actual_source_type = planes
        .first()
        .map(|p| match p.pixels {
            PixelBuffer::U8(_) => PixelType::U8,
            PixelBuffer::U16(_) => PixelType::U16,
            PixelBuffer::I16(_) => PixelType::I16,
            PixelBuffer::F32(_) => PixelType::F32,
        })
        .unwrap_or(source_pixel_type);

    Ok(DecodedImage {
        format: DetectedFormat::Dicom,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: num_frames,
        size_c: spp,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: actual_source_type,
        effective_bit_depth,
        calibration,
        channels: dicom_channels(spp, display_min, display_max, parsed.modality.as_deref()),
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

// ============================================================================
// Clean-Room NIfTI-1 (348-byte) & NIfTI-2 (540-byte) Decoder (`.nii` / `.nii.gz`)
// ============================================================================

const NIFTI_DT_UINT8: i16 = 2;
const NIFTI_DT_INT16: i16 = 4;
const NIFTI_DT_INT32: i16 = 8;
const NIFTI_DT_FLOAT32: i16 = 16;
const NIFTI_DT_FLOAT64: i16 = 64;
const NIFTI_DT_RGB24: i16 = 128;
const NIFTI_DT_INT8: i16 = 256;
const NIFTI_DT_UINT16: i16 = 512;
const NIFTI_DT_UINT32: i16 = 768;

#[derive(Debug)]
struct NiftiHeader {
    version: u8,
    big_endian: bool,
    dim: [i64; 8],
    pixdim: [f64; 8],
    datatype: i16,
    bitpix: i16,
    vox_offset: usize,
    scl_slope: f64,
    scl_inter: f64,
    xyzt_units: i32,
    descrip: String,
    qform_code: i32,
    sform_code: i32,
    is_single_file: bool,
}

fn read_i16_e(bytes: &[u8], off: usize, be: bool) -> Result<i16, CodecError> {
    let s = bytes.get(off..off + 2).ok_or(CodecError::OutOfBounds)?;
    Ok(if be {
        i16::from_be_bytes([s[0], s[1]])
    } else {
        i16::from_le_bytes([s[0], s[1]])
    })
}

fn read_i32_e(bytes: &[u8], off: usize, be: bool) -> Result<i32, CodecError> {
    let s = bytes.get(off..off + 4).ok_or(CodecError::OutOfBounds)?;
    Ok(if be {
        i32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        i32::from_le_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_i64_e(bytes: &[u8], off: usize, be: bool) -> Result<i64, CodecError> {
    let s = bytes.get(off..off + 8).ok_or(CodecError::OutOfBounds)?;
    Ok(if be {
        i64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    } else {
        i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn read_f32_e(bytes: &[u8], off: usize, be: bool) -> Result<f32, CodecError> {
    let s = bytes.get(off..off + 4).ok_or(CodecError::OutOfBounds)?;
    Ok(if be {
        f32::from_be_bytes([s[0], s[1], s[2], s[3]])
    } else {
        f32::from_le_bytes([s[0], s[1], s[2], s[3]])
    })
}

fn read_f64_e(bytes: &[u8], off: usize, be: bool) -> Result<f64, CodecError> {
    let s = bytes.get(off..off + 8).ok_or(CodecError::OutOfBounds)?;
    Ok(if be {
        f64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    } else {
        f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
    })
}

fn parse_nifti_header(bytes: &[u8]) -> Result<NiftiHeader, CodecError> {
    if bytes.len() < 348 {
        return Err(CodecError::MalformedHeader(
            "NIfTI file shorter than 348-byte header".to_string(),
        ));
    }

    let sz_le = i32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
    let sz_be = i32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);

    if sz_le == 348 || sz_be == 348 {
        let be = sz_be == 348;
        let magic = &bytes[344..348];
        let is_single_file = match magic {
            b"n+1\0" => true,
            b"ni1\0" => false,
            _ => return Err(CodecError::InvalidMagic),
        };

        let mut dim = [0i64; 8];
        for (i, slot) in dim.iter_mut().enumerate() {
            *slot = i64::from(read_i16_e(bytes, 40 + i * 2, be)?);
        }
        let datatype = read_i16_e(bytes, 70, be)?;
        let bitpix = read_i16_e(bytes, 72, be)?;
        let mut pixdim = [0.0f64; 8];
        for (i, slot) in pixdim.iter_mut().enumerate() {
            *slot = f64::from(read_f32_e(bytes, 76 + i * 4, be)?);
        }
        let vox_offset_raw = read_f32_e(bytes, 108, be)?;
        let vox_offset = if vox_offset_raw.is_finite() && vox_offset_raw >= 348.0 {
            vox_offset_raw.round() as usize
        } else {
            352usize
        };
        let scl_slope = f64::from(read_f32_e(bytes, 112, be)?);
        let scl_inter = f64::from(read_f32_e(bytes, 116, be)?);
        let xyzt_units = i32::from(bytes[123]);
        let descrip = decode_dicom_str(&bytes[148..228]);
        let qform_code = i32::from(read_i16_e(bytes, 252, be)?);
        let sform_code = i32::from(read_i16_e(bytes, 254, be)?);

        Ok(NiftiHeader {
            version: 1,
            big_endian: be,
            dim,
            pixdim,
            datatype,
            bitpix,
            vox_offset,
            scl_slope,
            scl_inter,
            xyzt_units,
            descrip,
            qform_code,
            sform_code,
            is_single_file,
        })
    } else if sz_le == 540 || sz_be == 540 {
        if bytes.len() < 540 {
            return Err(CodecError::MalformedHeader(
                "NIfTI-2 file shorter than 540-byte header".to_string(),
            ));
        }
        let be = sz_be == 540;
        let magic = &bytes[4..8];
        let is_single_file = match magic {
            b"n+2\0" => true,
            b"ni2\0" => false,
            _ => return Err(CodecError::InvalidMagic),
        };

        let datatype = read_i16_e(bytes, 12, be)?;
        let bitpix = read_i16_e(bytes, 14, be)?;
        let mut dim = [0i64; 8];
        for (i, slot) in dim.iter_mut().enumerate() {
            *slot = read_i64_e(bytes, 16 + i * 8, be)?;
        }
        let mut pixdim = [0.0f64; 8];
        for (i, slot) in pixdim.iter_mut().enumerate() {
            *slot = read_f64_e(bytes, 104 + i * 8, be)?;
        }
        let vox_offset_raw = read_i64_e(bytes, 168, be)?;
        let vox_offset = if vox_offset_raw >= 540 {
            usize::try_from(vox_offset_raw).map_err(|_| CodecError::OutOfBounds)?
        } else {
            544usize
        };
        let scl_slope = read_f64_e(bytes, 176, be)?;
        let scl_inter = read_f64_e(bytes, 184, be)?;
        let descrip = decode_dicom_str(&bytes[240..320]);
        let qform_code = read_i32_e(bytes, 344, be)?;
        let sform_code = read_i32_e(bytes, 348, be)?;
        let xyzt_units = read_i32_e(bytes, 500, be)?;

        Ok(NiftiHeader {
            version: 2,
            big_endian: be,
            dim,
            pixdim,
            datatype,
            bitpix,
            vox_offset,
            scl_slope,
            scl_inter,
            xyzt_units,
            descrip,
            qform_code,
            sform_code,
            is_single_file,
        })
    } else {
        Err(CodecError::InvalidMagic)
    }
}

fn decompress_nifti_gzip(bytes: &[u8]) -> Result<Vec<u8>, CodecError> {
    let limit = (MAX_DECODED_IMAGE_BYTES + 4096) as u64;
    let mut decoder = GzDecoder::new(Cursor::new(bytes)).take(limit + 1);
    let mut out = Vec::new();
    decoder.read_to_end(&mut out).map_err(|e| {
        CodecError::MalformedHeader(format!("NIfTI gzip decompression failed: {e}"))
    })?;
    if out.len() as u64 > limit {
        return Err(CodecError::OutOfBounds);
    }
    Ok(out)
}

/// Decode a NIfTI-1 (`.nii`) or NIfTI-2 (`.nii`) volume, including gzipped `.nii.gz`.
pub fn decode_nifti(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let is_gzipped = bytes.len() >= 2 && bytes[0] == 0x1F && bytes[1] == 0x8B;
    let owned: Vec<u8>;
    let raw: &[u8] = if is_gzipped {
        owned = decompress_nifti_gzip(bytes)?;
        &owned
    } else {
        bytes
    };

    let hdr = parse_nifti_header(raw)?;
    if !hdr.is_single_file {
        return Err(CodecError::UnsupportedFormat(
            "Dual-file NIfTI (.hdr/.img) requires the companion .img payload; provide a single-file .nii or .nii.gz".to_string(),
        ));
    }

    let ndim = hdr.dim[0];
    if !(2..=7).contains(&ndim) {
        return Err(CodecError::MalformedHeader(format!(
            "Unsupported NIfTI ndim={ndim} (expected 2..=7)"
        )));
    }

    let dim_x = usize::try_from(hdr.dim[1])
        .map_err(|_| CodecError::MalformedHeader("Negative NIfTI dim[1]".to_string()))?;
    let dim_y = usize::try_from(hdr.dim[2])
        .map_err(|_| CodecError::MalformedHeader("Negative NIfTI dim[2]".to_string()))?;
    let dim_z = if ndim >= 3 && hdr.dim[3] > 0 {
        usize::try_from(hdr.dim[3]).map_err(|_| CodecError::OutOfBounds)?
    } else {
        1
    };
    let dim_t = if ndim >= 4 && hdr.dim[4] > 0 {
        usize::try_from(hdr.dim[4]).map_err(|_| CodecError::OutOfBounds)?
    } else {
        1
    };
    let dim_c = if ndim >= 5 && hdr.dim[5] > 0 {
        usize::try_from(hdr.dim[5]).map_err(|_| CodecError::OutOfBounds)?
    } else {
        1
    };

    if dim_x == 0 || dim_y == 0 {
        return Err(CodecError::MalformedHeader(
            "NIfTI has zero X or Y dimension".to_string(),
        ));
    }
    let width = u32::try_from(dim_x).map_err(|_| CodecError::OutOfBounds)?;
    let height = u32::try_from(dim_y).map_err(|_| CodecError::OutOfBounds)?;

    let total_planes = dim_z
        .checked_mul(dim_t)
        .and_then(|v| v.checked_mul(dim_c))
        .ok_or(CodecError::OutOfBounds)?;
    if total_planes == 0 || total_planes > MAX_PLANES {
        return Err(CodecError::OutOfBounds);
    }

    let (bytes_per_voxel, spp, native_pixel_type, effective_bit_depth): (
        usize,
        u16,
        PixelType,
        u8,
    ) = match hdr.datatype {
        NIFTI_DT_UINT8 => (1, 1, PixelType::U8, 8),
        NIFTI_DT_INT8 => (1, 1, PixelType::I16, 8),
        NIFTI_DT_INT16 => (2, 1, PixelType::I16, 16),
        NIFTI_DT_UINT16 => (2, 1, PixelType::U16, 16),
        NIFTI_DT_INT32 => (4, 1, PixelType::F32, 32),
        NIFTI_DT_UINT32 => (4, 1, PixelType::F32, 32),
        NIFTI_DT_FLOAT32 => (4, 1, PixelType::F32, 32),
        NIFTI_DT_FLOAT64 => (8, 1, PixelType::F64, 64),
        NIFTI_DT_RGB24 => {
            if dim_c > 1 {
                return Err(CodecError::UnsupportedFormat(format!(
                    "NIfTI RGB24 with 5th dimension dim[5]={dim_c} > 1 is unsupported"
                )));
            }
            (3, 3, PixelType::U8, 8)
        }
        other => {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported NIfTI datatype code {other}"
            )))
        }
    };

    let apply_scaling = hdr.datatype != NIFTI_DT_RGB24
        && hdr.scl_slope.is_finite()
        && hdr.scl_inter.is_finite()
        && hdr.scl_slope != 0.0
        && ((hdr.scl_slope - 1.0).abs() > 1e-12 || hdr.scl_inter.abs() > 1e-12);

    let slice_voxels = dim_x.checked_mul(dim_y).ok_or(CodecError::OutOfBounds)?;
    let slice_raw_bytes = slice_voxels
        .checked_mul(bytes_per_voxel)
        .ok_or(CodecError::OutOfBounds)?;
    let total_raw_bytes = slice_raw_bytes
        .checked_mul(total_planes)
        .ok_or(CodecError::OutOfBounds)?;
    let out_bytes_per_voxel = if apply_scaling {
        4usize
    } else {
        match hdr.datatype {
            NIFTI_DT_UINT8 => 1,
            NIFTI_DT_RGB24 => 3,
            NIFTI_DT_INT8 | NIFTI_DT_INT16 | NIFTI_DT_UINT16 => 2,
            _ => 4,
        }
    };
    let total_out_bytes = slice_voxels
        .checked_mul(out_bytes_per_voxel)
        .and_then(|v| v.checked_mul(total_planes))
        .ok_or(CodecError::OutOfBounds)?;
    if total_out_bytes > MAX_DECODED_IMAGE_BYTES || total_raw_bytes > MAX_DECODED_IMAGE_BYTES * 2 {
        return Err(CodecError::OutOfBounds);
    }

    let data_end = hdr
        .vox_offset
        .checked_add(total_raw_bytes)
        .ok_or(CodecError::OutOfBounds)?;
    if hdr.vox_offset > raw.len() || data_end > raw.len() {
        return Err(CodecError::MalformedHeader(format!(
            "NIfTI voxel payload truncated: need bytes {}..{}, file has {} bytes",
            hdr.vox_offset,
            data_end,
            raw.len()
        )));
    }
    let voxel_data = &raw[hdr.vox_offset..data_end];
    let be = hdr.big_endian;

    let mut planes = Vec::with_capacity(total_planes);
    // NIfTI voxel order: X fastest, then Y, Z, T, C
    let mut plane_idx = 0usize;
    for c in 0..dim_c {
        for t in 0..dim_t {
            for z in 0..dim_z {
                let start = plane_idx * slice_raw_bytes;
                let slice_bytes = &voxel_data[start..start + slice_raw_bytes];
                plane_idx += 1;

                let pixels = decode_nifti_slice(
                    slice_bytes,
                    slice_voxels,
                    hdr.datatype,
                    be,
                    apply_scaling,
                    hdr.scl_slope,
                    hdr.scl_inter,
                )?;
                let (plane_source_type, plane_bits) = if apply_scaling {
                    (PixelType::F32, 32u8)
                } else {
                    (native_pixel_type, effective_bit_depth)
                };

                planes.push(ImagePlane {
                    c,
                    z,
                    t,
                    width,
                    height,
                    samples_per_pixel: spp,
                    source_pixel_type: plane_source_type,
                    effective_bit_depth: plane_bits,
                    pixels,
                    label: Some(if dim_t > 1 {
                        format!("Z{} T{}", z + 1, t + 1)
                    } else if dim_z > 1 {
                        format!("Slice {}", z + 1)
                    } else {
                        "Gray".to_string()
                    }),
                });
            }
        }
    }

    // Physical calibration: NIfTI spatial units -> µm
    let spatial_code = hdr.xyzt_units & 0x07;
    // An undeclared unit (code 0 or reserved) leaves the calibration unset rather than assuming mm.
    let (spatial_scale_to_um, spatial_unit_name) = match spatial_code {
        1 => (Some(1_000_000.0), "meter"),
        2 => (Some(1_000.0), "mm"),
        3 => (Some(1.0), "um"),
        _ => (None, "unknown"),
    };
    let pos_dim = |v: f64| -> Option<f64> {
        spatial_scale_to_um
            .filter(|_| v.is_finite() && v > 0.0)
            .map(|scale| v * scale)
    };
    let size_x_um = pos_dim(hdr.pixdim[1]);
    let size_y_um = pos_dim(hdr.pixdim[2]);
    let size_z_um = if dim_z > 1 || ndim >= 3 {
        pos_dim(hdr.pixdim[3])
    } else {
        None
    };

    let temporal_code = hdr.xyzt_units & 0x38;
    let time_increment_s = if dim_t > 1 && hdr.pixdim[4].is_finite() && hdr.pixdim[4] > 0.0 {
        match temporal_code {
            8 => Some(hdr.pixdim[4]),
            16 => Some(hdr.pixdim[4] * 1e-3),
            24 => Some(hdr.pixdim[4] * 1e-6),
            32 => Some(1.0 / hdr.pixdim[4]),
            // 0 = undeclared; 40 = PPM, 48 = RADS (spectral/angular, not time)
            _ => None,
        }
    } else {
        None
    };

    let has_cal = size_x_um.is_some() || size_y_um.is_some() || size_z_um.is_some();
    let calibration = PhysicalCalibration {
        size_x: size_x_um,
        size_y: size_y_um,
        size_z: size_z_um,
        unit: if has_cal {
            "µm".to_string()
        } else {
            "px".to_string()
        },
        time_increment_s,
        source: if has_cal {
            format!("nifti{}_pixdim", hdr.version)
        } else {
            "uncalibrated".to_string()
        },
    };

    let size_c_total = if spp == 3 { 3 } else { dim_c };
    let channels: Vec<ChannelMeta> = (0..size_c_total)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("NIfTI:Channel:{i}"),
            name: match (size_c_total, i) {
                (1, 0) => "Intensity".to_string(),
                (3, 0) if spp == 3 => "Red".to_string(),
                (3, 1) if spp == 3 => "Green".to_string(),
                (3, 2) if spp == 3 => "Blue".to_string(),
                _ => format!("Channel {i}"),
            },
            color_hex: match (size_c_total, i) {
                (3, 0) if spp == 3 => Some("#FF0000".to_string()),
                (3, 1) if spp == 3 => Some("#00FF00".to_string()),
                (3, 2) if spp == 3 => Some("#0000FF".to_string()),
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
    metadata.insert(
        "pixelogy.regulatory_notice".to_string(),
        RUO_NOTICE.to_string(),
    );
    metadata.insert("nifti.research_use_only".to_string(), "true".to_string());
    metadata.insert("nifti.version".to_string(), hdr.version.to_string());
    metadata.insert("nifti.gzipped".to_string(), is_gzipped.to_string());
    metadata.insert(
        "nifti.endianness".to_string(),
        if hdr.big_endian { "big" } else { "little" }.to_string(),
    );
    metadata.insert("nifti.datatype".to_string(), hdr.datatype.to_string());
    metadata.insert("nifti.bitpix".to_string(), hdr.bitpix.to_string());
    metadata.insert("nifti.ndim".to_string(), ndim.to_string());
    metadata.insert("nifti.scl_slope".to_string(), format!("{}", hdr.scl_slope));
    metadata.insert("nifti.scl_inter".to_string(), format!("{}", hdr.scl_inter));
    metadata.insert(
        "nifti.spatial_units".to_string(),
        spatial_unit_name.to_string(),
    );
    // Keep the header's bare numbers when their unit is undeclared, so the user can calibrate.
    let mut keep_raw_spacing = |axis: &str, v: f64| {
        if v.is_finite() && v > 0.0 {
            metadata.insert(format!("nifti.raw_pixdim_{axis}"), v.to_string());
        }
    };
    if spatial_scale_to_um.is_none() {
        keep_raw_spacing("x", hdr.pixdim[1]);
        keep_raw_spacing("y", hdr.pixdim[2]);
        if ndim >= 3 {
            keep_raw_spacing("z", hdr.pixdim[3]);
        }
    }
    if temporal_code == 0 && dim_t > 1 {
        keep_raw_spacing("t", hdr.pixdim[4]);
        metadata.insert("nifti.temporal_units".to_string(), "unknown".to_string());
    }
    metadata.insert("nifti.qform_code".to_string(), hdr.qform_code.to_string());
    metadata.insert("nifti.sform_code".to_string(), hdr.sform_code.to_string());
    if !hdr.descrip.is_empty() {
        metadata.insert("nifti.descrip".to_string(), hdr.descrip);
    }
    if hdr.datatype == NIFTI_DT_FLOAT64 {
        metadata.insert("nifti.f64_downcast_to_f32".to_string(), "true".to_string());
    }

    let linearization_applied = if apply_scaling {
        Some(format!(
            "nifti_slope_intercept(slope={}, inter={})",
            hdr.scl_slope, hdr.scl_inter
        ))
    } else {
        None
    };

    let final_pixel_type = if apply_scaling {
        PixelType::F32
    } else {
        native_pixel_type
    };
    let final_bit_depth = if apply_scaling {
        32
    } else {
        effective_bit_depth
    };

    Ok(DecodedImage {
        format: DetectedFormat::Nifti,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: dim_z,
        size_c: size_c_total,
        size_t: dim_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: final_pixel_type,
        effective_bit_depth: final_bit_depth,
        calibration,
        channels,
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied,
        metadata,
        embedded_rois: Vec::new(),
    })
}

fn decode_nifti_slice(
    slice_bytes: &[u8],
    voxel_count: usize,
    datatype: i16,
    be: bool,
    apply_scaling: bool,
    slope: f64,
    inter: f64,
) -> Result<PixelBuffer, CodecError> {
    if apply_scaling {
        let mut out = Vec::with_capacity(voxel_count);
        match datatype {
            NIFTI_DT_UINT8 => {
                for &b in slice_bytes {
                    out.push((f64::from(b) * slope + inter) as f32);
                }
            }
            NIFTI_DT_INT8 => {
                for &b in slice_bytes {
                    out.push((f64::from(b as i8) * slope + inter) as f32);
                }
            }
            NIFTI_DT_INT16 => {
                for c in slice_bytes.chunks_exact(2) {
                    let v = if be {
                        i16::from_be_bytes([c[0], c[1]])
                    } else {
                        i16::from_le_bytes([c[0], c[1]])
                    };
                    out.push((f64::from(v) * slope + inter) as f32);
                }
            }
            NIFTI_DT_UINT16 => {
                for c in slice_bytes.chunks_exact(2) {
                    let v = if be {
                        u16::from_be_bytes([c[0], c[1]])
                    } else {
                        u16::from_le_bytes([c[0], c[1]])
                    };
                    out.push((f64::from(v) * slope + inter) as f32);
                }
            }
            NIFTI_DT_INT32 => {
                for c in slice_bytes.chunks_exact(4) {
                    let v = if be {
                        i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    };
                    out.push((f64::from(v) * slope + inter) as f32);
                }
            }
            NIFTI_DT_UINT32 => {
                for c in slice_bytes.chunks_exact(4) {
                    let v = if be {
                        u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    };
                    out.push((f64::from(v) * slope + inter) as f32);
                }
            }
            NIFTI_DT_FLOAT32 => {
                for c in slice_bytes.chunks_exact(4) {
                    let v = if be {
                        f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                    } else {
                        f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                    };
                    out.push((f64::from(v) * slope + inter) as f32);
                }
            }
            NIFTI_DT_FLOAT64 => {
                for c in slice_bytes.chunks_exact(8) {
                    let v = if be {
                        f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    } else {
                        f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                    };
                    out.push((v * slope + inter) as f32);
                }
            }
            other => {
                return Err(CodecError::UnsupportedFormat(format!(
                    "Unsupported NIfTI datatype {other}"
                )))
            }
        }
        return Ok(PixelBuffer::F32(out));
    }

    match datatype {
        NIFTI_DT_UINT8 | NIFTI_DT_RGB24 => Ok(PixelBuffer::U8(slice_bytes.to_vec())),
        NIFTI_DT_INT8 => Ok(PixelBuffer::I16(
            slice_bytes.iter().map(|&b| i16::from(b as i8)).collect(),
        )),
        NIFTI_DT_INT16 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(2) {
                out.push(if be {
                    i16::from_be_bytes([c[0], c[1]])
                } else {
                    i16::from_le_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::I16(out))
        }
        NIFTI_DT_UINT16 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(2) {
                out.push(if be {
                    u16::from_be_bytes([c[0], c[1]])
                } else {
                    u16::from_le_bytes([c[0], c[1]])
                });
            }
            Ok(PixelBuffer::U16(out))
        }
        NIFTI_DT_INT32 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(4) {
                let v = if be {
                    i32::from_be_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    i32::from_le_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        NIFTI_DT_UINT32 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(4) {
                let v = if be {
                    u32::from_be_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    u32::from_le_bytes([c[0], c[1], c[2], c[3]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        NIFTI_DT_FLOAT32 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(4) {
                out.push(if be {
                    f32::from_be_bytes([c[0], c[1], c[2], c[3]])
                } else {
                    f32::from_le_bytes([c[0], c[1], c[2], c[3]])
                });
            }
            Ok(PixelBuffer::F32(out))
        }
        NIFTI_DT_FLOAT64 => {
            let mut out = Vec::with_capacity(voxel_count);
            for c in slice_bytes.chunks_exact(8) {
                let v = if be {
                    f64::from_be_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                } else {
                    f64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]])
                };
                out.push(v as f32);
            }
            Ok(PixelBuffer::F32(out))
        }
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported NIfTI datatype {other}"
        ))),
    }
}
