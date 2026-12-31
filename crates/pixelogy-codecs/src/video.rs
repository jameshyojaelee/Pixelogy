//! Clean-room, MIT-licensed, `#![forbid(unsafe_code)]` pure-Rust RIFF/AVI (`.avi`)
//! video-stack frame decoder.
//!
//! Decodes uncompressed RGB/grayscale (`BI_RGB` / `DIB ` / `Y800` / `Y8  ` / `GREY`)
//! and Motion-JPEG (`MJPG` via `zune-jpeg`) AVI streams into a multi-timepoint `(T)`
//! `DecodedImage` with FPS and `time_increment_s` calibration metadata.

use crate::error::CodecError;
use crate::tiff_io::{MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use std::collections::BTreeMap;
use std::io::Cursor;

const AVI_MAX_CHUNKS: usize = 2_000_000;

/// Returns `true` if `bytes` begins with a RIFF/AVI container signature (`RIFF....AVI `).
pub fn is_avi_magic(bytes: &[u8]) -> bool {
    bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI "
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum AviPixelCodec {
    UncompressedRgbOrGray,
    UncompressedY800,
    Mjpeg,
}

#[derive(Debug, Default)]
struct AviHeaderInfo {
    avih_microsec_per_frame: u32,
    avih_width: u32,
    avih_height: u32,
    video_stream_index: Option<usize>,
    strh_handler: [u8; 4],
    strh_scale: u32,
    strh_rate: u32,
    bi_width: i32,
    bi_height: i32,
    bi_bit_count: u16,
    bi_compression: [u8; 4],
    palette_rgb: Vec<[u8; 3]>,
}

fn read_u16_le(bytes: &[u8], off: usize) -> Result<u16, CodecError> {
    let end = off.checked_add(2).ok_or(CodecError::OutOfBounds)?;
    let s = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

fn read_u32_le(bytes: &[u8], off: usize) -> Result<u32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let s = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn read_i32_le(bytes: &[u8], off: usize) -> Result<i32, CodecError> {
    let end = off.checked_add(4).ok_or(CodecError::OutOfBounds)?;
    let s = bytes.get(off..end).ok_or(CodecError::OutOfBounds)?;
    Ok(i32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

fn parse_strl_list(
    data: &[u8],
    stream_idx: usize,
    info: &mut AviHeaderInfo,
) -> Result<(), CodecError> {
    let mut pos = 0usize;
    let mut is_video = false;
    let mut local_handler = [0u8; 4];
    let mut local_scale = 0u32;
    let mut local_rate = 0u32;

    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > data.len() {
            break;
        }
        let id = &data[pos..pos + 4];
        let size =
            usize::try_from(read_u32_le(data, pos + 4)?).map_err(|_| CodecError::OutOfBounds)?;
        pos = hdr_end;
        let end = pos.checked_add(size).ok_or(CodecError::OutOfBounds)?;
        if end > data.len() {
            return Err(CodecError::MalformedHeader(
                "Truncated chunk inside AVI strl list".to_string(),
            ));
        }
        let payload = &data[pos..end];
        pos = end.checked_add(size & 1).ok_or(CodecError::OutOfBounds)?;

        if id == b"strh" && payload.len() >= 36 {
            if &payload[0..4] == b"vids" {
                is_video = true;
                local_handler.copy_from_slice(&payload[4..8]);
                local_scale = read_u32_le(payload, 20)?;
                local_rate = read_u32_le(payload, 24)?;
            }
        } else if id == b"strf"
            && is_video
            && info.video_stream_index.is_none()
            && payload.len() >= 40
        {
            let bi_size =
                usize::try_from(read_u32_le(payload, 0)?).map_err(|_| CodecError::OutOfBounds)?;
            info.video_stream_index = Some(stream_idx);
            info.strh_handler = local_handler;
            info.strh_scale = local_scale;
            info.strh_rate = local_rate;
            info.bi_width = read_i32_le(payload, 4)?;
            info.bi_height = read_i32_le(payload, 8)?;
            info.bi_bit_count = read_u16_le(payload, 14)?;
            info.bi_compression.copy_from_slice(&payload[16..20]);

            // Parse optional RGBQUAD palette for 8-bit BI_RGB streams
            if info.bi_bit_count == 8 && bi_size >= 40 && bi_size < payload.len() {
                let pal_bytes = &payload[bi_size..];
                for quad in pal_bytes.chunks_exact(4).take(256) {
                    info.palette_rgb.push([quad[2], quad[1], quad[0]]);
                }
            }
        }
    }

    if is_video && info.video_stream_index.is_none() {
        info.video_stream_index = Some(stream_idx);
        info.strh_handler = local_handler;
        info.strh_scale = local_scale;
        info.strh_rate = local_rate;
    }
    Ok(())
}

fn parse_hdrl_list(data: &[u8], info: &mut AviHeaderInfo) -> Result<(), CodecError> {
    let mut pos = 0usize;
    let mut stream_idx = 0usize;
    let mut guard = 0usize;

    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > data.len() {
            break;
        }
        guard += 1;
        if guard > AVI_MAX_CHUNKS {
            return Err(CodecError::MalformedHeader(
                "AVI hdrl chunk limit exceeded".to_string(),
            ));
        }
        let id = &data[pos..pos + 4];
        let size =
            usize::try_from(read_u32_le(data, pos + 4)?).map_err(|_| CodecError::OutOfBounds)?;
        pos = hdr_end;
        let end = pos.checked_add(size).ok_or(CodecError::OutOfBounds)?;
        if end > data.len() {
            return Err(CodecError::MalformedHeader(
                "Truncated chunk inside AVI hdrl list".to_string(),
            ));
        }
        let payload = &data[pos..end];
        pos = end.checked_add(size & 1).ok_or(CodecError::OutOfBounds)?;

        if id == b"avih" && payload.len() >= 40 {
            info.avih_microsec_per_frame = read_u32_le(payload, 0)?;
            info.avih_width = read_u32_le(payload, 32)?;
            info.avih_height = read_u32_le(payload, 36)?;
        } else if id == b"LIST" && payload.len() >= 4 && &payload[0..4] == b"strl" {
            parse_strl_list(&payload[4..], stream_idx, info)?;
            stream_idx = stream_idx.checked_add(1).ok_or(CodecError::OutOfBounds)?;
        }
    }
    Ok(())
}

fn is_video_chunk_for_stream(id: &[u8], target_stream: usize) -> bool {
    if id.len() != 4 || !id[0].is_ascii_digit() || !id[1].is_ascii_digit() {
        return false;
    }
    let idx = usize::from(id[0] - b'0') * 10 + usize::from(id[1] - b'0');
    if idx != target_stream {
        return false;
    }
    let kind = [id[2].to_ascii_lowercase(), id[3].to_ascii_lowercase()];
    kind == *b"db" || kind == *b"dc"
}

fn collect_movi_frames<'a>(
    data: &'a [u8],
    target_stream: usize,
    frames: &mut Vec<&'a [u8]>,
    depth: usize,
) -> Result<(), CodecError> {
    if depth > 4 {
        return Err(CodecError::MalformedHeader(
            "AVI movi LIST nesting too deep".to_string(),
        ));
    }
    let mut pos = 0usize;
    let mut guard = 0usize;
    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > data.len() {
            break;
        }
        guard += 1;
        if guard > AVI_MAX_CHUNKS {
            return Err(CodecError::MalformedHeader(
                "AVI movi chunk limit exceeded".to_string(),
            ));
        }
        let id = &data[pos..pos + 4];
        let size =
            usize::try_from(read_u32_le(data, pos + 4)?).map_err(|_| CodecError::OutOfBounds)?;
        pos = hdr_end;
        let end = pos.checked_add(size).ok_or(CodecError::OutOfBounds)?;
        if end > data.len() {
            return Err(CodecError::MalformedHeader(
                "Truncated video frame chunk inside AVI movi list".to_string(),
            ));
        }
        let payload = &data[pos..end];
        pos = end.checked_add(size & 1).ok_or(CodecError::OutOfBounds)?;

        if id == b"LIST" && payload.len() >= 4 && &payload[0..4] == b"rec " {
            collect_movi_frames(&payload[4..], target_stream, frames, depth + 1)?;
        } else if is_video_chunk_for_stream(id, target_stream) && !payload.is_empty() {
            if frames.len() >= MAX_PLANES {
                return Err(CodecError::OutOfBounds);
            }
            frames.push(payload);
        }
    }
    Ok(())
}

fn fourcc_ascii_upper(cc: [u8; 4]) -> [u8; 4] {
    [
        cc[0].to_ascii_uppercase(),
        cc[1].to_ascii_uppercase(),
        cc[2].to_ascii_uppercase(),
        cc[3].to_ascii_uppercase(),
    ]
}

fn fourcc_label(cc: [u8; 4]) -> String {
    if cc == [0, 0, 0, 0] {
        return "BI_RGB".to_string();
    }
    cc.iter()
        .map(|&b| {
            if b.is_ascii_graphic() || b == b' ' {
                b as char
            } else {
                '.'
            }
        })
        .collect::<String>()
        .trim()
        .to_string()
}

fn resolve_avi_codec(info: &AviHeaderInfo) -> Result<(AviPixelCodec, String), CodecError> {
    let comp = fourcc_ascii_upper(info.bi_compression);
    let handler = fourcc_ascii_upper(info.strh_handler);

    if comp == *b"MJPG" || handler == *b"MJPG" {
        return Ok((AviPixelCodec::Mjpeg, "MJPG".to_string()));
    }
    if matches!(&comp, b"Y800" | b"Y8  " | b"GREY")
        || matches!(&handler, b"Y800" | b"Y8  " | b"GREY")
    {
        return Ok((
            AviPixelCodec::UncompressedY800,
            if comp != [0, 0, 0, 0] {
                fourcc_label(info.bi_compression)
            } else {
                fourcc_label(info.strh_handler)
            },
        ));
    }
    if comp == [0, 0, 0, 0] || comp == *b"DIB " || (handler == *b"DIB " && comp == [0, 0, 0, 0]) {
        return Ok((
            AviPixelCodec::UncompressedRgbOrGray,
            if comp == *b"DIB " || handler == *b"DIB " {
                "DIB".to_string()
            } else {
                "BI_RGB".to_string()
            },
        ));
    }

    Err(CodecError::UnsupportedFormat(format!(
        "Unsupported AVI video codec FourCC '{}' (handler '{}'); supported: BI_RGB/DIB, Y800/GREY, MJPG",
        fourcc_label(info.bi_compression),
        fourcc_label(info.strh_handler)
    )))
}

fn decode_avi_uncompressed_frame(
    frame: &[u8],
    width: usize,
    height: usize,
    bit_count: u16,
    bottom_up: bool,
    palette: &[[u8; 3]],
    is_y800: bool,
) -> Result<(u16, Vec<u8>), CodecError> {
    let pixel_count = width.checked_mul(height).ok_or(CodecError::OutOfBounds)?;

    match bit_count {
        8 => {
            let padded_stride = width.checked_add(3).ok_or(CodecError::OutOfBounds)? & !3;
            let row_stride = if is_y800 && frame.len() == pixel_count {
                width
            } else if frame.len()
                >= padded_stride
                    .checked_mul(height)
                    .ok_or(CodecError::OutOfBounds)?
            {
                padded_stride
            } else if frame.len() >= pixel_count {
                width
            } else {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 8-bit AVI frame: got {} bytes, need at least {}",
                    frame.len(),
                    pixel_count
                )));
            };

            let palette_is_color = !is_y800
                && !palette.is_empty()
                && palette.iter().any(|p| p[0] != p[1] || p[1] != p[2]);
            let flip = bottom_up && !is_y800;

            if palette_is_color {
                let out_len = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
                if out_len > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut out = Vec::with_capacity(out_len);
                for y in 0..height {
                    let src_y = if flip { height - 1 - y } else { y };
                    let row = &frame[src_y * row_stride..src_y * row_stride + width];
                    for &idx in row {
                        let rgb = palette
                            .get(usize::from(idx))
                            .copied()
                            .unwrap_or([idx, idx, idx]);
                        out.extend_from_slice(&rgb);
                    }
                }
                Ok((3, out))
            } else {
                if pixel_count > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut out = Vec::with_capacity(pixel_count);
                let use_palette = !is_y800 && !palette.is_empty();
                for y in 0..height {
                    let src_y = if flip { height - 1 - y } else { y };
                    let row = &frame[src_y * row_stride..src_y * row_stride + width];
                    if use_palette {
                        for &idx in row {
                            let val = palette.get(usize::from(idx)).map(|p| p[0]).unwrap_or(idx);
                            out.push(val);
                        }
                    } else {
                        out.extend_from_slice(row);
                    }
                }
                Ok((1, out))
            }
        }
        24 => {
            let row_bytes = width.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            let padded_stride = row_bytes.checked_add(3).ok_or(CodecError::OutOfBounds)? & !3;
            let padded_required = padded_stride
                .checked_mul(height)
                .ok_or(CodecError::OutOfBounds)?;
            let tight_required = row_bytes
                .checked_mul(height)
                .ok_or(CodecError::OutOfBounds)?;
            let row_stride = if frame.len() >= padded_required {
                padded_stride
            } else if frame.len() >= tight_required {
                row_bytes
            } else {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 24-bit AVI frame: got {} bytes, need {}",
                    frame.len(),
                    padded_required
                )));
            };
            let out_len = tight_required;
            if out_len > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(out_len);
            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let row = &frame[src_y * row_stride..src_y * row_stride + row_bytes];
                for px in row.chunks_exact(3) {
                    // Windows DIB 24-bit stores B, G, R
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
            Ok((3, out))
        }
        32 => {
            let row_bytes = width.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            let required = row_bytes
                .checked_mul(height)
                .ok_or(CodecError::OutOfBounds)?;
            if frame.len() < required {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 32-bit AVI frame: got {} bytes, need {}",
                    frame.len(),
                    required
                )));
            }
            let out_len = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            if out_len > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(out_len);
            for y in 0..height {
                let src_y = if bottom_up { height - 1 - y } else { y };
                let row = &frame[src_y * row_bytes..src_y * row_bytes + row_bytes];
                for px in row.chunks_exact(4) {
                    // BGRA -> RGB (alpha stripped)
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
            Ok((3, out))
        }
        other => Err(CodecError::UnsupportedFormat(format!(
            "Unsupported uncompressed AVI bit depth {other} (expected 8, 24, or 32)"
        ))),
    }
}

fn decode_avi_mjpeg_frame(
    frame: &[u8],
    force_luma: bool,
) -> Result<(u32, u32, u16, Vec<u8>), CodecError> {
    let probe_options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .set_max_width(65_536)
        .set_max_height(65_536);
    let mut probe = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(frame), probe_options);
    probe
        .decode_headers()
        .map_err(|e| CodecError::MalformedHeader(format!("AVI MJPEG header error: {e}")))?;

    let (w, h) = probe
        .dimensions()
        .ok_or_else(|| CodecError::MalformedHeader("AVI MJPEG missing dimensions".to_string()))?;
    let width = u32::try_from(w).map_err(|_| CodecError::OutOfBounds)?;
    let height = u32::try_from(h).map_err(|_| CodecError::OutOfBounds)?;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "AVI MJPEG frame has zero width or height".to_string(),
        ));
    }

    let is_luma = force_luma
        || probe.input_colorspace() == Some(zune_jpeg::zune_core::colorspace::ColorSpace::Luma);
    let spp: u16 = if is_luma { 1 } else { 3 };
    let expected = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(usize::from(spp)))
        .ok_or(CodecError::OutOfBounds)?;
    if expected > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let out_cs = if is_luma {
        zune_jpeg::zune_core::colorspace::ColorSpace::Luma
    } else {
        zune_jpeg::zune_core::colorspace::ColorSpace::RGB
    };
    let options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .jpeg_set_out_colorspace(out_cs)
        .set_max_width(65_536)
        .set_max_height(65_536);

    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(frame), options);
    let raw = decoder
        .decode()
        .map_err(|e| CodecError::MalformedHeader(format!("AVI MJPEG decode failed: {e}")))?;
    if raw.len() < expected {
        return Err(CodecError::OutOfBounds);
    }
    Ok((width, height, spp, raw[..expected].to_vec()))
}

fn avi_channels(spp: usize) -> Vec<ChannelMeta> {
    (0..spp)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("AVI:Channel:{i}"),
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
        .collect()
}

/// Decode a RIFF/AVI (`.avi`) video container into a multi-timepoint `(T)` `DecodedImage`.
pub fn decode_avi(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if !is_avi_magic(bytes) {
        return Err(CodecError::InvalidMagic);
    }

    let riff_size = usize::try_from(read_u32_le(bytes, 4)?).map_err(|_| CodecError::OutOfBounds)?;
    let container_end = riff_size
        .checked_add(8)
        .map(|end| end.min(bytes.len()))
        .unwrap_or(bytes.len());
    if container_end < 12 {
        return Err(CodecError::MalformedHeader(
            "Truncated RIFF/AVI container".to_string(),
        ));
    }

    let mut header = AviHeaderInfo::default();
    let mut movi_slices: Vec<&[u8]> = Vec::new();

    let mut pos = 12usize;
    let mut guard = 0usize;
    while let Some(hdr_end) = pos.checked_add(8) {
        if hdr_end > container_end {
            break;
        }
        guard += 1;
        if guard > AVI_MAX_CHUNKS {
            return Err(CodecError::MalformedHeader(
                "AVI top-level chunk limit exceeded".to_string(),
            ));
        }
        let id = &bytes[pos..pos + 4];
        let size =
            usize::try_from(read_u32_le(bytes, pos + 4)?).map_err(|_| CodecError::OutOfBounds)?;
        pos = hdr_end;
        let end = pos.checked_add(size).ok_or(CodecError::OutOfBounds)?;
        if end > container_end {
            return Err(CodecError::MalformedHeader(
                "Truncated top-level AVI chunk".to_string(),
            ));
        }
        let payload = &bytes[pos..end];
        pos = end.checked_add(size & 1).ok_or(CodecError::OutOfBounds)?;

        if id == b"LIST" && payload.len() >= 4 {
            match &payload[0..4] {
                b"hdrl" => parse_hdrl_list(&payload[4..], &mut header)?,
                b"movi" => movi_slices.push(&payload[4..]),
                _ => {}
            }
        }
    }

    let video_stream_idx = header.video_stream_index.ok_or_else(|| {
        CodecError::MalformedHeader("AVI container has no video ('vids') stream".to_string())
    })?;
    let (codec, codec_fourcc) = resolve_avi_codec(&header)?;

    let mut raw_frames = Vec::new();
    for movi in movi_slices {
        collect_movi_frames(movi, video_stream_idx, &mut raw_frames, 0)?;
    }
    if raw_frames.is_empty() {
        return Err(CodecError::MalformedHeader(
            "AVI video stream contains zero frames".to_string(),
        ));
    }

    let header_width = if header.bi_width > 0 {
        u32::try_from(header.bi_width).map_err(|_| CodecError::OutOfBounds)?
    } else {
        header.avih_width
    };
    let header_height = if header.bi_height != 0 {
        header.bi_height.unsigned_abs()
    } else {
        header.avih_height
    };
    let bottom_up = header.bi_height > 0;
    let bit_count = if header.bi_bit_count > 0 {
        header.bi_bit_count
    } else if codec == AviPixelCodec::UncompressedY800 {
        8
    } else {
        24
    };

    let total_frames = raw_frames.len();
    let mut planes = Vec::with_capacity(total_frames);
    let mut final_width = header_width;
    let mut final_height = header_height;
    let mut final_spp: Option<u16> = None;
    let mut cumulative_bytes = 0usize;
    let mut collapse_monochrome_mjpeg = false;

    for (t, raw_frame) in raw_frames.into_iter().enumerate() {
        let (fw, fh, mut spp, mut pixels_u8) = match codec {
            AviPixelCodec::Mjpeg => decode_avi_mjpeg_frame(raw_frame, collapse_monochrome_mjpeg)?,
            AviPixelCodec::UncompressedRgbOrGray | AviPixelCodec::UncompressedY800 => {
                if header_width == 0 || header_height == 0 {
                    return Err(CodecError::MalformedHeader(
                        "AVI missing valid width/height in header".to_string(),
                    ));
                }
                let (spp, data) = decode_avi_uncompressed_frame(
                    raw_frame,
                    header_width as usize,
                    header_height as usize,
                    bit_count,
                    bottom_up,
                    &header.palette_rgb,
                    codec == AviPixelCodec::UncompressedY800,
                )?;
                (header_width, header_height, spp, data)
            }
        };

        // Widefield microscopy MJPEG streams frequently encode monochrome grayscale frames as
        // 3-channel YCbCr with flat neutral chroma (R == G == B). When the full RGB stack would
        // exceed MAX_DECODED_IMAGE_BYTES but the lossless 1-channel luma stack fits within budget,
        // collapse to 1-channel grayscale cleanly instead of tripping OutOfBounds.
        if t == 0 && codec == AviPixelCodec::Mjpeg && spp == 3 {
            let projected_rgb = (fw as usize)
                .checked_mul(fh as usize)
                .and_then(|px| px.checked_mul(3))
                .and_then(|b| b.checked_mul(total_frames));
            let projected_luma = (fw as usize)
                .checked_mul(fh as usize)
                .and_then(|b| b.checked_mul(total_frames));
            let exceeds_rgb = projected_rgb.is_none_or(|b| b > MAX_DECODED_IMAGE_BYTES);
            let fits_luma = projected_luma.is_some_and(|b| b <= MAX_DECODED_IMAGE_BYTES);
            if exceeds_rgb
                && fits_luma
                && pixels_u8
                    .chunks_exact(3)
                    .all(|px| px[0] == px[1] && px[1] == px[2])
            {
                pixels_u8 = pixels_u8.chunks_exact(3).map(|px| px[0]).collect();
                spp = 1;
                collapse_monochrome_mjpeg = true;
            }
        }

        if final_width == 0 || final_height == 0 {
            final_width = fw;
            final_height = fh;
        } else if fw != final_width || fh != final_height {
            return Err(CodecError::MalformedHeader(format!(
                "AVI frame {t} dimensions {fw}x{fh} do not match stream {final_width}x{final_height}"
            )));
        }
        if let Some(prev_spp) = final_spp {
            if prev_spp != spp {
                return Err(CodecError::MalformedHeader(format!(
                    "AVI frame {t} channel count {spp} does not match stream {prev_spp}"
                )));
            }
        } else {
            final_spp = Some(spp);
        }

        cumulative_bytes = cumulative_bytes
            .checked_add(pixels_u8.len())
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }

        planes.push(ImagePlane {
            c: 0,
            z: 0,
            t,
            width: final_width,
            height: final_height,
            samples_per_pixel: spp,
            source_pixel_type: PixelType::U8,
            effective_bit_depth: 8,
            pixels: PixelBuffer::U8(pixels_u8),
            label: Some(format!("Frame {}", t + 1)),
        });
    }

    let spp = final_spp.unwrap_or(3);
    let spp_usize = usize::from(spp);
    let size_t = planes.len();

    // Compute FPS & time_increment_s from strh (preferred) or avih
    let fps: Option<f64> = if header.strh_scale > 0 && header.strh_rate > 0 {
        Some(f64::from(header.strh_rate) / f64::from(header.strh_scale))
    } else if header.avih_microsec_per_frame > 0 {
        Some(1_000_000.0 / f64::from(header.avih_microsec_per_frame))
    } else {
        None
    }
    .filter(|f| f.is_finite() && *f > 0.0);

    let time_increment_s = fps.map(|f| 1.0 / f);

    let mut metadata = BTreeMap::new();
    metadata.insert("avi.codec_fourcc".to_string(), codec_fourcc);
    metadata.insert("avi.frame_count".to_string(), size_t.to_string());
    metadata.insert("avi.bit_count".to_string(), bit_count.to_string());
    if collapse_monochrome_mjpeg {
        metadata.insert(
            "avi.monochrome_luma_collapsed".to_string(),
            "true".to_string(),
        );
    }
    if let Some(f) = fps {
        metadata.insert("avi.fps".to_string(), format!("{f:.6}"));
    }
    if let Some(dt) = time_increment_s {
        metadata.insert("avi.time_increment_s".to_string(), format!("{dt:.9}"));
    }

    Ok(DecodedImage {
        format: DetectedFormat::Avi,
        name: name.to_string(),
        size_x: final_width,
        size_y: final_height,
        size_z: 1,
        size_c: spp_usize,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            size_x: None,
            size_y: None,
            size_z: None,
            unit: "px".to_string(),
            time_increment_s,
            source: if time_increment_s.is_some() {
                "avi_frame_rate".to_string()
            } else {
                "uncalibrated".to_string()
            },
        },
        channels: avi_channels(spp_usize),
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
