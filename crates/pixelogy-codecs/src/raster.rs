//! Pure-Rust, zero-GPL, `#![forbid(unsafe_code)]` wet-lab raster codecs:
//! PNG (8/16-bit grayscale & RGB/RGBA + `pHYs` calibration), JPEG (grayscale & RGB via `zune-jpeg`),
//! and GIF (single- and multi-frame grayscale/RGB via `gif`).

use crate::error::CodecError;
use crate::tiff_io::{MAX_DECODED_IMAGE_BYTES, MAX_PLANES};
use crate::types::{
    ChannelMeta, DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer,
    PixelType,
};
use std::collections::BTreeMap;
use std::io::Cursor;

fn standard_channels(spp: usize, prefix: &str) -> Vec<ChannelMeta> {
    (0..spp)
        .map(|i| ChannelMeta {
            index: i,
            id: format!("{prefix}:Channel:{i}"),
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

/// Decode a PNG image (8-bit or 16-bit grayscale/indexed/RGB/RGBA), preserving 16-bit precision
/// and reading optional `pHYs` metric calibration chunks.
pub fn decode_png(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    decode_png_with_alpha(bytes, name, None)
}

pub(crate) fn decode_png_with_alpha(
    bytes: &[u8],
    name: &str,
    display_alpha: Option<&mut Vec<u8>>,
) -> Result<DecodedImage, CodecError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Expand palette/sub-byte pixels while preserving 16-bit depth faithfully
    decoder.set_transformations(png::Transformations::EXPAND);
    let mut reader = decoder
        .read_info()
        .map_err(|e| CodecError::MalformedHeader(format!("PNG header error: {e}")))?;

    let info = reader.info();
    let width = info.width;
    let height = info.height;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "PNG has zero width or height".to_string(),
        ));
    }

    let pixel_dims = info.pixel_dims;
    let raw_output_size = reader.output_buffer_size().ok_or(CodecError::OutOfBounds)?;
    if raw_output_size > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut raw = vec![0u8; raw_output_size];
    let frame_info = reader
        .next_frame(&mut raw)
        .map_err(|e| CodecError::MalformedHeader(format!("PNG decode failed: {e}")))?;
    let data = &raw[..frame_info.buffer_size()];

    let (source_pixel_type, effective_bit_depth, is_16bit) = match frame_info.bit_depth {
        png::BitDepth::Sixteen => (PixelType::U16, 16u8, true),
        _ => (PixelType::U8, 8u8, false),
    };

    if let Some(alpha) = display_alpha {
        // EXPAND also decodes PNG tRNS into these layouts.
        let samples = match frame_info.color_type {
            png::ColorType::GrayscaleAlpha => 2,
            png::ColorType::Rgba => 4,
            _ => 0,
        };
        if samples != 0 {
            if is_16bit {
                let offset = (samples - 1) * 2;
                alpha.extend(data.chunks_exact(samples * 2).map(|p| {
                    let value = u16::from_be_bytes([p[offset], p[offset + 1]]);
                    ((u32::from(value) + 128) / 257) as u8
                }));
            } else {
                alpha.extend(data.chunks_exact(samples).map(|p| p[samples - 1]));
            }
            if alpha.iter().all(|&value| value == u8::MAX) {
                *alpha = Vec::new();
            }
        }
    }

    let mut metadata = BTreeMap::new();
    let (spp, pixels): (u16, PixelBuffer) = match (frame_info.color_type, is_16bit) {
        (png::ColorType::Grayscale, false) => (1, PixelBuffer::U8(data.to_vec())),
        (png::ColorType::Grayscale, true) => {
            let vals: Vec<u16> = data
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            (1, PixelBuffer::U16(vals))
        }
        (png::ColorType::GrayscaleAlpha, false) => {
            metadata.insert("png.alpha_stripped".to_string(), "true".to_string());
            let vals: Vec<u8> = data.chunks_exact(2).map(|c| c[0]).collect();
            (1, PixelBuffer::U8(vals))
        }
        (png::ColorType::GrayscaleAlpha, true) => {
            metadata.insert("png.alpha_stripped".to_string(), "true".to_string());
            let vals: Vec<u16> = data
                .chunks_exact(4)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            (1, PixelBuffer::U16(vals))
        }
        (png::ColorType::Rgb, false) => (3, PixelBuffer::U8(data.to_vec())),
        (png::ColorType::Rgb, true) => {
            let vals: Vec<u16> = data
                .chunks_exact(2)
                .map(|c| u16::from_be_bytes([c[0], c[1]]))
                .collect();
            (3, PixelBuffer::U16(vals))
        }
        (png::ColorType::Rgba, false) => {
            metadata.insert("png.alpha_stripped".to_string(), "true".to_string());
            let mut rgb = Vec::with_capacity((data.len() / 4) * 3);
            for px in data.chunks_exact(4) {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            (3, PixelBuffer::U8(rgb))
        }
        (png::ColorType::Rgba, true) => {
            metadata.insert("png.alpha_stripped".to_string(), "true".to_string());
            let mut rgb = Vec::with_capacity((data.len() / 8) * 3);
            for px in data.chunks_exact(8) {
                rgb.push(u16::from_be_bytes([px[0], px[1]]));
                rgb.push(u16::from_be_bytes([px[2], px[3]]));
                rgb.push(u16::from_be_bytes([px[4], px[5]]));
            }
            (3, PixelBuffer::U16(rgb))
        }
        (other, _) => {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported PNG color type {other:?}"
            )))
        }
    };

    let calibration = match pixel_dims {
        Some(dims) if dims.unit == png::Unit::Meter && dims.xppu > 0 && dims.yppu > 0 => {
            PhysicalCalibration {
                size_x: Some(1_000_000.0 / f64::from(dims.xppu)),
                size_y: Some(1_000_000.0 / f64::from(dims.yppu)),
                size_z: None,
                unit: "µm".to_string(),
                time_increment_s: None,
                source: "png_phys".to_string(),
            }
        }
        _ => PhysicalCalibration {
            unit: "px".to_string(),
            source: "uncalibrated".to_string(),
            ..PhysicalCalibration::default()
        },
    };

    let spp_usize = usize::from(spp);
    let plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width,
        height,
        samples_per_pixel: spp,
        source_pixel_type,
        effective_bit_depth,
        pixels,
        label: Some(if spp == 1 {
            "Gray".to_string()
        } else {
            "RGB".to_string()
        }),
    };

    Ok(DecodedImage {
        format: DetectedFormat::Png,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: 1,
        size_c: spp_usize,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type,
        effective_bit_depth,
        calibration,
        channels: standard_channels(spp_usize, "PNG"),
        pyramid_levels: Vec::new(),
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode a standalone JPEG file via pure-Rust `zune-jpeg`, preserving single-channel grayscale
/// JPEGs as 1-channel `u8` and color JPEGs as 3-channel RGB `u8`.
pub fn decode_jpeg(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let mut probe = zune_jpeg::JpegDecoder::new(Cursor::new(bytes));
    probe
        .decode_headers()
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG header error: {e}")))?;

    let (w_usize, h_usize) = probe
        .dimensions()
        .ok_or_else(|| CodecError::MalformedHeader("JPEG missing dimensions".to_string()))?;
    let width = u32::try_from(w_usize).map_err(|_| CodecError::OutOfBounds)?;
    let height = u32::try_from(h_usize).map_err(|_| CodecError::OutOfBounds)?;
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "JPEG has zero width or height".to_string(),
        ));
    }

    let is_luma =
        probe.input_colorspace() == Some(zune_jpeg::zune_core::colorspace::ColorSpace::Luma);
    let spp: u16 = if is_luma { 1 } else { 3 };
    let expected_bytes = w_usize
        .checked_mul(h_usize)
        .and_then(|px| px.checked_mul(usize::from(spp)))
        .ok_or(CodecError::OutOfBounds)?;
    if expected_bytes > MAX_DECODED_IMAGE_BYTES {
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

    let mut decoder = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(bytes), options);
    let raw = decoder
        .decode()
        .map_err(|e| CodecError::MalformedHeader(format!("JPEG decode failed: {e}")))?;
    if raw.len() < expected_bytes {
        return Err(CodecError::OutOfBounds);
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("jpeg.lossy_source".to_string(), "true".to_string());

    let spp_usize = usize::from(spp);
    let plane = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width,
        height,
        samples_per_pixel: spp,
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        pixels: PixelBuffer::U8(raw[..expected_bytes].to_vec()),
        label: Some(if spp == 1 {
            "Gray".to_string()
        } else {
            "RGB".to_string()
        }),
    };

    Ok(DecodedImage {
        format: DetectedFormat::Jpeg,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: 1,
        size_c: spp_usize,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            unit: "px".to_string(),
            source: "uncalibrated".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: standard_channels(spp_usize, "JPEG"),
        pyramid_levels: Vec::new(),
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}

/// Decode a single- or multi-frame GIF image via pure-Rust `gif`, emitting 1-channel `u8`
/// when all palette pixels are grayscale (e.g. NIH `gel.gif` / `blobs.gif`) and 3-channel RGB `u8`
/// otherwise.
pub fn decode_gif(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    let mut opts = gif::DecodeOptions::new();
    opts.set_color_output(gif::ColorOutput::RGBA);
    let mut decoder = opts
        .read_info(Cursor::new(bytes))
        .map_err(|e| CodecError::MalformedHeader(format!("GIF header error: {e}")))?;

    let width = u32::from(decoder.width());
    let height = u32::from(decoder.height());
    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "GIF has zero width or height".to_string(),
        ));
    }
    let w = width as usize;
    let h = height as usize;
    let rgba_bytes = w
        .checked_mul(h)
        .and_then(|px| px.checked_mul(4))
        .ok_or(CodecError::OutOfBounds)?;
    if rgba_bytes > MAX_DECODED_IMAGE_BYTES {
        return Err(CodecError::OutOfBounds);
    }

    let mut canvas = vec![0u8; rgba_bytes];
    let mut raw_frames: Vec<Vec<u8>> = Vec::new();
    let mut cumulative_bytes = 0usize;

    while let Some(frame) = decoder
        .read_next_frame()
        .map_err(|e| CodecError::MalformedHeader(format!("GIF frame decode error: {e}")))?
    {
        if raw_frames.len() >= MAX_PLANES {
            return Err(CodecError::OutOfBounds);
        }
        let prev_canvas = if frame.dispose == gif::DisposalMethod::Previous {
            Some(canvas.clone())
        } else {
            None
        };

        let fl = usize::from(frame.left);
        let ft = usize::from(frame.top);
        let fw = usize::from(frame.width);
        let fh = usize::from(frame.height);
        for row in 0..fh {
            let dst_y = ft + row;
            if dst_y >= h {
                break;
            }
            for col in 0..fw {
                let dst_x = fl + col;
                if dst_x >= w {
                    break;
                }
                let src_off = (row * fw + col) * 4;
                if src_off + 4 > frame.buffer.len() {
                    break;
                }
                let a = frame.buffer[src_off + 3];
                if a > 0 {
                    let dst_off = (dst_y * w + dst_x) * 4;
                    canvas[dst_off..dst_off + 4]
                        .copy_from_slice(&frame.buffer[src_off..src_off + 4]);
                }
            }
        }

        cumulative_bytes = cumulative_bytes
            .checked_add(rgba_bytes)
            .ok_or(CodecError::OutOfBounds)?;
        if cumulative_bytes > MAX_DECODED_IMAGE_BYTES {
            return Err(CodecError::OutOfBounds);
        }
        raw_frames.push(canvas.clone());

        match frame.dispose {
            gif::DisposalMethod::Background => {
                for row in 0..fh {
                    let dst_y = ft + row;
                    if dst_y >= h {
                        break;
                    }
                    for col in 0..fw {
                        let dst_x = fl + col;
                        if dst_x >= w {
                            break;
                        }
                        let dst_off = (dst_y * w + dst_x) * 4;
                        canvas[dst_off..dst_off + 4].fill(0);
                    }
                }
            }
            gif::DisposalMethod::Previous => {
                if let Some(prev) = prev_canvas {
                    canvas = prev;
                }
            }
            _ => {}
        }
    }

    if raw_frames.is_empty() {
        return Err(CodecError::MalformedHeader(
            "GIF contains zero image frames".to_string(),
        ));
    }

    let is_grayscale = raw_frames.iter().all(|fr| {
        fr.chunks_exact(4)
            .all(|px| px[0] == px[1] && px[1] == px[2])
    });
    let spp: u16 = if is_grayscale { 1 } else { 3 };
    let spp_usize = usize::from(spp);
    let size_t = raw_frames.len();

    let mut planes = Vec::with_capacity(size_t);
    for (t, fr) in raw_frames.into_iter().enumerate() {
        let pixels = if is_grayscale {
            PixelBuffer::U8(fr.chunks_exact(4).map(|px| px[0]).collect())
        } else {
            let mut rgb = Vec::with_capacity(w * h * 3);
            for px in fr.chunks_exact(4) {
                rgb.push(px[0]);
                rgb.push(px[1]);
                rgb.push(px[2]);
            }
            PixelBuffer::U8(rgb)
        };
        planes.push(ImagePlane {
            c: 0,
            z: 0,
            t,
            width,
            height,
            samples_per_pixel: spp,
            source_pixel_type: PixelType::U8,
            effective_bit_depth: 8,
            pixels,
            label: Some(if is_grayscale {
                "Gray".to_string()
            } else {
                "RGB".to_string()
            }),
        });
    }

    let mut metadata = BTreeMap::new();
    metadata.insert("gif.frame_count".to_string(), size_t.to_string());
    metadata.insert(
        "gif.grayscale_palette".to_string(),
        is_grayscale.to_string(),
    );

    Ok(DecodedImage {
        format: DetectedFormat::Gif,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: 1,
        size_c: spp_usize,
        size_t,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration: PhysicalCalibration {
            unit: "px".to_string(),
            source: "uncalibrated".to_string(),
            ..PhysicalCalibration::default()
        },
        channels: standard_channels(spp_usize, "GIF"),
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
