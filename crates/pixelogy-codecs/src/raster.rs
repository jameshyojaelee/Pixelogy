//! Pure-Rust, zero-GPL, `#![forbid(unsafe_code)]` wet-lab raster codecs:
//! PNG (8/16-bit grayscale & RGB/RGBA + `pHYs` calibration), JPEG (grayscale & RGB via `zune-jpeg`),
//! GIF (single- and multi-frame grayscale/RGB via `gif`), and Windows BMP (8/24/32-bit uncompressed).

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

/// Nominal screen / print densities (DPI) that image editors, screenshot tools, and exporters stamp
/// into PNG `pHYs` and BMP `XPelsPerMeter` fields. They describe how large to *display* the picture,
/// not how large the specimen is.
const NOMINAL_DISPLAY_DPI: [f64; 26] = [
    72.0, 75.0, 90.0, 96.0, 100.0, 110.0, 120.0, 144.0, 150.0, 160.0, 180.0, 192.0, 200.0, 216.0,
    220.0, 240.0, 250.0, 288.0, 300.0, 320.0, 360.0, 400.0, 600.0, 1200.0, 2400.0, 4800.0,
];

/// Return the nominal DPI when a pixels-per-meter density is a screen / print default.
///
/// Densities are stored as integers, so a match allows +/- 1 pixel per meter of rounding. Genuine
/// metric densities (for example 10 000 px/m = 100 µm/px, or 2 000 000 px/m = 0.5 µm/px) never
/// fall within that window of any nominal DPI.
fn nominal_display_dpi(pixels_per_meter: f64) -> Option<f64> {
    NOMINAL_DISPLAY_DPI
        .iter()
        .copied()
        .find(|dpi| (pixels_per_meter - dpi / 0.0254).abs() <= 1.0)
}

/// Convert a raster header density into a physical calibration, refusing screen / print defaults.
///
/// A 96 DPI tag would otherwise read as 264.6 µm/px and put a fabricated millimeter scale bar on a
/// microscopy image. Such images stay uncalibrated (`px`), and the original tag is kept in
/// `metadata["<prefix>.display_dpi"]` for provenance.
fn calibration_from_density(
    x_ppm: f64,
    y_ppm: f64,
    source: &str,
    prefix: &str,
    metadata: &mut BTreeMap<String, String>,
) -> PhysicalCalibration {
    let uncalibrated = PhysicalCalibration {
        unit: "px".to_string(),
        source: "uncalibrated".to_string(),
        ..PhysicalCalibration::default()
    };
    if !(x_ppm > 0.0 && y_ppm > 0.0) {
        return uncalibrated;
    }
    if let (Some(x_dpi), Some(y_dpi)) = (nominal_display_dpi(x_ppm), nominal_display_dpi(y_ppm)) {
        metadata.insert(
            format!("{prefix}.display_dpi"),
            if x_dpi == y_dpi {
                format!("{x_dpi}")
            } else {
                format!("{x_dpi}x{y_dpi}")
            },
        );
        return uncalibrated;
    }
    PhysicalCalibration {
        size_x: Some(1_000_000.0 / x_ppm),
        size_y: Some(1_000_000.0 / y_ppm),
        size_z: None,
        unit: "\u{00b5}m".to_string(),
        time_increment_s: None,
        source: source.to_string(),
    }
}

/// Decode a PNG image (8-bit or 16-bit grayscale/indexed/RGB/RGBA), preserving 16-bit precision
/// and reading optional `pHYs` metric calibration chunks (nominal screen/print DPI is ignored).
pub fn decode_png(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    decode_png_with_alpha(bytes, name, None)
}

pub(crate) fn decode_png_with_alpha(
    bytes: &[u8],
    name: &str,
    display_alpha: Option<&mut Vec<u8>>,
) -> Result<DecodedImage, CodecError> {
    let mut decoder = png::Decoder::new(Cursor::new(bytes));
    // Expand palette/sub-byte pixels while preserving 16-bit depth faithfully, and align PNG
    // internal allocation limit with MAX_DECODED_IMAGE_BYTES (512 MiB) so large valid PNGs (>64 MiB)
    // decode cleanly while oversized payloads are still strictly rejected.
    decoder.set_transformations(png::Transformations::EXPAND);
    decoder.set_limits(png::Limits {
        bytes: MAX_DECODED_IMAGE_BYTES,
    });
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

    let (x_ppm, y_ppm) = match pixel_dims {
        Some(dims) if dims.unit == png::Unit::Meter => (f64::from(dims.xppu), f64::from(dims.yppu)),
        _ => (0.0, 0.0),
    };
    let calibration = calibration_from_density(x_ppm, y_ppm, "png_phys", "png", &mut metadata);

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
    let probe_options = zune_jpeg::zune_core::options::DecoderOptions::default()
        .set_max_width(65_536)
        .set_max_height(65_536);
    let mut probe = zune_jpeg::JpegDecoder::new_with_options(Cursor::new(bytes), probe_options);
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

/// Returns `true` if `bytes` begins with a valid Windows/OS2 BMP (`"BM"`) header and DIB size.
pub fn is_bmp_magic(bytes: &[u8]) -> bool {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return false;
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    let valid_dib = matches!(dib_size, 12 | 40 | 52 | 56 | 64 | 108 | 124);
    valid_dib && pixel_offset >= 14usize.saturating_add(dib_size)
}

/// Decode an uncompressed Windows/OS2 BMP image (8-bit grayscale/indexed palette, 24-bit BGR,
/// or 32-bit BGRA), supporting both bottom-up and top-down row order, 4-byte row padding, and
/// optional physical calibration from `XPelsPerMeter` / `YPelsPerMeter`.
pub fn decode_bmp(bytes: &[u8], name: &str) -> Result<DecodedImage, CodecError> {
    if bytes.len() < 26 || &bytes[0..2] != b"BM" {
        return Err(CodecError::InvalidMagic);
    }
    let pixel_offset = u32::from_le_bytes([bytes[10], bytes[11], bytes[12], bytes[13]]) as usize;
    let dib_size = u32::from_le_bytes([bytes[14], bytes[15], bytes[16], bytes[17]]) as usize;
    if dib_size < 12 {
        return Err(CodecError::MalformedHeader(format!(
            "Invalid BMP DIB header size {dib_size}"
        )));
    }
    let dib_end = 14usize
        .checked_add(dib_size)
        .ok_or(CodecError::OutOfBounds)?;
    if dib_end > bytes.len() || pixel_offset < dib_end || pixel_offset > bytes.len() {
        return Err(CodecError::MalformedHeader(
            "BMP header or pixel offset out of bounds".to_string(),
        ));
    }

    let (width, height, bottom_up, planes_hdr, bpp, compression, x_ppm, y_ppm, clr_used, pal_entry) =
        if dib_size == 12 {
            // BITMAPCOREHEADER (OS/2 1.x)
            let w = u32::from(u16::from_le_bytes([bytes[18], bytes[19]]));
            let h = u32::from(u16::from_le_bytes([bytes[20], bytes[21]]));
            let planes_hdr = u16::from_le_bytes([bytes[22], bytes[23]]);
            let bpp = u16::from_le_bytes([bytes[24], bytes[25]]);
            (w, h, true, planes_hdr, bpp, 0u32, 0i32, 0i32, 0u32, 3usize)
        } else if dib_size >= 40 {
            // BITMAPINFOHEADER and V2/V3/V4/V5 extensions
            let raw_w = i32::from_le_bytes([bytes[18], bytes[19], bytes[20], bytes[21]]);
            let raw_h = i32::from_le_bytes([bytes[22], bytes[23], bytes[24], bytes[25]]);
            if raw_w <= 0 || raw_h == 0 {
                return Err(CodecError::MalformedHeader(format!(
                    "BMP has invalid dimensions {raw_w}x{raw_h}"
                )));
            }
            let w = raw_w as u32;
            let h = raw_h.unsigned_abs();
            let bottom_up = raw_h > 0;
            let planes_hdr = u16::from_le_bytes([bytes[26], bytes[27]]);
            let bpp = u16::from_le_bytes([bytes[28], bytes[29]]);
            let compression = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
            let x_ppm = i32::from_le_bytes([bytes[38], bytes[39], bytes[40], bytes[41]]);
            let y_ppm = i32::from_le_bytes([bytes[42], bytes[43], bytes[44], bytes[45]]);
            let clr_used = u32::from_le_bytes([bytes[46], bytes[47], bytes[48], bytes[49]]);
            (
                w,
                h,
                bottom_up,
                planes_hdr,
                bpp,
                compression,
                x_ppm,
                y_ppm,
                clr_used,
                4usize,
            )
        } else {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported BMP DIB header size {dib_size}"
            )));
        };

    if width == 0 || height == 0 {
        return Err(CodecError::MalformedHeader(
            "BMP has zero width or height".to_string(),
        ));
    }
    if planes_hdr != 1 {
        return Err(CodecError::MalformedHeader(format!(
            "BMP has invalid color planes count {planes_hdr} (expected 1)"
        )));
    }
    if compression != 0 {
        return Err(CodecError::UnsupportedFormat(format!(
            "Unsupported BMP compression method {compression} (only uncompressed BI_RGB=0 is supported)"
        )));
    }

    let w = width as usize;
    let h = height as usize;
    let pixel_count = w.checked_mul(h).ok_or(CodecError::OutOfBounds)?;
    let pixel_data = &bytes[pixel_offset..];
    let mut metadata = BTreeMap::new();
    metadata.insert("bmp.bit_count".to_string(), bpp.to_string());
    metadata.insert(
        "bmp.orientation".to_string(),
        if bottom_up { "bottom_up" } else { "top_down" }.to_string(),
    );

    let (spp, pixels): (u16, PixelBuffer) = match bpp {
        8 => {
            let pal_bytes = &bytes[dib_end..pixel_offset];
            let max_entries = pal_bytes.len() / pal_entry;
            let num_entries = if clr_used > 0 {
                (clr_used as usize).min(256).min(max_entries)
            } else {
                256usize.min(max_entries)
            };
            let mut palette = Vec::with_capacity(num_entries);
            for i in 0..num_entries {
                let off = i * pal_entry;
                // BMP palette stores B, G, R (, reserved)
                palette.push([pal_bytes[off + 2], pal_bytes[off + 1], pal_bytes[off]]);
            }
            let is_grayscale =
                palette.is_empty() || palette.iter().all(|p| p[0] == p[1] && p[1] == p[2]);

            let row_stride = w.checked_add(3).ok_or(CodecError::OutOfBounds)? & !3;
            let required = row_stride.checked_mul(h).ok_or(CodecError::OutOfBounds)?;
            if pixel_data.len() < required {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 8-bit BMP pixel payload: got {} bytes, need {}",
                    pixel_data.len(),
                    required
                )));
            }

            if is_grayscale {
                if pixel_count > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut out = Vec::with_capacity(pixel_count);
                let use_palette = !palette.is_empty();
                for y in 0..h {
                    let src_y = if bottom_up { h - 1 - y } else { y };
                    let row = &pixel_data[src_y * row_stride..src_y * row_stride + w];
                    if use_palette {
                        for &idx in row {
                            let val = palette.get(usize::from(idx)).map_or(idx, |rgb| rgb[0]);
                            out.push(val);
                        }
                    } else {
                        out.extend_from_slice(row);
                    }
                }
                (1, PixelBuffer::U8(out))
            } else {
                let out_len = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
                if out_len > MAX_DECODED_IMAGE_BYTES {
                    return Err(CodecError::OutOfBounds);
                }
                let mut out = Vec::with_capacity(out_len);
                for y in 0..h {
                    let src_y = if bottom_up { h - 1 - y } else { y };
                    let row = &pixel_data[src_y * row_stride..src_y * row_stride + w];
                    for &idx in row {
                        let rgb = palette
                            .get(usize::from(idx))
                            .copied()
                            .unwrap_or([idx, idx, idx]);
                        out.extend_from_slice(&rgb);
                    }
                }
                (3, PixelBuffer::U8(out))
            }
        }
        24 => {
            let row_bytes = w.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            let row_stride = row_bytes.checked_add(3).ok_or(CodecError::OutOfBounds)? & !3;
            let required = row_stride.checked_mul(h).ok_or(CodecError::OutOfBounds)?;
            if pixel_data.len() < required {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 24-bit BMP pixel payload: got {} bytes, need {}",
                    pixel_data.len(),
                    required
                )));
            }
            let out_len = row_bytes.checked_mul(h).ok_or(CodecError::OutOfBounds)?;
            if out_len > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            let mut out = Vec::with_capacity(out_len);
            for y in 0..h {
                let src_y = if bottom_up { h - 1 - y } else { y };
                let row = &pixel_data[src_y * row_stride..src_y * row_stride + row_bytes];
                for px in row.chunks_exact(3) {
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
            (3, PixelBuffer::U8(out))
        }
        32 => {
            let row_bytes = w.checked_mul(4).ok_or(CodecError::OutOfBounds)?;
            let required = row_bytes.checked_mul(h).ok_or(CodecError::OutOfBounds)?;
            if pixel_data.len() < required {
                return Err(CodecError::MalformedHeader(format!(
                    "Truncated 32-bit BMP pixel payload: got {} bytes, need {}",
                    pixel_data.len(),
                    required
                )));
            }
            let out_len = pixel_count.checked_mul(3).ok_or(CodecError::OutOfBounds)?;
            if out_len > MAX_DECODED_IMAGE_BYTES {
                return Err(CodecError::OutOfBounds);
            }
            metadata.insert("bmp.alpha_stripped".to_string(), "true".to_string());
            let mut out = Vec::with_capacity(out_len);
            for y in 0..h {
                let src_y = if bottom_up { h - 1 - y } else { y };
                let row = &pixel_data[src_y * row_bytes..src_y * row_bytes + row_bytes];
                for px in row.chunks_exact(4) {
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
            (3, PixelBuffer::U8(out))
        }
        other => {
            return Err(CodecError::UnsupportedFormat(format!(
                "Unsupported BMP bit depth {other} (supported: 8, 24, 32)"
            )));
        }
    };

    let calibration = calibration_from_density(
        f64::from(x_ppm),
        f64::from(y_ppm),
        "bmp_pels_per_meter",
        "bmp",
        &mut metadata,
    );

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
        pixels,
        label: Some(if spp == 1 {
            "Gray".to_string()
        } else {
            "RGB".to_string()
        }),
    };

    Ok(DecodedImage {
        format: DetectedFormat::Bmp,
        name: name.to_string(),
        size_x: width,
        size_y: height,
        size_z: 1,
        size_c: spp_usize,
        size_t: 1,
        dimension_order: "XYCZT".to_string(),
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        calibration,
        channels: standard_channels(spp_usize, "BMP"),
        pyramid_levels: Vec::new(),
        planes: vec![plane],
        linearization_applied: None,
        metadata,
        embedded_rois: Vec::new(),
    })
}
