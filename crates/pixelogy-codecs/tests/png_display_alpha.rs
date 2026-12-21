use pixelogy_codecs::{decode_bytes, decode_bytes_with_png_alpha, PixelBuffer};
use png::{BitDepth, ColorType, Encoder};

fn png(
    color: ColorType,
    depth: BitDepth,
    pixels: &[u8],
    palette: Option<Vec<u8>>,
    transparency: Option<Vec<u8>>,
) -> Vec<u8> {
    let mut bytes = Vec::new();
    let mut encoder = Encoder::new(&mut bytes, 3, 1);
    encoder.set_color(color);
    encoder.set_depth(depth);
    if let Some(palette) = palette {
        encoder.set_palette(palette);
    }
    if let Some(transparency) = transparency {
        encoder.set_trns(transparency);
    }
    encoder
        .write_header()
        .unwrap()
        .write_image_data(pixels)
        .unwrap();
    bytes
}

fn assert_decode(bytes: &[u8], samples_per_pixel: u16, expected: PixelBuffer, alpha: &[u8]) {
    let raw = decode_bytes(bytes, Some("stripes.png")).unwrap();
    let (display, display_alpha) = decode_bytes_with_png_alpha(bytes, Some("stripes.png")).unwrap();
    assert_eq!(display_alpha, alpha);
    assert_eq!(display.planes[0].samples_per_pixel, samples_per_pixel);
    assert_eq!(display.planes[0].pixels, expected);
    assert_eq!(raw.planes[0].pixels, display.planes[0].pixels);
    assert_eq!(raw.metadata, display.metadata);
}

#[test]
fn png_separates_alpha_from_exact_raw_samples() {
    let rgb = vec![255, 0, 0, 0, 255, 0, 0, 0, 255];
    let rgba = [255, 0, 0, 0, 0, 255, 0, 128, 0, 0, 255, 255];
    assert_decode(
        &png(ColorType::Rgba, BitDepth::Eight, &rgba, None, None),
        3,
        PixelBuffer::U8(rgb.clone()),
        &[0, 128, 255],
    );
    assert_decode(
        &png(
            ColorType::Indexed,
            BitDepth::Eight,
            &[0, 1, 2],
            Some(rgb.clone()),
            Some(vec![0, 128]),
        ),
        3,
        PixelBuffer::U8(rgb.clone()),
        &[0, 128, 255],
    );
    assert_decode(
        &png(
            ColorType::Rgb,
            BitDepth::Eight,
            &rgb,
            None,
            Some(vec![0, 255, 0, 0, 0, 0]),
        ),
        3,
        PixelBuffer::U8(rgb.clone()),
        &[0, 255, 255],
    );
    let opaque_rgba = [255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255];
    assert_decode(
        &png(ColorType::Rgba, BitDepth::Eight, &opaque_rgba, None, None),
        3,
        PixelBuffer::U8(rgb),
        &[],
    );

    let gray_alpha: Vec<u8> = [1234u16, 0, 23456, 32768, 54321, 65535]
        .into_iter()
        .flat_map(u16::to_be_bytes)
        .collect();
    assert_decode(
        &png(
            ColorType::GrayscaleAlpha,
            BitDepth::Sixteen,
            &gray_alpha,
            None,
            None,
        ),
        1,
        PixelBuffer::U16(vec![1234, 23456, 54321]),
        &[0, 128, 255],
    );
}
