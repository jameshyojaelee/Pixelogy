use pixelogy_codecs::czi::{
    apply_czi_hilo_byte_pack, encode_synthetic_czi, SyntheticCziSubblock, CZI_COMPRESSION_JPEGXR,
    CZI_COMPRESSION_LZW, CZI_COMPRESSION_UNCOMPRESSED, CZI_COMPRESSION_ZSTD0,
    CZI_COMPRESSION_ZSTD1, CZI_PIXEL_GRAY16, CZI_PIXEL_GRAY8,
};
use pixelogy_codecs::gel::{MD_FILE_TAG_LINEAR, MD_FILE_TAG_SQRT};
use pixelogy_codecs::imagej::{
    decode_roi, decode_roi_zip, encode_roi, encode_roi_zip, ImageJRoi, RoiType,
    ROI_OPTION_SUB_PIXEL_RESOLUTION,
};
use pixelogy_codecs::ome::parse_ome_xml;
use pixelogy_codecs::qptiff::parse_qpi_xml;
use pixelogy_codecs::svs::{decode_svs_tile, parse_aperio_description};
use pixelogy_codecs::tiff_io::{
    encode_tiff_pages, inspect_tiff_ifd0, pack_12bit_row, TiffExtraTagValue, TiffWritePage,
    COMPRESSION_APERIO_J2K_RGB, COMPRESSION_APERIO_J2K_YCBCR, COMPRESSION_DEFLATE,
    COMPRESSION_JPEG, COMPRESSION_LZW, COMPRESSION_NONE, COMPRESSION_PACKBITS, COMPRESSION_ZSTD,
    TAG_IJ_METADATA, TAG_IJ_METADATA_BYTE_COUNTS, TAG_JPEG_TABLES, TAG_MD_FILE_TAG,
    TAG_MD_LAB_NAME, TAG_MD_SAMPLE_INFO, TAG_MD_SCALE_PIXEL, TAG_NEW_SUBFILE_TYPE,
    TAG_PLANAR_CONFIGURATION, TAG_RESOLUTION_UNIT, TAG_X_RESOLUTION, TAG_Y_RESOLUTION,
};
use pixelogy_codecs::zarr::{decode_ome_zarr_memory, decode_ome_zarr_path, decode_ome_zarr_store};
use pixelogy_codecs::{
    decode_bytes, decode_path, encode_tiff_f32, encode_tiff_u16, encode_tiff_u8, sniff_format,
    sniff_path, CodecError, DetectedFormat, PixelBuffer, PixelType,
};
use std::collections::BTreeMap;
use std::io::{Cursor, Write};
use std::sync::Arc;

// ----------------------------------------------------------------------------
// Helpers for synthetic compressed streams & fixtures
// ----------------------------------------------------------------------------

fn apply_predictor2_u8(rows: &[u8], width: usize, spp: usize) -> Vec<u8> {
    let row_len = width * spp;
    let mut out = rows.to_vec();
    for row in out.chunks_exact_mut(row_len) {
        for i in (spp..row_len).rev() {
            row[i] = row[i].wrapping_sub(row[i - spp]);
        }
    }
    out
}

fn apply_predictor2_u16_le(pixels: &[u16], width: usize, spp: usize) -> Vec<u8> {
    let row_len = width * spp;
    let mut diff = pixels.to_vec();
    for row in diff.chunks_exact_mut(row_len) {
        for i in (spp..row_len).rev() {
            row[i] = row[i].wrapping_sub(row[i - spp]);
        }
    }
    let mut bytes = Vec::with_capacity(diff.len() * 2);
    for v in diff {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    bytes
}

fn apply_predictor3_f32(pixels: &[f32], width: usize, spp: usize) -> Vec<u8> {
    let row_samples = width * spp;
    let mut out = Vec::with_capacity(pixels.len() * 4);
    for row in pixels.chunks_exact(row_samples) {
        // Shuffle big-endian bytes into 4 byte-planes (MSB -> LSB)
        let mut shuffled = vec![0u8; row_samples * 4];
        for (s, &val) in row.iter().enumerate() {
            let be = val.to_be_bytes();
            for b in 0..4 {
                shuffled[b * row_samples + s] = be[b];
            }
        }
        // Horizontal byte differencing with stride = spp
        for i in (spp..shuffled.len()).rev() {
            shuffled[i] = shuffled[i].wrapping_sub(shuffled[i - spp]);
        }
        out.extend_from_slice(&shuffled);
    }
    out
}

fn apply_predictor3_f16(pixels: &[f32], width: usize, spp: usize) -> Vec<u8> {
    let row_samples = width * spp;
    let mut out = Vec::with_capacity(pixels.len() * 2);
    for row in pixels.chunks_exact(row_samples) {
        let mut shuffled = vec![0u8; row_samples * 2];
        for (s, &val) in row.iter().enumerate() {
            let be = half::f16::from_f32(val).to_bits().to_be_bytes();
            shuffled[s] = be[0];
            shuffled[row_samples + s] = be[1];
        }
        for i in (spp..shuffled.len()).rev() {
            shuffled[i] = shuffled[i].wrapping_sub(shuffled[i - spp]);
        }
        out.extend_from_slice(&shuffled);
    }
    out
}

fn make_minimal_jpeg_8x8_rgb() -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    // Returns (standalone_jpeg, jpeg_tables_tag_347, tile_body_without_tables)
    let mut dqt = vec![0xFF, 0xDB, 0x00, 0x43, 0x00];
    dqt.resize(dqt.len() + 64, 1);

    let mut dht_dc = vec![0xFF, 0xC4, 0x00, 0x14, 0x00];
    dht_dc.push(1); // 1 code of length 1
    dht_dc.resize(dht_dc.len() + 15, 0);
    dht_dc.push(0x00); // symbol 0 (DC diff = 0)

    let mut dht_ac = vec![0xFF, 0xC4, 0x00, 0x14, 0x10];
    dht_ac.push(1);
    dht_ac.resize(dht_ac.len() + 15, 0);
    dht_ac.push(0x00); // symbol 0 (EOB)

    let sof0: Vec<u8> = vec![
        0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x11, 0x00, 0x02, 0x11,
        0x00, 0x03, 0x11, 0x00,
    ];
    let sos: Vec<u8> = vec![
        0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
    ];
    let scan_data = vec![0x03u8]; // 6 zero bits (DC=0, EOB x 3) + 2 padding 1-bits

    let mut standalone = vec![0xFF, 0xD8];
    standalone.extend_from_slice(&dqt);
    standalone.extend_from_slice(&dht_dc);
    standalone.extend_from_slice(&dht_ac);
    standalone.extend_from_slice(&sof0);
    standalone.extend_from_slice(&sos);
    standalone.extend_from_slice(&scan_data);
    standalone.extend_from_slice(&[0xFF, 0xD9]);

    let mut tables = vec![0xFF, 0xD8];
    tables.extend_from_slice(&dqt);
    tables.extend_from_slice(&dht_dc);
    tables.extend_from_slice(&dht_ac);
    tables.extend_from_slice(&[0xFF, 0xD9]);

    let mut body = vec![0xFF, 0xD8];
    body.extend_from_slice(&sof0);
    body.extend_from_slice(&sos);
    body.extend_from_slice(&scan_data);
    body.extend_from_slice(&[0xFF, 0xD9]);

    (standalone, tables, body)
}

fn make_minimal_j2k_4x4_3ch() -> Vec<u8> {
    let mut b = Vec::new();
    // SOC
    b.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ: 4x4, 3 components, 8-bit unsigned, 1x1 subsampling
    b.extend_from_slice(&[0xFF, 0x51]);
    b.extend_from_slice(&47u16.to_be_bytes()); // Lsiz = 38 + 9
    b.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // Xsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // Ysiz
    b.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // XTsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // YTsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    b.extend_from_slice(&3u16.to_be_bytes()); // Csiz = 3
    for _ in 0..3 {
        b.extend_from_slice(&[0x07, 0x01, 0x01]); // 8-bit unsigned, XRsiz=1, YRsiz=1
    }
    // COD: LRCP, 1 layer, no MCT, 0 decomp levels, 16x16 codeblock, 5-3 reversible
    b.extend_from_slice(&[0xFF, 0x52]);
    b.extend_from_slice(&12u16.to_be_bytes());
    b.push(0x00); // Scod
    b.push(0x00); // progression = LRCP
    b.extend_from_slice(&1u16.to_be_bytes()); // layers
    b.push(0x00); // MCT = 0
    b.push(0x00); // 0 decomposition levels
    b.push(0x02); // cb width exp
    b.push(0x02); // cb height exp
    b.push(0x00); // cb style
    b.push(0x01); // 5-3 reversible wavelet
                  // QCD: reversible, 2 guard bits, LL0 exponent = 8
    b.extend_from_slice(&[0xFF, 0x5C]);
    b.extend_from_slice(&4u16.to_be_bytes());
    b.push(0x40); // Sqcd
    b.push(0x40); // SPqcd (8 << 3)
                  // SOT: tile 0, Psot = 12 (SOT) + 2 (SOD) + 3 (3 empty packets) = 17
    b.extend_from_slice(&[0xFF, 0x90]);
    b.extend_from_slice(&10u16.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes()); // Isot
    b.extend_from_slice(&17u32.to_be_bytes()); // Psot
    b.push(0x00); // TPsot
    b.push(0x01); // TNsot
                  // SOD + 3 empty packet headers (all samples = 0 -> +128 DC shift = 128)
    b.extend_from_slice(&[0xFF, 0x93, 0x00, 0x00, 0x00]);
    // EOC
    b.extend_from_slice(&[0xFF, 0xD9]);
    b
}

// ----------------------------------------------------------------------------
// 1. TIFF / BigTIFF Tests (8/12/16/i16/f16/f32, Predictors, LZW/Deflate/Zstd, Tiled, SubIFDs)
// ----------------------------------------------------------------------------

#[test]
fn test_tiff_encoders_roundtrip_and_cross_check_with_tiff_crate() {
    // u8 RGB
    let u8_px: Vec<u8> = (0..(4 * 3 * 3)).map(|i| (i * 7) as u8).collect();
    let tiff_u8 = encode_tiff_u8(4, 3, 3, &u8_px, Some("synthetic u8 rgb")).unwrap();
    let decoded = decode_bytes(&tiff_u8, Some("sample.tif")).unwrap();
    assert_eq!(decoded.format, DetectedFormat::Tiff);
    assert_eq!(decoded.size_x, 4);
    assert_eq!(decoded.size_y, 3);
    assert_eq!(decoded.size_c, 3);
    assert_eq!(decoded.planes[0].pixels, PixelBuffer::U8(u8_px.clone()));

    // Cross-check standard compliance using `tiff` crate decoder
    let mut ext_dec = tiff::decoder::Decoder::new(Cursor::new(&tiff_u8)).unwrap();
    assert_eq!(ext_dec.dimensions().unwrap(), (4, 3));

    // u16 mono
    let u16_px: Vec<u16> = (0..16).map(|i| i * 4000).collect();
    let tiff_u16 = encode_tiff_u16(4, 4, 1, &u16_px, None).unwrap();
    let dec16 = decode_bytes(&tiff_u16, Some("sample16.tif")).unwrap();
    assert_eq!(dec16.source_pixel_type, PixelType::U16);
    assert_eq!(dec16.planes[0].pixels, PixelBuffer::U16(u16_px));

    // f32 mono
    let f32_px: Vec<f32> = vec![-12.5, 0.0, 1.25, 65535.5, 42.0, 3.125];
    let tiff_f32 = encode_tiff_f32(3, 2, 1, &f32_px, Some("float32")).unwrap();
    let dec32 = decode_bytes(&tiff_f32, Some("sample32.tif")).unwrap();
    assert_eq!(dec32.source_pixel_type, PixelType::F32);
    assert_eq!(dec32.planes[0].pixels, PixelBuffer::F32(f32_px));
}

#[test]
fn test_tiff_i16_12bit_packed_lzw_pred2_deflate_pred3_zstd_packbits() {
    // 1) Signed i16
    let i16_vals: Vec<i16> = vec![-30000, -1, 0, 1, 12345, 32000];
    let mut raw_i16 = Vec::new();
    for &v in &i16_vals {
        raw_i16.extend_from_slice(&v.to_le_bytes());
    }
    let page_i16 = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: raw_i16,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_i16 = encode_tiff_pages(&[page_i16], false).unwrap();
    let dec_i16 = decode_bytes(&bytes_i16, Some("signed.tif")).unwrap();
    assert_eq!(dec_i16.source_pixel_type, PixelType::I16);
    assert_eq!(dec_i16.planes[0].pixels, PixelBuffer::I16(i16_vals));

    // 2) Packed 12-bit unsigned (odd width 5 x 2 -> tests trailing nibble padding per row!)
    let u12_vals: Vec<u16> = vec![0, 1, 2047, 4095, 1234, 4094, 512, 255, 1024, 3333];
    let mut packed12 = Vec::new();
    for row in u12_vals.chunks_exact(5) {
        packed12.extend_from_slice(&pack_12bit_row(row));
    }
    let page_u12 = TiffWritePage {
        width: 5,
        height: 2,
        bits_per_sample: 12,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: packed12,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_u12 = encode_tiff_pages(&[page_u12], false).unwrap();
    let dec_u12 = decode_bytes(&bytes_u12, Some("cam12.tif")).unwrap();
    assert_eq!(dec_u12.source_pixel_type, PixelType::U12);
    assert_eq!(dec_u12.effective_bit_depth, 12);
    assert_eq!(dec_u12.planes[0].pixels, PixelBuffer::U16(u12_vals));

    // 3) LZW + Predictor=2 on 16-bit uint
    let u16_vals: Vec<u16> = (0..24).map(|i| 1000 + i * 257).collect();
    let pred2_bytes = apply_predictor2_u16_le(&u16_vals, 6, 1);
    let lzw_bytes = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&pred2_bytes)
        .unwrap();
    let page_lzw = TiffWritePage {
        width: 6,
        height: 4,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_LZW,
        predictor: 2,
        description: None,
        raw_strip_data: lzw_bytes,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_lzw = encode_tiff_pages(&[page_lzw], false).unwrap();
    let dec_lzw = decode_bytes(&bytes_lzw, Some("lzw_p2.tif")).unwrap();
    assert_eq!(dec_lzw.planes[0].pixels, PixelBuffer::U16(u16_vals));

    // 4) LZW + Predictor=2 on 8-bit RGB
    let rgb_vals: Vec<u8> = (0..(5 * 3 * 3))
        .map(|i| ((i * 19 + 11) % 256) as u8)
        .collect();
    let pred2_rgb = apply_predictor2_u8(&rgb_vals, 5, 3);
    let lzw_rgb = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&pred2_rgb)
        .unwrap();
    let page_rgb = TiffWritePage {
        width: 5,
        height: 3,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_LZW,
        predictor: 2,
        description: None,
        raw_strip_data: lzw_rgb,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_rgb = encode_tiff_pages(&[page_rgb], false).unwrap();
    let dec_rgb = decode_bytes(&bytes_rgb, Some("rgb_lzw.tif")).unwrap();
    assert_eq!(dec_rgb.planes[0].pixels, PixelBuffer::U8(rgb_vals));

    // 5) Deflate + Predictor=3 on f32 and f16
    let f32_vals: Vec<f32> = vec![0.1, 1.5, 2.25, 100.75, -42.5, 0.0, 999.125, -0.0625];
    let pred3_f32 = apply_predictor3_f32(&f32_vals, 4, 1);
    let deflated_f32 = miniz_oxide::deflate::compress_to_vec_zlib(&pred3_f32, 6);
    let page_f32 = TiffWritePage {
        width: 4,
        height: 2,
        bits_per_sample: 32,
        samples_per_pixel: 1,
        sample_format: 3,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 3,
        description: None,
        raw_strip_data: deflated_f32,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_f32 = encode_tiff_pages(&[page_f32], false).unwrap();
    let dec_f32 = decode_bytes(&bytes_f32, Some("f32_p3.tif")).unwrap();
    assert_eq!(dec_f32.planes[0].pixels, PixelBuffer::F32(f32_vals));

    let f16_in = vec![0.0f32, 0.5, 1.5, 10.0, -2.5, 64.0];
    let pred3_f16 = apply_predictor3_f16(&f16_in, 3, 1);
    let deflated_f16 = miniz_oxide::deflate::compress_to_vec_zlib(&pred3_f16, 6);
    let page_f16 = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 3,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 3,
        description: None,
        raw_strip_data: deflated_f16,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes_f16 = encode_tiff_pages(&[page_f16], false).unwrap();
    let dec_f16 = decode_bytes(&bytes_f16, Some("f16_p3.tif")).unwrap();
    assert_eq!(dec_f16.source_pixel_type, PixelType::F16);
    assert_eq!(dec_f16.planes[0].pixels, PixelBuffer::F32(f16_in));

    // 6) PackBits & Zstd TIFF
    let pb_raw = vec![0xFDu8, 42, 0x01, 10, 20]; // 4x42, then 10, 20 -> 6 bytes
    let page_pb = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_PACKBITS,
        predictor: 1,
        description: None,
        raw_strip_data: pb_raw,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_pb = decode_bytes(&encode_tiff_pages(&[page_pb], false).unwrap(), None).unwrap();
    assert_eq!(
        dec_pb.planes[0].pixels,
        PixelBuffer::U8(vec![42, 42, 42, 42, 10, 20])
    );

    let zstd_src = vec![1u8, 2, 3, 4, 5, 6];
    let zstd_comp = ruzstd::encoding::compress_to_vec(
        Cursor::new(&zstd_src),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let page_zstd = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_ZSTD,
        predictor: 1,
        description: None,
        raw_strip_data: zstd_comp,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_zstd = decode_bytes(&encode_tiff_pages(&[page_zstd], false).unwrap(), None).unwrap();
    assert_eq!(dec_zstd.planes[0].pixels, PixelBuffer::U8(zstd_src));
}

#[test]
fn test_bigtiff_tiled_and_subifds_pyramid() {
    // 6x5 image stored in 4x4 tiles (2x2 tiles -> exercises right & bottom edge cropping!)
    // Plus 2 SubIFD pyramid levels (3x2, 2x1) in BigTIFF v43 format.
    let w = 6usize;
    let h = 5usize;
    let mut expected = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            expected[y * w + x] = (y * 100 + x * 7 + 1) as u16;
        }
    }

    let tw = 4usize;
    let th = 4usize;
    let mut tiles = Vec::new();
    for ty in 0..2 {
        for tx in 0..2 {
            let mut tile_bytes = Vec::with_capacity(tw * th * 2);
            for r in 0..th {
                for c in 0..tw {
                    let y = ty * th + r;
                    let x = tx * tw + c;
                    let v = if y < h && x < w {
                        expected[y * w + x]
                    } else {
                        0u16
                    };
                    tile_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            tiles.push(miniz_oxide::deflate::compress_to_vec_zlib(&tile_bytes, 6));
        }
    }

    let sub1 = TiffWritePage::from_u16(3, 2, 1, &[10, 20, 30, 40, 50, 60], None).unwrap();
    let sub2 = TiffWritePage::from_u16(2, 1, 1, &[15, 45], None).unwrap();

    let base = TiffWritePage {
        width: w as u32,
        height: h as u32,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 1,
        description: Some("BigTIFF pyramid".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((tw as u32, th as u32)),
        tiles: Some(tiles),
        extra_tags: BTreeMap::new(),
        sub_ifds: vec![sub1, sub2],
    };

    let bigtiff_bytes = encode_tiff_pages(&[base], true).unwrap();
    let ifd0 = inspect_tiff_ifd0(&bigtiff_bytes).unwrap();
    assert!(ifd0.is_bigtiff);
    assert_eq!(
        sniff_format(&bigtiff_bytes, Some("slide.btf")).format,
        DetectedFormat::BigTiff
    );

    let decoded = decode_bytes(&bigtiff_bytes, Some("slide.btf")).unwrap();
    assert_eq!(decoded.format, DetectedFormat::BigTiff);
    assert_eq!(decoded.planes[0].pixels, PixelBuffer::U16(expected));
    assert_eq!(decoded.pyramid_levels.len(), 3);
    assert_eq!(
        (
            decoded.pyramid_levels[0].width,
            decoded.pyramid_levels[0].height
        ),
        (6, 5)
    );
    assert_eq!(decoded.pyramid_levels[0].tile_width, Some(4));
    assert_eq!(
        (
            decoded.pyramid_levels[1].width,
            decoded.pyramid_levels[1].height
        ),
        (3, 2)
    );
    assert_eq!(
        (
            decoded.pyramid_levels[2].width,
            decoded.pyramid_levels[2].height
        ),
        (2, 1)
    );
}

// ----------------------------------------------------------------------------
// 2. OME-TIFF 2016-06 XML Hyperstack Test
// ----------------------------------------------------------------------------

#[test]
fn test_ome_tiff_xml_5d_hyperstack_and_unit_conversion() {
    let ome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="Confocal_Embryo_4D">
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint16"
            SizeX="4" SizeY="3" SizeZ="2" SizeC="2" SizeT="2"
            PhysicalSizeX="150" PhysicalSizeXUnit="nm"
            PhysicalSizeY="0.15" PhysicalSizeYUnit="µm"
            PhysicalSizeZ="0.40" PhysicalSizeZUnit="µm"
            TimeIncrement="500" TimeIncrementUnit="ms">
      <Channel ID="Channel:0:0" Name="DAPI" Fluor="DAPI" Color="65535" ExcitationWavelength="405" EmissionWavelength="461"/>
      <Channel ID="Channel:0:1" Name="GFP" Fluor="EGFP" Color="16711935" ExcitationWavelength="488" EmissionWavelength="509"/>
      <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="8"/>
      <Plane TheC="0" TheZ="0" TheT="0" ExposureTime="25" ExposureTimeUnit="ms"/>
      <Plane TheC="1" TheZ="0" TheT="0" ExposureTime="0.05" ExposureTimeUnit="s"/>
    </Pixels>
  </Image>
</OME>"#;

    let parsed = parse_ome_xml(ome_xml).unwrap();
    assert_eq!(parsed.size_c, 2);
    assert_eq!(parsed.size_z, 2);
    assert_eq!(parsed.size_t, 2);
    assert!((parsed.calibration.size_x.unwrap() - 0.15).abs() < 1e-9);
    assert!((parsed.calibration.size_y.unwrap() - 0.15).abs() < 1e-9);
    assert!((parsed.calibration.size_z.unwrap() - 0.40).abs() < 1e-9);
    assert_eq!(parsed.calibration.unit, "µm");
    assert!((parsed.calibration.time_increment_s.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(parsed.channels[0].color_hex.as_deref(), Some("#0000FF"));
    assert_eq!(parsed.channels[1].color_hex.as_deref(), Some("#00FF00"));
    assert_eq!(parsed.channels[0].exposure_ms, Some(25.0));
    assert_eq!(parsed.channels[1].exposure_ms, Some(50.0));

    // Build 8-plane OME-TIFF (2C * 2Z * 2T)
    let mut pages = Vec::new();
    for idx in 0..8u16 {
        let px = vec![idx * 100 + 1; 12];
        let desc = if idx == 0 { Some(ome_xml) } else { None };
        pages.push(TiffWritePage::from_u16(4, 3, 1, &px, desc).unwrap());
    }
    let bytes = encode_tiff_pages(&pages, false).unwrap();
    assert_eq!(
        sniff_format(&bytes, Some("embryo.ome.tif")).format,
        DetectedFormat::OmeTiff
    );

    let decoded = decode_bytes(&bytes, Some("embryo.ome.tif")).unwrap();
    assert_eq!(decoded.format, DetectedFormat::OmeTiff);
    assert_eq!(decoded.name, "Confocal_Embryo_4D");
    assert_eq!((decoded.size_c, decoded.size_z, decoded.size_t), (2, 2, 2));
    assert_eq!(decoded.planes.len(), 8);
    // In XYCZT: idx 0 -> (c=0,z=0,t=0), idx 1 -> (c=1,z=0,t=0), idx 2 -> (c=0,z=1,t=0), idx 4 -> (c=0,z=0,t=1)
    assert_eq!(
        (
            decoded.planes[1].c,
            decoded.planes[1].z,
            decoded.planes[1].t
        ),
        (1, 0, 0)
    );
    assert_eq!(
        (
            decoded.planes[2].c,
            decoded.planes[2].z,
            decoded.planes[2].t
        ),
        (0, 1, 0)
    );
    assert_eq!(
        (
            decoded.planes[4].c,
            decoded.planes[4].z,
            decoded.planes[4].t
        ),
        (0, 0, 1)
    );
    assert_eq!(decoded.planes[1].label.as_deref(), Some("GFP"));
}

// ----------------------------------------------------------------------------
// 3. ImageJ / Fiji Hyperstack + Bidirectional `.roi` / `.zip` 0.0 px Drift Tests
// ----------------------------------------------------------------------------

#[test]
fn test_imagej_roi_and_zip_roundtrip_zero_drift() {
    let poly_roi = ImageJRoi {
        name: "Nucleus_Subpixel_01".to_string(),
        roi_type: RoiType::Polygon,
        version: 228,
        top: 10,
        left: 20,
        bottom: 45,
        right: 60,
        coordinates: vec![
            (20.25, 10.75),
            (59.5, 12.125),
            (58.0, 44.875),
            (21.5, 43.25),
        ],
        bounds_f32: None,
        subpixel_resolution: true,
        draw_offset: false,
        stroke_width: 2.5,
        stroke_color: 0xFF00_FF00,
        fill_color: 0x4000_00FF,
        subtype: 0,
        options: ROI_OPTION_SUB_PIXEL_RESOLUTION,
        position: 5,
        c_position: 2,
        z_position: 3,
        t_position: 4,
        shape_roi_path: None,
    };

    let rect_roi = ImageJRoi {
        name: "Band_Lane2".to_string(),
        roi_type: RoiType::Rect,
        version: 228,
        top: 100,
        left: 50,
        bottom: 140,
        right: 90,
        coordinates: Vec::new(),
        bounds_f32: Some((50.25, 100.5, 39.75, 39.25)),
        subpixel_resolution: true,
        draw_offset: false,
        stroke_width: 1.0,
        stroke_color: 0xFFFF_0000,
        fill_color: 0,
        subtype: 0,
        options: ROI_OPTION_SUB_PIXEL_RESOLUTION,
        position: 1,
        c_position: 1,
        z_position: 1,
        t_position: 1,
        shape_roi_path: None,
    };

    let line_roi = ImageJRoi {
        name: "Profile_Line".to_string(),
        roi_type: RoiType::Line,
        version: 228,
        top: 5,
        left: 5,
        bottom: 50,
        right: 80,
        coordinates: vec![(5.5, 6.25), (79.75, 49.125)],
        bounds_f32: None,
        subpixel_resolution: true,
        draw_offset: false,
        stroke_width: 3.0,
        stroke_color: 0xFFFFFF00,
        fill_color: 0,
        subtype: 0,
        options: ROI_OPTION_SUB_PIXEL_RESOLUTION,
        position: 1,
        c_position: 1,
        z_position: 2,
        t_position: 1,
        shape_roi_path: None,
    };

    // Single .roi roundtrip (0.0 px drift)
    for roi in [&poly_roi, &rect_roi, &line_roi] {
        let encoded = encode_roi(roi).unwrap();
        assert_eq!(&encoded[0..4], b"Iout");
        assert_eq!(
            sniff_format(&encoded, Some("test.roi")).format,
            DetectedFormat::ImageJRoi
        );
        let decoded = decode_roi(&encoded).unwrap();
        assert_eq!(decoded.name, roi.name);
        assert_eq!(decoded.roi_type, roi.roi_type);
        assert_eq!(
            (decoded.top, decoded.left, decoded.bottom, decoded.right),
            (roi.top, roi.left, roi.bottom, roi.right)
        );
        assert_eq!(decoded.c_position, roi.c_position);
        assert_eq!(decoded.z_position, roi.z_position);
        assert_eq!(decoded.t_position, roi.t_position);
        assert_eq!(decoded.bounds_f32, roi.bounds_f32);
        assert_eq!(decoded.coordinates.len(), roi.coordinates.len());
        for ((x1, y1), (x2, y2)) in decoded.coordinates.iter().zip(roi.coordinates.iter()) {
            assert_eq!((x1 - x2).abs(), 0.0, "X coordinate drift must be 0.0 px");
            assert_eq!((y1 - y2).abs(), 0.0, "Y coordinate drift must be 0.0 px");
        }
        assert_eq!(decoded.stroke_color, roi.stroke_color);
        assert_eq!(decoded.fill_color, roi.fill_color);
        assert!((decoded.stroke_width - roi.stroke_width).abs() < 1e-6);
    }

    // .zip ROI set roundtrip
    let set = vec![poly_roi.clone(), rect_roi.clone(), line_roi.clone()];
    let zip_bytes = encode_roi_zip(&set).unwrap();
    assert_eq!(
        sniff_format(&zip_bytes, Some("RoiSet.zip")).format,
        DetectedFormat::ImageJRoiZip
    );
    let roundtrip = decode_roi_zip(&zip_bytes).unwrap();
    assert_eq!(roundtrip.len(), 3);
    assert_eq!(roundtrip[0].coordinates, poly_roi.coordinates);
    assert_eq!(roundtrip[1].bounds_f32, rect_roi.bounds_f32);
    assert_eq!(roundtrip[2].coordinates, line_roi.coordinates);

    // Also verify decode_bytes wraps ImageJRoiZip cleanly
    let as_img = decode_bytes(&zip_bytes, Some("RoiSet.zip")).unwrap();
    assert_eq!(as_img.format, DetectedFormat::ImageJRoiZip);
    assert_eq!(as_img.embedded_rois.len(), 3);
}

#[test]
fn test_imagej_hyperstack_with_ijij_metadata_and_embedded_roi() {
    let ij_desc = "ImageJ=1.54f\nimages=4\nchannels=2\nslices=2\nframes=1\nhyperstack=true\nunit=micron\nspacing=0.75\nfinterval=2.5\n";

    // Build `"IJIJ"` metadata block containing 1 `info`, 2 `luts`, 1 `rang`, and 1 `over` ROI
    let info_utf16: Vec<u8> = "Experiment: Mitosis\n"
        .encode_utf16()
        .flat_map(|u| u.to_be_bytes())
        .collect();
    let mut lut_cyan = vec![0u8; 768];
    for i in 0..256 {
        lut_cyan[256 + i] = i as u8; // G
        lut_cyan[512 + i] = i as u8; // B -> #00FFFF
    }
    let mut lut_magenta = vec![0u8; 768];
    for i in 0..256 {
        lut_magenta[i] = i as u8; // R
        lut_magenta[512 + i] = i as u8; // B -> #FF00FF
    }
    let mut rang = Vec::new();
    for v in [100.0f64, 4000.0, 200.0, 8000.0] {
        rang.extend_from_slice(&v.to_be_bytes());
    }
    let embedded_roi = encode_roi(&ImageJRoi {
        name: "Overlay_Cell1".to_string(),
        roi_type: RoiType::Rect,
        top: 1,
        left: 1,
        bottom: 3,
        right: 3,
        c_position: 1,
        z_position: 1,
        t_position: 1,
        ..ImageJRoi::default()
    })
    .unwrap();

    // Header: "IJIJ" + 4 entries * 8 bytes = 36 bytes
    let mut ij_meta = Vec::new();
    ij_meta.extend_from_slice(b"IJIJ");
    ij_meta.extend_from_slice(b"info");
    ij_meta.extend_from_slice(&1u32.to_be_bytes());
    ij_meta.extend_from_slice(b"luts");
    ij_meta.extend_from_slice(&2u32.to_be_bytes());
    ij_meta.extend_from_slice(b"rang");
    ij_meta.extend_from_slice(&1u32.to_be_bytes());
    ij_meta.extend_from_slice(b"over");
    ij_meta.extend_from_slice(&1u32.to_be_bytes());
    let header_len = ij_meta.len() as u32;
    ij_meta.extend_from_slice(&info_utf16);
    ij_meta.extend_from_slice(&lut_cyan);
    ij_meta.extend_from_slice(&lut_magenta);
    ij_meta.extend_from_slice(&rang);
    ij_meta.extend_from_slice(&embedded_roi);

    let byte_counts = vec![
        header_len,
        info_utf16.len() as u32,
        768,
        768,
        rang.len() as u32,
        embedded_roi.len() as u32,
    ];

    let mut pages = Vec::new();
    for i in 0..4u16 {
        let mut p = TiffWritePage::from_u16(
            4,
            4,
            1,
            &[i * 500 + 10; 16],
            if i == 0 { Some(ij_desc) } else { None },
        )
        .unwrap();
        if i == 0 {
            p.extra_tags
                .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(4, 1)); // 4 px/µm -> 0.25 µm/px
            p.extra_tags
                .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(4, 1));
            p.extra_tags.insert(
                TAG_IJ_METADATA_BYTE_COUNTS,
                TiffExtraTagValue::Long(byte_counts.clone()),
            );
            p.extra_tags
                .insert(TAG_IJ_METADATA, TiffExtraTagValue::Bytes(ij_meta.clone()));
        }
        pages.push(p);
    }

    let bytes = encode_tiff_pages(&pages, false).unwrap();
    assert_eq!(
        sniff_format(&bytes, Some("mitosis.tif")).format,
        DetectedFormat::ImageJTiff
    );
    let dec = decode_bytes(&bytes, Some("mitosis.tif")).unwrap();
    assert_eq!(dec.format, DetectedFormat::ImageJTiff);
    assert_eq!((dec.size_c, dec.size_z, dec.size_t), (2, 2, 1));
    assert_eq!(dec.planes.len(), 4);
    assert_eq!(dec.calibration.unit, "µm");
    assert!((dec.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 0.75).abs() < 1e-9);
    assert!((dec.calibration.time_increment_s.unwrap() - 2.5).abs() < 1e-9);
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#00FFFF"));
    assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#FF00FF"));
    assert_eq!(dec.channels[0].display_min, Some(100.0));
    assert_eq!(dec.channels[1].display_max, Some(8000.0));
    assert_eq!(dec.embedded_rois.len(), 1);
    assert_eq!(dec.embedded_rois[0].name, "Overlay_Cell1");
}

// ----------------------------------------------------------------------------
// 4. Cytiva / Molecular Dynamics `.gel` √-Linearization Test
// ----------------------------------------------------------------------------

#[test]
fn test_cytiva_gel_sqrt_linearization_and_linear_mode() {
    // Raw sqrt counts [100, 200, 300, 400] with scale 1/100 -> linear [100.0, 400.0, 900.0, 1600.0]
    let raw_px = vec![100u16, 200, 300, 400];
    let mut page = TiffWritePage::from_u16(2, 2, 1, &raw_px, None).unwrap();
    page.extra_tags.insert(
        TAG_MD_FILE_TAG,
        TiffExtraTagValue::Long(vec![MD_FILE_TAG_SQRT as u32]),
    );
    page.extra_tags
        .insert(TAG_MD_SCALE_PIXEL, TiffExtraTagValue::Rational(1, 100));
    page.extra_tags.insert(
        TAG_MD_LAB_NAME,
        TiffExtraTagValue::Ascii("OpenBioSuite Lab".to_string()),
    );
    page.extra_tags.insert(
        TAG_MD_SAMPLE_INFO,
        TiffExtraTagValue::Ascii("PhosphorImager Blot".to_string()),
    );

    let bytes = encode_tiff_pages(&[page], false).unwrap();
    assert_eq!(
        sniff_format(&bytes, Some("blot.gel")).format,
        DetectedFormat::CytivaGel
    );

    let dec = decode_bytes(&bytes, Some("blot.gel")).unwrap();
    assert_eq!(dec.format, DetectedFormat::CytivaGel);
    assert!(dec
        .linearization_applied
        .as_deref()
        .unwrap()
        .contains("sqrt"));
    assert_eq!(
        dec.metadata.get("md_lab_name").map(String::as_str),
        Some("OpenBioSuite Lab")
    );
    match &dec.planes[0].pixels {
        PixelBuffer::F32(v) => {
            assert_eq!(v, &vec![100.0f32, 400.0, 900.0, 1600.0]);
            // Verify true 4x fold-change (400 / 100) rather than quadratic 2x error (200 / 100)!
            assert!((v[1] / v[0] - 4.0).abs() < 1e-6);
        }
        other => panic!("Expected linearized F32 buffer, got {other:?}"),
    }

    // Also test MD_FILE_TAG_LINEAR (128) with scale 1/1 -> stays unscaled u16
    let mut linear_page = TiffWritePage::from_u16(2, 2, 1, &raw_px, None).unwrap();
    linear_page.extra_tags.insert(
        TAG_MD_FILE_TAG,
        TiffExtraTagValue::Long(vec![MD_FILE_TAG_LINEAR as u32]),
    );
    linear_page
        .extra_tags
        .insert(TAG_MD_SCALE_PIXEL, TiffExtraTagValue::Rational(1, 1));
    let dec_lin = decode_bytes(
        &encode_tiff_pages(&[linear_page], false).unwrap(),
        Some("lin.gel"),
    )
    .unwrap();
    assert!(dec_lin.linearization_applied.is_none());
    assert_eq!(dec_lin.planes[0].pixels, PixelBuffer::U16(raw_px));
}

// ----------------------------------------------------------------------------
// 5. LI-COR `.tif` (`f16` / `u16`) and `.zip` Archive Tests
// ----------------------------------------------------------------------------

#[test]
fn test_licor_f16_tiff_and_zip_archive() {
    let f16_vals = vec![0.0f32, 0.25, 1.5, 42.0, 128.5, 1024.0];
    let p_f16 = TiffWritePage::from_f16(3, 2, 1, &f16_vals, Some("LI-COR Odyssey 800nm")).unwrap();
    let tif_800 = encode_tiff_pages(&[p_f16], false).unwrap();

    assert_eq!(
        sniff_format(&tif_800, Some("odyssey_800.tif")).format,
        DetectedFormat::LicorTiff
    );
    let dec_f16 = decode_bytes(&tif_800, Some("odyssey_800.tif")).unwrap();
    assert_eq!(dec_f16.format, DetectedFormat::LicorTiff);
    assert_eq!(dec_f16.source_pixel_type, PixelType::F16);
    assert_eq!(dec_f16.channels[0].emission_nm, Some(800.0));
    assert_eq!(dec_f16.planes[0].pixels, PixelBuffer::F32(f16_vals.clone()));

    // Build LI-COR .zip archive with 700nm u16 + 800nm f16 + XML metadata
    let u16_700 = vec![500u16, 1000, 1500, 2000, 2500, 3000];
    let tif_700 = encode_tiff_u16(3, 2, 1, &u16_700, Some("LI-COR Odyssey 700nm")).unwrap();
    let licor_xml = r#"<LicorImageStudio>
      <Instrument>Odyssey CLx</Instrument>
      <ScanResolution>84</ScanResolution>
      <Channel name="700nm" wavelength="700"/>
      <Channel name="800nm" wavelength="800"/>
    </LicorImageStudio>"#;

    let mut cursor = Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut cursor);
        let opts = zip::write::SimpleFileOptions::default();
        zw.start_file("01_channel_700.tif", opts).unwrap();
        zw.write_all(&tif_700).unwrap();
        zw.start_file("02_channel_800.tif", opts).unwrap();
        zw.write_all(&tif_800).unwrap();
        zw.start_file("metadata.xml", opts).unwrap();
        zw.write_all(licor_xml.as_bytes()).unwrap();
        zw.finish().unwrap();
    }
    let zip_bytes = cursor.into_inner();
    assert_eq!(
        sniff_format(&zip_bytes, Some("western_blot.zip")).format,
        DetectedFormat::LicorZip
    );
    let dec_zip = decode_bytes(&zip_bytes, Some("western_blot.zip")).unwrap();
    assert_eq!(dec_zip.format, DetectedFormat::LicorZip);
    assert_eq!(dec_zip.size_c, 2);
    assert_eq!(dec_zip.planes.len(), 2);
    assert_eq!(dec_zip.calibration.size_x, Some(84.0));
    assert_eq!(dec_zip.calibration.unit, "µm");
    assert_eq!(dec_zip.channels[0].name, "700nm");
    assert_eq!(dec_zip.channels[1].name, "800nm");
    assert_eq!(dec_zip.planes[0].pixels, PixelBuffer::U16(u16_700));
    assert_eq!(dec_zip.planes[1].pixels, PixelBuffer::F32(f16_vals));
}

// ----------------------------------------------------------------------------
// 6. Akoya / PerkinElmer `.qptiff` Multiplex BigTIFF Test
// ----------------------------------------------------------------------------

#[test]
fn test_akoya_qptiff_multiplex_bigtiff_and_pyramid() {
    let xml_dapi = r#"<PerkinElmer-QPI-ImageDescription>
      <ImageType>FullResolution</ImageType>
      <Biomarker>DAPI</Biomarker>
      <Fluorophore>DAPI</Fluorophore>
      <Color>0,0,255</Color>
      <ExcitationWavelength>358</ExcitationWavelength>
      <EmissionWavelength>461</EmissionWavelength>
      <ExposureTime>12500</ExposureTime>
    </PerkinElmer-QPI-ImageDescription>"#;
    let xml_cd8 = r#"<PerkinElmer-QPI-ImageDescription>
      <ImageType>FullResolution</ImageType>
      <Name>CD8</Name>
      <Fluorophore>Opal 520</Fluorophore>
      <Color>0,255,0</Color>
      <EmissionWavelength>520</EmissionWavelength>
      <ExposureTime>45000</ExposureTime>
    </PerkinElmer-QPI-ImageDescription>"#;
    let xml_panck = r#"<PerkinElmer-QPI-ImageDescription>
      <ImageType>FullResolution</ImageType>
      <Biomarker>PanCK</Biomarker>
      <Color>#FF00FF</Color>
      <EmissionWavelength>690</EmissionWavelength>
      <ExposureTime>30000</ExposureTime>
    </PerkinElmer-QPI-ImageDescription>"#;
    let xml_thumb = r#"<PerkinElmer-QPI-ImageDescription><ImageType>Thumbnail</ImageType></PerkinElmer-QPI-ImageDescription>"#;
    let xml_pyr = r#"<PerkinElmer-QPI-ImageDescription><ImageType>ReducedResolution</ImageType><Biomarker>DAPI</Biomarker></PerkinElmer-QPI-ImageDescription>"#;

    let parsed_dapi = parse_qpi_xml(xml_dapi).unwrap();
    assert_eq!(parsed_dapi.biomarker.as_deref(), Some("DAPI"));
    assert_eq!(parsed_dapi.color_hex.as_deref(), Some("#0000FF"));
    assert_eq!(parsed_dapi.exposure_ms, Some(12.5));

    let mut p0 = TiffWritePage::from_u16(4, 4, 1, &[100u16; 16], Some(xml_dapi)).unwrap();
    p0.extra_tags
        .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm
    p0.extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1)); // 0.5 µm/px
    p0.extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
    let p1 = TiffWritePage::from_u16(4, 4, 1, &[200u16; 16], Some(xml_cd8)).unwrap();
    let p2 = TiffWritePage::from_u16(4, 4, 1, &[300u16; 16], Some(xml_panck)).unwrap();
    let p_thumb = TiffWritePage::from_u8(2, 2, 3, &[128u8; 12], Some(xml_thumb)).unwrap();
    let mut p_pyr = TiffWritePage::from_u16(2, 2, 1, &[100u16; 4], Some(xml_pyr)).unwrap();
    p_pyr
        .extra_tags
        .insert(TAG_NEW_SUBFILE_TYPE, TiffExtraTagValue::Long(vec![1]));

    let bytes = encode_tiff_pages(&[p0, p1, p2, p_thumb, p_pyr], true).unwrap();
    assert_eq!(
        sniff_format(&bytes, Some("LuCa.qptiff")).format,
        DetectedFormat::AkoyaQpTiff
    );

    let dec = decode_bytes(&bytes, Some("LuCa.qptiff")).unwrap();
    assert_eq!(dec.format, DetectedFormat::AkoyaQpTiff);
    assert_eq!(dec.size_c, 3);
    assert_eq!(dec.planes.len(), 3);
    assert_eq!(dec.channels[0].name, "DAPI");
    assert_eq!(dec.channels[1].name, "CD8");
    assert_eq!(dec.channels[2].name, "PanCK");
    assert_eq!(dec.channels[2].color_hex.as_deref(), Some("#FF00FF"));
    assert!((dec.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(dec.pyramid_levels.len(), 2);
    assert!(dec
        .metadata
        .get("qptiff.associated_images")
        .unwrap()
        .contains("Thumbnail"));
}

// ----------------------------------------------------------------------------
// 7. Aperio `.svs` Metadata, JPEG (`7`) with JPEGTables, and J2K (`33003`/`33005`) Tests
// ----------------------------------------------------------------------------

#[test]
fn test_aperio_svs_jpeg_and_jpeg2000_tiles_without_openslide() {
    let desc = "Aperio Image Library v12.0.15\r\n8x8 [0,0 8x8] (8x8) JPEG/RGB Q=70|AppMag = 20|MPP = 0.499|ScanScope ID = SS01|Left = 12.5";
    let parsed = parse_aperio_description(desc);
    assert_eq!(parsed.get("MPP").map(String::as_str), Some("0.499"));
    assert_eq!(parsed.get("AppMag").map(String::as_str), Some("20"));

    // 7A: Compression=7 (JPEG) with split JPEGTables tag 347 + pyramid + thumbnail + label
    let (_standalone, jpeg_tables, tile_body) = make_minimal_jpeg_8x8_rgb();
    let mut base_jpeg = TiffWritePage {
        width: 8,
        height: 8,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_JPEG,
        predictor: 1,
        description: Some(desc.to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((8, 8)),
        tiles: Some(vec![tile_body]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    base_jpeg
        .extra_tags
        .insert(TAG_JPEG_TABLES, TiffExtraTagValue::Bytes(jpeg_tables));

    let thumb = TiffWritePage::from_u8(4, 4, 3, &[200u8; 48], Some("Aperio thumbnail")).unwrap();
    let level1 = TiffWritePage::from_u8(4, 4, 3, &[128u8; 48], Some("Aperio level 1")).unwrap();
    let label = TiffWritePage::from_u8(2, 2, 3, &[255u8; 12], Some("Aperio label")).unwrap();

    let svs_jpeg_bytes = encode_tiff_pages(&[base_jpeg, thumb, level1, label], false).unwrap();
    assert_eq!(
        sniff_format(&svs_jpeg_bytes, Some("CMU-1.svs")).format,
        DetectedFormat::AperioSvs
    );

    let dec_jpeg = decode_bytes(&svs_jpeg_bytes, Some("CMU-1.svs")).unwrap();
    assert_eq!(dec_jpeg.format, DetectedFormat::AperioSvs);
    assert_eq!(dec_jpeg.calibration.size_x, Some(0.499));
    assert_eq!(dec_jpeg.pyramid_levels.len(), 2);
    assert_eq!(
        dec_jpeg.planes[0].pixels,
        PixelBuffer::U8(vec![128u8; 8 * 8 * 3])
    );
    let single_tile = decode_svs_tile(&svs_jpeg_bytes, 0, 0).unwrap();
    assert_eq!(single_tile.pixels, PixelBuffer::U8(vec![128u8; 8 * 8 * 3]));

    // 7B: Compression=33005 (Aperio JPEG 2000 RGB via hayro-jpeg2000) & 33003 (YCbCr -> RGB)
    let j2k_tile = make_minimal_j2k_4x4_3ch();
    for comp in [COMPRESSION_APERIO_J2K_RGB, COMPRESSION_APERIO_J2K_YCBCR] {
        let page_j2k = TiffWritePage {
            width: 4,
            height: 4,
            bits_per_sample: 8,
            samples_per_pixel: 3,
            sample_format: 1,
            photometric: 2,
            compression: comp,
            predictor: 1,
            description: Some("Aperio Image Library v12.0|MPP = 0.25|AppMag = 40".to_string()),
            raw_strip_data: Vec::new(),
            tile_size: Some((4, 4)),
            tiles: Some(vec![j2k_tile.clone()]),
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        };
        let svs_j2k = encode_tiff_pages(&[page_j2k], false).unwrap();
        let dec_j2k = decode_bytes(&svs_j2k, Some("j2k.svs")).unwrap();
        assert_eq!(dec_j2k.format, DetectedFormat::AperioSvs);
        assert_eq!(dec_j2k.calibration.size_x, Some(0.25));
        assert_eq!(
            dec_j2k.planes[0].pixels,
            PixelBuffer::U8(vec![128u8; 4 * 4 * 3])
        );
    }
}

// ----------------------------------------------------------------------------
// 8. Clean-Room Zeiss ZISRAW `.czi` Tests (Uncompressed, LZW, Zstd0, Zstd1, JPEG-XR fallback)
// ----------------------------------------------------------------------------

#[test]
fn test_czi_uncompressed_lzw_zstd0_zstd1_and_jpegxr_bridge_fallback() {
    let czi_xml = r#"<ImageDocument>
      <Metadata>
        <Scaling>
          <Items>
            <Distance Id="X"><Value>2.5e-7</Value></Distance>
            <Distance Id="Y"><Value>2.5e-7</Value></Distance>
            <Distance Id="Z"><Value>1.0e-6</Value></Distance>
          </Items>
        </Scaling>
        <Information>
          <Image>
            <Dimensions>
              <Channels>
                <Channel Id="Channel:0" Name="Alexa488">
                  <Fluor>Alexa Fluor 488</Fluor>
                  <ExcitationWavelength>493</ExcitationWavelength>
                  <EmissionWavelength>517</EmissionWavelength>
                  <Color>#FF00FF00</Color>
                </Channel>
              </Channels>
            </Dimensions>
          </Image>
        </Information>
      </Metadata>
    </ImageDocument>"#;

    let pixels_u16: Vec<u16> = vec![100, 250, 1024, 4095, 8192, 65000];
    let mut raw_u16 = Vec::new();
    for &p in &pixels_u16 {
        raw_u16.extend_from_slice(&p.to_le_bytes());
    }

    // 8A: Uncompressed Gray16 + XML metadata
    let czi_uncomp = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 3,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY16,
            compression: CZI_COMPRESSION_UNCOMPRESSED,
            payload: raw_u16.clone(),
        }],
        Some(czi_xml),
    );
    assert_eq!(
        sniff_format(&czi_uncomp, Some("confocal.czi")).format,
        DetectedFormat::ZeissCzi
    );
    let dec_uncomp = decode_bytes(&czi_uncomp, Some("confocal.czi")).unwrap();
    assert_eq!(dec_uncomp.format, DetectedFormat::ZeissCzi);
    assert!((dec_uncomp.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec_uncomp.calibration.size_z.unwrap() - 1.0).abs() < 1e-9);
    assert_eq!(dec_uncomp.channels[0].name, "Alexa488");
    assert_eq!(dec_uncomp.channels[0].color_hex.as_deref(), Some("#00FF00"));
    assert_eq!(
        dec_uncomp.planes[0].pixels,
        PixelBuffer::U16(pixels_u16.clone())
    );

    // 8B: LZW Gray8
    let px_u8 = vec![10u8, 20, 30, 40, 50, 60];
    let lzw_payload = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&px_u8)
        .unwrap();
    let czi_lzw = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 3,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY8,
            compression: CZI_COMPRESSION_LZW,
            payload: lzw_payload,
        }],
        None,
    );
    let dec_lzw = decode_bytes(&czi_lzw, Some("lzw.czi")).unwrap();
    assert_eq!(dec_lzw.planes[0].pixels, PixelBuffer::U8(px_u8));

    // 8C: Zstd0 Gray16
    let zstd0_payload = ruzstd::encoding::compress_to_vec(
        Cursor::new(&raw_u16),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let czi_zstd0 = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 3,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY16,
            compression: CZI_COMPRESSION_ZSTD0,
            payload: zstd0_payload,
        }],
        None,
    );
    let dec_zstd0 = decode_bytes(&czi_zstd0, Some("zstd0.czi")).unwrap();
    assert_eq!(
        dec_zstd0.planes[0].pixels,
        PixelBuffer::U16(pixels_u16.clone())
    );

    // 8D: Zstd1 Gray16 WITH HiLoByteUnpack preprocessing ([0x03, 0x01, 0x01] header)
    let hilo_packed = apply_czi_hilo_byte_pack(&raw_u16);
    let zstd1_body = ruzstd::encoding::compress_to_vec(
        Cursor::new(&hilo_packed),
        ruzstd::encoding::CompressionLevel::Fastest,
    );
    let mut zstd1_payload = vec![0x03u8, 0x01, 0x01];
    zstd1_payload.extend_from_slice(&zstd1_body);
    let czi_zstd1 = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 3,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY16,
            compression: CZI_COMPRESSION_ZSTD1,
            payload: zstd1_payload,
        }],
        None,
    );
    let dec_zstd1 = decode_bytes(&czi_zstd1, Some("zstd1.czi")).unwrap();
    assert_eq!(dec_zstd1.planes[0].pixels, PixelBuffer::U16(pixels_u16));

    // 8E: Legacy JPEG-XR (compression = 4) -> CodecError::ExternalBridgeRequired
    let czi_jxr = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 3,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY16,
            compression: CZI_COMPRESSION_JPEGXR,
            payload: vec![0x49, 0x49, 0xBC, 0x01],
        }],
        None,
    );
    let err = decode_bytes(&czi_jxr, Some("legacy_jxr.czi")).unwrap_err();
    match err {
        CodecError::ExternalBridgeRequired {
            format,
            recommendation,
        } => {
            assert_eq!(format, DetectedFormat::ZeissCzi);
            assert!(recommendation.contains("JPEG-XR"));
            assert!(recommendation.contains("bioformats2raw"));
        }
        other => panic!("Expected ExternalBridgeRequired for JPEG-XR CZI, got {other:?}"),
    }
}

// ----------------------------------------------------------------------------
// 9. OME-Zarr NGFF v0.4 (Zarr v2) & v0.5 (Zarr v3 + Sharding) Store Tests
// ----------------------------------------------------------------------------

#[test]
fn test_ome_zarr_v04_memory_and_filesystem_decode() {
    // Shape (C=2, Y=3, X=4), uint16, Zarr v2 uncompressed chunks
    let c0_vals: Vec<u16> = (1..=12).map(|i| i * 100).collect();
    let c1_vals: Vec<u16> = (1..=12).map(|i| i * 1000).collect();
    let mut chunk_bytes = Vec::new();
    for &v in c0_vals.iter().chain(c1_vals.iter()) {
        chunk_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let zgroup = r#"{"zarr_format": 2}"#;
    let zattrs = r#"{
      "multiscales": [{
        "version": "0.4",
        "name": "organoid_v04",
        "axes": [
          {"name": "c", "type": "channel"},
          {"name": "y", "type": "space", "unit": "micrometer"},
          {"name": "x", "type": "space", "unit": "micrometer"}
        ],
        "datasets": [
          {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 0.325, 0.325]}]}
        ]
      }],
      "omero": {
        "channels": [
          {"color": "00FFFF", "label": "DAPI", "window": {"min": 0, "max": 65535, "start": 100, "end": 4000}},
          {"color": "FF00FF", "label": "Ki67", "window": {"min": 0, "max": 65535, "start": 500, "end": 12000}}
        ]
      }
    }"#;
    let zarray = r#"{
      "zarr_format": 2,
      "shape": [2, 3, 4],
      "chunks": [2, 3, 4],
      "dtype": "<u2",
      "compressor": null,
      "fill_value": 0,
      "order": "C",
      "filters": null,
      "dimension_separator": "/"
    }"#;

    let entries = vec![
        (".zgroup".to_string(), zgroup.as_bytes().to_vec()),
        (".zattrs".to_string(), zattrs.as_bytes().to_vec()),
        ("0/.zarray".to_string(), zarray.as_bytes().to_vec()),
        ("0/0/0/0".to_string(), chunk_bytes.clone()),
    ];

    let dec = decode_ome_zarr_memory(&entries, "mem.zarr").unwrap();
    assert_eq!(dec.format, DetectedFormat::OmeZarrV04);
    assert_eq!(dec.name, "organoid_v04");
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (4, 3, 2, 1, 1)
    );
    assert!((dec.calibration.size_x.unwrap() - 0.325).abs() < 1e-6);
    assert_eq!(dec.calibration.unit, "µm");
    assert_eq!(dec.channels[0].name, "DAPI");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#00FFFF"));
    assert_eq!(dec.channels[1].name, "Ki67");
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(c0_vals.clone()));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U16(c1_vals.clone()));

    // Also test native filesystem store via sniff_path + decode_path
    let tmp_dir =
        std::env::temp_dir().join(format!("pixelogy_test_zarr_v04_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(tmp_dir.join("0/0/0")).unwrap();
    std::fs::write(tmp_dir.join(".zgroup"), zgroup).unwrap();
    std::fs::write(tmp_dir.join(".zattrs"), zattrs).unwrap();
    std::fs::write(tmp_dir.join("0/.zarray"), zarray).unwrap();
    std::fs::write(tmp_dir.join("0/0/0/0"), &chunk_bytes).unwrap();

    assert_eq!(
        sniff_path(&tmp_dir).unwrap().format,
        DetectedFormat::OmeZarrV04
    );
    let fs_dec = decode_path(&tmp_dir).unwrap();
    assert_eq!(fs_dec.format, DetectedFormat::OmeZarrV04);
    assert_eq!(fs_dec.planes[0].pixels, PixelBuffer::U16(c0_vals));
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

#[test]
fn test_ome_zarr_v05_sharded_zarr_v3_store_and_filesystem() {
    let store = Arc::new(zarrs_storage::store::MemoryStore::new());

    let ome_attrs = serde_json::json!({
        "ome": {
            "version": "0.5",
            "multiscales": [{
                "name": "tissue_v05_sharded",
                "axes": [
                    {"name": "c", "type": "channel"},
                    {"name": "y", "type": "space", "unit": "micrometer"},
                    {"name": "x", "type": "space", "unit": "micrometer"}
                ],
                "datasets": [
                    {"path": "0", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 0.5, 0.5]}]},
                    {"path": "1", "coordinateTransformations": [{"type": "scale", "scale": [1.0, 1.0, 1.0]}]}
                ]
            }],
            "omero": {
                "channels": [
                    {"color": "00FF00", "label": "PanCK", "window": {"min": 0, "max": 65535, "start": 0, "end": 20000}},
                    {"color": "FF0000", "label": "CD8", "window": {"min": 0, "max": 65535, "start": 0, "end": 15000}}
                ]
            }
        }
    });

    zarrs::group::GroupBuilder::new()
        .attributes(ome_attrs.as_object().unwrap().clone())
        .build(store.clone(), "/")
        .unwrap()
        .store_metadata()
        .unwrap();

    // Level 0: Zarr v3 sharded array (shard [2, 4, 4], inner subchunk [1, 2, 2]) + gzip
    let arr0 = zarrs::array::ArrayBuilder::new(
        vec![2, 4, 4],
        vec![2, 4, 4],
        zarrs::array::data_type::uint16(),
        0u16,
    )
    .subchunk_shape(vec![1, 2, 2])
    .bytes_to_bytes_codecs(vec![Arc::new(
        zarrs::array::codec::GzipCodec::new(5).unwrap(),
    )])
    .build(store.clone(), "/0")
    .unwrap();
    arr0.store_metadata().unwrap();

    let lvl0_data: Vec<u16> = (0..32).map(|i| 100 + i * 50).collect();
    arr0.store_chunk(&[0, 0, 0], lvl0_data.as_slice()).unwrap();

    // Level 1: 2x2 downsampled pyramid level
    let arr1 = zarrs::array::ArrayBuilder::new(
        vec![2, 2, 2],
        vec![2, 2, 2],
        zarrs::array::data_type::uint16(),
        0u16,
    )
    .build(store.clone(), "/1")
    .unwrap();
    arr1.store_metadata().unwrap();
    arr1.store_chunk(
        &[0, 0, 0],
        [100u16, 200, 300, 400, 500, 600, 700, 800].as_slice(),
    )
    .unwrap();

    let dec = decode_ome_zarr_store(store, "sharded.zarr").unwrap();
    assert_eq!(dec.format, DetectedFormat::OmeZarrV05);
    assert_eq!(dec.name, "tissue_v05_sharded");
    assert_eq!((dec.size_x, dec.size_y, dec.size_c), (4, 4, 2));
    assert_eq!(dec.pyramid_levels.len(), 2);
    assert_eq!(
        (dec.pyramid_levels[0].width, dec.pyramid_levels[0].height),
        (4, 4)
    );
    assert_eq!(
        (dec.pyramid_levels[1].width, dec.pyramid_levels[1].height),
        (2, 2)
    );
    assert!((dec.calibration.size_x.unwrap() - 0.5).abs() < 1e-6);
    assert_eq!(dec.channels[0].name, "PanCK");
    assert_eq!(dec.channels[1].name, "CD8");
    assert_eq!(
        dec.planes[0].pixels,
        PixelBuffer::U16(lvl0_data[..16].to_vec())
    );
    assert_eq!(
        dec.planes[1].pixels,
        PixelBuffer::U16(lvl0_data[16..].to_vec())
    );

    // Verify native filesystem Zarr v3 store via decode_ome_zarr_path
    let tmp_dir =
        std::env::temp_dir().join(format!("pixelogy_test_zarr_v05_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let fs_store = Arc::new(zarrs::filesystem::FilesystemStore::new(&tmp_dir).unwrap());
    zarrs::group::GroupBuilder::new()
        .attributes(ome_attrs.as_object().unwrap().clone())
        .build(fs_store.clone(), "/")
        .unwrap()
        .store_metadata()
        .unwrap();
    let fs_arr0 = zarrs::array::ArrayBuilder::new(
        vec![2, 4, 4],
        vec![2, 4, 4],
        zarrs::array::data_type::uint16(),
        0u16,
    )
    .subchunk_shape(vec![1, 2, 2])
    .build(fs_store.clone(), "/0")
    .unwrap();
    fs_arr0.store_metadata().unwrap();
    fs_arr0
        .store_chunk(&[0, 0, 0], lvl0_data.as_slice())
        .unwrap();

    assert_eq!(
        sniff_path(&tmp_dir).unwrap().format,
        DetectedFormat::OmeZarrV05
    );
    let fs_dec = decode_ome_zarr_path(&tmp_dir).unwrap();
    assert_eq!(fs_dec.format, DetectedFormat::OmeZarrV05);
    assert_eq!(
        fs_dec.planes[0].pixels,
        PixelBuffer::U16(lvl0_data[..16].to_vec())
    );
    let _ = std::fs::remove_dir_all(&tmp_dir);
}

// ----------------------------------------------------------------------------
// 10. Bio-Rad `.scn` vs Leica `.scn` Magic-Byte Disambiguation & Bridge Guidance
// ----------------------------------------------------------------------------

#[test]
fn test_biorad_scn_vs_leica_scn_disambiguation_and_tier2_tier3_bridge() {
    // Bio-Rad Image Lab `.scn` (non-TIFF proprietary binary containing "Generated by Image Lab")
    let mut biorad =
        b"\x00\x01\x02\x03Generated by Image Lab 6.1.0\x00proprietary payload".to_vec();
    biorad.resize(256, 0);
    let s_biorad = sniff_format(&biorad, Some("western_chemidoc.scn"));
    assert_eq!(s_biorad.format, DetectedFormat::BioRadScn);
    assert!(!s_biorad.requires_external_bridge);
    match decode_bytes(&biorad, Some("western_chemidoc.scn")).unwrap_err() {
        CodecError::ExternalBridgeRequired {
            format,
            recommendation,
        } => {
            assert_eq!(format, DetectedFormat::BioRadScn);
            assert!(recommendation.contains("Image Lab"));
        }
        other => panic!("Expected ExternalBridgeRequired for opaque Bio-Rad .scn, got {other:?}"),
    }

    // Leica `.scn` (BigTIFF with Leica Microsystems XML schema in ImageDescription)
    let leica_desc = r#"<?xml version="1.0"?><scn xmlns="http://www.leica-microsystems.com/scn/2010/10/01"><collection/></scn>"#;
    let leica_page = TiffWritePage::from_u8(4, 4, 3, &[0u8; 48], Some(leica_desc)).unwrap();
    let leica_bytes = encode_tiff_pages(&[leica_page], true).unwrap();
    let s_leica = sniff_format(&leica_bytes, Some("slide.scn"));
    assert_eq!(s_leica.format, DetectedFormat::LeicaScn);
    assert!(s_leica.requires_external_bridge);
    match decode_bytes(&leica_bytes, Some("slide.scn")).unwrap_err() {
        CodecError::ExternalBridgeRequired { format, .. } => {
            assert_eq!(format, DetectedFormat::LeicaScn);
        }
        other => panic!("Expected ExternalBridgeRequired for Leica .scn, got {other:?}"),
    }

    // Nikon .nd2, Leica .lif, Olympus .oir magic checks
    let nd2 = [0xDAu8, 0xCE, 0xBE, 0x0A, 0x00, 0x00, 0x00, 0x00];
    assert_eq!(
        sniff_format(&nd2, Some("exp.nd2")).format,
        DetectedFormat::NikonNd2
    );
    let lif = [0x70u8, 0x00, 0x00, 0x00, 0x10, 0x00, 0x00, 0x00, 0x2A, 0x00];
    assert_eq!(
        sniff_format(&lif, Some("exp.lif")).format,
        DetectedFormat::LeicaLif
    );
    let oir = b"OLYMPUSRAWFORMAT\x00\x00\x00\x00";
    assert_eq!(
        sniff_format(oir, Some("exp.oir")).format,
        DetectedFormat::OlympusOir
    );
}

#[test]
fn test_big_endian_tiff_and_contiguous_imagej_stack() {
    // Minimal Big-Endian ("MM") Classic TIFF: 2x2 u16 [0x1234, 0x5678, 0x9ABC, 0xDEF0]
    let mut mm = Vec::new();
    mm.extend_from_slice(b"MM");
    mm.extend_from_slice(&42u16.to_be_bytes());
    mm.extend_from_slice(&16u32.to_be_bytes()); // IFD0 at offset 16
                                                // Pixel data at offset 8..16
    for v in [0x1234u16, 0x5678, 0x9ABC, 0xDEF0] {
        mm.extend_from_slice(&v.to_be_bytes());
    }
    assert_eq!(mm.len(), 16);
    // 7 tags in ascending order: 256, 257, 258, 259, 262, 273, 279
    mm.extend_from_slice(&7u16.to_be_bytes());
    let push_be_tag = |buf: &mut Vec<u8>, tag: u16, ftype: u16, cnt: u32, inline_u32: u32| {
        buf.extend_from_slice(&tag.to_be_bytes());
        buf.extend_from_slice(&ftype.to_be_bytes());
        buf.extend_from_slice(&cnt.to_be_bytes());
        if ftype == 3 && cnt == 1 {
            buf.extend_from_slice(&(inline_u32 as u16).to_be_bytes());
            buf.extend_from_slice(&0u16.to_be_bytes());
        } else {
            buf.extend_from_slice(&inline_u32.to_be_bytes());
        }
    };
    push_be_tag(&mut mm, 256, 4, 1, 2); // Width = 2
    push_be_tag(&mut mm, 257, 4, 1, 2); // Height = 2
    push_be_tag(&mut mm, 258, 3, 1, 16); // BitsPerSample = 16
    push_be_tag(&mut mm, 259, 3, 1, 1); // Compression = None
    push_be_tag(&mut mm, 262, 3, 1, 1); // Photometric = BlackIsZero
    push_be_tag(&mut mm, 273, 4, 1, 8); // StripOffsets = 8
    push_be_tag(&mut mm, 279, 4, 1, 8); // StripByteCounts = 8
    mm.extend_from_slice(&0u32.to_be_bytes()); // Next IFD = 0

    let dec_be = decode_bytes(&mm, Some("big_endian.tif")).unwrap();
    assert_eq!(dec_be.format, DetectedFormat::Tiff);
    assert_eq!(
        dec_be.planes[0].pixels,
        PixelBuffer::U16(vec![0x1234, 0x5678, 0x9ABC, 0xDEF0])
    );

    // Contiguous single-IFD ImageJ raw hyperstack (4 planes packed sequentially in one strip)
    let ij_desc = "ImageJ=1.54f\nimages=4\nchannels=2\nslices=2\nframes=1\nhyperstack=true\n";
    let mut contig_raw = Vec::new();
    for plane_idx in 0..4u16 {
        for px in 0..4u16 {
            contig_raw.extend_from_slice(&(plane_idx * 100 + px).to_le_bytes());
        }
    }
    let page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some(ij_desc.to_string()),
        raw_strip_data: contig_raw,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let contig_bytes = encode_tiff_pages(&[page], false).unwrap();
    let dec_contig = decode_bytes(&contig_bytes, Some("contig_stack.tif")).unwrap();
    assert_eq!(dec_contig.format, DetectedFormat::ImageJTiff);
    assert_eq!(dec_contig.planes.len(), 4);
    assert_eq!((dec_contig.planes[3].c, dec_contig.planes[3].z), (1, 1));
    assert_eq!(
        dec_contig.planes[3].pixels,
        PixelBuffer::U16(vec![300, 301, 302, 303])
    );
}

// ----------------------------------------------------------------------------
// 11. Security, Hardening & Bug-Fix Regression Tests
// ----------------------------------------------------------------------------

#[test]
fn test_tiff_oom_huge_dims_and_decompression_bomb_and_sparse_tile() {
    // 1) Malformed TIFF claiming u32::MAX x u32::MAX must return OutOfBounds without OOM
    let mut huge = Vec::new();
    huge.extend_from_slice(b"II");
    huge.extend_from_slice(&42u16.to_le_bytes());
    huge.extend_from_slice(&8u32.to_le_bytes());
    huge.extend_from_slice(&6u16.to_le_bytes());
    let push_le = |buf: &mut Vec<u8>, tag: u16, ftype: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_le(&mut huge, 256, 4, 1, u32::MAX); // Width
    push_le(&mut huge, 257, 4, 1, u32::MAX); // Height
    push_le(&mut huge, 258, 3, 1, 16); // BitsPerSample
    push_le(&mut huge, 259, 3, 1, 1); // Compression = None
    push_le(&mut huge, 273, 4, 1, 8); // StripOffsets
    push_le(&mut huge, 279, 4, 1, 4); // StripByteCounts
    huge.extend_from_slice(&0u32.to_le_bytes());
    assert!(matches!(
        decode_bytes(&huge, Some("huge.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 2) Deflate decompression bomb (1 MiB of zeros inside a 2x2 u8 TIFF expecting 4 bytes)
    let bomb_payload = vec![0u8; 1024 * 1024];
    let deflate_bomb = miniz_oxide::deflate::compress_to_vec_zlib(&bomb_payload, 9);
    let deflate_page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 1,
        description: None,
        raw_strip_data: deflate_bomb,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let deflate_tiff = encode_tiff_pages(&[deflate_page], false).unwrap();
    assert!(matches!(
        decode_bytes(&deflate_tiff, Some("bomb_deflate.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 3) LZW decompression bomb
    let lzw_bomb = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
        .encode(&bomb_payload)
        .unwrap();
    let lzw_page = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_LZW,
        predictor: 1,
        description: None,
        raw_strip_data: lzw_bomb,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let lzw_tiff = encode_tiff_pages(&[lzw_page], false).unwrap();
    assert!(matches!(
        decode_bytes(&lzw_tiff, Some("bomb_lzw.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 4) Sparse tile (TileByteCounts == 0) decodes cleanly as zeros
    let sparse_page = TiffWritePage {
        width: 8,
        height: 4,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![vec![99u8; 16], Vec::new()]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let sparse_tiff = encode_tiff_pages(&[sparse_page], false).unwrap();
    let dec_sparse = decode_bytes(&sparse_tiff, Some("sparse.tif")).unwrap();
    let PixelBuffer::U8(px) = &dec_sparse.planes[0].pixels else {
        panic!("expected U8");
    };
    assert_eq!(px.len(), 32);
    assert_eq!(px[0], 99);
    assert_eq!(px[4], 0);
    assert_eq!(px[31], 0);

    // 5) U12 with Predictor=3 must be rejected
    let bad_u12 = TiffWritePage {
        width: 4,
        height: 1,
        bits_per_sample: 12,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 3,
        description: None,
        raw_strip_data: pack_12bit_row(&[1, 2, 3, 4]),
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bad_u12_bytes = encode_tiff_pages(&[bad_u12], false).unwrap();
    assert!(matches!(
        decode_bytes(&bad_u12_bytes, Some("bad_u12.tif")),
        Err(CodecError::UnsupportedFormat(_))
    ));
}

#[test]
fn test_imagej_roi_and_hyperstack_security_regressions() {
    // 1) shape_roi_size = i32::MAX must return OutOfBounds without allocating
    let mut bad_shape = vec![0u8; 64];
    bad_shape[0..4].copy_from_slice(b"Iout");
    bad_shape[4..6].copy_from_slice(&228i16.to_be_bytes());
    bad_shape[6] = RoiType::Rect as u8;
    bad_shape[36..40].copy_from_slice(&i32::MAX.to_be_bytes());
    assert!(matches!(
        decode_roi(&bad_shape),
        Err(CodecError::OutOfBounds)
    ));

    // 2) Polygon with SUB_PIXEL_RESOLUTION flag but NO float payload before Header2
    // must NOT read Header2 bytes as f32 coordinates!
    let mut poly_no_f32 = vec![0u8; 64];
    poly_no_f32[0..4].copy_from_slice(b"Iout");
    poly_no_f32[4..6].copy_from_slice(&228i16.to_be_bytes());
    poly_no_f32[6] = RoiType::Polygon as u8;
    poly_no_f32[7] = 1; // Non-zero reserved byte must NOT turn Polygon (0) into Rect (1)
    poly_no_f32[8..10].copy_from_slice(&10i16.to_be_bytes()); // top
    poly_no_f32[10..12].copy_from_slice(&20i16.to_be_bytes()); // left
    poly_no_f32[12..14].copy_from_slice(&30i16.to_be_bytes()); // bottom
    poly_no_f32[14..16].copy_from_slice(&40i16.to_be_bytes()); // right
    poly_no_f32[16..18].copy_from_slice(&2u16.to_be_bytes()); // n_coords = 2
    poly_no_f32[50..52].copy_from_slice(&ROI_OPTION_SUB_PIXEL_RESOLUTION.to_be_bytes());
    // Header2 starts right after 2*2 + 2*2 = 8 bytes of integer coords -> offset 72
    poly_no_f32[60..64].copy_from_slice(&72i32.to_be_bytes());
    // Integer dx = [1, 5], dy = [2, 6]
    poly_no_f32.extend_from_slice(&1i16.to_be_bytes());
    poly_no_f32.extend_from_slice(&5i16.to_be_bytes());
    poly_no_f32.extend_from_slice(&2i16.to_be_bytes());
    poly_no_f32.extend_from_slice(&6i16.to_be_bytes());
    // 64-byte Header2 with C=3, Z=4, T=5 (makes total len > 64+8+16 so naive len check would read H2!)
    let mut h2 = [0u8; 64];
    h2[4..8].copy_from_slice(&3i32.to_be_bytes());
    h2[8..12].copy_from_slice(&4i32.to_be_bytes());
    h2[12..16].copy_from_slice(&5i32.to_be_bytes());
    poly_no_f32.extend_from_slice(&h2);

    let parsed = decode_roi(&poly_no_f32).unwrap();
    assert_eq!(parsed.roi_type, RoiType::Polygon);
    assert_eq!(parsed.coordinates, vec![(21.0, 12.0), (25.0, 16.0)]);
    assert_eq!(
        (parsed.c_position, parsed.z_position, parsed.t_position),
        (3, 4, 5)
    );

    // 3) ImageJ hyperstack with overflow dimensions must return OutOfBounds
    let bad_ij_desc =
        "ImageJ=1.54f\nimages=1000000000\nchannels=1000000\nslices=1000000\nframes=1\n";
    let bad_ij_page = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], Some(bad_ij_desc)).unwrap();
    let bad_ij_bytes = encode_tiff_pages(&[bad_ij_page], false).unwrap();
    assert!(matches!(
        decode_bytes(&bad_ij_bytes, Some("bad_ij.tif")),
        Err(CodecError::OutOfBounds)
    ));
}

#[test]
fn test_czi_security_and_downsampled_subblock_regressions() {
    // 1) Non-ASCII 9-byte <Color>#aéééa</Color> must not panic on UTF-8 slicing,
    // and <ExposureTime> converts ns -> ms consistently without a 1000x jump.
    let xml = r#"<ImageDocument><Metadata><Information><Image><Dimensions><Channels>
        <Channel Id="C0" Name="Ch0">
            <Color>#aéééa</Color>
            <ExposureTime>500</ExposureTime>
        </Channel>
        <Channel Id="C1" Name="Ch1">
            <Color>#FF112233</Color>
            <ExposureTime>50000000</ExposureTime>
        </Channel>
    </Channels></Dimensions></Image></Information></Metadata></ImageDocument>"#;
    let czi_bytes = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 2,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY8,
            compression: CZI_COMPRESSION_UNCOMPRESSED,
            payload: vec![1, 2, 3, 4],
        }],
        Some(xml),
    );
    let dec = decode_bytes(&czi_bytes, Some("utf8_color.czi")).unwrap();
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#aéééa"));
    assert!((dec.channels[0].exposure_ms.unwrap() - 0.0005).abs() < 1e-12);
    assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#112233"));
    assert!((dec.channels[1].exposure_ms.unwrap() - 50.0).abs() < 1e-9);

    // 2) Downsampled pyramidal subblock (size=8, stored_size=2): must decode 2x2 using stored_size
    let mut pyr_czi = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 2,
            height: 2,
            c: 0,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY8,
            compression: CZI_COMPRESSION_UNCOMPRESSED,
            payload: vec![10, 20, 30, 40],
        }],
        None,
    );
    // Patch logical `size` of X and Y in ZISRAWSUBBLOCK DV entry to 8 while keeping stored_size = 2
    for off in 0..pyr_czi.len().saturating_sub(20) {
        if (&pyr_czi[off..off + 4] == b"X\0\0\0" || &pyr_czi[off..off + 4] == b"Y\0\0\0")
            && i32::from_le_bytes(pyr_czi[off + 8..off + 12].try_into().unwrap()) == 2
            && i32::from_le_bytes(pyr_czi[off + 16..off + 20].try_into().unwrap()) == 2
        {
            pyr_czi[off + 8..off + 12].copy_from_slice(&8i32.to_le_bytes());
        }
    }
    let dec_pyr = decode_bytes(&pyr_czi, Some("pyramid.czi")).unwrap();
    assert_eq!((dec_pyr.size_x, dec_pyr.size_y), (2, 2));
    assert_eq!(
        dec_pyr.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40])
    );

    // 3) Huge C.start = i32::MAX must return OutOfBounds instead of OOM allocating 2^31 channels
    let huge_c = encode_synthetic_czi(
        &[SyntheticCziSubblock {
            width: 2,
            height: 2,
            c: i32::MAX,
            z: 0,
            t: 0,
            pixel_type: CZI_PIXEL_GRAY8,
            compression: CZI_COMPRESSION_UNCOMPRESSED,
            payload: vec![1, 2, 3, 4],
        }],
        None,
    );
    assert!(matches!(
        decode_bytes(&huge_c, Some("huge_c.czi")),
        Err(CodecError::OutOfBounds)
    ));
}

#[test]
fn test_ome_qptiff_gel_licor_zarr_and_sniff_regressions() {
    // 1) OME-TIFF Greek mu (U+03BC), external UUID skip, and huge SizeC OOM rejection
    let ome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="CompanionTest">
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8"
            SizeX="2" SizeY="2" SizeZ="1" SizeC="2" SizeT="1"
            PhysicalSizeX="0.5" PhysicalSizeXUnit="μm"
            PhysicalSizeY="0.5" PhysicalSizeYUnit="μm"
            PhysicalSizeZ="1.0" PhysicalSizeZUnit="reference_frame">
      <Channel ID="Channel:0:0" Name="C0"/>
      <Channel ID="Channel:0:1" Name="C1"/>
      <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="main.ome.tif">urn:uuid:0000</UUID>
      </TiffData>
      <TiffData FirstC="1" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="companion_c1.ome.tif">urn:uuid:0001</UUID>
      </TiffData>
    </Pixels>
  </Image>
</OME>"#;
    let ome_page = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], Some(ome_xml)).unwrap();
    let ome_bytes = encode_tiff_pages(&[ome_page], false).unwrap();
    let dec_ome = decode_bytes(&ome_bytes, Some("/data/main.ome.tif")).unwrap();
    assert_eq!(dec_ome.calibration.unit, "µm");
    assert_eq!(dec_ome.planes.len(), 1);
    assert_eq!(
        dec_ome
            .metadata
            .get("ome.external_companions")
            .map(String::as_str),
        Some("companion_c1.ome.tif")
    );

    let bad_ome_xml = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8"
        SizeX="2" SizeY="2" SizeZ="1" SizeC="9999999" SizeT="1"/></Image></OME>"#;
    let bad_ome_page = TiffWritePage::from_u8(2, 2, 1, &[1, 2, 3, 4], Some(bad_ome_xml)).unwrap();
    let bad_ome_bytes = encode_tiff_pages(&[bad_ome_page], false).unwrap();
    assert!(matches!(
        decode_bytes(&bad_ome_bytes, Some("huge_c.ome.tif")),
        Err(CodecError::OutOfBounds)
    ));

    // 2) QPTIFF nested <Name> inside <ScanProfile> must not clobber channel <Name>
    let qpi = r#"<PerkinElmer-QPI-ImageDescription>
        <Name>CD8</Name>
        <ScanProfile><Name>InternalScanProfile</Name></ScanProfile>
        <ExposureTime>500</ExposureTime>
    </PerkinElmer-QPI-ImageDescription>"#;
    let parsed_qpi = parse_qpi_xml(qpi).unwrap();
    assert_eq!(parsed_qpi.name.as_deref(), Some("CD8"));
    assert!((parsed_qpi.exposure_ms.unwrap() - 0.5).abs() < 1e-9);

    // 3) Cytiva .gel skips reduced-resolution thumbnail IFD and treats scale numerator=0 as 1.0
    let mut gel_tags = BTreeMap::new();
    gel_tags.insert(
        TAG_MD_FILE_TAG,
        TiffExtraTagValue::Long(vec![MD_FILE_TAG_SQRT as u32]),
    );
    gel_tags.insert(TAG_MD_SCALE_PIXEL, TiffExtraTagValue::Rational(0, 1));
    let gel_p0 = TiffWritePage {
        width: 2,
        height: 1,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: [10u16, 20u16]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        tile_size: None,
        tiles: None,
        extra_tags: gel_tags,
        sub_ifds: Vec::new(),
    };
    let mut thumb_tags = BTreeMap::new();
    thumb_tags.insert(TAG_NEW_SUBFILE_TYPE, TiffExtraTagValue::Long(vec![1]));
    let gel_thumb = TiffWritePage {
        width: 1,
        height: 1,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: 5u16.to_le_bytes().to_vec(),
        tile_size: None,
        tiles: None,
        extra_tags: thumb_tags.clone(),
        sub_ifds: Vec::new(),
    };
    let gel_bytes = encode_tiff_pages(&[gel_p0, gel_thumb], false).unwrap();
    let dec_gel = decode_bytes(&gel_bytes, Some("blot.gel")).unwrap();
    assert_eq!(dec_gel.planes.len(), 1);
    assert_eq!(
        dec_gel.planes[0].pixels,
        PixelBuffer::F32(vec![100.0, 400.0])
    );

    // 4) LI-COR TIFF skips reduced-resolution thumbnail IFD
    let licor_p0 = TiffWritePage::from_u16(2, 1, 1, &[10, 20], Some("LI-COR Odyssey 800")).unwrap();
    let mut licor_thumb = TiffWritePage::from_u16(1, 1, 1, &[5], None).unwrap();
    licor_thumb.extra_tags = thumb_tags;
    let licor_bytes = encode_tiff_pages(&[licor_p0, licor_thumb], false).unwrap();
    let dec_licor = decode_bytes(&licor_bytes, Some("odyssey.tif")).unwrap();
    assert_eq!(dec_licor.planes.len(), 1);

    // 5) OME-Zarr oversized shape rejected cleanly without OOM
    let zgroup = r#"{"zarr_format": 2}"#;
    let zattrs = r#"{"multiscales":[{"version":"0.4","axes":[
        {"name":"y","type":"space"},{"name":"x","type":"space"}],
        "datasets":[{"path":"0","coordinateTransformations":[{"type":"scale","scale":[1.0,1.0]}]}]}]}"#;
    let zarray_huge = r#"{"zarr_format":2,"shape":[1000000,1000000],"chunks":[64,64],
        "dtype":"<u2","compressor":null,"fill_value":0,"order":"C","filters":null,"dimension_separator":"/"}"#;
    let zarr_entries = vec![
        (".zgroup".to_string(), zgroup.as_bytes().to_vec()),
        (".zattrs".to_string(), zattrs.as_bytes().to_vec()),
        ("0/.zarray".to_string(), zarray_huge.as_bytes().to_vec()),
    ];
    assert!(matches!(
        decode_ome_zarr_memory(&zarr_entries, "huge.zarr"),
        Err(CodecError::OutOfBounds)
    ));

    // 6) Sniffing regressions:
    // 6a) Extensionless file named "gel" must NOT be misclassified as CytivaGel
    assert_eq!(
        sniff_format(b"random_non_tiff_bytes", Some("/tmp/gel")).format,
        DetectedFormat::Unknown
    );
    // 6b) Valid 16-bit TIFF exported from Bio-Rad Image Lab must stay Tiff, not BioRadScn
    let biorad_tif =
        encode_tiff_u16(2, 2, 1, &[1, 2, 3, 4], Some("Generated by Image Lab 6.1")).unwrap();
    assert_eq!(
        sniff_format(&biorad_tif, Some("blot.tif")).format,
        DetectedFormat::Tiff
    );
    // 6c) >64 KiB .zip ROI set & EOF-IFD0 Leica .scn sniffed accurately via seek-based sniff_path
    let tmp_base = std::env::temp_dir().join(format!("pixelogy_sniff_reg_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp_base);
    std::fs::create_dir_all(&tmp_base).unwrap();

    // Build >70 KiB ZIP whose `.roi` entry sits after a 70 KiB non-ROI entry
    let mut big_zip_cursor = Cursor::new(Vec::new());
    {
        let mut zw = zip::ZipWriter::new(&mut big_zip_cursor);
        let stored = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Stored);
        zw.start_file("padding.bin", stored).unwrap();
        zw.write_all(&vec![0x55u8; 72 * 1024]).unwrap();
        zw.start_file("cell_01.roi", stored).unwrap();
        let roi_bytes = encode_roi(&ImageJRoi {
            name: "cell_01".to_string(),
            roi_type: RoiType::Rect,
            top: 0,
            left: 0,
            bottom: 10,
            right: 10,
            ..ImageJRoi::default()
        })
        .unwrap();
        zw.write_all(&roi_bytes).unwrap();
        zw.finish().unwrap();
    }
    let big_zip_path = tmp_base.join("large_roiset.zip");
    std::fs::write(&big_zip_path, big_zip_cursor.into_inner()).unwrap();
    assert_eq!(
        sniff_path(&big_zip_path).unwrap().format,
        DetectedFormat::ImageJRoiZip
    );

    // Build genuine EOF-IFD0 Leica .scn (72 KiB pixel payload at offset 8, IFD0 beyond 64 KiB!)
    let mut eof_scn_bytes = Vec::new();
    let leica_desc = b"<scn xmlns=\"http://www.leica-microsystems.com/scn/2010/10/01\"/>\0";
    let px_len = 72 * 1024usize;
    let desc_off = 8 + px_len;
    let ifd0_off = desc_off + leica_desc.len();
    eof_scn_bytes.extend_from_slice(b"II");
    eof_scn_bytes.extend_from_slice(&42u16.to_le_bytes());
    eof_scn_bytes.extend_from_slice(&(ifd0_off as u32).to_le_bytes());
    eof_scn_bytes.resize(8 + px_len, 0);
    eof_scn_bytes.extend_from_slice(leica_desc);
    assert_eq!(eof_scn_bytes.len(), ifd0_off);
    assert!(ifd0_off > 65_536);
    eof_scn_bytes.extend_from_slice(&5u16.to_le_bytes());
    let push_le_tag = |buf: &mut Vec<u8>, tag: u16, ftype: u16, cnt: u32, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&ftype.to_le_bytes());
        buf.extend_from_slice(&cnt.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_le_tag(&mut eof_scn_bytes, 256, 4, 1, 256); // Width
    push_le_tag(&mut eof_scn_bytes, 257, 4, 1, 288); // Height
    push_le_tag(&mut eof_scn_bytes, 258, 3, 1, 8); // BitsPerSample
    push_le_tag(&mut eof_scn_bytes, 259, 3, 1, 1); // Compression
    push_le_tag(
        &mut eof_scn_bytes,
        270,
        2,
        leica_desc.len() as u32,
        desc_off as u32,
    ); // ImageDescription
    eof_scn_bytes.extend_from_slice(&0u32.to_le_bytes());
    // Also verify buffer-only sniff on truncated 64 KiB prefix falls back gracefully without panic
    assert_eq!(
        sniff_format(&eof_scn_bytes[..65_536], Some("eof_leica.scn")).format,
        DetectedFormat::LeicaScn
    );
    let eof_scn_path = tmp_base.join("eof_leica.scn");
    std::fs::write(&eof_scn_path, &eof_scn_bytes).unwrap();
    assert_eq!(
        sniff_path(&eof_scn_path).unwrap().format,
        DetectedFormat::LeicaScn
    );

    // Also test EOF-IFD0 OME-TIFF (>64 KiB before IFD0) via sniff_path with generic `.tif` extension
    let ome_desc = b"<OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\"/>\0";
    let mut eof_ome = Vec::new();
    let ome_desc_off = 8 + px_len;
    let ome_ifd0_off = ome_desc_off + ome_desc.len();
    eof_ome.extend_from_slice(b"II");
    eof_ome.extend_from_slice(&42u16.to_le_bytes());
    eof_ome.extend_from_slice(&(ome_ifd0_off as u32).to_le_bytes());
    eof_ome.resize(8 + px_len, 0);
    eof_ome.extend_from_slice(ome_desc);
    eof_ome.extend_from_slice(&4u16.to_le_bytes());
    push_le_tag(&mut eof_ome, 256, 4, 1, 256);
    push_le_tag(&mut eof_ome, 257, 4, 1, 288);
    push_le_tag(&mut eof_ome, 258, 3, 1, 8);
    push_le_tag(
        &mut eof_ome,
        270,
        2,
        ome_desc.len() as u32,
        ome_desc_off as u32,
    );
    eof_ome.extend_from_slice(&0u32.to_le_bytes());
    let eof_ome_path = tmp_base.join("eof_ome.tif");
    std::fs::write(&eof_ome_path, &eof_ome).unwrap();
    assert_eq!(
        sniff_path(&eof_ome_path).unwrap().format,
        DetectedFormat::OmeTiff
    );

    let _ = std::fs::remove_dir_all(&tmp_base);
}

#[test]
fn test_phase_b_svs_rgb_photometric_png_jpeg_gif_and_ome_companion_autoload() {
    let tmp = std::env::temp_dir().join(format!("pixelogy_phase_b_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    // 1) PNG 16-bit grayscale + pHYs calibration + 8-bit RGBA alpha stripping
    let mut png16_buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png16_buf, 2, 2);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Sixteen);
        enc.set_pixel_dims(Some(png::PixelDimensions {
            xppu: 2_000_000, // 0.5 um/px
            yppu: 2_000_000,
            unit: png::Unit::Meter,
        }));
        let mut w = enc.write_header().unwrap();
        let data: Vec<u8> = [100u16, 2000, 40000, 65000]
            .iter()
            .flat_map(|v| v.to_be_bytes())
            .collect();
        w.write_image_data(&data).unwrap();
    }
    assert_eq!(
        sniff_format(&png16_buf, Some("blot16.png")).format,
        DetectedFormat::Png
    );
    let dec_png16 = decode_bytes(&png16_buf, Some("blot16.png")).unwrap();
    assert_eq!(dec_png16.source_pixel_type, PixelType::U16);
    assert_eq!(dec_png16.effective_bit_depth, 16);
    assert!((dec_png16.calibration.size_x.unwrap() - 0.5).abs() < 1e-6);
    assert_eq!(
        dec_png16.planes[0].pixels,
        PixelBuffer::U16(vec![100, 2000, 40000, 65000])
    );

    let mut png_rgba_buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut png_rgba_buf, 2, 1);
        enc.set_color(png::ColorType::Rgba);
        enc.set_depth(png::BitDepth::Eight);
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[10, 20, 30, 255, 40, 50, 60, 255])
            .unwrap();
    }
    let dec_rgba = decode_bytes(&png_rgba_buf, Some("ihc.png")).unwrap();
    assert_eq!(dec_rgba.size_c, 3);
    assert_eq!(
        dec_rgba.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40, 50, 60])
    );

    // 2) Standalone JPEG decode
    let (jpeg_standalone, _, _) = make_minimal_jpeg_8x8_rgb();
    assert_eq!(
        sniff_format(&jpeg_standalone, Some("colony.jpg")).format,
        DetectedFormat::Jpeg
    );
    let dec_jpg = decode_bytes(&jpeg_standalone, Some("colony.jpg")).unwrap();
    assert_eq!(dec_jpg.format, DetectedFormat::Jpeg);
    assert_eq!((dec_jpg.size_x, dec_jpg.size_y, dec_jpg.size_c), (8, 8, 3));

    // 3) Grayscale GIF decode (must preserve 1-channel u8, not bloat to 3-channel RGB)
    let mut gif_buf = Vec::new();
    {
        let palette = [0u8, 0, 0, 128, 128, 128, 240, 240, 240, 255, 255, 255];
        let mut enc = gif::Encoder::new(&mut gif_buf, 2, 2, &palette).unwrap();
        let frame = gif::Frame::from_indexed_pixels(2, 2, [0, 1, 2, 3], None);
        enc.write_frame(&frame).unwrap();
    }
    assert_eq!(
        sniff_format(&gif_buf, Some("gel.gif")).format,
        DetectedFormat::Gif
    );
    let dec_gif = decode_bytes(&gif_buf, Some("gel.gif")).unwrap();
    assert_eq!(dec_gif.format, DetectedFormat::Gif);
    assert_eq!(dec_gif.size_c, 1);
    assert_eq!(dec_gif.planes[0].samples_per_pixel, 1);
    assert_eq!(
        dec_gif.planes[0].pixels,
        PixelBuffer::U8(vec![0, 128, 240, 255])
    );

    // 4) Companion OME-TIFF sibling auto-loading + path traversal rejection
    let comp_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="SiblingStack">
    <Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="uint8"
            SizeX="2" SizeY="2" SizeZ="1" SizeC="2" SizeT="1">
      <Channel ID="Channel:0:0" Name="Ch0"/>
      <Channel ID="Channel:0:1" Name="Ch1"/>
      <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="stack_C0.ome.tif">urn:uuid:0000</UUID>
      </TiffData>
      <TiffData FirstC="1" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="stack_C1.ome.tif">urn:uuid:0001</UUID>
      </TiffData>
      <TiffData FirstC="1" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="../escape.ome.tif">urn:uuid:0002</UUID>
      </TiffData>
    </Pixels>
  </Image>
</OME>"#;
    let c0_page = TiffWritePage::from_u8(2, 2, 1, &[10, 20, 30, 40], Some(comp_xml)).unwrap();
    let c1_page = TiffWritePage::from_u8(2, 2, 1, &[110, 120, 130, 140], None).unwrap();
    let c0_path = tmp.join("stack_C0.ome.tif");
    let c1_path = tmp.join("stack_C1.ome.tif");
    std::fs::write(&c0_path, encode_tiff_pages(&[c0_page], false).unwrap()).unwrap();
    std::fs::write(&c1_path, encode_tiff_pages(&[c1_page], false).unwrap()).unwrap();

    let loaded = decode_path(&c0_path).unwrap();
    assert_eq!(loaded.planes.len(), 2);
    assert_eq!(loaded.planes[0].c, 0);
    assert_eq!(
        loaded.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40])
    );
    assert_eq!(loaded.planes[1].c, 1);
    assert_eq!(
        loaded.planes[1].pixels,
        PixelBuffer::U8(vec![110, 120, 130, 140])
    );
    assert_eq!(
        loaded
            .metadata
            .get("ome.loaded_companions")
            .map(String::as_str),
        Some("stack_C1.ome.tif")
    );
    assert_eq!(
        loaded
            .metadata
            .get("ome.external_companions")
            .map(String::as_str),
        Some("../escape.ome.tif")
    );

    // 5) Real-data regression checks when `/tmp/pixelogy-real-data/` is present on disk
    let svs_path = std::path::Path::new("/tmp/pixelogy-real-data/histology/CMU-1-Small-Region.svs");
    if svs_path.is_file() {
        let svs = decode_path(svs_path).unwrap();
        assert_eq!(svs.format, DetectedFormat::AperioSvs);
        let PixelBuffer::U8(px) = &svs.planes[0].pixels else {
            panic!("Expected U8 RGB SVS pixels");
        };
        let w = svs.size_x as usize;
        // (100, 100) is neutral white glass (~243, 243, 243); (1100, 1400) is H&E tissue (~168, 124, 154)
        let off_glass = (100 * w + 100) * 3;
        let (gr, gg, gb) = (px[off_glass], px[off_glass + 1], px[off_glass + 2]);
        assert!(
            gr >= 235 && gg >= 235 && gb >= 235 && gr.abs_diff(gg) <= 10 && gg.abs_diff(gb) <= 10,
            "SVS glass background at (100,100) must be neutral white (~243), got RGB=({gr},{gg},{gb})"
        );
        let off_he = (1400 * w + 1100) * 3;
        let (tr, tg, tb) = (px[off_he], px[off_he + 1], px[off_he + 2]);
        assert!(
            tr > tg && tb > tg,
            "SVS H&E tissue at (1100,1400) must be pink/purple (R,B > G), got RGB=({tr},{tg},{tb})"
        );
    }

    let real_rasters = [
        (
            "/tmp/pixelogy-real-data/histology/ihc_hdab.png",
            DetectedFormat::Png,
        ),
        (
            "/tmp/pixelogy-real-data/assays/Cell_Colony.jpg",
            DetectedFormat::Jpeg,
        ),
        (
            "/tmp/pixelogy-real-data/assays/embryos.jpg",
            DetectedFormat::Jpeg,
        ),
        ("/tmp/pixelogy-real-data/blot/gel.gif", DetectedFormat::Gif),
        (
            "/tmp/pixelogy-real-data/assays/blobs.gif",
            DetectedFormat::Gif,
        ),
        (
            "/tmp/pixelogy-real-data/fluorescence/FluorescentCells.jpg",
            DetectedFormat::Jpeg,
        ),
        (
            "/tmp/pixelogy-real-data/blot/Dot_Blot.jpg",
            DetectedFormat::Jpeg,
        ),
    ];
    for (p_str, expected_fmt) in real_rasters {
        let p = std::path::Path::new(p_str);
        if p.is_file() {
            assert_eq!(sniff_path(p).unwrap().format, expected_fmt);
            let dec = decode_path(p).unwrap();
            assert_eq!(dec.format, expected_fmt);
            assert!(dec.size_x > 0 && dec.size_y > 0 && !dec.planes.is_empty());
        }
    }

    let ome_comp =
        std::path::Path::new("/tmp/pixelogy-real-data/fluorescence/tubhiswt_C0_TP0.ome.tif");
    if ome_comp.is_file() {
        let dec_ome = decode_path(ome_comp).unwrap();
        assert_eq!(dec_ome.format, DetectedFormat::OmeTiff);
        assert!(dec_ome.planes.iter().any(|p| p.c == 0));
        assert!(
            dec_ome.planes.iter().any(|p| p.c == 1),
            "Companion OME-TIFF C1 sibling must auto-load"
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

// ----------------------------------------------------------------------------
// 15. Real-World 1,088-File Benchmark Edge Cases (Signed i8, Single-Strip Planar, Large SVS)
// ----------------------------------------------------------------------------

#[test]
fn test_signed_8bit_tiff_and_ome_tiff_with_predictor() {
    let raw_i8: Vec<i8> = vec![-128, -1, 0, 42, 127, -64, 15, -15];
    let raw_u8: Vec<u8> = raw_i8.iter().map(|&v| v as u8).collect();
    let expected_i16: Vec<i16> = raw_i8.iter().map(|&v| i16::from(v)).collect();

    // 1) Uncompressed signed 8-bit classic TIFF
    let page = TiffWritePage {
        width: 4,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: raw_u8.clone(),
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let bytes = encode_tiff_pages(&[page], false).unwrap();
    let dec = decode_bytes(&bytes, Some("signed8.tif")).unwrap();
    assert_eq!(dec.source_pixel_type, PixelType::I16);
    assert_eq!(dec.effective_bit_depth, 8);
    assert_eq!(dec.planes[0].effective_bit_depth, 8);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::I16(expected_i16.clone()));

    // 2) Signed 8-bit TIFF with Predictor=2 horizontal differencing
    let mut diff_bytes = raw_u8.clone();
    for row in 0..2usize {
        let base = row * 4;
        for col in (1..4).rev() {
            diff_bytes[base + col] =
                diff_bytes[base + col].wrapping_sub(diff_bytes[base + col - 1]);
        }
    }
    let page_pred = TiffWritePage {
        width: 4,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 2,
        description: None,
        raw_strip_data: diff_bytes,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_pred = decode_bytes(
        &encode_tiff_pages(&[page_pred], false).unwrap(),
        Some("signed8_pred.tif"),
    )
    .unwrap();
    assert_eq!(dec_pred.source_pixel_type, PixelType::I16);
    assert_eq!(dec_pred.effective_bit_depth, 8);
    assert_eq!(
        dec_pred.planes[0].pixels,
        PixelBuffer::I16(expected_i16.clone())
    );

    // 3) OME-TIFF Type="int8" with 2 channels
    let ome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0" Name="Signed8Ome">
    <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="int8"
            SizeX="4" SizeY="2" SizeZ="1" SizeC="2" SizeT="1">
      <Channel ID="Channel:0:0" Name="Ch0"/>
      <Channel ID="Channel:0:1" Name="Ch1"/>
      <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"/>
      <TiffData FirstC="1" FirstZ="0" FirstT="0" IFD="1" PlaneCount="1"/>
    </Pixels>
  </Image>
</OME>"#;
    let p0 = TiffWritePage {
        width: 4,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some(ome_xml.to_string()),
        raw_strip_data: raw_u8.clone(),
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let ch1_i8: Vec<i8> = vec![-10, -20, -30, -40, 10, 20, 30, 40];
    let p1 = TiffWritePage {
        width: 4,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 2,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: ch1_i8.iter().map(|&v| v as u8).collect(),
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let dec_ome = decode_bytes(
        &encode_tiff_pages(&[p0, p1], false).unwrap(),
        Some("signed8.ome.tif"),
    )
    .unwrap();
    assert_eq!(dec_ome.format, DetectedFormat::OmeTiff);
    assert_eq!(dec_ome.source_pixel_type, PixelType::I16);
    assert_eq!(dec_ome.effective_bit_depth, 8);
    assert_eq!(dec_ome.planes.len(), 2);
    assert_eq!(dec_ome.planes[0].pixels, PixelBuffer::I16(expected_i16));
    assert_eq!(
        dec_ome.planes[1].pixels,
        PixelBuffer::I16(ch1_i8.iter().map(|&v| i16::from(v)).collect())
    );
}

#[test]
fn test_single_strip_planar_config_2_little_and_big_endian() {
    // 3 planes of 3x2 u16 laid out sequentially inside a single strip (PlanarConfiguration=2)
    let p0: Vec<u16> = vec![100, 101, 102, 103, 104, 105];
    let p1: Vec<u16> = vec![200, 201, 202, 203, 204, 205];
    let p2: Vec<u16> = vec![300, 301, 302, 303, 304, 305];
    let mut expected_interleaved = Vec::with_capacity(18);
    for i in 0..6 {
        expected_interleaved.push(p0[i]);
        expected_interleaved.push(p1[i]);
        expected_interleaved.push(p2[i]);
    }

    // 1) Little-endian single-strip PlanarConfiguration=2 (uncompressed + deflate-compressed)
    let mut planar_le = Vec::new();
    for &v in p0.iter().chain(p1.iter()).chain(p2.iter()) {
        planar_le.extend_from_slice(&v.to_le_bytes());
    }
    let mut page_le = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: None,
        raw_strip_data: planar_le.clone(),
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    page_le
        .extra_tags
        .insert(TAG_PLANAR_CONFIGURATION, TiffExtraTagValue::Short(vec![2]));
    let dec_le = decode_bytes(
        &encode_tiff_pages(&[page_le], false).unwrap(),
        Some("planar_le.tif"),
    )
    .unwrap();
    assert_eq!(dec_le.planes[0].samples_per_pixel, 3);
    assert_eq!(
        dec_le.planes[0].pixels,
        PixelBuffer::U16(expected_interleaved.clone())
    );

    let compressed = miniz_oxide::deflate::compress_to_vec_zlib(&planar_le, 6);
    let mut page_deflate = TiffWritePage {
        width: 3,
        height: 2,
        bits_per_sample: 16,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_DEFLATE,
        predictor: 1,
        description: None,
        raw_strip_data: compressed,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    page_deflate
        .extra_tags
        .insert(TAG_PLANAR_CONFIGURATION, TiffExtraTagValue::Short(vec![2]));
    let dec_def = decode_bytes(
        &encode_tiff_pages(&[page_deflate], false).unwrap(),
        Some("planar_deflate.tif"),
    )
    .unwrap();
    assert_eq!(
        dec_def.planes[0].pixels,
        PixelBuffer::U16(expected_interleaved.clone())
    );

    // 2) Big-endian (`MM`) ImageJ single-strip PlanarConfiguration=2 (mirrors NIH Composite.tif)
    let mut planar_be = Vec::new();
    for &v in p0.iter().chain(p1.iter()).chain(p2.iter()) {
        planar_be.extend_from_slice(&v.to_be_bytes());
    }
    let ij_desc = b"ImageJ=1.38n\nchannels=3\n\0";
    let mut mm = Vec::new();
    mm.extend_from_slice(b"MM");
    mm.extend_from_slice(&42u16.to_be_bytes());
    // Out-of-line payloads start at offset 8: BPS (6B), Desc, StripData
    let bps_off = 8u32;
    let desc_off = bps_off + 6;
    let data_off = desc_off + (ij_desc.len() as u32) + ((ij_desc.len() % 2) as u32);
    let ifd_off = data_off + (planar_be.len() as u32);
    mm.extend_from_slice(&ifd_off.to_be_bytes());
    for _ in 0..3 {
        mm.extend_from_slice(&16u16.to_be_bytes());
    }
    mm.extend_from_slice(ij_desc);
    if ij_desc.len() % 2 != 0 {
        mm.push(0);
    }
    mm.extend_from_slice(&planar_be);
    assert_eq!(mm.len(), ifd_off as usize);

    // Write 10-entry big-endian IFD
    let entries: Vec<(u16, u16, u32, [u8; 4])> = vec![
        (256, 4, 1, 3u32.to_be_bytes()),                        // ImageWidth
        (257, 4, 1, 2u32.to_be_bytes()),                        // ImageLength
        (258, 3, 3, bps_off.to_be_bytes()),                     // BitsPerSample
        (259, 3, 1, [0, 1, 0, 0]),                              // Compression=1
        (262, 3, 1, [0, 1, 0, 0]),                              // Photometric=1
        (270, 2, ij_desc.len() as u32, desc_off.to_be_bytes()), // ImageDescription
        (273, 4, 1, data_off.to_be_bytes()),                    // StripOffsets (len=1!)
        (277, 3, 1, [0, 3, 0, 0]),                              // SamplesPerPixel=3
        (278, 4, 1, 2u32.to_be_bytes()),                        // RowsPerStrip=2
        (279, 4, 1, (planar_be.len() as u32).to_be_bytes()),    // StripByteCounts (len=1!)
        (284, 3, 1, [0, 2, 0, 0]),                              // PlanarConfiguration=2
    ];
    mm.extend_from_slice(&(entries.len() as u16).to_be_bytes());
    for (tag, ft, cnt, val) in entries {
        mm.extend_from_slice(&tag.to_be_bytes());
        mm.extend_from_slice(&ft.to_be_bytes());
        mm.extend_from_slice(&cnt.to_be_bytes());
        mm.extend_from_slice(&val);
    }
    mm.extend_from_slice(&0u32.to_be_bytes());

    let dec_mm = decode_bytes(&mm, Some("Composite_be.tif")).unwrap();
    assert_eq!(dec_mm.format, DetectedFormat::ImageJTiff);
    assert_eq!((dec_mm.size_x, dec_mm.size_y, dec_mm.size_c), (3, 2, 3));
    assert_eq!(dec_mm.planes.len(), 3);
    for (ch, expected) in [p0.as_slice(), p1.as_slice(), p2.as_slice()]
        .into_iter()
        .enumerate()
    {
        assert_eq!(dec_mm.planes[ch].c, ch);
        assert_eq!(dec_mm.planes[ch].samples_per_pixel, 1);
        assert_eq!(
            dec_mm.planes[ch].pixels,
            PixelBuffer::U16(expected.to_vec())
        );
    }
}

#[test]
fn test_aperio_svs_large_level0_automatic_pyramid_fallback() {
    // Level 0 declares 16000x18000x3 = 864 MB (> 512 MiB MAX_DECODED_IMAGE_BYTES)
    let level0 = TiffWritePage {
        width: 16_000,
        height: 18_000,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some(
            "Aperio Image Library v12.0\r\n16000x18000|AppMag = 40|MPP = 0.25".to_string(),
        ),
        raw_strip_data: Vec::new(),
        tile_size: Some((256, 256)),
        tiles: Some(vec![vec![0u8; 4]]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    // IFD 1: non-tiled thumbnail
    let thumb = TiffWritePage::from_u8(2, 2, 3, &[10u8; 12], Some("Aperio thumbnail")).unwrap();
    // IFD 2: Level 1 pyramid (4x4, fits comfortably)
    let level1_px: Vec<u8> = (0u8..48).collect();
    let level1 = TiffWritePage {
        width: 4,
        height: 4,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0 -> 4x4".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![level1_px.clone()]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    // IFD 3: Level 2 pyramid (2x2)
    let level2 = TiffWritePage {
        width: 2,
        height: 2,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0 -> 2x2".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((2, 2)),
        tiles: Some(vec![vec![200u8; 12]]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };

    let svs_bytes = encode_tiff_pages(&[level0, thumb, level1, level2], false).unwrap();
    let dec = decode_bytes(&svs_bytes, Some("huge_wsi.svs")).unwrap();
    assert_eq!(dec.format, DetectedFormat::AperioSvs);
    assert_eq!((dec.size_x, dec.size_y), (4, 4));
    assert_eq!((dec.planes[0].width, dec.planes[0].height), (4, 4));
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U8(level1_px));
    assert_eq!(dec.pyramid_levels.len(), 3);
    assert_eq!(
        (dec.pyramid_levels[0].width, dec.pyramid_levels[0].height),
        (16_000, 18_000)
    );
    assert_eq!(
        dec.metadata
            .get("svs.decoded_pyramid_level")
            .map(String::as_str),
        Some("1")
    );
    assert_eq!(
        dec.metadata.get("svs.full_res_width").map(String::as_str),
        Some("16000")
    );
    assert_eq!(
        dec.metadata.get("svs.full_res_height").map(String::as_str),
        Some("18000")
    );
    assert!((dec.calibration.size_x.unwrap() - 0.25 * (16_000.0 / 4.0)).abs() < 1e-6);
    assert!((dec.calibration.size_y.unwrap() - 0.25 * (18_000.0 / 4.0)).abs() < 1e-6);
}

#[test]
fn test_public_benchmark_five_real_world_edge_cases() {
    let bench_root = std::path::Path::new("/tmp/pixelogy-public-benchmark");
    if !bench_root.is_dir() {
        return;
    }

    // 1) All 3 signed 8-bit OME-TIFFs (`SampleFormat=2, BitsPerSample=8`)
    for (rel, expected_planes) in [
        ("ome_tiff_2016_06/artificial/multi-channel.ome.tif", 3usize),
        (
            "ome_tiff_2016_06/artificial/multi-channel-z-series.ome.tif",
            15usize,
        ),
        (
            "ome_tiff_2016_06/artificial/multi-channel-4D-series.ome.tif",
            105usize,
        ),
    ] {
        let p = bench_root.join(rel);
        if p.is_file() {
            let dec = decode_path(&p).unwrap_or_else(|e| panic!("Failed to decode {rel}: {e}"));
            assert_eq!(dec.format, DetectedFormat::OmeTiff);
            assert_eq!(dec.source_pixel_type, PixelType::I16);
            assert_eq!(dec.effective_bit_depth, 8);
            assert_eq!(dec.planes.len(), expected_planes);
            let PixelBuffer::I16(vals) = &dec.planes[0].pixels else {
                panic!("Expected I16 buffer for signed 8-bit {rel}");
            };
            let min_v = *vals.iter().min().unwrap();
            let max_v = *vals.iter().max().unwrap();
            assert_eq!(min_v, -1, "Expected negative i8 value preserved in {rel}");
            assert!(max_v > 50 && max_v <= 127);
        }
    }

    // 2) NIH ImageJ `Composite.tif` (big-endian single-strip PlanarConfiguration=2)
    let comp_path = bench_root.join("nih_imagej/Composite.tif");
    if comp_path.is_file() {
        let dec = decode_path(&comp_path).unwrap();
        assert_eq!(dec.format, DetectedFormat::ImageJTiff);
        assert_eq!((dec.size_x, dec.size_y, dec.size_c), (171, 140, 3));
        assert_eq!(dec.planes.len(), 3);
        for (ch, (exp_min, exp_max)) in [(37u16, 3833u16), (34, 3696), (33, 3931)]
            .into_iter()
            .enumerate()
        {
            assert_eq!(dec.planes[ch].c, ch);
            assert_eq!(dec.planes[ch].samples_per_pixel, 1);
            let PixelBuffer::U16(vals) = &dec.planes[ch].pixels else {
                panic!("Expected U16 buffer for Composite.tif channel {ch}");
            };
            assert_eq!(vals.len(), 171 * 140);
            let ch_min = *vals.iter().min().unwrap();
            let ch_max = *vals.iter().max().unwrap();
            assert_eq!(
                (ch_min, ch_max),
                (exp_min, exp_max),
                "Channel {ch} mismatch in Composite.tif"
            );
        }
    }

    // 3) Aperio `JP2K-33003-1.svs` (807 MB Level-0 -> automatic Level-1 fallback + H&E color check)
    let jp2k_path = bench_root.join("openslide_aperio/JP2K-33003-1.svs");
    if jp2k_path.is_file() {
        let dec = decode_path(&jp2k_path).unwrap();
        assert_eq!(dec.format, DetectedFormat::AperioSvs);
        assert_eq!((dec.size_x, dec.size_y), (3843, 4374));
        assert_eq!(dec.pyramid_levels.len(), 3);
        assert_eq!(
            (dec.pyramid_levels[0].width, dec.pyramid_levels[0].height),
            (15_374, 17_497)
        );
        assert_eq!(
            dec.metadata
                .get("svs.decoded_pyramid_level")
                .map(String::as_str),
            Some("1")
        );
        assert_eq!(
            dec.metadata.get("svs.full_res_width").map(String::as_str),
            Some("15374")
        );
        assert_eq!(
            dec.metadata.get("svs.full_res_height").map(String::as_str),
            Some("17497")
        );
        let PixelBuffer::U8(px) = &dec.planes[0].pixels else {
            panic!("Expected U8 RGB buffer for JP2K-33003-1.svs");
        };
        assert_eq!(px.len(), 3843 * 4374 * 3);

        // Compare top-1% brightest glass pixels and overall mean RGB against IFD[1] JPEG thumbnail
        // to confirm true neutral-white glass & pink/purple H&E (zero YCbCr/RGB color shift).
        let mut r_sum = 0u64;
        let mut g_sum = 0u64;
        let mut b_sum = 0u64;
        let mut bright_neutral_count = 0usize;
        let n_px = px.len() / 3;
        for rgb in px.chunks_exact(3) {
            r_sum += u64::from(rgb[0]);
            g_sum += u64::from(rgb[1]);
            b_sum += u64::from(rgb[2]);
            if rgb[0] >= 225
                && rgb[1] >= 225
                && rgb[2] >= 225
                && rgb[0].abs_diff(rgb[1]) <= 15
                && rgb[1].abs_diff(rgb[2]) <= 15
            {
                bright_neutral_count += 1;
            }
        }
        let mr = r_sum as f64 / n_px as f64;
        let mg = g_sum as f64 / n_px as f64;
        let mb = b_sum as f64 / n_px as f64;
        assert!(
            bright_neutral_count > 10_000,
            "JP2K-33003-1.svs must have neutral white glass pixels (>=225), got count={bright_neutral_count}, mean RGB=({mr:.1},{mg:.1},{mb:.1})"
        );
        // Cross-check against IFD[1] JPEG thumbnail of the exact same slide
        let raw_bytes = std::fs::read(&jp2k_path).unwrap();
        let doc = pixelogy_codecs::tiff_io::TiffDocument::parse(&raw_bytes).unwrap();
        let thumb =
            pixelogy_codecs::tiff_io::decode_ifd_plane(&raw_bytes, &doc.ifds[1], 0, 0, 0, None)
                .unwrap();
        let PixelBuffer::U8(tpx) = &thumb.pixels else {
            panic!("Expected U8 thumbnail");
        };
        let tn = tpx.len() / 3;
        let tmr = tpx.chunks_exact(3).map(|c| u64::from(c[0])).sum::<u64>() as f64 / tn as f64;
        let tmg = tpx.chunks_exact(3).map(|c| u64::from(c[1])).sum::<u64>() as f64 / tn as f64;
        let tmb = tpx.chunks_exact(3).map(|c| u64::from(c[2])).sum::<u64>() as f64 / tn as f64;
        assert!(
            (mr - tmr).abs() < 15.0 && (mg - tmg).abs() < 15.0 && (mb - tmb).abs() < 15.0,
            "JP2K-33003-1.svs Level-1 mean RGB ({mr:.1},{mg:.1},{mb:.1}) drifted from JPEG thumbnail ({tmr:.1},{tmg:.1},{tmb:.1}) — possible YCbCr color bug!"
        );
    }
}

// ----------------------------------------------------------------------------
// 16. Dynamic Multi-Resolution WSI Pyramid Tile Streaming Tests
// ----------------------------------------------------------------------------

#[test]
fn test_wsi_pyramid_inspection_and_bounded_tile_streaming() {
    use pixelogy_codecs::{
        inspect_pyramid_levels_bytes, inspect_pyramid_levels_path, read_pyramid_tile_bytes,
        read_pyramid_tile_path,
    };

    // Build a 2-level tiled Aperio SVS pyramid:
    //   Level 0: 8x8 RGB tiled 4x4 (4 tiles: (0,0), (1,0), (0,1), (1,1)) with unique per-tile colors
    //   IFD 1: non-tiled thumbnail (must be excluded from pyramid_levels)
    //   Level 1: 4x4 RGB tiled 4x4 (1 tile, downsample = 2.0)
    let make_solid_tile = |r: u8, g: u8, b: u8| -> Vec<u8> {
        let mut out = Vec::with_capacity(4 * 4 * 3);
        for _ in 0..16 {
            out.extend_from_slice(&[r, g, b]);
        }
        out
    };
    let level0 = TiffWritePage {
        width: 8,
        height: 8,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0|MPP = 0.25".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![
            make_solid_tile(10, 20, 30),    // tile (0,0)
            make_solid_tile(40, 50, 60),    // tile (1,0)
            make_solid_tile(70, 80, 90),    // tile (0,1)
            make_solid_tile(100, 110, 120), // tile (1,1)
        ]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let thumb = TiffWritePage::from_u8(2, 2, 3, &[250u8; 12], Some("Aperio thumbnail")).unwrap();
    let level1 = TiffWritePage {
        width: 4,
        height: 4,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: COMPRESSION_NONE,
        predictor: 1,
        description: Some("Aperio Image Library v12.0 -> 4x4".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((4, 4)),
        tiles: Some(vec![make_solid_tile(200, 150, 100)]),
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let svs_bytes = encode_tiff_pages(&[level0, thumb, level1], false).unwrap();

    let levels = inspect_pyramid_levels_bytes(&svs_bytes, Some("slide.svs")).unwrap();
    assert_eq!(levels.len(), 2);
    assert_eq!(
        (levels[0].level, levels[0].width, levels[0].height),
        (0, 8, 8)
    );
    assert!((levels[0].downsample - 1.0).abs() < 1e-6);
    assert_eq!(
        (levels[1].level, levels[1].width, levels[1].height),
        (1, 4, 4)
    );
    assert!((levels[1].downsample - 2.0).abs() < 1e-6);

    // Read tile (1, 1) at size 4 from Level 0 -> must return [100, 110, 120] across 4x4
    let t11 = read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 1, 1, 4).unwrap();
    assert_eq!((t11.width, t11.height, t11.samples_per_pixel), (4, 4, 3));
    assert_eq!(t11.pixels, PixelBuffer::U8(make_solid_tile(100, 110, 120)));

    // Cross-tile crop: tile_size = 6 at (0, 0) spans all 4 native 4x4 tiles!
    let cross = read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 0, 0, 6).unwrap();
    assert_eq!((cross.width, cross.height), (6, 6));
    let PixelBuffer::U8(cpx) = &cross.pixels else {
        panic!("Expected U8 pixels");
    };
    // Pixel (0,0) from tile (0,0) = (10,20,30); pixel (5,0) from tile (1,0) = (40,50,60);
    // pixel (0,5) from tile (0,1) = (70,80,90); pixel (5,5) from tile (1,1) = (100,110,120).
    assert_eq!(&cpx[0..3], &[10, 20, 30]);
    assert_eq!(&cpx[5 * 3..5 * 3 + 3], &[40, 50, 60]);
    assert_eq!(&cpx[(5 * 6) * 3..(5 * 6) * 3 + 3], &[70, 80, 90]);
    assert_eq!(&cpx[(5 * 6 + 5) * 3..(5 * 6 + 5) * 3 + 3], &[100, 110, 120]);

    // Edge tile crop: tile (1, 0) at tile_size = 6 -> clamped to 2x6
    let edge = read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 1, 0, 6).unwrap();
    assert_eq!((edge.width, edge.height), (2, 6));

    // Level 1 tile (0, 0)
    let l1 = read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 1, 0, 0, 4).unwrap();
    assert_eq!((l1.level, l1.width, l1.height), (1, 4, 4));
    assert_eq!(l1.pixels, PixelBuffer::U8(make_solid_tile(200, 150, 100)));

    // Out-of-bounds level, tile coords, and invalid tile_size must fail cleanly
    assert!(matches!(
        read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 2, 0, 0, 4),
        Err(CodecError::OutOfBounds)
    ));
    assert!(matches!(
        read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 2, 0, 4),
        Err(CodecError::OutOfBounds)
    ));
    assert!(matches!(
        read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 0, 0, 0),
        Err(CodecError::OutOfBounds)
    ));
    assert!(matches!(
        read_pyramid_tile_bytes(&svs_bytes, Some("slide.svs"), 0, 0, 0, 8192),
        Err(CodecError::OutOfBounds)
    ));

    // Path-based API roundtrip
    let tmp_path =
        std::env::temp_dir().join(format!("pixelogy_pyramid_test_{}.svs", std::process::id()));
    std::fs::write(&tmp_path, &svs_bytes).unwrap();
    let path_levels = inspect_pyramid_levels_path(&tmp_path).unwrap();
    assert_eq!(path_levels.len(), 2);
    let path_tile = read_pyramid_tile_path(&tmp_path, 1, 0, 0, 4).unwrap();
    assert_eq!(
        path_tile.pixels,
        PixelBuffer::U8(make_solid_tile(200, 150, 100))
    );
    let _ = std::fs::remove_file(&tmp_path);

    // Live gigapixel WSI proof: stream a single 512x512 Level-0 tile directly from the 807 MB
    // JP2K-33003-1.svs WITHOUT allocating Level 0 (which exceeds MAX_DECODED_IMAGE_BYTES)!
    let jp2k_path =
        std::path::Path::new("/tmp/pixelogy-public-benchmark/openslide_aperio/JP2K-33003-1.svs");
    if jp2k_path.is_file() {
        let lvls = inspect_pyramid_levels_path(jp2k_path).unwrap();
        assert_eq!(lvls.len(), 3);
        assert_eq!((lvls[0].width, lvls[0].height), (15_374, 17_497));
        let l0_tile = read_pyramid_tile_path(jp2k_path, 0, 10, 10, 512).unwrap();
        assert_eq!(
            (l0_tile.level, l0_tile.width, l0_tile.height),
            (0, 512, 512)
        );
        assert_eq!(l0_tile.pixels.byte_len(), 512 * 512 * 3);
    }
}

#[test]
fn test_svs_structural_pyramid_rejects_blank_description_barcode_and_untiled_wsi_associated_ifds() {
    // Construct a 640x480 tiled SVS base (>512px) with:
    // - IFD 1: untiled 320x240 thumbnail (blank description) -> rejected
    // - IFD 2: tiled 320x240 true pyramid level (same 4:3 aspect ratio) -> accepted
    // - IFD 3: tiled 320x80 barcode/label with blank description (4:1 aspect != 4:3) -> rejected
    // - IFD 4: untiled 160x120 macro with blank description -> rejected because base > 512px
    let make_tiled_page = |w: u32, h: u32, tw: u32, th: u32, desc: Option<&str>| -> TiffWritePage {
        let cols = w.div_ceil(tw);
        let rows = h.div_ceil(th);
        let tile = vec![180u8; (tw * th * 3) as usize];
        let tiles = vec![tile; (cols * rows) as usize];
        TiffWritePage {
            width: w,
            height: h,
            bits_per_sample: 8,
            samples_per_pixel: 3,
            sample_format: 1,
            photometric: 2,
            compression: 1,
            predictor: 1,
            description: desc.map(str::to_string),
            raw_strip_data: Vec::new(),
            tile_size: Some((tw, th)),
            tiles: Some(tiles),
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        }
    };

    let base = make_tiled_page(
        640,
        480,
        64,
        64,
        Some("Aperio Image Library v12.0|MPP = 0.5|AppMag = 20|User = DR_JANE_DOE|Filename = MRN_9988776.svs"),
    );
    let untiled_thumb =
        TiffWritePage::from_u8(320, 240, 3, &vec![200u8; 320 * 240 * 3], None).unwrap();
    let valid_lvl1 = make_tiled_page(320, 240, 64, 64, None);
    let blank_barcode = make_tiled_page(320, 80, 64, 64, None);
    let untiled_macro =
        TiffWritePage::from_u8(160, 120, 3, &vec![210u8; 160 * 120 * 3], None).unwrap();

    let svs_bytes = encode_tiff_pages(
        &[
            base,
            untiled_thumb,
            valid_lvl1,
            blank_barcode,
            untiled_macro,
        ],
        false,
    )
    .unwrap();

    let dec = decode_bytes(&svs_bytes, Some("slide.svs")).unwrap();
    assert_eq!(dec.format, DetectedFormat::AperioSvs);
    assert_eq!(
        dec.pyramid_levels.len(),
        2,
        "only Level 0 (640x480) and structural tiled Level 1 (320x240) should be classified as pyramid levels"
    );
    assert_eq!(dec.pyramid_levels[0].ifd_index, Some(0));
    assert_eq!(dec.pyramid_levels[1].ifd_index, Some(2));
    assert_eq!(
        dec.metadata
            .get("svs.downsampled_fallback")
            .map(String::as_str),
        Some("false")
    );
    assert_eq!(
        dec.metadata
            .get("svs.downsample_factor")
            .map(String::as_str),
        Some("1.000000")
    );
    assert_eq!(
        dec.metadata
            .get("svs.effective_um_per_px")
            .map(String::as_str),
        Some("0.500000")
    );

    let levels =
        pixelogy_codecs::inspect_pyramid_levels_bytes(&svs_bytes, Some("slide.svs")).unwrap();
    assert_eq!(levels.len(), 2);
    assert_eq!(levels[1].ifd_index, Some(2));
}
