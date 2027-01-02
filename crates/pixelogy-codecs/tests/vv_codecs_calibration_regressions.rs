//! Regression tests for real-world V&V codec & calibration fixes:
//! - 16-bit 3D TIFF LZW early-change boundary EOI quirk (BBBC024)
//! - OME-TIFF missing external companion fallback to local IFDs (Fluorescein.tif)
//! - Windows BMP decoder (8-bit grayscale/palette, 24-bit BGR, 32-bit BGRA, top-down/bottom-up, calibration)
//! - AVI stride/padding & monochrome MJPEG handling
//! - PNG `pHYs` / BMP `XPelsPerMeter` screen-DPI tags never become a microscopy calibration
//! - Olympus .vsi with "<OME-metadata not available>" ImageDescription
//! - OME-Zarr HCS plate root resolution & uint32 label array decoding

use pixelogy_codecs::ome::decode_ome_tiff_path;
use pixelogy_codecs::tiff_io::{
    decode_lzw_bounded, encode_tiff_pages, TiffWritePage, COMPRESSION_LZW,
};
use pixelogy_codecs::zarr::decode_ome_zarr_memory;
use pixelogy_codecs::{decode_bytes, sniff_format, CodecError, DetectedFormat, PixelBuffer};
use std::collections::BTreeMap;
use std::time::{SystemTime, UNIX_EPOCH};

/// Build an MSB-first TIFF early-change LZW stream that fills the dictionary up to
/// `table_len == 511` (the 9 -> 10 bit transition) and then emits EOI (257) at 9-bit width
/// followed by zero padding bits, reproducing the exact BBBC024 writer quirk.
fn build_tiff_lzw_boundary_eoi_stream(input: &[u8]) -> Vec<u8> {
    struct BitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }
    impl BitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }
        fn push_bits(&mut self, val: usize, width: usize) {
            for shift in (0..width).rev() {
                let bit = ((val >> shift) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.used > 0 {
                self.cur <<= 8 - self.used;
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    let mut bw = BitWriter::new();
    // Emit CLEAR (256) at 9 bits
    bw.push_bits(256, 9);
    // Emit each literal byte as a 9-bit code. After 254 literal codes:
    // - 1st literal sets prev_code (table_len remains 258)
    // - 253 subsequent literals add 253 dictionary entries -> table_len = 258 + 253 = 511!
    // At table_len == 511, a TIFF early-change decoder switches code_len from 9 to 10.
    // The buggy encoder emits EOI (257) at 9 bits right before the switch.
    assert_eq!(input.len(), 254);
    for &b in input {
        bw.push_bits(usize::from(b), 9);
    }
    // Emit EOI (257) with 9 bits (pre-switch width) + zero padding to byte boundary.
    bw.push_bits(257, 9);
    bw.finish()
}

#[test]
fn tiff_lzw_early_change_boundary_eoi_decodes_exact_pixels_and_rejects_corrupt_streams() {
    // 127 u16 pixels = 254 bytes -> hits table_len == 511 right before EOI!
    let expected_u16: Vec<u16> = (0..127u16).map(|i| 100 + i * 7).collect();
    let mut expected_bytes = Vec::with_capacity(254);
    for &v in &expected_u16 {
        expected_bytes.extend_from_slice(&v.to_le_bytes());
    }

    let lzw_stream = build_tiff_lzw_boundary_eoi_stream(&expected_bytes);
    let decoded_raw = decode_lzw_bounded(&lzw_stream, true, 4096).unwrap();
    assert_eq!(decoded_raw, expected_bytes);

    // Wrap the raw LZW stream in a 2-page 16-bit TIFF (127x1 per page) and verify decode_bytes
    let page = TiffWritePage {
        width: 127,
        height: 1,
        bits_per_sample: 16,
        samples_per_pixel: 1,
        sample_format: 1,
        photometric: 1,
        compression: COMPRESSION_LZW,
        predictor: 1,
        description: None,
        raw_strip_data: lzw_stream,
        tile_size: None,
        tiles: None,
        extra_tags: BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let tiff_bytes = encode_tiff_pages(&[page.clone(), page], false).unwrap();
    let img = decode_bytes(&tiff_bytes, Some("bbbc024_boundary.tif")).unwrap();
    assert_eq!(img.planes.len(), 2);
    for plane in &img.planes {
        assert_eq!(plane.pixels, PixelBuffer::U16(expected_u16.clone()));
    }

    // Genuinely corrupt LZW stream with an out-of-range code mid-stream must still fail
    // CLEAR (256) in 9 bits = 0x80, 0x0..., then code 500 (invalid since table_len == 258)
    let corrupt_lzw = vec![0x80, 0x7D, 0x00, 0x00];
    assert!(matches!(
        decode_lzw_bounded(&corrupt_lzw, true, 4096),
        Err(CodecError::MalformedHeader(_))
    ));
}

#[test]
fn tiff_lzw_hardened_quirks_lsb_late_change_padding_and_negative_bounds() {
    struct MsbBitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }
    impl MsbBitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }
        fn push_bits(&mut self, val: usize, width: usize) {
            for shift in (0..width).rev() {
                let bit = ((val >> shift) & 1) as u8;
                self.cur = (self.cur << 1) | bit;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }
        fn finish(mut self, pad_ones: bool, extra_zero_bytes: usize) -> Vec<u8> {
            if self.used > 0 {
                let rem = 8 - self.used;
                let pad = if pad_ones { (1u8 << rem) - 1 } else { 0 };
                self.bytes.push((self.cur << rem) | pad);
            }
            self.bytes.resize(self.bytes.len() + extra_zero_bytes, 0u8);
            self.bytes
        }
    }

    struct LsbBitWriter {
        bytes: Vec<u8>,
        cur: u8,
        used: u8,
    }
    impl LsbBitWriter {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                cur: 0,
                used: 0,
            }
        }
        fn push_bits(&mut self, val: usize, width: usize) {
            for shift in 0..width {
                let bit = ((val >> shift) & 1) as u8;
                self.cur |= bit << self.used;
                self.used += 1;
                if self.used == 8 {
                    self.bytes.push(self.cur);
                    self.cur = 0;
                    self.used = 0;
                }
            }
        }
        fn finish(mut self) -> Vec<u8> {
            if self.used > 0 {
                self.bytes.push(self.cur);
            }
            self.bytes
        }
    }

    // Helper: build a BBBC024-style multi-CLEAR stream reaching table_len == 511 at a
    // non-byte-aligned bit position, then emitting 9-bit EOI (257).
    let build_post_clear_511 = |pad_ones: bool, extra_zero_bytes: usize| -> (Vec<u8>, Vec<u8>) {
        let mut bw = MsbBitWriter::new();
        bw.push_bits(256, 9);
        bw.push_bits(0x2A, 9);
        bw.push_bits(256, 9);
        let mut payload = vec![0x2Au8];
        for i in 0..254usize {
            let v = ((i * 17 + 3) % 256) as u8;
            bw.push_bits(usize::from(v), 9);
            payload.push(v);
        }
        bw.push_bits(257, 9);
        (payload, bw.finish(pad_ones, extra_zero_bytes))
    };

    let wrap_u8_lzw_tiff = |width: u32, height: u32, raw_strip: Vec<u8>| -> Vec<u8> {
        let page = TiffWritePage {
            width,
            height,
            bits_per_sample: 8,
            samples_per_pixel: 1,
            sample_format: 1,
            photometric: 1,
            compression: COMPRESSION_LZW,
            predictor: 1,
            description: None,
            raw_strip_data: raw_strip,
            tile_size: None,
            tiles: None,
            extra_tags: BTreeMap::new(),
            sub_ifds: Vec::new(),
        };
        encode_tiff_pages(&[page], false).unwrap()
    };

    // 1. Pre-switch EOI at table_len == 511 with non-zero padding bits (code == 515)
    let (expected_511, raw_nonzero) = build_post_clear_511(true, 0);
    let tiff_nonzero = wrap_u8_lzw_tiff(expected_511.len() as u32, 1, raw_nonzero);
    let img_nonzero = decode_bytes(&tiff_nonzero, Some("early_eoi_511_nonzero_pad.tif")).unwrap();
    assert_eq!(
        img_nonzero.planes[0].pixels,
        PixelBuffer::U8(expected_511.clone())
    );

    // 2. Pre-switch EOI at table_len == 511 with 2 extra zero padding bytes (word alignment)
    let (_, raw_wordpad) = build_post_clear_511(false, 2);
    let tiff_wordpad = wrap_u8_lzw_tiff(expected_511.len() as u32, 1, raw_wordpad);
    let img_wordpad = decode_bytes(&tiff_wordpad, Some("early_eoi_511_wordpad.tif")).unwrap();
    assert_eq!(
        img_wordpad.planes[0].pixels,
        PixelBuffer::U8(expected_511.clone())
    );

    // 3. Negative test: mid-stream corrupt code 514 at table_len == 511 followed by non-zero data
    //    must STILL fail (neither early-EOI quirk nor late-change fallback may truncate it).
    let (_, mut raw_midstream_corrupt) = build_post_clear_511(false, 0);
    raw_midstream_corrupt.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
    let tiff_corrupt = wrap_u8_lzw_tiff(expected_511.len() as u32, 1, raw_midstream_corrupt);
    assert!(matches!(
        decode_bytes(&tiff_corrupt, Some("midstream_514_corrupt.tif")),
        Err(CodecError::MalformedHeader(_))
    ));

    // 4. Legacy TIFF 5.0 old-style LSB-first LZW (0x00 0x01 CLEAR header, late-change)
    let payload_400: Vec<u8> = (0..400usize).map(|i| ((i * 29 + 7) % 256) as u8).collect();
    let mut lsb_bw = LsbBitWriter::new();
    let mut lsb_table: BTreeMap<Vec<u8>, usize> =
        (0..256usize).map(|i| (vec![i as u8], i)).collect();
    let mut next_code = 258usize;
    let mut code_len = 9usize;
    lsb_bw.push_bits(256, code_len);
    let mut cur_w: Vec<u8> = Vec::new();
    for &b in &payload_400 {
        let mut wb = cur_w.clone();
        wb.push(b);
        if lsb_table.contains_key(&wb) {
            cur_w = wb;
        } else {
            lsb_bw.push_bits(lsb_table[&cur_w], code_len);
            if next_code < 4096 {
                lsb_table.insert(wb, next_code);
                next_code += 1;
                if matches!(next_code, 513 | 1025 | 2049) && code_len < 12 {
                    code_len += 1;
                }
            }
            cur_w = vec![b];
        }
    }
    if !cur_w.is_empty() {
        lsb_bw.push_bits(lsb_table[&cur_w], code_len);
    }
    lsb_bw.push_bits(257, code_len);
    let raw_lsb = lsb_bw.finish();
    assert_eq!(raw_lsb[0], 0x00);
    assert_eq!(raw_lsb[1] & 0x01, 0x01);
    let tiff_lsb = wrap_u8_lzw_tiff(400, 1, raw_lsb);
    let img_lsb = decode_bytes(&tiff_lsb, Some("old_style_lsb.tif")).unwrap();
    assert_eq!(
        img_lsb.planes[0].pixels,
        PixelBuffer::U8(payload_400.clone())
    );

    // 5. Late-change MSB LZW (switches at 512/1024/2048 instead of 511/1023/2047)
    let mut late_bw = MsbBitWriter::new();
    let mut late_table: BTreeMap<Vec<u8>, usize> =
        (0..256usize).map(|i| (vec![i as u8], i)).collect();
    let mut late_next = 258usize;
    let mut late_cl = 9usize;
    late_bw.push_bits(256, late_cl);
    let mut lw: Vec<u8> = Vec::new();
    for &b in &payload_400 {
        let mut wb = lw.clone();
        wb.push(b);
        if late_table.contains_key(&wb) {
            lw = wb;
        } else {
            late_bw.push_bits(late_table[&lw], late_cl);
            if late_next < 4096 {
                late_table.insert(wb, late_next);
                late_next += 1;
                if matches!(late_next, 513 | 1025 | 2049) && late_cl < 12 {
                    late_cl += 1;
                }
            }
            lw = vec![b];
        }
    }
    if !lw.is_empty() {
        late_bw.push_bits(late_table[&lw], late_cl);
    }
    late_bw.push_bits(257, late_cl);
    let raw_late = late_bw.finish(false, 0);
    let tiff_late = wrap_u8_lzw_tiff(400, 1, raw_late);
    let img_late = decode_bytes(&tiff_late, Some("late_change_msb.tif")).unwrap();
    assert_eq!(img_late.planes[0].pixels, PixelBuffer::U8(payload_400));

    // 6. Decompression bomb bound must remain strictly enforced (OutOfBounds)
    let bomb_zeros = vec![0u8; 50_000];
    let mut bomb_bw = LsbBitWriter::new();
    bomb_bw.push_bits(256, 9);
    // Repeat 0x00 in LSB LZW -> rapidly builds long runs of zeros exceeding 10*10 + 4096 bytes
    let mut bomb_table: BTreeMap<Vec<u8>, usize> =
        (0..256usize).map(|i| (vec![i as u8], i)).collect();
    let mut bn = 258usize;
    let mut bcl = 9usize;
    let mut bw_cur: Vec<u8> = Vec::new();
    for &b in &bomb_zeros {
        let mut wb = bw_cur.clone();
        wb.push(b);
        if bomb_table.contains_key(&wb) {
            bw_cur = wb;
        } else {
            bomb_bw.push_bits(bomb_table[&bw_cur], bcl);
            if bn < 4096 {
                bomb_table.insert(wb, bn);
                bn += 1;
                if matches!(bn, 513 | 1025 | 2049) && bcl < 12 {
                    bcl += 1;
                }
            }
            bw_cur = vec![b];
        }
    }
    if !bw_cur.is_empty() {
        bomb_bw.push_bits(bomb_table[&bw_cur], bcl);
    }
    bomb_bw.push_bits(257, bcl);
    let tiff_bomb = wrap_u8_lzw_tiff(10, 10, bomb_bw.finish());
    assert!(matches!(
        decode_bytes(&tiff_bomb, Some("lsb_bomb.tif")),
        Err(CodecError::OutOfBounds)
    ));
}

#[test]
fn ome_tiff_missing_external_companion_falls_back_to_local_ifds_and_rejects_corrupt_coords() {
    let ome_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2008-02">
  <Image ID="Image:0" Name="9h30DC-TCSPC_C0.ome.tif">
    <Pixels ID="Pixels:0" DimensionOrder="XYZTC" Type="uint16" SizeX="2" SizeY="2" SizeZ="3" SizeC="1" SizeT="1" PhysicalSizeX="0.96" PhysicalSizeY="0.96" PhysicalSizeZ="0.22">
      <TiffData>
        <UUID FileName="9h30DC-TCSPC_C0.ome.tif">urn:uuid:11111111-1111-1111-1111-111111111111</UUID>
      </TiffData>
    </Pixels>
  </Image>
</OME>"#;

    let p0 = TiffWritePage::from_u16(2, 2, 1, &[1, 2, 3, 4], Some(ome_xml)).unwrap();
    let p1 = TiffWritePage::from_u16(2, 2, 1, &[5, 6, 7, 8], None).unwrap();
    let p2 = TiffWritePage::from_u16(2, 2, 1, &[9, 10, 11, 12], None).unwrap();
    let bytes = encode_tiff_pages(&[p0, p1, p2], false).unwrap();

    // Renamed file ("Fluorescein.tif") no longer matches UUID FileName ("9h30DC-TCSPC_C0.ome.tif")
    let dec_mem = decode_bytes(&bytes, Some("Fluorescein.tif")).unwrap();
    assert_eq!(dec_mem.format, DetectedFormat::OmeTiff);
    assert_eq!(dec_mem.planes.len(), 3);
    assert_eq!(dec_mem.planes[0].pixels, PixelBuffer::U16(vec![1, 2, 3, 4]));
    assert_eq!(dec_mem.planes[1].pixels, PixelBuffer::U16(vec![5, 6, 7, 8]));
    assert_eq!(
        dec_mem.planes[2].pixels,
        PixelBuffer::U16(vec![9, 10, 11, 12])
    );
    assert_eq!(
        dec_mem
            .metadata
            .get("ome.companion_fallback")
            .map(String::as_str),
        Some("local_ifds")
    );

    // Also test path-based decode (`decode_ome_tiff_path`)
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp = std::env::temp_dir().join(format!(
        "pixelogy_ome_fallback_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&tmp).unwrap();
    let path = tmp.join("Fluorescein.tif");
    std::fs::write(&path, &bytes).unwrap();
    let dec_disk = decode_ome_tiff_path(&path).unwrap();
    assert_eq!(dec_disk.planes.len(), 3);
    assert_eq!(
        dec_disk
            .metadata
            .get("ome.companion_fallback")
            .map(String::as_str),
        Some("local_ifds")
    );
    assert_eq!(
        dec_disk.planes[2].pixels,
        PixelBuffer::U16(vec![9, 10, 11, 12])
    );
    let _ = std::fs::remove_dir_all(&tmp);

    // Corrupt OME-XML with out-of-range FirstC must still fail strictly
    let bad_xml = r#"<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
  <Image ID="Image:0">
    <Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16" SizeX="2" SizeY="2" SizeZ="1" SizeC="1" SizeT="1">
      <TiffData FirstC="9" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1">
        <UUID FileName="other.ome.tif">urn:uuid:22222222-2222-2222-2222-222222222222</UUID>
      </TiffData>
    </Pixels>
  </Image>
</OME>"#;
    let bad_page = TiffWritePage::from_u16(2, 2, 1, &[1, 2, 3, 4], Some(bad_xml)).unwrap();
    let bad_bytes = encode_tiff_pages(&[bad_page], false).unwrap();
    assert!(matches!(
        decode_bytes(&bad_bytes, Some("corrupt.tif")),
        Err(CodecError::MalformedHeader(_))
    ));
}

fn build_test_bmp(
    width: i32,
    height: i32,
    bpp: u16,
    x_ppm: i32,
    y_ppm: i32,
    palette: &[[u8; 4]],
    pixel_rows: &[u8],
) -> Vec<u8> {
    let palette_bytes = palette.len() * 4;
    let pixel_offset = (14 + 40 + palette_bytes) as u32;
    let file_size = pixel_offset + (pixel_rows.len() as u32);
    let mut out = Vec::with_capacity(file_size as usize);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&file_size.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&pixel_offset.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&width.to_le_bytes());
    out.extend_from_slice(&height.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&bpp.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(pixel_rows.len() as u32).to_le_bytes());
    out.extend_from_slice(&x_ppm.to_le_bytes());
    out.extend_from_slice(&y_ppm.to_le_bytes());
    out.extend_from_slice(&(palette.len() as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    for entry in palette {
        out.extend_from_slice(entry);
    }
    out.extend_from_slice(pixel_rows);
    out
}

#[test]
fn bmp_decoder_supports_8bit_24bit_32bit_padding_orientation_and_calibration() {
    // 1. 8-bit grayscale bottom-up, width=5 (row padded to 8 bytes), uncalibrated (ppm=0)
    let gray_pal: Vec<[u8; 4]> = (0..=255u8).map(|v| [v, v, v, 0]).collect();
    // Bottom-up: row 1 stored first, then row 0, each padded with 3 zeros
    let mut rows_8 = Vec::new();
    rows_8.extend_from_slice(&[50, 60, 70, 80, 90, 0, 0, 0]);
    rows_8.extend_from_slice(&[10, 20, 30, 40, 45, 0, 0, 0]);
    let bmp8 = build_test_bmp(5, 2, 8, 0, 0, &gray_pal, &rows_8);
    assert_eq!(
        sniff_format(&bmp8, Some("img.BMP")).format,
        DetectedFormat::Bmp
    );
    assert_eq!(DetectedFormat::Bmp.tier(), "tier1_native");
    let dec8 = decode_bytes(&bmp8, Some("img.BMP")).unwrap();
    assert_eq!(dec8.format, DetectedFormat::Bmp);
    assert_eq!(dec8.size_x, 5);
    assert_eq!(dec8.size_y, 2);
    assert_eq!(dec8.size_c, 1);
    assert_eq!(dec8.calibration.size_x, None);
    assert_eq!(dec8.calibration.unit, "px");
    assert_eq!(
        dec8.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40, 45, 50, 60, 70, 80, 90])
    );

    // 2. 24-bit BGR bottom-up with 4-byte row padding and XPelsPerMeter = 2_000_000 (0.5 um/px)
    // width=3 -> 9 bytes/row -> padded to 12 bytes
    let mut rows_24 = Vec::new();
    // row y=1 (bottom): BGR = (3,2,1), (6,5,4), (9,8,7) + 3 pad bytes
    rows_24.extend_from_slice(&[3, 2, 1, 6, 5, 4, 9, 8, 7, 0, 0, 0]);
    // row y=0 (top): BGR = (30,20,10), (60,50,40), (90,80,70) + 3 pad bytes
    rows_24.extend_from_slice(&[30, 20, 10, 60, 50, 40, 90, 80, 70, 0, 0, 0]);
    let bmp24 = build_test_bmp(3, 2, 24, 2_000_000, 2_000_000, &[], &rows_24);
    let dec24 = decode_bytes(&bmp24, Some("cal.bmp")).unwrap();
    assert_eq!(dec24.size_c, 3);
    assert!((dec24.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);
    assert_eq!(dec24.calibration.unit, "\u{00b5}m");
    assert_eq!(
        dec24.planes[0].pixels,
        PixelBuffer::U8(vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3, 4, 5, 6, 7, 8, 9
        ])
    );

    // 3. 32-bit BGRA top-down (height = -2)
    let rows_32 = vec![
        // y=0: BGRA (30,20,10,255), (60,50,40,128)
        30, 20, 10, 255, 60, 50, 40, 128, // y=1: BGRA (90,80,70,255), (120,110,100,0)
        90, 80, 70, 255, 120, 110, 100, 0,
    ];
    let bmp32 = build_test_bmp(2, -2, 32, 0, 0, &[], &rows_32);
    let dec32 = decode_bytes(&bmp32, Some("topdown.bmp")).unwrap();
    assert_eq!(dec32.size_c, 3);
    assert_eq!(
        dec32.metadata.get("bmp.alpha_stripped").map(String::as_str),
        Some("true")
    );
    assert_eq!(
        dec32.planes[0].pixels,
        PixelBuffer::U8(vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120])
    );
}

fn build_test_png_with_density(xppu: u32, yppu: u32, unit: png::Unit) -> Vec<u8> {
    let mut buf = Vec::new();
    {
        let mut enc = png::Encoder::new(&mut buf, 2, 2);
        enc.set_color(png::ColorType::Grayscale);
        enc.set_depth(png::BitDepth::Eight);
        enc.set_pixel_dims(Some(png::PixelDimensions { xppu, yppu, unit }));
        let mut w = enc.write_header().unwrap();
        w.write_image_data(&[10, 20, 30, 40]).unwrap();
    }
    buf
}

#[test]
fn png_and_bmp_screen_dpi_density_is_never_reported_as_microscopy_calibration() {
    // Screen / print densities as written by editors (rounded up or down to whole px per meter).
    for (ppm, dpi) in [
        (2834, "72"),
        (2835, "72"),
        (3779, "96"),
        (3780, "96"),
        (5669, "144"),
        (5906, "150"),
        (11811, "300"),
        (23622, "600"),
    ] {
        let png = build_test_png_with_density(ppm, ppm, png::Unit::Meter);
        let dec = decode_bytes(&png, Some("screen.png")).unwrap();
        assert_eq!(
            dec.calibration.size_x, None,
            "{ppm} px/m must stay uncalibrated"
        );
        assert_eq!(dec.calibration.size_y, None);
        assert_eq!(dec.calibration.unit, "px");
        assert_eq!(dec.calibration.source, "uncalibrated");
        assert_eq!(
            dec.metadata.get("png.display_dpi").map(String::as_str),
            Some(dpi)
        );

        let rows = [10u8, 20, 0, 0, 30, 40, 0, 0];
        let gray: Vec<[u8; 4]> = (0..=255u8).map(|v| [v, v, v, 0]).collect();
        let bmp = build_test_bmp(2, 2, 8, ppm as i32, ppm as i32, &gray, &rows);
        let dec = decode_bytes(&bmp, Some("screen.bmp")).unwrap();
        assert_eq!(dec.calibration.size_x, None);
        assert_eq!(dec.calibration.unit, "px");
        assert_eq!(
            dec.metadata.get("bmp.display_dpi").map(String::as_str),
            Some(dpi)
        );
    }

    // Genuine metric densities keep their calibration: 0.5, 25, 50 and 100 um/px.
    for (ppm, um) in [
        (2_000_000u32, 0.5f64),
        (40_000, 25.0),
        (20_000, 50.0),
        (10_000, 100.0),
    ] {
        let png = build_test_png_with_density(ppm, ppm, png::Unit::Meter);
        let dec = decode_bytes(&png, Some("scan.png")).unwrap();
        assert!((dec.calibration.size_x.unwrap() - um).abs() < 1e-9);
        assert_eq!(dec.calibration.unit, "\u{00b5}m");
        assert_eq!(dec.calibration.source, "png_phys");
        assert!(!dec.metadata.contains_key("png.display_dpi"));
    }

    // A unitless pHYs chunk is only a pixel aspect ratio.
    let png = build_test_png_with_density(2_000_000, 2_000_000, png::Unit::Unspecified);
    let dec = decode_bytes(&png, Some("aspect.png")).unwrap();
    assert_eq!(dec.calibration.size_x, None);
}

#[test]
fn bundled_hdab_sample_with_96_dpi_tag_is_uncalibrated() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../apps/web/public/samples/cmmi_ihc_hdab.png"
    );
    let dec = decode_bytes(&std::fs::read(path).unwrap(), Some("cmmi_ihc_hdab.png")).unwrap();
    assert_eq!((dec.size_x, dec.size_y), (512, 512));
    assert_eq!(dec.calibration.size_x, None);
    assert_eq!(dec.calibration.size_y, None);
    assert_eq!(dec.calibration.unit, "px");
    assert_eq!(
        dec.metadata.get("png.display_dpi").map(String::as_str),
        Some("96")
    );
}

#[test]
fn olympus_vsi_with_placeholder_ome_metadata_description_sniffs_and_decodes_as_vsi() {
    let px = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let page = TiffWritePage::from_u8(2, 2, 3, &px, Some("<OME-metadata not available>")).unwrap();
    let bytes = encode_tiff_pages(&[page], false).unwrap();

    let sniffed = sniff_format(&bytes, Some("vsi-ets-test-jpg2k.vsi"));
    assert_eq!(sniffed.format, DetectedFormat::OlympusVsi);

    let decoded = decode_bytes(&bytes, Some("vsi-ets-test-jpg2k.vsi")).unwrap();
    assert_eq!(decoded.format, DetectedFormat::OlympusVsi);
    assert_eq!(decoded.size_x, 2);
    assert_eq!(decoded.size_y, 2);
    assert_eq!(decoded.size_c, 3);
    assert_eq!(decoded.planes[0].pixels, PixelBuffer::U8(px));
}

#[test]
fn ome_zarr_hcs_plate_root_and_uint32_labels_decode_cleanly() {
    let zgroup = br#"{"zarr_format": 2}"#.to_vec();

    // 1. HCS Plate Root -> Well B/03 -> Field 0 with 0.1625 um/px calibration
    let plate_zattrs = br#"{
      "plate": {
        "acquisitions": [{"id": 0, "name": "Cycle1"}],
        "columns": [{"name": "03"}],
        "rows": [{"name": "B"}],
        "wells": [{"columnIndex": 0, "path": "B/03", "rowIndex": 0}]
      }
    }"#
    .to_vec();
    let well_zattrs = br#"{
      "well": {
        "images": [{"path": "0"}],
        "version": "0.4"
      }
    }"#
    .to_vec();
    let field_zattrs = br#"{
      "multiscales": [{
        "version": "0.4",
        "axes": [
          {"name": "c", "type": "channel"},
          {"name": "z", "type": "space", "unit": "micrometer"},
          {"name": "y", "type": "space", "unit": "micrometer"},
          {"name": "x", "type": "space", "unit": "micrometer"}
        ],
        "datasets": [{
          "path": "0",
          "coordinateTransformations": [{"type": "scale", "scale": [1, 1.0, 0.1625, 0.1625]}]
        }]
      }]
    }"#
    .to_vec();
    let zarray_u16 = br#"{
      "zarr_format": 2,
      "shape": [1, 1, 2, 2],
      "chunks": [1, 1, 2, 2],
      "dtype": "<u2",
      "compressor": null,
      "fill_value": 0,
      "order": "C",
      "filters": null,
      "dimension_separator": "/"
    }"#
    .to_vec();
    let mut chunk_u16 = Vec::new();
    for v in [100u16, 200, 300, 400] {
        chunk_u16.extend_from_slice(&v.to_le_bytes());
    }

    let plate_entries = vec![
        (".zgroup".to_string(), zgroup.clone()),
        (".zattrs".to_string(), plate_zattrs),
        ("B/.zgroup".to_string(), zgroup.clone()),
        ("B/03/.zgroup".to_string(), zgroup.clone()),
        ("B/03/.zattrs".to_string(), well_zattrs),
        ("B/03/0/.zgroup".to_string(), zgroup.clone()),
        ("B/03/0/.zattrs".to_string(), field_zattrs),
        ("B/03/0/0/.zarray".to_string(), zarray_u16),
        ("B/03/0/0/0/0/0/0".to_string(), chunk_u16),
    ];

    let dec_plate = decode_ome_zarr_memory(&plate_entries, "plate.zarr").unwrap();
    assert_eq!(dec_plate.format, DetectedFormat::OmeZarrV04);
    assert_eq!(dec_plate.size_x, 2);
    assert_eq!(dec_plate.size_y, 2);
    assert!((dec_plate.calibration.size_x.unwrap() - 0.1625).abs() < 1e-6);
    assert!((dec_plate.calibration.size_y.unwrap() - 0.1625).abs() < 1e-6);
    assert_eq!(
        dec_plate
            .metadata
            .get("ome_zarr.plate_well")
            .map(String::as_str),
        Some("B/03")
    );
    assert_eq!(
        dec_plate
            .metadata
            .get("ome_zarr.plate_field")
            .map(String::as_str),
        Some("0")
    );
    assert_eq!(
        dec_plate.planes[0].pixels,
        PixelBuffer::U16(vec![100, 200, 300, 400])
    );

    // 2. uint32 (<u4) label multiscale array
    let label_zattrs = br#"{
      "image-label": {"source": {"image": "../../"}, "version": "0.4"},
      "multiscales": [{
        "version": "0.4",
        "axes": [
          {"name": "z", "type": "space", "unit": "micrometer"},
          {"name": "y", "type": "space", "unit": "micrometer"},
          {"name": "x", "type": "space", "unit": "micrometer"}
        ],
        "datasets": [{
          "path": "0",
          "coordinateTransformations": [{"type": "scale", "scale": [1.0, 0.65, 0.65]}]
        }]
      }]
    }"#
    .to_vec();
    let zarray_u32 = br#"{
      "zarr_format": 2,
      "shape": [1, 2, 2],
      "chunks": [1, 2, 2],
      "dtype": "<u4",
      "compressor": null,
      "fill_value": 0,
      "order": "C",
      "filters": null,
      "dimension_separator": "/"
    }"#
    .to_vec();
    let mut chunk_u32 = Vec::new();
    for v in [0u32, 1, 70_000, 123_456] {
        chunk_u32.extend_from_slice(&v.to_le_bytes());
    }
    let label_entries = vec![
        (".zgroup".to_string(), zgroup),
        (".zattrs".to_string(), label_zattrs),
        ("0/.zarray".to_string(), zarray_u32),
        ("0/0/0/0".to_string(), chunk_u32),
    ];
    let dec_lbl = decode_ome_zarr_memory(&label_entries, "nuclei").unwrap();
    assert_eq!(dec_lbl.size_x, 2);
    assert_eq!(dec_lbl.size_y, 2);
    assert!((dec_lbl.calibration.size_x.unwrap() - 0.65).abs() < 1e-6);
    assert_eq!(
        dec_lbl
            .metadata
            .get("ome_zarr.source_dtype")
            .map(String::as_str),
        Some("uint32")
    );
    assert_eq!(
        dec_lbl.planes[0].pixels,
        PixelBuffer::F32(vec![0.0, 1.0, 70_000.0, 123_456.0])
    );
}

#[test]
fn avi_unpadded_24bit_and_monochrome_mjpeg_frames_decode_cleanly() {
    fn riff_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
        let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() & 1 == 1 {
            out.push(0);
        }
        out
    }

    fn riff_list(list_type: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut payload = Vec::with_capacity(4 + body.len());
        payload.extend_from_slice(list_type);
        payload.extend_from_slice(body);
        riff_chunk(b"LIST", &payload)
    }

    // 3x2 24-bit BGR frame WITHOUT 4-byte row padding (tight 9 bytes/row = 18 bytes)
    let mut tight_frame = Vec::new();
    // Bottom-up: row y=1 then row y=0
    tight_frame.extend_from_slice(&[3, 2, 1, 6, 5, 4, 9, 8, 7]);
    tight_frame.extend_from_slice(&[30, 20, 10, 60, 50, 40, 90, 80, 70]);

    let mut avih = vec![0u8; 56];
    avih[0..4].copy_from_slice(&33_333u32.to_le_bytes());
    avih[16..20].copy_from_slice(&2u32.to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes());
    avih[32..36].copy_from_slice(&3u32.to_le_bytes());
    avih[36..40].copy_from_slice(&2u32.to_le_bytes());

    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(b"DIB ");
    strh[20..24].copy_from_slice(&1u32.to_le_bytes());
    strh[24..28].copy_from_slice(&30u32.to_le_bytes());

    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&3i32.to_le_bytes());
    strf[8..12].copy_from_slice(&2i32.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&24u16.to_le_bytes());

    let mut strl_body = Vec::new();
    strl_body.extend_from_slice(&riff_chunk(b"strh", &strh));
    strl_body.extend_from_slice(&riff_chunk(b"strf", &strf));

    let mut hdrl_body = Vec::new();
    hdrl_body.extend_from_slice(&riff_chunk(b"avih", &avih));
    hdrl_body.extend_from_slice(&riff_list(b"strl", &strl_body));

    let mut movi_body = Vec::new();
    movi_body.extend_from_slice(&riff_chunk(b"00db", &tight_frame));
    movi_body.extend_from_slice(&riff_chunk(b"00db", &tight_frame));

    let mut avi_body = Vec::new();
    avi_body.extend_from_slice(b"AVI ");
    avi_body.extend_from_slice(&riff_list(b"hdrl", &hdrl_body));
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));
    let mut avi = Vec::new();
    avi.extend_from_slice(b"RIFF");
    avi.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    avi.extend_from_slice(&avi_body);

    let dec = decode_bytes(&avi, Some("tight24.avi")).unwrap();
    assert_eq!(dec.format, DetectedFormat::Avi);
    assert_eq!(dec.size_x, 3);
    assert_eq!(dec.size_y, 2);
    assert_eq!(dec.size_c, 3);
    assert_eq!(dec.size_t, 2);
    assert_eq!(
        dec.planes[0].pixels,
        PixelBuffer::U8(vec![
            10, 20, 30, 40, 50, 60, 70, 80, 90, 1, 2, 3, 4, 5, 6, 7, 8, 9
        ])
    );
}
