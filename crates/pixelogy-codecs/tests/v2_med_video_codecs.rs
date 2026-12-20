use flate2::write::GzEncoder;
use flate2::Compression;
use pixelogy_codecs::medical::{
    RUO_NOTICE, TS_EXPLICIT_VR_LE, TS_IMPLICIT_VR_LE, TS_JPEG2000, TS_JPEG2000_LOSSLESS,
    TS_JPEG_BASELINE, TS_RLE_LOSSLESS,
};
use pixelogy_codecs::{
    decode_bytes, sniff_format, CodecError, DetectedFormat, PixelBuffer, PixelType,
};
use std::io::Write;

// ============================================================================
// Synthetic Binary Builders: DICOM PS3.10
// ============================================================================

fn push_dicom_explicit_elem(buf: &mut Vec<u8>, group: u16, elem: u16, vr: &[u8; 2], value: &[u8]) {
    let mut padded = value.to_vec();
    if padded.len() % 2 == 1 {
        let pad = if vr == b"UI" || vr == b"OB" || vr == b"OW" || vr == b"UN" {
            0x00
        } else {
            b' '
        };
        padded.push(pad);
    }
    buf.extend_from_slice(&group.to_le_bytes());
    buf.extend_from_slice(&elem.to_le_bytes());
    buf.extend_from_slice(vr);
    let is_long = matches!(
        vr,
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
    );
    if is_long {
        buf.extend_from_slice(&[0, 0]);
        buf.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    } else {
        buf.extend_from_slice(&(padded.len() as u16).to_le_bytes());
    }
    buf.extend_from_slice(&padded);
}

fn push_dicom_implicit_elem(buf: &mut Vec<u8>, group: u16, elem: u16, value: &[u8]) {
    let mut padded = value.to_vec();
    if padded.len() % 2 == 1 {
        padded.push(b' ');
    }
    buf.extend_from_slice(&group.to_le_bytes());
    buf.extend_from_slice(&elem.to_le_bytes());
    buf.extend_from_slice(&(padded.len() as u32).to_le_bytes());
    buf.extend_from_slice(&padded);
}

fn build_dicom_preamble_and_meta(ts_uid: &str) -> Vec<u8> {
    let mut meta = Vec::new();
    push_dicom_explicit_elem(&mut meta, 0x0002, 0x0001, b"OB", &[0x00, 0x01]);
    push_dicom_explicit_elem(&mut meta, 0x0002, 0x0010, b"UI", ts_uid.as_bytes());

    let mut out = vec![0u8; 128];
    out.extend_from_slice(b"DICM");
    push_dicom_explicit_elem(
        &mut out,
        0x0002,
        0x0000,
        b"UL",
        &(meta.len() as u32).to_le_bytes(),
    );
    out.extend_from_slice(&meta);
    out
}

fn encode_packbits_rle(input: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < input.len() {
        // Check for repeat run >= 3
        let mut run = 1;
        while i + run < input.len() && run < 128 && input[i + run] == input[i] {
            run += 1;
        }
        if run >= 3 {
            out.push((257usize - run) as u8);
            out.push(input[i]);
            i += run;
        } else {
            let start = i;
            let mut lit = 0;
            while i < input.len() && lit < 128 {
                let mut next_run = 1;
                while i + next_run < input.len() && next_run < 3 && input[i + next_run] == input[i]
                {
                    next_run += 1;
                }
                if next_run >= 3 && lit > 0 {
                    break;
                }
                i += 1;
                lit += 1;
            }
            out.push((lit - 1) as u8);
            out.extend_from_slice(&input[start..start + lit]);
        }
    }
    out
}

fn build_dicom_rle_frame(segments: &[&[u8]]) -> Vec<u8> {
    let mut header = vec![0u8; 64];
    header[0..4].copy_from_slice(&(segments.len() as u32).to_le_bytes());
    let mut body = Vec::new();
    for (idx, seg) in segments.iter().enumerate() {
        let offset = (64 + body.len()) as u32;
        header[4 + idx * 4..8 + idx * 4].copy_from_slice(&offset.to_le_bytes());
        let mut encoded = encode_packbits_rle(seg);
        if encoded.len() % 2 == 1 {
            encoded.push(0x80); // -128 no-op pad
        }
        body.extend_from_slice(&encoded);
    }
    header.extend_from_slice(&body);
    header
}

fn push_encapsulated_pixel_data(buf: &mut Vec<u8>, frames: &[Vec<u8>], include_bot: bool) {
    // (7FE0,0010) OB undefined length
    buf.extend_from_slice(&0x7FE0u16.to_le_bytes());
    buf.extend_from_slice(&0x0010u16.to_le_bytes());
    buf.extend_from_slice(b"OB");
    buf.extend_from_slice(&[0, 0]);
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());

    // Prepare even-padded frame fragments
    let padded_frames: Vec<Vec<u8>> = frames
        .iter()
        .map(|f| {
            let mut v = f.clone();
            if v.len() % 2 == 1 {
                v.push(0);
            }
            v
        })
        .collect();

    // Basic Offset Table item
    buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
    buf.extend_from_slice(&0xE000u16.to_le_bytes());
    if include_bot {
        let mut bot = Vec::new();
        let mut off = 0u32;
        for f in &padded_frames {
            bot.extend_from_slice(&off.to_le_bytes());
            off += 8 + f.len() as u32;
        }
        buf.extend_from_slice(&(bot.len() as u32).to_le_bytes());
        buf.extend_from_slice(&bot);
    } else {
        buf.extend_from_slice(&0u32.to_le_bytes());
    }

    // Fragment items
    for f in &padded_frames {
        buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
        buf.extend_from_slice(&0xE000u16.to_le_bytes());
        buf.extend_from_slice(&(f.len() as u32).to_le_bytes());
        buf.extend_from_slice(f);
    }

    // Sequence Delimitation Item
    buf.extend_from_slice(&0xFFFEu16.to_le_bytes());
    buf.extend_from_slice(&0xE0DDu16.to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
}

fn make_minimal_jpeg_8x8(is_luma: bool) -> Vec<u8> {
    let mut dqt = vec![0xFF, 0xDB, 0x00, 0x43, 0x00];
    dqt.resize(dqt.len() + 64, 1);

    let mut dht_dc = vec![0xFF, 0xC4, 0x00, 0x14, 0x00];
    dht_dc.push(1);
    dht_dc.resize(dht_dc.len() + 15, 0);
    dht_dc.push(0x00);

    let mut dht_ac = vec![0xFF, 0xC4, 0x00, 0x14, 0x10];
    dht_ac.push(1);
    dht_ac.resize(dht_ac.len() + 15, 0);
    dht_ac.push(0x00);

    let (sof0, sos, scan_data) = if is_luma {
        (
            vec![
                0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01, 0x01, 0x11, 0x00,
            ],
            vec![0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00],
            vec![0x3Fu8], // 2 zero bits (DC=0, EOB) + 6 padding 1-bits
        )
    } else {
        (
            vec![
                0xFF, 0xC0, 0x00, 0x11, 0x08, 0x00, 0x08, 0x00, 0x08, 0x03, 0x01, 0x11, 0x00, 0x02,
                0x11, 0x00, 0x03, 0x11, 0x00,
            ],
            vec![
                0xFF, 0xDA, 0x00, 0x0C, 0x03, 0x01, 0x00, 0x02, 0x00, 0x03, 0x00, 0x00, 0x3F, 0x00,
            ],
            vec![0x03u8], // 6 zero bits + 2 padding 1-bits
        )
    };

    let mut jpeg = vec![0xFF, 0xD8];
    jpeg.extend_from_slice(&dqt);
    jpeg.extend_from_slice(&dht_dc);
    jpeg.extend_from_slice(&dht_ac);
    jpeg.extend_from_slice(&sof0);
    jpeg.extend_from_slice(&sos);
    jpeg.extend_from_slice(&scan_data);
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

fn make_minimal_j2k_4x4(num_components: u16, bit_depth: u8, signed: bool) -> Vec<u8> {
    let mut b = Vec::new();
    // SOC
    b.extend_from_slice(&[0xFF, 0x4F]);
    // SIZ
    b.extend_from_slice(&[0xFF, 0x51]);
    let lsiz = 38u16 + num_components * 3;
    b.extend_from_slice(&lsiz.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes()); // Rsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // Xsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // Ysiz
    b.extend_from_slice(&0u32.to_be_bytes()); // XOsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // YOsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // XTsiz
    b.extend_from_slice(&4u32.to_be_bytes()); // YTsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // XTOsiz
    b.extend_from_slice(&0u32.to_be_bytes()); // YTOsiz
    b.extend_from_slice(&num_components.to_be_bytes());
    let ssiz = (bit_depth - 1) | if signed { 0x80 } else { 0x00 };
    for _ in 0..num_components {
        b.extend_from_slice(&[ssiz, 0x01, 0x01]);
    }
    // COD: LRCP, 1 layer, no MCT, 0 decomp levels, 16x16 codeblock, 5-3 reversible
    b.extend_from_slice(&[0xFF, 0x52]);
    b.extend_from_slice(&12u16.to_be_bytes());
    b.push(0x00);
    b.push(0x00);
    b.extend_from_slice(&1u16.to_be_bytes());
    b.push(0x00);
    b.push(0x00);
    b.push(0x02);
    b.push(0x02);
    b.push(0x00);
    b.push(0x01);
    // QCD: reversible, 2 guard bits, LL0 exponent = bit_depth
    b.extend_from_slice(&[0xFF, 0x5C]);
    b.extend_from_slice(&4u16.to_be_bytes());
    b.push(0x40);
    b.push(bit_depth << 3);
    // SOT: tile 0, Psot = 12 + 2 + num_components
    b.extend_from_slice(&[0xFF, 0x90]);
    b.extend_from_slice(&10u16.to_be_bytes());
    b.extend_from_slice(&0u16.to_be_bytes());
    let psot = 14u32 + u32::from(num_components);
    b.extend_from_slice(&psot.to_be_bytes());
    b.push(0x00);
    b.push(0x01);
    // SOD + empty packet per component (decoded samples = 0 -> +2^(bit_depth-1) DC shift)
    b.extend_from_slice(&[0xFF, 0x93]);
    b.resize(b.len() + usize::from(num_components), 0x00);
    // EOC
    b.extend_from_slice(&[0xFF, 0xD9]);
    b
}

// ============================================================================
// Synthetic Binary Builders: NIfTI-1 & NIfTI-2
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_nifti1(
    big_endian: bool,
    dims: [i16; 8],
    pixdims: [f32; 8],
    datatype: i16,
    bitpix: i16,
    scl_slope: f32,
    scl_inter: f32,
    xyzt_units: u8,
    descrip: &str,
    payload: &[u8],
) -> Vec<u8> {
    let mut hdr = vec![0u8; 352];
    let write_i16 = |buf: &mut [u8], off: usize, v: i16| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 2].copy_from_slice(&b);
    };
    let write_i32 = |buf: &mut [u8], off: usize, v: i32| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };
    let write_f32 = |buf: &mut [u8], off: usize, v: f32| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };

    write_i32(&mut hdr, 0, 348);
    for (i, &d) in dims.iter().enumerate() {
        write_i16(&mut hdr, 40 + i * 2, d);
    }
    write_i16(&mut hdr, 70, datatype);
    write_i16(&mut hdr, 72, bitpix);
    for (i, &pd) in pixdims.iter().enumerate() {
        write_f32(&mut hdr, 76 + i * 4, pd);
    }
    write_f32(&mut hdr, 108, 352.0); // vox_offset
    write_f32(&mut hdr, 112, scl_slope);
    write_f32(&mut hdr, 116, scl_inter);
    hdr[123] = xyzt_units;
    let desc_bytes = descrip.as_bytes();
    let copy_len = desc_bytes.len().min(80);
    hdr[148..148 + copy_len].copy_from_slice(&desc_bytes[..copy_len]);
    hdr[344..348].copy_from_slice(b"n+1\0");

    hdr.extend_from_slice(payload);
    hdr
}

#[allow(clippy::too_many_arguments)]
fn build_nifti2(
    big_endian: bool,
    dims: [i64; 8],
    pixdims: [f64; 8],
    datatype: i16,
    bitpix: i16,
    scl_slope: f64,
    scl_inter: f64,
    xyzt_units: i32,
    descrip: &str,
    payload: &[u8],
) -> Vec<u8> {
    let mut hdr = vec![0u8; 544];
    let write_i16 = |buf: &mut [u8], off: usize, v: i16| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 2].copy_from_slice(&b);
    };
    let write_i32 = |buf: &mut [u8], off: usize, v: i32| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 4].copy_from_slice(&b);
    };
    let write_i64 = |buf: &mut [u8], off: usize, v: i64| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 8].copy_from_slice(&b);
    };
    let write_f64 = |buf: &mut [u8], off: usize, v: f64| {
        let b = if big_endian {
            v.to_be_bytes()
        } else {
            v.to_le_bytes()
        };
        buf[off..off + 8].copy_from_slice(&b);
    };

    write_i32(&mut hdr, 0, 540);
    hdr[4..12].copy_from_slice(b"n+2\0\r\n\x1A\n");
    write_i16(&mut hdr, 12, datatype);
    write_i16(&mut hdr, 14, bitpix);
    for (i, &d) in dims.iter().enumerate() {
        write_i64(&mut hdr, 16 + i * 8, d);
    }
    for (i, &pd) in pixdims.iter().enumerate() {
        write_f64(&mut hdr, 104 + i * 8, pd);
    }
    write_i64(&mut hdr, 168, 544); // vox_offset
    write_f64(&mut hdr, 176, scl_slope);
    write_f64(&mut hdr, 184, scl_inter);
    let desc_bytes = descrip.as_bytes();
    let copy_len = desc_bytes.len().min(80);
    hdr[240..240 + copy_len].copy_from_slice(&desc_bytes[..copy_len]);
    write_i32(&mut hdr, 500, xyzt_units);

    hdr.extend_from_slice(payload);
    hdr
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

// ============================================================================
// Synthetic Binary Builders: RIFF/AVI
// ============================================================================

fn riff_chunk(id: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(8 + payload.len() + (payload.len() & 1));
    out.extend_from_slice(id);
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
    if payload.len() % 2 == 1 {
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

#[allow(clippy::too_many_arguments)]
fn build_avi(
    width: i32,
    height: i32,
    bit_count: u16,
    handler: &[u8; 4],
    compression: &[u8; 4],
    fps_num: u32,
    fps_den: u32,
    chunk_kind: &[u8; 2],
    frames: &[Vec<u8>],
    wrap_in_rec: bool,
) -> Vec<u8> {
    // avih (56 bytes)
    let mut avih = vec![0u8; 56];
    let usec = if fps_num > 0 {
        ((1_000_000u64 * u64::from(fps_den)) / u64::from(fps_num)) as u32
    } else {
        33_333
    };
    avih[0..4].copy_from_slice(&usec.to_le_bytes());
    avih[16..20].copy_from_slice(&(frames.len() as u32).to_le_bytes());
    avih[24..28].copy_from_slice(&1u32.to_le_bytes()); // dwStreams
    avih[32..36].copy_from_slice(&(width.unsigned_abs()).to_le_bytes());
    avih[36..40].copy_from_slice(&(height.unsigned_abs()).to_le_bytes());

    // strh (56 bytes)
    let mut strh = vec![0u8; 56];
    strh[0..4].copy_from_slice(b"vids");
    strh[4..8].copy_from_slice(handler);
    strh[20..24].copy_from_slice(&fps_den.to_le_bytes());
    strh[24..28].copy_from_slice(&fps_num.to_le_bytes());
    strh[32..36].copy_from_slice(&(frames.len() as u32).to_le_bytes());

    // strf (BITMAPINFOHEADER, 40 bytes)
    let mut strf = vec![0u8; 40];
    strf[0..4].copy_from_slice(&40u32.to_le_bytes());
    strf[4..8].copy_from_slice(&width.to_le_bytes());
    strf[8..12].copy_from_slice(&height.to_le_bytes());
    strf[12..14].copy_from_slice(&1u16.to_le_bytes());
    strf[14..16].copy_from_slice(&bit_count.to_le_bytes());
    strf[16..20].copy_from_slice(compression);

    let mut strl_body = Vec::new();
    strl_body.extend_from_slice(&riff_chunk(b"strh", &strh));
    strl_body.extend_from_slice(&riff_chunk(b"strf", &strf));

    let mut hdrl_body = Vec::new();
    hdrl_body.extend_from_slice(&riff_chunk(b"avih", &avih));
    hdrl_body.extend_from_slice(&riff_list(b"strl", &strl_body));

    let mut movi_body = Vec::new();
    let id = [b'0', b'0', chunk_kind[0], chunk_kind[1]];
    for f in frames {
        let frame_chunk = riff_chunk(&id, f);
        if wrap_in_rec {
            let mut rec_body = frame_chunk;
            rec_body.extend_from_slice(&riff_chunk(b"01wb", &[0xAA, 0xBB, 0xCC, 0xDD]));
            movi_body.extend_from_slice(&riff_list(b"rec ", &rec_body));
        } else {
            movi_body.extend_from_slice(&frame_chunk);
        }
    }

    let mut avi_body = Vec::new();
    avi_body.extend_from_slice(b"AVI ");
    avi_body.extend_from_slice(&riff_list(b"hdrl", &hdrl_body));
    avi_body.extend_from_slice(&riff_list(b"movi", &movi_body));

    let mut out = Vec::new();
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(avi_body.len() as u32).to_le_bytes());
    out.extend_from_slice(&avi_body);
    out
}

// ============================================================================
// 1. DICOM PS3.10 Tests
// ============================================================================

#[test]
fn test_dicom_explicit_vr_16bit_signed_multiframe_and_metadata() {
    let mut dcm = build_dicom_preamble_and_meta(TS_EXPLICIT_VR_LE);
    push_dicom_explicit_elem(&mut dcm, 0x0008, 0x0060, b"CS", b"CT");
    push_dicom_explicit_elem(&mut dcm, 0x0008, 0x1030, b"LO", b"Micro-CT Femur Scan");
    push_dicom_explicit_elem(&mut dcm, 0x0010, 0x0010, b"PN", b"Mouse^Phantom01");
    push_dicom_explicit_elem(&mut dcm, 0x0010, 0x0020, b"LO", b"M-0042");
    push_dicom_explicit_elem(&mut dcm, 0x0018, 0x0050, b"DS", b"0.050");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0002, b"US", &1u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0004, b"CS", b"MONOCHROME2");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0008, b"IS", b"3");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0010, b"US", &2u16.to_le_bytes()); // Rows
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0011, b"US", &3u16.to_le_bytes()); // Columns
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0030, b"DS", b"0.025\\0.020"); // row_mm \ col_mm
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0100, b"US", &16u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0101, b"US", &16u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0102, b"US", &15u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0103, b"US", &1u16.to_le_bytes()); // signed
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x1050, b"DS", b"400\\300");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x1051, b"DS", b"2000\\1500");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x1052, b"DS", b"-1024");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x1053, b"DS", b"1.0");

    let frame0: [i16; 6] = [-1000, -500, 0, 250, 1000, 3000];
    let frame1: [i16; 6] = [-800, -200, 50, 400, 1200, 2500];
    let frame2: [i16; 6] = [-1024, 0, 100, 500, 1500, 4000];
    let mut raw_pixels = Vec::new();
    for s in frame0.iter().chain(frame1.iter()).chain(frame2.iter()) {
        raw_pixels.extend_from_slice(&s.to_le_bytes());
    }
    push_dicom_explicit_elem(&mut dcm, 0x7FE0, 0x0010, b"OW", &raw_pixels);

    let sniff = sniff_format(&dcm, None);
    assert_eq!(sniff.format, DetectedFormat::Dicom);
    assert!(!sniff.requires_external_bridge);

    let img = decode_bytes(&dcm, Some("femur.dcm")).unwrap();
    assert_eq!(img.format, DetectedFormat::Dicom);
    assert_eq!(img.size_x, 3);
    assert_eq!(img.size_y, 2);
    assert_eq!(img.size_z, 3);
    assert_eq!(img.size_c, 1);
    assert_eq!(img.size_t, 1);
    assert_eq!(img.source_pixel_type, PixelType::I16);
    assert_eq!(img.effective_bit_depth, 16);
    assert_eq!(img.planes.len(), 3);
    assert_eq!(img.planes[0].pixels, PixelBuffer::I16(frame0.to_vec()));
    assert_eq!(img.planes[1].pixels, PixelBuffer::I16(frame1.to_vec()));
    assert_eq!(img.planes[2].pixels, PixelBuffer::I16(frame2.to_vec()));

    // Physical calibration: mm -> µm (PixelSpacing is [row=Y, col=X])
    assert_eq!(img.calibration.unit, "µm");
    assert!((img.calibration.size_x.unwrap() - 20.0).abs() < 1e-9);
    assert!((img.calibration.size_y.unwrap() - 25.0).abs() < 1e-9);
    assert!((img.calibration.size_z.unwrap() - 50.0).abs() < 1e-9);

    // RUO & DICOM metadata tags
    assert_eq!(
        img.metadata
            .get("pixelogy.regulatory_notice")
            .map(String::as_str),
        Some(RUO_NOTICE)
    );
    assert_eq!(
        img.metadata
            .get("dicom.research_use_only")
            .map(String::as_str),
        Some("true")
    );
    assert_eq!(
        img.metadata.get("dicom.modality").map(String::as_str),
        Some("CT")
    );
    assert_eq!(
        img.metadata.get("dicom.patient_name").map(String::as_str),
        Some("Mouse^Phantom01")
    );
    assert_eq!(
        img.metadata
            .get("dicom.rescale_intercept")
            .map(String::as_str),
        Some("-1024")
    );
    assert_eq!(
        img.metadata.get("dicom.window_center").map(String::as_str),
        Some("400\\300")
    );
    // Stored display window: (400 - 1000 - (-1024))/1 = 424 .. (400 + 1000 - (-1024))/1 = 2424
    assert!((img.channels[0].display_min.unwrap() - 424.0).abs() < 1e-6);
    assert!((img.channels[0].display_max.unwrap() - 2424.0).abs() < 1e-6);
}

#[test]
fn test_dicom_implicit_vr_le_with_sequence_and_12bit_unsigned() {
    let mut dcm = build_dicom_preamble_and_meta(TS_IMPLICIT_VR_LE);
    push_dicom_implicit_elem(&mut dcm, 0x0008, 0x0060, b"MR");

    // Insert an undefined-length sequence (0008,1115) with one undefined-length item
    dcm.extend_from_slice(&0x0008u16.to_le_bytes());
    dcm.extend_from_slice(&0x1115u16.to_le_bytes());
    dcm.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    // Item start (undefined length)
    dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
    dcm.extend_from_slice(&0xE000u16.to_le_bytes());
    dcm.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    push_dicom_implicit_elem(&mut dcm, 0x0020, 0x000E, b"1.2.3.4.5");
    // Item delimitation
    dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
    dcm.extend_from_slice(&0xE00Du16.to_le_bytes());
    dcm.extend_from_slice(&0u32.to_le_bytes());
    // Sequence delimitation
    dcm.extend_from_slice(&0xFFFEu16.to_le_bytes());
    dcm.extend_from_slice(&0xE0DDu16.to_le_bytes());
    dcm.extend_from_slice(&0u32.to_le_bytes());

    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0002, &1u16.to_le_bytes());
    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0010, &2u16.to_le_bytes());
    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0011, &2u16.to_le_bytes());
    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0100, &16u16.to_le_bytes());
    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0101, &12u16.to_le_bytes()); // 12-bit stored
    push_dicom_implicit_elem(&mut dcm, 0x0028, 0x0103, &0u16.to_le_bytes());

    // Include garbage high overlay bits above bit 11 to verify masking
    let raw_vals: [u16; 4] = [0xF000 | 10, 0xA000 | 512, 0x0FFF, 4095];
    let mut raw = Vec::new();
    for v in raw_vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    push_dicom_implicit_elem(&mut dcm, 0x7FE0, 0x0010, &raw);

    let img = decode_bytes(&dcm, Some("mri_implicit.dcm")).unwrap();
    assert_eq!(img.source_pixel_type, PixelType::U16);
    assert_eq!(img.effective_bit_depth, 12);
    assert_eq!(
        img.planes[0].pixels,
        PixelBuffer::U16(vec![10, 512, 4095, 4095])
    );
}

#[test]
fn test_dicom_rle_lossless_16bit_multiframe_and_8bit_rgb() {
    // 1A. 16-bit signed 2-frame RLE with Basic Offset Table
    let f0: [i16; 4] = [-500, -500, 1234, 1234];
    let f1: [i16; 4] = [0, 32767, -32768, 42];

    let make_rle_16 = |vals: &[i16]| -> Vec<u8> {
        let hi: Vec<u8> = vals.iter().map(|v| ((*v as u16) >> 8) as u8).collect();
        let lo: Vec<u8> = vals.iter().map(|v| (*v as u16) as u8).collect();
        build_dicom_rle_frame(&[&hi, &lo])
    };

    let mut dcm = build_dicom_preamble_and_meta(TS_RLE_LOSSLESS);
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0002, b"US", &1u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0008, b"IS", b"2");
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0010, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0011, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0100, b"US", &16u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0101, b"US", &16u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm, 0x0028, 0x0103, b"US", &1u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm, &[make_rle_16(&f0), make_rle_16(&f1)], true);

    let img = decode_bytes(&dcm, Some("rle16.dcm")).unwrap();
    assert_eq!(img.size_z, 2);
    assert_eq!(img.planes[0].pixels, PixelBuffer::I16(f0.to_vec()));
    assert_eq!(img.planes[1].pixels, PixelBuffer::I16(f1.to_vec()));

    // 1B. 8-bit RGB RLE (3 segments)
    let r = [10u8, 20, 30, 40];
    let g = [50u8, 60, 70, 80];
    let b = [90u8, 100, 110, 120];
    let rgb_rle = build_dicom_rle_frame(&[&r, &g, &b]);

    let mut dcm_rgb = build_dicom_preamble_and_meta(TS_RLE_LOSSLESS);
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0002, b"US", &3u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0004, b"CS", b"RGB");
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0010, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0011, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0100, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0101, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_rgb, 0x0028, 0x0103, b"US", &0u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm_rgb, &[rgb_rle], false);

    let img_rgb = decode_bytes(&dcm_rgb, Some("rle_rgb.dcm")).unwrap();
    assert_eq!(img_rgb.size_c, 3);
    assert_eq!(
        img_rgb.planes[0].pixels,
        PixelBuffer::U8(vec![10, 50, 90, 20, 60, 100, 30, 70, 110, 40, 80, 120])
    );
}

#[test]
fn test_dicom_jpeg_baseline_and_jpeg2000_8bit_and_16bit() {
    // Baseline JPEG (1.2.840.10008.1.2.4.50) RGB 2-frame
    let jpg_rgb = make_minimal_jpeg_8x8(false);
    let mut dcm_jpg = build_dicom_preamble_and_meta(TS_JPEG_BASELINE);
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0002, b"US", &3u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0004, b"CS", b"YBR_FULL_422");
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0008, b"IS", b"2");
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0010, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0011, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0100, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0101, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_jpg, 0x0028, 0x0103, b"US", &0u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm_jpg, &[jpg_rgb.clone(), jpg_rgb], true);

    let img_jpg = decode_bytes(&dcm_jpg, Some("us_jpeg.dcm")).unwrap();
    assert_eq!(img_jpg.size_x, 8);
    assert_eq!(img_jpg.size_y, 8);
    assert_eq!(img_jpg.size_z, 2);
    assert_eq!(img_jpg.size_c, 3);
    assert_eq!(
        img_jpg.planes[0].pixels,
        PixelBuffer::U8(vec![128u8; 8 * 8 * 3])
    );
    assert_eq!(
        img_jpg.planes[1].pixels,
        PixelBuffer::U8(vec![128u8; 8 * 8 * 3])
    );

    // JPEG 2000 Lossless (.90) 8-bit RGB
    let j2k_rgb = make_minimal_j2k_4x4(3, 8, false);
    let mut dcm_j2k_rgb = build_dicom_preamble_and_meta(TS_JPEG2000_LOSSLESS);
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0002, b"US", &3u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0004, b"CS", b"RGB");
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0010, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0011, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0100, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0101, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_rgb, 0x0028, 0x0103, b"US", &0u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm_j2k_rgb, &[j2k_rgb], false);

    let img_j2k_rgb = decode_bytes(&dcm_j2k_rgb, Some("j2k_rgb.dcm")).unwrap();
    assert_eq!(
        img_j2k_rgb.planes[0].pixels,
        PixelBuffer::U8(vec![128u8; 4 * 4 * 3])
    );

    // JPEG 2000 (.91) 12-bit unsigned grayscale -> DC shift 2^11 = 2048 preserved in U16!
    let j2k_u12 = make_minimal_j2k_4x4(1, 12, false);
    let mut dcm_j2k_u12 = build_dicom_preamble_and_meta(TS_JPEG2000);
    push_dicom_explicit_elem(&mut dcm_j2k_u12, 0x0028, 0x0002, b"US", &1u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_u12, 0x0028, 0x0010, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_u12, 0x0028, 0x0011, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(
        &mut dcm_j2k_u12,
        0x0028,
        0x0100,
        b"US",
        &16u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_j2k_u12,
        0x0028,
        0x0101,
        b"US",
        &12u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(&mut dcm_j2k_u12, 0x0028, 0x0103, b"US", &0u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm_j2k_u12, &[j2k_u12], false);

    let img_j2k_u12 = decode_bytes(&dcm_j2k_u12, Some("j2k_u12.dcm")).unwrap();
    assert_eq!(img_j2k_u12.source_pixel_type, PixelType::U16);
    assert_eq!(
        img_j2k_u12.planes[0].pixels,
        PixelBuffer::U16(vec![2048u16; 16])
    );

    // JPEG 2000 (.90) 12-bit signed grayscale -> DC shift subtracted back to 0 in I16!
    let j2k_i12 = make_minimal_j2k_4x4(1, 12, true);
    let mut dcm_j2k_i12 = build_dicom_preamble_and_meta(TS_JPEG2000_LOSSLESS);
    push_dicom_explicit_elem(&mut dcm_j2k_i12, 0x0028, 0x0002, b"US", &1u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_i12, 0x0028, 0x0010, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(&mut dcm_j2k_i12, 0x0028, 0x0011, b"US", &4u16.to_le_bytes());
    push_dicom_explicit_elem(
        &mut dcm_j2k_i12,
        0x0028,
        0x0100,
        b"US",
        &16u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_j2k_i12,
        0x0028,
        0x0101,
        b"US",
        &12u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(&mut dcm_j2k_i12, 0x0028, 0x0103, b"US", &1u16.to_le_bytes());
    push_encapsulated_pixel_data(&mut dcm_j2k_i12, &[j2k_i12], false);

    let img_j2k_i12 = decode_bytes(&dcm_j2k_i12, Some("j2k_i12.dcm")).unwrap();
    assert_eq!(img_j2k_i12.source_pixel_type, PixelType::I16);
    assert_eq!(
        img_j2k_i12.planes[0].pixels,
        PixelBuffer::I16(vec![0i16; 16])
    );
}

// ============================================================================
// 2. NIfTI-1, NIfTI-2 & `.nii.gz` Tests
// ============================================================================

#[test]
fn test_nifti1_le_be_datatypes_4d_calibration_and_scaling() {
    // 2A. NIfTI-1 LE 3D i16 with no scaling (scl_slope=0) + mm->um calibration
    let voxels_i16: Vec<i16> = vec![-100, -50, 0, 50, 100, 200, 300, 400]; // 2x2x2
    let mut payload = Vec::new();
    for v in &voxels_i16 {
        payload.extend_from_slice(&v.to_le_bytes());
    }
    let nii_i16 = build_nifti1(
        false,
        [3, 2, 2, 2, 1, 1, 1, 1],
        [1.0, 0.5, 0.25, 1.0, 0.0, 0.0, 0.0, 0.0],
        4, // DT_INT16
        16,
        0.0,
        0.0,
        2, // mm
        "Preclinical Micro-CT Volume",
        &payload,
    );
    assert_eq!(sniff_format(&nii_i16, None).format, DetectedFormat::Nifti);
    let img = decode_bytes(&nii_i16, Some("brain.nii")).unwrap();
    assert_eq!(img.format, DetectedFormat::Nifti);
    assert_eq!(img.size_x, 2);
    assert_eq!(img.size_y, 2);
    assert_eq!(img.size_z, 2);
    assert_eq!(img.size_t, 1);
    assert_eq!(img.source_pixel_type, PixelType::I16);
    assert_eq!(
        img.planes[0].pixels,
        PixelBuffer::I16(vec![-100, -50, 0, 50])
    );
    assert_eq!(
        img.planes[1].pixels,
        PixelBuffer::I16(vec![100, 200, 300, 400])
    );
    assert_eq!(img.calibration.unit, "µm");
    assert!((img.calibration.size_x.unwrap() - 500.0).abs() < 1e-6);
    assert!((img.calibration.size_y.unwrap() - 250.0).abs() < 1e-6);
    assert!((img.calibration.size_z.unwrap() - 1000.0).abs() < 1e-6);
    assert_eq!(
        img.metadata
            .get("pixelogy.regulatory_notice")
            .map(String::as_str),
        Some(RUO_NOTICE)
    );

    // 2B. NIfTI-1 Big-Endian 4D f32 (2x2x2x2) with temporal pixdim in seconds
    let mut payload_be = Vec::new();
    for i in 0..16 {
        payload_be.extend_from_slice(&(i as f32 * 0.5).to_be_bytes());
    }
    let nii_be = build_nifti1(
        true,
        [4, 2, 2, 2, 2, 1, 1, 1],
        [1.0, 1.0, 1.0, 2.0, 0.75, 0.0, 0.0, 0.0],
        16, // DT_FLOAT32
        32,
        1.0,
        0.0,
        2 | 8, // mm + sec
        "4D fMRI BE",
        &payload_be,
    );
    let img_be = decode_bytes(&nii_be, Some("fmri_be.nii")).unwrap();
    assert_eq!(img_be.size_z, 2);
    assert_eq!(img_be.size_t, 2);
    assert_eq!(img_be.planes.len(), 4);
    assert_eq!(
        img_be.metadata.get("nifti.endianness").map(String::as_str),
        Some("big")
    );
    assert!((img_be.calibration.time_increment_s.unwrap() - 0.75).abs() < 1e-6);
    // Last plane (z=1, t=1) should be indices 12..16 => 6.0, 6.5, 7.0, 7.5
    assert_eq!(
        img_be.planes[3].pixels,
        PixelBuffer::F32(vec![6.0, 6.5, 7.0, 7.5])
    );

    // 2C. NIfTI-1 u8 with scl_slope=2.0, scl_inter=-10.0 -> scaled F32
    let nii_scaled = build_nifti1(
        false,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0, 0.1, 0.1, 0.0, 0.0, 0.0, 0.0, 0.0],
        2, // DT_UINT8
        8,
        2.0,
        -10.0,
        2,
        "Scaled",
        &[5, 10, 15, 20],
    );
    let img_sc = decode_bytes(&nii_scaled, Some("scaled.nii")).unwrap();
    assert_eq!(img_sc.source_pixel_type, PixelType::F32);
    assert!(img_sc.linearization_applied.is_some());
    assert_eq!(
        img_sc.planes[0].pixels,
        PixelBuffer::F32(vec![0.0, 10.0, 20.0, 30.0])
    );

    // 2D. NIfTI-1 u16 lossless & f64 lossless->f32
    let u16_vals = [100u16, 1000, 40000, 65535];
    let u16_payload: Vec<u8> = u16_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nii_u16 = build_nifti1(
        false,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0; 8],
        512,
        16,
        0.0,
        0.0,
        3, // um directly
        "U16",
        &u16_payload,
    );
    let img_u16 = decode_bytes(&nii_u16, Some("u16.nii")).unwrap();
    assert_eq!(
        img_u16.planes[0].pixels,
        PixelBuffer::U16(u16_vals.to_vec())
    );
    assert!((img_u16.calibration.size_x.unwrap() - 1.0).abs() < 1e-9);

    let f64_vals = [1.25f64, -2.5, 3.75, 100.5];
    let f64_payload: Vec<u8> = f64_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nii_f64 = build_nifti1(
        false,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0; 8],
        64, // DT_FLOAT64
        64,
        0.0,
        0.0,
        2,
        "F64",
        &f64_payload,
    );
    let img_f64 = decode_bytes(&nii_f64, Some("f64.nii")).unwrap();
    assert_eq!(img_f64.source_pixel_type, PixelType::F64);
    assert_eq!(
        img_f64.planes[0].pixels,
        PixelBuffer::F32(vec![1.25, -2.5, 3.75, 100.5])
    );
}

#[test]
fn test_nifti2_and_gzipped_nii_gz_detection() {
    let vals: Vec<u16> = vec![10, 20, 30, 40, 50, 60, 70, 80];
    let payload: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let nii2 = build_nifti2(
        false,
        [3, 2, 2, 2, 1, 1, 1, 1],
        [1.0, 0.15, 0.15, 0.30, 0.0, 0.0, 0.0, 0.0],
        512, // DT_UINT16
        16,
        0.0,
        0.0,
        2, // mm
        "NIfTI-2 3D Volume",
        &payload,
    );
    assert_eq!(sniff_format(&nii2, None).format, DetectedFormat::Nifti);

    let gz_nii2 = gzip_bytes(&nii2);
    // Sniff gzipped NIfTI-2 WITHOUT filename hint
    assert_eq!(sniff_format(&gz_nii2, None).format, DetectedFormat::Nifti);

    let img = decode_bytes(&gz_nii2, Some("volume_v2.nii.gz")).unwrap();
    assert_eq!(img.format, DetectedFormat::Nifti);
    assert_eq!(
        img.metadata.get("nifti.version").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        img.metadata.get("nifti.gzipped").map(String::as_str),
        Some("true")
    );
    assert_eq!(img.size_z, 2);
    assert_eq!(img.planes[0].pixels, PixelBuffer::U16(vec![10, 20, 30, 40]));
    assert_eq!(img.planes[1].pixels, PixelBuffer::U16(vec![50, 60, 70, 80]));
    assert!((img.calibration.size_x.unwrap() - 150.0).abs() < 1e-6);
    assert!((img.calibration.size_z.unwrap() - 300.0).abs() < 1e-6);

    // Big-Endian NIfTI-2 gzipped
    let f32_be: Vec<u8> = [1.5f32, 2.5, 3.5, 4.5]
        .iter()
        .flat_map(|v| v.to_be_bytes())
        .collect();
    let nii2_be = build_nifti2(
        true,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0],
        16,
        32,
        0.0,
        0.0,
        2,
        "NIfTI-2 BE",
        &f32_be,
    );
    let img_be = decode_bytes(&gzip_bytes(&nii2_be), None).unwrap();
    assert_eq!(
        img_be.metadata.get("nifti.endianness").map(String::as_str),
        Some("big")
    );
    assert_eq!(
        img_be.planes[0].pixels,
        PixelBuffer::F32(vec![1.5, 2.5, 3.5, 4.5])
    );
}

// ============================================================================
// 3. RIFF/AVI Tests (Uncompressed RGB, Y800 Grayscale, MJPEG)
// ============================================================================

#[test]
fn test_avi_uncompressed_rgb_bottom_up_padding_and_y800_grayscale() {
    // 3A. 5x2 24-bit BGR bottom-up BI_RGB (width=5 => 15 bytes/row -> 16-byte 4-byte padded stride!)
    // Top row (y=0) in RGB: (10,20,30) repeated 5 times
    // Bottom row (y=1) in RGB: (40,50,60) repeated 5 times
    let mut frame_bottom_up = Vec::new();
    // Bottom-up stores y=1 first, then y=0; BGR order + 1 pad byte per row
    for _ in 0..5 {
        frame_bottom_up.extend_from_slice(&[60, 50, 40]);
    }
    frame_bottom_up.push(0); // row padding to 16 bytes
    for _ in 0..5 {
        frame_bottom_up.extend_from_slice(&[30, 20, 10]);
    }
    frame_bottom_up.push(0);

    let avi_rgb = build_avi(
        5,
        2,
        24,
        b"DIB ",
        &[0, 0, 0, 0],
        30,
        1,
        b"db",
        &[frame_bottom_up.clone(), frame_bottom_up],
        false,
    );
    assert_eq!(sniff_format(&avi_rgb, None).format, DetectedFormat::Avi);

    let img = decode_bytes(&avi_rgb, Some("behavior.avi")).unwrap();
    assert_eq!(img.format, DetectedFormat::Avi);
    assert_eq!(img.size_x, 5);
    assert_eq!(img.size_y, 2);
    assert_eq!(img.size_c, 3);
    assert_eq!(img.size_t, 2);
    assert!((img.calibration.time_increment_s.unwrap() - (1.0 / 30.0)).abs() < 1e-9);
    assert_eq!(
        img.metadata.get("avi.frame_count").map(String::as_str),
        Some("2")
    );

    let mut expected_rgb = Vec::new();
    for _ in 0..5 {
        expected_rgb.extend_from_slice(&[10, 20, 30]);
    }
    for _ in 0..5 {
        expected_rgb.extend_from_slice(&[40, 50, 60]);
    }
    assert_eq!(img.planes[0].pixels, PixelBuffer::U8(expected_rgb.clone()));
    assert_eq!(img.planes[1].pixels, PixelBuffer::U8(expected_rgb));

    // 3B. Y800 8-bit grayscale top-down (3 frames, 4x2)
    let f0 = vec![10u8, 20, 30, 40, 50, 60, 70, 80];
    let f1 = vec![11u8, 21, 31, 41, 51, 61, 71, 81];
    let f2 = vec![12u8, 22, 32, 42, 52, 62, 72, 82];
    let avi_y800 = build_avi(
        4,
        2,
        8,
        b"Y800",
        b"Y800",
        25,
        1,
        b"db",
        &[f0.clone(), f1.clone(), f2.clone()],
        false,
    );
    let img_y8 = decode_bytes(&avi_y800, Some("cilia_y800.avi")).unwrap();
    assert_eq!(img_y8.size_c, 1);
    assert_eq!(img_y8.size_t, 3);
    assert!((img_y8.calibration.time_increment_s.unwrap() - 0.04).abs() < 1e-9);
    assert_eq!(img_y8.planes[0].pixels, PixelBuffer::U8(f0));
    assert_eq!(img_y8.planes[1].pixels, PixelBuffer::U8(f1));
    assert_eq!(img_y8.planes[2].pixels, PixelBuffer::U8(f2));
}

#[test]
fn test_avi_mjpeg_multiframe_with_rec_lists_and_luma() {
    let jpg_rgb = make_minimal_jpeg_8x8(false);
    let avi_mjpg = build_avi(
        8,
        8,
        24,
        b"MJPG",
        b"MJPG",
        60,
        1,
        b"dc",
        &[jpg_rgb.clone(), jpg_rgb.clone(), jpg_rgb],
        true, // wrapped in LIST 'rec ' interleaved with 01wb audio chunks
    );
    let img = decode_bytes(&avi_mjpg, Some("cardio_mjpg.avi")).unwrap();
    assert_eq!(img.format, DetectedFormat::Avi);
    assert_eq!(img.size_x, 8);
    assert_eq!(img.size_y, 8);
    assert_eq!(img.size_c, 3);
    assert_eq!(img.size_t, 3);
    assert!((img.calibration.time_increment_s.unwrap() - (1.0 / 60.0)).abs() < 1e-9);
    assert_eq!(
        img.metadata.get("avi.codec_fourcc").map(String::as_str),
        Some("MJPG")
    );
    for (t, plane) in img.planes.iter().enumerate() {
        assert_eq!(plane.t, t);
        assert_eq!(plane.pixels, PixelBuffer::U8(vec![128u8; 8 * 8 * 3]));
    }

    // Luma MJPEG
    let jpg_luma = make_minimal_jpeg_8x8(true);
    let avi_luma = build_avi(
        8,
        8,
        8,
        b"MJPG",
        b"MJPG",
        10,
        1,
        b"dc",
        &[jpg_luma.clone(), jpg_luma],
        false,
    );
    let img_luma = decode_bytes(&avi_luma, Some("miniscope_mjpg.avi")).unwrap();
    assert_eq!(img_luma.size_c, 1);
    assert_eq!(img_luma.size_t, 2);
    assert_eq!(img_luma.planes[0].pixels, PixelBuffer::U8(vec![128u8; 64]));
}

// ============================================================================
// 4. Malformed / Truncated / Fuzzed Header Panic-Free Tests
// ============================================================================

#[test]
fn test_malformed_truncated_and_fuzzed_medical_and_video_headers_never_panic() {
    // Valid seed files
    let mut valid_dcm = build_dicom_preamble_and_meta(TS_EXPLICIT_VR_LE);
    push_dicom_explicit_elem(&mut valid_dcm, 0x0028, 0x0010, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut valid_dcm, 0x0028, 0x0011, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut valid_dcm, 0x0028, 0x0100, b"US", &8u16.to_le_bytes());
    push_dicom_explicit_elem(&mut valid_dcm, 0x7FE0, 0x0010, b"OB", &[1, 2, 3, 4]);

    let valid_nii1 = build_nifti1(
        false,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0; 8],
        2,
        8,
        0.0,
        0.0,
        2,
        "seed",
        &[1, 2, 3, 4],
    );
    let valid_nii2 = build_nifti2(
        false,
        [2, 2, 2, 1, 1, 1, 1, 1],
        [1.0; 8],
        2,
        8,
        0.0,
        0.0,
        2,
        "seed2",
        &[1, 2, 3, 4],
    );
    let valid_nii_gz = gzip_bytes(&valid_nii1);
    let valid_avi = build_avi(
        4,
        2,
        8,
        b"Y800",
        b"Y800",
        30,
        1,
        b"db",
        &[vec![1u8; 8]],
        false,
    );

    // 4A. Exhaustive prefix truncation check (every prefix must be panic-free)
    for seed in [
        &valid_dcm,
        &valid_nii1,
        &valid_nii2,
        &valid_nii_gz,
        &valid_avi,
    ] {
        for cut in 0..seed.len() {
            let slice = &seed[..cut];
            let _ = sniff_format(slice, None);
            let _ = decode_bytes(slice, None);
        }
    }

    // 4B. Explicit hostile payloads (huge dims, unsupported TS/codec, bogus lengths, corrupt gzip)
    // Unsupported DICOM Transfer Syntax
    let mut bad_ts = build_dicom_preamble_and_meta("1.2.840.10008.1.2.4.9999");
    push_dicom_explicit_elem(&mut bad_ts, 0x0028, 0x0010, b"US", &2u16.to_le_bytes());
    push_dicom_explicit_elem(&mut bad_ts, 0x0028, 0x0011, b"US", &2u16.to_le_bytes());
    assert!(matches!(
        decode_bytes(&bad_ts, Some("bad_ts.dcm")),
        Err(CodecError::UnsupportedFormat(_))
    ));

    // Huge NIfTI dimensions (overflow / memory-limit guardrail)
    let huge_nii = build_nifti2(
        false,
        [4, 1_000_000, 1_000_000, 100, 100, 1, 1, 1],
        [1.0; 8],
        64,
        64,
        0.0,
        0.0,
        2,
        "bomb",
        &[0u8; 16],
    );
    assert!(decode_bytes(&huge_nii, Some("bomb.nii")).is_err());

    // Unsupported AVI codec FourCC (H264)
    let bad_avi = build_avi(
        8,
        8,
        24,
        b"H264",
        b"H264",
        30,
        1,
        b"dc",
        &[vec![0u8; 16]],
        false,
    );
    assert!(matches!(
        decode_bytes(&bad_avi, Some("h264.avi")),
        Err(CodecError::UnsupportedFormat(_))
    ));

    // Corrupt gzip header claiming .nii.gz
    let corrupt_gz = [0x1Fu8, 0x8B, 0x08, 0xFF, 0xDE, 0xAD, 0xBE, 0xEF];
    let _ = sniff_format(&corrupt_gz, Some("corrupt.nii.gz"));
    assert!(decode_bytes(&corrupt_gz, Some("corrupt.nii.gz")).is_err());

    // 4C. Deterministic PRNG bit-flip fuzzing over all 5 container seeds
    let mut state: u64 = 0x5EED_CAFE_1234_5678;
    let mut next_u64 = || -> u64 {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };

    let seeds: [&[u8]; 5] = [
        &valid_dcm,
        &valid_nii1,
        &valid_nii2,
        &valid_nii_gz,
        &valid_avi,
    ];
    for seed in seeds {
        for _ in 0..80 {
            let mut mutated = seed.to_vec();
            let flips = 1 + (next_u64() as usize % 6);
            for _ in 0..flips {
                let idx = next_u64() as usize % mutated.len();
                mutated[idx] ^= (next_u64() & 0xFF) as u8;
            }
            let _ = sniff_format(&mutated, None);
            let _ = decode_bytes(&mutated, None);
        }
    }
}

#[test]
fn test_verifier_regressions_avi_overflow_dicom_jpeg_and_nifti_edge_cases() {
    // 1. Hostile AVI with huge avih_width (u32::MAX with bi_width=0, 8-bit) & 0x5555_5555 (24-bit)
    // Must not overflow 32-bit usize stride math or allocate unbounded buffers.
    let mut avi_u32_max = build_avi(
        0,
        1,
        8,
        b"DIB ",
        &[0, 0, 0, 0],
        30,
        1,
        b"db",
        &[vec![0u8; 16]],
        false,
    );
    // Patch avih.dwWidth (inside LIST hdrl -> avih payload offset 32) to u32::MAX
    let avih_pos = avi_u32_max
        .windows(4)
        .position(|w| w == b"avih")
        .expect("avih chunk present");
    avi_u32_max[avih_pos + 8 + 32..avih_pos + 8 + 36].copy_from_slice(&u32::MAX.to_le_bytes());
    assert!(decode_bytes(&avi_u32_max, Some("huge_w8.avi")).is_err());

    let mut avi_24_overflow = build_avi(
        0,
        1,
        24,
        b"DIB ",
        &[0, 0, 0, 0],
        30,
        1,
        b"db",
        &[vec![0u8; 16]],
        false,
    );
    let avih_pos2 = avi_24_overflow
        .windows(4)
        .position(|w| w == b"avih")
        .expect("avih chunk present");
    avi_24_overflow[avih_pos2 + 8 + 32..avih_pos2 + 8 + 36]
        .copy_from_slice(&0x5555_5555u32.to_le_bytes());
    assert!(decode_bytes(&avi_24_overflow, Some("huge_w24.avi")).is_err());

    // 2A. DICOM Baseline JPEG with SamplesPerPixel=3 but 1-channel Luma JPEG stream -> error
    let jpg_luma = make_minimal_jpeg_8x8(true);
    let mut dcm_spp_mismatch = build_dicom_preamble_and_meta(TS_JPEG_BASELINE);
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0002,
        b"US",
        &3u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0010,
        b"US",
        &8u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0011,
        b"US",
        &8u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0100,
        b"US",
        &8u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0101,
        b"US",
        &8u16.to_le_bytes(),
    );
    push_dicom_explicit_elem(
        &mut dcm_spp_mismatch,
        0x0028,
        0x0103,
        b"US",
        &0u16.to_le_bytes(),
    );
    push_encapsulated_pixel_data(
        &mut dcm_spp_mismatch,
        std::slice::from_ref(&jpg_luma),
        false,
    );
    assert!(matches!(
        decode_bytes(&dcm_spp_mismatch, Some("spp_mismatch.dcm")),
        Err(CodecError::MalformedHeader(_))
    ));

    // 2B. DICOM Baseline JPEG with BitsAllocated=16 or PixelRepresentation=1 -> rejected per PS3.5
    for (bits_alloc, pix_rep) in [(16u16, 0u16), (8u16, 1u16)] {
        let mut dcm_bad_depth = build_dicom_preamble_and_meta(TS_JPEG_BASELINE);
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0002,
            b"US",
            &1u16.to_le_bytes(),
        );
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0010,
            b"US",
            &8u16.to_le_bytes(),
        );
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0011,
            b"US",
            &8u16.to_le_bytes(),
        );
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0100,
            b"US",
            &bits_alloc.to_le_bytes(),
        );
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0101,
            b"US",
            &8u16.to_le_bytes(),
        );
        push_dicom_explicit_elem(
            &mut dcm_bad_depth,
            0x0028,
            0x0103,
            b"US",
            &pix_rep.to_le_bytes(),
        );
        push_encapsulated_pixel_data(&mut dcm_bad_depth, std::slice::from_ref(&jpg_luma), false);
        assert!(matches!(
            decode_bytes(&dcm_bad_depth, Some("bad_jpeg_depth.dcm")),
            Err(CodecError::MalformedHeader(_))
        ));
    }

    // 3A. NIfTI DT_RGB24 with dim[5] > 1 -> rejected cleanly
    let nii_rgb_5d = build_nifti1(
        false,
        [5, 2, 2, 1, 1, 2, 1, 1],
        [1.0; 8],
        128, // DT_RGB24
        24,
        0.0,
        0.0,
        2,
        "rgb5d",
        &[0u8; 2 * 2 * 3 * 2],
    );
    assert!(matches!(
        decode_bytes(&nii_rgb_5d, Some("rgb5d.nii")),
        Err(CodecError::UnsupportedFormat(_))
    ));

    // 3B. NIfTI 4D with non-time temporal codes (40=PPM, 48=RADS) -> time_increment_s is None
    for code in [40u8, 48u8] {
        let nii_non_time = build_nifti1(
            false,
            [4, 2, 2, 1, 2, 1, 1, 1],
            [1.0, 1.0, 1.0, 1.0, 2.5, 0.0, 0.0, 0.0],
            2, // DT_UINT8
            8,
            0.0,
            0.0,
            2 | code, // mm + PPM/RADS
            "spectral",
            &[1u8; 8],
        );
        let decoded = decode_bytes(&nii_non_time, Some("spectral.nii")).unwrap();
        assert_eq!(decoded.calibration.time_increment_s, None);
    }
}
