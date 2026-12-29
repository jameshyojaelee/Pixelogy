//! Regression tests for GitHub Issue #7: real-world Zeiss CZI, Nikon ND2, and Leica LIF
//! container binary layouts observed across published Zenodo microscopy datasets.

use pixelogy_codecs::czi::{
    decode_czi, encode_synthetic_czi, SyntheticCziSubblock, CZI_COMPRESSION_UNCOMPRESSED,
    CZI_PIXEL_GRAY16, CZI_PIXEL_GRAY8,
};
use pixelogy_codecs::lif::{decode_lif, decode_lif_series, LIF_MARKER, LIF_TEST_CODE};
use pixelogy_codecs::nd2::{
    decode_nd2, ND2_CHUNK_MAGIC, ND2_CHUNK_MAP_SIGNATURE, ND2_COMPRESSION_LOSSY,
    ND2_COMPRESSION_NONE, ND2_COMPRESSION_ZLIB, ND2_FILE_SIGNATURE_NAME,
};
use pixelogy_codecs::{CodecError, DetectedFormat, PixelBuffer, PixelType};

fn encode_utf16le(s: &str, nul_terminated: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity((s.len() + usize::from(nul_terminated)) * 2);
    for u in s.encode_utf16() {
        out.extend_from_slice(&u.to_le_bytes());
    }
    if nul_terminated {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out
}

// ============================================================================
// 1. Zeiss CZI: ZISRAWDIRECTORY, >256B DV headers, negative XY origin, XML scope
// ============================================================================

#[test]
fn issue7_czi_zisrawdirectory_authoritative_channels_and_zero_distance() {
    // Realistic Zeiss CZI XML with inactive Experiment template channels, negative Experiment
    // ZStack distances, authoritative Information/Image/Dimensions/Channels (including a
    // self-closing Channel element), DisplaySetting color enrichment, and Z Distance = 0.
    let xml = r#"<?xml version="1.0" encoding="utf-8"?>
    <ImageDocument>
      <Metadata>
        <Experiment>
          <ExperimentBlocks>
            <AcquisitionBlock>
              <SubDimensionSetups>
                <ZStackSetup>
                  <First><Distance><Value>-2E-06</Value></Distance></First>
                  <Interval><Distance><Value>1E-06</Value></Distance></Interval>
                </ZStackSetup>
                <MultiTrackSetup>
                  <Track>
                    <Channels>
                      <Channel IsActivated="false" Name="Unused-Ch1"><Color>#FFD3D3D3</Color></Channel>
                      <Channel IsActivated="false" Name="Unused-Ch2"><Color>#FFD3D3D3</Color></Channel>
                    </Channels>
                  </Track>
                </MultiTrackSetup>
              </SubDimensionSetups>
            </AcquisitionBlock>
          </ExperimentBlocks>
        </Experiment>
        <Information>
          <Image>
            <Dimensions>
              <Channels>
                <Channel Id="Ch:0" Name="Ch2">
                  <Fluor>mCherry</Fluor>
                  <ExcitationWavelength>555</ExcitationWavelength>
                  <EmissionWavelength>573</EmissionWavelength>
                </Channel>
                <Channel Id="Ch:1" Name="T PMT"/>
              </Channels>
            </Dimensions>
          </Image>
        </Information>
        <Scaling>
          <Items>
            <Distance Id="X"><Value>5.8e-7</Value></Distance>
            <Distance Id="Y"><Value>5.8e-7</Value></Distance>
            <Distance Id="Z"><Value>0</Value></Distance>
          </Items>
        </Scaling>
        <DisplaySetting>
          <Channels>
            <Channel Id="Ch:0" Name="Ch2"><Color>#FFFF0000</Color></Channel>
            <Channel Id="Ch:1" Name="T PMT"><Color>#FFFFFFFF</Color></Channel>
          </Channels>
        </DisplaySetting>
      </Metadata>
    </ImageDocument>"#;

    let c0_px: Vec<u16> = vec![100, 200, 300, 400];
    let c1_px: Vec<u16> = vec![500, 600, 700, 800];
    let to_le = |v: &[u16]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };

    let czi = encode_synthetic_czi(
        &[
            SyntheticCziSubblock {
                width: 2,
                height: 2,
                c: 0,
                z: 0,
                t: 0,
                pixel_type: CZI_PIXEL_GRAY16,
                compression: CZI_COMPRESSION_UNCOMPRESSED,
                payload: to_le(&c0_px),
            },
            SyntheticCziSubblock {
                width: 2,
                height: 2,
                c: 1,
                z: 0,
                t: 0,
                pixel_type: CZI_PIXEL_GRAY16,
                compression: CZI_COMPRESSION_UNCOMPRESSED,
                payload: to_le(&c1_px),
            },
        ],
        Some(xml),
    );

    // Confirm our encoder now emits the real ZEISS `ZISRAWDIRECTORY` segment ID.
    let dir_pos = u64::from_le_bytes(czi[32 + 52..32 + 60].try_into().unwrap()) as usize;
    assert_eq!(&czi[dir_pos..dir_pos + 15], b"ZISRAWDIRECTORY");
    assert_eq!(czi[dir_pos + 15], 0);

    let dec = decode_czi(&czi, "real_style.czi").unwrap();
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (2, 2, 2, 1, 1)
    );
    assert_eq!(dec.channels.len(), 2);
    assert_eq!(dec.channels[0].name, "Ch2");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#FF0000"));
    assert_eq!(dec.channels[0].fluorophore.as_deref(), Some("mCherry"));
    assert_eq!(dec.channels[1].name, "T PMT");
    assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#FFFFFF"));
    assert!((dec.calibration.size_x.unwrap() - 0.58).abs() < 1e-9);
    assert!((dec.calibration.size_y.unwrap() - 0.58).abs() < 1e-9);
    // Zero Z distance in XML must stay None rather than Some(0.0).
    assert_eq!(dec.calibration.size_z, None);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(c0_px));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U16(c1_px));
}

#[test]
fn issue7_czi_negative_xy_origin_and_12_dim_dv_header() {
    // 12 DimensionEntryDV entries => 16 + 32 + 12*20 = 288 bytes (> 256 byte minimum pad),
    // with negative X/Y start coordinates (-864, -864) matching real Zenodo CZI record 19047136.
    let write_seg = |out: &mut Vec<u8>, id: &str, sz: u64| {
        let mut raw = [0u8; 16];
        raw[..id.len()].copy_from_slice(id.as_bytes());
        out.extend_from_slice(&raw);
        out.extend_from_slice(&sz.to_le_bytes());
        out.extend_from_slice(&sz.to_le_bytes());
    };
    let dims: [(&str, i32, i32); 12] = [
        ("X", -864, 2),
        ("Y", -864, 2),
        ("Z", 0, 1),
        ("T", 0, 1),
        ("C", 0, 1),
        ("S", 0, 1),
        ("M", 0, 1),
        ("R", 0, 1),
        ("H", 0, 1),
        ("I", 0, 1),
        ("V", 0, 1),
        ("B", 0, 1),
    ];
    let encode_dv = |file_pos: u64| -> Vec<u8> {
        let mut dv = Vec::new();
        dv.extend_from_slice(b"DV");
        dv.extend_from_slice(&CZI_PIXEL_GRAY8.to_le_bytes());
        dv.extend_from_slice(&file_pos.to_le_bytes());
        dv.extend_from_slice(&0i32.to_le_bytes());
        dv.extend_from_slice(&CZI_COMPRESSION_UNCOMPRESSED.to_le_bytes());
        dv.extend_from_slice(&[0u8; 6]);
        dv.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for (nm, st, sz) in dims {
            let mut b = [0u8; 4];
            b[..nm.len()].copy_from_slice(nm.as_bytes());
            dv.extend_from_slice(&b);
            dv.extend_from_slice(&st.to_le_bytes());
            dv.extend_from_slice(&sz.to_le_bytes());
            dv.extend_from_slice(&0f32.to_le_bytes());
            dv.extend_from_slice(&sz.to_le_bytes());
        }
        dv
    };

    let mut out = Vec::new();
    write_seg(&mut out, "ZISRAWFILE", 80);
    let body = out.len();
    out.resize(body + 80, 0);
    out[body..body + 4].copy_from_slice(&1i32.to_le_bytes());

    let sb_pos = out.len() as u64;
    let dv = encode_dv(sb_pos);
    assert_eq!(16 + dv.len(), 288);
    let pixels = vec![11u8, 22, 33, 44];
    write_seg(&mut out, "ZISRAWSUBBLOCK", (288 + pixels.len()) as u64);
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&(pixels.len() as u64).to_le_bytes());
    out.extend_from_slice(&dv);
    out.extend_from_slice(&pixels);

    let dir_pos = out.len() as u64;
    write_seg(&mut out, "ZISRAWDIRECTORY", (128 + dv.len()) as u64);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 124]);
    out.extend_from_slice(&dv);
    out[body + 52..body + 60].copy_from_slice(&dir_pos.to_le_bytes());

    let dec = decode_czi(&out, "neg_origin_12dim.czi").unwrap();
    assert_eq!((dec.size_x, dec.size_y, dec.size_c), (2, 2, 1));
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U8(pixels));
}

// ============================================================================
// 2. Nikon ND2: real compression codes, real CLX_LEVEL offset tables, BGR->RGB
// ============================================================================

fn push_clx_i32(buf: &mut Vec<u8>, name: &str, v: i32) {
    let n = encode_utf16le(name, true);
    buf.push(2);
    buf.push((n.len() / 2) as u8);
    buf.extend_from_slice(&n);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_clx_u32(buf: &mut Vec<u8>, name: &str, v: u32) {
    let n = encode_utf16le(name, true);
    buf.push(3);
    buf.push((n.len() / 2) as u8);
    buf.extend_from_slice(&n);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_clx_f64(buf: &mut Vec<u8>, name: &str, v: f64) {
    let n = encode_utf16le(name, true);
    buf.push(6);
    buf.push((n.len() / 2) as u8);
    buf.extend_from_slice(&n);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_clx_str(buf: &mut Vec<u8>, name: &str, val: &str) {
    let n = encode_utf16le(name, true);
    buf.push(8);
    buf.push((n.len() / 2) as u8);
    buf.extend_from_slice(&n);
    buf.extend_from_slice(&encode_utf16le(val, true));
}

/// Emit a real Nikon ND2 CLX_LEVEL (type 11) where `level_size` includes the item header
/// and is followed by a `child_count * 8` byte offset table.
fn push_real_clx_level(buf: &mut Vec<u8>, name: &str, child_count: u32, children: &[u8]) {
    let n = encode_utf16le(name, true);
    let hdr_len = 2 + n.len() + 12;
    let total_before_table = (hdr_len + children.len()) as u64;
    buf.push(11);
    buf.push((n.len() / 2) as u8);
    buf.extend_from_slice(&n);
    buf.extend_from_slice(&child_count.to_le_bytes());
    buf.extend_from_slice(&total_before_table.to_le_bytes());
    buf.extend_from_slice(children);
    // Real ND2 appends `child_count` 64-bit offsets after the children payload.
    for i in 0..child_count {
        buf.extend_from_slice(&(u64::from(i) * 8).to_le_bytes());
    }
}

fn build_nd2_with_map(chunks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut map_entries: Vec<(String, u64, u64)> = Vec::new();
    let push_chunk = |buf: &mut Vec<u8>, cname: &str, data: &[u8]| -> (u64, u64) {
        let off = buf.len() as u64;
        let name_bytes = cname.as_bytes();
        buf.extend_from_slice(&ND2_CHUNK_MAGIC);
        buf.extend_from_slice(&(name_bytes.len() as u32).to_le_bytes());
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(name_bytes);
        buf.extend_from_slice(data);
        (off, data.len() as u64)
    };

    let (sig_off, sig_sz) = push_chunk(
        &mut out,
        ND2_FILE_SIGNATURE_NAME,
        b"ND2 FILE SIGNATURE CHUNK NAME01!Ver3.0",
    );
    map_entries.push((ND2_FILE_SIGNATURE_NAME.to_string(), sig_off, sig_sz));

    for (cname, data) in chunks {
        let (off, sz) = push_chunk(&mut out, cname, data);
        map_entries.push(((*cname).to_string(), off, sz));
    }

    let mut map_payload = Vec::new();
    for (cname, off, sz) in &map_entries {
        map_payload.extend_from_slice(cname.as_bytes());
        map_payload.extend_from_slice(&off.to_le_bytes());
        map_payload.extend_from_slice(&sz.to_le_bytes());
    }
    map_payload.extend_from_slice(ND2_CHUNK_MAP_SIGNATURE);
    map_payload.extend_from_slice(&0u64.to_le_bytes());
    let (map_off, _) = push_chunk(&mut out, "ND2 CHUNK MAP SIGNATURE 0000001!", &map_payload);
    out.extend_from_slice(ND2_CHUNK_MAP_SIGNATURE);
    out.extend_from_slice(&map_off.to_le_bytes());
    out
}

#[test]
fn issue7_nd2_compression_2_uncompressed_real_clx_and_camera_desc_guard() {
    assert_eq!(ND2_COMPRESSION_ZLIB, 0);
    assert_eq!(ND2_COMPRESSION_LOSSY, 1);
    assert_eq!(ND2_COMPRESSION_NONE, 2);

    // 1. ImageAttributesLV! with eCompression = 2 (uncompressed), 2 channels, 16-bit, 2x2
    let mut attrs_body = Vec::new();
    push_clx_u32(&mut attrs_body, "uiWidth", 2);
    push_clx_u32(&mut attrs_body, "uiWidthBytes", 8);
    push_clx_u32(&mut attrs_body, "uiHeight", 2);
    push_clx_u32(&mut attrs_body, "uiComp", 2);
    push_clx_i32(&mut attrs_body, "uiBpcInMemory", 16);
    push_clx_i32(&mut attrs_body, "uiBpcSignificant", 16);
    push_clx_u32(&mut attrs_body, "uiSequenceCount", 2);
    push_clx_i32(&mut attrs_body, "eCompression", 2); // Real ND2: 2 = uncompressed
    push_clx_i32(&mut attrs_body, "ePixelType", 1); // unsigned
    let mut attrs_lv = Vec::new();
    push_real_clx_level(&mut attrs_lv, "SLxImageAttributes", 9, &attrs_body);

    // 2. ImageMetadataLV! with real SLxExperiment (eType=4 ZStackLoop, uiCount=2, dZStep=3.18)
    let mut loop_pars = Vec::new();
    push_clx_u32(&mut loop_pars, "uiCount", 2);
    push_clx_f64(&mut loop_pars, "dZStep", 3.18);
    let mut exp_body = Vec::new();
    push_clx_u32(&mut exp_body, "eType", 4);
    push_real_clx_level(&mut exp_body, "uLoopPars", 2, &loop_pars);
    let mut exp_lv = Vec::new();
    push_real_clx_level(&mut exp_lv, "SLxExperiment", 2, &exp_body);

    // 3. ImageMetadataSeqLV|0! with real sPicturePlanes -> sPlaneNew -> a0/a1,
    //    dTimeMSec timestamp (must NOT become time_increment_s on T=1), AND
    //    sSampleSetting -> pCameraSetting -> fmtDesc -> uiComp = 1 (must NOT overwrite uiComp=2!)
    let mut a0 = Vec::new();
    push_clx_u32(&mut a0, "uiCompCount", 1);
    push_clx_u32(&mut a0, "uiColor", 0x00FF_00FF); // #FF00FF
    push_clx_str(&mut a0, "sDescription", "Cy5");
    let mut a1 = Vec::new();
    push_clx_u32(&mut a1, "uiCompCount", 1);
    push_clx_u32(&mut a1, "uiColor", 0x0000_A6FF); // #FFA600
    push_clx_str(&mut a1, "sDescription", "Cy3");
    let mut plane_new = Vec::new();
    push_real_clx_level(&mut plane_new, "a0", 3, &a0);
    push_real_clx_level(&mut plane_new, "a1", 3, &a1);

    let mut fmt_desc = Vec::new();
    push_clx_u32(&mut fmt_desc, "uiComp", 1);
    let mut cam_set = Vec::new();
    push_real_clx_level(&mut cam_set, "fmtDesc", 1, &fmt_desc);
    let mut sample_a0 = Vec::new();
    push_real_clx_level(&mut sample_a0, "pCameraSetting", 1, &cam_set);
    let mut sample_setting = Vec::new();
    push_real_clx_level(&mut sample_setting, "a0", 1, &sample_a0);

    let mut pic_planes = Vec::new();
    push_real_clx_level(&mut pic_planes, "sPlaneNew", 2, &plane_new);
    push_real_clx_level(&mut pic_planes, "sSampleSetting", 1, &sample_setting);

    let mut pic_meta = Vec::new();
    push_clx_f64(&mut pic_meta, "dTimeMSec", 4283878.5);
    push_clx_f64(&mut pic_meta, "dCalibration", 0.108333333333333);
    push_real_clx_level(&mut pic_meta, "sPicturePlanes", 2, &pic_planes);
    let mut seq_lv = Vec::new();
    push_real_clx_level(&mut seq_lv, "SLxPictureMetadata", 3, &pic_meta);

    let pack_frame = |ts_ms: f64, c0: &[u16], c1: &[u16]| -> Vec<u8> {
        let mut v = ts_ms.to_le_bytes().to_vec();
        for (&a, &b) in c0.iter().zip(c1.iter()) {
            v.extend_from_slice(&a.to_le_bytes());
            v.extend_from_slice(&b.to_le_bytes());
        }
        v
    };
    let z0_c0 = [10u16, 20, 30, 40];
    let z0_c1 = [100u16, 200, 300, 400];
    let z1_c0 = [50u16, 60, 70, 80];
    let z1_c1 = [500u16, 600, 700, 800];

    let nd2 = build_nd2_with_map(&[
        ("ImageAttributesLV!", attrs_lv),
        ("ImageMetadataLV!", exp_lv),
        ("ImageMetadataSeqLV|0!", seq_lv),
        ("ImageDataSeq|0!", pack_frame(288.0, &z0_c0, &z0_c1)),
        ("ImageDataSeq|1!", pack_frame(660.0, &z1_c0, &z1_c1)),
    ]);

    let dec = decode_nd2(&nd2, "real_zc.nd2").unwrap();
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (2, 2, 2, 2, 1)
    );
    assert_eq!(dec.channels[0].name, "Cy5");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#FF00FF"));
    assert_eq!(dec.channels[1].name, "Cy3");
    assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#FFA600"));
    assert!((dec.calibration.size_x.unwrap() - 0.108333333333333).abs() < 1e-12);
    assert!((dec.calibration.size_z.unwrap() - 3.18).abs() < 1e-9);
    assert_eq!(dec.calibration.time_increment_s, None);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(z0_c0.to_vec()));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U16(z0_c1.to_vec()));
    assert_eq!(dec.planes[2].pixels, PixelBuffer::U16(z1_c0.to_vec()));
    assert_eq!(dec.planes[3].pixels, PixelBuffer::U16(z1_c1.to_vec()));

    // Verify eCompression = 1 (lossy) still returns ExternalBridgeRequired.
    let mut lossy_attrs = Vec::new();
    push_clx_u32(&mut lossy_attrs, "uiWidth", 2);
    push_clx_u32(&mut lossy_attrs, "uiHeight", 2);
    push_clx_u32(&mut lossy_attrs, "uiComp", 1);
    push_clx_i32(&mut lossy_attrs, "uiBpcInMemory", 8);
    push_clx_i32(&mut lossy_attrs, "eCompression", 1);
    let mut lossy_lv = Vec::new();
    push_real_clx_level(&mut lossy_lv, "SLxImageAttributes", 5, &lossy_attrs);
    let lossy_nd2 = build_nd2_with_map(&[
        ("ImageAttributesLV!", lossy_lv),
        ("ImageDataSeq|0!", vec![0u8; 16]),
    ]);
    assert!(matches!(
        decode_nd2(&lossy_nd2, "lossy.nd2"),
        Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::NikonNd2,
            ..
        })
    ));
}

#[test]
fn issue7_nd2_single_plane_3comp_bgr_to_rgb_and_aborted_timeloop() {
    // 3-component single-plane brightfield image (BGR byte order on disk -> RGB channels)
    // plus an aborted TimeLoop (planned uiCount=151, actual 2 frames -> size_t=2).
    let mut attrs_body = Vec::new();
    push_clx_u32(&mut attrs_body, "uiWidth", 2);
    push_clx_u32(&mut attrs_body, "uiWidthBytes", 6);
    push_clx_u32(&mut attrs_body, "uiHeight", 1);
    push_clx_u32(&mut attrs_body, "uiComp", 3);
    push_clx_i32(&mut attrs_body, "uiBpcInMemory", 8);
    push_clx_i32(&mut attrs_body, "uiBpcSignificant", 8);
    push_clx_i32(&mut attrs_body, "eCompression", 2);
    let mut attrs_lv = Vec::new();
    push_real_clx_level(&mut attrs_lv, "SLxImageAttributes", 7, &attrs_body);

    let mut loop_pars = Vec::new();
    push_clx_u32(&mut loop_pars, "uiCount", 151);
    let mut exp_body = Vec::new();
    push_clx_u32(&mut exp_body, "eType", 8);
    push_real_clx_level(&mut exp_body, "uLoopPars", 1, &loop_pars);
    let mut exp_lv = Vec::new();
    push_real_clx_level(&mut exp_lv, "SLxExperiment", 2, &exp_body);

    let mut a0 = Vec::new();
    push_clx_u32(&mut a0, "uiCompCount", 3);
    push_clx_str(&mut a0, "sDescription", "Brightfield");
    let mut plane_new = Vec::new();
    push_real_clx_level(&mut plane_new, "a0", 2, &a0);
    let mut pic_planes = Vec::new();
    push_real_clx_level(&mut pic_planes, "sPlaneNew", 1, &plane_new);
    let mut pic_meta = Vec::new();
    push_real_clx_level(&mut pic_meta, "sPicturePlanes", 1, &pic_planes);
    let mut seq_lv = Vec::new();
    push_real_clx_level(&mut seq_lv, "SLxPictureMetadata", 1, &pic_meta);

    // Frame 0: pixel 0 BGR=(10, 20, 200), pixel 1 BGR=(30, 40, 210)
    let mut f0 = 1000.0f64.to_le_bytes().to_vec();
    f0.extend_from_slice(&[10, 20, 200, 30, 40, 210]);
    let mut f1 = 3500.0f64.to_le_bytes().to_vec();
    f1.extend_from_slice(&[11, 21, 201, 31, 41, 211]);

    let nd2 = build_nd2_with_map(&[
        ("ImageAttributesLV!", attrs_lv),
        ("ImageMetadataLV!", exp_lv),
        ("ImageMetadataSeqLV|0!", seq_lv),
        ("ImageDataSeq|0!", f0),
        ("ImageDataSeq|1!", f1),
    ]);

    let dec = decode_nd2(&nd2, "brightfield_aborted_t.nd2").unwrap();
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_c, dec.size_z, dec.size_t),
        (2, 1, 3, 1, 2)
    );
    assert_eq!(dec.channels[0].name, "Red");
    assert_eq!(dec.channels[1].name, "Green");
    assert_eq!(dec.channels[2].name, "Blue");
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U8(vec![200, 210]));
    assert_eq!(dec.planes[1].pixels, PixelBuffer::U8(vec![20, 40]));
    assert_eq!(dec.planes[2].pixels, PixelBuffer::U8(vec![10, 30]));
    assert!((dec.calibration.time_increment_s.unwrap() - 2.5).abs() < 1e-9);
}

// ============================================================================
// 3. Leica LIF: nested Attachment/Children Elements and F16 FLIM series
// ============================================================================

fn build_lif_v2(xml: &str, mem_blocks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut buf = Vec::new();
    let xml_utf16 = encode_utf16le(xml, false);
    let xml_chars = (xml_utf16.len() / 2) as u32;
    let xml_block_len = 1u32 + 4 + xml_utf16.len() as u32;
    buf.extend_from_slice(&LIF_TEST_CODE.to_le_bytes());
    buf.extend_from_slice(&xml_block_len.to_le_bytes());
    buf.push(LIF_MARKER);
    buf.extend_from_slice(&xml_chars.to_le_bytes());
    buf.extend_from_slice(&xml_utf16);

    for (block_id, data) in mem_blocks {
        let id_utf16 = encode_utf16le(block_id, false);
        let id_chars = (id_utf16.len() / 2) as u32;
        let hdr_len = 1u32 + 8 + 1 + 4 + id_utf16.len() as u32;
        buf.extend_from_slice(&LIF_TEST_CODE.to_le_bytes());
        buf.extend_from_slice(&hdr_len.to_le_bytes());
        buf.push(LIF_MARKER);
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.push(LIF_MARKER);
        buf.extend_from_slice(&id_chars.to_le_bytes());
        buf.extend_from_slice(&id_utf16);
        buf.extend_from_slice(data);
    }
    buf
}

#[test]
fn issue7_lif_nested_attachment_and_children_elements_preserve_memory_block() {
    // Mirrors Zenodo LIF records 18174107 and 15105505:
    // - <Data><Image><Attachment> contains nested <Element Name="BleachPointROISet"> with a
    //   0-byte unreferenced MemoryBlockID BEFORE <ImageDescription>.
    // - <Children> contains <Element Name="FrameProperties"> with a 39-byte MemoryBlockID AFTER
    //   the parent image's real <Memory>, plus a nested FLIM child series in IEEE-754 F16.
    let xml = r#"<?xml version="1.0" encoding="ISO-8859-1"?>
    <LMSDataContainerHeader Version="2">
      <Element Name="Experiment">
        <Memory Size="0" MemoryBlockID="MemBlock_Root"/>
        <Children>
          <Element Name="Image001">
            <Data>
              <Image>
                <Attachment Name="ImageXMLDocument">
                  <Element Name="BleachPointROISet">
                    <Data/>
                    <Memory Size="0" MemoryBlockID="MemBlock_MissingROI"/>
                    <Children/>
                  </Element>
                </Attachment>
                <ImageDescription>
                  <Channels>
                    <ChannelDescription DataType="0" ChannelTag="0" Resolution="16" LUTName="Green" BytesInc="0"/>
                    <ChannelDescription DataType="0" ChannelTag="0" Resolution="16" LUTName="Red" BytesInc="8"/>
                  </Channels>
                  <Dimensions>
                    <DimensionDescription DimID="1" NumberOfElements="2" Length="2.0e-6" Unit="m" BytesInc="2"/>
                    <DimensionDescription DimID="2" NumberOfElements="2" Length="2.0e-6" Unit="m" BytesInc="4"/>
                  </Dimensions>
                </ImageDescription>
              </Image>
            </Data>
            <Memory Size="16" MemoryBlockID="MemBlock_Image001"/>
            <Children>
              <Element Name="FrameProperties">
                <Data/>
                <Memory Size="39" MemoryBlockID="MemBlock_FrameProps"/>
                <Children/>
              </Element>
              <Element Name="FLIM Compressed">
                <Data/>
                <Memory Size="12" MemoryBlockID="MemBlock_FlimRaw"/>
                <Children>
                  <Element Name="Fast Flim">
                    <Data>
                      <Image>
                        <ImageDescription>
                          <Channels>
                            <ChannelDescription DataType="1" ChannelTag="0" Resolution="16" LUTName="Rainbow" BytesInc="0"/>
                          </Channels>
                          <Dimensions>
                            <DimensionDescription DimID="1" NumberOfElements="2" Length="1.0e-6" Unit="m" BytesInc="2"/>
                            <DimensionDescription DimID="2" NumberOfElements="2" Length="1.0e-6" Unit="m" BytesInc="4"/>
                          </Dimensions>
                        </ImageDescription>
                      </Image>
                    </Data>
                    <Memory Size="8" MemoryBlockID="MemBlock_FastFlim"/>
                    <Children/>
                  </Element>
                </Children>
              </Element>
            </Children>
          </Element>
        </Children>
      </Element>
    </LMSDataContainerHeader>"#;

    let ch0 = [100u16, 200, 300, 400];
    let ch1 = [1000u16, 2000, 3000, 4000];
    let img_mem: Vec<u8> = ch0
        .iter()
        .chain(ch1.iter())
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let f16_vals = [1.5f32, 2.25, 3.0, 4.5];
    let flim_mem: Vec<u8> = f16_vals
        .iter()
        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
        .collect();

    let lif = build_lif_v2(
        xml,
        &[
            ("MemBlock_Root", vec![]),
            ("MemBlock_Image001", img_mem),
            ("MemBlock_FrameProps", vec![0xAA; 39]),
            ("MemBlock_FlimRaw", vec![0xBB; 12]),
            ("MemBlock_FastFlim", flim_mem),
        ],
    );

    // Series 0 must be parent Image001 (document pre-order) bound to MemBlock_Image001.
    let s0 = decode_lif(&lif, "nested.lif").unwrap();
    assert_eq!((s0.size_x, s0.size_y, s0.size_c), (2, 2, 2));
    assert_eq!(
        s0.metadata.get("lif.selected_series").map(String::as_str),
        Some("Image001")
    );
    assert_eq!(
        s0.metadata.get("lif.memory_block_id").map(String::as_str),
        Some("MemBlock_Image001")
    );
    assert_eq!(
        s0.metadata.get("lif.series_count").map(String::as_str),
        Some("2")
    );
    assert_eq!(s0.planes[0].pixels, PixelBuffer::U16(ch0.to_vec()));
    assert_eq!(s0.planes[1].pixels, PixelBuffer::U16(ch1.to_vec()));

    // Series 1 must be nested child Fast Flim decoded from IEEE-754 F16 to F32.
    let s1 = decode_lif_series(&lif, "nested.lif", 1).unwrap();
    assert_eq!(s1.source_pixel_type, PixelType::F16);
    assert_eq!(s1.effective_bit_depth, 16);
    assert_eq!(
        s1.metadata.get("lif.selected_series").map(String::as_str),
        Some("Fast Flim")
    );
    assert_eq!(s1.planes[0].pixels, PixelBuffer::F32(f16_vals.to_vec()));
}
