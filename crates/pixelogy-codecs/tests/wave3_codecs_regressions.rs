//! Wave 3A codec regression tests covering D2-02 through D2-09, D2-12, and D2-13:
//! - D2-02: Leica LIF exact unique MemoryBlockID matching & duplicate block rejection
//! - D2-03: MIRAX MRXS failed-vs-absent tile accounting, 0-decoded error, non-U8 blit failure
//! - D2-04 & D2-08: OME-XML bounds, duplicate (C,Z,T) rejection, out-of-range czt_to_index propagation
//! - D2-05: Bounded regular-file reads in decode_path / MRXS companion limits / seek-based large TIFF
//! - D2-06: TIFF chunk table field-type validation and bounded count cap before expansion
//! - D2-07: Zeiss CZI mosaic, multi-scene, and mixed-resolution ExternalBridgeRequired
//! - D2-09: Nikon ND2 sequence index validation and matching-Z temporal interval fallback
//! - D2-12 & D2-13: NIfTI unknown xyzt_units unset calibration + NDPI/SVS unitless resolution guard

use std::collections::BTreeMap;
use std::io::Write;

use pixelogy_codecs::czi::{decode_czi, CZI_COMPRESSION_UNCOMPRESSED, CZI_PIXEL_GRAY8};
use pixelogy_codecs::lif::{decode_lif_series, LIF_MARKER, LIF_TEST_CODE};
use pixelogy_codecs::medical::decode_nifti;
use pixelogy_codecs::mrxs::{decode_mrxs_bytes, decode_mrxs_from_files, decode_mrxs_path};
use pixelogy_codecs::nd2::{
    decode_nd2, ND2_CHUNK_MAGIC, ND2_CHUNK_MAP_SIGNATURE, ND2_COMPRESSION_NONE,
    ND2_FILE_SIGNATURE_NAME,
};
use pixelogy_codecs::ndpi::{decode_ndpi, TAG_NDPI_FORMAT_FLAG, TAG_NDPI_SOURCE_LENS};
use pixelogy_codecs::ome::{decode_ome_tiff, decode_ome_tiff_path, parse_ome_xml};
use pixelogy_codecs::svs::decode_svs;
use pixelogy_codecs::tiff_io::{
    decode_ifd_tile, decode_tiff, encode_tiff_u8, TiffDocument, COMPRESSION_NONE,
    TAG_BITS_PER_SAMPLE, TAG_COMPRESSION, TAG_IMAGE_DESCRIPTION, TAG_IMAGE_LENGTH, TAG_IMAGE_WIDTH,
    TAG_PHOTOMETRIC, TAG_RESOLUTION_UNIT, TAG_ROWS_PER_STRIP, TAG_SAMPLES_PER_PIXEL,
    TAG_STRIP_BYTE_COUNTS, TAG_STRIP_OFFSETS, TAG_TILE_LENGTH, TAG_TILE_OFFSETS, TAG_TILE_WIDTH,
    TAG_X_RESOLUTION, TAG_Y_RESOLUTION, TYPE_ASCII, TYPE_BYTE, TYPE_FLOAT, TYPE_LONG, TYPE_LONG8,
    TYPE_RATIONAL, TYPE_SHORT,
};
use pixelogy_codecs::{decode_path, CodecError, DetectedFormat, PixelBuffer};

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

fn build_synthetic_lif(xml: &str, mem_blocks: &[(&str, Vec<u8>)]) -> Vec<u8> {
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

fn lif_image_element(name: &str, mem_block_id: Option<&str>) -> String {
    let mem_attr = mem_block_id
        .map(|id| format!(r#" MemoryBlockID="{id}""#))
        .unwrap_or_default();
    format!(
        r#"<Element Name="{name}">
          <Data><Image><ImageDescription>
            <Channels><ChannelDescription Resolution="8" BytesInc="0" LUTName="Gray"/></Channels>
            <Dimensions>
              <DimensionDescription DimID="1" NumberOfElements="2" BytesInc="1"/>
              <DimensionDescription DimID="2" NumberOfElements="2" BytesInc="2"/>
            </Dimensions>
          </ImageDescription></Image></Data>
          <Memory Size="4"{mem_attr}/>
        </Element>"#
    )
}

#[test]
fn d2_02_lif_requires_exact_unique_memory_block_id() {
    // 1. Declared MemoryBlockID that does not exist must fail instead of falling through to another block.
    let missing_xml = format!(
        r#"<LMSDataContainerHeader Version="2"><Element Name="Root"><Children>{}{}</Children></Element></LMSDataContainerHeader>"#,
        lif_image_element("SeriesA", Some("MemBlock_A")),
        lif_image_element("SeriesB", Some("MemBlock_Missing")),
    );
    let lif_missing = build_synthetic_lif(&missing_xml, &[("MemBlock_A", vec![1, 2, 3, 4])]);
    assert!(decode_lif_series(&lif_missing, "test.lif", 0).is_ok());
    let err = decode_lif_series(&lif_missing, "test.lif", 1).unwrap_err();
    assert!(
        matches!(err, CodecError::MalformedHeader(ref m) if m.contains("MemBlock_Missing")),
        "expected MalformedHeader for missing MemoryBlockID, got {err:?}"
    );

    // 2. Duplicate MemoryBlockID in binary stream must be rejected instead of overwriting.
    let ok_xml = format!(
        r#"<LMSDataContainerHeader Version="2"><Element Name="Root"><Children>{}</Children></Element></LMSDataContainerHeader>"#,
        lif_image_element("SeriesA", Some("MemBlock_A")),
    );
    let lif_dup_blk = build_synthetic_lif(
        &ok_xml,
        &[
            ("MemBlock_A", vec![1, 2, 3, 4]),
            ("MemBlock_A", vec![9, 9, 9, 9]),
        ],
    );
    let err_dup = decode_lif_series(&lif_dup_blk, "dup.lif", 0).unwrap_err();
    assert!(
        matches!(err_dup, CodecError::MalformedHeader(ref m) if m.contains("Duplicate LIF memory block id")),
        "expected duplicate block id error, got {err_dup:?}"
    );

    // 3. Two series declaring the same MemoryBlockID must be rejected.
    let shared_xml = format!(
        r#"<LMSDataContainerHeader Version="2"><Element Name="Root"><Children>{}{}</Children></Element></LMSDataContainerHeader>"#,
        lif_image_element("SeriesA", Some("MemBlock_Shared")),
        lif_image_element("SeriesB", Some("MemBlock_Shared")),
    );
    let lif_shared = build_synthetic_lif(&shared_xml, &[("MemBlock_Shared", vec![1, 2, 3, 4])]);
    assert!(matches!(
        decode_lif_series(&lif_shared, "shared.lif", 0),
        Err(CodecError::MalformedHeader(_))
    ));

    // 4. Multi-series LIF where one series omits MemoryBlockID must fail instead of borrowing block 0.
    let omitted_xml = format!(
        r#"<LMSDataContainerHeader Version="2"><Element Name="Root"><Children>{}{}</Children></Element></LMSDataContainerHeader>"#,
        lif_image_element("SeriesA", Some("MemBlock_A")),
        lif_image_element("SeriesB", None),
    );
    let lif_omitted = build_synthetic_lif(&omitted_xml, &[("MemBlock_A", vec![1, 2, 3, 4])]);
    assert!(matches!(
        decode_lif_series(&lif_omitted, "omitted.lif", 1),
        Err(CodecError::MalformedHeader(_))
    ));
}

fn minimal_png_tile_u8(w: u32, h: u32, rgb: [u8; 3]) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    let mut writer = enc.write_header().unwrap();
    let mut pixels = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..(w * h) {
        pixels.extend_from_slice(&rgb);
    }
    writer.write_image_data(&pixels).unwrap();
    drop(writer);
    buf
}

fn minimal_png_tile_u16(w: u32, h: u32) -> Vec<u8> {
    let mut buf = Vec::new();
    let mut enc = png::Encoder::new(&mut buf, w, h);
    enc.set_color(png::ColorType::Grayscale);
    enc.set_depth(png::BitDepth::Sixteen);
    let mut writer = enc.write_header().unwrap();
    let pixels = vec![0x12u8; (w * h * 2) as usize];
    writer.write_image_data(&pixels).unwrap();
    drop(writer);
    buf
}

fn build_mrxs_index(records: &[(u32, u32, u32, u32)]) -> Vec<u8> {
    let mut idx = Vec::new();
    idx.extend_from_slice(b"01.02TESTSLIDE01");
    let root_off = (idx.len() + 4) as u32;
    idx.extend_from_slice(&root_off.to_le_bytes());
    let page_off = (idx.len() + 4) as u32;
    idx.extend_from_slice(&page_off.to_le_bytes());
    idx.extend_from_slice(&(records.len() as u32).to_le_bytes());
    idx.extend_from_slice(&0u32.to_le_bytes());
    for &(image_index, data_offset, data_length, file_number) in records {
        idx.extend_from_slice(&image_index.to_le_bytes());
        idx.extend_from_slice(&data_offset.to_le_bytes());
        idx.extend_from_slice(&data_length.to_le_bytes());
        idx.extend_from_slice(&file_number.to_le_bytes());
    }
    idx
}

fn base_mrxs_slidedat(grid_x: u32, grid_y: u32) -> String {
    format!(
        concat!(
            "[GENERAL]\n",
            "SLIDE_VERSION = 01.02\n",
            "SLIDE_ID = TESTSLIDE01\n",
            "IMAGENUMBER_X = {gx}\n",
            "IMAGENUMBER_Y = {gy}\n",
            "CAMERA_IMAGE_DIVISIONS_PER_SIDE = 1\n",
            "[HIERARCHICAL]\n",
            "HIER_0_COUNT = 1\n",
            "HIER_0_VAL_0_SECTION = LAYER_0_LEVEL_0_SECTION\n",
            "[LAYER_0_LEVEL_0_SECTION]\n",
            "DIGITIZER_WIDTH = 4\n",
            "DIGITIZER_HEIGHT = 4\n",
            "IMAGE_FORMAT = PNG\n",
            "[DATAFILE]\n",
            "FILE_COUNT = 1\n",
            "FILE_0 = Data0000.dat\n"
        ),
        gx = grid_x,
        gy = grid_y
    )
}

#[test]
fn d2_03_mrxs_tracks_failed_vs_absent_and_rejects_zero_decoded_tiles() {
    let slidedat = base_mrxs_slidedat(2, 2); // 4 grid cells total

    // 1. Corrupt indexed tile only -> 0 decoded tiles must return Err, never an all-white Ok image.
    let bad_data = b"not a valid png or jpeg payload".to_vec();
    let idx_bad = build_mrxs_index(&[(0, 0, bad_data.len() as u32, 0)]);
    let mut files_bad = BTreeMap::new();
    files_bad.insert("Slidedat.ini".into(), slidedat.as_bytes().to_vec());
    files_bad.insert("Index.dat".into(), idx_bad);
    files_bad.insert("Data0000.dat".into(), bad_data);
    let err = decode_mrxs_from_files("corrupt.mrxs", &files_bad).unwrap_err();
    assert!(
        matches!(err, CodecError::MalformedHeader(ref m) if m.contains("decoded 0 of 1")),
        "expected 0-decoded error, got {err:?}"
    );

    // 2. Non-U8 (16-bit PNG) tile only -> blit_rgb_tile fails, decoded count stays 0 -> Err.
    let u16_tile = minimal_png_tile_u16(4, 4);
    let idx_u16 = build_mrxs_index(&[(0, 0, u16_tile.len() as u32, 0)]);
    let mut files_u16 = BTreeMap::new();
    files_u16.insert("Slidedat.ini".into(), slidedat.as_bytes().to_vec());
    files_u16.insert("Index.dat".into(), idx_u16);
    files_u16.insert("Data0000.dat".into(), u16_tile.clone());
    let err_u16 = decode_mrxs_from_files("u16_only.mrxs", &files_u16).unwrap_err();
    assert!(
        matches!(err_u16, CodecError::MalformedHeader(ref m) if m.contains("not 8-bit")),
        "expected non-8-bit failure, got {err_u16:?}"
    );

    // 3. Mixed: 1 valid U8 tile + 1 non-U8 tile + 2 sparse absent cells -> Ok with separate counters.
    let u8_tile = minimal_png_tile_u8(4, 4, [10, 200, 30]);
    let mut mixed_data = Vec::new();
    mixed_data.extend_from_slice(&u8_tile);
    let u16_off = mixed_data.len() as u32;
    mixed_data.extend_from_slice(&u16_tile);
    let idx_mixed = build_mrxs_index(&[
        (0, 0, u8_tile.len() as u32, 0),
        (1, u16_off, u16_tile.len() as u32, 0),
        // cell 2 has explicit 0-length sparse record, cell 3 is omitted: both are sparse absent.
        (2, 0, 0, 0),
    ]);
    let mut files_mixed = BTreeMap::new();
    files_mixed.insert("Slidedat.ini".into(), slidedat.as_bytes().to_vec());
    files_mixed.insert("Index.dat".into(), idx_mixed);
    files_mixed.insert("Data0000.dat".into(), mixed_data);
    let img = decode_mrxs_from_files("mixed.mrxs", &files_mixed).unwrap();
    assert_eq!(
        img.metadata.get("mrxs.tiles_decoded").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        img.metadata.get("mrxs.tiles_failed").map(String::as_str),
        Some("1")
    );
    assert_eq!(
        img.metadata.get("mrxs.tiles_absent").map(String::as_str),
        Some("2")
    );
    assert!(img.metadata.contains_key("mrxs.first_tile_failure"));
}

#[test]
fn d2_04_d2_08_ome_xml_bounds_duplicate_czt_and_out_of_range_rejected() {
    // 1. Oversized XML attribute (> 64 KiB) rejected.
    let huge_attr = "A".repeat(70 * 1024);
    let xml_huge_attr = format!(
        r#"<OME><Image ID="Image:0" Name="ok"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="4" SizeY="4" SizeZ="1" SizeC="1" SizeT="1" Extra="{huge_attr}"/></Image></OME>"#
    );
    assert!(matches!(
        parse_ome_xml(&xml_huge_attr),
        Err(CodecError::MalformedHeader(_))
    ));

    // 2. Oversized Channel Name (> 4 KiB) rejected.
    let long_ch = "C".repeat(5 * 1024);
    let xml_long_ch = format!(
        r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="4" SizeY="4" SizeZ="1" SizeC="1" SizeT="1"><Channel ID="Channel:0" Name="{long_ch}"/></Pixels></Image></OME>"#
    );
    assert!(matches!(
        parse_ome_xml(&xml_long_ch),
        Err(CodecError::MalformedHeader(_))
    ));

    // 3. > MAX_PLANES <TiffData> elements rejected.
    let mut xml_many_td = String::from(
        r#"<OME><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="2" SizeY="2" SizeZ="1" SizeC="1" SizeT="1">"#,
    );
    for _ in 0..=65_536 {
        xml_many_td.push_str("<TiffData/>");
    }
    xml_many_td.push_str("</Pixels></Image></OME>");
    assert!(matches!(
        parse_ome_xml(&xml_many_td),
        Err(CodecError::MalformedHeader(_))
    ));

    // 4. Out-of-range FirstC in <TiffData> must fail with MalformedHeader (never map to index 0).
    let pixels = vec![42u8; 4 * 4];
    let bad_coord_xml = r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="4" SizeY="4" SizeZ="1" SizeC="1" SizeT="1"><TiffData FirstC="5" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"/></Pixels></Image></OME>"#;
    let bad_coord_tif = encode_tiff_u8(4, 4, 1, &pixels, Some(bad_coord_xml)).unwrap();
    assert!(matches!(
        decode_ome_tiff(&bad_coord_tif, "bad_coord.ome.tif"),
        Err(CodecError::MalformedHeader(_))
    ));

    // 5. Duplicate (C, Z, T) plane mapping across two <TiffData> elements must be rejected.
    let dup_xml = r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="4" SizeY="4" SizeZ="1" SizeC="2" SizeT="1"><TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"/><TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"/></Pixels></Image></OME>"#;
    let dup_tif = encode_tiff_u8(4, 4, 1, &pixels, Some(dup_xml)).unwrap();
    assert!(matches!(
        decode_ome_tiff(&dup_tif, "dup_plane.ome.tif"),
        Err(CodecError::MalformedHeader(_))
    ));

    // 6. Duplicate (C, Z, T) across companion files in decode_ome_tiff_path is also rejected.
    let dir = std::env::temp_dir().join(format!("pixelogy_d2_08_ome_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let sib_tif = encode_tiff_u8(4, 4, 1, &pixels, None).unwrap();
    std::fs::write(dir.join("sib.ome.tif"), &sib_tif).unwrap();
    let main_xml = r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint8" SizeX="4" SizeY="4" SizeZ="1" SizeC="2" SizeT="1"><TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"><UUID FileName="main.ome.tif">urn:uuid:1</UUID></TiffData><TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="1"><UUID FileName="sib.ome.tif">urn:uuid:2</UUID></TiffData></Pixels></Image></OME>"#;
    let main_tif = encode_tiff_u8(4, 4, 1, &pixels, Some(main_xml)).unwrap();
    let main_path = dir.join("main.ome.tif");
    std::fs::write(&main_path, &main_tif).unwrap();
    assert!(matches!(
        decode_ome_tiff_path(&main_path),
        Err(CodecError::MalformedHeader(_))
    ));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d2_05_decode_path_bounded_reads_and_mrxs_companion_limits() {
    let dir = std::env::temp_dir().join(format!("pixelogy_d2_05_io_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();

    // 1. MRXS Slidedat.ini exceeding 2 MiB is rejected during file read.
    let mrxs_dir = dir.join("oversized_slide");
    std::fs::create_dir_all(&mrxs_dir).unwrap();
    let ini_path = mrxs_dir.join("Slidedat.ini");
    {
        let f = std::fs::File::create(&ini_path).unwrap();
        f.set_len(2 * 1024 * 1024 + 1).unwrap();
    }
    std::fs::write(mrxs_dir.join("Index.dat"), b"01.02TEST").unwrap();
    let err_mrxs = decode_mrxs_path(&mrxs_dir).unwrap_err();
    assert!(
        matches!(err_mrxs, CodecError::MalformedHeader(ref m) if m.contains("2 MiB")),
        "expected 2 MiB limit error, got {err_mrxs:?}"
    );

    // 2. MRXS ZIP archive with oversized Slidedat.ini rejected during bounded entry read.
    let mut zip_buf = Vec::new();
    {
        let mut zw = zip::ZipWriter::new(std::io::Cursor::new(&mut zip_buf));
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        zw.start_file("Slidedat.ini", opts).unwrap();
        zw.write_all(&vec![b' '; 2 * 1024 * 1024 + 16]).unwrap();
        zw.start_file("Index.dat", opts).unwrap();
        zw.write_all(b"01.02TEST").unwrap();
        zw.finish().unwrap();
    }
    let err_zip = decode_mrxs_bytes(&zip_buf, "oversized.mrxs.zip").unwrap_err();
    assert!(
        matches!(err_zip, CodecError::MalformedHeader(ref m) if m.contains("2 MiB")),
        "expected 2 MiB ZIP limit error, got {err_zip:?}"
    );

    // 3. Large sparse non-TIFF file (> 512 MiB) is rejected by decode_path without materializing bytes.
    let huge_png = dir.join("huge.png");
    {
        let mut f = std::fs::File::create(&huge_png).unwrap();
        f.write_all(b"\x89PNG\r\n\x1a\n").unwrap();
        f.set_len(512 * 1024 * 1024 + 4096).unwrap();
    }
    let err_png = decode_path(&huge_png).unwrap_err();
    assert!(
        matches!(err_png, CodecError::UnsupportedFormat(ref m) if m.contains("in-memory decode limit")),
        "expected in-memory decode limit error, got {err_png:?}"
    );

    // 4. Large sparse BigTIFF (> 512 MiB file size, tiny 4x4 strip) routes through seek-based reader!
    let huge_tif = dir.join("huge_sparse.tif");
    {
        let mut f = std::fs::File::create(&huge_tif).unwrap();
        let pixel_off: u64 = 512 * 1024 * 1024 + 64;
        let pixels = vec![77u8; 16];
        // BigTIFF header (16 bytes): II, version 43, offset size 8, zero 0, first IFD at offset 16.
        let mut hdr = Vec::new();
        hdr.extend_from_slice(b"II");
        hdr.extend_from_slice(&43u16.to_le_bytes());
        hdr.extend_from_slice(&8u16.to_le_bytes());
        hdr.extend_from_slice(&0u16.to_le_bytes());
        hdr.extend_from_slice(&16u64.to_le_bytes());
        // BigTIFF IFD: 9 entries * 20 bytes + 8-byte count + 8-byte next IFD (0).
        hdr.extend_from_slice(&9u64.to_le_bytes());
        let mut write_bt = |tag: u16, ty: u16, cnt: u64, val: u64| {
            hdr.extend_from_slice(&tag.to_le_bytes());
            hdr.extend_from_slice(&ty.to_le_bytes());
            hdr.extend_from_slice(&cnt.to_le_bytes());
            hdr.extend_from_slice(&val.to_le_bytes());
        };
        write_bt(TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4);
        write_bt(TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4);
        write_bt(TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8);
        write_bt(TAG_COMPRESSION, TYPE_SHORT, 1, u64::from(COMPRESSION_NONE));
        write_bt(TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1);
        write_bt(TAG_STRIP_OFFSETS, TYPE_LONG8, 1, pixel_off);
        write_bt(TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1);
        write_bt(TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4);
        write_bt(TAG_STRIP_BYTE_COUNTS, TYPE_LONG8, 1, pixels.len() as u64);
        hdr.extend_from_slice(&0u64.to_le_bytes());
        f.write_all(&hdr).unwrap();
        use std::io::Seek;
        f.seek(std::io::SeekFrom::Start(pixel_off)).unwrap();
        f.write_all(&pixels).unwrap();
    }
    let dec = decode_path(&huge_tif).expect("seek-based BigTIFF decode should succeed");
    assert_eq!((dec.size_x, dec.size_y), (4, 4));
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U8(vec![77u8; 16]));

    #[cfg(unix)]
    {
        // 5. Non-regular file (/dev/null) is refused cleanly.
        assert!(decode_path(std::path::Path::new("/dev/null")).is_err());
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn d2_06_tiff_chunk_table_validates_field_type_and_caps_count() {
    // 1. StripOffsets using forbidden field type (TYPE_BYTE) must fail with MalformedHeader.
    let build_bad_strip_type =
        |strip_type: u16, strip_count: u32, height: u32, rps: u32| -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(b"II");
            out.extend_from_slice(&42u16.to_le_bytes());
            out.extend_from_slice(&8u32.to_le_bytes());
            let num_entries: u16 = 9;
            let data_off = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
            out.extend_from_slice(&num_entries.to_le_bytes());
            let mut we = |tag: u16, ty: u16, cnt: u32, val: u32| {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&ty.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            };
            we(TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2);
            we(TAG_IMAGE_LENGTH, TYPE_LONG, 1, height);
            we(TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8);
            we(TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(COMPRESSION_NONE));
            we(TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1);
            we(TAG_STRIP_OFFSETS, strip_type, strip_count, data_off);
            we(TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1);
            we(TAG_ROWS_PER_STRIP, TYPE_LONG, 1, rps);
            we(TAG_STRIP_BYTE_COUNTS, TYPE_LONG, 1, 4);
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&[10u8, 20, 30, 40]);
            out
        };

    let bad_type = build_bad_strip_type(TYPE_BYTE, 1, 2, 2);
    assert!(matches!(
        decode_tiff(&bad_type, "bad_type.tif"),
        Err(CodecError::MalformedHeader(_))
    ));

    // 2. IFD requiring > MAX_CHUNKS_PER_IFD (262_144) strips is rejected with OutOfBounds before expanding.
    let too_many_strips = build_bad_strip_type(TYPE_LONG, 1, 300_000, 1);
    assert!(matches!(
        decode_tiff(&too_many_strips, "too_many_strips.tif"),
        Err(CodecError::OutOfBounds)
    ));

    // 3. Tiled IFD with invalid TileOffsets field type (TYPE_ASCII) rejected in decode_ifd_tile too.
    let mut tiled = Vec::new();
    tiled.extend_from_slice(b"II");
    tiled.extend_from_slice(&42u16.to_le_bytes());
    tiled.extend_from_slice(&8u32.to_le_bytes());
    let n: u16 = 9;
    let off = (8 + 2 + usize::from(n) * 12 + 4) as u32;
    tiled.extend_from_slice(&n.to_le_bytes());
    let mut wt = |tag: u16, ty: u16, cnt: u32, val: u32| {
        tiled.extend_from_slice(&tag.to_le_bytes());
        tiled.extend_from_slice(&ty.to_le_bytes());
        tiled.extend_from_slice(&cnt.to_le_bytes());
        tiled.extend_from_slice(&val.to_le_bytes());
    };
    wt(TAG_IMAGE_WIDTH, TYPE_LONG, 1, 2);
    wt(TAG_IMAGE_LENGTH, TYPE_LONG, 1, 2);
    wt(TAG_BITS_PER_SAMPLE, TYPE_SHORT, 1, 8);
    wt(TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(COMPRESSION_NONE));
    wt(TAG_PHOTOMETRIC, TYPE_SHORT, 1, 1);
    wt(TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 1);
    wt(TAG_TILE_WIDTH, TYPE_LONG, 1, 2);
    wt(TAG_TILE_LENGTH, TYPE_LONG, 1, 2);
    wt(TAG_TILE_OFFSETS, TYPE_ASCII, 1, off);
    tiled.extend_from_slice(&0u32.to_le_bytes());
    tiled.extend_from_slice(&[1, 2, 3, 4]);
    let doc = TiffDocument::parse(&tiled).unwrap();
    assert!(matches!(
        decode_ifd_tile(&tiled, &doc.ifds[0], 0),
        Err(CodecError::MalformedHeader(_))
    ));
}

struct CziDimSpec<'a> {
    name: &'a str,
    start: i32,
    size: i32,
    stored_size: i32,
}

fn build_czi_with_custom_dims(subblocks: &[(&[CziDimSpec<'_>], Vec<u8>)]) -> Vec<u8> {
    let write_seg_hdr = |out: &mut Vec<u8>, id: &str, alloc_sz: u64, used_sz: u64| {
        let mut id_bytes = [0u8; 16];
        let src = id.as_bytes();
        id_bytes[..src.len()].copy_from_slice(src);
        out.extend_from_slice(&id_bytes);
        out.extend_from_slice(&alloc_sz.to_le_bytes());
        out.extend_from_slice(&used_sz.to_le_bytes());
    };
    let encode_dv = |dims: &[CziDimSpec<'_>], file_pos: u64| -> Vec<u8> {
        let mut dv = Vec::new();
        dv.extend_from_slice(b"DV");
        dv.extend_from_slice(&CZI_PIXEL_GRAY8.to_le_bytes());
        dv.extend_from_slice(&file_pos.to_le_bytes());
        dv.extend_from_slice(&0i32.to_le_bytes()); // file_part
        dv.extend_from_slice(&CZI_COMPRESSION_UNCOMPRESSED.to_le_bytes());
        dv.extend_from_slice(&[0u8; 6]); // pyramid_type + spare
        dv.extend_from_slice(&(dims.len() as i32).to_le_bytes());
        for d in dims {
            let mut db = [0u8; 4];
            let s = d.name.as_bytes();
            db[..s.len().min(4)].copy_from_slice(&s[..s.len().min(4)]);
            dv.extend_from_slice(&db);
            dv.extend_from_slice(&d.start.to_le_bytes());
            dv.extend_from_slice(&d.size.to_le_bytes());
            dv.extend_from_slice(&0f32.to_le_bytes());
            dv.extend_from_slice(&d.stored_size.to_le_bytes());
        }
        dv
    };

    let mut out = Vec::new();
    // 1. ZISRAWFILE header (32B seg hdr + 80B body)
    write_seg_hdr(&mut out, "ZISRAWFILE", 80, 80);
    let body_start = out.len();
    out.resize(body_start + 80, 0);
    out[body_start..body_start + 4].copy_from_slice(&1i32.to_le_bytes());

    let mut dir_entries = Vec::new();
    for (dims, payload) in subblocks {
        let sb_pos = out.len() as u64;
        let dv = encode_dv(dims, sb_pos);
        let header_padded = (16 + dv.len()).max(256);
        let sb_body_len = (header_padded + payload.len()) as u64;
        write_seg_hdr(&mut out, "ZISRAWSUBBLOCK", sb_body_len, sb_body_len);
        let sb_payload_start = out.len();
        out.extend_from_slice(&0u32.to_le_bytes()); // meta_size
        out.extend_from_slice(&0u32.to_le_bytes()); // attach_size
        out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        out.extend_from_slice(&dv);
        out.resize(sb_payload_start + header_padded, 0);
        out.extend_from_slice(payload);
        dir_entries.push(dv);
    }

    let dir_pos = out.len() as u64;
    let dir_entries_len: usize = dir_entries.iter().map(Vec::len).sum();
    let dir_body_len = (128 + dir_entries_len) as u64;
    write_seg_hdr(&mut out, "ZISRAWDIR", dir_body_len, dir_body_len);
    out.extend_from_slice(&(dir_entries.len() as u32).to_le_bytes());
    out.extend_from_slice(&[0u8; 124]);
    for dv in dir_entries {
        out.extend_from_slice(&dv);
    }

    // Patch dir_pos at offset +52 of ZISRAWFILE body
    out[body_start + 52..body_start + 60].copy_from_slice(&dir_pos.to_le_bytes());
    out
}

#[test]
fn d2_07_czi_rejects_mosaic_multiscene_and_mixed_resolution() {
    // 1. Mosaic tiles (two subblocks at C=0, Z=0, T=0 with different X.start / M).
    let tile0 = [
        CziDimSpec {
            name: "X",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "C",
            start: 0,
            size: 1,
            stored_size: 1,
        },
        CziDimSpec {
            name: "M",
            start: 0,
            size: 1,
            stored_size: 1,
        },
    ];
    let tile1 = [
        CziDimSpec {
            name: "X",
            start: 2,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "C",
            start: 0,
            size: 1,
            stored_size: 1,
        },
        CziDimSpec {
            name: "M",
            start: 1,
            size: 1,
            stored_size: 1,
        },
    ];
    let mosaic_czi =
        build_czi_with_custom_dims(&[(&tile0, vec![1, 2, 3, 4]), (&tile1, vec![5, 6, 7, 8])]);
    assert!(matches!(
        decode_czi(&mosaic_czi, "mosaic.czi"),
        Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::ZeissCzi,
            ..
        })
    ));

    // 2. Multi-scene CZI (S=0 and S=1).
    let s0 = [
        CziDimSpec {
            name: "X",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "S",
            start: 0,
            size: 1,
            stored_size: 1,
        },
        CziDimSpec {
            name: "C",
            start: 0,
            size: 1,
            stored_size: 1,
        },
    ];
    let s1 = [
        CziDimSpec {
            name: "X",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 2,
            stored_size: 2,
        },
        CziDimSpec {
            name: "S",
            start: 1,
            size: 1,
            stored_size: 1,
        },
        CziDimSpec {
            name: "C",
            start: 1,
            size: 1,
            stored_size: 1,
        },
    ];
    let multiscene_czi =
        build_czi_with_custom_dims(&[(&s0, vec![1, 2, 3, 4]), (&s1, vec![5, 6, 7, 8])]);
    assert!(matches!(
        decode_czi(&multiscene_czi, "scenes.czi"),
        Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::ZeissCzi,
            ..
        })
    ));

    // 3. Mixed-resolution CZI (full-res 4x4 + downsampled 2x2).
    let full = [
        CziDimSpec {
            name: "X",
            start: 0,
            size: 4,
            stored_size: 4,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 4,
            stored_size: 4,
        },
        CziDimSpec {
            name: "C",
            start: 0,
            size: 1,
            stored_size: 1,
        },
    ];
    let pyr = [
        CziDimSpec {
            name: "X",
            start: 0,
            size: 4,
            stored_size: 2,
        },
        CziDimSpec {
            name: "Y",
            start: 0,
            size: 4,
            stored_size: 2,
        },
        CziDimSpec {
            name: "C",
            start: 1,
            size: 1,
            stored_size: 1,
        },
    ];
    let mixed_res_czi = build_czi_with_custom_dims(&[(&full, vec![1u8; 16]), (&pyr, vec![2u8; 4])]);
    assert!(matches!(
        decode_czi(&mixed_res_czi, "mixed_res.czi"),
        Err(CodecError::ExternalBridgeRequired {
            format: DetectedFormat::ZeissCzi,
            ..
        })
    ));
}

fn push_clx_u32(buf: &mut Vec<u8>, name: &str, v: u32) {
    let name_utf16 = encode_utf16le(name, true);
    buf.push(3);
    buf.push((name_utf16.len() / 2) as u8);
    buf.extend_from_slice(&name_utf16);
    buf.extend_from_slice(&v.to_le_bytes());
}

fn push_clx_level(buf: &mut Vec<u8>, name: &str, child_count: u32, children_bytes: &[u8]) {
    let name_utf16 = encode_utf16le(name, true);
    buf.push(11);
    buf.push((name_utf16.len() / 2) as u8);
    buf.extend_from_slice(&name_utf16);
    buf.extend_from_slice(&child_count.to_le_bytes());
    buf.extend_from_slice(&(children_bytes.len() as u64).to_le_bytes());
    buf.extend_from_slice(children_bytes);
}

fn build_nd2(chunks: &[(&str, Vec<u8>)]) -> Vec<u8> {
    let mut buf = Vec::new();
    let push_chunk = |b: &mut Vec<u8>, name: &str, payload: &[u8]| -> (usize, usize) {
        let start = b.len();
        let mut nb = name.as_bytes().to_vec();
        nb.push(0);
        b.extend_from_slice(&ND2_CHUNK_MAGIC);
        b.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        b.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        b.extend_from_slice(&nb);
        b.extend_from_slice(payload);
        (start, b.len() - start)
    };
    let _ = push_chunk(
        &mut buf,
        ND2_FILE_SIGNATURE_NAME,
        b"ND2 FILE SIGNATURE CHUNK NAME01!Ver3.0\0",
    );
    let mut map_entries = Vec::new();
    for (name, data) in chunks {
        let (off, sz) = push_chunk(&mut buf, name, data);
        map_entries.push((*name, off as u64, sz as u64));
    }
    let mut map_payload = Vec::new();
    for (name, off, sz) in map_entries {
        map_payload.extend_from_slice(name.as_bytes());
        map_payload.extend_from_slice(&off.to_le_bytes());
        map_payload.extend_from_slice(&sz.to_le_bytes());
    }
    let (map_off, _) = push_chunk(&mut buf, "ND2 CHUNK MAP SIGNATURE 0000001!", &map_payload);
    buf.extend_from_slice(ND2_CHUNK_MAP_SIGNATURE);
    buf.extend_from_slice(&(map_off as u64).to_le_bytes());
    buf
}

#[test]
fn d2_09_nd2_validates_sequence_indices_and_same_z_temporal_fallback() {
    let make_attrs = |seq_count: u32| {
        let mut a = Vec::new();
        push_clx_u32(&mut a, "uiWidth", 2);
        push_clx_u32(&mut a, "uiHeight", 2);
        push_clx_u32(&mut a, "uiComp", 1);
        push_clx_u32(&mut a, "uiBpcInMemory", 8);
        push_clx_u32(&mut a, "uiBpcSignificant", 8);
        push_clx_u32(&mut a, "uiSequenceCount", seq_count);
        push_clx_u32(&mut a, "eCompression", ND2_COMPRESSION_NONE);
        a
    };
    let make_frame = |ts_ms: f64, fill: u8| {
        let mut out = ts_ms.to_le_bytes().to_vec();
        out.extend_from_slice(&[fill; 4]);
        out
    };

    // 1. Duplicate sequence index must be rejected.
    let dup_nd2 = build_nd2(&[
        ("ImageAttributesLV!", make_attrs(2)),
        ("ImageDataSeq|0!", make_frame(100.0, 1)),
        ("ImageDataSeq|0!", make_frame(200.0, 2)),
    ]);
    assert!(matches!(
        decode_nd2(&dup_nd2, "dup.nd2"),
        Err(CodecError::MalformedHeader(ref m)) if m.contains("appears more than once")
    ));

    // 2. Gap in sequence indices (0, 2) must be rejected.
    let gap_nd2 = build_nd2(&[
        ("ImageAttributesLV!", make_attrs(2)),
        ("ImageDataSeq|0!", make_frame(100.0, 1)),
        ("ImageDataSeq|2!", make_frame(200.0, 2)),
    ]);
    assert!(matches!(
        decode_nd2(&gap_nd2, "gap.nd2"),
        Err(CodecError::MalformedHeader(ref m)) if m.contains("missing")
    ));

    // 3. ZT stack (size_z = 2, size_t = 2): fallback time_increment_s must use matching Z (frame 2 - frame 0 = 2.0 s),
    //    NOT adjacent Z slices (frame 1 - frame 0 = 0.05 s).
    let mut meta = Vec::new();
    let mut z_loop = Vec::new();
    push_clx_u32(&mut z_loop, "uiCount", 2);
    push_clx_level(&mut meta, "ZStackLoop", 1, &z_loop);
    let mut t_loop = Vec::new();
    push_clx_u32(&mut t_loop, "uiCount", 2);
    push_clx_level(&mut meta, "TimeLoop", 1, &t_loop);

    let zt_nd2 = build_nd2(&[
        ("ImageAttributesLV!", make_attrs(4)),
        ("ImageMetadataLV!", meta),
        ("ImageDataSeq|0!", make_frame(100.0, 10)), // z=0, t=0
        ("ImageDataSeq|1!", make_frame(150.0, 20)), // z=1, t=0 (50 ms Z-step)
        ("ImageDataSeq|2!", make_frame(2100.0, 30)), // z=0, t=1 (2000 ms T-step)
        ("ImageDataSeq|3!", make_frame(2150.0, 40)), // z=1, t=1
    ]);
    let dec = decode_nd2(&zt_nd2, "zt.nd2").unwrap();
    assert_eq!((dec.size_z, dec.size_t), (2, 2));
    assert!(
        (dec.calibration.time_increment_s.unwrap() - 2.0).abs() < 1e-9,
        "expected 2.0 s matching-Z temporal interval, got {:?}",
        dec.calibration.time_increment_s
    );
}

#[test]
fn d2_12_nifti_unknown_units_leaves_calibration_unset_and_stores_raw_spacing() {
    // Minimal 4D NIfTI-1 (2x2x2x2 uint8) with xyzt_units = 0 (undeclared spatial & temporal units).
    let mut hdr = vec![0u8; 352];
    hdr[0..4].copy_from_slice(&348i32.to_le_bytes());
    let dims: [i16; 8] = [4, 2, 2, 2, 2, 1, 1, 1];
    for (i, d) in dims.iter().enumerate() {
        hdr[40 + i * 2..42 + i * 2].copy_from_slice(&d.to_le_bytes());
    }
    hdr[70..72].copy_from_slice(&2i16.to_le_bytes()); // DT_UINT8
    hdr[72..74].copy_from_slice(&8i16.to_le_bytes()); // bitpix = 8
    let pixdim: [f32; 8] = [1.0, 0.5, 0.75, 2.0, 1.5, 0.0, 0.0, 0.0];
    for (i, p) in pixdim.iter().enumerate() {
        hdr[76 + i * 4..80 + i * 4].copy_from_slice(&p.to_le_bytes());
    }
    hdr[108..112].copy_from_slice(&352.0f32.to_le_bytes()); // vox_offset
    hdr[123] = 0; // xyzt_units = 0 (unknown spatial and temporal units)
    hdr[344..348].copy_from_slice(b"n+1\0");
    hdr.extend_from_slice(&[5u8; 16]);

    let dec = decode_nifti(&hdr, "unknown_units.nii").unwrap();
    assert_eq!(dec.calibration.size_x, None);
    assert_eq!(dec.calibration.size_y, None);
    assert_eq!(dec.calibration.size_z, None);
    assert_eq!(dec.calibration.time_increment_s, None);
    assert_eq!(dec.calibration.unit, "px");
    assert_eq!(dec.calibration.source, "uncalibrated");
    assert_eq!(
        dec.metadata.get("nifti.spatial_units").map(String::as_str),
        Some("unknown")
    );
    assert_eq!(
        dec.metadata.get("nifti.temporal_units").map(String::as_str),
        Some("unknown")
    );
    assert_eq!(
        dec.metadata.get("nifti.raw_pixdim_x").map(String::as_str),
        Some("0.5")
    );
    assert_eq!(
        dec.metadata.get("nifti.raw_pixdim_y").map(String::as_str),
        Some("0.75")
    );
    assert_eq!(
        dec.metadata.get("nifti.raw_pixdim_z").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        dec.metadata.get("nifti.raw_pixdim_t").map(String::as_str),
        Some("1.5")
    );
}

#[test]
fn d2_13_ndpi_and_svs_omit_um_per_px_metadata_for_unitless_resolution() {
    let build_slide_tiff = |res_unit: u32, desc: Option<&str>, is_ndpi: bool| -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"II");
        out.extend_from_slice(&42u16.to_le_bytes());
        out.extend_from_slice(&8u32.to_le_bytes());

        let pixel_bytes = vec![120u8; 4 * 4 * 3];
        let mut entries: Vec<(u16, u16, u32, u32)> = Vec::new();
        let desc_bytes: Option<Vec<u8>> = desc.map(|s| {
            let mut b = s.as_bytes().to_vec();
            b.push(0);
            b
        });
        let num_entries: u16 = 12 + u16::from(desc_bytes.is_some()) + if is_ndpi { 2 } else { 0 };
        let extra_off = (8 + 2 + usize::from(num_entries) * 12 + 4) as u32;
        let bps_off = extra_off;
        let xres_off = bps_off + 8;
        let yres_off = xres_off + 8;
        let mut next_off = yres_off + 8;
        let desc_off = if let Some(ref db) = desc_bytes {
            let o = next_off;
            next_off += db.len() as u32;
            Some(o)
        } else {
            None
        };
        let data_off = next_off;

        entries.push((TAG_IMAGE_WIDTH, TYPE_LONG, 1, 4));
        entries.push((TAG_IMAGE_LENGTH, TYPE_LONG, 1, 4));
        entries.push((TAG_BITS_PER_SAMPLE, TYPE_SHORT, 3, bps_off));
        entries.push((TAG_COMPRESSION, TYPE_SHORT, 1, u32::from(COMPRESSION_NONE)));
        entries.push((TAG_PHOTOMETRIC, TYPE_SHORT, 1, 2));
        if let (Some(ref db), Some(doff)) = (&desc_bytes, desc_off) {
            entries.push((TAG_IMAGE_DESCRIPTION, TYPE_ASCII, db.len() as u32, doff));
        }
        entries.push((TAG_STRIP_OFFSETS, TYPE_LONG, 1, data_off));
        entries.push((TAG_SAMPLES_PER_PIXEL, TYPE_SHORT, 1, 3));
        entries.push((TAG_ROWS_PER_STRIP, TYPE_LONG, 1, 4));
        entries.push((
            TAG_STRIP_BYTE_COUNTS,
            TYPE_LONG,
            1,
            pixel_bytes.len() as u32,
        ));
        entries.push((TAG_X_RESOLUTION, TYPE_RATIONAL, 1, xres_off));
        entries.push((TAG_Y_RESOLUTION, TYPE_RATIONAL, 1, yres_off));
        entries.push((TAG_RESOLUTION_UNIT, TYPE_SHORT, 1, res_unit));
        if is_ndpi {
            entries.push((TAG_NDPI_FORMAT_FLAG, TYPE_LONG, 1, 1));
            entries.push((TAG_NDPI_SOURCE_LENS, TYPE_FLOAT, 1, 20.0f32.to_bits()));
        }
        entries.sort_by_key(|e| e.0);

        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        for (tag, ty, cnt, val) in entries {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&ty.to_le_bytes());
            out.extend_from_slice(&cnt.to_le_bytes());
            out.extend_from_slice(&val.to_le_bytes());
        }
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&[8, 0, 8, 0, 8, 0, 0, 0]); // BitsPerSample + pad
        out.extend_from_slice(&40_000u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&40_000u32.to_le_bytes());
        out.extend_from_slice(&1u32.to_le_bytes());
        if let Some(ref db) = desc_bytes {
            out.extend_from_slice(db);
        }
        out.extend_from_slice(&pixel_bytes);
        out
    };

    // 1. NDPI with ResolutionUnit = 1 (none / unitless) must NOT emit ndpi.*_um_per_px metadata.
    let ndpi_unitless = build_slide_tiff(1, None, true);
    let dec_ndpi = decode_ndpi(&ndpi_unitless, "unitless.ndpi").unwrap();
    assert_eq!(dec_ndpi.calibration.unit, "px");
    assert!(!dec_ndpi.metadata.contains_key("ndpi.full_res_um_per_px"));
    assert!(!dec_ndpi.metadata.contains_key("ndpi.effective_um_per_px"));

    // 2. SVS without MPP and with ResolutionUnit = 1 must NOT emit svs.*_um_per_px metadata.
    let svs_unitless =
        build_slide_tiff(1, Some("Aperio Image Library v12.0.0 | AppMag = 20"), false);
    let dec_svs_unitless = decode_svs(&svs_unitless, "unitless.svs").unwrap();
    assert_eq!(dec_svs_unitless.calibration.unit, "px");
    assert!(!dec_svs_unitless
        .metadata
        .contains_key("svs.full_res_um_per_px"));
    assert!(!dec_svs_unitless
        .metadata
        .contains_key("svs.effective_um_per_px"));

    // 3. SVS without MPP and with ResolutionUnit = 3 (cm) DOES emit svs.*_um_per_px metadata.
    let svs_cm = build_slide_tiff(3, Some("Aperio Image Library v12.0.0 | AppMag = 20"), false);
    let dec_svs_cm = decode_svs(&svs_cm, "cm.svs").unwrap();
    assert_eq!(dec_svs_cm.calibration.unit, "µm");
    assert_eq!(
        dec_svs_cm
            .metadata
            .get("svs.full_res_um_per_px")
            .map(String::as_str),
        Some("0.250000")
    );
    assert_eq!(
        dec_svs_cm
            .metadata
            .get("svs.effective_um_per_px")
            .map(String::as_str),
        Some("0.250000")
    );
}
