use flate2::write::GzEncoder;
use flate2::Compression;
use pixelogy_codecs::hdf5::{is_hdf5_magic, Hdf5File};
use pixelogy_codecs::nrrd::{decode_nrrd, decode_nrrd_path, is_nrrd_magic};
use pixelogy_codecs::spatial_omics::{
    load_10x_h5_bytes, load_h5ad_bytes, load_spatialdata_zarr_path, load_spatialdata_zarr_store,
    load_visium_cytassist_path, query_gene_expression, MatrixStorageKind, SpatialModality,
};
use pixelogy_codecs::{
    decode_bytes, decode_path, inspect_pyramid_levels_bytes, inspect_pyramid_levels_path,
    read_pyramid_tile_bytes, read_pyramid_tile_path, sniff_format, sniff_path, CodecError,
    DetectedFormat, PixelBuffer, PixelType,
};
use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(prefix: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_{prefix}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn gzip_bytes(raw: &[u8]) -> Vec<u8> {
    let mut enc = GzEncoder::new(Vec::new(), Compression::default());
    enc.write_all(raw).unwrap();
    enc.finish().unwrap()
}

// ============================================================================
// 1. NRRD Tests (Encodings, Types, Endianness, Calibration, Detached Security)
// ============================================================================

#[test]
fn test_nrrd_encodings_types_endianness_and_calibration() {
    // 1A: 3D u16 big-endian gzipped NRRD0005 with space directions & space units (mm -> um)
    let w = 4usize;
    let h = 3usize;
    let z = 2usize;
    let vals: Vec<u16> = (0..(w * h * z) as u16).map(|i| i * 37 + 11).collect();
    let mut be_bytes = Vec::with_capacity(vals.len() * 2);
    for &v in &vals {
        be_bytes.extend_from_slice(&v.to_be_bytes());
    }
    let gz = gzip_bytes(&be_bytes);
    let mut nrrd_gz = format!(
        "NRRD0005\n\
         # Synthetic calibration test\n\
         type: uint16\n\
         dimension: 3\n\
         sizes: {w} {h} {z}\n\
         space: left-posterior-superior\n\
         space directions: (0.002,0,0) (0,0.003,0) (0,0,0.01)\n\
         space units: \"mm\" \"mm\" \"mm\"\n\
         endian: big\n\
         encoding: gzip\n\
         modality:=confocal\n\n"
    )
    .into_bytes();
    nrrd_gz.extend_from_slice(&gz);

    assert!(is_nrrd_magic(&nrrd_gz));
    let sniff = sniff_format(&nrrd_gz, Some("vol.nrrd"));
    assert_eq!(sniff.format, DetectedFormat::Nrrd);
    let dec = decode_bytes(&nrrd_gz, Some("vol.nrrd")).expect("decode gzip BE NRRD");
    assert_eq!(dec.format, DetectedFormat::Nrrd);
    assert_eq!((dec.size_x, dec.size_y, dec.size_z), (4, 3, 2));
    assert_eq!(dec.source_pixel_type, PixelType::U16);
    assert!((dec.calibration.size_x.unwrap() - 2.0).abs() < 1e-9);
    assert!((dec.calibration.size_y.unwrap() - 3.0).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 10.0).abs() < 1e-9);
    assert_eq!(dec.calibration.unit, "µm");
    assert_eq!(
        dec.metadata.get("nrrd.kv.modality").map(String::as_str),
        Some("confocal")
    );
    assert_eq!(dec.planes.len(), 2);
    assert_eq!(dec.planes[0].pixels, PixelBuffer::U16(vals[0..12].to_vec()));
    assert_eq!(
        dec.planes[1].pixels,
        PixelBuffer::U16(vals[12..24].to_vec())
    );

    // 1B: ASCII/txt float32 NRRD0004
    let fvals = [1.5f32, -2.25, 3.75, 0.0, 42.125, -0.5];
    let txt_body = fvals
        .iter()
        .map(|v| format!("{v}"))
        .collect::<Vec<_>>()
        .join(" ");
    let nrrd_txt =
        format!("NRRD0004\ntype: float\ndimension: 2\nsizes: 3 2\nencoding: ascii\n\n{txt_body}\n");
    let dec_txt = decode_nrrd(nrrd_txt.as_bytes(), "ascii.nrrd").expect("decode ascii NRRD");
    assert_eq!((dec_txt.size_x, dec_txt.size_y), (3, 2));
    assert_eq!(dec_txt.planes[0].pixels, PixelBuffer::F32(fvals.to_vec()));

    // 1C: Hex-encoded RGB u8 NRRD with `kinds: RGB-color domain domain`
    let rgb_raw: Vec<u8> = vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
    let hex_body: String = rgb_raw.iter().map(|b| format!("{b:02x}")).collect();
    let nrrd_hex = format!(
        "NRRD0005\ntype: uchar\ndimension: 3\nsizes: 3 2 2\nkinds: RGB-color domain domain\nencoding: hex\n\n{hex_body}\n"
    );
    let dec_hex = decode_nrrd(nrrd_hex.as_bytes(), "rgb.nrrd").expect("decode hex RGB NRRD");
    assert_eq!((dec_hex.size_x, dec_hex.size_y, dec_hex.size_z), (2, 2, 1));
    assert_eq!(dec_hex.planes[0].samples_per_pixel, 3);
    assert_eq!(dec_hex.planes[0].pixels, PixelBuffer::U8(rgb_raw));

    // 1D: i8, i16, u32, i32, f64 raw little-endian parity
    let i8_raw: Vec<u8> = vec![0xFF, 0x00, 0x7F, 0x80]; // -1, 0, 127, -128
    let mut nrrd_i8 = b"NRRD0004\ntype: int8\ndimension: 2\nsizes: 2 2\nencoding: raw\n\n".to_vec();
    nrrd_i8.extend_from_slice(&i8_raw);
    let dec_i8 = decode_nrrd(&nrrd_i8, "i8.nrrd").unwrap();
    assert_eq!(
        dec_i8.planes[0].pixels,
        PixelBuffer::I16(vec![-1, 0, 127, -128])
    );

    let f64_vals = [1.25f64, -3.5, 100.5, 0.125];
    let mut nrrd_f64 =
        b"NRRD0004\ntype: double\ndimension: 2\nsizes: 2 2\nendian: little\nencoding: raw\n\n"
            .to_vec();
    for v in f64_vals {
        nrrd_f64.extend_from_slice(&v.to_le_bytes());
    }
    let dec_f64 = decode_nrrd(&nrrd_f64, "f64.nrrd").unwrap();
    assert_eq!(
        dec_f64.planes[0].pixels,
        PixelBuffer::F32(vec![1.25, -3.5, 100.5, 0.125])
    );
}

#[test]
fn test_nrrd_detached_file_security_and_roundtrip() {
    let dir = unique_temp_dir("nrrd_detached");
    let raw_path = dir.join("pixels.raw");
    let nhdr_path = dir.join("volume.nhdr");

    let vals: Vec<i16> = vec![-100, 0, 250, 1024, -55, 777];
    let mut raw = Vec::new();
    for &v in &vals {
        raw.extend_from_slice(&v.to_le_bytes());
    }
    std::fs::write(&raw_path, &raw).unwrap();
    std::fs::write(
        &nhdr_path,
        "NRRD0004\ntype: int16\ndimension: 2\nsizes: 3 2\nendian: little\nencoding: raw\ndata file: pixels.raw\n",
    )
    .unwrap();

    assert_eq!(sniff_path(&nhdr_path).unwrap().format, DetectedFormat::Nrrd);
    let dec = decode_path(&nhdr_path).expect("decode same-directory detached nhdr");
    assert_eq!(dec.planes[0].pixels, PixelBuffer::I16(vals));

    // Reject path traversal (`..`, `/`, `\`)
    for bad in ["../pixels.raw", "sub/pixels.raw", "/etc/passwd", r"a\b.raw"] {
        let bad_nhdr = dir.join("bad_traversal.nhdr");
        std::fs::write(
            &bad_nhdr,
            format!(
                "NRRD0004\ntype: uint8\ndimension: 2\nsizes: 2 2\nencoding: raw\ndata file: {bad}\n"
            ),
        )
        .unwrap();
        let err = decode_nrrd_path(&bad_nhdr);
        assert!(err.is_err(), "must refuse unsafe detached path {bad}");
    }

    // Reject symlink detached data file
    #[cfg(unix)]
    {
        let link_data = dir.join("symlink_pixels.raw");
        std::os::unix::fs::symlink(&raw_path, &link_data).unwrap();
        let sym_nhdr = dir.join("symlink.nhdr");
        std::fs::write(
            &sym_nhdr,
            "NRRD0004\ntype: int16\ndimension: 2\nsizes: 3 2\nendian: little\nencoding: raw\ndata file: symlink_pixels.raw\n",
        )
        .unwrap();
        let err = decode_nrrd_path(&sym_nhdr);
        assert!(err.is_err(), "must refuse symlink detached data file");
    }

    let _ = std::fs::remove_dir_all(&dir);
}

// ============================================================================
// 2. Olympus FluoView v2 `.oir` Synthetic + Optional Real File Parity
// ============================================================================

fn build_synthetic_fluoview_v2_oir(
    width: u32,
    height: u32,
    z_slices: usize,
    ch_uuids: &[&str],
    pixel_fn: impl Fn(usize, usize, usize) -> u16,
) -> Vec<u8> {
    let mut buf = vec![0u8; 96];
    buf[0..16].copy_from_slice(b"OLYMPUSRAWFORMAT");
    buf[16..20].copy_from_slice(&12u32.to_le_bytes());
    buf[24..28].copy_from_slice(&1u32.to_le_bytes());
    buf[28..32].copy_from_slice(&2u32.to_le_bytes());
    buf[56..64].copy_from_slice(&1u64.to_le_bytes());
    buf[72..80].copy_from_slice(b"FLUOVIEW");
    buf[80..84].copy_from_slice(&3u32.to_le_bytes());
    buf[84..88].copy_from_slice(&2u32.to_le_bytes());
    buf[88..96].copy_from_slice(&u64::MAX.to_le_bytes());

    let mut offsets: Vec<u64> = Vec::new();
    let plane_bytes = (width as usize) * (height as usize) * 2;
    let strip_bytes = (width as usize) * 2 * 2; // 2 rows per strip

    // Add a REF_LSM0 frame first to verify non-REF acquisition frames are selected
    {
        let ref_uid = format!("REF_LSM0_{}_0", ch_uuids[0]);
        let u3_off = buf.len() as u64;
        offsets.push(u3_off);
        let mut p3 = Vec::new();
        p3.extend_from_slice(&0u32.to_le_bytes());
        p3.extend_from_slice(&(plane_bytes as u32).to_le_bytes());
        p3.extend_from_slice(&(ref_uid.len() as u32).to_le_bytes());
        p3.extend_from_slice(ref_uid.as_bytes());
        buf.extend_from_slice(&(p3.len() as u32).to_le_bytes());
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&p3);

        let u4_off = buf.len() as u64;
        offsets.push(u4_off);
        buf.extend_from_slice(&(plane_bytes as u32).to_le_bytes());
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend(vec![0xAAu8; plane_bytes]);
    }

    // Write acquisition Z-stack strips
    for z in 0..z_slices {
        // Type 1 frameProperties XML
        let fp_xml = format!(
            "<?xml version=\"1.0\" encoding=\"ASCII\"?>\
             <lsmframe:frameProperties id=\"z{:03}_0_1\">\
             <commonframe:imageDefinition>\
             <base:width>{width}</base:width>\
             <base:height>{height}</base:height>\
             <base:depth>2</base:depth>\
             <base:bitCounts>12</base:bitCounts>\
             </commonframe:imageDefinition>\
             </lsmframe:frameProperties>",
            z + 1
        );
        let fp_off = buf.len() as u64;
        offsets.push(fp_off);
        buf.extend_from_slice(&(fp_xml.len() as u32).to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(fp_xml.as_bytes());

        for (c, &cid) in ch_uuids.iter().enumerate() {
            let mut raw = Vec::with_capacity(plane_bytes);
            for p in 0..(width as usize * height as usize) {
                raw.extend_from_slice(&pixel_fn(c, z, p).to_le_bytes());
            }
            let mut chunk_idx = 0usize;
            let mut byte_off = 0usize;
            while byte_off < plane_bytes {
                let len = strip_bytes.min(plane_bytes - byte_off);
                let uid = format!("z{:03}_0_1_{cid}_{chunk_idx}", z + 1);
                let u3_off = buf.len() as u64;
                offsets.push(u3_off);
                let mut p3 = Vec::new();
                p3.extend_from_slice(&(byte_off as u32).to_le_bytes());
                p3.extend_from_slice(&(len as u32).to_le_bytes());
                p3.extend_from_slice(&(uid.len() as u32).to_le_bytes());
                p3.extend_from_slice(uid.as_bytes());
                buf.extend_from_slice(&(p3.len() as u32).to_le_bytes());
                buf.extend_from_slice(&3u32.to_le_bytes());
                buf.extend_from_slice(&p3);

                let u4_off = buf.len() as u64;
                offsets.push(u4_off);
                buf.extend_from_slice(&(len as u32).to_le_bytes());
                buf.extend_from_slice(&4u32.to_le_bytes());
                buf.extend_from_slice(&raw[byte_off..byte_off + len]);

                byte_off += len;
                chunk_idx += 1;
            }
        }
    }

    // Type 0 imageProperties XML
    let mut ch_xml = String::new();
    for (i, &cid) in ch_uuids.iter().enumerate() {
        ch_xml.push_str(&format!(
            "<commonphase:channel id=\"{cid}\" order=\"{}\">\
             <commonphase:name>CH{}</commonphase:name>\
             <lsmimage:dyeName>Dye{}</lsmimage:dyeName>\
             <commonphase:length><commonparam:x>0.25</commonparam:x><commonparam:y>0.25</commonparam:y><commonparam:z>0.85</commonparam:z></commonphase:length>\
             <commonphase:pixelUnit><commonphase:x>MICRO_METER</commonphase:x><commonphase:y>MICRO_METER</commonphase:y><commonphase:z>MICRO_METER</commonphase:z></commonphase:pixelUnit>\
             </commonphase:channel>",
            i + 1,
            i + 1,
            i + 1
        ));
    }
    let img_xml = format!(
        "<?xml version=\"1.0\" encoding=\"ASCII\"?>\
         <lsmimage:imageProperties>\
         <commonimage:system><base:systemName>FV4000</base:systemName></commonimage:system>\
         <commonparam:axis xsi:type=\"commonparam:ZAxisParam\" enable=\"true\">\
         <commonparam:axis>ZSTACK</commonparam:axis><commonparam:step>0.85</commonparam:step>\
         </commonparam:axis>\
         {ch_xml}\
         </lsmimage:imageProperties>"
    );
    let t0_off = buf.len() as u64;
    offsets.push(t0_off);
    buf.extend_from_slice(&(img_xml.len() as u32).to_le_bytes());
    buf.extend_from_slice(&0u32.to_le_bytes());
    buf.extend_from_slice(img_xml.as_bytes());

    // Trailing 0xFFFFFFFF index table
    let index_pos = buf.len() as u64;
    buf.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    for &o in &offsets {
        buf.extend_from_slice(&o.to_le_bytes());
    }
    let total_size = buf.len() as u64;
    buf[32..40].copy_from_slice(&total_size.to_le_bytes());
    buf[40..48].copy_from_slice(&index_pos.to_le_bytes());
    buf[48..56].copy_from_slice(&(offsets.len() as u64).to_le_bytes());
    buf
}

#[test]
fn test_olympus_oir_fluoview_v2_synthetic_and_optional_real() {
    let uuids = [
        "11111111-aaaa-bbbb-cccc-000000000001",
        "22222222-aaaa-bbbb-cccc-000000000002",
    ];
    let oir_bytes = build_synthetic_fluoview_v2_oir(8, 6, 2, &uuids, |c, z, p| {
        ((c * 1000 + z * 200 + p * 7) & 0x0FFF) as u16
    });
    assert_eq!(
        sniff_format(&oir_bytes, Some("fv4000.oir")).format,
        DetectedFormat::OlympusOir
    );
    let dec = decode_bytes(&oir_bytes, Some("fv4000.oir")).expect("decode FluoView v2 OIR");
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_z, dec.size_c),
        (8, 6, 2, 2)
    );
    assert_eq!(dec.source_pixel_type, PixelType::U12);
    assert_eq!(dec.effective_bit_depth, 12);
    assert!((dec.calibration.size_x.unwrap() - 0.25).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 0.85).abs() < 1e-9);
    assert_eq!(dec.channels[0].fluorophore.as_deref(), Some("Dye1"));
    assert_eq!(dec.channels[1].fluorophore.as_deref(), Some("Dye2"));
    assert_eq!(dec.planes.len(), 4);
    for plane in &dec.planes {
        let PixelBuffer::U16(ref px) = plane.pixels else {
            panic!("expected u16");
        };
        for (p, &val) in px.iter().enumerate() {
            let expected = ((plane.c * 1000 + plane.z * 200 + p * 7) & 0x0FFF) as u16;
            assert_eq!(val, expected);
        }
    }

    // Optional real FluoView OIR verification via environment variable
    if let Ok(oir_dir) = std::env::var("PIXELOLOGY_TEST_OIR_DIR") {
        let dir = PathBuf::from(oir_dir);
        let fibre = dir.join("Fibre_0001.oir");
        if fibre.is_file() {
            let dec = decode_path(&fibre).expect("decode real Fibre_0001.oir");
            assert_eq!(dec.format, DetectedFormat::OlympusOir);
            assert_eq!(
                (dec.size_x, dec.size_y, dec.size_c, dec.size_z),
                (2048, 2048, 2, 1)
            );
            assert_eq!(dec.planes.len(), 2);
            assert!((dec.calibration.size_x.unwrap() - 0.011113744088022).abs() < 1e-9);
            assert_eq!(dec.channels[0].fluorophore.as_deref(), Some("DAPI"));
            assert_eq!(
                dec.channels[1].fluorophore.as_deref(),
                Some("Alexa Fluor 568")
            );
            let PixelBuffer::U16(ref ch0) = dec.planes[0].pixels else {
                panic!("expected u16 plane");
            };
            let max_v = ch0.iter().copied().max().unwrap_or(0);
            assert_eq!(max_v, 1654);
        }
        let poussiere = dir.join("poussiere-test.oir");
        if poussiere.is_file() {
            let dec = decode_path(&poussiere).expect("decode real poussiere-test.oir");
            assert_eq!(dec.format, DetectedFormat::OlympusOir);
            assert_eq!(
                (dec.size_x, dec.size_y, dec.size_c, dec.size_z),
                (1024, 1024, 4, 28)
            );
            assert_eq!(dec.planes.len(), 112);
            assert!((dec.calibration.size_x.unwrap() - 0.232764258203085).abs() < 1e-9);
            assert!((dec.calibration.size_z.unwrap() - 0.87).abs() < 1e-9);
            assert_eq!(dec.channels[0].fluorophore.as_deref(), Some("DAPI"));
            assert_eq!(
                dec.channels[1].fluorophore.as_deref(),
                Some("Alexa Fluor 488")
            );
        }
    }
}

// ============================================================================
// 3. Visium CytAssist (MTX + CSV + JSON) & SpatialData Zarr Tests
// ============================================================================

#[test]
fn test_visium_cytassist_mtx_and_spatialdata_zarr() {
    let dir = unique_temp_dir("visium_cytassist");
    let spatial = dir.join("spatial");
    let mtx_dir = dir.join("filtered_feature_bc_matrix");
    std::fs::create_dir_all(&spatial).unwrap();
    std::fs::create_dir_all(&mtx_dir).unwrap();

    // Space Ranger 2 headered tissue_positions.csv
    std::fs::write(
        spatial.join("tissue_positions.csv"),
        "barcode,in_tissue,array_row,array_col,pxl_row_in_fullres,pxl_col_in_fullres\n\
         AAAC-1,1,10,20,100.5,200.25\n\
         AAAT-1,1,11,21,110.5,210.75\n\
         AAAG-1,0,12,22,120.0,220.0\n",
    )
    .unwrap();
    std::fs::write(
        spatial.join("scalefactors_json.json"),
        r#"{"spot_diameter_fullres": 89.4, "tissue_hires_scalef": 0.082, "tissue_lowres_scalef": 0.025}"#,
    )
    .unwrap();

    // Matrix Market (3 genes x 3 spots, raw UMI counts)
    let mtx =
        "%%MatrixMarket matrix coordinate integer general\n3 3 4\n1 1 5\n2 1 12\n2 2 7\n3 3 19\n";
    std::fs::write(mtx_dir.join("matrix.mtx.gz"), gzip_bytes(mtx.as_bytes())).unwrap();
    std::fs::write(
        mtx_dir.join("barcodes.tsv.gz"),
        gzip_bytes(b"AAAC-1\nAAAT-1\nAAAG-1\n"),
    )
    .unwrap();
    std::fs::write(
        mtx_dir.join("features.tsv.gz"),
        gzip_bytes(
            b"ENSG0001\tEPCAM\tGene Expression\nENSG0002\tCD3E\tGene Expression\nENSG0003\tMKI67\tGene Expression\n",
        ),
    )
    .unwrap();

    assert_eq!(
        sniff_path(&dir).unwrap().format,
        DetectedFormat::VisiumCytAssist
    );
    let ds = load_visium_cytassist_path(&dir).expect("load Visium CytAssist");
    assert_eq!(ds.modality, SpatialModality::VisiumCytAssist);
    assert_eq!((ds.n_obs, ds.n_vars), (3, 3));
    assert!(ds.raw_counts.as_ref().unwrap().is_raw_counts);
    assert!(
        (ds.scale_factors
            .as_ref()
            .unwrap()
            .spot_diameter_fullres
            .unwrap()
            - 89.4)
            .abs()
            < 1e-9
    );
    assert!((ds.spots[0].x - 200.25).abs() < 1e-9);
    assert!((ds.spots[0].y - 100.5).abs() < 1e-9);

    let cd3e = query_gene_expression(&ds, "CD3E", Some("raw")).expect("query CD3E");
    assert_eq!(cd3e.values, vec![12.0, 7.0, 0.0]);
    assert!(cd3e.is_raw_counts);
    assert_eq!(cd3e.nonzero_count, 2);

    let _ = std::fs::remove_dir_all(&dir);

    // SpatialData Zarr store in MemoryStore (WASM-compatible path) + FilesystemStore
    use zarrs::array::{data_type, ArrayBuilder};
    use zarrs::group::GroupBuilder;
    use zarrs_storage::store::MemoryStore;

    let store = Arc::new(MemoryStore::new());
    let mut root_attrs = serde_json::Map::new();
    root_attrs.insert(
        "spatialdata_attrs".to_string(),
        serde_json::json!({"version": "0.1"}),
    );
    GroupBuilder::new()
        .attributes(root_attrs)
        .build(store.clone(), "/")
        .unwrap()
        .store_metadata()
        .unwrap();
    for g in [
        "/tables",
        "/tables/table",
        "/tables/table/obs",
        "/tables/table/var",
        "/tables/table/obsm",
        "/shapes",
        "/shapes/cell_circles",
    ] {
        GroupBuilder::new()
            .build(store.clone(), g)
            .unwrap()
            .store_metadata()
            .unwrap();
    }

    let x_arr = ArrayBuilder::new(vec![2, 3], vec![2, 3], data_type::float64(), 0.0f64)
        .build(store.clone(), "/tables/table/X")
        .unwrap();
    x_arr.store_metadata().unwrap();
    x_arr
        .store_chunk(&[0, 0], &[1.0f64, 4.0, 0.0, 0.0, 9.0, 2.0])
        .unwrap();

    let obs_arr = ArrayBuilder::new(vec![2], vec![2], data_type::string(), "")
        .build(store.clone(), "/tables/table/obs/_index")
        .unwrap();
    obs_arr.store_metadata().unwrap();
    obs_arr
        .store_chunk(&[0], &["cell_A".to_string(), "cell_B".to_string()])
        .unwrap();

    let var_arr = ArrayBuilder::new(vec![3], vec![3], data_type::string(), "")
        .build(store.clone(), "/tables/table/var/_index")
        .unwrap();
    var_arr.store_metadata().unwrap();
    var_arr
        .store_chunk(
            &[0],
            &["G1".to_string(), "G2".to_string(), "G3".to_string()],
        )
        .unwrap();

    let coords_arr = ArrayBuilder::new(vec![2, 2], vec![2, 2], data_type::float64(), 0.0f64)
        .build(store.clone(), "/tables/table/obsm/spatial")
        .unwrap();
    coords_arr.store_metadata().unwrap();
    coords_arr
        .store_chunk(&[0, 0], &[10.5f64, 20.5, 30.25, 40.75])
        .unwrap();

    let cent_arr = ArrayBuilder::new(vec![2, 2], vec![2, 2], data_type::float64(), 0.0f64)
        .build(store.clone(), "/shapes/cell_circles/centroids")
        .unwrap();
    cent_arr.store_metadata().unwrap();
    cent_arr
        .store_chunk(&[0, 0], &[10.5f64, 20.5, 30.25, 40.75])
        .unwrap();

    let rad_arr = ArrayBuilder::new(vec![2], vec![2], data_type::float64(), 0.0f64)
        .build(store.clone(), "/shapes/cell_circles/radius")
        .unwrap();
    rad_arr.store_metadata().unwrap();
    rad_arr.store_chunk(&[0], &[5.0f64, 6.5]).unwrap();

    let sd = load_spatialdata_zarr_store(store, "mem_sd.zarr", None, None)
        .expect("load SpatialData Zarr from MemoryStore");
    assert_eq!(sd.modality, SpatialModality::SpatialDataZarr);
    assert_eq!((sd.n_obs, sd.n_vars), (2, 3));
    assert_eq!(sd.polygons.len(), 2);
    assert_eq!(sd.polygons[1].radius, Some(6.5));
    let g2 = query_gene_expression(&sd, "G2", None).unwrap();
    assert_eq!(g2.values, vec![4.0, 9.0]);
    assert_eq!(g2.x, vec![10.5, 30.25]);
    assert_eq!(g2.y, vec![20.5, 40.75]);
}

// ============================================================================
// 4. Malformed / Adversarial Fuzz Tests (0 Panics, Clean CodecError)
// ============================================================================

#[test]
fn test_hdf5_nrrd_oir_malformed_and_fuzz_inputs() {
    // 4A: Truncated HDF5 at every prefix length 0..64
    let sample_hdr = b"\x89HDF\r\n\x1a\n\x02\x08\x08\x00\x00\x00\x00\x00\x00\x00\x00\x00\xff\xff\xff\xff\xff\xff\xff\xff\x40\x00\x00\x00\x00\x00\x00\x00\x30\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00\x00OHDR\x02\x00\x00";
    for len in 0..=sample_hdr.len() {
        let slice = &sample_hdr[..len];
        if let Ok(h5) = Hdf5File::open(slice) {
            let _ = h5.list_children("/");
            let _ = h5.read_dataset_raw("/a");
        }
        let _ = decode_bytes(slice, Some("trunc.ims"));
        let _ = decode_bytes(slice, Some("trunc.h5ad"));
    }

    // 4B: Cyclic v2 OHDR continuation pointing directly back to itself
    let mut cyclic = Vec::new();
    cyclic.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    cyclic.push(2); // superblock v2
    cyclic.push(8); // offset_size
    cyclic.push(8); // length_size
    cyclic.push(0); // flags
    cyclic.extend_from_slice(&0u64.to_le_bytes()); // base_addr
    cyclic.extend_from_slice(&u64::MAX.to_le_bytes()); // ext_addr
    cyclic.extend_from_slice(&256u64.to_le_bytes()); // eof
    let ohdr_addr = 48u64;
    cyclic.extend_from_slice(&ohdr_addr.to_le_bytes()); // root_group_addr
    cyclic.extend_from_slice(&0u32.to_le_bytes()); // checksum
    assert_eq!(cyclic.len(), 48);
    // OHDR at offset 48 containing a continuation message pointing to offset 48 + 32 = 80,
    // and OCHK at 80 containing a continuation pointing back to 80!
    let ochk_addr = 80u64;
    cyclic.extend_from_slice(b"OHDR");
    cyclic.push(2); // version
    cyclic.push(0); // flags (1-byte chunk0 size)
    cyclic.push(20); // chunk0 size = 4 + 16
                     // Message 0x10 (continuation), size 16, flags 0
    cyclic.push(0x10);
    cyclic.extend_from_slice(&16u16.to_le_bytes());
    cyclic.push(0);
    cyclic.extend_from_slice(&ochk_addr.to_le_bytes());
    cyclic.extend_from_slice(&28u64.to_le_bytes()); // OCHK total len = 4 + 20 + 4
    cyclic.extend_from_slice(&0u32.to_le_bytes()); // checksum
    while cyclic.len() < 80 {
        cyclic.push(0);
    }
    // OCHK at 80 pointing back to 80
    cyclic.extend_from_slice(b"OCHK");
    cyclic.push(0x10);
    cyclic.extend_from_slice(&16u16.to_le_bytes());
    cyclic.push(0);
    cyclic.extend_from_slice(&ochk_addr.to_le_bytes());
    cyclic.extend_from_slice(&28u64.to_le_bytes());
    cyclic.extend_from_slice(&0u32.to_le_bytes());

    assert!(is_hdf5_magic(&cyclic));
    let h5 = Hdf5File::open(&cyclic).expect("superblock parses");
    // Must terminate immediately without infinite loop or panic
    let children = h5.list_children("/").expect("cycle safely ignored");
    assert!(children.is_empty());

    // 4C: Cyclic hard link (root links "loop" -> root_group_addr)
    let mut link_cycle = Vec::new();
    link_cycle.extend_from_slice(b"\x89HDF\r\n\x1a\n");
    link_cycle.extend_from_slice(&[2, 8, 8, 0]);
    link_cycle.extend_from_slice(&0u64.to_le_bytes());
    link_cycle.extend_from_slice(&u64::MAX.to_le_bytes());
    link_cycle.extend_from_slice(&256u64.to_le_bytes());
    link_cycle.extend_from_slice(&48u64.to_le_bytes());
    link_cycle.extend_from_slice(&0u32.to_le_bytes());
    // OHDR at 48 with compact hard link "loop" -> 48
    let mut link_msg = Vec::new();
    link_msg.push(1); // version
    link_msg.push(0); // flags: 1-byte name len, hard link
    link_msg.push(4); // name len
    link_msg.extend_from_slice(b"loop");
    link_msg.extend_from_slice(&48u64.to_le_bytes());
    link_cycle.extend_from_slice(b"OHDR");
    link_cycle.push(2);
    link_cycle.push(0);
    link_cycle.push((4 + link_msg.len()) as u8);
    link_cycle.push(0x06); // MSG_LINK
    link_cycle.extend_from_slice(&(link_msg.len() as u16).to_le_bytes());
    link_cycle.push(0);
    link_cycle.extend_from_slice(&link_msg);
    link_cycle.extend_from_slice(&0u32.to_le_bytes());

    let h5_cyc = Hdf5File::open(&link_cycle).unwrap();
    let err = h5_cyc.list_children("/loop/loop");
    assert!(err.is_err(), "cyclic hard link must return CodecError");

    // 4D: Huge dimensions NRRD -> clean OutOfBounds (no OOM)
    let huge_nrrd = b"NRRD0005\ntype: double\ndimension: 3\nsizes: 100000 100000 100000\nendian: little\nencoding: raw\n\n\x00\x00\x00\x00";
    assert!(matches!(
        decode_nrrd(huge_nrrd, "huge.nrrd"),
        Err(CodecError::OutOfBounds)
    ));

    // 4E: Gzip bomb NRRD (compresses 2 MiB of zeros for a claimed 4-byte image -> rejected!)
    let bomb = gzip_bytes(&vec![0u8; 2 * 1024 * 1024]);
    let mut nrrd_bomb =
        b"NRRD0004\ntype: uint8\ndimension: 2\nsizes: 2 2\nencoding: gzip\n\n".to_vec();
    nrrd_bomb.extend_from_slice(&bomb);
    assert!(decode_nrrd(&nrrd_bomb, "bomb.nrrd").is_err());

    // 4F: Malformed FluoView v2 OIR with absurd offsets
    let mut bad_oir = vec![0u8; 128];
    bad_oir[0..16].copy_from_slice(b"OLYMPUSRAWFORMAT");
    bad_oir[72..80].copy_from_slice(b"FLUOVIEW");
    bad_oir[40..48].copy_from_slice(&100u64.to_le_bytes());
    bad_oir[48..56].copy_from_slice(&1_000_000u64.to_le_bytes());
    bad_oir[100..104].copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
    assert!(decode_bytes(&bad_oir, Some("bad.oir")).is_err());
}

#[test]
fn test_hdf5_v2_and_imaris_ims_self_contained() {
    // Build a minimal valid HDF5 v2 file with superblock v2, OHDR v2 groups & compact/contiguous
    // datasets, fixed-string attributes, and Imaris DataSet/DataSetInfo hierarchy so CI exercises
    // full HDF5 + Imaris + pyramid decoding without external fixtures.
    fn ohdr_v2(msgs: &[(u8, Vec<u8>)]) -> Vec<u8> {
        let mut body = Vec::new();
        for (mtype, payload) in msgs {
            body.push(*mtype);
            body.extend_from_slice(&(payload.len() as u16).to_le_bytes());
            body.push(0); // flags
            body.extend_from_slice(payload);
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"OHDR");
        out.push(2); // version
        out.push(1); // flags: 2-byte chunk0 size
        out.extend_from_slice(&(body.len() as u16).to_le_bytes());
        out.extend_from_slice(&body);
        out.extend_from_slice(&0u32.to_le_bytes()); // checksum placeholder
        out
    }

    fn link_msg(name: &str, addr: u64) -> (u8, Vec<u8>) {
        let mut m = Vec::new();
        m.push(1); // version
        m.push(0); // flags: 1-byte name len, hard link
        m.push(name.len() as u8);
        m.extend_from_slice(name.as_bytes());
        m.extend_from_slice(&addr.to_le_bytes());
        (0x06, m)
    }

    fn attr_str_msg(name: &str, val: &str) -> (u8, Vec<u8>) {
        // FixedString datatype (8 bytes header)
        let mut dt = Vec::new();
        dt.push((1 << 4) | 3); // ver 1, class 3 (string)
        dt.extend_from_slice(&[0x01, 0x00, 0x00]); // null-pad, ASCII
        dt.extend_from_slice(&(val.len() as u32).to_le_bytes());
        // Scalar dataspace v2 (4 bytes)
        let ds = vec![2u8, 0, 0, 0];
        let mut m = Vec::new();
        m.push(3); // version 3
        m.push(0); // flags
        m.extend_from_slice(&(name.len() as u16).to_le_bytes());
        m.extend_from_slice(&(dt.len() as u16).to_le_bytes());
        m.extend_from_slice(&(ds.len() as u16).to_le_bytes());
        m.push(0); // ASCII name
        m.extend_from_slice(name.as_bytes());
        m.extend_from_slice(&dt);
        m.extend_from_slice(&ds);
        m.extend_from_slice(val.as_bytes());
        (0x0C, m)
    }

    fn dataset_u16_3d_ohdr(z: u64, y: u64, x: u64, data_addr: u64, data_bytes: u64) -> Vec<u8> {
        // Dataspace v2
        let mut ds = vec![2u8, 3, 0, 1];
        ds.extend_from_slice(&z.to_le_bytes());
        ds.extend_from_slice(&y.to_le_bytes());
        ds.extend_from_slice(&x.to_le_bytes());
        // Datatype u16 LE (class 0, ver 1)
        let mut dt = vec![(1 << 4), 0, 0, 0];
        dt.extend_from_slice(&2u32.to_le_bytes());
        dt.extend_from_slice(&0u16.to_le_bytes()); // bit_offset
        dt.extend_from_slice(&16u16.to_le_bytes()); // bit_precision
                                                    // Contiguous layout v3
        let mut layout = vec![3u8, 1];
        layout.extend_from_slice(&data_addr.to_le_bytes());
        layout.extend_from_slice(&data_bytes.to_le_bytes());
        ohdr_v2(&[(0x01, ds), (0x03, dt), (0x08, layout)])
    }

    let mut file = vec![0u8; 48];
    let pixels_l0: Vec<u16> = (0..32u16).map(|i| i * 100 + 5).collect(); // (2, 4, 4)
    let pixels_l1: Vec<u16> = vec![10, 20, 30, 40]; // (1, 2, 2)

    let l0_data_addr = file.len() as u64;
    for &v in &pixels_l0 {
        file.extend_from_slice(&v.to_le_bytes());
    }
    let l1_data_addr = file.len() as u64;
    for &v in &pixels_l1 {
        file.extend_from_slice(&v.to_le_bytes());
    }

    let ds_l0_addr = file.len() as u64;
    file.extend_from_slice(&dataset_u16_3d_ohdr(2, 4, 4, l0_data_addr, 64));
    let ds_l1_addr = file.len() as u64;
    file.extend_from_slice(&dataset_u16_3d_ohdr(1, 2, 2, l1_data_addr, 8));

    let ch0_l0_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("Data", ds_l0_addr)]));
    let tp0_l0_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("Channel 0", ch0_l0_addr)]));
    let rl0_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("TimePoint 0", tp0_l0_addr)]));

    let ch0_l1_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("Data", ds_l1_addr)]));
    let tp0_l1_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("Channel 0", ch0_l1_addr)]));
    let rl1_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[link_msg("TimePoint 0", tp0_l1_addr)]));

    let dataset_grp_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[
        link_msg("ResolutionLevel 0", rl0_addr),
        link_msg("ResolutionLevel 1", rl1_addr),
    ]));

    let info_img_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[
        attr_str_msg("X", "4"),
        attr_str_msg("Y", "4"),
        attr_str_msg("Z", "2"),
        attr_str_msg("ExtMin0", "0.0"),
        attr_str_msg("ExtMax0", "2.0"),
        attr_str_msg("ExtMin1", "0.0"),
        attr_str_msg("ExtMax1", "2.0"),
        attr_str_msg("ExtMin2", "0.0"),
        attr_str_msg("ExtMax2", "4.0"),
        attr_str_msg("Unit", "um"),
    ]));
    let info_ch0_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[
        attr_str_msg("Name", "Nuclei"),
        attr_str_msg("Color", "0.0 0.5 1.0"),
        attr_str_msg("LSMEmissionWavelength", "455"),
    ]));
    let info_grp_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[
        link_msg("Image", info_img_addr),
        link_msg("Channel 0", info_ch0_addr),
    ]));

    let root_addr = file.len() as u64;
    file.extend_from_slice(&ohdr_v2(&[
        link_msg("DataSet", dataset_grp_addr),
        link_msg("DataSetInfo", info_grp_addr),
        attr_str_msg("ImarisDataSet", "ImarisDataSet"),
    ]));

    // Populate superblock v2 at byte 0..48
    let eof = file.len() as u64;
    file[0..8].copy_from_slice(b"\x89HDF\r\n\x1a\n");
    file[8] = 2;
    file[9] = 8;
    file[10] = 8;
    file[11] = 0;
    file[12..20].copy_from_slice(&0u64.to_le_bytes());
    file[20..28].copy_from_slice(&u64::MAX.to_le_bytes());
    file[28..36].copy_from_slice(&eof.to_le_bytes());
    file[36..44].copy_from_slice(&root_addr.to_le_bytes());

    let h5 = Hdf5File::open(&file).expect("open self-contained HDF5 v2");
    assert_eq!(h5.superblock_version(), 2);
    assert_eq!(
        h5.read_attr_string("/DataSetInfo/Channel 0", "Name")
            .unwrap()
            .as_deref(),
        Some("Nuclei")
    );
    let (shape, u16_vals) = h5
        .read_dataset_u16("/DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data")
        .unwrap();
    assert_eq!(shape, vec![2, 4, 4]);
    assert_eq!(u16_vals, pixels_l0);

    assert_eq!(
        sniff_format(&file, Some("mini.ims")).format,
        DetectedFormat::ImarisIms
    );
    let dec = decode_bytes(&file, Some("mini.ims")).expect("decode self-contained .ims");
    assert_eq!(
        (dec.size_x, dec.size_y, dec.size_z, dec.size_c),
        (4, 4, 2, 1)
    );
    assert!((dec.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);
    assert!((dec.calibration.size_z.unwrap() - 2.0).abs() < 1e-9);
    assert_eq!(dec.channels[0].name, "Nuclei");
    assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#0080FF"));
    assert_eq!(dec.pyramid_levels.len(), 2);

    let levels = inspect_pyramid_levels_bytes(&file, Some("mini.ims")).unwrap();
    assert_eq!(levels.len(), 2);
    let tile = read_pyramid_tile_bytes(&file, Some("mini.ims"), 1, 0, 0, 2).unwrap();
    assert_eq!(tile.pixels, PixelBuffer::U16(pixels_l1));
}

// ============================================================================
// 5. Python Oracle Exact Parity Suite (via `PIXELOLOGY_ORACLE_DIR`)
// ============================================================================

#[test]
fn test_python_oracle_exact_parity_if_present() {
    let Ok(oracle_dir_str) = std::env::var("PIXELOLOGY_ORACLE_DIR") else {
        return;
    };
    let dir = PathBuf::from(oracle_dir_str);

    // 5A: HDF5 superblock v0/v1/v2/v3, dense links, dense attrs, deflate+shuffle+fletcher32,
    //     FAHD/EAHD/BTHD/v1-TREE chunks, fixed & vlen strings (GCOL), all numeric dtypes
    for fname in ["hdf5_earliest.h5", "hdf5_latest.h5"] {
        let p = dir.join(fname);
        if !p.is_file() {
            continue;
        }
        let bytes = std::fs::read(&p).unwrap();
        let h5 = Hdf5File::open(&bytes).unwrap_or_else(|e| panic!("open {fname}: {e}"));

        // Dense group with 120 children
        let dense_children = h5.list_children("/dense_group").unwrap();
        assert_eq!(dense_children.len(), 120, "{fname} dense_group child count");

        // Dense attributes (24 attributes on /dense_attrs)
        let attrs = h5.list_attrs("/dense_attrs").unwrap();
        assert_eq!(attrs.len(), 24, "{fname} dense_attrs count");
        assert_eq!(
            h5.read_attr_string("/dense_attrs", "attr_017")
                .unwrap()
                .as_deref(),
            Some("value_017")
        );

        // Numeric datasets exact parity against raw .bin oracles
        for ds_name in [
            "contiguous_f64",
            "chunked_deflate_shuffle_fletcher_u16",
            "resizable_1d_ea_i32",
            "resizable_2d_bt2_f32",
            "float16_ds",
            "big_endian_i16",
        ] {
            let expected_raw =
                std::fs::read(dir.join(format!("oracle_{ds_name}.f64.bin"))).unwrap();
            let expected: Vec<f64> = expected_raw
                .chunks_exact(8)
                .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let (_shape, actual) = h5
                .read_dataset_f64(&format!("/{ds_name}"))
                .unwrap_or_else(|e| panic!("{fname}/{ds_name}: {e}"));
            assert_eq!(actual.len(), expected.len(), "{fname}/{ds_name} len");
            let max_abs_diff = actual
                .iter()
                .zip(expected.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f64, f64::max);
            assert_eq!(
                max_abs_diff, 0.0,
                "{fname}/{ds_name} max_abs_diff={max_abs_diff}"
            );
        }

        // Fixed & variable-length strings (GCOL)
        let vlen_strs = h5.read_dataset_strings("/vlen_strings").unwrap();
        assert_eq!(
            vlen_strs,
            vec!["BRCA1", "TP53", "EPCAM_long_gene_symbol_001", "", "MKI67"]
        );
        let fixed_strs = h5.read_dataset_strings("/fixed_strings").unwrap();
        assert_eq!(fixed_strs, vec!["spot_0", "spot_1", "spot_2"]);
    }

    // 5B: Real h5py-generated Imaris `.ims` (3 pyramid levels, chunked+deflate+shuffle, char-array attrs)
    let ims_path = dir.join("synthetic_imaris.ims");
    if ims_path.is_file() {
        let ims_bytes = std::fs::read(&ims_path).unwrap();
        assert_eq!(
            sniff_format(&ims_bytes, Some("synthetic_imaris.ims")).format,
            DetectedFormat::ImarisIms
        );
        let dec = decode_bytes(&ims_bytes, Some("synthetic_imaris.ims")).expect("decode .ims");
        assert_eq!(dec.format, DetectedFormat::ImarisIms);
        assert_eq!(
            (dec.size_x, dec.size_y, dec.size_z, dec.size_c, dec.size_t),
            (32, 24, 4, 2, 1)
        );
        assert!((dec.calibration.size_x.unwrap() - 0.5).abs() < 1e-9);
        assert!((dec.calibration.size_y.unwrap() - 0.5).abs() < 1e-9);
        assert!((dec.calibration.size_z.unwrap() - 1.5).abs() < 1e-9);
        assert_eq!(dec.channels[0].name, "DAPI");
        assert_eq!(dec.channels[0].color_hex.as_deref(), Some("#0000FF"));
        assert_eq!(dec.channels[0].emission_nm, Some(461.0));
        assert_eq!(dec.channels[1].name, "GFP");
        assert_eq!(dec.channels[1].color_hex.as_deref(), Some("#00FF00"));

        // Exact pixel parity against Python ground truth
        let expected_c0_raw = std::fs::read(dir.join("oracle_ims_l0_c0.u16.bin")).unwrap();
        let expected_c0: Vec<u16> = expected_c0_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let mut actual_c0 = Vec::new();
        for z in 0..4 {
            let p = dec
                .planes
                .iter()
                .find(|p| p.c == 0 && p.z == z && p.t == 0)
                .unwrap();
            let PixelBuffer::U16(ref px) = p.pixels else {
                panic!("expected u16");
            };
            actual_c0.extend_from_slice(px);
        }
        assert_eq!(actual_c0, expected_c0);

        // Multi-resolution pyramid inspection & lazy tile streaming (bytes & path)
        let levels =
            inspect_pyramid_levels_bytes(&ims_bytes, Some("synthetic_imaris.ims")).unwrap();
        assert_eq!(levels.len(), 3);
        assert_eq!((levels[0].width, levels[0].height), (32, 24));
        assert_eq!((levels[1].width, levels[1].height), (16, 12));
        assert_eq!((levels[2].width, levels[2].height), (8, 6));
        let levels_p = inspect_pyramid_levels_path(&ims_path).unwrap();
        assert_eq!(levels_p, levels);

        let tile_l1 =
            read_pyramid_tile_bytes(&ims_bytes, Some("synthetic_imaris.ims"), 1, 1, 0, 8).unwrap();
        assert_eq!((tile_l1.width, tile_l1.height), (8, 8));
        let tile_l1_path = read_pyramid_tile_path(&ims_path, 1, 1, 0, 8).unwrap();
        assert_eq!(tile_l1.pixels, tile_l1_path.pixels);
        let expected_l1_raw = std::fs::read(dir.join("oracle_ims_l1_c0_z0.u16.bin")).unwrap();
        let expected_l1: Vec<u16> = expected_l1_raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect();
        let PixelBuffer::U16(ref tile_px) = tile_l1.pixels else {
            panic!("expected u16 tile");
        };
        for row in 0..8 {
            for col in 0..8 {
                let got = tile_px[row * 8 + col];
                let exp = expected_l1[row * 16 + (8 + col)];
                assert_eq!(got, exp, "ims L1 tile mismatch at ({row},{col})");
            }
        }
    }

    // 5C: Real AnnData `.h5ad` (CSR X, CSC layer, dense layer, raw/X, categorical obs, spatial coords, hires image)
    let h5ad_path = dir.join("synthetic_spatial.h5ad");
    if h5ad_path.is_file() {
        let h5ad_bytes = std::fs::read(&h5ad_path).unwrap();
        assert_eq!(
            sniff_format(&h5ad_bytes, Some("synthetic_spatial.h5ad")).format,
            DetectedFormat::AnnDataH5ad
        );
        let ad = load_h5ad_bytes(&h5ad_bytes, "synthetic_spatial.h5ad").expect("load .h5ad");
        assert_eq!((ad.n_obs, ad.n_vars), (5, 4));
        assert_eq!(
            ad.primary_matrix.as_ref().unwrap().storage,
            MatrixStorageKind::Csr
        );
        assert_eq!(
            ad.layers.get("csc_counts").unwrap().storage,
            MatrixStorageKind::Csc
        );
        assert_eq!(
            ad.layers.get("log1p").unwrap().storage,
            MatrixStorageKind::Dense
        );
        assert!(!ad.layers.get("log1p").unwrap().is_raw_counts);
        assert!(ad.raw_counts.as_ref().unwrap().is_raw_counts);

        let expected_x: Vec<f64> = std::fs::read(dir.join("oracle_h5ad_X.f64.bin"))
            .unwrap()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for g_idx in 0..4 {
            let gene = &ad.var_names[g_idx];
            let gv = query_gene_expression(&ad, gene, Some("X")).unwrap();
            for o in 0..5 {
                let exp = expected_x[o * 4 + g_idx];
                assert_eq!((gv.values[o] - exp).abs(), 0.0);
            }
            let gv_csc = query_gene_expression(&ad, gene, Some("csc_counts")).unwrap();
            for o in 0..5 {
                let exp = expected_x[o * 4 + g_idx];
                assert_eq!((gv_csc.values[o] - exp).abs(), 0.0);
            }
            let gv_log = query_gene_expression(&ad, gene, Some("log1p")).unwrap();
            for o in 0..5 {
                let exp = (1.0 + expected_x[o * 4 + g_idx]).ln();
                assert!((gv_log.values[o] - exp).abs() < 1e-12);
            }
        }
        assert_eq!(
            ad.obs_columns.get("cell_type").unwrap(),
            &vec!["T_cell", "Tumor", "T_cell", "Macrophage", "Tumor"]
        );
        // Embedded tissue hires image via decode_bytes
        let img = decode_bytes(&h5ad_bytes, Some("synthetic_spatial.h5ad"))
            .expect("decode h5ad hires image");
        assert_eq!((img.size_x, img.size_y), (12, 8));
        assert_eq!(img.planes[0].samples_per_pixel, 3);
    }

    // 5D: Real 10x Visium HDF5 matrix (`filtered_feature_bc_matrix.h5`)
    let vis_h5 = dir.join("filtered_feature_bc_matrix.h5");
    if vis_h5.is_file() {
        let bytes = std::fs::read(&vis_h5).unwrap();
        assert_eq!(
            sniff_format(&bytes, Some("filtered_feature_bc_matrix.h5")).format,
            DetectedFormat::VisiumCytAssist
        );
        let ds = load_10x_h5_bytes(&bytes, "visium.h5").expect("load 10x .h5");
        assert_eq!((ds.n_obs, ds.n_vars), (4, 3));
        assert!(ds.raw_counts.as_ref().unwrap().is_raw_counts);
        let expected: Vec<f64> = std::fs::read(dir.join("oracle_10x_dense.f64.bin"))
            .unwrap()
            .chunks_exact(8)
            .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
            .collect();
        for g in 0..3 {
            let gv = query_gene_expression(&ds, &ds.var_names[g], Some("raw")).unwrap();
            for s in 0..4 {
                assert_eq!((gv.values[s] - expected[s * 3 + g]).abs(), 0.0);
            }
        }
    }

    // 5E: SpatialData Zarr directory created by Python `zarr`
    let sd_zarr = dir.join("python_spatialdata.zarr");
    if sd_zarr.is_dir() {
        assert_eq!(
            sniff_path(&sd_zarr).unwrap().format,
            DetectedFormat::SpatialDataZarr
        );
        let sd = load_spatialdata_zarr_path(&sd_zarr).expect("load python SpatialData zarr");
        assert_eq!((sd.n_obs, sd.n_vars), (3, 2));
        let gv = query_gene_expression(&sd, "MYC", None).unwrap();
        assert_eq!(gv.values, vec![3.0, 0.0, 11.0]);
    }
}
