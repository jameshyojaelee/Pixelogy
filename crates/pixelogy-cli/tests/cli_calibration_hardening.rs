//! HPC CLI regression tests for uncalibrated `colony`/`spheroid`/`objects3d` refusal
//! and WSI pyramid downsampling guard across V2 commands.

use pixelogy_cli::batch::estimate_item_bytes_for_mode;
use pixelogy_cli::exit_codes::{EXIT_FORMAT_OR_IO, EXIT_OK, EXIT_USAGE_OR_SCHEMA};
use pixelogy_cli::quantify::QuantMode;
use pixelogy_codecs::encode_tiff_u16;
use pixelogy_codecs::tiff_io::{
    encode_tiff_pages, TiffExtraTagValue, TiffWritePage, TAG_RESOLUTION_UNIT, TAG_X_RESOLUTION,
    TAG_Y_RESOLUTION,
};
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_cli_cal_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hpc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pixelogy-hpc")
}

#[test]
fn uncalibrated_spheroid_colony_and_objects3d_never_fabricate_physical_units() {
    let tmp = unique_temp_dir("uncal_cli");

    // 1. Uncalibrated 2D TIFF for spheroid & colony
    let w = 48usize;
    let h = 48usize;
    let mut plane = vec![400u16; w * h];
    for y in 0..h {
        for x in 0..w {
            let r2 = (x as f64 - 24.0).powi(2) + (y as f64 - 24.0).powi(2);
            if r2 <= 81.0 {
                plane[y * w + x] = 42_000;
            }
        }
    }
    let tif_2d = tmp.join("uncal_2d.tif");
    std::fs::write(
        &tif_2d,
        encode_tiff_u16(w as u32, h as u32, 1, &plane, None).unwrap(),
    )
    .unwrap();

    let sph = Command::new(hpc_bin())
        .args([
            "quantify",
            tif_2d.to_str().unwrap(),
            "--mode",
            "spheroid",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(sph.status.code(), Some(EXIT_OK));
    let sph_json: serde_json::Value = serde_json::from_slice(&sph.stdout).unwrap();
    assert!(sph_json["metrics"]["um_per_px"].is_null());
    assert_eq!(
        sph_json["metrics"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );
    assert!(
        sph_json["metrics"]["equivalent_diameter_um"].is_null(),
        "uncalibrated spheroid must not emit fabricated 1.0 um/px equivalent_diameter_um: {sph_json}"
    );
    assert!(sph_json["metrics"]["area_um2"].is_null());

    let col = Command::new(hpc_bin())
        .args([
            "quantify",
            tif_2d.to_str().unwrap(),
            "--mode",
            "colony",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(col.status.code(), Some(EXIT_OK));
    let col_json: serde_json::Value = serde_json::from_slice(&col.stdout).unwrap();
    assert_eq!(col_json["metrics"]["calibrated"].as_bool(), Some(false));
    assert_eq!(
        col_json["metrics"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );

    // 2. Uncalibrated 3D TIFF for `v2 objects3d`
    let mut pages = Vec::new();
    for z in 0..12usize {
        let mut sl = vec![20u16; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                let r2 =
                    (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2) + (z as f64 - 6.0).powi(2);
                if r2 <= 16.0 {
                    sl[y * 16 + x] = 35_000;
                }
            }
        }
        pages.push(TiffWritePage::from_u16(16, 16, 1, &sl, None).unwrap());
    }
    let tif_3d = tmp.join("uncal_3d.tif");
    std::fs::write(&tif_3d, encode_tiff_pages(&pages, false).unwrap()).unwrap();

    let obj = Command::new(hpc_bin())
        .args(["v2", "objects3d", tif_3d.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(obj.status.code(), Some(EXIT_OK));
    let obj_json: serde_json::Value = serde_json::from_slice(&obj.stdout).unwrap();
    assert_eq!(obj_json["result"]["calibrated"].as_bool(), Some(false));
    assert!(obj_json["result"]["voxel_size_um"].is_null());
    assert_eq!(
        obj_json["result"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );
    assert!(obj_json["result"]["objects"][0]["volume_um3"].is_null());
    assert!(obj_json["result"]["objects"][0]["surface_area_um2"].is_null());
    assert!(
        obj_json["result"]["objects"][0]["sphericity"]
            .as_f64()
            .unwrap()
            > 0.7
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn v2_commands_refuse_heavily_downsampled_svs_wsi_fallback() {
    let tmp = unique_temp_dir("wsi_v2_guard");

    // Build a synthetic tiled Aperio SVS where Level 0 (20000x20000x3 = 1.2 GB > 512 MiB) exceeds
    // MAX_DECODED_IMAGE_BYTES and forces downsampled fallback to tiled Level 1 (64x64x3, 312.5x).
    let base_page = TiffWritePage {
        width: 20_000,
        height: 20_000,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: 7, // JPEG tag so tiny dummy tile payload writes in 3 bytes
        predictor: 1,
        description: Some("Aperio Image Library v12.0|MPP = 0.50|AppMag = 20".to_string()),
        raw_strip_data: Vec::new(),
        tile_size: Some((20_000, 20_000)),
        tiles: Some(vec![vec![0xFF, 0xD8, 0xFF, 0xD9]]),
        extra_tags: std::collections::BTreeMap::new(),
        sub_ifds: Vec::new(),
    };
    let overview = TiffWritePage {
        width: 64,
        height: 64,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: 1,
        predictor: 1,
        description: None,
        raw_strip_data: Vec::new(),
        tile_size: Some((32, 32)),
        tiles: Some(vec![vec![180u8; 32 * 32 * 3]; 4]),
        extra_tags: std::collections::BTreeMap::new(),
        sub_ifds: Vec::new(),
    };

    let svs_path = tmp.join("slide.svs");
    std::fs::write(
        &svs_path,
        encode_tiff_pages(&[base_page, overview], false).unwrap(),
    )
    .unwrap();

    let ihc = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            svs_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ihc.status.code(), Some(EXIT_USAGE_OR_SCHEMA));
    let stderr_or_stdout = format!(
        "{}{}",
        String::from_utf8_lossy(&ihc.stdout),
        String::from_utf8_lossy(&ihc.stderr)
    );
    assert!(
        stderr_or_stdout.contains("WSI_DOWNSAMPLE_REFUSED"),
        "expected WSI_DOWNSAMPLE_REFUSED, got: {stderr_or_stdout}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn objects3d_missing_z_preserves_lateral_scale_without_fabricating_physical_fields() {
    let tmp = unique_temp_dir("objects3d_missing_z_lat");
    // 40x40x32 volume with lateral dx_um = 0.125 um/px (80,000 px/cm) and NO Z spacing.
    // Depth * dx_um = 32 * 0.125 = 4.0 um >= 3.0 * h_maxima_h_um (3.0 um).
    // Two slightly overlapping lobes (radii 8 and 4) form one irregular nucleus; at
    // physical-scale H-maxima (8 vx), they stay merged as 1 object while all physical
    // output fields remain strictly nullified (`calibrated: false`).
    let (w, h, d) = (40usize, 40usize, 32usize);
    let mut pages = Vec::with_capacity(d);
    for z in 0..d {
        let mut sl = vec![20u16; w * h];
        for y in 0..h {
            for x in 0..w {
                let r1 = (x as f64 - 18.0).powi(2)
                    + (y as f64 - 20.0).powi(2)
                    + (z as f64 - 16.0).powi(2);
                let r2 = (x as f64 - 26.0).powi(2)
                    + (y as f64 - 20.0).powi(2)
                    + (z as f64 - 16.0).powi(2);
                if r1 <= 64.0 || r2 <= 20.25 {
                    sl[y * w + x] = 35_000;
                }
            }
        }
        let mut page = TiffWritePage::from_u16(w as u32, h as u32, 1, &sl, None).unwrap();
        let mut tags = BTreeMap::new();
        tags.insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(80_000, 1));
        tags.insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(80_000, 1));
        tags.insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm -> 0.125 um/px
        page.extra_tags = tags;
        pages.push(page);
    }
    let tif_path = tmp.join("missing_z_lat.tif");
    std::fs::write(&tif_path, encode_tiff_pages(&pages, false).unwrap()).unwrap();

    let out = Command::new(hpc_bin())
        .args(["v2", "objects3d", tif_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(out.status.code(), Some(EXIT_OK));
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(j["result"]["calibrated"].as_bool(), Some(false));
    assert_eq!(
        j["result"]["calibration_source"].as_str(),
        Some("uncalibrated_missing_z")
    );
    assert!(j["result"]["voxel_size_um"].is_null());
    assert_eq!(
        j["result"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );
    assert_eq!(j["result"]["object_count"].as_u64(), Some(1));
    let objs = j["result"]["objects"].as_array().unwrap();
    assert_eq!(objs.len(), 1);
    for key in [
        "volume_um3",
        "surface_area_um2",
        "equiv_diameter_um",
        "centroid_um",
        "principal_radii_um",
    ] {
        assert!(
            objs[0][key].is_null(),
            "expected {key} to be null for uncalibrated missing-Z 3D stack, got: {}",
            objs[0]
        );
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn wound_mode_mask_out_prefix_emits_valid_per_frame_mask_pngs() {
    let tmp = unique_temp_dir("wound_masks");
    let prefix = tmp.join("masks").join("wound_series");
    let out = Command::new(hpc_bin())
        .args([
            "quantify",
            "assays_colony_wound_v1",
            "--mode",
            "wound",
            "--mask-out-prefix",
            prefix.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let exp_w = j["summary"]["size_x"].as_u64().unwrap() as u32;
    let exp_h = j["summary"]["size_y"].as_u64().unwrap() as u32;
    let frame_files = j["mask_artifacts"]["frame_mask_png_files"]
        .as_array()
        .expect("frame_mask_png_files must be populated for --mode wound --mask-out-prefix");
    assert!(
        frame_files.len() >= 2,
        "expected >= 2 wound mask PNG files, got {}",
        frame_files.len()
    );
    for fval in frame_files {
        let fpath = PathBuf::from(fval.as_str().unwrap());
        let bytes = std::fs::read(&fpath).expect("mask PNG must exist on disk");
        assert!(bytes.len() > 32, "mask PNG must be non-empty");
        assert_eq!(&bytes[0..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&bytes[12..16], b"IHDR");
        let w = u32::from_be_bytes([bytes[16], bytes[17], bytes[18], bytes[19]]);
        let h = u32::from_be_bytes([bytes[20], bytes[21], bytes[22], bytes[23]]);
        assert_eq!((w, h), (exp_w, exp_h));
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn max_memory_mb_512_refuses_4k_u16_segment_with_exit_3() {
    let tmp = unique_temp_dir("mem_cap_4k");
    let tif_4k = tmp.join("perf_4k_u16.tif");
    let pixels = vec![100u16; 4096 * 4096];
    std::fs::write(
        &tif_4k,
        encode_tiff_u16(4096, 4096, 1, &pixels, None).unwrap(),
    )
    .unwrap();
    drop(pixels);

    let est = estimate_item_bytes_for_mode(tif_4k.to_str().unwrap(), QuantMode::Segment);
    assert!(
        est >= 990 * 1024 * 1024,
        "4096x4096 segment estimate ({est} bytes) should be ~992 MiB"
    );

    let out = Command::new(hpc_bin())
        .args([
            "--max-memory-mb",
            "512",
            "quantify",
            tif_4k.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        out.status.code(),
        Some(EXIT_FORMAT_OR_IO),
        "expected exit 3, stdout={}, stderr={}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let err = String::from_utf8_lossy(&out.stderr).to_lowercase();
    assert!(
        err.contains("exceed") && err.contains("memory"),
        "expected memory limit refusal message, got: {err}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
