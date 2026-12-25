//! Loop 6 HPC CLI regression tests for uncalibrated `colony`/`spheroid`/`objects3d` refusal (`P1-PX-1`)
//! and WSI pyramid downsampling guard across V2 commands (`P1-PX-2`).

use pixelogy_cli::exit_codes::{EXIT_OK, EXIT_USAGE_OR_SCHEMA};
use pixelogy_codecs::encode_tiff_u16;
use pixelogy_codecs::tiff_io::{encode_tiff_pages, TiffWritePage};
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_loop6_cli_{label}_{}_{}",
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
