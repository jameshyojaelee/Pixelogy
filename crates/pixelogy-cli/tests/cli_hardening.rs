//! Comprehensive CLI hardening regression tests covering calibration, masks, WSI guards, and RUO notices:
//! - P0-1: Brightfield pixel-stat inference (no filename substring suppression) & brightfield guard
//!   in `quantify --mode segment` / `--mode spatial`.
//! - P0-2: Unified `--um-per-px` CLI override, embedded calibration propagation across `quantify`,
//!   `batch`, and `v2`, strict refusal of fabricated `dz = dx` when `size_z` is absent, and
//!   `v2 objects3d --params <file.json>` preservation/override.
//! - P0-3: Intra-CLI mask interop (`quantify --mask-out-prefix` -> `v2 pathology --mask`), RGB
//!   overlay refusal, and automatic `create_dir_all(parent)` for `--mask-out-prefix` & `--save-model`.
//! - P0-4: WSI downsample guard for `.ndpi` & `.mrxs`, plus RUO notices on `quantify --mode histology`,
//!   `v2 register-slides`, and `v2 smart-wand`.
//! - P1: RGBA alpha saturation exclusion, 3D Z-stack warning in `segment` + `mid_z` overlay fix in
//!   `spatial`, `scan-manuscript` Nextflow symlinks/extensions/per-file error resilience/common
//!   ancestor paths, multi-page TIFF memory estimate & single-decode batch audit & global `--threads`,
//!   plant 16-bit & float32 `[0..1]` scaling, QC overlay float32 `[0..1]` scaling, `tumor3d` hint,
//!   `slurm.rs` malformed `SLURM_ARRAY_TASK_COUNT` & fractional `64.5G`, and actionable human stdout.

use pixelogy_cli::batch::estimate_item_bytes;
use pixelogy_cli::exit_codes::{EXIT_INTEGRITY_BLOCKER, EXIT_OK, EXIT_USAGE_OR_SCHEMA};
use pixelogy_cli::slurm::detect_slurm_resources;
use pixelogy_codecs::tiff_io::{
    encode_tiff_pages, TiffExtraTagValue, TiffWritePage, TAG_RESOLUTION_UNIT, TAG_X_RESOLUTION,
    TAG_Y_RESOLUTION,
};
use pixelogy_codecs::{encode_tiff_f32, encode_tiff_u16, encode_tiff_u8};
use pixelogy_export::PanelRasterBuffer;
use std::collections::BTreeMap;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const EXPECTED_RUO: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_cli_hardening_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hpc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pixelogy-hpc")
}

/// Build a synthetic 64x64 brightfield H&E-like RGB image: bright white glass (245) + 4 dark nuclei.
fn make_brightfield_4nuclei_rgb(w: usize, h: usize) -> Vec<u8> {
    let mut rgb = vec![245u8; w * h * 3];
    let centers = [(16usize, 16usize), (48, 16), (16, 48), (48, 48)];
    for y in 0..h {
        for x in 0..w {
            let inside = centers.iter().any(|&(cx, cy)| {
                let dx = x as isize - cx as isize;
                let dy = y as isize - cy as isize;
                dx * dx + dy * dy <= 36
            });
            if inside {
                let idx = (y * w + x) * 3;
                rgb[idx] = 85;
                rgb[idx + 1] = 60;
                rgb[idx + 2] = 135;
            }
        }
    }
    rgb
}

/// Build a minimal valid uncompressed 24-bit BMP image for format-discovery tests.
fn encode_minimal_bmp_rgb24(width: u32, height: u32, seed: u8) -> Vec<u8> {
    let row_bytes = (width as usize) * 3;
    let pad = (4 - (row_bytes % 4)) % 4;
    let stride = row_bytes + pad;
    let pixel_bytes = stride * (height as usize);
    let file_size = 54 + pixel_bytes;

    let mut out = Vec::with_capacity(file_size);
    // BITMAPFILEHEADER (14 bytes)
    out.extend_from_slice(b"BM");
    out.extend_from_slice(&(file_size as u32).to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&54u32.to_le_bytes());
    // BITMAPINFOHEADER (40 bytes)
    out.extend_from_slice(&40u32.to_le_bytes());
    out.extend_from_slice(&(width as i32).to_le_bytes());
    out.extend_from_slice(&(height as i32).to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // planes
    out.extend_from_slice(&24u16.to_le_bytes()); // bpp
    out.extend_from_slice(&0u32.to_le_bytes()); // BI_RGB
    out.extend_from_slice(&(pixel_bytes as u32).to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&2835i32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());

    for y in 0..height as usize {
        for x in 0..width as usize {
            let b = (((x * 13 + y * 7) as u8).wrapping_add(seed)) % 220;
            let g = (((x * 5 + y * 17) as u8).wrapping_add(seed.wrapping_mul(3))) % 220;
            let r = (((x * 11 + y * 3) as u8).wrapping_add(seed.wrapping_mul(5))) % 220;
            out.push(b);
            out.push(g);
            out.push(r);
        }
        out.extend(std::iter::repeat_n(0u8, pad));
    }
    out
}

/// Deterministic rich textured microscopy-like 2D panel (u16).
fn make_textured_panel_u16(w: usize, h: usize, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let mut spots = Vec::new();
    for _ in 0..32 {
        let cx = (next_u32() as usize % (w - 8)) as f64 + 4.0;
        let cy = (next_u32() as usize % (h - 8)) as f64 + 4.0;
        let rad = 2.0 + (next_u32() % 35) as f64 * 0.1;
        let amp = 8000.0 + (next_u32() % 28000) as f64;
        spots.push((cx, cy, rad, amp));
    }
    let mut img = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            let noise = (next_u32() % 1800) as f64;
            let mut val = 2000.0 + noise;
            for &(cx, cy, rad, amp) in &spots {
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let r2 = dx * dx + dy * dy;
                if r2 < rad * rad * 9.0 {
                    val += amp * (-r2 / (2.0 * rad * rad)).exp();
                }
            }
            img[y * w + x] = val.round().clamp(0.0, 65535.0) as u16;
        }
    }
    img
}

#[test]
fn p0_1_brightfield_pixel_inference_no_filename_suppression_and_segment_spatial_guard() {
    let tmp = unique_temp_dir("p0_1_bf_guard");

    // 1. Dark-bg RGB fluorescence image named `ihc_if_panel.png` with a 4x4 saturated plateau:
    // Filename substring "ihc" MUST NOT suppress INT-001 saturation audit or trigger brightfield guard!
    let mut if_rgb = vec![12u8; 48 * 48 * 3];
    for y in 16..20 {
        for x in 16..20 {
            let idx = (y * 48 + x) * 3;
            if_rgb[idx] = 255;
            if_rgb[idx + 1] = 255;
            if_rgb[idx + 2] = 255;
        }
    }
    let ihc_if_png = tmp.join("ihc_if_panel.png");
    let png_bytes = PanelRasterBuffer::Rgb8 {
        width: 48,
        height: 48,
        data: if_rgb,
    }
    .to_lossless_png()
    .unwrap();
    std::fs::write(&ihc_if_png, png_bytes).unwrap();

    let audit_if = Command::new(hpc_bin())
        .args(["audit", ihc_if_png.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        audit_if.status.code(),
        Some(EXIT_INTEGRITY_BLOCKER),
        "Dark-bg ihc_if_panel.png must NOT have INT-001 suppressed by filename substring; stdout={}",
        String::from_utf8_lossy(&audit_if.stdout)
    );
    let audit_if_json: serde_json::Value = serde_json::from_slice(&audit_if.stdout).unwrap();
    assert!(
        audit_if_json["report"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["rule_id"].as_str() == Some("INT-001")),
        "Expected INT-001 saturation finding on dark-bg ihc_if_panel.png: {audit_if_json}"
    );

    let seg_if = Command::new(hpc_bin())
        .args([
            "quantify",
            ihc_if_png.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(seg_if.status.code(), Some(EXIT_OK));
    let seg_if_json: serde_json::Value = serde_json::from_slice(&seg_if.stdout).unwrap();
    assert_eq!(
        seg_if_json["metrics"]["brightfield_detected"].as_bool(),
        Some(false)
    );

    // 2. All-white flat clipped RGB image (zero dark structures) MUST NOT be misclassified as brightfield
    let flat_white = vec![255u8; 32 * 32 * 3];
    let flat_tif = tmp.join("flat_clipped_white.tif");
    std::fs::write(
        &flat_tif,
        encode_tiff_u8(32, 32, 3, &flat_white, None).unwrap(),
    )
    .unwrap();
    let audit_flat = Command::new(hpc_bin())
        .args(["audit", flat_tif.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        audit_flat.status.code(),
        Some(EXIT_INTEGRITY_BLOCKER),
        "Flat all-white saturated image has no dark structures and must trigger saturation audit"
    );
    let audit_flat_json: serde_json::Value = serde_json::from_slice(&audit_flat.stdout).unwrap();
    assert!(
        audit_flat_json["report"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["rule_id"].as_str() == Some("INT-001")),
        "Expected INT-001 saturation finding on flat all-white clipped RGB: {audit_flat_json}"
    );

    // 3. Genuine brightfield RGB image (neutral name `sample_01.tif` with 4 dark nuclei on white glass)
    let bf_rgb = make_brightfield_4nuclei_rgb(64, 64);
    let bf_tif = tmp.join("sample_01.tif");
    std::fs::write(&bf_tif, encode_tiff_u8(64, 64, 3, &bf_rgb, None).unwrap()).unwrap();

    // Without override flag: `segment` and `spatial` refuse cleanly with exit 2 directing to `--mode histology`
    for mode in ["segment", "spatial"] {
        let refused = Command::new(hpc_bin())
            .args([
                "quantify",
                bf_tif.to_str().unwrap(),
                "--mode",
                mode,
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            refused.status.code(),
            Some(EXIT_USAGE_OR_SCHEMA),
            "Brightfield RGB must be refused in --mode {mode} without explicit flag"
        );
        let combined = format!(
            "{}{}",
            String::from_utf8_lossy(&refused.stdout),
            String::from_utf8_lossy(&refused.stderr)
        );
        assert!(
            combined.contains("BRIGHTFIELD_SEGMENT_REFUSED")
                && combined.contains("--mode histology"),
            "Expected BRIGHTFIELD_SEGMENT_REFUSED directing to --mode histology, got: {combined}"
        );
    }

    // With `--allow-brightfield-segment`: inverts luminance cleanly, emits warning, and segments all 4 dark nuclei
    let bf_allowed = Command::new(hpc_bin())
        .args([
            "quantify",
            bf_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--allow-brightfield-segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bf_allowed.status.code(), Some(EXIT_OK));
    let bf_json: serde_json::Value = serde_json::from_slice(&bf_allowed.stdout).unwrap();
    assert_eq!(
        bf_json["metrics"]["brightfield_detected"].as_bool(),
        Some(true)
    );
    assert_eq!(
        bf_json["metrics"]["polarity_inverted"].as_bool(),
        Some(true)
    );
    assert_eq!(bf_json["metrics"]["nuclei_count"].as_u64(), Some(4));
    assert!(
        !bf_json["warnings"].as_array().unwrap().is_empty(),
        "Expected structured warning when segmenting brightfield RGB"
    );

    // With `--polarity dark-on-light`: also succeeds and segments the 4 dark nuclei in spatial mode
    let bf_spatial = Command::new(hpc_bin())
        .args([
            "quantify",
            bf_tif.to_str().unwrap(),
            "--mode",
            "spatial",
            "--polarity",
            "dark-on-light",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bf_spatial.status.code(), Some(EXIT_OK));
    let bf_sp_json: serde_json::Value = serde_json::from_slice(&bf_spatial.stdout).unwrap();
    assert_eq!(bf_sp_json["metrics"]["nuclei_count"].as_u64(), Some(4));
    assert_eq!(
        bf_sp_json["metrics"]["polarity_inverted"].as_bool(),
        Some(true)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_2_unified_um_per_px_3d_no_fabricated_dz_and_objects3d_params_file() {
    let tmp = unique_temp_dir("p0_2_cal");

    // 1. Strict `--um-per-px` validation (<= 0, NaN, inf -> exit 2)
    let mut fluo = vec![50u16; 32 * 32];
    for y in 10..22 {
        for x in 10..22 {
            fluo[y * 32 + x] = 35_000;
        }
    }
    let fluo_tif = tmp.join("uncal_fluo.tif");
    std::fs::write(&fluo_tif, encode_tiff_u16(32, 32, 1, &fluo, None).unwrap()).unwrap();

    for bad in ["0", "-0.5", "NaN", "inf"] {
        let out = Command::new(hpc_bin())
            .args([
                "quantify",
                fluo_tif.to_str().unwrap(),
                "--mode",
                "segment",
                "--um-per-px",
                bad,
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            out.status.code(),
            Some(EXIT_USAGE_OR_SCHEMA),
            "--um-per-px {bad} must fail with exit 2"
        );
    }

    // 2. Valid `--um-per-px 0.5` propagates to `quantify --mode segment` & `batch`
    let q_cal = Command::new(hpc_bin())
        .args([
            "quantify",
            fluo_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--um-per-px",
            "0.5",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(q_cal.status.code(), Some(EXIT_OK));
    let q_json: serde_json::Value = serde_json::from_slice(&q_cal.stdout).unwrap();
    assert_eq!(q_json["um_per_px"].as_f64(), Some(0.5));
    assert_eq!(q_json["calibration_source"].as_str(), Some("cli_override"));
    assert_eq!(q_json["metrics"]["calibrated"].as_bool(), Some(true));
    assert_eq!(
        q_json["metrics"]["physical_metrics"]["status"].as_str(),
        Some("measured")
    );
    assert!(
        q_json["metrics"]["physical_metrics"]["nuclei_area_um2"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    let batch_manifest = tmp.join("batch_cal.json");
    std::fs::write(
        &batch_manifest,
        serde_json::to_vec_pretty(&serde_json::json!({
            "cohort_id": "cal_cohort",
            "items": [{ "id": "f1", "input": fluo_tif.to_str().unwrap(), "mode": "segment" }]
        }))
        .unwrap(),
    )
    .unwrap();
    let batch_out_dir = tmp.join("batch_cal_out");
    let batch_cal = Command::new(hpc_bin())
        .args([
            "batch",
            "--manifest",
            batch_manifest.to_str().unwrap(),
            "--out",
            batch_out_dir.to_str().unwrap(),
            "--um-per-px",
            "0.5",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(batch_cal.status.code(), Some(EXIT_OK));
    let item_file = batch_out_dir.join("items/00000_f1.json");
    let item_json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&item_file).unwrap()).unwrap();
    assert_eq!(item_json["quantification"]["um_per_px"].as_f64(), Some(0.5));
    assert_eq!(
        item_json["quantification"]["calibration_source"].as_str(),
        Some("cli_override")
    );

    // 3. `v2 pathology --assay ihc` propagates `--um-per-px` AND embedded TIFF XY calibration
    let bf_rgb = make_brightfield_4nuclei_rgb(64, 64);
    let ihc_uncal = tmp.join("ihc_uncal.tif");
    std::fs::write(
        &ihc_uncal,
        encode_tiff_u8(64, 64, 3, &bf_rgb, None).unwrap(),
    )
    .unwrap();

    let ihc_cli_cal = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            ihc_uncal.to_str().unwrap(),
            "--um-per-px",
            "0.5",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ihc_cli_cal.status.code(), Some(EXIT_OK));
    let ihc_cli_json: serde_json::Value = serde_json::from_slice(&ihc_cli_cal.stdout).unwrap();
    assert_eq!(ihc_cli_json["result"]["um_per_px"].as_f64(), Some(0.5));
    assert!(ihc_cli_json["result"]["tissue_area_mm2"].as_f64().unwrap() > 0.0);

    // Embedded calibrated TIFF (20000 px/cm -> 0.5 um/px)
    let mut cal_page = TiffWritePage::from_u8(64, 64, 3, &bf_rgb, None).unwrap();
    cal_page
        .extra_tags
        .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm
    cal_page
        .extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
    cal_page
        .extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
    let ihc_emb = tmp.join("ihc_emb_cal.tif");
    std::fs::write(&ihc_emb, encode_tiff_pages(&[cal_page], false).unwrap()).unwrap();

    let ihc_emb_out = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            ihc_emb.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ihc_emb_out.status.code(), Some(EXIT_OK));
    let ihc_emb_json: serde_json::Value = serde_json::from_slice(&ihc_emb_out.stdout).unwrap();
    let emb_um = ihc_emb_json["result"]["um_per_px"].as_f64().unwrap();
    assert!(
        (emb_um - 0.5).abs() < 1e-6,
        "Expected embedded 0.5 um/px, got {emb_um}"
    );

    // 4. CRITICAL: 3D TIFF with XY resolution ONLY (no Z-spacing!) MUST NOT fabricate dz=dx!
    let mut xy_only_pages = Vec::new();
    for z in 0..12usize {
        let mut sl = vec![15u16; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                let r2 =
                    (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2) + (z as f64 - 6.0).powi(2);
                if r2 <= 16.0 {
                    sl[y * 16 + x] = 35_000;
                }
            }
        }
        let mut page = TiffWritePage::from_u16(16, 16, 1, &sl, None).unwrap();
        if z == 0 {
            page.extra_tags
                .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm
            page.extra_tags
                .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1)); // 0.5 um/px
            page.extra_tags
                .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
        }
        xy_only_pages.push(page);
    }
    let xy_only_3d = tmp.join("xy_only_no_z_3d.tif");
    std::fs::write(
        &xy_only_3d,
        encode_tiff_pages(&xy_only_pages, false).unwrap(),
    )
    .unwrap();

    let obj_no_z = Command::new(hpc_bin())
        .args(["v2", "objects3d", xy_only_3d.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(obj_no_z.status.code(), Some(EXIT_OK));
    let obj_no_z_json: serde_json::Value = serde_json::from_slice(&obj_no_z.stdout).unwrap();
    assert_eq!(
        obj_no_z_json["result"]["calibrated"].as_bool(),
        Some(false),
        "XY-only 3D TIFF without Z-spacing MUST NOT certify calibrated=true: {obj_no_z_json}"
    );
    assert!(obj_no_z_json["result"]["voxel_size_um"].is_null());
    assert_eq!(
        obj_no_z_json["result"]["physical_metrics"]["status"].as_str(),
        Some("refused")
    );
    assert_eq!(
        obj_no_z_json["result"]["physical_metrics"]["reason"].as_str(),
        Some("missing_z_spacing")
    );
    assert!(obj_no_z_json["result"]["objects"][0]["volume_um3"].is_null());

    // Even with lateral-only `--um-per-px 0.5`, missing Z must STILL refuse 3D physical certification
    let obj_xy_cli = Command::new(hpc_bin())
        .args([
            "v2",
            "objects3d",
            xy_only_3d.to_str().unwrap(),
            "--um-per-px",
            "0.5",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(obj_xy_cli.status.code(), Some(EXIT_OK));
    let obj_xy_cli_json: serde_json::Value = serde_json::from_slice(&obj_xy_cli.stdout).unwrap();
    assert_eq!(
        obj_xy_cli_json["result"]["calibrated"].as_bool(),
        Some(false)
    );
    assert_eq!(
        obj_xy_cli_json["result"]["physical_metrics"]["reason"].as_str(),
        Some("missing_z_spacing")
    );

    // Explicit `--voxel-size-um 0.5,0.5,2.0` certifies true 3D calibration cleanly
    let obj_vox = Command::new(hpc_bin())
        .args([
            "v2",
            "objects3d",
            xy_only_3d.to_str().unwrap(),
            "--voxel-size-um",
            "0.5,0.5,2.0",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(obj_vox.status.code(), Some(EXIT_OK));
    let obj_vox_json: serde_json::Value = serde_json::from_slice(&obj_vox.stdout).unwrap();
    assert_eq!(obj_vox_json["result"]["calibrated"].as_bool(), Some(true));
    assert_eq!(
        obj_vox_json["result"]["voxel_size_um"],
        serde_json::json!([0.5, 0.5, 2.0])
    );
    assert!(
        obj_vox_json["result"]["objects"][0]["volume_um3"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // 5. `v2 objects3d --params <file.json>` must read file JSON properly (neither wiping nor overwriting!)
    let params_vox_file = tmp.join("obj3d_vox_params.json");
    std::fs::write(
        &params_vox_file,
        serde_json::to_vec(&serde_json::json!({ "voxel_size_um": [0.5, 0.5, 2.0] })).unwrap(),
    )
    .unwrap();
    let obj_from_file = Command::new(hpc_bin())
        .args([
            "v2",
            "objects3d",
            xy_only_3d.to_str().unwrap(),
            "--params",
            params_vox_file.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(obj_from_file.status.code(), Some(EXIT_OK));
    let obj_ff_json: serde_json::Value = serde_json::from_slice(&obj_from_file.stdout).unwrap();
    assert_eq!(obj_ff_json["result"]["calibrated"].as_bool(), Some(true));
    assert_eq!(
        obj_ff_json["result"]["voxel_size_um"],
        serde_json::json!([0.5, 0.5, 2.0])
    );
    assert!(
        obj_ff_json["result"]["objects"][0]["volume_um3"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // Full 3D OME-TIFF with embedded PhysicalSizeX=0.5, Y=0.5, Z=2.0 + `--params <file_without_voxel.json>`
    let ome_xml = r#"<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
      <Image ID="Image:0"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
        SizeX="16" SizeY="16" SizeZ="12" SizeC="1" SizeT="1"
        PhysicalSizeX="0.5" PhysicalSizeXUnit="µm"
        PhysicalSizeY="0.5" PhysicalSizeYUnit="µm"
        PhysicalSizeZ="2.0" PhysicalSizeZUnit="µm">
        <Channel ID="Channel:0:0" Name="DAPI"/>
        <TiffData FirstC="0" FirstZ="0" FirstT="0" IFD="0" PlaneCount="12"/>
      </Pixels></Image></OME>"#;
    let mut ome_pages = Vec::new();
    for z in 0..12usize {
        let mut sl = vec![15u16; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                let r2 =
                    (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2) + (z as f64 - 6.0).powi(2);
                if r2 <= 16.0 {
                    sl[y * 16 + x] = 35_000;
                }
            }
        }
        ome_pages.push(
            TiffWritePage::from_u16(16, 16, 1, &sl, if z == 0 { Some(ome_xml) } else { None })
                .unwrap(),
        );
    }
    let ome_3d = tmp.join("cal_xyz_3d.ome.tif");
    std::fs::write(&ome_3d, encode_tiff_pages(&ome_pages, false).unwrap()).unwrap();

    let min_vox_only_file = tmp.join("min_vox_only.json");
    std::fs::write(&min_vox_only_file, r#"{"min_voxels": 8}"#).unwrap();
    let obj_preserve = Command::new(hpc_bin())
        .args([
            "v2",
            "objects3d",
            ome_3d.to_str().unwrap(),
            "--params",
            min_vox_only_file.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(obj_preserve.status.code(), Some(EXIT_OK));
    let obj_p_json: serde_json::Value = serde_json::from_slice(&obj_preserve.stdout).unwrap();
    assert_eq!(obj_p_json["result"]["calibrated"].as_bool(), Some(true));
    assert_eq!(
        obj_p_json["result"]["voxel_size_um"],
        serde_json::json!([0.5, 0.5, 2.0])
    );

    // Override embedded OME calibration via `--params <override.json>`
    let override_vox_file = tmp.join("override_vox.json");
    std::fs::write(
        &override_vox_file,
        r#"{"voxel_size_um": [0.25, 0.25, 1.0]}"#,
    )
    .unwrap();
    let obj_override = Command::new(hpc_bin())
        .args([
            "v2",
            "objects3d",
            ome_3d.to_str().unwrap(),
            "--params",
            override_vox_file.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(obj_override.status.code(), Some(EXIT_OK));
    let obj_ov_json: serde_json::Value = serde_json::from_slice(&obj_override.stdout).unwrap();
    assert_eq!(
        obj_ov_json["result"]["voxel_size_um"],
        serde_json::json!([0.25, 0.25, 1.0])
    );

    // 6. `v2 preclinical --assay micro-ct` never fabricates dz=dx on XY-only TIFF, and propagates genuine XYZ OME-TIFF
    let ct_no_z = Command::new(hpc_bin())
        .args([
            "v2",
            "preclinical",
            "--assay",
            "micro-ct",
            xy_only_3d.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ct_no_z.status.code(), Some(EXIT_OK));
    let ct_no_z_json: serde_json::Value = serde_json::from_slice(&ct_no_z.stdout).unwrap();
    assert_eq!(ct_no_z_json["result"]["calibrated"].as_bool(), Some(false));
    assert_eq!(
        ct_no_z_json["result"]["physical_metrics"]["reason"].as_str(),
        Some("missing_z_spacing")
    );

    let ct_xyz = Command::new(hpc_bin())
        .args([
            "v2",
            "preclinical",
            "--assay",
            "micro-ct",
            ome_3d.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ct_xyz.status.code(), Some(EXIT_OK));
    let ct_xyz_json: serde_json::Value = serde_json::from_slice(&ct_xyz.stdout).unwrap();
    assert_eq!(ct_xyz_json["result"]["calibrated"].as_bool(), Some(true));
    assert_eq!(
        ct_xyz_json["result"]["voxel_size_um"],
        serde_json::json!([0.5, 0.5, 2.0])
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_3_intra_cli_mask_interop_rgb_overlay_refusal_and_parent_dirs() {
    let tmp = unique_temp_dir("p0_3_mask_interop");

    // Create synthetic H-DAB RGB slide (64x64) with 4 stained nuclei
    let bf_rgb = make_brightfield_4nuclei_rgb(64, 64);
    let slide_tif = tmp.join("slide_hdab.tif");
    std::fs::write(
        &slide_tif,
        encode_tiff_u8(64, 64, 3, &bf_rgb, None).unwrap(),
    )
    .unwrap();

    // 1. `--mask-out-prefix` into non-existent nested parent dir creates parent dir automatically
    let nested_prefix = tmp.join("deep/nested/masks/slide_01");
    let q_out = Command::new(hpc_bin())
        .args([
            "quantify",
            slide_tif.to_str().unwrap(),
            "--mode",
            "histology",
            "--stain",
            "he",
            "--mask-out-prefix",
            nested_prefix.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        q_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&q_out.stderr)
    );
    let q_json: serde_json::Value = serde_json::from_slice(&q_out.stdout).unwrap();
    let labels_u32_path = q_json["mask_artifacts"]["label_mask_file"]
        .as_str()
        .unwrap()
        .to_string();
    let overlay_png_path = q_json["mask_artifacts"]["overlay_png_file"]
        .as_str()
        .unwrap()
        .to_string();
    assert!(std::path::Path::new(&labels_u32_path).is_file());
    assert!(std::path::Path::new(&overlay_png_path).is_file());

    // 2. Pass `<prefix>_labels.u32` directly into `v2 pathology --assay ihc --mask` -> clean interop!
    let ihc_with_u32 = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            slide_tif.to_str().unwrap(),
            "--mask",
            &labels_u32_path,
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ihc_with_u32.status.code(),
        Some(EXIT_OK),
        "v2 pathology --mask must cleanly load _labels.u32 from quantify; stderr={}",
        String::from_utf8_lossy(&ihc_with_u32.stderr)
    );

    // 3. Exact high-ID (>255) integer label preservation via `.u32` file (IDs 100, 300, 700)
    let mut high_ids = vec![0u32; 64 * 64];
    for (id, (cx, cy)) in [
        (100u32, (16usize, 16usize)),
        (300, (48, 16)),
        (700, (16, 48)),
    ] {
        for y in (cy - 4)..=(cy + 4) {
            for x in (cx - 4)..=(cx + 4) {
                high_ids[y * 64 + x] = id;
            }
        }
    }
    let high_u32_path = tmp.join("high_ids_labels.u32");
    let raw_bytes: Vec<u8> = high_ids.iter().flat_map(|v| v.to_le_bytes()).collect();
    std::fs::write(&high_u32_path, raw_bytes).unwrap();
    let ihc_high = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            slide_tif.to_str().unwrap(),
            "--mask",
            high_u32_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(ihc_high.status.code(), Some(EXIT_OK));
    let ihc_high_json: serde_json::Value = serde_json::from_slice(&ihc_high.stdout).unwrap();
    assert_eq!(
        ihc_high_json["result"]["total_cells"].as_u64(),
        Some(3),
        "Exact 3 high-ID instances must be preserved without u8 truncation"
    );

    // 4. Passing color RGB visual overlay (`_overlay.png`) to `--mask` MUST refuse with exit 2!
    let ihc_bad_overlay = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            slide_tif.to_str().unwrap(),
            "--mask",
            &overlay_png_path,
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ihc_bad_overlay.status.code(),
        Some(EXIT_USAGE_OR_SCHEMA),
        "Passing color RGB overlay PNG to --mask must fail with exit 2 (RGB_MASK_REFUSED)"
    );
    let err_txt = String::from_utf8_lossy(&ihc_bad_overlay.stderr);
    assert!(
        err_txt.contains("RGB_MASK_REFUSED"),
        "Expected RGB_MASK_REFUSED error message, got: {err_txt}"
    );

    // 5. `v2 classify-pixels --save-model` into non-existent nested directory creates parent dirs
    let mut regions = vec![1000u16; 32 * 32];
    for y in 0..32 {
        for x in 16..32 {
            regions[y * 32 + x] = 40_000;
        }
    }
    let reg_tif = tmp.join("reg.tif");
    std::fs::write(
        &reg_tif,
        encode_tiff_u16(32, 32, 1, &regions, None).unwrap(),
    )
    .unwrap();
    let mut samples = Vec::new();
    for y in (4..28).step_by(4) {
        samples.push(serde_json::json!({"x": 4, "y": y, "class_id": 1}));
        samples.push(serde_json::json!({"x": 24, "y": y, "class_id": 2}));
    }
    let nested_model = tmp.join("models/nested/dir/rf_classifier.json");
    let clf = Command::new(hpc_bin())
        .args([
            "v2",
            "classify-pixels",
            reg_tif.to_str().unwrap(),
            "--samples",
            &serde_json::to_string(&samples).unwrap(),
            "--save-model",
            nested_model.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        clf.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&clf.stderr)
    );
    assert!(nested_model.is_file());

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p0_4_wsi_ndpi_mrxs_downsample_guard_and_ruo_notices() {
    let tmp = unique_temp_dir("p0_4_wsi_ruo");

    // 1. Synthetic downsampled Hamamatsu `.ndpi` (Level 0 20000x20000x3 + Level 1 64x64x3)
    let mut base_tags = BTreeMap::new();
    base_tags.insert(65420u16, TiffExtraTagValue::Long(vec![1])); // TAG_NDPI_FORMAT_FLAG
    base_tags.insert(65421u16, TiffExtraTagValue::Rational(20, 1)); // TAG_NDPI_SOURCE_LENS = 20x
    let ndpi_base = TiffWritePage {
        width: 20_000,
        height: 20_000,
        bits_per_sample: 8,
        samples_per_pixel: 3,
        sample_format: 1,
        photometric: 2,
        compression: 7,
        predictor: 1,
        description: None,
        raw_strip_data: Vec::new(),
        tile_size: Some((20_000, 20_000)),
        tiles: Some(vec![vec![0xFF, 0xD8, 0xFF, 0xD9]]),
        extra_tags: base_tags,
        sub_ifds: Vec::new(),
    };
    let mut ov_tags = BTreeMap::new();
    ov_tags.insert(65421u16, TiffExtraTagValue::Rational(1, 1));
    let ndpi_ov = TiffWritePage {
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
        tiles: Some(vec![vec![200u8; 32 * 32 * 3]; 4]),
        extra_tags: ov_tags,
        sub_ifds: Vec::new(),
    };
    let ndpi_path = tmp.join("slide.ndpi");
    std::fs::write(
        &ndpi_path,
        encode_tiff_pages(&[ndpi_base, ndpi_ov], false).unwrap(),
    )
    .unwrap();

    let q_ndpi = Command::new(hpc_bin())
        .args([
            "quantify",
            ndpi_path.to_str().unwrap(),
            "--mode",
            "histology",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(q_ndpi.status.code(), Some(EXIT_USAGE_OR_SCHEMA));
    assert!(
        String::from_utf8_lossy(&q_ndpi.stderr).contains("WSI_DOWNSAMPLE_REFUSED"),
        "quantify must refuse downsampled NDPI; stderr={}",
        String::from_utf8_lossy(&q_ndpi.stderr)
    );

    let v2_ndpi = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            ndpi_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(v2_ndpi.status.code(), Some(EXIT_USAGE_OR_SCHEMA));
    assert!(String::from_utf8_lossy(&v2_ndpi.stderr).contains("WSI_DOWNSAMPLE_REFUSED"));

    // 2. Synthetic downsampled MIRAX `.mrxs` slide directory (Level 0 huge, Level 1 tiny)
    let mrxs_dir = tmp.join("slide_mrxs");
    std::fs::create_dir_all(&mrxs_dir).unwrap();
    let mrxs_marker = tmp.join("slide_mrxs.mrxs");
    std::fs::write(&mrxs_marker, b"").unwrap();
    let tile_png = PanelRasterBuffer::Rgb8 {
        width: 32,
        height: 32,
        data: vec![210u8; 32 * 32 * 3],
    }
    .to_lossless_png()
    .unwrap();
    // Create a minimal MIRAX slide where Level 0 is 16384x16384 (> 512 MiB) and Level 1 is 64x64 (256x downsample)
    let slidedat = "[GENERAL]\nSLIDE_ID=TEST_MRXS\nSLIDE_VERSION=01.02\nIMAGENUMBER_X=4\nIMAGENUMBER_Y=4\nCAMERA_IMAGE_DIVISIONS_PER_SIDE=1\n\
        [DATAFILE]\nFILE_COUNT=1\nFILE_0=Data0000.dat\n\
        [HIERARCHICAL]\nHIER_COUNT=1\nHIER_0_NAME=Slide zoom level\nHIER_0_COUNT=2\n\
        HIER_0_VAL_0_SECTION=LAYER_0_LEVEL_0_SECTION\n\
        HIER_0_VAL_1_SECTION=LAYER_0_LEVEL_1_SECTION\n\
        [LAYER_0_LEVEL_0_SECTION]\nMICROMETER_PER_PIXEL_X=0.25\nMICROMETER_PER_PIXEL_Y=0.25\nIMAGE_FORMAT=PNG\nDIGITIZER_WIDTH=4096\nDIGITIZER_HEIGHT=4096\n\
        [LAYER_0_LEVEL_1_SECTION]\nMICROMETER_PER_PIXEL_X=64.0\nMICROMETER_PER_PIXEL_Y=64.0\nIMAGE_FORMAT=PNG\nDIGITIZER_WIDTH=32\nDIGITIZER_HEIGHT=32\n";
    std::fs::write(mrxs_dir.join("Slidedat.ini"), slidedat).unwrap();
    std::fs::write(mrxs_dir.join("Data0000.dat"), &tile_png).unwrap();
    // Build Index.dat: header ("01.02" + SLIDE_ID) + root_ptr + 2 level ptrs + page for level 1
    let mut index_bytes = Vec::new();
    index_bytes.extend_from_slice(b"01.02TEST_MRXS");
    let hier_ptr: u32 = (index_bytes.len() + 4) as u32;
    index_bytes.extend_from_slice(&hier_ptr.to_le_bytes());
    // 2 level pointers: level 0 -> 0, level 1 -> page right after table
    let page_offset = (index_bytes.len() + 2 * 4) as u32;
    index_bytes.extend_from_slice(&0u32.to_le_bytes());
    index_bytes.extend_from_slice(&page_offset.to_le_bytes());
    // Single data page for level 1 with 1 tile record (count=1, next=0, image_idx=0, offset=0, len=tile_png.len(), file=0)
    index_bytes.extend_from_slice(&1u32.to_le_bytes());
    index_bytes.extend_from_slice(&0u32.to_le_bytes());
    index_bytes.extend_from_slice(&0u32.to_le_bytes());
    index_bytes.extend_from_slice(&0u32.to_le_bytes());
    index_bytes.extend_from_slice(&(tile_png.len() as u32).to_le_bytes());
    index_bytes.extend_from_slice(&0u32.to_le_bytes());
    std::fs::write(mrxs_dir.join("Index.dat"), &index_bytes).unwrap();

    let q_mrxs = Command::new(hpc_bin())
        .args([
            "quantify",
            mrxs_marker.to_str().unwrap(),
            "--mode",
            "histology",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        q_mrxs.status.code(),
        Some(EXIT_USAGE_OR_SCHEMA),
        "Downsampled MRXS must be refused; stderr={}",
        String::from_utf8_lossy(&q_mrxs.stderr)
    );
    assert!(String::from_utf8_lossy(&q_mrxs.stderr).contains("WSI_DOWNSAMPLE_REFUSED"));

    let v2_mrxs = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            mrxs_marker.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(v2_mrxs.status.code(), Some(EXIT_USAGE_OR_SCHEMA));
    assert!(String::from_utf8_lossy(&v2_mrxs.stderr).contains("WSI_DOWNSAMPLE_REFUSED"));

    // 3. RUO notice emitted on `quantify --mode histology`, `v2 register-slides`, and `v2 smart-wand`
    let bf_rgb = make_brightfield_4nuclei_rgb(64, 64);
    let slide_tif = tmp.join("ruo_slide.tif");
    std::fs::write(
        &slide_tif,
        encode_tiff_u8(64, 64, 3, &bf_rgb, None).unwrap(),
    )
    .unwrap();

    let q_hist = Command::new(hpc_bin())
        .args([
            "quantify",
            slide_tif.to_str().unwrap(),
            "--mode",
            "histology",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(q_hist.status.code(), Some(EXIT_OK));
    let q_hist_json: serde_json::Value = serde_json::from_slice(&q_hist.stdout).unwrap();
    assert_eq!(q_hist_json["ruo_notice"].as_str(), Some(EXPECTED_RUO));
    assert_eq!(
        q_hist_json["metrics"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO)
    );

    let reg = Command::new(hpc_bin())
        .args([
            "v2",
            "register-slides",
            "--fixed",
            slide_tif.to_str().unwrap(),
            "--moving",
            slide_tif.to_str().unwrap(),
            "--rigid-only",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(reg.status.code(), Some(EXIT_OK));
    let reg_json: serde_json::Value = serde_json::from_slice(&reg.stdout).unwrap();
    assert_eq!(reg_json["ruo_notice"].as_str(), Some(EXPECTED_RUO));
    assert_eq!(
        reg_json["result"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO)
    );

    let wand = Command::new(hpc_bin())
        .args([
            "v2",
            "smart-wand",
            slide_tif.to_str().unwrap(),
            "--seeds",
            "[[16,16]]",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(wand.status.code(), Some(EXIT_OK));
    let wand_json: serde_json::Value = serde_json::from_slice(&wand.stdout).unwrap();
    assert_eq!(wand_json["ruo_notice"].as_str(), Some(EXPECTED_RUO));
    assert_eq!(
        wand_json["result"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO)
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_rgba_alpha_saturation_and_3d_segment_warning_and_spatial_mid_z_overlay() {
    let tmp = unique_temp_dir("p1_rgba_3d");

    // 1. RGBA TIFF (spp=4) with unsaturated smooth Gaussian fluorescence nucleus (peak < 210)
    // and opaque Alpha=255 everywhere: MUST report 0 saturated pixels (NOT 100% false saturation!).
    let mut rgba = Vec::with_capacity(32 * 32 * 4);
    for y in 0..32usize {
        for x in 0..32usize {
            let dx = x as f64 - 16.0;
            let dy = y as f64 - 16.0;
            let g = (-(dx * dx + dy * dy) / (2.0 * 4.0 * 4.0)).exp();
            let r = (15.0 + 120.0 * g).round() as u8;
            let gr = (20.0 + 150.0 * g).round() as u8;
            let b = (25.0 + 170.0 * g).round() as u8;
            rgba.extend_from_slice(&[r, gr, b, 255]);
        }
    }
    let mut rgba_page = TiffWritePage::from_u8(32, 32, 4, &rgba, None).unwrap();
    rgba_page
        .extra_tags
        .insert(TAG_RESOLUTION_UNIT, TiffExtraTagValue::Short(vec![3])); // cm -> 0.5 um/px
    rgba_page
        .extra_tags
        .insert(TAG_X_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
    rgba_page
        .extra_tags
        .insert(TAG_Y_RESOLUTION, TiffExtraTagValue::Rational(20_000, 1));
    let rgba_tif = tmp.join("rgba_opaque.tif");
    std::fs::write(&rgba_tif, encode_tiff_pages(&[rgba_page], false).unwrap()).unwrap();

    let q_rgba = Command::new(hpc_bin())
        .args([
            "quantify",
            rgba_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        q_rgba.status.code(),
        Some(EXIT_OK),
        "q_rgba failed: stderr={}",
        String::from_utf8_lossy(&q_rgba.stderr)
    );
    let q_rgba_json: serde_json::Value = serde_json::from_slice(&q_rgba.stdout).unwrap();
    assert_eq!(
        q_rgba_json["plane0_saturation"]["saturated_pixel_count"].as_u64(),
        Some(0),
        "Opaque alpha=255 on RGBA TIFF must NOT be flagged as saturation"
    );

    let audit_rgba = Command::new(hpc_bin())
        .args(["audit", rgba_tif.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(
        audit_rgba.status.code(),
        Some(EXIT_OK),
        "Unsaturated calibrated RGBA TIFF must pass audit cleanly; stdout={}",
        String::from_utf8_lossy(&audit_rgba.stdout)
    );
    let audit_rgba_json: serde_json::Value = serde_json::from_slice(&audit_rgba.stdout).unwrap();
    assert!(
        !audit_rgba_json["report"]["findings"]
            .as_array()
            .unwrap()
            .iter()
            .any(|f| f["rule_id"].as_str() == Some("INT-001")),
        "Opaque alpha=255 must NOT trigger INT-001 saturation finding: {audit_rgba_json}"
    );

    // 2. 3-slice 3D Z-stack where z=0 is dim (intensity 5) and z=1 (mid_z) has bright background (120) + bright nucleus (240):
    // - `segment` emits clear 3D Z-stack warning (`2D_SLICE_ONLY_ON_3D_STACK`)
    // - `spatial` segments z=1 AND writes overlay blended onto z=1 (NOT z=0!)
    let mut z0 = vec![5u8; 32 * 32];
    z0[0] = 6; // avoid flat constant
    let mut z1 = vec![120u8; 32 * 32];
    for y in 12..20 {
        for x in 12..20 {
            z1[y * 32 + x] = 240;
        }
    }
    let z2 = vec![10u8; 32 * 32];
    let pages = vec![
        TiffWritePage::from_u8(32, 32, 1, &z0, None).unwrap(),
        TiffWritePage::from_u8(32, 32, 1, &z1, None).unwrap(),
        TiffWritePage::from_u8(32, 32, 1, &z2, None).unwrap(),
    ];
    let zstack_tif = tmp.join("zstack_3.tif");
    std::fs::write(&zstack_tif, encode_tiff_pages(&pages, false).unwrap()).unwrap();

    let seg_3d = Command::new(hpc_bin())
        .args([
            "quantify",
            zstack_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(seg_3d.status.code(), Some(EXIT_OK));
    let seg_3d_json: serde_json::Value = serde_json::from_slice(&seg_3d.stdout).unwrap();
    assert_eq!(seg_3d_json["metrics"]["is_3d_stack"].as_bool(), Some(true));
    assert_eq!(seg_3d_json["metrics"]["size_z"].as_u64(), Some(3));
    assert!(
        seg_3d_json["warnings"][0]
            .as_str()
            .unwrap()
            .contains("2D_SLICE_ONLY_ON_3D_STACK"),
        "Expected 2D_SLICE_ONLY_ON_3D_STACK warning: {seg_3d_json}"
    );

    let sp_prefix = tmp.join("spatial_midz/out");
    let sp_3d = Command::new(hpc_bin())
        .args([
            "quantify",
            zstack_tif.to_str().unwrap(),
            "--mode",
            "spatial",
            "--mask-out-prefix",
            sp_prefix.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(sp_3d.status.code(), Some(EXIT_OK));
    let sp_3d_json: serde_json::Value = serde_json::from_slice(&sp_3d.stdout).unwrap();
    assert_eq!(sp_3d_json["metrics"]["segmented_z_slice"].as_u64(), Some(1));
    assert_eq!(sp_3d_json["metrics"]["nuclei_count"].as_u64(), Some(1));

    // Verify overlay PNG unmasked corner pixel (0, 0) comes from z=1 (intensity ~120), NOT z=0 (~5)!
    let ov_path = sp_3d_json["mask_artifacts"]["overlay_png_file"]
        .as_str()
        .unwrap();
    let decoded_ov = pixelogy_codecs::decode_path(std::path::Path::new(ov_path)).unwrap();
    let ov_p0 = &decoded_ov.planes[0];
    let corner_r = match &ov_p0.pixels {
        pixelogy_codecs::types::PixelBuffer::U8(v) => v[0],
        _ => panic!("expected u8 PNG overlay"),
    };
    assert!(
        corner_r >= 100,
        "Spatial overlay corner pixel ({corner_r}) must reflect mid_z (z=1, ~120), NOT z=0 (~5)"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_scan_manuscript_nextflow_symlinks_bmp_corrupt_resilience_and_common_ancestor() {
    let tmp = unique_temp_dir("p1_scan_manuscript");
    let store = tmp.join("raw_store");
    let exp1_imgs = tmp.join("work/exp1/images");
    let exp2_imgs = tmp.join("work/exp2/images");
    std::fs::create_dir_all(&store).unwrap();
    std::fs::create_dir_all(&exp1_imgs).unwrap();
    std::fs::create_dir_all(&exp2_imgs).unwrap();

    let panel_a = make_textured_panel_u16(64, 64, 42);
    let panel_b = make_textured_panel_u16(64, 64, 777);
    let raw_a = store.join("raw_a.tif");
    let raw_b = store.join("raw_b.tif");
    std::fs::write(&raw_a, encode_tiff_u16(64, 64, 1, &panel_a, None).unwrap()).unwrap();
    std::fs::write(&raw_b, encode_tiff_u16(64, 64, 1, &panel_b, None).unwrap()).unwrap();

    // Leaf-folder collision setup: BOTH directories end in `images/` and contain `panel.tif`!
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        symlink(&raw_a, exp1_imgs.join("panel.tif")).unwrap();
        symlink(&raw_a, exp2_imgs.join("panel.tif")).unwrap(); // cross-folder duplicate via Nextflow symlink!
        symlink(&raw_b, exp1_imgs.join("unique.tif")).unwrap();
        // Directory symlink loop must be ignored cleanly
        symlink(tmp.join("work/exp1"), exp1_imgs.join("loop_back")).unwrap();
    }
    #[cfg(not(unix))]
    {
        std::fs::copy(&raw_a, exp1_imgs.join("panel.tif")).unwrap();
        std::fs::copy(&raw_a, exp2_imgs.join("panel.tif")).unwrap();
        std::fs::copy(&raw_b, exp1_imgs.join("unique.tif")).unwrap();
    }

    // Add 1 corrupt .tif inside exp1/images (must be recorded in file_errors, NOT abort the scan!)
    std::fs::write(exp1_imgs.join("corrupt.tif"), b"NOT_A_VALID_TIFF_PAYLOAD").unwrap();
    // Add a valid .bmp inside exp2/images (must be discovered!)
    std::fs::write(
        exp2_imgs.join("extra.bmp"),
        encode_minimal_bmp_rgb24(48, 48, 9),
    )
    .unwrap();

    let scan = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            tmp.join("work").to_str().unwrap(),
            "--no-splice",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        scan.status.code(),
        Some(EXIT_INTEGRITY_BLOCKER),
        "Cross-folder duplicate must return exit 4; stderr={}",
        String::from_utf8_lossy(&scan.stderr)
    );
    let j: serde_json::Value = serde_json::from_slice(&scan.stdout).unwrap();
    // 4 valid panels: exp1/images/panel.tif, exp1/images/unique.tif, exp2/images/panel.tif, exp2/images/extra.bmp
    assert_eq!(j["panel_count"].as_u64(), Some(4), "full json: {j}");
    assert_eq!(
        j["file_errors"].as_array().map(Vec::len),
        Some(1),
        "Corrupt file must be recorded in file_errors without aborting scan"
    );
    assert!(
        j["report"]["summary"]["cross_folder_matches"]
            .as_u64()
            .unwrap()
            >= 1,
        "Common-ancestor folder groups (exp1/images vs exp2/images) must prevent leaf-folder collision"
    );
    // Verify distinct panel IDs include relative folder paths
    let m0 = &j["report"]["matches"][0];
    let src_id = m0["source_panel_id"].as_str().unwrap();
    let dst_id = m0["target_panel_id"].as_str().unwrap();
    assert_ne!(src_id, dst_id);
    assert!(
        (src_id.contains("exp1/images") && dst_id.contains("exp2/images"))
            || (src_id.contains("exp2/images") && dst_id.contains("exp1/images")),
        "Expected common-ancestor relative panel IDs, got {src_id} vs {dst_id}"
    );

    // Non-JSON human stdout must be concise and actionable (lists MATCH + SKIPPED_ERROR)
    let scan_human = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            tmp.join("work").to_str().unwrap(),
            "--no-splice",
            "--allow-flagged",
        ])
        .output()
        .unwrap();
    assert_eq!(scan_human.status.code(), Some(EXIT_OK));
    let human_txt = String::from_utf8_lossy(&scan_human.stdout);
    assert!(
        human_txt.contains("MATCH [cross-folder]"),
        "human stdout: {human_txt}"
    );
    assert!(
        human_txt.contains("SKIPPED_ERROR"),
        "human stdout: {human_txt}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn p1_batch_multipage_mem_estimate_plant_scaling_overlay_f32_tumor3d_slurm_and_human_stdout() {
    let tmp = unique_temp_dir("p1_misc");

    // 1. Multi-page TIFF memory estimate must account for ALL IFDs (not just IFD0)
    let pages: Vec<TiffWritePage> = (0..10)
        .map(|_| TiffWritePage::from_u16(128, 128, 1, &vec![500u16; 128 * 128], None).unwrap())
        .collect();
    let multi_tif = tmp.join("stack_10pages.tif");
    std::fs::write(&multi_tif, encode_tiff_pages(&pages, false).unwrap()).unwrap();
    let est = estimate_item_bytes(multi_tif.to_str().unwrap());
    let expected_min = 10u64 * 128 * 128 * 2 * 4;
    assert!(
        est >= expected_min,
        "Multi-page TIFF estimate ({est}) must account for all 10 IFDs (>= {expected_min})"
    );

    // 2. Global `--threads 2` works across non-batch commands (`quantify` and `v2`)
    let q_thr = Command::new(hpc_bin())
        .args([
            "--threads",
            "2",
            "quantify",
            "western_blot_dilution_v1",
            "--mode",
            "blot",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(q_thr.status.code(), Some(EXIT_OK));

    // 3. Float32 [0..1] QC overlay scaling (must NOT render pitch black!)
    let mut f32_img = vec![0.10f32; 32 * 32];
    for y in 10..22 {
        for x in 10..22 {
            f32_img[y * 32 + x] = 0.90;
        }
    }
    let f32_tif = tmp.join("fluo_f32_01.tif");
    std::fs::write(
        &f32_tif,
        encode_tiff_f32(32, 32, 1, &f32_img, None).unwrap(),
    )
    .unwrap();
    let ov_prefix = tmp.join("f32_ov/run");
    let q_f32 = Command::new(hpc_bin())
        .args([
            "quantify",
            f32_tif.to_str().unwrap(),
            "--mode",
            "segment",
            "--mask-out-prefix",
            ov_prefix.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(q_f32.status.code(), Some(EXIT_OK));
    let q_f32_json: serde_json::Value = serde_json::from_slice(&q_f32.stdout).unwrap();
    let ov_png = q_f32_json["mask_artifacts"]["overlay_png_file"]
        .as_str()
        .unwrap();
    let dec_ov = pixelogy_codecs::decode_path(std::path::Path::new(ov_png)).unwrap();
    let bg_px = match &dec_ov.planes[0].pixels {
        pixelogy_codecs::types::PixelBuffer::U8(v) => v[0],
        _ => panic!("expected u8 PNG"),
    };
    assert!(
        bg_px >= 20,
        "Float32 [0..1] overlay background pixel ({bg_px}) should be ~26 (0.10*255), NOT 0!"
    );

    // 4. `v2 physio --assay plant` 16-bit and float32 [0..1] RGB leaf scaling
    let mut leaf_u16 = vec![64_000u16; 48 * 48 * 3]; // white background
    let mut leaf_f32 = vec![0.98f32; 48 * 48 * 3];
    for y in 10..38 {
        for x in 10..38 {
            let idx = (y * 48 + x) * 3;
            // Healthy green leaf
            leaf_u16[idx] = 8_000;
            leaf_u16[idx + 1] = 45_000;
            leaf_u16[idx + 2] = 8_000;

            leaf_f32[idx] = 0.12;
            leaf_f32[idx + 1] = 0.70;
            leaf_f32[idx + 2] = 0.12;
        }
    }
    let leaf_u16_path = tmp.join("leaf_u16.tif");
    let leaf_f32_path = tmp.join("leaf_f32.tif");
    std::fs::write(
        &leaf_u16_path,
        encode_tiff_u16(48, 48, 3, &leaf_u16, None).unwrap(),
    )
    .unwrap();
    std::fs::write(
        &leaf_f32_path,
        encode_tiff_f32(48, 48, 3, &leaf_f32, None).unwrap(),
    )
    .unwrap();

    for leaf_path in [&leaf_u16_path, &leaf_f32_path] {
        let plant = Command::new(hpc_bin())
            .args([
                "v2",
                "physio",
                "--assay",
                "plant",
                "--secondary",
                leaf_path.to_str().unwrap(),
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            plant.status.code(),
            Some(EXIT_OK),
            "plant failed for {}: {}",
            leaf_path.display(),
            String::from_utf8_lossy(&plant.stderr)
        );
        let pj: serde_json::Value = serde_json::from_slice(&plant.stdout).unwrap();
        assert!(
            pj["result"]["leaf"]["leaf_area_px"].as_u64().unwrap() >= 500,
            "Leaf area must be detected properly on {}: {pj}",
            leaf_path.display()
        );
        assert!(
            pj["result"]["leaf"]["healthy_pct"].as_f64().unwrap() >= 80.0,
            "Healthy green leaf fraction must be high on {}: {pj}",
            leaf_path.display()
        );
    }

    // 5. `v2 preclinical --assay tumor3d` missing `--mask` error hint uses `tumor3d` (not `tumor-3d`)
    let tum_err = Command::new(hpc_bin())
        .args([
            "v2",
            "preclinical",
            "--assay",
            "tumor3d",
            multi_tif.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(tum_err.status.code(), Some(EXIT_USAGE_OR_SCHEMA));
    let tum_stderr = String::from_utf8_lossy(&tum_err.stderr);
    assert!(
        tum_stderr.contains("preclinical --assay tumor3d requires --mask"),
        "Expected corrected `tumor3d` error hint, got: {tum_stderr}"
    );

    // 6. `slurm.rs`: fractional memory (`64.5G`) & malformed `SLURM_ARRAY_TASK_COUNT`
    let mut env_frac = BTreeMap::new();
    env_frac.insert("SLURM_MEM_PER_NODE", "64.5G");
    let res_frac = detect_slurm_resources(
        |k| env_frac.get(k).map(|v| (*v).to_string()),
        None,
        None,
        None,
        None,
    )
    .unwrap();
    assert_eq!(res_frac.raw_slurm_mem_mb, Some(66_048));
    assert_eq!(res_frac.memory_limit_mb, Some(52_838));

    for bad_count in ["abc", "0", "-4"] {
        let mut env_bad = BTreeMap::new();
        env_bad.insert("SLURM_ARRAY_TASK_COUNT", bad_count);
        let err = detect_slurm_resources(
            |k| env_bad.get(k).map(|v| (*v).to_string()),
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert_eq!(
            err.exit_code(),
            EXIT_USAGE_OR_SCHEMA,
            "Malformed SLURM_ARRAY_TASK_COUNT='{bad_count}' must fail with exit 2"
        );
    }

    // 7. Actionable human-readable stdout on `v2 objects3d` (includes counts and calibration status)
    let obj_human = Command::new(hpc_bin())
        .args(["v2", "objects3d", multi_tif.to_str().unwrap()])
        .output()
        .unwrap();
    assert_eq!(obj_human.status.code(), Some(EXIT_OK));
    let obj_txt = String::from_utf8_lossy(&obj_human.stdout);
    assert!(
        obj_txt.contains("objects=") && obj_txt.contains("uncalibrated"),
        "Expected actionable human stdout on v2 objects3d, got: {obj_txt}"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
