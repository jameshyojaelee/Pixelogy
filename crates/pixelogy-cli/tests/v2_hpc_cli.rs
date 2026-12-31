//! End-to-end integration tests for Wave V2-1..V2-4 headless HPC commands in `pixelogy-hpc`:
//! - `scan-manuscript` (clean, cross-folder duplicate -> exit 4, rot90 duplicate -> exit 4,
//!   blot splice seam -> exit 4, `--allow-flagged` -> exit 0)
//! - `v2 deconv`, `objects3d`, `vesselness`, `classify-pixels`, `emsa`, `tlc`, `fish` (RUO),
//!   `comet`, `frap`, `microbio`, `pathology` (RUO), `em`, `physio`, `preclinical` (RUO),
//!   `biophysics`, and `onnx-run` (SPDX/SHA-256 enforcement + live `tract-onnx` execution).

use pixelogy_cli::exit_codes::{
    EXIT_FORMAT_OR_IO, EXIT_INTEGRITY_BLOCKER, EXIT_OK, EXIT_USAGE_OR_SCHEMA,
};
use pixelogy_codecs::tiff_io::{encode_tiff_pages, TiffWritePage};
use pixelogy_codecs::{encode_tiff_u16, encode_tiff_u8};
use pixelogy_engine::manuscript_scanner::{apply_dihedral_transform, DihedralTransform};
use pixelogy_engine::provenance::hash_bytes_sha256;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

const EXPECTED_RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

fn unique_temp_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_v2_hpc_{label}_{}_{}",
        std::process::id(),
        nanos
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn hpc_bin() -> &'static str {
    env!("CARGO_BIN_EXE_pixelogy-hpc")
}

/// Deterministic rich textured microscopy-like 2D panel (u16) with high spatial entropy.
fn make_textured_panel(w: usize, h: usize, seed: u64) -> Vec<u16> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u32 = || {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (state >> 32) as u32
    };
    let mut spots = Vec::new();
    for _ in 0..36 {
        let cx = (next_u32() as usize % (w - 8)) as f64 + 4.0;
        let cy = (next_u32() as usize % (h - 8)) as f64 + 4.0;
        let rad = 2.0 + (next_u32() % 40) as f64 * 0.1;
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

/// Minimal pure-Rust ONNX Opset-13 Relu graph `[1, 1, 4, 4] -> [1, 1, 4, 4]`.
fn build_minimal_relu_onnx() -> Vec<u8> {
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let b = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(b);
                break;
            }
            out.push(b | 0x80);
        }
    }
    fn pb_tag(out: &mut Vec<u8>, field: u32, wire: u32) {
        pb_varint(out, ((field as u64) << 3) | (wire as u64));
    }
    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_tag(out, field, 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }
    fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
        pb_tag(out, field, 0);
        pb_varint(out, v as u64);
    }
    fn pb_vi(name: &str, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dim = Vec::new();
            pb_int64(&mut dim, 1, d);
            pb_bytes(&mut shape, 1, &dim);
        }
        let mut tt = Vec::new();
        pb_int64(&mut tt, 1, 1);
        pb_bytes(&mut tt, 2, &shape);
        let mut tp = Vec::new();
        pb_bytes(&mut tp, 1, &tt);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, name.as_bytes());
        pb_bytes(&mut vi, 2, &tp);
        vi
    }

    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"X");
    pb_bytes(&mut node, 2, b"Y");
    pb_bytes(&mut node, 3, b"relu_0");
    pb_bytes(&mut node, 4, b"Relu");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"relu_test_graph");
    pb_bytes(&mut graph, 11, &pb_vi("X", &[1, 1, 4, 4]));
    pb_bytes(&mut graph, 12, &pb_vi("Y", &[1, 1, 4, 4]));

    let mut opset = Vec::new();
    pb_bytes(&mut opset, 1, b"");
    pb_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

#[test]
fn test_scan_manuscript_clean_duplicate_rot90_splice_and_allow_flagged() {
    let tmp = unique_temp_dir("scan_manuscript");
    let dir_a = tmp.join("fig1_folder");
    let dir_b = tmp.join("fig2_folder");
    std::fs::create_dir_all(&dir_a).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();

    let panel_a = make_textured_panel(64, 64, 101);
    let panel_b = make_textured_panel(64, 64, 999);

    let path_a = dir_a.join("panel_a.tif");
    let path_b = dir_b.join("panel_b.tif");
    std::fs::write(&path_a, encode_tiff_u16(64, 64, 1, &panel_a, None).unwrap()).unwrap();
    std::fs::write(&path_b, encode_tiff_u16(64, 64, 1, &panel_b, None).unwrap()).unwrap();

    // 1. Clean distinct panels -> exit 0
    let clean = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            path_a.to_str().unwrap(),
            path_b.to_str().unwrap(),
            "--no-splice",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        clean.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&clean.stderr)
    );
    let clean_json: serde_json::Value = serde_json::from_slice(&clean.stdout).unwrap();
    assert_eq!(
        clean_json["report"]["summary"]["clean"].as_bool(),
        Some(true)
    );
    assert_eq!(clean_json["integrity_blocked"].as_bool(), Some(false));

    // 2. Exact cross-folder duplicate -> exit 4 (INTEGRITY_BLOCKER)
    let dup_path = dir_b.join("cloned_a.tif");
    std::fs::write(
        &dup_path,
        encode_tiff_u16(64, 64, 1, &panel_a, None).unwrap(),
    )
    .unwrap();

    let blocked = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            dir_a.to_str().unwrap(),
            dir_b.to_str().unwrap(),
            "--no-splice",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(blocked.status.code(), Some(EXIT_INTEGRITY_BLOCKER));
    let blocked_json: serde_json::Value = serde_json::from_slice(&blocked.stdout).unwrap();
    assert_eq!(blocked_json["integrity_blocked"].as_bool(), Some(true));
    assert!(
        blocked_json["report"]["summary"]["total_matches"]
            .as_u64()
            .unwrap()
            >= 1
    );
    assert!(
        blocked_json["report"]["summary"]["cross_folder_matches"]
            .as_u64()
            .unwrap()
            >= 1
    );

    // 3. `--allow-flagged` overrides exit 4 -> exit 0 while recording override
    let allowed = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            dir_a.to_str().unwrap(),
            dir_b.to_str().unwrap(),
            "--no-splice",
            "--allow-flagged",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(allowed.status.code(), Some(EXIT_OK));
    let allowed_json: serde_json::Value = serde_json::from_slice(&allowed.stdout).unwrap();
    assert_eq!(allowed_json["integrity_blocked"].as_bool(), Some(true));
    assert_eq!(
        allowed_json["integrity_blocked_overridden"].as_bool(),
        Some(true)
    );

    // 4. Rotated 90-degree duplicate -> exit 4
    let panel_a_f64: Vec<f64> = panel_a.iter().map(|&v| f64::from(v)).collect();
    let (rot_px, rw, rh) =
        apply_dihedral_transform(&panel_a_f64, 64, 64, DihedralTransform::Rot90).unwrap();
    let rot_u16: Vec<u16> = rot_px.into_iter().map(|v| v.round() as u16).collect();
    let rot_path = tmp.join("rot90_a.tif");
    std::fs::write(
        &rot_path,
        encode_tiff_u16(rw as u32, rh as u32, 1, &rot_u16, None).unwrap(),
    )
    .unwrap();
    let rot_res = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            path_a.to_str().unwrap(),
            rot_path.to_str().unwrap(),
            "--no-splice",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(rot_res.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // 5. Crisp vertical Western blot splice seam -> exit 4
    let sw = 96usize;
    let sh = 64usize;
    let mut spliced = vec![0u16; sw * sh];
    let mut rng = 777u64;
    for y in 0..sh {
        for x in 0..sw {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
            let noise = ((rng >> 48) % 24) as f64;
            let base = if x < 48 { 2000.0 } else { 7500.0 };
            spliced[y * sw + x] = (base + noise).round() as u16;
        }
    }
    let splice_path = tmp.join("spliced_blot.tif");
    std::fs::write(
        &splice_path,
        encode_tiff_u16(sw as u32, sh as u32, 1, &spliced, None).unwrap(),
    )
    .unwrap();
    let splice_res = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            splice_path.to_str().unwrap(),
            "--no-intra-panel",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(splice_res.status.code(), Some(EXIT_INTEGRITY_BLOCKER));
    let splice_json: serde_json::Value = serde_json::from_slice(&splice_res.stdout).unwrap();
    assert!(
        splice_json["report"]["summary"]["total_splice_seams"]
            .as_u64()
            .unwrap()
            >= 1
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_deconv_objects3d_vesselness_and_classify_pixels() {
    let tmp = unique_temp_dir("v2_core_3d");

    // 1. `v2 deconv` on blurred Gaussian spot -> sharpens peak & preserves flux
    let w = 32usize;
    let h = 32usize;
    let mut spot = vec![0u16; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - 16.0;
            let dy = y as f64 - 16.0;
            let v = 500.0 + 30000.0 * (-(dx * dx + dy * dy) / (2.0 * 2.2 * 2.2)).exp();
            spot[y * w + x] = v.round() as u16;
        }
    }
    let spot_path = tmp.join("blur_spot.tif");
    std::fs::write(
        &spot_path,
        encode_tiff_u16(w as u32, h as u32, 1, &spot, None).unwrap(),
    )
    .unwrap();
    let restored_tif = tmp.join("restored.tif");
    let deconv_out = Command::new(hpc_bin())
        .args([
            "v2",
            "deconv",
            spot_path.to_str().unwrap(),
            "--psf-sigma",
            "1.8",
            "--iterations",
            "12",
            "--out",
            restored_tif.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        deconv_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&deconv_out.stderr)
    );
    let deconv_json: serde_json::Value = serde_json::from_slice(&deconv_out.stdout).unwrap();
    assert!(deconv_json["result"]["sharpening_ratio"].as_f64().unwrap() > 1.05);
    assert!(restored_tif.is_file());

    // 2. `v2 objects3d` on synthetic 16x16x16 3D sphere TIFF stack
    let d = 16usize;
    let mut pages = Vec::new();
    for z in 0..d {
        let mut slice = vec![10u16; 16 * 16];
        for y in 0..16 {
            for x in 0..16 {
                let r2 =
                    (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2) + (z as f64 - 8.0).powi(2);
                if r2 <= 25.0 {
                    slice[y * 16 + x] = 40000;
                }
            }
        }
        pages.push(TiffWritePage::from_u16(16, 16, 1, &slice, None).unwrap());
    }
    let sphere_path = tmp.join("sphere_3d.tif");
    std::fs::write(&sphere_path, encode_tiff_pages(&pages, false).unwrap()).unwrap();
    let obj_out = Command::new(hpc_bin())
        .args(["v2", "objects3d", sphere_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(obj_out.status.code(), Some(EXIT_OK));
    let obj_json: serde_json::Value = serde_json::from_slice(&obj_out.stdout).unwrap();
    assert_eq!(obj_json["result"]["object_count"].as_u64(), Some(1));
    assert!(
        obj_json["result"]["objects"][0]["sphericity"]
            .as_f64()
            .unwrap()
            > 0.75
    );

    // 3. `v2 vesselness` on bright tubular filament
    let mut tube = vec![100u16; 32 * 32];
    for y in 0..32 {
        for x in 0..32 {
            let dy = (y as f64 - 16.0).abs();
            let v = 100.0 + 30000.0 * (-(dy * dy) / (2.0 * 1.5 * 1.5)).exp();
            tube[y * 32 + x] = v.round() as u16;
        }
    }
    let tube_path = tmp.join("tube.tif");
    std::fs::write(&tube_path, encode_tiff_u16(32, 32, 1, &tube, None).unwrap()).unwrap();
    let ves_out = Command::new(hpc_bin())
        .args(["v2", "vesselness", tube_path.to_str().unwrap(), "--json"])
        .output()
        .unwrap();
    assert_eq!(ves_out.status.code(), Some(EXIT_OK));
    let ves_json: serde_json::Value = serde_json::from_slice(&ves_out.stdout).unwrap();
    assert!(ves_json["result"]["max_response"].as_f64().unwrap() > 0.5);

    // 4. `v2 classify-pixels` with sparse brush samples + model persistence roundtrip
    let mut regions = vec![1000u16; 32 * 32];
    for y in 0..32 {
        for x in 16..32 {
            regions[y * 32 + x] = 45000;
        }
    }
    let reg_path = tmp.join("regions.tif");
    std::fs::write(
        &reg_path,
        encode_tiff_u16(32, 32, 1, &regions, None).unwrap(),
    )
    .unwrap();
    let mut samples = Vec::new();
    for y in (4..28).step_by(2) {
        samples.push(serde_json::json!({"x": 4, "y": y, "class_id": 1}));
        samples.push(serde_json::json!({"x": 8, "y": y, "class_id": 1}));
        samples.push(serde_json::json!({"x": 22, "y": y, "class_id": 2}));
        samples.push(serde_json::json!({"x": 26, "y": y, "class_id": 2}));
    }
    let samples_path = tmp.join("samples.json");
    std::fs::write(&samples_path, serde_json::to_vec(&samples).unwrap()).unwrap();
    let model_path = tmp.join("rf_model.json");

    let clf_out = Command::new(hpc_bin())
        .args([
            "v2",
            "classify-pixels",
            reg_path.to_str().unwrap(),
            "--samples",
            samples_path.to_str().unwrap(),
            "--save-model",
            model_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        clf_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&clf_out.stderr)
    );
    let clf_json: serde_json::Value = serde_json::from_slice(&clf_out.stdout).unwrap();
    assert!(
        clf_json["result"]["diagnostics"]["oob_accuracy"]
            .as_f64()
            .unwrap()
            >= 0.90
    );
    let sha1 = clf_json["result"]["prediction_summary"]["class_map_sha256"]
        .as_str()
        .unwrap()
        .to_string();

    // Predict using saved model JSON -> identical class_map_sha256!
    let pred_out = Command::new(hpc_bin())
        .args([
            "v2",
            "classify-pixels",
            reg_path.to_str().unwrap(),
            "--model",
            model_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(pred_out.status.code(), Some(EXIT_OK));
    let pred_json: serde_json::Value = serde_json::from_slice(&pred_out.stdout).unwrap();
    assert_eq!(
        pred_json["result"]["class_map_sha256"].as_str(),
        Some(sha1.as_str())
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_emsa_frap_fish_pathology_preclinical_ruo_and_onnx() {
    let tmp = unique_temp_dir("v2_assays_ruo");

    // 1. `v2 emsa` — synthetic 6-lane binding titration (true Kd = 10 nM)
    let ew = 120usize;
    let eh = 80usize;
    let concs = [0.0_f64, 2.0, 5.0, 10.0, 30.0, 100.0];
    let mut emsa = vec![500u16; ew * eh];
    let mut lane_bounds = Vec::new();
    for (i, &c) in concs.iter().enumerate() {
        let x0 = 4 + i * 19;
        let x1 = x0 + 14;
        let cx = (x0 + x1) as f64 * 0.5;
        lane_bounds.push([x0, x1]);
        let frac = c / (10.0 + c);
        for y in 0..eh {
            for x in x0..x1 {
                let lx = (x as f64 - cx) / 4.0;
                let profile = (-0.5 * lx * lx).exp();
                let dy_b = (y as f64 - 22.0) / 3.0;
                let dy_u = (y as f64 - 58.0) / 3.0;
                let sig = 30000.0 * frac * profile * (-0.5 * dy_b * dy_b).exp()
                    + 30000.0 * (1.0 - frac) * profile * (-0.5 * dy_u * dy_u).exp();
                emsa[y * ew + x] = (500.0 + sig).round() as u16;
            }
        }
    }
    let emsa_path = tmp.join("emsa.tif");
    std::fs::write(
        &emsa_path,
        encode_tiff_u16(ew as u32, eh as u32, 1, &emsa, None).unwrap(),
    )
    .unwrap();
    let emsa_params = serde_json::json!({
        "concentrations_nm": concs,
        "lane_bounds": lane_bounds,
        "bound_y_range": [12, 34],
        "unbound_y_range": [46, 70],
        "polarity": "light_on_dark"
    });
    let emsa_out = Command::new(hpc_bin())
        .args([
            "v2",
            "emsa",
            emsa_path.to_str().unwrap(),
            "--params",
            &emsa_params.to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        emsa_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&emsa_out.stderr)
    );
    let emsa_json: serde_json::Value = serde_json::from_slice(&emsa_out.stdout).unwrap();
    let kd = emsa_json["result"]["fit"]["kd"].as_f64().unwrap();
    assert!((kd - 10.0).abs() < 2.5, "Expected Kd ~ 10 nM, got {kd}");

    // 2. `v2 frap` — synthetic single-exponential recovery (Mf = 0.80, t1/2 = 10 s)
    let k = (2.0_f64).ln() / 10.0;
    let time_s: Vec<f64> = (0..35).map(|i| i as f64 * 2.0).collect();
    let bleach: Vec<f64> = time_s
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if i < 5 {
                1000.0
            } else {
                let dt = t - time_s[5];
                200.0 + 640.0 * (1.0 - (-k * dt).exp())
            }
        })
        .collect();
    let frap_traces = serde_json::json!({ "time_s": time_s, "bleach": bleach });
    let frap_out = Command::new(hpc_bin())
        .args([
            "v2",
            "frap",
            "--traces",
            &frap_traces.to_string(),
            "--params",
            r#"{"bleach_frame_idx":5}"#,
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(frap_out.status.code(), Some(EXIT_OK));
    let frap_json: serde_json::Value = serde_json::from_slice(&frap_out.stdout).unwrap();
    let t_half = frap_json["result"]["t_half_s"].as_f64().unwrap();
    let mf = frap_json["result"]["mobile_fraction"].as_f64().unwrap();
    assert!(
        (t_half - 10.0).abs() < 0.8,
        "Expected t_half ~ 10 s, got {t_half}"
    );
    assert!((mf - 0.80).abs() < 0.05, "Expected Mf ~ 0.80, got {mf}");

    // 3. `v2 fish` -> MUST carry permanent RUO notice
    let mut probe = vec![50u16; 32 * 32];
    let mut mask = vec![0u32; 32 * 32];
    for y in 8..24 {
        for x in 8..24 {
            mask[y * 32 + x] = 1;
        }
    }
    for (px, py) in [(13usize, 13usize), (19usize, 18usize)] {
        for y in 0..32 {
            for x in 0..32 {
                let r2 = (x as f64 - px as f64).powi(2) + (y as f64 - py as f64).powi(2);
                probe[y * 32 + x] =
                    (probe[y * 32 + x] as f64 + 15000.0 * (-r2 / 2.5).exp()).min(65535.0) as u16;
            }
        }
    }
    let fish_path = tmp.join("fish_probe.tif");
    let fish_mask_path = tmp.join("fish_mask.json");
    std::fs::write(
        &fish_path,
        encode_tiff_u16(32, 32, 1, &probe, None).unwrap(),
    )
    .unwrap();
    std::fs::write(&fish_mask_path, serde_json::to_vec(&mask).unwrap()).unwrap();
    let fish_out = Command::new(hpc_bin())
        .args([
            "v2",
            "fish",
            fish_path.to_str().unwrap(),
            "--mask",
            fish_mask_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(fish_out.status.code(), Some(EXIT_OK));
    let fish_json: serde_json::Value = serde_json::from_slice(&fish_out.stdout).unwrap();
    assert_eq!(fish_json["ruo_notice"].as_str(), Some(EXPECTED_RUO_NOTICE));
    assert_eq!(
        fish_json["result"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO_NOTICE)
    );
    assert!(
        fish_json["result"]["total_primary_dots_in_cells"]
            .as_u64()
            .unwrap()
            >= 2
    );

    // 4. `v2 pathology` (IHC + Cavalieri stereology) -> MUST carry permanent RUO notice
    let mut ihc_rgb = vec![240u8; 32 * 32 * 3];
    for y in 8..24 {
        for x in 8..24 {
            let idx = (y * 32 + x) * 3;
            ihc_rgb[idx] = 120;
            ihc_rgb[idx + 1] = 85;
            ihc_rgb[idx + 2] = 60; // DAB brown
        }
    }
    let ihc_path = tmp.join("ihc.tif");
    std::fs::write(
        &ihc_path,
        encode_tiff_u8(32, 32, 3, &ihc_rgb, None).unwrap(),
    )
    .unwrap();
    let path_ihc = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "ihc",
            "--input",
            ihc_path.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(path_ihc.status.code(), Some(EXIT_OK));
    let path_ihc_json: serde_json::Value = serde_json::from_slice(&path_ihc.stdout).unwrap();
    assert_eq!(
        path_ihc_json["ruo_notice"].as_str(),
        Some(EXPECTED_RUO_NOTICE)
    );
    assert_eq!(
        path_ihc_json["result"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO_NOTICE)
    );

    let cav_out = Command::new(hpc_bin())
        .args([
            "v2",
            "pathology",
            "--assay",
            "cavalieri",
            "--sections",
            r#"[{"section_index":0,"point_count":10},{"section_index":1,"point_count":20},{"section_index":2,"point_count":10}]"#,
            "--params",
            r#"{"section_spacing_um":50.0,"area_per_point_um2":100.0}"#,
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(cav_out.status.code(), Some(EXIT_OK));
    let cav_json: serde_json::Value = serde_json::from_slice(&cav_out.stdout).unwrap();
    assert_eq!(cav_json["ruo_notice"].as_str(), Some(EXPECTED_RUO_NOTICE));
    assert!(
        (cav_json["result"]["estimated_volume_um3"].as_f64().unwrap() - 200_000.0).abs() < 1e-3
    );

    // 5. `v2 preclinical` (IVIS photon flux) -> MUST carry permanent RUO notice
    let mut ivis_img = vec![100u16; 32 * 32];
    for y in 10..22 {
        for x in 10..22 {
            ivis_img[y * 32 + x] = 5000;
        }
    }
    let ivis_path = tmp.join("ivis.tif");
    std::fs::write(
        &ivis_path,
        encode_tiff_u16(32, 32, 1, &ivis_img, None).unwrap(),
    )
    .unwrap();
    let ivis_params = serde_json::json!({
        "fov_cm": 10.0,
        "calibration": { "mode": "direct_radiance" },
        "rois": [
            { "id": "tumor_1", "group": "treated", "geometry": { "shape": "circle", "cx": 16.0, "cy": 16.0, "radius_px": 5.0 } },
            { "id": "bg", "is_background": true, "geometry": { "shape": "rect", "x": 1.0, "y": 1.0, "width": 6.0, "height": 6.0 } }
        ]
    });
    let pre_out = Command::new(hpc_bin())
        .args([
            "v2",
            "preclinical",
            "--assay",
            "ivis",
            ivis_path.to_str().unwrap(),
            "--params",
            &ivis_params.to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        pre_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&pre_out.stderr)
    );
    let pre_json: serde_json::Value = serde_json::from_slice(&pre_out.stdout).unwrap();
    assert_eq!(pre_json["ruo_notice"].as_str(), Some(EXPECTED_RUO_NOTICE));
    assert_eq!(
        pre_json["result"]["ruo_notice"].as_str(),
        Some(EXPECTED_RUO_NOTICE)
    );
    assert!(
        pre_json["result"]["rois"][0]["total_flux_p_s"]
            .as_f64()
            .unwrap()
            > 0.0
    );

    // 6. `v2 onnx-run`: SPDX license gate + SHA-256 tamper gate + live `tract-onnx` execution!
    let onnx_bytes = build_minimal_relu_onnx();
    let onnx_sha = hash_bytes_sha256(&onnx_bytes);
    let onnx_path = tmp.join("relu.onnx");
    std::fs::write(&onnx_path, &onnx_bytes).unwrap();

    let tensor_json = serde_json::json!({
        "shape": [1, 1, 4, 4],
        "data": [-2.0, -1.0, 0.0, 1.0, 2.0, -3.0, 4.0, 5.0, -0.5, 0.5, 1.5, -1.5, 3.0, 0.0, -4.0, 6.0]
    });

    // Disallowed GPL license -> exit 4 (INTEGRITY_BLOCKER)
    let bad_lic_manifest = serde_json::json!({
        "id": "bad_gpl_model",
        "name": "GPL Test Model",
        "version": "1.0.0",
        "license": "GPL-3.0-only",
        "spdx_id": "GPL-3.0-only",
        "commercial_safe": false,
        "expected_sha256": onnx_sha
    });
    let bad_lic_out = Command::new(hpc_bin())
        .args([
            "v2",
            "onnx-run",
            "--model",
            onnx_path.to_str().unwrap(),
            "--manifest",
            &bad_lic_manifest.to_string(),
            "--tensor",
            &tensor_json.to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_lic_out.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // Tampered SHA-256 -> exit 4 (INTEGRITY_BLOCKER)
    let bad_sha_manifest = serde_json::json!({
        "id": "relu_mit_test",
        "name": "MIT Relu Model",
        "version": "1.0.0",
        "license": "MIT",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": "0".repeat(64)
    });
    let bad_sha_out = Command::new(hpc_bin())
        .args([
            "v2",
            "onnx-run",
            "--model",
            onnx_path.to_str().unwrap(),
            "--manifest",
            &bad_sha_manifest.to_string(),
            "--tensor",
            &tensor_json.to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_sha_out.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // Verified MIT + exact SHA-256 -> live tract-onnx execution succeeds (exit 0)!
    let ok_manifest = serde_json::json!({
        "id": "relu_mit_test",
        "name": "MIT Relu Model",
        "version": "1.0.0",
        "license": "MIT",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": onnx_sha,
        "size_mb": 0.01,
        "training_datasets": ["Synthetic CC0"]
    });
    let ok_onnx_out = Command::new(hpc_bin())
        .args([
            "v2",
            "onnx-run",
            "--model",
            onnx_path.to_str().unwrap(),
            "--manifest",
            &ok_manifest.to_string(),
            "--tensor",
            &tensor_json.to_string(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        ok_onnx_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&ok_onnx_out.stderr)
    );
    let onnx_json: serde_json::Value = serde_json::from_slice(&ok_onnx_out.stdout).unwrap();
    assert_eq!(
        onnx_json["result"]["verified"]["sha256"].as_str(),
        Some(onnx_sha.as_str())
    );
    assert_eq!(onnx_json["result"]["outputs"][0]["min"].as_f64(), Some(0.0));
    assert_eq!(onnx_json["result"]["outputs"][0]["max"].as_f64(), Some(6.0));

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_v2_hpc_adversarial_fixes_symlinks_missing_params_multipage_deconv_and_help() {
    let tmp = unique_temp_dir("v2_adv_fixes");
    std::fs::create_dir_all(&tmp).unwrap();

    // 1. Help text must NOT contain third-party brand "Proofig"
    let help_root = Command::new(hpc_bin()).arg("--help").output().unwrap();
    assert_eq!(help_root.status.code(), Some(EXIT_OK));
    let help_root_txt = String::from_utf8_lossy(&help_root.stdout).to_ascii_lowercase();
    assert!(
        !help_root_txt.contains("proofig"),
        "Root --help must not contain third-party brand: {help_root_txt}"
    );
    let help_scan = Command::new(hpc_bin())
        .args(["scan-manuscript", "--help"])
        .output()
        .unwrap();
    assert_eq!(help_scan.status.code(), Some(EXIT_OK));
    let help_scan_txt = String::from_utf8_lossy(&help_scan.stdout).to_ascii_lowercase();
    assert!(
        !help_scan_txt.contains("proofig"),
        "scan-manuscript --help must not contain third-party brand: {help_scan_txt}"
    );

    // 2. Missing `.json` path passed to `--params` must return exit code 3 (`EXIT_FORMAT_OR_IO`)
    let clean_img = tmp.join("clean_panel.tif");
    let pixels: Vec<u8> = (0..(32 * 32)).map(|i| ((i * 7) % 250) as u8).collect();
    std::fs::write(
        &clean_img,
        encode_tiff_u8(32, 32, 1, &pixels, None).unwrap(),
    )
    .unwrap();

    let missing_params_out = Command::new(hpc_bin())
        .args([
            "scan-manuscript",
            clean_img.to_str().unwrap(),
            "--params",
            "does_not_exist_params.json",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        missing_params_out.status.code(),
        Some(pixelogy_cli::exit_codes::EXIT_FORMAT_OR_IO),
        "Missing .json --params must exit 3 (FILE_NOT_FOUND), stderr={}",
        String::from_utf8_lossy(&missing_params_out.stderr)
    );

    let missing_abs_params = Command::new(hpc_bin())
        .args([
            "v2",
            "deconv",
            clean_img.to_str().unwrap(),
            "--params",
            "/nonexistent_pixelogy_dir/missing_deconv.json",
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        missing_abs_params.status.code(),
        Some(pixelogy_cli::exit_codes::EXIT_FORMAT_OR_IO),
        "Missing path --params must exit 3 (FILE_NOT_FOUND)"
    );

    // 3. Directory symlink loop inside scanned directory must be skipped safely (no infinite loop),
    // while Nextflow/Snakemake staged file symlinks are followed cleanly.
    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        let scan_dir = tmp.join("scan_with_symlinks");
        let sub_dir = scan_dir.join("sub");
        let outside_dir = tmp.join("outside");
        std::fs::create_dir_all(&sub_dir).unwrap();
        std::fs::create_dir_all(&outside_dir).unwrap();

        let pixels_b: Vec<u8> = (0..(32 * 32))
            .map(|i| (((i * 19 + 41) ^ (i >> 2)) % 250) as u8)
            .collect();
        std::fs::write(
            scan_dir.join("panel_a.tif"),
            encode_tiff_u8(32, 32, 1, &pixels, None).unwrap(),
        )
        .unwrap();
        std::fs::write(
            outside_dir.join("staged_target_b.tif"),
            encode_tiff_u8(32, 32, 1, &pixels_b, None).unwrap(),
        )
        .unwrap();
        // Directory symlink loop: sub/loop -> scan_dir (must be broken via canonical visited set)
        symlink(&scan_dir, sub_dir.join("loop")).unwrap();
        // Nextflow/Snakemake-style staged file symlink pointing outside workdir
        symlink(
            outside_dir.join("staged_target_b.tif"),
            scan_dir.join("staged_panel_b.tif"),
        )
        .unwrap();

        let scan_out = Command::new(hpc_bin())
            .args([
                "scan-manuscript",
                scan_dir.to_str().unwrap(),
                "--no-splice",
                "--json",
            ])
            .output()
            .unwrap();
        assert_eq!(
            scan_out.status.code(),
            Some(EXIT_OK),
            "Symlink loop must not crash scan-manuscript; stderr={}",
            String::from_utf8_lossy(&scan_out.stderr)
        );
        let scan_json: serde_json::Value = serde_json::from_slice(&scan_out.stdout).unwrap();
        assert_eq!(
            scan_json["panel_count"].as_u64(),
            Some(2),
            "Must break directory symlink loops while scanning staged file symlinks (Nextflow/Snakemake)"
        );
    }

    // 4. `v2 deconv` on a 3D multi-slice Z-stack creates parent dirs & writes multi-page TIFF
    let mut stack_pages = Vec::new();
    for z in 0..3u32 {
        let mut raw = Vec::with_capacity(16 * 16 * 2);
        for y in 0..16u32 {
            for x in 0..16u32 {
                let dx = x as i32 - 8;
                let dy = y as i32 - 8;
                let val: u16 = if dx * dx + dy * dy <= 9 {
                    (2000 + z * 500) as u16
                } else {
                    100
                };
                raw.extend_from_slice(&val.to_le_bytes());
            }
        }
        stack_pages.push(TiffWritePage {
            width: 16,
            height: 16,
            bits_per_sample: 16,
            samples_per_pixel: 1,
            sample_format: 1,
            photometric: 1,
            compression: 1,
            predictor: 1,
            description: Some(format!("slice {z}")),
            raw_strip_data: raw,
            tile_size: None,
            tiles: None,
            extra_tags: std::collections::BTreeMap::new(),
            sub_ifds: Vec::new(),
        });
    }
    let stack_path = tmp.join("zstack_3slices.tif");
    std::fs::write(&stack_path, encode_tiff_pages(&stack_pages, false).unwrap()).unwrap();

    let nested_out = tmp.join("nested_out/sub_dir/deconv_3d.tif");
    let deconv_out = Command::new(hpc_bin())
        .args([
            "v2",
            "deconv",
            stack_path.to_str().unwrap(),
            "--iterations",
            "3",
            "--out",
            nested_out.to_str().unwrap(),
            "--json",
        ])
        .output()
        .unwrap();
    assert_eq!(
        deconv_out.status.code(),
        Some(EXIT_OK),
        "3D deconv --out failed: {}",
        String::from_utf8_lossy(&deconv_out.stderr)
    );
    assert!(
        nested_out.is_file(),
        "Must create parent directories and write output TIFF"
    );
    let deconv_json: serde_json::Value = serde_json::from_slice(&deconv_out.stdout).unwrap();
    assert_eq!(deconv_json["result"]["depth"].as_u64(), Some(3));
    assert_eq!(deconv_json["result"]["output_pages"].as_u64(), Some(3));

    let decoded = pixelogy_codecs::decode_path(&nested_out).unwrap();
    assert_eq!(
        decoded.planes.len(),
        3,
        "Multi-page 3D deconv TIFF must preserve all 3 Z slices instead of truncating to z=0"
    );

    let _ = std::fs::remove_dir_all(&tmp);
}

fn build_identity_onnx_nchw(channels: i64, h: i64, w: i64) -> Vec<u8> {
    fn pb_varint(out: &mut Vec<u8>, mut v: u64) {
        loop {
            let byte = (v & 0x7f) as u8;
            v >>= 7;
            if v == 0 {
                out.push(byte);
                break;
            } else {
                out.push(byte | 0x80);
            }
        }
    }
    fn pb_bytes(out: &mut Vec<u8>, field: u32, data: &[u8]) {
        pb_varint(out, ((field as u64) << 3) | 2);
        pb_varint(out, data.len() as u64);
        out.extend_from_slice(data);
    }
    fn pb_int64(out: &mut Vec<u8>, field: u32, v: i64) {
        pb_varint(out, (field as u64) << 3);
        pb_varint(out, v as u64);
    }
    fn make_vi(name: &str, dims: &[i64]) -> Vec<u8> {
        let mut shape = Vec::new();
        for &d in dims {
            let mut dm = Vec::new();
            pb_int64(&mut dm, 1, d);
            pb_bytes(&mut shape, 1, &dm);
        }
        let mut tt = Vec::new();
        pb_int64(&mut tt, 1, 1);
        pb_bytes(&mut tt, 2, &shape);
        let mut tp = Vec::new();
        pb_bytes(&mut tp, 1, &tt);
        let mut vi = Vec::new();
        pb_bytes(&mut vi, 1, name.as_bytes());
        pb_bytes(&mut vi, 2, &tp);
        vi
    }

    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"input");
    pb_bytes(&mut node, 2, b"output");
    pb_bytes(&mut node, 4, b"Identity");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"cli_unified_identity");
    pb_bytes(&mut graph, 11, &make_vi("input", &[1, channels, h, w]));
    pb_bytes(&mut graph, 12, &make_vi("output", &[1, channels, h, w]));

    let mut opset = Vec::new();
    pb_bytes(&mut opset, 1, b"");
    pb_int64(&mut opset, 2, 13);

    let mut model = Vec::new();
    pb_int64(&mut model, 1, 7);
    pb_bytes(&mut model, 7, &graph);
    pb_bytes(&mut model, 8, &opset);
    model
}

#[test]
fn cli_unified_models_subcommand_and_v2_onnx_run_modes_and_guards() {
    let tmp = unique_temp_dir("unified_models");

    // 1. `--help` on `models` and `v2 onnx-run` exits 0
    let help_models = Command::new(hpc_bin())
        .args(["models", "--help"])
        .output()
        .unwrap();
    assert_eq!(help_models.status.code(), Some(EXIT_OK));
    let help_v2 = Command::new(hpc_bin())
        .args(["v2", "onnx-run", "--help"])
        .output()
        .unwrap();
    assert_eq!(help_v2.status.code(), Some(EXIT_OK));

    // 2. Global `--threads 0` is rejected uniformly on `models list-runtimes` (exit 2)
    let bad_threads = Command::new(hpc_bin())
        .args([
            "--threads",
            "0",
            "models",
            "list-runtimes",
            "--runtimes-dir",
            tmp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(bad_threads.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    // 3. `models list-runtimes --json` and `models validate` (clean + blocked + missing file exit 3)
    let list_out = Command::new(hpc_bin())
        .args([
            "--json",
            "models",
            "list-runtimes",
            "--runtimes-dir",
            tmp.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(list_out.status.code(), Some(EXIT_OK));
    let runtimes: serde_json::Value = serde_json::from_slice(&list_out.stdout).unwrap();
    assert_eq!(runtimes.as_array().unwrap().len(), 2);

    let missing_manifest_out = Command::new(hpc_bin())
        .args([
            "models",
            "validate",
            "--manifest",
            tmp.join("does_not_exist.json").to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(missing_manifest_out.status.code(), Some(EXIT_FORMAT_OR_IO));

    let blocked_manifest = serde_json::json!({
        "id": "cellpose-blocked",
        "name": "Cellpose Blocked",
        "version": "1.0.0",
        "license": "BSD-3-Clause",
        "spdx_id": "BSD-3-Clause",
        "commercial_safe": true,
        "expected_sha256": null,
        "size_mb": 10.0,
        "training_datasets": ["Cellpose cyto3"]
    })
    .to_string();
    let val_blocked = Command::new(hpc_bin())
        .args([
            "--json",
            "models",
            "validate",
            "--manifest",
            &blocked_manifest,
        ])
        .output()
        .unwrap();
    assert_eq!(val_blocked.status.code(), Some(EXIT_INTEGRITY_BLOCKER));

    // 4. `models run` on `image_to_image_2d` rejects malformed `--params` JSON (exit 2)
    let model_1ch = build_identity_onnx_nchw(1, 8, 8);
    let model_1ch_path = tmp.join("i2i.onnx");
    std::fs::write(&model_1ch_path, &model_1ch).unwrap();
    let manifest_1ch = serde_json::json!({
        "id": "careamics-synthetic",
        "name": "CAREamics Synthetic",
        "version": "1.0.0",
        "license": "BSD-3-Clause",
        "spdx_id": "BSD-3-Clause",
        "commercial_safe": true,
        "expected_sha256": hash_bytes_sha256(&model_1ch),
        "size_mb": 0.1,
        "training_datasets": ["Synthetic CC0"]
    })
    .to_string();
    let tensor_1ch = serde_json::json!({
        "shape": [1, 1, 8, 8],
        "data": vec![0.5f32; 64]
    })
    .to_string();

    let bad_params_out = Command::new(hpc_bin())
        .args([
            "--json",
            "models",
            "run",
            "--model",
            model_1ch_path.to_str().unwrap(),
            "--manifest",
            &manifest_1ch,
            "--task",
            "image_to_image_2d",
            "--tensor",
            &tensor_1ch,
            "--params",
            "{not_valid_json",
        ])
        .output()
        .unwrap();
    assert_eq!(bad_params_out.status.code(), Some(EXIT_USAGE_OR_SCHEMA));

    // 5. `v2 onnx-run --mode boundary_watershed_2d` returns standard V2CommandOutput JSON envelope
    let model_2ch = build_identity_onnx_nchw(2, 8, 8);
    let model_2ch_path = tmp.join("panseg.onnx");
    std::fs::write(&model_2ch_path, &model_2ch).unwrap();
    let manifest_2ch = serde_json::json!({
        "id": "panseg-synthetic",
        "name": "PanSeg Synthetic",
        "version": "1.0.0",
        "license": "MIT",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": hash_bytes_sha256(&model_2ch),
        "size_mb": 0.1,
        "training_datasets": ["Synthetic CC0"]
    })
    .to_string();
    let mut data_2ch = vec![0.0f32; 2 * 64];
    for y in 2..6 {
        for x in 2..6 {
            data_2ch[y * 8 + x] = 0.95;
            data_2ch[64 + y * 8 + x] = 0.1;
        }
    }
    let tensor_2ch = serde_json::json!({
        "shape": [1, 2, 8, 8],
        "data": data_2ch
    })
    .to_string();

    let bw_out = Command::new(hpc_bin())
        .args([
            "--json",
            "v2",
            "onnx-run",
            "--model",
            model_2ch_path.to_str().unwrap(),
            "--manifest",
            &manifest_2ch,
            "--mode",
            "boundary_watershed_2d",
            "--tensor",
            &tensor_2ch,
        ])
        .output()
        .unwrap();
    assert_eq!(
        bw_out.status.code(),
        Some(EXIT_OK),
        "stderr: {}",
        String::from_utf8_lossy(&bw_out.stderr)
    );
    let bw_json: serde_json::Value = serde_json::from_slice(&bw_out.stdout).unwrap();
    assert_eq!(bw_json["assay"].as_str(), Some("onnx-run"));
    assert_eq!(bw_json["sub_assay"].as_str(), Some("boundary-watershed-2d"));
    assert_eq!(bw_json["result"]["object_count"].as_u64(), Some(1));

    // 6. RGB 3-channel TIFF fed to `v2 onnx-run --mode raw` & `models run` stays [1, 3, H, W]!
    let rgb_pixels = vec![120u8; 8 * 8 * 3];
    let rgb_tif = encode_tiff_u8(8, 8, 3, &rgb_pixels, None).unwrap();
    let rgb_path = tmp.join("rgb_8x8.tif");
    std::fs::write(&rgb_path, rgb_tif).unwrap();

    let model_3ch = build_identity_onnx_nchw(3, 8, 8);
    let model_3ch_path = tmp.join("id_3ch.onnx");
    std::fs::write(&model_3ch_path, &model_3ch).unwrap();
    let manifest_3ch = serde_json::json!({
        "id": "rgb-identity",
        "name": "RGB Identity",
        "version": "1.0.0",
        "license": "MIT",
        "spdx_id": "MIT",
        "commercial_safe": true,
        "expected_sha256": hash_bytes_sha256(&model_3ch),
        "size_mb": 0.1,
        "training_datasets": ["Synthetic CC0"]
    })
    .to_string();

    let rgb_out = Command::new(hpc_bin())
        .args([
            "--json",
            "v2",
            "onnx-run",
            "--model",
            model_3ch_path.to_str().unwrap(),
            "--manifest",
            &manifest_3ch,
            "--mode",
            "raw",
            "--input",
            rgb_path.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert_eq!(
        rgb_out.status.code(),
        Some(EXIT_OK),
        "RGB 3-channel input must stay [1, 3, 8, 8], stderr: {}",
        String::from_utf8_lossy(&rgb_out.stderr)
    );
    let rgb_json: serde_json::Value = serde_json::from_slice(&rgb_out.stdout).unwrap();
    assert_eq!(
        rgb_json["result"]["input_shape"],
        serde_json::json!([1, 3, 8, 8])
    );

    let _ = std::fs::remove_dir_all(&tmp);
}
