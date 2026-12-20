#![forbid(unsafe_code)]

//! Focused regression tests for all 5-agent pre-launch adversarial audit findings
//! across `pixelogy-engine`:
//! - 8 P0 panics / OOM caps
//! - ONNX license/provenance firewall hardening & `expected_sha256: Option<String>` alignment
//! - 4 Tier A ONNX decoder math fixes (InstanSeg, Boundary-Watershed, Spotiflow, Image-to-Image)
//! - DAG firewall normalization, integrity NaN/overflow hardening, plateau tie-breaking, and 3D h-maxima.

use pixelogy_engine::biophysics::{compute_smlm_frc, SmlmFrcParams, SmlmLocalization};
use pixelogy_engine::blot::{MwCalibration, MwModelKind};
use pixelogy_engine::dag::{
    validate_pipeline, DisplayDag, QuantDag, QuantInputRef, QuantNode, QuantNodeId, QuantOp,
    RawAssetId,
};
use pixelogy_engine::histology::estimate_stain_vectors_from_rgb;
use pixelogy_engine::integrity::{compare_patches_dihedral, compute_dhash64};
use pixelogy_engine::microbio::{analyze_kirby_bauer, KirbyBauerParams};
use pixelogy_engine::microscopy::{detect_puncta_log, PunctaDetectParams};
use pixelogy_engine::molbio::{analyze_2d_page_dige, analyze_emsa, DigeParams, EmsaParams};
use pixelogy_engine::objects3d::h_maxima_3d;
use pixelogy_engine::onnx::{
    decode_boundary_watershed_2d, decode_boundary_watershed_2d_with_interior, decode_instanseg_2d,
    decode_instanseg_2d_dual_head, decode_spotiflow_2d_with_params, decode_stardist_2d,
    estimate_snr_delta_db, flow_to_vector, run_boundary_watershed_2d_onnx,
    run_image_to_image_2d_onnx, stitch_tile_instances, validate_model_manifest,
    verify_model_manifest_and_bytes, BoundaryWatershed2DParams, InstanSeg2DParams,
    OnnxModelManifest, Spotiflow2DParams, StarDist2DParams, SYNTHETIC_PLACEHOLDER_MODEL_SHA256S,
};
use pixelogy_engine::pathology::{
    evaluate_gundersen_frame, CountingFrameOutcome, GundersenCountingFrame, StereologyObject,
};
use pixelogy_engine::provenance::hash_bytes_sha256;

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

fn identity_onnx(channels: i64, h: i64, w: i64) -> Vec<u8> {
    let mut node = Vec::new();
    pb_bytes(&mut node, 1, b"input");
    pb_bytes(&mut node, 2, b"output");
    pb_bytes(&mut node, 4, b"Identity");

    let mut graph = Vec::new();
    pb_bytes(&mut graph, 1, &node);
    pb_bytes(&mut graph, 2, b"audit_identity");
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

fn clean_manifest(id: &str, sha: Option<String>) -> OnnxModelManifest {
    OnnxModelManifest {
        id: id.to_string(),
        name: format!("Clean {id}"),
        version: "1.0.0".to_string(),
        license: "Apache License 2.0".to_string(),
        spdx_id: "Apache-2.0".to_string(),
        commercial_safe: true,
        expected_sha256: sha,
        size_mb: 12.5,
        tasks: vec!["nuclei_segmentation_fluo".to_string()],
        training_datasets: vec!["Broad BBBC038v1 (CC0)".to_string()],
        citation: "Pixelogy Audit Test".to_string(),
        source_url: "https://example.org/models/clean.onnx".to_string(),
        notes: Some("Synthetic test manifest".to_string()),
    }
}

// ---------------------------------------------------------------------------
// 1. P0 Panics & OOM Caps
// ---------------------------------------------------------------------------

#[test]
fn p0_onnx_instanseg_min_sigma_and_stardist_stitch_oom_caps() {
    // decode_instanseg_2d: min_sigma > max_cluster_radius_px returns InvalidInput (no clamp panic)
    let zeros = vec![0.0f32; 16];
    let err = decode_instanseg_2d(
        &zeros,
        &zeros,
        &zeros,
        &zeros,
        4,
        4,
        &InstanSeg2DParams {
            min_sigma: 10.0,
            max_cluster_radius_px: 4,
            ..InstanSeg2DParams::default()
        },
    )
    .expect_err("min_sigma > max_cluster_radius_px must error instead of panicking");
    assert!(err.to_string().contains("min_sigma"));

    // decode_stardist_2d: output > MAX_ONNX_TARGET_PIXELS rejected before allocating output buffer
    let prob = vec![0.9f32; 1];
    let dist = vec![2.0f32; 4];
    let err_sd = decode_stardist_2d(
        &prob,
        &dist,
        1,
        1,
        4,
        &StarDist2DParams {
            grid_y: 10_000,
            grid_x: 10_000,
            ..StarDist2DParams::default()
        },
    )
    .expect_err("StarDist 2D > 64M pixels must return InvalidInput");
    assert!(err_sd.to_string().contains("exceeds maximum"));

    // stitch_tile_instances: > MAX_ONNX_TARGET_PIXELS rejected before allocating canvas
    let err_st = stitch_tile_instances(10_000, 10_000, &[], 0.3)
        .expect_err("stitch_tile_instances > 64M pixels must return InvalidInput");
    assert!(err_st.to_string().contains("exceeds maximum"));
}

#[test]
fn p0_kirby_bauer_small_outer_bins_no_clamp_panic() {
    // Construct a small plate where a disk has 4..=8 outer radial profile bins.
    let w = 24usize;
    let h = 24usize;
    let mut img = vec![180.0f32; w * h];
    // Bright white antibiotic disk of radius 3 px at center (12, 12)
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - 12.0;
            let dy = y as f64 - 12.0;
            let r = (dx * dx + dy * dy).sqrt();
            if r <= 3.0 {
                img[y * w + x] = 250.0;
            } else if r <= 6.0 {
                img[y * w + x] = 40.0;
            }
        }
    }
    let params = KirbyBauerParams {
        pixel_size_mm: 1.0,
        disk_diameter_mm: 6.0,
        max_halo_radius_mm: 9.0,
        ..KirbyBauerParams::default()
    };
    let _ = analyze_kirby_bauer(&img, w, h, &params);
}

#[test]
fn p0_smlm_frc_huge_span_no_next_power_of_two_panic() {
    let locs = vec![
        SmlmLocalization {
            x_nm: 0.0,
            y_nm: 0.0,
            z_nm: None,
            precision_nm: Some(10.0),
            photons: Some(500.0),
        },
        SmlmLocalization {
            x_nm: 1e20,
            y_nm: 0.0,
            z_nm: None,
            precision_nm: Some(10.0),
            photons: Some(500.0),
        },
        SmlmLocalization {
            x_nm: 0.0,
            y_nm: 1e20,
            z_nm: None,
            precision_nm: Some(10.0),
            photons: Some(500.0),
        },
        SmlmLocalization {
            x_nm: 1e20,
            y_nm: 1e20,
            z_nm: None,
            precision_nm: Some(10.0),
            photons: Some(500.0),
        },
    ];
    let rep = compute_smlm_frc(&locs, &SmlmFrcParams::default()).expect("must not panic");
    assert!(rep.grid_size.is_power_of_two());
    assert!(rep.grid_size <= 1024);
}

#[test]
fn p0_emsa_narrow_width_and_histology_tiny_white_point_no_panic() {
    // Narrow EMSA width < 8 with 2 concentrations (expected_lanes = Some(2))
    let narrow = vec![10.0f64; 5 * 20];
    let emsa_params = EmsaParams {
        concentrations_nm: vec![0.0, 10.0],
        ..EmsaParams::default()
    };
    let _ = analyze_emsa(&narrow, 5, 20, &emsa_params);

    // Histology stain vectors with white_point < 1e-3
    let mat = estimate_stain_vectors_from_rgb(
        [2e-5, 5e-5, 8e-5],
        [8e-5, 3e-5, 1e-5],
        Some([1e-4, 1e-4, 1e-4]),
    )
    .expect("white_point < 1e-3 must not panic");
    for row in mat {
        assert!(row.iter().all(|v| v.is_finite()));
    }
}

#[test]
fn p0_gundersen_non_finite_frame_and_mw_calibration_predict_guards() {
    let obj = StereologyObject {
        x: 5.0,
        y: 5.0,
        z: Some(1.0),
        radius: 2.0,
    };
    for bad_frame in [
        GundersenCountingFrame {
            frame_id: "f1".into(),
            x0: f64::NAN,
            x1: 10.0,
            y0: 0.0,
            y1: 10.0,
            z_min: None,
            z_max: None,
        },
        GundersenCountingFrame {
            frame_id: "f2".into(),
            x0: 0.0,
            x1: f64::INFINITY,
            y0: 0.0,
            y1: 10.0,
            z_min: None,
            z_max: None,
        },
    ] {
        assert_eq!(
            evaluate_gundersen_frame(&bad_frame, &obj),
            CountingFrameOutcome::OutsideFrame
        );
    }

    // MwCalibration::predict on empty / mismatched calibration must not panic
    let bad_pchip = MwCalibration {
        kind: MwModelKind::Pchip,
        unit: "kDa".into(),
        rfs: vec![0.2, 0.8],
        log10_mws: vec![2.0, 1.0],
        slope: -1.0,
        intercept: 2.2,
        pchip_slopes: vec![], // mismatched!
        r_squared: 1.0,
        max_abs_pct_error: 0.0,
        residuals: vec![],
    };
    let pred = bad_pchip.predict(0.5);
    assert!(pred.mw.is_nan());
    assert!(pred.extrapolated);

    let empty_cal = MwCalibration {
        kind: MwModelKind::PointToPoint,
        unit: "kDa".into(),
        rfs: vec![],
        log10_mws: vec![],
        slope: 0.0,
        intercept: 0.0,
        pchip_slopes: vec![],
        r_squared: 0.0,
        max_abs_pct_error: 0.0,
        residuals: vec![],
    };
    assert!(empty_cal.predict(0.3).mw.is_nan());
}

// ---------------------------------------------------------------------------
// 2. ONNX License/Provenance Firewall & `expected_sha256` Alignment
// ---------------------------------------------------------------------------

#[test]
fn p0_onnx_firewall_placeholders_unicode_aliases_tasks_and_null_sha_template() {
    // 1. Catalog template with expectedSha256: null deserializes cleanly and validates as metadata lint
    let tpl_json = serde_json::json!({
        "id": "instanseg-2d-fluo-template",
        "name": "InstanSeg 2D Fluorescence",
        "version": "1.0.0",
        "license": "Apache License 2.0",
        "spdxId": "Apache-2.0",
        "commercialSafe": true,
        "expectedSha256": null,
        "sizeMb": 15.8,
        "tasks": ["nuclei_segmentation_fluo"],
        "trainingDatasets": ["CPDMI 2023 (CC-BY-4.0)"],
        "sourceUrl": "https://github.com/instanseg/instanseg"
    })
    .to_string();
    let tpl: OnnxModelManifest =
        serde_json::from_str(&tpl_json).expect("expectedSha256: null must deserialize");
    assert!(tpl.expected_sha256.is_none());
    let rep = validate_model_manifest(&tpl);
    assert!(
        rep.valid,
        "clean BYO template should pass metadata lint: {:?}",
        rep.reasons
    );
    // Execution gate MUST reject expected_sha256: None!
    assert!(
        verify_model_manifest_and_bytes(&tpl, b"fake_onnx").is_err(),
        "verify_model_manifest_and_bytes MUST reject None digest"
    );

    // 2. All placeholder digests are blocked directly in validate_model_manifest
    for &ph in SYNTHETIC_PLACEHOLDER_MODEL_SHA256S {
        let m = clean_manifest("placeholder-test", Some(ph.to_string()));
        assert!(
            !validate_model_manifest(&m).valid,
            "placeholder hash {ph} must be blocked"
        );
    }

    // 3. Invalid size_mb, empty license, empty training_datasets rejected
    let mut bad_size = clean_manifest("bad-size", None);
    bad_size.size_mb = 0.0;
    assert!(!validate_model_manifest(&bad_size).valid);
    bad_size.size_mb = f64::NAN;
    assert!(!validate_model_manifest(&bad_size).valid);

    let mut empty_lic = clean_manifest("empty-lic", None);
    empty_lic.license = "   ".to_string();
    assert!(!validate_model_manifest(&empty_lic).valid);

    let mut empty_ds = clean_manifest("empty-ds", None);
    empty_ds.training_datasets.clear();
    assert!(!validate_model_manifest(&empty_ds).valid);

    // 4. `manifest.tasks` is audited
    let mut bad_task = clean_manifest("bad-task", None);
    bad_task.tasks = vec!["cellpose_nuclei".to_string()];
    assert!(!validate_model_manifest(&bad_task).valid);

    // 5. Unicode zero-width, dashes, fullwidth ASCII, separator-stripping, alpha suffixes, aliases
    let bypasses = [
        "c\u{200B}e\u{200D}llpose",
        "g\u{200B}p\u{200B}l-3.0",
        "CC\u{2013}BY\u{2014}NC 4.0",
        "\u{FF27}\u{FF30}\u{FF2C}-3.0",
        "c_e_l_l_p_o_s_e",
        "t_i_s_s_u_e_n_e_t",
        "cellposecyto",
        "tissuenetdata",
        "laminardata",
        "Mesmer",
        "cyto2",
        "cyto3",
        "cpsam",
        "CoNSeP",
        "CPM17",
        "CPM-17",
        "Lizard",
        "BY-NC",
        "BY-SA",
        "ShareAlike",
        "copyleft",
        "All Rights Reserved",
    ];
    for payload in bypasses {
        let mut m = clean_manifest("bypass-test", None);
        m.notes = Some(format!("Trained using {payload} assets"));
        let r = validate_model_manifest(&m);
        assert!(
            !r.valid,
            "Firewall MUST block obfuscated/alias payload '{payload}'"
        );
    }

    // 6. Serde aliases on InstanSeg2DParams, BoundaryWatershed2DParams, Spotiflow2DParams
    let inst: InstanSeg2DParams =
        serde_json::from_str(r#"{"seed_thresh": 0.65, "sigma_px": 1.25}"#).unwrap();
    assert!((inst.seed_threshold - 0.65).abs() < 1e-6);
    assert!((inst.min_sigma - 1.25).abs() < 1e-6);

    let bw: BoundaryWatershed2DParams = serde_json::from_str(
        r#"{"foreground_thresh": 0.6, "boundary_thresh": 0.4, "max_instances": 128}"#,
    )
    .unwrap();
    assert!((bw.fg_thresh - 0.6).abs() < 1e-6);
    assert!((bw.boundary_thresh - 0.4).abs() < 1e-6);
    assert_eq!(bw.max_instances, 128);

    let sf: Spotiflow2DParams =
        serde_json::from_str(r#"{"prob_thresh": 0.4, "flow_sigma": 2.0, "max_spots": 500}"#)
            .unwrap();
    assert!((sf.flow_sigma - 2.0).abs() < 1e-6);
    assert_eq!(sf.max_spots, 500);
}

// ---------------------------------------------------------------------------
// 3. 4 New Tier A ONNX Decoder Math Fixes
// ---------------------------------------------------------------------------

#[test]
fn p1_instanseg_seed_embedding_4connectivity_and_dual_head_pairing() {
    // 3a. Clustering relative to seed's embedding (sy + oy[seed], sx + ox[seed])
    let h = 16usize;
    let w = 16usize;
    let hw = h * w;
    let mut seed = vec![0.0f32; hw];
    let mut oy = vec![0.0f32; hw];
    let mut ox = vec![0.0f32; hw];
    let sigma = vec![1.0f32; hw];

    // Seed at (8, 8) has non-zero embedding shifted by (+2.0, +2.0) -> embedding at (10.0, 10.0)
    seed[8 * w + 8] = 0.95;
    for y in 6..=10 {
        for x in 6..=10 {
            // Every cell pixel embeds right onto (10.0, 10.0)!
            oy[y * w + x] = 10.0 - (y as f32);
            ox[y * w + x] = 10.0 - (x as f32);
        }
    }
    let res = decode_instanseg_2d(
        &seed,
        &oy,
        &ox,
        &sigma,
        h,
        w,
        &InstanSeg2DParams {
            seed_threshold: 0.5,
            cluster_threshold: 0.8,
            min_area_px: 4,
            min_sigma: 0.5,
            ..InstanSeg2DParams::default()
        },
    )
    .unwrap();
    assert_eq!(res.object_count, 1);
    assert_eq!(res.instances[0].area_px, 25);

    // 3b. Dual-head pairing: nucleus 1 on left, nucleus 2 on right; cell scores reversed
    //     (right cell has higher seed score so raw cell decode assigns right=1, left=2).
    //     After pairing, left cell MUST get ID 1 and right cell MUST get ID 2!
    let mut n_seed = vec![0.0f32; hw];
    let mut n_oy = vec![100.0f32; hw];
    let mut n_ox = vec![100.0f32; hw];
    let mut c_seed = vec![0.0f32; hw];
    let mut c_oy = vec![100.0f32; hw];
    let mut c_ox = vec![100.0f32; hw];
    let sig = vec![1.5f32; hw];

    // Left nucleus (higher nuc score -> nuc ID 1) at (8, 4), right nucleus (nuc ID 2) at (8, 12)
    n_seed[8 * w + 4] = 0.95;
    n_seed[8 * w + 12] = 0.80;
    for y in 7..=9 {
        for x in 3..=5 {
            n_oy[y * w + x] = 8.0 - y as f32;
            n_ox[y * w + x] = 4.0 - x as f32;
        }
        for x in 11..=13 {
            n_oy[y * w + x] = 8.0 - y as f32;
            n_ox[y * w + x] = 12.0 - x as f32;
        }
    }
    // Reversed cell scores: right cell has HIGHER seed score (0.98) than left cell (0.75)
    c_seed[8 * w + 4] = 0.75;
    c_seed[8 * w + 12] = 0.98;
    for y in 6..=10 {
        for x in 2..=6 {
            c_oy[y * w + x] = 8.0 - y as f32;
            c_ox[y * w + x] = 4.0 - x as f32;
        }
        for x in 10..=14 {
            c_oy[y * w + x] = 8.0 - y as f32;
            c_ox[y * w + x] = 12.0 - x as f32;
        }
    }

    let dual = decode_instanseg_2d_dual_head(
        &n_seed,
        &n_oy,
        &n_ox,
        &sig,
        &c_seed,
        &c_oy,
        &c_ox,
        &sig,
        h,
        w,
        &InstanSeg2DParams::default(),
    )
    .unwrap();
    assert_eq!(dual.object_count, 2);
    let cell_labels = dual.cell_labels.as_ref().unwrap();
    assert_eq!(dual.labels[8 * w + 4], 1);
    assert_eq!(
        cell_labels[8 * w + 4],
        1,
        "left cell must be paired to left nucleus ID 1"
    );
    assert_eq!(dual.labels[8 * w + 12], 2);
    assert_eq!(
        cell_labels[8 * w + 12],
        2,
        "right cell must be paired to right nucleus ID 2"
    );
}

#[test]
fn p1_boundary_watershed_3class_thin_structure_and_dijkstra_relaxation() {
    // 3-class [1, 3, H, W] = [bg, interior, boundary] with a thin 2-px object where boundary >= 0.5
    let h = 12usize;
    let w = 12usize;
    let hw = h * w;
    let mut bg = vec![0.95f32; hw];
    let mut interior = vec![0.02f32; hw];
    let mut boundary = vec![0.03f32; hw];

    // Thin 2x4 rod at y=4..6, x=3..7 with interior=0.35, boundary=0.55 -> fg = 0.90 >= 0.5,
    // but no interior seed passes boundary < 0.5! Fallback seed must preserve it!
    for y in 4..6 {
        for x in 3..7 {
            bg[y * w + x] = 0.10;
            interior[y * w + x] = 0.35;
            boundary[y * w + x] = 0.55;
        }
    }
    interior[4 * w + 5] = 0.42; // peak interior pixel

    let mut nchw = Vec::with_capacity(3 * hw);
    nchw.extend_from_slice(&bg);
    nchw.extend_from_slice(&interior);
    nchw.extend_from_slice(&boundary);

    let model = identity_onnx(3, h as i64, w as i64);
    let manifest = clean_manifest("panseg-3class", Some(hash_bytes_sha256(&model)));
    let out = run_boundary_watershed_2d_onnx(
        &model,
        &manifest,
        &nchw,
        [1, 3, h, w],
        &BoundaryWatershed2DParams {
            fg_thresh: 0.5,
            boundary_thresh: 0.5,
            min_area_px: 4,
            max_instances: 64,
        },
    )
    .unwrap();
    assert_eq!(
        out.segmentation.object_count, 1,
        "thin 3-class foreground component lacking interior seed must be preserved"
    );
    assert_eq!(out.segmentation.instances[0].area_px, 8);

    // Direct call with distinct interior/fg verifies boundary pixels stay in foreground
    let direct = decode_boundary_watershed_2d_with_interior(
        &vec![0.9f32; hw],
        &interior,
        &boundary,
        h,
        w,
        &BoundaryWatershed2DParams {
            fg_thresh: 0.5,
            boundary_thresh: 0.5,
            min_area_px: 4,
            max_instances: 64,
        },
    )
    .unwrap();
    assert_eq!(direct.object_count, 1);

    // Legacy 2-map decode still splits touching objects cleanly
    let mut fg2 = vec![0.0f32; hw];
    let mut bd2 = vec![0.0f32; hw];
    for y in 2..10 {
        for x in 2..10 {
            fg2[y * w + x] = 0.9;
            bd2[y * w + x] = if x == 5 || x == 6 { 0.85 } else { 0.1 };
        }
    }
    let split = decode_boundary_watershed_2d(&fg2, &bd2, h, w, 0.5, 4).unwrap();
    assert_eq!(split.object_count, 2);
}

#[test]
fn p1_spotiflow_unit_sphere_and_offset_clamping_prevents_corner_teleport() {
    // Near south pole: s0 = -0.999, s1 = 0.0447, s2 = 0.0 -> raw dy ~ +44.7 px!
    let (raw_dy, _) = flow_to_vector(-0.999, 0.0447, 0.0);
    assert!(raw_dy > 10.0);

    let h = 20usize;
    let w = 20usize;
    let hw = h * w;
    let mut prob = vec![0.0f32; hw];
    let mut s0 = vec![1.0f32; hw];
    let mut s1 = vec![0.0f32; hw];
    let s2 = vec![0.0f32; hw];

    prob[10 * w + 10] = 0.95;
    s0[10 * w + 10] = -0.999;
    s1[10 * w + 10] = 0.0447;

    let res = decode_spotiflow_2d_with_params(
        &prob,
        &s0,
        &s1,
        &s2,
        h,
        w,
        &Spotiflow2DParams {
            prob_thresh: 0.5,
            min_distance_px: 2,
            flow_sigma: 2.0,
            max_spots: 100,
        },
    )
    .unwrap();
    assert_eq!(res.spot_count, 1);
    // Offset MUST be clamped to [-1.5, 1.5] around (10, 10), never teleporting to y=19!
    assert!((res.spots[0].y - 11.5).abs() < 1e-6);
    assert!((res.spots[0].x - 10.0).abs() < 1e-6);
}

#[test]
fn p1_image_to_image_snr_dc_pedestal_and_multichannel_rejection() {
    // DC pedestal (+1000) MUST NOT fabricate +20 dB SNR delta!
    let h = 16usize;
    let w = 16usize;
    let mut input = vec![0.0f32; h * w];
    for y in 0..h {
        for x in 0..w {
            input[y * w + x] = (x as f32) + if (x + y) % 2 == 0 { 5.0 } else { -5.0 };
        }
    }
    let dc_shifted: Vec<f32> = input.iter().map(|&v| v + 1000.0).collect();
    let delta = estimate_snr_delta_db(&input, &dc_shifted, h, w);
    assert!(
        delta.abs() < 1e-4,
        "DC pedestal must yield ~0 dB SNR delta, got {delta}"
    );

    // All-NaN plane returns 0.0 cleanly (valid_interior == 0)
    let all_nan = vec![f32::NAN; h * w];
    assert_eq!(estimate_snr_delta_db(&input, &all_nan, h, w), 0.0);

    // Multi-channel [1, 3, H, W] output must return Err(InvalidInput) instead of dropping ch 1..C
    let model_3ch = identity_onnx(3, 8, 8);
    let manifest = clean_manifest("i2i-3ch", Some(hash_bytes_sha256(&model_3ch)));
    let err =
        run_image_to_image_2d_onnx(&model_3ch, &manifest, &vec![0.5f32; 3 * 64], [1, 3, 8, 8])
            .expect_err("ImageToImage2d with c=3 must return InvalidInput");
    assert!(err.to_string().contains("single-channel"));
}

// ---------------------------------------------------------------------------
// 4. DAG Firewall, Integrity, Plateau Tie-Breaking & 3D H-Maxima
// ---------------------------------------------------------------------------

#[test]
fn p1_dag_firewall_rejects_normalized_display_and_display_op_stems() {
    let raw = vec![RawAssetId("raw_0".into())];
    let display_dag = DisplayDag::default();

    for bad_custom in [
        "my_display_op",
        "Gamma_Display",
        "linear-window-lut",
        "colormap_lut",
        "invert_grayscale",
        "blot-strip-crop",
        "BlotLaneSplice",
        "cvd.simulation",
    ] {
        let quant_dag = QuantDag {
            nodes: vec![QuantNode {
                id: QuantNodeId("q1".into()),
                op: QuantOp::Custom(bad_custom.to_string()),
                inputs: vec![QuantInputRef::RawAsset {
                    asset_id: RawAssetId("raw_0".into()),
                    channel: 0,
                }],
                params: serde_json::json!({}),
            }],
        };
        let err = validate_pipeline(&raw, &quant_dag, &display_dag, &[])
            .expect_err("Display-like QuantOp::Custom must be rejected");
        assert!(
            err.to_string().contains("display-namespace"),
            "unexpected error for '{bad_custom}': {err}"
        );
    }
}

#[test]
fn p1_integrity_nan_cannot_bypass_duplicate_detection_and_overflow_safe() {
    let w = 32usize;
    let h = 32usize;
    let mut patch_a = vec![0.0f64; w * h];
    for y in 0..h {
        for x in 0..w {
            patch_a[y * w + x] = ((x as f64) * 3.1 + (y as f64) * 5.7).sin() * 100.0 + 200.0;
        }
    }
    let mut patch_b = patch_a.clone();
    // Inject a single adversarial NaN pixel into the duplicated patch
    patch_b[15 * w + 15] = f64::NAN;

    let (_, ncc, _) = compare_patches_dihedral(&patch_a, w, h, &patch_b, w, h)
        .expect("single NaN must NOT bypass INT-009 duplicate detection");
    assert!(
        ncc > 0.98,
        "Expected high NCC despite injected NaN pixel, got {ncc}"
    );

    // Overflowing dimensions in compute_dhash64 / resample_patch_bilinear must not panic
    let hash = compute_dhash64(&patch_a, usize::MAX / 2, 4);
    assert_eq!(hash, 0);
}

#[test]
fn p2_plateau_tie_breaking_and_small_scale_h_maxima_3d() {
    // Flat bright plateau inside dark background: deterministic tie-breaking picks 1 peak
    let w = 24usize;
    let h = 24usize;
    let mut img = vec![0.0f64; w * h];
    for y in 10..=13 {
        for x in 10..=13 {
            img[y * w + x] = 100.0;
        }
    }
    let puncta = detect_puncta_log(&img, w, h, &PunctaDetectParams::default()).unwrap();
    assert_eq!(puncta.len(), 1);
    let dige = analyze_2d_page_dige(&img, &img, w, h, None, None, &DigeParams::default()).unwrap();
    assert_eq!(dige.summary.ref_spot_count, 1);

    // 3D h_maxima_3d at tiny numeric scale (peak = 1e-8, h = 1e-10 < old 1e-9 hardcoded tol)
    let mut vol = vec![0.0f64; 5 * 5 * 5];
    vol[2 * 25 + 2 * 5 + 2] = 1e-8;
    let hmax = h_maxima_3d(&vol, 5, 5, 5, 1e-10).unwrap();
    assert!(
        hmax[2 * 25 + 2 * 5 + 2],
        "h_maxima_3d must detect prominence >= 1e-10 peak instead of collapsing into 1e-9 plateau"
    );
}
