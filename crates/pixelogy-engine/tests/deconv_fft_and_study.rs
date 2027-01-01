//! Integration tests for:
//! 1. Mixed-radix `{2, 3, 5}` Stockham FFT, Hermitian `r2c`/`c2r` 3D convolution,
//!    Richardson–Lucy 3D deconvolution accuracy, flux conservation, and thread-cap determinism.
//! 2. Portable `.pixelogy-study` workspace atomic persistence, cryptographic integrity,
//!    tamper detection, path-traversal sanitization, symlink refusal, summary, and tabular query.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use pixelogy_engine::deconv::{
    convolve_3d_fft, deconvolve_with_psf_spec, fft_1d, fft_3d, generate_gaussian_psf_3d,
    get_deconv_max_threads, richardson_lucy_3d, set_deconv_max_threads, BoundaryMode, DeconvParams,
    GibsonLanniPsfParams, PsfSpec,
};
use pixelogy_engine::math::{det_cos, det_exp, det_sin, PI, TAU};
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
use pixelogy_engine::study::{
    load_study, make_provenance_node, query_study_table, sanitize_study_component,
    save_study_atomic, summarize_study, validate_bundle_relative_path, verify_study_integrity,
    ChannelDisplayState, GateOp, HumanEditAction, HumanEditRecord, StudyBundle, StudyCalibration,
    StudyExportPayload, StudyGate, StudyManifest, StudyMaskPayload, StudyMaskPixels, StudyPlotKind,
    StudyPlotLayout, StudyRoi, StudyRoiKind, StudyRoiSet, StudySourceRef, StudyTablePayload,
    StudyTableQuery, STUDY_SCHEMA_VERSION,
};

static TEST_DIR_SEQ: AtomicU64 = AtomicU64::new(0);

fn fresh_temp_study_dir(label: &str) -> PathBuf {
    let seq = TEST_DIR_SEQ.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "pixelogy_study_test_{label}_{}_{seq}.pixelogy-study",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

// ---------------------------------------------------------------------------
// 1. Mixed-Radix {2, 3, 5} FFT & Hermitian 3D Convolution / Deconvolution
// ---------------------------------------------------------------------------

#[test]
fn fft_1d_mixed_radix_and_bluestein_exact_parseval_and_roundtrip() {
    for &n in &[
        1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 13, 15, 18, 24, 25, 30, 36, 45, 60, 72, 120, 216, 400,
        432,
    ] {
        let re0: Vec<f64> = (0..n)
            .map(|i| det_sin(0.17 * (i as f64) + 0.3) + 0.4 * det_cos(0.41 * (i as f64)))
            .collect();
        let im0: Vec<f64> = (0..n)
            .map(|i| det_cos(0.23 * (i as f64) - 0.5) - 0.2 * det_sin(0.61 * (i as f64)))
            .collect();

        let energy_time: f64 = re0
            .iter()
            .zip(im0.iter())
            .map(|(&r, &i)| r * r + i * i)
            .sum();

        let mut re = re0.clone();
        let mut im = im0.clone();
        fft_1d(&mut re, &mut im, false).unwrap();

        let energy_freq: f64 = re
            .iter()
            .zip(im.iter())
            .map(|(&r, &i)| r * r + i * i)
            .sum::<f64>()
            / (n as f64);
        let parseval_err = (energy_time - energy_freq).abs() / energy_time.max(1.0);
        assert!(
            parseval_err < 1e-12,
            "Parseval error too high for n={n}: {parseval_err:.3e}"
        );

        fft_1d(&mut re, &mut im, true).unwrap();
        let max_err = re
            .iter()
            .zip(re0.iter())
            .map(|(&a, &b)| (a - b).abs())
            .chain(im.iter().zip(im0.iter()).map(|(&a, &b)| (a - b).abs()))
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-12,
            "Roundtrip error too high for n={n}: {max_err:.3e}"
        );
    }
}

#[test]
fn convolve_3d_r2c_matches_full_complex_fft_3d_within_1e12() {
    // Non-power-of-two periodic 3D volume (24 x 18 x 15 — factors 2, 3, 5)
    let (w, h, d) = (24usize, 18usize, 15usize);
    let n = w * h * d;
    let mut vol = vec![0.0_f64; n];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let idx = (z * h + y) * w + x;
                vol[idx] = 50.0
                    + 200.0
                        * det_exp(
                            -(((x as f64 - 11.0).powi(2)
                                + (y as f64 - 8.0).powi(2)
                                + (z as f64 - 7.0).powi(2))
                                / 8.0),
                        )
                    + 15.0
                        * det_sin(TAU * (x as f64) / (w as f64))
                        * det_cos(PI * (y as f64) / (h as f64));
            }
        }
    }
    let psf = generate_gaussian_psf_3d(7, 7, 5, 1.3, 1.1, 0.9).unwrap();

    // Hermitian r2c/c2r convolution
    let conv_r2c = convolve_3d_fft(&vol, w, h, d, &psf, 7, 7, 5, BoundaryMode::Periodic).unwrap();

    // Full complex 3D FFT reference
    let mut a_re = vol.clone();
    let mut a_im = vec![0.0_f64; n];
    let mut k_re = vec![0.0_f64; n];
    let mut k_im = vec![0.0_f64; n];
    for kz in 0..5 {
        let wz = (kz as isize - 2).rem_euclid(d as isize) as usize;
        for ky in 0..7 {
            let wy = (ky as isize - 3).rem_euclid(h as isize) as usize;
            for kx in 0..7 {
                let wx = (kx as isize - 3).rem_euclid(w as isize) as usize;
                k_re[(wz * h + wy) * w + wx] += psf[(kz * 7 + ky) * 7 + kx];
            }
        }
    }
    fft_3d(&mut a_re, &mut a_im, w, h, d, false).unwrap();
    fft_3d(&mut k_re, &mut k_im, w, h, d, false).unwrap();
    for i in 0..n {
        let tr = a_re[i] * k_re[i] - a_im[i] * k_im[i];
        let ti = a_re[i] * k_im[i] + a_im[i] * k_re[i];
        a_re[i] = tr;
        a_im[i] = ti;
    }
    fft_3d(&mut a_re, &mut a_im, w, h, d, true).unwrap();

    let max_diff = conv_r2c
        .iter()
        .zip(a_re.iter())
        .map(|(&a, &b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        max_diff < 1e-12,
        "R2C 3D convolution deviated from complex 3D FFT: max_diff={max_diff:.3e}"
    );
}

#[test]
fn deconv_3d_bit_exact_between_1t_and_multithread_and_conserves_flux() {
    // Volume > 32,768 voxels so multi-thread worker path triggers when cap > 1
    let (w, h, d) = (40usize, 40usize, 25usize);
    let n = w * h * d;
    let mut truth = vec![5.0_f64; n];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let r2 = ((x as f64) - 20.0).powi(2)
                    + ((y as f64) - 20.0).powi(2)
                    + ((z as f64) - 12.0).powi(2);
                if r2 <= 9.0 {
                    truth[(z * h + y) * w + x] += 800.0 * det_exp(-r2 / 3.0);
                }
            }
        }
    }
    let psf = generate_gaussian_psf_3d(9, 9, 7, 1.4, 1.4, 1.1).unwrap();
    let blurred =
        convolve_3d_fft(&truth, w, h, d, &psf, 9, 9, 7, BoundaryMode::Reflective).unwrap();

    let params = DeconvParams {
        iterations: 10,
        tv_lambda: 0.0,
        boundary: BoundaryMode::Reflective,
        ..DeconvParams::default()
    };

    let prev = get_deconv_max_threads();
    set_deconv_max_threads(Some(1));
    let res_1t = richardson_lucy_3d(&blurred, w, h, d, &psf, 9, 9, 7, &params).unwrap();

    set_deconv_max_threads(Some(4));
    let res_4t = richardson_lucy_3d(&blurred, w, h, d, &psf, 9, 9, 7, &params).unwrap();
    set_deconv_max_threads(prev);

    // 0-bit identical output across thread counts
    let bytes_1t: Vec<u8> = res_1t
        .restored
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    let bytes_4t: Vec<u8> = res_4t
        .restored
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(hash_bytes_sha256(&bytes_1t), hash_bytes_sha256(&bytes_4t));
    assert!(
        res_1t.sharpening_ratio > 1.5,
        "expected significant sharpening, got {}",
        res_1t.sharpening_ratio
    );
    assert!(
        res_1t.flux_relative_error < 1e-6,
        "flux relative error {} >= 1e-6",
        res_1t.flux_relative_error
    );
}

#[test]
fn golden_gibson_lanni_3d_deconv_digest_is_deterministic() {
    let (w, h, d) = (16usize, 16usize, 12usize);
    let mut vol = vec![10.0_f64; w * h * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let dx1 = (x as isize) - 5;
                let dy1 = (y as isize) - 8;
                let dz1 = (z as isize) - 6;
                let dx2 = (x as isize) - 11;
                let dy2 = (y as isize) - 8;
                let dz2 = (z as isize) - 6;
                let idx = (z * h + y) * w + x;
                if dx1 * dx1 + dy1 * dy1 + dz1 * dz1 <= 12
                    || dx2 * dx2 + dy2 * dy2 + dz2 * dz2 <= 12
                {
                    vol[idx] = 500.0;
                } else if (x as isize - 8).pow(2) + (y as isize - 3).pow(2) <= 2 {
                    vol[idx] = 400.0;
                }
            }
        }
    }
    let spec = PsfSpec::GibsonLanni3d(GibsonLanniPsfParams {
        size_x: 7,
        size_y: 7,
        size_z: 7,
        na: 1.2,
        wavelength_nm: 520.0,
        ni: 1.518,
        ni0: 1.518,
        ns: 1.33,
        particle_depth_um: 5.0,
        dx_um: 0.1,
        dy_um: 0.1,
        dz_um: 0.25,
        num_pupil_samples: 32,
        ..GibsonLanniPsfParams::default()
    });
    let params = DeconvParams {
        iterations: 6,
        tv_lambda: 0.005,
        ..DeconvParams::default()
    };
    let r1 = deconvolve_with_psf_spec(&vol, w, h, d, &spec, &params).unwrap();
    let r2 = deconvolve_with_psf_spec(&vol, w, h, d, &spec, &params).unwrap();
    let b1: Vec<u8> = r1.restored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b2: Vec<u8> = r2.restored.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sha1 = hash_bytes_sha256(&b1);
    assert_eq!(sha1, hash_bytes_sha256(&b2));
    assert_eq!(
        sha1,
        "6e2367233aec5e0b12b21d5484853044a5464b4f97fc7c414fc51a83d3d585a2"
    );
}

// ---------------------------------------------------------------------------
// 2. Portable `.pixelogy-study` Workspace Persistence, Verification & Query
// ---------------------------------------------------------------------------

fn build_demo_study_bundle() -> StudyBundle {
    let mut manifest = StudyManifest::new(
        "mito_confocal_01",
        "Mitochondrial Fragmentation Assay",
        "2026-06-01T12:00:00Z",
    )
    .unwrap();
    manifest.description = "Confocal 3D Z-stack with proofread nuclei masks".into();

    let raw_bytes = b"synthetic-immutable-raw-acquisition-header";
    let src_sha = hash_bytes_sha256(raw_bytes);
    let src_b3 = hash_bytes_blake3(raw_bytes);
    manifest.sources.push(StudySourceRef {
        source_id: "src_confocal".into(),
        path: "raw/confocal_01.ome.tif".into(),
        format: "ome_tiff".into(),
        sha256: src_sha.clone(),
        blake3: src_b3,
        byte_len: raw_bytes.len() as u64,
        dimensions_xyztc: [64, 64, 12, 1, 2],
        calibration: StudyCalibration {
            um_per_px: Some(0.1625),
            voxel_size_um: Some([0.1625, 0.1625, 0.35]),
            calibrated: true,
        },
        read_only: true,
    });

    manifest.display_states.push(ChannelDisplayState {
        source_id: "src_confocal".into(),
        channel_index: 0,
        channel_name: "DAPI".into(),
        lut_name: "cyan".into(),
        min_val: 120.0,
        max_val: 4200.0,
        gamma: 1.0,
        invert: false,
        visible: true,
        color_hex: "#00B4D8".into(),
    });

    let mut roi_meta = BTreeMap::new();
    roi_meta.insert("condition".into(), "treated".into());
    manifest.roi_sets.push(StudyRoiSet {
        set_id: "rois_main".into(),
        name: "Primary Field".into(),
        source_id: "src_confocal".into(),
        rois: vec![StudyRoi {
            roi_id: "roi_1".into(),
            label: "Nucleus 1".into(),
            kind: StudyRoiKind::Rect,
            z_slice: Some(6),
            t_frame: Some(0),
            coordinates: vec![[4.0, 4.0], [20.0, 20.0]],
            instance_id: Some(1),
            metadata: roi_meta,
        }],
    });

    manifest.active_gates.push(StudyGate {
        gate_id: "gate_area".into(),
        name: "Healthy Nuclei Area".into(),
        table_id: "cell_metrics".into(),
        column: "area_um2".into(),
        op: GateOp::Between,
        min_value: Some(30.0),
        max_value: Some(120.0),
        match_text: None,
        enabled: true,
    });

    manifest.plot_layouts.push(StudyPlotLayout {
        plot_id: "plot_scatter_1".into(),
        title: "Area vs GFP Intensity".into(),
        kind: StudyPlotKind::Scatter,
        table_id: "cell_metrics".into(),
        x_column: "area_um2".into(),
        y_column: Some("mean_gfp".into()),
        group_column: Some("condition".into()),
        gate_ids: vec!["gate_area".into()],
    });

    let mask_pixels = vec![
        0u16, 1, 1, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 3, 3, 0,
        0, 0, 0,
    ];
    let before_sha = hash_bytes_sha256(b"mask_v0");
    let after_sha = hash_bytes_sha256(b"mask_v1");
    manifest.human_edited_instances.push(HumanEditRecord {
        edit_id: "edit_001".into(),
        timestamp_utc: "2026-06-01T12:15:00Z".into(),
        mask_id: "nuclei_u16".into(),
        instance_id: 2,
        action: HumanEditAction::Split,
        reviewer: "analyst_a".into(),
        note: "Split touching diploid pair".into(),
        before_sha256: before_sha,
        after_sha256: after_sha.clone(),
    });

    manifest.provenance_dag.push(make_provenance_node(
        "seg_node_1",
        "segmentation_3d",
        vec!["src_confocal".into()],
        "{\"method\":\"otsu_watershed\",\"min_area\":20}",
        after_sha,
    ));

    StudyBundle {
        manifest,
        masks: vec![StudyMaskPayload {
            mask_id: "nuclei_u16".into(),
            source_id: "src_confocal".into(),
            pixels: StudyMaskPixels::U16 {
                width: 8,
                height: 4,
                pixels: mask_pixels,
            },
        }],
        tables: vec![StudyTablePayload {
            table_id: "cell_metrics".into(),
            name: "Single-Cell Quantitative Features".into(),
            columns: vec![
                "cell_id".into(),
                "area_um2".into(),
                "mean_gfp".into(),
                "condition".into(),
            ],
            rows: vec![
                vec!["1".into(), "45.5".into(), "312.4".into(), "control".into()],
                vec!["2".into(), "88.0".into(), "640.2".into(), "treated".into()],
                vec!["3".into(), "15.2".into(), "95.0".into(), "debris".into()],
                vec!["4".into(), "150.0".into(), "810.5".into(), "doublet".into()],
            ],
        }],
        exports: vec![StudyExportPayload {
            name: "figure1.svg".into(),
            media_type: "image/svg+xml".into(),
            bytes:
                b"<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"89mm\" height=\"50mm\"></svg>"
                    .to_vec(),
        }],
    }
}

#[test]
fn study_atomic_save_verify_summarize_and_query_roundtrip() {
    let dir = fresh_temp_study_dir("roundtrip");
    let bundle = build_demo_study_bundle();

    let saved = save_study_atomic(&dir, &bundle).unwrap();
    assert_eq!(saved.schema_version, STUDY_SCHEMA_VERSION);
    assert!(!saved.provenance_root_sha256.is_empty());

    let loaded = load_study(&dir).unwrap();
    assert_eq!(loaded, saved);

    let report = verify_study_integrity(&dir).unwrap();
    assert!(report.valid, "integrity errors: {:?}", report.errors);
    assert!(report.provenance_root_verified);
    assert_eq!(report.checked_masks, 1);
    assert_eq!(report.checked_tables, 1);
    assert_eq!(report.checked_exports, 1);
    assert_eq!(report.checked_dag_nodes, 1);

    let summary = summarize_study(&loaded);
    assert_eq!(summary.source_count, 1);
    assert_eq!(summary.calibrated_source_count, 1);
    assert_eq!(summary.total_mask_instances, 3);
    assert_eq!(summary.total_table_rows, 4);
    assert_eq!(summary.active_gate_count, 1);
    assert_eq!(summary.human_edit_count, 1);
    assert!(summary.research_use_only);

    // Query with manifest active gate (30 <= area_um2 <= 120) + descending sort
    let qres = query_study_table(
        &dir,
        "cell_metrics",
        &StudyTableQuery {
            apply_manifest_active_gates: true,
            select_columns: Some(vec!["cell_id".into(), "area_um2".into()]),
            sort_by: Some(("mean_gfp".into(), true)),
            ..StudyTableQuery::default()
        },
    )
    .unwrap();
    assert_eq!(qres.total_rows, 4);
    assert_eq!(qres.matched_rows, 2);
    assert_eq!(qres.columns, vec!["cell_id", "area_um2"]);
    assert_eq!(qres.rows[0], vec!["2", "88.0"]);
    assert_eq!(qres.rows[1], vec!["1", "45.5"]);

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn study_rejects_path_traversal_tampering_and_symlinks() {
    // Path traversal sanitization
    for bad in [
        "", ".", "..", ".hidden", "../evil", "a/b", "a\\b", "c:foo", "x..y",
    ] {
        assert!(
            sanitize_study_component(bad).is_err(),
            "expected unsafe component {bad:?} to be rejected"
        );
    }
    assert!(validate_bundle_relative_path("tables/../study.json", "tables").is_err());
    assert!(validate_bundle_relative_path("/etc/passwd", "tables").is_err());
    assert!(validate_bundle_relative_path("masks/sub/a.tif", "masks").is_err());

    let dir = fresh_temp_study_dir("tamper");
    let bundle = build_demo_study_bundle();
    save_study_atomic(&dir, &bundle).unwrap();

    // Tamper CSV -> integrity check fails
    std::fs::write(
        dir.join("tables/cell_metrics.csv"),
        "cell_id,area_um2,mean_gfp,condition\n1,999.0,312.4,control\n",
    )
    .unwrap();
    let rep = verify_study_integrity(&dir).unwrap();
    assert!(!rep.valid);
    assert!(rep.errors.iter().any(|e| e.contains("sha256 mismatch")));

    // Symlinked study root is refused
    #[cfg(unix)]
    {
        let link = std::env::temp_dir().join(format!(
            "pixelogy_study_symlink_{}.pixelogy-study",
            std::process::id()
        ));
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&dir, &link).unwrap();
        assert!(load_study(&link).is_err());
        assert!(verify_study_integrity(&link).is_err());
        let _ = std::fs::remove_file(&link);
    }

    // Symlinked `masks/` subdirectory must be refused AND skipped (zero reads follow the symlink!)
    #[cfg(unix)]
    {
        let sym_dir = fresh_temp_study_dir("symlink_masks_subdir");
        let ext_dir =
            std::env::temp_dir().join(format!("pixelogy_study_ext_masks_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&ext_dir);
        std::fs::create_dir_all(&ext_dir).unwrap();
        save_study_atomic(&sym_dir, &bundle).unwrap();
        // Move real masks/ aside and replace with a symlink to external directory containing a decoy file
        std::fs::remove_dir_all(sym_dir.join("masks")).unwrap();
        std::fs::write(ext_dir.join("nuclei_v1.tif"), b"decoy-outside-bundle").unwrap();
        std::os::unix::fs::symlink(&ext_dir, sym_dir.join("masks")).unwrap();

        let rep = verify_study_integrity(&sym_dir).unwrap();
        assert!(!rep.valid, "symlinked masks/ must fail integrity check");
        assert_eq!(
            rep.checked_masks, 0,
            "verify_study_integrity must skip reading entries inside symlinked masks/"
        );
        assert!(
            rep.errors.iter().any(|e| e.contains("symlink refused")),
            "expected symlink refused error, got: {:?}",
            rep.errors
        );
        assert!(
            !rep.errors.iter().any(|e| e.contains("sha256 mismatch")),
            "must not read decoy file across symlinked masks/, got: {:?}",
            rep.errors
        );

        let _ = std::fs::remove_dir_all(&sym_dir);
        let _ = std::fs::remove_dir_all(&ext_dir);
    }

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn study_rust_bundle_roundtrips_through_python_and_r_sdks() {
    let dir = fresh_temp_study_dir("sdk_roundtrip");
    let bundle = build_demo_study_bundle();
    let saved = save_study_atomic(&dir, &bundle).unwrap();

    let sdk_dir =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../packages/pixelogy-study-sdk");
    assert!(sdk_dir.join("pixelogy_study.py").exists());
    assert!(sdk_dir.join("pixelogy_study.R").exists());

    // 1. Verify Python SDK round-trip on the Rust-generated .pixelogy-study bundle
    if let Ok(out) = std::process::Command::new("python3")
        .arg("-c")
        .arg(
            "import sys; sys.path.insert(0, sys.argv[1]); import pixelogy_study as ps; \
             ver = ps.verify_study(sys.argv[2]); assert ver.valid, ver.errors; \
             assert ver.provenance_root_verified; \
             m = ps.load_study(sys.argv[2]); assert m['study_id'] == 'mito_confocal_01'; \
             msk = ps.load_mask(sys.argv[2], 'nuclei_u16'); \
             tbl = ps.load_table(sys.argv[2], 'cell_metrics', as_dataframe=False); \
             assert len(tbl) == 4 and tbl[1]['condition'] == 'treated'; \
             print(m['provenance_root_sha256'])",
        )
        .arg(&sdk_dir)
        .arg(&dir)
        .output()
    {
        assert!(
            out.status.success(),
            "Python SDK round-trip failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let py_root = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(py_root, saved.provenance_root_sha256);
    }

    // 2. Verify R SDK round-trip if Rscript is available on PATH
    if let Ok(out) = std::process::Command::new("Rscript")
        .arg("-e")
        .arg(
            "args <- commandArgs(trailingOnly=TRUE); source(file.path(args[1], 'pixelogy_study.R')); \
             ver <- verify_pixelogy_study(args[2]); \
             if (!isTRUE(ver$valid)) { cat(paste(ver$errors, collapse='; '), '\\n', file=stderr()); quit(status=1) }; \
             st <- read_pixelogy_study(args[2], load_masks=FALSE); \
             stopifnot(identical(st$manifest$study_id, 'mito_confocal_01')); \
             stopifnot(nrow(st$tables$cell_metrics) == 4L); \
             cat(st$manifest$provenance_root_sha256, '\\n', sep='')",
        )
        .arg(&sdk_dir)
        .arg(&dir)
        .output()
    {
        assert!(
            out.status.success(),
            "R SDK round-trip failed: stdout={} stderr={}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
        let r_root = String::from_utf8_lossy(&out.stdout).trim().to_string();
        assert_eq!(r_root, saved.provenance_root_sha256);
    }

    let _ = std::fs::remove_dir_all(&dir);
}
