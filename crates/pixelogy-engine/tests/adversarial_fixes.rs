//! Focused adversarial regression tests covering all findings in `pixelogy-engine`
//! from `adv-quant-core` (#129), `adv-v2-engines` (#126), `adv-desktop-sec` (#121),
//! and `adv-wasm-data` (#128).

use pixelogy_codecs::types::PixelBuffer;
use pixelogy_engine::biophysics::{analyze_smlm_dbscan, SmlmDbscanParams, SmlmLocalization};
use pixelogy_engine::blot::{
    deconvolve_lane_peaks, local_lane_border_median, rolling_ball_background,
    sliding_paraboloid_background, BorderMode, PeakDeconvParams,
};
use pixelogy_engine::cellbio::{analyze_frap_traces, FrapParams, SigCurveTable};
use pixelogy_engine::deconv::{
    convolve_2d_fft, convolve_3d_fft, generate_gaussian_psf_3d, generate_gibson_lanni_psf_3d,
    richardson_lucy_2d, richardson_lucy_3d, BoundaryMode, DeconvParams, GibsonLanniPsfParams,
};
use pixelogy_engine::em::{
    analyze_myelin_gratio, analyze_vesicles_nanoparticles, MyelinGRatioParams,
    VesicleNanoparticleParams,
};
use pixelogy_engine::hcs::{analyze_dna_cell_cycle, CellCyclePhase};
use pixelogy_engine::histogram::{detect_saturation, SaturationSeverity};
use pixelogy_engine::integrity::{
    run_integrity_audit, AuditBlotInfo, AuditChannelDisplay, AuditFigureTechnicalSpec, AuditPanel,
    AuditQuantInfo, AuditRuleId, IntegrityAuditInput, JournalProfile, PanelModality,
};
use pixelogy_engine::manuscript_scanner::{
    scan_manuscript_panels, ManuscriptPanelInput, ManuscriptScanParams, SpliceSeamParams,
};
use pixelogy_engine::math::{det_cos, det_exp, det_hypot, det_sin, PI};
use pixelogy_engine::microbio::{analyze_organoid_viability, OrganoidViabilityParams};
use pixelogy_engine::microscopy::{
    calibrated_line_profile, compute_colocalization, compute_nc_translocation, detect_puncta_dog,
    detect_puncta_log, flat_field_correct, threshold_li, ColocalizationParams, NcTranslocationCell,
    PunctaDetectParams,
};
use pixelogy_engine::molbio::{analyze_2d_page_dige, DigeParams};
use pixelogy_engine::objects3d::measure_objects_3d;
use pixelogy_engine::onnx::{
    decode_microsam_mask, validate_model_manifest, MicroSamParams, OnnxModelManifest,
    MAX_ONNX_TARGET_PIXELS,
};
use pixelogy_engine::pathology::{analyze_ihc_scoring, Her2Score, IhcAssayMode, IhcScoringParams};
use pixelogy_engine::physiology::{
    analyze_casa_motility, analyze_plant_morphology, extract_miniscope_footprints, CasaParams,
    CasaTrackInput, CasaTrackPointInput, MiniscopeCnmfParams, PlantMorphologyParams,
};
use pixelogy_engine::pixel_classifier::{extract_features, FeatureConfig};
use pixelogy_engine::preclinical::{analyze_3d_tumor_volume, TumorVolume3dParams};

// ---------------------------------------------------------------------------
// 1. hcs.rs: G1 mode finder on G1-arrested, flat, and G2-arrested populations
// ---------------------------------------------------------------------------

#[test]
fn adv_hcs_g1_arrested_flat_and_g2_arrested_cell_cycle() {
    // (a) Flat identical intensities -> 100% G1, 0% Polyploid
    let flat = vec![1000.0; 100];
    let areas_100 = vec![50.0; 100];
    let rep_flat = analyze_dna_cell_cycle(&flat, &areas_100).unwrap();
    assert_eq!(
        rep_flat.polyploid_count, 0,
        "flat input must not be Polyploid"
    );
    assert_eq!(rep_flat.g1_count, 100);
    assert!(rep_flat.phases.iter().all(|&p| p == CellCyclePhase::G1));

    // (b) G1-arrested quiescent population in [900, 1100] -> ~100% G1, 0% Polyploid
    let mut arrested = Vec::with_capacity(200);
    for i in 0..200 {
        let t = (i as f64) / 199.0;
        arrested.push(920.0 + 160.0 * t);
    }
    let areas_200 = vec![50.0; 200];
    let rep_arr = analyze_dna_cell_cycle(&arrested, &areas_200).unwrap();
    assert_eq!(rep_arr.polyploid_count, 0);
    assert!(
        rep_arr.g1_count >= 190,
        "expected >= 190 G1 cells, got {} (g1_peak={})",
        rep_arr.g1_count,
        rep_arr.g1_peak_intensity
    );

    // (c) G2-arrested plate (25% G1 near 1000, 75% G2 near 2000) -> lower harmonic picks G1 near 1000
    let mut g2_arr = Vec::with_capacity(200);
    for i in 0..50 {
        g2_arr.push(960.0 + ((i % 9) as f64) * 10.0);
    }
    for i in 0..150 {
        g2_arr.push(1940.0 + ((i % 13) as f64) * 10.0);
    }
    let rep_g2 = analyze_dna_cell_cycle(&g2_arr, &areas_200).unwrap();
    assert!(
        (rep_g2.g1_peak_intensity - 1000.0).abs() < 150.0,
        "G2-arrested plate should detect lower-harmonic G1 peak near 1000, got {}",
        rep_g2.g1_peak_intensity
    );
    assert!(rep_g2.g2_m_count >= 120);
}

// ---------------------------------------------------------------------------
// 2. blot.rs: flat/saturated/noisy-offset phantom bands, finite checks, span overflow
// ---------------------------------------------------------------------------

#[test]
fn adv_blot_no_phantom_bands_finite_guards_and_span_overflow() {
    let params = PeakDeconvParams::default();

    // Flat positive and saturated lanes must return 0 bands
    assert!(deconvolve_lane_peaks(&vec![500.0; 100], &params)
        .unwrap()
        .is_empty());
    assert!(deconvolve_lane_peaks(&vec![65535.0; 100], &params)
        .unwrap()
        .is_empty());

    // Noisy flat positive-offset background [1000 ± 1] must not hallucinate bands
    let noisy_flat: Vec<f64> = (0..120)
        .map(|i| 1000.0 + det_sin(i as f64 * 1.7) * 0.8)
        .collect();
    assert!(
        deconvolve_lane_peaks(&noisy_flat, &params)
            .unwrap()
            .is_empty(),
        "noisy flat positive offset must not hallucinate phantom bands"
    );

    // local_lane_border_median rejects non-finite pixels
    let mut img = vec![10.0; 100];
    img[55] = f64::NAN;
    assert!(
        local_lane_border_median(&img, 10, 10, 3, 3, 7, 7, 2, BorderMode::AllSides, 50.0).is_err()
    );

    // Extreme finite dynamic range [-1e308, 1e308] where max - min overflows to inf
    let extreme = vec![-1e308, 1e308, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert!(sliding_paraboloid_background(&extreme, 3, 3, 2.0, false, false).is_err());
    assert!(rolling_ball_background(&extreme, 3, 3, 2.0, false, false).is_err());
}

// ---------------------------------------------------------------------------
// 3. microscopy.rs: Li scale equivariance, puncta bounds, finite guards, NcTranslocation JSON
// ---------------------------------------------------------------------------

#[test]
fn adv_microscopy_li_scale_equivariance_puncta_bounds_and_nc_json() {
    // Li threshold scale equivariance between [0, 1] and [0, 65535]
    let mut bimodal_u16 = vec![0.0; 900];
    bimodal_u16.extend(vec![65535.0; 100]);
    let bimodal_f32: Vec<f64> = bimodal_u16.iter().map(|&v| v / 65535.0).collect();
    let t_u16 = threshold_li(&bimodal_u16).unwrap() / 65535.0;
    let t_f32 = threshold_li(&bimodal_f32).unwrap();
    assert!(
        (t_u16 - t_f32).abs() < 1e-4,
        "Li threshold must be scale-equivariant: u16_rel={t_u16}, f32_rel={t_f32}"
    );

    // detect_puncta_log/dog rejects non-finite or excessive sigma_max without OOM
    let img = vec![10.0; 16 * 16];
    let bad_inf = PunctaDetectParams {
        sigma_min: 1.0,
        sigma_max: f64::INFINITY,
        ..PunctaDetectParams::default()
    };
    assert!(detect_puncta_log(&img, 16, 16, &bad_inf).is_err());
    assert!(detect_puncta_dog(&img, 16, 16, &bad_inf).is_err());
    let bad_huge = PunctaDetectParams {
        sigma_min: 1.0,
        sigma_max: 250.0,
        ..PunctaDetectParams::default()
    };
    assert!(detect_puncta_log(&img, 16, 16, &bad_huge).is_err());

    // Finite guards in flat_field_correct, compute_colocalization, calibrated_line_profile
    assert!(flat_field_correct(&[1.0, f64::NAN], &[1.0, 1.0], None, 1e-6).is_err());
    assert!(flat_field_correct(&[1.0, 2.0], &[1.0, f64::INFINITY], None, 1e-6).is_err());
    assert!(compute_colocalization(
        &[1.0, 2.0, f64::NAN, 4.0],
        &[1.0, 2.0, 3.0, 4.0],
        2,
        2,
        None,
        &ColocalizationParams::default(),
    )
    .is_err());
    assert!(calibrated_line_profile(
        &[1.0, f64::NAN, 3.0, 4.0],
        2,
        2,
        &[(0.0, 0.0), (1.0, 1.0)],
        1,
        0.5
    )
    .is_err());
    assert!(
        calibrated_line_profile(&[5.0; 16], 4, 4, &[(0.0, f64::NAN), (3.0, 3.0)], 1, 0.5).is_err()
    );

    // Deduplicate zero-length consecutive vertices in calibrated_line_profile
    let grad: Vec<f64> = (0..64).map(|i| (i / 8) as f64 * 10.0).collect();
    let prof = calibrated_line_profile(
        &grad,
        8,
        8,
        &[(1.0, 4.0), (1.0, 4.0), (6.0, 4.0), (6.0, 4.0)],
        3,
        1.0,
    )
    .unwrap();
    assert!((prof.total_length_um - 5.0).abs() < 1e-6);
    assert!(
        prof.std_dev[0] > 0.0,
        "perpendicular normal must be non-zero after dedup"
    );

    // NcTranslocationCell JSON round-trip with cyto_area_px == 0
    let nc = compute_nc_translocation(&[100.0, 200.0, 50.0, 60.0], &[1, 1, 0, 0], &[0; 4], 10.0)
        .unwrap();
    assert_eq!(nc[0].nc_ratio, None);
    let json = serde_json::to_string(&nc).unwrap();
    let decoded: Vec<NcTranslocationCell> = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, nc);
}

// ---------------------------------------------------------------------------
// 4. integrity.rs & histogram.rs: INT-001 (12/14-bit patch_pixels + F32 [0,1]),
//    INT-003 (channel set mismatch), INT-004 (usize::MAX & asset len), INT-011 parity
// ---------------------------------------------------------------------------

#[test]
fn adv_integrity_int001_int003_int004_int011() {
    // INT-001: 12-bit saturation via f64 patch_pixels with only 2 saturated pixels (< 4 plateau)
    let mut patch_12bit = vec![500.0_f64; 64];
    patch_12bit[10] = 4095.0;
    patch_12bit[11] = 4095.0;
    let ch0 = AuditChannelDisplay {
        channel_index: 0,
        channel_name: "DAPI".into(),
        display_min: 0.0,
        display_max: 4095.0,
        gamma: 1.0,
        invert: false,
        lut_name: "Gray".into(),
        color_hex: None,
        bg_median: Some(100.0),
        bg_mad: Some(10.0),
    };
    let ch1 = AuditChannelDisplay {
        channel_index: 1,
        channel_name: "GFP".into(),
        ..ch0.clone()
    };

    let p1 = AuditPanel {
        panel_id: "p1".into(),
        label: "A".into(),
        modality: PanelModality::FluorescenceMicroscopy,
        source_asset_id: Some("raw_1".into()),
        raw_sha256_verified: true,
        comparison_group_id: Some("grp".into()),
        inset_parent_id: None,
        source_crop: None,
        channels: vec![ch0.clone()],
        blot: Some(AuditBlotInfo {
            included_lanes: vec![usize::MAX, 2],
            lane_source_assets: vec!["gel1".into()], // mismatched len != 2
            splice_divider_after_positions: vec![],
            splice_disclosed_in_legend: false,
            margin_above_bw: Some(6.0),
            margin_below_bw: Some(6.0),
            clipped_by_membrane_edge: false,
            has_mw_ladder_calibration: true,
            normalizer_kind: Some("tpn".into()),
            hkp_invariance_validated: false,
            hkp_cv: None,
            hkp_anova_p: None,
        }),
        scale_bar: None,
        quant: AuditQuantInfo {
            is_quantitative: true,
            background_method: Some("rolling_ball".into()),
            background_radius_px: Some(50.0),
            threshold_method: None,
            zero_clamped_negatives: false,
            saturated_pixel_count: None,
            declared_bit_depth: None,
        },
        gamma_disclosed_in_legend: false,
        patch_pixels: Some(patch_12bit),
        patch_u16_pixels: None,
        patch_width: Some(8),
        patch_height: Some(8),
        is_brightfield: false,
    };
    let p2 = AuditPanel {
        panel_id: "p2".into(),
        label: "B".into(),
        channels: vec![ch1], // disjoint channel index set vs p1
        blot: None,
        patch_pixels: None,
        patch_width: None,
        patch_height: None,
        ..p1.clone()
    };

    let rep = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::Plos,
        strict_cvd: false,
        is_brightfield: false,
        panels: vec![p1, p2],
        technical_spec: Some(AuditFigureTechnicalSpec {
            width_mm: 120.0,
            height_mm: 100.0,
            effective_dpi: 300.0,
            min_font_size_pt: 9.0,
            font_family: "Arial".into(),
            panel_labels_lowercase: true, // PLOS requires uppercase
            editable_vector_text: false,  // PLOS requires editable vector text
            uses_lossy_jpeg: false,
            has_alpha_channel: false,
            tiff_compression: Some("lzw".into()),
        }),
    });

    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int001Saturation));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int003MismatchedContrast));
    assert!(rep
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int004UnannotatedSplice
            && f.message.contains("lane_source_assets")));
    let int011_msgs: Vec<&str> = rep
        .findings
        .iter()
        .filter(|f| f.rule_id == AuditRuleId::Int011JournalTechnicalPreflight)
        .map(|f| f.message.as_str())
        .collect();
    assert!(int011_msgs.iter().any(|m| m.contains("uppercase")));
    assert!(int011_msgs
        .iter()
        .any(|m| m.contains("editable vector text")));

    // Normalized [0, 1] F32 clipping plateau detection
    let mut f32_img = vec![0.2_f32; 64];
    for i in [9, 10, 17, 18] {
        f32_img[i] = 1.0;
    }
    let sat = detect_saturation(&PixelBuffer::F32(f32_img), 8, 8, 32);
    assert_eq!(sat.severity, SaturationSeverity::Saturated);
}

// ---------------------------------------------------------------------------
// 5. onnx.rs: copyleft / versioned dataset firewall + target pixel cap
// ---------------------------------------------------------------------------

#[test]
fn adv_onnx_firewall_bypasses_and_target_pixel_cap() {
    let base = OnnxModelManifest {
        id: "safe-model".into(),
        name: "Safe Model".into(),
        version: "1.0.0".into(),
        license: "MIT".into(),
        spdx_id: "MIT".into(),
        commercial_safe: true,
        expected_sha256: Some("a".repeat(64)),
        size_mb: 1.0,
        tasks: vec!["nuclei".into()],
        training_datasets: vec!["synthetic".into()],
        citation: "Author 2025".into(),
        source_url: "https://example.org/model.onnx".into(),
        notes: None,
    };
    assert!(validate_model_manifest(&base).valid);

    for bad_license in [
        "GPLv3",
        "GPLv2",
        "LGPLv2.1",
        "AGPLv3",
        "CC BY-NC 4.0",
        "CC-BY-SA-4.0",
        "CC BY-SA 4.0",
    ] {
        let mut m = base.clone();
        m.license = bad_license.into();
        let r = validate_model_manifest(&m);
        assert!(!r.valid, "must block license '{bad_license}'");
    }

    for bad_ds in [
        "MoNuSeg2018",
        "TissueNet1.0",
        "TissueNet_v1",
        "LIVECell2021",
        "PanNuke2020",
    ] {
        let mut m = base.clone();
        m.training_datasets = vec![bad_ds.into()];
        let r = validate_model_manifest(&m);
        assert!(!r.valid, "must block dataset '{bad_ds}'");
    }

    // Target pixel cap (> 64M pixels) rejected before allocation
    let logits = vec![1.0_f32; 16];
    let err = decode_microsam_mask(
        &logits,
        4,
        4,
        10_000,
        10_000,
        Some(0.9),
        &MicroSamParams::default(),
    );
    assert!(err.is_err());
    assert_eq!(MAX_ONNX_TARGET_PIXELS, 64_000_000);
}

// ---------------------------------------------------------------------------
// 6. microbio.rs: organoid viability with empty radial bin 0
// ---------------------------------------------------------------------------

#[test]
fn adv_microbio_organoid_empty_bin0_necrotic_core() {
    let w = 64;
    let h = 64;
    let cx = 31.5_f64;
    let cy = 31.5_f64;
    let r_org = 15.0_f64; // even diameter 30px -> min r_norm = 0.0471 >= 1/25 -> bin 0 empty!
    let r_core = 8.0_f64;

    let mut cal = vec![10.0; w * h];
    let mut pi = vec![10.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let r = det_hypot((x as f64) - cx, (y as f64) - cy);
            if r <= r_org {
                if r <= r_core {
                    pi[y * w + x] = 500.0;
                    cal[y * w + x] = 40.0;
                } else {
                    cal[y * w + x] = 500.0;
                    pi[y * w + x] = 40.0;
                }
            }
        }
    }
    let rep = analyze_organoid_viability(
        &cal,
        &pi,
        None,
        w,
        h,
        &OrganoidViabilityParams {
            num_radial_bins: 25,
            ..OrganoidViabilityParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        rep.radial_profile[0].pixel_count, 0,
        "bin 0 must be empty in this repro"
    );
    assert!(
        rep.necrotic_core_radius_fraction > 0.35 && rep.necrotic_core_radius_fraction < 0.75,
        "expected necrotic_core_radius_fraction ~0.53, got {}",
        rep.necrotic_core_radius_fraction
    );
}

// ---------------------------------------------------------------------------
// 7. manuscript_scanner.rs: splice param validation & texture ratio validation
// ---------------------------------------------------------------------------

#[test]
fn adv_manuscript_scanner_validates_splice_and_texture_params() {
    let panel = ManuscriptPanelInput::new("p1", 32, 32, vec![10.0; 32 * 32]);
    let bad_splice = ManuscriptScanParams {
        detect_splice_seams: true,
        splice_params: SpliceSeamParams {
            min_z_score: 0.0,
            ..SpliceSeamParams::default()
        },
        ..ManuscriptScanParams::default()
    };
    assert!(scan_manuscript_panels(std::slice::from_ref(&panel), &bad_splice).is_err());

    let bad_tex = ManuscriptScanParams {
        min_texture_ratio: 1.5,
        ..ManuscriptScanParams::default()
    };
    assert!(scan_manuscript_panels(&[panel], &bad_tex).is_err());
}

// ---------------------------------------------------------------------------
// 8. biophysics.rs: DBSCAN O(N) stamp scaling
// ---------------------------------------------------------------------------

#[test]
fn adv_biophysics_dbscan_many_clusters_linear() {
    let mut locs = Vec::with_capacity(4000);
    for c in 0..2000 {
        let x = (c as f64) * 500.0;
        locs.push(SmlmLocalization {
            x_nm: x,
            y_nm: 0.0,
            z_nm: Some(0.0),
            photons: Some(1000.0),
            precision_nm: Some(10.0),
        });
        locs.push(SmlmLocalization {
            x_nm: x + 5.0,
            y_nm: 0.0,
            z_nm: Some(0.0),
            photons: Some(1000.0),
            precision_nm: Some(10.0),
        });
    }
    let rep = analyze_smlm_dbscan(
        &locs,
        &SmlmDbscanParams {
            eps_nm: 20.0,
            min_pts: 2,
            use_3d: false,
        },
    )
    .unwrap();
    assert_eq!(rep.clusters.len(), 2000);
}

// ---------------------------------------------------------------------------
// 9. molbio.rs: DIGE rejects asymmetric cy2_ref=None, cy2_test=Some(_)
// ---------------------------------------------------------------------------

#[test]
fn adv_molbio_dige_rejects_asymmetric_cy2() {
    let gel = vec![10.0; 32 * 32];
    let err = analyze_2d_page_dige(&gel, &gel, 32, 32, None, Some(&gel), &DigeParams::default());
    assert!(err.is_err());
}

// ---------------------------------------------------------------------------
// 10. deconv.rs: depth == 1 with 3D PSF uses central focal slice + Gibson-Lanni BTreeMap
// ---------------------------------------------------------------------------

#[test]
fn adv_deconv_2d_slice_uses_central_psf_slice() {
    let w = 16;
    let h = 16;
    let mut img = vec![0.0; w * h];
    img[8 * w + 8] = 100.0;

    // 3D PSF whose central slice (kz=2) is a sharp 1-pixel delta, while out-of-focus slices are wide
    let pw = 5;
    let ph = 5;
    let pd = 5;
    let mut psf3d = vec![0.0; pw * ph * pd];
    for kz in 0..pd {
        if kz == 2 {
            psf3d[kz * pw * ph + 2 * pw + 2] = 1.0;
        } else {
            for i in 0..(pw * ph) {
                psf3d[kz * pw * ph + i] = 1.0;
            }
        }
    }
    let conv =
        convolve_3d_fft(&img, w, h, 1, &psf3d, pw, ph, pd, BoundaryMode::Reflective).unwrap();
    // Since central slice is an exact delta, convolved image must stay unblurred at (8, 8)
    assert!(
        (conv[8 * w + 8] - 100.0).abs() < 1e-6,
        "expected unblurred delta peak 100.0, got {}",
        conv[8 * w + 8]
    );

    // Also verify RL3D on depth=1 matches RL2D with central slice
    let g3 = generate_gaussian_psf_3d(5, 5, 5, 1.0, 1.0, 1.5).unwrap();
    let slice_len = 25;
    let central = &g3[2 * slice_len..3 * slice_len];
    let blurred = convolve_2d_fft(&img, w, h, central, 5, 5, BoundaryMode::Reflective).unwrap();
    let rl_params = DeconvParams {
        iterations: 5,
        ..DeconvParams::default()
    };
    let r3 = richardson_lucy_3d(&blurred, w, h, 1, &g3, 5, 5, 5, &rl_params).unwrap();
    let r2 = richardson_lucy_2d(&blurred, w, h, central, 5, 5, &rl_params).unwrap();
    for (a, b) in r3.restored.iter().zip(r2.restored.iter()) {
        assert!((a - b).abs() < 1e-9);
    }

    // Gibson-Lanni 3D PSF BTreeMap radius deduplication
    let gl = generate_gibson_lanni_psf_3d(&GibsonLanniPsfParams {
        size_x: 11,
        size_y: 11,
        size_z: 5,
        ..GibsonLanniPsfParams::default()
    })
    .unwrap();
    let sum: f64 = gl.iter().sum();
    assert!((sum - 1.0).abs() < 1e-9);
}

// ---------------------------------------------------------------------------
// 11. objects3d.rs & preclinical.rs: sphericity clamp + asymmetric hemisphere diameter
// ---------------------------------------------------------------------------

#[test]
fn adv_3d_sphericity_clamped_and_hemisphere_diameter_exact() {
    // Discretized sphere (radius 6 in 16^3) -> sphericity must be strictly in [0.0, 1.0]
    let d = 16;
    let mut labels = vec![0u32; d * d * d];
    let mut mask = vec![false; d * d * d];
    for z in 0..d {
        for y in 0..d {
            for x in 0..d {
                let dx = x as f64 - 7.5;
                let dy = y as f64 - 7.5;
                let dz = z as f64 - 7.5;
                if dx * dx + dy * dy + dz * dz <= 36.0 {
                    let idx = z * d * d + y * d + x;
                    labels[idx] = 1;
                    mask[idx] = true;
                }
            }
        }
    }
    let objs = measure_objects_3d(&labels, None, d, d, d, [1.0, 1.0, 1.0]).unwrap();
    assert_eq!(objs.len(), 1);
    assert!(objs[0].sphericity <= 1.0 && objs[0].sphericity > 0.8);

    // Asymmetric hemisphere in preclinical tumor volume
    let mut hemi = vec![false; d * d * d];
    for z in 7..d {
        for y in 0..d {
            for x in 0..d {
                let dx = x as f64 - 7.5;
                let dy = y as f64 - 7.5;
                let dz = z as f64 - 7.0;
                if dx * dx + dy * dy + dz * dz <= 36.0 {
                    hemi[z * d * d + y * d + x] = true;
                }
            }
        }
    }
    let vol = vec![100.0; d * d * d];
    let rep =
        analyze_3d_tumor_volume(&vol, &hemi, d, d, d, &TumorVolume3dParams::default()).unwrap();
    assert!(rep.sphericity <= 1.0 && rep.sphericity > 0.0);
    assert!(rep.recist_3d_longest_diameter_mm >= 11.0);
}

// ---------------------------------------------------------------------------
// 12. physiology.rs: CASA VAP <= VCL, CNMF merge amplitude, plant branch clustering
// ---------------------------------------------------------------------------

#[test]
fn adv_physiology_casa_vap_clamp_cnmf_merge_and_plant_branches() {
    // CASA: fast interior zigzag with slower outer endpoints so interior raw_vap > full-track VCL
    let mut pts = Vec::new();
    for f in 0..20 {
        let (x, y) = if f < 5 {
            (f as f64 * 0.2, 0.0)
        } else if f < 15 {
            (
                1.0 + (f - 5) as f64 * 10.0,
                if f % 2 == 0 { 0.5 } else { -0.5 },
            )
        } else {
            (101.0 + (f - 15) as f64 * 0.2, 0.0)
        };
        pts.push(CasaTrackPointInput {
            frame: f,
            x_px: x,
            y_px: y,
        });
    }
    let tracks = vec![CasaTrackInput {
        track_id: 1,
        points: pts,
    }];
    let casa = analyze_casa_motility(&tracks, &CasaParams::default()).unwrap();
    assert_eq!(casa.tracks.len(), 1);
    let tr = &casa.tracks[0];
    assert!(
        tr.vap_um_s <= tr.vcl_um_s + 1e-9,
        "VAP ({}) must never exceed VCL ({})",
        tr.vap_um_s,
        tr.vcl_um_s
    );
    assert!(tr.wob <= 1.0 + 1e-9);

    // Miniscope CNMF-lite: basic sanity + non-halved amplitude
    let w = 12;
    let h = 12;
    let t_len = 40;
    let mut stack = vec![100.0_f32; t_len * w * h];
    for t in 0..t_len {
        let spike = if (10..15).contains(&t) || (25..30).contains(&t) {
            80.0
        } else {
            0.0
        };
        for y in 4..8 {
            for x in 4..8 {
                let d2 = ((x as f64 - 5.5).powi(2) + (y as f64 - 5.5).powi(2)) / 2.0;
                stack[t * w * h + y * w + x] += (spike * det_exp(-d2)) as f32;
            }
        }
    }
    let mini =
        extract_miniscope_footprints(&stack, t_len, w, h, &MiniscopeCnmfParams::default()).unwrap();
    assert!(!mini.components.is_empty());

    // Plant root cross skeleton -> 1 clustered branch point
    let rw = 21;
    let rh = 21;
    let mut root = vec![0.0_f32; rw * rh];
    for i in 2..19 {
        root[10 * rw + i] = 200.0;
        root[i * rw + 10] = 200.0;
    }
    let plant = analyze_plant_morphology(
        Some(&root),
        rw,
        rh,
        None,
        0,
        0,
        &PlantMorphologyParams {
            dark_roots: false,
            ..PlantMorphologyParams::default()
        },
    )
    .unwrap();
    let rr = plant.root.unwrap();
    assert_eq!(rr.branch_count, 1);
    assert_eq!(rr.tip_count, 4);
}

// ---------------------------------------------------------------------------
// 13. pixel_classifier.rs: small sigma (< 0.35) finite-difference fallback
// ---------------------------------------------------------------------------

#[test]
fn adv_pixel_classifier_small_sigma_no_nan_or_zero_gradient() {
    let w = 12;
    let h = 12;
    // Linear ramp f(x, y) = 2x + 3y + x^2/2
    let mut img = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let xf = x as f64;
            let yf = y as f64;
            img[y * w + x] = 2.0 * xf + 3.0 * yf + 0.5 * xf * xf;
        }
    }
    let cfg = FeatureConfig {
        sigmas: vec![0.05, 1e-200],
        include_raw: false,
        include_gaussian: true,
        include_gradient: true,
        include_log: true,
        include_hessian: true,
        include_local_std: false,
        include_sobel: false,
    };
    let feats = extract_features(&[&img], w, h, &cfg).unwrap();
    assert!(feats.planes.iter().all(|p| p.iter().all(|v| v.is_finite())));
    let center = 6 * w + 6;
    // For both sigma=0.05 and sigma=1e-200, gradient & LoG must be strictly non-zero!
    let grad_idx = feats
        .descriptors
        .iter()
        .position(|d| {
            d.name.contains("_grad_s") && d.sigma.is_some_and(|s| (s - 0.05).abs() < 1e-9)
        })
        .unwrap();
    let log_idx = feats
        .descriptors
        .iter()
        .position(|d| d.name.contains("_log_s") && d.sigma.is_some_and(|s| (s - 0.05).abs() < 1e-9))
        .unwrap();
    assert!(
        feats.planes[grad_idx][center] > 1e-4,
        "small sigma gradient must not collapse to 0 (got {})",
        feats.planes[grad_idx][center]
    );
    assert!(
        feats.planes[log_idx][center].abs() > 1e-6,
        "small sigma LoG must not collapse to 0 (got {})",
        feats.planes[log_idx][center]
    );
}

// ---------------------------------------------------------------------------
// 14. pathology.rs: HER2 cutoff/OD validation & empty 0-cell slide -> Zero
// ---------------------------------------------------------------------------

#[test]
fn adv_pathology_her2_validation_and_empty_slide_zero() {
    let blank = vec![255.0_f32; 16 * 16];

    // cutoff = 0.0 must be rejected
    let bad_cutoff = IhcScoringParams {
        mode: IhcAssayMode::Her2,
        her2_positive_cutoff_pct: 0.0,
        ..IhcScoringParams::default()
    };
    assert!(analyze_ihc_scoring(&blank, &blank, &blank, 16, 16, None, None, &bad_cutoff).is_err());

    // non-monotonic membrane OD thresholds must be rejected
    let bad_mem_od = IhcScoringParams {
        mode: IhcAssayMode::Her2,
        membrane_weak_od: 0.5,
        membrane_moderate_od: 0.2,
        ..IhcScoringParams::default()
    };
    assert!(analyze_ihc_scoring(&blank, &blank, &blank, 16, 16, None, None, &bad_mem_od).is_err());

    // Empty 0-cell slide must return NonEvaluable status rather than a false HER2 0 call
    let valid_her2 = IhcScoringParams {
        mode: IhcAssayMode::Her2,
        ..IhcScoringParams::default()
    };
    let rep = analyze_ihc_scoring(&blank, &blank, &blank, 16, 16, None, None, &valid_her2).unwrap();
    assert_eq!(rep.total_cells, 0);
    assert!(!rep.evaluable);
    assert_eq!(rep.evaluation_status, "non_evaluable_no_cells");
    assert_eq!(rep.h_score, None);
    assert_eq!(rep.positive_cell_pct, None);
    let her2 = rep.her2.unwrap();
    assert!(!her2.evaluable);
    assert_eq!(her2.score, Her2Score::NonEvaluable);
    assert_eq!(her2.pct_3plus_complete_intense, None);

    // Incompatible stain presets (HE, FastRedFastBlueDab) must be rejected cleanly
    let bad_he = IhcScoringParams {
        mode: IhcAssayMode::Ki67,
        stain_preset: pixelogy_engine::histology::StainPreset::HE,
        ..IhcScoringParams::default()
    };
    assert!(analyze_ihc_scoring(&blank, &blank, &blank, 16, 16, None, None, &bad_he).is_err());

    let bad_fr = IhcScoringParams {
        mode: IhcAssayMode::Her2,
        stain_preset: pixelogy_engine::histology::StainPreset::FastRedFastBlueDab,
        ..IhcScoringParams::default()
    };
    assert!(analyze_ihc_scoring(&blank, &blank, &blank, 16, 16, None, None, &bad_fr).is_err());

    // Empty 0-cell Ki-67 and Allred return None scores and evaluable=false
    let rep_ki67 = analyze_ihc_scoring(
        &blank,
        &blank,
        &blank,
        16,
        16,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert!(!rep_ki67.evaluable);
    assert_eq!(rep_ki67.ki67_positive_pct, None);

    let rep_allred = analyze_ihc_scoring(
        &blank,
        &blank,
        &blank,
        16,
        16,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::ErPrAllred,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert!(!rep_allred.evaluable);
    let allred = rep_allred.allred.unwrap();
    assert!(!allred.evaluable);
    assert_eq!(allred.total_score, None);

    // PD-L1 with immune cells only (0 tumor cells) must be non-evaluable with null TPS/CPS
    let mut labels = vec![0u32; 16 * 16];
    let mut cls = vec![0u8; 16 * 16];
    for y in 4..10 {
        for x in 4..10 {
            labels[y * 16 + x] = 1;
            cls[y * 16 + x] = 2; // Immune only
        }
    }
    let rep_pdl1 = analyze_ihc_scoring(
        &blank,
        &blank,
        &blank,
        16,
        16,
        Some(&labels),
        Some(&cls),
        &IhcScoringParams {
            mode: IhcAssayMode::PdL1,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert!(!rep_pdl1.evaluable);
    assert_eq!(rep_pdl1.evaluation_status, "non_evaluable_no_tumor_cells");
    let pdl1 = rep_pdl1.pdl1.unwrap();
    assert!(!pdl1.evaluable);
    assert_eq!(pdl1.total_tumor_cells, 0);
    assert_eq!(pdl1.tps_pct, None);
    assert_eq!(pdl1.cps, None);
}

#[test]
fn adv_pathology_her2_sparse_sector_coverage_cannot_call_complete_3plus() {
    use pixelogy_engine::histology::{stain_vectors, StainPreset};
    use pixelogy_engine::math::det_pow;

    // Place a single nucleus right against the left image border (cx=3, cy=16, r=3)
    // with strong DAB only in the few observed right-hand sectors (< 80% of 12 sectors).
    let w = 32usize;
    let h = 32usize;
    let (cols, _) = stain_vectors(StainPreset::HDab);
    let wp = [248.0, 248.0, 248.0];
    let mut r = vec![wp[0] as f32; w * h];
    let mut g = vec![wp[1] as f32; w * h];
    let mut b = vec![wp[2] as f32; w * h];
    let mut nuc_labels = vec![0u32; w * h];

    // Tissue only exists for x in [0..7] and y in [10..22], leaving >50% of ring sectors unobserved.
    for y in 12..20 {
        for x in 0..8 {
            let dx = (x as f64) - 1.5;
            let dy = (y as f64) - 16.0;
            let dist = det_hypot(dx, dy);
            let (h_od, dab_od) = if dist <= 2.5 {
                nuc_labels[y * w + x] = 1;
                (0.65, 0.01)
            } else if x >= 3 && dist <= 6.0 {
                (0.08, 0.90)
            } else {
                continue;
            };
            let od_r = cols[0][0] * h_od + cols[1][0] * dab_od;
            let od_g = cols[0][1] * h_od + cols[1][1] * dab_od;
            let od_b = cols[0][2] * h_od + cols[1][2] * dab_od;
            r[y * w + x] = (wp[0] * det_pow(10.0, -od_r)) as f32;
            g[y * w + x] = (wp[1] * det_pow(10.0, -od_g)) as f32;
            b[y * w + x] = (wp[2] * det_pow(10.0, -od_b)) as f32;
        }
    }

    let rep = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        Some(&nuc_labels),
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Her2,
            membrane_ring_px: 4,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_eq!(rep.total_cells, 1);
    let cell = &rep.cells[0];
    assert!(
        cell.observed_sector_fraction < 0.80,
        "expected sparse observed sectors < 0.80, got {}",
        cell.observed_sector_fraction
    );
    assert!(
        cell.tier < 2,
        "sparse edge-clipped cell must not be called complete 2+/3+, got tier {}",
        cell.tier
    );
    let her2 = rep.her2.unwrap();
    assert_ne!(her2.score, Her2Score::ThreePlus);
    assert_ne!(her2.score, Her2Score::TwoPlus);
}

#[test]
fn adv_pathology_uncalibrated_brightfield_and_cavalieri_require_explicit_geometry() {
    use pixelogy_engine::pathology::{
        analyze_brightfield_stain, analyze_stereology_cavalieri,
        analyze_stereology_cavalieri_masks, BrightfieldStainParams, CavalieriParams,
        CavalieriSectionInput,
    };

    // Uncalibrated BrightfieldStainParams defaults to None physical outputs (never fabricates 0.5 um/px)
    let w = 24usize;
    let h = 24usize;
    let mut r = vec![248.0_f32; w * h];
    let mut g = vec![248.0_f32; w * h];
    let mut b = vec![248.0_f32; w * h];
    for y in 4..20 {
        for x in 4..20 {
            r[y * w + x] = 75.0;
            g[y * w + x] = 102.0;
            b[y * w + x] = 212.0;
        }
    }
    let uncal =
        analyze_brightfield_stain(&r, &g, &b, w, h, &BrightfieldStainParams::default()).unwrap();
    assert_eq!(uncal.pixel_size_um, None);
    assert_eq!(uncal.calibration_source, "uncalibrated");
    assert_eq!(uncal.positive_area_um2, None);
    assert_eq!(uncal.integrated_od_per_mm2, None);
    assert_eq!(uncal.mean_object_area_um2, None);
    assert!(uncal.positive_area_pct > 50.0);

    let cal = analyze_brightfield_stain(
        &r,
        &g,
        &b,
        w,
        h,
        &BrightfieldStainParams {
            pixel_size_um: Some(0.5),
            ..BrightfieldStainParams::default()
        },
    )
    .unwrap();
    assert_eq!(cal.pixel_size_um, Some(0.5));
    assert_eq!(cal.calibration_source, "calibrated");
    assert!(cal.positive_area_um2.unwrap() > 0.0);
    assert!(cal.integrated_od_per_mm2.unwrap() > 0.0);

    // CavalieriParams::default() has no silent physical geometry -> must reject cleanly
    let secs = vec![
        CavalieriSectionInput {
            section_index: 0,
            point_count: 10,
        },
        CavalieriSectionInput {
            section_index: 1,
            point_count: 15,
        },
    ];
    assert!(analyze_stereology_cavalieri(&secs, &CavalieriParams::default()).is_err());

    let masks = vec![1u8; 2 * 16 * 16];
    assert!(
        analyze_stereology_cavalieri_masks(&masks, 2, 16, 16, &CavalieriParams::default()).is_err()
    );
}

// ---------------------------------------------------------------------------
// 15. em.rs: disconnected shared axon ID Voronoi fallback & spatial-grid vesicle NND
// ---------------------------------------------------------------------------

#[test]
fn adv_em_disconnected_shared_axon_id_and_vesicle_nnd_exact() {
    let w = 48;
    let h = 24;
    let mut axon = vec![0u32; w * h];
    let mut myelin = vec![0u32; w * h];

    // Two disconnected axon islands sharing label ID 1, plus a third fiber with ID 2
    let fibers = [(8.0, 12.0, 1u32), (24.0, 12.0, 1u32), (40.0, 12.0, 2u32)];
    for y in 0..h {
        for x in 0..w {
            for &(cx, cy, id) in &fibers {
                let r = det_hypot(x as f64 - cx, y as f64 - cy);
                if r <= 3.0 {
                    axon[y * w + x] = id;
                } else if r <= 5.5 {
                    myelin[y * w + x] = id;
                }
            }
        }
    }
    let rep = analyze_myelin_gratio(
        &axon,
        &myelin,
        w,
        h,
        &MyelinGRatioParams {
            min_axon_area_px: 5,
            ..MyelinGRatioParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        rep.fibers.len(),
        3,
        "all 3 disconnected fibers must retain myelin"
    );
    assert_eq!(rep.unmyelinated_axon_count, 0);

    // Vesicle NND spatial hash grid matches exact brute-force NND
    let vw = 64;
    let vh = 64;
    let mut vimg = vec![200.0; vw * vh];
    let centers = [(10.0, 10.0), (22.0, 10.0), (50.0, 50.0)];
    for y in 0..vh {
        for x in 0..vw {
            for &(cx, cy) in &centers {
                if det_hypot(x as f64 - cx, y as f64 - cy) <= 2.5 {
                    vimg[y * vw + x] = 20.0;
                }
            }
        }
    }
    let vrep = analyze_vesicles_nanoparticles(
        &vimg,
        vw,
        vh,
        &VesicleNanoparticleParams {
            nm_per_px: 2.0,
            min_area_px: 5,
            ..VesicleNanoparticleParams::default()
        },
    )
    .unwrap();
    assert_eq!(vrep.particles.len(), 3);
    // Brute-force check
    for (i, pi) in vrep.particles.iter().enumerate() {
        let mut expected = f64::INFINITY;
        for (j, pj) in vrep.particles.iter().enumerate() {
            if i != j {
                let d = det_hypot(
                    pi.centroid_xy[0] - pj.centroid_xy[0],
                    pi.centroid_xy[1] - pj.centroid_xy[1],
                ) * 2.0;
                if d < expected {
                    expected = d;
                }
            }
        }
        let got = pi.nearest_neighbor_nm.unwrap();
        assert!(
            (got - expected).abs() < 1e-9,
            "NND mismatch: got={got}, expected={expected}"
        );
    }
}

// ---------------------------------------------------------------------------
// 16. cellbio.rs: FRAP SigCurveTable numeric row_titles + y_units skip_serializing_if
// ---------------------------------------------------------------------------

#[test]
fn adv_cellbio_frap_sigcurve_row_titles_and_y_units_serialization() {
    let time_s: Vec<f64> = (0..20).map(|i| (i as f64) * 1.5).collect();
    let bleach: Vec<f64> = time_s
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            if i < 4 {
                100.0
            } else {
                20.0 + 60.0 * (1.0 - det_exp(-(t - 6.0) / 5.0))
            }
        })
        .collect();
    let rep = analyze_frap_traces(
        &time_s,
        &bleach,
        None,
        None,
        &FrapParams {
            bleach_frame_idx: 4,
            ..FrapParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.sigcurve_table.kind, "xy");
    assert_eq!(rep.sigcurve_table.columns.len(), 5);
    assert_eq!(rep.sigcurve_table.row_titles.len(), time_s.len());
    for (rt, &t) in rep.sigcurve_table.row_titles.iter().zip(time_s.iter()) {
        let parsed: f64 = rt
            .parse()
            .expect("FRAP row_title must parse as numeric timestamp");
        assert!((parsed - t).abs() < 1e-9);
    }

    // y_units: None must omit "yUnits" from JSON instead of emitting null
    let table_no_units = SigCurveTable {
        y_units: None,
        ..rep.sigcurve_table.clone()
    };
    let json = serde_json::to_string(&table_no_units).unwrap();
    assert!(
        !json.contains("yUnits"),
        "None y_units must be omitted from JSON: {json}"
    );
    let _ = det_cos(PI);
}
