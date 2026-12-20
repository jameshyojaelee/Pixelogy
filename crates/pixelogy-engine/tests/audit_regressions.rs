//! Targeted regression tests proving every P0/P1/P2 audit finding from #48 and #50
//! is fixed and locked down across `pixelogy-engine`.

use std::collections::BTreeMap;

use pixelogy_codecs::types::{
    DecodedImage, DetectedFormat, ImagePlane, PhysicalCalibration, PixelBuffer, PixelType,
};
use pixelogy_engine::assays::{
    detect_assay_polarity, quantify_clonogenic_plate_with_mask, quantify_clonogenic_well,
    quantify_scratch_wound_series, quantify_scratch_wound_series_with_masks, quantify_spheroid,
    quantify_spheroid_with_mask, ColonyAssayParams, PolarityMode, ScratchWoundParams, WellSpec,
};
use pixelogy_engine::blot::{
    deconvolve_lane_peaks, detect_blot_polarity, detect_lane_centers, fit_mw_calibration,
    fit_standard_curve_linear, normalize_blot, quantify_dot_blot, resolve_light_background,
    rolling_ball_background, sliding_paraboloid_background, track_curved_lanes, BlotLaneInput,
    DotBlotGridSpec, LaneTrackingParams, MwModelKind, NormalizationMode, PeakDeconvParams,
};
use pixelogy_engine::dag::{
    is_forbidden_retouch_op, validate_pipeline, DisplayDag, DisplayNodeId, QuantDag, QuantInputRef,
    QuantNode, QuantNodeId, QuantOp, QuantTensorRef, RawAssetId,
};
use pixelogy_engine::error::EngineError;
use pixelogy_engine::fixtures::generate_histology_hdab_v1;
use pixelogy_engine::histogram::{
    auto_contrast_bounds, detect_saturation, detect_saturation_in_roi, SaturationSeverity,
};
use pixelogy_engine::histology::{analyze_histology_interleaved_rgb, HistologyParams, StainPreset};
use pixelogy_engine::integrity::{
    compare_patches_dihedral, run_integrity_audit, simulate_cvd_rgb, AuditBlotInfo,
    AuditChannelDisplay, AuditFigureTechnicalSpec, AuditPanel, AuditQuantInfo, AuditScaleBar,
    CvdMode, IntegrityAuditInput, JournalProfile, PanelModality,
};
use pixelogy_engine::math::{
    det_cos, det_exp, det_hypot, det_sin, deterministic_rng, next_normal_f64, pixel_buffer_to_f64,
};
use pixelogy_engine::microscopy::{
    compute_colocalization, compute_cytofluorogram_2d, compute_nc_translocation,
    detect_puncta_log_in_roi, fit_gaussian_2d, h_maxima_2d, phase_cross_correlation_2d,
    threshold_otsu, threshold_triangle, threshold_yen, voronoi_cytoplasmic_rings,
    ColocalizationParams, PunctaDetectParams,
};
use pixelogy_engine::provenance::{
    compute_chunk_inclusion_proof, compute_chunk_merkle_root, hash_decoded_image,
    verify_chunk_inclusion_proof, ChunkEntry,
};
use pixelogy_engine::spatial::{build_radius_graph, compute_ripley_k_l, SpatialPoint};

// ---------------------------------------------------------------------------
// Group 1: provenance, dag, histogram
// ---------------------------------------------------------------------------

#[test]
fn reg_provenance_merkle_no_odd_duplication_and_binds_leaf_index() {
    let a = ChunkEntry::from_bytes("0/a", b"alpha");
    let b = ChunkEntry::from_bytes("0/b", b"beta");
    let c = ChunkEntry::from_bytes("0/c", b"gamma");
    let c_dup = ChunkEntry::from_bytes("0/c", b"gamma");

    let m3 = compute_chunk_merkle_root(&[a.clone(), b.clone(), c.clone()]);
    let m4 = compute_chunk_merkle_root(&[a, b, c, c_dup]);
    assert_ne!(
        m3.merkle_root_blake3, m4.merkle_root_blake3,
        "odd-leaf tree [A,B,C] must not collide with duplicated [A,B,C,C] (CVE-2012-2459)"
    );
    assert_ne!(m3.merkle_root_sha256, m4.merkle_root_sha256);

    for path in ["0/a", "0/b", "0/c"] {
        let proof = compute_chunk_inclusion_proof(&m3.entries, path).unwrap();
        assert_eq!(proof.total_leaves, 3);
        assert!(verify_chunk_inclusion_proof(&proof, &m3.merkle_root_blake3));

        // Tampering leaf_index MUST always fail verification
        let mut bad_idx = proof.clone();
        bad_idx.leaf_index = (proof.leaf_index + 1) % 3;
        assert!(!verify_chunk_inclusion_proof(
            &bad_idx,
            &m3.merkle_root_blake3
        ));

        // Tampering total_leaves to an incompatible tree size MUST fail verification
        let mut bad_total = proof.clone();
        bad_total.total_leaves = 5;
        assert!(!verify_chunk_inclusion_proof(
            &bad_total,
            &m3.merkle_root_blake3
        ));
    }
    // Promoted lone-odd leaf "0/c" must also reject total_leaves = 4
    let mut bad_promoted = compute_chunk_inclusion_proof(&m3.entries, "0/c").unwrap();
    bad_promoted.total_leaves = 4;
    assert!(!verify_chunk_inclusion_proof(
        &bad_promoted,
        &m3.merkle_root_blake3
    ));
}

#[test]
fn reg_provenance_hash_decoded_image_dtype_order_independent() {
    let p0 = ImagePlane {
        c: 0,
        z: 0,
        t: 0,
        width: 2,
        height: 2,
        samples_per_pixel: 1,
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        pixels: PixelBuffer::U16(vec![1, 2, 3, 4]),
        label: None,
    };
    let p1 = ImagePlane {
        c: 1,
        z: 0,
        t: 0,
        width: 2,
        height: 2,
        samples_per_pixel: 1,
        source_pixel_type: PixelType::U8,
        effective_bit_depth: 8,
        pixels: PixelBuffer::U8(vec![5, 6, 7, 8]),
        label: None,
    };
    let make_img = |planes: Vec<ImagePlane>| DecodedImage {
        format: DetectedFormat::Tiff,
        name: "test".into(),
        size_x: 2,
        size_y: 2,
        size_z: 1,
        size_c: 2,
        size_t: 1,
        dimension_order: "XYCZT".into(),
        source_pixel_type: PixelType::U16,
        effective_bit_depth: 16,
        calibration: PhysicalCalibration::default(),
        channels: Vec::new(),
        pyramid_levels: Vec::new(),
        planes,
        linearization_applied: None,
        metadata: BTreeMap::new(),
        embedded_rois: Vec::new(),
    };
    let img_a = make_img(vec![p0.clone(), p1.clone()]);
    let img_b = make_img(vec![p1, p0]);
    let ha = hash_decoded_image(&img_a);
    let hb = hash_decoded_image(&img_b);
    assert_eq!(ha, hb);
    assert_eq!(ha.dtype, "uint16");
}

#[test]
fn reg_dag_hardened_retouch_filter_display_namespace_and_sealed_refs() {
    for obfuscated in [
        "healingBrush",
        "generativeFill",
        "contentAwareFill",
        "healing.brush",
        "genai/fill",
        "band.erase",
        "Photoshop::CloneStamp",
    ] {
        assert!(
            is_forbidden_retouch_op(obfuscated),
            "expected '{obfuscated}' to be rejected"
        );
    }

    // QuantOp::Custom("display.*") must be rejected by firewall
    let raw = vec![RawAssetId("raw_01".into())];
    let qdag = QuantDag {
        nodes: vec![QuantNode {
            id: QuantNodeId("q_sneaky".into()),
            op: QuantOp::Custom("display.linear_window_lut".into()),
            inputs: vec![QuantInputRef::RawAsset {
                asset_id: RawAssetId("raw_01".into()),
                channel: 0,
            }],
            params: serde_json::json!({}),
        }],
    };
    let err = validate_pipeline(&raw, &qdag, &DisplayDag::default(), &[]).unwrap_err();
    assert!(matches!(err, EngineError::DagFirewallViolation(_)));

    // Sealed QuantTensorRef & DisplayBufferRef read-only accessors
    let qt = QuantTensorRef::from_raw(&RawAssetId("r1".into()), vec![1.0_f64, 2.0]);
    assert_eq!(qt.source_id(), "r1");
    assert_eq!(qt.data(), &[1.0, 2.0]);
    let db = qt.into_display(DisplayNodeId("d1".into()), |v| v.len());
    assert_eq!(db.display_node_id().0, "d1");
    assert_eq!(*db.data(), 2);
}

#[test]
fn reg_histogram_nan_percentiles_i16_ceiling_leftshift_and_tight_roi() {
    let buf = PixelBuffer::U16(vec![100, 500, 1000, 5000]);
    let b = auto_contrast_bounds(&buf, f64::NAN, f64::NAN);
    assert!(b.min.is_finite() && b.max.is_finite() && b.max > b.min);
    assert_eq!(b.low_percentile, 0.0);
    assert_eq!(b.high_percentile, 100.0);

    // Signed I16 16-bit detector ceiling must be 32767 (never 65535)
    let mut i16_img = vec![100i16; 64];
    i16_img[10] = 32767;
    let rep_i16 = detect_saturation(&PixelBuffer::I16(i16_img), 8, 8, 16);
    assert_eq!(rep_i16.detector_ceiling, 32767.0);
    assert_eq!(rep_i16.saturated_pixel_count, 1);
    assert_eq!(rep_i16.severity, SaturationSeverity::Saturated);

    // Left-shifted 12-bit stored with declared_bit_depth=12
    let mut ls12 = vec![1600u16; 64]; // 100 << 4
    ls12[20] = 65520; // 4095 << 4
    let rep_ls12 = detect_saturation(&PixelBuffer::U16(ls12), 8, 8, 12);
    assert_eq!(rep_ls12.detector_ceiling, 65520.0);
    assert_eq!(rep_ls12.inferred_effective_bit_depth, 12);
    assert_eq!(rep_ls12.saturated_pixel_count, 1);

    // Tight ROI where >30% of pixels are clipped at an arbitrary plateau (38000)
    let mut img = vec![200u16; 16 * 16];
    let mut mask = vec![false; 16 * 16];
    for y in 4..8 {
        for x in 4..8 {
            mask[y * 16 + x] = true;
            img[y * 16 + x] = if y < 6 { 38_000 } else { 400 };
        }
    }
    let rep_roi = detect_saturation_in_roi(&PixelBuffer::U16(img), 16, 16, 16, Some(&mask));
    assert!(rep_roi.flat_top_plateau_detected);
    assert_eq!(rep_roi.severity, SaturationSeverity::Saturated);
}

// ---------------------------------------------------------------------------
// Group 2: blot
// ---------------------------------------------------------------------------

#[test]
fn reg_blot_dot_oob_deconv_validation_curved_lane_cavalieri_pav_pchip_and_hkp() {
    // 1. Out-of-bounds dot blot grid must NOT panic
    let img = PixelBuffer::U16(vec![500u16; 32 * 32]);
    let oob_grid = DotBlotGridSpec {
        rows: 2,
        cols: 2,
        origin_x: -100.0,
        origin_y: 500.0,
        spacing_x: 200.0,
        spacing_y: 200.0,
        spot_radius_px: 5.0,
        bg_ring_inner_pad_px: 2.0,
        bg_ring_outer_pad_px: 4.0,
    };
    let spots = quantify_dot_blot(&img, 32, 32, 16, &oob_grid).unwrap();
    assert_eq!(spots.len(), 4);
    assert!(spots.iter().all(|s| s.spot_area_px == 0));

    // 2. Inverted / non-finite PeakDeconvParams must return Err, never panic
    let prof = vec![10.0; 32];
    let bad_p = PeakDeconvParams {
        min_sigma_px: 10.0,
        max_sigma_px: 2.0,
        ..PeakDeconvParams::default()
    };
    assert!(deconvolve_lane_peaks(&prof, &bad_p).is_err());

    // 3. Tilted lane area preservation (Cavalieri) & unsorted 3-lane PAV non-crossing & height=1
    let w = 128usize;
    let h = 96usize;
    let mut tilted = vec![0.0_f64; w * h];
    let mut straight = vec![0.0_f64; w * h];
    for y in 0..h {
        let shift = 0.25 * ((y as f64) - 48.0);
        let dy = (y as f64) - 48.0;
        let gy = det_exp(-0.5 * dy * dy / 16.0);
        for x in 0..w {
            let dxs = (x as f64) - 64.0;
            let dxt = (x as f64) - (64.0 + shift);
            straight[y * w + x] = 1000.0 * gy * det_exp(-0.5 * dxs * dxs / 25.0);
            tilted[y * w + x] = 1000.0 * gy * det_exp(-0.5 * dxt * dxt / 25.0);
        }
    }
    let tp = LaneTrackingParams {
        initial_centers_x: Some(vec![64.0]),
        lane_width_px: 36.0,
        max_lateral_shift_px: 18,
        strip_stride_px: 12,
        lambda_slope: 0.2,
        lambda_curvature: 0.5,
    };
    let s_lane = track_curved_lanes(&straight, w, h, &tp).unwrap();
    let t_lane = track_curved_lanes(&tilted, w, h, &tp).unwrap();
    let s_area: f64 = s_lane[0].profile.iter().sum();
    let t_area: f64 = t_lane[0].profile.iter().sum();
    assert!(
        (s_area - t_area).abs() / s_area < 0.03,
        "Cavalieri area drift too high: straight={s_area} vs tilted={t_area}"
    );

    // Unsorted 3 colliding lanes -> strictly monotonic non-crossing spines
    let multi = track_curved_lanes(
        &straight,
        w,
        h,
        &LaneTrackingParams {
            initial_centers_x: Some(vec![70.0, 62.0, 66.0]),
            lane_width_px: 20.0,
            max_lateral_shift_px: 4,
            strip_stride_px: 16,
            ..LaneTrackingParams::default()
        },
    )
    .unwrap();
    assert_eq!(multi.len(), 3);
    for y in 0..h {
        assert!(multi[0].spine_x[y] < multi[1].spine_x[y]);
        assert!(multi[1].spine_x[y] < multi[2].spine_x[y]);
    }

    // Single-row image height == 1 must not panic
    let row = vec![100.0_f64; 32];
    let one_row = track_curved_lanes(
        &row,
        32,
        1,
        &LaneTrackingParams {
            initial_centers_x: Some(vec![16.0]),
            lane_width_px: 8.0,
            ..LaneTrackingParams::default()
        },
    )
    .unwrap();
    assert_eq!(one_row[0].spine_x.len(), 1);

    // 4. Rolling ball & sliding paraboloid reject NaN pixels cleanly
    let mut nan_img = vec![100.0_f64; 16 * 16];
    nan_img[5] = f64::NAN;
    assert!(sliding_paraboloid_background(&nan_img, 16, 16, 10.0, false, false).is_err());
    assert!(rolling_ball_background(&nan_img, 16, 16, 10.0, false, false).is_err());

    // 5. PCHIP extrapolation with zero endpoint slope falls back to boundary secant
    let stds = [(0.1, 200.0), (0.3, 195.0), (0.5, 50.0), (0.8, 20.0)];
    let cal = fit_mw_calibration(&stds, MwModelKind::Pchip, "kDa").unwrap();
    let extrap = cal.predict(0.05);
    assert!(extrap.extrapolated);
    assert!(
        extrap.mw > 200.0,
        "PCHIP extrapolation should continue decreasing-in-Rf trend (>200), got {}",
        extrap.mw
    );

    // 6. normalize_blot rejects NaN target and catches zero-MSW HKP group shift
    let mut bad_target = vec![BlotLaneInput {
        lane_index: 1,
        sample_id: "A".into(),
        condition: "Ctrl".into(),
        is_control: true,
        target_signal: f64::NAN,
        normalizer_signal: 100.0,
    }];
    assert!(normalize_blot(&bad_target, NormalizationMode::TotalProteinMax).is_err());
    bad_target[0].target_signal = 500.0;
    let zero_msw_hkp = vec![
        BlotLaneInput {
            lane_index: 1,
            sample_id: "C1".into(),
            condition: "Ctrl".into(),
            is_control: true,
            target_signal: 100.0,
            normalizer_signal: 1000.0,
        },
        BlotLaneInput {
            lane_index: 2,
            sample_id: "C2".into(),
            condition: "Ctrl".into(),
            is_control: true,
            target_signal: 100.0,
            normalizer_signal: 1000.0,
        },
        BlotLaneInput {
            lane_index: 3,
            sample_id: "T1".into(),
            condition: "Treat".into(),
            is_control: false,
            target_signal: 100.0,
            normalizer_signal: 2000.0,
        },
        BlotLaneInput {
            lane_index: 4,
            sample_id: "T2".into(),
            condition: "Treat".into(),
            is_control: false,
            target_signal: 100.0,
            normalizer_signal: 2000.0,
        },
    ];
    let hkp_rep = normalize_blot(&zero_msw_hkp, NormalizationMode::HousekeepingProtein).unwrap();
    assert!(hkp_rep.hkp_group_variation_warning);
    assert!(hkp_rep.hkp_anova_f.unwrap().is_infinite());
}

// ---------------------------------------------------------------------------
// Group 3: integrity
// ---------------------------------------------------------------------------

#[test]
fn reg_integrity_tritanopia_continuity_inverted_dup_and_disjoint_channels() {
    // 1. Brettel Tritanopia continuity across separating plane 0.34478*r - 0.24645*g - 0.09833*b = 0
    // Pick point on plane: r=0.5, b=0.5 => g = (0.34478*0.5 - 0.09833*0.5)/0.24645 = 0.5
    // Pick non-gray point on plane: r=0.6, b=0.2 => g = (0.34478*0.6 - 0.09833*0.2)/0.24645 = 0.7595942
    let p_plus = simulate_cvd_rgb([0.6 + 1e-4, 0.7595942, 0.2], CvdMode::Tritanopia);
    let p_minus = simulate_cvd_rgb([0.6 - 1e-4, 0.7595942, 0.2], CvdMode::Tritanopia);
    for c in 0..3 {
        assert!(
            (p_plus[c] - p_minus[c]).abs() < 1e-3,
            "Brettel Tritanopia discontinuity at channel {c}: {:?} vs {:?}",
            p_plus,
            p_minus
        );
    }

    // 2. Inverted grayscale duplicate caught by compare_patches_dihedral & INT-009
    let mut patch = vec![0.0_f64; 32 * 32];
    for y in 0..32 {
        for x in 0..32 {
            patch[y * 32 + x] = 200.0 + 100.0 * det_sin(x as f64 * 0.22) * det_cos(y as f64 * 0.18);
        }
    }
    let inv_patch: Vec<f64> = patch.iter().map(|&v| 1000.0 - v).collect();
    let (tr, ncc, _) = compare_patches_dihedral(&patch, 32, 32, &inv_patch, 32, 32).unwrap();
    assert!(tr.ends_with("_inverted"), "got transform={tr}");
    assert!(ncc < -0.99, "got ncc={ncc}");

    // 3. Disjoint split channels from the SAME source_crop should NOT trigger INT-009 crop overlap;
    //    Tritanopia-confusable pair (#0000FF + #008080 or #FFFF00 + #FFFFFF) triggers INT-007;
    //    PLOS height > 222.8 mm and font > 12 pt trigger INT-011.
    let make_split = |id: &str, ch_idx: usize, hex: &str| AuditPanel {
        panel_id: id.into(),
        label: "a".into(),
        modality: PanelModality::FluorescenceMicroscopy,
        source_asset_id: Some("same_fov_01".into()),
        raw_sha256_verified: true,
        comparison_group_id: Some("g1".into()),
        inset_parent_id: None,
        source_crop: Some([0, 0, 256, 256]),
        channels: vec![AuditChannelDisplay {
            channel_index: ch_idx,
            channel_name: format!("CH{ch_idx}"),
            display_min: 0.0,
            display_max: 1000.0,
            gamma: 1.0,
            invert: false,
            lut_name: "gray".into(),
            color_hex: Some(hex.into()),
            bg_median: None,
            bg_mad: None,
        }],
        quant: AuditQuantInfo {
            is_quantitative: true,
            background_method: None,
            background_radius_px: None,
            threshold_method: None,
            zero_clamped_negatives: false,
            saturated_pixel_count: Some(0),
            declared_bit_depth: Some(16),
        },
        blot: None,
        scale_bar: Some(AuditScaleBar {
            present: true,
            unit: "um".into(),
            physical_size_x: Some(0.2),
            physical_size_y: Some(0.2),
            length_value: Some(10.0),
        }),
        gamma_disclosed_in_legend: false,
        patch_width: None,
        patch_height: None,
        patch_pixels: None,
        patch_u16_pixels: None,
        is_brightfield: false,
    };

    let p_ch0 = make_split("split_dapi", 0, "#00FFFF");
    let p_ch1 = make_split("split_gfp", 1, "#FF00FF");
    let rep_split = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: true,
        panels: vec![p_ch0, p_ch1],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep_split.findings.iter().any(|f| f.code == "INT-009"),
        "disjoint split channels from same crop must not trigger INT-009: {:?}",
        rep_split.findings
    );

    // Tritanopia confusable blue (#2255FF) + teal-green (#227788) + partial blot margin + PLOS height/font
    let mut p_trit = make_split("trit_panel", 0, "#FFFF99");
    p_trit.channels.push(AuditChannelDisplay {
        channel_index: 1,
        channel_name: "White".into(),
        display_min: 0.0,
        display_max: 1000.0,
        gamma: 1.0,
        invert: false,
        lut_name: "gray".into(),
        color_hex: Some("#FFFFFF".into()),
        bg_median: None,
        bg_mad: None,
    });
    p_trit.blot = Some(AuditBlotInfo {
        included_lanes: vec![1, 2],
        lane_source_assets: vec![],
        splice_divider_after_positions: vec![],
        splice_disclosed_in_legend: true,
        margin_above_bw: Some(1.5),
        margin_below_bw: None, // partial margin still caught!
        clipped_by_membrane_edge: false,
        has_mw_ladder_calibration: true,
        normalizer_kind: Some("HKP".into()),
        hkp_invariance_validated: true,
        hkp_cv: Some(0.25),
        hkp_anova_p: None,
    });
    let rep_trit = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::Plos,
        strict_cvd: true,
        panels: vec![p_trit],
        technical_spec: Some(AuditFigureTechnicalSpec {
            width_mm: 100.0,
            height_mm: 240.0, // exceeds PLOS 222.8
            effective_dpi: 300.0,
            font_family: "Arial".into(),
            min_font_size_pt: 14.0, // exceeds PLOS 12 pt max
            panel_labels_lowercase: false,
            uses_lossy_jpeg: false,
            has_alpha_channel: false,
            tiff_compression: Some("lzw".into()),
            editable_vector_text: true,
        }),
        is_brightfield: false,
    });
    assert!(rep_trit.findings.iter().any(|f| f.code == "INT-005"));
    assert!(rep_trit.findings.iter().any(|f| f.code == "INT-007"));
    assert!(rep_trit.findings.iter().any(|f| f.code == "INT-010"));
    assert!(rep_trit.findings.iter().any(|f| f.code == "INT-011"));
}

// ---------------------------------------------------------------------------
// Group 4: microscopy
// ---------------------------------------------------------------------------

#[test]
fn reg_microscopy_oob_gauss_flat_pcc_coloc_blocks_thresholds_hmax_and_nc() {
    // 1. fit_gaussian_2d out-of-bounds must return None without panic
    let img = vec![10.0_f64; 16 * 16];
    assert!(fit_gaussian_2d(&img, 16, 16, -50.0, -50.0, 2.0, 0.5, 5.0).is_none());
    assert!(fit_gaussian_2d(&img, 16, 16, 500.0, 500.0, 2.0, 0.5, 5.0).is_none());
    assert!(fit_gaussian_2d(&img, 16, 16, 8.0, 8.0, f64::NAN, 0.5, 5.0).is_none());

    // 2. voronoi_cytoplasmic_rings rejects mismatched foreground_mask
    let nucs = vec![0u32; 16 * 16];
    let bad_mask = vec![true; 10];
    assert!(voronoi_cytoplasmic_rings(&nucs, 16, 16, 1.0, 0.0, 2.0, Some(&bad_mask)).is_err());

    // 3. Constant zero-variance frames in phase_cross_correlation_2d -> (0, 0, 0)
    let flat = vec![42.0_f64; 32 * 32];
    let pcc = phase_cross_correlation_2d(&flat, &flat, 32, 32, 20, true).unwrap();
    assert_eq!(pcc.shift_x, 0.0);
    assert_eq!(pcc.shift_y, 0.0);
    assert_eq!(pcc.peak_correlation, 0.0);

    // 4. Colocalization with non-divisible block dims & 1-block ROI status
    let w = 17usize;
    let h = 19usize;
    let mut a = vec![10.0_f64; w * h];
    let mut b = vec![10.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let v = 100.0 * det_exp(-(((x as f64 - 8.0).powi(2) + (y as f64 - 9.0).powi(2)) / 8.0));
            a[y * w + x] += v;
            b[y * w + x] += 0.5 * v;
        }
    }
    let coloc = compute_colocalization(
        &a,
        &b,
        w,
        h,
        None,
        &ColocalizationParams {
            psf_block_size_px: Some(4),
            n_permutations: 40,
            seed: 7,
            manual_thresholds: None,
        },
    )
    .unwrap();
    assert_eq!(coloc.costes_status, "ok");
    assert!(coloc.costes_p_value < 0.10);

    // 1-block ROI (single 4x4 block) must flag insufficient_psf_blocks
    let mut tiny_roi = vec![false; w * h];
    for y in 0..4 {
        for x in 0..4 {
            tiny_roi[y * w + x] = true;
        }
    }
    let coloc_1blk = compute_colocalization(
        &a,
        &b,
        w,
        h,
        Some(&tiny_roi),
        &ColocalizationParams {
            psf_block_size_px: Some(4),
            n_permutations: 10,
            seed: 7,
            manual_thresholds: None,
        },
    )
    .unwrap();
    assert_eq!(coloc_1blk.costes_status, "insufficient_psf_blocks");

    // 5. Otsu & Yen tie-breaking centers threshold in the valley
    let mut bimodal = vec![100.0; 200];
    bimodal.extend(vec![1000.0; 200]);
    let t_otsu = threshold_otsu(&bimodal).unwrap();
    let t_yen = threshold_yen(&bimodal).unwrap();
    assert!((t_otsu - 550.0).abs() < 20.0, "Otsu={t_otsu}");
    assert!((t_yen - 550.0).abs() < 20.0, "Yen={t_yen}");

    // Triangle threshold must choose valley BELOW chord, not a secondary peak above chord
    let mut hist_data = vec![0.0; 500];
    hist_data.extend(vec![20.0; 20]);
    hist_data.extend(vec![100.0; 1]);
    let t_tri = threshold_triangle(&hist_data).unwrap();
    assert!(t_tri > 0.0 && t_tri < 25.0, "Triangle={t_tri}");

    // 6. h_maxima_2d on flat constant image -> all false; on signed negative image -> detects peak
    let flat_h = h_maxima_2d(&[5.0; 16], 4, 4, 1.0);
    assert!(flat_h.iter().all(|&b| !b));
    let mut signed = vec![-10.0_f64; 9 * 9];
    signed[4 * 9 + 4] = -2.0;
    let signed_h = h_maxima_2d(&signed, 9, 9, 3.0);
    assert!(signed_h[4 * 9 + 4]);

    // 7. compute_nc_translocation emits None (JSON null, lossless round-trip) when cyto_area_px == 0
    let sig = vec![100.0, 200.0, 300.0, 400.0];
    let nuc_l = vec![1, 1, 0, 0];
    let cyto_l = vec![0, 0, 0, 0];
    let nc = compute_nc_translocation(&sig, &nuc_l, &cyto_l, 50.0).unwrap();
    assert_eq!(nc.len(), 1);
    assert_eq!(nc[0].cyto_area_px, 0);
    assert!(nc[0].nc_ratio.is_none());
    assert!(nc[0].log2_nc_ratio.is_none());
    assert!(nc[0].nci.is_none());
    let json = serde_json::to_string(&nc).unwrap();
    let roundtrip: Vec<pixelogy_engine::microscopy::NcTranslocationCell> =
        serde_json::from_str(&json).unwrap();
    assert_eq!(roundtrip, nc);
}

// ---------------------------------------------------------------------------
// Group 5: spatial & assays
// ---------------------------------------------------------------------------

#[test]
fn reg_spatial_radius_ordering_and_ripley_unsorted_radii_and_asymmetric_mask() {
    let pts = vec![
        SpatialPoint {
            id: 9,
            x_um: 0.0,
            y_um: 0.0,
            phenotype: "A".into(),
        },
        SpatialPoint {
            id: 2,
            x_um: 3.0,
            y_um: 4.0,
            phenotype: "A".into(),
        },
    ];
    let edges = build_radius_graph(&pts, 10.0);
    assert_eq!(edges.len(), 1);
    assert_eq!(edges[0].source_id, 2);
    assert_eq!(edges[0].target_id, 9);

    // Diagonal asymmetric tissue strip: unsorted radii produce identical curve & positive AUC
    let w = 64usize;
    let h = 64usize;
    let mut diag_mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            if (x as isize - y as isize).abs() <= 14 {
                diag_mask[y * w + x] = true;
            }
        }
    }
    let pts_a: Vec<(f64, f64)> = (0..20)
        .map(|i| {
            let v = 12.0 + (i as f64) * 2.0;
            (v, v + if i % 2 == 0 { 1.0 } else { -1.0 })
        })
        .collect();
    let r_sorted = compute_ripley_k_l(
        &pts_a,
        None,
        &diag_mask,
        w,
        h,
        1.0,
        &[4.0, 8.0, 12.0],
        None,
        0,
        1,
    )
    .unwrap();
    let r_unsorted = compute_ripley_k_l(
        &pts_a,
        None,
        &diag_mask,
        w,
        h,
        1.0,
        &[12.0, 4.0, 8.0],
        None,
        0,
        1,
    )
    .unwrap();
    assert_eq!(r_sorted.curve, r_unsorted.curve);
    assert!((r_sorted.auc_l_centered - r_unsorted.auc_l_centered).abs() < 1e-12);
}

#[test]
fn reg_assays_dense_well_fluo_colonies_healthy_spheroid_and_pinched_wound() {
    // 1. Dense >60% covered brightfield well must NOT wipe out colonies
    let w = 100usize;
    let h = 100usize;
    let mut dense_well = vec![240.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            if det_hypot(x as f64 - 50.0, y as f64 - 50.0) <= 28.0 {
                dense_well[y * w + x] = 50.0; // >60% of eroded R=35 well!
            }
        }
    }
    let well = WellSpec {
        well_id: "DENSE".into(),
        center_x: 50.0,
        center_y: 50.0,
        radius_px: 38.0,
        dose: 0.0,
        seeded_cells: 10.0,
        is_control: true,
    };
    let dense_res =
        quantify_clonogenic_well(&dense_well, w, h, &well, &ColonyAssayParams::default()).unwrap();
    assert!(
        dense_res.pct_area_covered > 55.0 && dense_res.colony_count >= 1,
        "dense well wiped out: {:?}",
        dense_res
    );

    // 2. Low-intensity fluorescence colonies (dark_colonies_on_light_bg = false, max < 0.04)
    let mut fluo_well = vec![0.001_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            if det_hypot(x as f64 - 45.0, y as f64 - 50.0) <= 5.0
                || det_hypot(x as f64 - 60.0, y as f64 - 50.0) <= 5.0
            {
                fluo_well[y * w + x] = 0.025;
            }
        }
    }
    let fluo_res = quantify_clonogenic_well(
        &fluo_well,
        w,
        h,
        &well,
        &ColonyAssayParams {
            dark_colonies_on_light_bg: false,
            ..ColonyAssayParams::default()
        },
    )
    .unwrap();
    assert_eq!(fluo_res.colony_count, 2);

    // 3. Healthy spheroid (unimodal background noise in dead channel & brightfield) -> ~0 necrotic core
    let mut rng = deterministic_rng(99);
    let mut bf = vec![180.0_f64; 128 * 128];
    let mut live = vec![10.0_f64; 128 * 128];
    let mut dead = vec![10.0_f64; 128 * 128];
    for y in 0..128 {
        for x in 0..128 {
            let d = det_hypot(x as f64 - 64.0, y as f64 - 64.0);
            dead[y * 128 + x] = 10.0 + 1.0 * next_normal_f64(&mut rng);
            if (d - 26.0).abs() <= 2.5 {
                bf[y * 128 + x] = 245.0;
            } else if d < 26.0 {
                bf[y * 128 + x] = 145.0 + if (x + y) % 2 == 0 { 10.0 } else { -10.0 };
                live[y * 128 + x] = 1200.0;
            }
        }
    }
    let healthy_fluo = quantify_spheroid(&bf, Some(&live), Some(&dead), 128, 128, 1.0).unwrap();
    assert!(
        healthy_fluo.necrotic_core_area_ratio < 0.05,
        "healthy fluo spheroid false necrotic core: {}",
        healthy_fluo.necrotic_core_area_ratio
    );
    let healthy_bf = quantify_spheroid(&bf, None, None, 128, 128, 1.0).unwrap();
    assert!(
        healthy_bf.necrotic_core_area_ratio < 0.05,
        "healthy BF spheroid false necrotic core: {}",
        healthy_bf.necrotic_core_area_ratio
    );

    // 4. Scratch wound pinching into 2 sub-gaps at t=1 sums BOTH sub-gaps & rejects pixel_size_um <= 0
    let sw = 96usize;
    let sh = 96usize;
    let mut f0 = vec![128.0_f64; sw * sh];
    let mut f1 = vec![128.0_f64; sw * sh];
    for y in 0..sh {
        for x in 0..sw {
            let in_gap = (x as f64 - 48.0).abs() < 18.0;
            let in_bridge = (40..=56).contains(&y);
            f0[y * sw + x] = if in_gap {
                128.0 + 1.0 * next_normal_f64(&mut rng)
            } else {
                128.0 + 40.0 * next_normal_f64(&mut rng)
            };
            f1[y * sw + x] = if in_gap && !in_bridge {
                128.0 + 1.0 * next_normal_f64(&mut rng)
            } else {
                128.0 + 40.0 * next_normal_f64(&mut rng)
            };
        }
    }
    assert!(quantify_scratch_wound_series(
        &[&f0],
        sw,
        sh,
        &ScratchWoundParams {
            pixel_size_um: 0.0,
            ..ScratchWoundParams::default()
        }
    )
    .is_err());

    let rep = quantify_scratch_wound_series(
        &[&f0, &f1],
        sw,
        sh,
        &ScratchWoundParams {
            texture_half_window_px: 3,
            pixel_size_um: 1.0,
            dt_hours: 2.0,
            locked_texture_threshold: None,
        },
    )
    .unwrap();
    // Bridging removes ~17/96 (~18%) of the gap; summing BOTH sub-gaps must keep >60% of initial area
    // (whereas single-component selection would drop >50% of the gap!)
    assert!(
        (rep.timepoints[1].wound_area_px as f64) > 0.60 * (rep.timepoints[0].wound_area_px as f64),
        "pinched sub-gap dropped: t0={} vs t1={}",
        rep.timepoints[0].wound_area_px,
        rep.timepoints[1].wound_area_px
    );
}

// ---------------------------------------------------------------------------
// Phase-B Scientific Analysis Accuracy Regressions
// ---------------------------------------------------------------------------

#[test]
fn reg_phase_b_histology_fixture_and_brightfield_audit_exemption() {
    let fx = generate_histology_hdab_v1();
    let w = fx.image.size_x as usize;
    let h = fx.image.size_y as usize;
    let rgb = pixel_buffer_to_f64(&fx.image.planes[0].pixels);
    let res = analyze_histology_interleaved_rgb(
        &rgb,
        3,
        w,
        h,
        &HistologyParams {
            preset: StainPreset::HDab,
            ..HistologyParams::default()
        },
    )
    .unwrap();

    assert_eq!(res.report.tissue_area_px, 200 * 200);
    assert_eq!(res.report.nuclei_count, 36);
    assert_eq!(res.report.nuclear_tier_counts, [9, 9, 9, 9]);
    assert!((res.report.nuclear_h_score - 150.0).abs() < 1e-6);
    assert_eq!(res.report.allred_score, 7);
    assert_eq!(res.tissue_mask.len(), w * h);
    assert_eq!(res.nuclei_labels.len(), w * h);
    assert_eq!(res.tier_mask.len(), w * h);

    // Brightfield panel with white glass (saturated pixels) + true-color Red/Green RGB
    // must NOT trigger blocking INT-001 or INT-007!
    let bf_panel = AuditPanel {
        panel_id: "ihc_slide".into(),
        label: "a".into(),
        modality: PanelModality::BrightfieldHistology,
        source_asset_id: Some("raw_svs".into()),
        raw_sha256_verified: true,
        comparison_group_id: None,
        inset_parent_id: None,
        source_crop: None,
        channels: vec![
            AuditChannelDisplay {
                channel_index: 0,
                channel_name: "Red".into(),
                display_min: 0.0,
                display_max: 255.0,
                gamma: 1.0,
                invert: false,
                lut_name: "red".into(),
                color_hex: Some("#FF0000".into()),
                bg_median: None,
                bg_mad: None,
            },
            AuditChannelDisplay {
                channel_index: 1,
                channel_name: "Green".into(),
                display_min: 0.0,
                display_max: 255.0,
                gamma: 1.0,
                invert: false,
                lut_name: "green".into(),
                color_hex: Some("#00FF00".into()),
                bg_median: None,
                bg_mad: None,
            },
        ],
        quant: AuditQuantInfo {
            is_quantitative: true,
            background_method: None,
            background_radius_px: None,
            threshold_method: None,
            zero_clamped_negatives: false,
            saturated_pixel_count: Some(4_900_000), // unstained white glass
            declared_bit_depth: Some(8),
        },
        blot: None,
        scale_bar: Some(AuditScaleBar {
            present: true,
            unit: "um".into(),
            physical_size_x: Some(0.5),
            physical_size_y: Some(0.5),
            length_value: Some(100.0),
        }),
        gamma_disclosed_in_legend: false,
        patch_width: None,
        patch_height: None,
        patch_pixels: None,
        patch_u16_pixels: None,
        is_brightfield: true,
    };
    let rep = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: true,
        panels: vec![bf_panel],
        technical_spec: None,
        is_brightfield: true,
    });
    assert!(
        rep.passed,
        "brightfield histology slide should pass without INT-001/INT-007: {:?}",
        rep.findings
    );
    assert!(!rep.findings.iter().any(|f| f.code == "INT-001"));
    assert!(!rep.findings.iter().any(|f| f.code == "INT-007"));
}

#[test]
fn reg_phase_b_cytofluorogram_puncta_roi_standard_curve_and_assay_masks() {
    // 1. 64x64 Cytofluorogram + Costes overlay + ROI puncta filter
    let w = 48usize;
    let h = 48usize;
    let mut a = vec![10.0_f64; w * h];
    let mut b = vec![10.0_f64; w * h];
    let mut roi = vec![false; w * h];
    for y in 4..44 {
        for x in 4..44 {
            roi[y * w + x] = true;
            let g1 =
                800.0 * det_exp(-(((x as f64 - 16.0).powi(2) + (y as f64 - 16.0).powi(2)) / 6.0));
            let g2 =
                800.0 * det_exp(-(((x as f64 - 34.0).powi(2) + (y as f64 - 34.0).powi(2)) / 6.0));
            a[y * w + x] += g1 + g2;
            b[y * w + x] += 0.8 * g1 + 0.8 * g2;
        }
    }
    let coloc = compute_colocalization(
        &a,
        &b,
        w,
        h,
        Some(&roi),
        &ColocalizationParams {
            psf_block_size_px: Some(4),
            n_permutations: 30,
            seed: 42,
            manual_thresholds: None,
        },
    )
    .unwrap();
    let cyto = compute_cytofluorogram_2d(&a, &b, Some(&roi), 64, Some(&coloc)).unwrap();
    assert_eq!(cyto.bins, 64);
    assert_eq!(cyto.counts.len(), 64 * 64);
    assert_eq!(cyto.log_density.len(), 64 * 64);
    assert_eq!(
        cyto.counts.iter().map(|&c| c as usize).sum::<usize>(),
        40 * 40
    );
    assert!(cyto.costes_threshold_a.is_some());

    // Puncta ROI mask selecting only top-left quadrant should keep only the (16, 16) punctum
    let mut left_roi = vec![false; w * h];
    for y in 0..24 {
        for x in 0..24 {
            left_roi[y * w + x] = true;
        }
    }
    let pk_roi =
        detect_puncta_log_in_roi(&a, w, h, Some(&left_roi), &PunctaDetectParams::default())
            .unwrap();
    assert_eq!(pk_roi.len(), 1);
    assert!((pk_roi[0].x - 16.0).abs() < 0.5);

    // 2. Linear standard curve & MwCalibration residuals
    let sc =
        fit_standard_curve_linear(&[1.0, 2.0, 4.0, 8.0], &[100.0, 200.0, 400.0, 800.0]).unwrap();
    assert!(sc.r_squared > 0.999999);
    assert!((sc.slope - 100.0).abs() < 1e-9);
    assert_eq!(sc.residuals.len(), 4);
    let mw = fit_mw_calibration(
        &[(0.2, 100.0), (0.5, 50.0), (0.8, 25.0)],
        MwModelKind::LogLinear,
        "kDa",
    )
    .unwrap();
    assert_eq!(mw.residuals.len(), 3);

    // 3. Colony full-frame single-dish fallback + auto polarity + stitched label mask
    let cw = 120usize;
    let ch = 120usize;
    let mut dish = vec![235.0_f64; cw * ch];
    for &(cx, cy) in &[(25.0, 25.0), (95.0, 25.0), (25.0, 95.0), (95.0, 95.0)] {
        for y in 0..ch {
            for x in 0..cw {
                if det_hypot(x as f64 - cx, y as f64 - cy) <= 7.0 {
                    dish[y * cw + x] = 45.0;
                }
            }
        }
    }
    assert!(detect_assay_polarity(&dish, cw, ch).unwrap());
    let (dish_rep, dish_mask) = quantify_clonogenic_plate_with_mask(
        &dish,
        cw,
        ch,
        &[],
        &ColonyAssayParams {
            polarity: Some(PolarityMode::Auto),
            ..ColonyAssayParams::default()
        },
    )
    .unwrap();
    assert_eq!(dish_rep.wells.len(), 1);
    assert_eq!(dish_rep.wells[0].well_id, "full_frame");
    assert_eq!(dish_rep.wells[0].colony_count, 4);
    assert_eq!(dish_mask.iter().copied().max().unwrap(), 4);

    // 4. Spheroid with mask (1 = viable rim, 2 = necrotic core)
    let mut bf = vec![180.0_f64; 128 * 128];
    let mut live = vec![10.0_f64; 128 * 128];
    let mut dead = vec![10.0_f64; 128 * 128];
    for y in 0..128 {
        for x in 0..128 {
            let d = det_hypot(x as f64 - 64.0, y as f64 - 64.0);
            if (d - 26.0).abs() <= 2.5 {
                bf[y * 128 + x] = 245.0;
            } else if d < 12.0 {
                bf[y * 128 + x] = 60.0;
                dead[y * 128 + x] = 1500.0;
            } else if d < 26.0 {
                bf[y * 128 + x] = 135.0 + if (x + y) % 2 == 0 { 12.0 } else { -12.0 };
                live[y * 128 + x] = 1500.0;
            }
        }
    }
    let (sph_rep, sph_mask) =
        quantify_spheroid_with_mask(&bf, Some(&live), Some(&dead), 128, 128, 1.0).unwrap();
    let n_rim = sph_mask.iter().filter(|&&v| v == 1).count();
    let n_core = sph_mask.iter().filter(|&&v| v == 2).count();
    assert_eq!(n_rim + n_core, sph_rep.area_px);
    assert!(n_core > 200);

    // 5. Scratch-wound with per-frame binary gap masks
    let mut rng = deterministic_rng(13);
    let mut f0 = vec![128.0_f64; 96 * 96];
    let mut f1 = vec![128.0_f64; 96 * 96];
    for y in 0..96 {
        for x in 0..96 {
            let dx = (x as f64 - 48.0).abs();
            f0[y * 96 + x] = 128.0 + if dx > 20.0 { 40.0 } else { 1.0 } * next_normal_f64(&mut rng);
            f1[y * 96 + x] = 128.0 + if dx > 12.0 { 40.0 } else { 1.0 } * next_normal_f64(&mut rng);
        }
    }
    let (w_rep, w_masks) = quantify_scratch_wound_series_with_masks(
        &[&f0, &f1],
        96,
        96,
        &ScratchWoundParams {
            texture_half_window_px: 3,
            pixel_size_um: 1.0,
            dt_hours: 2.0,
            locked_texture_threshold: None,
        },
    )
    .unwrap();
    assert_eq!(w_masks.len(), 2);
    for (tp, mask) in w_rep.timepoints.iter().zip(w_masks.iter()) {
        assert_eq!(mask.iter().filter(|&&v| v == 1).count(), tp.wound_area_px);
    }
}

#[test]
fn reg_phase_b_real_bench_datasets_gel_blobs_ihc_when_present() {
    // Runs automatically against the real public datasets in /tmp/pixelogy-real-data/ when present
    let gel_path = std::path::Path::new("/tmp/pixelogy-real-data/blot/gel.tif");
    if gel_path.exists() {
        let img = pixelogy_codecs::decode_path(gel_path).unwrap();
        let w = img.size_x as usize;
        let h = img.size_y as usize;
        let f64_buf = pixel_buffer_to_f64(&img.planes[0].pixels);

        let pol = detect_blot_polarity(&f64_buf, w, h).unwrap();
        assert!(
            pol.light_background,
            "NIH gel.tif must auto-detect dark-on-light polarity: {pol:?}"
        );
        let light_bg = resolve_light_background(&f64_buf, w, h, PolarityMode::Auto).unwrap();
        assert!(light_bg);
        let (corr, _) =
            sliding_paraboloid_background(&f64_buf, w, h, 35.0, light_bg, true).unwrap();
        let centers_auto = detect_lane_centers(&corr, w, h, 0.0).unwrap();
        assert_eq!(
            centers_auto.len(),
            5,
            "NIH gel.tif auto lane width must detect all 5 serial-dilution lanes (including faintest 5th lane at x~251), got {centers_auto:?}"
        );
        let tracked = track_curved_lanes(
            &corr,
            w,
            h,
            &LaneTrackingParams {
                initial_centers_x: None,
                lane_width_px: 64.0, // even default 64 px must cleanly detect all 5 lanes on 276px gel
                ..LaneTrackingParams::default()
            },
        )
        .unwrap();
        assert_eq!(
            tracked.len(),
            5,
            "NIH gel.tif must track all 5 lanes with default params, got {}",
            tracked.len()
        );
        // Verify each lane detects real bands
        for lane in &tracked {
            let pks = deconvolve_lane_peaks(&lane.profile, &PeakDeconvParams::default()).unwrap();
            assert!(
                !pks.is_empty(),
                "NIH gel.tif lane {} detected 0 bands",
                lane.lane_index
            );
        }
    }

    let blobs_path = std::path::Path::new("/tmp/pixelogy-real-data/assays/blobs.tif");
    if blobs_path.exists() {
        let img = pixelogy_codecs::decode_path(blobs_path).unwrap();
        let w = img.size_x as usize;
        let h = img.size_y as usize;
        let sat = detect_saturation(&img.planes[0].pixels, w, h, 8);
        assert_eq!(
            sat.severity,
            SaturationSeverity::None,
            "NIH blobs.tif (max=247 < 255) must NOT trigger false saturation: {sat:?}"
        );
        assert_eq!(sat.saturated_pixel_count, 0);

        let f64_buf = pixel_buffer_to_f64(&img.planes[0].pixels);
        let (rep, mask) = quantify_clonogenic_plate_with_mask(
            &f64_buf,
            w,
            h,
            &[],
            &ColonyAssayParams {
                polarity: Some(PolarityMode::Auto),
                min_colony_area_px: 8,
                ..ColonyAssayParams::default()
            },
        )
        .unwrap();
        let cnt = rep.wells[0].colony_count;
        assert!(
            (55..=72).contains(&cnt),
            "NIH blobs.tif full-frame count should match ~62-64 benchmark blobs, got {cnt}"
        );
        assert_eq!(mask.iter().copied().max().unwrap() as usize, cnt);
    }

    let ihc_path = std::path::Path::new("/tmp/pixelogy-real-data/histology/ihc_hdab.tif");
    if ihc_path.exists() {
        let img = pixelogy_codecs::decode_path(ihc_path).unwrap();
        let w = img.size_x as usize;
        let h = img.size_y as usize;
        let rgb = pixel_buffer_to_f64(&img.planes[0].pixels);
        let res = analyze_histology_interleaved_rgb(
            &rgb,
            img.planes[0].samples_per_pixel as usize,
            w,
            h,
            &HistologyParams {
                preset: StainPreset::HDab,
                ..HistologyParams::default()
            },
        )
        .unwrap();
        assert!(res.report.tissue_area_px > 10_000);
        assert!(res.report.positive_area_pct > 5.0 && res.report.positive_area_pct < 90.0);
        assert!(res.report.nuclei_count > 20);
        assert!(res.report.nuclear_h_score > 0.0 && res.report.nuclear_h_score <= 300.0);
        assert!(res.report.allred_score >= 2 && res.report.allred_score <= 8);
    }
}

#[test]
fn nuclei_watershed_survives_hyper_bright_debris_outliers() {
    use pixelogy_engine::microscopy::{
        segment_nuclei_watershed, NucleiWatershedParams, ThresholdMethod,
    };

    let w = 256usize;
    let h = 256usize;
    let mut state: u64 = 0xD3B2_1500_9E37_79B9;
    let mut next_unit = || -> f64 {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        ((z >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut clean = vec![0.0_f64; w * h];
    for v in &mut clean {
        // Uniform read noise around background ~150
        *v = 150.0 + (next_unit() - 0.5) * 30.0;
    }

    // Place 20 well-separated nuclei (5x4 grid, radius 7 px, peak intensity ~1000)
    for gy in 0..4usize {
        for gx in 0..5usize {
            let cx = 28.0 + (gx as f64) * 50.0;
            let cy = 32.0 + (gy as f64) * 60.0;
            for y in 0..h {
                for x in 0..w {
                    let dx = (x as f64) - cx;
                    let dy = (y as f64) - cy;
                    let r2 = dx * dx + dy * dy;
                    if r2 <= 49.0 {
                        clean[y * w + x] += 850.0 * libm::exp(-r2 / (2.0 * 16.0));
                    }
                }
            }
        }
    }

    let params = NucleiWatershedParams {
        threshold_method: ThresholdMethod::Otsu,
        manual_threshold: None,
        h_maxima_h: 1.5,
        edt_smooth_sigma: 1.0,
        min_area_px: 20,
    };
    let (clean_labels, clean_count) = segment_nuclei_watershed(&clean, w, h, &params).unwrap();
    assert_eq!(clean_count, 20, "clean image must segment exact 20 nuclei");

    // Case 1: tiny (<0.5%) 10x hyper-bright dust speck in corner (3x3 px, < min_area_px)
    let mut with_speck = clean.clone();
    for dy in 0..4usize {
        for dx in 0..4usize {
            with_speck[(4 + dy) * w + (4 + dx)] = 12_000.0;
        }
    }
    let with_speck_snapshot = with_speck.clone();
    let (_, speck_count) = segment_nuclei_watershed(&with_speck, w, h, &params).unwrap();
    assert_eq!(
        with_speck, with_speck_snapshot,
        "segment_nuclei_watershed must never mutate input buffer"
    );
    assert_eq!(
        speck_count, 20,
        "10x bright dust speck must not blind Otsu thresholding (got {speck_count})"
    );

    // Also verify Yen / Triangle / Li auto-threshold methods survive the 10x speck
    for method in [
        ThresholdMethod::Yen,
        ThresholdMethod::Triangle,
        ThresholdMethod::Li,
    ] {
        let mp = NucleiWatershedParams {
            threshold_method: method,
            ..params.clone()
        };
        let (_, cnt) = segment_nuclei_watershed(&with_speck, w, h, &mp).unwrap();
        assert!(
            (18..=21).contains(&cnt),
            "method {method:?} should still segment ~20 nuclei with 10x debris (got {cnt})"
        );
    }

    // Case 2: larger (~0.6%) saturated debris blob (between p99.0 and p99.5)
    let mut with_blob = clean.clone();
    for y in 0..20usize {
        for x in 0..20usize {
            with_blob[(234 + y) * w + (234 + x)] = 12_000.0;
        }
    }
    let (_, blob_count) = segment_nuclei_watershed(&with_blob, w, h, &params).unwrap();
    assert!(
        (20..=21).contains(&blob_count),
        "0.6% saturated debris blob must still segment all 20 real nuclei (got {blob_count})"
    );

    // Ensure clean image without outliers is completely unaffected (exact same labels)
    let (clean_labels_again, _) = segment_nuclei_watershed(&clean, w, h, &params).unwrap();
    assert_eq!(clean_labels, clean_labels_again);

    // Optional live verification against real Broad BBBC039 outlier IXMtest_F22_s6 when present
    let bbbc_outlier = std::path::Path::new(
        "/tmp/pixelogy-public-benchmark/bbbc039/images/images/IXMtest_F22_s6_w1F4C7ADE4-B68D-4D30-A063-722B87AA2DA1.tif",
    );
    if bbbc_outlier.exists() {
        let img = pixelogy_codecs::decode_path(bbbc_outlier).unwrap();
        let bw = img.size_x as usize;
        let bh = img.size_y as usize;
        let buf = pixel_buffer_to_f64(&img.planes[0].pixels);
        let (_, bbbc_cnt) =
            segment_nuclei_watershed(&buf, bw, bh, &NucleiWatershedParams::default()).unwrap();
        assert!(
            (110..=190).contains(&bbbc_cnt),
            "BBBC039 IXMtest_F22_s6 (gt=152) should recover ~152 nuclei instead of collapsing to 2, got {bbbc_cnt}"
        );
    }
}
