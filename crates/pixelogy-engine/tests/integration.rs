//! End-to-end integration tests verifying all 5 procedural synthetic fixtures against
//! `blot`, `histogram`, `integrity`, `dag`, `microscopy`, `spatial`, `assays`, and `provenance`.

use pixelogy_engine::assays::{
    quantify_clonogenic_plate, quantify_scratch_wound_series, ColonyAssayParams,
    ScratchWoundParams, WellSpec,
};
use pixelogy_engine::blot::{
    compute_rf, deconvolve_lane_peaks, fit_mw_calibration, local_lane_border_median,
    normalize_blot, rolling_ball_background, sliding_paraboloid_background, track_curved_lanes,
    BlotLaneInput, BorderMode, LaneTrackingParams, MwModelKind, NormalizationMode,
    PeakDeconvParams,
};
use pixelogy_engine::dag::{
    validate_pipeline, DisplayDag, DisplayInputRef, DisplayNode, DisplayNodeId, DisplayOp,
    PipelineEdge, QuantDag, QuantInputRef, QuantNode, QuantNodeId, QuantOp, RawAssetId,
};
use pixelogy_engine::fixtures::{
    generate_assays_colony_wound_v1, generate_confocal_4ch_3d_v1, generate_dna_gel_digest_v1,
    generate_fixture, generate_multiplex_12plex_roi_v1, generate_western_blot_dilution_v1,
    list_fixtures,
};
use pixelogy_engine::histogram::{
    auto_contrast_bounds, compute_histogram, detect_saturation, SaturationSeverity,
};
use pixelogy_engine::integrity::{
    run_integrity_audit, AuditChannelDisplay, AuditPanel, AuditQuantInfo, IntegrityAuditInput,
    JournalProfile, PanelModality,
};
use pixelogy_engine::math::{det_round, pixel_buffer_to_f64};
use pixelogy_engine::microscopy::{
    calibrated_line_profile, compute_colocalization, compute_nc_translocation,
    segment_nuclei_watershed, voronoi_cytoplasmic_rings, ColocalizationParams,
    NucleiWatershedParams, ThresholdMethod,
};
use pixelogy_engine::provenance::{hash_decoded_image, verify_decoded_image};
use pixelogy_engine::spatial::{
    aggregate_by_biological_replicate, build_knn_graph, compute_cross_nnd, compute_ripley_k_l,
    extract_cell_table, SpatialPoint,
};

#[test]
fn integration_western_blot_full_pipeline_and_reviewer2_saturation_audit() {
    let fx = generate_western_blot_dilution_v1();
    assert!(verify_decoded_image(&fx.image, &fx.provenance));

    let w = fx.image.size_x as usize;
    let h = fx.image.size_y as usize;
    let c0_buf = &fx.image.planes[0].pixels;
    let c2_buf = &fx.image.planes[2].pixels;

    // 1. Histogram + auto-contrast + HiLo saturation catches Lane 7 (192 saturated px)
    let hist = compute_histogram(c0_buf, 256);
    assert_eq!(hist.count, (w * h) as u64);
    let bounds = auto_contrast_bounds(c0_buf, 0.5, 99.5);
    assert!(bounds.max > bounds.min);

    let sat = detect_saturation(c0_buf, w, h, 16);
    assert_eq!(sat.severity, SaturationSeverity::Saturated);
    assert_eq!(sat.saturated_pixel_count, 192);

    // 2. Sliding paraboloid & rolling-ball background subtraction on target channel
    let c0 = pixel_buffer_to_f64(c0_buf);
    let c2 = pixel_buffer_to_f64(c2_buf);
    let (corr_sp, _) = sliding_paraboloid_background(&c0, w, h, 45.0, false, true).unwrap();
    let (corr_rb, _) = rolling_ball_background(&c0, w, h, 45.0, false, true).unwrap();
    assert_eq!(corr_sp.len(), w * h);
    assert_eq!(corr_rb.len(), w * h);

    // 3. Track dilution lanes & quantify via TPN (C2) to verify Lane 4 (+5% load) restores 0.250
    let y_tgt = det_round(fx.ground_truth["target_y_px"].as_f64().unwrap()) as usize;
    let lane_xs = [224usize, 338, 452, 566, 680];
    let mut blot_lanes = Vec::new();
    for (idx, &cx) in lane_xs.iter().enumerate() {
        let tgt = local_lane_border_median(
            &c0,
            w,
            h,
            cx - 34,
            y_tgt - 22,
            cx + 34,
            y_tgt + 22,
            4,
            BorderMode::TopBottom,
            50.0,
        )
        .unwrap();
        // Total Protein Normalization window spanning membrane transfer window y in 120..650
        let tpn = local_lane_border_median(
            &c2,
            w,
            h,
            cx - 34,
            120,
            cx + 34,
            650,
            6,
            BorderMode::LeftRight,
            50.0,
        )
        .unwrap();
        blot_lanes.push(BlotLaneInput {
            lane_index: idx + 2,
            sample_id: format!("Dilution_{}", idx + 1),
            condition: "SerialDilution".into(),
            is_control: idx == 0,
            target_signal: tgt.net_signal,
            normalizer_signal: tpn.net_signal,
        });
    }
    let tpn_rep = normalize_blot(&blot_lanes, NormalizationMode::TotalProteinMax).unwrap();
    let expected = [1.0, 0.5, 0.25, 0.125, 0.0625];
    for (lane, &exp_fc) in tpn_rep.lanes.iter().zip(expected.iter()) {
        assert!(
            (lane.relative_fold_change - exp_fc).abs() < 0.025,
            "lane {} TPN fc={} vs expected {}",
            lane.lane_index,
            lane.relative_fold_change,
            exp_fc
        );
    }

    // 4. Reviewer #2 flags INT-001 when fed the saturated blot panel
    let audit = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::JbcAsbmb,
        strict_cvd: false,
        panels: vec![AuditPanel {
            panel_id: "blot_target".into(),
            label: "A".into(),
            modality: PanelModality::WesternBlot,
            source_asset_id: Some("wb_raw".into()),
            raw_sha256_verified: true,
            comparison_group_id: None,
            inset_parent_id: None,
            source_crop: None,
            channels: vec![AuditChannelDisplay {
                channel_index: 0,
                channel_name: "Target".into(),
                display_min: 350.0,
                display_max: 45_000.0,
                gamma: 1.0,
                invert: true,
                lut_name: "grayscale".into(),
                color_hex: None,
                bg_median: Some(500.0),
                bg_mad: Some(25.0),
            }],
            quant: AuditQuantInfo {
                is_quantitative: true,
                background_method: Some("sliding_paraboloid".into()),
                background_radius_px: Some(45.0),
                threshold_method: None,
                zero_clamped_negatives: false,
                saturated_pixel_count: Some(sat.saturated_pixel_count),
                declared_bit_depth: Some(16),
            },
            blot: None,
            scale_bar: None,
            gamma_disclosed_in_legend: false,
            patch_width: None,
            patch_height: None,
            patch_pixels: None,
            patch_u16_pixels: None,
            is_brightfield: false,
        }],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(!audit.passed);
    assert!(audit.findings.iter().any(|f| f.code == "INT-001"));
}

#[test]
fn integration_dna_gel_digest_curved_lanes_and_bp_sizing() {
    let fx = generate_dna_gel_digest_v1();
    let w = fx.image.size_x as usize;
    let h = fx.image.size_y as usize;
    let gel = pixel_buffer_to_f64(&fx.image.planes[0].pixels);
    let (bgsub, _) = sliding_paraboloid_background(&gel, w, h, 35.0, false, true).unwrap();

    let centers: Vec<f64> = fx.ground_truth["lane_centers_x"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap())
        .collect();
    let tracked = track_curved_lanes(
        &bgsub,
        w,
        h,
        &LaneTrackingParams {
            initial_centers_x: Some(centers.clone()),
            lane_width_px: 64.0,
            max_lateral_shift_px: 12,
            strip_stride_px: 16,
            lambda_slope: 3.0,
            lambda_curvature: 5.0,
        },
    )
    .unwrap();
    assert_eq!(tracked.len(), 7);

    // Calibrate 1 kb Plus ladder on Lane 1 with PCHIP (accounting for known 6 px edge smile)
    let ladder_truth = fx.ground_truth["ladder_bands_bp_y"].as_array().unwrap();
    let smile_l1 = 6.0 * ((centers[0] - 512.0) / 512.0).powi(2);
    let standards: Vec<(f64, f64)> = ladder_truth
        .iter()
        .map(|item| {
            let bp = item[0].as_f64().unwrap();
            let y_corr = item[1].as_f64().unwrap() - smile_l1;
            (compute_rf(y_corr, 50.0, 740.0).unwrap(), bp)
        })
        .collect();
    let cal = fit_mw_calibration(&standards, MwModelKind::Pchip, "bp").unwrap();

    // Lane 4 (Double Digest EcoRI + BamHI: 4100 bp + 1700 bp)
    let peaks_l4 =
        deconvolve_lane_peaks(&tracked[3].profile, &PeakDeconvParams::default()).unwrap();
    assert_eq!(peaks_l4.len(), 2, "expected 2 bands in double digest lane");
    let smile_l4 = 6.0 * ((centers[3] - 512.0) / 512.0).powi(2);
    let bp1 = cal
        .predict(compute_rf(peaks_l4[0].center_y - smile_l4, 50.0, 740.0).unwrap())
        .mw;
    let bp2 = cal
        .predict(compute_rf(peaks_l4[1].center_y - smile_l4, 50.0, 740.0).unwrap())
        .mw;
    assert!((bp1 - 4100.0).abs() / 4100.0 < 0.025, "got bp1={bp1}");
    assert!((bp2 - 1700.0).abs() / 1700.0 < 0.025, "got bp2={bp2}");

    // Mass ratio 4100 / 1700 ~ 2.41
    let area_ratio = peaks_l4[0].area / peaks_l4[1].area;
    assert!(
        (area_ratio - (4100.0 / 1700.0)).abs() < 0.25,
        "got mass ratio {area_ratio}"
    );

    // Lane 7 (NTC) must detect 0 high-SNR bands
    let peaks_ntc = deconvolve_lane_peaks(
        &tracked[6].profile,
        &PeakDeconvParams {
            min_snr: 6.0,
            ..PeakDeconvParams::default()
        },
    )
    .unwrap();
    assert!(peaks_ntc.is_empty(), "NTC lane should have 0 bands");
}

#[test]
fn integration_confocal_3d_segmentation_coloc_and_line_profile() {
    let fx = generate_confocal_4ch_3d_v1();
    let w = fx.image.size_x as usize;
    let h = fx.image.size_y as usize;
    let nz = fx.image.size_z;

    // Max-intensity projection of DAPI (C0) across Z to segment all 12 nuclei
    let mut dapi_mip = vec![0.0_f64; w * h];
    for plane in fx.image.planes.iter().take(nz) {
        let p = pixel_buffer_to_f64(&plane.pixels);
        for i in 0..(w * h) {
            if p[i] > dapi_mip[i] {
                dapi_mip[i] = p[i];
            }
        }
    }

    let (nuc_labels, nuc_count) = segment_nuclei_watershed(
        &dapi_mip,
        w,
        h,
        &NucleiWatershedParams {
            threshold_method: ThresholdMethod::Otsu,
            manual_threshold: None,
            h_maxima_h: 2.0,
            edt_smooth_sigma: 1.0,
            min_area_px: 40,
        },
    )
    .unwrap();
    assert_eq!(nuc_count, 12, "confocal_4ch_3d_v1 has exactly 12 nuclei");

    // Voronoi cytoplasmic rings + N/C translocation on cytoplasmic GFP (C1 mid-Z)
    let c1_mid = pixel_buffer_to_f64(&fx.image.planes[nz + 7].pixels);
    let c2_mid = pixel_buffer_to_f64(&fx.image.planes[2 * nz + 7].pixels);
    let (_whole, cyto_rings) =
        voronoi_cytoplasmic_rings(&nuc_labels, w, h, 0.15, 0.3, 1.5, None).unwrap();
    let nc = compute_nc_translocation(&c1_mid, &nuc_labels, &cyto_rings, 180.0).unwrap();
    assert_eq!(nc.len(), 12);
    // Cytoplasmic GFP should have N/C ratio < 1.0 for every cell!
    for cell in &nc {
        let ratio = cell.nc_ratio.expect("cell must have finite N/C ratio");
        assert!(
            ratio < 0.6,
            "cytoplasmic GFP cell {} expected N/C < 0.6, got {}",
            cell.cell_id,
            ratio
        );
    }

    // Colocalization inside cytoplasmic mask
    let cyto_mask: Vec<bool> = cyto_rings.iter().map(|&l| l > 0).collect();
    let coloc = compute_colocalization(
        &c1_mid,
        &c2_mid,
        w,
        h,
        Some(&cyto_mask),
        &ColocalizationParams {
            manual_thresholds: None,
            psf_block_size_px: Some(4),
            n_permutations: 40,
            seed: 42,
        },
    )
    .unwrap();
    assert!(coloc.pearson_r > 0.35);

    // Calibrated line profile across image width
    let prof =
        calibrated_line_profile(&dapi_mip, w, h, &[(0.0, 44.0), (255.0, 44.0)], 3, 0.15).unwrap();
    assert!((prof.total_length_um - 255.0 * 0.15).abs() < 1e-6);
}

#[test]
fn integration_multiplex_spatial_table_knn_nnd_and_ripley() {
    let fx = generate_multiplex_12plex_roi_v1();
    let w = fx.image.size_x as usize;
    let h = fx.image.size_y as usize;
    let dapi = pixel_buffer_to_f64(&fx.image.planes[0].pixels);
    let panck = pixel_buffer_to_f64(&fx.image.planes[1].pixels);
    let cd20 = pixel_buffer_to_f64(&fx.image.planes[9].pixels);

    let (nuc_labels, count) = segment_nuclei_watershed(
        &dapi,
        w,
        h,
        &NucleiWatershedParams {
            threshold_method: ThresholdMethod::Otsu,
            manual_threshold: Some(3000.0),
            h_maxima_h: 1.0,
            edt_smooth_sigma: 0.6,
            min_area_px: 10,
        },
    )
    .unwrap();
    assert!(count >= 280, "expected ~320 segmented nuclei, got {count}");

    let (whole_cells, _) =
        voronoi_cytoplasmic_rings(&nuc_labels, w, h, 0.5, 0.0, 2.0, None).unwrap();
    let table = extract_cell_table(
        &nuc_labels,
        Some(&whole_cells),
        w,
        h,
        0.5,
        &[("DAPI", &dapi), ("PanCK", &panck), ("CD20", &cd20)],
        "exp_mpx",
        "donor_01",
        "roi_01",
    )
    .unwrap();
    assert_eq!(table.len(), count as usize);
    let agg = aggregate_by_biological_replicate(&table);
    assert_eq!(agg.len(), 1);

    let pts: Vec<SpatialPoint> = table
        .iter()
        .map(|c| {
            let pheno = if c.intensities["CD20"].whole_cell.median > 3000.0 {
                "CD20"
            } else if c.intensities["PanCK"].whole_cell.median > 3000.0 {
                "Tumor"
            } else {
                "Other"
            };
            SpatialPoint {
                id: c.cell_id,
                x_um: c.centroid_x_um,
                y_um: c.centroid_y_um,
                phenotype: pheno.into(),
            }
        })
        .collect();
    let edges = build_knn_graph(&pts, 5, Some(50.0));
    assert!(!edges.is_empty());

    let cd20_pts: Vec<SpatialPoint> = pts
        .iter()
        .filter(|p| p.phenotype == "CD20")
        .cloned()
        .collect();
    let tumor_pts: Vec<SpatialPoint> = pts
        .iter()
        .filter(|p| p.phenotype == "Tumor")
        .cloned()
        .collect();
    assert!(cd20_pts.len() >= 15);
    let nnd = compute_cross_nnd(&cd20_pts, &tumor_pts).unwrap();
    assert!(nnd.median_nnd_um > 0.0);

    let cd20_xy: Vec<(f64, f64)> = cd20_pts.iter().map(|p| (p.x_um, p.y_um)).collect();
    let all_xy: Vec<(f64, f64)> = pts.iter().map(|p| (p.x_um, p.y_um)).collect();
    let mask = vec![true; w * h];
    let ripley = compute_ripley_k_l(
        &cd20_xy,
        None,
        &mask,
        w,
        h,
        0.5,
        &[10.0, 20.0, 30.0],
        Some(&all_xy),
        25,
        42,
    )
    .unwrap();
    assert!(ripley.curve[1].l_centered > 15.0);
    assert!(ripley.curve[1].envelope_high_l.is_some());
}

#[test]
fn integration_assays_and_dag_firewall_and_fixture_determinism() {
    // 1. All 5 fixtures generate deterministically with identical SHA-256 & BLAKE3 digests
    for desc in list_fixtures() {
        let a = generate_fixture(&desc.id).unwrap();
        let b = generate_fixture(&desc.id).unwrap();
        assert_eq!(a.provenance, b.provenance);
        assert_eq!(hash_decoded_image(&a.image), a.provenance);
    }

    // 2. Assays fixture colony + wound verification
    let fx = generate_assays_colony_wound_v1();
    let wound_f: Vec<Vec<f64>> = fx
        .image
        .planes
        .iter()
        .map(|p| pixel_buffer_to_f64(&p.pixels))
        .collect();
    let wound_refs: Vec<&[f64]> = wound_f.iter().map(|v| v.as_slice()).collect();
    let w_rep =
        quantify_scratch_wound_series(&wound_refs, 512, 512, &ScratchWoundParams::default())
            .unwrap();
    assert!(w_rep.final_pct_closure > 82.0);
    assert!(w_rep.linear_fit_r_squared > 0.96);

    let plate = pixel_buffer_to_f64(&fx.companion_images[0].planes[0].pixels);
    let wells: Vec<WellSpec> = fx.ground_truth["colony_plate"]["wells"]
        .as_array()
        .unwrap()
        .iter()
        .map(|w| WellSpec {
            well_id: w["well_id"].as_str().unwrap().into(),
            center_x: w["center_x"].as_f64().unwrap(),
            center_y: w["center_y"].as_f64().unwrap(),
            radius_px: w["radius_px"].as_f64().unwrap(),
            dose: w["dose_uM"].as_f64().unwrap(),
            seeded_cells: w["seeded_cells"].as_f64().unwrap(),
            is_control: w["is_control"].as_bool().unwrap(),
        })
        .collect();
    let plate_rep =
        quantify_clonogenic_plate(&plate, 900, 600, &wells, &ColonyAssayParams::default()).unwrap();
    // Surviving fraction should decrease monotonically with dose across the 6-well curve
    for w in plate_rep.wells.windows(2) {
        assert!(
            w[0].surviving_fraction.unwrap() >= w[1].surviving_fraction.unwrap(),
            "dose-response SF must decrease monotonically"
        );
    }

    // 3. DAG Firewall rejects Display -> Quant edge
    let raw = vec![RawAssetId("r0".into())];
    let qdag = QuantDag {
        nodes: vec![QuantNode {
            id: QuantNodeId("q0".into()),
            op: QuantOp::WoundAssay,
            inputs: vec![QuantInputRef::RawAsset {
                asset_id: RawAssetId("r0".into()),
                channel: 0,
            }],
            params: serde_json::json!({}),
        }],
    };
    let ddag = DisplayDag {
        display_groups: vec![],
        nodes: vec![DisplayNode {
            id: DisplayNodeId("d0".into()),
            op: DisplayOp::LinearWindowLut,
            inputs: vec![DisplayInputRef::RawAsset {
                asset_id: RawAssetId("r0".into()),
                channel: 0,
            }],
            display_group: None,
            params: serde_json::json!({}),
        }],
    };
    assert!(validate_pipeline(&raw, &qdag, &ddag, &[]).is_ok());
    assert!(validate_pipeline(
        &raw,
        &qdag,
        &ddag,
        &[PipelineEdge {
            from: "d0".into(),
            to: "q0".into()
        }]
    )
    .is_err());
}
