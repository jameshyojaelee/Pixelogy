use std::collections::BTreeMap;

use pixelogy_engine::blot::PolarityMode;
use pixelogy_engine::math::{
    det_cos, det_exp, det_fabs, det_pow, det_sin, deterministic_rng, next_normal_f64, PI,
};
use pixelogy_engine::molbio::{
    analyze_2d_page_dige, analyze_cytokine_array, analyze_emsa, analyze_tlc_plate,
    eval_hill_isotherm, fit_hill_binding_isotherm, CytokineArrayParams, CytokineGridCorners,
    DigeAlignmentMode, DigeParams, DuplicateAxis, EmsaBackgroundMode, EmsaParams, TlcParams,
};

fn assert_all_finite(vals: &[f64], label: &str) {
    for (i, &v) in vals.iter().enumerate() {
        assert!(v.is_finite(), "{label}[{i}] is not finite: {v}");
    }
}

// ===========================================================================
// 1. EMSA / Gel-Shift Binding Assay Analytical Recovery Tests
// ===========================================================================

#[test]
fn emsa_recovers_hill_kd_and_n_on_fluorescent_and_film_gels() {
    // --- Case 1A: Light-on-dark fluorescence EMSA with tilted background & cooperative Hill n=1.8 ---
    let width = 320usize;
    let height = 180usize;
    let concs = [0.0, 0.5, 1.5, 4.0, 8.0, 12.5, 20.0, 40.0, 100.0, 400.0];
    let true_kd = 12.5_f64;
    let true_n = 1.80_f64;
    let y_bound = 52.0_f64;
    let y_free = 128.0_f64;
    let sigma_x = 4.2_f64;
    let sigma_y = 4.0_f64;
    let total_amp = 4500.0_f64;

    let mut rng = deterministic_rng(20260301);
    let mut img = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let bg = 180.0 + 0.35 * (x as f64) + 0.55 * (y as f64);
            let noise = 8.0 * next_normal_f64(&mut rng);
            img[y * width + x] = bg + noise;
        }
    }

    for (i, &c) in concs.iter().enumerate() {
        let cx = 20.0 + (i as f64) * 31.0;
        let fb = if c <= 0.0 {
            0.0
        } else {
            let cn = det_pow(c, true_n);
            cn / (det_pow(true_kd, true_n) + cn)
        };
        let amp_b = total_amp * fb;
        let amp_f = total_amp * (1.0 - fb);

        for y in 0..height {
            let dy_b = (y as f64) - y_bound;
            let dy_f = (y as f64) - y_free;
            let gb = det_exp(-(dy_b * dy_b) / (2.0 * sigma_y * sigma_y));
            let gf = det_exp(-(dy_f * dy_f) / (2.0 * sigma_y * sigma_y));
            let row = y * width;
            for x in 0..width {
                let dx = (x as f64) - cx;
                let gx = det_exp(-(dx * dx) / (2.0 * sigma_x * sigma_x));
                img[row + x] += gx * (amp_b * gb + amp_f * gf);
            }
        }
    }

    let params = EmsaParams {
        concentrations_nm: concs.to_vec(),
        constrain_bounds: true,
        polarity: PolarityMode::Auto,
        background_mode: EmsaBackgroundMode::LocalMarginRolling,
        ..EmsaParams::default()
    };
    let res = analyze_emsa(&img, width, height, &params).unwrap();
    assert!(!res.light_background);
    assert_eq!(res.lanes.len(), concs.len());
    assert!(res.fit.converged);

    let kd_err_pct = 100.0 * det_fabs(res.fit.kd - true_kd) / true_kd;
    let n_err_pct = 100.0 * det_fabs(res.fit.hill_n - true_n) / true_n;
    assert!(
        kd_err_pct < 3.0,
        "EMSA Kd error {kd_err_pct:.3}% >= 3% (got {}, true {true_kd})",
        res.fit.kd
    );
    assert!(
        n_err_pct < 5.0,
        "EMSA Hill n error {n_err_pct:.3}% >= 5% (got {}, true {true_n})",
        res.fit.hill_n
    );
    assert!(
        res.fit.r_squared > 0.995,
        "EMSA R^2 {} <= 0.995",
        res.fit.r_squared
    );
    assert_eq!(res.sigcurve_dose_nm.len(), concs.len());
    assert_eq!(res.sigcurve_response.len(), concs.len());
    assert_eq!(res.sigcurve_curve_x_nm.len(), 64);
    assert_eq!(res.sigcurve_curve_y.len(), 64);
    assert_eq!(res.fit.residuals.len(), concs.len());
    assert_all_finite(&res.sigcurve_response, "emsa_sigcurve_response");
    assert_all_finite(&res.sigcurve_curve_y, "emsa_sigcurve_curve_y");

    // --- Case 1B: Dark-on-light phosphorimager gel, 4-parameter unconstrained fit, shuffled lanes ---
    let concs_b = [500.0, 2.0, 80.0, 0.0, 25.0, 10.0, 180.0, 5.0, 45.0, 0.5];
    let true_kd_b = 25.0_f64;
    let true_n_b = 1.25_f64;
    let true_bmin = 0.08_f64;
    let true_bmax = 0.92_f64;
    let mut film = vec![50000.0_f64; width * height];
    for (i, &c) in concs_b.iter().enumerate() {
        let cx = 20.0 + (i as f64) * 31.0;
        let fb = eval_hill_isotherm(c, true_kd_b, true_n_b, true_bmin, true_bmax);
        let amp_b = 12000.0 * fb;
        let amp_f = 12000.0 * (1.0 - fb);
        for y in 0..height {
            let dy_b = (y as f64) - 48.0;
            let dy_f = (y as f64) - 132.0;
            let gb = det_exp(-(dy_b * dy_b) / (2.0 * 3.8 * 3.8));
            let gf = det_exp(-(dy_f * dy_f) / (2.0 * 3.8 * 3.8));
            let row = y * width;
            for x in 0..width {
                let dx = (x as f64) - cx;
                let gx = det_exp(-(dx * dx) / (2.0 * 4.0 * 4.0));
                film[row + x] -= gx * (amp_b * gb + amp_f * gf);
            }
        }
    }

    let params_b = EmsaParams {
        concentrations_nm: concs_b.to_vec(),
        constrain_bounds: false,
        polarity: PolarityMode::Auto,
        ..EmsaParams::default()
    };
    let res_b = analyze_emsa(&film, width, height, &params_b).unwrap();
    assert!(res_b.light_background);
    let kd_err_b = 100.0 * det_fabs(res_b.fit.kd - true_kd_b) / true_kd_b;
    let n_err_b = 100.0 * det_fabs(res_b.fit.hill_n - true_n_b) / true_n_b;
    assert!(kd_err_b < 3.0, "film EMSA Kd err {kd_err_b:.3}%");
    assert!(n_err_b < 5.0, "film EMSA Hill n err {n_err_b:.3}%");
    assert!(det_fabs(res_b.fit.b_min - true_bmin) < 0.02);
    assert!(det_fabs(res_b.fit.b_max - true_bmax) < 0.02);
    assert!(res_b.fit.r_squared > 0.998);

    // Direct Hill fit helper
    let direct = fit_hill_binding_isotherm(&concs, &res.sigcurve_response, true).unwrap();
    assert!(det_fabs(direct.kd - res.fit.kd) < 1e-12);
}

// ===========================================================================
// 2. 2D-PAGE / DIGE Spot Matching Analytical Recovery Tests
// ===========================================================================

#[test]
fn dige_2d_page_matches_shifted_rotated_spots_and_cy2_normalizes() {
    let width = 260usize;
    let height = 240usize;

    // 25 shared spots on a non-degenerate scattered layout + 2 ref-only + 2 test-only
    struct Spec {
        x: f64,
        y: f64,
        sx: f64,
        sy: f64,
        ref_amp: f64,
        true_fc: f64,
        cy2_amp: f64,
    }

    let mut shared = Vec::new();
    let fcs = [
        1.0, 2.5, 0.4, 1.0, 3.2, 0.5, 1.0, 1.8, 0.35, 1.0, 4.0, 1.0, 0.6, 2.2, 1.0, 1.0, 0.3, 2.8,
        1.0, 1.5, 0.45, 3.5, 1.0, 1.0, 0.55,
    ];
    for (i, &true_fc) in fcs.iter().enumerate() {
        let gx = i % 5;
        let gy = i / 5;
        let jx = ((i * 7) % 11) as f64 - 5.0;
        let jy = ((i * 5) % 9) as f64 - 4.0;
        let x = 34.0 + (gx as f64) * 44.0 + jx;
        let y = 32.0 + (gy as f64) * 40.0 + jy;
        let sx = 2.2 + ((i % 3) as f64) * 0.45;
        let sy = 2.1 + (((i + 1) % 3) as f64) * 0.50;
        let ref_amp = 1800.0 + ((i * 193) % 900) as f64;
        let cy2_amp = 2200.0 + ((i * 127) % 700) as f64;
        shared.push(Spec {
            x,
            y,
            sx,
            sy,
            ref_amp,
            true_fc,
            cy2_amp,
        });
    }

    // Shift + small rotation (1.3 deg) between ref gel and test gel
    let shift_x = 8.4_f64;
    let shift_y = -6.7_f64;
    let theta = 1.3 * PI / 180.0;
    let ct = det_cos(theta);
    let st = det_sin(theta);
    let cx0 = 130.0_f64;
    let cy0 = 120.0_f64;
    let warp = |x: f64, y: f64| -> (f64, f64) {
        let rx = x - cx0;
        let ry = y - cy0;
        (
            cx0 + rx * ct - ry * st + shift_x,
            cy0 + rx * st + ry * ct + shift_y,
        )
    };

    let mut rng = deterministic_rng(20260302);
    let mut ref_gel = vec![0.0_f64; width * height];
    let mut test_gel = vec![0.0_f64; width * height];
    let mut cy2_ref = vec![0.0_f64; width * height];
    let mut cy2_test = vec![0.0_f64; width * height];

    for i in 0..(width * height) {
        ref_gel[i] = 120.0 + 4.0 * next_normal_f64(&mut rng);
        test_gel[i] = 140.0 + 4.0 * next_normal_f64(&mut rng);
        cy2_ref[i] = 110.0 + 4.0 * next_normal_f64(&mut rng);
        cy2_test[i] = 115.0 + 4.0 * next_normal_f64(&mut rng);
    }

    let add_spot = |img: &mut [f64], x0: f64, y0: f64, sx: f64, sy: f64, amp: f64| {
        let rx = (4.0 * sx) as isize;
        let ry = (4.0 * sy) as isize;
        let ix = x0 as isize;
        let iy = y0 as isize;
        for yy in (iy - ry).max(0)..=(iy + ry).min((height - 1) as isize) {
            let dy = (yy as f64) - y0;
            let ey = -(dy * dy) / (2.0 * sy * sy);
            let row = (yy as usize) * width;
            for xx in (ix - rx).max(0)..=(ix + rx).min((width - 1) as isize) {
                let dx = (xx as f64) - x0;
                img[row + (xx as usize)] += amp * det_exp(-(dx * dx) / (2.0 * sx * sx) + ey);
            }
        }
    };

    for s in &shared {
        let (tx, ty) = warp(s.x, s.y);
        add_spot(&mut ref_gel, s.x, s.y, s.sx, s.sy, s.ref_amp);
        add_spot(&mut test_gel, tx, ty, s.sx, s.sy, s.ref_amp * s.true_fc);
        // Cross-gel DIGE with spatial gain distortion on test gel affecting BOTH Cy5 & Cy2 identically!
        let test_gel_gain = 1.45 * (1.0 + 0.20 * (tx / (width as f64)));
        add_spot(&mut cy2_ref, s.x, s.y, s.sx, s.sy, s.cy2_amp);
        add_spot(&mut cy2_test, tx, ty, s.sx, s.sy, s.cy2_amp * test_gel_gain);
    }

    // Add 2 unique spots in ref only and 2 unique spots in test only
    add_spot(&mut ref_gel, 14.0, 224.0, 2.5, 2.5, 2400.0);
    add_spot(&mut ref_gel, 244.0, 224.0, 2.5, 2.5, 2100.0);
    add_spot(&mut test_gel, 242.0, 14.0, 2.5, 2.5, 2300.0);
    add_spot(&mut test_gel, 16.0, 16.0, 2.5, 2.5, 2000.0);

    // --- 2A: Standard 2D-PAGE (without Cy2) ---
    let params = DigeParams {
        sigma_min: 1.5,
        sigma_max: 5.0,
        num_scales: 6,
        min_snr: 5.0,
        nms_radius_px: 4,
        max_match_dist_px: 10.0,
        alignment_mode: DigeAlignmentMode::AutoAffine,
        fold_change_threshold: 1.5,
        polarity: PolarityMode::LightOnDark,
    };
    let res =
        analyze_2d_page_dige(&ref_gel, &test_gel, width, height, None, None, &params).unwrap();
    assert_eq!(res.summary.ref_spot_count, 27);
    assert_eq!(res.summary.test_spot_count, 27);

    // Verify F1 >= 0.98 and fold-change error < 3%
    let mut tp = 0usize;
    let mut max_fc_err_pct = 0.0_f64;
    for m in &res.matched_spots {
        if let Some(gt) = shared
            .iter()
            .find(|s| det_fabs(s.x - m.ref_xy[0]) < 1.5 && det_fabs(s.y - m.ref_xy[1]) < 1.5)
        {
            let (tx_gt, ty_gt) = warp(gt.x, gt.y);
            if det_fabs(tx_gt - m.test_xy[0]) < 1.5 && det_fabs(ty_gt - m.test_xy[1]) < 1.5 {
                tp += 1;
                let err_pct = 100.0 * det_fabs(m.fold_change - gt.true_fc) / gt.true_fc;
                if err_pct > max_fc_err_pct {
                    max_fc_err_pct = err_pct;
                }
            }
        }
    }
    let precision = (tp as f64) / (res.matched_spots.len() as f64);
    let recall = (tp as f64) / (shared.len() as f64);
    let f1 = 2.0 * precision * recall / (precision + recall);
    assert!(
        f1 >= 0.98,
        "2D-PAGE F1={f1:.4} < 0.98 (tp={tp}, matched={}, gt={})",
        res.matched_spots.len(),
        shared.len()
    );
    assert!(
        max_fc_err_pct < 3.0,
        "2D-PAGE max fold-change error {max_fc_err_pct:.3}% >= 3%"
    );
    assert_eq!(res.unmatched_ref_spots.len(), 2);
    assert_eq!(res.unmatched_test_spots.len(), 2);
    assert!(det_fabs(res.alignment.rotation_deg - 1.3) < 0.25);
    assert!(res.alignment.rms_residual_px < 0.35);

    // --- 2B: Cross-gel DIGE with Cy2 internal standard cancelling spatial gain distortion ---
    let mut test_gel_distorted = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let gain = 1.45 * (1.0 + 0.20 * ((x as f64) / (width as f64)));
            test_gel_distorted[idx] = 140.0 + (test_gel[idx] - 140.0) * gain;
        }
    }
    let res_dige = analyze_2d_page_dige(
        &ref_gel,
        &test_gel_distorted,
        width,
        height,
        Some(&cy2_ref),
        Some(&cy2_test),
        &params,
    )
    .unwrap();
    assert!(res_dige.summary.cy2_normalized);
    let mut max_dige_err = 0.0_f64;
    let mut dige_tp = 0usize;
    for m in &res_dige.matched_spots {
        if let Some(gt) = shared
            .iter()
            .find(|s| det_fabs(s.x - m.ref_xy[0]) < 1.5 && det_fabs(s.y - m.ref_xy[1]) < 1.5)
        {
            dige_tp += 1;
            let err_pct = 100.0 * det_fabs(m.fold_change - gt.true_fc) / gt.true_fc;
            if err_pct > max_dige_err {
                max_dige_err = err_pct;
            }
        }
    }
    assert_eq!(dige_tp, shared.len());
    assert!(
        max_dige_err < 3.0,
        "DIGE Cy2-normalized max fold-change err {max_dige_err:.3}% >= 3%"
    );
}

// ===========================================================================
// 3. Cytokine / Proteome Array Profiler on 3° Tilted Membrane Tests
// ===========================================================================

#[test]
fn cytokine_array_3deg_tilted_membrane_recovers_fc_and_low_duplicate_cv() {
    let width = 340usize;
    let height = 240usize;
    let rows = 8usize;
    let cols = 12usize;
    let pitch_x = 22.0_f64;
    let pitch_y = 22.0_f64;
    let spot_r = 5.5_f64;
    let spot_sigma = 2.0_f64;

    // 3 corner positive references (standard R&D Proteome Profiler layout) + bottom-right negative control
    let pos_refs = vec![[0, 0], [0, 1], [0, 10], [0, 11], [7, 0], [7, 1]];
    let neg_refs = vec![[7, 10], [7, 11]];

    // Build ground-truth normalized abundances for all 48 horizontal duplicate pairs
    // (row, pair_idx 0..6) -> (ctrl_level, treat_level)
    let mut gt_ctrl = vec![vec![0.0_f64; cols / 2]; rows];
    let mut gt_treat = vec![vec![0.0_f64; cols / 2]; rows];
    let mut labels = BTreeMap::new();

    // Positive refs = 1.0 on both membranes; negative refs = 0.0
    gt_ctrl[0][0] = 1.0;
    gt_treat[0][0] = 1.0;
    gt_ctrl[0][5] = 1.0;
    gt_treat[0][5] = 1.0;
    gt_ctrl[7][0] = 1.0;
    gt_treat[7][0] = 1.0;

    // Named target cytokines with exact ground-truth fold changes
    let targets: &[(usize, usize, &str, f64, f64)] = &[
        (1, 1, "IL-6", 0.25, 1.00),      // 4.0x up
        (2, 2, "TNF-alpha", 0.30, 0.75), // 2.5x up
        (3, 3, "CCL2", 0.50, 0.50),      // 1.0x unchanged
        (4, 2, "IL-10", 0.60, 0.24),     // 0.4x down
        (5, 4, "CXCL10", 0.80, 0.20),    // 0.25x down
        (6, 1, "IFN-gamma", 0.40, 0.64), // 1.6x up
    ];
    for &(r, p, name, ctrl_v, treat_v) in targets {
        gt_ctrl[r][p] = ctrl_v;
        gt_treat[r][p] = treat_v;
        labels.insert(format!("{r},{}", 2 * p), name.to_string());
    }
    // Populate additional moderate analytes across the grid
    for r in 1..(rows - 1) {
        for p in 0..(cols / 2) {
            if gt_ctrl[r][p] == 0.0 && (r + p) % 2 == 0 {
                gt_ctrl[r][p] = 0.35;
                gt_treat[r][p] = 0.35;
            }
        }
    }

    let render_membrane = |levels: &[Vec<f64>], tilt_deg: f64, exposure_scale: f64, seed: u64| {
        let mut rng = deterministic_rng(seed);
        let mut img = vec![0.0_f64; width * height];
        for y in 0..height {
            for x in 0..width {
                img[y * width + x] =
                    150.0 + 0.25 * (x as f64) + 0.30 * (y as f64) + 1.5 * next_normal_f64(&mut rng);
            }
        }
        let th = tilt_deg * PI / 180.0;
        let ct = det_cos(th);
        let st = det_sin(th);
        let center_x = 170.0_f64;
        let center_y = 120.0_f64;
        let c_mid = 0.5 * ((cols - 1) as f64);
        let r_mid = 0.5 * ((rows - 1) as f64);

        for (r, row_levels) in levels.iter().enumerate().take(rows) {
            for c in 0..cols {
                let lvl = row_levels[c / 2];
                if lvl <= 0.0 {
                    continue;
                }
                let ux = ((c as f64) - c_mid) * pitch_x;
                let vy = ((r as f64) - r_mid) * pitch_y;
                let sx = center_x + ux * ct - vy * st;
                let sy = center_y + ux * st + vy * ct;
                let amp = 4000.0 * exposure_scale * lvl;

                let rad = 10isize;
                let ix = sx as isize;
                let iy = sy as isize;
                for yy in (iy - rad).max(0)..=(iy + rad).min((height - 1) as isize) {
                    let dy = (yy as f64) - sy;
                    let row = (yy as usize) * width;
                    for xx in (ix - rad).max(0)..=(ix + rad).min((width - 1) as isize) {
                        let dx = (xx as f64) - sx;
                        img[row + (xx as usize)] +=
                            amp * det_exp(-(dx * dx + dy * dy) / (2.0 * spot_sigma * spot_sigma));
                    }
                }
            }
        }
        img
    };

    // Treated membrane tilted by +3.0 deg; Control membrane tilted by -2.0 deg with 1.35x exposure!
    let treat_img = render_membrane(&gt_treat, 3.0, 1.00, 20260303);
    let ctrl_img = render_membrane(&gt_ctrl, -2.0, 1.35, 20260304);

    let params = CytokineArrayParams {
        rows,
        cols,
        spot_radius_px: spot_r,
        bg_ring_inner_pad_px: 1.5,
        bg_ring_outer_pad_px: 4.0,
        duplicate_axis: DuplicateAxis::Horizontal,
        corners: None, // Auto-detect tilted corners!
        control_corners: None,
        positive_ref_spots: pos_refs,
        negative_ref_spots: neg_refs,
        analyte_labels: labels,
        polarity: PolarityMode::LightOnDark,
    };

    let res = analyze_cytokine_array(&treat_img, width, height, Some(&ctrl_img), &params).unwrap();
    assert!(res.grid_auto_detected);
    assert!(
        det_fabs(res.estimated_tilt_deg - 3.0) < 0.15,
        "tilt recovery error: got {:.4} deg (expected 3.0 deg)",
        res.estimated_tilt_deg
    );
    assert_eq!(res.spots.len(), rows * cols);
    assert_eq!(res.analytes.len(), rows * (cols / 2));

    // Verify < 2% fold-change error & < 2% duplicate CV across all 6 target cytokines
    let mut max_cyto_fc_err = 0.0_f64;
    let mut max_cyto_cv = 0.0_f64;
    for &(_, _, name, ctrl_v, treat_v) in targets {
        let true_fc = treat_v / ctrl_v;
        let a = res
            .analytes
            .iter()
            .find(|a| a.label == name)
            .unwrap_or_else(|| panic!("missing analyte {name}"));
        let fc = a.fold_change.expect("expected fold_change");
        let fc_err_pct = 100.0 * det_fabs(fc - true_fc) / true_fc;
        if fc_err_pct > max_cyto_fc_err {
            max_cyto_fc_err = fc_err_pct;
        }
        if a.cv_pct > max_cyto_cv {
            max_cyto_cv = a.cv_pct;
        }
        assert!(
            fc_err_pct < 2.0,
            "{name} fold-change err {fc_err_pct:.3}% >= 2% (got {fc:.4}, true {true_fc:.4})"
        );
        assert!(a.cv_pct < 2.0, "{name} duplicate CV {:.3}% >= 2%", a.cv_pct);
    }
    assert!(max_cyto_fc_err < 2.0);
    assert!(max_cyto_cv < 2.0);
    assert!(res.median_duplicate_cv_pct < 2.0);

    // Top 2 ranked by |log2 FC| must be IL-6 (4.0x, |log2|=2) and CXCL10 (0.25x, |log2|=2)
    assert!(res.rankings.len() >= 6);
    let top2: Vec<&str> = res.rankings[0..2]
        .iter()
        .map(|r| r.label.as_str())
        .collect();
    assert!(top2.contains(&"IL-6") && top2.contains(&"CXCL10"));

    // Also test explicit corners + vertical duplicates
    let explicit_params = CytokineArrayParams {
        rows: 4,
        cols: 4,
        spot_radius_px: 5.0,
        duplicate_axis: DuplicateAxis::Vertical,
        corners: Some(CytokineGridCorners {
            top_left: [30.0, 30.0],
            top_right: [90.0, 33.0],
            bottom_left: [27.0, 90.0],
            bottom_right: Some([87.0, 93.0]),
        }),
        ..CytokineArrayParams::default()
    };
    let blank = vec![50.0_f64; 128 * 128];
    let res_v = analyze_cytokine_array(&blank, 128, 128, None, &explicit_params).unwrap();
    assert!(!res_v.grid_auto_detected);
    assert_eq!(res_v.analytes.len(), 8);
}

// ===========================================================================
// 4. TLC Plate Quantifier Analytical Recovery Tests
// ===========================================================================

#[test]
fn tlc_plate_recovers_origin_front_rf_and_relative_area() {
    let width = 220usize;
    let height = 240usize;
    let true_y_front = 24.0_f64;
    let true_y_origin = 214.0_f64;
    let span = true_y_origin - true_y_front; // 190.0 px

    // UV-254 dark spots on bright plate with gentle background gradient & drawn origin/front lines
    let mut rng = deterministic_rng(20260305);
    let mut plate = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let bg = 225.0 - 0.04 * (x as f64) - 0.06 * (y as f64);
            plate[y * width + x] = bg + 0.6 * next_normal_f64(&mut rng);
        }
    }

    // Draw thin horizontal pencil origin line & solvent front line across full plate
    for x in 0..width {
        plate[(true_y_front as usize) * width + x] -= 45.0;
        plate[(true_y_origin as usize) * width + x] -= 48.0;
    }

    // 3 lanes with known exact Rf values and exact % relative areas
    // Note: 2D Gaussian spot volume proportional to amp * sigma_x * sigma_y
    let lane_centers = [45.0_f64, 110.0, 175.0];
    let lane_specs: [&[(f64, f64, f64)]; 3] = [
        // (true_rf, true_rel_area_pct, sigma_y)
        &[(0.18, 20.0, 3.2), (0.48, 50.0, 3.8), (0.78, 30.0, 3.4)],
        &[(0.25, 35.0, 3.5), (0.68, 65.0, 4.0)],
        &[
            (0.15, 15.0, 2.8),
            (0.38, 35.0, 3.2),
            (0.60, 25.0, 3.0),
            (0.84, 25.0, 3.1),
        ],
    ];
    let sigma_x = 5.0_f64;

    for (li, &cx) in lane_centers.iter().enumerate() {
        for &(rf, rel_pct, sy) in lane_specs[li] {
            let cy = true_y_origin - rf * span;
            // Choose amplitude so integrated 2D area = amp * 2*pi*sigma_x*sy is proportional to rel_pct
            let amp = (rel_pct * 8.5) / sy;
            for y in 0..height {
                let dy = (y as f64) - cy;
                let gy = det_exp(-(dy * dy) / (2.0 * sy * sy));
                let row = y * width;
                for x in 0..width {
                    let dx = (x as f64) - cx;
                    plate[row + x] -= amp * det_exp(-(dx * dx) / (2.0 * sigma_x * sigma_x)) * gy;
                }
            }
        }
    }

    let params = TlcParams {
        y_origin: None,
        y_front: None,
        expected_lanes: Some(3),
        polarity: PolarityMode::Auto,
        min_snr: 3.5,
        ..TlcParams::default()
    };
    let res = analyze_tlc_plate(&plate, width, height, &params).unwrap();
    assert!(res.light_background);
    assert!(res.origin_auto_detected);
    assert!(res.front_auto_detected);
    assert!(
        det_fabs(res.y_origin - true_y_origin) < 0.6,
        "y_origin err: got {}, true {true_y_origin}",
        res.y_origin
    );
    assert!(
        det_fabs(res.y_front - true_y_front) < 0.6,
        "y_front err: got {}, true {true_y_front}",
        res.y_front
    );
    assert_eq!(res.lanes.len(), 3);

    let mut max_rf_err = 0.0_f64;
    let mut max_area_err_pct = 0.0_f64;
    for (li, spec) in lane_specs.iter().enumerate() {
        let lane = &res.lanes[li];
        assert_eq!(
            lane.spots.len(),
            spec.len(),
            "lane {} spot count mismatch (got {}, expected {})",
            li + 1,
            lane.spots.len(),
            spec.len()
        );
        let area_pct_sum: f64 = lane.spots.iter().map(|s| s.relative_area_pct).sum();
        assert!(det_fabs(area_pct_sum - 100.0) < 1e-6);

        for (si, &(true_rf, true_pct, _)) in spec.iter().enumerate() {
            let sp = &lane.spots[si];
            let rf_err = det_fabs(sp.rf - true_rf);
            let rel_err_pct = 100.0 * det_fabs(sp.relative_area_pct - true_pct) / true_pct;
            if rf_err > max_rf_err {
                max_rf_err = rf_err;
            }
            if rel_err_pct > max_area_err_pct {
                max_area_err_pct = rel_err_pct;
            }
            assert!(
                rf_err < 0.01,
                "lane {} spot {} Rf err {rf_err:.4} >= 0.01 (got {:.4}, true {true_rf:.4})",
                li + 1,
                si + 1,
                sp.rf
            );
            assert!(
                rel_err_pct < 3.0,
                "lane {} spot {} relative area err {rel_err_pct:.2}% >= 3% (got {:.2}%, true {true_pct:.2}%)",
                li + 1,
                si + 1,
                sp.relative_area_pct
            );
        }
    }
    assert!(max_rf_err < 0.01);
    assert!(max_area_err_pct < 3.0);
}

// ===========================================================================
// 5. Degenerate / NaN / Inf / Error Safety Tests
// ===========================================================================

#[test]
fn all_four_molbio_engines_are_nan_and_degenerate_safe() {
    let w = 48usize;
    let h = 48usize;
    let n = w * h;
    let zeros = vec![0.0_f64; n];
    let mut dirty = vec![10.0_f64; n];
    dirty[0] = f64::NAN;
    dirty[1] = f64::INFINITY;
    dirty[2] = f64::NEG_INFINITY;
    let all_nan = vec![f64::NAN; n];

    // EMSA
    let emsa_p = EmsaParams {
        concentrations_nm: vec![0.0, 1.0, 10.0, 100.0],
        ..EmsaParams::default()
    };
    for img in [&zeros, &dirty, &all_nan] {
        let r = analyze_emsa(img, w, h, &emsa_p).unwrap();
        assert_all_finite(
            &[
                r.fit.kd,
                r.fit.hill_n,
                r.fit.b_min,
                r.fit.b_max,
                r.fit.r_squared,
                r.fit.rmse,
            ],
            "emsa_degenerate_fit",
        );
        for l in &r.lanes {
            assert_all_finite(
                &[
                    l.bound_signal,
                    l.unbound_signal,
                    l.bound_fraction,
                    l.residual,
                ],
                "emsa_degenerate_lane",
            );
        }
    }
    assert!(analyze_emsa(&zeros, 0, h, &emsa_p).is_err());
    assert!(analyze_emsa(
        &zeros,
        w,
        h,
        &EmsaParams {
            concentrations_nm: vec![0.0, f64::NAN],
            ..EmsaParams::default()
        }
    )
    .is_err());

    // 2D-PAGE / DIGE
    let dige_p = DigeParams::default();
    for img in [&zeros, &dirty, &all_nan] {
        let r = analyze_2d_page_dige(img, img, w, h, None, None, &dige_p).unwrap();
        assert_eq!(r.matched_spots.len(), 0);
        assert_all_finite(
            &[
                r.alignment.translation_dx,
                r.alignment.translation_dy,
                r.alignment.rms_residual_px,
                r.summary.match_rate,
            ],
            "dige_degenerate",
        );
    }
    assert!(analyze_2d_page_dige(&zeros[..10], &zeros, w, h, None, None, &dige_p).is_err());

    // Cytokine array
    let cyto_p = CytokineArrayParams {
        rows: 4,
        cols: 4,
        spot_radius_px: 3.0,
        ..CytokineArrayParams::default()
    };
    for img in [&zeros, &dirty, &all_nan] {
        let r = analyze_cytokine_array(img, w, h, Some(img), &cyto_p).unwrap();
        assert_all_finite(
            &[
                r.positive_ref_mean,
                r.negative_ref_mean,
                r.median_duplicate_cv_pct,
            ],
            "cyto_degenerate",
        );
        for a in &r.analytes {
            assert_all_finite(
                &[a.mean_net_signal, a.cv_pct, a.normalized_signal],
                "cyto_a",
            );
        }
    }
    assert!(analyze_cytokine_array(
        &zeros,
        w,
        h,
        None,
        &CytokineArrayParams {
            rows: 0,
            cols: 4,
            spot_radius_px: 3.0,
            ..CytokineArrayParams::default()
        }
    )
    .is_err());

    // TLC
    let tlc_p = TlcParams::default();
    for img in [&zeros, &dirty, &all_nan] {
        let r = analyze_tlc_plate(img, w, h, &tlc_p).unwrap();
        assert_all_finite(
            &[r.y_origin, r.y_front, r.migration_span_px],
            "tlc_degenerate",
        );
        assert_eq!(r.total_spots, 0);
    }
    assert!(analyze_tlc_plate(
        &zeros,
        w,
        h,
        &TlcParams {
            y_origin: Some(10.0),
            y_front: Some(30.0),
            ..TlcParams::default()
        }
    )
    .is_err());
}

// ===========================================================================
// 6. Deterministic Native <-> WASM 0-Bit Golden SHA-256 Parity Fixtures
// ===========================================================================

/// Purely algebraic bump `(1 - r^2 / R^2)^2` (uses ONLY +,-,*,/ -> 0-bit identical in Rust and JS!).
fn algebraic_bump(dx: f64, dy: f64, rx: f64, ry: f64) -> f64 {
    let q = (dx * dx) / (rx * rx) + (dy * dy) / (ry * ry);
    if q >= 1.0 {
        0.0
    } else {
        let t = 1.0 - q;
        t * t
    }
}

#[test]
fn molbio_golden_native_wasm_parity_hashes() {
    // 1. EMSA algebraic golden phantom (120 x 80, 6 lanes)
    let (ew, eh) = (120usize, 80usize);
    let econcs = [0.0, 2.0, 8.0, 20.0, 60.0, 250.0];
    let mut eimg = vec![100.0_f64; ew * eh];
    for (i, &c) in econcs.iter().enumerate() {
        let cx = 14.0 + (i as f64) * 18.0;
        let fb = c / (15.0 + c);
        for y in 0..eh {
            for x in 0..ew {
                let b = algebraic_bump((x as f64) - cx, (y as f64) - 24.0, 6.0, 6.0);
                let u = algebraic_bump((x as f64) - cx, (y as f64) - 58.0, 6.0, 6.0);
                eimg[y * ew + x] += 2000.0 * (fb * b + (1.0 - fb) * u);
            }
        }
    }
    let emsa_res = analyze_emsa(
        &eimg,
        ew,
        eh,
        &EmsaParams {
            concentrations_nm: econcs.to_vec(),
            polarity: PolarityMode::LightOnDark,
            constrain_bounds: true,
            ..EmsaParams::default()
        },
    )
    .unwrap();
    assert!(det_fabs(emsa_res.fit.kd - 15.0) / 15.0 < 0.03);

    // 2. 2D-PAGE algebraic golden phantom (96 x 96, 6 spots shifted by (+4, -3))
    let (dw, dh) = (96usize, 96usize);
    let mut dref = vec![50.0_f64; dw * dh];
    let mut dtest = vec![50.0_f64; dw * dh];
    let dspots = [
        (20.0, 22.0, 1000.0, 1.0),
        (52.0, 20.0, 1200.0, 2.0),
        (76.0, 28.0, 900.0, 0.5),
        (24.0, 62.0, 1500.0, 1.0),
        (56.0, 66.0, 1100.0, 3.0),
        (74.0, 72.0, 1300.0, 0.4),
    ];
    for &(sx, sy, amp, fc) in &dspots {
        for y in 0..dh {
            for x in 0..dw {
                dref[y * dw + x] +=
                    amp * algebraic_bump((x as f64) - sx, (y as f64) - sy, 6.0, 6.0);
                dtest[y * dw + x] += (amp * fc)
                    * algebraic_bump((x as f64) - (sx + 4.0), (y as f64) - (sy - 3.0), 6.0, 6.0);
            }
        }
    }
    let dige_res = analyze_2d_page_dige(
        &dref,
        &dtest,
        dw,
        dh,
        None,
        None,
        &DigeParams {
            polarity: PolarityMode::LightOnDark,
            sigma_min: 1.5,
            sigma_max: 4.0,
            num_scales: 4,
            min_snr: 4.0,
            nms_radius_px: 4,
            max_match_dist_px: 10.0,
            alignment_mode: DigeAlignmentMode::AutoAffine,
            fold_change_threshold: 1.5,
        },
    )
    .unwrap();
    assert_eq!(dige_res.matched_spots.len(), 6);

    // 3. Cytokine array algebraic golden phantom (120 x 96, 4x4 grid with explicit slight tilt)
    let (cw, ch) = (120usize, 96usize);
    let mut c_treat = vec![40.0_f64; cw * ch];
    let mut c_ctrl = vec![40.0_f64; cw * ch];
    let corners = CytokineGridCorners {
        top_left: [24.0, 20.0],
        top_right: [96.0, 24.0],
        bottom_left: [21.0, 74.0],
        bottom_right: Some([93.0, 78.0]),
    };
    let c_lvls_ctrl = [[1.0, 1.0], [0.4, 0.5], [0.6, 0.25], [1.0, 0.0]];
    let c_lvls_treat = [[1.0, 1.0], [1.2, 0.5], [0.3, 0.75], [1.0, 0.0]];
    for r in 0..4usize {
        for c in 0..4usize {
            let u = (c as f64) / 3.0;
            let v = (r as f64) / 3.0;
            let cx = 24.0 + u * 72.0 - v * 3.0;
            let cy = 20.0 + u * 4.0 + v * 54.0;
            let lc = c_lvls_ctrl[r][c / 2];
            let lt = c_lvls_treat[r][c / 2];
            for y in 0..ch {
                for x in 0..cw {
                    let b = algebraic_bump((x as f64) - cx, (y as f64) - cy, 5.5, 5.5);
                    c_ctrl[y * cw + x] += 1000.0 * lc * b;
                    c_treat[y * cw + x] += 1000.0 * lt * b;
                }
            }
        }
    }
    let cyto_res = analyze_cytokine_array(
        &c_treat,
        cw,
        ch,
        Some(&c_ctrl),
        &CytokineArrayParams {
            rows: 4,
            cols: 4,
            spot_radius_px: 5.5,
            duplicate_axis: DuplicateAxis::Horizontal,
            corners: Some(corners),
            positive_ref_spots: vec![[0, 0], [0, 1], [3, 0], [3, 1]],
            negative_ref_spots: vec![[3, 2], [3, 3]],
            polarity: PolarityMode::LightOnDark,
            ..CytokineArrayParams::default()
        },
    )
    .unwrap();
    assert_eq!(cyto_res.analytes.len(), 8);

    // 4. TLC algebraic golden phantom (80 x 120, 2 lanes, explicit y_origin=108, y_front=12)
    let (tw, th) = (80usize, 120usize);
    let mut timg = vec![200.0_f64; tw * th];
    let t_spots = [
        (24.0, 108.0 - 0.25 * 96.0, 60.0),
        (24.0, 108.0 - 0.75 * 96.0, 90.0),
        (56.0, 108.0 - 0.50 * 96.0, 80.0),
    ];
    for &(sx, sy, amp) in &t_spots {
        for y in 0..th {
            for x in 0..tw {
                timg[y * tw + x] -=
                    amp * algebraic_bump((x as f64) - sx, (y as f64) - sy, 6.0, 6.0);
            }
        }
    }
    let tlc_res = analyze_tlc_plate(
        &timg,
        tw,
        th,
        &TlcParams {
            y_origin: Some(108.0),
            y_front: Some(12.0),
            expected_lanes: Some(2),
            polarity: PolarityMode::DarkOnLight,
            ..TlcParams::default()
        },
    )
    .unwrap();
    assert_eq!(tlc_res.total_spots, 3);

    assert_eq!(
        emsa_res.result_sha256,
        "d9559d4526436ccf2a8e6eaecd01a54c1bcf82a2ad556f4614df75f577375de9"
    );
    assert_eq!(
        dige_res.result_sha256,
        "106a94bf82a7b0b7952bef878570318dceee691537aeb124c6c361c366f22b78"
    );
    assert_eq!(
        cyto_res.result_sha256,
        "263bb5658bde3acd0f8fc088499d7920fcc7fe67d8b3f01bd4f856b6afb0c0a4"
    );
    assert_eq!(
        tlc_res.result_sha256,
        "46d0539125efb392d0a58deeadade53ab2f233619e72ea1d9869bdc416e2c4e0"
    );

    // Replay invariance check
    let emsa_res2 = analyze_emsa(
        &eimg,
        ew,
        eh,
        &EmsaParams {
            concentrations_nm: econcs.to_vec(),
            polarity: PolarityMode::LightOnDark,
            constrain_bounds: true,
            ..EmsaParams::default()
        },
    )
    .unwrap();
    assert_eq!(emsa_res.result_sha256, emsa_res2.result_sha256);
}
