use pixelogy_engine::cellbio::{
    analyze_comet_assay, analyze_fish_dots, analyze_frap, analyze_frap_stack, analyze_frap_traces,
    rnascope_score_bin, CometAssayParams, CometTailDirection, FishDotsParams, FrapInput,
    FrapModelKind, FrapParams, RUO_NOTICE,
};
use pixelogy_engine::math::{
    det_exp, det_fabs, det_hypot, det_round, deterministic_rng, next_normal_f64, LN_2,
};

fn quant1024(v: f64) -> f64 {
    det_round(v * 1024.0) / 1024.0
}

fn add_gaussian_spot_f32(
    buf: &mut [f32],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    amp: f64,
    sigma: f64,
) {
    let r = (sigma * 4.5).ceil() as isize;
    let x0 = ((cx.floor() as isize) - r).clamp(0, (width - 1) as isize) as usize;
    let x1 = ((cx.ceil() as isize) + r).clamp(0, (width - 1) as isize) as usize;
    let y0 = ((cy.floor() as isize) - r).clamp(0, (height - 1) as isize) as usize;
    let y1 = ((cy.ceil() as isize) + r).clamp(0, (height - 1) as isize) as usize;
    let inv2s2 = 0.5 / (sigma * sigma);
    for y in y0..=y1 {
        let dy = (y as f64) - cy;
        for x in x0..=x1 {
            let dx = (x as f64) - cx;
            let val = amp * det_exp(-(dx * dx + dy * dy) * inv2s2);
            buf[y * width + x] += val as f32;
        }
    }
}

fn paint_disk_label(
    mask: &mut [u32],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    label: u32,
) {
    let r2 = radius * radius;
    for y in 0..height {
        let dy = (y as f64) - cy;
        for x in 0..width {
            let dx = (x as f64) - cx;
            if dx * dx + dy * dy <= r2 {
                mask[y * width + x] = label;
            }
        }
    }
}

fn place_grid_dots(cx: f64, cy: f64, count: usize, spacing: f64) -> Vec<(f64, f64)> {
    if count == 0 {
        return Vec::new();
    }
    let cols = if count <= 4 {
        2
    } else if count <= 9 {
        3
    } else if count <= 16 {
        4
    } else {
        5
    };
    let rows = count.div_ceil(cols);
    let mut coords = Vec::with_capacity(count);
    for i in 0..count {
        let r = i / cols;
        let c = i % cols;
        let ox = ((c as f64) - 0.5 * ((cols - 1) as f64)) * spacing;
        let oy = ((r as f64) - 0.5 * ((rows - 1) as f64)) * spacing;
        coords.push((cx + ox + 0.13, cy + oy - 0.17));
    }
    coords
}

// ---------------------------------------------------------------------------
// 1. RNAscope / smFISH 0–4 Score Bins & H-Score Exactness
// ---------------------------------------------------------------------------

#[test]
fn fish_rnascope_bins_and_h_score_100_percent_exact() {
    assert_eq!(rnascope_score_bin(0), 0);
    assert_eq!(rnascope_score_bin(1), 1);
    assert_eq!(rnascope_score_bin(3), 1);
    assert_eq!(rnascope_score_bin(4), 2);
    assert_eq!(rnascope_score_bin(9), 2);
    assert_eq!(rnascope_score_bin(10), 3);
    assert_eq!(rnascope_score_bin(15), 3);
    assert_eq!(rnascope_score_bin(16), 4);
    assert_eq!(rnascope_score_bin(42), 4);

    // 10 cells spanning all 5 RNAscope bins (2 cells per bin => exact H-score = 200.0)
    let width = 320usize;
    let height = 160usize;
    let mut mask = vec![0u32; width * height];
    let mut probe = vec![15.0_f32; width * height];

    // Add deterministic Gaussian background noise (sigma = 2.0)
    let mut rng = deterministic_rng(20260301);
    for v in &mut probe {
        *v += (2.0 * next_normal_f64(&mut rng)) as f32;
    }

    let expected_counts: [usize; 10] = [0, 0, 1, 3, 4, 9, 10, 15, 16, 20];
    let expected_bins: [u8; 10] = [0, 0, 1, 1, 2, 2, 3, 3, 4, 4];
    let mut true_dots_in_cells = Vec::new();

    for (idx, &dot_cnt) in expected_counts.iter().enumerate() {
        let cell_id = (idx + 1) as u32;
        let col = idx % 5;
        let row = idx / 5;
        let cx = 32.0 + (col as f64) * 64.0;
        let cy = 40.0 + (row as f64) * 80.0;
        paint_disk_label(&mut mask, width, height, cx, cy, 24.0, cell_id);
        let coords = place_grid_dots(cx, cy, dot_cnt, 6.2);
        for (dx, dy) in coords {
            add_gaussian_spot_f32(&mut probe, width, height, dx, dy, 280.0, 1.15);
            true_dots_in_cells.push((cell_id, dx, dy));
        }
    }

    // Add 2 extra dots strictly outside any cell to verify zero double-counting & unassigned accounting
    add_gaussian_spot_f32(&mut probe, width, height, 6.3, 6.4, 280.0, 1.15);
    add_gaussian_spot_f32(&mut probe, width, height, 312.7, 152.2, 280.0, 1.15);

    let params = FishDotsParams {
        pixel_size_um: 0.12,
        sigma_min_px: 0.8,
        sigma_max_px: 2.2,
        num_scales: 5,
        min_snr: 6.0,
        nms_radius_px: 2,
        ..FishDotsParams::default()
    };

    let report = analyze_fish_dots(&mask, &probe, None, width, height, &params).unwrap();

    assert_eq!(report.ruo_notice, RUO_NOTICE);
    assert_eq!(report.cell_count, 10);
    assert_eq!(report.total_primary_dots_in_cells, 78);
    assert_eq!(report.unassigned_primary_dots, 2);
    assert_eq!(report.primary_puncta.len(), 80);

    // Zero double-counting conservation check
    let sum_cell_dots: usize = report.cells.iter().map(|c| c.primary_dot_count).sum();
    assert_eq!(
        sum_cell_dots + report.unassigned_primary_dots,
        report.primary_puncta.len()
    );

    // 100% exact per-cell count & RNAscope bin assignment
    for (i, cell) in report.cells.iter().enumerate() {
        assert_eq!(cell.cell_id, (i + 1) as u32);
        assert_eq!(
            cell.primary_dot_count, expected_counts[i],
            "cell {} dot count mismatch",
            cell.cell_id
        );
        assert_eq!(
            cell.rnascope_bin, expected_bins[i],
            "cell {} RNAscope bin mismatch",
            cell.cell_id
        );
    }

    assert_eq!(report.rnascope_bin_counts, [2, 2, 2, 2, 2]);
    for &pct in &report.rnascope_bin_percentages {
        assert!(det_fabs(pct - 20.0) < 1e-12);
    }
    // Exact H-score = 0*20 + 1*20 + 2*20 + 3*20 + 4*20 = 200.0
    assert!(det_fabs(report.rnascope_h_score - 200.0) < 1e-12);

    // Verify sub-pixel centroid precision (< 0.15 px error across all 78 in-cell dots)
    let mut max_centroid_err = 0.0_f64;
    for &(cid, tx, ty) in &true_dots_in_cells {
        let best_err = report
            .primary_puncta
            .iter()
            .filter(|p| p.cell_id == cid)
            .map(|p| det_hypot(p.x - tx, p.y - ty))
            .fold(f64::INFINITY, f64::min);
        if best_err > max_centroid_err {
            max_centroid_err = best_err;
        }
    }
    assert!(
        max_centroid_err < 0.15,
        "FISH sub-pixel centroid error {max_centroid_err:.4} px exceeded 0.15 px"
    );
}

// ---------------------------------------------------------------------------
// 2. Dual-Probe DNA-FISH: HER2/CEP17 Ratio, Amplification/Polysomy & Break-Apart
// ---------------------------------------------------------------------------

#[test]
fn fish_dual_probe_her2_cep17_and_break_apart_accuracy_with_ruo() {
    // Part A: HER2/CEP17 Amplified Cohort (6 cells: 8 HER2, 2 CEP17 => ratio = 4.0)
    let width = 240usize;
    let height = 160usize;
    let mut mask = vec![0u32; width * height];
    let mut her2 = vec![10.0_f32; width * height];
    let mut cep17 = vec![10.0_f32; width * height];
    let mut rng = deterministic_rng(9102);
    for i in 0..(width * height) {
        her2[i] += (1.5 * next_normal_f64(&mut rng)) as f32;
        cep17[i] += (1.5 * next_normal_f64(&mut rng)) as f32;
    }

    for idx in 0..6usize {
        let cid = (idx + 1) as u32;
        let cx = 40.0 + ((idx % 3) as f64) * 80.0;
        let cy = 42.0 + ((idx / 3) as f64) * 76.0;
        paint_disk_label(&mut mask, width, height, cx, cy, 24.0, cid);
        for (x, y) in place_grid_dots(cx, cy, 8, 6.5) {
            add_gaussian_spot_f32(&mut her2, width, height, x, y, 260.0, 1.1);
        }
        for (x, y) in place_grid_dots(cx, cy, 2, 10.0) {
            add_gaussian_spot_f32(&mut cep17, width, height, x, y, 260.0, 1.1);
        }
    }

    let params = FishDotsParams {
        pixel_size_um: 0.15,
        min_snr: 6.0,
        ..FishDotsParams::default()
    };
    let amp_rep = analyze_fish_dots(&mask, &her2, Some(&cep17), width, height, &params).unwrap();
    assert!(amp_rep.ruo_notice.contains("Research Use Only"));
    assert!(amp_rep.ruo_notice.contains("Not for Clinical Diagnosis"));
    let dp = amp_rep.dual_probe.as_ref().expect("dual_probe summary");
    assert_eq!(dp.ruo_notice, RUO_NOTICE);

    let total_ratio = dp.her2_cep17_total_ratio.unwrap();
    let per_cell_ratio = dp.her2_cep17_per_cell_mean_ratio.unwrap();
    assert!(
        det_fabs(total_ratio - 4.0) / 4.0 < 0.02,
        "HER2/CEP17 total ratio {total_ratio} deviated >= 2% from 4.0"
    );
    assert!(
        det_fabs(per_cell_ratio - 4.0) / 4.0 < 0.02,
        "HER2/CEP17 per-cell ratio {per_cell_ratio} deviated >= 2% from 4.0"
    );
    assert!(det_fabs(dp.mean_primary_per_cell - 8.0) < 1e-9);
    assert!(det_fabs(dp.mean_secondary_per_cell - 2.0) < 1e-9);
    assert!(dp.amplification_flag);
    assert!(!dp.polysomy_flag);

    // Part B: Polysomy-only Cohort (4 cells: 4 HER2, 4 CEP17 => ratio = 1.0, polysomy = true)
    let mut mask_p = vec![0u32; width * height];
    let mut her2_p = vec![10.0_f32; width * height];
    let mut cep17_p = vec![10.0_f32; width * height];
    for idx in 0..4usize {
        let cid = (idx + 1) as u32;
        let cx = 50.0 + ((idx % 2) as f64) * 120.0;
        let cy = 42.0 + ((idx / 2) as f64) * 76.0;
        paint_disk_label(&mut mask_p, width, height, cx, cy, 24.0, cid);
        for (x, y) in place_grid_dots(cx, cy, 4, 8.0) {
            add_gaussian_spot_f32(&mut her2_p, width, height, x, y, 250.0, 1.1);
            add_gaussian_spot_f32(&mut cep17_p, width, height, x + 0.3, y - 0.2, 250.0, 1.1);
        }
    }
    let poly_rep =
        analyze_fish_dots(&mask_p, &her2_p, Some(&cep17_p), width, height, &params).unwrap();
    let dp_poly = poly_rep.dual_probe.as_ref().unwrap();
    assert!(det_fabs(dp_poly.her2_cep17_total_ratio.unwrap() - 1.0) < 0.02);
    assert!(!dp_poly.amplification_flag);
    assert!(dp_poly.polysomy_flag);

    // Part C: Break-Apart 5'/3' FISH (2 normal cells + 2 rearranged cells => 50% rearranged)
    let mut mask_ba = vec![0u32; width * height];
    let mut p5 = vec![12.0_f32; width * height];
    let mut p3 = vec![12.0_f32; width * height];
    for i in 0..(width * height) {
        p5[i] += (1.2 * next_normal_f64(&mut rng)) as f32;
        p3[i] += (1.2 * next_normal_f64(&mut rng)) as f32;
    }

    // 4 cells with pixel_size_um = 0.2, break_apart_threshold_um = 1.0 (5.0 px)
    let centers = [(50.0, 42.0), (170.0, 42.0), (50.0, 118.0), (170.0, 118.0)];
    for (i, &(cx, cy)) in centers.iter().enumerate() {
        paint_disk_label(&mut mask_ba, width, height, cx, cy, 26.0, (i + 1) as u32);
    }

    // Cell 1 (Normal): 2 fused pairs (0.4 px, 0.5 px)
    add_gaussian_spot_f32(&mut p5, width, height, 41.2, 37.3, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 41.6, 37.3, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p5, width, height, 57.4, 47.6, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 57.7, 48.0, 300.0, 1.15);

    // Cell 2 (Normal): 2 fused pairs (0.3 px, 0.6 px)
    add_gaussian_spot_f32(&mut p5, width, height, 161.1, 38.4, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 161.4, 38.4, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p5, width, height, 178.2, 46.7, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 178.8, 46.7, 300.0, 1.15);

    // Cell 3 (Rearranged): 1 fused pair (0.3 px) + 1 split pair (dx=6.2, dy=4.5 => d = 7.6609 px = 1.5322 um)
    add_gaussian_spot_f32(&mut p5, width, height, 39.5, 112.2, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 39.8, 112.2, 300.0, 1.15);
    let split3_dx = 6.2_f64;
    let split3_dy = 4.5_f64;
    let true_split3_px = det_hypot(split3_dx, split3_dy);
    add_gaussian_spot_f32(&mut p5, width, height, 51.3, 116.4, 300.0, 1.15);
    add_gaussian_spot_f32(
        &mut p3,
        width,
        height,
        51.3 + split3_dx,
        116.4 + split3_dy,
        300.0,
        1.15,
    );

    // Cell 4 (Rearranged): 1 fused pair (0.25 px) + 1 split pair (dx=8.4, dy=-3.7 => d = 9.1788 px = 1.8358 um)
    add_gaussian_spot_f32(&mut p5, width, height, 159.4, 113.1, 300.0, 1.15);
    add_gaussian_spot_f32(&mut p3, width, height, 159.65, 113.1, 300.0, 1.15);
    let split4_dx = 8.4_f64;
    let split4_dy = -3.7_f64;
    let true_split4_px = det_hypot(split4_dx, split4_dy);
    add_gaussian_spot_f32(&mut p5, width, height, 169.2, 124.6, 300.0, 1.15);
    add_gaussian_spot_f32(
        &mut p3,
        width,
        height,
        169.2 + split4_dx,
        124.6 + split4_dy,
        300.0,
        1.15,
    );

    let ba_params = FishDotsParams {
        pixel_size_um: 0.2,
        break_apart_threshold_um: 1.0,
        min_snr: 6.0,
        ..FishDotsParams::default()
    };
    let ba_rep = analyze_fish_dots(&mask_ba, &p5, Some(&p3), width, height, &ba_params).unwrap();
    let dp_ba = ba_rep.dual_probe.as_ref().unwrap();
    assert_eq!(dp_ba.rearranged_cell_count, 2);
    assert_eq!(dp_ba.evaluable_break_apart_cells, 4);
    assert!(det_fabs(dp_ba.rearranged_cell_pct - 50.0) < 1e-12);
    assert!(!ba_rep.cells[0].is_rearranged);
    assert!(!ba_rep.cells[1].is_rearranged);
    assert!(ba_rep.cells[2].is_rearranged);
    assert!(ba_rep.cells[3].is_rearranged);

    let rec_split3_px = ba_rep.cells[2].max_pair_distance_um.unwrap() / 0.2;
    let rec_split4_px = ba_rep.cells[3].max_pair_distance_um.unwrap() / 0.2;
    assert!(
        det_fabs(rec_split3_px - true_split3_px) < 0.5,
        "Cell 3 split distance error: rec={rec_split3_px:.3} px vs true={true_split3_px:.3} px"
    );
    assert!(
        det_fabs(rec_split4_px - true_split4_px) < 0.5,
        "Cell 4 split distance error: rec={rec_split4_px:.3} px vs true={true_split4_px:.3} px"
    );
    assert!(det_fabs(rec_split3_px - true_split3_px) < 0.1);
    assert!(det_fabs(rec_split4_px - true_split4_px) < 0.1);
}

// ---------------------------------------------------------------------------
// 3. Comet Assay: Undamaged vs Damaged Comets, Auto Skewness, Border/Debris Filter
// ---------------------------------------------------------------------------

struct CometGroundTruth {
    tail_dna_pct: f64,
    olive_tail_moment: f64,
}

#[allow(clippy::too_many_arguments)]
fn paint_synthetic_comet(
    img: &mut [f32],
    width: usize,
    height: usize,
    hx: f64,
    hy: f64,
    sigma_h: f64,
    head_flux: f64,
    tail_offset_x: f64, // positive => right, negative => left
    sigma_tx: f64,
    sigma_ty: f64,
    tail_flux: f64,
    pixel_size_um: f64,
) -> CometGroundTruth {
    let mut head_buf = vec![0.0_f64; width * height];
    let mut tail_buf = vec![0.0_f64; width * height];
    let inv2sh2 = 0.5 / (sigma_h * sigma_h);
    let mut h_sum = 0.0_f64;
    for y in 0..height {
        let dy = (y as f64) - hy;
        for x in 0..width {
            let dx = (x as f64) - hx;
            let r2 = dx * dx + dy * dy;
            if r2 <= 25.0 * sigma_h * sigma_h {
                let v = det_exp(-r2 * inv2sh2);
                head_buf[y * width + x] = v;
                h_sum += v;
            }
        }
    }
    let h_scale = if h_sum > 0.0 { head_flux / h_sum } else { 0.0 };

    let dir = if tail_offset_x >= 0.0 { 1.0 } else { -1.0 };
    let tx_center = hx + tail_offset_x;
    let inv2stx2 = 0.5 / (sigma_tx * sigma_tx);
    let inv2sty2 = 0.5 / (sigma_ty * sigma_ty);
    let mut t_sum = 0.0_f64;
    if tail_flux > 0.0 {
        for y in 0..height {
            let dy = (y as f64) - hy;
            for x in 0..width {
                let u = dir * ((x as f64) - hx);
                if u <= 0.0 {
                    continue;
                }
                let dx = (x as f64) - tx_center;
                let e = det_exp(-(dx * dx) * inv2stx2 - (dy * dy) * inv2sty2);
                if e > 1e-12 {
                    tail_buf[y * width + x] = e;
                    t_sum += e;
                }
            }
        }
    }
    let t_scale = if t_sum > 0.0 { tail_flux / t_sum } else { 0.0 };

    let mut exact_h = 0.0_f64;
    let mut exact_t = 0.0_f64;
    let mut exact_tx_num = 0.0_f64;
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let hv = head_buf[idx] * h_scale;
            let tv = tail_buf[idx] * t_scale;
            exact_h += hv;
            exact_t += tv;
            exact_tx_num += tv * (x as f64);
            img[idx] += (hv + tv) as f32;
        }
    }
    let total = exact_h + exact_t;
    let tail_pct = if total > 0.0 {
        100.0 * exact_t / total
    } else {
        0.0
    };
    let x_tail = if exact_t > 0.0 {
        exact_tx_num / exact_t
    } else {
        hx
    };
    let otm = det_fabs(x_tail - hx) * pixel_size_um * (tail_pct / 100.0);
    CometGroundTruth {
        tail_dna_pct: tail_pct,
        olive_tail_moment: otm,
    }
}

#[test]
fn comet_assay_recovers_tail_dna_and_otm_under_3_pct_right_left_and_auto() {
    let width = 260usize;
    let height = 200usize;
    let pixel_size_um = 0.5_f64;

    // Build rightward comet slide with 3 valid comets (0%, 28%, 55% tail DNA) + 1 border + 1 debris
    let mut img_right = vec![20.0_f32; width * height];
    let mut rng = deterministic_rng(7711);
    for v in &mut img_right {
        *v += (1.2 * next_normal_f64(&mut rng)) as f32;
    }

    // Comet 1 (top-left): undamaged (0% tail)
    let gt1 = paint_synthetic_comet(
        &mut img_right,
        width,
        height,
        55.3,
        45.2,
        6.0,
        120_000.0,
        20.0,
        5.0,
        5.0,
        0.0,
        pixel_size_um,
    );
    // Comet 2 (top-right): moderate damage (~28% tail DNA)
    let gt2 = paint_synthetic_comet(
        &mut img_right,
        width,
        height,
        155.4,
        45.6,
        6.0,
        86_400.0,
        24.0,
        5.5,
        5.0,
        33_600.0,
        pixel_size_um,
    );
    // Comet 3 (bottom-left): heavy damage (~55% tail DNA)
    let gt3 = paint_synthetic_comet(
        &mut img_right,
        width,
        height,
        70.2,
        135.4,
        5.5,
        54_000.0,
        29.0,
        6.5,
        5.5,
        66_000.0,
        pixel_size_um,
    );

    // Border-touching comet (must be filtered)
    paint_synthetic_comet(
        &mut img_right,
        width,
        height,
        6.0,
        135.0,
        6.0,
        100_000.0,
        18.0,
        5.0,
        5.0,
        20_000.0,
        pixel_size_um,
    );
    // Tiny bright debris speck (area < min_comet_area_px => must be filtered)
    add_gaussian_spot_f32(&mut img_right, width, height, 210.0, 155.0, 60.0, 0.8);

    let params = CometAssayParams {
        pixel_size_um,
        tail_direction: CometTailDirection::Auto,
        min_comet_area_px: 50,
        ..CometAssayParams::default()
    };

    let rep = analyze_comet_assay(&img_right, width, height, &params).unwrap();
    assert_eq!(rep.resolved_tail_direction, CometTailDirection::Right);
    assert_eq!(rep.comet_count, 3);
    assert_eq!(rep.rejected_border_count, 1);
    assert_eq!(rep.rejected_debris_count, 1);

    // Comets are ordered top-to-bottom, left-to-right: gt1 (55,45), gt2 (155,45), gt3 (70,135)
    let c1 = &rep.comets[0];
    let c2 = &rep.comets[1];
    let c3 = &rep.comets[2];

    // Undamaged comet: < 1.5% tail DNA & tiny OTM
    assert!(
        det_fabs(c1.tail_dna_pct - gt1.tail_dna_pct) < 1.5,
        "undamaged tail_dna_pct={:.3} vs true={:.3}",
        c1.tail_dna_pct,
        gt1.tail_dna_pct
    );
    assert!(c1.olive_tail_moment < 0.2);
    assert!(det_fabs((c1.head_dna_pct + c1.tail_dna_pct) - 100.0) < 1e-9);

    // Moderate damaged comet: < 3% relative error on both % Tail DNA and OTM
    let err2_pct = det_fabs(c2.tail_dna_pct - gt2.tail_dna_pct) / gt2.tail_dna_pct;
    let err2_otm = det_fabs(c2.olive_tail_moment - gt2.olive_tail_moment) / gt2.olive_tail_moment;
    assert!(
        err2_pct < 0.03,
        "comet 2 tail_dna_pct={:.3} vs true={:.3} (rel err {:.2}%)",
        c2.tail_dna_pct,
        gt2.tail_dna_pct,
        err2_pct * 100.0
    );
    assert!(
        err2_otm < 0.03,
        "comet 2 OTM={:.3} vs true={:.3} (rel err {:.2}%)",
        c2.olive_tail_moment,
        gt2.olive_tail_moment,
        err2_otm * 100.0
    );

    // Heavily damaged comet: < 3% relative error on both % Tail DNA and OTM
    let err3_pct = det_fabs(c3.tail_dna_pct - gt3.tail_dna_pct) / gt3.tail_dna_pct;
    let err3_otm = det_fabs(c3.olive_tail_moment - gt3.olive_tail_moment) / gt3.olive_tail_moment;
    assert!(
        err3_pct < 0.03,
        "comet 3 tail_dna_pct={:.3} vs true={:.3} (rel err {:.2}%)",
        c3.tail_dna_pct,
        gt3.tail_dna_pct,
        err3_pct * 100.0
    );
    assert!(
        err3_otm < 0.03,
        "comet 3 OTM={:.3} vs true={:.3} (rel err {:.2}%)",
        c3.olive_tail_moment,
        gt3.olive_tail_moment,
        err3_otm * 100.0
    );
    assert!(c3.tail_length_um > c2.tail_length_um * 0.8);
    assert!(c3.tail_moment > 0.0);

    // Verify cohort summary median/mean/IQR
    let summary = rep.cohort_summary.as_ref().expect("cohort summary");
    assert!(summary.tail_dna_pct.median > 25.0 && summary.tail_dna_pct.median < 31.0);
    assert!(summary.olive_tail_moment.iqr > 1.0);
    assert!(summary.head_dna_pct.mean + summary.tail_dna_pct.mean - 100.0 < 1e-6);

    // Horizontally mirror the entire slide -> Auto must detect LEFT direction and match metrics!
    let mut img_left = vec![0.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            img_left[y * width + (width - 1 - x)] = img_right[y * width + x];
        }
    }
    let rep_left = analyze_comet_assay(&img_left, width, height, &params).unwrap();
    assert_eq!(rep_left.resolved_tail_direction, CometTailDirection::Left);
    assert_eq!(rep_left.comet_count, 3);
    assert_eq!(rep_left.rejected_border_count, 1);
    assert_eq!(rep_left.rejected_debris_count, 1);

    // Compare sorted tail_dna_pct & OTM between Right and Left mirrored runs
    let mut r_otms: Vec<f64> = rep.comets.iter().map(|c| c.olive_tail_moment).collect();
    let mut l_otms: Vec<f64> = rep_left
        .comets
        .iter()
        .map(|c| c.olive_tail_moment)
        .collect();
    r_otms.sort_by(f64::total_cmp);
    l_otms.sort_by(f64::total_cmp);
    for (r, l) in r_otms.iter().zip(l_otms.iter()) {
        assert!(
            det_fabs(r - l) < 0.05,
            "left/right mirrored OTM mismatch: right={r:.4} left={l:.4}"
        );
    }
}

// ---------------------------------------------------------------------------
// 4. FRAP: Single-Exp, Bi-Exp, Photobleaching Drift, Raw Stack & SigCurve Table
// ---------------------------------------------------------------------------

#[test]
fn frap_single_and_bi_exponential_recovery_under_2_pct_with_bleaching_drift() {
    let mut rng = deterministic_rng(424242);
    let n_frames = 80usize;
    let b_idx = 5usize;
    let dt = 0.75_f64;
    let time_s: Vec<f64> = (0..n_frames).map(|i| (i as f64) * dt).collect();
    let t_bleach = time_s[b_idx];

    // Part A: Single-exponential with heavy 40% acquisition photobleaching drift + offset background
    let true_i_post = 0.22_f64;
    let true_mf = 0.78_f64;
    let true_k = 0.095_f64;
    let true_t_half = LN_2 / true_k;
    let acq_bleach_k = 0.009_f64;

    let mut bleach = Vec::with_capacity(n_frames);
    let mut reference = Vec::with_capacity(n_frames);
    let mut background = Vec::with_capacity(n_frames);
    for (i, &t) in time_s.iter().enumerate() {
        let drift = det_exp(-acq_bleach_k * t);
        let bg = 120.0 + 0.4 * next_normal_f64(&mut rng);
        let ref_sig = bg + 1800.0 * drift + 3.0 * next_normal_f64(&mut rng);
        let f_rec = if i < b_idx {
            1.0
        } else {
            let tau = t - t_bleach;
            true_i_post + true_mf * (1.0 - true_i_post) * (1.0 - det_exp(-true_k * tau))
        };
        let bl_sig = bg + 1000.0 * drift * f_rec + 2.5 * next_normal_f64(&mut rng);
        bleach.push(bl_sig);
        reference.push(ref_sig);
        background.push(bg);
    }

    let params = FrapParams {
        bleach_frame_idx: b_idx,
        full_scale_normalize: false,
        ..FrapParams::default()
    };
    let rep1 = analyze_frap_traces(
        &time_s,
        &bleach,
        Some(&reference),
        Some(&background),
        &params,
    )
    .unwrap();

    assert_eq!(rep1.preferred_model, FrapModelKind::SingleExponential);
    assert!(rep1.single_exp.r_squared > 0.995);
    let mf_err1 = det_fabs(rep1.mobile_fraction - true_mf) / true_mf;
    let th_err1 = det_fabs(rep1.t_half_s - true_t_half) / true_t_half;
    assert!(
        mf_err1 < 0.02,
        "single-exp M_f={:.4} vs true={:.4} (err {:.2}%)",
        rep1.mobile_fraction,
        true_mf,
        mf_err1 * 100.0
    );
    assert!(
        th_err1 < 0.02,
        "single-exp t_half={:.4} vs true={:.4} (err {:.2}%)",
        rep1.t_half_s,
        true_t_half,
        th_err1 * 100.0
    );
    assert!(det_fabs((rep1.mobile_fraction + rep1.immobile_fraction) - 1.0) < 1e-12);
    // Pre-bleach baseline strictly normalized to ~1.0 despite acquisition photobleaching drift!
    let pre_mean = rep1.double_normalized[..b_idx].iter().sum::<f64>() / (b_idx as f64);
    assert!(det_fabs(pre_mean - 1.0) < 0.01);

    // Full-scale [0..1] normalization recovers the exact same M_f & t_half
    let rep1_full = analyze_frap_traces(
        &time_s,
        &bleach,
        Some(&reference),
        Some(&background),
        &FrapParams {
            full_scale_normalize: true,
            ..params.clone()
        },
    )
    .unwrap();
    assert!(det_fabs(rep1_full.full_scale_normalized[b_idx]) < 1e-12);
    assert!(det_fabs(rep1_full.mobile_fraction - true_mf) / true_mf < 0.02);
    assert!(det_fabs(rep1_full.t_half_s - true_t_half) / true_t_half < 0.02);

    // Part B: Bi-exponential recovery with drift + noise (proper temporal sampling for fast 1.54s phase)
    let n_bi = 240usize;
    let dt_bi = 0.25_f64;
    let time_bi: Vec<f64> = (0..n_bi).map(|i| (i as f64) * dt_bi).collect();
    let t_b_bi = time_bi[b_idx];
    let bi_i_post = 0.15_f64;
    let bi_mf = 0.85_f64;
    let bi_a_tot = bi_mf * (1.0 - bi_i_post);
    let bi_a1 = 0.45 * bi_a_tot;
    let bi_k1 = 0.45_f64;
    let bi_a2 = 0.55 * bi_a_tot;
    let bi_k2 = 0.032_f64;

    // Independently solve exact analytical t_half via bisection
    let mut lo = LN_2 / bi_k1;
    let mut hi = LN_2 / bi_k2;
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        let rem = bi_a1 * det_exp(-bi_k1 * mid) + bi_a2 * det_exp(-bi_k2 * mid);
        if rem > 0.5 * bi_a_tot {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let true_bi_t_half = 0.5 * (lo + hi);

    let mut bl_bi = Vec::with_capacity(n_bi);
    let mut ref_bi = Vec::with_capacity(n_bi);
    let mut bg_bi = Vec::with_capacity(n_bi);
    for (i, &t) in time_bi.iter().enumerate() {
        let drift = det_exp(-0.008 * t);
        let bg = 80.0 + 0.2 * next_normal_f64(&mut rng);
        let rf = bg + 2000.0 * drift + 1.5 * next_normal_f64(&mut rng);
        let f_rec = if i < b_idx {
            1.0
        } else {
            let tau = t - t_b_bi;
            bi_i_post
                + bi_a1 * (1.0 - det_exp(-bi_k1 * tau))
                + bi_a2 * (1.0 - det_exp(-bi_k2 * tau))
        };
        let bl = bg + 1200.0 * drift * f_rec + 1.5 * next_normal_f64(&mut rng);
        bl_bi.push(bl);
        ref_bi.push(rf);
        bg_bi.push(bg);
    }

    let rep_bi = analyze_frap(
        &FrapInput::Traces {
            time_s: &time_bi,
            bleach: &bl_bi,
            reference: Some(&ref_bi),
            background: Some(&bg_bi),
        },
        &params,
    )
    .unwrap();

    assert_eq!(rep_bi.preferred_model, FrapModelKind::BiExponential);
    assert!(rep_bi.delta_aicc > 20.0);
    assert!(rep_bi.bi_exp.r_squared > 0.999);
    let bi_mf_err = det_fabs(rep_bi.mobile_fraction - bi_mf) / bi_mf;
    let bi_th_err = det_fabs(rep_bi.t_half_s - true_bi_t_half) / true_bi_t_half;
    assert!(
        bi_mf_err < 0.02,
        "bi-exp M_f={:.4} vs true={:.4} (err {:.2}%)",
        rep_bi.mobile_fraction,
        bi_mf,
        bi_mf_err * 100.0
    );
    assert!(
        bi_th_err < 0.02,
        "bi-exp t_half={:.4} vs true={:.4} (err {:.2}%)",
        rep_bi.t_half_s,
        true_bi_t_half,
        bi_th_err * 100.0
    );
    assert!(det_fabs(rep_bi.bi_exp.k1_per_s - bi_k1) / bi_k1 < 0.05);
    assert!(det_fabs(rep_bi.bi_exp.k2_per_s - bi_k2) / bi_k2 < 0.05);

    // Part C: Raw (T, H, W) Stack Mode produces identical kinetics + valid SigCurve table
    let (frames, w, h) = (45usize, 16usize, 16usize);
    let stack_t: Vec<f64> = (0..frames).map(|i| (i as f64) * 1.0).collect();
    let mut bleach_mask = vec![false; w * h];
    let mut ref_mask = vec![false; w * h];
    let mut bg_mask = vec![false; w * h];
    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if (2..=5).contains(&x) && (2..=5).contains(&y) {
                bleach_mask[idx] = true;
            } else if (9..=13).contains(&x) && (2..=6).contains(&y) {
                ref_mask[idx] = true;
            } else if (11..=14).contains(&x) && (11..=14).contains(&y) {
                bg_mask[idx] = true;
            }
        }
    }
    let mut stack = vec![0.0_f32; frames * w * h];
    let mut trace_b = Vec::with_capacity(frames);
    let mut trace_r = Vec::with_capacity(frames);
    let mut trace_bg = Vec::with_capacity(frames);
    for (t_i, &t) in stack_t.iter().enumerate() {
        let drift = det_exp(-0.012 * t);
        let bg_val = 50.0_f32;
        let ref_val = (50.0 + 900.0 * drift) as f32;
        let rec = if t_i < 4 {
            1.0
        } else {
            0.25 + 0.72 * 0.75 * (1.0 - det_exp(-0.11 * (t - 4.0)))
        };
        let bl_val = (50.0 + 600.0 * drift * rec) as f32;
        trace_b.push(f64::from(bl_val));
        trace_r.push(f64::from(ref_val));
        trace_bg.push(f64::from(bg_val));
        let base = t_i * w * h;
        for i in 0..(w * h) {
            stack[base + i] = if bleach_mask[i] {
                bl_val
            } else if ref_mask[i] {
                ref_val
            } else {
                bg_val
            };
        }
    }
    let stack_params = FrapParams {
        bleach_frame_idx: 4,
        ..FrapParams::default()
    };
    let rep_stack = analyze_frap_stack(
        &stack,
        frames,
        w,
        h,
        &stack_t,
        &bleach_mask,
        Some(&ref_mask),
        Some(&bg_mask),
        &stack_params,
    )
    .unwrap();
    let rep_trace = analyze_frap_traces(
        &stack_t,
        &trace_b,
        Some(&trace_r),
        Some(&trace_bg),
        &stack_params,
    )
    .unwrap();
    assert_eq!(rep_stack.report_sha256, rep_trace.report_sha256);
    assert!(det_fabs(rep_stack.mobile_fraction - 0.72) / 0.72 < 0.005);
    assert!(det_fabs(rep_stack.t_half_s - (LN_2 / 0.11)) / (LN_2 / 0.11) < 0.005);
    assert_eq!(rep_stack.sigcurve_table.kind, "xy");
    assert_eq!(rep_stack.sigcurve_table.columns.len(), 5);
    assert_eq!(rep_stack.sigcurve_table.columns[0].values.len(), frames);
    assert!(rep_stack.sigcurve_table.columns[3].values[0].is_none());
    assert!(rep_stack.sigcurve_table.columns[3].values[4].is_some());
}

// ---------------------------------------------------------------------------
// 5. Degenerate / Zero / NaN / Inf / Immobile Safety
// ---------------------------------------------------------------------------

#[test]
fn cellbio_degenerate_nan_inf_and_immobile_safety() {
    // FISH with dirty NaN/Inf pixels & flat background -> 0 dots, finite fields, RUO intact
    let (w, h) = (24usize, 24usize);
    let mut mask = vec![0u32; w * h];
    paint_disk_label(&mut mask, w, h, 12.0, 12.0, 6.0, 1);
    let mut dirty = vec![0.0_f32; w * h];
    dirty[0] = f32::NAN;
    dirty[1] = f32::INFINITY;
    dirty[2] = f32::NEG_INFINITY;
    let fish = analyze_fish_dots(
        &mask,
        &dirty,
        Some(&dirty),
        w,
        h,
        &FishDotsParams::default(),
    )
    .unwrap();
    assert_eq!(fish.cell_count, 1);
    assert_eq!(fish.total_primary_dots_in_cells, 0);
    assert_eq!(fish.rnascope_bin_counts, [1, 0, 0, 0, 0]);
    assert_eq!(fish.rnascope_h_score, 0.0);
    assert_eq!(fish.ruo_notice, RUO_NOTICE);

    // Invalid FISH params return clean Err
    assert!(analyze_fish_dots(
        &mask,
        &dirty,
        None,
        w,
        h,
        &FishDotsParams {
            pixel_size_um: -1.0,
            ..FishDotsParams::default()
        }
    )
    .is_err());

    // Comet assay with NaN/Inf dirty flat plane -> 0 comets, finite report
    let comet = analyze_comet_assay(&dirty, w, h, &CometAssayParams::default()).unwrap();
    assert_eq!(comet.comet_count, 0);
    assert!(comet.cohort_summary.is_none());
    assert!(comet.threshold_used.is_finite());

    // Comet assay with huge border_margin_px = usize::MAX never overflows & rejects cleanly
    let mut one_blob = vec![10.0_f32; 40 * 40];
    add_gaussian_spot_f32(&mut one_blob, 40, 40, 20.0, 20.0, 200.0, 4.0);
    let comet_huge_margin = analyze_comet_assay(
        &one_blob,
        40,
        40,
        &CometAssayParams {
            border_margin_px: usize::MAX,
            exclude_border_comets: true,
            ..CometAssayParams::default()
        },
    )
    .unwrap();
    assert_eq!(comet_huge_margin.comet_count, 0);
    assert_eq!(comet_huge_margin.rejected_border_count, 1);
    assert!(comet_huge_margin.labels.iter().all(|&l| l == 0));

    // FRAP completely immobile curve (0% recovery after bleach) -> finite, M_f ≈ 0, immobile ≈ 1
    let t: Vec<f64> = (0..25).map(|i| i as f64).collect();
    let bl: Vec<f64> = (0..25)
        .map(|i| if i < 4 { 1000.0 } else { 250.0 })
        .collect();
    let frap_immob = analyze_frap_traces(
        &t,
        &bl,
        None,
        None,
        &FrapParams {
            bleach_frame_idx: 4,
            ..FrapParams::default()
        },
    )
    .unwrap();
    assert!(frap_immob.mobile_fraction.is_finite());
    assert!(frap_immob.mobile_fraction < 1e-4);
    assert!(det_fabs(frap_immob.immobile_fraction - 1.0) < 1e-4);
    assert!(frap_immob.t_half_s.is_finite());
    assert!(frap_immob.single_exp.aicc.is_finite());
    assert!(frap_immob.bi_exp.aicc.is_finite());

    // Invalid FRAP bleach_frame_idx / NaN time_s return clean Err
    assert!(analyze_frap_traces(
        &t,
        &bl,
        None,
        None,
        &FrapParams {
            bleach_frame_idx: 0,
            ..FrapParams::default()
        }
    )
    .is_err());
    let mut bad_t = t.clone();
    bad_t[3] = f64::NAN;
    assert!(analyze_frap_traces(&bad_t, &bl, None, None, &FrapParams::default()).is_err());
}

// ---------------------------------------------------------------------------
// 6. Canonical Native <-> WASM 0-bit Golden SHA-256 Parity Anchors
// ---------------------------------------------------------------------------

#[test]
fn cellbio_native_wasm_0bit_golden_sha256_parity() {
    let add_spot_q =
        |buf: &mut [f32], w: usize, h: usize, cx: f64, cy: f64, amp: f64, sigma: f64| {
            let r = (sigma * 4.5).ceil() as isize;
            let x0 = ((cx.floor() as isize) - r).clamp(0, (w - 1) as isize) as usize;
            let x1 = ((cx.ceil() as isize) + r).clamp(0, (w - 1) as isize) as usize;
            let y0 = ((cy.floor() as isize) - r).clamp(0, (h - 1) as isize) as usize;
            let y1 = ((cy.ceil() as isize) + r).clamp(0, (h - 1) as isize) as usize;
            let inv2s2 = 0.5 / (sigma * sigma);
            for y in y0..=y1 {
                let dy = (y as f64) - cy;
                for x in x0..=x1 {
                    let dx = (x as f64) - cx;
                    let val = quant1024(amp * det_exp(-(dx * dx + dy * dy) * inv2s2));
                    buf[y * w + x] += val as f32;
                }
            }
        };

    // Golden Fixture 1: Dual-probe DNA-FISH (2 cells, 64x40, quantized inputs for 0-bit identical buffer)
    let (fw, fh) = (64usize, 40usize);
    let mut f_mask = vec![0u32; fw * fh];
    let mut f_p1 = vec![10.0_f32; fw * fh];
    let mut f_p2 = vec![10.0_f32; fw * fh];
    paint_disk_label(&mut f_mask, fw, fh, 18.0, 20.0, 14.0, 1);
    paint_disk_label(&mut f_mask, fw, fh, 46.0, 20.0, 14.0, 2);
    for &(x, y) in &[(13.2, 15.4), (22.6, 15.3), (13.4, 24.7), (22.5, 24.6)] {
        add_spot_q(&mut f_p1, fw, fh, x, y, 250.0, 1.1);
    }
    for &(x, y) in &[(13.4, 15.5), (22.4, 24.5)] {
        add_spot_q(&mut f_p2, fw, fh, x, y, 250.0, 1.1);
    }
    add_spot_q(&mut f_p1, fw, fh, 40.3, 16.2, 250.0, 1.1);
    add_spot_q(&mut f_p2, fw, fh, 40.5, 16.3, 250.0, 1.1);
    add_spot_q(&mut f_p1, fw, fh, 43.2, 24.5, 250.0, 1.1);
    add_spot_q(&mut f_p2, fw, fh, 50.7, 24.5, 250.0, 1.1);

    let fish_rep = analyze_fish_dots(
        &f_mask,
        &f_p1,
        Some(&f_p2),
        fw,
        fh,
        &FishDotsParams {
            pixel_size_um: 0.2,
            break_apart_threshold_um: 1.0,
            min_snr: 5.0,
            ..FishDotsParams::default()
        },
    )
    .unwrap();
    assert_eq!(fish_rep.total_primary_dots_in_cells, 6);
    assert_eq!(fish_rep.total_secondary_dots_in_cells, Some(4));

    // Golden Fixture 2: Comet Assay (100x60, 1 damaged comet, quantized inputs)
    let (cw, ch) = (100usize, 60usize);
    let mut c_img = vec![15.0_f32; cw * ch];
    {
        let mut h_buf = vec![0.0_f64; cw * ch];
        let mut t_buf = vec![0.0_f64; cw * ch];
        let mut h_sum = 0.0_f64;
        let mut t_sum = 0.0_f64;
        for y in 0..ch {
            let dy = (y as f64) - 30.0;
            for x in 0..cw {
                let dx = (x as f64) - 35.0;
                let r2 = dx * dx + dy * dy;
                if r2 <= 25.0 * 25.0 {
                    let v = det_exp(-r2 / 50.0);
                    h_buf[y * cw + x] = v;
                    h_sum += v;
                }
                if (x as f64) > 35.0 {
                    let tdx = (x as f64) - 55.0;
                    let e =
                        det_exp(-(tdx * tdx) / (2.0 * 5.5 * 5.5) - (dy * dy) / (2.0 * 4.5 * 4.5));
                    if e > 1e-12 {
                        t_buf[y * cw + x] = e;
                        t_sum += e;
                    }
                }
            }
        }
        let h_sc = 65_000.0 / h_sum;
        let t_sc = 35_000.0 / t_sum;
        for i in 0..(cw * ch) {
            c_img[i] += quant1024(h_buf[i] * h_sc + t_buf[i] * t_sc) as f32;
        }
    }
    let comet_rep = analyze_comet_assay(
        &c_img,
        cw,
        ch,
        &CometAssayParams {
            pixel_size_um: 0.5,
            tail_direction: CometTailDirection::Auto,
            min_comet_area_px: 30,
            ..CometAssayParams::default()
        },
    )
    .unwrap();
    assert_eq!(comet_rep.comet_count, 1);

    // Golden Fixture 3: FRAP bi-exponential traces (50 frames, quantized inputs)
    let frap_t: Vec<f64> = (0..50).map(|i| (i as f64) * 0.8).collect();
    let mut frap_bl = Vec::with_capacity(50);
    let mut frap_ref = Vec::with_capacity(50);
    let mut frap_bg = Vec::with_capacity(50);
    for (i, &t) in frap_t.iter().enumerate() {
        let drift = det_exp(-0.01 * t);
        let bg = 50.0;
        let rf = quant1024(bg + 1500.0 * drift);
        let rec = if i < 5 {
            1.0
        } else {
            let tau = t - 4.0;
            0.2 + 0.32 * (1.0 - det_exp(-0.4 * tau)) + 0.36 * (1.0 - det_exp(-0.045 * tau))
        };
        let bl = quant1024(bg + 1000.0 * drift * rec);
        frap_bl.push(bl);
        frap_ref.push(rf);
        frap_bg.push(bg);
    }
    let frap_rep = analyze_frap_traces(
        &frap_t,
        &frap_bl,
        Some(&frap_ref),
        Some(&frap_bg),
        &FrapParams {
            bleach_frame_idx: 5,
            ..FrapParams::default()
        },
    )
    .unwrap();
    assert_eq!(frap_rep.preferred_model, FrapModelKind::BiExponential);

    // Deterministic replay check (identical SHA-256 on repeat execution)
    let fish_rep2 = analyze_fish_dots(
        &f_mask,
        &f_p1,
        Some(&f_p2),
        fw,
        fh,
        &FishDotsParams {
            pixel_size_um: 0.2,
            break_apart_threshold_um: 1.0,
            min_snr: 5.0,
            ..FishDotsParams::default()
        },
    )
    .unwrap();
    assert_eq!(fish_rep.report_sha256, fish_rep2.report_sha256);

    // Pin exact 0-bit golden SHA-256 digests (verified identically in Vitest WASM parity test)
    assert_eq!(
        fish_rep.report_sha256,
        "bd59c0ed6b1f58c94f1e00b44023124d9aefb1cb6ca6b63fffbb187dd071607b"
    );
    assert_eq!(
        comet_rep.labels_sha256,
        "c945479a5e7d3df8f0b65b7525f99fb3fbf3997900cca177872f2eac4bb1b034"
    );
    assert_eq!(
        comet_rep.report_sha256,
        "404d5f9f114aa0023b498d745df0b0abac9ceeaf011766d92273e92030c54a15"
    );
    assert_eq!(
        frap_rep.report_sha256,
        "55108a2c6c7d5650b305a7cc90a0b3e59a3c947b728e9c684804d113445fe341"
    );
}
