use pixelogy_engine::histology::{stain_vectors, StainPreset};
use pixelogy_engine::math::{
    det_atan2, det_exp, det_fabs, det_hypot, det_pow, det_sqrt, deterministic_rng, next_normal_f64,
    PI,
};
use pixelogy_engine::microbio::{
    analyze_colony_screening, analyze_colony_screening_gfp, analyze_colony_screening_xgal,
    analyze_elispot, analyze_hemocytometer, analyze_kirby_bauer, analyze_organoid_viability,
    analyze_transwell_invasion, analyze_viral_plaque, ColonyClass, ColonyScreeningInput,
    ColonyScreeningParams, EliSpotGridSpec, EliSpotMode, EliSpotParams, EliSpotWellSpec,
    HaloContrastMode, HemocytometerParams, KirbyBauerBreakpoints, KirbyBauerDiskSpec,
    KirbyBauerParams, NeubauerSquareBounds, OrganoidViabilityParams, SusceptibilityCategory,
    TranswellInvasionParams, ViralAssayMode, ViralPlaqueParams, ViralPlaqueWellSpec,
};
use pixelogy_engine::pathology::{
    analyze_brightfield_stain, analyze_ihc_scoring, analyze_stereology_cavalieri,
    analyze_stereology_cavalieri_masks, analyze_stereology_fractionator, brightfield_stain_vectors,
    evaluate_gundersen_frame, BrightfieldStainParams, BrightfieldStainPreset, CavalieriParams,
    CavalieriSectionInput, CountingFrameOutcome, FractionatorParams, FractionatorSectionInput,
    GundersenCountingFrame, GundersenSmoothness, Her2Score, IhcAssayMode, IhcScoringParams,
    StainAreaDenominator, StereologyObject, RUO_NOTICE,
};

fn paint_disk_f32(
    buf: &mut [f32],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    radius: f64,
    val: f32,
) {
    let r2 = radius * radius;
    let x0 = ((cx - radius - 1.0).floor() as isize).clamp(0, (width - 1) as isize) as usize;
    let x1 = ((cx + radius + 1.0).ceil() as isize).clamp(0, (width - 1) as isize) as usize;
    let y0 = ((cy - radius - 1.0).floor() as isize).clamp(0, (height - 1) as isize) as usize;
    let y1 = ((cy + radius + 1.0).ceil() as isize).clamp(0, (height - 1) as isize) as usize;
    for y in y0..=y1 {
        let dy = (y as f64) - cy;
        for x in x0..=x1 {
            let dx = (x as f64) - cx;
            if dx * dx + dy * dy <= r2 {
                buf[y * width + x] = val;
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn paint_ellipse_f32(
    buf: &mut [f32],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    rx: f64,
    ry: f64,
    val: f32,
) {
    let rmax = rx.max(ry);
    let x0 = ((cx - rmax - 1.0).floor() as isize).clamp(0, (width - 1) as isize) as usize;
    let x1 = ((cx + rmax + 1.0).ceil() as isize).clamp(0, (width - 1) as isize) as usize;
    let y0 = ((cy - rmax - 1.0).floor() as isize).clamp(0, (height - 1) as isize) as usize;
    let y1 = ((cy + rmax + 1.0).ceil() as isize).clamp(0, (height - 1) as isize) as usize;
    for y in y0..=y1 {
        let dy = ((y as f64) - cy) / ry;
        for x in x0..=x1 {
            let dx = ((x as f64) - cx) / rx;
            if dx * dx + dy * dy <= 1.0 {
                buf[y * width + x] = val;
            }
        }
    }
}

fn synth_beer_lambert_pixel(
    cols: &[[f64; 3]; 3],
    wp: [f64; 3],
    c0: f64,
    c1: f64,
    c2: f64,
) -> (f32, f32, f32) {
    let od_r = cols[0][0] * c0 + cols[1][0] * c1 + cols[2][0] * c2;
    let od_g = cols[0][1] * c0 + cols[1][1] * c1 + cols[2][1] * c2;
    let od_b = cols[0][2] * c0 + cols[1][2] * c1 + cols[2][2] * c2;
    (
        (wp[0] * det_pow(10.0, -od_r)) as f32,
        (wp[1] * det_pow(10.0, -od_g)) as f32,
        (wp[2] * det_pow(10.0, -od_b)) as f32,
    )
}

// ===========================================================================
// 1. Kirby–Bauer Disk Diffusion (< 0.5 mm error + S/I/R categorization)
// ===========================================================================

#[test]
fn kirby_bauer_halo_diameter_and_sir_categorization() {
    // 3 disks on a 420x200 plate at 0.2 mm/px (5 px/mm):
    // Disk 1 (Susceptible): halo diameter = 24.0 mm (r = 60 px)
    // Disk 2 (Intermediate): halo diameter = 16.0 mm (r = 40 px)
    // Disk 3 (Resistant): no clearing halo -> halo diameter = disk diameter = 6.0 mm (r = 15 px)
    let w = 420usize;
    let h = 200usize;
    let px_mm = 0.2_f64;
    let disk_r_px = 3.0 / px_mm; // 15 px (6.0 mm diameter)
    let lawn_val = 165.0_f64;
    let zone_val = 38.0_f64;
    let disk_val = 242.0_f64;

    let mut img = vec![lawn_val as f32; w * h];
    let mut rng = deterministic_rng(4101);
    for v in &mut img {
        *v += (2.0 * next_normal_f64(&mut rng)) as f32;
    }

    let truth = [
        (
            "D1",
            "Ciprofloxacin",
            80.0,
            100.0,
            24.0_f64,
            true,
            SusceptibilityCategory::Susceptible,
        ),
        (
            "D2",
            "Ampicillin",
            220.0,
            100.0,
            16.0_f64,
            true,
            SusceptibilityCategory::Intermediate,
        ),
        (
            "D3",
            "Vancomycin",
            345.0,
            100.0,
            6.0_f64,
            false,
            SusceptibilityCategory::Resistant,
        ),
    ];

    for y in 0..h {
        for x in 0..w {
            let fx = x as f64;
            let fy = y as f64;
            for &(_, _, cx, cy, halo_mm, has_halo, _) in &truth {
                let r = det_hypot(fx - cx, fy - cy);
                if r <= disk_r_px {
                    img[y * w + x] = disk_val as f32;
                } else if has_halo {
                    let halo_r = 0.5 * halo_mm / px_mm;
                    if r < halo_r + 8.0 {
                        // Smooth logistic edge of width 1.5 px simulating realistic bacterial lawn border
                        let s = 1.0 / (1.0 + det_exp(-(r - halo_r) / 1.2));
                        let blended = zone_val + s * (lawn_val - zone_val);
                        let noise = 1.5 * next_normal_f64(&mut rng);
                        img[y * w + x] = (blended + noise) as f32;
                    }
                }
            }
        }
    }

    let bp = KirbyBauerBreakpoints {
        resistant_max_mm: 13.0,
        susceptible_min_mm: 20.0,
    };

    // Part A: Explicit disk specs + S/I/R breakpoints
    let params = KirbyBauerParams {
        pixel_size_mm: px_mm,
        disk_diameter_mm: 6.0,
        max_halo_radius_mm: 18.0,
        radial_step_px: 0.5,
        halo_mode: HaloContrastMode::Auto,
        disks: truth
            .iter()
            .map(|&(id, abx, cx, cy, _, _, _)| KirbyBauerDiskSpec {
                disk_id: id.to_string(),
                antibiotic_name: Some(abx.to_string()),
                center_x: cx,
                center_y: cy,
                disk_diameter_mm: Some(6.0),
                breakpoints: Some(bp.clone()),
            })
            .collect(),
        ..KirbyBauerParams::default()
    };

    let rep = analyze_kirby_bauer(&img, w, h, &params).unwrap();
    assert_eq!(rep.disk_count, 3);
    for (i, d) in rep.disks.iter().enumerate() {
        let true_mm = truth[i].4;
        let err_mm = det_fabs(d.halo_diameter_mm - true_mm);
        assert!(
            err_mm < 0.5,
            "disk {} halo error {:.3} mm exceeded 0.5 mm (got {:.3}, true {:.3})",
            d.disk_id,
            err_mm,
            d.halo_diameter_mm,
            true_mm
        );
        assert_eq!(d.has_clearing_zone, truth[i].5);
        assert_eq!(d.category, truth[i].6);
        assert!(!d.radial_profile.is_empty());
    }

    // Part B: Auto disk detection (no explicit disk coordinates!)
    let auto_params = KirbyBauerParams {
        pixel_size_mm: px_mm,
        disk_diameter_mm: 6.0,
        max_halo_radius_mm: 18.0,
        default_breakpoints: Some(bp),
        ..KirbyBauerParams::default()
    };
    let auto_rep = analyze_kirby_bauer(&img, w, h, &auto_params).unwrap();
    assert_eq!(auto_rep.disk_count, 3);
    let mut got_mm: Vec<f64> = auto_rep.disks.iter().map(|d| d.halo_diameter_mm).collect();
    got_mm.sort_by(f64::total_cmp);
    assert!(det_fabs(got_mm[0] - 6.0) < 0.5);
    assert!(det_fabs(got_mm[1] - 16.0) < 0.5);
    assert!(det_fabs(got_mm[2] - 24.0) < 0.5);

    // Part C: Inverted trans-illuminated polarity (bright clearing halo on dark lawn, dark disk)
    let inv_img: Vec<f32> = img.iter().map(|&v| 255.0 - v).collect();
    let inv_rep = analyze_kirby_bauer(&inv_img, w, h, &params).unwrap();
    for (i, d) in inv_rep.disks.iter().enumerate() {
        assert!(det_fabs(d.halo_diameter_mm - truth[i].4) < 0.5);
        assert_eq!(d.category, truth[i].6);
    }
}

// ===========================================================================
// 2. Viral Plaque / FFU Assay (Rim Exclusion + Exact PFU/mL + Replicate Mean±SD)
// ===========================================================================

#[test]
fn viral_plaque_exact_pfu_per_ml_and_rim_exclusion() {
    // 2x2 multi-well plate (260x260), well radius = 55 px, 10% rim excluded (r_eff = 49.5 px)
    // True viral stock = 2.0e6 PFU/mL, inoculum = 0.2 mL:
    //   A1 (1e-4 dilution): 40 plaques -> 40 / (1e-4 * 0.2) = 2.0e6 PFU/mL
    //   A2 (1e-4 dilution): 40 plaques -> 2.0e6 PFU/mL
    //   B1 (1e-5 dilution):  4 plaques ->  4 / (1e-5 * 0.2) = 2.0e6 PFU/mL
    //   B2 (1e-5 dilution):  4 plaques -> 2.0e6 PFU/mL
    // Plus 2 bright meniscus artifacts right inside the excluded outer 10% rim of A1!
    let w = 260usize;
    let h = 260usize;
    let mut img = vec![24.0_f32; w * h];
    let mut rng = deterministic_rng(4102);
    for v in &mut img {
        *v += (1.5 * next_normal_f64(&mut rng)) as f32;
    }

    let wells = vec![
        ViralPlaqueWellSpec {
            well_id: "A1".into(),
            center_x: 65.0,
            center_y: 65.0,
            radius_px: 55.0,
            dilution_fraction: 1e-4,
            inoculum_volume_ml: 0.2,
            replicate_group: "StockA".into(),
        },
        ViralPlaqueWellSpec {
            well_id: "A2".into(),
            center_x: 195.0,
            center_y: 65.0,
            radius_px: 55.0,
            dilution_fraction: 1e-4,
            inoculum_volume_ml: 0.2,
            replicate_group: "StockA".into(),
        },
        ViralPlaqueWellSpec {
            well_id: "B1".into(),
            center_x: 65.0,
            center_y: 195.0,
            radius_px: 55.0,
            dilution_fraction: 1e-5,
            inoculum_volume_ml: 0.2,
            replicate_group: "StockA".into(),
        },
        ViralPlaqueWellSpec {
            well_id: "B2".into(),
            center_x: 195.0,
            center_y: 195.0,
            radius_px: 55.0,
            dilution_fraction: 1e-5,
            inoculum_volume_ml: 0.2,
            replicate_group: "StockA".into(),
        },
    ];

    let counts = [20usize, 20, 4, 4];
    // Wait: let's adjust dilutions so all 4 wells correspond to exact 1.0e6 PFU/mL:
    //   A1, A2 at 1e-4 * 0.2 mL with 20 plaques -> 1.0e6 PFU/mL
    //   B1, B2 at 2e-5 * 0.2 mL with  4 plaques -> 1.0e6 PFU/mL
    let mut wells = wells;
    wells[2].dilution_fraction = 2e-5;
    wells[3].dilution_fraction = 2e-5;

    for (wi, spec) in wells.iter().enumerate() {
        let n_p = counts[wi];
        let mut placed = 0usize;
        // Deterministic well-spaced grid strictly inside radius 40 px (< r_eff = 49.5 px)
        let grid_step = if n_p > 10 { 13.0 } else { 22.0 };
        let half = if n_p > 10 { 32.5 } else { 11.0 };
        let mut gy = -half;
        while gy <= half + 0.1 && placed < n_p {
            let mut gx = -half;
            while gx <= half + 0.1 && placed < n_p {
                if det_hypot(gx, gy) <= 41.0 {
                    paint_disk_f32(
                        &mut img,
                        w,
                        h,
                        spec.center_x + gx,
                        spec.center_y + gy,
                        3.2,
                        220.0,
                    );
                    placed += 1;
                }
                gx += grid_step;
            }
            gy += grid_step;
        }
        assert_eq!(placed, n_p);
    }

    // Place bright meniscus rim artifacts at r = 53 px (> r_eff = 49.5 px) in A1 — MUST BE EXCLUDED!
    paint_disk_f32(&mut img, w, h, 65.0 + 53.0, 65.0, 3.0, 240.0);
    paint_disk_f32(&mut img, w, h, 65.0, 65.0 - 53.0, 3.0, 240.0);

    let params = ViralPlaqueParams {
        assay_mode: ViralAssayMode::PlaquePfu,
        bright_plaques_on_dark_bg: true,
        rim_exclusion_fraction: 0.10,
        min_plaque_area_px: 10,
        wells,
        ..ViralPlaqueParams::default()
    };

    let rep = analyze_viral_plaque(&img, w, h, &params).unwrap();
    assert_eq!(rep.well_count, 4);
    for (i, wr) in rep.wells.iter().enumerate() {
        assert_eq!(
            wr.plaque_count, counts[i],
            "well {} count mismatch",
            wr.well_id
        );
        assert!(
            det_fabs(wr.pfu_per_ml - 1.0e6) < 1e-6,
            "well {} PFU/mL expected 1.0e6, got {}",
            wr.well_id,
            wr.pfu_per_ml
        );
        assert!(det_fabs(wr.ffu_per_ml - 1.0e6) < 1e-6);
    }
    assert!(det_fabs(rep.overall_mean_pfu_per_ml - 1.0e6) < 1e-6);
    assert!(rep.overall_sd_pfu_per_ml < 1e-6);
    assert!(det_fabs(rep.overall_pooled_titer_per_ml - 1.0e6) < 1e-6);
    assert_eq!(rep.replicate_summaries.len(), 1);
    assert_eq!(rep.replicate_summaries[0].total_plaques_counted, 48);
}

// ===========================================================================
// 3. Blue–White (X-Gal) & Dual-Channel GFP Colony Screening (>= 98% accuracy)
// ===========================================================================

#[test]
fn colony_screening_xgal_blue_white_and_gfp_accuracy() {
    // 50 colonies in a 10x5 grid (260x140): 20 Blue (X-Gal+) + 30 White (recombinant)
    let w = 260usize;
    let h = 140usize;
    let mut r = vec![195.0_f32; w * h];
    let mut g = vec![190.0_f32; w * h];
    let mut b = vec![178.0_f32; w * h];
    let mut rng = deterministic_rng(4103);
    for i in 0..(w * h) {
        r[i] += (2.0 * next_normal_f64(&mut rng)) as f32;
        g[i] += (2.0 * next_normal_f64(&mut rng)) as f32;
        b[i] += (2.0 * next_normal_f64(&mut rng)) as f32;
    }

    let mut true_labels = Vec::new();
    for row in 0..5usize {
        for col in 0..10usize {
            let idx = row * 10 + col;
            let cx = 20.0 + (col as f64) * 24.0;
            let cy = 20.0 + (row as f64) * 24.0;
            let is_blue = idx % 5 < 2; // exactly 20 blue, 30 white
            let (cr, cg, cb) = if is_blue {
                (38.0_f32, 118.0_f32, 185.0_f32)
            } else {
                (244.0_f32, 242.0_f32, 232.0_f32)
            };
            paint_disk_f32(&mut r, w, h, cx, cy, 4.5, cr);
            paint_disk_f32(&mut g, w, h, cx, cy, 4.5, cg);
            paint_disk_f32(&mut b, w, h, cx, cy, 4.5, cb);
            true_labels.push((cx, cy, is_blue));
        }
    }

    let params = ColonyScreeningParams {
        min_colony_area_px: 15,
        ..ColonyScreeningParams::default()
    };
    let xgal_rep = analyze_colony_screening(
        &ColonyScreeningInput::XGalRgb {
            r: &r,
            g: &g,
            b: &b,
        },
        w,
        h,
        &params,
    )
    .unwrap();

    assert_eq!(xgal_rep.total_colonies, 50);
    assert_eq!(xgal_rep.blue_count, Some(20));
    assert_eq!(xgal_rep.white_count, Some(30));
    assert!(det_fabs(xgal_rep.positive_pct - 40.0) < 1e-6);

    let mut correct = 0usize;
    for &(tx, ty, is_blue) in &true_labels {
        if let Some(m) = xgal_rep
            .colonies
            .iter()
            .find(|c| det_hypot(c.centroid_x - tx, c.centroid_y - ty) < 2.0)
        {
            if m.is_positive == is_blue
                && ((is_blue && m.classification == ColonyClass::Blue)
                    || (!is_blue && m.classification == ColonyClass::White))
            {
                correct += 1;
            }
        }
    }
    let acc_xgal = (correct as f64) / 50.0;
    assert!(acc_xgal >= 0.98, "X-Gal accuracy {acc_xgal:.3} < 0.98");

    // Part B: Dual-channel GFP+ / GFP- screening (50 colonies: 25 GFP+, 25 GFP-)
    let mut tot = vec![15.0_f32; w * h];
    let mut gfp = vec![12.0_f32; w * h];
    for i in 0..(w * h) {
        tot[i] += (1.5 * next_normal_f64(&mut rng)) as f32;
        gfp[i] += (1.5 * next_normal_f64(&mut rng)) as f32;
    }
    let mut gfp_truth = Vec::new();
    for row in 0..5usize {
        for col in 0..10usize {
            let idx = row * 10 + col;
            let cx = 20.0 + (col as f64) * 24.0;
            let cy = 20.0 + (row as f64) * 24.0;
            let is_gfp = (row + col) % 2 == 0; // exact 25 GFP+, 25 GFP-
            let _ = idx;
            paint_disk_f32(&mut tot, w, h, cx, cy, 4.5, 220.0);
            if is_gfp {
                paint_disk_f32(&mut gfp, w, h, cx, cy, 4.5, 260.0);
            }
            gfp_truth.push((cx, cy, is_gfp));
        }
    }

    let gfp_rep = analyze_colony_screening_gfp(&tot, &gfp, w, h, &params).unwrap();
    assert_eq!(gfp_rep.total_colonies, 50);
    assert_eq!(gfp_rep.gfp_positive_count, Some(25));
    assert_eq!(gfp_rep.gfp_negative_count, Some(25));
    assert!(det_fabs(gfp_rep.positive_pct - 50.0) < 1e-6);

    let mut correct_gfp = 0usize;
    for &(tx, ty, is_gfp) in &gfp_truth {
        if let Some(m) = gfp_rep
            .colonies
            .iter()
            .find(|c| det_hypot(c.centroid_x - tx, c.centroid_y - ty) < 2.0)
        {
            if m.is_positive == is_gfp
                && ((is_gfp && m.classification == ColonyClass::GfpPositive)
                    || (!is_gfp && m.classification == ColonyClass::GfpNegative))
            {
                correct_gfp += 1;
            }
        }
    }
    let acc_gfp = (correct_gfp as f64) / 50.0;
    assert!(acc_gfp >= 0.98, "GFP accuracy {acc_gfp:.3} < 0.98");
}

// ===========================================================================
// 4. ELISPOT & 2/3-Color FluoroSpot (SFU/1e6, Area um2, Dual & Triple Co-expression)
// ===========================================================================

#[test]
fn elispot_brightfield_and_3color_fluorospot_coexpression() {
    // Part A: 2x2 Brightfield ELISPOT grid (96-well grid machinery verified)
    let w = 160usize;
    let h = 160usize;
    let mut bf = vec![230.0_f32; w * h];
    let mut rng = deterministic_rng(4104);
    for v in &mut bf {
        *v += (1.5 * next_normal_f64(&mut rng)) as f32;
    }

    let well_counts = [6usize, 10, 4, 8];
    let grid = EliSpotGridSpec {
        rows: 2,
        cols: 2,
        origin_x: 40.0,
        origin_y: 40.0,
        pitch_x: 80.0,
        pitch_y: 80.0,
        well_radius_px: 34.0,
        cells_seeded_per_well: 200_000.0,
    };
    for r in 0..2 {
        for c in 0..2 {
            let idx = r * 2 + c;
            let cx = grid.origin_x + (c as f64) * grid.pitch_x;
            let cy = grid.origin_y + (r as f64) * grid.pitch_y;
            let n_s = well_counts[idx];
            for k in 0..n_s {
                let row_k = k / 4;
                let col_k = k % 4;
                let sx = cx - 15.0 + (col_k as f64) * 10.0;
                let sy = cy - 12.0 + (row_k as f64) * 10.0;
                paint_disk_f32(&mut bf, w, h, sx, sy, 2.2, 45.0);
            }
        }
    }

    let bf_params = EliSpotParams {
        mode: EliSpotMode::BrightfieldEliSpot,
        pixel_size_um: 10.0,
        min_spot_area_px: 5,
        grid: Some(grid),
        channel_names: vec!["IFN-g".into()],
        ..EliSpotParams::default()
    };
    let bf_rep = analyze_elispot(&[&bf], w, h, &bf_params).unwrap();
    assert_eq!(bf_rep.well_count, 4);
    assert_eq!(bf_rep.wells[0].well_id, "A1");
    assert_eq!(bf_rep.wells[3].well_id, "B2");
    for (i, wr) in bf_rep.wells.iter().enumerate() {
        let ch = &wr.channels[0];
        assert_eq!(ch.spot_count, well_counts[i]);
        let expected_sfu = (well_counts[i] as f64) * 1_000_000.0 / 200_000.0;
        assert!(det_fabs(ch.sfu_per_million - expected_sfu) < 1e-6);
        assert!(ch.area_distribution.mean_um2 > 1000.0);
    }

    // Part B: 3-Color FluoroSpot single-well exact Venn co-expression:
    //   3 ch0_only, 2 ch1_only, 2 ch2_only,
    //   4 ch0_ch1_only, 1 ch0_ch2_only, 1 ch1_ch2_only, 3 triple_positive
    //   => ch0 total = 11, ch1 total = 10, ch2 total = 7
    //   => ch0_ch1_total = 7, triple_positive = 3, unique events = 16
    let fw = 160usize;
    let fh = 160usize;
    let mut c0 = vec![10.0_f32; fw * fh];
    let mut c1 = vec![10.0_f32; fw * fh];
    let mut c2 = vec![10.0_f32; fw * fh];

    let specs: Vec<(bool, bool, bool)> = vec![
        (true, false, false),
        (true, false, false),
        (true, false, false),
        (false, true, false),
        (false, true, false),
        (false, false, true),
        (false, false, true),
        (true, true, false),
        (true, true, false),
        (true, true, false),
        (true, true, false),
        (true, false, true),
        (false, true, true),
        (true, true, true),
        (true, true, true),
        (true, true, true),
    ];
    for (i, &(p0, p1, p2)) in specs.iter().enumerate() {
        let row = i / 4;
        let col = i % 4;
        let x = 44.0 + (col as f64) * 24.0;
        let y = 44.0 + (row as f64) * 24.0;
        if p0 {
            paint_disk_f32(&mut c0, fw, fh, x, y, 2.6, 250.0);
        }
        if p1 {
            // Slight 0.6 px chromatic shift realistic for fluorescence filters
            paint_disk_f32(&mut c1, fw, fh, x + 0.6, y - 0.4, 2.6, 250.0);
        }
        if p2 {
            paint_disk_f32(&mut c2, fw, fh, x - 0.5, y + 0.5, 2.6, 250.0);
        }
    }

    let fl_params = EliSpotParams {
        mode: EliSpotMode::FluoroSpot,
        pixel_size_um: 5.0,
        min_spot_area_px: 6,
        colocalization_radius_px: 3.5,
        channel_names: vec!["IFN-g".into(), "IL-2".into(), "TNF-a".into()],
        wells: vec![EliSpotWellSpec {
            well_id: "A1".into(),
            center_x: 80.0,
            center_y: 80.0,
            radius_px: 72.0,
            cells_seeded: 250_000.0,
        }],
        ..EliSpotParams::default()
    };

    let fl_rep = analyze_elispot(&[&c0, &c1, &c2], fw, fh, &fl_params).unwrap();
    assert_eq!(fl_rep.mode, EliSpotMode::FluoroSpot);
    let w0 = &fl_rep.wells[0];
    assert_eq!(w0.channels[0].spot_count, 11);
    assert_eq!(w0.channels[1].spot_count, 10);
    assert_eq!(w0.channels[2].spot_count, 7);
    let co = w0.coexpression.as_ref().expect("FluoroSpot coexpression");
    assert_eq!(co.ch0_only, 3);
    assert_eq!(co.ch1_only, 2);
    assert_eq!(co.ch2_only, 2);
    assert_eq!(co.ch0_ch1_only, 4);
    assert_eq!(co.ch0_ch2_only, 1);
    assert_eq!(co.ch1_ch2_only, 1);
    assert_eq!(co.triple_positive, 3);
    assert_eq!(co.ch0_ch1_total, 7);
    assert_eq!(co.total_unique_events, 16);
    assert!(det_fabs(co.dual_positive_sfu_per_million - 28.0) < 1e-6);
    assert!(det_fabs(co.triple_positive_sfu_per_million - 12.0) < 1e-6);
}

// ===========================================================================
// 5. Hemocytometer & Trypan Blue Viability (Auto Grid + Exact cells/mL + < 2%)
// ===========================================================================

#[test]
fn hemocytometer_neubauer_auto_grid_and_trypan_blue_viability() {
    // 260x260 Improved Neubauer large square [30..230) x [30..230) with triple-ruled outer borders
    // and single-ruled 4x4 internal lines!
    // Inside square: 32 live (bright core + thin dark phase halo) + 8 Trypan-blue dead cells = 40 total.
    // Outside square: 4 stray cells that MUST be ignored!
    // Dilution = 2.0, chamber depth = 0.1 mm, square = 1.0 x 1.0 mm (V = 1e-4 mL):
    //   live_cells_per_ml  = 32 * 2 / 1e-4 = 6.4e5
    //   dead_cells_per_ml  =  8 * 2 / 1e-4 = 1.6e5
    //   total_cells_per_ml = 40 * 2 / 1e-4 = 8.0e5
    //   viability_pct      = 80.0%
    let w = 260usize;
    let h = 260usize;
    let mut r = vec![195.0_f32; w * h];
    let mut g = vec![195.0_f32; w * h];
    let mut b = vec![195.0_f32; w * h];

    // Draw triple-ruled outer boundaries at 28,30,32 and 228,230,232
    for &pos in &[28usize, 30, 32, 228, 230, 232] {
        for x in 0..w {
            r[pos * w + x] = 65.0;
            g[pos * w + x] = 65.0;
            b[pos * w + x] = 65.0;
        }
        for y in 0..h {
            r[y * w + pos] = 65.0;
            g[y * w + pos] = 65.0;
            b[y * w + pos] = 65.0;
        }
    }
    // Draw internal 4x4 single-ruled lines at 80, 130, 180
    for &pos in &[80usize, 130, 180] {
        for x in 0..w {
            r[pos * w + x] = 115.0;
            g[pos * w + x] = 115.0;
            b[pos * w + x] = 115.0;
        }
        for y in 0..h {
            r[y * w + pos] = 115.0;
            g[y * w + pos] = 115.0;
            b[y * w + pos] = 115.0;
        }
    }

    // Place 40 cells inside [30..230)^2 (8 rows x 5 cols): 32 live (bright + dark phase halo), 8 dead (Trypan blue)
    let mut cell_idx = 0usize;
    for row in 0..8usize {
        for col in 0..5usize {
            let cx = 52.0 + (col as f64) * 39.0;
            let cy = 44.0 + (row as f64) * 24.0;
            let is_dead = cell_idx % 5 == 0; // exactly 8 dead, 32 live
            if is_dead {
                paint_disk_f32(&mut r, w, h, cx, cy, 3.3, 52.0);
                paint_disk_f32(&mut g, w, h, cx, cy, 3.3, 72.0);
                paint_disk_f32(&mut b, w, h, cx, cy, 3.3, 145.0);
            } else {
                // Dark phase halo outer ring + bright refractive center
                paint_disk_f32(&mut r, w, h, cx, cy, 4.4, 135.0);
                paint_disk_f32(&mut g, w, h, cx, cy, 4.4, 135.0);
                paint_disk_f32(&mut b, w, h, cx, cy, 4.4, 135.0);
                paint_disk_f32(&mut r, w, h, cx, cy, 3.0, 248.0);
                paint_disk_f32(&mut g, w, h, cx, cy, 3.0, 248.0);
                paint_disk_f32(&mut b, w, h, cx, cy, 3.0, 248.0);
            }
            cell_idx += 1;
        }
    }

    // Place 4 stray cells strictly outside the Neubauer square (must NOT be counted!)
    for &(sx, sy) in &[(12.0, 12.0), (248.0, 12.0), (12.0, 248.0), (248.0, 248.0)] {
        paint_disk_f32(&mut r, w, h, sx, sy, 3.0, 248.0);
        paint_disk_f32(&mut g, w, h, sx, sy, 3.0, 248.0);
        paint_disk_f32(&mut b, w, h, sx, sy, 3.0, 248.0);
    }

    let params = HemocytometerParams {
        dilution_factor: 2.0,
        chamber_depth_mm: 0.1,
        square_side_mm: 1.0,
        min_cell_area_px: 12,
        ..HemocytometerParams::default()
    };

    let rep = analyze_hemocytometer(&r, &g, &b, w, h, &params).unwrap();
    assert!(rep.grid_auto_detected);
    assert_eq!(rep.square_count, 1);
    assert_eq!(rep.total_live_count, 32);
    assert_eq!(rep.total_dead_count, 8);
    assert_eq!(rep.total_cell_count, 40);
    assert!(det_fabs(rep.live_cells_per_ml - 6.4e5) < 1e-3);
    assert!(det_fabs(rep.dead_cells_per_ml - 1.6e5) < 1e-3);
    assert!(det_fabs(rep.total_cells_per_ml - 8.0e5) < 1e-3);
    assert!(det_fabs(rep.viability_pct - 80.0) < 2.0);

    // Also verify explicit multi-square bounds (2 squares splitting the field)
    let explicit_params = HemocytometerParams {
        dilution_factor: 2.0,
        squares: vec![
            NeubauerSquareBounds {
                square_id: "TOP".into(),
                x0: 30.0,
                y0: 30.0,
                x1: 230.0,
                y1: 130.0,
            },
            NeubauerSquareBounds {
                square_id: "BOT".into(),
                x0: 30.0,
                y0: 130.0,
                x1: 230.0,
                y1: 230.0,
            },
        ],
        ..params
    };
    let rep2 = analyze_hemocytometer(&r, &g, &b, w, h, &explicit_params).unwrap();
    assert!(!rep2.grid_auto_detected);
    assert_eq!(rep2.square_count, 2);
    assert_eq!(rep2.total_cell_count, 40);
    assert!(det_fabs(rep2.total_cells_per_ml - 4.0e5) < 1e-3); // mean 20/sq * 2 * 1e4 = 4.0e5
}

// ===========================================================================
// 6. Transwell Invasion (Crystal-Violet Counting + >= 98% Pore Rejection)
// ===========================================================================

#[test]
fn transwell_invasion_pore_rejection_ge_98_pct() {
    // 400x300 membrane (1.0 um/px):
    //   100 small circular 8 um pores (radius = 4.0 px, diameter = 8.0 um)
    //    25 larger spread crystal-violet invading cells (ellipses ~18-24 um diameter)
    let w = 400usize;
    let h = 300usize;
    let mut img = vec![235.0_f32; w * h];
    let mut rng = deterministic_rng(4106);
    for v in &mut img {
        *v += (1.5 * next_normal_f64(&mut rng)) as f32;
    }

    // Place 25 invading cells in upper/middle bands (well-separated)
    let mut cell_centers = Vec::new();
    for row in 0..5usize {
        for col in 0..5usize {
            let cx = 42.0 + (col as f64) * 78.0;
            let cy = 32.0 + (row as f64) * 58.0;
            paint_ellipse_f32(&mut img, w, h, cx, cy, 11.5, 8.2, 65.0);
            cell_centers.push((cx, cy));
        }
    }

    // Place 100 circular 8 um pores strictly clear of cells
    let mut pore_count_true = 0usize;
    for row in 0..10usize {
        for col in 0..16usize {
            if pore_count_true >= 100 {
                break;
            }
            let px = 14.0 + (col as f64) * 24.0;
            let py = 14.0 + (row as f64) * 29.0;
            let near_cell = cell_centers
                .iter()
                .any(|&(cx, cy)| det_hypot(px - cx, py - cy) < 19.0);
            if !near_cell {
                paint_disk_f32(&mut img, w, h, px, py, 3.8, 70.0);
                pore_count_true += 1;
            }
        }
    }
    assert_eq!(pore_count_true, 100);

    let params = TranswellInvasionParams {
        pixel_size_um: 1.0,
        pore_diameter_um: 8.0,
        min_cell_diameter_um: 12.5,
        ..TranswellInvasionParams::default()
    };

    let rep = analyze_transwell_invasion(&img, w, h, &params).unwrap();
    let pore_rejection_rate = (rep.rejected_pore_count as f64) / (pore_count_true as f64);
    assert!(
        pore_rejection_rate >= 0.98,
        "pore rejection rate {:.3} < 0.98 (rejected {} / {})",
        pore_rejection_rate,
        rep.rejected_pore_count,
        pore_count_true
    );
    assert_eq!(rep.invading_cell_count, 25);
    let expected_density = 25.0 / ((w * h) as f64 * 1e-6);
    assert!(det_fabs(rep.invading_cells_per_mm2 - expected_density) < 1e-3);
}

// ===========================================================================
// 7. Organoid Core–Shell Radial Viability (< 5% Necrotic Core Fraction Error)
// ===========================================================================

#[test]
fn organoid_viability_necrotic_core_radius_fraction_and_morphometry() {
    let w = 160usize;
    let h = 160usize;
    let cx = 80.0_f64;
    let cy = 80.0_f64;
    let radius_px = 50.0_f64; // diameter = 100 px = 200 um at 2.0 um/px

    for &true_core_frac in &[0.0_f64, 0.45, 0.65] {
        let mut cal = vec![15.0_f32; w * h];
        let mut pi = vec![12.0_f32; w * h];
        let mut rng = deterministic_rng(4107 + (true_core_frac * 100.0) as u64);

        for y in 0..h {
            for x in 0..w {
                let r = det_hypot((x as f64) - cx, (y as f64) - cy);
                let n1 = 1.5 * next_normal_f64(&mut rng);
                let n2 = 1.5 * next_normal_f64(&mut rng);
                if r <= radius_px {
                    let rn = r / radius_px;
                    if true_core_frac == 0.0 {
                        cal[y * w + x] = (620.0 + n1) as f32;
                        pi[y * w + x] = (12.0 + n2) as f32;
                    } else {
                        // Smooth core-shell radial transition centered at true_core_frac
                        let s = 1.0 / (1.0 + det_exp(-(rn - true_core_frac) / 0.03));
                        cal[y * w + x] = (15.0 + 40.0 + 580.0 * s + n1) as f32;
                        pi[y * w + x] = (12.0 + 25.0 + 500.0 * (1.0 - s) + n2) as f32;
                    }
                } else {
                    cal[y * w + x] = (15.0 + n1) as f32;
                    pi[y * w + x] = (12.0 + n2) as f32;
                }
            }
        }

        let params = OrganoidViabilityParams {
            pixel_size_um: 2.0,
            num_radial_bins: 25,
            ..OrganoidViabilityParams::default()
        };
        let rep = analyze_organoid_viability(&cal, &pi, None, w, h, &params).unwrap();
        assert!(rep.detected);
        let diam_err_pct = det_fabs(rep.diameter_um - 200.0) / 200.0;
        assert!(
            diam_err_pct < 0.02,
            "organoid diameter error {:.3}% >= 2% (got {:.2} um)",
            diam_err_pct * 100.0,
            rep.diameter_um
        );
        assert!(
            rep.circularity > 0.94,
            "circularity {:.3} unexpectedly low for circle",
            rep.circularity
        );
        let frac_err = det_fabs(rep.necrotic_core_radius_fraction - true_core_frac);
        assert!(
            frac_err < 0.05,
            "necrotic core fraction error {:.4} >= 0.05 (got {:.4}, true {:.4})",
            frac_err,
            rep.necrotic_core_radius_fraction,
            true_core_frac
        );
        if true_core_frac > 0.0 {
            assert!(rep.core_shell_ratio > 2.0);
            assert!(rep.calcein_shell_to_core_ratio > 2.0);
        }
    }
}

// ===========================================================================
// 8. Quantitative IHC Scoring (Ki-67, HER2 0/1+/2+/3+, Allred, PD-L1) + RUO
// ===========================================================================

#[test]
fn ihc_scoring_ki67_her2_allred_pdl1_and_mandatory_ruo() {
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [248.0, 248.0, 248.0];

    // --- Part A: Ki-67 % nuclear positive (20 nuclei: 12 DAB+, 8 DAB- => 60.0%) ---
    let w = 160usize;
    let h = 128usize;
    let mut r = vec![wp[0] as f32; w * h];
    let mut g = vec![wp[1] as f32; w * h];
    let mut b = vec![wp[2] as f32; w * h];
    let mut centers = Vec::new();
    for row in 0..4usize {
        for col in 0..5usize {
            let idx = row * 5 + col;
            let cx = 24.0 + (col as f64) * 28.0;
            let cy = 24.0 + (row as f64) * 26.0;
            let dab = if idx < 12 { 0.55 } else { 0.01 };
            centers.push((cx, cy, dab));
        }
    }
    for y in 8..120 {
        for x in 8..152 {
            let mut h_od = 0.09;
            let mut d_od = 0.01;
            for &(cx, cy, dab) in &centers {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                    h_od = 0.55;
                    d_od = dab;
                    break;
                }
            }
            let (pr, pg, pb) = synth_beer_lambert_pixel(&hdab, wp, h_od, d_od, 0.0);
            r[y * w + x] = pr;
            g[y * w + x] = pg;
            b[y * w + x] = pb;
        }
    }
    let ki67_rep = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_eq!(ki67_rep.ruo_notice, RUO_NOTICE);
    assert_eq!(ki67_rep.total_cells, 20);
    assert_eq!(ki67_rep.positive_cell_count, 12);
    assert!(det_fabs(ki67_rep.ki67_positive_pct.unwrap() - 60.0) < 1e-6);

    // --- Part B: ER/PR Allred (20 nuclei: 4 neg, 4 tier-1+, 6 tier-2+, 6 tier-3+) ---
    // Positive = 16/20 = 80% (> 66% => PS = 5).
    // Mean positive tier = (4*1 + 6*2 + 6*3) / 16 = 34/16 = 2.125 (1.5..2.5 => IS = 2).
    // Total Allred = 7, positive_research_flag = true!
    let mut ar = vec![wp[0] as f32; w * h];
    let mut ag = vec![wp[1] as f32; w * h];
    let mut ab = vec![wp[2] as f32; w * h];
    let tier_dabs = [
        0.01, 0.01, 0.01, 0.01, 0.20, 0.20, 0.20, 0.20, 0.45, 0.45, 0.45, 0.45, 0.45, 0.45, 0.80,
        0.80, 0.80, 0.80, 0.80, 0.80,
    ];
    for y in 8..120 {
        for x in 8..152 {
            let mut h_od = 0.09;
            let mut d_od = 0.01;
            for (i, &(cx, cy, _)) in centers.iter().enumerate() {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                    h_od = 0.55;
                    d_od = tier_dabs[i];
                    break;
                }
            }
            let (pr, pg, pb) = synth_beer_lambert_pixel(&hdab, wp, h_od, d_od, 0.0);
            ar[y * w + x] = pr;
            ag[y * w + x] = pg;
            ab[y * w + x] = pb;
        }
    }
    let allred_rep = analyze_ihc_scoring(
        &ar,
        &ag,
        &ab,
        w,
        h,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::ErPrAllred,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_eq!(allred_rep.ruo_notice, RUO_NOTICE);
    let allred = allred_rep.allred.as_ref().unwrap();
    assert_eq!(allred.ruo_notice, RUO_NOTICE);
    assert_eq!(allred.proportion_score, Some(5));
    assert_eq!(allred.intensity_score, Some(2));
    assert_eq!(allred.total_score, Some(7));
    assert_eq!(allred.positive_research_flag, Some(true));
    assert!(allred.evaluable);

    // --- Part C: HER2 Membrane Scoring (0, 1+, 2+, 3+ across 4 slides) ---
    let her2_cases = [
        (Her2Score::Zero, 0.01, 0.0_f64),      // unstained
        (Her2Score::OnePlus, 0.18, 0.50_f64),  // faint incomplete (50% arc)
        (Her2Score::TwoPlus, 0.35, 1.0_f64),   // moderate complete (100% ring)
        (Her2Score::ThreePlus, 0.75, 1.0_f64), // intense complete (100% ring)
    ];
    for &(expected_score, mem_dab, arc_frac) in &her2_cases {
        let mut hr = vec![wp[0] as f32; w * h];
        let mut hg = vec![wp[1] as f32; w * h];
        let mut hb = vec![wp[2] as f32; w * h];
        for y in 8..120 {
            for x in 8..152 {
                let mut h_od = 0.09;
                let mut d_od = 0.01;
                for &(cx, cy, _) in &centers {
                    let dx = (x as f64) - cx;
                    let dy = (y as f64) - cy;
                    let dist = det_hypot(dx, dy);
                    if dist <= 5.0 {
                        h_od = 0.60;
                        d_od = 0.01;
                        break;
                    } else if dist > 5.0 && dist <= 7.8 {
                        let ang = det_atan2(dy, dx);
                        let norm = if ang < 0.0 {
                            (ang + 2.0 * PI) / (2.0 * PI)
                        } else {
                            ang / (2.0 * PI)
                        };
                        if norm <= arc_frac {
                            d_od = mem_dab;
                        }
                        break;
                    }
                }
                let (pr, pg, pb) = synth_beer_lambert_pixel(&hdab, wp, h_od, d_od, 0.0);
                hr[y * w + x] = pr;
                hg[y * w + x] = pg;
                hb[y * w + x] = pb;
            }
        }
        let rep = analyze_ihc_scoring(
            &hr,
            &hg,
            &hb,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                membrane_ring_px: 4,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.ruo_notice, RUO_NOTICE);
        let hs = rep.her2.as_ref().unwrap();
        assert_eq!(hs.ruo_notice, RUO_NOTICE);
        assert_eq!(
            hs.score,
            expected_score,
            "HER2 expected {:?}, got {:?} (tiers={:?}, comp={:.1}%)",
            expected_score,
            hs.score,
            hs.tier_counts,
            hs.mean_membrane_completeness_pct.unwrap_or(0.0)
        );
    }

    // --- Part D: PD-L1 TPS & CPS (10 tumor cells: 4 PD-L1+; 8 immune cells: 3 PD-L1+) ---
    // Exact TPS = 4/10 = 40.0%, exact CPS = 100*(4+3)/10 = 70.0!
    let pw = 200usize;
    let ph = 140usize;
    let mut pr_buf = vec![wp[0] as f32; pw * ph];
    let mut pg_buf = vec![wp[1] as f32; pw * ph];
    let mut pb_buf = vec![wp[2] as f32; pw * ph];
    let mut class_mask = vec![0u8; pw * ph];

    // 10 large tumor nuclei (radius = 6.0 px, area ~ 113 px) + 8 small immune nuclei (radius = 3.0 px, area ~ 28 px)
    let mut pdl1_cells: Vec<(f64, f64, f64, bool, bool)> = Vec::new();
    for i in 0..10usize {
        let cx = 24.0 + ((i % 5) as f64) * 38.0;
        let cy = 28.0 + ((i / 5) as f64) * 34.0;
        pdl1_cells.push((cx, cy, 6.0, true, i < 4));
    }
    for i in 0..8usize {
        let cx = 22.0 + (i as f64) * 22.0;
        let cy = 104.0;
        pdl1_cells.push((cx, cy, 3.0, false, i < 3));
    }

    for y in 8..132 {
        for x in 8..192 {
            let mut h_od = 0.09;
            let mut d_od = 0.01;
            for &(cx, cy, nr, is_tumor, is_pos) in &pdl1_cells {
                let dist = det_hypot((x as f64) - cx, (y as f64) - cy);
                if dist <= nr {
                    h_od = 0.60;
                    class_mask[y * pw + x] = if is_tumor { 1 } else { 2 };
                    break;
                } else if is_pos && dist > nr && dist <= nr + 2.6 {
                    d_od = 0.45;
                    break;
                }
            }
            let (rr, gg, bb) = synth_beer_lambert_pixel(&hdab, wp, h_od, d_od, 0.0);
            pr_buf[y * pw + x] = rr;
            pg_buf[y * pw + x] = gg;
            pb_buf[y * pw + x] = bb;
        }
    }

    // Verify both auto morphological tumor/immune split AND explicit class_mask
    for opt_mask in [None, Some(class_mask.as_slice())] {
        let pdl1_rep = analyze_ihc_scoring(
            &pr_buf,
            &pg_buf,
            &pb_buf,
            pw,
            ph,
            None,
            opt_mask,
            &IhcScoringParams {
                mode: IhcAssayMode::PdL1,
                membrane_ring_px: 4,
                pdl1_immune_max_area_px: 55,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(pdl1_rep.ruo_notice, RUO_NOTICE);
        let ps = pdl1_rep.pdl1.as_ref().unwrap();
        assert_eq!(ps.ruo_notice, RUO_NOTICE);
        assert_eq!(ps.total_tumor_cells, 10);
        assert_eq!(ps.positive_tumor_cells, 4);
        assert_eq!(ps.total_immune_cells, 8);
        assert_eq!(ps.positive_immune_cells, 3);
        assert!(ps.evaluable);
        assert!(det_fabs(ps.tps_pct.unwrap() - 40.0) < 1e-6);
        assert!(det_fabs(ps.cps.unwrap() - 70.0) < 1e-6);
    }
}

// ===========================================================================
// 9. All 5 Brightfield Special Stains + Mandatory RUO Notice
// ===========================================================================

#[test]
fn brightfield_all_five_special_stains_and_mandatory_ruo() {
    let wp = [248.0, 248.0, 248.0];
    let w = 120usize;
    let h = 120usize;
    // Tissue box [10..110) x [10..110) = 10,000 tissue px; white glass border outside!

    // 1. Masson's Trichrome: 30% collagen fibrosis (30 rows out of 100 rows inside tissue)
    // 2. Picrosirius Red: 25% collagen fibrosis (25 rows out of 100 rows inside tissue)
    for &(preset, pos_rows, expected_pct) in &[
        (BrightfieldStainPreset::MassonsTrichrome, 30usize, 30.0_f64),
        (BrightfieldStainPreset::PicrosiriusRed, 25usize, 25.0_f64),
    ] {
        let (cols, _) = brightfield_stain_vectors(preset);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        for y in 10..110 {
            for x in 10..110 {
                let (c0, c1) = if y < 10 + pos_rows {
                    (0.65, 0.05) // target collagen stain
                } else {
                    (0.01, 0.55) // counterstain (muscle / picric acid)
                };
                let (pr, pg, pb) = synth_beer_lambert_pixel(&cols, wp, c0, c1, 0.0);
                r[y * w + x] = pr;
                g[y * w + x] = pg;
                b[y * w + x] = pb;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.ruo_notice, RUO_NOTICE);
        assert!(rep.condition_number < 10.0);
        assert!(rep.reconstruction_rmse < 1e-3);
        assert_eq!(rep.tissue_area_px, 10_000);
        assert!(
            det_fabs(rep.positive_area_pct - expected_pct) < 0.5,
            "{:?} expected {:.1}%, got {:.2}%",
            preset,
            expected_pct,
            rep.positive_area_pct
        );
    }

    // 3. Oil Red O: 12 discrete lipid droplets (radius = 4.5 px) inside tissue
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::OilRedO);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let mut droplet_px = 0usize;
        let mut centers = Vec::new();
        for row in 0..3usize {
            for col in 0..4usize {
                centers.push((25.0 + (col as f64) * 23.0, 28.0 + (row as f64) * 30.0));
            }
        }
        for y in 10..110 {
            for x in 10..110 {
                let in_drop = centers
                    .iter()
                    .any(|&(cx, cy)| det_hypot((x as f64) - cx, (y as f64) - cy) <= 4.5);
                let (c0, c1) = if in_drop {
                    droplet_px += 1;
                    (0.75, 0.05)
                } else {
                    (0.01, 0.35)
                };
                let (pr, pg, pb) = synth_beer_lambert_pixel(&cols, wp, c0, c1, 0.0);
                r[y * w + x] = pr;
                g[y * w + x] = pg;
                b[y * w + x] = pb;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset: BrightfieldStainPreset::OilRedO,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.ruo_notice, RUO_NOTICE);
        assert_eq!(rep.positive_object_count, 12);
        let expected_pct = 100.0 * (droplet_px as f64) / 10_000.0;
        assert!(det_fabs(rep.positive_area_pct - expected_pct) < 0.2);
    }

    // 4. Alizarin Red S: Mineralization % & exact Integrated OD
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::AlizarinRed);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let target_od = 0.70_f64;
        // 40x50 = 2000 mineralized pixels out of 14400 total image pixels
        for y in 30..70 {
            for x in 35..85 {
                let (pr, pg, pb) = synth_beer_lambert_pixel(&cols, wp, target_od, 0.02, 0.0);
                r[y * w + x] = pr;
                g[y * w + x] = pg;
                b[y * w + x] = pb;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset: BrightfieldStainPreset::AlizarinRed,
                area_denominator: StainAreaDenominator::TotalImage,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.ruo_notice, RUO_NOTICE);
        assert_eq!(rep.positive_area_px, 2000);
        let expected_pct = 100.0 * 2000.0 / (w * h) as f64;
        assert!(det_fabs(rep.positive_area_pct - expected_pct) < 0.1);
        let expected_iod = 2000.0 * target_od;
        assert!(
            det_fabs(rep.integrated_od - expected_iod) / expected_iod < 0.01,
            "Alizarin integrated OD {:.2} deviated from {:.2}",
            rep.integrated_od,
            expected_iod
        );
    }

    // 5. SA-beta-gal: 16 cells (6 senescent blue-teal, 10 counterstained negative => 37.5% positive cells)
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::SaBetaGal);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let mut cells = Vec::new();
        for row in 0..4usize {
            for col in 0..4usize {
                let idx = row * 4 + col;
                cells.push((
                    24.0 + (col as f64) * 24.0,
                    24.0 + (row as f64) * 24.0,
                    idx < 6,
                ));
            }
        }
        for y in 8..112 {
            for x in 8..112 {
                let mut c0 = 0.01;
                let mut c1 = 0.09; // light tissue stroma
                for &(cx, cy, is_senescent) in &cells {
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                        if is_senescent {
                            c0 = 0.72;
                            c1 = 0.12;
                        } else {
                            c0 = 0.01;
                            c1 = 0.65;
                        }
                        break;
                    }
                }
                let (pr, pg, pb) = synth_beer_lambert_pixel(&cols, wp, c0, c1, 0.0);
                r[y * w + x] = pr;
                g[y * w + x] = pg;
                b[y * w + x] = pb;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset: BrightfieldStainPreset::SaBetaGal,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.ruo_notice, RUO_NOTICE);
        assert_eq!(rep.positive_object_count, 6);
        assert_eq!(rep.total_object_count, 16);
        assert!(det_fabs(rep.positive_object_pct - 37.5) < 1e-6);
    }
}

// ===========================================================================
// 10. Unbiased Stereology: Cavalieri Volume & Gundersen CE + Optical Fractionator
// ===========================================================================

#[test]
fn stereology_cavalieri_volume_and_gundersen_ce_exact() {
    // Part A: Exact analytical verification on direct section point counts
    let pts = [10usize, 32, 50, 62, 68, 68, 62, 50, 32, 10];
    let sections: Vec<CavalieriSectionInput> = pts
        .iter()
        .enumerate()
        .map(|(i, &p)| CavalieriSectionInput {
            section_index: i,
            point_count: p,
        })
        .collect();
    let params = CavalieriParams {
        section_spacing_um: Some(40.0),
        area_per_point_um2: Some(250.0),
        shape_factor: 4.0,
        smoothness: GundersenSmoothness::M1,
        ..CavalieriParams::default()
    };
    let rep = analyze_stereology_cavalieri(&sections, &params).unwrap();
    assert_eq!(rep.ruo_notice, RUO_NOTICE);
    let sum_p: usize = pts.iter().sum();
    assert_eq!(rep.total_points, sum_p);
    let expected_vol = 40.0 * 250.0 * (sum_p as f64);
    assert!(det_fabs(rep.estimated_volume_um3 - expected_vol) < 1e-6);

    // Exact Gundersen sums A, B, C & Noise = 0.0724 * 4.0 * sqrt(10 * 444)
    let exp_a: f64 = pts.iter().map(|&p| (p * p) as f64).sum();
    let exp_b: f64 = pts.windows(2).map(|w| (w[0] * w[1]) as f64).sum();
    let exp_c: f64 = pts.windows(3).map(|w| (w[0] * w[2]) as f64).sum();
    let exp_noise = 0.0724 * 4.0 * det_sqrt(10.0 * (sum_p as f64));
    let exp_surs_m0 = ((3.0 * (exp_a - exp_noise) - 4.0 * exp_b + exp_c) / 12.0).max(0.0);
    let exp_surs_m1 = ((3.0 * (exp_a - exp_noise) - 4.0 * exp_b + exp_c) / 240.0).max(0.0);
    let exp_ce_m0 = det_sqrt(exp_noise + exp_surs_m0) / (sum_p as f64);
    let exp_ce_m1 = det_sqrt(exp_noise + exp_surs_m1) / (sum_p as f64);

    assert!(det_fabs(rep.sum_a - exp_a) < 1e-9);
    assert!(det_fabs(rep.sum_b - exp_b) < 1e-9);
    assert!(det_fabs(rep.sum_c - exp_c) < 1e-9);
    assert!(det_fabs(rep.noise_variance - exp_noise) < 1e-9);
    assert!(det_fabs(rep.ce_m0 - exp_ce_m0) < 1e-12);
    assert!(det_fabs(rep.ce_m1 - exp_ce_m1) < 1e-12);
    assert!(rep.ce_m1 <= rep.ce_m0);

    // Part B: 3D Sphere Phantom Mask Stack (R = 60 um, 12 systematic slices spaced by T = 10 um)
    let r_sphere = 60.0_f64;
    let true_vol = (4.0 / 3.0) * PI * r_sphere * r_sphere * r_sphere;
    let sec_n = 12usize;
    let t_um = 10.0_f64;
    let mw = 140usize;
    let mh = 140usize;
    let mut stack = vec![0u8; sec_n * mw * mh];
    for s in 0..sec_n {
        let z = -55.0 + (s as f64) * t_um;
        let r_slice2 = (r_sphere * r_sphere - z * z).max(0.0);
        let off = s * mw * mh;
        for y in 0..mh {
            let dy = (y as f64) - 70.0;
            for x in 0..mw {
                let dx = (x as f64) - 70.0;
                if dx * dx + dy * dy <= r_slice2 {
                    stack[off + y * mw + x] = 1;
                }
            }
        }
    }
    let mask_rep = analyze_stereology_cavalieri_masks(
        &stack,
        sec_n,
        mw,
        mh,
        &CavalieriParams {
            section_spacing_um: Some(t_um),
            pixel_size_um: Some(1.0),
            grid_spacing_px: 5.0,
            rng_seed: 777,
            smoothness: GundersenSmoothness::M1,
            ..CavalieriParams::default()
        },
    )
    .unwrap();
    assert_eq!(mask_rep.ruo_notice, RUO_NOTICE);
    let rel_err = det_fabs(mask_rep.estimated_volume_um3 - true_vol) / true_vol;
    assert!(
        rel_err < 0.03,
        "Cavalieri sphere volume error {:.3}% >= 3% (est {:.1}, true {:.1})",
        rel_err * 100.0,
        mask_rep.estimated_volume_um3,
        true_vol
    );
    assert!(mask_rep.ce_m1 > 0.0 && mask_rep.ce_m1 < 0.05);
}

#[test]
fn stereology_optical_fractionator_unbiased_tiling_and_ce() {
    // Part A: Fundamental Gundersen (1977) Unbiased Tiling Proof:
    // Tile [0, 100]^2 with 16 adjacent 25x25 Gundersen counting frames.
    // Place 40 circles of radii 0.0..4.0 including objects sitting DIRECTLY on edges & corners!
    // Every single object MUST be counted by EXACTLY ONE frame (zero edge bias, zero double counting).
    let mut frames = Vec::new();
    for gy in 0..4usize {
        for gx in 0..4usize {
            frames.push(GundersenCountingFrame {
                frame_id: format!("F{gy}_{gx}"),
                x0: (gx * 25) as f64,
                y0: (gy * 25) as f64,
                x1: ((gx + 1) * 25) as f64,
                y1: ((gy + 1) * 25) as f64,
                z_min: None,
                z_max: None,
            });
        }
    }

    let mut objects = Vec::new();
    // Objects strictly inside, on vertical seams (x=25,50,75), on horizontal seams (y=25,50,75), and on corners (50,50)
    for i in 0..40usize {
        let x = match i % 5 {
            0 => 25.0, // right on internal vertical boundary!
            1 => 50.0, // right on center boundary!
            2 => 75.0,
            3 => 12.5 + ((i / 5) as f64) * 9.0,
            _ => 37.5 + ((i / 5) as f64) * 6.0,
        };
        let y = match i % 4 {
            0 => 25.0, // right on internal horizontal boundary!
            1 => 50.0,
            2 => 75.0,
            _ => 15.0 + ((i / 4) as f64) * 7.5,
        };
        let radius = if i % 3 == 0 { 0.0 } else { 2.2 };
        objects.push(StereologyObject {
            x,
            y,
            radius,
            z: None,
        });
    }

    // Verify each individual object is counted by EXACTLY 1 frame in the tiling!
    for (oi, obj) in objects.iter().enumerate() {
        let hits = frames
            .iter()
            .filter(|f| evaluate_gundersen_frame(f, obj) == CountingFrameOutcome::Counted)
            .count();
        assert_eq!(
            hits, 1,
            "Gundersen tiling invariant violated for object #{oi} ({}, {}, r={}): counted by {hits} frames",
            obj.x, obj.y, obj.radius
        );
    }

    let tile_rep = analyze_stereology_fractionator(
        &[FractionatorSectionInput {
            section_index: 0,
            frames,
            objects,
        }],
        &FractionatorParams::default(),
    )
    .unwrap();
    assert_eq!(tile_rep.ruo_notice, RUO_NOTICE);
    assert_eq!(tile_rep.total_counted_q, 40);
    assert!(det_fabs(tile_rep.estimated_total_n - 40.0) < 1e-9);

    // Part B: Multi-section Optical Fractionator with ssf=0.1, asf=0.25, hsf=0.5 & Z-disector gate (2, 12]
    let sec_q_targets = [8usize, 14, 18, 22, 20, 16, 12, 10]; // sum Q^- = 120
    let mut frac_sections = Vec::new();
    for (si, &q_target) in sec_q_targets.iter().enumerate() {
        let frame = GundersenCountingFrame {
            frame_id: format!("S{si}_F0"),
            x0: 10.0,
            y0: 10.0,
            x1: 60.0,
            y1: 60.0,
            z_min: Some(2.0),
            z_max: Some(12.0),
        };
        let mut objs = Vec::new();
        for k in 0..q_target {
            objs.push(StereologyObject {
                x: 16.0 + ((k % 6) as f64) * 6.5,
                y: 16.0 + ((k / 6) as f64) * 8.0,
                radius: 1.5,
                z: Some(6.0), // inside optical disector (2, 12]
            });
        }
        // Add 2 objects touching forbidden left & bottom lines (MUST be excluded!)
        objs.push(StereologyObject {
            x: 10.5,
            y: 30.0,
            radius: 1.5,
            z: Some(6.0),
        });
        objs.push(StereologyObject {
            x: 30.0,
            y: 59.5,
            radius: 1.5,
            z: Some(6.0),
        });
        // Add 2 objects outside Z-disector guard zones (z = 2.0 on top plane, z = 14.0 below)
        objs.push(StereologyObject {
            x: 35.0,
            y: 35.0,
            radius: 1.0,
            z: Some(2.0),
        });
        objs.push(StereologyObject {
            x: 35.0,
            y: 35.0,
            radius: 1.0,
            z: Some(14.0),
        });

        frac_sections.push(FractionatorSectionInput {
            section_index: si,
            frames: vec![frame],
            objects: objs,
        });
    }

    let frac_params = FractionatorParams {
        ssf: 0.1,
        asf: 0.25,
        hsf: 0.5,
        smoothness: GundersenSmoothness::M1,
    };
    let rep = analyze_stereology_fractionator(&frac_sections, &frac_params).unwrap();
    assert_eq!(rep.ruo_notice, RUO_NOTICE);
    assert_eq!(rep.total_counted_q, 120);
    assert_eq!(rep.excluded_by_forbidden_line, 16);
    assert_eq!(rep.excluded_by_z_disector, 16);
    let expected_n = 120.0 / (0.1 * 0.25 * 0.5); // 9600.0
    assert!(det_fabs(rep.estimated_total_n - expected_n) < 1e-6);
    assert!(det_fabs(rep.ce_schmitz_hof - (1.0 / det_sqrt(120.0))) < 1e-12);
    assert!(rep.ce_gundersen_m1 >= rep.ce_schmitz_hof);
    assert!(rep.ce_gundersen_m0 >= rep.ce_gundersen_m1);
}

// ===========================================================================
// 11. Degenerate / NaN / ±Inf Safety Across All Assays
// ===========================================================================

#[test]
fn degenerate_and_nan_inf_inputs_never_panic() {
    let w = 24usize;
    let h = 24usize;
    let mut dirty = vec![100.0_f32; w * h];
    dirty[0] = f32::NAN;
    dirty[1] = f32::INFINITY;
    dirty[2] = f32::NEG_INFINITY;

    let kb = analyze_kirby_bauer(&dirty, w, h, &KirbyBauerParams::default()).unwrap();
    assert_eq!(kb.disk_count, 0);

    let vp = analyze_viral_plaque(&dirty, w, h, &ViralPlaqueParams::default()).unwrap();
    assert_eq!(vp.wells[0].plaque_count, 0);

    let xg = analyze_colony_screening_xgal(
        &dirty,
        &dirty,
        &dirty,
        w,
        h,
        &ColonyScreeningParams::default(),
    )
    .unwrap();
    assert_eq!(xg.total_colonies, 0);

    let gfp = analyze_colony_screening_gfp(&dirty, &dirty, w, h, &ColonyScreeningParams::default())
        .unwrap();
    assert_eq!(gfp.total_colonies, 0);

    let eli = analyze_elispot(&[&dirty], w, h, &EliSpotParams::default()).unwrap();
    assert_eq!(eli.wells[0].channels[0].spot_count, 0);

    let hemo = analyze_hemocytometer(
        &dirty,
        &dirty,
        &dirty,
        w,
        h,
        &HemocytometerParams::default(),
    )
    .unwrap();
    assert_eq!(hemo.total_cell_count, 0);
    assert!(hemo.viability_pct.is_finite());

    let tw = analyze_transwell_invasion(&dirty, w, h, &TranswellInvasionParams::default()).unwrap();
    assert_eq!(tw.invading_cell_count, 0);

    let org = analyze_organoid_viability(
        &dirty,
        &dirty,
        None,
        w,
        h,
        &OrganoidViabilityParams::default(),
    )
    .unwrap();
    assert!(!org.detected);

    let ihc = analyze_ihc_scoring(
        &dirty,
        &dirty,
        &dirty,
        w,
        h,
        None,
        None,
        &IhcScoringParams::default(),
    )
    .unwrap();
    assert_eq!(ihc.ruo_notice, RUO_NOTICE);
    assert_eq!(ihc.total_cells, 0);

    let bf = analyze_brightfield_stain(
        &dirty,
        &dirty,
        &dirty,
        w,
        h,
        &BrightfieldStainParams::default(),
    )
    .unwrap();
    assert_eq!(bf.ruo_notice, RUO_NOTICE);
    assert_eq!(bf.positive_area_px, 0);

    // Zero dimensions & invalid parameters return Err cleanly
    assert!(analyze_kirby_bauer(&[], 0, 0, &KirbyBauerParams::default()).is_err());
    assert!(analyze_stereology_cavalieri(&[], &CavalieriParams::default()).is_err());
    assert!(analyze_stereology_fractionator(&[], &FractionatorParams::default()).is_err());
}

// ===========================================================================
// 12. Native <-> WASM 0-Bit Golden SHA-256 Parity Fixtures
// ===========================================================================

#[test]
fn native_wasm_golden_sha256_parity_fixtures() {
    // Fixture 1: Kirby-Bauer (120x120, 1 disk at (60, 60), true halo = 16.0 mm at 0.2 mm/px)
    let kw = 120usize;
    let kh = 120usize;
    let mut kb_img = vec![160.0_f32; kw * kh];
    for y in 0..kh {
        for x in 0..kw {
            let r = det_hypot((x as f64) - 60.0, (y as f64) - 60.0);
            if r <= 15.0 {
                kb_img[y * kw + x] = 240.0;
            } else if r <= 40.0 {
                kb_img[y * kw + x] = 40.0;
            }
        }
    }
    let kb_rep = analyze_kirby_bauer(
        &kb_img,
        kw,
        kh,
        &KirbyBauerParams {
            pixel_size_mm: 0.2,
            disk_diameter_mm: 6.0,
            max_halo_radius_mm: 11.0,
            disks: vec![KirbyBauerDiskSpec {
                disk_id: "D1".into(),
                antibiotic_name: Some("AMP".into()),
                center_x: 60.0,
                center_y: 60.0,
                disk_diameter_mm: Some(6.0),
                breakpoints: Some(KirbyBauerBreakpoints {
                    resistant_max_mm: 13.0,
                    susceptible_min_mm: 18.0,
                }),
            }],
            ..KirbyBauerParams::default()
        },
    )
    .unwrap();
    assert!(det_fabs(kb_rep.disks[0].halo_diameter_mm - 16.0) < 0.25);

    // Fixture 2: Viral Plaque (100x100 single dish, 6 plaques at 1e-4 dilution, 0.2 mL => 3.0e5 PFU/mL)
    let vw = 100usize;
    let vh = 100usize;
    let mut vp_img = vec![20.0_f32; vw * vh];
    for &(px, py) in &[
        (35.0, 35.0),
        (50.0, 35.0),
        (65.0, 35.0),
        (35.0, 62.0),
        (50.0, 62.0),
        (65.0, 62.0),
    ] {
        paint_disk_f32(&mut vp_img, vw, vh, px, py, 3.2, 220.0);
    }
    let vp_rep = analyze_viral_plaque(
        &vp_img,
        vw,
        vh,
        &ViralPlaqueParams {
            single_dish_dilution_fraction: 1e-4,
            single_dish_inoculum_volume_ml: 0.2,
            ..ViralPlaqueParams::default()
        },
    )
    .unwrap();
    assert_eq!(vp_rep.wells[0].plaque_count, 6);
    assert!(det_fabs(vp_rep.overall_mean_pfu_per_ml - 3.0e5) < 1e-3);

    // Fixture 3: Organoid Core-Shell (100x100, R=36, core_frac=0.50)
    let ow = 100usize;
    let oh = 100usize;
    let mut o_cal = vec![10.0_f32; ow * oh];
    let mut o_pi = vec![10.0_f32; ow * oh];
    for y in 0..oh {
        for x in 0..ow {
            let r = det_hypot((x as f64) - 50.0, (y as f64) - 50.0);
            if r <= 36.0 {
                if r <= 18.0 {
                    o_cal[y * ow + x] = 40.0;
                    o_pi[y * ow + x] = 520.0;
                } else {
                    o_cal[y * ow + x] = 600.0;
                    o_pi[y * ow + x] = 30.0;
                }
            }
        }
    }
    let org_rep = analyze_organoid_viability(
        &o_cal,
        &o_pi,
        None,
        ow,
        oh,
        &OrganoidViabilityParams {
            pixel_size_um: 2.0,
            num_radial_bins: 20,
            ..OrganoidViabilityParams::default()
        },
    )
    .unwrap();
    assert!(det_fabs(org_rep.necrotic_core_radius_fraction - 0.50) < 0.04);

    // Fixture 4: Brightfield Masson's Trichrome (80x80, quantized integer RGB for 0-bit JS/Rust parity)
    let bw = 80usize;
    let bh = 80usize;
    let mut br = vec![248.0_f32; bw * bh];
    let mut bg = vec![248.0_f32; bw * bh];
    let mut bb = vec![248.0_f32; bw * bh];
    for y in 10..70 {
        for x in 10..70 {
            if y < 28 {
                // Blue collagen (18/60 = 30.0% fibrosis)
                br[y * bw + x] = 75.0;
                bg[y * bw + x] = 102.0;
                bb[y * bw + x] = 212.0;
            } else {
                // Red muscle/cytoplasm
                br[y * bw + x] = 218.0;
                bg[y * bw + x] = 97.0;
                bb[y * bw + x] = 107.0;
            }
        }
    }
    let bf_rep = analyze_brightfield_stain(
        &br,
        &bg,
        &bb,
        bw,
        bh,
        &BrightfieldStainParams {
            preset: BrightfieldStainPreset::MassonsTrichrome,
            ..BrightfieldStainParams::default()
        },
    )
    .unwrap();
    assert_eq!(bf_rep.ruo_notice, RUO_NOTICE);
    assert!(det_fabs(bf_rep.positive_area_pct - 30.0) < 0.5);

    // Fixture 5: Cavalieri + Optical Fractionator deterministic SHA-256
    let cav_sections: Vec<CavalieriSectionInput> = [12usize, 28, 44, 52, 44, 28, 12]
        .iter()
        .enumerate()
        .map(|(i, &p)| CavalieriSectionInput {
            section_index: i,
            point_count: p,
        })
        .collect();
    let cav_rep = analyze_stereology_cavalieri(
        &cav_sections,
        &CavalieriParams {
            section_spacing_um: Some(50.0),
            area_per_point_um2: Some(100.0),
            shape_factor: 4.0,
            smoothness: GundersenSmoothness::M1,
            ..CavalieriParams::default()
        },
    )
    .unwrap();
    assert_eq!(cav_rep.ruo_notice, RUO_NOTICE);

    let frac_rep = analyze_stereology_fractionator(
        &[
            FractionatorSectionInput {
                section_index: 0,
                frames: vec![GundersenCountingFrame {
                    frame_id: "F0".into(),
                    x0: 0.0,
                    y0: 0.0,
                    x1: 50.0,
                    y1: 50.0,
                    z_min: Some(2.0),
                    z_max: Some(12.0),
                }],
                objects: vec![
                    StereologyObject {
                        x: 15.0,
                        y: 15.0,
                        radius: 2.0,
                        z: Some(5.0),
                    },
                    StereologyObject {
                        x: 35.0,
                        y: 25.0,
                        radius: 2.0,
                        z: Some(8.0),
                    },
                    StereologyObject {
                        x: 0.5,
                        y: 20.0,
                        radius: 2.0,
                        z: Some(5.0),
                    }, // excluded left forbidden line
                ],
            },
            FractionatorSectionInput {
                section_index: 1,
                frames: vec![GundersenCountingFrame {
                    frame_id: "F1".into(),
                    x0: 0.0,
                    y0: 0.0,
                    x1: 50.0,
                    y1: 50.0,
                    z_min: Some(2.0),
                    z_max: Some(12.0),
                }],
                objects: vec![StereologyObject {
                    x: 25.0,
                    y: 25.0,
                    radius: 2.0,
                    z: Some(7.0),
                }],
            },
        ],
        &FractionatorParams {
            ssf: 0.2,
            asf: 0.25,
            hsf: 0.5,
            smoothness: GundersenSmoothness::M1,
        },
    )
    .unwrap();
    assert_eq!(frac_rep.ruo_notice, RUO_NOTICE);
    assert_eq!(frac_rep.total_counted_q, 3);
    assert!(det_fabs(frac_rep.estimated_total_n - 120.0) < 1e-9);

    // Deterministic replay check + print golden hashes when run with --nocapture
    let kb_rep2 = analyze_kirby_bauer(
        &kb_img,
        kw,
        kh,
        &KirbyBauerParams {
            pixel_size_mm: 0.2,
            disk_diameter_mm: 6.0,
            max_halo_radius_mm: 11.0,
            disks: vec![KirbyBauerDiskSpec {
                disk_id: "D1".into(),
                antibiotic_name: Some("AMP".into()),
                center_x: 60.0,
                center_y: 60.0,
                disk_diameter_mm: Some(6.0),
                breakpoints: Some(KirbyBauerBreakpoints {
                    resistant_max_mm: 13.0,
                    susceptible_min_mm: 18.0,
                }),
            }],
            ..KirbyBauerParams::default()
        },
    )
    .unwrap();
    assert_eq!(kb_rep.report_sha256, kb_rep2.report_sha256);

    // Pin exact 0-bit golden SHA-256 hashes (matched bit-for-bit in v2-micro-path-parity.test.ts)
    assert_eq!(
        kb_rep.report_sha256,
        "68b238b08b0db2f8d2d203e425c6d58dccef408713ab78312df994b5ac7033e4"
    );
    assert_eq!(
        vp_rep.report_sha256,
        "b2a84be9db080147ea585d0ca8b9159e3b17c7bb69199e36a3870cb82e8d90f9"
    );
    assert_eq!(
        org_rep.report_sha256,
        "6f1a47a78c06f7097d076597928107b2c64123b051726f69d5839817d233ab3d"
    );
    assert_eq!(
        bf_rep.report_sha256,
        "883670ebed46dbcabe827674d4f64be7d6262ea317716924da7a7f4199069c58"
    );
    assert_eq!(
        cav_rep.report_sha256,
        "6739b5145a4b478f0a4d17c124e0a3398958f36b2672b264065be15182308a73"
    );
    assert_eq!(
        frac_rep.report_sha256,
        "bf0ac078bbd6f6c79c9ec47d47d52dd8de6f8ce9849ddce5468695da6422ad86"
    );
}
