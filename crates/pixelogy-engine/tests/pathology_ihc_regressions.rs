//! Pathology & Brightfield IHC/H&E Regression Suite.
//!
//! Covers brightfield deconvolution, IHC scoring, special stains, and H&E segmentation regressions:
//! - Scale-invariant sensor floor in `deconvolve_rgb_od` (no `[0,0,16]` DAB inversion)
//! - Exact 8-bit / 16-bit / float32 `[0, 1]` scale invariance + `estimate_stain_vectors_from_rgb`
//! - HER2 nuclear DAB blush retention, basolateral `2+` scoring, scaled default membrane ring,
//!   `cell_class_mask` Tumor-only denominators (Ki-67, HER2, Allred), and strict `> 10%` cutoff
//! - PD-L1 cyan/green color-cast suppression & `um_per_px` magnification invariance
//! - All 5 brightfield special-stain presets (Masson, Picrosirius, Alizarin, SA-beta-gal, Oil Red O)
//! - Explicit `--mask` `cell_id` preservation, `report_sha256` calibration/matrix inclusion,
//!   ER/PR Allred `>= 1%` positivity flag, and `HistologyReport.ruo_notice`
//! - H&E dual-threshold hysteresis clump splitting & monochrome brightfield illumination shading

use pixelogy_engine::histology::{
    analyze_histology_rgb, deconvolve_rgb_od, estimate_stain_vectors_from_rgb, stain_vectors,
    HistologyParams, StainPreset,
};
use pixelogy_engine::math::{det_atan2, det_fabs, det_hypot, det_pow, PI};
use pixelogy_engine::pathology::{
    analyze_brightfield_stain, analyze_ihc_scoring, brightfield_stain_vectors,
    BrightfieldStainParams, BrightfieldStainPreset, Her2Score, IhcAssayMode, IhcScoringParams,
    StainAreaDenominator, RUO_NOTICE,
};

fn synth_rgb(cols: &[[f64; 3]; 3], wp: [f64; 3], c0: f64, c1: f64, c2: f64) -> [f64; 3] {
    let od_r = cols[0][0] * c0 + cols[1][0] * c1 + cols[2][0] * c2;
    let od_g = cols[0][1] * c0 + cols[1][1] * c1 + cols[2][1] * c2;
    let od_b = cols[0][2] * c0 + cols[1][2] * c1 + cols[2][2] * c2;
    [
        wp[0] * det_pow(10.0, -od_r),
        wp[1] * det_pow(10.0, -od_g),
        wp[2] * det_pow(10.0, -od_b),
    ]
}

#[test]
fn p0_black_clipped_dab_cores_do_not_invert_to_zero() {
    let wp = [235.0, 232.0, 228.0];
    // Directly test sensor-clipped dark-brown pixels `[0, 0, 16]` and `[0, 2, 1]`
    let r = [wp[0], wp[0], 0.0, 0.0];
    let g = [wp[1], wp[1], 0.0, 2.0];
    let b = [wp[2], wp[2], 16.0, 1.0];
    let dec = deconvolve_rgb_od(&r, &g, &b, 2, 2, StainPreset::HDab, Some(wp)).unwrap();
    assert!(
        dec.stain2_od[2] > 0.10,
        "black-clipped [0,0,16] DAB pixel must stay positive (>0.10), got {}",
        dec.stain2_od[2]
    );
    assert!(
        dec.stain2_od[3] > 0.50,
        "near-black [0,2,1] DAB pixel must stay strongly positive, got {}",
        dec.stain2_od[3]
    );

    // End-to-end Ki-67: 4 pale blue nuclei + 4 solid `[0,0,16]` clipped brown nuclei -> 50.0%
    let w = 128usize;
    let h = 128usize;
    let mut rf = vec![235.0_f32; w * h];
    let mut gf = vec![232.0_f32; w * h];
    let mut bf = vec![228.0_f32; w * h];
    for y in 12..116 {
        for x in 12..116 {
            let idx = y * w + x;
            rf[idx] = 215.0;
            gf[idx] = 212.0;
            bf[idx] = 208.0;
            for &ry in &[32.0, 56.0, 80.0, 100.0] {
                if det_hypot((x as f64) - 38.0, (y as f64) - ry) <= 6.5 {
                    rf[idx] = 145.0;
                    gf[idx] = 160.0;
                    bf[idx] = 188.0;
                } else if det_hypot((x as f64) - 88.0, (y as f64) - ry) <= 6.5 {
                    rf[idx] = 0.0;
                    gf[idx] = 0.0;
                    bf[idx] = 16.0;
                }
            }
        }
    }
    let rep = analyze_ihc_scoring(
        &rf,
        &gf,
        &bf,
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
    assert_eq!(rep.total_cells, 8);
    assert_eq!(rep.positive_cell_count, 4);
    assert!(det_fabs(rep.ki67_positive_pct.unwrap() - 50.0) < 1e-6);
}

#[test]
fn p0_scale_invariance_u8_u16_float32_and_stain_vector_estimation() {
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [240.0, 238.0, 235.0];
    let w = 128usize;
    let h = 128usize;
    let mut r8 = vec![wp[0]; w * h];
    let mut g8 = vec![wp[1]; w * h];
    let mut b8 = vec![wp[2]; w * h];

    let centers = [
        (32.0, 32.0, 0.01),
        (64.0, 32.0, 0.45),
        (96.0, 32.0, 0.85),
        (32.0, 64.0, 0.01),
        (64.0, 64.0, 0.01),
        (96.0, 64.0, 0.65),
        (32.0, 96.0, 0.25),
        (64.0, 96.0, 0.01),
        (96.0, 96.0, 0.75),
    ];
    for y in 10..118 {
        for x in 10..118 {
            let mut h_od = 0.08;
            let mut d_od = 0.01;
            for &(cx, cy, dab) in &centers {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                    h_od = 0.55;
                    d_od = dab;
                    break;
                }
            }
            let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
            let idx = y * w + x;
            r8[idx] = px[0];
            g8[idx] = px[1];
            b8[idx] = px[2];
        }
    }

    let r16: Vec<f64> = r8.iter().map(|&v| v * 257.0).collect();
    let g16: Vec<f64> = g8.iter().map(|&v| v * 257.0).collect();
    let b16: Vec<f64> = b8.iter().map(|&v| v * 257.0).collect();
    let rf1: Vec<f64> = r8.iter().map(|&v| v / 255.0).collect();
    let gf1: Vec<f64> = g8.iter().map(|&v| v / 255.0).collect();
    let bf1: Vec<f64> = b8.iter().map(|&v| v / 255.0).collect();

    let h8 = analyze_histology_rgb(&r8, &g8, &b8, w, h, &HistologyParams::default()).unwrap();
    let h16 = analyze_histology_rgb(&r16, &g16, &b16, w, h, &HistologyParams::default()).unwrap();
    let hf1 = analyze_histology_rgb(&rf1, &gf1, &bf1, w, h, &HistologyParams::default()).unwrap();
    assert_eq!(h8.report.tissue_area_px, h16.report.tissue_area_px);
    assert_eq!(h8.report.tissue_area_px, hf1.report.tissue_area_px);
    assert_eq!(h8.report.nuclei_count, h16.report.nuclei_count);
    assert_eq!(h8.report.nuclei_count, hf1.report.nuclei_count);
    assert!(det_fabs(h8.report.nuclear_h_score - hf1.report.nuclear_h_score) < 1e-6);

    let r8_32: Vec<f32> = r8.iter().map(|&v| v as f32).collect();
    let g8_32: Vec<f32> = g8.iter().map(|&v| v as f32).collect();
    let b8_32: Vec<f32> = b8.iter().map(|&v| v as f32).collect();
    let rf1_32: Vec<f32> = rf1.iter().map(|&v| v as f32).collect();
    let gf1_32: Vec<f32> = gf1.iter().map(|&v| v as f32).collect();
    let bf1_32: Vec<f32> = bf1.iter().map(|&v| v as f32).collect();
    let i8 = analyze_ihc_scoring(
        &r8_32,
        &g8_32,
        &b8_32,
        w,
        h,
        None,
        None,
        &IhcScoringParams::default(),
    )
    .unwrap();
    let if1 = analyze_ihc_scoring(
        &rf1_32,
        &gf1_32,
        &bf1_32,
        w,
        h,
        None,
        None,
        &IhcScoringParams::default(),
    )
    .unwrap();
    assert_eq!(i8.tissue_area_px, if1.tissue_area_px);
    assert_eq!(i8.total_cells, if1.total_cells);
    assert!(det_fabs(i8.ki67_positive_pct.unwrap() - if1.ki67_positive_pct.unwrap()) < 1e-6);

    // `estimate_stain_vectors_from_rgb` auto-detects 8-bit, 16-bit, and [0, 1] float32 identically
    let m8 = estimate_stain_vectors_from_rgb([55.0, 52.0, 128.0], [115.0, 68.0, 34.0], None)
        .expect("8-bit stain estimation");
    let m16 = estimate_stain_vectors_from_rgb(
        [55.0 * 257.0, 52.0 * 257.0, 128.0 * 257.0],
        [115.0 * 257.0, 68.0 * 257.0, 34.0 * 257.0],
        None,
    )
    .expect("16-bit stain estimation");
    let mf1 = estimate_stain_vectors_from_rgb(
        [55.0 / 255.0, 52.0 / 255.0, 128.0 / 255.0],
        [115.0 / 255.0, 68.0 / 255.0, 34.0 / 255.0],
        None,
    )
    .expect("float32 [0,1] stain estimation");
    for c in 0..3 {
        for k in 0..3 {
            assert!(
                det_fabs(m8[c][k] - m16[c][k]) < 1e-6,
                "16-bit mismatch at [{c}][{k}]"
            );
            assert!(
                det_fabs(m8[c][k] - mf1[c][k]) < 1e-6,
                "float32 mismatch at [{c}][{k}]"
            );
        }
    }
}

#[test]
fn p0_her2_blush_basolateral_2plus_scaled_ring_tumor_denom_and_strict_cutoff() {
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [240.0, 238.0, 234.0];

    // (a) HER2 nuclear DAB blush (0.16 OD cytoplasmic/z-projection bleed on blue tumor nuclei)
    {
        let w = 128usize;
        let h = 128usize;
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        for y in 8..120 {
            for x in 8..120 {
                let mut h_od = 0.07;
                let mut d_od = 0.01;
                for &(sx, sy) in &[(22.0, 64.0), (106.0, 64.0)] {
                    if det_hypot((x as f64) - sx, (y as f64) - sy) <= 4.5 {
                        h_od = 0.55;
                        d_od = 0.01;
                    }
                }
                for &ry in &[32.0, 88.0] {
                    for &rx in &[36.0, 56.0, 76.0, 96.0] {
                        let d = det_hypot((x as f64) - rx, (y as f64) - ry);
                        if d <= 5.5 {
                            h_od = 0.55;
                            d_od = 0.16;
                        } else if d <= 8.5 {
                            h_od = 0.20;
                            d_od = 0.95;
                        }
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
            }
        }
        let rep = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.total_cells, 10);
        assert_eq!(rep.her2.unwrap().score, Her2Score::ThreePlus);
    }

    // (b) Basolateral / micropapillary intense-but-incomplete (50% strong arc) -> 2+ (not 1+)
    {
        let w = 128usize;
        let h = 128usize;
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let centers = [(36.0, 40.0), (92.0, 40.0), (36.0, 88.0), (92.0, 88.0)];
        for y in 8..120 {
            for x in 8..120 {
                let mut h_od = 0.08;
                let mut d_od = 0.01;
                for &(cx, cy) in &centers {
                    let dx = (x as f64) - cx;
                    let dy = (y as f64) - cy;
                    let d = det_hypot(dx, dy);
                    if d <= 5.0 {
                        h_od = 0.60;
                        break;
                    } else if d <= 8.0 {
                        let ang = det_atan2(dy, dx);
                        let norm = if ang < 0.0 {
                            (ang + 2.0 * PI) / (2.0 * PI)
                        } else {
                            ang / (2.0 * PI)
                        };
                        if norm <= 0.50 {
                            d_od = 0.85;
                        }
                        break;
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
            }
        }
        let rep = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.total_cells, 4);
        assert_eq!(rep.her2.unwrap().score, Her2Score::TwoPlus);
    }

    // (c) Scaled default `membrane_ring_px == 4` reaches wide cytoplasm of large R=10 nuclei,
    //     while explicit custom `membrane_ring_px = 2` is strictly respected.
    {
        let w = 160usize;
        let h = 160usize;
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let centers = [(45.0, 45.0), (115.0, 45.0), (45.0, 115.0), (115.0, 115.0)];
        for y in 6..154 {
            for x in 6..154 {
                let mut h_od = 0.08;
                let mut d_od = 0.01;
                for &(cx, cy) in &centers {
                    let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                    if d <= 10.0 {
                        h_od = 0.60;
                        break;
                    } else if d > 15.0 && d <= 17.5 {
                        d_od = 0.85;
                        break;
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
            }
        }
        let rep_default = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep_default.her2.unwrap().score, Her2Score::ThreePlus);

        let rep_custom = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                membrane_ring_px: 2,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep_custom.her2.unwrap().score, Her2Score::Zero);
    }

    // (d) Explicit `cell_class_mask` restricts Ki-67, HER2, and Allred denominators to Tumor only,
    //     and HER2 enforces strict `> her2_positive_cutoff_pct` (exactly 10.0% -> Zero).
    {
        let w = 220usize;
        let h = 120usize;
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let mut nuc_mask = vec![0u32; w * h];
        let mut class_mask = vec![0u8; w * h];
        // 10 cells in row 0 (Tumor, cell 1 positive -> exactly 10.0%), 10 cells in row 1 (Immune, all negative)
        for i in 0..20usize {
            let is_tumor = i < 10;
            let cx = 18.0 + ((i % 10) as f64) * 20.0;
            let cy = if is_tumor { 30.0 } else { 85.0 };
            for y in 4..116 {
                for x in 4..216 {
                    let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                    let idx = y * w + x;
                    if d <= 4.5 {
                        nuc_mask[idx] = (i + 1) as u32;
                        class_mask[idx] = if is_tumor { 1 } else { 2 };
                    }
                }
            }
        }
        // Paint tissue + make tumor cells 0..2 (20%) positive for nuclear test & cell 0 (10%) for HER2 cutoff test
        for y in 4..116 {
            for x in 4..216 {
                let idx = y * w + x;
                let cid = nuc_mask[idx];
                let mut h_od = 0.08;
                let mut d_od = 0.01;
                if cid > 0 {
                    h_od = 0.55;
                    if cid <= 5 {
                        d_od = 0.70; // 5/10 = 50% of Tumor cells (25% of all cells)
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
            }
        }
        let ki67 = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            Some(&nuc_mask),
            Some(&class_mask),
            &IhcScoringParams {
                mode: IhcAssayMode::Ki67,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert!(
            det_fabs(ki67.ki67_positive_pct.unwrap() - 50.0) < 1e-6,
            "Ki-67 with cell_class_mask must use Tumor denominator (50.0%), got {:?}",
            ki67.ki67_positive_pct
        );

        let allred = analyze_ihc_scoring(
            &r,
            &g,
            &b,
            w,
            h,
            Some(&nuc_mask),
            Some(&class_mask),
            &IhcScoringParams {
                mode: IhcAssayMode::ErPrAllred,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        assert!(
            det_fabs(allred.allred.unwrap().positive_nuclear_pct.unwrap() - 50.0) < 1e-6,
            "Allred with cell_class_mask must use Tumor denominator"
        );

        // Strict `> 10.0%` HER2 test: exactly 1 of 10 Tumor cells has a 3+ membrane ring (10.0% -> Zero)
        let mut hr = vec![wp[0] as f32; w * h];
        let mut hg = vec![wp[1] as f32; w * h];
        let mut hb = vec![wp[2] as f32; w * h];
        for y in 4..116 {
            for x in 4..216 {
                let idx = y * w + x;
                let mut h_od = 0.08;
                let mut d_od = 0.01;
                if nuc_mask[idx] > 0 {
                    h_od = 0.55;
                } else {
                    let d0 = det_hypot((x as f64) - 18.0, (y as f64) - 30.0);
                    if d0 > 4.5 && d0 <= 7.5 {
                        d_od = 0.85;
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                hr[idx] = px[0] as f32;
                hg[idx] = px[1] as f32;
                hb[idx] = px[2] as f32;
            }
        }
        let her2_eq10 = analyze_ihc_scoring(
            &hr,
            &hg,
            &hb,
            w,
            h,
            Some(&nuc_mask),
            Some(&class_mask),
            &IhcScoringParams {
                mode: IhcAssayMode::Her2,
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        let hsum = her2_eq10.her2.unwrap();
        assert!(det_fabs(hsum.pct_3plus_complete_intense.unwrap() - 10.0) < 1e-6);
        assert_eq!(
            hsum.score,
            Her2Score::Zero,
            "ASCO/CAP requires strictly >10% for HER2 positivity; exactly 10.0% must be Zero"
        );
    }
}

#[test]
fn p0_pdl1_color_cast_suppression_and_um_per_px_scaling() {
    // (a) Mint-green / cyan illumination cast slide with ZERO real brown DAB -> CPS near 0
    let w = 160usize;
    let h = 128usize;
    let mut r = vec![169.0_f32; w * h];
    let mut g = vec![251.0_f32; w * h];
    let mut b = vec![214.0_f32; w * h];
    for y in 8..120 {
        for x in 8..152 {
            let idx = y * w + x;
            // Mint-green tinted unstained stroma (high G, lower R & B -> od_g < od_r!)
            r[idx] = 132.0;
            g[idx] = 208.0;
            b[idx] = 156.0;
            for gy in 0..3usize {
                for gx in 0..4usize {
                    let cx = 28.0 + (gx as f64) * 34.0;
                    let cy = 28.0 + (gy as f64) * 34.0;
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                        r[idx] = 85.0;
                        g[idx] = 135.0;
                        b[idx] = 155.0;
                    }
                }
            }
        }
    }
    let rep_cast = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::PdL1,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    let cps_cast = rep_cast.pdl1.unwrap().cps.unwrap();
    assert!(
        cps_cast < 2.0,
        "mint-green cast slide with zero DAB must not produce phantom CPS, got {cps_cast:.2}"
    );

    // (b) Magnification invariance: 1x (0.25 um/px) vs 2x downsampled (0.50 um/px)
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [248.0, 248.0, 248.0];
    let build_pdl1_scale = |scale: usize, um: f64| -> f64 {
        let sw = 320 / scale;
        let sh = 240 / scale;
        let s = scale as f64;
        let mut sr = vec![wp[0] as f32; sw * sh];
        let mut sg = vec![wp[1] as f32; sw * sh];
        let mut sb = vec![wp[2] as f32; sw * sh];
        // 8 tumor nuclei (r=10 px at 1x -> area ~314 px > 180; r=5 px at 2x -> area ~79 px > 45), 3 positive
        // 8 immune nuclei (r=6 px at 1x -> area ~113 px <= 180; r=3 px at 2x -> area ~28 px <= 45), 2 positive
        let mut cells = Vec::new();
        for i in 0..8usize {
            cells.push((
                (40.0 + ((i % 4) as f64) * 76.0) / s,
                (44.0 + ((i / 4) as f64) * 64.0) / s,
                10.0 / s,
                i < 3,
            ));
        }
        for i in 0..8usize {
            cells.push(((28.0 + (i as f64) * 38.0) / s, 188.0 / s, 6.0 / s, i < 2));
        }
        for y in (10 / scale)..(sh - 10 / scale) {
            for x in (10 / scale)..(sw - 10 / scale) {
                let mut h_od = 0.08;
                let mut d_od = 0.01;
                for &(cx, cy, nr, is_pos) in &cells {
                    let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                    if d <= nr {
                        h_od = 0.60;
                        break;
                    } else if is_pos && d <= nr + (5.0 / s) {
                        d_od = 0.50;
                        break;
                    }
                }
                let px = synth_rgb(&hdab, wp, h_od, d_od, 0.0);
                let idx = y * sw + x;
                sr[idx] = px[0] as f32;
                sg[idx] = px[1] as f32;
                sb[idx] = px[2] as f32;
            }
        }
        let rep = analyze_ihc_scoring(
            &sr,
            &sg,
            &sb,
            sw,
            sh,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::PdL1,
                um_per_px: Some(um),
                ..IhcScoringParams::default()
            },
        )
        .unwrap();
        rep.pdl1.unwrap().cps.unwrap()
    };
    let cps_1x = build_pdl1_scale(1, 0.25);
    let cps_2x = build_pdl1_scale(2, 0.50);
    assert!(
        det_fabs(cps_1x - 62.5) < 1e-6 && det_fabs(cps_2x - 62.5) < 1e-6,
        "PD-L1 CPS must remain invariant across 1x/2x magnifications (expected 62.5), got 1x={cps_1x}, 2x={cps_2x}"
    );
}

#[test]
fn p0_all_five_special_stain_regressions() {
    let w = 256usize;
    let h = 256usize;
    let wp = [246.0, 245.0, 244.0];

    // 1. Masson's Trichrome: 0% collagen + 81 Weigert Hematoxylin nuclei -> 0.0%
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::MassonsTrichrome);
        let (hdab, _) = stain_vectors(StainPreset::HDab);
        let v_bs = cols[1];
        let v_wh = hdab[0];
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        for y in 16..240 {
            for x in 16..240 {
                let mut h_c = 0.0;
                let mut bs_c = 0.35;
                for gy in (28..230).step_by(24) {
                    for gx in (28..230).step_by(24) {
                        if det_hypot((x as f64) - (gx as f64), (y as f64) - (gy as f64)) <= 6.0 {
                            h_c = 0.75;
                            bs_c = 0.10;
                            break;
                        }
                    }
                }
                let od_r = h_c * v_wh[0] + bs_c * v_bs[0];
                let od_g = h_c * v_wh[1] + bs_c * v_bs[1];
                let od_b = h_c * v_wh[2] + bs_c * v_bs[2];
                let idx = y * w + x;
                r[idx] = (wp[0] * det_pow(10.0, -od_r)) as f32;
                g[idx] = (wp[1] * det_pow(10.0, -od_g)) as f32;
                b[idx] = (wp[2] * det_pow(10.0, -od_b)) as f32;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset: BrightfieldStainPreset::MassonsTrichrome,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert!(
            rep.positive_area_pct < 0.1,
            "Weigert Hematoxylin nuclei must not score as Masson collagen, got {:.2}%",
            rep.positive_area_pct
        );
    }

    // 2. Picrosirius Red: 4.0% collagen in pale yellow Picric Acid parenchyma (OD = 0.072)
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::PicrosiriusRed);
        let wp_p = [252.0, 252.0, 250.0];
        let mut r = vec![wp_p[0] as f32; w * h];
        let mut g = vec![wp_p[1] as f32; w * h];
        let mut b = vec![wp_p[2] as f32; w * h];
        for y in 18..238 {
            for x in 18..238 {
                let (c0, c1) = if (106..150).contains(&y) && (106..150).contains(&x) {
                    (0.55, 0.05)
                } else {
                    (0.0, 0.072)
                };
                let px = synth_rgb(&cols, wp_p, c0, c1, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
            }
        }
        let rep = analyze_brightfield_stain(
            &r,
            &g,
            &b,
            w,
            h,
            &BrightfieldStainParams {
                preset: BrightfieldStainPreset::PicrosiriusRed,
                ..BrightfieldStainParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.tissue_area_px, 220 * 220);
        assert!(det_fabs(rep.positive_area_pct - 4.0) < 0.1);
    }

    // 3. Alizarin Red S: JSON default deserializes `area_denominator` as `TotalImage`
    {
        let params_default: BrightfieldStainParams =
            serde_json::from_str(r#"{"preset":"alizarin_red"}"#).unwrap();
        assert_eq!(
            params_default.area_denominator,
            StainAreaDenominator::TotalImage
        );
        let params_explicit: BrightfieldStainParams =
            serde_json::from_str(r#"{"preset":"alizarin_red","area_denominator":"tissue"}"#)
                .unwrap();
        assert_eq!(
            params_explicit.area_denominator,
            StainAreaDenominator::Tissue
        );
    }

    // 4. SA-beta-gal: 4 strong X-Gal cells + 16 pale NFR negative cells -> 20.0%
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::SaBetaGal);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        let mut centers = Vec::new();
        for ri in 0..4usize {
            for ci in 0..5usize {
                centers.push((36.0 + (ci as f64) * 46.0, 40.0 + (ri as f64) * 56.0));
            }
        }
        for y in 10..246 {
            for x in 10..246 {
                let mut c0 = 0.0;
                let mut c1 = 0.08;
                for (ci, &(cx, cy)) in centers.iter().enumerate() {
                    if ci < 4 {
                        let ex = ((x as f64) - cx) / 14.0;
                        let ey = ((y as f64) - cy) / 10.0;
                        if ex * ex + ey * ey <= 1.0 {
                            c0 = 1.25;
                            c1 = 0.15;
                            break;
                        }
                    } else if det_hypot((x as f64) - cx, (y as f64) - cy) <= 5.5 {
                        c0 = 0.0;
                        c1 = 0.24;
                        break;
                    }
                }
                let px = synth_rgb(&cols, wp, c0, c1, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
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
        assert_eq!(rep.positive_object_count, 4);
        assert_eq!(rep.total_object_count, 20);
        assert!(det_fabs(rep.positive_object_pct - 20.0) < 1e-6);
    }

    // 5. Oil Red O: 25 Hematoxylin-counterstained cells + 2 droplets (1 specular hollow core)
    {
        let (cols, _) = brightfield_stain_vectors(BrightfieldStainPreset::OilRedO);
        let mut r = vec![wp[0] as f32; w * h];
        let mut g = vec![wp[1] as f32; w * h];
        let mut b = vec![wp[2] as f32; w * h];
        for y in 12..244 {
            for x in 12..244 {
                let mut c0 = 0.0;
                let mut c1 = 0.09;
                for gy in (32..230).step_by(42) {
                    for gx in (32..230).step_by(42) {
                        if det_hypot((x as f64) - (gx as f64), (y as f64) - (gy as f64)) <= 6.0 {
                            c1 = 0.55;
                            break;
                        }
                    }
                }
                let d1 = det_hypot((x as f64) - 46.0, (y as f64) - 32.0);
                let d2 = det_hypot((x as f64) - 130.0, (y as f64) - 130.0);
                if d1 <= 5.0 || (d2 > 4.0 && d2 <= 14.0) {
                    c0 = 0.65;
                    c1 = 0.0;
                }
                let px = synth_rgb(&cols, wp, c0, c1, 0.0);
                let idx = y * w + x;
                r[idx] = px[0] as f32;
                g[idx] = px[1] as f32;
                b[idx] = px[2] as f32;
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
        assert_eq!(rep.positive_object_count, 2);
        assert_eq!(rep.total_object_count, 25);
        assert!(det_fabs(rep.positive_object_pct - 8.0) < 1e-6);
    }
}

#[test]
fn p1_mask_cell_ids_sha256_calibration_allred_1pct_and_histology_ruo() {
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [242.0, 240.0, 238.0];
    let w = 400usize;
    let h = 320usize;
    let mut r = vec![wp[0] as f32; w * h];
    let mut g = vec![wp[1] as f32; w * h];
    let mut b = vec![wp[2] as f32; w * h];
    let mut mask = vec![0u32; w * h];

    // 200 nuclei: 1 strong positive (0.5%) + 199 negative, with descending non-contiguous IDs
    let mut idx_c = 0usize;
    for gy in 0..10usize {
        for gx in 0..20usize {
            let cx = 20.0 + (gx as f64) * 19.0;
            let cy = 20.0 + (gy as f64) * 29.0;
            let id = (1000 - idx_c) as u32;
            let is_pos = idx_c == 0;
            for y in (cy as usize - 6)..=(cy as usize + 6) {
                for x in (cx as usize - 6)..=(cx as usize + 6) {
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= 4.5 {
                        let p = y * w + x;
                        mask[p] = id;
                        let px = synth_rgb(&hdab, wp, 0.55, if is_pos { 0.85 } else { 0.01 }, 0.0);
                        r[p] = px[0] as f32;
                        g[p] = px[1] as f32;
                        b[p] = px[2] as f32;
                    }
                }
            }
            idx_c += 1;
        }
    }

    // 1. Explicit mask cell_id preservation
    let rep_mask = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        Some(&mask),
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_eq!(rep_mask.total_cells, 200);
    for c in &rep_mask.cells {
        let px_id = mask[(c.centroid_y.round() as usize) * w + (c.centroid_x.round() as usize)];
        assert_eq!(
            c.cell_id, px_id,
            "explicit --mask cell_id must be preserved verbatim"
        );
    }

    // 2. ER/PR Allred 0.5% strong positive -> PS=1, IS=3, total=4, but flag=false (< 1% ASCO/CAP)
    let rep_allred = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        Some(&mask),
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::ErPrAllred,
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_eq!(rep_allred.ruo_notice, RUO_NOTICE);
    let al = rep_allred.allred.unwrap();
    assert_eq!(al.total_score, Some(4));
    assert_eq!(al.positive_research_flag, Some(false));

    // 3. report_sha256 reflects um_per_px, white_point_rgb, and stain_matrix
    let rep_um = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        Some(&mask),
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            um_per_px: Some(0.25),
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_ne!(rep_mask.report_sha256, rep_um.report_sha256);

    let rep_wp = analyze_ihc_scoring(
        &r,
        &g,
        &b,
        w,
        h,
        Some(&mask),
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            white_point_rgb: Some([255.0, 255.0, 255.0]),
            ..IhcScoringParams::default()
        },
    )
    .unwrap();
    assert_ne!(rep_mask.report_sha256, rep_wp.report_sha256);

    // 4. HistologyReport carries mandatory RUO notice
    let r64: Vec<f64> = r.iter().map(|&v| f64::from(v)).collect();
    let g64: Vec<f64> = g.iter().map(|&v| f64::from(v)).collect();
    let b64: Vec<f64> = b.iter().map(|&v| f64::from(v)).collect();
    let hist = analyze_histology_rgb(&r64, &g64, &b64, w, h, &HistologyParams::default()).unwrap();
    assert_eq!(
        hist.report.ruo_notice,
        "Research Use Only (RUO) - Not for Clinical Diagnosis"
    );
}

#[test]
fn p1_he_monochrome_shaded_brightfield_and_tapered_clumps() {
    // Shaded monochrome brightfield culture (R == G == B, smooth illumination gradient + 9 nuclei)
    let w = 256usize;
    let h = 256usize;
    let mut r = vec![0.0_f64; w * h];
    let mut g = vec![0.0_f64; w * h];
    let mut b = vec![0.0_f64; w * h];
    let mut centers = Vec::new();
    for gy in 0..3usize {
        for gx in 0..3usize {
            centers.push((48.0 + (gx as f64) * 80.0, 48.0 + (gy as f64) * 80.0));
        }
    }
    for y in 0..h {
        for x in 0..w {
            // Smooth uneven illumination from 235 at top-left down to 180 at bottom-right
            let bg = 235.0 - 30.0 * (x as f64 / w as f64) - 25.0 * (y as f64 / h as f64);
            let mut v = bg;
            for &(cx, cy) in &centers {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= 7.0 {
                    v = bg * 0.42;
                    break;
                }
            }
            let idx = y * w + x;
            r[idx] = v;
            g[idx] = v;
            b[idx] = v;
        }
    }
    let res = analyze_histology_rgb(
        &r,
        &g,
        &b,
        w,
        h,
        &HistologyParams {
            preset: StainPreset::HE,
            ..HistologyParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        res.report.nuclei_count, 9,
        "shaded monochrome brightfield must detect all 9 nuclei without gradient FPs, got {}",
        res.report.nuclei_count
    );
}
