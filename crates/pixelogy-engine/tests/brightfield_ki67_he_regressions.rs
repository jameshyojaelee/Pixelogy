//! Regression tests for Lane 1 Brightfield IHC (Ki-67) & H&E Nuclear Segmentation fixes:
//!
//! - Bug A: Default Ki-67 IHC (`analyze_ihc_scoring` and `analyze_histology_rgb` with `HDab`,
//!   no explicit `--mask`) must detect both pale blue Hematoxylin-only nuclei and dark brown
//!   DAB+ nuclei across high DAB/H contrast ratios (up to 10x), pure-black `[0,0,0]` DAB cores,
//!   dense stroma, and 0%..100% Ki-67 positivity ratios without collapsing to 100% positive.
//! - Bug A non-regression: Membranous HER2 (`nuclear_channel_only`) excludes thick brown DAB
//!   membranes from nuclear foreground so Voronoi membrane rings score 3+ cleanly.
//! - Bug B: Brightfield H&E segmentation keeps large vesicular nuclei (radius 15–20 px with pale
//!   nucleoli holes and speckled chromatin) intact instead of shattering them into fragments,
//!   splits touching large nuclei cleanly, and handles shaded grayscale brightfield fields.

use pixelogy_engine::histology::{
    analyze_histology_rgb, stain_vectors, HistologyParams, StainPreset,
};
use pixelogy_engine::math::{det_fabs, det_hypot, det_pow};
use pixelogy_engine::pathology::{
    analyze_ihc_scoring, Her2Score, IhcAssayMode, IhcScoringParams, RUO_NOTICE,
};

fn synth_pixel(cols: &[[f64; 3]; 3], wp: [f64; 3], c0: f64, c1: f64, c2: f64) -> (f64, f64, f64) {
    let od_r = cols[0][0] * c0 + cols[1][0] * c1 + cols[2][0] * c2;
    let od_g = cols[0][1] * c0 + cols[1][1] * c1 + cols[2][1] * c2;
    let od_b = cols[0][2] * c0 + cols[1][2] * c1 + cols[2][2] * c2;
    (
        (wp[0] * det_pow(10.0, -od_r)).clamp(0.0, 255.0),
        (wp[1] * det_pow(10.0, -od_g)).clamp(0.0, 255.0),
        (wp[2] * det_pow(10.0, -od_b)).clamp(0.0, 255.0),
    )
}

#[test]
fn bug_a_ki67_high_contrast_hdab_detects_blue_and_brown_nuclei_across_ratios() {
    // Realistic breast IHC stress test mimicking DeepLIIF BC:
    // - Dense tinted tissue (no wide pure-white glass border; wp = [225, 221, 214])
    // - Pale slightly cyan-blue Hematoxylin negative nuclei (RGB ~ [145, 165, 188], H_od ~ 0.14–0.22)
    // - Very dark brown DAB+ nuclei (DAB_od = 1.65, plus pure-black [0, 0, 0] cores!)
    // - 20 nuclei across 7 exact Ki-67 positivity ratios: 0%, 10%, 25%, 50%, 75%, 90%, 100%.
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [225.0, 221.0, 214.0];
    let w = 220usize;
    let h = 180usize;

    let mut centers = Vec::with_capacity(20);
    for row in 0..4usize {
        for col in 0..5usize {
            centers.push((28.0 + (col as f64) * 40.0, 28.0 + (row as f64) * 40.0));
        }
    }

    for &n_pos in &[0usize, 2, 5, 10, 15, 18, 20] {
        let mut r64 = vec![wp[0]; w * h];
        let mut g64 = vec![wp[1]; w * h];
        let mut b64 = vec![wp[2]; w * h];

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                // Faint dense stroma covering 98% of tile (only tiny corner glass)
                if x < 6 && y < 6 {
                    r64[idx] = wp[0];
                    g64[idx] = wp[1];
                    b64[idx] = wp[2];
                    continue;
                }
                let mut pr = 204.0;
                let mut pg = 202.0;
                let mut pb = 196.0;

                for (ci, &(cx, cy)) in centers.iter().enumerate() {
                    let dist = det_hypot((x as f64) - cx, (y as f64) - cy);
                    if dist <= 6.5 {
                        if ci < n_pos {
                            if dist <= 2.0 {
                                // Pure-black 8-bit saturated DAB core (previously caused OD=5.35 blowup)
                                pr = 0.0;
                                pg = 0.0;
                                pb = 0.0;
                            } else {
                                let (rr, gg, bb) = synth_pixel(&hdab, wp, 0.15, 1.65, 0.0);
                                pr = rr;
                                pg = gg;
                                pb = bb;
                            }
                        } else {
                            // Realistic pale cyan-blue Hematoxylin nucleus (not collinear with Fiji H)
                            pr = 142.0;
                            pg = 162.0;
                            pb = 186.0;
                        }
                        break;
                    }
                }
                r64[idx] = pr;
                g64[idx] = pg;
                b64[idx] = pb;
            }
        }

        let r32: Vec<f32> = r64.iter().map(|&v| v as f32).collect();
        let g32: Vec<f32> = g64.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();

        let expected_pct = 100.0 * (n_pos as f64) / 20.0;

        // 1. Default `v2 pathology --assay ihc --params '{"mode":"ki67"}'` (no explicit mask)
        let ihc_rep = analyze_ihc_scoring(
            &r32,
            &g32,
            &b32,
            w,
            h,
            None,
            None,
            &IhcScoringParams {
                mode: IhcAssayMode::Ki67,
                ..IhcScoringParams::default()
            },
        )
        .expect("ihc ki67 must succeed");
        assert_eq!(ihc_rep.ruo_notice, RUO_NOTICE);
        assert_eq!(
            ihc_rep.total_cells, 20,
            "n_pos={n_pos}: expected 20 total cells (blue + brown), got {}",
            ihc_rep.total_cells
        );
        assert_eq!(
            ihc_rep.positive_cell_count, n_pos,
            "n_pos={n_pos}: expected {n_pos} positive cells, got {}",
            ihc_rep.positive_cell_count
        );
        let got_ihc_pct = ihc_rep.ki67_positive_pct.expect("evaluable ki67");
        assert!(
            det_fabs(got_ihc_pct - expected_pct) < 1e-6,
            "n_pos={n_pos}: expected {expected_pct:.1}%, got {got_ihc_pct:.2}%"
        );

        // 2. Default `quantify --mode histology --stain hdab` (exact parity with IHC scoring!)
        let hist_res = analyze_histology_rgb(
            &r64,
            &g64,
            &b64,
            w,
            h,
            &HistologyParams {
                preset: StainPreset::HDab,
                ..HistologyParams::default()
            },
        )
        .expect("histology hdab must succeed");
        assert_eq!(hist_res.report.nuclei_count, 20);
        assert!(
            det_fabs(hist_res.report.nuclear_positive_pct - expected_pct) < 1e-6,
            "histology parity failed for n_pos={n_pos}: got {:.2}% vs {:.2}%",
            hist_res.report.nuclear_positive_pct,
            expected_pct
        );

        // 3. Bit-identical determinism check
        let ihc_rep2 = analyze_ihc_scoring(
            &r32,
            &g32,
            &b32,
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
        assert_eq!(ihc_rep.report_sha256, ihc_rep2.report_sha256);
    }
}

#[test]
fn bug_a_her2_membranous_3plus_excludes_thick_dab_ring_from_nuclei() {
    // Pale Hematoxylin nuclei surrounded by intense dark-brown HER2 3+ circumferential membranes
    // (including slight off-axis brown hue that projects positively onto orthogonal H).
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [242.0, 240.0, 236.0];
    let w = 160usize;
    let h = 128usize;
    let mut r = vec![wp[0] as f32; w * h];
    let mut g = vec![wp[1] as f32; w * h];
    let mut b = vec![wp[2] as f32; w * h];

    let mut centers = Vec::new();
    for row in 0..3usize {
        for col in 0..4usize {
            centers.push((28.0 + (col as f64) * 34.0, 28.0 + (row as f64) * 36.0));
        }
    }

    for y in 6..122 {
        for x in 6..154 {
            let mut pr = 228.0;
            let mut pg = 225.0;
            let mut pb = 220.0;
            for &(cx, cy) in &centers {
                let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                if d <= 5.5 {
                    // Pale blue Hematoxylin nucleus
                    pr = 152.0;
                    pg = 164.0;
                    pb = 192.0;
                    break;
                } else if d > 5.5 && d <= 8.5 {
                    // Intense dark-brown circumferential HER2 3+ DAB membrane
                    let (rr, gg, bb) = synth_pixel(&hdab, wp, 0.25, 0.95, 0.0);
                    pr = rr;
                    pg = gg;
                    pb = bb;
                    break;
                }
            }
            let idx = y * w + x;
            r[idx] = pr as f32;
            g[idx] = pg as f32;
            b[idx] = pb as f32;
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
            membrane_ring_px: 4,
            ..IhcScoringParams::default()
        },
    )
    .expect("her2 scoring must succeed");
    assert_eq!(rep.total_cells, 12);
    let her2 = rep.her2.as_ref().expect("her2 summary");
    assert_eq!(
        her2.score,
        Her2Score::ThreePlus,
        "expected HER2 3+, got {:?} (tiers={:?})",
        her2.score,
        her2.tier_counts
    );
}

#[test]
fn bug_b_large_vesicular_he_nuclei_do_not_shatter_into_fragments() {
    // Reproduces the BBBC038 40x H&E failure mode (`57bd029b19`: 9 large nuclei shattered into 92).
    // 9 large nuclei (radius = 19 px, area ~ 1134 px) with pale nucleoli holes and granular
    // chromatin inside pink Eosin stroma -> must stay 9 intact objects with high pixel Dice!
    let (he, _) = stain_vectors(StainPreset::HE);
    let wp = [245.0, 242.0, 246.0];
    let w = 320usize;
    let h = 256usize;
    let mut r = vec![wp[0]; w * h];
    let mut g = vec![wp[1]; w * h];
    let mut b = vec![wp[2]; w * h];
    let mut gt_mask = vec![false; w * h];

    let mut centers = Vec::with_capacity(9);
    for row in 0..3usize {
        for col in 0..3usize {
            centers.push((56.0 + (col as f64) * 104.0, 48.0 + (row as f64) * 80.0));
        }
    }

    for y in 0..h {
        for x in 0..w {
            let mut h_od = 0.03;
            let mut e_od = 0.24; // pink Eosin cytoplasm/stroma
            for &(cx, cy) in &centers {
                let dx = (x as f64) - cx;
                let dy = (y as f64) - cy;
                let d = det_hypot(dx, dy);
                if d <= 19.0 {
                    gt_mask[y * w + x] = true;
                    // Pale central nucleolus hole (radius 5 px) + deterministic chromatin texture
                    if d <= 5.0 {
                        h_od = 0.05;
                        e_od = 0.10;
                    } else {
                        let speckle = (((x * 7 + y * 13) % 11) as f64) / 11.0;
                        h_od = 0.24 + 0.30 * speckle;
                        e_od = 0.08;
                    }
                    break;
                }
            }
            let (pr, pg, pb) = synth_pixel(&he, wp, h_od, e_od, 0.0);
            let idx = y * w + x;
            r[idx] = pr;
            g[idx] = pg;
            b[idx] = pb;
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
    .expect("H&E histology must succeed");

    assert_eq!(
        res.report.nuclei_count, 9,
        "large vesicular H&E nuclei must not shatter: expected 9, got {}",
        res.report.nuclei_count
    );

    let mut inter = 0usize;
    let mut pred_px = 0usize;
    let mut gt_px = 0usize;
    for i in 0..(w * h) {
        let p = res.nuclei_labels[i] > 0;
        let g_b = gt_mask[i];
        if p {
            pred_px += 1;
        }
        if g_b {
            gt_px += 1;
        }
        if p && g_b {
            inter += 1;
        }
    }
    let dice = (2.0 * inter as f64) / ((pred_px + gt_px) as f64);
    assert!(
        dice >= 0.90,
        "hole-filled large H&E nuclei should achieve Dice >= 0.90, got {dice:.4}"
    );
}

#[test]
fn bug_b_touching_large_he_nuclei_split_cleanly() {
    // 3 touching pairs of large H&E nuclei (radius = 16 px, center spacing = 26 px -> 6 px overlap)
    // = 6 total nuclei. Must split into 6 intact objects (neither merged into 3 nor shattered!).
    let (he, _) = stain_vectors(StainPreset::HE);
    let wp = [245.0, 243.0, 246.0];
    let w = 256usize;
    let h = 256usize;
    let mut r = vec![wp[0]; w * h];
    let mut g = vec![wp[1]; w * h];
    let mut b = vec![wp[2]; w * h];

    let centers = [
        (56.0, 56.0),
        (82.0, 56.0),
        (164.0, 88.0),
        (190.0, 88.0),
        (96.0, 184.0),
        (122.0, 184.0),
    ];

    for y in 0..h {
        for x in 0..w {
            let mut h_od = 0.03;
            let mut e_od = 0.22;
            for &(cx, cy) in &centers {
                let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                if d <= 16.0 {
                    h_od = 0.45;
                    e_od = 0.06;
                    break;
                }
            }
            let (pr, pg, pb) = synth_pixel(&he, wp, h_od, e_od, 0.0);
            let idx = y * w + x;
            r[idx] = pr;
            g[idx] = pg;
            b[idx] = pb;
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
    .expect("touching H&E segmentation must succeed");

    assert_eq!(
        res.report.nuclei_count, 6,
        "3 touching pairs of large H&E nuclei should split cleanly into 6, got {}",
        res.report.nuclei_count
    );
}

#[test]
fn bug_a_black_clipped_dab_cores_preserve_blue_nuclei_and_reject_tiny_dab_specks() {
    // Reproduces the held-out DeepLIIF bc_train failure mode (slides 17, 18, 19, 32, 38, 39,
    // 42, 639, 658, 727, 9): ~1% of pixels inside intense DAB+ nuclei clip to 8-bit R=0/G=0
    // (e.g. [0, 0, 16] and [0, 2, 1]). Previously, `-log10(1e-3/wp)=5.34` caused Ruifrok DAB to
    // clamp to 0 while orthogonal H spiked to ~9.0, hijacking Otsu to t_h~1.05 and wiping out
    // 100% of blue Hematoxylin nuclei. Also verifies tiny 16-px DAB debris specks are rejected
    // relative to large R=10 px nuclei via scale-adaptive minimum nuclear area.
    let (hdab, _) = stain_vectors(StainPreset::HDab);
    let wp = [223.0, 219.0, 210.0];
    let w = 256usize;
    let h = 256usize;
    let mut r64 = vec![wp[0]; w * h];
    let mut g64 = vec![wp[1]; w * h];
    let mut b64 = vec![wp[2]; w * h];

    // 12 nuclei (radius 10 px, area ~314 px): 4 dark DAB+ with R=0/G=0 clipped cores + 8 pale blue H-only
    let mut centers = Vec::with_capacity(12);
    for row in 0..3usize {
        for col in 0..4usize {
            centers.push((38.0 + (col as f64) * 60.0, 44.0 + (row as f64) * 82.0));
        }
    }
    // 4 tiny 2x2 / radius-2.2 cytoplasmic DAB specks (area ~15 px each) in stroma
    let specks = [(14.0, 14.0), (240.0, 14.0), (14.0, 240.0), (240.0, 240.0)];

    for y in 0..h {
        for x in 0..w {
            let idx = y * w + x;
            if x < 10 && y < 10 {
                continue;
            }
            let mut pr = 205.0;
            let mut pg = 202.0;
            let mut pb = 194.0;
            let mut hit = false;
            for (ci, &(cx, cy)) in centers.iter().enumerate() {
                let d = det_hypot((x as f64) - cx, (y as f64) - cy);
                if d <= 10.0 {
                    if ci < 4 {
                        if d <= 5.5 {
                            // 8-bit R=0/G=0 clipped dark-DAB core (exact bc_train failure pixels)
                            pr = 0.0;
                            pg = if (x + y) % 2 == 0 { 0.0 } else { 2.0 };
                            pb = if (x + y) % 2 == 0 { 16.0 } else { 1.0 };
                        } else {
                            let (rr, gg, bb) = synth_pixel(&hdab, wp, 0.15, 1.45, 0.0);
                            pr = rr;
                            pg = gg;
                            pb = bb;
                        }
                    } else {
                        // Realistic pale Hematoxylin negative nucleus
                        pr = 148.0;
                        pg = 156.0;
                        pb = 168.0;
                    }
                    hit = true;
                    break;
                }
            }
            if !hit {
                for &(sx, sy) in &specks {
                    if det_hypot((x as f64) - sx, (y as f64) - sy) <= 2.2 {
                        let (rr, gg, bb) = synth_pixel(&hdab, wp, 0.10, 0.90, 0.0);
                        pr = rr;
                        pg = gg;
                        pb = bb;
                        break;
                    }
                }
            }
            r64[idx] = pr;
            g64[idx] = pg;
            b64[idx] = pb;
        }
    }

    let r32: Vec<f32> = r64.iter().map(|&v| v as f32).collect();
    let g32: Vec<f32> = g64.iter().map(|&v| v as f32).collect();
    let b32: Vec<f32> = b64.iter().map(|&v| v as f32).collect();

    let rep = analyze_ihc_scoring(
        &r32,
        &g32,
        &b32,
        w,
        h,
        None,
        None,
        &IhcScoringParams {
            mode: IhcAssayMode::Ki67,
            ..IhcScoringParams::default()
        },
    )
    .expect("ihc ki67 must succeed");

    let neg_cells = rep.total_cells.saturating_sub(rep.positive_cell_count);
    assert_eq!(
        rep.total_cells, 12,
        "expected exactly 12 true nuclei (4 brown + 8 blue, 4 tiny specks filtered), got {} (pos={}, neg={})",
        rep.total_cells, rep.positive_cell_count, neg_cells
    );
    assert_eq!(
        rep.positive_cell_count, 4,
        "expected 4 positive nuclei, got {}",
        rep.positive_cell_count
    );
    assert_eq!(neg_cells, 8, "expected 8 blue nuclei, got {neg_cells}");
}
