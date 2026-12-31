use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use pixelogy_codecs::decode_path;
use pixelogy_codecs::types::DecodedImage;
use pixelogy_engine::assays::{
    quantify_clonogenic_plate, quantify_clonogenic_plate_with_mask, quantify_clonogenic_well,
    quantify_scratch_wound_series_with_masks, quantify_spheroid_with_mask, ColonyAssayParams,
    ScratchWoundParams, WellSpec,
};
use pixelogy_engine::blot::{
    deconvolve_lane_peaks, detect_blot_polarity, detect_lane_centers, fit_mw_calibration,
    rolling_ball_background, rolling_disk_1d_baseline, sliding_paraboloid_background, MwModelKind,
    PeakDeconvParams, PolarityMode,
};
use pixelogy_engine::error::EngineError;
use pixelogy_engine::math::{
    det_cos, det_exp, det_fabs, det_hypot, det_pow, det_sin, det_sqrt, deterministic_rng,
    next_normal_f64, pixel_buffer_to_f64,
};
use pixelogy_engine::microbio::{
    analyze_colony_screening_gfp, analyze_colony_screening_xgal, analyze_elispot,
    analyze_hemocytometer, analyze_kirby_bauer, analyze_viral_plaque, ColonyScreeningParams,
    EliSpotMode, EliSpotParams, EliSpotWellSpec, HemocytometerParams, KirbyBauerBreakpoints,
    KirbyBauerDiskSpec, KirbyBauerParams, SusceptibilityCategory, ViralPlaqueParams,
    ViralPlaqueWellSpec,
};
use pixelogy_engine::molbio::{
    analyze_2d_page_dige, analyze_cytokine_array, analyze_emsa, CytokineArrayParams,
    DigeAlignmentMode, DigeParams, DuplicateAxis, EmsaParams,
};

fn plane0_gray(img: &DecodedImage) -> (usize, usize, Vec<f64>) {
    let p0 = &img.planes[0];
    let w = p0.width as usize;
    let h = p0.height as usize;
    let spp = usize::from(p0.samples_per_pixel).max(1);
    let flat = pixel_buffer_to_f64(&p0.pixels);
    if spp == 1 {
        (w, h, flat)
    } else {
        let mut out = Vec::with_capacity(w * h);
        for px in flat.chunks_exact(spp) {
            if spp >= 3 {
                out.push(0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2]);
            } else {
                out.push(px[0]);
            }
        }
        (w, h, out)
    }
}

fn plane0_rgb_f32(img: &DecodedImage) -> (usize, usize, Vec<f32>, Vec<f32>, Vec<f32>) {
    let p0 = &img.planes[0];
    let w = p0.width as usize;
    let h = p0.height as usize;
    let spp = usize::from(p0.samples_per_pixel).max(1);
    let flat = pixel_buffer_to_f64(&p0.pixels);
    let mut r = Vec::with_capacity(w * h);
    let mut g = Vec::with_capacity(w * h);
    let mut b = Vec::with_capacity(w * h);
    if spp >= 3 {
        for px in flat.chunks_exact(spp) {
            r.push(px[0] as f32);
            g.push(px[1] as f32);
            b.push(px[2] as f32);
        }
    } else if img.planes.len() >= 3 && img.size_c >= 3 {
        let r0 = pixel_buffer_to_f64(&img.planes[0].pixels);
        let g0 = pixel_buffer_to_f64(&img.planes[1].pixels);
        let b0 = pixel_buffer_to_f64(&img.planes[2].pixels);
        for i in 0..(w * h) {
            r.push(r0[i] as f32);
            g.push(g0[i] as f32);
            b.push(b0[i] as f32);
        }
    } else {
        for &v in &flat {
            let fv = v as f32;
            r.push(fv);
            g.push(fv);
            b.push(fv);
        }
    }
    (w, h, r, g, b)
}

// ===========================================================================
// 1. [P0] RGB Brightfield ELISpot (microbio.rs)
// ===========================================================================

#[test]
fn finding1_rgb_brightfield_elispot_preserves_mode_and_recovers_spots() {
    let (w, h) = (180usize, 180usize);
    // Cream/white PVDF membrane in 3-channel RGB with 12 dark purple BCIP/NBT spots
    let mut r_ch = vec![232.0_f32; w * h];
    let mut g_ch = vec![230.0_f32; w * h];
    let mut b_ch = vec![226.0_f32; w * h];
    let mut true_spots = 0usize;
    for row in 0..3 {
        for col in 0..4 {
            let cx = 56.0 + (col as f64) * 22.0;
            let cy = 66.0 + (row as f64) * 24.0;
            true_spots += 1;
            for y in 0..h {
                for x in 0..w {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    if d2 <= 25.0 {
                        let atten = det_exp(-0.5 * d2 / 3.2) as f32;
                        r_ch[y * w + x] -= 115.0 * atten;
                        g_ch[y * w + x] -= 145.0 * atten;
                        b_ch[y * w + x] -= 80.0 * atten;
                    }
                }
            }
        }
    }

    let params = EliSpotParams {
        mode: EliSpotMode::BrightfieldEliSpot,
        rim_exclusion_fraction: 0.10,
        wells: vec![EliSpotWellSpec {
            well_id: "A1".into(),
            center_x: 90.0,
            center_y: 90.0,
            radius_px: 75.0,
            cells_seeded: 200_000.0,
        }],
        ..EliSpotParams::default()
    };
    let rep = analyze_elispot(&[&r_ch, &g_ch, &b_ch], w, h, &params).unwrap();
    assert_eq!(rep.mode, EliSpotMode::BrightfieldEliSpot);
    assert_eq!(rep.channel_names.len(), 1);
    assert_eq!(rep.total_triple_positive, 0);
    assert_eq!(rep.wells[0].channels[0].spot_count, true_spots);
    assert!(
        (rep.wells[0].inspected_area_fraction - 0.81).abs() < 0.02,
        "expected ~0.81 inspected fraction for 10% rim exclusion, got {}",
        rep.wells[0].inspected_area_fraction
    );
    assert!(
        rep.wells[0].channels[0].area_corrected_sfu_per_million
            > rep.wells[0].channels[0].sfu_per_million * 1.18
    );

    // Real Zenodo ELISpot datasets (when PIXELOLOGY_VV_CACHE is set)
    if let Some(fig_13288868) = std::env::var_os("PIXELOLOGY_VV_CACHE")
        .map(|c| std::path::PathBuf::from(c).join("zenodo/zenodo_elispot_13288868/figure.png"))
    {
        if fig_13288868.exists() {
            let im = decode_path(&fig_13288868).unwrap();
            let (ew, eh, r, g, b) = plane0_rgb_f32(&im);
            let rep_fig = analyze_elispot(
                &[&r, &g, &b],
                ew,
                eh,
                &EliSpotParams {
                    mode: EliSpotMode::BrightfieldEliSpot,
                    ..EliSpotParams::default()
                },
            )
            .unwrap();
            let spots = rep_fig.total_spots_per_channel[0];
            println!("[AFTER] zenodo_elispot_13288868 RGB BrightfieldEliSpot spots = {spots}");
            assert_eq!(rep_fig.mode, EliSpotMode::BrightfieldEliSpot);
            assert_eq!(rep_fig.total_triple_positive, 0);
            assert!(
                (60..=86).contains(&spots),
                "zenodo_elispot_13288868 expected ~73 spots, got {spots}"
            );
        }
    }

    if let Some(crops_root) =
        std::env::var_os("PIXELOLOGY_TEST_CROPS_DIR").map(std::path::PathBuf::from)
    {
        let crops_10082087 = [
            ("neg_ctrl", crops_root.join("elispot_neg_ctrl.png")),
            (
                "ceftriaxone_200uM",
                crops_root.join("elispot_ceftriaxone_200uM.png"),
            ),
            (
                "ceftriaxone_400uM",
                crops_root.join("elispot_ceftriaxone_400uM.png"),
            ),
            ("pha_pos", crops_root.join("elispot_pha_pos.png")),
        ];
        if crops_10082087.iter().all(|(_, p)| p.exists()) {
            let mut counts = Vec::new();
            for (label, p) in crops_10082087 {
                let im = decode_path(&p).unwrap();
                let (ew, eh, r, g, b) = plane0_rgb_f32(&im);
                let rep_c = analyze_elispot(
                    &[&r, &g, &b],
                    ew,
                    eh,
                    &EliSpotParams {
                        mode: EliSpotMode::BrightfieldEliSpot,
                        ..EliSpotParams::default()
                    },
                )
                .unwrap();
                let c = rep_c.total_spots_per_channel[0];
                println!("[AFTER] zenodo_elispot_10082087 {label} = {c} spots");
                counts.push(c);
            }
            assert!(
                counts[0] <= 10,
                "neg_ctrl should have <= 10 spots, got {}",
                counts[0]
            );
            assert!(
                counts[0] < counts[1] && counts[1] < counts[2] && counts[2] < counts[3],
                "expected monotonic ELISpot dose-response neg < 200uM < 400uM < pha_pos, got {:?}",
                counts
            );
        }
    }
}

// ===========================================================================
// 2. [P0] Kirby-Bauer >=45 mm, FluoroSpot 3-Clique, Hemocytometer 25x,
//         Float32 [0,1] X-Gal/GFP, and Plaque Confluent MLE (microbio.rs)
// ===========================================================================

#[test]
fn finding2_kirby_bauer_large_zones_fluorospot_hemo_xgal_and_plaque() {
    // 2A: Kirby-Bauer large susceptible inhibition zones (12..52 mm) on [0, 255] AND [0, 1] float32
    let (w, h) = (600usize, 600usize);
    for &true_diam_mm in &[12.0_f64, 24.0, 36.0, 44.0, 46.0, 48.0, 52.0] {
        let r_halo_px = 0.5 * true_diam_mm / 0.1;
        let r_disk_px = 30.0_f64;
        let mut img_u8 = vec![190.0_f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let r = det_hypot((x as f64) - 300.0, (y as f64) - 300.0);
                let noise = ((((x * 37 + y * 91) % 11) as f32) - 5.0) * 0.4;
                img_u8[y * w + x] = if r <= r_disk_px {
                    250.0
                } else if r <= r_halo_px {
                    45.0 + noise
                } else {
                    190.0 + noise
                };
            }
        }
        let img_norm: Vec<f32> = img_u8.iter().map(|&v| v / 255.0).collect();
        let params = KirbyBauerParams {
            disks: vec![KirbyBauerDiskSpec {
                disk_id: "D1".into(),
                antibiotic_name: Some("Meropenem".into()),
                center_x: 300.0,
                center_y: 300.0,
                disk_diameter_mm: Some(6.0),
                breakpoints: Some(KirbyBauerBreakpoints {
                    resistant_max_mm: 19.0,
                    susceptible_min_mm: 23.0,
                }),
            }],
            ..KirbyBauerParams::default()
        };
        for (scale_tag, plane) in [("u8", &img_u8), ("float01", &img_norm)] {
            let rep = analyze_kirby_bauer(plane, w, h, &params).unwrap();
            let d0 = &rep.disks[0];
            assert!(
                (d0.halo_diameter_mm - true_diam_mm).abs() < 1.2,
                "KB ({scale_tag}) true={true_diam_mm} mm, measured={} mm",
                d0.halo_diameter_mm
            );
            let expected_cat = if true_diam_mm <= 19.0 {
                SusceptibilityCategory::Resistant
            } else {
                SusceptibilityCategory::Susceptible
            };
            assert_eq!(d0.category, expected_cat);
        }
    }

    // 2B: 3-Color FluoroSpot permutation-invariant 3-clique & dual_positive_sfu_per_million
    let (fw, fh) = (120usize, 120usize);
    let mut ch0 = vec![5.0_f32; fw * fh];
    let mut ch1 = vec![5.0_f32; fw * fh];
    let mut ch2 = vec![5.0_f32; fw * fh];
    let paint_spot = |buf: &mut [f32], cx: f64, cy: f64| {
        for y in 0..fh {
            for x in 0..fw {
                let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                if d2 <= 9.0 {
                    buf[y * fw + x] += (220.0 * det_exp(-0.5 * d2 / 1.8)) as f32;
                }
            }
        }
    };
    // Open chain: dist(Ch0,Ch1)=3.0<=3.5, dist(Ch0,Ch2)=3.0<=3.5, BUT dist(Ch1,Ch2)=6.0>3.5 -> NOT a 3-clique!
    paint_spot(&mut ch0, 40.0, 40.0);
    paint_spot(&mut ch1, 37.0, 40.0);
    paint_spot(&mut ch2, 43.0, 40.0);
    // Pure Ch1 + Ch2 dual-positive spot (no Ch0!)
    paint_spot(&mut ch1, 75.0, 75.0);
    paint_spot(&mut ch2, 75.0, 75.0);

    let fparams = EliSpotParams {
        mode: EliSpotMode::FluoroSpot,
        colocalization_radius_px: 3.5,
        default_cells_seeded: 100_000.0,
        ..EliSpotParams::default()
    };
    let rep_012 = analyze_elispot(&[&ch0, &ch1, &ch2], fw, fh, &fparams).unwrap();
    let rep_102 = analyze_elispot(&[&ch1, &ch0, &ch2], fw, fh, &fparams).unwrap();
    let co_012 = rep_012.wells[0].coexpression.as_ref().unwrap();
    let co_102 = rep_102.wells[0].coexpression.as_ref().unwrap();
    assert_eq!(
        co_012.triple_positive, 0,
        "open chain must not form fake triple"
    );
    assert_eq!(
        co_102.triple_positive, 0,
        "permuted channels must match 3-clique"
    );
    assert_eq!(co_012.total_unique_events, co_102.total_unique_events);
    assert_eq!(co_012.ch1_ch2_only, 1);
    assert!(
        co_012.dual_positive_sfu_per_million > 0.0
            && (co_012.all_dual_only_sfu_per_million - co_102.all_dual_only_sfu_per_million).abs()
                < 1e-9
    );

    // 2C: Hemocytometer central 5x5 ruled square (6 lines -> 1 large 100 nL square, NOT 25 squares!)
    // + float32 [0, 1] invariance
    let (hw, hh) = (320usize, 320usize);
    let mut hr = vec![180.0_f32; hw * hh];
    for &pos in &[35usize, 85, 135, 185, 235, 285] {
        for i in 0..320 {
            for d in 0..=1 {
                hr[(pos + d) * hw + i] = 80.0;
                hr[i * hw + (pos + d)] = 80.0;
            }
        }
    }
    for r_idx in 0..4 {
        for c_idx in 0..5 {
            let cx = 60.0 + (c_idx as f64) * 50.0;
            let cy = 60.0 + (r_idx as f64) * 50.0;
            for y in 0..hh {
                for x in 0..hw {
                    if det_hypot((x as f64) - cx, (y as f64) - cy) <= 4.0 {
                        hr[y * hw + x] = 245.0;
                    }
                }
            }
        }
    }
    let hr01: Vec<f32> = hr.iter().map(|&v| v / 255.0).collect();
    let h_u8 =
        analyze_hemocytometer(&hr, &hr, &hr, hw, hh, &HemocytometerParams::default()).unwrap();
    let h_01 = analyze_hemocytometer(&hr01, &hr01, &hr01, hw, hh, &HemocytometerParams::default())
        .unwrap();
    assert_eq!(h_u8.square_count, 1);
    assert_eq!(h_u8.total_cell_count, 20);
    assert!((h_u8.total_cells_per_ml - 400_000.0).abs() < 1.0);
    assert_eq!(h_01.square_count, 1);
    assert_eq!(h_01.total_cell_count, 20);
    assert!((h_01.total_cells_per_ml - 400_000.0).abs() < 1.0);

    // 2D: X-Gal & GFP colony screening float32 [0, 1] invariance (warm amber LB-agar background)
    let (xw, xh) = (120usize, 120usize);
    let mut xr = vec![165.0_f32; xw * xh];
    let mut xg = vec![155.0_f32; xw * xh];
    let mut xb = vec![130.0_f32; xw * xh];
    for y in 0..xh {
        for x in 0..xw {
            // Blue lacZ+ colony at (45, 60)
            if det_hypot((x as f64) - 45.0, (y as f64) - 60.0) <= 5.5 {
                xr[y * xw + x] = 45.0;
                xg[y * xw + x] = 95.0;
                xb[y * xw + x] = 195.0;
            }
            // White lacZ- colony at (78, 60)
            if det_hypot((x as f64) - 78.0, (y as f64) - 60.0) <= 5.5 {
                xr[y * xw + x] = 252.0;
                xg[y * xw + x] = 250.0;
                xb[y * xw + x] = 246.0;
            }
        }
    }
    let xr01: Vec<f32> = xr.iter().map(|&v| v / 255.0).collect();
    let xg01: Vec<f32> = xg.iter().map(|&v| v / 255.0).collect();
    let xb01: Vec<f32> = xb.iter().map(|&v| v / 255.0).collect();
    let xrep_u8 =
        analyze_colony_screening_xgal(&xr, &xg, &xb, xw, xh, &ColonyScreeningParams::default())
            .unwrap();
    let xrep_01 = analyze_colony_screening_xgal(
        &xr01,
        &xg01,
        &xb01,
        xw,
        xh,
        &ColonyScreeningParams::default(),
    )
    .unwrap();
    assert_eq!(xrep_u8.positive_count, 1);
    assert_eq!(xrep_u8.negative_count, 1);
    assert_eq!(xrep_01.positive_count, 1);
    assert_eq!(xrep_01.negative_count, 1);

    let mut tot = vec![20.0_f32; xw * xh];
    let mut gfp = vec![8.0_f32; xw * xh];
    for y in 0..xh {
        for x in 0..xw {
            if det_hypot((x as f64) - 45.0, (y as f64) - 60.0) <= 5.5 {
                tot[y * xw + x] = 180.0;
                gfp[y * xw + x] = 210.0;
            }
            if det_hypot((x as f64) - 78.0, (y as f64) - 60.0) <= 5.5 {
                tot[y * xw + x] = 180.0;
                gfp[y * xw + x] = 9.0;
            }
        }
    }
    let tot01: Vec<f32> = tot.iter().map(|&v| v / 255.0).collect();
    let gfp01: Vec<f32> = gfp.iter().map(|&v| v / 255.0).collect();
    let grep_01 =
        analyze_colony_screening_gfp(&tot01, &gfp01, xw, xh, &ColonyScreeningParams::default())
            .unwrap();
    assert_eq!(grep_01.positive_count, 1);
    assert_eq!(grep_01.negative_count, 1);

    // 2E: Confluent 10^-1 serial-dilution well excluded from Poisson MLE + rim area correction
    let (sw, sh) = (400usize, 200usize);
    let mut simg = vec![30.0_f32; sw * sh];
    for y in 0..sh {
        for x in 0..200 {
            if det_hypot((x as f64) - 100.0, (y as f64) - 100.0) <= 72.0 {
                simg[y * sw + x] = 230.0;
            }
        }
    }
    for &(cx, cy) in &[(100.0, 24.0), (100.0, 176.0)] {
        for y in 0..sh {
            for x in 0..200 {
                if det_hypot((x as f64) - cx, (y as f64) - cy) <= 3.0 {
                    simg[y * sw + x] = 245.0;
                }
            }
        }
    }
    for k in 0..25 {
        let gx = 252.0 + ((k % 5) as f64) * 24.0;
        let gy = 52.0 + ((k / 5) as f64) * 24.0;
        for y in 0..sh {
            for x in 200..sw {
                if det_hypot((x as f64) - gx, (y as f64) - gy) <= 3.5 {
                    simg[y * sw + x] = 230.0;
                }
            }
        }
    }
    let srep = analyze_viral_plaque(
        &simg,
        sw,
        sh,
        &ViralPlaqueParams {
            max_plaque_area_px: 5_000,
            rim_exclusion_fraction: 0.05,
            wells: vec![
                ViralPlaqueWellSpec {
                    well_id: "1e-1_confluent".into(),
                    center_x: 100.0,
                    center_y: 100.0,
                    radius_px: 85.0,
                    dilution_fraction: 1e-1,
                    inoculum_volume_ml: 0.1,
                    replicate_group: "SampleA".into(),
                },
                ViralPlaqueWellSpec {
                    well_id: "1e-4_countable".into(),
                    center_x: 300.0,
                    center_y: 100.0,
                    radius_px: 85.0,
                    dilution_fraction: 1e-4,
                    inoculum_volume_ml: 0.1,
                    replicate_group: "SampleA".into(),
                },
            ],
            ..ViralPlaqueParams::default()
        },
    )
    .unwrap();
    assert!(srep.wells[0].is_confluent_or_tntc);
    assert!(!srep.wells[0].in_countable_range);
    assert_eq!(srep.wells[1].plaque_count, 25);
    assert!((srep.overall_pooled_titer_per_ml - 2_500_000.0).abs() < 1.0);
    assert!(srep.wells[1].area_corrected_pfu_per_ml > srep.wells[1].pfu_per_ml);
}

// ===========================================================================
// 3. [P0] Scratch-Wound Closure: High-Res Phase Monolayer + Tilted cos(theta)
// ===========================================================================

#[test]
fn finding3_scratch_wound_highres_phase_monolayer_and_tilted_velocity() {
    // 3A: Synthetic high-res (1024x1024) phase-contrast monolayer with sparse 18x mitotic spikes
    // + quiet interphase cytoplasm + closing wound (320 px -> 48 px => 85% closure).
    let (w, h) = (1024usize, 1024usize);
    let mut rng = deterministic_rng(202604);
    let mut build_highres_frame = |half_gap: f64| -> Vec<f64> {
        let mut img = vec![135.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let in_wound = ((x as f64) - 512.0).abs() < half_gap;
                if in_wound {
                    img[y * w + x] = 135.0 + 0.9 * next_normal_f64(&mut rng);
                } else {
                    // Cell-scale (~48 px) membrane grid + mild cytoplasmic texture
                    let cell_edge = (x % 44 <= 2) || (y % 44 <= 2);
                    let base_tex = if cell_edge {
                        9.5
                    } else {
                        1.6 * next_normal_f64(&mut rng)
                    };
                    img[y * w + x] = 135.0 + base_tex;
                }
            }
        }
        // Scatter bright rounded mitotic cells (intensity +85/-60 halo, SD ~ 45!) across monolayer
        for k in 0..90usize {
            let side = if k % 2 == 0 { 160.0 } else { 864.0 };
            let cx = side + (((k * 53) % 220) as f64) - 110.0;
            let cy = 40.0 + (((k * 97) % 944) as f64);
            if ((cx - 512.0).abs()) > half_gap + 16.0 {
                for dy in -7isize..=7 {
                    for dx in -7isize..=7 {
                        let d2 = (dx * dx + dy * dy) as f64;
                        if d2 <= 49.0 {
                            let xx = (cx as isize + dx).clamp(0, (w - 1) as isize) as usize;
                            let yy = (cy as isize + dy).clamp(0, (h - 1) as isize) as usize;
                            img[yy * w + xx] = if d2 <= 16.0 { 235.0 } else { 65.0 };
                        }
                    }
                }
            }
        }
        img
    };
    let f0 = build_highres_frame(160.0);
    let f1 = build_highres_frame(24.0);
    let (rep_hr, masks_hr) = quantify_scratch_wound_series_with_masks(
        &[&f0, &f1],
        w,
        h,
        &ScratchWoundParams {
            dt_hours: 12.0,
            ..ScratchWoundParams::default()
        },
    )
    .unwrap();
    let mut inter = 0usize;
    let mut union = 0usize;
    for y in 0..h {
        for x in 0..w {
            let gt = ((x as f64) - 512.0).abs() < 160.0;
            let pr = masks_hr[0][y * w + x] != 0;
            if gt && pr {
                inter += 1;
            }
            if gt || pr {
                union += 1;
            }
        }
    }
    let syn_iou = (inter as f64) / (union as f64);
    assert!(
        syn_iou >= 0.80,
        "high-res mitotic-spike monolayer collapsed: IoU={syn_iou:.3}"
    );
    assert!(
        (rep_hr.final_pct_closure - 85.0).abs() < 8.0,
        "expected ~85% closure, got {:.1}%",
        rep_hr.final_pct_closure
    );

    // 3B: Tilted scratch-wound cos(theta) invariance up to 42 deg
    let (tw, th) = (300usize, 300usize);
    let true_w0 = 60.0_f64;
    let true_w1 = 40.0_f64; // closes 20 px in 2h => v_front = 5.0 px/h
    for &deg in &[0.0_f64, 20.0, 35.0, 42.0] {
        let rad = deg.to_radians();
        let nx = det_cos(rad);
        let ny = det_sin(rad);
        let mut tf0 = vec![128.0_f64; tw * th];
        let mut tf1 = vec![128.0_f64; tw * th];
        for y in 0..th {
            for x in 0..tw {
                let tex = if (x + y) % 2 == 0 { 45.0 } else { -45.0 };
                let d = det_fabs((x as f64 - 150.0) * nx + (y as f64 - 150.0) * ny);
                tf0[y * tw + x] = if d <= 0.5 * true_w0 {
                    128.0
                } else {
                    128.0 + tex
                };
                tf1[y * tw + x] = if d <= 0.5 * true_w1 {
                    128.0
                } else {
                    128.0 + tex
                };
            }
        }
        let (trep, _) = quantify_scratch_wound_series_with_masks(
            &[&tf0, &tf1],
            tw,
            th,
            &ScratchWoundParams {
                texture_half_window_px: 3,
                pixel_size_um: 1.0,
                dt_hours: 2.0,
                locked_texture_threshold: None,
            },
        )
        .unwrap();
        assert!(
            (trep.timepoints[0].mean_width_px - 60.0).abs() <= 4.0,
            "tilted {deg} deg width inflated: got {} vs 60.0",
            trep.timepoints[0].mean_width_px
        );
        assert!(
            (trep.front_velocity_px_per_h - 5.0).abs() < 0.35,
            "tilted {deg} deg front velocity inflated: got {} vs 5.0",
            trep.front_velocity_px_per_h
        );
    }

    // 3C: Real ScratchSeg (zenodo_scratchseg_24416065) & HaCaT (zenodo_hacat_scratch_19061337)
    if let Some(vv_cache) = std::env::var_os("PIXELOLOGY_VV_CACHE").map(std::path::PathBuf::from) {
        let scratchseg_path =
            vv_cache.join("zenodo/zenodo_scratchseg_24416065/wounds-dataset/wounds_dataset_v1");
        let scratchseg_base = scratchseg_path.to_string_lossy();
        if scratchseg_path.exists() {
            let mut all_ious = Vec::new();
            let mut u2os_mean = 0.0_f64;
            for cl in ["u2os", "miapaca2", "mrc5", "ufh001"] {
                let img_dir = format!("{scratchseg_base}/images/{cl}");
                let mask_dir = format!("{scratchseg_base}/masks/{cl}");
                let Ok(entries) = fs::read_dir(&img_dir) else {
                    continue;
                };
                let mut files: Vec<_> = entries.filter_map(|e| e.ok()).map(|e| e.path()).collect();
                files.sort();
                let mut cl_ious = Vec::new();
                let sample_step = if cfg!(debug_assertions) { 3 } else { 1 };
                for f in files.into_iter().take(15).step_by(sample_step) {
                    let stem = f.file_stem().unwrap().to_string_lossy().to_string();
                    let mpath = ["png", "jpg", "tif", "bmp"]
                        .iter()
                        .map(|ext| Path::new(&mask_dir).join(format!("{stem}.{ext}")))
                        .find(|p| p.exists());
                    let Some(mp) = mpath else { continue };
                    let (Ok(im), Ok(mim)) = (decode_path(&f), decode_path(&mp)) else {
                        continue;
                    };
                    let (rw, rh, gray) = plane0_gray(&im);
                    let (mw, mh, mgray) = plane0_gray(&mim);
                    if rw != mw || rh != mh {
                        continue;
                    }
                    let Ok((_, masks)) = quantify_scratch_wound_series_with_masks(
                        &[&gray],
                        rw,
                        rh,
                        &ScratchWoundParams::default(),
                    ) else {
                        continue;
                    };
                    let pred = &masks[0];
                    let mut inter = 0usize;
                    let mut union = 0usize;
                    for i in 0..(rw * rh) {
                        let p = pred[i] != 0;
                        let g = mgray[i] > 127.0;
                        if p && g {
                            inter += 1;
                        }
                        if p || g {
                            union += 1;
                        }
                    }
                    let iou = if union > 0 {
                        (inter as f64) / (union as f64)
                    } else {
                        1.0
                    };
                    cl_ious.push(iou);
                    all_ious.push(iou);
                }
                let mean_cl = cl_ious.iter().sum::<f64>() / (cl_ious.len().max(1) as f64);
                println!(
                    "[AFTER] ScratchSeg {cl} ({} frames) mean IoU = {mean_cl:.4}",
                    cl_ious.len()
                );
                if cl == "u2os" {
                    u2os_mean = mean_cl;
                }
            }
            let overall_iou = all_ious.iter().sum::<f64>() / (all_ious.len().max(1) as f64);
            println!("[AFTER] ScratchSeg overall mean IoU = {overall_iou:.4}");
            assert!(
                u2os_mean >= 0.55 && overall_iou >= 0.55,
                "ScratchSeg IoU below target 0.55: u2os={u2os_mean:.4}, overall={overall_iou:.4}"
            );

            // Also check u2os Ex 01 timelapse closure (Ex 01_001 -> Ex 01_015)
            let u2os_t0 = format!("{scratchseg_base}/images/u2os/Ex 01_001.jpg");
            let u2os_t1 = format!("{scratchseg_base}/images/u2os/Ex 01_015.jpg");
            if Path::new(&u2os_t0).exists() && Path::new(&u2os_t1).exists() {
                let (w0, h0, g0) = plane0_gray(&decode_path(Path::new(&u2os_t0)).unwrap());
                let (_, _, g1) = plane0_gray(&decode_path(Path::new(&u2os_t1)).unwrap());
                let (ts_rep, _) = quantify_scratch_wound_series_with_masks(
                    &[&g0, &g1],
                    w0,
                    h0,
                    &ScratchWoundParams::default(),
                )
                .unwrap();
                println!(
                    "[AFTER] ScratchSeg u2os Ex01_001->015 closure = {:.1}% (GT ~89.3%)",
                    ts_rep.final_pct_closure
                );
                assert!(
                    ts_rep.final_pct_closure >= 65.0,
                    "u2os Ex01 closure collapsed: {:.1}%",
                    ts_rep.final_pct_closure
                );
            }
        }

        let hacat_p0 = vv_cache.join(
            "zenodo/zenodo_hacat_scratch_19061337/BSC-VIB-WAC_data/BSC-VIB-WAC_data/images_wac/20240529/0h/1.bolgeoh-1.jpg",
        );
        let hacat_p24 = vv_cache.join(
            "zenodo/zenodo_hacat_scratch_19061337/BSC-VIB-WAC_data/BSC-VIB-WAC_data/images_wac/20240529/24h/1bolge24olcumx4.jpg",
        );
        if hacat_p0.exists() && hacat_p24.exists() {
            let (hw0, hh0, hg0) = plane0_gray(&decode_path(&hacat_p0).unwrap());
            let (_, _, hg24) = plane0_gray(&decode_path(&hacat_p24).unwrap());
            let (hrep, _) = quantify_scratch_wound_series_with_masks(
                &[&hg0, &hg24],
                hw0,
                hh0,
                &ScratchWoundParams {
                    dt_hours: 24.0,
                    ..ScratchWoundParams::default()
                },
            )
            .unwrap();
            println!(
                "[AFTER] HaCaT 1.bolge 0h->24h closure = {:.1}%",
                hrep.final_pct_closure
            );
            assert!(
                hrep.final_pct_closure > 20.0,
                "HaCaT 0h->24h closure failed: {:.1}%",
                hrep.final_pct_closure
            );
        }
    }
}

// ===========================================================================
// 4. [P0] Clonogenic Colony Counter: Sterile Dishes, Dark-Tray Polarity & Rim
// ===========================================================================

#[test]
fn finding4_clonogenic_sterile_petri_dishes_tray_polarity_and_rim_correction() {
    // 4A: Synthetic sterile dark-field Petri dish on black bench with bright Wolffhugel grid lines
    let (dw, dh) = (600usize, 600usize);
    let mut sterile = vec![8.0_f64; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let r = det_hypot((x as f64) - 300.0, (y as f64) - 300.0);
            if r <= 275.0 {
                let jitter = ((((x * 41 + y * 83) % 13) as f64) - 6.0) * 0.7;
                let mut v = 86.0 + jitter;
                // Bright plastic rim reflection ring
                if r >= 242.0 {
                    v = 235.0;
                } else if x % 65 <= 2 || y % 65 <= 2 {
                    // Printed white orthogonal counting grid across transparent agar
                    v = 232.0;
                }
                sterile[y * dw + x] = v;
            }
        }
    }
    let (sterile_rep, _) = quantify_clonogenic_plate_with_mask(
        &sterile,
        dw,
        dh,
        &[],
        &ColonyAssayParams {
            polarity: Some(PolarityMode::Auto),
            ..ColonyAssayParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        sterile_rep.wells[0].colony_count, 0,
        "sterile gridded Petri dish reported {} false colonies",
        sterile_rep.wells[0].colony_count
    );

    // 4B: Backlit crystal-violet well sitting on dark (15.0) imaging tray under PolarityMode::Auto
    // + float32 [0, 1] invariance + rim-erosion area correction
    let (pw, ph) = (300usize, 300usize);
    let mut tray_img = vec![15.0_f64; pw * ph];
    let spots = [
        (120.0, 120.0),
        (150.0, 140.0),
        (180.0, 160.0),
        (140.0, 185.0),
    ];
    for y in 0..ph {
        for x in 0..pw {
            if det_hypot((x as f64) - 150.0, (y as f64) - 150.0) <= 120.0 {
                tray_img[y * pw + x] = 235.0;
                for &(sx, sy) in &spots {
                    if det_hypot((x as f64) - sx, (y as f64) - sy) <= 5.5 {
                        tray_img[y * pw + x] = 45.0;
                    }
                }
            }
        }
    }
    let well = WellSpec {
        well_id: "W1".into(),
        center_x: 150.0,
        center_y: 150.0,
        radius_px: 120.0,
        dose: 0.0,
        seeded_cells: 100.0,
        is_control: true,
    };
    let auto_params = ColonyAssayParams {
        polarity: Some(PolarityMode::Auto),
        rim_erosion_fraction: 0.10,
        ..ColonyAssayParams::default()
    };
    let rep_tray =
        quantify_clonogenic_plate(&tray_img, pw, ph, std::slice::from_ref(&well), &auto_params)
            .unwrap();
    assert_eq!(rep_tray.wells[0].colony_count, 4);
    assert!((rep_tray.wells[0].inspected_area_fraction - 0.81).abs() < 0.02);
    assert!(
        (rep_tray.area_corrected_control_plating_efficiency - 0.04 / 0.81).abs() < 0.003,
        "got area_corrected_ctrl_pe={}",
        rep_tray.area_corrected_control_plating_efficiency
    );

    let tray_01: Vec<f64> = tray_img.iter().map(|&v| v / 255.0).collect();
    let w_01 = quantify_clonogenic_well(&tray_01, pw, ph, &well, &auto_params).unwrap();
    assert_eq!(w_01.colony_count, 4);

    // 4C: Real sterile & inoculated Petri dishes (zenodo_agar_colonies_23376472)
    if let Some(vv_cache) = std::env::var_os("PIXELOLOGY_VV_CACHE").map(std::path::PathBuf::from) {
        for rel in [
            "zenodo/zenodo_agar_colonies_23376472/PCA_NC_01.jpeg",
            "zenodo/zenodo_agar_colonies_23376472/PCA_NC_02.jpeg",
        ] {
            let sterile_path = vv_cache.join(rel);
            if sterile_path.exists() {
                let (rw, rh, rgray) = plane0_gray(&decode_path(&sterile_path).unwrap());
                let (rrep, _) = quantify_clonogenic_plate_with_mask(
                    &rgray,
                    rw,
                    rh,
                    &[],
                    &ColonyAssayParams {
                        polarity: Some(PolarityMode::Auto),
                        ..ColonyAssayParams::default()
                    },
                )
                .unwrap();
                let cnt = rrep.wells[0].colony_count;
                println!(
                    "[AFTER] Sterile Petri dish {} colonies = {cnt} (BEFORE ~1450)",
                    sterile_path.file_name().unwrap().to_string_lossy()
                );
                assert!(
                    cnt <= 5,
                    "sterile dish {} must report <= 5 colonies, got {cnt}",
                    sterile_path.display()
                );
            }
        }
        for rel in [
            "zenodo/zenodo_agar_colonies_23376472/PCA_1_05.jpeg",
            "nih_imagej/Cell_Colony.jpg",
        ] {
            let pos_path = vv_cache.join(rel);
            if pos_path.exists() {
                let (rw, rh, rgray) = plane0_gray(&decode_path(&pos_path).unwrap());
                let (rrep, _) = quantify_clonogenic_plate_with_mask(
                    &rgray,
                    rw,
                    rh,
                    &[],
                    &ColonyAssayParams {
                        polarity: Some(PolarityMode::Auto),
                        ..ColonyAssayParams::default()
                    },
                )
                .unwrap();
                let cnt = rrep.wells[0].colony_count;
                println!(
                    "[AFTER] Inoculated dish {} colonies = {cnt}",
                    pos_path.file_name().unwrap().to_string_lossy()
                );
                assert!(
                    cnt >= 20,
                    "inoculated dish {} missed colonies: {cnt}",
                    pos_path.display()
                );
            }
        }
    }
}

// ===========================================================================
// 5. [P1] Spheroid: Beer-Lambert Sphere, Float32 [0,1], Small Radius, Rim-Gap,
//         and 8-Direction Cauchy-Crofton Circularity (assays.rs)
// ===========================================================================

#[test]
fn finding5_spheroid_beer_lambert_float01_small_rimgap_and_crofton_circularity() {
    let (w, h) = (200usize, 200usize);
    let r_sph = 55.0_f64;
    let i0 = 240.0_f64;

    // 5A: Healthy optically dense 3D Beer-Lambert sphere (OD_max = 0.85) on [0, 255] AND [0, 1]
    let mut bf_healthy = vec![i0; w * h];
    for y in 0..h {
        for x in 0..w {
            let r = det_hypot((x as f64) - 100.0, (y as f64) - 100.0);
            if r <= r_sph {
                let chord = det_sqrt((1.0 - (r / r_sph).powi(2)).max(0.0));
                bf_healthy[y * w + x] = i0 * det_pow(10.0, -0.85 * chord);
            }
        }
    }
    let (sph_u8, _) = quantify_spheroid_with_mask(&bf_healthy, None, None, w, h, 1.0).unwrap();
    let bf_01: Vec<f64> = bf_healthy.iter().map(|&v| v / 255.0).collect();
    let (sph_01, _) = quantify_spheroid_with_mask(&bf_01, None, None, w, h, 1.0).unwrap();
    assert!(
        sph_u8.necrotic_core_area_ratio < 0.02,
        "healthy Beer-Lambert sphere flagged {:.1}% necrotic",
        sph_u8.necrotic_core_area_ratio * 100.0
    );
    assert!(sph_01.necrotic_core_area_ratio < 0.02);
    assert!((sph_u8.area_px as isize - sph_01.area_px as isize).abs() <= 2);

    // True necrotic core inside brightfield spheroid (excess central OD jump) still detected!
    let mut bf_necrotic = bf_healthy.clone();
    for y in 0..h {
        for x in 0..w {
            let r = det_hypot((x as f64) - 100.0, (y as f64) - 100.0);
            if r <= 24.0 {
                bf_necrotic[y * w + x] = i0 * det_pow(10.0, -1.45);
            }
        }
    }
    let (sph_nec, _) = quantify_spheroid_with_mask(&bf_necrotic, None, None, w, h, 1.0).unwrap();
    assert!(
        (0.12..=0.28).contains(&sph_nec.necrotic_core_area_ratio),
        "true necrotic core missed in BF OD proxy: {}",
        sph_nec.necrotic_core_area_ratio
    );

    // 5B: Small spheroid (r = 8 px, true area ~201 px) must NOT over-dilate by +106%!
    let mut bf_small = vec![225.0_f64; 80 * 80];
    let mut true_small_area = 0usize;
    for y in 0..80 {
        for x in 0..80 {
            if det_hypot((x as f64) - 40.0, (y as f64) - 40.0) <= 8.0 {
                bf_small[y * 80 + x] = 85.0;
                true_small_area += 1;
            }
        }
    }
    let (sph_small, _) = quantify_spheroid_with_mask(&bf_small, None, None, 80, 80, 1.0).unwrap();
    let small_rel_err =
        ((sph_small.area_px as f64) - (true_small_area as f64)).abs() / (true_small_area as f64);
    assert!(
        small_rel_err < 0.12,
        "small spheroid over-dilated: got {} vs {}",
        sph_small.area_px,
        true_small_area
    );

    // 5C: Asymmetric soft out-of-focus right-rim spheroid (true area = pi * 50^2 ~ 7854 px)
    let mut bf_gap = vec![220.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f64) - 100.0;
            let dy = (y as f64) - 100.0;
            let r = det_hypot(dx, dy);
            let width_rim = if dx > 20.0 { 9.0 } else { 1.5 };
            let sig = 1.0 / (1.0 + det_exp((r - 50.0) / width_rim));
            bf_gap[y * w + x] = 220.0 - 140.0 * sig;
        }
    }
    let (res_gap, _) = quantify_spheroid_with_mask(&bf_gap, None, None, w, h, 1.0).unwrap();
    let true_gap_area = std::f64::consts::PI * 50.0 * 50.0;
    assert!(
        ((res_gap.area_px as f64) - true_gap_area).abs() / true_gap_area < 0.12
            && res_gap.solidity > 0.93,
        "asymmetric rim spheroid collapsed: area={} vs {:.0}, solidity={}",
        res_gap.area_px,
        true_gap_area,
        res_gap.solidity
    );

    // 5D: Axis-aligned 80x80 square vs 45-deg rotated diamond circularity (~pi/4 = 0.785, NOT 1.000!)
    let mut bf_sq = vec![220.0_f64; w * h];
    let mut bf_dia = vec![220.0_f64; w * h];
    let s2 = std::f64::consts::SQRT_2;
    for y in 0..h {
        for x in 0..w {
            let tex = if (x + y) % 2 == 0 { 18.0 } else { -18.0 };
            if (60..140).contains(&x) && (60..140).contains(&y) {
                bf_sq[y * w + x] = 90.0 + tex;
            }
            let dx = (x as f64) - 100.0;
            let dy = (y as f64) - 100.0;
            if (det_fabs(dx + dy) / s2) <= 40.0 && (det_fabs(dx - dy) / s2) <= 40.0 {
                bf_dia[y * w + x] = 90.0 + tex;
            }
        }
    }
    let (res_sq, _) = quantify_spheroid_with_mask(&bf_sq, None, None, w, h, 1.0).unwrap();
    let (res_dia, _) = quantify_spheroid_with_mask(&bf_dia, None, None, w, h, 1.0).unwrap();
    assert!(
        (0.74..=0.84).contains(&res_sq.circularity),
        "axis-aligned square circularity must be ~0.79 (not 1.000), got {}",
        res_sq.circularity
    );
    assert!(
        (res_sq.circularity - res_dia.circularity).abs() < 0.03,
        "square ({}) vs 45-deg diamond ({}) circularity not rotation-invariant",
        res_sq.circularity,
        res_dia.circularity
    );
}

// ===========================================================================
// 6. [P1] Western Blot: Rescaling Non-Linearity, Polarity, Flat-Top Splitting,
//         Film-Grain Noise Floor, smooth_sigma_px <= 128, Non-Finite Guard
// ===========================================================================

#[test]
fn finding6_western_blot_rescaling_polarity_flattop_film_noise_and_guards() {
    // 6A: 1D rolling-disk, 2D sliding-paraboloid, and 2D rolling-ball invariance to distant strong band
    let n = 240usize;
    let mut lane_alone = vec![0.0_f64; n];
    let mut lane_with_strong = vec![0.0_f64; n];
    for y in 0..n {
        let yf = y as f64;
        let bg = 200.0 + 40.0 * det_sin(std::f64::consts::PI * yf / (n as f64));
        let weak_band = 60.0 * det_exp(-0.5 * ((yf - 80.0) / 5.0).powi(2));
        let strong_band = 18_000.0 * det_exp(-0.5 * ((yf - 180.0) / 5.0).powi(2));
        lane_alone[y] = bg + weak_band;
        lane_with_strong[y] = bg + weak_band + strong_band;
    }
    let bg1 = rolling_disk_1d_baseline(&lane_alone, 35.0);
    let bg2 = rolling_disk_1d_baseline(&lane_with_strong, 35.0);
    let net1: f64 = (55..=105).map(|y| (lane_alone[y] - bg1[y]).max(0.0)).sum();
    let net2: f64 = (55..=105)
        .map(|y| (lane_with_strong[y] - bg2[y]).max(0.0))
        .sum();
    let ratio_1d = net2 / net1;
    assert!(
        (0.95..=1.05).contains(&ratio_1d),
        "1D rolling-disk signal collapsed with distant strong band: ratio={ratio_1d:.4}"
    );

    let (bw, bh) = (120usize, 200usize);
    let mut blot_alone = vec![0.0_f64; bw * bh];
    let mut blot_strong = vec![0.0_f64; bw * bh];
    for y in 0..bh {
        for x in 0..bw {
            let bg = 140.0 + 0.55 * (y as f64) + 0.25 * (x as f64);
            let weak = 400.0
                * det_exp(
                    -0.5 * ((((x as f64) - 35.0) / 6.0).powi(2)
                        + (((y as f64) - 70.0) / 4.5).powi(2)),
                );
            let strong = 45_000.0
                * det_exp(
                    -0.5 * ((((x as f64) - 85.0) / 6.0).powi(2)
                        + (((y as f64) - 140.0) / 4.5).powi(2)),
                );
            blot_alone[y * bw + x] = bg + weak;
            blot_strong[y * bw + x] = bg + weak + strong;
        }
    }
    let (sp_alone, _) =
        sliding_paraboloid_background(&blot_alone, bw, bh, 35.0, false, true).unwrap();
    let (sp_strong, _) =
        sliding_paraboloid_background(&blot_strong, bw, bh, 35.0, false, true).unwrap();
    let sp_alone_ref = sp_alone.as_slice();
    let sp_strong_ref = sp_strong.as_slice();
    let sp_sum1: f64 = (52..=88)
        .flat_map(|y| (18..=52).map(move |x| sp_alone_ref[y * bw + x].max(0.0)))
        .sum();
    let sp_sum2: f64 = (52..=88)
        .flat_map(|y| (18..=52).map(move |x| sp_strong_ref[y * bw + x].max(0.0)))
        .sum();
    assert!(
        (0.95..=1.05).contains(&(sp_sum2 / sp_sum1)),
        "2D sliding paraboloid weak-band signal loss: ratio={:.4}",
        sp_sum2 / sp_sum1
    );

    let (rb_alone, _) = rolling_ball_background(&blot_alone, bw, bh, 35.0, false, true).unwrap();
    let (rb_strong, _) = rolling_ball_background(&blot_strong, bw, bh, 35.0, false, true).unwrap();
    let rb_alone_ref = rb_alone.as_slice();
    let rb_strong_ref = rb_strong.as_slice();
    let rb_sum1: f64 = (52..=88)
        .flat_map(|y| (18..=52).map(move |x| rb_alone_ref[y * bw + x].max(0.0)))
        .sum();
    let rb_sum2: f64 = (52..=88)
        .flat_map(|y| (18..=52).map(move |x| rb_strong_ref[y * bw + x].max(0.0)))
        .sum();
    assert!(
        (0.94..=1.06).contains(&(rb_sum2 / rb_sum1)),
        "2D rolling ball weak-band signal loss: ratio={:.4}",
        rb_sum2 / rb_sum1
    );

    // 6B: Polarity on sparse (<0.5%) dark-on-light blot AND dense single-band beta-actin strip
    let (sw, sh) = (800usize, 600usize);
    let mut sparse_blot = vec![240.0_f64; sw * sh];
    for y in 0..sh {
        for x in 0..sw {
            let jitter = (((x * 73 + y * 137) % 17) as f64 - 8.0) * 0.5;
            sparse_blot[y * sw + x] = 240.0 + jitter;
        }
    }
    for lane in 0..4 {
        let cx = 160 + lane * 150;
        for y in 280..290 {
            for x in (cx - 25)..(cx + 25) {
                sparse_blot[y * sw + x] = 35.0;
            }
        }
    }
    let pol_sparse = detect_blot_polarity(&sparse_blot, sw, sh).unwrap();
    assert!(pol_sparse.light_background);
    let (corr_sparse, _) = sliding_paraboloid_background(
        &sparse_blot,
        sw,
        sh,
        40.0,
        pol_sparse.light_background,
        true,
    )
    .unwrap();
    assert_eq!(
        detect_lane_centers(&corr_sparse, sw, sh, 0.0)
            .unwrap()
            .len(),
        4
    );

    if let Some(bactin_path) = std::env::var_os("PIXELOLOGY_TEST_CROPS_DIR")
        .map(|d| std::path::PathBuf::from(d).join("wb_bactin_45kda_strip.png"))
    {
        if bactin_path.exists() {
            let (rw, rh, rgray) = plane0_gray(&decode_path(&bactin_path).unwrap());
            let pol_bactin = detect_blot_polarity(&rgray, rw, rh).unwrap();
            println!(
                "[AFTER] wb_bactin_45kda_strip.png light_background = {}",
                pol_bactin.light_background
            );
            assert!(
                pol_bactin.light_background,
                "wb_bactin_45kda_strip.png polarity inverted!"
            );
        }
    }

    // 6C: Saturated flat-top single band must NOT split into 4-14 sub-peaks!
    let mut flattop = vec![0.0_f64; 160];
    for (y, slot) in flattop.iter_mut().enumerate() {
        let raw_g = 400.0 * det_exp(-0.5 * (((y as f64) - 80.0) / 5.5).powi(2));
        let noise = ((((y * 97 + 31) % 19) as f64) - 9.0) * 0.15;
        *slot = (raw_g.min(180.0) + noise).max(0.0);
    }
    let ft_peaks = deconvolve_lane_peaks(&flattop, &PeakDeconvParams::default()).unwrap();
    assert_eq!(
        ft_peaks.len(),
        1,
        "saturated flat-top single band split into {} peaks",
        ft_peaks.len()
    );

    // 6D: Correlated & half-rectified film grain blank lane must produce 0 false peaks,
    //     and smooth_sigma_px > 128.0 must be rejected.
    let mut rng = deterministic_rng(8812);
    let raw_noise: Vec<f64> = (0..256).map(|_| 4.0 * next_normal_f64(&mut rng)).collect();
    let mut corr_film = vec![0.0_f64; 256];
    for (i, slot) in corr_film.iter_mut().enumerate() {
        let mut s = 0.0;
        let mut wsum = 0.0;
        for d in -6isize..=6 {
            let j = (i as isize + d).clamp(0, 255) as usize;
            let wgt = det_exp(-0.5 * ((d as f64) / 2.0).powi(2));
            s += raw_noise[j] * wgt;
            wsum += wgt;
        }
        *slot = (s / wsum).max(0.0);
    }
    let blank_peaks = deconvolve_lane_peaks(
        &corr_film,
        &PeakDeconvParams {
            min_snr: 3.5,
            ..PeakDeconvParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        blank_peaks.len(),
        0,
        "rectified correlated film grain produced {} false peaks",
        blank_peaks.len()
    );

    let err_sigma = deconvolve_lane_peaks(
        &flattop,
        &PeakDeconvParams {
            smooth_sigma_px: 129.0,
            ..PeakDeconvParams::default()
        },
    );
    assert!(matches!(err_sigma, Err(EngineError::InvalidInput(_))));
    assert!(sliding_paraboloid_background(&blot_alone, bw, bh, f64::NAN, false, false).is_err());
    assert_eq!(
        rolling_disk_1d_baseline(&lane_alone, f64::INFINITY),
        lane_alone
    );
}

// ===========================================================================
// 7. [P2] MolBio & Agarose MW Ladder: EMSA Flat Control, Cytokine Pitch &
//         De-Novo/Silenced Rankings, 2D-PAGE Rolling-Ball + HF Noise, Ladder
// ===========================================================================

#[test]
fn finding7_molbio_emsa_flat_control_cytokine_dige_and_mw_ladder() {
    // 7A: EMSA zero-binding flat control must NEVER fabricate Kd = 1.0 nM or fitted(100nM) = 0.99!
    let (ew, eh) = (240usize, 160usize);
    let mut emsa_neg = vec![10.0_f64; ew * eh];
    for lane in 0..6 {
        let cx = 24.0 + (lane as f64) * 38.0;
        for y in 0..eh {
            for x in 0..ew {
                emsa_neg[y * ew + x] += 800.0
                    * det_exp(
                        -0.5 * ((((x as f64) - cx) / 7.0).powi(2)
                            + (((y as f64) - 115.0) / 4.0).powi(2)),
                    );
            }
        }
    }
    let emsa_rep = analyze_emsa(
        &emsa_neg,
        ew,
        eh,
        &EmsaParams {
            concentrations_nm: vec![0.0, 1.0, 3.0, 10.0, 30.0, 100.0],
            ..EmsaParams::default()
        },
    )
    .unwrap();
    assert!(!emsa_rep.fit.kd_identifiable);
    assert!(!emsa_rep.fit.converged);
    assert_eq!(emsa_rep.fit.kd, 0.0);
    assert!(emsa_rep.fit.b_max < 0.05);
    assert!(emsa_rep.lanes.last().unwrap().fitted_fraction < 0.05);

    // 7B: Cytokine array missing outer columns (cols 2..3 unexpressed in treated membrane)
    //     + de-novo induced (0 -> 900) and silenced (800 -> 0) top rankings!
    let (cw, ch) = (160usize, 100usize);
    let mut ctrl_mem = vec![10.0_f64; cw * ch];
    let mut treat_mem = vec![10.0_f64; cw * ch];
    let add_dot = |buf: &mut [f64], r: usize, c: usize, amp: f64| {
        let cx = 32.0 + (c as f64) * 32.0;
        let cy = 33.0 + (r as f64) * 34.0;
        for y in 0..ch {
            for x in 0..cw {
                let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                buf[y * cw + x] += amp * det_exp(-0.5 * d2 / 9.0);
            }
        }
    };
    for c in [0, 1] {
        add_dot(&mut ctrl_mem, 0, c, 1000.0);
        add_dot(&mut treat_mem, 0, c, 1000.0);
        add_dot(&mut treat_mem, 1, c, 900.0); // IL-6 de-novo induced! (Note: cols 2,3 in treat_mem are BOTH 0!)
    }
    for c in [2, 3] {
        add_dot(&mut ctrl_mem, 1, c, 800.0); // TNFa silenced in treat_mem!
    }
    let mut labels = BTreeMap::new();
    labels.insert("1,0".into(), "IL-6_de_novo".into());
    labels.insert("1,2".into(), "TNFa_silenced".into());
    let cyto_rep = analyze_cytokine_array(
        &treat_mem,
        cw,
        ch,
        Some(&ctrl_mem),
        &CytokineArrayParams {
            rows: 2,
            cols: 4,
            spot_radius_px: 6.0,
            duplicate_axis: DuplicateAxis::Horizontal,
            positive_ref_spots: vec![[0, 0], [0, 1]],
            negative_ref_spots: vec![[0, 2], [0, 3]],
            analyte_labels: labels,
            ..CytokineArrayParams::default()
        },
    )
    .unwrap();
    assert!(
        (cyto_rep.grid_transform.a00 - 32.0).abs() < 2.5,
        "missing outer columns collapsed cytokine grid pitch: a00={} vs 32.0",
        cyto_rep.grid_transform.a00
    );
    assert_eq!(
        cyto_rep.rankings.len(),
        2,
        "de-novo and silenced cytokines must both appear in rankings"
    );
    let il6 = cyto_rep
        .rankings
        .iter()
        .find(|r| r.label == "IL-6_de_novo")
        .unwrap();
    let tnfa = cyto_rep
        .rankings
        .iter()
        .find(|r| r.label == "TNFa_silenced")
        .unwrap();
    assert!(il6.log2_fold_change > 8.0);
    assert!(tnfa.log2_fold_change < -8.0);

    // 7C: 2D-PAGE/DIGE uneven background ramp + Laplacian HF noise + sigma_max <= 128.0 bound
    let (gw, gh) = (128usize, 128usize);
    let mut rng = deterministic_rng(5150);
    let mut ref_gel = vec![0.0_f64; gw * gh];
    let mut test_gel = vec![0.0_f64; gw * gh];
    let spots = [
        (28.0, 30.0, 140.0, 1.0),
        (68.0, 32.0, 160.0, 2.2),
        (96.0, 44.0, 130.0, 0.5),
        (34.0, 88.0, 175.0, 1.0),
        (82.0, 92.0, 150.0, 2.8),
    ];
    for y in 0..gh {
        for x in 0..gw {
            // Steep 380-unit background stain gradient (would inflate global MAD to ~120 without rolling-ball & Laplacian HF noise!)
            let bg = 40.0 + 1.8 * (x as f64) + 1.4 * (y as f64);
            ref_gel[y * gw + x] = bg + 1.5 * next_normal_f64(&mut rng);
            test_gel[y * gw + x] = bg + 1.5 * next_normal_f64(&mut rng);
            for &(sx, sy, amp, fc) in &spots {
                let d2 = ((x as f64) - sx).powi(2) + ((y as f64) - sy).powi(2);
                let g = det_exp(-0.5 * d2 / (2.4 * 2.4));
                ref_gel[y * gw + x] += amp * g;
                test_gel[y * gw + x] += amp * fc * g;
            }
        }
    }
    let dige_params = DigeParams {
        polarity: PolarityMode::LightOnDark,
        sigma_min: 1.4,
        sigma_max: 4.0,
        num_scales: 4,
        min_snr: 5.0,
        nms_radius_px: 5,
        max_match_dist_px: 6.0,
        alignment_mode: DigeAlignmentMode::None,
        fold_change_threshold: 1.5,
    };
    let dige_rep =
        analyze_2d_page_dige(&ref_gel, &test_gel, gw, gh, None, None, &dige_params).unwrap();
    assert_eq!(dige_rep.matched_spots.len(), 5);

    let bad_dige = analyze_2d_page_dige(
        &ref_gel,
        &test_gel,
        gw,
        gh,
        None,
        None,
        &DigeParams {
            sigma_max: 129.0,
            ..dige_params
        },
    );
    assert!(matches!(bad_dige, Err(EngineError::InvalidInput(_))));

    // 7D: Agarose MW calibration rejects inverted & non-monotonic ladders + flags NaN Rf
    let inverted = [(0.2, 100.0), (0.5, 1000.0), (0.8, 10_000.0)];
    assert!(matches!(
        fit_mw_calibration(&inverted, MwModelKind::LogLinear, "bp"),
        Err(EngineError::CalibrationError(_))
    ));
    let non_mono = [(0.2, 5000.0), (0.4, 1000.0), (0.5, 3000.0), (0.8, 200.0)];
    assert!(matches!(
        fit_mw_calibration(&non_mono, MwModelKind::Pchip, "bp"),
        Err(EngineError::CalibrationError(_))
    ));
    let valid_cal = fit_mw_calibration(
        &[(0.15, 5000.0), (0.40, 1500.0), (0.75, 300.0)],
        MwModelKind::Pchip,
        "bp",
    )
    .unwrap();
    let nan_pred = valid_cal.predict(f64::NAN);
    assert!(nan_pred.mw.is_nan() && nan_pred.extrapolated);
}
