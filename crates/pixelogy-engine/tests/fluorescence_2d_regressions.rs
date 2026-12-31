//! Regression tests for 2D fluorescent nuclear segmentation hardening (`segment_nuclei_watershed`
//! and Vincent hybrid geodesic reconstruction in `pixelogy_engine::microscopy`).

use pixelogy_engine::microscopy::{
    h_maxima_2d, morphological_reconstruction_dilation, segment_nuclei_watershed,
    NucleiWatershedParams, ThresholdMethod,
};

fn splitmix_unit(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) / ((1u64 << 53) as f64)
}

fn binary_dice(gt: &[bool], labels: &[u32]) -> f64 {
    let mut inter = 0usize;
    let mut g_cnt = 0usize;
    let mut p_cnt = 0usize;
    for (&g, &l) in gt.iter().zip(labels.iter()) {
        let p = l > 0;
        if g {
            g_cnt += 1;
        }
        if p {
            p_cnt += 1;
        }
        if g && p {
            inter += 1;
        }
    }
    if g_cnt + p_cnt == 0 {
        1.0
    } else {
        (2.0 * inter as f64) / ((g_cnt + p_cnt) as f64)
    }
}

#[test]
fn blank_fluorescence_well_returns_zero_nuclei() {
    let w = 256usize;
    let h = 256usize;
    let mut rng = 0xB1A4_C0DE_1234_5678u64;
    let mut img = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            // Smooth camera vignetting dome (140..168) + symmetric read noise (~+-5), zero cells
            let nx = (x as f64 - 128.0) / 128.0;
            let ny = (y as f64 - 128.0) / 128.0;
            let dome = 162.0 - 14.0 * (nx * nx + ny * ny);
            let noise = (splitmix_unit(&mut rng) + splitmix_unit(&mut rng) - 1.0) * 8.0;
            img[y * w + x] = dome + noise;
        }
    }

    let (labels, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    assert_eq!(
        count, 0,
        "blank shaded fluorescence well must emit 0 nuclei, got {count}"
    );
    assert!(labels.iter().all(|&l| l == 0));
}

#[test]
fn sparse_single_nucleus_on_8bit_dark_background_not_clipped_as_debris() {
    let w = 256usize;
    let h = 256usize;
    let mut rng = 0x5A17_0001_FEED_BEEFu64;
    let mut img = vec![0.0_f64; w * h];
    let mut gt = vec![false; w * h];

    // Quantized 8-bit dark background (values 3..4, p10=p25=p50=3)
    for v in &mut img {
        *v = if splitmix_unit(&mut rng) < 0.7 {
            3.0
        } else {
            4.0
        };
    }

    // Single nucleus covering ~0.2% of image area (radius 6.5 px, peak intensity ~95)
    let cx = 132.0_f64;
    let cy = 118.0_f64;
    let r = 6.5_f64;
    for y in 0..h {
        for x in 0..w {
            let d = libm::hypot(x as f64 - cx, y as f64 - cy);
            if d <= r {
                gt[y * w + x] = true;
                img[y * w + x] = (92.0 * libm::exp(-(d * d) / (2.0 * 4.5 * 4.5))).max(35.0);
            }
        }
    }

    let (labels, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    let dice = binary_dice(&gt, &labels);
    assert_eq!(
        count, 1,
        "sparse single nucleus must not be clipped at p99.5 (got {count})"
    );
    assert!(
        dice > 0.85,
        "sparse single nucleus mask should achieve Dice > 0.85 (got {dice:.3})"
    );
}

#[test]
fn high_dynamic_range_mixed_dim_and_bright_nuclei_recovered() {
    let w = 256usize;
    let h = 256usize;
    let mut rng = 0xD1A2_BEEF_9999_1111u64;
    let mut img = vec![0.0_f64; w * h];
    let mut gt = vec![false; w * h];

    for v in &mut img {
        *v = 14.0 + (splitmix_unit(&mut rng) - 0.5) * 4.0;
    }

    // 4x4 grid of nuclei (radius 8 px): 12 dim interphase (+55) + 4 bright mitotic (+235)
    for gy in 0..4usize {
        for gx in 0..4usize {
            let cx = 32.0 + gx as f64 * 60.0;
            let cy = 32.0 + gy as f64 * 60.0;
            let amp = if gx == 0 { 235.0 } else { 55.0 };
            for y in 0..h {
                for x in 0..w {
                    let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                    if d <= 8.0 {
                        gt[y * w + x] = true;
                        let profile = 0.55 + 0.45 * libm::exp(-(d * d) / (2.0 * 5.0 * 5.0));
                        img[y * w + x] = (img[y * w + x] + amp * profile).min(255.0);
                    }
                }
            }
        }
    }

    let (labels, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    let dice = binary_dice(&gt, &labels);
    assert_eq!(
        count, 16,
        "all 12 dim + 4 bright mitotic nuclei must be recovered (got {count})"
    );
    assert!(
        dice > 0.90,
        "high-DR fluorescence mask should achieve Dice > 0.90 (got {dice:.3})"
    );
}

#[test]
fn uneven_background_halo_flattened_without_flooding() {
    let w = 256usize;
    let h = 256usize;
    let mut img = vec![0.0_f64; w * h];
    let mut gt = vec![false; w * h];

    // Strong asymmetric autofluorescence halo spanning 5..65 across the field
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - 75.0;
            let dy = y as f64 - 80.0;
            let halo = 60.0 * libm::exp(-(dx * dx + dy * dy) / (2.0 * 75.0 * 75.0));
            img[y * w + x] = 5.0 + halo;
        }
    }

    // 16 nuclei of radius 6 px, +65 signal above the local halo
    for gy in 0..4usize {
        for gx in 0..4usize {
            let cx = 36.0 + gx as f64 * 58.0;
            let cy = 36.0 + gy as f64 * 58.0;
            for y in 0..h {
                for x in 0..w {
                    let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                    if d <= 6.0 {
                        gt[y * w + x] = true;
                        let profile = 0.6 + 0.4 * libm::exp(-(d * d) / (2.0 * 4.0 * 4.0));
                        img[y * w + x] += 65.0 * profile;
                    }
                }
            }
        }
    }

    let (labels, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    let dice = binary_dice(&gt, &labels);
    assert!(
        (15..=17).contains(&count),
        "uneven-background halo field must recover ~16 nuclei without flooding (got {count})"
    );
    assert!(
        dice > 0.80,
        "uneven-background flattened mask must achieve Dice > 0.80 (got {dice:.3})"
    );
}

#[test]
fn large_nuclei_with_internal_nucleoli_holes_do_not_shatter() {
    let w = 256usize;
    let h = 192usize;
    let mut img = vec![10.0_f64; w * h];
    let centers = [
        (48.0, 52.0),
        (128.0, 52.0),
        (208.0, 52.0),
        (48.0, 138.0),
        (128.0, 138.0),
        (208.0, 138.0),
    ];

    for &(cx, cy) in &centers {
        for y in 0..h {
            for x in 0..w {
                let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                if d <= 20.0 {
                    // Dark interior nucleolus hole (radius 4 px) off-center inside the nucleus
                    let dh = libm::hypot(x as f64 - (cx + 5.0), y as f64 - (cy - 3.0));
                    if dh > 4.0 {
                        img[y * w + x] = 180.0;
                    }
                }
            }
        }
    }

    let (_, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    assert_eq!(
        count, 6,
        "large nuclei with interior nucleoli holes must remain intact (got {count})"
    );
}

#[test]
fn small_touching_nuclei_split_and_tiny_isolated_preserved() {
    let w = 160usize;
    let h = 128usize;
    let mut img = vec![8.0_f64; w * h];

    // Three touching pairs of small nuclei (radius 4.5 px, center distance 7.5 px)
    // plus two isolated tiny nuclei (radius 3.5 px, area ~38 px)
    let nuclei = [
        (28.0, 32.0, 4.5),
        (35.5, 32.0, 4.5),
        (82.0, 32.0, 4.5),
        (89.5, 32.0, 4.5),
        (54.0, 86.0, 4.5),
        (61.5, 86.0, 4.5),
        (128.0, 36.0, 3.5),
        (128.0, 92.0, 3.5),
    ];
    for &(cx, cy, r) in &nuclei {
        for y in 0..h {
            for x in 0..w {
                let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                if d <= r {
                    let val = 20.0 + 180.0 * libm::exp(-(d * d) / (2.0 * (0.6 * r) * (0.6 * r)));
                    if val > img[y * w + x] {
                        img[y * w + x] = val;
                    }
                }
            }
        }
    }

    let (_, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    assert_eq!(
        count, 8,
        "touching small nuclei must split and isolated tiny nuclei must be preserved (got {count})"
    );
}

#[test]
fn explicit_manual_threshold_and_determinism_preserved() {
    let w = 64usize;
    let h = 64usize;
    // Low-SNR synthetic object that would trigger auto blank check, but manual_threshold must be honored
    let mut img = vec![100.0_f64; w * h];
    for y in 20..40 {
        for x in 20..40 {
            img[y * w + x] = 104.0;
        }
    }
    let snapshot = img.clone();
    let params = NucleiWatershedParams {
        threshold_method: ThresholdMethod::Otsu,
        manual_threshold: Some(102.0),
        h_maxima_h: 1.5,
        edt_smooth_sigma: 1.0,
        min_area_px: 12,
    };
    let (l1, c1) = segment_nuclei_watershed(&img, w, h, &params).unwrap();
    let (l2, c2) = segment_nuclei_watershed(&img, w, h, &params).unwrap();
    assert_eq!(img, snapshot, "input image must never be mutated");
    assert_eq!(c1, 1, "explicit manual_threshold must be honored");
    assert_eq!(c1, c2);
    assert_eq!(l1, l2, "segmentation must be bit-for-bit deterministic");
}

#[test]
fn vincent_hybrid_geodesic_reconstruction_satisfies_exact_fixed_point() {
    // Winding U-shaped ridge path that requires multiple propagation turns in Vincent hybrid FIFO
    let w = 48usize;
    let h = 48usize;
    let mut mask = vec![-5.0_f64; w * h];
    // Draw a winding spiral/serpentine ridge at height +10.0
    for x in 4..44 {
        mask[6 * w + x] = 10.0;
        mask[22 * w + x] = 10.0;
        mask[38 * w + x] = 10.0;
    }
    for y in 6..=22 {
        mask[y * w + 43] = 10.0;
    }
    for y in 22..=38 {
        mask[y * w + 4] = 10.0;
    }
    // Single seed at one end of the serpentine ridge
    let mut marker = vec![-5.0_f64; w * h];
    marker[6 * w + 4] = 9.0;

    let rec = morphological_reconstruction_dilation(&marker, &mask, w, h);
    // Entire serpentine ridge must be flooded to 9.0
    assert!(
        (rec[38 * w + 43] - 9.0).abs() < 1e-10,
        "winding ridge end must reach marker height 9.0, got {}",
        rec[38 * w + 43]
    );
    // Verify exact geodesic fixed-point invariant at every pixel
    for y in 0..h {
        for x in 0..w {
            let p = y * w + x;
            assert!(rec[p] <= mask[p] + 1e-12);
            assert!(rec[p] >= marker[p].min(mask[p]) - 1e-12);
            for dy in -1isize..=1 {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    let nx = x as isize + dx;
                    if nx < 0 || nx >= w as isize {
                        continue;
                    }
                    let q = (ny as usize) * w + (nx as usize);
                    assert!(
                        rec[q] + 1e-9 >= rec[p].min(mask[q]),
                        "geodesic fixed-point violated at ({x},{y})->({nx},{ny})"
                    );
                }
            }
        }
    }

    // Two-peak prominence check with h_maxima_2d
    let mut peaks = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let d1 = libm::hypot(x as f64 - 14.0, y as f64 - 24.0);
            let d2 = libm::hypot(x as f64 - 34.0, y as f64 - 24.0);
            peaks[y * w + x] = (8.0 - d1).max(0.0).max((5.0 - d2).max(0.0));
        }
    }
    let h3 = h_maxima_2d(&peaks, w, h, 3.0);
    assert!(h3[24 * w + 14]);
    assert!(h3[24 * w + 34]);
    let h6 = h_maxima_2d(&peaks, w, h, 6.0);
    assert!(h6[24 * w + 14]);
    assert!(!h6[24 * w + 34]);
}

#[test]
fn confluent_62pct_fg_16_nuclei_never_rejected_as_blank() {
    let w = 256usize;
    let h = 256usize;
    let mut rng = 0xC04F_10E4_0016_9999u64;
    let mut img = vec![0.0_f64; w * h];
    let mut gt = vec![false; w * h];

    for v in &mut img {
        *v = 120.0 + (splitmix_unit(&mut rng) - 0.5) * 10.0;
    }
    // 4x4 grid of large nuclei (radius 28.5 px) covering ~62% of the entire field!
    for gy in 0..4usize {
        for gx in 0..4usize {
            let cx = 32.0 + gx as f64 * 64.0;
            let cy = 32.0 + gy as f64 * 64.0;
            for y in 0..h {
                for x in 0..w {
                    let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                    if d <= 28.5 {
                        gt[y * w + x] = true;
                        let profile = 0.65 + 0.35 * libm::exp(-(d * d) / (2.0 * 18.0 * 18.0));
                        img[y * w + x] += 360.0 * profile;
                    }
                }
            }
        }
    }
    let fg_frac = gt.iter().filter(|&&b| b).count() as f64 / ((w * h) as f64);
    assert!(
        fg_frac > 0.58 && fg_frac < 0.68,
        "expected ~62% confluent fg, got {:.1}%",
        fg_frac * 100.0
    );

    let (labels, count) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    let dice = binary_dice(&gt, &labels);
    assert_eq!(
        count, 16,
        "confluent 62% fg field must recover all 16 nuclei (never return 0!), got {count}"
    );
    assert!(dice > 0.90, "expected Dice > 0.90, got {dice:.3}");
}

#[test]
fn float32_unit_scale_invariance_and_nan_uneven_bg_safety() {
    let w = 256usize;
    let h = 256usize;
    let mut img = vec![0.0_f64; w * h];
    let mut gt = vec![false; w * h];

    // Asymmetric uneven-background halo + 16 nuclei
    for y in 0..h {
        for x in 0..w {
            let dx = x as f64 - 75.0;
            let dy = y as f64 - 80.0;
            img[y * w + x] = 5.0 + 60.0 * libm::exp(-(dx * dx + dy * dy) / (2.0 * 75.0 * 75.0));
        }
    }
    for gy in 0..4usize {
        for gx in 0..4usize {
            let cx = 36.0 + gx as f64 * 58.0;
            let cy = 36.0 + gy as f64 * 58.0;
            for y in 0..h {
                for x in 0..w {
                    let d = libm::hypot(x as f64 - cx, y as f64 - cy);
                    if d <= 6.0 {
                        gt[y * w + x] = true;
                        let profile = 0.6 + 0.4 * libm::exp(-(d * d) / (2.0 * 4.0 * 4.0));
                        img[y * w + x] += 65.0 * profile;
                    }
                }
            }
        }
    }

    let (lbl_raw, cnt_raw) =
        segment_nuclei_watershed(&img, w, h, &NucleiWatershedParams::default()).unwrap();
    // Scale to float32 [0, 1] range and even tiny [0, 1e-4] range
    for scale in [1.0 / 255.0, 1.0 / 65_535.0] {
        let scaled: Vec<f64> = img.iter().map(|&v| v * scale).collect();
        let (lbl_s, cnt_s) =
            segment_nuclei_watershed(&scaled, w, h, &NucleiWatershedParams::default()).unwrap();
        assert_eq!(
            cnt_s, cnt_raw,
            "count must be scale-invariant at scale={scale}: got {cnt_s} vs {cnt_raw}"
        );
        let mask_raw: Vec<bool> = lbl_raw.iter().map(|&l| l > 0).collect();
        let agreement = binary_dice(&mask_raw, &lbl_s);
        assert!(
            agreement > 0.999,
            "foreground mask must match across scale={scale} (agreement={agreement:.5})"
        );
    }

    // Blank shaded field scaled to float32 [0, 1] must still return 0
    let mut rng = 0xB1A4_C0DE_1234_5678u64;
    let mut blank_f32 = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let nx = (x as f64 - 128.0) / 128.0;
            let ny = (y as f64 - 128.0) / 128.0;
            let dome = 162.0 - 14.0 * (nx * nx + ny * ny);
            let noise = (splitmix_unit(&mut rng) + splitmix_unit(&mut rng) - 1.0) * 8.0;
            blank_f32[y * w + x] = (dome + noise) / 255.0;
        }
    }
    let (_, blank_cnt) =
        segment_nuclei_watershed(&blank_f32, w, h, &NucleiWatershedParams::default()).unwrap();
    assert_eq!(blank_cnt, 0, "float32 [0,1] blank well must return 0");

    // NaN patch inside bright halo background must NOT carve a 0.0 trough / bright halo FP
    let mut img_nan = img.clone();
    for y in 58..70 {
        for x in 58..70 {
            img_nan[y * w + x] = f64::NAN;
        }
    }
    let (lbl_nan, cnt_nan) =
        segment_nuclei_watershed(&img_nan, w, h, &NucleiWatershedParams::default()).unwrap();
    assert_eq!(
        cnt_nan, cnt_raw,
        "NaN patch in uneven background must not create halo FPs (got {cnt_nan} vs {cnt_raw})"
    );
    for y in 58..70 {
        for x in 58..70 {
            assert_eq!(lbl_nan[y * w + x], 0, "NaN pixels must remain background");
        }
    }

    // Invalid watershed parameters rejected cleanly without panic
    for bad in [
        NucleiWatershedParams {
            h_maxima_h: -0.5,
            ..NucleiWatershedParams::default()
        },
        NucleiWatershedParams {
            h_maxima_h: f64::NAN,
            ..NucleiWatershedParams::default()
        },
        NucleiWatershedParams {
            edt_smooth_sigma: -1.0,
            ..NucleiWatershedParams::default()
        },
        NucleiWatershedParams {
            edt_smooth_sigma: 128.5,
            ..NucleiWatershedParams::default()
        },
        NucleiWatershedParams {
            edt_smooth_sigma: 1e20,
            ..NucleiWatershedParams::default()
        },
        NucleiWatershedParams {
            manual_threshold: Some(f64::NAN),
            ..NucleiWatershedParams::default()
        },
    ] {
        assert!(
            segment_nuclei_watershed(&img, w, h, &bad).is_err(),
            "expected Err for invalid params {bad:?}"
        );
    }
}
