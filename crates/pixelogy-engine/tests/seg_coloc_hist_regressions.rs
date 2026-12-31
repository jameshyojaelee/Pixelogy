//! Segmentation, colocalization, and histogram regression tests covering:
//! 1. Sparse-foreground vs hot-pixel clamping parity (2D <-> 3D, float32 [0,1], [-1e308, 1e308]).
//! 2. Confluent (>50% fg) 2D blank-field gate & Vincent scale-relative EPS invariance.
//! 3. `voronoi_cytoplasmic_rings` non-zero gap boundary (`> gap_sq`) & positive width validation.
//! 4. Colocalization: `pearson_r <= 0` short-circuit, negative-intercept (`Tb <= min_b`) guard,
//!    fast Costes bisection parity, and large-slide deterministic permutation calibration.
//! 5. `histogram::detect_saturation`: heavy (>= 25%) plateau, < 4 px float32 [0, 1] clipping,
//!    and signed `I16` negative floor semantics.

use pixelogy_codecs::types::PixelBuffer;
use pixelogy_engine::histogram::{
    auto_contrast_bounds, compute_histogram, detect_saturation, SaturationSeverity,
};
use pixelogy_engine::math::det_exp;
use pixelogy_engine::microscopy::{
    auto_threshold, compute_colocalization, h_maxima_2d, morphological_reconstruction_dilation,
    threshold_otsu, threshold_triangle, threshold_yen, voronoi_cytoplasmic_rings,
    ColocalizationParams, ThresholdMethod,
};
use pixelogy_engine::objects3d::{segment_and_measure_3d, Objects3dParams};

fn splitmix(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) / ((1u64 << 53) as f64)
}

#[test]
fn sparse_confocal_signal_not_clamped_hot_pixel_immune_and_extreme_span_finite() {
    // Realistic sparse-foreground 3D confocal intensity profile resembling BBBC034
    // (background ~413 +/- 10, 0.35% nuclear core voxels in 501..1388).
    let (w, h, d) = (32usize, 32usize, 16usize);
    let n = w * h * d;
    let mut rng = 0xBBBC_0340_1234_5678u64;
    let mut vol = Vec::with_capacity(n);
    for i in 0..n {
        let u = splitmix(&mut rng);
        if i % 25 == 0 {
            // Moderate nuclear body (~4%)
            vol.push(460.0 + libm::floor(u * 60.0));
        } else if i % 300 == 0 {
            // Sparse bright nuclear core (~0.33%, previously clipped by k = n/250!)
            vol.push(520.0 + libm::floor(u * 860.0));
        } else {
            // Camera dark offset + noise
            let g = (splitmix(&mut rng) + splitmix(&mut rng) - 1.0) * 18.0;
            vol.push((413.0 + libm::round(g)).clamp(350.0, 445.0));
        }
    }

    // 1. Exact 2D <-> 3D bit-for-bit auto_threshold parity across all methods
    for method in [
        ThresholdMethod::Otsu,
        ThresholdMethod::Yen,
        ThresholdMethod::Triangle,
        ThresholdMethod::Li,
    ] {
        let t2d = auto_threshold(&vol, method).unwrap();
        let seg3d = segment_and_measure_3d(
            &vol,
            w,
            h,
            d,
            &Objects3dParams {
                threshold_method: method,
                use_watershed: false,
                min_voxel_count: 1,
                ..Objects3dParams::default()
            },
        )
        .unwrap();
        assert_eq!(
            seg3d.threshold_used.to_bits(),
            t2d.to_bits(),
            "2D/3D threshold parity broken for {method:?}"
        );
    }

    // 2. Float32 [0, 1] scale invariance (dividing by 65535.0)
    let vol_f32: Vec<f64> = vol.iter().map(|&v| v / 65_535.0).collect();
    for method in [
        ThresholdMethod::Otsu,
        ThresholdMethod::Yen,
        ThresholdMethod::Triangle,
    ] {
        let t_raw = auto_threshold(&vol, method).unwrap();
        let t_unit = auto_threshold(&vol_f32, method).unwrap();
        let rel_err = (t_unit * 65_535.0 - t_raw).abs() / t_raw.abs().max(1e-12);
        assert!(
            rel_err < 1e-10,
            "float32 [0,1] scale invariance failed for {method:?}: raw={t_raw}, scaled={}",
            t_unit * 65_535.0
        );
    }

    // 3. Hot-pixel immunity: a single 65535 hot pixel must not pull Otsu into thousands
    let mut with_hot = vol.clone();
    with_hot[17] = 65_535.0;
    let t_clean = threshold_otsu(&vol).unwrap();
    let t_hot = threshold_otsu(&with_hot).unwrap();
    assert!(
        (t_hot - t_clean).abs() < 30.0,
        "isolated 65535 hot pixel corrupted Otsu: clean={t_clean}, hot={t_hot}"
    );
    let seg_hot = segment_and_measure_3d(
        &with_hot,
        w,
        h,
        d,
        &Objects3dParams {
            use_watershed: false,
            min_voxel_count: 1,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(seg_hot.threshold_used.to_bits(), t_hot.to_bits());

    // 4. Extreme float span [-1e308, 1e308] must NEVER produce inf or NaN
    let mut extreme = vec![-1e308_f64; 512];
    extreme.extend(vec![1e308_f64; 512]);
    let t_ext_otsu = threshold_otsu(&extreme).unwrap();
    let t_ext_yen = threshold_yen(&extreme).unwrap();
    let t_ext_tri = threshold_triangle(&extreme).unwrap();
    assert!(t_ext_otsu.is_finite(), "extreme Otsu returned {t_ext_otsu}");
    assert!(t_ext_yen.is_finite(), "extreme Yen returned {t_ext_yen}");
    assert!(
        t_ext_tri.is_finite(),
        "extreme Triangle returned {t_ext_tri}"
    );
    let seg_ext = segment_and_measure_3d(
        &extreme,
        8,
        8,
        16,
        &Objects3dParams {
            use_watershed: false,
            min_voxel_count: 1,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert!(seg_ext.threshold_used.is_finite());
    assert_eq!(seg_ext.threshold_used.to_bits(), t_ext_otsu.to_bits());
}

#[test]
fn vincent_eps_and_h_maxima_scale_invariance() {
    let w = 32usize;
    let h = 32usize;
    let mut base = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let d1 = libm::hypot(x as f64 - 10.0, y as f64 - 16.0);
            let d2 = libm::hypot(x as f64 - 22.0, y as f64 - 16.0);
            base[y * w + x] = (7.0 - d1).max(0.0).max((4.0 - d2).max(0.0));
        }
    }
    let ref_hmax = h_maxima_2d(&base, w, h, 2.5);
    assert!(ref_hmax[16 * w + 10]);
    assert!(ref_hmax[16 * w + 22]);

    for scale in [1e-10_f64, 1e-4, 1e6] {
        let scaled: Vec<f64> = base.iter().map(|&v| v * scale).collect();
        let hm = h_maxima_2d(&scaled, w, h, 2.5 * scale);
        assert_eq!(
            hm, ref_hmax,
            "h_maxima_2d must be invariant across intensity scale={scale}"
        );
        let marker: Vec<f64> = scaled.iter().map(|&v| (v - 2.5 * scale).max(0.0)).collect();
        let rec = morphological_reconstruction_dilation(&marker, &scaled, w, h);
        for (&r, &m) in rec.iter().zip(scaled.iter()) {
            assert!(r <= m + 1e-9 * scale);
        }
    }
}

#[test]
fn voronoi_cytoplasmic_rings_gap_boundary_and_validation() {
    let w = 21usize;
    let h = 21usize;
    let mut nuc = vec![0u32; w * h];
    nuc[10 * w + 10] = 1;

    // Non-positive ring_width_um and negative gap_um must be rejected
    assert!(voronoi_cytoplasmic_rings(&nuc, w, h, 1.0, 0.0, 0.0, None).is_err());
    assert!(voronoi_cytoplasmic_rings(&nuc, w, h, 1.0, 0.0, -2.0, None).is_err());
    assert!(voronoi_cytoplasmic_rings(&nuc, w, h, 1.0, -0.5, 2.0, None).is_err());

    // gap_um = 1.0 px, ring_width_um = 2.0 px -> exact 1-px gap at d == 1 must be excluded (`> gap_sq`),
    // while diagonal d = sqrt(2) and d = 2, 3 must be included!
    let (cells, rings) = voronoi_cytoplasmic_rings(&nuc, w, h, 1.0, 1.0, 2.0, None).unwrap();
    assert_eq!(cells[10 * w + 10], 1);
    assert_eq!(rings[10 * w + 10], 0);
    // Distance exactly 1.0 px (cardinal neighbors): must be empty gap!
    assert_eq!(rings[10 * w + 9], 0, "d=1 px must be excluded by gap_um=1");
    assert_eq!(rings[10 * w + 11], 0);
    assert_eq!(rings[9 * w + 10], 0);
    assert_eq!(rings[11 * w + 10], 0);
    // Distance sqrt(2) > 1.0 and distance 3.0 <= 3.0: must be inside ring!
    assert_eq!(rings[9 * w + 9], 1);
    assert_eq!(rings[10 * w + 12], 1);
    assert_eq!(rings[10 * w + 13], 1);
    // Distance 4.0 > outer (3.0): outside ring
    assert_eq!(rings[10 * w + 14], 0);

    // gap_um = 0.0 -> cardinal neighbors at d = 1.0 ARE included in the ring
    let (_, rings_nogap) = voronoi_cytoplasmic_rings(&nuc, w, h, 1.0, 0.0, 2.0, None).unwrap();
    assert_eq!(rings_nogap[10 * w + 9], 1);
    assert_eq!(rings_nogap[10 * w + 12], 1);
    assert_eq!(rings_nogap[10 * w + 13], 0);
}

#[test]
fn coloc_shortcircuit_negative_intercept_guard_and_fast_parity() {
    let w = 64usize;
    let h = 64usize;
    let n = w * h;

    // 1. Negative Pearson r short-circuits permutations with p = 1.0, tM1 = tM2 = 0.0
    let mut a_neg = vec![10.0_f64; n];
    let mut b_neg = vec![10.0_f64; n];
    for y in 0..h {
        for x in 0..w {
            if x < w / 2 {
                a_neg[y * w + x] = 200.0;
            } else {
                b_neg[y * w + x] = 200.0;
            }
        }
    }
    let res_neg = compute_colocalization(
        &a_neg,
        &b_neg,
        w,
        h,
        None,
        &ColocalizationParams {
            n_permutations: 200,
            seed: 42,
            ..ColocalizationParams::default()
        },
    )
    .unwrap();
    assert!(res_neg.pearson_r < -0.5);
    assert_eq!(res_neg.costes_status, "no_positive_correlation");
    assert!(!res_neg.costes_thresholds_valid);
    assert_eq!(res_neg.costes_p_value, 1.0);
    assert_eq!(res_neg.manders_tm1, 0.0);
    assert_eq!(res_neg.manders_tm2, 0.0);

    // 2. Weakly correlated positive-offset channels with steep negative TLS intercept:
    // unrestricted Costes would push Tb < 0 < min_b and emit bogus tM1 = 1.0000!
    let mut rng = 0x5C52_0005_EEEE_u64;
    let mut a_wk = vec![0.0_f64; n];
    let mut b_wk = vec![0.0_f64; n];
    for i in 0..n {
        let u1 = splitmix(&mut rng);
        let u2 = splitmix(&mut rng);
        let shared = if i % 97 == 0 { 1.0 } else { 0.0 };
        a_wk[i] = 500.0 + u1 * 120.0 + shared * 400.0;
        b_wk[i] = 800.0 + u2 * 3000.0 + shared * 1500.0;
    }
    let res_wk = compute_colocalization(
        &a_wk,
        &b_wk,
        w,
        h,
        None,
        &ColocalizationParams {
            n_permutations: 20,
            seed: 42,
            ..ColocalizationParams::default()
        },
    )
    .unwrap();
    assert!(res_wk.pearson_r > 0.0);
    assert!(
        res_wk.manders_tm1 < 0.99,
        "weakly correlated positive-offset channels must never emit bogus tM1 = 1.0 (got {}, Tb={}, status={})",
        res_wk.manders_tm1,
        res_wk.costes_threshold_b,
        res_wk.costes_status
    );
    if res_wk.costes_status == "ok" {
        assert!(
            res_wk.costes_threshold_b >= 800.0 - 1e-6,
            "valid Costes Tb must stay >= min_b=800 (got {})",
            res_wk.costes_threshold_b
        );
    }

    // 3. Fast Costes bisection matches naive brute-force 32-step bisection on a >8192-pixel image
    let (wl, hl) = (128usize, 128usize);
    let mut a_corr = vec![0.0_f64; wl * hl];
    let mut b_corr = vec![0.0_f64; wl * hl];
    for y in 0..hl {
        for x in 0..wl {
            let mut sig = 0.0;
            for &(cx, cy) in &[(32.0, 32.0), (96.0, 40.0), (64.0, 96.0)] {
                let r2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                sig += 400.0 * det_exp(-r2 / 120.0);
            }
            let na = (splitmix(&mut rng) - 0.5) * 20.0;
            let nb = (splitmix(&mut rng) - 0.5) * 20.0;
            a_corr[y * wl + x] = (50.0 + sig + na).max(0.0);
            b_corr[y * wl + x] = (40.0 + 0.8 * sig + nb).max(0.0);
        }
    }
    let res_fast = compute_colocalization(
        &a_corr,
        &b_corr,
        wl,
        hl,
        None,
        &ColocalizationParams {
            n_permutations: 40,
            seed: 9,
            ..ColocalizationParams::default()
        },
    )
    .unwrap();
    assert_eq!(res_fast.costes_status, "ok");
    assert!(res_fast.costes_p_value < 0.05);

    // Independent brute-force Costes bisection on [valid_lo, valid_hi]
    let min_a = a_corr.iter().copied().fold(f64::INFINITY, f64::min);
    let max_a = a_corr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let min_b = b_corr.iter().copied().fold(f64::INFINITY, f64::min);
    let max_b = b_corr.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let slope = res_fast.costes_slope_a;
    let intercept = res_fast.costes_intercept_b;
    let mut lo = min_a.max((min_b - intercept) / slope);
    let mut hi = max_a.min((max_b - intercept) / slope);
    for _ in 0..32 {
        let mid = 0.5 * (lo + hi);
        let tb = slope * mid + intercept;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..a_corr.len() {
            if a_corr[i] <= mid || b_corr[i] <= tb {
                xs.push(a_corr[i]);
                ys.push(b_corr[i]);
            }
        }
        let r_b = if xs.len() < 3 {
            -1.0
        } else {
            let mx = xs.iter().sum::<f64>() / xs.len() as f64;
            let my = ys.iter().sum::<f64>() / ys.len() as f64;
            let mut sxx = 0.0;
            let mut syy = 0.0;
            let mut sxy = 0.0;
            for j in 0..xs.len() {
                let dx = xs[j] - mx;
                let dy = ys[j] - my;
                sxx += dx * dx;
                syy += dy * dy;
                sxy += dx * dy;
            }
            if sxx * syy < 1e-30 {
                0.0
            } else {
                sxy / (sxx * syy).sqrt()
            }
        };
        if r_b <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    assert!(
        (res_fast.costes_threshold_a - lo).abs() < 1e-3,
        "fast Costes Ta={} diverged from brute-force {lo}",
        res_fast.costes_threshold_a
    );

    // 4. Large-ROI (> 524K px) deterministic strided permutation produces calibrated z-score & p < 0.05
    let (wb, hb) = (800usize, 700usize);
    let mut a_big = vec![0.0_f64; wb * hb];
    let mut b_big = vec![0.0_f64; wb * hb];
    for y in 0..hb {
        for x in 0..wb {
            let blob = if ((x / 16) + (y / 16)) % 5 == 0 {
                100.0
            } else {
                0.0
            };
            a_big[y * wb + x] = 10.0 + blob + splitmix(&mut rng) * 15.0;
            b_big[y * wb + x] = 15.0 + 0.7 * blob + splitmix(&mut rng) * 15.0;
        }
    }
    let big1 = compute_colocalization(
        &a_big,
        &b_big,
        wb,
        hb,
        None,
        &ColocalizationParams {
            psf_block_size_px: Some(8),
            n_permutations: 30,
            seed: 123,
            manual_thresholds: None,
        },
    )
    .unwrap();
    let big2 = compute_colocalization(
        &a_big,
        &b_big,
        wb,
        hb,
        None,
        &ColocalizationParams {
            psf_block_size_px: Some(8),
            n_permutations: 30,
            seed: 123,
            manual_thresholds: None,
        },
    )
    .unwrap();
    assert_eq!(big1, big2, "large-slide coloc must be bit-deterministic");
    assert!(big1.costes_p_value < 0.05);
    assert!(big1.costes_z_score > 10.0);
}

#[test]
fn histogram_saturation_heavy_plateau_f32_unit_and_signed_i16() {
    // 1. Heavily clipped (>= 25%, here 37.5%) ADC plateau at 50,000 in U16
    let (w, h) = (32usize, 32usize);
    let mut heavy = vec![1000u16; w * h];
    for y in 0..12 {
        for x in 0..w {
            heavy[y * w + x] = 50_000;
        }
    }
    let rep_heavy = detect_saturation(&PixelBuffer::U16(heavy), w, h, 16);
    assert!(
        rep_heavy.flat_top_plateau_detected,
        "heavily clipped 37.5% plateau must be detected"
    );
    assert_eq!(rep_heavy.severity, SaturationSeverity::Saturated);
    assert_eq!(rep_heavy.detector_ceiling, 50_000.0);
    assert!(rep_heavy.saturated_fraction >= 0.37);

    // 2. < 4 px clipped float32 [0, 1] image (only 2 isolated pixels at 1.0)
    let mut f32_unit = vec![0.25_f32; w * h];
    f32_unit[5 * w + 5] = 1.0;
    f32_unit[20 * w + 20] = 1.0;
    for bit_depth in [32u8, 16u8] {
        let rep_f32 = detect_saturation(&PixelBuffer::F32(f32_unit.clone()), w, h, bit_depth);
        assert_eq!(
            rep_f32.detector_ceiling, 1.0,
            "float32 [0,1] ceiling must be 1.0 for bit_depth={bit_depth}"
        );
        assert_eq!(rep_f32.saturated_pixel_count, 2);
        assert_eq!(rep_f32.severity, SaturationSeverity::Saturated);
    }
    // Non-saturated float32 [0, 1] image (max = 0.75) stays None
    let f32_clean = vec![0.75_f32; w * h];
    let rep_f32_clean = detect_saturation(&PixelBuffer::F32(f32_clean), w, h, 32);
    assert_eq!(rep_f32_clean.detector_ceiling, 1.0);
    assert_eq!(rep_f32_clean.saturated_pixel_count, 0);
    assert_eq!(rep_f32_clean.severity, SaturationSeverity::None);

    // 3. Signed I16 negative values (e.g. CT Hounsfield units [-1024, 3071]) must NOT be
    //    miscounted as floor-clipped (`zero_pixel_count == 0`), while i16::MIN (-32768) IS counted!
    let mut ct: Vec<i16> = (0..(w * h))
        .map(|i| -1024 + ((i * 7) % 4096) as i16)
        .collect();
    let rep_ct = detect_saturation(&PixelBuffer::I16(ct.clone()), w, h, 16);
    assert_eq!(rep_ct.detector_floor, f64::from(i16::MIN));
    assert_eq!(
        rep_ct.zero_pixel_count, 0,
        "valid negative I16 intensities must not be counted as floor-clipped"
    );
    ct[0] = i16::MIN;
    ct[1] = i16::MIN;
    ct[2] = i16::MIN;
    let rep_ct_floor = detect_saturation(&PixelBuffer::I16(ct), w, h, 16);
    assert_eq!(rep_ct_floor.zero_pixel_count, 3);

    // 4. Verify O(N) quickselect compute_histogram & auto_contrast_bounds on F32 match exact quantiles
    let f32_seq: Vec<f32> = (0..1001).map(|i| i as f32 * 0.5).collect();
    let hist = compute_histogram(&PixelBuffer::F32(f32_seq.clone()), 100);
    assert_eq!(hist.count, 1001);
    assert!((hist.min - 0.0).abs() < 1e-9);
    assert!((hist.max - 500.0).abs() < 1e-9);
    assert!((hist.median - 250.0).abs() < 1e-9);
    assert!((hist.mad - 125.0).abs() < 1e-9);
    assert!((hist.p01 - 5.0).abs() < 1e-6);
    assert!((hist.p99 - 495.0).abs() < 1e-6);
    assert!((hist.p99_9 - 499.5).abs() < 1e-6);
    let ac = auto_contrast_bounds(&PixelBuffer::F32(f32_seq), 1.0, 99.0);
    assert!((ac.min - 5.0).abs() < 1e-6);
    assert!((ac.max - 495.0).abs() < 1e-6);
}
