//! Advanced Compute Engine Regressions & Real-Data Contract Suite.
//!
//! Covers audit regressions across `deconv`, `registration`, `preclinical`, `phenotyper`,
//! `hcs`, `tracking`, `cellbio`, `spatial`, `wand`, `vesselness`, `skeleton`, `biophysics`,
//! `kinetics`, and `physiology`.

use std::fs;
use std::path::Path;

use pixelogy_codecs::decode_bytes;
use pixelogy_engine::biophysics::*;
use pixelogy_engine::cellbio::*;
use pixelogy_engine::deconv::*;
use pixelogy_engine::hcs::*;
use pixelogy_engine::kinetics::*;
use pixelogy_engine::math::pixel_buffer_to_f64;
use pixelogy_engine::microscopy::{segment_nuclei_watershed, NucleiWatershedParams};
use pixelogy_engine::phenotyper::*;
use pixelogy_engine::physiology::*;
use pixelogy_engine::preclinical::*;
use pixelogy_engine::registration::*;
use pixelogy_engine::skeleton::*;
use pixelogy_engine::spatial::*;
use pixelogy_engine::tracking::*;
use pixelogy_engine::vesselness::*;
use pixelogy_engine::wand::*;

fn extract_rgb_channels(bytes: &[u8], hint: &str) -> (usize, usize, Vec<Vec<f64>>) {
    let img = decode_bytes(bytes, Some(hint)).expect("decode image");
    let w = img.size_x as usize;
    let h = img.size_y as usize;
    if img.planes.len() >= 3 && img.planes[0].samples_per_pixel == 1 {
        let mut chs = Vec::new();
        for p in img.planes.iter().take(3) {
            chs.push(pixel_buffer_to_f64(&p.pixels));
        }
        (w, h, chs)
    } else {
        let p0 = &img.planes[0];
        let raw = pixel_buffer_to_f64(&p0.pixels);
        let spp = p0.samples_per_pixel as usize;
        if spp >= 3 && raw.len() == w * h * spp {
            let mut r = Vec::with_capacity(w * h);
            let mut g = Vec::with_capacity(w * h);
            let mut b = Vec::with_capacity(w * h);
            for px in raw.chunks_exact(spp) {
                r.push(px[0]);
                g.push(px[1]);
                b.push(px[2]);
            }
            (w, h, vec![r, g, b])
        } else {
            (w, h, vec![raw])
        }
    }
}

fn crop_channel(ch: &[f64], w: usize, x0: usize, y0: usize, cw: usize, ch_h: usize) -> Vec<f64> {
    let mut out = Vec::with_capacity(cw * ch_h);
    for y in y0..(y0 + ch_h) {
        out.extend_from_slice(&ch[y * w + x0..y * w + x0 + cw]);
    }
    out
}

#[test]
fn deconv_3d_flux_conservation_nan_rejection_and_oom_bounds() {
    let psf2 = generate_gaussian_psf_2d(5, 5, 1.0, 1.0).unwrap();
    let nan_img = vec![f64::NAN; 16 * 16];
    assert!(
        richardson_lucy_2d(&nan_img, 16, 16, &psf2, 5, 5, &DeconvParams::default()).is_err(),
        "all-NaN image must be rejected"
    );
    assert!(
        convolve_2d_fft(&nan_img, 16, 16, &psf2, 5, 5, BoundaryMode::Reflective).is_err(),
        "all-NaN convolution input must be rejected"
    );

    // PSF OOM cap
    assert!(generate_gaussian_psf_3d(1025, 5, 5, 1.0, 1.0, 1.0).is_err());

    // ZeroPad and Dey-TV flux conservation on 3D bead + background volume
    let (w, h, d) = (24usize, 24usize, 12usize);
    let mut vol = vec![15.0_f64; w * h * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let r2 =
                    (x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2) + (z as f64 - 5.0).powi(2);
                vol[(z * h + y) * w + x] += 400.0 * (-0.5 * r2 / 2.25).exp();
            }
        }
    }
    let psf3 = generate_gaussian_psf_3d(7, 7, 5, 1.4, 1.4, 1.0).unwrap();

    let rl_zero = richardson_lucy_3d(
        &vol,
        w,
        h,
        d,
        &psf3,
        7,
        7,
        5,
        &DeconvParams {
            iterations: 20,
            boundary: BoundaryMode::ZeroPad,
            ..DeconvParams::default()
        },
    )
    .unwrap();
    assert!(
        rl_zero.flux_relative_error < 1e-10,
        "ZeroPad RL must conserve ROI photon flux, got err={}",
        rl_zero.flux_relative_error
    );

    let rl_tv = richardson_lucy_3d(
        &vol,
        w,
        h,
        d,
        &psf3,
        7,
        7,
        5,
        &DeconvParams {
            iterations: 20,
            tv_lambda: 0.02,
            boundary: BoundaryMode::Reflective,
            ..DeconvParams::default()
        },
    )
    .unwrap();
    assert!(
        rl_tv.flux_relative_error < 1e-10,
        "TV-regularized RL must conserve ROI photon flux, got err={}",
        rl_tv.flux_relative_error
    );
}

#[test]
fn registration_pyramid_subpixel_shift_nan_and_oom_safety() {
    let (w, h) = (384usize, 384usize);
    let mut fixed = vec![20.0_f64; w * h];
    let centers = [
        (90.0, 95.0, 18.0, 180.0),
        (240.0, 110.0, 24.0, 220.0),
        (150.0, 230.0, 28.0, 160.0),
        (275.0, 265.0, 16.0, 210.0),
        (192.0, 165.0, 11.0, 240.0),
    ];
    for y in 0..h {
        for x in 0..w {
            let mut val = 20.0;
            for &(cx, cy, rad, amp) in &centers {
                let d2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                val += amp * (-0.5 * d2 / (rad * rad)).exp();
            }
            fixed[y * w + x] = val;
        }
    }

    // Shift moving by (-14.6, +9.4) so true rigid transform moving -> fixed is (+14.6, -9.4)
    let true_tx = 14.6_f64;
    let true_ty = -9.4_f64;
    let mut moving = vec![20.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let sx = (x as f64 + true_tx).clamp(0.0, (w - 1) as f64);
            let sy = (y as f64 + true_ty).clamp(0.0, (h - 1) as f64);
            let x0 = sx.floor() as usize;
            let y0 = sy.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let y1 = (y0 + 1).min(h - 1);
            let fx = sx - x0 as f64;
            let fy = sy - y0 as f64;
            let top = fixed[y0 * w + x0] * (1.0 - fx) + fixed[y0 * w + x1] * fx;
            let bot = fixed[y1 * w + x0] * (1.0 - fx) + fixed[y1 * w + x1] * fx;
            moving[y * w + x] = top * (1.0 - fy) + bot * fy;
        }
    }

    let cfg = RegistrationConfig {
        max_rotation_deg: 0.0,
        enable_nonrigid: false,
        ..RegistrationConfig::default()
    };
    let reg = register_serial_slides(&[&fixed], w, h, &[&moving], w, h, &cfg).unwrap();
    assert!(
        (reg.tx_px - true_tx).abs() < 0.35 && (reg.ty_px - true_ty).abs() < 0.35,
        "expected subpixel shift ({true_tx}, {true_ty}), got ({:.3}, {:.3})",
        reg.tx_px,
        reg.ty_px
    );

    // Single NaN pixel at corner (0, 0) must not crash with false constant-image error
    let mut fixed_with_nan = fixed.clone();
    fixed_with_nan[0] = f64::NAN;
    let reg_nan = register_serial_slides(&[&fixed_with_nan], w, h, &[&moving], w, h, &cfg).unwrap();
    assert!((reg_nan.tx_px - true_tx).abs() < 0.40);

    // All-NaN channel must be rejected cleanly
    let all_nan = vec![f64::NAN; 32 * 32];
    let ok_32 = vec![1.0_f64; 32 * 32];
    assert!(register_serial_slides(&[&all_nan], 32, 32, &[&ok_32], 32, 32, &cfg).is_err());
}

#[test]
fn preclinical_ivis_raw_counts_etendue_fov_scaling() {
    let ivis_img = vec![1000.0_f64; 128 * 128];
    let run_at_fov = |fov_cm: f64| {
        analyze_ivis_flux(
            &ivis_img,
            128,
            128,
            &IvisFluxParams {
                fov_cm,
                calibration: IvisInputCalibration::RawCounts {
                    exposure_s: 1.0,
                    binning: 1,
                    f_stop: 1.0,
                    efficiency: 1.0,
                    dark_offset_counts: 0.0,
                    binning_mode: BinningReadoutMode::Sum,
                },
                rois: vec![IvisRoiSpec {
                    id: "r1".into(),
                    label: "ROI1".into(),
                    group: None,
                    is_background: false,
                    geometry: IvisRoiGeometry::Rect {
                        x: 32.0,
                        y: 32.0,
                        width: 32.0,
                        height: 32.0,
                    },
                }],
                ..IvisFluxParams::default()
            },
        )
        .unwrap()
    };

    let iv_small = run_at_fov(6.25);
    let iv_large = run_at_fov(25.0);

    let rad_ratio = iv_large.rois[0].average_radiance / iv_small.rois[0].average_radiance;
    let flux_ratio = iv_large.rois[0].total_flux_p_s / iv_small.rois[0].total_flux_p_s;
    assert!(
        (rad_ratio - 1.0).abs() < 1e-12,
        "surface radiance for uniform CCD counts must be FOV-invariant under étendue conservation, got ratio={rad_ratio}"
    );
    assert!(
        (flux_ratio - 16.0).abs() < 1e-10,
        "total integrated photon flux must scale with physical ROI area (FOV^2 = 16x), got ratio={flux_ratio}"
    );
}

#[test]
fn phenotyper_multislide_spatial_holdout_nan_imputation_and_l2_scaling() {
    let mut samples = Vec::new();
    for slide_idx in 0..3u32 {
        let sid = format!("slide_{slide_idx}");
        for i in 0..20u32 {
            let is_pos = i % 2 == 0;
            samples.push(CellFeatureSample {
                cell_id: slide_idx * 100 + i,
                slide_id: sid.clone(),
                x_px: (i as f64) * 10.0,
                y_px: 10.0,
                label: Some(if is_pos { "Pos" } else { "Neg" }.into()),
                features: vec![if is_pos { 1.0 } else { -1.0 }, (slide_idx as f64) * 10.0],
            });
        }
    }

    let rep_multi =
        train_and_validate_cell_phenotyper(&samples, &PhenotyperConfig::default()).unwrap();
    assert!(rep_multi.validation.validated);
    assert_eq!(rep_multi.validation.total_folds, 3);
    assert!(rep_multi.validation.gap_excluded_count > 0);
    assert!(rep_multi.validation.accuracy >= 0.95);

    // Inject NaN into one feature: must impute cleanly and produce valid probabilities in [0, 1]
    let mut nan_samples = samples.clone();
    nan_samples[0].features[1] = f64::NAN;
    let rep_nan =
        train_and_validate_cell_phenotyper(&nan_samples, &PhenotyperConfig::default()).unwrap();
    let p0 = &rep_nan.predictions[0];
    assert!(
        p0.confidence >= 0.5 && p0.confidence <= 1.0,
        "NaN feature must not collapse confidence to -1.0, got {}",
        p0.confidence
    );
    let p_sum: f64 = p0.probabilities.iter().sum();
    assert!(p0.probabilities.iter().all(|v| v.is_finite()) && (p_sum - 1.0).abs() < 1e-9);

    // Verify slide-specific batch-confounded nuisance cannot leak under multi-slide SpatialBlockGap:
    // Give each slide an opposite flip between slide batch ID and label on identical local (x, y)!
    let mut confounded = Vec::new();
    for slide_idx in 0..2u32 {
        let sid = format!("batch_{slide_idx}");
        let sign = if slide_idx == 0 { 1.0 } else { -1.0 };
        for i in 0..24u32 {
            let is_pos = i % 2 == 0;
            let y_sign = if is_pos { 1.0 } else { -1.0 };
            confounded.push(CellFeatureSample {
                cell_id: slide_idx * 100 + i,
                slide_id: sid.clone(),
                x_px: (i as f64) * 10.0,
                y_px: 15.0,
                label: Some(if is_pos { "A" } else { "B" }.into()),
                features: vec![sign * y_sign, (slide_idx as f64) * 50.0],
            });
        }
    }
    let rep_conf =
        train_and_validate_cell_phenotyper(&confounded, &PhenotyperConfig::default()).unwrap();
    assert!(
        rep_conf.validation.accuracy <= 0.55,
        "cross-slide spatial holdout must not leak same-slide inverted feature mapping, got acc={}",
        rep_conf.validation.accuracy
    );
}

#[test]
fn hcs_cell_cycle_mitotic_arrest_and_endoreduplication_ploidy_ladders() {
    // 1. Mitotic arrest (18% diploid 2N G1 @ 1000, 82% tetraploid 4N G2/M @ 2000)
    let mut dapi_arrest = Vec::with_capacity(100);
    for i in 0..18 {
        dapi_arrest.push(980.0 + (i % 5) as f64 * 10.0);
    }
    for i in 0..82 {
        dapi_arrest.push(1980.0 + (i % 5) as f64 * 10.0);
    }
    let areas_arrest = vec![120.0_f64; 100];
    let rep_arrest = analyze_dna_cell_cycle(&dapi_arrest, &areas_arrest).unwrap();
    assert!(
        (rep_arrest.g1_peak_intensity - 1000.0).abs() < 80.0,
        "mitotic arrest G1 peak must anchor at 2N (~1000), got {}",
        rep_arrest.g1_peak_intensity
    );
    assert_eq!(rep_arrest.sub_g1_count, 0);
    assert_eq!(rep_arrest.g1_count, 18);
    assert_eq!(rep_arrest.g2_m_count, 82);

    // 2. Endoreduplication 3-rung ladder (10% 2N @ 1000, 55% 4N @ 2000, 35% 8N @ 4000)
    let mut dapi_endo = Vec::with_capacity(100);
    dapi_endo.extend(std::iter::repeat_n(1000.0, 10));
    dapi_endo.extend(std::iter::repeat_n(2000.0, 55));
    dapi_endo.extend(std::iter::repeat_n(4000.0, 35));
    let rep_endo = analyze_dna_cell_cycle(&dapi_endo, &vec![140.0; 100]).unwrap();
    assert!(
        (rep_endo.g1_peak_intensity - 1000.0).abs() < 100.0,
        "endoreduplicated G1 peak must anchor at 2N (~1000), got {}",
        rep_endo.g1_peak_intensity
    );
    assert_eq!(rep_endo.sub_g1_count, 0);
    assert_eq!(rep_endo.g1_count, 10);
    assert_eq!(rep_endo.g2_m_count, 55);
    assert_eq!(rep_endo.polyploid_count, 35);
}

#[test]
fn tracking_200_cell_lap_accuracy_gap_normalization_and_neutral_defaults() {
    let uncal: TrackingParams = serde_json::from_str("{}").unwrap();
    assert_eq!(uncal.pixel_size_um, 1.0);
    assert_eq!(uncal.dt_hours, 1.0);

    // 200 cells (100 asymmetric pairs where greedy assignment gets 0/200)
    let num_pairs = 100usize;
    let mut f0 = Vec::with_capacity(num_pairs * 2);
    let mut f1 = Vec::with_capacity(num_pairs * 2);
    for p in 0..num_pairs {
        let y = (p as f64) * 20.0;
        f0.push(TrackedDetection {
            x_px: 0.0,
            y_px: y,
            intensity: 1.0,
            area_px: 1.0,
        });
        f0.push(TrackedDetection {
            x_px: 4.0,
            y_px: y,
            intensity: 1.0,
            area_px: 1.0,
        });
        f1.push(TrackedDetection {
            x_px: 3.5,
            y_px: y,
            intensity: 1.0,
            area_px: 1.0,
        });
        f1.push(TrackedDetection {
            x_px: 7.5,
            y_px: y,
            intensity: 1.0,
            area_px: 1.0,
        });
    }
    let rep = track_objects_lap(
        &[f0, f1],
        &TrackingParams {
            max_link_dist_px: 5.0,
            max_gap_frames: 0,
            dt_hours: 1.0,
            pixel_size_um: 1.0,
            min_track_length: 2,
        },
    )
    .unwrap();
    let correct = rep
        .tracks
        .iter()
        .filter(|t| (t.points[1].x_px - t.points[0].x_px - 3.5).abs() < 1e-6)
        .count();
    assert_eq!(rep.track_count, 200);
    assert_eq!(correct, 200, "200-cell LAP must achieve 100% accuracy");

    // Stage 2 multi-frame gap normalization (`dt=3` ballistic continuation beats `dt=2` off-axis clutter)
    let frames = vec![
        vec![TrackedDetection {
            x_px: 0.0,
            y_px: 0.0,
            intensity: 1.0,
            area_px: 1.0,
        }],
        vec![],
        vec![TrackedDetection {
            x_px: 0.0,
            y_px: 9.5,
            intensity: 1.0,
            area_px: 1.0,
        }],
        vec![
            TrackedDetection {
                x_px: 0.0,
                y_px: 20.0,
                intensity: 1.0,
                area_px: 1.0,
            },
            TrackedDetection {
                x_px: 12.0,
                y_px: 0.0,
                intensity: 1.0,
                area_px: 1.0,
            },
        ],
        vec![TrackedDetection {
            x_px: 16.0,
            y_px: 0.0,
            intensity: 1.0,
            area_px: 1.0,
        }],
    ];
    let gap_rep = track_objects_lap(
        &frames,
        &TrackingParams {
            max_link_dist_px: 6.0,
            max_gap_frames: 2,
            dt_hours: 1.0,
            pixel_size_um: 1.0,
            min_track_length: 2,
        },
    )
    .unwrap();
    let main_tr = gap_rep
        .tracks
        .iter()
        .find(|t| t.points[0].t == 0)
        .expect("track starting at t=0");
    assert_eq!(
        main_tr.points[1].x_px, 12.0,
        "dt^2-normalized gap cost must link (0,0)@t=0 -> (12,0)@t=3 instead of off-axis (0,9.5)@t=2"
    );
}

#[test]
fn cellbio_comet_bimodal_threshold_fish_sigma_cap_and_break_apart_symmetry() {
    let (fw, fh) = (64usize, 64usize);
    let mut mask = vec![0u32; fw * fh];
    for y in 8..56 {
        for x in 8..56 {
            mask[y * fw + x] = 1;
        }
    }
    let make_spots = |spots: &[(f64, f64)]| -> Vec<f32> {
        let mut img = vec![10.0_f32; fw * fh];
        for y in 0..fh {
            for x in 0..fw {
                for &(sx, sy) in spots {
                    let d2 = (x as f64 - sx).powi(2) + (y as f64 - sy).powi(2);
                    img[y * fw + x] += (500.0 * (-0.5 * d2 / (1.3 * 1.3)).exp()) as f32;
                }
            }
        }
        img
    };
    let probe_a = make_spots(&[(20.0, 20.0)]);
    let probe_b = make_spots(&[(20.0, 20.0), (45.0, 20.0)]);

    // Reject sigma_max_px > 128.0
    assert!(analyze_fish_dots(
        &mask,
        &probe_a,
        None,
        fw,
        fh,
        &FishDotsParams {
            sigma_max_px: 256.0,
            ..FishDotsParams::default()
        }
    )
    .is_err());

    // Symmetric break-apart FISH regardless of probe ordering
    let fish_ab = analyze_fish_dots(
        &mask,
        &probe_a,
        Some(&probe_b),
        fw,
        fh,
        &FishDotsParams::default(),
    )
    .unwrap();
    let fish_ba = analyze_fish_dots(
        &mask,
        &probe_b,
        Some(&probe_a),
        fw,
        fh,
        &FishDotsParams::default(),
    )
    .unwrap();
    assert_eq!(
        fish_ab.dual_probe.as_ref().unwrap().rearranged_cell_pct,
        100.0
    );
    assert_eq!(
        fish_ba.dual_probe.as_ref().unwrap().rearranged_cell_pct,
        100.0
    );

    // Bimodal bright-surround comet frame (45% white 255 surround + 55% dark 2.0 field with 2 comets)
    let (cw, ch) = (200usize, 120usize);
    let mut collage = vec![2.0_f32; cw * ch];
    for y in 0..ch {
        for x in 0..cw {
            if !(45..155).contains(&x) {
                collage[y * cw + x] = 255.0; // 90 / 200 = 45% white surround
            }
        }
    }
    for &(hx, hy) in &[(80.0_f64, 40.0_f64), (85.0, 80.0)] {
        for y in 10..110 {
            for x in 55..145 {
                let d_head = (x as f64 - hx).powi(2) + (y as f64 - hy).powi(2);
                let d_tail =
                    ((x as f64 - (hx + 12.0)) / 10.0).powi(2) + ((y as f64 - hy) / 4.0).powi(2);
                let v = 210.0 * (-0.5 * d_head / 16.0).exp() + 65.0 * (-0.5 * d_tail).exp();
                collage[y * cw + x] = (collage[y * cw + x] + v as f32).min(255.0);
            }
        }
    }
    let comet_rep = analyze_comet_assay(&collage, cw, ch, &CometAssayParams::default()).unwrap();
    assert_eq!(
        comet_rep.comet_count, 2,
        "bimodal white-surround comet panel must detect 2 comets (thresh={})",
        comet_rep.threshold_used
    );
}

#[test]
fn spatial_square_circularity_ripley_csr_envelope_margin_bands_and_grid_knn() {
    // 1. Square vs 2:1 rectangle circularity & 2-pixel disconnected solidity
    let (w, h) = (140usize, 140usize);
    let mut labels_sq = vec![0u32; w * h];
    let ch = vec![100.0_f64; w * h];
    for y in 20..120 {
        for x in 20..120 {
            labels_sq[y * w + x] = 1;
        }
    }
    let sq =
        extract_cell_table(&labels_sq, None, w, h, 1.0, &[("DAPI", &ch)], "e", "d", "t").unwrap();
    assert!(
        (sq[0].circularity - std::f64::consts::FRAC_PI_4).abs() < 0.04,
        "100x100 square circularity must be ~pi/4 (0.785), got {}",
        sq[0].circularity
    );

    let mut labels_rect = vec![0u32; 240 * 140];
    let ch_rect = vec![100.0_f64; 240 * 140];
    for y in 20..120 {
        for x in 20..220 {
            labels_rect[y * 240 + x] = 1;
        }
    }
    let rect = extract_cell_table(
        &labels_rect,
        None,
        240,
        140,
        1.0,
        &[("DAPI", &ch_rect)],
        "e",
        "d",
        "t",
    )
    .unwrap();
    assert!(
        (rect[0].circularity - 0.698).abs() < 0.05 && rect[0].circularity < sq[0].circularity,
        "2:1 rectangle circularity must be ~0.70 and strictly below square, got {}",
        rect[0].circularity
    );

    let mut labels_2px = vec![0u32; w * h];
    labels_2px[20 * w + 10] = 1;
    labels_2px[20 * w + 110] = 1;
    let two_px = extract_cell_table(
        &labels_2px,
        None,
        w,
        h,
        1.0,
        &[("DAPI", &ch)],
        "e",
        "d",
        "t",
    )
    .unwrap();
    assert!(
        (two_px[0].solidity - (2.0 / 101.0)).abs() < 1e-6,
        "2-pixel collinear segment 100px apart must have solidity 2/101, got {}",
        two_px[0].solidity
    );

    // 2. Ripley univariate self-permutation CSR envelope + out-of-mask filtering
    let mask = vec![true; 100 * 100];
    let mut pts_a: Vec<(f64, f64)> = (0..30)
        .map(|i| (20.0 + (i % 5) as f64 * 1.5, 20.0 + (i / 5) as f64 * 1.5))
        .collect();
    pts_a.push((-50.0, 500.0)); // out-of-mask outlier must be filtered
    let rip = compute_ripley_k_l(
        &pts_a,
        None,
        &mask,
        100,
        100,
        1.0,
        &[5.0, 10.0, 20.0],
        Some(&pts_a),
        40,
        42,
    )
    .unwrap();
    assert_eq!(rip.count_a, 30, "out-of-mask point must be excluded");
    let lo = rip.curve[1].envelope_low_l.unwrap();
    let hi = rip.curve[1].envelope_high_l.unwrap();
    assert!(
        hi > lo + 0.5 && rip.curve[1].l_centered > hi,
        "univariate self-pool must produce non-degenerate CSR envelope below clustered L, got L={}, [{lo}, {hi}]",
        rip.curve[1].l_centered
    );

    // 3. Tumor margin +/- 9 um bands at 10 um/px have zero dead zone
    let mut reg_mask = vec![false; 40 * 40];
    for y in 10..30 {
        for x in 10..30 {
            reg_mask[y * 40 + x] = true;
        }
    }
    let cells = vec![
        LabeledCellPoint {
            x_px: 10.5,
            y_px: 20.5,
            phenotype: "CD8".into(),
        },
        LabeledCellPoint {
            x_px: 9.5,
            y_px: 20.5,
            phenotype: "CD8".into(),
        },
    ];
    let bands = compute_tumor_margin_distance_bands(
        &reg_mask,
        None,
        40,
        40,
        Some(10.0),
        &[-9.0, 0.0, 9.0],
        &cells,
    )
    .unwrap();
    assert!(bands.bands[0].area_px > 0 && bands.bands[1].area_px > 0);
    assert_eq!(bands.bands[0].total_cells, 1);
    assert_eq!(bands.bands[1].total_cells, 1);

    // 4. UniformGrid2d k-NN, radius graph, and cross-NND exact parity on N=250 points
    let pts: Vec<SpatialPoint> = (0..250u32)
        .map(|i| SpatialPoint {
            id: i + 1,
            x_um: ((i * 73 % 197) as f64) * 1.25 + ((i % 7) as f64) * 0.1,
            y_um: ((i * 41 % 181) as f64) * 1.35 + ((i % 5) as f64) * 0.1,
            phenotype: if i % 2 == 0 { "A" } else { "B" }.into(),
        })
        .collect();
    let knn = build_knn_graph(&pts, 5, Some(40.0));
    assert_eq!(knn.len(), 250 * 5);
    let rad_edges = build_radius_graph(&pts, 18.0);
    assert!(!rad_edges.is_empty());
    let nnd = compute_cross_nnd(&pts[..125], &pts[125..]).unwrap();
    assert_eq!(nnd.distances_um.len(), 125);
}

#[test]
fn wand_nan_seed_resilience_outlier_bleed_guard_and_multiseed_polygons() {
    let (w, h) = (100usize, 100usize);
    let mut img = vec![240.0_f64; w * h];
    for y in 10..30 {
        for x in 10..30 {
            img[y * w + x] = 80.0; // 400 px
        }
    }
    for y in 60..85 {
        for x in 60..85 {
            img[y * w + x] = 80.0; // 625 px
        }
    }

    // 1. Multi-seed disjoint glands: polygon must cover BOTH glands (default Sobel edge_weight=0.65
    // stops 1 px inside the hard step boundary -> 18x18 + 23x23 = 853 px across x in [11.5..83.5]).
    let multi = run_smart_tissue_wand(
        &[&img],
        w,
        h,
        &[(20.0, 20.0), (72.0, 72.0)],
        &SmartWandConfig::default(),
    )
    .unwrap();
    assert_eq!(multi.area_px, 853);
    let poly_min_x = multi
        .polygon
        .iter()
        .map(|p| p.0)
        .fold(f64::INFINITY, f64::min);
    let poly_max_x = multi.polygon.iter().map(|p| p.0).fold(0.0_f64, f64::max);
    assert!(
        poly_min_x <= 12.0 && poly_max_x >= 83.0,
        "multi-seed polygon must span both disjoint glands [11..84], got [{poly_min_x}, {poly_max_x}]"
    );

    // 2. Single NaN neighbor next to seed + 1 extreme hot pixel (65535) must not collapse or bleed
    let mut dirty = img.clone();
    dirty[20 * w + 21] = f64::NAN;
    dirty[0] = 65_535.0;
    let res_dirty = run_smart_tissue_wand(
        &[&dirty],
        w,
        h,
        &[(20.0, 20.0)],
        &SmartWandConfig::default(),
    )
    .unwrap();
    assert_eq!(
        res_dirty.area_px, 324,
        "single NaN neighbor and single 65535 hot pixel must preserve exact 18x18=324px gland selection (not 1px or 10000px bleed), got {}",
        res_dirty.area_px
    );
}

#[test]
fn vesselness_sigma_cap_and_nan_rejection_and_skeleton_45deg_sholl() {
    let img = vec![10.0_f64; 32 * 32];
    assert!(frangi_vesselness_2d(
        &img,
        32,
        32,
        &FrangiParams {
            sigmas: vec![200.0],
            ..FrangiParams::default()
        }
    )
    .is_err());
    assert!(frangi_vesselness_2d(&vec![f64::NAN; 64], 8, 8, &FrangiParams::default()).is_err());
    assert!(frangi_vesselness_3d(&vec![f64::NAN; 64], 4, 4, 4, &FrangiParams::default()).is_err());

    // 4-arm 45-degree X-star neuron: zero blind spots across all interior Sholl radii + > 512 bins
    let (sw, sh) = (201usize, 201usize);
    let mut x_star = vec![0.0_f64; sw * sh];
    for k in -85isize..=85 {
        let x1 = (100 + k) as usize;
        let y1 = (100 + k) as usize;
        let y2 = (100 - k) as usize;
        x_star[y1 * sw + x1] = 1000.0;
        x_star[y2 * sw + x1] = 1000.0;
    }
    let x_rep = analyze_skeleton_sholl(
        &x_star,
        sw,
        sh,
        &SkeletonParams {
            manual_threshold: Some(500.0),
            seed_x: Some(100.0),
            seed_y: Some(100.0),
            sholl_step_px: 1.0,
            ..SkeletonParams::default()
        },
    )
    .unwrap();
    for bin in x_rep
        .sholl_profile
        .iter()
        .filter(|b| b.radius_px >= 4.0 && b.radius_px <= 80.0)
    {
        assert_eq!(
            bin.intersections, 4,
            "45-deg X-star must have 4 Sholl crossings at r={}, got {}",
            bin.radius_px, bin.intersections
        );
    }

    let dense_rep = analyze_skeleton_sholl(
        &x_star,
        sw,
        sh,
        &SkeletonParams {
            manual_threshold: Some(500.0),
            seed_x: Some(100.0),
            seed_y: Some(100.0),
            sholl_step_px: 0.1,
            ..SkeletonParams::default()
        },
    )
    .unwrap();
    assert!(
        dense_rep.sholl_profile.len() > 800,
        "Sholl analysis must not truncate at 512 bins, got {}",
        dense_rep.sholl_profile.len()
    );
}

#[test]
fn biophysics_flim_poisson_aicc_and_irf_background_subtraction() {
    // 1. ROI-averaged mono-exponential decay with tiny digitizer ripple must prefer SingleExponential
    let n = 128usize;
    let time_ns: Vec<f64> = (0..n).map(|i| (i as f64) * 0.1).collect();
    let counts: Vec<f64> = time_ns
        .iter()
        .enumerate()
        .map(|(i, &t)| 20.0 * (-t / 2.5).exp() + 0.5 + 0.08 * ((i as f64) * 0.3).sin())
        .collect();
    let decay_rep = fit_flim_decay(&time_ns, &counts, &FlimDecayParams::default()).unwrap();
    assert_eq!(
        decay_rep.preferred_model,
        FlimDecayModelKind::SingleExponential
    );

    // 2. Peak-normalized [0, 1] mono-exponential curve + 2.5% bin-0 shoulder must prefer SingleExponential
    let flim_t: Vec<f64> = (0..64).map(|i| i as f64 * 0.2).collect();
    let flim_norm: Vec<f64> = flim_t
        .iter()
        .enumerate()
        .map(|(i, &t)| (-t / 2.5).exp() + if i == 0 { 0.025 } else { 0.0 })
        .collect();
    let norm_rep = fit_flim_decay(&flim_t, &flim_norm, &FlimDecayParams::default()).unwrap();
    assert_eq!(
        norm_rep.preferred_model,
        FlimDecayModelKind::SingleExponential
    );

    // 3. FLIM Phasor IRF reference decay must subtract params.background_per_bin
    let tb = 64usize;
    let dt = 12.5 / (tb as f64);
    let bg = 15.0_f64;
    let mut ref_decay = vec![bg; tb];
    ref_decay[2] += 1000.0;
    let mut sample_stack = vec![0.0_f64; tb];
    for (k, slot) in sample_stack.iter_mut().enumerate().take(tb) {
        let t = ((k + tb - 2) % tb) as f64 * dt + 0.5 * dt;
        *slot = bg + 100.0 * (-t / 2.5).exp();
    }
    let phasor = analyze_flim_phasor(
        &sample_stack,
        tb,
        1,
        1,
        Some(&ref_decay),
        &FlimPhasorParams {
            freq_mhz: 80.0,
            reference_tau_ns: 0.0,
            background_per_bin: bg,
            ..FlimPhasorParams::default()
        },
    )
    .unwrap();
    assert!(
        (phasor.irf_modulation_scale - 1.0).abs() < 1e-6
            && phasor.tau_phi_map_ns[0].is_finite()
            && (phasor.tau_phi_map_ns[0] - 2.5).abs() < 0.30
            && phasor.tau_m_map_ns[0].is_finite()
            && (phasor.tau_m_map_ns[0] - 2.5).abs() < 0.05,
        "IRF background-subtracted phasor lifetimes must recover ~2.50ns (tau_m within 0.05ns), got scale={}, tau_phi={}, tau_m={}",
        phasor.irf_modulation_scale,
        phasor.tau_phi_map_ns[0],
        phasor.tau_m_map_ns[0]
    );
}

#[test]
fn kinetics_early_spike_guard_and_drifted_fwhm_and_physiology_fixes() {
    let n = 100usize;
    let mut tr_early = vec![100.0_f64; n];
    for (t, v) in tr_early.iter_mut().enumerate() {
        *v += if t % 2 == 0 { 0.3 } else { -0.3 };
        for &c in &[4.0_f64, 30.0, 60.0, 85.0] {
            let dt = (t as f64) - c;
            *v += 150.0 * (-0.5 * (dt / 1.5).powi(2)).exp();
        }
    }
    let rep_early = analyze_df_f0_series(
        &[RoiTraceInput {
            roi_id: "early_spike".into(),
            values: tr_early,
        }],
        &KineticsParams::default(),
    )
    .unwrap();
    assert_eq!(
        rep_early.rois[0].spike_count, 4,
        "early spike at t=4 inside baseline window must not blind detector, got {}",
        rep_early.rois[0].spike_count
    );

    let mut tr_drift = vec![100.0_f64; n];
    for (t, v) in tr_drift.iter_mut().enumerate() {
        *v += if t % 2 == 0 { 0.3 } else { -0.3 };
        if t >= 15 {
            *v += 60.0;
        }
        let dt = (t as f64) - 50.0;
        *v += 50.0 * (-0.5 * (dt / 1.2).powi(2)).exp();
    }
    let rep_drift = analyze_df_f0_series(
        &[RoiTraceInput {
            roi_id: "drifted".into(),
            values: tr_drift,
        }],
        &KineticsParams::default(),
    )
    .unwrap();
    assert!(
        (rep_drift.rois[0].mean_fwhm_frames - 2.83).abs() < 0.5,
        "drifted plateau spike FWHM must be ~2.83 frames, got {}",
        rep_drift.rois[0].mean_fwhm_frames
    );

    // Arena: cross-arena jump into zone for 1 single frame must report 0.0 cm distance_in_zone_cm
    let (at, ah, aw) = (6usize, 32usize, 64usize);
    let mut arena = vec![200.0_f32; at * ah * aw];
    let coords = [
        (4usize, 16usize),
        (5, 16),
        (6, 16),
        (7, 16),
        (8, 16),
        (48, 16),
    ];
    for (fi, &(cx, cy)) in coords.iter().enumerate() {
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                arena[fi * ah * aw
                    + ((cy as i32 + dy) as usize) * aw
                    + ((cx as i32 + dx) as usize)] = 20.0;
            }
        }
    }
    let zone = ArenaZone {
        name: "right_chamber".into(),
        polygon_px: vec![[40.0, 0.0], [63.0, 0.0], [63.0, 31.0], [40.0, 31.0]],
    };
    let arena_rep = analyze_arena_behavior(
        &arena,
        at,
        aw,
        ah,
        &[zone],
        &ArenaBehaviorParams {
            fps: 10.0,
            px_per_cm: 1.0,
            dark_animal: true,
            ..ArenaBehaviorParams::default()
        },
    )
    .unwrap();
    assert_eq!(arena_rep.zone_stats[0].entries, 1);
    assert_eq!(arena_rep.zone_stats[0].distance_in_zone_cm, 0.0);

    // CASA: smooth zero-oscillation circular arc must report BCF = 0 and ALH = 0
    let casa_circ = CasaTrackInput {
        track_id: 1,
        points: (0..25)
            .map(|t| {
                let ang = (t as f64) * 0.08;
                CasaTrackPointInput {
                    frame: t,
                    x_px: 100.0 + 50.0 * ang.cos(),
                    y_px: 100.0 + 50.0 * ang.sin(),
                }
            })
            .collect(),
    };
    let casa_rep = analyze_casa_motility(&[casa_circ], &CasaParams::default()).unwrap();
    assert_eq!(casa_rep.tracks[0].bcf_hz, 0.0);
    assert_eq!(casa_rep.tracks[0].alh_um, 0.0);

    // Tilted (8 deg) acute (25 deg) contact-angle drop footprint alignment
    let (cw, ch) = (240usize, 180usize);
    let mut tilted_acute = vec![235.0_f32; cw * ch];
    let base_y = 120.0_f64;
    let cx_ref = 120.0_f64;
    let slope = 0.1405_f64;
    let cos_a = 1.0 / (1.0 + slope * slope).sqrt();
    let sin_a = slope * cos_a;
    let theta_deg = 25.0_f64;
    let r_drop = 90.0_f64;
    let vc = -r_drop * (theta_deg * std::f64::consts::PI / 180.0).cos();
    let cx_true = cx_ref + vc * sin_a;
    let cy_true = base_y - vc * cos_a;
    for y in 0..ch {
        for x in 0..cw {
            let xf = x as f64;
            let yf = y as f64;
            let yb = base_y + slope * (xf - cx_ref);
            if yf >= yb
                || (yf < yb && ((xf - cx_true).powi(2) + (yf - cy_true).powi(2)).sqrt() <= r_drop)
            {
                tilted_acute[y * cw + x] = 20.0;
            }
        }
    }
    let ca_rep =
        analyze_contact_angle(&tilted_acute, cw, ch, &ContactAngleParams::default()).unwrap();
    let true_half_x = r_drop * (theta_deg * std::f64::consts::PI / 180.0).sin() * cos_a;
    assert!(
        (ca_rep.contact_left_x_px - (cx_ref - true_half_x)).abs() < 2.5
            && (ca_rep.contact_right_x_px - (cx_ref + true_half_x)).abs() < 2.5,
        "tilted acute contact_x=[{:.2}, {:.2}] must match true [{:.2}, {:.2}]",
        ca_rep.contact_left_x_px,
        ca_rep.contact_right_x_px,
        cx_ref - true_half_x,
        cx_ref + true_half_x
    );
}

#[test]
fn real_cached_datasets_end_to_end_verification() {
    let Some(vv_cache) = std::env::var_os("PIXELOLOGY_VV_CACHE").map(std::path::PathBuf::from)
    else {
        return;
    };

    // 1. Real Zenodo Comet Assay (big_1022426.jpg)
    let comet_path = vv_cache.join("zenodo/zenodo_comet_10958321/big_1022426.jpg");
    if comet_path.exists() {
        let bytes = fs::read(&comet_path).unwrap();
        let (cw, ch, c_chs) = extract_rgb_channels(&bytes, "big_1022426.jpg");
        let plane_f32: Vec<f32> = (0..(cw * ch))
            .map(|i| c_chs.iter().map(|c| c[i]).fold(0.0_f64, f64::max) as f32)
            .collect();
        let comet_rep =
            analyze_comet_assay(&plane_f32, cw, ch, &CometAssayParams::default()).unwrap();
        assert!(
            comet_rep.comet_count > 0 && comet_rep.threshold_used < 255.0,
            "real zenodo_comet_10958321 must detect > 0 comets, got count={}, thresh={}",
            comet_rep.comet_count,
            comet_rep.threshold_used
        );
    }

    // 2. Real Zenodo Serial H&E / Ki-67 Slide Registration (HE-Ki67_pair.png)
    let pair_path = vv_cache.join("zenodo/zenodo_serial_he_ki67_11218961/HE-Ki67_pair.png");
    if pair_path.exists() {
        let bytes = fs::read(&pair_path).unwrap();
        let (pw, ph, chs) = extract_rgb_channels(&bytes, "HE-Ki67_pair.png");
        let half_w = pw / 2;
        let he_chs: Vec<Vec<f64>> = chs
            .iter()
            .map(|c| crop_channel(c, pw, 0, 0, half_w, ph))
            .collect();
        let ki_chs: Vec<Vec<f64>> = chs
            .iter()
            .map(|c| crop_channel(c, pw, pw - half_w, 0, half_w, ph))
            .collect();
        let he_refs: Vec<&[f64]> = he_chs.iter().map(|v| v.as_slice()).collect();
        let ki_refs: Vec<&[f64]> = ki_chs.iter().map(|v| v.as_slice()).collect();

        let reg = register_serial_slides(
            &he_refs,
            half_w,
            ph,
            &ki_refs,
            half_w,
            ph,
            &RegistrationConfig::default(),
        )
        .unwrap();
        assert!(reg.ncc_after_rigid >= reg.ncc_before);

        let mut he_nan = he_chs[0].clone();
        he_nan[0] = f64::NAN;
        assert!(register_serial_slides(
            &[&he_nan, &he_chs[1], &he_chs[2]],
            half_w,
            ph,
            &ki_refs,
            half_w,
            ph,
            &RegistrationConfig {
                enable_nonrigid: false,
                ..RegistrationConfig::default()
            }
        )
        .is_ok());
    }

    // 3. Real NIH Confocal 3D Deconvolution (confocal-series.tif)
    let conf_path = vv_cache.join("nih_imagej/confocal-series/confocal-series.tif");
    if conf_path.exists() {
        let bytes = fs::read(&conf_path).unwrap();
        let img = decode_bytes(&bytes, Some("confocal-series.tif")).unwrap();
        let w = 64usize.min(img.size_x as usize);
        let h = 64usize.min(img.size_y as usize);
        let z_planes: Vec<_> = img.planes.iter().filter(|p| p.c == 0).take(8).collect();
        let d = z_planes.len();
        let mut vol = Vec::with_capacity(w * h * d);
        for p in &z_planes {
            let full = pixel_buffer_to_f64(&p.pixels);
            vol.extend(crop_channel(&full, img.size_x as usize, 0, 0, w, h));
        }
        let psf = generate_gaussian_psf_3d(9, 9, 5, 1.8, 1.8, 1.2).unwrap();
        let rl_zero = richardson_lucy_3d(
            &vol,
            w,
            h,
            d,
            &psf,
            9,
            9,
            5,
            &DeconvParams {
                iterations: 15,
                boundary: BoundaryMode::ZeroPad,
                ..DeconvParams::default()
            },
        )
        .unwrap();
        let rl_tv = richardson_lucy_3d(
            &vol,
            w,
            h,
            d,
            &psf,
            9,
            9,
            5,
            &DeconvParams {
                iterations: 15,
                tv_lambda: 0.02,
                boundary: BoundaryMode::Reflective,
                ..DeconvParams::default()
            },
        )
        .unwrap();
        assert!(rl_zero.flux_relative_error < 1e-8);
        assert!(rl_tv.flux_relative_error < 1e-8);
    }

    // 4. Real BBBC021 HCS Plate QC & Cell Cycle
    let bbbc_csv_path = vv_cache.join("bbbc021/BBBC021_v1_image.csv");
    let bbbc_dir_path = vv_cache.join("bbbc021/BBBC021_v1_images_Week1_22123/Week1_22123");
    let bbbc_dir = bbbc_dir_path.to_string_lossy();
    if bbbc_csv_path.exists() && bbbc_dir_path.exists() {
        let csv = fs::read_to_string(&bbbc_csv_path).unwrap();
        let mut dmso_files = Vec::new();
        for line in csv.lines().skip(1) {
            if !line.contains("Week1_22123") {
                continue;
            }
            let cols: Vec<&str> = line.split(',').collect();
            if cols.len() < 13 || cols[11].trim_matches('"') != "DMSO" {
                continue;
            }
            let dapi_file = cols[2].trim_matches('"');
            let p1 = format!("{bbbc_dir}/Week1_150607_{dapi_file}");
            let p2 = format!("{bbbc_dir}/{dapi_file}");
            let valid = if Path::new(&p1).exists() {
                Some(p1)
            } else if Path::new(&p2).exists() {
                Some(p2)
            } else {
                None
            };
            if let Some(vp) = valid {
                dmso_files.push(vp);
                if dmso_files.len() >= 2 {
                    break;
                }
            }
        }
        let mut all_dapi = Vec::new();
        let mut all_area = Vec::new();
        for path in &dmso_files {
            let bytes = fs::read(path).unwrap();
            let img = decode_bytes(&bytes, Some("dapi.tif")).unwrap();
            let w = (img.size_x as usize).min(256);
            let h = (img.size_y as usize).min(256);
            let crop = crop_channel(
                &pixel_buffer_to_f64(&img.planes[0].pixels),
                img.size_x as usize,
                0,
                0,
                w,
                h,
            );
            let (labels, count) =
                segment_nuclei_watershed(&crop, w, h, &NucleiWatershedParams::default()).unwrap();
            let mut sums = vec![0.0_f64; (count as usize) + 1];
            let mut areas = vec![0.0_f64; (count as usize) + 1];
            for (idx, &l) in labels.iter().enumerate() {
                if l > 0 {
                    sums[l as usize] += crop[idx];
                    areas[l as usize] += 1.0;
                }
            }
            for c in 1..=(count as usize) {
                if areas[c] >= 20.0 {
                    all_dapi.push(sums[c]);
                    all_area.push(areas[c]);
                }
            }
        }
        if all_dapi.len() >= 8 {
            let cc = analyze_dna_cell_cycle(&all_dapi, &all_area).unwrap();
            assert!(cc.g1_peak_intensity > 0.0 && cc.total_nuclei == all_dapi.len());
        }
    }
}
