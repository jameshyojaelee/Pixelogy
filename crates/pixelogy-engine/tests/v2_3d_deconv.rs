use pixelogy_engine::deconv::{
    convolve_2d_fft, convolve_3d_fft, deconvolve_with_psf_spec, fft_1d, fft_2d, fft_3d,
    generate_gaussian_psf_2d, generate_gaussian_psf_3d, generate_gibson_lanni_psf_3d,
    richardson_lucy_2d, richardson_lucy_3d, BoundaryMode, DeconvParams, GibsonLanniPsfParams,
    PsfSpec,
};
use pixelogy_engine::math::{det_cos, det_exp, det_fabs, det_log10, det_sin, det_sqrt, PI};
use pixelogy_engine::microscopy::{auto_threshold, ThresholdMethod};
use pixelogy_engine::objects3d::{
    connected_components_3d, crofton_13_weights, euclidean_distance_transform_3d, h_maxima_3d,
    hash_u32_labels_sha256, measure_objects_3d, morphological_reconstruction_dilation_3d,
    segment_and_measure_3d, watershed_3d, Connectivity3d, Objects3dParams,
};
use pixelogy_engine::provenance::hash_bytes_sha256;
use pixelogy_engine::vesselness::{
    frangi_vesselness_2d, frangi_vesselness_3d, symmetric_eigenvalues_2x2,
    symmetric_eigenvalues_3x3, symmetric_eigenvalues_3x3_descending, FrangiParams, VesselPolarity,
};

fn measure_1d_fwhm(profile: &[f64]) -> f64 {
    let mut peak_idx = 0usize;
    let mut peak_val = f64::NEG_INFINITY;
    for (i, &v) in profile.iter().enumerate() {
        if v > peak_val {
            peak_val = v;
            peak_idx = i;
        }
    }
    let half = 0.5 * peak_val;
    let mut left = 0.0_f64;
    for i in (0..peak_idx).rev() {
        if profile[i] <= half {
            let denom = profile[i + 1] - profile[i];
            let frac = if denom > 1e-15 {
                (half - profile[i]) / denom
            } else {
                0.0
            };
            left = (i as f64) + frac;
            break;
        }
    }
    let mut right = (profile.len() - 1) as f64;
    for i in (peak_idx + 1)..profile.len() {
        if profile[i] <= half {
            let denom = profile[i - 1] - profile[i];
            let frac = if denom > 1e-15 {
                (profile[i - 1] - half) / denom
            } else {
                0.0
            };
            right = ((i - 1) as f64) + frac;
            break;
        }
    }
    (right - left).max(0.0)
}

fn compute_psnr(truth: &[f64], estimate: &[f64]) -> f64 {
    let mut peak = 0.0_f64;
    let mut mse = 0.0_f64;
    for (&t, &e) in truth.iter().zip(estimate.iter()) {
        if t > peak {
            peak = t;
        }
        let d = t - e;
        mse += d * d;
    }
    mse /= truth.len() as f64;
    10.0 * det_log10((peak * peak) / mse.max(1e-18))
}

// ---------------------------------------------------------------------------
// 1. FFT & Analytical PSF Tests
// ---------------------------------------------------------------------------

#[test]
fn fft_1d_2d_3d_roundtrip_and_parseval_exactness() {
    // 1D: power-of-2 and prime/composite Bluestein lengths
    for n in [16usize, 17, 24, 31] {
        let orig: Vec<f64> = (0..n)
            .map(|i| det_sin(i as f64 * 0.43) + 0.3 * det_cos(i as f64 * 1.17))
            .collect();
        let mut re = orig.clone();
        let mut im = vec![0.0_f64; n];
        let energy_time: f64 = orig.iter().map(|v| v * v).sum();
        fft_1d(&mut re, &mut im, false).unwrap();
        let energy_freq: f64 = re
            .iter()
            .zip(im.iter())
            .map(|(&r, &i)| r * r + i * i)
            .sum::<f64>()
            / (n as f64);
        assert!(
            det_fabs(energy_time - energy_freq) < 1e-10,
            "Parseval failed for n={n}"
        );
        fft_1d(&mut re, &mut im, true).unwrap();
        for i in 0..n {
            assert!(det_fabs(re[i] - orig[i]) < 1e-10);
            assert!(det_fabs(im[i]) < 1e-10);
        }
    }

    // 2D non-power-of-two roundtrip
    let (w2, h2) = (12, 15);
    let orig2: Vec<f64> = (0..w2 * h2).map(|i| det_sin(i as f64 * 0.29)).collect();
    let mut re2 = orig2.clone();
    let mut im2 = vec![0.0_f64; w2 * h2];
    fft_2d(&mut re2, &mut im2, w2, h2, false).unwrap();
    fft_2d(&mut re2, &mut im2, w2, h2, true).unwrap();
    for i in 0..orig2.len() {
        assert!(det_fabs(re2[i] - orig2[i]) < 1e-10);
        assert!(det_fabs(im2[i]) < 1e-10);
    }

    // 3D mixed pow2 + non-pow2 roundtrip
    let (w3, h3, d3) = (8, 9, 7);
    let orig3: Vec<f64> = (0..w3 * h3 * d3)
        .map(|i| det_cos(i as f64 * 0.17) + 0.5)
        .collect();
    let mut re3 = orig3.clone();
    let mut im3 = vec![0.0_f64; w3 * h3 * d3];
    fft_3d(&mut re3, &mut im3, w3, h3, d3, false).unwrap();
    fft_3d(&mut re3, &mut im3, w3, h3, d3, true).unwrap();
    for i in 0..orig3.len() {
        assert!(det_fabs(re3[i] - orig3[i]) < 1e-10);
        assert!(det_fabs(im3[i]) < 1e-10);
    }
}

#[test]
fn gibson_lanni_3d_psf_physics_symmetry_and_spherical_aberration() {
    // Diffraction-limited (zp = 0, matched indices)
    let p_ideal = GibsonLanniPsfParams {
        size_x: 15,
        size_y: 15,
        size_z: 15,
        na: 1.2,
        wavelength_nm: 520.0,
        ni: 1.518,
        ni0: 1.518,
        ns: 1.518,
        ng: 1.525,
        ng0: 1.525,
        particle_depth_um: 0.0,
        dx_um: 0.08,
        dy_um: 0.08,
        dz_um: 0.2,
        num_pupil_samples: 64,
        ..GibsonLanniPsfParams::default()
    };
    let psf_ideal = generate_gibson_lanni_psf_3d(&p_ideal).unwrap();
    assert_eq!(psf_ideal.len(), 15 * 15 * 15);
    let sum: f64 = psf_ideal.iter().sum();
    assert!(det_fabs(sum - 1.0) < 1e-12);
    assert!(psf_ideal.iter().all(|&v| v.is_finite() && v >= 0.0));

    let idx = |x: usize, y: usize, z: usize| (z * 15 + y) * 15 + x;
    let center_val = psf_ideal[idx(7, 7, 7)];
    // Peak strictly at center (7, 7, 7)
    for &v in &psf_ideal {
        assert!(v <= center_val + 1e-15);
    }
    // Axial symmetry in diffraction-limited case
    for dz in 1..=7 {
        let up = psf_ideal[idx(7, 7, 7 + dz)];
        let dn = psf_ideal[idx(7, 7, 7 - dz)];
        assert!(det_fabs(up - dn) < 1e-12, "ideal PSF must be Z-symmetric");
    }

    // Lower NA (0.65) must have wider lateral FWHM than higher NA (1.2)
    let p_low_na = GibsonLanniPsfParams {
        na: 0.65,
        ..p_ideal.clone()
    };
    let psf_low_na = generate_gibson_lanni_psf_3d(&p_low_na).unwrap();
    let prof_hi: Vec<f64> = (0..15).map(|x| psf_ideal[idx(x, 7, 7)]).collect();
    let prof_lo: Vec<f64> = (0..15).map(|x| psf_low_na[idx(x, 7, 7)]).collect();
    let fwhm_hi = measure_1d_fwhm(&prof_hi);
    let fwhm_lo = measure_1d_fwhm(&prof_lo);
    assert!(
        fwhm_lo > fwhm_hi * 1.4,
        "lower NA FWHM ({fwhm_lo}) should be significantly wider than high NA ({fwhm_hi})"
    );

    // Depth-aberrated oil-into-water PSF (zp = 15 um, ns = 1.33 != ni = 1.518) shows Z asymmetry
    let p_aberr = GibsonLanniPsfParams {
        ns: 1.33,
        particle_depth_um: 15.0,
        ..p_ideal
    };
    let psf_aberr = generate_gibson_lanni_psf_3d(&p_aberr).unwrap();
    let mut max_asym = 0.0_f64;
    for dz in 1..=6 {
        let d = det_fabs(psf_aberr[idx(7, 7, 7 + dz)] - psf_aberr[idx(7, 7, 7 - dz)]);
        if d > max_asym {
            max_asym = d;
        }
    }
    assert!(
        max_asym > 1e-4,
        "depth spherical aberration should produce measurable axial asymmetry (got {max_asym})"
    );
}

// ---------------------------------------------------------------------------
// 2. Richardson–Lucy 2D & 3D Sharpening + Flux Conservation Proofs
// ---------------------------------------------------------------------------

#[test]
fn richardson_lucy_2d_sharpens_fwhm_improves_psnr_and_conserves_flux() {
    let (w, h) = (64, 64);
    let mut truth = vec![0.0_f64; w * h];
    let (cx, cy) = (32.0, 32.0);
    let bead_sigma = 1.1;
    for y in 0..h {
        for x in 0..w {
            let r2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
            truth[y * w + x] = 1000.0 * det_exp(-r2 / (2.0 * bead_sigma * bead_sigma));
        }
    }

    let psf = generate_gaussian_psf_2d(15, 15, 2.5, 2.5).unwrap();
    let blurred = convolve_2d_fft(&truth, w, h, &psf, 15, 15, BoundaryMode::Reflective).unwrap();

    let params = DeconvParams {
        iterations: 35,
        tv_lambda: 0.0,
        boundary: BoundaryMode::Reflective,
        ..DeconvParams::default()
    };
    let res = richardson_lucy_2d(&blurred, w, h, &psf, 15, 15, &params).unwrap();

    let blur_row: Vec<f64> = (0..w).map(|x| blurred[32 * w + x]).collect();
    let rest_row: Vec<f64> = (0..w).map(|x| res.restored[32 * w + x]).collect();
    let truth_row: Vec<f64> = (0..w).map(|x| truth[32 * w + x]).collect();

    let fwhm_truth = measure_1d_fwhm(&truth_row);
    let fwhm_blur = measure_1d_fwhm(&blur_row);
    let fwhm_rest = measure_1d_fwhm(&rest_row);
    let fwhm_reduction = (fwhm_blur - fwhm_rest) / fwhm_blur;

    let psnr_blur = compute_psnr(&truth, &blurred);
    let psnr_rest = compute_psnr(&truth, &res.restored);

    println!(
        "RL-2D: truth FWHM={fwhm_truth:.3} px, blurred FWHM={fwhm_blur:.3} px -> restored FWHM={fwhm_rest:.3} px ({:.1}% reduction), PSNR {psnr_blur:.2} -> {psnr_rest:.2} dB (+{:.2} dB), flux_rel_err={:.6}%",
        fwhm_reduction * 100.0,
        psnr_rest - psnr_blur,
        res.flux_relative_error * 100.0
    );

    assert!(
        fwhm_reduction > 0.40,
        "expected > 40% FWHM reduction, got {:.1}%",
        fwhm_reduction * 100.0
    );
    assert!(
        psnr_rest > psnr_blur + 6.0,
        "expected > +6 dB PSNR gain, got {:.2} -> {:.2}",
        psnr_blur,
        psnr_rest
    );
    assert!(
        res.flux_relative_error < 0.01,
        "flux relative error {:.4}% exceeded 1%",
        res.flux_relative_error * 100.0
    );
    assert!(res.restored.iter().all(|&v| v.is_finite() && v >= 0.0));
    assert!(res.sharpening_ratio > 2.0);
    assert!(res.history.last().unwrap().residual_l2 < res.history.first().unwrap().residual_l2);

    // Uniform flat image is an exact fixed point under Reflective & ReflectiveTaper
    let flat = vec![42.5_f64; 32 * 32];
    for mode in [BoundaryMode::Reflective, BoundaryMode::ReflectiveTaper] {
        let r_flat = richardson_lucy_2d(
            &flat,
            32,
            32,
            &psf,
            15,
            15,
            &DeconvParams {
                iterations: 10,
                boundary: mode,
                ..DeconvParams::default()
            },
        )
        .unwrap();
        assert!(r_flat.flux_relative_error < 1e-10);
        for &v in &r_flat.restored {
            assert!(det_fabs(v - 42.5) < 1e-9);
        }
    }
}

#[test]
fn richardson_lucy_3d_gibson_lanni_sharpens_xy_and_z_and_conserves_flux() {
    let (w, h, d) = (24, 24, 20);
    let mut truth = vec![0.0_f64; w * h * d];
    let (cx, cy, cz) = (12.0, 12.0, 10.0);
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let r2 = ((x as f64) - cx).powi(2)
                    + ((y as f64) - cy).powi(2)
                    + ((z as f64) - cz).powi(2);
                truth[(z * h + y) * w + x] = 2000.0 * det_exp(-r2 / (2.0 * 1.0 * 1.0));
            }
        }
    }

    let gl_params = GibsonLanniPsfParams {
        size_x: 9,
        size_y: 9,
        size_z: 9,
        na: 1.2,
        wavelength_nm: 520.0,
        ni: 1.518,
        ni0: 1.518,
        ns: 1.47,
        dx_um: 0.08,
        dy_um: 0.08,
        dz_um: 0.22,
        particle_depth_um: 2.0,
        num_pupil_samples: 48,
        ..GibsonLanniPsfParams::default()
    };
    let psf = generate_gibson_lanni_psf_3d(&gl_params).unwrap();
    let blurred =
        convolve_3d_fft(&truth, w, h, d, &psf, 9, 9, 9, BoundaryMode::Reflective).unwrap();

    let params = DeconvParams {
        iterations: 25,
        tv_lambda: 0.0,
        boundary: BoundaryMode::Reflective,
        voxel_size_um: [0.08, 0.08, 0.22],
        ..DeconvParams::default()
    };
    let res = deconvolve_with_psf_spec(
        &blurred,
        w,
        h,
        d,
        &PsfSpec::GibsonLanni3d(gl_params),
        &params,
    )
    .unwrap();

    let blur_x: Vec<f64> = (0..w).map(|x| blurred[(10 * h + 12) * w + x]).collect();
    let rest_x: Vec<f64> = (0..w)
        .map(|x| res.restored[(10 * h + 12) * w + x])
        .collect();
    let blur_z: Vec<f64> = (0..d).map(|z| blurred[(z * h + 12) * w + 12]).collect();
    let rest_z: Vec<f64> = (0..d)
        .map(|z| res.restored[(z * h + 12) * w + 12])
        .collect();

    let fwhm_x_blur = measure_1d_fwhm(&blur_x);
    let fwhm_x_rest = measure_1d_fwhm(&rest_x);
    let fwhm_z_blur = measure_1d_fwhm(&blur_z);
    let fwhm_z_rest = measure_1d_fwhm(&rest_z);
    let psnr_blur = compute_psnr(&truth, &blurred);
    let psnr_rest = compute_psnr(&truth, &res.restored);

    println!(
        "RL-3D (Gibson-Lanni): XY FWHM {fwhm_x_blur:.3} -> {fwhm_x_rest:.3} px, Z FWHM {fwhm_z_blur:.3} -> {fwhm_z_rest:.3} slices, PSNR {psnr_blur:.2} -> {psnr_rest:.2} dB, flux_err={:.6}%",
        res.flux_relative_error * 100.0
    );

    assert!(fwhm_x_rest < fwhm_x_blur * 0.80);
    assert!(fwhm_z_rest < fwhm_z_blur * 0.80);
    assert!(psnr_rest > psnr_blur + 5.0);
    assert!(res.flux_relative_error < 0.01);
    assert!(res.restored.iter().all(|&v| v.is_finite() && v >= 0.0));
}

#[test]
fn richardson_lucy_tv_regularization_suppresses_noise_amplification() {
    let (w, h) = (48, 48);
    let mut truth = vec![10.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            let r2 = ((x as f64) - 24.0).powi(2) + ((y as f64) - 24.0).powi(2);
            truth[y * w + x] += 500.0 * det_exp(-r2 / (2.0 * 1.8 * 1.8));
        }
    }
    let psf = generate_gaussian_psf_2d(11, 11, 2.0, 2.0).unwrap();
    let mut noisy = convolve_2d_fft(&truth, w, h, &psf, 11, 11, BoundaryMode::Reflective).unwrap();
    // Deterministic checkerboard/hash-like perturbation in background + signal
    for (i, v) in noisy.iter_mut().enumerate() {
        let n = det_sin((i as f64) * 12.9898) * 43758.5453;
        let frac = n - libm::floor(n) - 0.5;
        *v = (*v + 8.0 * frac).max(0.0);
    }

    let r_unreg = richardson_lucy_2d(
        &noisy,
        w,
        h,
        &psf,
        11,
        11,
        &DeconvParams {
            iterations: 30,
            tv_lambda: 0.0,
            ..DeconvParams::default()
        },
    )
    .unwrap();
    let r_tv = richardson_lucy_2d(
        &noisy,
        w,
        h,
        &psf,
        11,
        11,
        &DeconvParams {
            iterations: 30,
            tv_lambda: 0.015,
            ..DeconvParams::default()
        },
    )
    .unwrap();

    // Measure background roughness (mean squared gradient) in corner region [2..12, 2..12]
    let corner_tv = |img: &[f64]| -> f64 {
        let mut s = 0.0;
        for y in 2..12 {
            for x in 2..12 {
                let c = img[y * w + x];
                s += (img[y * w + x + 1] - c).abs() + (img[(y + 1) * w + x] - c).abs();
            }
        }
        s
    };
    let tv_unreg = corner_tv(&r_unreg.restored);
    let tv_reg = corner_tv(&r_tv.restored);
    assert!(
        tv_reg < tv_unreg * 0.75,
        "TV regularization should damp background noise variation (unreg={tv_unreg:.2}, tv={tv_reg:.2})"
    );
    assert!(r_tv.restored.iter().all(|&v| v.is_finite() && v >= 0.0));
}

// ---------------------------------------------------------------------------
// 3. 3D Object Segmentation & MorphoLibJ Analytical Accuracy Proofs
// ---------------------------------------------------------------------------

#[test]
fn crofton_weights_and_anisotropic_edt_exactness() {
    for spacing in [[1.0, 1.0, 1.0], [0.4, 0.4, 1.2], [0.25, 0.5, 1.5]] {
        let w = crofton_13_weights(spacing).unwrap();
        let s: f64 = w.iter().sum();
        assert!(det_fabs(s - 1.0) < 1e-13, "weights must sum to 1 (got {s})");
        assert!(w.iter().all(|&v| v > 0.0 && v.is_finite()));
    }
    // Isotropic symmetry check: 3 axes equal, 6 face-diagonals equal, 4 space-diagonals equal
    let iso = crofton_13_weights([1.0, 1.0, 1.0]).unwrap();
    assert!(det_fabs(iso[0] - iso[1]) < 1e-12 && det_fabs(iso[1] - iso[2]) < 1e-12);
    for i in 4..9 {
        assert!(det_fabs(iso[3] - iso[i]) < 1e-12);
    }
    for i in 10..13 {
        assert!(det_fabs(iso[9] - iso[i]) < 1e-12);
    }

    // Anisotropic EDT exact distance check from single background voxel at (4, 4, 4)
    let (w, h, d) = (9, 9, 9);
    let mut mask = vec![true; w * h * d];
    mask[(4 * h + 4) * w + 4] = false;
    let spacing = [0.5, 0.75, 1.5];
    let edt = euclidean_distance_transform_3d(&mask, w, h, d, spacing).unwrap();
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let dx = ((x as f64) - 4.0) * spacing[0];
                let dy = ((y as f64) - 4.0) * spacing[1];
                let dz = ((z as f64) - 4.0) * spacing[2];
                let expected = det_sqrt(dx * dx + dy * dy + dz * dz);
                let got = edt[(z * h + y) * w + x];
                assert!(det_fabs(got - expected) < 1e-12);
            }
        }
    }
}

#[test]
fn analytical_3d_spheres_isotropic_and_anisotropic_within_2_percent() {
    // Case A: Isotropic sphere R = 14.0 um, voxel = [1.0, 1.0, 1.0]
    let (w, h, d) = (40, 40, 40);
    let r_iso = 14.0_f64;
    let mut vol_iso = vec![0.0_f64; w * h * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let dist2 = ((x as f64) - 20.0).powi(2)
                    + ((y as f64) - 20.0).powi(2)
                    + ((z as f64) - 20.0).powi(2);
                if dist2 <= r_iso * r_iso {
                    vol_iso[(z * h + y) * w + x] = 500.0;
                }
            }
        }
    }
    let res_iso = segment_and_measure_3d(
        &vol_iso,
        w,
        h,
        d,
        &Objects3dParams {
            voxel_size_um: [1.0, 1.0, 1.0],
            h_maxima_h_um: 2.0,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(res_iso.object_count, 1);
    let obj_iso = &res_iso.objects[0];
    let true_vol_iso = (4.0 / 3.0) * PI * r_iso * r_iso * r_iso;
    let true_area_iso = 4.0 * PI * r_iso * r_iso;
    let vol_err_iso = det_fabs(obj_iso.volume_um3 - true_vol_iso) / true_vol_iso;
    let area_err_iso = det_fabs(obj_iso.surface_area_um2 - true_area_iso) / true_area_iso;
    let sph_err_iso = det_fabs(obj_iso.sphericity - 1.0);

    println!(
        "3D Sphere (isotropic R={r_iso}um): vol_err={:.3}%, area_err={:.3}%, sphericity={:.4} (err={:.3}%), elong={:.4}, flat={:.4}",
        vol_err_iso * 100.0,
        area_err_iso * 100.0,
        obj_iso.sphericity,
        sph_err_iso * 100.0,
        obj_iso.elongation,
        obj_iso.flatness
    );

    assert!(
        vol_err_iso < 0.02,
        "isotropic sphere vol err {:.3}% >= 2%",
        vol_err_iso * 100.0
    );
    assert!(
        area_err_iso < 0.02,
        "isotropic sphere area err {:.3}% >= 2%",
        area_err_iso * 100.0
    );
    assert!(
        sph_err_iso < 0.02,
        "isotropic sphere sphericity err {:.3}% >= 2%",
        sph_err_iso * 100.0
    );
    assert!(obj_iso.elongation < 1.02 && obj_iso.flatness < 1.02);
    assert!(det_fabs(obj_iso.centroid_um[0] - 20.0) < 1e-6);
    assert!(det_fabs(obj_iso.mean_intensity - 500.0) < 1e-9);

    // Case B: Anisotropic sphere R = 9.0 um, voxel = [0.5, 0.5, 1.0] um (2x Z anisotropy!)
    let (wa, ha, da) = (48, 48, 28);
    let spacing_a = [0.5, 0.5, 1.0];
    let r_aniso = 9.0_f64;
    let (cx_um, cy_um, cz_um) = (12.0, 12.0, 14.0);
    let mut vol_a = vec![10.0_f64; wa * ha * da];
    for z in 0..da {
        let dz = (z as f64) * spacing_a[2] - cz_um;
        for y in 0..ha {
            let dy = (y as f64) * spacing_a[1] - cy_um;
            for x in 0..wa {
                let dx = (x as f64) * spacing_a[0] - cx_um;
                if dx * dx + dy * dy + dz * dz <= r_aniso * r_aniso {
                    vol_a[(z * ha + y) * wa + x] = 800.0;
                }
            }
        }
    }
    let res_a = segment_and_measure_3d(
        &vol_a,
        wa,
        ha,
        da,
        &Objects3dParams {
            voxel_size_um: spacing_a,
            h_maxima_h_um: 2.0,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(res_a.object_count, 1);
    let obj_a = &res_a.objects[0];
    let true_vol_a = (4.0 / 3.0) * PI * r_aniso * r_aniso * r_aniso;
    let true_area_a = 4.0 * PI * r_aniso * r_aniso;
    let vol_err_a = det_fabs(obj_a.volume_um3 - true_vol_a) / true_vol_a;
    let area_err_a = det_fabs(obj_a.surface_area_um2 - true_area_a) / true_area_a;
    let sph_err_a = det_fabs(obj_a.sphericity - 1.0);

    println!(
        "3D Sphere (anisotropic [0.5,0.5,1.0] R={r_aniso}um): vol_err={:.3}%, area_err={:.3}%, sphericity={:.4} (err={:.3}%), elong={:.4}, flat={:.4}",
        vol_err_a * 100.0,
        area_err_a * 100.0,
        obj_a.sphericity,
        sph_err_a * 100.0,
        obj_a.elongation,
        obj_a.flatness
    );

    assert!(
        vol_err_a < 0.02,
        "anisotropic sphere vol err {:.3}% >= 2%",
        vol_err_a * 100.0
    );
    assert!(
        area_err_a < 0.02,
        "anisotropic sphere area err {:.3}% >= 2%",
        area_err_a * 100.0
    );
    assert!(
        sph_err_a < 0.02,
        "anisotropic sphere sphericity err {:.3}% >= 2%",
        sph_err_a * 100.0
    );
    assert!(obj_a.elongation < 1.04 && obj_a.flatness < 1.04);
}

#[test]
fn watershed_3d_separates_touching_spheres_and_pca_distinguishes_shapes() {
    // Two touching/overlapping spheres (R=7 each, centers separated by 11.5 < 14 => fused neck)
    let (w, h, d) = (44, 28, 28);
    let mut vol = vec![5.0_f64; w * h * d];
    let c1 = (16.0_f64, 14.0_f64, 14.0_f64);
    let c2 = (27.5_f64, 14.0_f64, 14.0_f64);
    let r = 7.0_f64;
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let d1 = ((x as f64) - c1.0).powi(2)
                    + ((y as f64) - c1.1).powi(2)
                    + ((z as f64) - c1.2).powi(2);
                let d2 = ((x as f64) - c2.0).powi(2)
                    + ((y as f64) - c2.1).powi(2)
                    + ((z as f64) - c2.2).powi(2);
                if d1 <= r * r || d2 <= r * r {
                    vol[(z * h + y) * w + x] = 600.0;
                }
            }
        }
    }

    // Confirm without watershed it is 1 fused connected component
    let res_cc = segment_and_measure_3d(
        &vol,
        w,
        h,
        d,
        &Objects3dParams {
            use_watershed: false,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        res_cc.object_count, 1,
        "touching spheres should form 1 raw CC"
    );

    // With H-maxima 3D watershed it must cleanly separate into exactly 2 objects
    let res_ws = segment_and_measure_3d(
        &vol,
        w,
        h,
        d,
        &Objects3dParams {
            use_watershed: true,
            h_maxima_h_um: 1.0,
            edt_smooth_sigma_vox: 0.75,
            min_voxel_count: 50,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        res_ws.object_count, 2,
        "3D watershed must split touching spheres into 2 objects"
    );
    let mut xs: Vec<f64> = res_ws.objects.iter().map(|o| o.centroid_um[0]).collect();
    xs.sort_by(f64::total_cmp);
    assert!(det_fabs(xs[0] - 16.0) < 0.75);
    assert!(det_fabs(xs[1] - 27.5) < 0.75);

    // 6- vs 26-connectivity check on two corner-adjacent voxels
    let mut diag_mask = vec![false; 5 * 5 * 5];
    let diag_idx = |x: usize, y: usize, z: usize| (z * 5 + y) * 5 + x;
    diag_mask[diag_idx(1, 1, 1)] = true;
    diag_mask[diag_idx(2, 2, 2)] = true;
    let (_, n6) = connected_components_3d(&diag_mask, 5, 5, 5, Connectivity3d::Six).unwrap();
    let (_, n26) = connected_components_3d(&diag_mask, 5, 5, 5, Connectivity3d::TwentySix).unwrap();
    assert_eq!(n6, 2);
    assert_eq!(n26, 1);

    // PCA elongation (prolate rod) vs flatness (oblate disk)
    let (wp, hp, dp) = (32, 32, 32);
    let mut labels = vec![0u32; wp * hp * dp];
    for z in 0..dp {
        for y in 0..hp {
            for x in 0..wp {
                // Label 1: prolate rod along X (a=11, b=3, c=3) centered at (16, 8, 16)
                let rx = ((x as f64) - 16.0) / 11.0;
                let ry = ((y as f64) - 8.0) / 3.0;
                let rz = ((z as f64) - 16.0) / 3.0;
                if rx * rx + ry * ry + rz * rz <= 1.0 {
                    labels[(z * hp + y) * wp + x] = 1;
                }
                // Label 2: oblate disk in XY (a=10, b=10, c=2.5) centered at (16, 23, 16)
                let ox = ((x as f64) - 16.0) / 10.0;
                let oy = ((y as f64) - 23.0) / 10.0;
                let oz = ((z as f64) - 16.0) / 2.5;
                if ox * ox + oy * oy + oz * oz <= 1.0 {
                    labels[(z * hp + y) * wp + x] = 2;
                }
            }
        }
    }
    let metrics = measure_objects_3d(&labels, None, wp, hp, dp, [1.0, 1.0, 1.0]).unwrap();
    assert_eq!(metrics.len(), 2);
    assert!(metrics[0].elongation > 3.0 && metrics[0].flatness < 1.1);
    assert!(metrics[1].elongation < 1.1 && metrics[1].flatness > 3.0);
}

// ---------------------------------------------------------------------------
// 4. Multi-Scale 2D & 3D Frangi Vesselness / Tubeness Proofs
// ---------------------------------------------------------------------------

#[test]
fn symmetric_eigenvalues_2x2_and_3x3_match_analytical_ground_truth() {
    let ev2 = symmetric_eigenvalues_2x2(4.0, 2.0, 1.0);
    // trace = 5, det = 0 => eigenvalues 0 and 5
    assert!(det_fabs(ev2[0] - 0.0) < 1e-12);
    assert!(det_fabs(ev2[1] - 5.0) < 1e-12);

    // Construct exact rotated 3x3 symmetric matrix Q * diag(7, -3, 1) * Q^T
    let theta = 0.73_f64;
    let phi = -0.41_f64;
    let (ct, st) = (det_cos(theta), det_sin(theta));
    let (cp, sp) = (det_cos(phi), det_sin(phi));
    // Q = Rz(theta) * Rx(phi)
    let q = [
        [ct, -st * cp, st * sp],
        [st, ct * cp, -ct * sp],
        [0.0, sp, cp],
    ];
    let d = [7.0, -3.0, 1.0];
    let mut a = [[0.0_f64; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            for k in 0..3 {
                a[r][c] += q[r][k] * d[k] * q[c][k];
            }
        }
    }
    let desc =
        symmetric_eigenvalues_3x3_descending(a[0][0], a[0][1], a[0][2], a[1][1], a[1][2], a[2][2]);
    assert!(det_fabs(desc[0] - 7.0) < 1e-12);
    assert!(det_fabs(desc[1] - 1.0) < 1e-12);
    assert!(det_fabs(desc[2] - (-3.0)) < 1e-12);

    let by_abs = symmetric_eigenvalues_3x3(a[0][0], a[0][1], a[0][2], a[1][1], a[1][2], a[2][2]);
    assert!(det_fabs(by_abs[0] - 1.0) < 1e-12);
    assert!(det_fabs(by_abs[1] - (-3.0)) < 1e-12);
    assert!(det_fabs(by_abs[2] - 7.0) < 1e-12);
}

#[test]
fn frangi_2d_bright_and_dark_vessels_outperform_background_and_blobs() {
    let (w, h) = (64, 64);
    let mut img = vec![10.0_f64; w * h];
    // Horizontal bright vessel along y = 20 (Gaussian cross-section r = 2.0)
    // Circular bright blob at (32, 46) with same amplitude & radius
    for y in 0..h {
        for x in 0..w {
            let dy_v = (y as f64) - 20.0;
            let tube = 400.0 * det_exp(-(dy_v * dy_v) / (2.0 * 2.0 * 2.0));
            let dx_b = (x as f64) - 32.0;
            let dy_b = (y as f64) - 46.0;
            let blob = 400.0 * det_exp(-(dx_b * dx_b + dy_b * dy_b) / (2.0 * 2.0 * 2.0));
            img[y * w + x] += tube + blob;
        }
    }

    let params = FrangiParams {
        sigmas: vec![1.0, 2.0, 3.0],
        beta: 0.5,
        polarity: VesselPolarity::BrightTubes,
        ..FrangiParams::default()
    };
    let res = frangi_vesselness_2d(&img, w, h, &params).unwrap();
    let tube_resp = res.vesselness[20 * w + 32] as f64;
    let blob_resp = res.vesselness[46 * w + 32] as f64;
    let bg_resp = res.vesselness[5 * w + 5] as f64;
    let snr = tube_resp / bg_resp.max(1e-6);

    println!(
        "Frangi 2D Bright: tube={tube_resp:.4}, blob={blob_resp:.4}, bg={bg_resp:.6}, tube/blob={:.2}x, SNR={snr:.1}",
        tube_resp / blob_resp.max(1e-6)
    );

    assert!(
        tube_resp > 0.70,
        "expected strong 2D tube response, got {tube_resp}"
    );
    assert!(
        tube_resp > blob_resp * 3.5,
        "tube ({tube_resp}) must exceed blob ({blob_resp}) by > 3.5x"
    );
    assert!(
        bg_resp < 0.01,
        "background should be near zero, got {bg_resp}"
    );
    assert!(res.best_scale[20 * w + 32] >= 1.5);

    // Inverted image -> dark vessel on bright background
    let dark_img: Vec<f64> = img.iter().map(|&v| 1000.0 - v).collect();
    let res_dark = frangi_vesselness_2d(
        &dark_img,
        w,
        h,
        &FrangiParams {
            polarity: VesselPolarity::DarkTubes,
            ..params.clone()
        },
    )
    .unwrap();
    let res_wrong = frangi_vesselness_2d(&dark_img, w, h, &params).unwrap();
    assert!(res_dark.vesselness[20 * w + 32] > 0.70);
    assert!(res_wrong.vesselness[20 * w + 32] < 0.05);
}

#[test]
fn frangi_3d_tube_beats_sheet_blob_and_background() {
    let (w, h, d) = (32, 32, 32);
    let mut vol = vec![5.0_f64; w * h * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                // 3D bright cylinder along Z centered at (x=10, y=10), radius 2.0
                let r2_tube = ((x as f64) - 10.0).powi(2) + ((y as f64) - 10.0).powi(2);
                let tube = 500.0 * det_exp(-r2_tube / (2.0 * 2.0 * 2.0));

                // 3D spherical blob at (23, 10, 16), radius 2.0
                let r2_blob = ((x as f64) - 23.0).powi(2)
                    + ((y as f64) - 10.0).powi(2)
                    + ((z as f64) - 16.0).powi(2);
                let blob = 500.0 * det_exp(-r2_blob / (2.0 * 2.0 * 2.0));

                // 3D flat sheet at y = 24, thickness 2.0
                let dy_sheet = (y as f64) - 24.0;
                let sheet = 500.0 * det_exp(-(dy_sheet * dy_sheet) / (2.0 * 2.0 * 2.0));

                vol[(z * h + y) * w + x] += tube + blob + sheet;
            }
        }
    }

    let params = FrangiParams {
        sigmas: vec![1.5, 2.5],
        alpha: 0.5,
        beta: 0.5,
        polarity: VesselPolarity::BrightTubes,
        ..FrangiParams::default()
    };
    let res = frangi_vesselness_3d(&vol, w, h, d, &params).unwrap();
    let idx = |x: usize, y: usize, z: usize| (z * h + y) * w + x;
    let v_tube = res.vesselness[idx(10, 10, 16)] as f64;
    let v_blob = res.vesselness[idx(23, 10, 16)] as f64;
    let v_sheet = res.vesselness[idx(16, 24, 16)] as f64;
    let v_bg = res.vesselness[idx(2, 2, 2)] as f64;

    println!(
        "Frangi 3D Bright: tube={v_tube:.4}, blob={v_blob:.4}, sheet={v_sheet:.6}, bg={v_bg:.6}"
    );

    assert!(
        v_tube > 0.65,
        "expected strong 3D tube response, got {v_tube}"
    );
    assert!(
        v_tube > v_blob * 3.5,
        "3D tube ({v_tube}) must dominate sphere blob ({v_blob})"
    );
    assert!(
        v_sheet < 0.02,
        "3D flat sheet must be suppressed (got {v_sheet})"
    );
    assert!(v_bg < 0.01, "3D background must be near zero (got {v_bg})");

    // Dark 3D tube check
    let dark_vol: Vec<f64> = vol.iter().map(|&v| 1000.0 - v).collect();
    let res_dark = frangi_vesselness_3d(
        &dark_vol,
        w,
        h,
        d,
        &FrangiParams {
            polarity: VesselPolarity::DarkTubes,
            ..params
        },
    )
    .unwrap();
    assert!(res_dark.vesselness[idx(10, 10, 16)] > 0.65);
    assert!(res_dark.vesselness[idx(16, 24, 16)] < 0.02);
}

// ---------------------------------------------------------------------------
// 5. NaN / Inf / Zero / Degenerate Input Safety
// ---------------------------------------------------------------------------

#[test]
fn nan_zero_and_degenerate_inputs_are_panic_free_and_finite() {
    let psf2 = generate_gaussian_psf_2d(5, 5, 1.0, 1.0).unwrap();
    let psf3 = generate_gaussian_psf_3d(5, 5, 5, 1.0, 1.0, 1.0).unwrap();

    // All zeros
    let zeros2 = vec![0.0_f64; 16 * 16];
    let r_zero =
        richardson_lucy_2d(&zeros2, 16, 16, &psf2, 5, 5, &DeconvParams::default()).unwrap();
    assert!(r_zero.restored.iter().all(|&v| v == 0.0));
    assert_eq!(r_zero.flux_relative_error, 0.0);

    // Mixed NaN / Inf / Negative values
    let mut dirty3 = vec![0.0_f64; 8 * 8 * 8];
    dirty3[0] = f64::NAN;
    dirty3[1] = f64::INFINITY;
    dirty3[2] = f64::NEG_INFINITY;
    dirty3[3] = -50.0;
    dirty3[(4 * 8 + 4) * 8 + 4] = 100.0;

    let r_dirty = richardson_lucy_3d(
        &dirty3,
        8,
        8,
        8,
        &psf3,
        5,
        5,
        5,
        &DeconvParams {
            iterations: 5,
            tv_lambda: 0.01,
            ..DeconvParams::default()
        },
    )
    .unwrap();
    assert!(r_dirty.restored.iter().all(|&v| v.is_finite() && v >= 0.0));

    let seg_zero =
        segment_and_measure_3d(&vec![0.0; 8 * 8 * 8], 8, 8, 8, &Objects3dParams::default())
            .unwrap();
    assert_eq!(seg_zero.object_count, 0);
    assert!(seg_zero.objects.is_empty());

    let seg_nan = segment_and_measure_3d(
        &vec![f64::NAN; 8 * 8 * 8],
        8,
        8,
        8,
        &Objects3dParams::default(),
    )
    .unwrap();
    assert_eq!(seg_nan.object_count, 0);

    let seg_dirty = segment_and_measure_3d(&dirty3, 8, 8, 8, &Objects3dParams::default()).unwrap();
    assert!(seg_dirty
        .objects
        .iter()
        .all(|o| o.volume_um3.is_finite() && o.sphericity.is_finite()));

    let fr_zero = frangi_vesselness_2d(&zeros2, 16, 16, &FrangiParams::default()).unwrap();
    assert!(fr_zero.vesselness.iter().all(|&v| v == 0.0));

    let fr_dirty = frangi_vesselness_3d(&dirty3, 8, 8, 8, &FrangiParams::default()).unwrap();
    assert!(fr_dirty
        .vesselness
        .iter()
        .all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
    assert!(fr_dirty
        .best_scale
        .iter()
        .all(|&v| v.is_finite() && v >= 0.0));

    // Invalid parameters must cleanly return Err
    assert!(generate_gaussian_psf_2d(0, 5, 1.0, 1.0).is_err());
    assert!(generate_gaussian_psf_2d(5, 5, -1.0, 1.0).is_err());
    assert!(
        richardson_lucy_2d(&zeros2, 16, 16, &[0.0; 25], 5, 5, &DeconvParams::default()).is_err()
    );
    assert!(frangi_vesselness_2d(
        &zeros2,
        16,
        16,
        &FrangiParams {
            sigmas: vec![],
            ..FrangiParams::default()
        }
    )
    .is_err());
    assert!(segment_and_measure_3d(
        &dirty3,
        8,
        8,
        8,
        &Objects3dParams {
            voxel_size_um: [0.0, 1.0, 1.0],
            ..Objects3dParams::default()
        }
    )
    .is_err());
}

#[test]
fn bit_exact_native_wasm_parity_golden_digests() {
    // Integer-exact synthetic 16x16x12 volume (identical IEEE-754 bits in Rust & JS)
    let (w, h, d) = (16usize, 16usize, 12usize);
    let mut vol = vec![0.0_f64; w * h * d];
    for z in 0..d {
        for y in 0..h {
            for x in 0..w {
                let dx1 = (x as isize) - 5;
                let dy1 = (y as isize) - 8;
                let dz1 = (z as isize) - 6;
                let dx2 = (x as isize) - 11;
                let dy2 = (y as isize) - 8;
                let dz2 = (z as isize) - 6;
                let idx = (z * h + y) * w + x;
                // Two touching balls + a thin Z-tube at (x=8, y=3)
                if dx1 * dx1 + dy1 * dy1 + dz1 * dz1 <= 12
                    || dx2 * dx2 + dy2 * dy2 + dz2 * dz2 <= 12
                {
                    vol[idx] = 500.0;
                } else if (x as isize - 8).pow(2) + (y as isize - 3).pow(2) <= 2 {
                    vol[idx] = 400.0;
                } else {
                    vol[idx] = 10.0;
                }
            }
        }
    }

    let deconv = deconvolve_with_psf_spec(
        &vol,
        w,
        h,
        d,
        &PsfSpec::GibsonLanni3d(GibsonLanniPsfParams {
            size_x: 7,
            size_y: 7,
            size_z: 7,
            na: 1.2,
            wavelength_nm: 520.0,
            ni: 1.518,
            ni0: 1.518,
            ns: 1.33,
            particle_depth_um: 5.0,
            dx_um: 0.1,
            dy_um: 0.1,
            dz_um: 0.25,
            num_pupil_samples: 32,
            ..GibsonLanniPsfParams::default()
        }),
        &DeconvParams {
            iterations: 6,
            tv_lambda: 0.005,
            ..DeconvParams::default()
        },
    )
    .unwrap();
    let mut deconv_bytes = Vec::with_capacity(deconv.restored.len() * 8);
    for &v in &deconv.restored {
        deconv_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let deconv_sha = hash_bytes_sha256(&deconv_bytes);

    let seg = segment_and_measure_3d(
        &vol,
        w,
        h,
        d,
        &Objects3dParams {
            voxel_size_um: [0.5, 0.5, 1.0],
            h_maxima_h_um: 0.6,
            min_voxel_count: 10,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    let mut lbl_bytes = Vec::with_capacity(seg.labels.len() * 4);
    for &l in &seg.labels {
        lbl_bytes.extend_from_slice(&l.to_le_bytes());
    }
    let seg_sha = hash_bytes_sha256(&lbl_bytes);

    let fr = frangi_vesselness_3d(
        &vol,
        w,
        h,
        d,
        &FrangiParams {
            sigmas: vec![1.0, 2.0],
            voxel_size_um: [1.0, 1.0, 1.0],
            ..FrangiParams::default()
        },
    )
    .unwrap();
    let mut fr_bytes = Vec::with_capacity(fr.vesselness.len() * 4);
    for &v in &fr.vesselness {
        fr_bytes.extend_from_slice(&v.to_le_bytes());
    }
    let fr_sha = hash_bytes_sha256(&fr_bytes);

    assert_eq!(
        deconv_sha,
        "6e2367233aec5e0b12b21d5484853044a5464b4f97fc7c414fc51a83d3d585a2"
    );
    assert_eq!(
        seg_sha,
        "971dd7f2f9652a2cd9246d3c93578b370648348e5a9c2946a0a23c974765f8cd"
    );
    assert_eq!(
        fr_sha,
        "e30eada47ce3cdf649dcb3c8505a3ae9c4414f5060435d026495d08870381c83"
    );
}

#[test]
fn objects3d_fast_threshold_matches_microscopy_auto_threshold_bit_exact() {
    let (w, h, d) = (12usize, 12usize, 8usize);
    let n = w * h * d;

    // 1. u16 integer intensities with extreme hot pixel & NaNs
    let mut u16_vol = vec![20.0_f64; n];
    for (i, slot) in u16_vol.iter_mut().enumerate() {
        if i % 7 == 0 {
            *slot = 420.0 + ((i % 13) as f64) * 15.0;
        } else if i % 11 == 0 {
            *slot = 35.0;
        }
    }
    u16_vol[3] = 65_535.0;
    u16_vol[19] = f64::NAN;

    // 2. General negative/fractional f64 volume with extreme outlier & NaNs
    let mut f64_vol = vec![-12.5_f64; n];
    for (i, slot) in f64_vol.iter_mut().enumerate() {
        if i % 5 == 0 {
            *slot = 18.25 + ((i % 9) as f64) * 1.375;
        } else if i % 3 == 0 {
            *slot = -3.125;
        }
    }
    f64_vol[7] = 999_999.5;
    f64_vol[29] = f64::NAN;

    for vol in [&u16_vol, &f64_vol] {
        for method in [
            ThresholdMethod::Otsu,
            ThresholdMethod::Yen,
            ThresholdMethod::Triangle,
            ThresholdMethod::Li,
        ] {
            let expected = auto_threshold(vol, method).unwrap();
            let seg = segment_and_measure_3d(
                vol,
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
                seg.threshold_used.to_bits(),
                expected.to_bits(),
                "threshold mismatch for method {method:?}: got {} vs expected {}",
                seg.threshold_used,
                expected
            );
        }
    }
}

#[test]
fn objects3d_border_interlocked_and_sparse_label_invariants() {
    // Interlocked C-shaped component wrapping around an isolated sphere + a border-touching block
    let (w, h, d) = (24usize, 24usize, 18usize);
    let mut vol = vec![5.0_f64; w * h * d];
    let idx3 = |x: usize, y: usize, z: usize| (z * h + y) * w + x;

    // Component 1: C-shape in x in [2..16], y in [2..16], z in [3..14] wrapping around (9, 9, 8)
    for z in 4..13 {
        for y in 3..16 {
            for x in 3..16 {
                let on_top = y <= 5;
                let on_bot = y >= 13;
                let on_left = x <= 5;
                if on_top || on_bot || on_left {
                    vol[idx3(x, y, z)] = 600.0;
                }
            }
        }
    }
    // Component 2: isolated sphere nestled strictly inside Component 1's bbox at (11, 9, 8), R=2.5
    for z in 5..12 {
        for y in 6..13 {
            for x in 8..15 {
                let d2 = ((x as f64) - 11.0).powi(2)
                    + ((y as f64) - 9.0).powi(2)
                    + ((z as f64) - 8.5).powi(2);
                if d2 <= 2.4 * 2.4 {
                    vol[idx3(x, y, z)] = 700.0;
                }
            }
        }
    }
    // Component 3: corner block touching x=w-1, y=h-1, z=d-1 borders
    for z in 13..d {
        for y in 18..h {
            for x in 18..w {
                vol[idx3(x, y, z)] = 650.0;
            }
        }
    }

    for conn in [Connectivity3d::Six, Connectivity3d::TwentySix] {
        for fb in [true, false] {
            let params = Objects3dParams {
                voxel_size_um: [0.5, 0.5, 0.8],
                h_maxima_h_um: 0.6,
                edt_smooth_sigma_vox: 0.75,
                connectivity: conn,
                min_voxel_count: 8,
                fallback_unseeded_components: fb,
                ..Objects3dParams::default()
            };
            let seg = segment_and_measure_3d(&vol, w, h, d, &params).unwrap();
            assert!(seg.object_count >= 2);
            assert_eq!(seg.objects.len(), seg.object_count as usize);

            // Verify hash_u32_labels_sha256 matches manual little-endian byte hash
            let mut raw = Vec::with_capacity(seg.labels.len() * 4);
            for &l in &seg.labels {
                raw.extend_from_slice(&l.to_le_bytes());
            }
            assert_eq!(hash_u32_labels_sha256(&seg.labels), hash_bytes_sha256(&raw));

            // Verify measure_objects_3d public API matches internal bbox measurement bit-exact
            let remeas =
                measure_objects_3d(&seg.labels, Some(&vol), w, h, d, params.voxel_size_um).unwrap();
            assert_eq!(seg.objects, remeas);
        }
    }

    // Verify public h_maxima_3d and morphological_reconstruction_dilation_3d on negative volume
    let neg_vol: Vec<f64> = vol.iter().map(|&v| v - 500.0).collect();
    let hm_pos = h_maxima_3d(&vol, w, h, d, 50.0).unwrap();
    let hm_neg = h_maxima_3d(&neg_vol, w, h, d, 50.0).unwrap();
    assert_eq!(hm_pos, hm_neg);
    let rec = morphological_reconstruction_dilation_3d(
        &vol.iter().map(|&v| v - 50.0).collect::<Vec<_>>(),
        &vol,
        w,
        h,
        d,
    )
    .unwrap();
    assert_eq!(rec.len(), vol.len());

    // Verify sparse >1_000_000 label_id fallback in measure_objects_3d
    let mut sparse_lbl = vec![0u32; 8 * 8 * 8];
    for z in 2..6 {
        for y in 2..6 {
            for x in 2..6 {
                sparse_lbl[(z * 8 + y) * 8 + x] = 2_000_007;
            }
        }
    }
    let m_sparse = measure_objects_3d(&sparse_lbl, None, 8, 8, 8, [1.0, 1.0, 1.0]).unwrap();
    assert_eq!(m_sparse.len(), 1);
    assert_eq!(m_sparse[0].label_id, 2_000_007);
    assert_eq!(m_sparse[0].voxel_count, 64);

    // Verify public watershed_3d matches expected 2-seed split
    let mask: Vec<bool> = sparse_lbl.iter().map(|&l| l > 0).collect();
    let edt = euclidean_distance_transform_3d(&mask, 8, 8, 8, [1.0, 1.0, 1.0]).unwrap();
    let neg_edt: Vec<f64> = edt.iter().map(|&v| -v).collect();
    let mut markers = vec![0u32; 8 * 8 * 8];
    markers[(3 * 8 + 3) * 8 + 2] = 1;
    markers[(3 * 8 + 3) * 8 + 5] = 2;
    let ws = watershed_3d(
        &neg_edt,
        &markers,
        &mask,
        8,
        8,
        8,
        Connectivity3d::TwentySix,
    )
    .unwrap();
    assert_eq!(ws[(3 * 8 + 3) * 8 + 2], 1);
    assert_eq!(ws[(3 * 8 + 3) * 8 + 5], 2);
}

#[test]
fn objects3d_bounds_presmooth_min_volume_and_six_connectivity_hardening() {
    let (w, h, d) = (16usize, 16usize, 12usize);
    let vol = vec![10.0_f64; w * h * d];

    // 1. Unbounded sigma (1e20 -> 2*usize::MAX+1 panic in older versions) and invalid params return Err
    for bad in [
        Objects3dParams {
            edt_smooth_sigma_vox: 1e20,
            ..Objects3dParams::default()
        },
        Objects3dParams {
            edt_smooth_sigma_vox: 128.5,
            ..Objects3dParams::default()
        },
        Objects3dParams {
            edt_smooth_sigma_vox: -0.1,
            ..Objects3dParams::default()
        },
        Objects3dParams {
            pre_smooth_sigma_vox: 129.0,
            ..Objects3dParams::default()
        },
        Objects3dParams {
            pre_smooth_sigma_vox: f64::NAN,
            ..Objects3dParams::default()
        },
        Objects3dParams {
            min_volume_um3: Some(-1.0),
            ..Objects3dParams::default()
        },
        Objects3dParams {
            min_volume_um3: Some(f64::INFINITY),
            ..Objects3dParams::default()
        },
    ] {
        assert!(
            segment_and_measure_3d(&vol, w, h, d, &bad).is_err(),
            "expected Err for invalid 3D params: {bad:?}"
        );
    }

    // 2. Backward-compatible JSON serde defaults for pre_smooth_sigma_vox and min_volume_um3
    let legacy_json = r#"{"voxel_size_um":[0.5,0.5,1.0],"min_voxel_count":10}"#;
    let parsed: Objects3dParams = serde_json::from_str(legacy_json).unwrap();
    assert_eq!(parsed.pre_smooth_sigma_vox, 0.0);
    assert_eq!(parsed.min_volume_um3, None);
    assert_eq!(parsed.min_voxel_count, 10);

    // 3. pre_smooth_sigma_vox + min_volume_um3 suppresses shot-noise specks while measuring raw intensity
    let (wc, hc, dc) = (32usize, 32usize, 18usize);
    let mut noisy = vec![100.0_f64; wc * hc * dc];
    let idx_c = |x: usize, y: usize, z: usize| (z * hc + y) * wc + x;
    // Two real 3D spheres (radius 4.5 vox -> ~380 voxels -> ~1.5 um^3 at [0.1, 0.1, 0.4])
    for z in 0..dc {
        for y in 0..hc {
            for x in 0..wc {
                let d1 = ((x as f64) - 10.0).powi(2)
                    + ((y as f64) - 16.0).powi(2)
                    + ((z as f64) - 9.0).powi(2);
                let d2 = ((x as f64) - 22.0).powi(2)
                    + ((y as f64) - 16.0).powi(2)
                    + ((z as f64) - 9.0).powi(2);
                if d1 <= 20.25 || d2 <= 20.25 {
                    noisy[idx_c(x, y, z)] = 320.0;
                } else if (x * 7 + y * 13 + z * 17) % 19 == 0 {
                    // Isolated shot-noise spikes above Otsu
                    noisy[idx_c(x, y, z)] = 260.0;
                }
            }
        }
    }
    // Also plant a small 2x2x2 (8 vox = 0.032 um^3) debris speck
    for z in 1..3 {
        for y in 1..3 {
            for x in 1..3 {
                noisy[idx_c(x, y, z)] = 310.0;
            }
        }
    }
    let clean = segment_and_measure_3d(
        &noisy,
        wc,
        hc,
        dc,
        &Objects3dParams {
            voxel_size_um: [0.1, 0.1, 0.4],
            pre_smooth_sigma_vox: 1.0,
            min_volume_um3: Some(0.4),
            h_maxima_h_um: 0.25,
            edt_smooth_sigma_vox: 0.5,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        clean.object_count, 2,
        "pre_smooth + min_volume_um3 must recover exactly 2 spheres and drop specks"
    );
    for obj in &clean.objects {
        assert!(obj.volume_um3 >= 0.4);
        assert!(
            obj.mean_intensity > 280.0,
            "object intensity must be measured on raw unsmoothed volume (got {})",
            obj.mean_intensity
        );
    }

    // 4. Connectivity3d::Six fast-path AND general-path never merge diagonally adjacent 6-disconnected blocks
    let (ws, hs, ds) = (14usize, 14usize, 14usize);
    let idx_s = |x: usize, y: usize, z: usize| (z * hs + y) * ws + x;
    let mut diag_vol = vec![0.0_f64; ws * hs * ds];
    // Block A: [2..6, 2..6, 2..6], Block B: [6..10, 6..10, 2..6] -> touch ONLY diagonally along x=5..6, y=5..6!
    for z in 2..6 {
        for y in 2..6 {
            for x in 2..6 {
                diag_vol[idx_s(x, y, z)] = 500.0;
            }
        }
        for y in 6..10 {
            for x in 6..10 {
                diag_vol[idx_s(x, y, z)] = 500.0;
            }
        }
    }
    // Fast path (h_maxima_h_um = 10.0 > max_edt)
    let six_fast = segment_and_measure_3d(
        &diag_vol,
        ws,
        hs,
        ds,
        &Objects3dParams {
            connectivity: Connectivity3d::Six,
            h_maxima_h_um: 10.0,
            edt_smooth_sigma_vox: 0.0,
            min_voxel_count: 8,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    // General path (h_maxima_h_um = 0.25 < max_edt, seeds inside both blocks)
    let six_gen = segment_and_measure_3d(
        &diag_vol,
        ws,
        hs,
        ds,
        &Objects3dParams {
            connectivity: Connectivity3d::Six,
            h_maxima_h_um: 0.25,
            edt_smooth_sigma_vox: 0.0,
            min_voxel_count: 8,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    let twentysix = segment_and_measure_3d(
        &diag_vol,
        ws,
        hs,
        ds,
        &Objects3dParams {
            connectivity: Connectivity3d::TwentySix,
            h_maxima_h_um: 10.0,
            edt_smooth_sigma_vox: 0.0,
            min_voxel_count: 8,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(
        six_fast.object_count, 2,
        "Six fast path must keep diagonal blocks separate"
    );
    assert_eq!(
        six_gen.object_count, 2,
        "Six general path must keep diagonal blocks separate"
    );
    assert_eq!(
        six_fast.labels, six_gen.labels,
        "Six fast vs general path must match identically"
    );
    assert_eq!(
        twentysix.object_count, 1,
        "TwentySix must connect diagonally touching blocks"
    );

    // 5. Border-edge / corner plateau shell-NaN parity between local component H-maxima and full h_maxima_3d
    // Uniform foreground cube touching x=0, y=0, z=0 corner with flat EDT on corner edge:
    // out-of-volume corner/edge shell voxels must be NaN (never leaking 0.0 background into edge checks).
    let (wb, hb, db) = (10usize, 10usize, 10usize);
    let idx_b = |x: usize, y: usize, z: usize| (z * hb + y) * wb + x;
    let mut corner_vol = vec![0.0_f64; wb * hb * db];
    for z in 0..5 {
        for y in 0..5 {
            for x in 0..5 {
                corner_vol[idx_b(x, y, z)] = 500.0;
            }
        }
    }
    let seg_corner = segment_and_measure_3d(
        &corner_vol,
        wb,
        hb,
        db,
        &Objects3dParams {
            voxel_size_um: [1.0, 1.0, 1.0],
            h_maxima_h_um: 0.5,
            edt_smooth_sigma_vox: 0.0,
            fallback_unseeded_components: false,
            min_voxel_count: 8,
            ..Objects3dParams::default()
        },
    )
    .unwrap();
    let mask_b: Vec<bool> = corner_vol
        .iter()
        .map(|&v| v > seg_corner.threshold_used)
        .collect();
    let full_edt = euclidean_distance_transform_3d(&mask_b, wb, hb, db, [1.0, 1.0, 1.0]).unwrap();
    let full_hmax = h_maxima_3d(&full_edt, wb, hb, db, 0.5).unwrap();
    let full_has_seed = full_hmax.iter().any(|&b| b);
    assert_eq!(
        seg_corner.object_count > 0,
        full_has_seed,
        "local component border-corner H-maxima must match full-volume h_maxima_3d"
    );
}
