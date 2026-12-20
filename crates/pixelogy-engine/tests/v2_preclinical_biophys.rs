use pixelogy_engine::biophysics::{
    analyze_flim_phasor, analyze_smlm_dbscan, compute_smlm_frc, fit_flim_decay, FlimDecayModelKind,
    FlimDecayParams, FlimDecayWeighting, FlimPhasorParams, SmlmDbscanParams, SmlmFrcParams,
    SmlmLocalization, FRC_THRESHOLD_ONE_SEVENTH,
};
use pixelogy_engine::math::{
    det_cos, det_exp, det_fabs, det_hypot, det_round, det_sin, det_sqrt, deterministic_rng,
    next_f64_unit, next_normal_f64, next_poisson_u64, PI, TAU,
};
use pixelogy_engine::preclinical::{
    analyze_3d_tumor_volume, analyze_ivis_flux, analyze_micro_ct_bone, BinningReadoutMode,
    BmdPhantomPoint, IvisEmissionGeometry, IvisFluxParams, IvisInputCalibration, IvisRoiGeometry,
    IvisRoiSpec, MicroCtBoneParams, TumorVolume3dParams, RUO_NOTICE,
};

fn quant1024(v: f64) -> f64 {
    det_round(v * 1024.0) / 1024.0
}

// ---------------------------------------------------------------------------
// 1. IVIS Bioluminescence / Fluorescence Radiance & Photon Flux (RUO)
// ---------------------------------------------------------------------------

#[test]
fn ivis_flux_direct_radiance_raw_calibration_and_binning_invariance() {
    let w = 64usize;
    let h = 64usize;
    let fov_cm = 12.8_f64; // exact 0.2 cm / px => 0.04 cm^2 / px
    let px_area = (fov_cm / (w as f64)) * (fov_cm / (h as f64));
    let bg_rad = 1.0e4_f64;
    let tumor_a_rad = 2.5e6_f64;
    let tumor_b_rad = 6.0e5_f64;

    let mut rad_img = vec![bg_rad; w * h];
    // Circular lesion centered at (20, 20), r = 6
    let mut circle_px = 0u64;
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f64) - 20.0;
            let dy = (y as f64) - 20.0;
            if dx * dx + dy * dy <= 36.0 {
                rad_img[y * w + x] = tumor_a_rad;
                circle_px += 1;
            }
        }
    }
    // Diamond/square polygon lesion [40..50] x [34..44]
    let poly_verts = vec![[39.5, 33.5], [50.5, 33.5], [50.5, 44.5], [39.5, 44.5]];
    let mut poly_px = 0u64;
    for y in 34..=44 {
        for x in 40..=50 {
            rad_img[y * w + x] = tumor_b_rad;
            poly_px += 1;
        }
    }

    let rois = vec![
        IvisRoiSpec {
            id: "bg".into(),
            label: "Background".into(),
            group: None,
            is_background: true,
            geometry: IvisRoiGeometry::Rect {
                x: 2.0,
                y: 50.0,
                width: 10.0,
                height: 10.0,
            },
        },
        IvisRoiSpec {
            id: "mouse_1".into(),
            label: "Vehicle_M1".into(),
            group: Some("Vehicle".into()),
            is_background: false,
            geometry: IvisRoiGeometry::Circle {
                cx: 20.0,
                cy: 20.0,
                radius_px: 6.0,
            },
        },
        IvisRoiSpec {
            id: "mouse_2".into(),
            label: "Treated_M1".into(),
            group: Some("Treated".into()),
            is_background: false,
            geometry: IvisRoiGeometry::Polygon {
                vertices: poly_verts,
            },
        },
    ];

    let direct_params = IvisFluxParams {
        fov_cm,
        calibration: IvisInputCalibration::DirectRadiance,
        emission_geometry: IvisEmissionGeometry::Isotropic4Pi,
        rois: rois.clone(),
        ..IvisFluxParams::default()
    };
    let rep = analyze_ivis_flux(&rad_img, w, h, &direct_params).unwrap();

    assert_eq!(rep.ruo_notice, RUO_NOTICE);
    assert_eq!(rep.background_pixel_count, 100);
    assert!(det_fabs(rep.background_radiance - bg_rad) / bg_rad < 1e-12);

    let m1 = &rep.rois[1];
    assert_eq!(m1.pixel_count, circle_px);
    let expected_area_1 = (circle_px as f64) * px_area;
    let expected_flux_1 = tumor_a_rad * expected_area_1 * 4.0 * PI;
    let expected_net_flux_1 = (tumor_a_rad - bg_rad) * expected_area_1 * 4.0 * PI;
    assert!(det_fabs(m1.average_radiance - tumor_a_rad) / tumor_a_rad < 1e-12);
    assert!(det_fabs(m1.max_radiance - tumor_a_rad) / tumor_a_rad < 1e-12);
    assert!(det_fabs(m1.total_flux_p_s - expected_flux_1) / expected_flux_1 < 1e-12);
    assert!(det_fabs(m1.net_total_flux_p_s - expected_net_flux_1) / expected_net_flux_1 < 1e-12);
    assert!(det_fabs(m1.sbr - (tumor_a_rad / bg_rad)) < 1e-9);

    let m2 = &rep.rois[2];
    assert_eq!(m2.pixel_count, poly_px);
    let expected_flux_2 = tumor_b_rad * (poly_px as f64) * px_area * 4.0 * PI;
    assert!(det_fabs(m2.total_flux_p_s - expected_flux_2) / expected_flux_2 < 1e-12);
    assert_eq!(rep.cohort_groups.len(), 2);
    assert_eq!(rep.sigcurve_table.columns.len(), 2);
    assert_eq!(rep.sigcurve_table.kind, "column");

    // Raw CCD counts calibration recovery (< 0.001% err) + 2x2 binning invariance
    let exposure_s = 15.0;
    let f_stop = 2.0;
    let efficiency = 0.35;
    let dark_offset = 120.0;
    let omega_lens = PI / (4.0 * f_stop * f_stop);
    let raw_counts: Vec<f64> = rad_img
        .iter()
        .map(|&l| dark_offset + l * exposure_s * px_area * omega_lens * efficiency)
        .collect();

    let raw_params = IvisFluxParams {
        fov_cm,
        calibration: IvisInputCalibration::RawCounts {
            exposure_s,
            binning: 1,
            f_stop,
            efficiency,
            dark_offset_counts: dark_offset,
            binning_mode: BinningReadoutMode::Sum,
        },
        rois,
        ..IvisFluxParams::default()
    };
    let raw_rep = analyze_ivis_flux(&raw_counts, w, h, &raw_params).unwrap();
    assert_eq!(raw_rep.ruo_notice, RUO_NOTICE);
    assert!(det_fabs(raw_rep.rois[1].total_flux_p_s - expected_flux_1) / expected_flux_1 < 1e-10);
    assert!(det_fabs(raw_rep.rois[1].average_radiance - tumor_a_rad) / tumor_a_rad < 1e-10);

    // 2x2 hardware-summed binning on a uniform field recovers exact identical radiance & total flux
    let w2 = w / 2;
    let h2 = h / 2;
    let uniform_l = 1.8e6_f64;
    let c_unbinned = dark_offset + uniform_l * exposure_s * px_area * omega_lens * efficiency;
    let c_binned_sum = dark_offset + 4.0 * (c_unbinned - dark_offset); // 2x2 summed net counts + single readout dark
    let c_binned_avg = c_unbinned; // 2x2 averaged counts
    let bin_roi = vec![IvisRoiSpec {
        id: "full".into(),
        label: "Full".into(),
        group: None,
        is_background: false,
        geometry: IvisRoiGeometry::Rect {
            x: 0.0,
            y: 0.0,
            width: w2 as f64,
            height: h2 as f64,
        },
    }];
    let rep_sum = analyze_ivis_flux(
        &vec![c_binned_sum; w2 * h2],
        w2,
        h2,
        &IvisFluxParams {
            fov_cm,
            calibration: IvisInputCalibration::RawCounts {
                exposure_s,
                binning: 2,
                f_stop,
                efficiency,
                dark_offset_counts: dark_offset,
                binning_mode: BinningReadoutMode::Sum,
            },
            rois: bin_roi.clone(),
            ..IvisFluxParams::default()
        },
    )
    .unwrap();
    let rep_avg = analyze_ivis_flux(
        &vec![c_binned_avg; w2 * h2],
        w2,
        h2,
        &IvisFluxParams {
            fov_cm,
            calibration: IvisInputCalibration::RawCounts {
                exposure_s,
                binning: 2,
                f_stop,
                efficiency,
                dark_offset_counts: dark_offset,
                binning_mode: BinningReadoutMode::Average,
            },
            rois: bin_roi,
            ..IvisFluxParams::default()
        },
    )
    .unwrap();
    assert!(det_fabs(rep_sum.rois[0].average_radiance - uniform_l) / uniform_l < 1e-12);
    assert!(det_fabs(rep_avg.rois[0].average_radiance - uniform_l) / uniform_l < 1e-12);
    assert!(
        det_fabs(rep_sum.rois[0].total_flux_p_s - rep_avg.rois[0].total_flux_p_s)
            / rep_sum.rois[0].total_flux_p_s
            < 1e-12
    );
}

// ---------------------------------------------------------------------------
// 2. Micro-CT 3D Bone Morphometry (Periodic Slab & Rod Phantoms, RUO)
// ---------------------------------------------------------------------------

#[test]
fn micro_ct_bone_periodic_slab_and_rod_phantoms_with_bmd() {
    // Periodic Slab Phantom: 48x48x48 at 10 um isotropic spacing
    // 3 bone slabs of thickness 8 vox (80 um): z in [4..12), [20..28), [36..44)
    // Marrow gaps of thickness 8 vox (80 um): [0..4), [12..20), [28..36), [44..48)
    let w = 48usize;
    let h = 48usize;
    let d = 48usize;
    let mut vol = vec![0.0_f64; w * h * d];
    let bone_hu = 1000.0;
    let marrow_hu = 0.0;
    for z in 0..d {
        let is_bone = (4..12).contains(&z) || (20..28).contains(&z) || (36..44).contains(&z);
        let hu = if is_bone { bone_hu } else { marrow_hu };
        let zb = z * w * h;
        for xy in 0..(w * h) {
            vol[zb + xy] = hu;
        }
    }

    // Dual-phantom linear HU -> mg HA/cm3 calibration: (0 HU -> 0, 1200 HU -> 600) => slope = 0.5
    let params = MicroCtBoneParams {
        voxel_size_um: [10.0, 10.0, 10.0],
        manual_hu_threshold: None, // Otsu auto-threshold!
        exclude_voi_boundary_from_surface: true,
        bmd_phantom_points: vec![
            BmdPhantomPoint {
                hu: 0.0,
                density_mg_ha_cm3: 0.0,
            },
            BmdPhantomPoint {
                hu: 1200.0,
                density_mg_ha_cm3: 600.0,
            },
        ],
        ..MicroCtBoneParams::default()
    };

    let rep = analyze_micro_ct_bone(&vol, None, w, h, d, &params).unwrap();
    assert_eq!(rep.ruo_notice, RUO_NOTICE);

    // Exact analytical values:
    // BV/TV = 50.0%, Tb.Th = 80 um, Tb.Sp = 80 um, Tb.N = 1000 / 160 = 6.25 mm^-1
    // Note: For an axis-aligned (0,0,1) plane, the 13-direction Crofton directional factor
    // 2 * sum(w_k * |u_k . n|) is analytically 0.9266 (~-7.3% directional anisotropy; isotropic
    // rods/spheres below verify < 3% error against analytical BS/BV).
    // BMD = 0.5 * 500 HU = 250.0 mg HA/cm3, TMD = 0.5 * 1000 HU = 500.0 mg HA/cm3
    let bv_tv_err = det_fabs(rep.bv_tv_pct - 50.0) / 50.0;
    let tb_th_err = det_fabs(rep.tb_th_um - 80.0) / 80.0;
    let tb_sp_err = det_fabs(rep.tb_sp_um - 80.0) / 80.0;
    let tb_n_err = det_fabs(rep.tb_n_per_mm - 6.25) / 6.25;
    let bs_bv_err = det_fabs(rep.bs_bv_per_mm - 25.0) / 25.0;

    assert!(
        bv_tv_err < 0.01,
        "BV/TV err {bv_tv_err} (got {})",
        rep.bv_tv_pct
    );
    assert!(
        tb_th_err < 0.05,
        "Tb.Th err {tb_th_err} (got {})",
        rep.tb_th_um
    );
    assert!(
        tb_sp_err < 0.05,
        "Tb.Sp err {tb_sp_err} (got {})",
        rep.tb_sp_um
    );
    assert!(
        tb_n_err < 0.05,
        "Tb.N err {tb_n_err} (got {})",
        rep.tb_n_per_mm
    );
    assert!(
        bs_bv_err < 0.10,
        "Slab BS/BV err {bs_bv_err} (got {})",
        rep.bs_bv_per_mm
    );

    let bmd = rep.bmd_mg_ha_cm3.expect("BMD calibrated");
    let tmd = rep.tmd_mg_ha_cm3.expect("TMD calibrated");
    assert!(det_fabs(bmd - 250.0) < 1e-9, "BMD expected 250, got {bmd}");
    assert!(det_fabs(tmd - 500.0) < 1e-9, "TMD expected 500, got {tmd}");
    assert!(det_fabs(rep.bmd_calibration_r2.unwrap() - 1.0) < 1e-12);

    // Anisotropic Rod Phantom inside a cropped sub-VOI mask (testing zero VOI-border thinning!)
    // Cylinder along Z of radius R = 60 um (diameter = 120 um) centered at (24, 24)
    // Voxel spacing: [10, 10, 20] um
    let rw = 48usize;
    let rh = 48usize;
    let rd = 24usize;
    let mut r_vol = vec![-100.0_f64; rw * rh * rd];
    let mut r_voi = vec![false; rw * rh * rd];
    let r_um = 60.0_f64;
    for z in 0..rd {
        for y in 0..rh {
            for x in 0..rw {
                let idx = (z * rh + y) * rw + x;
                // Sub-VOI: inner box [8..40) x [8..40) x [4..20)
                if (8..40).contains(&x) && (8..40).contains(&y) && (4..20).contains(&z) {
                    r_voi[idx] = true;
                }
                let dx_um = ((x as f64) - 24.0) * 10.0;
                let dy_um = ((y as f64) - 24.0) * 10.0;
                if dx_um * dx_um + dy_um * dy_um <= r_um * r_um {
                    r_vol[idx] = 900.0;
                }
            }
        }
    }
    let rod_rep = analyze_micro_ct_bone(
        &r_vol,
        Some(&r_voi),
        rw,
        rh,
        rd,
        &MicroCtBoneParams {
            voxel_size_um: [10.0, 10.0, 20.0],
            manual_hu_threshold: Some(400.0),
            ..MicroCtBoneParams::default()
        },
    )
    .unwrap();
    assert_eq!(rod_rep.ruo_notice, RUO_NOTICE);
    // Analytical rod diameter = 120 um; analytical BS/BV for cylinder = 4/D = 33.33 mm^-1
    let rod_th_err = det_fabs(rod_rep.tb_th_um - 120.0) / 120.0;
    let rod_bs_bv_err = det_fabs(rod_rep.bs_bv_per_mm - (4.0 / 0.120)) / (4.0 / 0.120);
    assert!(
        rod_th_err < 0.05,
        "Rod Tb.Th err {rod_th_err} (got {})",
        rod_rep.tb_th_um
    );
    assert!(
        rod_bs_bv_err < 0.05,
        "Rod BS/BV err {rod_bs_bv_err} (got {})",
        rod_rep.bs_bv_per_mm
    );
}

// ---------------------------------------------------------------------------
// 3. 3D DICOM / NIfTI Tumor Volume & RECIST 3D Quantification (RUO)
// ---------------------------------------------------------------------------

#[test]
fn tumor_3d_sphere_and_necrotic_oblique_ellipsoid_recovery() {
    // Part A: Anisotropic sphere R = 10 mm on [0.5, 0.5, 1.0] mm grid
    let w = 52usize;
    let h = 52usize;
    let d = 28usize;
    let spacing = [0.5, 0.5, 1.0];
    let cx = 26.0 * spacing[0];
    let cy = 26.0 * spacing[1];
    let cz = 14.0 * spacing[2];
    let r_mm = 10.0_f64;
    let r_nec_mm = 5.0_f64; // analytical core fraction = (5/10)^3 = 0.125

    let mut vol = vec![0.0_f64; w * h * d];
    let mut mask = vec![false; w * h * d];
    let mut exact_nec = 0u64;
    let mut exact_tot = 0u64;

    for z in 0..d {
        let pz = (z as f64) * spacing[2];
        for y in 0..h {
            let py = (y as f64) * spacing[1];
            for x in 0..w {
                let px = (x as f64) * spacing[0];
                let idx = (z * h + y) * w + x;
                let dist = det_sqrt((px - cx).powi(2) + (py - cy).powi(2) + (pz - cz).powi(2));
                if dist <= r_mm {
                    mask[idx] = true;
                    exact_tot += 1;
                    if dist <= r_nec_mm {
                        vol[idx] = 15.0; // necrotic hypoattenuating core
                        exact_nec += 1;
                    } else {
                        vol[idx] = 95.0; // viable enhancing rim
                    }
                }
            }
        }
    }

    let rep = analyze_3d_tumor_volume(
        &vol,
        &mask,
        w,
        h,
        d,
        &TumorVolume3dParams {
            voxel_size_mm: spacing,
            necrosis_threshold: Some(40.0),
            relative_necrosis_fraction: None,
        },
    )
    .unwrap();
    assert_eq!(rep.ruo_notice, RUO_NOTICE);

    let true_vol = (4.0 / 3.0) * PI * r_mm * r_mm * r_mm;
    let true_area = 4.0 * PI * r_mm * r_mm;
    let true_diam = 2.0 * r_mm;
    let vol_err = det_fabs(rep.volume_mm3 - true_vol) / true_vol;
    let area_err = det_fabs(rep.surface_area_mm2 - true_area) / true_area;
    let diam_err = det_fabs(rep.recist_3d_longest_diameter_mm - true_diam) / true_diam;

    assert!(
        vol_err < 0.02,
        "Tumor vol err {vol_err} (got {})",
        rep.volume_mm3
    );
    assert!(
        area_err < 0.02,
        "Tumor area err {area_err} (got {})",
        rep.surface_area_mm2
    );
    assert!(
        diam_err < 0.02,
        "RECIST 3D diam err {diam_err} (got {})",
        rep.recist_3d_longest_diameter_mm
    );
    assert!(
        det_fabs(rep.sphericity - 1.0) < 0.025,
        "Sphericity {}",
        rep.sphericity
    );
    assert_eq!(rep.max_intensity, 95.0);
    assert_eq!(rep.median_intensity, 95.0);
    let expected_nec_frac = (exact_nec as f64) / (exact_tot as f64);
    assert!(det_fabs(rep.necrosis_core_fraction - expected_nec_frac) < 1e-12);
    assert!(det_fabs(rep.necrosis_core_fraction - 0.125) < 0.015);

    // Part B: Oblique 3D ellipsoid (long axis tilted 35 deg out of axial plane)
    // Semi-axes (12, 6, 5) mm on 0.4 mm grid => RECIST 3D = 24.0 mm strictly > axial 2D diameter!
    let ew = 68usize;
    let eh = 68usize;
    let ed = 68usize;
    let esp = [0.4, 0.4, 0.4];
    let ecx = 34.0 * esp[0];
    let ecy = 34.0 * esp[1];
    let ecz = 34.0 * esp[2];
    let theta = 35.0 * PI / 180.0;
    let ct = det_cos(theta);
    let st = det_sin(theta);

    let mut evol = vec![50.0_f64; ew * eh * ed];
    let mut emask = vec![false; ew * eh * ed];
    for z in 0..ed {
        let dz = (z as f64) * esp[2] - ecz;
        for y in 0..eh {
            let dy = (y as f64) * esp[1] - ecy;
            for x in 0..ew {
                let dx = (x as f64) * esp[0] - ecx;
                let u = dx * ct + dz * st;
                let v = dy;
                let w_ax = -dx * st + dz * ct;
                if (u / 12.0).powi(2) + (v / 6.0).powi(2) + (w_ax / 5.0).powi(2) <= 1.0 {
                    let idx = (z * eh + y) * ew + x;
                    emask[idx] = true;
                    evol[idx] = 80.0;
                }
            }
        }
    }
    let erep = analyze_3d_tumor_volume(
        &evol,
        &emask,
        ew,
        eh,
        ed,
        &TumorVolume3dParams {
            voxel_size_mm: esp,
            ..TumorVolume3dParams::default()
        },
    )
    .unwrap();
    assert_eq!(erep.ruo_notice, RUO_NOTICE);
    let e_true_vol = (4.0 / 3.0) * PI * 12.0 * 6.0 * 5.0;
    assert!(det_fabs(erep.volume_mm3 - e_true_vol) / e_true_vol < 0.02);
    assert!(
        det_fabs(erep.recist_3d_longest_diameter_mm - 24.0) / 24.0 < 0.02,
        "Oblique RECIST 3D got {}",
        erep.recist_3d_longest_diameter_mm
    );
    assert!(erep.recist_3d_longest_diameter_mm > erep.recist_axial_longest_diameter_mm + 2.0);
}

// ---------------------------------------------------------------------------
// 4. FLIM Phasor Plot Analysis — Semicircle, IRF Calibration & Tie-Line
// ---------------------------------------------------------------------------

fn synthesize_periodic_exp_bins(
    time_bins: usize,
    period_ns: f64,
    tau_ns: f64,
    total_photons: f64,
) -> Vec<f64> {
    let dt = period_ns / (time_bins as f64);
    let mut raw = Vec::with_capacity(time_bins);
    let mut s = 0.0_f64;
    for k in 0..time_bins {
        let t_mid = ((k as f64) + 0.5) * dt;
        let v = det_exp(-t_mid / tau_ns);
        raw.push(v);
        s += v;
    }
    for v in &mut raw {
        *v *= total_photons / s;
    }
    raw
}

fn circular_convolve(a: &[f64], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let mut acc = 0.0;
        for j in 0..n {
            acc += a[(i + n - j) % n] * b[j];
        }
        out[i] = acc;
    }
    out
}

#[test]
fn flim_phasor_universal_semicircle_irf_calibration_and_two_component_unmixing() {
    let time_bins = 256usize;
    let freq_mhz = 80.0_f64;
    let period_ns = 1000.0 / freq_mhz;
    let omega = TAU * freq_mhz * 1e-3;

    // 1. Pure mono-exponential pixels at tau = 2.5 ns => exact on universal semicircle (< 1% tau err)
    let tau_true = 2.5_f64;
    let g_true = 1.0 / (1.0 + (omega * tau_true).powi(2));
    let s_true = (omega * tau_true) / (1.0 + (omega * tau_true).powi(2));
    let decay = synthesize_periodic_exp_bins(time_bins, period_ns, tau_true, 10_000.0);

    let w = 4usize;
    let h = 4usize;
    let mut stack = vec![0.0_f64; time_bins * w * h];
    for t in 0..time_bins {
        for p in 0..(w * h) {
            stack[t * w * h + p] = decay[t];
        }
    }

    let rep = analyze_flim_phasor(
        &stack,
        time_bins,
        w,
        h,
        None,
        &FlimPhasorParams {
            freq_mhz,
            ..FlimPhasorParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.valid_pixel_count, w * h);
    assert!(
        det_fabs(rep.mean_g - g_true) < 1e-3,
        "g={} vs {}",
        rep.mean_g,
        g_true
    );
    assert!(
        det_fabs(rep.mean_s - s_true) < 1e-3,
        "s={} vs {}",
        rep.mean_s,
        s_true
    );
    assert!(rep.mean_semicircle_distance < 1e-3);
    assert!(det_fabs(rep.mean_tau_phi_ns - tau_true) / tau_true < 0.01);
    assert!(det_fabs(rep.mean_tau_m_ns - tau_true) / tau_true < 0.01);
    assert!(det_fabs(rep.fraction_on_semicircle - 1.0) < 1e-12);

    // 2. Shifted Gaussian IRF + Fluorescein reference dye (tau_ref = 4.0 ns) calibration
    let dt = period_ns / (time_bins as f64);
    let mut irf = vec![0.0_f64; time_bins];
    let mut irf_sum = 0.0;
    for (k, slot) in irf.iter_mut().enumerate() {
        let t = ((k as f64) + 0.5) * dt;
        // IRF centered at t = 2.1 ns with sigma = 0.25 ns
        let d = t - 2.1;
        let v = det_exp(-0.5 * (d / 0.25).powi(2));
        *slot = v;
        irf_sum += v;
    }
    for v in &mut irf {
        *v /= irf_sum;
    }

    let ref_tau = 4.0_f64;
    let ref_clean = synthesize_periodic_exp_bins(time_bins, period_ns, ref_tau, 20_000.0);
    let ref_conv = circular_convolve(&ref_clean, &irf);
    let sample_clean = synthesize_periodic_exp_bins(time_bins, period_ns, 1.8, 15_000.0);
    let sample_conv = circular_convolve(&sample_clean, &irf);

    let mut stack_irf = vec![0.0_f64; time_bins * 4];
    for t in 0..time_bins {
        for p in 0..4 {
            stack_irf[t * 4 + p] = sample_conv[t];
        }
    }
    let cal_rep = analyze_flim_phasor(
        &stack_irf,
        time_bins,
        2,
        2,
        Some(&ref_conv),
        &FlimPhasorParams {
            freq_mhz,
            reference_tau_ns: ref_tau,
            ..FlimPhasorParams::default()
        },
    )
    .unwrap();
    assert!(cal_rep.irf_calibrated);
    assert!(
        det_fabs(cal_rep.mean_tau_phi_ns - 1.8) / 1.8 < 0.01,
        "IRF-cal tau_phi={}",
        cal_rep.mean_tau_phi_ns
    );
    assert!(
        det_fabs(cal_rep.mean_tau_m_ns - 1.8) / 1.8 < 0.01,
        "IRF-cal tau_m={}",
        cal_rep.mean_tau_m_ns
    );
    assert!(cal_rep.mean_semicircle_distance < 2e-3);

    // 3. 2-Component Tie-Line Linear Unmixing (tau1 = 0.5 ns, tau2 = 3.5 ns, f1 = 0.35, f2 = 0.65)
    let tau1 = 0.5_f64;
    let tau2 = 3.5_f64;
    let f1_true = 0.35_f64;
    let f2_true = 1.0 - f1_true;
    let d1 = synthesize_periodic_exp_bins(time_bins, period_ns, tau1, 10_000.0 * f1_true);
    let d2 = synthesize_periodic_exp_bins(time_bins, period_ns, tau2, 10_000.0 * f2_true);
    let mut mix_stack = vec![0.0_f64; time_bins * 4];
    for t in 0..time_bins {
        let val = d1[t] + d2[t];
        for p in 0..4 {
            mix_stack[t * 4 + p] = val;
        }
    }
    let mix_rep = analyze_flim_phasor(
        &mix_stack,
        time_bins,
        2,
        2,
        None,
        &FlimPhasorParams {
            freq_mhz,
            two_component_tau_ns: Some([tau1, tau2]),
            ..FlimPhasorParams::default()
        },
    )
    .unwrap();
    let tc = mix_rep
        .two_component
        .as_ref()
        .expect("two_component unmixing");
    assert!(
        det_fabs(tc.mean_component1_fraction - f1_true) < 0.02,
        "f1={} vs {}",
        tc.mean_component1_fraction,
        f1_true
    );
    assert!(tc.mean_tie_line_distance < 5e-3);
    let expected_alpha1 = (f1_true / tau1) / (f1_true / tau1 + f2_true / tau2);
    assert!(det_fabs(tc.mean_component1_molar_fraction - expected_alpha1) < 0.02);
    // Multi-exponential mixture sits strictly inside the universal semicircle!
    assert!(mix_rep.fraction_inside_semicircle > 0.99);
}

// ---------------------------------------------------------------------------
// 5. FLIM TCSPC Single & Bi-Exponential Decay Fitting
// ---------------------------------------------------------------------------

#[test]
fn flim_decay_single_and_bi_exponential_recovery_with_aicc() {
    let n = 200usize;
    let dt = 0.06_f64; // 0..12 ns
    let time_ns: Vec<f64> = (0..n).map(|i| (i as f64) * dt).collect();
    let mut rng = deterministic_rng(20260410);

    // 1. Single-exponential with Poisson shot noise
    let a_true = 15_000.0;
    let tau_true = 2.4_f64;
    let bg_true = 45.0;
    let counts_1: Vec<f64> = time_ns
        .iter()
        .map(|&t| {
            let mu = a_true * det_exp(-t / tau_true) + bg_true;
            next_poisson_u64(&mut rng, mu) as f64
        })
        .collect();

    let rep1 = fit_flim_decay(&time_ns, &counts_1, &FlimDecayParams::default()).unwrap();
    assert_eq!(rep1.preferred_model, FlimDecayModelKind::SingleExponential);
    assert!(
        det_fabs(rep1.single_exp.tau_ns - tau_true) / tau_true < 0.02,
        "single tau={} vs {}",
        rep1.single_exp.tau_ns,
        tau_true
    );
    assert!(det_fabs(rep1.tau_amp_ns - tau_true) / tau_true < 0.02);
    assert!(det_fabs(rep1.tau_int_ns - tau_true) / tau_true < 0.02);
    assert!(
        rep1.reduced_chi2 > 0.5 && rep1.reduced_chi2 < 1.6,
        "Poisson reduced chi2 = {}",
        rep1.reduced_chi2
    );
    assert!(rep1.r_squared > 0.999);

    // 2. Bi-exponential with Poisson shot noise: A1=12000, tau1=0.65 ns, A2=8000, tau2=3.4 ns, B=30
    let a1_true = 12_000.0;
    let tau1_true = 0.65;
    let a2_true = 8_000.0;
    let tau2_true = 3.40;
    let bg2_true = 30.0;
    let true_tau_amp = (a1_true * tau1_true + a2_true * tau2_true) / (a1_true + a2_true);
    let true_tau_int = (a1_true * tau1_true * tau1_true + a2_true * tau2_true * tau2_true)
        / (a1_true * tau1_true + a2_true * tau2_true);

    let counts_2: Vec<f64> = time_ns
        .iter()
        .map(|&t| {
            let mu =
                a1_true * det_exp(-t / tau1_true) + a2_true * det_exp(-t / tau2_true) + bg2_true;
            next_poisson_u64(&mut rng, mu) as f64
        })
        .collect();

    let rep2 = fit_flim_decay(&time_ns, &counts_2, &FlimDecayParams::default()).unwrap();
    assert_eq!(rep2.preferred_model, FlimDecayModelKind::BiExponential);
    assert!(rep2.delta_aicc > 20.0, "delta_aicc={}", rep2.delta_aicc);
    assert!(
        det_fabs(rep2.bi_exp.tau1_ns - tau1_true) / tau1_true < 0.02,
        "tau1={} vs {}",
        rep2.bi_exp.tau1_ns,
        tau1_true
    );
    assert!(
        det_fabs(rep2.bi_exp.tau2_ns - tau2_true) / tau2_true < 0.02,
        "tau2={} vs {}",
        rep2.bi_exp.tau2_ns,
        tau2_true
    );
    assert!(
        det_fabs(rep2.tau_amp_ns - true_tau_amp) / true_tau_amp < 0.02,
        "tau_amp={} vs {}",
        rep2.tau_amp_ns,
        true_tau_amp
    );
    assert!(
        det_fabs(rep2.tau_int_ns - true_tau_int) / true_tau_int < 0.02,
        "tau_int={} vs {}",
        rep2.tau_int_ns,
        true_tau_int
    );
    assert!(rep2.reduced_chi2 > 0.5 && rep2.reduced_chi2 < 1.6);
}

// ---------------------------------------------------------------------------
// 6. SMLM Deterministic Spatial-Grid 2D & 3D DBSCAN
// ---------------------------------------------------------------------------

#[test]
fn smlm_dbscan_recovers_planted_clusters_f1_exact_1_0() {
    let mut rng = deterministic_rng(20260420);
    let centers = [
        [200.0, 200.0],
        [700.0, 200.0],
        [200.0, 700.0],
        [700.0, 700.0],
    ];
    let per_cluster = 30usize;
    let mut locs = Vec::new();
    let mut gt_is_clustered = Vec::new();

    for &[cx, cy] in &centers {
        for k in 0..per_cluster {
            // Deterministic tight disk inside r = 28 nm so every point is well connected at eps=35 nm
            let angle = TAU * (k as f64) / (per_cluster as f64);
            let r = 26.0 * det_sqrt(((k % 10) as f64 + 0.5) / 10.0);
            locs.push(SmlmLocalization {
                x_nm: cx + r * det_cos(angle),
                y_nm: cy + r * det_sin(angle),
                z_nm: None,
                precision_nm: Some(12.0),
                photons: Some(1200.0),
            });
            gt_is_clustered.push(true);
        }
    }

    // 20 well-isolated noise points (strictly > 140 nm from every cluster & each other)
    let mut noise_pts: Vec<[f64; 2]> = Vec::new();
    while noise_pts.len() < 20 {
        let nx = 50.0 + 900.0 * next_f64_unit(&mut rng);
        let ny = 50.0 + 900.0 * next_f64_unit(&mut rng);
        let far_clusters = centers
            .iter()
            .all(|&[cx, cy]| det_hypot(nx - cx, ny - cy) > 140.0);
        let far_noise = noise_pts
            .iter()
            .all(|&[px, py]| det_hypot(nx - px, ny - py) > 80.0);
        if far_clusters && far_noise {
            noise_pts.push([nx, ny]);
            locs.push(SmlmLocalization {
                x_nm: nx,
                y_nm: ny,
                z_nm: None,
                precision_nm: Some(12.0),
                photons: Some(500.0),
            });
            gt_is_clustered.push(false);
        }
    }

    let rep = analyze_smlm_dbscan(
        &locs,
        &SmlmDbscanParams {
            eps_nm: 35.0,
            min_pts: 5,
            use_3d: false,
        },
    )
    .unwrap();

    assert_eq!(rep.cluster_count, 4);
    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut fn_cnt = 0usize;
    for (pred, &gt) in rep.cluster_labels.iter().zip(gt_is_clustered.iter()) {
        match (*pred > 0, gt) {
            (true, true) => tp += 1,
            (true, false) => fp += 1,
            (false, true) => fn_cnt += 1,
            (false, false) => {}
        }
    }
    let precision = (tp as f64) / ((tp + fp) as f64);
    let recall = (tp as f64) / ((tp + fn_cnt) as f64);
    let f1 = 2.0 * precision * recall / (precision + recall);
    assert!(
        (f1 - 1.0).abs() < 1e-12,
        "DBSCAN F1={f1}, tp={tp}, fp={fp}, fn={fn_cnt}"
    );

    let expected_pct = 100.0 * 120.0 / 140.0;
    assert!(det_fabs(rep.clustered_pct - expected_pct) < 1e-9);
    for (idx, c) in rep.clusters.iter().enumerate() {
        assert_eq!(c.localization_count, per_cluster);
        assert!(det_fabs(c.centroid_nm[0] - centers[idx][0]) < 2.0);
        assert!(det_fabs(c.centroid_nm[1] - centers[idx][1]) < 2.0);
        assert!(c.radius_of_gyration_nm > 10.0 && c.radius_of_gyration_nm < 26.0);
        assert!(c.convex_hull_area_nm2 > 1200.0 && c.convex_hull_area_nm2 < 2400.0);
        assert!(c.density_per_um2 > 10_000.0);
    }

    // 3D DBSCAN separates two vertically stacked clusters overlapping in XY
    let mut locs_3d = Vec::new();
    for z_center in [100.0_f64, 350.0_f64] {
        for k in 0..15 {
            let ang = TAU * (k as f64) / 15.0;
            locs_3d.push(SmlmLocalization {
                x_nm: 300.0 + 10.0 * det_cos(ang),
                y_nm: 300.0 + 10.0 * det_sin(ang),
                z_nm: Some(z_center + ((k % 3) as f64 - 1.0) * 5.0),
                precision_nm: None,
                photons: None,
            });
        }
    }
    let rep_2d = analyze_smlm_dbscan(
        &locs_3d,
        &SmlmDbscanParams {
            eps_nm: 30.0,
            min_pts: 4,
            use_3d: false,
        },
    )
    .unwrap();
    let rep_3d = analyze_smlm_dbscan(
        &locs_3d,
        &SmlmDbscanParams {
            eps_nm: 30.0,
            min_pts: 4,
            use_3d: true,
        },
    )
    .unwrap();
    assert_eq!(rep_2d.cluster_count, 1);
    assert_eq!(rep_3d.cluster_count, 2);
}

// ---------------------------------------------------------------------------
// 7. SMLM Fourier Ring Correlation (FRC) Resolution Estimation
// ---------------------------------------------------------------------------

fn generate_smlm_structure_locs(sigma_nm: f64, seed: u64) -> Vec<SmlmLocalization> {
    let mut rng = deterministic_rng(seed);
    let mut locs = Vec::with_capacity(24_000);
    // Crisp synthetic microtubule-like crossing filaments + 16 NPC-like rings across 1600x1600 nm FOV
    // Dense sampling ensures FRC is governed cleanly by localization precision sigma_nm
    for ring_idx in 0..16 {
        let row = ring_idx / 4;
        let col = ring_idx % 4;
        let cx = 250.0 + (col as f64) * 360.0;
        let cy = 250.0 + (row as f64) * 360.0;
        let r_ring = 65.0;
        for _ in 0..750 {
            let theta = TAU * next_f64_unit(&mut rng);
            let tx = cx + r_ring * det_cos(theta);
            let ty = cy + r_ring * det_sin(theta);
            locs.push(SmlmLocalization {
                x_nm: tx + sigma_nm * next_normal_f64(&mut rng),
                y_nm: ty + sigma_nm * next_normal_f64(&mut rng),
                z_nm: None,
                precision_nm: Some(sigma_nm),
                photons: None,
            });
        }
    }
    // 6 crisp crossing filaments
    for line_idx in 0..6 {
        let offset = 180.0 + (line_idx as f64) * 240.0;
        for _ in 0..2000 {
            let s = 120.0 + 1360.0 * next_f64_unit(&mut rng);
            let (tx, ty) = if line_idx % 2 == 0 {
                (s, offset)
            } else {
                (offset, s)
            };
            locs.push(SmlmLocalization {
                x_nm: tx + sigma_nm * next_normal_f64(&mut rng),
                y_nm: ty + sigma_nm * next_normal_f64(&mut rng),
                z_nm: None,
                precision_nm: Some(sigma_nm),
                photons: None,
            });
        }
    }
    locs
}

#[test]
fn smlm_frc_resolves_sigma_15_tighter_than_sigma_40_near_fwhm_scale() {
    let locs_15 = generate_smlm_structure_locs(15.0, 20260430);
    let locs_40 = generate_smlm_structure_locs(40.0, 20260431);

    let params = SmlmFrcParams {
        pixel_size_nm: 6.0,
        grid_size: Some(256),
        threshold: FRC_THRESHOLD_ONE_SEVENTH,
        seed: 20260401,
        num_splits: 2,
        smooth_curve: true,
        tukey_taper_fraction: 0.10,
        ..SmlmFrcParams::default()
    };

    let rep_15 = compute_smlm_frc(&locs_15, &params).unwrap();
    let rep_40 = compute_smlm_frc(&locs_40, &params).unwrap();

    assert!(rep_15.threshold_crossed);
    assert!(rep_40.threshold_crossed);
    assert!(!rep_15.nyquist_limited);
    assert!(!rep_40.nyquist_limited);
    assert!(!rep_15.curve.is_empty());
    assert!(det_fabs(rep_15.threshold - 1.0 / 7.0) < 1e-12);

    // Theoretical FWHM scale = 2.355 * sigma:
    // sigma = 15 nm => 35.3 nm; sigma = 40 nm => 94.2 nm
    let fwhm_15 = 2.355 * 15.0;
    let fwhm_40 = 2.355 * 40.0;
    assert!(
        rep_15.resolution_nm > 0.7 * fwhm_15 && rep_15.resolution_nm < 1.65 * fwhm_15,
        "FRC(sigma=15) = {} nm (FWHM = {} nm)",
        rep_15.resolution_nm,
        fwhm_15
    );
    assert!(
        rep_40.resolution_nm > 0.7 * fwhm_40 && rep_40.resolution_nm < 1.65 * fwhm_40,
        "FRC(sigma=40) = {} nm (FWHM = {} nm)",
        rep_40.resolution_nm,
        fwhm_40
    );
    // Tighter localization precision yields strictly tighter (smaller nm) resolution
    assert!(
        rep_40.resolution_nm > 1.8 * rep_15.resolution_nm,
        "Expected res_40 ({}) >> res_15 ({})",
        rep_40.resolution_nm,
        rep_15.resolution_nm
    );

    // Deterministic replay check
    let rep_15_replay = compute_smlm_frc(&locs_15, &params).unwrap();
    assert_eq!(rep_15.report_sha256, rep_15_replay.report_sha256);
    assert_eq!(
        rep_15.resolution_nm.to_bits(),
        rep_15_replay.resolution_nm.to_bits()
    );
}

// ---------------------------------------------------------------------------
// 8. NaN / Inf / Degenerate Input Safety Across All 7 Engines
// ---------------------------------------------------------------------------

#[test]
fn nan_inf_and_degenerate_inputs_never_panic() {
    // IVIS with NaN/Inf pixels & empty ROI
    let dirty_2d = vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0];
    let ivis_rep = analyze_ivis_flux(
        &dirty_2d,
        2,
        2,
        &IvisFluxParams {
            rois: vec![IvisRoiSpec {
                id: "r1".into(),
                label: "Dirty".into(),
                group: None,
                is_background: false,
                geometry: IvisRoiGeometry::Circle {
                    cx: 0.0,
                    cy: 0.0,
                    radius_px: 5.0,
                },
            }],
            ..IvisFluxParams::default()
        },
    )
    .unwrap();
    assert_eq!(ivis_rep.ruo_notice, RUO_NOTICE);
    assert!(ivis_rep.rois[0].total_flux_p_s.is_finite());

    // Micro-CT constant & all-NaN volumes
    let nan_vol = vec![f64::NAN; 8 * 8 * 8];
    let ct_nan =
        analyze_micro_ct_bone(&nan_vol, None, 8, 8, 8, &MicroCtBoneParams::default()).unwrap();
    assert_eq!(ct_nan.ruo_notice, RUO_NOTICE);
    assert_eq!(ct_nan.bv_voxel_count, 0);
    assert_eq!(ct_nan.bv_tv_pct, 0.0);

    let const_vol = vec![100.0; 8 * 8 * 8];
    let ct_const =
        analyze_micro_ct_bone(&const_vol, None, 8, 8, 8, &MicroCtBoneParams::default()).unwrap();
    assert_eq!(ct_const.bv_voxel_count, 0);

    // 3D Tumor empty mask & NaN volume
    let empty_mask = vec![false; 8 * 8 * 8];
    let t_empty = analyze_3d_tumor_volume(
        &nan_vol,
        &empty_mask,
        8,
        8,
        8,
        &TumorVolume3dParams::default(),
    )
    .unwrap();
    assert_eq!(t_empty.ruo_notice, RUO_NOTICE);
    assert_eq!(t_empty.volume_mm3, 0.0);
    assert_eq!(t_empty.recist_3d_longest_diameter_mm, 0.0);

    // FLIM Phasor with all-zero / NaN stack
    let flim_nan = vec![f64::NAN; 16 * 2 * 2];
    let ph_nan =
        analyze_flim_phasor(&flim_nan, 16, 2, 2, None, &FlimPhasorParams::default()).unwrap();
    assert_eq!(ph_nan.valid_pixel_count, 0);
    assert!(ph_nan.mean_g.is_finite() && ph_nan.mean_s.is_finite());

    // FLIM Decay with flat constant counts
    let t_flat: Vec<f64> = (0..20).map(|i| i as f64 * 0.5).collect();
    let y_flat = vec![25.0; 20];
    let dec_flat = fit_flim_decay(
        &t_flat,
        &y_flat,
        &FlimDecayParams {
            weighting: FlimDecayWeighting::Uniform,
            ..FlimDecayParams::default()
        },
    )
    .unwrap();
    assert!(dec_flat.tau_amp_ns.is_finite());
    assert!(dec_flat.reduced_chi2.is_finite());

    // SMLM DBSCAN with NaN/Inf localizations
    let dirty_locs = vec![
        SmlmLocalization {
            x_nm: f64::NAN,
            y_nm: 10.0,
            z_nm: None,
            precision_nm: None,
            photons: None,
        },
        SmlmLocalization {
            x_nm: f64::INFINITY,
            y_nm: 20.0,
            z_nm: None,
            precision_nm: None,
            photons: None,
        },
    ];
    let db_dirty = analyze_smlm_dbscan(&dirty_locs, &SmlmDbscanParams::default()).unwrap();
    assert_eq!(db_dirty.valid_localizations, 0);
    assert_eq!(db_dirty.invalid_localizations, 2);
    assert_eq!(db_dirty.cluster_count, 0);

    // SMLM FRC with < 4 valid points returns clean EmptyData error (no panic)
    assert!(compute_smlm_frc(&dirty_locs, &SmlmFrcParams::default()).is_err());
}

// ---------------------------------------------------------------------------
// 9. Native <-> WASM 0-Bit Golden SHA-256 Parity Fixtures
// ---------------------------------------------------------------------------

#[test]
fn golden_native_wasm_zero_bit_parity_hashes() {
    // Fixture 1: IVIS Direct Radiance (16x16, 1 background + 2 cohort ROIs)
    let mut ivis_img = vec![100.0_f64; 16 * 16];
    for y in 2..7 {
        for x in 2..7 {
            ivis_img[y * 16 + x] = 50_000.0;
        }
    }
    for y in 9..14 {
        for x in 9..14 {
            ivis_img[y * 16 + x] = 15_000.0;
        }
    }
    let ivis_rep = analyze_ivis_flux(
        &ivis_img,
        16,
        16,
        &IvisFluxParams {
            fov_cm: 12.8,
            calibration: IvisInputCalibration::DirectRadiance,
            rois: vec![
                IvisRoiSpec {
                    id: "bg".into(),
                    label: "BG".into(),
                    group: None,
                    is_background: true,
                    geometry: IvisRoiGeometry::Rect {
                        x: 10.0,
                        y: 1.0,
                        width: 4.0,
                        height: 4.0,
                    },
                },
                IvisRoiSpec {
                    id: "v1".into(),
                    label: "Vehicle_1".into(),
                    group: Some("Vehicle".into()),
                    is_background: false,
                    geometry: IvisRoiGeometry::Circle {
                        cx: 4.0,
                        cy: 4.0,
                        radius_px: 2.5,
                    },
                },
                IvisRoiSpec {
                    id: "t1".into(),
                    label: "Treated_1".into(),
                    group: Some("Treated".into()),
                    is_background: false,
                    geometry: IvisRoiGeometry::Polygon {
                        vertices: vec![[8.5, 8.5], [13.5, 8.5], [13.5, 13.5], [8.5, 13.5]],
                    },
                },
            ],
            ..IvisFluxParams::default()
        },
    )
    .unwrap();

    // Fixture 2: Micro-CT Bone Morphometry (16x16x16 periodic 4-vox slabs + dual phantom BMD)
    let mut ct_vol = vec![0.0_f64; 16 * 16 * 16];
    for z in 0..16 {
        if (2..6).contains(&z) || (10..14).contains(&z) {
            for xy in 0..(16 * 16) {
                ct_vol[z * 256 + xy] = 1000.0;
            }
        }
    }
    let ct_rep = analyze_micro_ct_bone(
        &ct_vol,
        None,
        16,
        16,
        16,
        &MicroCtBoneParams {
            voxel_size_um: [10.0, 10.0, 10.0],
            bmd_phantom_points: vec![
                BmdPhantomPoint {
                    hu: 0.0,
                    density_mg_ha_cm3: 0.0,
                },
                BmdPhantomPoint {
                    hu: 1200.0,
                    density_mg_ha_cm3: 600.0,
                },
            ],
            ..MicroCtBoneParams::default()
        },
    )
    .unwrap();

    // Fixture 3: 3D Tumor Volume (20x20x20 sphere R=6 mm with R=3 mm necrotic core)
    let mut t_vol = vec![0.0_f64; 20 * 20 * 20];
    let mut t_mask = vec![false; 20 * 20 * 20];
    for z in 0..20 {
        for y in 0..20 {
            for x in 0..20 {
                let d2 = ((x as f64) - 10.0).powi(2)
                    + ((y as f64) - 10.0).powi(2)
                    + ((z as f64) - 10.0).powi(2);
                if d2 <= 36.0 {
                    let idx = (z * 20 + y) * 20 + x;
                    t_mask[idx] = true;
                    t_vol[idx] = if d2 <= 9.0 { 15.0 } else { 90.0 };
                }
            }
        }
    }
    let tumor_rep = analyze_3d_tumor_volume(
        &t_vol,
        &t_mask,
        20,
        20,
        20,
        &TumorVolume3dParams {
            voxel_size_mm: [1.0, 1.0, 1.0],
            necrosis_threshold: Some(40.0),
            relative_necrosis_fraction: None,
        },
    )
    .unwrap();

    // Fixture 4: FLIM Phasor (64 bins, 2x2, quantized 2-component mix)
    let mut flim_stack = vec![0.0_f64; 64 * 4];
    let dt = 12.5 / 64.0;
    for k in 0..64 {
        let t = ((k as f64) + 0.5) * dt;
        let v = quant1024(400.0 * det_exp(-t / 0.5) + 600.0 * det_exp(-t / 3.5));
        for p in 0..4 {
            flim_stack[k * 4 + p] = v;
        }
    }
    let phasor_rep = analyze_flim_phasor(
        &flim_stack,
        64,
        2,
        2,
        None,
        &FlimPhasorParams {
            freq_mhz: 80.0,
            two_component_tau_ns: Some([0.5, 3.5]),
            ..FlimPhasorParams::default()
        },
    )
    .unwrap();

    // Fixture 5: FLIM Decay (64 bins quantized bi-exponential)
    let dec_t: Vec<f64> = (0..64).map(|k| (k as f64) * 0.125).collect();
    let dec_y: Vec<f64> = dec_t
        .iter()
        .map(|&t| quant1024(5000.0 * det_exp(-t / 0.6) + 3000.0 * det_exp(-t / 3.2) + 25.0))
        .collect();
    let decay_rep = fit_flim_decay(&dec_t, &dec_y, &FlimDecayParams::default()).unwrap();

    // Fixture 6: SMLM DBSCAN + FRC (quantized synthetic clusters)
    let mut smlm_locs = Vec::new();
    for &(cx, cy) in &[(100.0_f64, 100.0_f64), (350.0, 100.0), (225.0, 320.0)] {
        for k in 0..16 {
            let ang = TAU * (k as f64) / 16.0;
            let r = 10.0 + ((k % 4) as f64) * 5.0;
            smlm_locs.push(SmlmLocalization {
                x_nm: quant1024(cx + r * det_cos(ang)),
                y_nm: quant1024(cy + r * det_sin(ang)),
                z_nm: None,
                precision_nm: None,
                photons: None,
            });
        }
    }
    smlm_locs.push(SmlmLocalization {
        x_nm: 450.0,
        y_nm: 450.0,
        z_nm: None,
        precision_nm: None,
        photons: None,
    });
    let dbscan_rep = analyze_smlm_dbscan(
        &smlm_locs,
        &SmlmDbscanParams {
            eps_nm: 30.0,
            min_pts: 4,
            use_3d: false,
        },
    )
    .unwrap();
    let frc_rep = compute_smlm_frc(
        &smlm_locs,
        &SmlmFrcParams {
            pixel_size_nm: 8.0,
            grid_size: Some(64),
            seed: 42,
            num_splits: 1,
            ..SmlmFrcParams::default()
        },
    )
    .unwrap();

    // Verify all SHA-256 digests are 64-char hex and deterministic on replay
    for digest in [
        &ivis_rep.report_sha256,
        &ct_rep.report_sha256,
        &tumor_rep.report_sha256,
        &phasor_rep.report_sha256,
        &decay_rep.report_sha256,
        &dbscan_rep.report_sha256,
        &frc_rep.report_sha256,
    ] {
        assert_eq!(digest.len(), 64);
    }

    // Pin exact 0-bit native <-> WASM golden SHA-256 hashes (matched in Vitest parity test)
    assert_eq!(
        ivis_rep.report_sha256,
        "fbcd8b4d2dcf14927d83216a1d0b8fc97d8b7ebd22d1eb270fcb8eea63dbfccf"
    );
    assert_eq!(
        ct_rep.report_sha256,
        "8a34b3b72d564b1b1fce087e214351bafc5ae739e60393f466dbce187d251dbb"
    );
    assert_eq!(
        tumor_rep.report_sha256,
        "2b93172d90373a6c1a4882968440a178fadfc16087b41f9fc6b2d2ca64ddc677"
    );
    assert_eq!(
        phasor_rep.report_sha256,
        "ef6af010d0f112c0532dc478dce24be239a018e516b12548bc723d2934101719"
    );
    assert_eq!(
        decay_rep.report_sha256,
        "60ac8956761b58f696f0fc8991172aa05d1a960807ee43c73326ddb4bad5c2cc"
    );
    assert_eq!(
        dbscan_rep.report_sha256,
        "264d5895e8d59d9cd776b517b96e66854f4de6b5d32abc4d2d721c8412b89614"
    );
    assert_eq!(
        frc_rep.report_sha256,
        "01ea67545bd370d511bc1773f0c43f3622298243a753f6209fd67ba58e491652"
    );
}
