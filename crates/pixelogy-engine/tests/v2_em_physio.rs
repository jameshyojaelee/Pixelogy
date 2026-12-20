use pixelogy_engine::em::{
    analyze_em_mitochondria, analyze_fft_d_spacing, analyze_myelin_gratio,
    analyze_vesicles_nanoparticles, EmMitoParams, FftDSpacingParams, MyelinGRatioParams,
    VesicleNanoparticleParams,
};
use pixelogy_engine::math::{
    det_cos, det_exp, det_fabs, det_hypot, det_round, det_sin, det_sqrt, deterministic_rng,
    next_normal_f64, PI, TAU,
};
use pixelogy_engine::physiology::{
    analyze_arena_behavior, analyze_beat_kinetics, analyze_casa_motility,
    analyze_casa_motility_from_stack, analyze_contact_angle, analyze_dendritic_spines,
    analyze_microfluidic_droplets, analyze_plant_morphology, extract_miniscope_footprints,
    ArenaBehaviorParams, ArenaZone, BeatKineticsParams, CasaMotilityClass, CasaParams,
    CasaStackParams, CasaTrackInput, CasaTrackPointInput, ContactAngleParams, DendriticSpineParams,
    DendriticSpineType, MicrofluidicDropletParams, MiniscopeCnmfParams, PlantMorphologyParams,
};

fn quant1024(v: f64) -> f64 {
    det_round(v * 1024.0) / 1024.0
}

fn pearson_r(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    let ma = a[..n].iter().sum::<f64>() / (n as f64);
    let mb = b[..n].iter().sum::<f64>() / (n as f64);
    let mut num = 0.0;
    let mut da2 = 0.0;
    let mut db2 = 0.0;
    for i in 0..n {
        let da = a[i] - ma;
        let db = b[i] - mb;
        num += da * db;
        da2 += da * da;
        db2 += db * db;
    }
    if da2 * db2 > 1e-18 {
        num / det_sqrt(da2 * db2)
    } else {
        0.0
    }
}

fn paint_disk_u32(buf: &mut [u32], w: usize, h: usize, cx: f64, cy: f64, r: f64, val: u32) {
    let r2 = r * r;
    for y in 0..h {
        let dy = (y as f64) - cy;
        for x in 0..w {
            let dx = (x as f64) - cx;
            if dx * dx + dy * dy <= r2 {
                buf[y * w + x] = val;
            }
        }
    }
}

fn paint_disk_f32(buf: &mut [f32], w: usize, h: usize, cx: f64, cy: f64, r: f64, val: f32) {
    let r2 = r * r;
    for y in 0..h {
        let dy = (y as f64) - cy;
        for x in 0..w {
            let dx = (x as f64) - cx;
            if dx * dx + dy * dy <= r2 {
                buf[y * w + x] = val;
            }
        }
    }
}

fn render_sessile_drop(
    width: usize,
    height: usize,
    theta_deg: f64,
    radius_px: f64,
    baseline_y: f64,
    include_substrate: bool,
    quantize: bool,
) -> Vec<f32> {
    // Circle center: (cy - baseline_y) / R = cos(theta) => cy = baseline_y + R * cos(theta)
    let cx = (width as f64) * 0.5;
    let theta_rad = theta_deg * PI / 180.0;
    let cy = baseline_y + radius_px * det_cos(theta_rad);

    // 4x4 subpixel supersampling for crisp, realistic anti-aliased edge
    let mut img = vec![240.0_f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut dark_hits = 0usize;
            for sy in 0..4 {
                let py = (y as f64) + ((sy as f64) - 1.5) * 0.25;
                for sx in 0..4 {
                    let px = (x as f64) + ((sx as f64) - 1.5) * 0.25;
                    let in_sub = include_substrate && py >= baseline_y;
                    let in_drop = py <= baseline_y && det_hypot(px - cx, py - cy) <= radius_px;
                    if in_sub || in_drop {
                        dark_hits += 1;
                    }
                }
            }
            let frac = (dark_hits as f64) / 16.0;
            let v = 240.0 * (1.0 - frac) + 20.0 * frac;
            img[y * width + x] = (if quantize { quant1024(v) } else { v }) as f32;
        }
    }
    img
}

// ---------------------------------------------------------------------------
// 1. EM Mitochondria Morphometry & ER–Mito Contact Sites
// ---------------------------------------------------------------------------

#[test]
fn em_mitochondria_aspect_ratio_and_er_contact_accuracy() {
    let w = 160usize;
    let h = 120usize;
    let mut mito = vec![0u32; w * h];
    let mut er = vec![0u8; w * h];

    // Mito 1: elongated horizontal ellipse at (55, 40), semi-axes a=24, b=8 (AR = 3.0)
    // Rotated by 20 degrees to verify rotation invariance!
    let ang = 20.0 * PI / 180.0;
    let ca = det_cos(ang);
    let sa = det_sin(ang);
    for y in 0..h {
        for x in 0..w {
            let dx = (x as f64) - 55.0;
            let dy = (y as f64) - 40.0;
            let u = dx * ca + dy * sa;
            let v = -dx * sa + dy * ca;
            if (u / 24.0) * (u / 24.0) + (v / 8.0) * (v / 8.0) <= 1.0 {
                mito[y * w + x] = 1;
            }
        }
    }

    // Mito 2: circular disk at (120, 75), radius = 12 px (AR = 1.0, circularity ~ 1.0)
    paint_disk_u32(&mut mito, w, h, 120.0, 75.0, 12.0, 2);

    // ER tubule bar right below Mito 2: disk bottom pixel is y = 75 + 12 = 87;
    // put ER horizontal strip at y = 92..=95 => exact gap = 92 - 87 = 5.0 px (25 nm at 5 nm/px)
    for y in 92..=95 {
        for x in 100..=145 {
            er[y * w + x] = 1;
        }
    }

    let params = EmMitoParams {
        nm_per_px: 5.0,
        er_contact_threshold_nm: 30.0, // 6.0 px
        min_area_px: 16,
    };
    let rep = analyze_em_mitochondria(&mito, Some(&er), w, h, &params).unwrap();
    assert_eq!(rep.mitochondria_count, 2);
    assert!(rep.has_er_mask);

    // Identify rotated ellipse vs circular disk
    let ellipse = rep
        .mitochondria
        .iter()
        .max_by(|a, b| a.aspect_ratio.total_cmp(&b.aspect_ratio))
        .unwrap();
    let circle = rep
        .mitochondria
        .iter()
        .min_by(|a, b| a.aspect_ratio.total_cmp(&b.aspect_ratio))
        .unwrap();

    // Rotated ellipse (true AR = 3.0, true length = 240 nm, width = 80 nm)
    assert!(
        det_fabs(ellipse.aspect_ratio - 3.0) / 3.0 < 0.03,
        "ellipse aspect ratio {} deviated >= 3% from 3.0",
        ellipse.aspect_ratio
    );
    assert!(det_fabs(ellipse.length_nm - 240.0) / 240.0 < 0.03);
    assert!(det_fabs(ellipse.width_nm - 80.0) / 80.0 < 0.03);
    assert!(ellipse.form_factor > 1.25);
    assert_eq!(ellipse.in_er_contact, Some(false));

    // Circle (true AR = 1.0, true circularity ~ 1.0, ER gap = 5.0 px = 25 nm)
    assert!(det_fabs(circle.aspect_ratio - 1.0) < 0.05);
    assert!(
        circle.circularity > 0.94,
        "circle circularity {}",
        circle.circularity
    );
    assert!(
        circle.form_factor < 1.06,
        "circle form factor {}",
        circle.form_factor
    );
    let d_px = circle.er_distance_px.unwrap();
    assert!(
        det_fabs(d_px - 5.0) < 1.5,
        "ER-mito contact distance {d_px:.2} px deviated >= 1.5 px from 5.0 px"
    );
    assert_eq!(circle.in_er_contact, Some(true));
    assert!(circle.er_contact_pct.unwrap() > 10.0);
    assert_eq!(rep.mito_in_er_contact_count, 1);
    assert!(det_fabs(rep.mito_in_er_contact_pct - 50.0) < 1e-9);
}

// ---------------------------------------------------------------------------
// 2. Myelin g-Ratio Morphometry (Ring, Filled & Touching Sheaths)
// ---------------------------------------------------------------------------

#[test]
fn em_myelin_gratio_analytical_recovery_and_touching_sheaths() {
    let w = 200usize;
    let h = 140usize;
    let mut axon = vec![0u32; w * h];
    let mut myelin_ring = vec![0u32; w * h];
    let mut myelin_filled = vec![0u32; w * h];

    // 3 concentric fibers: (cx, cy, r_in, r_out) -> true g = r_in / r_out
    // Fibers 1 & 2 intentionally touch at their outer sheaths! (40+20=60, 80-20=60)
    let specs: [(f64, f64, f64, f64); 3] = [
        (40.0, 70.0, 12.0, 20.0),  // g = 0.60, axon_d = 0.24 um, thick = 80 nm
        (79.0, 70.0, 14.0, 20.0),  // g = 0.70, axon_d = 0.28 um, thick = 60 nm (touches fiber 1!)
        (145.0, 70.0, 20.0, 25.0), // g = 0.80, axon_d = 0.40 um, thick = 50 nm
    ];

    for &(cx, cy, rin, rout) in &specs {
        for y in 0..h {
            let dy = (y as f64) - cy;
            for x in 0..w {
                let dx = (x as f64) - cx;
                let r = det_hypot(dx, dy);
                if r <= rin {
                    axon[y * w + x] = 1;
                    myelin_filled[y * w + x] = 1;
                } else if r <= rout {
                    myelin_ring[y * w + x] = 1;
                    myelin_filled[y * w + x] = 1;
                }
            }
        }
    }

    let params = MyelinGRatioParams {
        nm_per_px: 10.0,
        min_axon_area_px: 16,
        include_unmyelinated: false,
    };

    for (mode, m_mask) in [("ring", &myelin_ring), ("filled", &myelin_filled)] {
        let rep = analyze_myelin_gratio(&axon, m_mask, w, h, &params).unwrap();
        assert_eq!(rep.fiber_count, 3, "{mode} mode fiber count");

        let mut sorted = rep.fibers.clone();
        sorted.sort_by(|a, b| a.centroid_xy[0].total_cmp(&b.centroid_xy[0]));
        for (i, &(cx, _, rin, rout)) in specs.iter().enumerate() {
            let f = &sorted[i];
            let true_g = rin / rout;
            let true_d_um = 2.0 * rin * 10.0 * 1e-3;
            let true_thick_nm = (rout - rin) * 10.0;
            assert!(
                det_fabs(f.g_ratio - true_g) < 0.02,
                "{mode} fiber at x={cx}: g={} vs true {true_g}",
                f.g_ratio
            );
            assert!(
                det_fabs(f.axon_diameter_um - true_d_um) / true_d_um < 0.03,
                "{mode} fiber axon_d {} vs {true_d_um}",
                f.axon_diameter_um
            );
            assert!(
                det_fabs(f.myelin_thickness_nm - true_thick_nm) / true_thick_nm < 0.08,
                "{mode} fiber myelin thickness {} vs {true_thick_nm}",
                f.myelin_thickness_nm
            );
        }
        assert!(det_fabs(rep.mean_g_ratio - 0.70) < 0.02);
        assert!(rep.gratio_vs_diameter_slope.unwrap() > 0.0);
    }
}

// ---------------------------------------------------------------------------
// 3. Vesicles & Nanoparticles (Watershed Split, D50 < 3%, NND)
// ---------------------------------------------------------------------------

#[test]
fn em_vesicles_nanoparticles_watershed_d50_and_nnd() {
    let w = 180usize;
    let h = 140usize;
    let mut img = vec![220.0_f32; w * h];

    // 8 dark nanoparticles (R = 9 px -> true diameter = 18 px = 36.0 nm at 2 nm/px),
    // including 2 pairs of touching dimers (center spacing 17 px < 18 px) + 1 hollow vesicle!
    let centers: [(f64, f64, bool); 8] = [
        (30.0, 35.0, false),
        (47.0, 35.0, false), // touches (30, 35), spacing = 17 px = 34 nm
        (95.0, 35.0, false),
        (140.0, 35.0, true), // hollow vesicle with bright core!
        (35.0, 95.0, false),
        (85.0, 95.0, false),
        (102.0, 95.0, false), // touches (85, 95), spacing = 17 px = 34 nm
        (145.0, 95.0, false),
    ];

    for &(cx, cy, hollow) in &centers {
        for y in 0..h {
            let dy = (y as f64) - cy;
            for x in 0..w {
                let dx = (x as f64) - cx;
                let r = det_hypot(dx, dy);
                if r <= 9.0 && (!hollow || r >= 5.5) {
                    img[y * w + x] = 40.0;
                }
            }
        }
    }

    let params = VesicleNanoparticleParams {
        nm_per_px: 2.0,
        dark_particles: true,
        gaussian_smooth_sigma: 0.5,
        fill_holes: true,
        watershed_split: true,
        h_maxima_px: 1.0,
        edt_smooth_sigma: 0.6,
        min_area_px: 30,
        ..VesicleNanoparticleParams::default()
    };

    let rep = analyze_vesicles_nanoparticles(&img, w, h, &params).unwrap();
    assert_eq!(
        rep.particle_count, 8,
        "watershed should split dimers and keep hollow vesicle (got {})",
        rep.particle_count
    );

    let true_d_nm = 36.0;
    let d50_err = det_fabs(rep.d50_nm - true_d_nm) / true_d_nm;
    assert!(
        d50_err < 0.03,
        "nanoparticle D50 = {:.2} nm deviated {:.2}% (>= 3%) from {true_d_nm} nm",
        rep.d50_nm,
        d50_err * 100.0
    );
    assert!(rep.d10_nm <= rep.d50_nm && rep.d50_nm <= rep.d90_nm);
    assert!(rep.cv_pct < 6.0);
    assert!(rep.pdi < 0.005);
    assert!(rep.mean_nnd_nm.unwrap() > 30.0);
}

// ---------------------------------------------------------------------------
// 4. 2D FFT Lattice d-Spacing (< 2% error)
// ---------------------------------------------------------------------------

#[test]
fn em_fft_d_spacing_hrtem_lattice_accuracy() {
    let w = 128usize;
    let h = 128usize;
    let nm_per_px = 0.05; // 0.5 A/px
    let true_d_nm = 0.235; // Au(111) = 2.35 A
    let true_d2_nm = 0.340; // Graphitic (002) = 3.40 A
    let f1 = 1.0 / true_d_nm;
    let f2 = 1.0 / true_d2_nm;
    let theta1 = 32.0 * PI / 180.0;
    let theta2 = 115.0 * PI / 180.0;

    let mut rng = deterministic_rng(4401);
    let mut img = vec![0.0_f32; w * h];
    for y in 0..h {
        let yn = (y as f64) * nm_per_px;
        for x in 0..w {
            let xn = (x as f64) * nm_per_px;
            let p1 = xn * det_cos(theta1) + yn * det_sin(theta1);
            let p2 = xn * det_cos(theta2) + yn * det_sin(theta2);
            let val = 100.0
                + 40.0 * det_cos(TAU * f1 * p1)
                + 25.0 * det_cos(TAU * f2 * p2)
                + 6.0 * next_normal_f64(&mut rng);
            img[y * w + x] = val as f32;
        }
    }

    let params = FftDSpacingParams {
        nm_per_px,
        apply_hann_window: true,
        max_peaks: 4,
        min_peak_snr: 4.0,
        ..FftDSpacingParams::default()
    };
    let rep = analyze_fft_d_spacing(&img, w, h, &params).unwrap();
    assert!(rep.peaks.len() >= 2, "expected at least 2 lattice peaks");

    let primary = rep.primary_d_spacing_nm.unwrap();
    let err1 = det_fabs(primary - true_d_nm) / true_d_nm;
    assert!(
        err1 < 0.02,
        "primary d-spacing {primary:.4} nm deviated {:.2}% (>= 2%) from {true_d_nm} nm",
        err1 * 100.0
    );
    assert!(det_fabs(rep.primary_d_spacing_angstrom.unwrap() - primary * 10.0) < 1e-9);

    let best_d2 = rep
        .peaks
        .iter()
        .map(|p| p.d_spacing_nm)
        .min_by(|a, b| det_fabs(*a - true_d2_nm).total_cmp(&det_fabs(*b - true_d2_nm)))
        .unwrap();
    let err2 = det_fabs(best_d2 - true_d2_nm) / true_d2_nm;
    assert!(
        err2 < 0.02,
        "secondary d-spacing {best_d2:.4} nm deviated {:.2}% (>= 2%) from {true_d2_nm} nm",
        err2 * 100.0
    );
}

// ---------------------------------------------------------------------------
// 5. Cardiomyocyte / Cilia Beat Kinetics (BPM < 2%, Arrhythmia Index)
// ---------------------------------------------------------------------------

#[test]
fn physiology_beat_kinetics_bpm_t90_and_arrhythmia() {
    let fps = 30.0;
    let frames = 210usize; // 7.0 s
    let w = 40usize;
    let h = 40usize;
    let true_bpm = 72.0; // 1.20 Hz -> IBI = 0.8333 s

    let render_movie = |beat_times: &[f64]| -> Vec<f32> {
        let mut stack = vec![20.0_f32; frames * w * h];
        for t in 0..frames {
            let ts = (t as f64) / fps;
            // Realistic asymmetric cardiomyocyte twitch: fast upstroke (sigma=0.05s), slower decay (tau=0.14s)
            let mut disp = 0.0_f64;
            for &tb in beat_times {
                let dt = ts - tb;
                if dt > -0.15 && dt < 0.65 {
                    let s = if dt < 0.0 {
                        det_exp(-0.5 * (dt / 0.045) * (dt / 0.045))
                    } else {
                        det_exp(-dt / 0.14)
                    };
                    if s > disp {
                        disp = s;
                    }
                }
            }
            let shift_x = 2.5 * disp;
            let off = t * w * h;
            for y in 0..h {
                let dy = (y as f64) - 20.0;
                for x in 0..w {
                    let dx = (x as f64) - (20.0 + shift_x);
                    // Textured sarcomere-like cell pattern
                    let env = det_exp(-(dx * dx + dy * dy) / (2.0 * 7.5 * 7.5));
                    let stripes = 0.5 + 0.5 * det_cos(TAU * dx / 5.0);
                    stack[off + y * w + x] = (20.0 + 180.0 * env * (0.4 + 0.6 * stripes)) as f32;
                }
            }
        }
        stack
    };

    // Regular 72 BPM rhythm
    let ibi = 60.0 / true_bpm;
    let regular_beats: Vec<f64> = (0..7).map(|k| 0.55 + (k as f64) * ibi).collect();
    let reg_stack = render_movie(&regular_beats);
    let rep = analyze_beat_kinetics(
        &reg_stack,
        frames,
        w,
        h,
        &BeatKineticsParams {
            fps,
            ..BeatKineticsParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.beat_count, 7);
    let bpm_err = det_fabs(rep.bpm - true_bpm) / true_bpm;
    assert!(
        bpm_err < 0.02,
        "BPM {:.2} deviated {:.2}% (>= 2%) from {true_bpm}",
        rep.bpm,
        bpm_err * 100.0
    );
    assert!(
        rep.arrhythmia_index_cv_pct < 2.0,
        "regular rhythm arrhythmia CV% = {:.2}%",
        rep.arrhythmia_index_cv_pct
    );
    assert!(rep.mean_time_to_peak_s > 0.03 && rep.mean_time_to_peak_s < 0.25);
    assert!(rep.mean_relaxation_time_90_s > rep.mean_time_to_peak_s);
    assert!(rep.mean_peak_contraction_velocity > rep.mean_peak_relaxation_velocity);

    // Arrhythmic rhythm (alternating short/long IBIs: 0.55s and 1.15s -> CV% ~ 35%)
    let arr_beats = vec![0.50, 1.05, 2.20, 2.75, 3.90, 4.45, 5.60];
    let arr_stack = render_movie(&arr_beats);
    let arr_rep = analyze_beat_kinetics(
        &arr_stack,
        frames,
        w,
        h,
        &BeatKineticsParams {
            fps,
            ..BeatKineticsParams::default()
        },
    )
    .unwrap();
    assert_eq!(arr_rep.beat_count, 7);
    assert!(
        arr_rep.arrhythmia_index_cv_pct > 25.0,
        "arrhythmic CV% = {:.2}% should exceed 25%",
        arr_rep.arrhythmia_index_cv_pct
    );
}

// ---------------------------------------------------------------------------
// 6. Overhead Arena Behavior Tracking (Distance, Zone Dwell, Freezing < 3%)
// ---------------------------------------------------------------------------

#[test]
fn physiology_arena_behavior_distance_zones_and_freezing() {
    let w = 80usize;
    let h = 80usize;
    let frames = 101usize; // 100 intervals at 10 fps = 10.0 s
    let fps = 10.0;
    let px_per_cm = 4.0; // 20 cm x 20 cm arena

    // Known ground-truth path:
    // - Frames 0..=25: move linearly (10, 40) -> (35, 40) [25 px in Left/Periphery]
    // - Frames 26..=50: stationary at (35, 40) inside Center [25 intervals FREEZING = 25.0%]
    // - Frames 51..=75: move linearly (35, 40) -> (45, 40) [10 px inside Center]
    // - Frames 76..=100: move linearly (45, 40) -> (70, 40) [25 px to Right/Periphery]
    // Total distance = 60 px = 15.0 cm
    let mut gt_xy = Vec::with_capacity(frames);
    for t in 0..frames {
        let x = if t <= 25 {
            10.0 + (t as f64)
        } else if t <= 50 {
            35.0
        } else if t <= 75 {
            35.0 + 0.4 * ((t - 50) as f64)
        } else {
            45.0 + ((t - 75) as f64)
        };
        gt_xy.push((x, 40.0));
    }

    let mut stack = vec![220.0_f32; frames * w * h];
    for (t, &(mx, my)) in gt_xy.iter().enumerate() {
        let off = t * w * h;
        for y in 0..h {
            let dy = (y as f64) - my;
            for x in 0..w {
                let dx = (x as f64) - mx;
                let g = det_exp(-(dx * dx + dy * dy) / (2.0 * 2.2 * 2.2));
                stack[off + y * w + x] = (220.0 - 160.0 * g) as f32;
            }
        }
    }

    // Center zone: [25, 55] x [25, 55]
    let zones = vec![
        ArenaZone {
            name: "center".into(),
            polygon_px: vec![[25.0, 25.0], [55.0, 25.0], [55.0, 55.0], [25.0, 55.0]],
        },
        ArenaZone {
            name: "left_arm".into(),
            polygon_px: vec![[0.0, 0.0], [25.0, 0.0], [25.0, 80.0], [0.0, 80.0]],
        },
    ];

    // True center occupancy: x in [25, 55] => t in 15..=85 => 71 frames / 101 = 70.297%
    let true_center_pct = 100.0 * 71.0 / 101.0;
    let true_dist_cm = 15.0;
    let true_freezing_pct = 25.0;

    let rep = analyze_arena_behavior(
        &stack,
        frames,
        w,
        h,
        &zones,
        &ArenaBehaviorParams {
            fps,
            px_per_cm,
            dark_animal: true,
            freezing_speed_threshold_cm_s: 0.3,
            freezing_min_duration_s: 0.5,
            heatmap_sigma_px: 1.5,
            ..ArenaBehaviorParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.detected_frames, frames);
    assert!(
        det_fabs(rep.total_distance_cm - true_dist_cm) / true_dist_cm < 0.03,
        "distance {:.3} cm vs {true_dist_cm} cm",
        rep.total_distance_cm
    );
    assert!(
        det_fabs(rep.freezing_pct - true_freezing_pct) < 3.0,
        "freezing {:.2}% vs {true_freezing_pct}%",
        rep.freezing_pct
    );

    let center = &rep.zone_stats[0];
    assert_eq!(center.name, "center");
    assert_eq!(center.entries, 1);
    assert!(
        det_fabs(center.dwell_pct - true_center_pct) < 3.0,
        "center dwell {:.2}% vs {true_center_pct:.2}%",
        center.dwell_pct
    );
    assert_eq!(rep.occupancy_heatmap.len(), w * h);
    let heat_sum: f64 = rep.occupancy_heatmap.iter().map(|&v| f64::from(v)).sum();
    assert!(heat_sum > 8.0 && heat_sum < 12.0);
}

// ---------------------------------------------------------------------------
// 7. WHO / CASA Motility (VCL, VSL, VAP, LIN < 2% + Stack End-to-End)
// ---------------------------------------------------------------------------

#[test]
fn physiology_casa_motility_who_exact_recovery() {
    let fps = 60.0;
    let n = 61usize; // 1.0 s exactly
    let vx = 60.0; // um/s
    let amp = 4.0; // um -> peak-to-peak ALH = 8.0 um
    let beat_hz = 12.0; // 12 full cycles/s => period = 5 frames = vap_smooth_window! BCF = 24 Hz

    // Track 1: Progressive sinusoidal swimmer
    let mut pts1 = Vec::with_capacity(n);
    let mut exact_curv_len = 0.0_f64;
    for t in 0..n {
        let ts = (t as f64) / fps;
        let x = vx * ts;
        let y = 50.0 + amp * det_sin(TAU * beat_hz * ts);
        if t > 0 {
            let prev: &CasaTrackPointInput = &pts1[t - 1];
            exact_curv_len += det_hypot(x - prev.x_px, y - prev.y_px);
        }
        pts1.push(CasaTrackPointInput {
            frame: t,
            x_px: x,
            y_px: y,
        });
    }
    let true_vcl = exact_curv_len / 1.0;
    let true_vsl = vx;
    let true_vap = vx;
    let true_lin = true_vsl / true_vcl;

    // Track 2: Non-progressive circular swimmer (high VCL, near-zero VSL)
    let pts2: Vec<CasaTrackPointInput> = (0..n)
        .map(|t| {
            let ang = TAU * 2.0 * (t as f64) / ((n - 1) as f64);
            CasaTrackPointInput {
                frame: t,
                x_px: 100.0 + 10.0 * det_cos(ang),
                y_px: 100.0 + 10.0 * det_sin(ang),
            }
        })
        .collect();

    // Track 3: Immotile cell
    let pts3: Vec<CasaTrackPointInput> = (0..n)
        .map(|t| CasaTrackPointInput {
            frame: t,
            x_px: 20.0 + if t % 2 == 0 { 0.01 } else { 0.0 },
            y_px: 20.0,
        })
        .collect();

    let tracks = vec![
        CasaTrackInput {
            track_id: 1,
            points: pts1,
        },
        CasaTrackInput {
            track_id: 2,
            points: pts2,
        },
        CasaTrackInput {
            track_id: 3,
            points: pts3,
        },
    ];

    let rep = analyze_casa_motility(
        &tracks,
        &CasaParams {
            fps,
            pixel_size_um: 1.0,
            vap_smooth_window: 5,
            ..CasaParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.track_count, 3);
    assert_eq!(rep.motile_count, 2);
    assert_eq!(rep.progressive_count, 1);
    assert_eq!(rep.non_progressive_count, 1);
    assert_eq!(rep.immotile_count, 1);
    assert!(det_fabs(rep.pct_motile - 200.0 / 3.0) < 1e-6);
    assert!(det_fabs(rep.pct_progressive - 100.0 / 3.0) < 1e-6);

    let t1 = &rep.tracks[0];
    assert_eq!(t1.motility_class, CasaMotilityClass::Progressive);
    assert!(det_fabs(t1.vcl_um_s - true_vcl) / true_vcl < 0.001);
    assert!(det_fabs(t1.vsl_um_s - true_vsl) / true_vsl < 0.001);
    assert!(
        det_fabs(t1.vap_um_s - true_vap) / true_vap < 0.02,
        "VAP {} vs {true_vap}",
        t1.vap_um_s
    );
    assert!(det_fabs(t1.lin - true_lin) / true_lin < 0.005);
    assert!(t1.str_ratio > 0.98);
    assert!(det_fabs(t1.wob - (true_vap / true_vcl)) < 0.02);
    assert!(det_fabs(t1.alh_um - 2.0 * amp) / (2.0 * amp) < 0.08);
    assert!(det_fabs(t1.bcf_hz - 2.0 * beat_hz) / (2.0 * beat_hz) < 0.10);

    // End-to-end stack tracking CASA check (1 bright swimmer moving linearly at 50 um/s)
    let sw = 96usize;
    let sh = 48usize;
    let sf = 25usize;
    let mut stack = vec![10.0_f32; sf * sw * sh];
    for t in 0..sf {
        let sx = 12.0 + (t as f64) * 2.5; // 2.5 px/frame * 20 fps = 50 um/s
        let sy = 24.0;
        let off = t * sw * sh;
        for y in 0..sh {
            let dy = (y as f64) - sy;
            for x in 0..sw {
                let dx = (x as f64) - sx;
                stack[off + y * sw + x] += (220.0 * det_exp(-(dx * dx + dy * dy) / 3.0)) as f32;
            }
        }
    }
    let stack_rep = analyze_casa_motility_from_stack(
        &stack,
        sf,
        sw,
        sh,
        &CasaStackParams {
            casa: CasaParams {
                fps: 20.0,
                pixel_size_um: 1.0,
                ..CasaParams::default()
            },
            max_link_dist_px: 10.0,
            ..CasaStackParams::default()
        },
    )
    .unwrap();
    assert_eq!(stack_rep.track_count, 1);
    assert!(det_fabs(stack_rep.mean_vsl_um_s - 50.0) / 50.0 < 0.02);
    assert!(det_fabs(stack_rep.pct_progressive - 100.0) < 1e-6);
}

// ---------------------------------------------------------------------------
// 8. Dendritic Spine Typing (4/4 Classes + Density per 10 um)
// ---------------------------------------------------------------------------

#[test]
fn physiology_dendritic_spines_4_of_4_classes_and_density() {
    let w = 200usize;
    let h = 110usize;
    let mut mask = vec![0u8; w * h];

    // Horizontal dendrite shaft: x in 20..=180 (length = 160 px = 16.0 um at 0.1 um/px),
    // half-width = 6 px -> y in 60..=72 (centerline y = 66)
    for y in 60..=72 {
        for x in 20..=180 {
            mask[y * w + x] = 1;
        }
    }

    // 1. Mushroom spine at x = 45: narrow neck (width 3 px, length 10 px: y=50..=59) +
    //    large circular head (radius 5.5 px -> diameter 11 px = 1.1 um) centered at (45, 46)
    for y in 49..=59 {
        for x in 44..=46 {
            mask[y * w + x] = 1;
        }
    }
    for y in 0..h {
        for x in 0..w {
            if det_hypot((x as f64) - 45.0, (y as f64) - 45.0) <= 5.5 {
                mask[y * w + x] = 1;
            }
        }
    }

    // 2. Stubby spine at x = 85: short wide bump (width 8 px, height 6 px: y=54..=59)
    for y in 54..=59 {
        for x in 81..=88 {
            mask[y * w + x] = 1;
        }
    }

    // 3. Thin spine at x = 125: slender neck (width 2 px, length 11 px: y=49..=59) +
    //    small head (diameter 4.5 px = 0.45 um < 0.6 um mushroom cutoff) centered at (125, 48)
    for y in 49..=59 {
        for x in 125..=126 {
            mask[y * w + x] = 1;
        }
    }
    for y in 46..=49 {
        for x in 124..=127 {
            mask[y * w + x] = 1;
        }
    }

    // 4. Filopodia at x = 160: long uniform thin protrusion (width 3 px, length 26 px: y=34..=59)
    for y in 34..=59 {
        for x in 159..=161 {
            mask[y * w + x] = 1;
        }
    }

    let rep = analyze_dendritic_spines(
        &mask,
        None,
        w,
        h,
        &DendriticSpineParams {
            pixel_size_um: 0.1,
            ..DendriticSpineParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.spine_count, 4, "spines: {:?}", rep.spines);
    assert_eq!(rep.mushroom_count, 1, "spines: {:?}", rep.spines);
    assert_eq!(rep.stubby_count, 1, "spines: {:?}", rep.spines);
    assert_eq!(rep.thin_count, 1, "spines: {:?}", rep.spines);
    assert_eq!(rep.filopodia_count, 1, "spines: {:?}", rep.spines);

    // Check spatial ordering of types left-to-right
    let mut by_x = rep.spines.clone();
    by_x.sort_by(|a, b| a.base_xy[0].total_cmp(&b.base_xy[0]));
    assert_eq!(by_x[0].spine_type, DendriticSpineType::Mushroom);
    assert_eq!(by_x[1].spine_type, DendriticSpineType::Stubby);
    assert_eq!(by_x[2].spine_type, DendriticSpineType::Thin);
    assert_eq!(by_x[3].spine_type, DendriticSpineType::Filopodia);

    // Density per 10 um: 4 spines over ~15–16 um shaft => ~2.5–2.7 spines / 10 um
    assert!(
        rep.density_per_10um > 2.0 && rep.density_per_10um < 3.2,
        "density_per_10um = {:.2}",
        rep.density_per_10um
    );
}

// ---------------------------------------------------------------------------
// 9. Miniscope CNMF-Lite (Overlapping Neuron Demixing r > 0.95)
// ---------------------------------------------------------------------------

#[test]
fn physiology_miniscope_cnmf_demixes_overlapping_neurons_r_gt_095() {
    let w = 28usize;
    let h = 28usize;
    let frames = 140usize;

    // 3 neurons: Neurons 0 & 1 OVERLAP heavily (centers only 5 px apart, sigma = 2.3 px!),
    // Neuron 2 is isolated. Each has an independent sparse exponential-decay calcium trace.
    let centers: [(f64, f64); 3] = [(10.0, 14.0), (15.0, 14.0), (14.0, 22.0)];
    let spike_trains: [&[usize]; 3] = [&[12, 44, 78, 112], &[24, 58, 92, 124], &[18, 66, 102]];

    let mut true_traces = vec![vec![0.0_f64; frames]; 3];
    for (trace, spikes) in true_traces.iter_mut().zip(spike_trains.iter()) {
        for &sp in *spikes {
            for (t, slot) in trace.iter_mut().enumerate().skip(sp) {
                let dt = (t - sp) as f64;
                *slot += 180.0 * det_exp(-dt / 6.0);
            }
        }
    }

    let mut footprints = vec![vec![0.0_f64; w * h]; 3];
    for (k, &(cx, cy)) in centers.iter().enumerate() {
        for y in 0..h {
            let dy = (y as f64) - cy;
            for x in 0..w {
                let dx = (x as f64) - cx;
                let g = det_exp(-(dx * dx + dy * dy) / (2.0 * 2.3 * 2.3));
                footprints[k][y * w + x] = if g > 0.02 { g } else { 0.0 };
            }
        }
    }

    let mut rng = deterministic_rng(7701);
    let mut stack = vec![0.0_f32; frames * w * h];
    for t in 0..frames {
        let neuropil_t = 1.0 + 0.08 * det_sin(TAU * (t as f64) / 70.0);
        let off = t * w * h;
        for y in 0..h {
            for x in 0..w {
                let p = y * w + x;
                let bg = (80.0 + 0.6 * (x as f64) + 0.4 * (y as f64)) * neuropil_t;
                let mut sig = bg;
                for (fp, tr) in footprints.iter().zip(true_traces.iter()) {
                    sig += fp[p] * tr[t];
                }
                sig += 3.5 * next_normal_f64(&mut rng);
                stack[off + p] = sig.max(0.0) as f32;
            }
        }
    }

    let rep = extract_miniscope_footprints(
        &stack,
        frames,
        w,
        h,
        &MiniscopeCnmfParams {
            max_components: 8,
            min_corr: 0.45,
            min_pnr: 4.0,
            neuron_radius_px: 3,
            max_iters: 45,
            ..MiniscopeCnmfParams::default()
        },
    )
    .unwrap();

    assert_eq!(
        rep.component_count, 3,
        "expected 3 demixed neurons, found {}",
        rep.component_count
    );
    assert!(rep.explained_variance_ratio > 0.90);

    // Match each ground-truth neuron to its closest extracted component and verify trace Pearson r > 0.95
    for (k, &(tx, ty)) in centers.iter().enumerate() {
        let best = rep
            .components
            .iter()
            .min_by(|a, b| {
                det_hypot(a.centroid_xy[0] - tx, a.centroid_xy[1] - ty)
                    .total_cmp(&det_hypot(b.centroid_xy[0] - tx, b.centroid_xy[1] - ty))
            })
            .unwrap();
        let dist = det_hypot(best.centroid_xy[0] - tx, best.centroid_xy[1] - ty);
        assert!(dist < 1.5, "neuron {k} centroid offset {dist:.2} px");
        let r = pearson_r(&best.df_f0, &true_traces[k]);
        assert!(
            r > 0.95,
            "overlapping neuron {k} demixed trace Pearson r = {r:.4} (expected > 0.95)"
        );
    }
}

// ---------------------------------------------------------------------------
// 10. Plant Root & Leaf Pathology (< 3% error)
// ---------------------------------------------------------------------------

#[test]
fn physiology_plant_root_and_leaf_accuracy() {
    // Part A: Root image (200x120, 0.1 mm/px)
    // Primary taproot: horizontal x=20..=140 (length = 120 px = 12.0 mm), thickness = 11 px = 1.1 mm (class [1.0, 2.0))
    // Lateral fine root: vertical y=60..=110 (length ~ 45 px beyond taproot edge = 4.5 mm), thickness = 3 px = 0.3 mm (class [0.0, 0.5))
    let rw = 200usize;
    let rh = 120usize;
    let mut root_img = vec![240.0_f32; rw * rh];
    // Taproot y in 45..=55 (11 px thick), x in 20..=140
    for y in 45..=55 {
        for x in 20..=140 {
            root_img[y * rw + x] = 30.0;
        }
    }
    // Fine lateral root x in 79..=81 (3 px thick), y in 56..=105 (50 px long -> centerline ~55 px from y=50)
    for y in 56..=105 {
        for x in 79..=81 {
            root_img[y * rw + x] = 30.0;
        }
    }
    // True centerline total length: horizontal (120 px, slightly shortened at open ends by ~5 px each from thinning of 11-px bar?
    // Wait: let's test an elongated thin+coarse root where length >> width so end-erosion is < 2%!)
    let rw2 = 240usize;
    let rh2 = 120usize;
    let mut root2 = vec![240.0_f32; rw2 * rh2];
    // Coarse root: x in 10..=210 (length = 200 px = 20.0 mm), thickness = 7 px (y=27..=33, d = 0.7 mm in [0.5, 1.0))
    for y in 27..=33 {
        for x in 10..=210 {
            root2[y * rw2 + x] = 25.0;
        }
    }
    // Fine root: x in 10..=210 (length = 200 px = 20.0 mm), thickness = 3 px (y=79..=81, d = 0.3 mm in [0.0, 0.5))
    for y in 79..=81 {
        for x in 10..=210 {
            root2[y * rw2 + x] = 25.0;
        }
    }
    let _ = root_img;

    // Part B: RGB Leaf on white studio background (100x100)
    // Leaf occupies [10..90) x [10..90) = 6400 px:
    // - 70% healthy green (56 rows: y=10..66) -> RGB(40, 155, 45)
    // - 20% yellow chlorosis (16 rows: y=66..82) -> RGB(220, 200, 30)
    // - 10% brown necrosis (8 rows: y=82..90) -> RGB(115, 65, 30)
    let lw = 100usize;
    let lh = 100usize;
    let mut leaf_rgb = vec![250u8; lw * lh * 3];
    for y in 10..90 {
        for x in 10..90 {
            let off = (y * lw + x) * 3;
            let (r, g, b) = if y < 66 {
                (40u8, 155u8, 45u8)
            } else if y < 82 {
                (220u8, 200u8, 30u8)
            } else {
                (115u8, 65u8, 30u8)
            };
            leaf_rgb[off] = r;
            leaf_rgb[off + 1] = g;
            leaf_rgb[off + 2] = b;
        }
    }

    let rep = analyze_plant_morphology(
        Some(&root2),
        rw2,
        rh2,
        Some(&leaf_rgb),
        lw,
        lh,
        &PlantMorphologyParams {
            pixel_size_mm: 0.1,
            ..PlantMorphologyParams::default()
        },
    )
    .unwrap();

    let rrep = rep.root.as_ref().unwrap();
    // True combined root length = 40.0 mm
    let len_err = det_fabs(rrep.total_length_mm - 40.0) / 40.0;
    assert!(
        len_err < 0.03,
        "root total length {:.2} mm deviated {:.2}% (>= 3%) from 40.0 mm",
        rrep.total_length_mm,
        len_err * 100.0
    );
    // Class 0 ([0.0, 0.5) mm) should hold ~50% (fine 0.3 mm root), Class 1 ([0.5, 1.0) mm) ~50% (0.7 mm root)
    assert!(det_fabs(rrep.diameter_classes[0].length_pct - 50.0) < 4.0);
    assert!(det_fabs(rrep.diameter_classes[1].length_pct - 50.0) < 4.0);

    let lrep = rep.leaf.as_ref().unwrap();
    assert_eq!(lrep.leaf_area_px, 6400);
    assert!(det_fabs(lrep.healthy_pct - 70.0) < 0.5);
    assert!(det_fabs(lrep.diseased_pct - 30.0) < 0.5);
    assert!(det_fabs(lrep.chlorotic_pct - 20.0) < 0.5);
    assert!(det_fabs(lrep.necrotic_pct - 10.0) < 0.5);
}

// ---------------------------------------------------------------------------
// 11. Microfluidic Droplets & Exact Cell Encapsulation (0, 1, 2+)
// ---------------------------------------------------------------------------

#[test]
fn physiology_microfluidic_droplets_cv_and_exact_encapsulation() {
    let w = 180usize;
    let h = 180usize;
    let mut drop_img = vec![10.0_f32; w * h];
    let mut cell_img = vec![5.0_f32; w * h];

    // 3x3 grid of 9 monodisperse droplets (radius 15 px -> diameter = 30 um at 1 um/px)
    // Top-left pair intentionally touches slightly (spacing 29 px < 30 px) to test watershed split!
    let d_centers: [(f64, f64, usize); 9] = [
        (35.0, 35.0, 0),
        (64.0, 35.0, 1), // touches (35, 35)
        (125.0, 35.0, 2),
        (35.0, 90.0, 0),
        (90.0, 90.0, 1),
        (145.0, 90.0, 1),
        (35.0, 145.0, 0),
        (90.0, 145.0, 1),
        (145.0, 145.0, 2),
    ];

    for &(cx, cy, n_cells) in &d_centers {
        paint_disk_f32(&mut drop_img, w, h, cx, cy, 15.0, 220.0);
        if n_cells == 1 {
            paint_disk_f32(&mut cell_img, w, h, cx, cy, 3.0, 250.0);
        } else if n_cells == 2 {
            paint_disk_f32(&mut cell_img, w, h, cx - 5.5, cy, 2.8, 250.0);
            paint_disk_f32(&mut cell_img, w, h, cx + 5.5, cy, 2.8, 250.0);
        }
    }

    let rep = analyze_microfluidic_droplets(
        &drop_img,
        Some(&cell_img),
        w,
        h,
        &MicrofluidicDropletParams {
            pixel_size_um: 1.0,
            dark_droplets: false,
            watershed_split: true,
            h_maxima_px: 1.5,
            min_droplet_area_px: 50,
            ..MicrofluidicDropletParams::default()
        },
    )
    .unwrap();

    assert_eq!(rep.droplet_count, 9);
    assert!(
        det_fabs(rep.mean_diameter_um - 30.0) / 30.0 < 0.03,
        "mean droplet diameter {:.2} um vs 30.0 um",
        rep.mean_diameter_um
    );
    assert!(
        rep.diameter_cv_pct < 3.0,
        "monodisperse CV% = {:.2}%",
        rep.diameter_cv_pct
    );

    let enc = rep.encapsulation.as_ref().unwrap();
    assert_eq!(enc.empty_droplets, 3);
    assert_eq!(enc.single_cell_droplets, 4);
    assert_eq!(enc.multi_cell_droplets, 2);
    assert_eq!(enc.total_encapsulated_cells, 8);
    assert_eq!(enc.unassigned_cells, 0);
    assert_eq!(enc.histogram, vec![3, 4, 2]);
}

// ---------------------------------------------------------------------------
// 12. Sessile-Drop Contact Angle (< 2 deg on Acute & Obtuse Drops)
// ---------------------------------------------------------------------------

#[test]
fn physiology_contact_angle_acute_and_obtuse_within_2_deg() {
    let w = 200usize;
    let h = 160usize;
    let baseline_y = 128.0;

    for &(true_deg, radius, with_sub) in &[
        (45.0_f64, 52.0_f64, true),
        (65.0, 48.0, true),
        (90.0, 44.0, true),
        (120.0, 42.0, true),
        (140.0, 40.0, true),
        (60.0, 46.0, false),
        (130.0, 40.0, false),
    ] {
        let img = render_sessile_drop(w, h, true_deg, radius, baseline_y, with_sub, false);
        let rep = analyze_contact_angle(&img, w, h, &ContactAngleParams::default()).unwrap();

        let err_mean = det_fabs(rep.mean_contact_angle_deg - true_deg);
        let err_left = det_fabs(rep.left_contact_angle_deg - true_deg);
        let err_right = det_fabs(rep.right_contact_angle_deg - true_deg);
        assert!(
            err_mean < 2.0 && err_left < 2.0 && err_right < 2.0,
            "angle {true_deg}° (sub={with_sub}): mean={:.2}° left={:.2}° right={:.2}° base_y={:.2} rmse={:.3}",
            rep.mean_contact_angle_deg,
            rep.left_contact_angle_deg,
            rep.right_contact_angle_deg,
            rep.baseline_y_px,
            rep.fit_rmse_px
        );
    }
}

// ---------------------------------------------------------------------------
// 13. NaN / Inf / Degenerate Input Safety Across All Assays
// ---------------------------------------------------------------------------

#[test]
fn em_and_physiology_nan_and_degenerate_safety() {
    let w = 24usize;
    let h = 24usize;
    let n = w * h;
    let mut dirty = vec![0.0_f32; n];
    dirty[0] = f32::NAN;
    dirty[1] = f32::INFINITY;
    dirty[2] = f32::NEG_INFINITY;

    // EM Mitochondria empty mask
    let empty_u32 = vec![0u32; n];
    let empty_u8 = vec![0u8; n];
    let mrep = analyze_em_mitochondria(&empty_u32, Some(&empty_u8), w, h, &EmMitoParams::default())
        .unwrap();
    assert_eq!(mrep.mitochondria_count, 0);
    assert!(!mrep.has_er_mask);

    // Myelin empty
    let grep = analyze_myelin_gratio(&empty_u32, &empty_u32, w, h, &MyelinGRatioParams::default())
        .unwrap();
    assert_eq!(grep.fiber_count, 0);

    // Vesicles dirty/constant
    let vrep = analyze_vesicles_nanoparticles(&dirty, w, h, &VesicleNanoparticleParams::default())
        .unwrap();
    assert_eq!(vrep.particle_count, 0);

    // FFT dirty/constant
    let frep = analyze_fft_d_spacing(&dirty, w, h, &FftDSpacingParams::default()).unwrap();
    assert!(frep.peaks.is_empty());
    assert!(frep.primary_d_spacing_nm.is_none());

    // Beat kinetics constant/dirty stack
    let mut dirty_stack = vec![10.0_f32; 8 * n];
    dirty_stack[0] = f32::NAN;
    dirty_stack[5] = f32::INFINITY;
    let brep =
        analyze_beat_kinetics(&dirty_stack, 8, w, h, &BeatKineticsParams::default()).unwrap();
    assert_eq!(brep.beat_count, 0);
    assert!(brep.bpm.is_finite());

    // Arena constant/dirty stack
    let arep = analyze_arena_behavior(&dirty_stack, 8, w, h, &[], &ArenaBehaviorParams::default())
        .unwrap();
    assert!(arep.total_distance_cm.is_finite());

    // CASA empty tracks
    let crep = analyze_casa_motility(&[], &CasaParams::default()).unwrap();
    assert_eq!(crep.track_count, 0);

    // Dendritic spines empty mask
    let srep =
        analyze_dendritic_spines(&empty_u8, None, w, h, &DendriticSpineParams::default()).unwrap();
    assert_eq!(srep.spine_count, 0);

    // Miniscope CNMF constant/dirty stack -> 0 components, no NaN
    let cnrep =
        extract_miniscope_footprints(&dirty_stack, 8, w, h, &MiniscopeCnmfParams::default())
            .unwrap();
    assert_eq!(cnrep.component_count, 0);
    assert!(cnrep.explained_variance_ratio.is_finite());

    // Plant constant/dirty root
    let prep = analyze_plant_morphology(
        Some(&dirty),
        w,
        h,
        None,
        0,
        0,
        &PlantMorphologyParams::default(),
    )
    .unwrap();
    assert_eq!(prep.root.unwrap().total_length_mm, 0.0);

    // Microfluidic droplets dirty
    let drep = analyze_microfluidic_droplets(
        &dirty,
        Some(&dirty),
        w,
        h,
        &MicrofluidicDropletParams::default(),
    )
    .unwrap();
    assert_eq!(drep.droplet_count, 0);

    // Contact angle zero-contrast cleanly errors
    assert!(analyze_contact_angle(&dirty, w, h, &ContactAngleParams::default()).is_err());
}

// ---------------------------------------------------------------------------
// 14. Deterministic Golden SHA-256 Fixture (Pinned 0-Bit Native <-> WASM Parity)
// ---------------------------------------------------------------------------

#[test]
fn em_and_physiology_golden_sha256_native_wasm_parity() {
    // Fixture 1: EM Mitochondria + ER (64x64)
    let mut m_mask = vec![0u32; 64 * 64];
    let mut er_mask = vec![0u8; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            let dx = (x as f64) - 32.0;
            let dy = (y as f64) - 24.0;
            if (dx / 14.0) * (dx / 14.0) + (dy / 6.0) * (dy / 6.0) <= 1.0 {
                m_mask[y * 64 + x] = 1;
            }
            if (34..=37).contains(&y) && (20..=44).contains(&x) {
                er_mask[y * 64 + x] = 1;
            }
        }
    }
    let mito_rep = analyze_em_mitochondria(
        &m_mask,
        Some(&er_mask),
        64,
        64,
        &EmMitoParams {
            nm_per_px: 5.0,
            er_contact_threshold_nm: 30.0,
            min_area_px: 10,
        },
    )
    .unwrap();

    // Fixture 2: Myelin g-Ratio (64x64)
    let mut ax = vec![0u32; 64 * 64];
    let mut my = vec![0u32; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            let r = det_hypot((x as f64) - 32.0, (y as f64) - 32.0);
            if r <= 12.0 {
                ax[y * 64 + x] = 1;
            } else if r <= 18.0 {
                my[y * 64 + x] = 1;
            }
        }
    }
    let myelin_rep = analyze_myelin_gratio(
        &ax,
        &my,
        64,
        64,
        &MyelinGRatioParams {
            nm_per_px: 10.0,
            ..MyelinGRatioParams::default()
        },
    )
    .unwrap();

    // Fixture 3: Vesicles / Nanoparticles (64x64, quantized)
    let mut ves = vec![220.0_f32; 64 * 64];
    paint_disk_f32(&mut ves, 64, 64, 20.0, 32.0, 7.0, 40.0);
    paint_disk_f32(&mut ves, 64, 64, 44.0, 32.0, 7.0, 40.0);
    let ves_rep = analyze_vesicles_nanoparticles(
        &ves,
        64,
        64,
        &VesicleNanoparticleParams {
            nm_per_px: 2.0,
            gaussian_smooth_sigma: 0.5,
            min_area_px: 20,
            ..VesicleNanoparticleParams::default()
        },
    )
    .unwrap();

    // Fixture 4: FFT d-spacing (64x64 quantized cosine lattice)
    let mut lat = vec![0.0_f32; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            let v = 100.0 + 40.0 * det_cos(TAU * (x as f64) / 6.0);
            lat[y * 64 + x] = quant1024(v) as f32;
        }
    }
    let fft_rep = analyze_fft_d_spacing(
        &lat,
        64,
        64,
        &FftDSpacingParams {
            nm_per_px: 0.05,
            ..FftDSpacingParams::default()
        },
    )
    .unwrap();

    // Fixture 5: CASA Motility (quantized sinusoidal track)
    let casa_pts: Vec<CasaTrackPointInput> = (0..31)
        .map(|t| CasaTrackPointInput {
            frame: t,
            x_px: quant1024((t as f64) * 1.5),
            y_px: quant1024(20.0 + 3.0 * det_sin(TAU * (t as f64) / 5.0)),
        })
        .collect();
    let casa_rep = analyze_casa_motility(
        &[CasaTrackInput {
            track_id: 1,
            points: casa_pts,
        }],
        &CasaParams {
            fps: 50.0,
            pixel_size_um: 1.0,
            vap_smooth_window: 5,
            ..CasaParams::default()
        },
    )
    .unwrap();

    // Fixture 6: Sessile-Drop Contact Angle (120x96 quantized 115 deg obtuse drop)
    let drop_img = render_sessile_drop(120, 96, 115.0, 28.0, 76.0, true, true);
    let ca_rep = analyze_contact_angle(&drop_img, 120, 96, &ContactAngleParams::default()).unwrap();

    // Fixture 7: Miniscope CNMF-lite (16x16x40 quantized 2-neuron movie)
    let mut mini = vec![0.0_f32; 40 * 16 * 16];
    for t in 0..40 {
        let c0 = if t >= 6 {
            160.0 * det_exp(-((t - 6) as f64) / 4.0)
        } else {
            0.0
        };
        let c1 = if t >= 22 {
            160.0 * det_exp(-((t - 22) as f64) / 4.0)
        } else {
            0.0
        };
        for y in 0..16 {
            for x in 0..16 {
                let g0 = det_exp(-(((x as f64) - 5.0).powi(2) + ((y as f64) - 8.0).powi(2)) / 5.0);
                let g1 = det_exp(-(((x as f64) - 10.0).powi(2) + ((y as f64) - 8.0).powi(2)) / 5.0);
                let val = 50.0 + g0 * c0 + g1 * c1;
                mini[t * 256 + y * 16 + x] = quant1024(val) as f32;
            }
        }
    }
    let mini_rep = extract_miniscope_footprints(
        &mini,
        40,
        16,
        16,
        &MiniscopeCnmfParams {
            max_components: 4,
            min_corr: 0.4,
            min_pnr: 3.0,
            neuron_radius_px: 2,
            max_iters: 25,
            ..MiniscopeCnmfParams::default()
        },
    )
    .unwrap();

    // Pinned 0-bit golden SHA-256 hashes (matched identically in Vitest WASM parity suite)
    assert_eq!(
        mito_rep.report_sha256,
        "4d502b16555b1a91e0638a7aa46df349e42469edd1a1271355b59f8fece65e3e"
    );
    assert_eq!(
        myelin_rep.report_sha256,
        "56ce27d610266e52ee37803cd769f22d481b8ec702cb54a6775e60c4255fab06"
    );
    assert_eq!(
        ves_rep.labels_sha256,
        "00aea6fde3f1130d06645115890ff29011671a95759daff5ebe9c1baa19fdd6d"
    );
    assert_eq!(
        ves_rep.report_sha256,
        "bfbe40bd3edb17ef3c6d2d576116a57ddcc7d81cbc457acabf44b274dda6210e"
    );
    assert_eq!(
        fft_rep.report_sha256,
        "753497831808f52762219eb3b7a10da6fed9c85ca90b9be0dbfc302a44923f49"
    );
    assert_eq!(
        casa_rep.report_sha256,
        "219f390f3436774f65281f96c555958c2dbeb720cae07fcabe3503731526c819"
    );
    assert_eq!(
        ca_rep.report_sha256,
        "24a038cd5a24994d5ae6709b856a74397f0885cd841d0440402790cf72e0d058"
    );
    assert_eq!(
        mini_rep.report_sha256,
        "807045a9d0ec5a534b2949f0b19a63e937c6e8e55386ec2ebef0897237b5b3a4"
    );

    // Deterministic replay check
    let ca_rep2 =
        analyze_contact_angle(&drop_img, 120, 96, &ContactAngleParams::default()).unwrap();
    assert_eq!(ca_rep.report_sha256, ca_rep2.report_sha256);
    assert_eq!(mito_rep.mitochondria_count, 1);
    assert_eq!(myelin_rep.fiber_count, 1);
    assert_eq!(ves_rep.particle_count, 2);
    assert!(fft_rep.primary_d_spacing_nm.is_some());
    assert_eq!(casa_rep.track_count, 1);
    assert!(det_fabs(ca_rep.mean_contact_angle_deg - 115.0) < 2.0);
    assert_eq!(mini_rep.component_count, 2);
}
