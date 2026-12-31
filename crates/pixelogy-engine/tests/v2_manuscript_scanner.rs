//! Adversarial fault-injection, 0%-false-positive, edge-case safety, and Native<->WASM
//! golden SHA-256 parity tests for Wave V2-3 Track 3A (`manuscript_scanner`).

use pixelogy_engine::integrity::{
    run_integrity_audit, AuditChannelDisplay, AuditPanel, AuditQuantInfo, IntegrityAuditInput,
    JournalProfile, PanelModality,
};
use pixelogy_engine::manuscript_scanner::{
    apply_dihedral_transform, detect_blot_splice_seams, scan_manuscript_panels, BBox2D,
    DihedralTransform, ManuscriptPanelInput, ManuscriptScanParams, MatchKind, SeamOrientation,
    SpliceSeamParams,
};
use pixelogy_engine::math::{det_cos, det_exp, det_sin, PI, SQRT_2};

/// Pure 32-bit LCG identical across Rust native and TypeScript/JS Vitest for 0-bit parity.
struct ParityLcg {
    state: u32,
}

impl ParityLcg {
    fn new(seed: u32) -> Self {
        Self { state: seed }
    }

    fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    /// Uniform in `[0.0, 1.0)`.
    fn next_unit(&mut self) -> f64 {
        (self.next_u32() as f64) / 4_294_967_296.0
    }

    /// Zero-mean pseudo-Gaussian via Irwin-Hall (sum of 6 uniforms - 3.0), std ≈ 0.707.
    fn next_approx_normal(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..6 {
            s += self.next_unit();
        }
        (s - 3.0) * SQRT_2
    }
}

/// Generate a rich, non-periodic, uncorrelated synthetic fluorescence microscopy panel
/// with randomized cellular blobs, filaments, and fine texture driven strictly by `seed`.
fn make_microscopy_panel(width: usize, height: usize, seed: u32) -> Vec<f64> {
    let mut rng = ParityLcg::new(seed);
    let mut img = vec![18.0_f64; width * height];

    // Add 35 distinct anisotropic Gaussian cells/nuclei
    let num_cells = ((width * height) / 450).clamp(18, 80);
    let mut cells = Vec::with_capacity(num_cells);
    for _ in 0..num_cells {
        let cx = 6.0 + rng.next_unit() * ((width.saturating_sub(12)).max(1) as f64);
        let cy = 6.0 + rng.next_unit() * ((height.saturating_sub(12)).max(1) as f64);
        let sx = 3.0 + rng.next_unit() * 6.5;
        let sy = 3.0 + rng.next_unit() * 6.5;
        let amp = 45.0 + rng.next_unit() * 140.0;
        let theta = rng.next_unit() * PI;
        cells.push((cx, cy, sx, sy, amp, det_cos(theta), det_sin(theta)));
    }

    // Add 6 multi-frequency waves with random phases for fine cytoplasmic texture
    let mut waves = Vec::with_capacity(6);
    for _ in 0..6 {
        let kx = (rng.next_unit() - 0.5) * 0.7;
        let ky = (rng.next_unit() - 0.5) * 0.7;
        let ph = rng.next_unit() * 2.0 * PI;
        let amp = 6.0 + rng.next_unit() * 10.0;
        waves.push((kx, ky, ph, amp));
    }

    for y in 0..height {
        let yf = y as f64;
        for x in 0..width {
            let xf = x as f64;
            let mut val = 20.0 + 3.5 * rng.next_approx_normal();
            for &(kx, ky, ph, amp) in &waves {
                val += amp * det_sin(kx * xf + ky * yf + ph);
            }
            for &(cx, cy, sx, sy, amp, ct, st) in &cells {
                let dx = xf - cx;
                let dy = yf - cy;
                let rx = dx * ct + dy * st;
                let ry = -dx * st + dy * ct;
                let e = (rx * rx) / (2.0 * sx * sx) + (ry * ry) / (2.0 * sy * sy);
                if e < 8.0 {
                    val += amp * det_exp(-e);
                }
            }
            img[y * width + x] = val.max(0.0);
        }
    }
    img
}

/// Generate a realistic un-spliced multi-lane Western blot with distinct lane shapes,
/// gentle membrane lighting, and independent camera noise.
fn make_clean_western_blot(
    width: usize,
    height: usize,
    bg_level: f64,
    noise_sigma: f64,
    seed: u32,
) -> Vec<f64> {
    let mut rng = ParityLcg::new(seed);
    let mut img = vec![0.0_f64; width * height];

    // 5 lanes with distinct band heights, widths, y-positions, and slight tilt
    let lanes: [(f64, f64, f64, f64, f64, f64); 5] = [
        (
            width as f64 * 0.14,
            height as f64 * 0.44,
            9.0,
            4.2,
            130.0,
            0.08,
        ),
        (
            width as f64 * 0.32,
            height as f64 * 0.48,
            10.5,
            5.1,
            165.0,
            -0.05,
        ),
        (
            width as f64 * 0.50,
            height as f64 * 0.42,
            8.2,
            3.8,
            110.0,
            0.04,
        ),
        (
            width as f64 * 0.68,
            height as f64 * 0.51,
            11.2,
            4.9,
            150.0,
            -0.09,
        ),
        (
            width as f64 * 0.86,
            height as f64 * 0.46,
            9.6,
            4.4,
            140.0,
            0.06,
        ),
    ];

    for y in 0..height {
        let yf = y as f64;
        for x in 0..width {
            let xf = x as f64;
            // Gentle smooth illumination gradient across membrane
            let shading =
                3.5 * det_sin(PI * xf / (width as f64)) + 2.0 * (yf / (height as f64) - 0.5);
            let mut val = bg_level + shading + noise_sigma * rng.next_approx_normal();
            for &(lx, ly, sx, sy, amp, tilt) in &lanes {
                let dx = xf - lx;
                let dy = yf - (ly + tilt * dx);
                let e = (dx * dx) / (2.0 * sx * sx) + (dy * dy) / (2.0 * sy * sy);
                if e < 9.0 {
                    val -= amp * det_exp(-e);
                }
            }
            img[y * width + x] = val;
        }
    }
    img
}

#[allow(clippy::too_many_arguments)]
fn copy_rect(
    src: &[f64],
    src_w: usize,
    sx: usize,
    sy: usize,
    rw: usize,
    rh: usize,
    dst: &mut [f64],
    dst_w: usize,
    dx: usize,
    dy: usize,
    gain: f64,
    offset: f64,
) {
    for y in 0..rh {
        for x in 0..rw {
            dst[(dy + y) * dst_w + (dx + x)] = src[(sy + y) * src_w + (sx + x)] * gain + offset;
        }
    }
}

#[test]
fn test_adversarial_100pct_recall_all_8_dihedrals_cross_panel_and_cross_folder() {
    let w = 112;
    let h = 96;
    let src_pixels = make_microscopy_panel(w, h, 1001);

    for (idx, &op) in DihedralTransform::ALL.iter().enumerate() {
        let (mut transformed, tw, th) = apply_dihedral_transform(&src_pixels, w, h, op).unwrap();
        // Also apply brightness/contrast rescaling to prove photometric invariance
        let gain = 1.25 + 0.05 * (idx as f64);
        let offset = 15.0 + 3.0 * (idx as f64);
        for v in &mut transformed {
            *v = *v * gain + offset;
        }

        let p_src = ManuscriptPanelInput::new("fig1_a", w, h, src_pixels.clone())
            .with_folder("manuscript_dir_A")
            .with_splice_check(false);
        let p_dst = ManuscriptPanelInput::new(format!("fig2_{}", op.as_str()), tw, th, transformed)
            .with_folder("manuscript_dir_B")
            .with_splice_check(false);

        let report = scan_manuscript_panels(&[p_src, p_dst], &ManuscriptScanParams::default())
            .expect("scan must succeed");

        assert!(
            !report.matches.is_empty(),
            "missed cross-folder duplicate for transform {:?}",
            op
        );
        let m = &report.matches[0];
        assert_eq!(m.source_panel_id, "fig1_a");
        assert_eq!(m.transform, op, "wrong transform recovered for {:?}", op);
        assert!(m.is_cross_folder, "cross-folder flag must be true");
        assert!(
            m.ncc > 0.995,
            "expected NCC > 0.995 for {:?}, got {}",
            op,
            m.ncc
        );
        assert_eq!(m.source_bbox, BBox2D::new(0, 0, w, h));
        assert_eq!(m.target_bbox, BBox2D::new(0, 0, tw, th));
        if op == DihedralTransform::Identity {
            assert_eq!(m.kind, MatchKind::ExactDuplicate);
        } else {
            assert_eq!(m.kind, MatchKind::TransformedDuplicate);
        }
        assert_eq!(report.summary.cross_folder_matches, 1);
        assert!(!report.summary.clean);
    }
}

#[test]
fn test_adversarial_partial_crop_overlaps_unaligned_and_rotated() {
    let w = 144;
    let h = 144;
    let panel_a = make_microscopy_panel(w, h, 2001);
    let mut panel_b = make_microscopy_panel(w, h, 2002);
    let mut panel_c = make_microscopy_panel(w, h, 2003);

    // 1) Non-grid-aligned identity partial crop (52×44) with affine contrast shift
    let src_crop_1 = BBox2D::new(19, 27, 52, 44);
    let dst_crop_1 = BBox2D::new(71, 53, 52, 44);
    copy_rect(
        &panel_a,
        w,
        src_crop_1.x,
        src_crop_1.y,
        src_crop_1.width,
        src_crop_1.height,
        &mut panel_b,
        w,
        dst_crop_1.x,
        dst_crop_1.y,
        1.15,
        12.0,
    );

    // 2) Non-grid-aligned Rot90 partial crop (52×44 -> 44×52) pasted into Panel C
    let src_crop_2 = BBox2D::new(67, 17, 52, 44);
    let mut crop_buf = vec![0.0_f64; src_crop_2.width * src_crop_2.height];
    for y in 0..src_crop_2.height {
        for x in 0..src_crop_2.width {
            crop_buf[y * src_crop_2.width + x] =
                panel_a[(src_crop_2.y + y) * w + (src_crop_2.x + x)];
        }
    }
    let (rot_crop, rw, rh) = apply_dihedral_transform(
        &crop_buf,
        src_crop_2.width,
        src_crop_2.height,
        DihedralTransform::Rot90,
    )
    .unwrap();
    let dst_crop_2 = BBox2D::new(23, 73, rw, rh);
    copy_rect(
        &rot_crop,
        rw,
        0,
        0,
        rw,
        rh,
        &mut panel_c,
        w,
        dst_crop_2.x,
        dst_crop_2.y,
        0.92,
        -5.0,
    );

    let panels = vec![
        ManuscriptPanelInput::new("panel_A", w, h, panel_a).with_splice_check(false),
        ManuscriptPanelInput::new("panel_B", w, h, panel_b).with_splice_check(false),
        ManuscriptPanelInput::new("panel_C", w, h, panel_c).with_splice_check(false),
    ];

    let report = scan_manuscript_panels(&panels, &ManuscriptScanParams::default()).unwrap();

    // Expect both partial crop overlaps caught with high bbox IoU & NCC
    let m_ab = report
        .matches
        .iter()
        .find(|m| m.source_panel_id == "panel_A" && m.target_panel_id == "panel_B")
        .expect("must detect unaligned partial crop between A and B");
    assert_eq!(m_ab.kind, MatchKind::PartialCropOverlap);
    assert_eq!(m_ab.transform, DihedralTransform::Identity);
    assert!(m_ab.ncc > 0.98, "expected NCC > 0.98, got {}", m_ab.ncc);
    assert!(
        m_ab.source_bbox.iou(src_crop_1) >= 0.85,
        "source bbox IoU too low: {:?} vs {:?} (iou={:.3})",
        m_ab.source_bbox,
        src_crop_1,
        m_ab.source_bbox.iou(src_crop_1)
    );
    assert!(
        m_ab.target_bbox.iou(dst_crop_1) >= 0.85,
        "target bbox IoU too low: {:?} vs {:?} (iou={:.3})",
        m_ab.target_bbox,
        dst_crop_1,
        m_ab.target_bbox.iou(dst_crop_1)
    );

    let m_ac = report
        .matches
        .iter()
        .find(|m| m.source_panel_id == "panel_A" && m.target_panel_id == "panel_C")
        .expect("must detect unaligned Rot90 partial crop between A and C");
    assert_eq!(m_ac.kind, MatchKind::PartialCropOverlap);
    assert_eq!(m_ac.transform, DihedralTransform::Rot90);
    assert!(m_ac.ncc > 0.98, "expected NCC > 0.98, got {}", m_ac.ncc);
    assert!(
        m_ac.source_bbox.iou(src_crop_2) >= 0.85,
        "Rot90 source bbox IoU too low: {:?} vs {:?} (iou={:.3})",
        m_ac.source_bbox,
        src_crop_2,
        m_ac.source_bbox.iou(src_crop_2)
    );
    assert!(
        m_ac.target_bbox.iou(dst_crop_2) >= 0.85,
        "Rot90 target bbox IoU too low: {:?} vs {:?} (iou={:.3})",
        m_ac.target_bbox,
        dst_crop_2,
        m_ac.target_bbox.iou(dst_crop_2)
    );

    // Zero false match between uncorrelated panels B and C
    let bc_matches: Vec<_> = report
        .matches
        .iter()
        .filter(|m| m.source_panel_id == "panel_B" && m.target_panel_id == "panel_C")
        .collect();
    assert!(
        bc_matches.is_empty(),
        "unexpected false positive between unrelated panels B and C: {:?}",
        bc_matches
    );
}

#[test]
fn test_adversarial_intra_panel_self_cloning_patch_and_flipped_band() {
    // Case 1: Microscopy intra-panel patch stamping (unaligned offset)
    let w = 160;
    let h = 144;
    let mut mic = make_microscopy_panel(w, h, 3001);
    let src_patch = BBox2D::new(15, 21, 44, 40);
    let dst_patch = BBox2D::new(97, 79, 44, 40);
    copy_rect(
        &mic.clone(),
        w,
        src_patch.x,
        src_patch.y,
        src_patch.width,
        src_patch.height,
        &mut mic,
        w,
        dst_patch.x,
        dst_patch.y,
        1.08,
        5.0,
    );

    // Case 2: Western blot intra-panel flipped band stamping
    let bw = 180;
    let bh = 112;
    let mut blot = make_clean_western_blot(bw, bh, 210.0, 4.5, 3002);
    let band_src = BBox2D::new(22, 34, 34, 38);
    let band_dst = BBox2D::new(118, 38, 34, 38);
    let mut band_buf = vec![0.0_f64; band_src.width * band_src.height];
    for y in 0..band_src.height {
        for x in 0..band_src.width {
            band_buf[y * band_src.width + x] = blot[(band_src.y + y) * bw + (band_src.x + x)];
        }
    }
    let (flipped_band, fw, fh) = apply_dihedral_transform(
        &band_buf,
        band_src.width,
        band_src.height,
        DihedralTransform::FlipH,
    )
    .unwrap();
    copy_rect(
        &flipped_band,
        fw,
        0,
        0,
        fw,
        fh,
        &mut blot,
        bw,
        band_dst.x,
        band_dst.y,
        1.0,
        0.0,
    );

    let panels = vec![
        ManuscriptPanelInput::new("microscopy_cloning", w, h, mic).with_splice_check(false),
        ManuscriptPanelInput::new("blot_band_cloning", bw, bh, blot).with_splice_check(false),
    ];
    let report = scan_manuscript_panels(&panels, &ManuscriptScanParams::default()).unwrap();

    let mic_clone = report
        .matches
        .iter()
        .find(|m| {
            m.source_panel_id == "microscopy_cloning" && m.target_panel_id == "microscopy_cloning"
        })
        .expect("must detect intra-panel microscopy self-clone");
    assert_eq!(mic_clone.kind, MatchKind::IntraPanelClone);
    assert!(!mic_clone.source_bbox.overlaps(mic_clone.target_bbox));
    assert!(mic_clone.ncc > 0.98);
    assert!(
        mic_clone.source_bbox.iou(src_patch) >= 0.80
            && mic_clone.target_bbox.iou(dst_patch) >= 0.80,
        "intra-panel bbox mismatch: {:?} -> {:?}",
        mic_clone.source_bbox,
        mic_clone.target_bbox
    );

    let blot_clone = report
        .matches
        .iter()
        .find(|m| {
            m.source_panel_id == "blot_band_cloning" && m.target_panel_id == "blot_band_cloning"
        })
        .unwrap_or_else(|| {
            panic!(
                "must detect intra-panel flipped Western blot band clone; matches={:?}",
                report.matches
            )
        });
    assert_eq!(blot_clone.kind, MatchKind::IntraPanelClone);
    assert_eq!(blot_clone.transform, DihedralTransform::FlipH);
    assert!(!blot_clone.source_bbox.overlaps(blot_clone.target_bbox));
    assert!(blot_clone.ncc > 0.98);
    assert_eq!(report.summary.intra_panel_matches, 2);
}

#[test]
fn test_adversarial_blot_splice_seams_vertical_horizontal_and_noise_floor() {
    let w = 160;
    let h = 128;

    // 1. Vertical intensity-step splice seam at exact x = 82
    let left_gel = make_clean_western_blot(w, h, 200.0, 3.5, 4001);
    let right_gel = make_clean_western_blot(w, h, 214.0, 3.5, 4002);
    let mut v_spliced = vec![0.0_f64; w * h];
    let x_seam = 82usize;
    for y in 0..h {
        for x in 0..w {
            v_spliced[y * w + x] = if x < x_seam {
                left_gel[y * w + x]
            } else {
                right_gel[y * w + x]
            };
        }
    }
    let v_seams = detect_blot_splice_seams(
        &v_spliced,
        w,
        h,
        "blot_v_splice",
        &SpliceSeamParams::default(),
    )
    .unwrap();
    assert!(
        v_seams
            .iter()
            .any(|s| s.orientation == SeamOrientation::Vertical && s.coordinate == x_seam),
        "expected exact vertical seam at x={}, got {:?}",
        x_seam,
        v_seams
    );
    let vs = v_seams
        .iter()
        .find(|s| s.orientation == SeamOrientation::Vertical && s.coordinate == x_seam)
        .unwrap();
    assert_eq!(vs.bbox, BBox2D::new(x_seam, 0, 1, h));
    assert!(vs.z_score >= 5.5, "low z_score: {}", vs.z_score);
    assert!(
        vs.bg_step_sigma >= 1.8,
        "low bg_step_sigma: {}",
        vs.bg_step_sigma
    );
    assert!(vs.confidence > 0.65);

    // 2. Horizontal strip-splice seam at exact y = 66
    let top_gel = make_clean_western_blot(w, h, 195.0, 3.5, 4003);
    let bot_gel = make_clean_western_blot(w, h, 212.0, 3.5, 4004);
    let mut h_spliced = vec![0.0_f64; w * h];
    let y_seam = 66usize;
    for y in 0..h {
        for x in 0..w {
            h_spliced[y * w + x] = if y < y_seam {
                top_gel[y * w + x]
            } else {
                bot_gel[y * w + x]
            };
        }
    }
    let h_seams = detect_blot_splice_seams(
        &h_spliced,
        w,
        h,
        "blot_h_splice",
        &SpliceSeamParams::default(),
    )
    .unwrap();
    assert!(
        h_seams
            .iter()
            .any(|s| s.orientation == SeamOrientation::Horizontal && s.coordinate == y_seam),
        "expected exact horizontal seam at y={}, got {:?}",
        y_seam,
        h_seams
    );
    let hs = h_seams
        .iter()
        .find(|s| s.orientation == SeamOrientation::Horizontal && s.coordinate == y_seam)
        .unwrap();
    assert_eq!(hs.bbox, BBox2D::new(0, y_seam, w, 1));
    assert!(hs.z_score >= 5.5);
    assert!(hs.bg_step_sigma >= 1.8);

    // 3. Matched-mean noise-floor (MAD step) vertical splice seam at exact x = 76
    let quiet_gel = make_clean_western_blot(w, h, 200.0, 2.0, 4005);
    let noisy_gel = make_clean_western_blot(w, h, 200.0, 8.5, 4006);
    let mut mad_spliced = vec![0.0_f64; w * h];
    let x_mad_seam = 76usize;
    for y in 0..h {
        for x in 0..w {
            mad_spliced[y * w + x] = if x < x_mad_seam {
                quiet_gel[y * w + x]
            } else {
                noisy_gel[y * w + x]
            };
        }
    }
    let mad_seams = detect_blot_splice_seams(
        &mad_spliced,
        w,
        h,
        "blot_mad_splice",
        &SpliceSeamParams::default(),
    )
    .unwrap();
    assert!(
        mad_seams
            .iter()
            .any(|s| s.orientation == SeamOrientation::Vertical
                && s.coordinate.abs_diff(x_mad_seam) <= 1),
        "expected MAD noise-floor vertical seam near x={}, got {:?}",
        x_mad_seam,
        mad_seams
    );
}

#[test]
fn test_zero_false_positives_controls_blank_ramps_and_linked_zoom_insets() {
    let w = 128;
    let h = 128;

    // 1. Six distinct uncorrelated textured microscopy panels (with shared illumination slopes)
    let mut control_panels = Vec::new();
    for i in 0..6u32 {
        let mut p = make_microscopy_panel(w, h, 5000 + i * 97);
        // Add identical smooth illumination ramp to test planar-detrending immunity
        for y in 0..h {
            for x in 0..w {
                p[y * w + x] += 0.25 * (x as f64) + 0.15 * (y as f64);
            }
        }
        control_panels.push(ManuscriptPanelInput::new(
            format!("ctrl_micro_{i}"),
            w,
            h,
            p,
        ));
    }

    // 2. Two distinct clean un-spliced Western blots
    control_panels.push(ManuscriptPanelInput::new(
        "ctrl_blot_1",
        160,
        120,
        make_clean_western_blot(160, 120, 210.0, 4.0, 5101),
    ));
    control_panels.push(ManuscriptPanelInput::new(
        "ctrl_blot_2",
        160,
        120,
        make_clean_western_blot(160, 120, 195.0, 4.5, 5102),
    ));

    // 3. Two uniform blank backgrounds + pure smooth linear gradient panel
    control_panels.push(ManuscriptPanelInput::new(
        "blank_zero",
        96,
        96,
        vec![0.0; 96 * 96],
    ));
    control_panels.push(ManuscriptPanelInput::new(
        "blank_white",
        96,
        96,
        vec![65535.0; 96 * 96],
    ));
    let mut pure_ramp_a = vec![0.0_f64; 96 * 96];
    let mut pure_ramp_b = vec![0.0_f64; 96 * 96];
    for y in 0..96 {
        for x in 0..96 {
            pure_ramp_a[y * 96 + x] = 100.0 + 1.5 * (x as f64) + 0.5 * (y as f64);
            pure_ramp_b[y * 96 + x] = 100.0 + 0.5 * (x as f64) + 1.5 * (y as f64);
        }
    }
    control_panels.push(ManuscriptPanelInput::new("ramp_a", 96, 96, pure_ramp_a));
    control_panels.push(ManuscriptPanelInput::new("ramp_b", 96, 96, pure_ramp_b));

    // 4. Intentional linked zoom inset of ctrl_micro_0 (verbatim 64×64 crop)
    let parent_pixels = &control_panels[0].pixels;
    let mut inset_pixels = vec![0.0_f64; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            inset_pixels[y * 64 + x] = parent_pixels[(24 + y) * w + (28 + x)];
        }
    }
    control_panels.push(
        ManuscriptPanelInput::new("zoom_inset_of_0", 64, 64, inset_pixels.clone())
            .with_inset_parent("ctrl_micro_0"),
    );

    // 5. Second intentional zoom inset excluded via params.known_inset_links
    let mut inset_pixels_2 = vec![0.0_f64; 64 * 64];
    for y in 0..64 {
        for x in 0..64 {
            inset_pixels_2[y * 64 + x] = control_panels[1].pixels[(30 + y) * w + (32 + x)];
        }
    }
    control_panels.push(ManuscriptPanelInput::new(
        "zoom_inset_of_1",
        64,
        64,
        inset_pixels_2,
    ));

    let mut params = ManuscriptScanParams::default();
    params
        .known_inset_links
        .push(("ctrl_micro_1".to_string(), "zoom_inset_of_1".to_string()));

    let report = scan_manuscript_panels(&control_panels, &params).unwrap();
    assert_eq!(
        report.matches.len(),
        0,
        "expected 0 false positive duplication matches, got {:?}",
        report.matches
    );
    assert_eq!(
        report.splice_seams.len(),
        0,
        "expected 0 false positive splice seams, got {:?}",
        report.splice_seams
    );
    assert_eq!(report.summary.excluded_inset_pairs, 2);
    assert!(report.summary.uniform_tiles_filtered > 0);
    assert!(report.summary.clean);

    // Positive control: removing the inset link on the exact same inset MUST detect it!
    let unlinked = vec![
        control_panels[0].clone(),
        ManuscriptPanelInput::new("unlinked_crop", 64, 64, inset_pixels).with_splice_check(false),
    ];
    let unlinked_rep = scan_manuscript_panels(&unlinked, &ManuscriptScanParams::default()).unwrap();
    assert_eq!(
        unlinked_rep.matches.len(),
        1,
        "removing inset link must catch the crop overlap"
    );
    assert!(unlinked_rep.matches[0].ncc > 0.99);
}

#[test]
fn test_scalable_multiband_lsh_path_above_1500_tiles() {
    // Generate 10 textured 128×128 panels -> > 2,000 tiles at scale 24, exercising LSH indexing!
    let w = 128;
    let h = 128;
    let mut panels = Vec::new();
    for i in 0..9u32 {
        panels.push(
            ManuscriptPanelInput::new(
                format!("lsh_panel_{i}"),
                w,
                h,
                make_microscopy_panel(w, h, 7000 + i * 31),
            )
            .with_splice_check(false),
        );
    }
    // Panel 9 contains a Rot180 56×56 partial crop from Panel 2
    let mut p9 = make_microscopy_panel(w, h, 7999);
    let mut crop = vec![0.0_f64; 56 * 56];
    for y in 0..56 {
        for x in 0..56 {
            crop[y * 56 + x] = panels[2].pixels[(23 + y) * w + (31 + x)];
        }
    }
    let (rot180, rw, rh) =
        apply_dihedral_transform(&crop, 56, 56, DihedralTransform::Rot180).unwrap();
    copy_rect(&rot180, rw, 0, 0, rw, rh, &mut p9, w, 45, 51, 1.0, 0.0);
    panels.push(ManuscriptPanelInput::new("lsh_panel_9", w, h, p9).with_splice_check(false));

    let params = ManuscriptScanParams {
        tile_sizes: vec![24],
        detect_splice_seams: false,
        ..ManuscriptScanParams::default()
    };
    let report = scan_manuscript_panels(&panels, &params).unwrap();
    assert!(
        report.summary.total_tiles_indexed > 1500,
        "expected LSH path (>1500 tiles), got {}",
        report.summary.total_tiles_indexed
    );
    assert_eq!(
        report.matches.len(),
        1,
        "expected exactly 1 LSH match with 0 FP, got {:?}",
        report.matches
    );
    assert_eq!(report.matches[0].source_panel_id, "lsh_panel_2");
    assert_eq!(report.matches[0].target_panel_id, "lsh_panel_9");
    assert_eq!(report.matches[0].transform, DihedralTransform::Rot180);
    assert!(report.matches[0].ncc > 0.99);
}

#[test]
fn test_nan_inf_tiny_images_and_v1_integrity_preservation() {
    // 1. Empty panel list
    let empty_rep = scan_manuscript_panels(&[], &ManuscriptScanParams::default()).unwrap();
    assert!(empty_rep.summary.clean);
    assert_eq!(empty_rep.summary.panel_count, 0);

    // 2. Tiny panels (1×1, 4×4, 8×8) + NaN/Inf sanitization
    let mut dirty = make_microscopy_panel(64, 64, 8001);
    dirty[0] = f64::NAN;
    dirty[17] = f64::INFINITY;
    dirty[401] = f64::NEG_INFINITY;

    let panels = vec![
        ManuscriptPanelInput::new("tiny_1x1", 1, 1, vec![42.0]),
        ManuscriptPanelInput::new("tiny_4x4", 4, 4, vec![f64::NAN; 16]),
        ManuscriptPanelInput::new("tiny_8x8", 8, 8, vec![10.0; 64]),
        ManuscriptPanelInput::new("dirty_64", 64, 64, dirty.clone()),
    ];
    let rep = scan_manuscript_panels(&panels, &ManuscriptScanParams::default()).unwrap();
    assert!(rep.summary.clean);
    assert_eq!(rep.provenance_sha256.len(), 64);

    // Seam detector on NaN/tiny inputs returns cleanly with zero panic
    let seams_dirty =
        detect_blot_splice_seams(&dirty, 64, 64, "dirty_64", &SpliceSeamParams::default()).unwrap();
    assert!(seams_dirty.is_empty());
    let seams_tiny = detect_blot_splice_seams(
        &[1.0, 2.0, 3.0, 4.0],
        2,
        2,
        "t2",
        &SpliceSeamParams::default(),
    )
    .unwrap();
    assert!(seams_tiny.is_empty());

    // Extreme usize::MAX border/strip/NMS params never overflow or panic
    let extreme_seam_params = SpliceSeamParams {
        border_margin_px: usize::MAX,
        strip_width_px: usize::MAX,
        nms_radius_px: usize::MAX,
        ..SpliceSeamParams::default()
    };
    let seams_extreme =
        detect_blot_splice_seams(&dirty, 64, 64, "dirty_extreme", &extreme_seam_params).unwrap();
    assert!(seams_extreme.is_empty());

    // 3. Invalid parameters & dimension mismatches return Err cleanly
    let bad_panel = ManuscriptPanelInput::new("bad", 16, 16, vec![0.0; 10]);
    assert!(scan_manuscript_panels(&[bad_panel], &ManuscriptScanParams::default()).is_err());

    let bad_params = ManuscriptScanParams {
        min_ncc: f64::NAN,
        ..ManuscriptScanParams::default()
    };
    assert!(scan_manuscript_panels(&[], &bad_params).is_err());

    // 4. Existing V1 `run_integrity_audit` API remains 100% functional
    let v1_input = IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        is_brightfield: false,
        technical_spec: None,
        panels: vec![AuditPanel {
            panel_id: "v1_panel".into(),
            label: "a".into(),
            modality: PanelModality::WesternBlot,
            source_asset_id: Some("raw_01".into()),
            raw_sha256_verified: true,
            comparison_group_id: None,
            inset_parent_id: None,
            source_crop: None,
            channels: vec![AuditChannelDisplay {
                channel_index: 0,
                channel_name: "Chemi".into(),
                display_min: 0.0,
                display_max: 65535.0,
                gamma: 1.0,
                invert: false,
                lut_name: "Grayscale".into(),
                color_hex: None,
                bg_median: None,
                bg_mad: None,
            }],
            quant: AuditQuantInfo {
                is_quantitative: true,
                background_method: Some("sliding_paraboloid".into()),
                background_radius_px: Some(50.0),
                threshold_method: None,
                zero_clamped_negatives: false,
                saturated_pixel_count: Some(0),
                declared_bit_depth: Some(16),
            },
            blot: None,
            scale_bar: None,
            gamma_disclosed_in_legend: false,
            patch_width: None,
            patch_height: None,
            patch_pixels: None,
            patch_u16_pixels: None,
            is_brightfield: false,
        }],
    };
    let v1_rep = run_integrity_audit(&v1_input);
    assert!(v1_rep.passed);
}

/// Pure integer/exact-arithmetic textured panel generator (zero transcendentals!)
/// so Native Rust and JS/TS Vitest construct bit-for-bit identical f64 inputs.
fn make_exact_parity_panel(width: usize, height: usize, seed: u32) -> Vec<f64> {
    let mut rng = ParityLcg::new(seed);
    let mut blobs: Vec<(i32, i32, i32, i32)> = Vec::with_capacity(28);
    for _ in 0..28 {
        let cx = 6 + ((rng.next_u32() as usize) % width.saturating_sub(12).max(1)) as i32;
        let cy = 6 + ((rng.next_u32() as usize) % height.saturating_sub(12).max(1)) as i32;
        let r = 5 + ((rng.next_u32() as usize) % 9) as i32;
        let amp = 4 + ((rng.next_u32() as usize) % 8) as i32;
        blobs.push((cx, cy, r * r, amp));
    }

    let mut img = vec![0.0_f64; width * height];
    for y in 0..height {
        let yi = y as i32;
        for x in 0..width {
            let xi = x as i32;
            // Use upper bits of the 32-bit LCG (avoiding low-bit 2^k periodicity!)
            let noise = (((rng.next_u32() >> 24) & 15) as i32) - 8;
            let mut val: i32 = 30 + noise;
            for &(cx, cy, r2, amp) in &blobs {
                let dx = xi - cx;
                let dy = yi - cy;
                let d2 = dx * dx + dy * dy;
                if d2 < r2 {
                    val += ((r2 - d2) * amp) / 4;
                }
            }
            img[y * width + x] = val as f64;
        }
    }
    img
}

/// Pure integer/exact-arithmetic blot with vertical splice seam at `x_seam`.
fn make_exact_parity_spliced_blot(width: usize, height: usize, x_seam: usize) -> Vec<f64> {
    let mut rng_l = ParityLcg::new(9101);
    let mut rng_r = ParityLcg::new(9102);
    let mut img = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let nl = ((((rng_l.next_u32() >> 24) & 7) as i32) - 3) as f64;
            let nr = ((((rng_r.next_u32() >> 24) & 7) as i32) - 3) as f64;
            let mut val = if x < x_seam { 200.0 + nl } else { 222.0 + nr };
            // Add realistic dark lane bands around y = 44
            let dy = (y as i32) - 44;
            if dy.abs() <= 6 {
                let d1 = (x as i32) - 24;
                if d1.abs() <= 9 {
                    val -= ((10 - d1.abs()) * (7 - dy.abs()) * 2) as f64;
                }
                let d2 = (x as i32) - 72;
                if d2.abs() <= 9 {
                    val -= ((10 - d2.abs()) * (7 - dy.abs()) * 2) as f64;
                }
            }
            img[y * width + x] = val;
        }
    }
    img
}

/// Deterministic Native<->WASM golden parity fixture:
/// Mirrors the exact inputs constructed in `packages/pixelogy-data/test/v2-integrity-parity.test.ts`
/// to verify 0-bit SHA-256 parity across Native Rust and `wasm32-unknown-unknown`.
#[test]
fn test_native_wasm_golden_sha256_parity_fixture() {
    let w = 96;
    let h = 96;
    let p_a = make_exact_parity_panel(w, h, 9001);
    let (p_b_rot, _, _) = apply_dihedral_transform(&p_a, w, h, DihedralTransform::Rot90).unwrap();

    // Separate parent panel for partial crop so there are no unintended transitive overlaps
    let p_d = make_exact_parity_panel(w, h, 9005);
    let mut p_c = make_exact_parity_panel(w, h, 9002);
    copy_rect(&p_d, w, 14, 18, 44, 40, &mut p_c, w, 39, 31, 1.25, 8.0);

    // Intentional zoom inset of p_d (from a non-overlapping region [46..94, 46..94])
    let mut p_inset = vec![0.0_f64; 48 * 48];
    for y in 0..48 {
        for x in 0..48 {
            p_inset[y * 48 + x] = p_d[(46 + y) * w + (46 + x)];
        }
    }

    // Blot panel with a vertical splice seam at x = 48
    let p_blot = make_exact_parity_spliced_blot(w, h, 48);

    let panels = vec![
        ManuscriptPanelInput::new("golden_A", w, h, p_a)
            .with_folder("dir_1")
            .with_splice_check(false),
        ManuscriptPanelInput::new("golden_B_rot90", w, h, p_b_rot)
            .with_folder("dir_2")
            .with_splice_check(false),
        ManuscriptPanelInput::new("golden_D_parent", w, h, p_d)
            .with_folder("dir_1")
            .with_splice_check(false),
        ManuscriptPanelInput::new("golden_C_crop", w, h, p_c)
            .with_folder("dir_2")
            .with_splice_check(false),
        ManuscriptPanelInput::new("golden_inset", 48, 48, p_inset)
            .with_inset_parent("golden_D_parent")
            .with_splice_check(false),
        ManuscriptPanelInput::new("golden_blot_splice", w, h, p_blot)
            .with_folder("dir_3")
            .with_splice_check(true),
    ];

    let report_1 = scan_manuscript_panels(&panels, &ManuscriptScanParams::default()).unwrap();
    let report_2 = scan_manuscript_panels(&panels, &ManuscriptScanParams::default()).unwrap();

    // Replay determinism (0-bit identical)
    assert_eq!(report_1, report_2);
    assert_eq!(report_1.provenance_sha256, report_2.provenance_sha256);
    assert_eq!(report_1.summary.excluded_inset_pairs, 1);
    assert_eq!(
        report_1.summary.total_matches, 2,
        "unexpected matches: {:?}",
        report_1.matches
    );
    assert_eq!(report_1.summary.cross_folder_matches, 2);
    assert_eq!(report_1.summary.vertical_splice_seams, 1);
    assert_eq!(report_1.splice_seams[0].coordinate, 48);

    // Pin exact Native <-> WASM 0-bit golden provenance SHA-256 digest (binds PARAMS_V1 per D3-46)
    assert_eq!(
        report_1.provenance_sha256,
        "02786f096141fbbe71daf29f4f3456916f9b947ca8073d05d38ebb545b9a8d48"
    );
}

/// Compose a 2x2 publication-style composite figure with white gutters, panel borders,
/// and identical corner scale bars inside a single image buffer.
fn compose_2x2_figure(
    panels: [&[f64]; 4],
    pw: usize,
    ph: usize,
    gutter: usize,
    pad: usize,
    add_scale_bars: bool,
) -> (Vec<f64>, usize, usize) {
    let w = pad * 2 + pw * 2 + gutter;
    let h = pad * 2 + ph * 2 + gutter;
    let mut canvas = vec![255.0_f64; w * h];
    let offsets = [
        (pad, pad),
        (pad + pw + gutter, pad),
        (pad, pad + ph + gutter),
        (pad + pw + gutter, pad + ph + gutter),
    ];
    for (idx, &(ox, oy)) in offsets.iter().enumerate() {
        for y in 0..ph {
            for x in 0..pw {
                canvas[(oy + y) * w + (ox + x)] = panels[idx][y * pw + x].clamp(0.0, 235.0);
            }
        }
        if add_scale_bars {
            // Identical white 32x4 scale bar in lower-right corner of every panel
            for dy in 0..4 {
                for dx in 0..32 {
                    let sx = ox + pw - 42 + dx;
                    let sy = oy + ph - 14 + dy;
                    canvas[sy * w + sx] = 250.0;
                }
            }
        }
    }
    (canvas, w, h)
}

#[test]
fn test_composite_multipanel_figure_clean_zero_fp_and_duplicate_detected() {
    let (pw, ph) = (200, 180);
    let p0 = make_microscopy_panel(pw, ph, 11001);
    let p1 = make_microscopy_panel(pw, ph, 11002);
    let p2 = make_microscopy_panel(pw, ph, 11003);
    let p3 = make_microscopy_panel(pw, ph, 11004);

    // 1. Clean 2x2 composite figure with white gutters and identical scale bars -> 0 FPs!
    let (clean_fig, fw, fh) = compose_2x2_figure([&p0, &p1, &p2, &p3], pw, ph, 12, 16, true);
    let clean_report = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("clean_comp", fw, fh, clean_fig)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        clean_report.summary.clean,
        "clean 2x2 composite figure must have 0 matches and 0 splice seams, got matches={:?} seams={:?}",
        clean_report.matches,
        clean_report.splice_seams
    );
    assert_eq!(clean_report.summary.panel_count, 1);

    // 2. Manipulated 2x2 composite figure where Panel D is a Rot180 copy of Panel A -> detected!
    let (p0_rot, _, _) = apply_dihedral_transform(&p0, pw, ph, DihedralTransform::Rot180).unwrap();
    let (dup_fig, dw, dh) = compose_2x2_figure([&p0, &p1, &p2, &p0_rot], pw, ph, 12, 16, false);
    let dup_report = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("dup_comp", dw, dh, dup_fig)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        !dup_report.summary.clean && !dup_report.matches.is_empty(),
        "Rot180 duplicate sub-panel inside composite figure must be detected"
    );
    assert_eq!(
        dup_report.splice_seams.len(),
        0,
        "white panel gutters must not trigger false splice seams: {:?}",
        dup_report.splice_seams
    );
    let m = &dup_report.matches[0];
    assert_eq!(m.transform, DihedralTransform::Rot180);
    assert!(m.ncc > 0.99);
}

#[test]
fn test_nonsquare_rot90_awkward_stride_and_noise_robust_full_panel() {
    // Non-square 300x212 has (300-48)=252 == 12 mod 24 (maximally misaligned under stride 24!)
    let (w, h) = (300, 212);
    let src = make_microscopy_panel(w, h, 12001);
    let (rot90, rw, rh) = apply_dihedral_transform(&src, w, h, DihedralTransform::Rot90).unwrap();
    assert_eq!((rw, rh), (h, w));

    let rep_rot = scan_manuscript_panels(
        &[
            ManuscriptPanelInput::new("orig_300x212", w, h, src.clone()).with_splice_check(false),
            ManuscriptPanelInput::new("rot90_212x300", rw, rh, rot90).with_splice_check(false),
        ],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert_eq!(
        rep_rot.matches.len(),
        1,
        "non-square 300x212 Rot90 duplicate must be detected: {:?}",
        rep_rot.matches
    );
    assert_eq!(rep_rot.matches[0].transform, DihedralTransform::Rot90);
    assert!(rep_rot.matches[0].ncc > 0.995);

    // Full-panel duplicate with mild additive sensor noise (mimicking JPEG/recompression HF loss)
    let mut rng = ParityLcg::new(12009);
    let noisy: Vec<f64> = src
        .iter()
        .map(|&v| (v * 1.15 + 10.0 + 4.5 * rng.next_approx_normal()).clamp(0.0, 255.0))
        .collect();
    let rep_noisy = scan_manuscript_panels(
        &[
            ManuscriptPanelInput::new("orig_clean", w, h, src).with_splice_check(false),
            ManuscriptPanelInput::new("noisy_copy", w, h, noisy).with_splice_check(false),
        ],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        !rep_noisy.matches.is_empty(),
        "photometric + sensor-noise duplicate must be detected"
    );
}

#[test]
fn test_splice_detector_rejects_thin_box_line_and_saturated_band_shoulder() {
    let (w, h) = (240, 140);
    // 1. Clean blot with a 1-px vertical black divider/box line at x = 120 (left_med ≈ right_med)
    let mut boxed = make_clean_western_blot(w, h, 210.0, 3.5, 13001);
    for y in 0..h {
        boxed[y * w + 120] = 0.0;
    }
    let seams_box =
        detect_blot_splice_seams(&boxed, w, h, "thin_line_box", &SpliceSeamParams::default())
            .unwrap();
    assert!(
        seams_box.is_empty(),
        "1-px thin divider line with matching left/right background must not fire as splice: {:?}",
        seams_box
    );

    // 2. Clean blot with a bright saturated horizontal band clipping at 255 (wide shoulder)
    let mut sat = make_clean_western_blot(w, h, 40.0, 2.5, 13002);
    for y in 0..h {
        let dy = (y as f64) - 70.0;
        let band = 260.0 * det_exp(-(dy * dy) / (2.0 * 9.0 * 9.0));
        for x in 0..w {
            sat[y * w + x] = (sat[y * w + x] + band).clamp(0.0, 255.0);
        }
    }
    let seams_sat =
        detect_blot_splice_seams(&sat, w, h, "saturated_band", &SpliceSeamParams::default())
            .unwrap();
    assert!(
        seams_sat.is_empty(),
        "smooth saturated Gaussian band shoulder must not fire as splice: {:?}",
        seams_sat
    );
}

#[test]
fn test_zero_gutter_and_unpadded_narrow_gutter_3panel_mixed_composites() {
    let (pw, ph) = (200, 200);
    // Brightfield-like panel (high background ~205) and dark fluorescence panels (8-bit [0..255])
    let p_fl_a: Vec<f64> = make_microscopy_panel(pw, ph, 14001)
        .into_iter()
        .map(|v| v.clamp(0.0, 255.0))
        .collect();
    let p_fl_b: Vec<f64> = make_microscopy_panel(pw, ph, 14002)
        .into_iter()
        .map(|v| v.clamp(0.0, 255.0))
        .collect();
    let p_bf_c: Vec<f64> = make_microscopy_panel(pw, ph, 14003)
        .into_iter()
        .map(|v| (235.0 - 0.55 * v).clamp(40.0, 240.0))
        .collect();

    let concat_horiz = |panels: [&[f64]; 3], gutter: usize| -> (Vec<f64>, usize, usize) {
        let fw = 3 * pw + 2 * gutter;
        let mut canvas = vec![255.0_f64; fw * ph];
        for (idx, p) in panels.iter().enumerate() {
            let x0 = idx * (pw + gutter);
            for y in 0..ph {
                for x in 0..pw {
                    canvas[y * fw + x0 + x] = p[y * pw + x];
                }
            }
        }
        (canvas, fw, ph)
    };

    // 1. Clean 0-px-gutter 3-panel mixed-modality (Fluo | Fluo | Brightfield): 0 matches & 0 splice seams!
    let (clean_0px, w0, h0) = concat_horiz([&p_fl_a, &p_fl_b, &p_bf_c], 0);
    let rep_clean_0px = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("clean_0px", w0, h0, clean_0px)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        rep_clean_0px.summary.clean,
        "clean 0-px-gutter mixed-modality 3-panel composite must have 0 FPs, got matches={:?} seams={:?}",
        rep_clean_0px.matches, rep_clean_0px.splice_seams
    );

    // 2. Clean 6-px white gutter with NO outer white border: 0 matches & 0 splice seams!
    let (clean_6px, w6, h6) = concat_horiz([&p_fl_a, &p_fl_b, &p_bf_c], 6);
    let rep_clean_6px = scan_manuscript_panels(
        &[ManuscriptPanelInput::new(
            "clean_6px_nopad",
            w6,
            h6,
            clean_6px,
        )],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        rep_clean_6px.summary.clean,
        "clean unpadded 6-px-gutter 3-panel composite must have 0 FPs, got matches={:?} seams={:?}",
        rep_clean_6px.matches, rep_clean_6px.splice_seams
    );

    // 3. Manipulated 0-px-gutter 3-panel with FlipH abutting A|FlipH(A)|C (zero seam diff at x=pw!)
    let (p_fl_a_fliph, _, _) =
        apply_dihedral_transform(&p_fl_a, pw, ph, DihedralTransform::FlipH).unwrap();
    let (dup_fliph_0px, wd, hd) = concat_horiz([&p_fl_a, &p_fl_a_fliph, &p_bf_c], 0);
    let rep_fliph = scan_manuscript_panels(
        &[ManuscriptPanelInput::new(
            "dup_fliph_0px",
            wd,
            hd,
            dup_fliph_0px,
        )],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        !rep_fliph.matches.is_empty() && rep_fliph.splice_seams.is_empty(),
        "0-px-gutter FlipH duplicate must be detected with 0 false splice seams: matches={:?} seams={:?}",
        rep_fliph.matches, rep_fliph.splice_seams
    );
    assert_eq!(rep_fliph.matches[0].transform, DihedralTransform::FlipH);

    // 4. Manipulated unpadded 6-px-gutter 3-panel with Rot90 duplicate
    let (p_fl_a_rot90, _, _) =
        apply_dihedral_transform(&p_fl_a, pw, ph, DihedralTransform::Rot90).unwrap();
    let (dup_rot_6px, wr, hr) = concat_horiz([&p_fl_a, &p_fl_a_rot90, &p_bf_c], 6);
    let rep_rot = scan_manuscript_panels(
        &[ManuscriptPanelInput::new(
            "dup_rot90_6px",
            wr,
            hr,
            dup_rot_6px,
        )],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        !rep_rot.matches.is_empty() && rep_rot.splice_seams.is_empty(),
        "unpadded 6-px-gutter Rot90 duplicate must be detected with 0 false splice seams: matches={:?} seams={:?}",
        rep_rot.matches, rep_rot.splice_seams
    );
    assert_eq!(rep_rot.matches[0].transform, DihedralTransform::Rot90);
}
