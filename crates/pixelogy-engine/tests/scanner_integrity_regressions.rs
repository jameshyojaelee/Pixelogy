//! Regression tests for `manuscript_scanner` and Reviewer #2 `integrity` auditor:
//! - Half-stride `(+8, +8) mod 16` LSH blind-spot elimination (lossless & noisy, default & coarse stride)
//! - Scale-invariant composite splitting on `[0.0, 1.0]` float32 images (white, black, gray, 1x2 abutting)
//! - Single-band intra-panel Western blot clone recall & clean MW-ladder / graphic-overlay FPR guards
//! - Same-frame centered rescale (`0.80x`, `0.85x`, `1.15x`, `1.25x`) & `1.15x` anisotropic stretch recall
//! - Clean symmetric dot-blot & overlay FPR guards
//! - All Reviewer #2 `INT-001` through `INT-011` fixes (Okabe-Ito 28/28 clean, non-linear LUT keywords,
//!   case-insensitive LUT & degenerate bounds, pixel-level blot splice, dual-margin `INT-005`,
//!   1% aspect / Angstrom / blot-inset & assay exemptions, inverted washout, disjoint-channel & partial-crop
//!   `INT-009`, `normalizer="none"` & HKP bounds, and `INT-011` journal preflight rules).

use pixelogy_engine::integrity::{
    run_integrity_audit, AuditBlotInfo, AuditChannelDisplay, AuditFigureTechnicalSpec, AuditPanel,
    AuditQuantInfo, AuditRuleId, AuditScaleBar, AuditSeverity, IntegrityAuditInput, JournalProfile,
    PanelModality,
};
use pixelogy_engine::manuscript_scanner::{
    apply_dihedral_transform, scan_manuscript_panels, BBox2D, DihedralTransform,
    ManuscriptPanelInput, ManuscriptScanParams, MatchKind,
};
use pixelogy_engine::math::{det_cos, det_exp, det_sin, PI, SQRT_2};

struct DetLcg {
    state: u32,
}

impl DetLcg {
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

    fn next_unit(&mut self) -> f64 {
        (self.next_u32() as f64) / 4_294_967_296.0
    }

    fn next_approx_normal(&mut self) -> f64 {
        let mut s = 0.0;
        for _ in 0..6 {
            s += self.next_unit();
        }
        (s - 3.0) * SQRT_2
    }
}

fn make_textured_panel(width: usize, height: usize, seed: u32) -> Vec<f64> {
    let mut rng = DetLcg::new(seed);
    let mut img = vec![18.0_f64; width * height];
    let num_cells = ((width * height) / 450).clamp(24, 90);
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
            let mut val = 24.0 + 4.5 * rng.next_approx_normal();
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
            img[y * width + x] = val.clamp(0.0, 255.0);
        }
    }
    img
}

fn make_western_blot(width: usize, height: usize, bg: f64, noise: f64, seed: u32) -> Vec<f64> {
    let mut rng = DetLcg::new(seed);
    let mut img = vec![0.0_f64; width * height];
    let lanes: [(f64, f64, f64, f64, f64, f64); 5] = [
        (
            width as f64 * 0.24,
            height as f64 * 0.42,
            16.0,
            6.2,
            125.0,
            0.04,
        ),
        (
            width as f64 * 0.40,
            height as f64 * 0.47,
            18.0,
            7.0,
            155.0,
            -0.03,
        ),
        (
            width as f64 * 0.56,
            height as f64 * 0.40,
            15.0,
            5.8,
            110.0,
            0.05,
        ),
        (
            width as f64 * 0.72,
            height as f64 * 0.50,
            19.0,
            6.8,
            145.0,
            -0.06,
        ),
        (
            width as f64 * 0.87,
            height as f64 * 0.45,
            16.5,
            6.0,
            135.0,
            0.02,
        ),
    ];
    for y in 0..height {
        let yf = y as f64;
        for x in 0..width {
            let xf = x as f64;
            let shading =
                3.0 * det_sin(PI * xf / (width as f64)) + 2.0 * (yf / (height as f64) - 0.5);
            let mut val = bg + shading + noise * rng.next_approx_normal();
            for &(lx, ly, sx, sy, amp, tilt) in &lanes {
                let dx = xf - lx;
                let dy = yf - (ly + tilt * dx);
                let e = (dx * dx) / (2.0 * sx * sx) + (dy * dy) / (2.0 * sy * sy);
                if e < 9.0 {
                    val -= amp * det_exp(-e);
                }
            }
            img[y * width + x] = val.clamp(0.0, 255.0);
        }
    }
    img
}

#[allow(clippy::too_many_arguments)]
fn resample_bilinear(
    src: &[f64],
    sw: usize,
    sh: usize,
    sx0: usize,
    sy0: usize,
    crop_w: usize,
    crop_h: usize,
    dw: usize,
    dh: usize,
) -> Vec<f64> {
    let mut out = vec![0.0_f64; dw * dh];
    let scale_x = (crop_w as f64) / (dw as f64);
    let scale_y = (crop_h as f64) / (dh as f64);
    for y in 0..dh {
        let fy = (sy0 as f64) + ((y as f64) + 0.5) * scale_y - 0.5;
        let y0 = fy.floor().clamp(0.0, (sh - 1) as f64) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - (y0 as f64)).clamp(0.0, 1.0);
        for x in 0..dw {
            let fx = (sx0 as f64) + ((x as f64) + 0.5) * scale_x - 0.5;
            let x0 = fx.floor().clamp(0.0, (sw - 1) as f64) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - (x0 as f64)).clamp(0.0, 1.0);
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let top = v00 * (1.0 - wx) + v10 * wx;
            let bot = v01 * (1.0 - wx) + v11 * wx;
            out[y * dw + x] = top * (1.0 - wy) + bot * wy;
        }
    }
    out
}

fn clean_audit_panel(panel_id: &str) -> AuditPanel {
    AuditPanel {
        panel_id: panel_id.into(),
        label: "a".into(),
        modality: PanelModality::FluorescenceMicroscopy,
        source_asset_id: Some("sha256:0123456789abcdef".into()),
        raw_sha256_verified: true,
        comparison_group_id: None,
        inset_parent_id: None,
        source_crop: None,
        channels: vec![AuditChannelDisplay {
            channel_index: 0,
            channel_name: "DAPI".into(),
            display_min: 10.0,
            display_max: 250.0,
            gamma: 1.0,
            invert: false,
            lut_name: "Grayscale".into(),
            color_hex: None,
            bg_median: Some(12.0),
            bg_mad: Some(2.0),
        }],
        quant: AuditQuantInfo {
            is_quantitative: true,
            background_method: Some("rolling_ball".into()),
            background_radius_px: Some(50.0),
            threshold_method: Some("otsu".into()),
            zero_clamped_negatives: false,
            saturated_pixel_count: Some(0),
            declared_bit_depth: Some(8),
        },
        blot: None,
        scale_bar: Some(AuditScaleBar {
            present: true,
            unit: "um".into(),
            physical_size_x: Some(0.25),
            physical_size_y: Some(0.25),
            length_value: Some(20.0),
        }),
        gamma_disclosed_in_legend: false,
        patch_width: None,
        patch_height: None,
        patch_pixels: None,
        patch_u16_pixels: None,
        is_brightfield: false,
    }
}

// ---------------------------------------------------------------------------
// 1. Manuscript Scanner Regressions
// ---------------------------------------------------------------------------

#[test]
fn reg_half_stride_mod16_blind_spot_lossless_and_noisy_caught() {
    let (w, h) = (512, 512);
    let src = make_textured_panel(w, h, 21001);
    let mut dst_lossless = make_textured_panel(w, h, 21002);
    let mut dst_noisy = make_textured_panel(w, h, 21003);
    let mut noise_rng = DetLcg::new(21009);

    // Copy 120x120 patch from (150, 140) -> (190, 180): shift (+40, +40) == (+8, +8) mod 16!
    for y in 0..120 {
        for x in 0..120 {
            let v = src[(140 + y) * w + (150 + x)];
            dst_lossless[(180 + y) * w + (190 + x)] = v;
            let q = ((v + 4.0 * noise_rng.next_approx_normal()) / 4.0).round() * 4.0;
            dst_noisy[(180 + y) * w + (190 + x)] = q.clamp(0.0, 255.0);
        }
    }

    // 1. Default params catch BOTH lossless and noisy (+8, +8) mod 16 crops
    for (label, dst) in [("lossless_8_8", &dst_lossless), ("noisy_8_8", &dst_noisy)] {
        let rep = scan_manuscript_panels(
            &[
                ManuscriptPanelInput::new("src", w, h, src.clone()).with_splice_check(false),
                ManuscriptPanelInput::new(label, w, h, dst.clone()).with_splice_check(false),
            ],
            &ManuscriptScanParams::default(),
        )
        .unwrap();
        assert!(
            !rep.matches.is_empty(),
            "half-stride (+8,+8) mod 16 crop '{label}' must be caught under default params"
        );
        assert!(rep.matches[0].ncc >= 0.96);
    }

    // 2. Explicit coarse tile=48, stride=16 (the exact old LSH blind-spot regime!) catches lossless
    let coarse_params = ManuscriptScanParams {
        tile_sizes: vec![48],
        stride_px: Some(16),
        detect_splice_seams: false,
        ..ManuscriptScanParams::default()
    };
    let rep_coarse = scan_manuscript_panels(
        &[
            ManuscriptPanelInput::new("src", w, h, src).with_splice_check(false),
            ManuscriptPanelInput::new("lossless_8_8", w, h, dst_lossless).with_splice_check(false),
        ],
        &coarse_params,
    )
    .unwrap();
    assert!(
        !rep_coarse.matches.is_empty(),
        "half-stride (+8,+8) mod 16 crop must be caught even at explicit tile=48, stride=16"
    );
    assert!(rep_coarse.matches[0].ncc > 0.99);
}

#[test]
fn reg_scale_invariant_float01_composite_splitting_white_black_gray_and_abutting() {
    let (pw, ph) = (200, 200);
    let to_f01 = |v: Vec<f64>| -> Vec<f64> { v.into_iter().map(|x| x / 255.0).collect() };
    let p0 = to_f01(make_textured_panel(pw, ph, 22001));
    let p1 = to_f01(make_textured_panel(pw, ph, 22002));
    let p2 = to_f01(make_textured_panel(pw, ph, 22003));
    let p3 = to_f01(make_textured_panel(pw, ph, 22004));
    let (p0_rot90, _, _) = apply_dihedral_transform(&p0, pw, ph, DihedralTransform::Rot90).unwrap();

    let compose_2x2 =
        |pans: [&[f64]; 4], gutter: usize, pad: usize, bg: f64| -> (Vec<f64>, usize, usize) {
            let fw = pad * 2 + pw * 2 + gutter;
            let fh = pad * 2 + ph * 2 + gutter;
            let mut canvas = vec![bg; fw * fh];
            let offs = [
                (pad, pad),
                (pad + pw + gutter, pad),
                (pad, pad + ph + gutter),
                (pad + pw + gutter, pad + ph + gutter),
            ];
            for (idx, &(ox, oy)) in offs.iter().enumerate() {
                for y in 0..ph {
                    for x in 0..pw {
                        canvas[(oy + y) * fw + (ox + x)] = pans[idx][y * pw + x];
                    }
                }
            }
            (canvas, fw, fh)
        };

    // Clean [0.0, 1.0] float composites: white padded, black padded, black unpadded, mid-gray unpadded
    for (name, gutter, pad, bg) in [
        ("f01_white_pad", 12usize, 16usize, 1.0_f64),
        ("f01_black_pad", 12, 16, 0.0),
        ("f01_black_nopad", 8, 0, 0.0),
        ("f01_gray05_nopad", 8, 0, 0.5),
    ] {
        let (clean, fw, fh) = compose_2x2([&p0, &p1, &p2, &p3], gutter, pad, bg);
        let rep = scan_manuscript_panels(
            &[ManuscriptPanelInput::new(name, fw, fh, clean)],
            &ManuscriptScanParams::default(),
        )
        .unwrap();
        assert!(
            rep.summary.clean,
            "clean [0,1] composite '{name}' must have 0 FPs, got matches={:?} seams={:?}",
            rep.matches, rep.splice_seams
        );

        let (dup, dfw, dfh) = compose_2x2([&p0, &p1, &p2, &p0_rot90], gutter, pad, bg);
        let rep_dup = scan_manuscript_panels(
            &[ManuscriptPanelInput::new(
                format!("{name}_dup"),
                dfw,
                dfh,
                dup,
            )],
            &ManuscriptScanParams::default(),
        )
        .unwrap();
        assert!(
            !rep_dup.matches.is_empty() && rep_dup.splice_seams.is_empty(),
            "manipulated [0,1] composite '{name}' must detect Rot90 copy with 0 false seams: matches={:?} seams={:?}",
            rep_dup.matches, rep_dup.splice_seams
        );
    }

    // 1x2 abutting (0-px gutter) in [0.0, 1.0] float32 range: clean -> 0 FPs!
    let mut abut = vec![0.0_f64; (2 * pw) * ph];
    for y in 0..ph {
        for x in 0..pw {
            abut[y * (2 * pw) + x] = p0[y * pw + x];
            abut[y * (2 * pw) + (pw + x)] = p1[y * pw + x];
        }
    }
    let rep_abut = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("f01_1x2_abut", 2 * pw, ph, abut)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        rep_abut.summary.clean,
        "clean [0,1] 1x2 abutting composite must have 0 FPs, got matches={:?} seams={:?}",
        rep_abut.matches, rep_abut.splice_seams
    );
}

#[test]
fn reg_single_band_intra_panel_western_blot_clone_and_mw_ladder_guard() {
    let (w, h) = (640, 400);
    let mut blot = make_western_blot(w, h, 215.0, 4.0, 23001);

    // Draw a crisp synthetic MW marker ladder (6 horizontal bars at x=28..64) on the clean blot
    for &by in &[60usize, 108, 156, 204, 252, 300] {
        for dy in 0..7 {
            for dx in 0..36 {
                blot[(by + dy) * w + (28 + dx)] = 18.0;
            }
        }
    }

    // 1. Clean blot with synthetic MW ladder must produce 0 FPs
    let clean_rep = scan_manuscript_panels(
        &[ManuscriptPanelInput::new(
            "clean_blot_ladder",
            w,
            h,
            blot.clone(),
        )],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        clean_rep.summary.clean,
        "clean blot with drawn MW ladder must have 0 FPs, got matches={:?} seams={:?}",
        clean_rep.matches, clean_rep.splice_seams
    );

    // 2. Clone-stamp a single 48x28 Western blot band from lane 2 into lane 4
    let mut cloned = blot;
    let sx = 232usize;
    let sy = 174usize;
    let dx = 436usize;
    let dy = 186usize;
    for y in 0..28 {
        for x in 0..48 {
            cloned[(dy + y) * w + (dx + x)] = cloned[(sy + y) * w + (sx + x)];
        }
    }
    let clone_rep = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("cloned_band_48x28", w, h, cloned).with_splice_check(false)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        !clone_rep.matches.is_empty(),
        "single-band 48x28 intra-panel Western blot clone must be caught"
    );
    let m = &clone_rep.matches[0];
    assert_eq!(m.kind, MatchKind::IntraPanelClone);
    assert!(m.ncc > 0.99);
    assert!(
        m.source_bbox.iou(BBox2D::new(sx, sy, 48, 28)) >= 0.70,
        "expected tight band localization, got {:?}",
        m.source_bbox
    );
}

#[test]
fn reg_same_frame_centered_rescale_and_anisotropic_stretch_recall() {
    let sz = 224usize;
    let base = make_textured_panel(sz, sz, 24001);

    // Test zoom-out (0.80x, 0.85x), zoom-in (1.15x, 1.25x), and anisotropic 1.15x horizontal stretch
    let cases: [(&str, f64, f64); 5] = [
        ("zoom_080x", 0.80, 0.80),
        ("zoom_085x", 0.85, 0.85),
        ("zoom_115x", 1.15, 1.15),
        ("zoom_125x", 1.25, 1.25),
        ("hstretch_115x", 1.15, 1.0),
    ];

    for (name, sx, sy) in cases {
        let mod_panel = if sx >= 1.0 && sy >= 1.0 {
            let cw = ((sz as f64) / sx + 0.5) as usize;
            let ch = ((sz as f64) / sy + 0.5) as usize;
            let x0 = (sz - cw) / 2;
            let y0 = (sz - ch) / 2;
            resample_bilinear(&base, sz, sz, x0, y0, cw, ch, sz, sz)
        } else {
            let sw = ((sz as f64) * sx + 0.5) as usize;
            let sh = ((sz as f64) * sy + 0.5) as usize;
            let shrunk = resample_bilinear(&base, sz, sz, 0, 0, sz, sz, sw, sh);
            let mut canvas = vec![24.0_f64; sz * sz];
            let x0 = (sz - sw) / 2;
            let y0 = (sz - sh) / 2;
            for y in 0..sh {
                for x in 0..sw {
                    canvas[(y0 + y) * sz + (x0 + x)] = shrunk[y * sw + x];
                }
            }
            canvas
        };

        let rep = scan_manuscript_panels(
            &[
                ManuscriptPanelInput::new("orig", sz, sz, base.clone()).with_splice_check(false),
                ManuscriptPanelInput::new(name, sz, sz, mod_panel).with_splice_check(false),
            ],
            &ManuscriptScanParams::default(),
        )
        .unwrap();
        assert!(
            !rep.matches.is_empty(),
            "same-frame rescale/stretch '{name}' ({sx}x{sy}) must be detected"
        );
    }
}

#[test]
fn reg_clean_fpr_guards_overlays_legend_box_and_symmetric_dot_blot() {
    // 1. Clean 2x2 fluorescence composite with identical corner label boxes + channel legend boxes
    let (pw, ph) = (256, 256);
    let mut panels: Vec<Vec<f64>> = (0..4u32)
        .map(|k| make_textured_panel(pw, ph, 25001 + k * 19))
        .collect();
    for p in &mut panels {
        // White corner label box (6..30, 6..30)
        for y in 6..30 {
            for x in 6..30 {
                p[y * pw + x] = 250.0;
            }
        }
        // Dark channel legend box with 1-px white outline + white legend bars (190..250, 6..44)
        for y in 6..44 {
            for x in 190..250 {
                let border = y == 6 || y == 43 || x == 190 || x == 249;
                let bar = (y == 17 || y == 30) && (198..242).contains(&x);
                p[y * pw + x] = if border || bar { 250.0 } else { 22.0 };
            }
        }
    }
    let gutter = 12usize;
    let pad = 16usize;
    let fw = pad * 2 + pw * 2 + gutter;
    let fh = pad * 2 + ph * 2 + gutter;
    let mut canvas = vec![255.0_f64; fw * fh];
    for (idx, &(ox, oy)) in [
        (pad, pad),
        (pad + pw + gutter, pad),
        (pad, pad + ph + gutter),
        (pad + pw + gutter, pad + ph + gutter),
    ]
    .iter()
    .enumerate()
    {
        for y in 0..ph {
            for x in 0..pw {
                canvas[(oy + y) * fw + (ox + x)] = panels[idx][y * pw + x];
            }
        }
    }
    let rep_ov = scan_manuscript_panels(
        &[ManuscriptPanelInput::new(
            "clean_overlays_2x2",
            fw,
            fh,
            canvas,
        )],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        rep_ov.summary.clean,
        "clean composite with repeated graphic legend/label boxes must have 0 FPs, got matches={:?} seams={:?}",
        rep_ov.matches, rep_ov.splice_seams
    );

    // 2. Clean circular symmetric dot-blot array (independent camera noise per spot)
    let (dw, dh) = (320, 240);
    let mut rng = DetLcg::new(25999);
    let mut dots = vec![0.0_f64; dw * dh];
    for y in 0..dh {
        for x in 0..dw {
            let mut val = 225.0 + 3.0 * rng.next_approx_normal();
            for row in 0..3 {
                let cy = 48.0 + (row as f64) * 72.0;
                for col in 0..4 {
                    let cx = 48.0 + (col as f64) * 74.0;
                    let dx = (x as f64) - cx;
                    let dy = (y as f64) - cy;
                    let r2 = dx * dx + dy * dy;
                    if r2 < 900.0 {
                        val -= 145.0 * det_exp(-r2 / (2.0 * 11.0 * 11.0));
                    }
                }
            }
            dots[y * dw + x] = val.clamp(0.0, 255.0);
        }
    }
    let rep_dots = scan_manuscript_panels(
        &[ManuscriptPanelInput::new("clean_dot_blot", dw, dh, dots)],
        &ManuscriptScanParams::default(),
    )
    .unwrap();
    assert!(
        rep_dots.summary.clean,
        "clean dot-blot array with independent noise must have 0 FPs, got matches={:?} seams={:?}",
        rep_dots.matches, rep_dots.splice_seams
    );
}

// ---------------------------------------------------------------------------
// 2. Reviewer #2 Integrity Auditor Regressions (INT-001 .. INT-011)
// ---------------------------------------------------------------------------

#[test]
fn reg_integrity_int001_inferred_8bit_and_inverted_blot_floor_clipping() {
    // 1. 8-bit saturated patch with declared_bit_depth = None -> caught by INT-001
    let mut p8 = clean_audit_panel("sat_8bit_none");
    p8.quant.saturated_pixel_count = None;
    p8.quant.declared_bit_depth = None;
    let mut sat8 = vec![12.0_f64; 64 * 64];
    for y in 20..30 {
        for x in 20..30 {
            sat8[y * 64 + x] = 255.0;
        }
    }
    p8.patch_width = Some(64);
    p8.patch_height = Some(64);
    p8.patch_pixels = Some(sat8);
    let rep8 = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p8],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        rep8.findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int001Saturation),
        "8-bit saturation with declared_bit_depth=None must trigger INT-001"
    );

    // 2. Inverted Western blot black-band floor clipping at 0 on bright membrane (220)
    let mut pinv = clean_audit_panel("inv_blot_clip0");
    pinv.modality = PanelModality::WesternBlot;
    pinv.scale_bar = None;
    pinv.channels[0].invert = true;
    pinv.quant.saturated_pixel_count = None;
    let mut blot0 = vec![220.0_f64; 64 * 64];
    for y in 24..34 {
        for x in 20..44 {
            blot0[y * 64 + x] = 0.0;
        }
    }
    pinv.patch_width = Some(64);
    pinv.patch_height = Some(64);
    pinv.patch_pixels = Some(blot0);
    let rep_inv = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![pinv],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        rep_inv
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int001Saturation),
        "inverted blot clipped at 0 must trigger INT-001"
    );
}

#[test]
fn reg_integrity_int002_nonlinear_lut_keywords_and_histology_non_match() {
    for lut in [
        "log_fire",
        "LOG10",
        "Sqrt_Viridis",
        "asinh",
        "CLAHE",
        "hist_eq",
    ] {
        let mut p = clean_audit_panel("nonlin");
        p.channels[0].lut_name = lut.into();
        let rep = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            panels: vec![p],
            technical_spec: None,
            is_brightfield: false,
        });
        assert!(
            rep.findings
                .iter()
                .any(|f| f.rule_id == AuditRuleId::Int002NonLinearGamma),
            "non-linear LUT '{lut}' must trigger INT-002"
        );
    }

    // "histology_he" contains substring "log" inside "histology" and MUST NOT false-fire!
    let mut p_ok = clean_audit_panel("hist_lut");
    p_ok.channels[0].lut_name = "histology_he".into();
    let rep_ok = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p_ok],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep_ok
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int002NonLinearGamma),
        "'histology_he' must not falsely match 'log' keyword"
    );
}

#[test]
fn reg_integrity_int003_case_insensitive_lut_and_degenerate_bounds() {
    let mut pa = clean_audit_panel("grp_a");
    pa.comparison_group_id = Some("g1".into());
    pa.channels[0].lut_name = "Grays".into();
    let mut pb = clean_audit_panel("grp_b");
    pb.comparison_group_id = Some("g1".into());
    pb.channels[0].lut_name = "grays".into();
    let rep_case = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![pa, pb],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep_case
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int003MismatchedContrast),
        "case-only LUT difference ('Grays' vs 'grays') must not trigger INT-003"
    );

    // Degenerate display_min >= display_max (inverted, equal, NaN) must trigger INT-003 Error
    for (lo, hi) in [(500.0, 100.0), (100.0, 100.0), (f64::NAN, 100.0)] {
        let mut pd = clean_audit_panel("degen");
        pd.channels[0].display_min = lo;
        pd.channels[0].display_max = hi;
        pd.channels[0].bg_median = None;
        pd.channels[0].bg_mad = None;
        let rep = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: JournalProfile::NaturePortfolio,
            strict_cvd: false,
            panels: vec![pd],
            technical_spec: None,
            is_brightfield: false,
        });
        assert!(!rep.passed);
        assert!(
            rep.findings.iter().any(|f| {
                f.rule_id == AuditRuleId::Int003MismatchedContrast
                    && f.severity == AuditSeverity::Error
            }),
            "degenerate bounds [{lo}, {hi}] must trigger INT-003 Error"
        );
    }
}

#[test]
fn reg_integrity_int004_pixel_splice_and_int005_dual_tight_margins() {
    // INT-004: Pixel-level vertical splice seam in WesternBlot without legend disclosure
    let (w, h) = (160, 120);
    let left = make_western_blot(w, h, 200.0, 3.0, 26001);
    let right = make_western_blot(w, h, 224.0, 3.0, 26002);
    let mut spliced = vec![0.0_f64; w * h];
    for y in 0..h {
        for x in 0..w {
            spliced[y * w + x] = if x < 80 {
                left[y * w + x]
            } else {
                right[y * w + x]
            };
        }
    }
    let mut p4 = clean_audit_panel("spliced_blot");
    p4.modality = PanelModality::WesternBlot;
    p4.scale_bar = None;
    p4.patch_width = Some(w);
    p4.patch_height = Some(h);
    p4.patch_pixels = Some(spliced.clone());
    let rep4 = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p4.clone()],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        rep4.findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int004UnannotatedSplice),
        "pixel-spliced Western blot without disclosure must trigger INT-004"
    );

    // INT-005: clipped_by_membrane_edge=true cannot waive BOTH top & bottom < 2.5 BW margins!
    let mut p5_both = clean_audit_panel("blot_tight_both");
    p5_both.modality = PanelModality::WesternBlot;
    p5_both.scale_bar = None;
    p5_both.blot = Some(AuditBlotInfo {
        included_lanes: vec![1, 2, 3],
        lane_source_assets: vec![],
        splice_divider_after_positions: vec![],
        splice_disclosed_in_legend: false,
        margin_above_bw: Some(0.5),
        margin_below_bw: Some(0.5),
        clipped_by_membrane_edge: true,
        has_mw_ladder_calibration: true,
        normalizer_kind: Some("tpn".into()),
        hkp_invariance_validated: true,
        hkp_cv: None,
        hkp_anova_p: None,
    });
    let rep5_both = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p5_both.clone()],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        rep5_both.findings.iter().any(|f| {
            f.rule_id == AuditRuleId::Int005TightBlotCrop && f.severity == AuditSeverity::Error
        }),
        "clipped_by_membrane_edge must NOT waive BOTH top & bottom < 2.5 BW margins"
    );

    // One side clipped (0.5 BW) + other side generous (6.0 BW) passes cleanly!
    let mut p5_one = p5_both;
    p5_one.blot.as_mut().unwrap().margin_below_bw = Some(6.0);
    let rep5_one = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p5_one],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep5_one
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int005TightBlotCrop),
        "single-edge membrane clip with >= 5.0 BW opposite margin must pass INT-005"
    );
}

#[test]
fn reg_integrity_int006_aspect_angstrom_and_modality_exemptions() {
    // 1. 0.5% X/Y pixel rounding within 1e-2 passes; 3% distortion fails
    let mut p_ok = clean_audit_panel("xy_round");
    p_ok.scale_bar = Some(AuditScaleBar {
        present: true,
        unit: "um".into(),
        physical_size_x: Some(0.2500),
        physical_size_y: Some(0.2512), // 0.48% < 1%
        length_value: Some(20.0),
    });
    let mut p_ang = clean_audit_panel("cryo_em_ang");
    p_ang.scale_bar = Some(AuditScaleBar {
        present: true,
        unit: "Å".into(),
        physical_size_x: Some(1.06),
        physical_size_y: Some(1.06),
        length_value: Some(50.0),
    });
    let mut p_ang_word = clean_audit_panel("cryo_em_word");
    p_ang_word.scale_bar = Some(AuditScaleBar {
        present: true,
        unit: "angstrom".into(),
        physical_size_x: Some(1.06),
        physical_size_y: Some(1.06),
        length_value: Some(50.0),
    });
    let mut p_blot_inset = clean_audit_panel("blot_inset");
    p_blot_inset.modality = PanelModality::WesternBlot;
    p_blot_inset.inset_parent_id = Some("full_blot".into());
    p_blot_inset.scale_bar = None;
    let mut p_assay = clean_audit_panel("dot_assay");
    p_assay.modality = PanelModality::Assay;
    p_assay.scale_bar = None;

    let rep_clean = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p_ok, p_ang, p_ang_word, p_blot_inset, p_assay],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep_clean
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int006ScaleBarIntegrity),
        "expected 0 INT-006 findings on valid rounding/Å/blot-inset/assay, got {:?}",
        rep_clean.findings
    );

    // 3% aspect distortion still caught
    let mut p_dist = clean_audit_panel("xy_distorted");
    p_dist.scale_bar = Some(AuditScaleBar {
        present: true,
        unit: "um".into(),
        physical_size_x: Some(0.25),
        physical_size_y: Some(0.258), // > 3%
        length_value: Some(20.0),
    });
    let rep_dist = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p_dist],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(rep_dist
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int006ScaleBarIntegrity));
}

#[test]
fn reg_integrity_int007_okabe_ito_all_28_pairs_pass_and_red_green_hsv_caught() {
    let okabe_ito = [
        ("Black", "#000000"),
        ("Orange", "#E69F00"),
        ("SkyBlue", "#56B4E9"),
        ("BluishGreen", "#009E73"),
        ("Yellow", "#F0E442"),
        ("Blue", "#0072B2"),
        ("Vermilion", "#D55E00"),
        ("ReddishPurple", "#CC79A7"),
    ];
    for i in 0..okabe_ito.len() {
        for j in (i + 1)..okabe_ito.len() {
            let mut p = clean_audit_panel("oi_pair");
            p.channels = vec![
                AuditChannelDisplay {
                    channel_index: 0,
                    channel_name: okabe_ito[i].0.into(),
                    display_min: 0.0,
                    display_max: 255.0,
                    gamma: 1.0,
                    invert: false,
                    lut_name: okabe_ito[i].0.into(),
                    color_hex: Some(okabe_ito[i].1.into()),
                    bg_median: None,
                    bg_mad: None,
                },
                AuditChannelDisplay {
                    channel_index: 1,
                    channel_name: okabe_ito[j].0.into(),
                    display_min: 0.0,
                    display_max: 255.0,
                    gamma: 1.0,
                    invert: false,
                    lut_name: okabe_ito[j].0.into(),
                    color_hex: Some(okabe_ito[j].1.into()),
                    bg_median: None,
                    bg_mad: None,
                },
            ];
            let rep = run_integrity_audit(&IntegrityAuditInput {
                journal_profile: JournalProfile::NaturePortfolio,
                strict_cvd: true,
                panels: vec![p],
                technical_spec: None,
                is_brightfield: false,
            });
            assert!(
                !rep.findings
                    .iter()
                    .any(|f| f.rule_id == AuditRuleId::Int007CvdAccessibility),
                "Okabe-Ito pair ({}, {}) must NOT trigger INT-007: {:?}",
                okabe_ito[i].0,
                okabe_ito[j].0,
                rep.findings
            );
        }
    }

    // Red + Green via lut_name only (color_hex = None) AND HSV LUT must both trigger INT-007
    let mut p_rg = clean_audit_panel("rg_lut_only");
    p_rg.channels = vec![
        AuditChannelDisplay {
            channel_index: 0,
            channel_name: "RFP".into(),
            display_min: 0.0,
            display_max: 255.0,
            gamma: 1.0,
            invert: false,
            lut_name: "Red".into(),
            color_hex: None,
            bg_median: None,
            bg_mad: None,
        },
        AuditChannelDisplay {
            channel_index: 1,
            channel_name: "GFP".into(),
            display_min: 0.0,
            display_max: 255.0,
            gamma: 1.0,
            invert: false,
            lut_name: "Green".into(),
            color_hex: None,
            bg_median: None,
            bg_mad: None,
        },
    ];
    let rep_rg = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: true,
        panels: vec![p_rg],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(rep_rg
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int007CvdAccessibility));

    let mut p_hsv = clean_audit_panel("hsv_lut");
    p_hsv.channels[0].lut_name = "HSV".into();
    let rep_hsv = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: true,
        panels: vec![p_hsv],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(rep_hsv
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int007CvdAccessibility));
}

#[test]
fn reg_integrity_int008_int009_int010_and_int011_fixes() {
    // INT-008a: 8-bit dark background bg=0, mad=0, display_min=1 -> NO false alarm
    let mut p8a = clean_audit_panel("zero_bg_clean");
    p8a.channels[0].display_min = 1.0;
    p8a.channels[0].display_max = 255.0;
    p8a.channels[0].bg_median = Some(0.0);
    p8a.channels[0].bg_mad = Some(0.0);
    let rep8a = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p8a],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(!rep8a
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int008BackgroundBias));

    // INT-008b: Inverted blot membrane washout (display_max < bg_med - 3*MAD) -> caught!
    let mut p8b = clean_audit_panel("inv_washout");
    p8b.modality = PanelModality::WesternBlot;
    p8b.scale_bar = None;
    p8b.channels[0].invert = true;
    p8b.channels[0].display_min = 0.0;
    p8b.channels[0].display_max = 180.0;
    p8b.channels[0].bg_median = Some(230.0);
    p8b.channels[0].bg_mad = Some(4.0);
    let rep8b = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p8b],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(rep8b
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int008BackgroundBias));

    // INT-009: Same source asset + disjoint channel_index -> clean; 50% partial crop -> caught!
    let tex = make_textured_panel(192, 192, 27001);
    let mut p9_c0 = clean_audit_panel("fov_ch0");
    p9_c0.source_asset_id = Some("fov_shared".into());
    p9_c0.channels[0].channel_index = 0;
    p9_c0.patch_width = Some(192);
    p9_c0.patch_height = Some(192);
    p9_c0.patch_pixels = Some(tex.clone());
    let mut p9_c1 = clean_audit_panel("fov_ch1");
    p9_c1.source_asset_id = Some("fov_shared".into());
    p9_c1.channels[0].channel_index = 1;
    p9_c1.patch_width = Some(192);
    p9_c1.patch_height = Some(192);
    p9_c1.patch_pixels = Some(tex.clone());
    let rep9_disjoint = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p9_c0, p9_c1],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        !rep9_disjoint
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int009AccidentalDuplication),
        "disjoint channels from same source asset must not trigger INT-009"
    );

    let mut p9_dst = make_textured_panel(192, 192, 27002);
    for y in 0..128 {
        for x in 0..128 {
            p9_dst[(24 + y) * 192 + (32 + x)] = tex[(16 + y) * 192 + (20 + x)];
        }
    }
    let mut p9_a = clean_audit_panel("indep_a");
    p9_a.source_asset_id = Some("asset_a".into());
    p9_a.patch_width = Some(192);
    p9_a.patch_height = Some(192);
    p9_a.patch_pixels = Some(tex);
    let mut p9_b = clean_audit_panel("indep_b");
    p9_b.source_asset_id = Some("asset_b".into());
    p9_b.patch_width = Some(192);
    p9_b.patch_height = Some(192);
    p9_b.patch_pixels = Some(p9_dst);
    let rep9_crop = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p9_a, p9_b],
        technical_spec: None,
        is_brightfield: false,
    });
    assert!(
        rep9_crop
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int009AccidentalDuplication),
        "partial crop overlap between independent panels must trigger INT-009"
    );

    // INT-010: normalizer_kind="none" on quantitative blot + invalid hkp_cv / hkp_anova_p
    let mut p10 = clean_audit_panel("quant_blot_none");
    p10.modality = PanelModality::WesternBlot;
    p10.scale_bar = None;
    p10.blot = Some(AuditBlotInfo {
        included_lanes: vec![1, 2, 3],
        lane_source_assets: vec![],
        splice_divider_after_positions: vec![],
        splice_disclosed_in_legend: false,
        margin_above_bw: Some(6.0),
        margin_below_bw: Some(6.0),
        clipped_by_membrane_edge: false,
        has_mw_ladder_calibration: true,
        normalizer_kind: Some("none".into()),
        hkp_invariance_validated: false,
        hkp_cv: Some(-0.05),
        hkp_anova_p: Some(1.5),
    });
    let rep10 = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::NaturePortfolio,
        strict_cvd: false,
        panels: vec![p10],
        technical_spec: None,
        is_brightfield: false,
    });
    let int010_count = rep10
        .findings
        .iter()
        .filter(|f| f.rule_id == AuditRuleId::Int010HkpAndSourceData)
        .count();
    assert!(
        int010_count >= 2 && !rep10.passed,
        "expected both normalizer='none' warning and invalid HKP stats error, got {:?}",
        rep10.findings
    );

    // INT-011: <= 0 font/DPI rejected; ScienceAaas & JbcAsbmb editable_vector_text enforced;
    // PLOS tiff_compression=None passes while Some("jpeg") fails
    let mut bad_font = AuditFigureTechnicalSpec {
        width_mm: 120.0,
        height_mm: 100.0,
        effective_dpi: 300.0,
        font_family: "Arial".into(),
        min_font_size_pt: -5.0,
        panel_labels_lowercase: false,
        uses_lossy_jpeg: false,
        has_alpha_channel: false,
        tiff_compression: None,
        editable_vector_text: true,
    };
    let rep_cell = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::CellPress,
        strict_cvd: false,
        panels: vec![clean_audit_panel("p")],
        technical_spec: Some(bad_font.clone()),
        is_brightfield: false,
    });
    assert!(
        !rep_cell.passed
            && rep_cell.findings.iter().any(|f| f.rule_id
                == AuditRuleId::Int011JournalTechnicalPreflight
                && f.severity == AuditSeverity::Error)
    );

    bad_font.min_font_size_pt = 8.0;
    bad_font.editable_vector_text = false;
    for prof in [JournalProfile::ScienceAaas, JournalProfile::JbcAsbmb] {
        let rep = run_integrity_audit(&IntegrityAuditInput {
            journal_profile: prof,
            strict_cvd: false,
            panels: vec![clean_audit_panel("p")],
            technical_spec: Some(bad_font.clone()),
            is_brightfield: false,
        });
        assert!(
            !rep.passed
                && rep
                    .findings
                    .iter()
                    .any(|f| f.rule_id == AuditRuleId::Int011JournalTechnicalPreflight),
            "{prof:?} must reject outlined (non-editable) vector text"
        );
    }

    let plos_pdf = AuditFigureTechnicalSpec {
        width_mm: 120.0,
        height_mm: 100.0,
        effective_dpi: 300.0,
        font_family: "Arial".into(),
        min_font_size_pt: 10.0,
        panel_labels_lowercase: false,
        uses_lossy_jpeg: false,
        has_alpha_channel: false,
        tiff_compression: None,
        editable_vector_text: true,
    };
    let rep_plos_pdf = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::Plos,
        strict_cvd: false,
        panels: vec![clean_audit_panel("p")],
        technical_spec: Some(plos_pdf.clone()),
        is_brightfield: false,
    });
    assert!(
        !rep_plos_pdf
            .findings
            .iter()
            .any(|f| f.rule_id == AuditRuleId::Int011JournalTechnicalPreflight),
        "PLOS PDF/EPS (tiff_compression=None) must not fail LZW TIFF check: {:?}",
        rep_plos_pdf.findings
    );

    let mut plos_bad_tif = plos_pdf;
    plos_bad_tif.tiff_compression = Some("deflate".into());
    let rep_plos_bad = run_integrity_audit(&IntegrityAuditInput {
        journal_profile: JournalProfile::Plos,
        strict_cvd: false,
        panels: vec![clean_audit_panel("p")],
        technical_spec: Some(plos_bad_tif),
        is_brightfield: false,
    });
    assert!(rep_plos_bad
        .findings
        .iter()
        .any(|f| f.rule_id == AuditRuleId::Int011JournalTechnicalPreflight));
}
