//! Pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic **Multi-Stain Serial-Section
//! Slide Registration Engine** (aligns H&E <-> IHC <-> Multiplex IF without Python/OpenCV).
//!
//! Two-stage registration pipeline:
//! 1. **Stain-invariant structural representation:** Sobel gradient magnitude on normalized
//!    luminance so dark-on-light brightfield (H&E/IHC) and bright-on-dark fluorescence share
//!    consistent tissue edges.
//! 2. **Coarse rigid rotation + 2D FFT phase correlation translation** (testing candidate angles)
//!    followed by **regularized local block-matching non-rigid warp grid** with Jacobian
//!    folding check, exact ROI/point transfer, and aligned image warping for split-curtain QA.

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_cos, det_floor, det_sin, det_sqrt, fft_2d, NeumaierSum, PI};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RegistrationConfig {
    /// Maximum rotation search bound in degrees (e.g. `15.0`, or `180.0` for arbitrary orientation).
    pub max_rotation_deg: f64,
    /// Rotation search step in degrees (default `3.0`).
    pub rotation_step_deg: f64,
    /// Enable Stage 2 local non-rigid displacement grid refinement.
    pub enable_nonrigid: bool,
    /// Non-rigid displacement grid divisions along each axis (default `6`).
    pub grid_divisions: usize,
    /// Max local non-rigid displacement in pixels (default `12.0`).
    pub max_local_shift_px: f64,
}

impl Default for RegistrationConfig {
    fn default() -> Self {
        Self {
            max_rotation_deg: 15.0,
            rotation_step_deg: 3.0,
            enable_nonrigid: true,
            grid_divisions: 6,
            max_local_shift_px: 12.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RegistrationTransform {
    pub fixed_width: usize,
    pub fixed_height: usize,
    pub moving_width: usize,
    pub moving_height: usize,
    /// Rotation applied to moving image around center (degrees, CCW).
    pub rotation_deg: f64,
    /// Translation applied after rotation (`x_fixed = R(x_moving - c_m) + c_f + (tx, ty)`).
    pub tx_px: f64,
    pub ty_px: f64,
    pub grid_cols: usize,
    pub grid_rows: usize,
    /// Local residual displacement (`dx`, `dy`) mapping fixed -> moving refinement on control grid.
    pub residual_dx: Vec<f64>,
    pub residual_dy: Vec<f64>,
    pub ncc_before: f64,
    pub ncc_after_rigid: f64,
    pub ncc_after_nonrigid: f64,
    pub min_jacobian_det: f64,
    pub mean_residual_shift_px: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferredPolygon {
    pub name: String,
    pub vertices: Vec<(f64, f64)>,
}

fn next_pow2(n: usize) -> usize {
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

/// Convert any `1..C` channel plane stack to a stain-invariant normalized Sobel edge map
/// so brightfield H&E/IHC and fluorescence/multiplex IF register cleanly.
fn build_stain_invariant_edge_map(
    planes: &[&[f64]],
    width: usize,
    height: usize,
) -> EngineResult<Vec<f64>> {
    if planes.is_empty() || width < 4 || height < 4 {
        return Err(EngineError::InvalidInput(
            "registration: images must be at least 4x4 with >= 1 channel".to_string(),
        ));
    }
    let npix = width.saturating_mul(height);
    for p in planes {
        if p.len() != npix {
            return Err(EngineError::DimensionMismatch {
                expected: npix.to_string(),
                actual: p.len().to_string(),
            });
        }
    }

    let mut lum = vec![0.0_f64; npix];
    let inv_c = 1.0 / (planes.len() as f64);
    for p in planes {
        let mut lo = f64::INFINITY;
        let mut hi = f64::NEG_INFINITY;
        for &v in *p {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
            }
        }
        let span = if hi > lo { hi - lo } else { 1.0 };
        for i in 0..npix {
            let norm = ((p[i] - lo) / span).clamp(0.0, 1.0);
            lum[i] += norm * inv_c;
        }
    }

    // Sobel gradient magnitude (polarity-invariant between brightfield & fluorescence!)
    let mut edge = vec![0.0_f64; npix];
    let mut sum = NeumaierSum::new();
    let mut sum_sq = NeumaierSum::new();
    for y in 1..(height - 1) {
        for x in 1..(width - 1) {
            let tl = lum[(y - 1) * width + (x - 1)];
            let tc = lum[(y - 1) * width + x];
            let tr = lum[(y - 1) * width + (x + 1)];
            let ml = lum[y * width + (x - 1)];
            let mr = lum[y * width + (x + 1)];
            let bl = lum[(y + 1) * width + (x - 1)];
            let bc = lum[(y + 1) * width + x];
            let br = lum[(y + 1) * width + (x + 1)];
            let gx = -tl + tr - 2.0 * ml + 2.0 * mr - bl + br;
            let gy = -tl - 2.0 * tc - tr + bl + 2.0 * bc + br;
            let mag = det_sqrt(gx * gx + gy * gy);
            edge[y * width + x] = mag;
            sum.add(mag);
            sum_sq.add(mag * mag);
        }
    }
    let mean = sum.total() / (npix as f64);
    let sd = det_sqrt(((sum_sq.total() / (npix as f64)) - mean * mean).max(0.0));
    // Keep background strictly at 0.0 (divide by sd without subtracting mean) so out-of-bounds
    // zero padding during rotation matches empty glass rather than creating artificial border edges.
    if sd > 1e-12 {
        for v in &mut edge {
            *v /= sd;
        }
    }
    Ok(edge)
}

fn bilinear_sample(img: &[f64], w: usize, h: usize, x: f64, y: f64) -> f64 {
    if !x.is_finite()
        || !y.is_finite()
        || x < 0.0
        || y < 0.0
        || x > (w - 1) as f64
        || y > (h - 1) as f64
    {
        return 0.0;
    }
    let x0 = det_floor(x) as usize;
    let y0 = det_floor(y) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = x - (x0 as f64);
    let fy = y - (y0 as f64);
    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];
    let top = v00 + fx * (v10 - v00);
    let bot = v01 + fx * (v11 - v01);
    top + fy * (bot - top)
}

#[allow(clippy::too_many_arguments)]
fn rotate_and_shift_to_fixed(
    moving: &[f64],
    mw: usize,
    mh: usize,
    fw: usize,
    fh: usize,
    angle_deg: f64,
    tx: f64,
    ty: f64,
) -> Vec<f64> {
    let rad = angle_deg * PI / 180.0;
    let ca = det_cos(rad);
    let sa = det_sin(rad);
    let cfx = (fw as f64) * 0.5;
    let cfy = (fh as f64) * 0.5;
    let cmx = (mw as f64) * 0.5;
    let cmy = (mh as f64) * 0.5;

    let mut out = vec![0.0_f64; fw * fh];
    for y in 0..fh {
        let dy = (y as f64) - cfy - ty;
        for x in 0..fw {
            let dx = (x as f64) - cfx - tx;
            // Inverse rotation: x_m = R(-theta)(x_f - c_f - t) + c_m
            let mx = ca * dx + sa * dy + cmx;
            let my = -sa * dx + ca * dy + cmy;
            out[y * fw + x] = bilinear_sample(moving, mw, mh, mx, my);
        }
    }
    out
}

fn ncc_score(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    for i in 0..n {
        sa.add(a[i]);
        sb.add(b[i]);
    }
    let ma = sa.total() / (n as f64);
    let mb = sb.total() / (n as f64);
    let mut num = NeumaierSum::new();
    let mut da = NeumaierSum::new();
    let mut db = NeumaierSum::new();
    for i in 0..n {
        let va = a[i] - ma;
        let vb = b[i] - mb;
        num.add(va * vb);
        da.add(va * va);
        db.add(vb * vb);
    }
    let denom = det_sqrt(da.total() * db.total());
    if denom > 1e-12 {
        (num.total() / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// 2D FFT cross-correlation translation estimate between `fixed` and `rotated_moving` (same size).
fn fft_best_shift(fixed: &[f64], moving: &[f64], w: usize, h: usize) -> (f64, f64, f64) {
    let pw = next_pow2(w).min(512);
    let ph = next_pow2(h).min(512);
    let sx = (w as f64) / (pw as f64);
    let sy = (h as f64) / (ph as f64);

    let mut fa_re = vec![0.0_f64; pw * ph];
    let mut fa_im = vec![0.0_f64; pw * ph];
    let mut fb_re = vec![0.0_f64; pw * ph];
    let mut fb_im = vec![0.0_f64; pw * ph];

    let mut mean_a = NeumaierSum::new();
    let mut mean_b = NeumaierSum::new();
    for y in 0..ph {
        let fy = ((y as f64) * sy).min((h - 1) as f64);
        for x in 0..pw {
            let fx = ((x as f64) * sx).min((w - 1) as f64);
            let va = bilinear_sample(fixed, w, h, fx, fy);
            let vb = bilinear_sample(moving, w, h, fx, fy);
            fa_re[y * pw + x] = va;
            fb_re[y * pw + x] = vb;
            mean_a.add(va);
            mean_b.add(vb);
        }
    }
    let ma = mean_a.total() / ((pw * ph) as f64);
    let mb = mean_b.total() / ((pw * ph) as f64);
    for i in 0..(pw * ph) {
        fa_re[i] -= ma;
        fb_re[i] -= mb;
    }

    fft_2d(&mut fa_re, &mut fa_im, pw, ph, false);
    fft_2d(&mut fb_re, &mut fb_im, pw, ph, false);

    // Zero-mean FFT cross-correlation: F_fixed * conj(F_moving) directly maximizes NCC without
    // amplifying high-frequency bilinear rotation noise.
    let mut c_re = vec![0.0_f64; pw * ph];
    let mut c_im = vec![0.0_f64; pw * ph];
    for i in 0..(pw * ph) {
        let ar = fa_re[i];
        let ai = fa_im[i];
        let br = fb_re[i];
        let bi = -fb_im[i]; // conj
        c_re[i] = ar * br - ai * bi;
        c_im[i] = ar * bi + ai * br;
    }

    fft_2d(&mut c_re, &mut c_im, pw, ph, true);

    let mut best_x = 0usize;
    let mut best_y = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for y in 0..ph {
        for x in 0..pw {
            let v = c_re[y * pw + x];
            if v > best_val {
                best_val = v;
                best_x = x;
                best_y = y;
            }
        }
    }
    let shift_x_grid = if best_x > pw / 2 {
        (best_x as isize) - (pw as isize)
    } else {
        best_x as isize
    };
    let shift_y_grid = if best_y > ph / 2 {
        (best_y as isize) - (ph as isize)
    } else {
        best_y as isize
    };
    (
        (shift_x_grid as f64) * sx,
        (shift_y_grid as f64) * sy,
        best_val,
    )
}

/// Register a moving slide onto a fixed reference slide (supports brightfield H&E <-> IHC <-> Multiplex IF).
pub fn register_serial_slides(
    fixed_planes: &[&[f64]],
    fixed_width: usize,
    fixed_height: usize,
    moving_planes: &[&[f64]],
    moving_width: usize,
    moving_height: usize,
    config: &RegistrationConfig,
) -> EngineResult<RegistrationTransform> {
    let fixed_edge = build_stain_invariant_edge_map(fixed_planes, fixed_width, fixed_height)?;
    let moving_edge = build_stain_invariant_edge_map(moving_planes, moving_width, moving_height)?;

    let baseline_warp = rotate_and_shift_to_fixed(
        &moving_edge,
        moving_width,
        moving_height,
        fixed_width,
        fixed_height,
        0.0,
        0.0,
        0.0,
    );
    let ncc_before = ncc_score(&fixed_edge, &baseline_warp);

    // Stage 1: Coarse angle sweep + FFT phase correlation translation
    let max_rot = config.max_rotation_deg.clamp(0.0, 180.0);
    let step_rot = config.rotation_step_deg.clamp(0.5, 45.0);
    let mut angles = vec![0.0_f64];
    if max_rot > 0.0 {
        let steps = det_floor(max_rot / step_rot) as usize;
        for s in 1..=steps.min(90) {
            let a = (s as f64) * step_rot;
            angles.push(a);
            angles.push(-a);
        }
    }

    let mut best_angle = 0.0_f64;
    let mut best_tx = 0.0_f64;
    let mut best_ty = 0.0_f64;
    let mut best_ncc = ncc_before;

    for &ang in &angles {
        let rot = rotate_and_shift_to_fixed(
            &moving_edge,
            moving_width,
            moving_height,
            fixed_width,
            fixed_height,
            ang,
            0.0,
            0.0,
        );
        let (dx, dy, _) = fft_best_shift(&fixed_edge, &rot, fixed_width, fixed_height);
        let shifted = rotate_and_shift_to_fixed(
            &moving_edge,
            moving_width,
            moving_height,
            fixed_width,
            fixed_height,
            ang,
            dx,
            dy,
        );
        let score = ncc_score(&fixed_edge, &shifted);
        if score > best_ncc {
            best_ncc = score;
            best_angle = ang;
            best_tx = dx;
            best_ty = dy;
        }
    }

    // Fine 1-degree rotation & 1-pixel translation coordinate polish
    for fine_step in [1.0_f64, 0.25_f64] {
        for da in [-fine_step, 0.0, fine_step] {
            let cand_a = best_angle + da;
            for dty in [-1.0_f64, 0.0, 1.0_f64] {
                for dtx in [-1.0_f64, 0.0, 1.0_f64] {
                    if da == 0.0 && dtx == 0.0 && dty == 0.0 {
                        continue;
                    }
                    let cand_tx = best_tx + dtx;
                    let cand_ty = best_ty + dty;
                    let warped = rotate_and_shift_to_fixed(
                        &moving_edge,
                        moving_width,
                        moving_height,
                        fixed_width,
                        fixed_height,
                        cand_a,
                        cand_tx,
                        cand_ty,
                    );
                    let sc = ncc_score(&fixed_edge, &warped);
                    if sc > best_ncc {
                        best_ncc = sc;
                        best_angle = cand_a;
                        best_tx = cand_tx;
                        best_ty = cand_ty;
                    }
                }
            }
        }
    }

    let rigid_warped = rotate_and_shift_to_fixed(
        &moving_edge,
        moving_width,
        moving_height,
        fixed_width,
        fixed_height,
        best_angle,
        best_tx,
        best_ty,
    );
    let ncc_after_rigid = best_ncc;

    // Stage 2: Smooth local block-matching non-rigid control grid
    let grid_cols = config.grid_divisions.clamp(2, 16);
    let grid_rows = config.grid_divisions.clamp(2, 16);
    let mut residual_dx = vec![0.0_f64; grid_cols * grid_rows];
    let mut residual_dy = vec![0.0_f64; grid_cols * grid_rows];

    if config.enable_nonrigid && fixed_width >= 16 && fixed_height >= 16 {
        let max_s = (det_floor(config.max_local_shift_px.clamp(1.0, 24.0)) as isize).max(1);
        let cell_w = (fixed_width / grid_cols).max(4);
        let cell_h = (fixed_height / grid_rows).max(4);
        let half_w = (cell_w / 2).max(3);
        let half_h = (cell_h / 2).max(3);

        for gy in 0..grid_rows {
            let cy = ((gy as f64 + 0.5) * (fixed_height as f64) / (grid_rows as f64)) as usize;
            for gx in 0..grid_cols {
                let cx = ((gx as f64 + 0.5) * (fixed_width as f64) / (grid_cols as f64)) as usize;
                let mut best_dx = 0isize;
                let mut best_dy = 0isize;
                let mut best_local = f64::NEG_INFINITY;

                let step_s = if max_s > 6 { 2isize } else { 1isize };
                let mut sdy = -max_s;
                while sdy <= max_s {
                    let mut sdx = -max_s;
                    while sdx <= max_s {
                        let mut dot = 0.0_f64;
                        let mut na = 0.0_f64;
                        let mut nb = 0.0_f64;
                        let y0 = cy.saturating_sub(half_h);
                        let y1 = (cy + half_h).min(fixed_height);
                        let x0 = cx.saturating_sub(half_w);
                        let x1 = (cx + half_w).min(fixed_width);
                        for y in y0..y1 {
                            let my = (y as isize) + sdy;
                            if my < 0 || (my as usize) >= fixed_height {
                                continue;
                            }
                            for x in x0..x1 {
                                let mx = (x as isize) + sdx;
                                if mx < 0 || (mx as usize) >= fixed_width {
                                    continue;
                                }
                                let a = fixed_edge[y * fixed_width + x];
                                let b = rigid_warped[(my as usize) * fixed_width + (mx as usize)];
                                dot += a * b;
                                na += a * a;
                                nb += b * b;
                            }
                        }
                        let denom = det_sqrt(na * nb);
                        let sc = if denom > 1e-9 { dot / denom } else { 0.0 };
                        // Small L2 smoothness preference for 0 shift on ties
                        let reg_sc = sc - 1e-4 * ((sdx * sdx + sdy * sdy) as f64);
                        if reg_sc > best_local {
                            best_local = reg_sc;
                            best_dx = sdx;
                            best_dy = sdy;
                        }
                        sdx += step_s;
                    }
                    sdy += step_s;
                }
                if best_local > 0.15 {
                    residual_dx[gy * grid_cols + gx] = best_dx as f64;
                    residual_dy[gy * grid_cols + gx] = best_dy as f64;
                }
            }
        }

        // Smooth displacement grid twice with 3x3 binomial filter to keep warp diffeomorphic
        for _ in 0..2 {
            let prev_x = residual_dx.clone();
            let prev_y = residual_dy.clone();
            for gy in 0..grid_rows {
                for gx in 0..grid_cols {
                    let mut sx = 0.0_f64;
                    let mut sy = 0.0_f64;
                    let mut wsum = 0.0_f64;
                    for dy in -1isize..=1 {
                        let ny = (gy as isize) + dy;
                        if ny < 0 || (ny as usize) >= grid_rows {
                            continue;
                        }
                        for dx in -1isize..=1 {
                            let nx = (gx as isize) + dx;
                            if nx < 0 || (nx as usize) >= grid_cols {
                                continue;
                            }
                            let wt = if dx == 0 && dy == 0 {
                                4.0
                            } else if dx == 0 || dy == 0 {
                                2.0
                            } else {
                                1.0
                            };
                            let idx = (ny as usize) * grid_cols + (nx as usize);
                            sx += wt * prev_x[idx];
                            sy += wt * prev_y[idx];
                            wsum += wt;
                        }
                    }
                    residual_dx[gy * grid_cols + gx] = sx / wsum;
                    residual_dy[gy * grid_cols + gx] = sy / wsum;
                }
            }
        }
    }

    // Check minimum Jacobian determinant on grid (guard against non-invertible folds)
    let spacing_x = (fixed_width as f64) / (grid_cols as f64);
    let spacing_y = (fixed_height as f64) / (grid_rows as f64);
    let mut min_jac = 1.0_f64;
    for gy in 0..grid_rows.saturating_sub(1) {
        for gx in 0..grid_cols.saturating_sub(1) {
            let i00 = gy * grid_cols + gx;
            let i10 = gy * grid_cols + (gx + 1);
            let i01 = (gy + 1) * grid_cols + gx;
            let dux_dx = 1.0 + (residual_dx[i10] - residual_dx[i00]) / spacing_x.max(1.0);
            let duy_dy = 1.0 + (residual_dy[i01] - residual_dy[i00]) / spacing_y.max(1.0);
            let dux_dy = (residual_dx[i01] - residual_dx[i00]) / spacing_y.max(1.0);
            let duy_dx = (residual_dy[i10] - residual_dy[i00]) / spacing_x.max(1.0);
            let det = dux_dx * duy_dy - dux_dy * duy_dx;
            if det < min_jac {
                min_jac = det;
            }
        }
    }
    if min_jac < 0.1 {
        // Reject non-diffeomorphic local warp and fall back safely to pure rigid alignment
        residual_dx.fill(0.0);
        residual_dy.fill(0.0);
        min_jac = 1.0;
    }

    let mut transform = RegistrationTransform {
        fixed_width,
        fixed_height,
        moving_width,
        moving_height,
        rotation_deg: best_angle,
        tx_px: best_tx,
        ty_px: best_ty,
        grid_cols,
        grid_rows,
        residual_dx,
        residual_dy,
        ncc_before,
        ncc_after_rigid,
        ncc_after_nonrigid: ncc_after_rigid,
        min_jacobian_det: min_jac,
        mean_residual_shift_px: 0.0,
    };

    let warped_final = warp_plane_moving_to_fixed(&moving_edge, &transform)?;
    let ncc_final = ncc_score(&fixed_edge, &warped_final);
    if ncc_final < ncc_after_rigid {
        transform.residual_dx.fill(0.0);
        transform.residual_dy.fill(0.0);
        transform.ncc_after_nonrigid = ncc_after_rigid;
        transform.min_jacobian_det = 1.0;
    } else {
        transform.ncc_after_nonrigid = ncc_final;
        let mut mag_sum = 0.0_f64;
        for i in 0..transform.residual_dx.len() {
            mag_sum += det_sqrt(
                transform.residual_dx[i] * transform.residual_dx[i]
                    + transform.residual_dy[i] * transform.residual_dy[i],
            );
        }
        transform.mean_residual_shift_px = mag_sum / (transform.residual_dx.len().max(1) as f64);
    }

    Ok(transform)
}

fn sample_residual(t: &RegistrationTransform, x_fixed: f64, y_fixed: f64) -> (f64, f64) {
    if t.grid_cols == 0 || t.grid_rows == 0 || t.residual_dx.is_empty() {
        return (0.0, 0.0);
    }
    let gx = (x_fixed / (t.fixed_width.max(1) as f64)) * (t.grid_cols as f64) - 0.5;
    let gy = (y_fixed / (t.fixed_height.max(1) as f64)) * (t.grid_rows as f64) - 0.5;
    let gx_c = gx.clamp(0.0, (t.grid_cols - 1) as f64);
    let gy_c = gy.clamp(0.0, (t.grid_rows - 1) as f64);
    let dx = bilinear_sample(&t.residual_dx, t.grid_cols, t.grid_rows, gx_c, gy_c);
    let dy = bilinear_sample(&t.residual_dy, t.grid_cols, t.grid_rows, gx_c, gy_c);
    (dx, dy)
}

/// Map a coordinate `(x_fixed, y_fixed)` on the reference slide to its corresponding location
/// `(x_moving, y_moving)` on the moving slide (used to transfer ROIs from fixed -> moving).
pub fn map_fixed_to_moving(t: &RegistrationTransform, x_fixed: f64, y_fixed: f64) -> (f64, f64) {
    let (rdx, rdy) = sample_residual(t, x_fixed, y_fixed);
    let fx = x_fixed + rdx;
    let fy = y_fixed + rdy;
    let rad = t.rotation_deg * PI / 180.0;
    let ca = det_cos(rad);
    let sa = det_sin(rad);
    let cfx = (t.fixed_width as f64) * 0.5;
    let cfy = (t.fixed_height as f64) * 0.5;
    let cmx = (t.moving_width as f64) * 0.5;
    let cmy = (t.moving_height as f64) * 0.5;
    let dx = fx - cfx - t.tx_px;
    let dy = fy - cfy - t.ty_px;
    (ca * dx + sa * dy + cmx, -sa * dx + ca * dy + cmy)
}

/// Map a coordinate `(x_moving, y_moving)` on the moving slide into fixed reference coordinates
/// (used to transfer ROIs from moving -> fixed).
pub fn map_moving_to_fixed(t: &RegistrationTransform, x_moving: f64, y_moving: f64) -> (f64, f64) {
    let rad = t.rotation_deg * PI / 180.0;
    let ca = det_cos(rad);
    let sa = det_sin(rad);
    let cfx = (t.fixed_width as f64) * 0.5;
    let cfy = (t.fixed_height as f64) * 0.5;
    let cmx = (t.moving_width as f64) * 0.5;
    let cmy = (t.moving_height as f64) * 0.5;
    let dx = x_moving - cmx;
    let dy = y_moving - cmy;
    let mut fx = ca * dx - sa * dy + cfx + t.tx_px;
    let mut fy = sa * dx + ca * dy + cfy + t.ty_px;
    // Fixed-point inversion of smooth local residual displacement
    for _ in 0..4 {
        let (rdx, rdy) = sample_residual(t, fx, fy);
        fx = ca * dx - sa * dy + cfx + t.tx_px - rdx;
        fy = sa * dx + ca * dy + cfy + t.ty_px - rdy;
    }
    (fx, fy)
}

/// Transfer polygons/annotations from fixed slide into moving slide coordinates (or vice versa).
pub fn transfer_polygons(
    t: &RegistrationTransform,
    polygons: &[TransferredPolygon],
    fixed_to_moving: bool,
) -> Vec<TransferredPolygon> {
    polygons
        .iter()
        .map(|poly| TransferredPolygon {
            name: poly.name.clone(),
            vertices: poly
                .vertices
                .iter()
                .map(|&(x, y)| {
                    if fixed_to_moving {
                        map_fixed_to_moving(t, x, y)
                    } else {
                        map_moving_to_fixed(t, x, y)
                    }
                })
                .collect(),
        })
        .collect()
}

/// Warp a single `moving` channel plane into the fixed slide coordinate frame.
pub fn warp_plane_moving_to_fixed(
    moving_plane: &[f64],
    t: &RegistrationTransform,
) -> EngineResult<Vec<f64>> {
    if moving_plane.len() != t.moving_width.saturating_mul(t.moving_height) {
        return Err(EngineError::DimensionMismatch {
            expected: t.moving_width.saturating_mul(t.moving_height).to_string(),
            actual: moving_plane.len().to_string(),
        });
    }
    let mut out = vec![0.0_f64; t.fixed_width * t.fixed_height];
    for y in 0..t.fixed_height {
        for x in 0..t.fixed_width {
            let (mx, my) = map_fixed_to_moving(t, x as f64, y as f64);
            out[y * t.fixed_width + x] =
                bilinear_sample(moving_plane, t.moving_width, t.moving_height, mx, my);
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registers_cross_modality_shifted_and_rotated_serial_slide() {
        let w = 64usize;
        let h = 64usize;
        // Fixed slide: brightfield (asymmetric dark tissue biopsy with internal gland lumen on bright glass)
        let mut fixed = vec![240.0_f64; w * h];
        for y in 14..50 {
            for x in 14..50 {
                let in_main = (18..44).contains(&y) && (18..42).contains(&x);
                let in_lobe = (28..48).contains(&y) && (34..50).contains(&x);
                let in_lumen = (x as isize - 26).pow(2) + (y as isize - 26).pow(2) < 20;
                if (in_main || in_lobe) && !in_lumen {
                    fixed[y * w + x] = 65.0;
                }
            }
        }
        // Moving slide: inverted fluorescence (bright tissue on dark background), shifted by (-5, +4) & rotated -6 deg
        let mut moving_base = vec![10.0_f64; w * h];
        for i in 0..(w * h) {
            moving_base[i] = 255.0 - fixed[i];
        }
        let moving = rotate_and_shift_to_fixed(&moving_base, w, h, w, h, -6.0, -5.0, 4.0);

        let cfg = RegistrationConfig {
            max_rotation_deg: 12.0,
            rotation_step_deg: 3.0,
            enable_nonrigid: true,
            grid_divisions: 4,
            max_local_shift_px: 4.0,
        };
        let reg = register_serial_slides(&[&fixed], w, h, &[&moving], w, h, &cfg).unwrap();
        assert!(reg.ncc_after_rigid > reg.ncc_before + 0.15);
        assert!(
            (reg.rotation_deg - 6.0).abs() <= 2.0,
            "rot={}",
            reg.rotation_deg
        );
        assert!((reg.tx_px - 5.0).abs() <= 2.0, "tx={}", reg.tx_px);
        assert!((reg.ty_px + 4.0).abs() <= 2.0, "ty={}", reg.ty_px);
        assert!(reg.min_jacobian_det >= 0.1);

        // Verify roundtrip point mapping
        let (mx, my) = map_fixed_to_moving(&reg, 32.0, 32.0);
        let (fx, fy) = map_moving_to_fixed(&reg, mx, my);
        assert!((fx - 32.0).abs() < 1.0);
        assert!((fy - 32.0).abs() < 1.0);
    }
}
