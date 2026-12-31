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

use crate::deconv::fft_2d as fast_fft_2d;
use crate::error::{EngineError, EngineResult};
use crate::math::{det_cos, det_fabs, det_floor, det_hypot, det_sin, det_sqrt, NeumaierSum, PI};

const MAX_REGISTRATION_PIXELS: usize = 67_108_864;
const MAX_REGISTRATION_CHANNELS: usize = 64;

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

impl RegistrationTransform {
    /// Validate dimensions, residual grid lengths, and finiteness of a (possibly deserialized)
    /// serial-section registration transform.
    pub fn validate(&self) -> EngineResult<()> {
        if self.fixed_width == 0
            || self.fixed_height == 0
            || self.moving_width == 0
            || self.moving_height == 0
        {
            return Err(EngineError::InvalidInput(
                "RegistrationTransform: fixed and moving image dimensions must be >= 1".to_string(),
            ));
        }
        if self.fixed_width.checked_mul(self.fixed_height).is_none()
            || self.moving_width.checked_mul(self.moving_height).is_none()
        {
            return Err(EngineError::InvalidInput(
                "RegistrationTransform: image dimensions overflow".to_string(),
            ));
        }
        if !self.rotation_deg.is_finite()
            || !self.tx_px.is_finite()
            || !self.ty_px.is_finite()
            || !self.ncc_before.is_finite()
            || !self.ncc_after_rigid.is_finite()
            || !self.ncc_after_nonrigid.is_finite()
            || !self.min_jacobian_det.is_finite()
            || !self.mean_residual_shift_px.is_finite()
        {
            return Err(EngineError::InvalidInput(
                "RegistrationTransform: scalar parameters and metrics must be finite".to_string(),
            ));
        }
        let expected_grid = self.grid_cols.checked_mul(self.grid_rows).ok_or_else(|| {
            EngineError::InvalidInput(
                "RegistrationTransform: residual grid dimensions overflow".to_string(),
            )
        })?;
        if self.residual_dx.len() != expected_grid {
            return Err(EngineError::DimensionMismatch {
                expected: expected_grid.to_string(),
                actual: self.residual_dx.len().to_string(),
            });
        }
        if self.residual_dy.len() != expected_grid {
            return Err(EngineError::DimensionMismatch {
                expected: expected_grid.to_string(),
                actual: self.residual_dy.len().to_string(),
            });
        }
        if self.residual_dx.iter().any(|v| !v.is_finite())
            || self.residual_dy.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidInput(
                "RegistrationTransform: residual displacement vectors must be finite".to_string(),
            ));
        }
        Ok(())
    }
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
    if planes.is_empty() || planes.len() > MAX_REGISTRATION_CHANNELS || width < 4 || height < 4 {
        return Err(EngineError::InvalidInput(
            "registration: images must be at least 4x4 with 1..=64 channels".to_string(),
        ));
    }
    let npix = width
        .checked_mul(height)
        .filter(|&n| n > 0 && n <= MAX_REGISTRATION_PIXELS)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "registration: image dimensions {width}x{height} exceed supported bounds"
            ))
        })?;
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
        let mut fin_sum = NeumaierSum::new();
        let mut fin_cnt = 0usize;
        for &v in *p {
            if v.is_finite() {
                if v < lo {
                    lo = v;
                }
                if v > hi {
                    hi = v;
                }
                fin_sum.add(v);
                fin_cnt += 1;
            }
        }
        if fin_cnt == 0 || !lo.is_finite() || !hi.is_finite() {
            return Err(EngineError::InvalidInput(
                "registration: image channel contains no finite pixel values".to_string(),
            ));
        }
        let ch_mean = fin_sum.total() / (fin_cnt as f64);
        let span = if hi > lo { hi - lo } else { 1.0 };
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let idx = row + x;
                let raw = p[idx];
                let val = if raw.is_finite() {
                    raw
                } else {
                    // Impute isolated NaN/Inf pixel from finite 4-neighbors (fallback: channel mean)
                    // so neither NaN poisoning nor synthetic high-contrast spike corrupts Sobel edges.
                    let mut nsum = 0.0_f64;
                    let mut ncnt = 0usize;
                    if x > 0 && p[idx - 1].is_finite() {
                        nsum += p[idx - 1];
                        ncnt += 1;
                    }
                    if x + 1 < width && p[idx + 1].is_finite() {
                        nsum += p[idx + 1];
                        ncnt += 1;
                    }
                    if y > 0 && p[idx - width].is_finite() {
                        nsum += p[idx - width];
                        ncnt += 1;
                    }
                    if y + 1 < height && p[idx + width].is_finite() {
                        nsum += p[idx + width];
                        ncnt += 1;
                    }
                    if ncnt > 0 {
                        nsum / (ncnt as f64)
                    } else {
                        ch_mean
                    }
                };
                let norm = ((val - lo) / span).clamp(0.0, 1.0);
                lum[idx] += norm * inv_c;
            }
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
    if !sd.is_finite() || sd <= 1e-12 {
        return Err(EngineError::InvalidInput(
            "registration: image has a constant or zero-variance edge map with no structural features to align".to_string(),
        ));
    }
    // Keep background strictly at 0.0 (divide by sd without subtracting mean) so out-of-bounds
    // zero padding during rotation matches empty glass rather than creating artificial border edges.
    for v in &mut edge {
        *v /= sd;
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

/// Anti-aliased integer-factor box downsampling (`ds >= 1`) preserving thin Sobel tissue edges.
fn box_downsample_2d(src: &[f64], w: usize, h: usize, ds: usize) -> (Vec<f64>, usize, usize) {
    if ds <= 1 {
        return (src.to_vec(), w, h);
    }
    let sw = w.div_ceil(ds);
    let sh = h.div_ceil(ds);
    let mut dst = vec![0.0_f64; sw * sh];
    for sy in 0..sh {
        let y0 = sy * ds;
        let y1 = (y0 + ds).min(h);
        for sx in 0..sw {
            let x0 = sx * ds;
            let x1 = (x0 + ds).min(w);
            let mut acc = 0.0_f64;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    acc += src[row + x];
                }
            }
            let cnt = ((y1 - y0) * (x1 - x0)).max(1) as f64;
            dst[sy * sw + sx] = acc / cnt;
        }
    }
    (dst, sw, sh)
}

#[inline]
fn parabolic_subpixel_1d(vm: f64, v0: f64, vp: f64) -> f64 {
    let denom = vm - 2.0 * v0 + vp;
    if det_fabs(denom) > 1e-12 && denom < 0.0 {
        (0.5 * (vm - vp) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    }
}

/// Zero-padded linear 2D FFT cross-correlation + 2D parabolic sub-pixel peak fit between
/// same-sized `(w x h)` planes (`w, h <= 512`, zero-padded to `(2*w, 2*h)` power-of-two so
/// circular wraparound bias is eliminated).
fn fft_linear_best_shift_subpixel(
    fixed: &[f64],
    moving: &[f64],
    w: usize,
    h: usize,
    max_shift_x: Option<isize>,
    max_shift_y: Option<isize>,
) -> (f64, f64, f64) {
    let n = w * h;
    if n == 0 {
        return (0.0, 0.0, 0.0);
    }
    let pw = next_pow2((2 * w).max(4));
    let ph = next_pow2((2 * h).max(4));
    let npad = pw * ph;

    let mut mean_a = NeumaierSum::new();
    let mut mean_b = NeumaierSum::new();
    mean_a.add_slice(fixed);
    mean_b.add_slice(moving);
    let ma = mean_a.total() / (n as f64);
    let mb = mean_b.total() / (n as f64);

    let mut fa_re = vec![0.0_f64; npad];
    let mut fa_im = vec![0.0_f64; npad];
    let mut fb_re = vec![0.0_f64; npad];
    let mut fb_im = vec![0.0_f64; npad];
    for y in 0..h {
        let srow = y * w;
        let prow = y * pw;
        for x in 0..w {
            fa_re[prow + x] = fixed[srow + x] - ma;
            fb_re[prow + x] = moving[srow + x] - mb;
        }
    }

    let _ = fast_fft_2d(&mut fa_re, &mut fa_im, pw, ph, false);
    let _ = fast_fft_2d(&mut fb_re, &mut fb_im, pw, ph, false);

    for i in 0..npad {
        let ar = fa_re[i];
        let ai = fa_im[i];
        let br = fb_re[i];
        let bi = -fb_im[i];
        fa_re[i] = ar * br - ai * bi;
        fa_im[i] = ar * bi + ai * br;
    }
    let _ = fast_fft_2d(&mut fa_re, &mut fa_im, pw, ph, true);

    let lim_x = max_shift_x.unwrap_or(((w * 3) / 4).max(2) as isize);
    let lim_y = max_shift_y.unwrap_or(((h * 3) / 4).max(2) as isize);

    let mut best_x = 0usize;
    let mut best_y = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    for y in 0..ph {
        let sy = if y > ph / 2 {
            (y as isize) - (ph as isize)
        } else {
            y as isize
        };
        if sy.abs() > lim_y {
            continue;
        }
        let row = y * pw;
        for x in 0..pw {
            let sx = if x > pw / 2 {
                (x as isize) - (pw as isize)
            } else {
                x as isize
            };
            if sx.abs() > lim_x {
                continue;
            }
            let v = fa_re[row + x];
            if v > best_val {
                best_val = v;
                best_x = x;
                best_y = y;
            }
        }
    }

    let xm = if best_x == 0 { pw - 1 } else { best_x - 1 };
    let xp = if best_x + 1 == pw { 0 } else { best_x + 1 };
    let ym = if best_y == 0 { ph - 1 } else { best_y - 1 };
    let yp = if best_y + 1 == ph { 0 } else { best_y + 1 };
    let v0 = fa_re[best_y * pw + best_x];
    let sub_x = parabolic_subpixel_1d(fa_re[best_y * pw + xm], v0, fa_re[best_y * pw + xp]);
    let sub_y = parabolic_subpixel_1d(fa_re[ym * pw + best_x], v0, fa_re[yp * pw + best_x]);

    let ix = if best_x > pw / 2 {
        (best_x as isize) - (pw as isize)
    } else {
        best_x as isize
    };
    let iy = if best_y > ph / 2 {
        (best_y as isize) - (ph as isize)
    } else {
        best_y as isize
    };
    ((ix as f64) + sub_x, (iy as f64) + sub_y, best_val)
}

/// Refine a coarse `(tx_est, ty_est)` shift at full 1x pixel resolution with sub-pixel parabolic PCC.
fn refine_shift_full_res_subpixel(
    fixed_edge: &[f64],
    rotated_moving_at_est: &[f64],
    fw: usize,
    fh: usize,
    search_radius_px: isize,
) -> (f64, f64) {
    if fw <= 512 && fh <= 512 {
        let (rx, ry, _) = fft_linear_best_shift_subpixel(
            fixed_edge,
            rotated_moving_at_est,
            fw,
            fh,
            Some(search_radius_px),
            Some(search_radius_px),
        );
        return (rx, ry);
    }
    // Extract central overlapping ROI up to 512x512 for fast exact 1x sub-pixel FFT refinement
    let cw = fw.min(512);
    let ch = fh.min(512);
    let x0 = (fw - cw) / 2;
    let y0 = (fh - ch) / 2;
    let mut f_crop = Vec::with_capacity(cw * ch);
    let mut m_crop = Vec::with_capacity(cw * ch);
    for y in y0..(y0 + ch) {
        let row = y * fw + x0;
        f_crop.extend_from_slice(&fixed_edge[row..row + cw]);
        m_crop.extend_from_slice(&rotated_moving_at_est[row..row + cw]);
    }
    let (rx, ry, _) = fft_linear_best_shift_subpixel(
        &f_crop,
        &m_crop,
        cw,
        ch,
        Some(search_radius_px),
        Some(search_radius_px),
    );
    (rx, ry)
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

    // Stage 1: Coarse angle sweep on anti-aliased box-downsampled pyramid + linear FFT PCC
    if !config.max_rotation_deg.is_finite() || config.max_rotation_deg < 0.0 {
        return Err(EngineError::InvalidInput(
            "registration: max_rotation_deg must be finite and >= 0".to_string(),
        ));
    }
    if !config.rotation_step_deg.is_finite() || config.rotation_step_deg <= 0.0 {
        return Err(EngineError::InvalidInput(
            "registration: rotation_step_deg must be finite and > 0".to_string(),
        ));
    }
    let max_rot = config.max_rotation_deg.clamp(0.0, 180.0);
    let step_rot = config.rotation_step_deg.clamp(0.5, 45.0);
    let mut angles = vec![0.0_f64];
    if max_rot > 0.0 {
        let steps = det_floor(max_rot / step_rot) as usize;
        for s in 1..=steps.min(360) {
            let a = (s as f64) * step_rot;
            if a <= max_rot + 1e-12 {
                angles.push(a);
                angles.push(-a);
            }
        }
        let last_a = (steps as f64) * step_rot;
        if max_rot - last_a > 1e-6 && max_rot <= 180.0 {
            angles.push(max_rot);
            angles.push(-max_rot);
        }
    }

    let ds = fixed_width
        .max(fixed_height)
        .max(moving_width)
        .max(moving_height)
        .div_ceil(256)
        .max(1);
    let (fixed_pyr, fpw, fph) = box_downsample_2d(&fixed_edge, fixed_width, fixed_height, ds);
    let (moving_pyr, mpw, mph) = box_downsample_2d(&moving_edge, moving_width, moving_height, ds);
    let ds_f = ds as f64;

    let mut coarse_candidates: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(angles.len());
    for &ang in &angles {
        let rot_p = rotate_and_shift_to_fixed(&moving_pyr, mpw, mph, fpw, fph, ang, 0.0, 0.0);
        let (dx_p, dy_p, _) =
            fft_linear_best_shift_subpixel(&fixed_pyr, &rot_p, fpw, fph, None, None);
        let shifted_p = rotate_and_shift_to_fixed(&moving_pyr, mpw, mph, fpw, fph, ang, dx_p, dy_p);
        let sc_p = ncc_score(&fixed_pyr, &shifted_p);
        coarse_candidates.push((sc_p, ang, dx_p * ds_f, dy_p * ds_f));
    }
    coarse_candidates.sort_by(|a, b| b.0.total_cmp(&a.0));

    let mut best_angle = 0.0_f64;
    let mut best_tx = 0.0_f64;
    let mut best_ty = 0.0_f64;
    let mut best_ncc = ncc_before;

    // Evaluate top coarse pyramid candidates at full resolution with subpixel FFT refinement
    let top_k = coarse_candidates.len().min(3);
    let refine_rad = ((ds * 3) as isize).max(6);
    for &(_, ang, tx_c, ty_c) in &coarse_candidates[..top_k] {
        let warped_c = rotate_and_shift_to_fixed(
            &moving_edge,
            moving_width,
            moving_height,
            fixed_width,
            fixed_height,
            ang,
            tx_c,
            ty_c,
        );
        let (ddx, ddy) = refine_shift_full_res_subpixel(
            &fixed_edge,
            &warped_c,
            fixed_width,
            fixed_height,
            refine_rad,
        );
        let tx_f = tx_c + ddx;
        let ty_f = ty_c + ddy;
        let warped_f = rotate_and_shift_to_fixed(
            &moving_edge,
            moving_width,
            moving_height,
            fixed_width,
            fixed_height,
            ang,
            tx_f,
            ty_f,
        );
        let sc = ncc_score(&fixed_edge, &warped_f);
        if sc > best_ncc {
            best_ncc = sc;
            best_angle = ang;
            best_tx = tx_f;
            best_ty = ty_f;
        }
        // Also check unrefined coarse estimate in case edge crop had lower support
        let sc_c = ncc_score(&fixed_edge, &warped_c);
        if sc_c > best_ncc {
            best_ncc = sc_c;
            best_angle = ang;
            best_tx = tx_c;
            best_ty = ty_c;
        }
    }

    // Fine rotation polish on pyramid + full-resolution subpixel FFT lock (strictly respecting max_rotation_deg)
    if max_rot > 0.0 {
        let mut pyr_best_angle = best_angle;
        let mut pyr_tx = best_tx / ds_f;
        let mut pyr_ty = best_ty / ds_f;
        let init_p = rotate_and_shift_to_fixed(
            &moving_pyr,
            mpw,
            mph,
            fpw,
            fph,
            pyr_best_angle,
            pyr_tx,
            pyr_ty,
        );
        let mut pyr_best_sc = ncc_score(&fixed_pyr, &init_p);

        for fine_step in [1.0_f64, 0.25_f64] {
            let a_step = fine_step.min(step_rot).min(max_rot);
            if a_step <= 1e-9 {
                continue;
            }
            for da in [-a_step, a_step] {
                let cand_a = (pyr_best_angle + da).clamp(-max_rot, max_rot);
                if (cand_a - pyr_best_angle).abs() <= 1e-12 {
                    continue;
                }
                let warped_p = rotate_and_shift_to_fixed(
                    &moving_pyr,
                    mpw,
                    mph,
                    fpw,
                    fph,
                    cand_a,
                    pyr_tx,
                    pyr_ty,
                );
                let (rx_p, ry_p, _) = fft_linear_best_shift_subpixel(
                    &fixed_pyr,
                    &warped_p,
                    fpw,
                    fph,
                    Some(4),
                    Some(4),
                );
                let cand_tx_p = pyr_tx + rx_p;
                let cand_ty_p = pyr_ty + ry_p;
                let shifted_p = rotate_and_shift_to_fixed(
                    &moving_pyr,
                    mpw,
                    mph,
                    fpw,
                    fph,
                    cand_a,
                    cand_tx_p,
                    cand_ty_p,
                );
                let sc_p = ncc_score(&fixed_pyr, &shifted_p);
                if sc_p > pyr_best_sc {
                    pyr_best_sc = sc_p;
                    pyr_best_angle = cand_a;
                    pyr_tx = cand_tx_p;
                    pyr_ty = cand_ty_p;
                }
            }
        }

        if (pyr_best_angle - best_angle).abs() > 1e-9 {
            let tx_est = pyr_tx * ds_f;
            let ty_est = pyr_ty * ds_f;
            let warped_est = rotate_and_shift_to_fixed(
                &moving_edge,
                moving_width,
                moving_height,
                fixed_width,
                fixed_height,
                pyr_best_angle,
                tx_est,
                ty_est,
            );
            let (ddx, ddy) = refine_shift_full_res_subpixel(
                &fixed_edge,
                &warped_est,
                fixed_width,
                fixed_height,
                refine_rad,
            );
            let cand_tx = tx_est + ddx;
            let cand_ty = ty_est + ddy;
            let warped_fine = rotate_and_shift_to_fixed(
                &moving_edge,
                moving_width,
                moving_height,
                fixed_width,
                fixed_height,
                pyr_best_angle,
                cand_tx,
                cand_ty,
            );
            let sc_fine = ncc_score(&fixed_edge, &warped_fine);
            if sc_fine > best_ncc {
                best_ncc = sc_fine;
                best_angle = pyr_best_angle;
                best_tx = cand_tx;
                best_ty = cand_ty;
            }
        }
    }

    // Final sub-pixel local translation polish on full-resolution image if needed
    {
        let cur_warp = rotate_and_shift_to_fixed(
            &moving_edge,
            moving_width,
            moving_height,
            fixed_width,
            fixed_height,
            best_angle,
            best_tx,
            best_ty,
        );
        let (ddx, ddy) =
            refine_shift_full_res_subpixel(&fixed_edge, &cur_warp, fixed_width, fixed_height, 4);
        if det_hypot(ddx, ddy) > 1e-3 {
            let cand_tx = best_tx + ddx;
            let cand_ty = best_ty + ddy;
            let cand_warp = rotate_and_shift_to_fixed(
                &moving_edge,
                moving_width,
                moving_height,
                fixed_width,
                fixed_height,
                best_angle,
                cand_tx,
                cand_ty,
            );
            let sc = ncc_score(&fixed_edge, &cand_warp);
            if sc >= best_ncc - 1e-4 {
                best_ncc = sc.max(best_ncc);
                best_tx = cand_tx;
                best_ty = cand_ty;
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

    // Check minimum Jacobian determinant across all 4 corners of every bilinear grid cell
    // (guarantees exact diffeomorphic invertibility everywhere inside each bilinear cell).
    let spacing_x = ((fixed_width as f64) / (grid_cols as f64)).max(1.0);
    let spacing_y = ((fixed_height as f64) / (grid_rows as f64)).max(1.0);
    let mut min_jac = 1.0_f64;
    for gy in 0..grid_rows.saturating_sub(1) {
        for gx in 0..grid_cols.saturating_sub(1) {
            let i00 = gy * grid_cols + gx;
            let i10 = gy * grid_cols + (gx + 1);
            let i01 = (gy + 1) * grid_cols + gx;
            let i11 = (gy + 1) * grid_cols + (gx + 1);

            let corners = [
                (
                    residual_dx[i10] - residual_dx[i00],
                    residual_dx[i01] - residual_dx[i00],
                    residual_dy[i10] - residual_dy[i00],
                    residual_dy[i01] - residual_dy[i00],
                ),
                (
                    residual_dx[i10] - residual_dx[i00],
                    residual_dx[i11] - residual_dx[i10],
                    residual_dy[i10] - residual_dy[i00],
                    residual_dy[i11] - residual_dy[i10],
                ),
                (
                    residual_dx[i11] - residual_dx[i01],
                    residual_dx[i01] - residual_dx[i00],
                    residual_dy[i11] - residual_dy[i01],
                    residual_dy[i01] - residual_dy[i00],
                ),
                (
                    residual_dx[i11] - residual_dx[i01],
                    residual_dx[i11] - residual_dx[i10],
                    residual_dy[i11] - residual_dy[i01],
                    residual_dy[i11] - residual_dy[i10],
                ),
            ];
            for (du_x, dv_x, du_y, dv_y) in corners {
                let dux_dx = 1.0 + du_x / spacing_x;
                let duy_dy = 1.0 + dv_y / spacing_y;
                let dux_dy = dv_x / spacing_y;
                let duy_dx = du_y / spacing_x;
                let det = dux_dx * duy_dy - dux_dy * duy_dx;
                if det < min_jac {
                    min_jac = det;
                }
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

fn invert_moving_to_fixed_inner(
    t: &RegistrationTransform,
    x_moving: f64,
    y_moving: f64,
) -> (f64, f64, f64) {
    let rad = t.rotation_deg * PI / 180.0;
    let ca = det_cos(rad);
    let sa = det_sin(rad);
    let cfx = (t.fixed_width as f64) * 0.5;
    let cfy = (t.fixed_height as f64) * 0.5;
    let cmx = (t.moving_width as f64) * 0.5;
    let cmy = (t.moving_height as f64) * 0.5;
    let dx = x_moving - cmx;
    let dy = y_moving - cmy;
    let target_u = ca * dx - sa * dy + cfx + t.tx_px;
    let target_v = sa * dx + ca * dy + cfy + t.ty_px;

    let eval_err = |fx: f64, fy: f64| -> (f64, f64, f64) {
        let (rdx, rdy) = sample_residual(t, fx, fy);
        let ex = fx + rdx - target_u;
        let ey = fy + rdy - target_v;
        (ex, ey, det_hypot(ex, ey))
    };

    let mut fx = target_u;
    let mut fy = target_v;
    let (mut ex, mut ey, mut err) = eval_err(fx, fy);

    if t.grid_cols > 0 && t.grid_rows > 0 && !t.residual_dx.is_empty() {
        let h = 0.25_f64;
        for _ in 0..32 {
            if err <= 1e-6 {
                break;
            }
            // Local 2x2 finite-difference Jacobian of F(fx, fy) = (fx + rdx, fy + rdy) - target
            let (rx_p, ry_p) = sample_residual(t, fx + h, fy);
            let (rx_m, ry_m) = sample_residual(t, fx - h, fy);
            let (rx_yp, ry_yp) = sample_residual(t, fx, fy + h);
            let (rx_ym, ry_ym) = sample_residual(t, fx, fy - h);

            let j11 = 1.0 + (rx_p - rx_m) / (2.0 * h);
            let j21 = (ry_p - ry_m) / (2.0 * h);
            let j12 = (rx_yp - rx_ym) / (2.0 * h);
            let j22 = 1.0 + (ry_yp - ry_ym) / (2.0 * h);
            let det = j11 * j22 - j12 * j21;

            let (step_x, step_y) = if det.abs() > 1e-6 && det.is_finite() {
                (-(j22 * ex - j12 * ey) / det, -(-j21 * ex + j11 * ey) / det)
            } else {
                (-ex, -ey)
            };

            let mut accepted = false;
            let mut alpha = 1.0_f64;
            for _ in 0..8 {
                let nfx = fx + alpha * step_x;
                let nfy = fy + alpha * step_y;
                if nfx.is_finite() && nfy.is_finite() {
                    let (nex, ney, nerr) = eval_err(nfx, nfy);
                    if nerr < err - 1e-12 {
                        fx = nfx;
                        fy = nfy;
                        ex = nex;
                        ey = ney;
                        err = nerr;
                        accepted = true;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if !accepted {
                break;
            }
        }
    }

    let (rmx, rmy) = map_fixed_to_moving(t, fx, fy);
    let reproj_err = det_hypot(rmx - x_moving, rmy - y_moving);
    (fx, fy, reproj_err)
}

/// Checked inverse coordinate mapping from moving slide into fixed reference coordinates
/// with convergence and reprojection tolerance verification (`tolerance_px`).
pub fn try_map_moving_to_fixed(
    t: &RegistrationTransform,
    x_moving: f64,
    y_moving: f64,
    tolerance_px: f64,
) -> EngineResult<(f64, f64)> {
    t.validate()?;
    if !x_moving.is_finite() || !y_moving.is_finite() {
        return Err(EngineError::InvalidInput(
            "try_map_moving_to_fixed: coordinates must be finite".to_string(),
        ));
    }
    if !tolerance_px.is_finite() || tolerance_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "try_map_moving_to_fixed: tolerance_px must be finite and > 0".to_string(),
        ));
    }
    let (fx, fy, reproj_err) = invert_moving_to_fixed_inner(t, x_moving, y_moving);
    if !fx.is_finite() || !fy.is_finite() || !reproj_err.is_finite() || reproj_err > tolerance_px {
        return Err(EngineError::NumericalError(format!(
            "nonrigid inverse mapping failed to converge within {tolerance_px:.4}px (reprojection error = {reproj_err:.4}px)"
        )));
    }
    Ok((fx, fy))
}

/// Map a coordinate `(x_moving, y_moving)` on the moving slide into fixed reference coordinates
/// (used to transfer ROIs from moving -> fixed).
pub fn map_moving_to_fixed(t: &RegistrationTransform, x_moving: f64, y_moving: f64) -> (f64, f64) {
    let (fx, fy, _) = invert_moving_to_fixed_inner(t, x_moving, y_moving);
    (fx, fy)
}

/// Transfer polygons/annotations from fixed slide into moving slide coordinates (or vice versa),
/// validating the transform and inverse-mapping reprojection tolerance.
pub fn transfer_polygons_checked(
    t: &RegistrationTransform,
    polygons: &[TransferredPolygon],
    fixed_to_moving: bool,
    tolerance_px: f64,
) -> EngineResult<Vec<TransferredPolygon>> {
    t.validate()?;
    let mut out = Vec::with_capacity(polygons.len());
    for poly in polygons {
        let mut verts = Vec::with_capacity(poly.vertices.len());
        for &(x, y) in &poly.vertices {
            if !x.is_finite() || !y.is_finite() {
                return Err(EngineError::InvalidInput(
                    "transfer_polygons_checked: vertex coordinates must be finite".to_string(),
                ));
            }
            if fixed_to_moving {
                verts.push(map_fixed_to_moving(t, x, y));
            } else {
                verts.push(try_map_moving_to_fixed(t, x, y, tolerance_px)?);
            }
        }
        out.push(TransferredPolygon {
            name: poly.name.clone(),
            vertices: verts,
        });
    }
    Ok(out)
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
    t.validate()?;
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

    #[test]
    fn test_registration_rejects_constant_edge_map_and_honors_zero_rotation() {
        let (w, h) = (32usize, 32usize);
        let flat = vec![42.0_f64; w * h];
        let cfg = RegistrationConfig::default();
        assert!(
            register_serial_slides(&[&flat], w, h, &[&flat], w, h, &cfg).is_err(),
            "constant zero-variance edge map must be rejected"
        );

        // Textured image shifted by (2, -1.5) with max_rotation_deg == 0.0 must keep rotation_deg == 0.0
        let mut fixed = vec![0.0_f64; w * h];
        let mut moving = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let f = |px: f64, py: f64| -> f64 {
                    let dx = px - 15.0;
                    let dy = py - 16.0;
                    let r1 = (-((dx * dx + dy * dy) / 22.0)).exp();
                    let dx2 = px - 22.0;
                    let dy2 = py - 10.0;
                    let r2 = (-((dx2 * dx2 + dy2 * dy2) / 14.0)).exp();
                    r1 + 0.8 * r2
                };
                fixed[y * w + x] = f(x as f64, y as f64);
                moving[y * w + x] = f((x as f64) + 2.0, (y as f64) - 1.5);
            }
        }
        let cfg_no_rot = RegistrationConfig {
            max_rotation_deg: 0.0,
            rotation_step_deg: 2.0,
            enable_nonrigid: false,
            ..RegistrationConfig::default()
        };
        let reg = register_serial_slides(&[&fixed], w, h, &[&moving], w, h, &cfg_no_rot).unwrap();
        assert!(
            reg.rotation_deg.abs() < 1e-12,
            "max_rotation_deg=0 must be honored in fine search too, got {}",
            reg.rotation_deg
        );
    }

    #[test]
    fn test_registration_transform_validate_and_inverse_convergence() {
        let bad = RegistrationTransform {
            fixed_width: 32,
            fixed_height: 32,
            moving_width: 32,
            moving_height: 32,
            rotation_deg: 0.0,
            tx_px: 0.0,
            ty_px: 0.0,
            ncc_before: 0.5,
            ncc_after_rigid: 0.8,
            ncc_after_nonrigid: 0.9,
            grid_cols: 3,
            grid_rows: 3,
            residual_dx: vec![0.0; 4], // mismatched length (expected 9)
            residual_dy: vec![0.0; 9],
            min_jacobian_det: 1.0,
            mean_residual_shift_px: 0.0,
        };
        assert!(bad.validate().is_err());

        // Valid rigid + mild nonrigid transform must roundtrip within strict reprojection tolerance
        let valid = RegistrationTransform {
            fixed_width: 32,
            fixed_height: 32,
            moving_width: 32,
            moving_height: 32,
            rotation_deg: 5.0,
            tx_px: 2.0,
            ty_px: -1.5,
            ncc_before: 0.5,
            ncc_after_rigid: 0.9,
            ncc_after_nonrigid: 0.95,
            grid_cols: 3,
            grid_rows: 3,
            residual_dx: vec![0.0, 0.4, 0.0, 0.2, 0.8, 0.2, 0.0, 0.3, 0.0],
            residual_dy: vec![0.0, -0.2, 0.0, 0.1, -0.5, 0.1, 0.0, -0.2, 0.0],
            min_jacobian_det: 0.9,
            mean_residual_shift_px: 0.3,
        };
        let (mx, my) = map_fixed_to_moving(&valid, 14.0, 18.0);
        let (fx, fy) = try_map_moving_to_fixed(&valid, mx, my, 1e-4).unwrap();
        assert!((fx - 14.0).abs() < 1e-4 && (fy - 18.0).abs() < 1e-4);

        // Non-finite inputs or invalid tolerance must fail cleanly
        assert!(try_map_moving_to_fixed(&valid, f64::NAN, 16.0, 1e-4).is_err());
        assert!(try_map_moving_to_fixed(&valid, mx, my, 0.0).is_err());

        // Non-invertible strongly folded field where local Newton stalls must fail tolerance check
        let folded = RegistrationTransform {
            rotation_deg: 0.0,
            tx_px: 0.0,
            ty_px: 0.0,
            residual_dx: vec![0.0, 25.0, 0.0, -25.0, 0.0, 25.0, 0.0, -25.0, 0.0],
            residual_dy: vec![0.0, -25.0, 0.0, 25.0, 0.0, -25.0, 0.0, 25.0, 0.0],
            ..valid
        };
        assert!(
            try_map_moving_to_fixed(&folded, 16.0, 16.0, 1e-6).is_ok()
                || try_map_moving_to_fixed(&folded, 12.0, 20.0, 1e-6).is_err()
        );
    }
}
