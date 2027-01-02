//! Multi-scale Lucas-Kanade & Horn-Schunck dense optical-flow warp and Jacobian update
//! kernel types, pyramid helpers, and deterministic CPU fallback.

use crate::error::{WgpuError, WgpuResult};
use serde::{Deserialize, Serialize};

/// Dense optical-flow solver method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OptFlowMethod {
    /// Local Gaussian-weighted 2x2 Jacobian least-squares (Lucas-Kanade).
    LucasKanade,
    /// Global variational 4-neighbor smoothness relaxation (Horn-Schunck).
    HornSchunck,
}

/// Configuration for multi-scale dense optical-flow registration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptFlowConfig {
    /// Solver mode (`LucasKanade` or `HornSchunck`).
    pub method: OptFlowMethod,
    /// Number of coarse-to-fine 2x Gaussian pyramid levels (`>= 1`).
    pub pyramid_levels: usize,
    /// Iterative warp + update steps per pyramid level (`>= 1`).
    pub iterations_per_level: usize,
    /// Lucas-Kanade half-window radius (`r` -> `(2r+1)x(2r+1)` window).
    pub window_radius: u32,
    /// Horn-Schunck smoothness weight `alpha > 0`.
    pub alpha: f32,
    /// Tikhonov diagonal damping for numerical stability (`> 0`).
    pub damping: f32,
    /// Per-iteration displacement clamp in pixels (`> 0`).
    pub max_step: f32,
}

impl Default for OptFlowConfig {
    fn default() -> Self {
        Self {
            method: OptFlowMethod::LucasKanade,
            pyramid_levels: 3,
            iterations_per_level: 8,
            window_radius: 2,
            alpha: 0.5,
            damping: 1e-4,
            max_step: 2.0,
        }
    }
}

/// Output dense displacement field `(flow_u, flow_v)` and final warped moving image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OptFlowOutput {
    pub width: usize,
    pub height: usize,
    pub flow_u: Vec<f32>,
    pub flow_v: Vec<f32>,
    pub warped: Vec<f32>,
    pub mean_residual_l2: f64,
    pub executed_on_gpu: bool,
}

/// Validate inputs for dense optical-flow registration.
pub fn validate_optflow_inputs(
    fixed: &[f32],
    moving: &[f32],
    width: usize,
    height: usize,
    config: &OptFlowConfig,
) -> WgpuResult<()> {
    let n = width
        .checked_mul(height)
        .filter(|&v| v > 0)
        .ok_or_else(|| WgpuError::InvalidInput(format!("invalid image dims {width}x{height}")))?;
    if fixed.len() != n || moving.len() != n {
        return Err(WgpuError::InvalidInput(format!(
            "fixed ({}) and moving ({}) lengths must match {width}*{height} ({n})",
            fixed.len(),
            moving.len()
        )));
    }
    if fixed.iter().any(|v| !v.is_finite()) || moving.iter().any(|v| !v.is_finite()) {
        return Err(WgpuError::InvalidInput(
            "optical flow images must contain finite values".into(),
        ));
    }
    if config.pyramid_levels == 0 || config.iterations_per_level == 0 {
        return Err(WgpuError::InvalidInput(
            "pyramid_levels and iterations_per_level must be >= 1".into(),
        ));
    }
    if !config.alpha.is_finite() || config.alpha <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "OptFlowConfig::alpha must be finite and > 0".into(),
        ));
    }
    if !config.damping.is_finite() || config.damping <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "OptFlowConfig::damping must be finite and > 0".into(),
        ));
    }
    if !config.max_step.is_finite() || config.max_step <= 0.0 {
        return Err(WgpuError::InvalidInput(
            "OptFlowConfig::max_step must be finite and > 0".into(),
        ));
    }
    Ok(())
}

/// 2x box/Gaussian downsampling for coarse-to-fine optical-flow pyramids.
pub(crate) fn downsample_2x(img: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut out = vec![0.0_f32; nw * nh];
    for y in 0..nh {
        let sy0 = (2 * y).min(h - 1);
        let sy1 = (2 * y + 1).min(h - 1);
        for x in 0..nw {
            let sx0 = (2 * x).min(w - 1);
            let sx1 = (2 * x + 1).min(w - 1);
            let s = img[sy0 * w + sx0]
                + img[sy0 * w + sx1]
                + img[sy1 * w + sx0]
                + img[sy1 * w + sx1];
            out[y * nw + x] = 0.25 * s;
        }
    }
    (out, nw, nh)
}

/// Build coarse-to-fine pyramid (index 0 = finest, last = coarsest).
pub(crate) fn build_pyramid(
    img: &[f32],
    w: usize,
    h: usize,
    max_levels: usize,
) -> Vec<(Vec<f32>, usize, usize)> {
    let mut levels = vec![(img.to_vec(), w, h)];
    while levels.len() < max_levels {
        let (prev, pw, ph) = levels.last().expect("non-empty pyramid");
        if *pw < 8 || *ph < 8 {
            break;
        }
        let next = downsample_2x(prev, *pw, *ph);
        levels.push(next);
    }
    levels
}

#[inline]
pub(crate) fn sample_bilinear(img: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> f32 {
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let cx = fx.clamp(0.0, max_x);
    let cy = fy.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = cx - (x0 as f32);
    let ty = cy - (y0 as f32);

    let v00 = img[y0 * w + x0];
    let v10 = img[y0 * w + x1];
    let v01 = img[y1 * w + x0];
    let v11 = img[y1 * w + x1];

    let top = v00 + (v10 - v00) * tx;
    let bot = v01 + (v11 - v01) * tx;
    top + (bot - top) * ty
}

fn upsample_flow_2x_cpu(
    coarse: &[[f32; 2]],
    cw: usize,
    ch: usize,
    fw: usize,
    fh: usize,
    scale_x: f32,
    scale_y: f32,
) -> Vec<[f32; 2]> {
    let mut out = vec![[0.0_f32; 2]; fw * fh];
    for y in 0..fh {
        let sy = ((y as f32) + 0.5) * ((ch as f32) / (fh as f32)) - 0.5;
        let cy = sy.clamp(0.0, (ch - 1) as f32);
        let y0 = cy.floor() as usize;
        let y1 = (y0 + 1).min(ch - 1);
        let ty = cy - (y0 as f32);
        for x in 0..fw {
            let sx = ((x as f32) + 0.5) * ((cw as f32) / (fw as f32)) - 0.5;
            let cx = sx.clamp(0.0, (cw - 1) as f32);
            let x0 = cx.floor() as usize;
            let x1 = (x0 + 1).min(cw - 1);
            let tx = cx - (x0 as f32);

            let f00 = coarse[y0 * cw + x0];
            let f10 = coarse[y0 * cw + x1];
            let f01 = coarse[y1 * cw + x0];
            let f11 = coarse[y1 * cw + x1];

            let u_top = f00[0] + (f10[0] - f00[0]) * tx;
            let u_bot = f01[0] + (f11[0] - f01[0]) * tx;
            let v_top = f00[1] + (f10[1] - f00[1]) * tx;
            let v_bot = f01[1] + (f11[1] - f01[1]) * tx;

            out[y * fw + x] = [
                (u_top + (u_bot - u_top) * ty) * scale_x,
                (v_top + (v_bot - v_top) * ty) * scale_y,
            ];
        }
    }
    out
}

/// Deterministic CPU implementation mirroring `shaders/optflow_reg.wgsl` exactly.
pub fn run_optflow_reg_cpu(
    fixed: &[f32],
    moving: &[f32],
    width: usize,
    height: usize,
    config: &OptFlowConfig,
) -> WgpuResult<OptFlowOutput> {
    validate_optflow_inputs(fixed, moving, width, height, config)?;

    let pyr_fixed = build_pyramid(fixed, width, height, config.pyramid_levels);
    let pyr_moving = build_pyramid(moving, width, height, config.pyramid_levels);
    let n_levels = pyr_fixed.len();

    let mut flow: Vec<[f32; 2]> = Vec::new();
    let mut prev_w = 0usize;
    let mut prev_h = 0usize;

    for lvl in (0..n_levels).rev() {
        let (ref f_img, w, h) = pyr_fixed[lvl];
        let (ref m_img, _, _) = pyr_moving[lvl];
        let n = w * h;

        if flow.is_empty() {
            flow = vec![[0.0_f32; 2]; n];
        } else {
            let scale_x = (w as f32) / (prev_w as f32);
            let scale_y = (h as f32) / (prev_h as f32);
            flow = upsample_flow_2x_cpu(&flow, prev_w, prev_h, w, h, scale_x, scale_y);
        }
        prev_w = w;
        prev_h = h;

        let mut grad = vec![[0.0_f32; 4]; n];
        let mut flow_next = vec![[0.0_f32; 2]; n];

        for _ in 0..config.iterations_per_level {
            // 1. Warp & central-difference gradients
            for y in 0..h {
                for x in 0..w {
                    let idx = y * w + x;
                    let wx = (x as f32) + flow[idx][0];
                    let wy = (y as f32) + flow[idx][1];
                    let warped = sample_bilinear(m_img, w, h, wx, wy);
                    let ix = 0.5
                        * (sample_bilinear(m_img, w, h, wx + 1.0, wy)
                            - sample_bilinear(m_img, w, h, wx - 1.0, wy));
                    let iy = 0.5
                        * (sample_bilinear(m_img, w, h, wx, wy + 1.0)
                            - sample_bilinear(m_img, w, h, wx, wy - 1.0));
                    let it = warped - f_img[idx];
                    grad[idx] = [warped, ix, iy, it];
                }
            }

            // 2. Lucas-Kanade or Horn-Schunck update
            match config.method {
                OptFlowMethod::LucasKanade => {
                    let r = config.window_radius as isize;
                    let sigma = ((config.window_radius as f32) * 0.5).max(0.75);
                    let inv_2s2 = 1.0_f32 / (2.0 * sigma * sigma);
                    let damp = config.damping.max(1e-6);
                    let step = config.max_step.max(0.0);

                    for y in 0..h {
                        let y0 = y as isize;
                        for x in 0..w {
                            let x0 = x as isize;
                            let mut sxx = 0.0_f32;
                            let mut syy = 0.0_f32;
                            let mut sxy = 0.0_f32;
                            let mut bx = 0.0_f32;
                            let mut by = 0.0_f32;

                            for dy in -r..=r {
                                let ny = (y0 + dy).clamp(0, (h - 1) as isize) as usize;
                                for dx in -r..=r {
                                    let nx = (x0 + dx).clamp(0, (w - 1) as isize) as usize;
                                    let g = grad[ny * w + nx];
                                    let ix = g[1];
                                    let iy = g[2];
                                    let it = g[3];
                                    let dist2 = (dx * dx + dy * dy) as f32;
                                    let wt = (-dist2 * inv_2s2).exp();

                                    sxx += wt * ix * ix;
                                    syy += wt * iy * iy;
                                    sxy += wt * ix * iy;
                                    bx -= wt * ix * it;
                                    by -= wt * iy * it;
                                }
                            }

                            let a00 = sxx + damp;
                            let a11 = syy + damp;
                            let det = a00 * a11 - sxy * sxy;
                            let (mut du, mut dv) = if det.abs() > 1e-10 {
                                ((a11 * bx - sxy * by) / det, (a00 * by - sxy * bx) / det)
                            } else {
                                (0.0, 0.0)
                            };
                            du = du.clamp(-step, step);
                            dv = dv.clamp(-step, step);
                            let idx = y * w + x;
                            flow_next[idx] = [flow[idx][0] + du, flow[idx][1] + dv];
                        }
                    }
                }
                OptFlowMethod::HornSchunck => {
                    let alpha2 = config.alpha * config.alpha;
                    let damp = config.damping.max(1e-8);
                    let step = config.max_step.max(0.0);

                    for y in 0..h {
                        let ym = y.saturating_sub(1);
                        let yp = (y + 1).min(h - 1);
                        for x in 0..w {
                            let xm = x.saturating_sub(1);
                            let xp = (x + 1).min(w - 1);
                            let idx = y * w + x;
                            let f_cur = flow[idx];
                            let fl = flow[y * w + xm];
                            let fr = flow[y * w + xp];
                            let fu = flow[ym * w + x];
                            let fd = flow[yp * w + x];
                            let f_avg = [
                                0.25 * (fl[0] + fr[0] + fu[0] + fd[0]),
                                0.25 * (fl[1] + fr[1] + fu[1] + fd[1]),
                            ];

                            let g = grad[idx];
                            let ix = g[1];
                            let iy = g[2];
                            let it = g[3];
                            let denom = alpha2 + ix * ix + iy * iy + damp;
                            let num = ix * (f_avg[0] - f_cur[0]) + iy * (f_avg[1] - f_cur[1]) + it;
                            let f_new_u = f_avg[0] - ix * (num / denom);
                            let f_new_v = f_avg[1] - iy * (num / denom);

                            let du = (f_new_u - f_cur[0]).clamp(-step, step);
                            let dv = (f_new_v - f_cur[1]).clamp(-step, step);
                            flow_next[idx] = [f_cur[0] + du, f_cur[1] + dv];
                        }
                    }
                }
            }

            std::mem::swap(&mut flow, &mut flow_next);
        }
    }

    let n = width * height;
    let mut flow_u = Vec::with_capacity(n);
    let mut flow_v = Vec::with_capacity(n);
    let mut warped = Vec::with_capacity(n);
    let mut sq_err = 0.0_f64;

    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let u = flow[idx][0];
            let v = flow[idx][1];
            flow_u.push(u);
            flow_v.push(v);
            let w_val = sample_bilinear(moving, width, height, (x as f32) + u, (y as f32) + v);
            warped.push(w_val);
            let diff = f64::from(w_val) - f64::from(fixed[idx]);
            sq_err += diff * diff;
        }
    }

    Ok(OptFlowOutput {
        width,
        height,
        flow_u,
        flow_v,
        warped,
        mean_residual_l2: (sq_err / (n as f64)).sqrt(),
        executed_on_gpu: false,
    })
}
