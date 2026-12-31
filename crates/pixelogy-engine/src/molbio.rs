//! Molecular Biology & Biochemistry Quantitative Assay Engines (Wave V2-3 Track 3B).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit parity):
//! 1. **EMSA / Gel-Shift Binding Assay (`analyze_emsa`)**:
//!    - Auto or explicit lane segmentation across ligand/protein concentration series
//!    - Bound (shifted, upper) vs free (unbound, lower) band localization with local
//!      margin + rolling baseline background subtraction
//!    - Deterministic Levenberg–Marquardt nonlinear Hill / Langmuir binding isotherm fit
//!      $f(c) = B_{\min} + (B_{\max} - B_{\min}) \frac{c^n}{K_d^n + c^n}$ (free or constrained
//!      $B_{\min}=0, B_{\max}=1$) with `SigCurve`-ready dose-response arrays
//! 2. **2D-PAGE / DIGE Spot Matching (`analyze_2d_page_dige`)**:
//!    - Multi-scale LoG blob/spot detection + sub-pixel elliptical 2D Gaussian volume integration
//!    - Global translation (phase correlation + pairwise Hough voting) & Huber-IRLS affine alignment
//!    - Exact Kuhn–Munkres Hungarian bipartite assignment with max-distance gating
//!    - Optional Cy2 internal-standard ratio normalization (single-gel or cross-gel DIGE)
//! 3. **Cytokine / Proteome Array Profiler (`analyze_cytokine_array`)**:
//!    - Auto-detected or explicit tilted-membrane affine grid registration
//!    - Sub-pixel anti-aliased circular spot integration with annular median background ring
//!    - Duplicate pair averaging with per-analyte `%CV`, positive/negative reference normalization,
//!      and control-membrane fold-change & $\log_2$ fold-change rankings
//! 4. **TLC Plate Quantifier (`analyze_tlc_plate`)**:
//!    - Auto-detected or explicit origin line ($y_{\text{origin}}$) & solvent front ($y_{\text{front}}$)
//!    - Vertical lane segmentation, row-wise inter-lane + rolling baseline subtraction
//!    - BIC-gated multi-peak spot detection with exact retardation factor
//!      $R_f = (y_{\text{origin}} - y_{\text{spot}}) / (y_{\text{origin}} - y_{\text{front}})$,
//!      integrated area, peak intensity, and `% relative area` per lane

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::blot::{
    deconvolve_lane_peaks, detect_lane_centers, estimate_lane_width_px, resolve_light_background,
    rolling_disk_1d_baseline, sliding_paraboloid_background, PeakDeconvParams, PolarityMode,
};
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_ln, det_log2,
    det_round, det_sin, det_sqrt, mad_sigma_f64, mean_std_f64, median_f64, percentile_f64,
    solve_linear_system, NeumaierSum, PI, TAU,
};
use crate::microscopy::phase_cross_correlation_2d;
use crate::provenance::hash_bytes_sha256;

// ===========================================================================
// 0. Shared Deterministic Helpers
// ===========================================================================

fn validate_2d_dims(width: usize, height: usize, len: usize) -> EngineResult<usize> {
    let expected = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 2D dimensions {width}x{height}"))
        })?;
    if len != expected {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({expected})"),
            actual: len.to_string(),
        });
    }
    Ok(expected)
}

/// Replace any non-finite pixel values (`NaN`, `±Inf`) with the median of finite pixels
/// (or `0.0` if no finite pixels exist), returning `(sanitized, has_finite)`.
fn sanitize_plane(image: &[f64]) -> (Vec<f64>, bool) {
    let mut has_non_finite = false;
    let mut finite_count = 0usize;
    for &v in image {
        if v.is_finite() {
            finite_count += 1;
        } else {
            has_non_finite = true;
        }
    }
    if !has_non_finite {
        return (image.to_vec(), finite_count > 0);
    }
    if finite_count == 0 {
        return (vec![0.0; image.len()], false);
    }
    let fill = median_f64(image).unwrap_or(0.0);
    let out = image
        .iter()
        .map(|&v| if v.is_finite() { v } else { fill })
        .collect();
    (out, true)
}

/// Convert a sanitized image into positive-signal orientation (bright features on dark background).
/// Returns `(signal_plane, light_background)`.
fn orient_positive_signal(
    sanitized: &[f64],
    width: usize,
    height: usize,
    polarity: PolarityMode,
) -> EngineResult<(Vec<f64>, bool)> {
    let light_bg = resolve_light_background(sanitized, width, height, polarity)?;
    if !light_bg {
        return Ok((sanitized.to_vec(), false));
    }
    let max_v = sanitized.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let signal = sanitized.iter().map(|&v| max_v - v).collect();
    Ok((signal, true))
}

#[inline]
fn canonical_f64_bytes(v: f64) -> [u8; 8] {
    let clean = if !v.is_finite() || v == 0.0 { 0.0 } else { v };
    clean.to_le_bytes()
}

fn push_f64_hash(buf: &mut Vec<u8>, v: f64) {
    buf.extend_from_slice(&canonical_f64_bytes(v));
}

fn push_u64_hash(buf: &mut Vec<u8>, v: u64) {
    buf.extend_from_slice(&v.to_le_bytes());
}

fn gaussian_smooth_1d(data: &[f64], sigma: f64) -> Vec<f64> {
    let n = data.len();
    if n <= 1 || !sigma.is_finite() || sigma <= 0.1 {
        return data.to_vec();
    }
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut ksum = NeumaierSum::new();
    let inv_2s2 = 0.5 / (sigma * sigma);
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) * inv_2s2);
        *slot = w;
        ksum.add(w);
    }
    let norm = ksum.total().max(1e-18);
    for w in &mut k {
        *w /= norm;
    }
    let mut out = vec![0.0_f64; n];
    for (i, slot) in out.iter_mut().enumerate() {
        let mut s = NeumaierSum::new();
        for (j, &w) in k.iter().enumerate() {
            let idx = (i as isize + j as isize - r as isize).clamp(0, (n - 1) as isize) as usize;
            s.add(data[idx] * w);
        }
        *slot = s.total();
    }
    out
}

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut sum = NeumaierSum::new();
    let inv_2s2 = 0.5 / (sigma * sigma);
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) * inv_2s2);
        *slot = w;
        sum.add(w);
    }
    let inv = 1.0 / sum.total().max(1e-18);
    for w in &mut k {
        *w *= inv;
    }
    k
}

fn gaussian_d2_kernel_1d(sigma: f64) -> Vec<f64> {
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let len = 2 * r + 1;
    let s2 = sigma * sigma;
    let mut g = vec![0.0_f64; len];
    let mut gsum = NeumaierSum::new();
    for (i, slot) in g.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) / (2.0 * s2));
        *slot = w;
        gsum.add(w);
    }
    let inv_g = 1.0 / gsum.total().max(1e-18);
    let mut k = vec![0.0_f64; len];
    let mut mean_k = NeumaierSum::new();
    for i in 0..len {
        let d = (i as isize - r as isize) as f64;
        k[i] = ((d * d - s2) / (s2 * s2)) * (g[i] * inv_g);
        mean_k.add(k[i]);
    }
    let mk = mean_k.total() / (len as f64);
    for v in &mut k {
        *v -= mk;
    }
    k
}

fn convolve_separable_2d(
    image: &[f64],
    width: usize,
    height: usize,
    kx: &[f64],
    ky: &[f64],
) -> Vec<f64> {
    let rx = (kx.len() / 2) as isize;
    let ry = (ky.len() / 2) as isize;
    let mut tmp = vec![0.0_f64; width * height];
    let w_max = (width - 1) as isize;
    let h_max = (height - 1) as isize;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (j, &w) in kx.iter().enumerate() {
                let xx = (x as isize + j as isize - rx).clamp(0, w_max) as usize;
                acc.add(image[row + xx] * w);
            }
            tmp[row + x] = acc.total();
        }
    }

    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (j, &w) in ky.iter().enumerate() {
                let yy = (y as isize + j as isize - ry).clamp(0, h_max) as usize;
                acc.add(tmp[yy * width + x] * w);
            }
            out[y * width + x] = acc.total();
        }
    }
    out
}

/// Fitted elliptical 2D Gaussian spot (`B + A * exp(-0.5*((dx/sx)^2 + (dy/sy)^2))`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FittedSpot2D {
    pub x: f64,
    pub y: f64,
    pub sigma_x: f64,
    pub sigma_y: f64,
    pub amplitude: f64,
    pub background: f64,
    /// Analytical 2D Gaussian volume `2 * pi * A * sigma_x * sigma_y`.
    pub volume: f64,
    pub snr: f64,
    pub r_squared: f64,
}

/// Fit an elliptical 2D Gaussian + flat local background inside a circular window around
/// `(init_x, init_y)` using deterministic Levenberg–Marquardt (`libm`).
#[allow(clippy::too_many_arguments)]
fn fit_elliptical_gaussian_2d(
    image: &[f64],
    width: usize,
    height: usize,
    init_x: f64,
    init_y: f64,
    init_sx: f64,
    init_sy: f64,
    sigma_min: f64,
    sigma_max: f64,
    max_center_shift: f64,
    global_noise: f64,
) -> Option<FittedSpot2D> {
    if width < 3 || height < 3 || width.checked_mul(height) != Some(image.len()) {
        return None;
    }
    let init_s = init_sx.max(init_sy).clamp(sigma_min, sigma_max);
    let r_fit = (det_ceil(3.0 * init_s) as usize).clamp(3, 18) as isize;
    let cx = det_round(init_x) as isize;
    let cy = det_round(init_y) as isize;
    let w_max = (width - 1) as isize;
    let h_max = (height - 1) as isize;
    if cx + r_fit < 0 || cx - r_fit > w_max || cy + r_fit < 0 || cy - r_fit > h_max {
        return None;
    }
    let x0 = (cx - r_fit).clamp(0, w_max) as usize;
    let x1 = (cx + r_fit).clamp(0, w_max) as usize;
    let y0 = (cy - r_fit).clamp(0, h_max) as usize;
    let y1 = (cy + r_fit).clamp(0, h_max) as usize;
    let r_mask_sq = ((r_fit as f64) + 0.5) * ((r_fit as f64) + 0.5);

    let mut pts = Vec::new();
    let mut ring_vals = Vec::new();
    let mut max_v = f64::NEG_INFINITY;
    for y in y0..=y1 {
        let dy = (y as f64) - init_y;
        for x in x0..=x1 {
            let dx = (x as f64) - init_x;
            let d2 = dx * dx + dy * dy;
            if d2 > r_mask_sq {
                continue;
            }
            let v = image[y * width + x];
            pts.push((x as f64, y as f64, v));
            if v > max_v {
                max_v = v;
            }
            if d2 >= (2.2 * init_s) * (2.2 * init_s) || x == x0 || x == x1 || y == y0 || y == y1 {
                ring_vals.push(v);
            }
        }
    }
    if pts.len() < 9 {
        return None;
    }

    let bg_init = median_f64(&ring_vals).unwrap_or(0.0);
    let local_noise = mad_sigma_f64(&ring_vals).unwrap_or(0.0);
    let eff_noise = local_noise.max(global_noise).max(1e-6);

    // Parameters: [B, A, x0, y0, sx, sy]
    let mut p = [
        bg_init,
        (max_v - bg_init).max(1e-6),
        init_x,
        init_y,
        init_sx.clamp(sigma_min, sigma_max),
        init_sy.clamp(sigma_min, sigma_max),
    ];

    let eval_rss = |par: &[f64; 6]| -> f64 {
        let mut rss = NeumaierSum::new();
        let inv2sx2 = 0.5 / (par[4] * par[4]);
        let inv2sy2 = 0.5 / (par[5] * par[5]);
        for &(x, y, v) in &pts {
            let dx = x - par[2];
            let dy = y - par[3];
            let pred = par[0] + par[1] * det_exp(-(dx * dx * inv2sx2 + dy * dy * inv2sy2));
            let e = pred - v;
            rss.add(e * e);
        }
        rss.total()
    };

    let mut cur_rss = eval_rss(&p);
    let mut lambda = 1e-2_f64;

    for _iter in 0..35 {
        let mut jtj = [0.0_f64; 36];
        let mut jtr = [0.0_f64; 6];
        let inv_sx = 1.0 / p[4];
        let inv_sy = 1.0 / p[5];
        let inv_sx2 = inv_sx * inv_sx;
        let inv_sy2 = inv_sy * inv_sy;

        for &(x, y, v) in &pts {
            let dx = x - p[2];
            let dy = y - p[3];
            let dx2 = dx * dx;
            let dy2 = dy * dy;
            let g = det_exp(-0.5 * (dx2 * inv_sx2 + dy2 * inv_sy2));
            let res = (p[0] + p[1] * g) - v;
            let j = [
                1.0,
                g,
                p[1] * g * dx * inv_sx2,
                p[1] * g * dy * inv_sy2,
                p[1] * g * dx2 * inv_sx2 * inv_sx,
                p[1] * g * dy2 * inv_sy2 * inv_sy,
            ];
            for r in 0..6 {
                jtr[r] -= j[r] * res;
                for c in r..6 {
                    jtj[r * 6 + c] += j[r] * j[c];
                }
            }
        }
        for r in 0..6 {
            for c in 0..r {
                jtj[r * 6 + c] = jtj[c * 6 + r];
            }
            let d = jtj[r * 6 + r];
            jtj[r * 6 + r] = d + lambda * d.max(1e-6);
        }

        let Some(delta) = solve_linear_system(&jtj, &jtr, 6) else {
            lambda = (lambda * 10.0).min(1e8);
            continue;
        };

        let cand = [
            p[0] + delta[0],
            (p[1] + delta[1]).max(0.0),
            (p[2] + delta[2]).clamp(
                (init_x - max_center_shift).max(0.0),
                (init_x + max_center_shift).min((width - 1) as f64),
            ),
            (p[3] + delta[3]).clamp(
                (init_y - max_center_shift).max(0.0),
                (init_y + max_center_shift).min((height - 1) as f64),
            ),
            (p[4] + delta[4]).clamp(sigma_min, sigma_max),
            (p[5] + delta[5]).clamp(sigma_min, sigma_max),
        ];

        let cand_rss = eval_rss(&cand);
        if cand_rss < cur_rss {
            let rel = (cur_rss - cand_rss) / cur_rss.max(1e-12);
            p = cand;
            cur_rss = cand_rss;
            lambda = (lambda * 0.3).max(1e-7);
            if rel < 1e-9 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e8);
            if lambda >= 1e8 {
                break;
            }
        }
    }

    let mut mean_acc = NeumaierSum::new();
    for &(_, _, v) in &pts {
        mean_acc.add(v);
    }
    let mean_v = mean_acc.total() / (pts.len() as f64);
    let mut tss_acc = NeumaierSum::new();
    for &(_, _, v) in &pts {
        let d = v - mean_v;
        tss_acc.add(d * d);
    }
    let tss = tss_acc.total();
    let r2 = if tss > 1e-12 {
        (1.0 - cur_rss / tss).clamp(0.0, 1.0)
    } else {
        1.0
    };

    let volume = TAU * p[1] * p[4] * p[5];
    let snr = p[1] / eff_noise;

    Some(FittedSpot2D {
        x: p[2],
        y: p[3],
        sigma_x: p[4],
        sigma_y: p[5],
        amplitude: p[1],
        background: p[0],
        volume,
        snr,
        r_squared: r2,
    })
}

/// Estimate high-frequency 2D Gaussian noise $\sigma_{\text{HF}}$ via the discrete 5-point
/// Laplacian (`[0,1,0; 1,-4,1; 0,1,0]`, variance = $20 \sigma^2$) so low-frequency gel shading
/// and bright protein spots do not inflate background noise by 10x-50x.
fn estimate_hf_noise_2d(signal: &[f64], width: usize, height: usize) -> f64 {
    if width < 3 || height < 3 || width.checked_mul(height) != Some(signal.len()) {
        return mad_sigma_f64(signal).unwrap_or(0.0);
    }
    let mut lap = Vec::with_capacity((width - 2) * (height - 2));
    for y in 1..(height - 1) {
        let row = y * width;
        for x in 1..(width - 1) {
            let c = signal[row + x];
            let v = signal[row + x - 1]
                + signal[row + x + 1]
                + signal[row - width + x]
                + signal[row + width + x]
                - 4.0 * c;
            lap.push(v);
        }
    }
    mad_sigma_f64(&lap).unwrap_or(0.0) / det_sqrt(20.0)
}

/// Multi-scale scale-normalized LoG spot detection + elliptical 2D Gaussian integration.
#[allow(clippy::too_many_arguments)]
fn detect_spots_log_2d(
    signal: &[f64],
    width: usize,
    height: usize,
    sigma_min: f64,
    sigma_max: f64,
    num_scales: usize,
    min_snr: f64,
    nms_radius_px: usize,
    min_relative_amp: f64,
) -> Vec<FittedSpot2D> {
    if width < 5 || height < 5 {
        return Vec::new();
    }
    let n_scales = num_scales.clamp(1, 16);
    let s_min = sigma_min.max(0.6);
    let s_max = sigma_max.max(s_min);

    let mut sigmas = Vec::with_capacity(n_scales);
    for i in 0..n_scales {
        let t = if n_scales == 1 {
            0.0
        } else {
            (i as f64) / ((n_scales - 1) as f64)
        };
        sigmas.push(s_min * det_exp(t * det_ln(s_max / s_min)));
    }

    let mut responses: Vec<Vec<f64>> = Vec::with_capacity(n_scales);
    let mut max_resp = 0.0_f64;
    for &sigma in &sigmas {
        let kg = gaussian_kernel_1d(sigma);
        let kd2 = gaussian_d2_kernel_1d(sigma);
        let dxx = convolve_separable_2d(signal, width, height, &kd2, &kg);
        let dyy = convolve_separable_2d(signal, width, height, &kg, &kd2);
        let s2 = sigma * sigma;
        let mut resp = vec![0.0_f64; width * height];
        for i in 0..resp.len() {
            let v = -s2 * (dxx[i] + dyy[i]);
            resp[i] = v;
            if v > max_resp {
                max_resp = v;
            }
        }
        responses.push(resp);
    }

    if max_resp <= 1e-12 {
        return Vec::new();
    }

    let bg_noise = estimate_hf_noise_2d(signal, width, height);
    let min_resp = (0.25 * min_snr * bg_noise).max(min_relative_amp * 0.5 * max_resp);

    let r_nms = nms_radius_px.clamp(1, 20) as isize;
    let mut cands: Vec<(f64, usize, usize, f64)> = Vec::new();
    for s in 0..n_scales {
        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let v = responses[s][y * width + x];
                if v < min_resp {
                    continue;
                }
                let mut is_max = true;
                'check: for (ds, resp_plane) in responses
                    .iter()
                    .enumerate()
                    .take((s + 1).min(n_scales - 1) + 1)
                    .skip(s.saturating_sub(1))
                {
                    for dy in -r_nms..=r_nms {
                        let yy = (y as isize + dy).clamp(0, (height - 1) as isize) as usize;
                        for dx in -r_nms..=r_nms {
                            let xx = (x as isize + dx).clamp(0, (width - 1) as isize) as usize;
                            if ds == s && xx == x && yy == y {
                                continue;
                            }
                            let nb = resp_plane[yy * width + xx];
                            if nb > v || (nb == v && (ds, yy, xx) < (s, y, x)) {
                                is_max = false;
                                break 'check;
                            }
                        }
                    }
                }
                if is_max {
                    cands.push((v, x, y, sigmas[s]));
                }
            }
        }
    }

    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut spots: Vec<FittedSpot2D> = Vec::new();
    let mut max_amp = 0.0_f64;
    for (_, x, y, sigma) in cands {
        let xf = x as f64;
        let yf = y as f64;
        if spots
            .iter()
            .any(|p| det_hypot(p.x - xf, p.y - yf) < (nms_radius_px as f64).max(1.4 * sigma))
        {
            continue;
        }
        if let Some(fit) = fit_elliptical_gaussian_2d(
            signal,
            width,
            height,
            xf,
            yf,
            sigma,
            sigma,
            s_min * 0.5,
            s_max * 1.8,
            1.8,
            bg_noise,
        ) {
            if fit.amplitude > 0.0 && fit.snr >= min_snr && fit.r_squared >= 0.35 {
                if fit.amplitude > max_amp {
                    max_amp = fit.amplitude;
                }
                spots.push(fit);
            }
        }
    }

    if max_amp > 0.0 && min_relative_amp > 0.0 {
        let amp_floor = max_amp * min_relative_amp;
        spots.retain(|s| s.amplitude >= amp_floor);
    }

    spots.sort_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
    spots
}

/// Exact $O(n^3)$ Kuhn–Munkres / Hungarian minimum-cost assignment on an `n x n` cost matrix.
/// Returns `assignment[row] = col`.
fn hungarian_min_cost(cost: &[f64], n: usize) -> Vec<usize> {
    if n == 0 {
        return Vec::new();
    }
    let mut u = vec![0.0_f64; n + 1];
    let mut v = vec![0.0_f64; n + 1];
    let mut p = vec![0usize; n + 1];
    let mut way = vec![0usize; n + 1];

    for i in 1..=n {
        p[0] = i;
        let mut j0 = 0usize;
        let mut minv = vec![f64::INFINITY; n + 1];
        let mut used = vec![false; n + 1];
        loop {
            used[j0] = true;
            let i0 = p[j0];
            let mut delta = f64::INFINITY;
            let mut j1 = 0usize;
            for j in 1..=n {
                if !used[j] {
                    let cur = cost[(i0 - 1) * n + (j - 1)] - u[i0] - v[j];
                    if cur < minv[j] {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if minv[j] < delta {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            if !delta.is_finite() || j1 == 0 {
                break;
            }
            for j in 0..=n {
                if used[j] {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
            if p[j0] == 0 {
                break;
            }
        }
        loop {
            let j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
            if j0 == 0 {
                break;
            }
        }
    }

    let mut row_to_col = vec![0usize; n];
    for j in 1..=n {
        if p[j] > 0 {
            row_to_col[p[j] - 1] = j - 1;
        }
    }
    row_to_col
}

/// Optimal gated bipartite assignment between `n_left` and `n_right` nodes with edge costs
/// `<= cutoff`. Uses exact Kuhn–Munkres Hungarian for `n_left + n_right <= 512`, with
/// deterministic lowest-cost greedy fallback above that size.
fn solve_gated_hungarian(
    n_left: usize,
    n_right: usize,
    edges: &[(usize, usize, f64)],
    cutoff: f64,
) -> Vec<(usize, usize)> {
    if n_left == 0 || n_right == 0 || edges.is_empty() {
        return Vec::new();
    }
    let dim = n_left + n_right;
    if dim <= 512 {
        let dummy_cost = cutoff + 1.0;
        let forbidden = (cutoff + 1.0) * 1e4;
        let mut mat = vec![forbidden; dim * dim];
        for i in 0..n_left {
            mat[i * dim + (n_right + i)] = dummy_cost;
        }
        for j in 0..n_right {
            mat[(n_left + j) * dim + j] = dummy_cost;
        }
        for i in 0..n_right {
            for j in 0..n_left {
                mat[(n_left + i) * dim + (n_right + j)] = 0.0;
            }
        }
        for &(i, j, c) in edges {
            if c <= cutoff && c < mat[i * dim + j] {
                mat[i * dim + j] = c;
            }
        }
        let assign = hungarian_min_cost(&mat, dim);
        let mut matches = Vec::new();
        for (i, &j) in assign.iter().enumerate().take(n_left) {
            if j < n_right && mat[i * dim + j] <= cutoff {
                matches.push((i, j));
            }
        }
        matches
    } else {
        let mut sorted: Vec<(usize, usize, f64)> = edges
            .iter()
            .copied()
            .filter(|&(_, _, c)| c <= cutoff)
            .collect();
        sorted.sort_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        let mut used_l = vec![false; n_left];
        let mut used_r = vec![false; n_right];
        let mut matches = Vec::new();
        for (i, j, _) in sorted {
            if !used_l[i] && !used_r[j] {
                used_l[i] = true;
                used_r[j] = true;
                matches.push((i, j));
            }
        }
        matches
    }
}

/// 2D affine transform mapping `(u, v) -> (a00*u + a01*v + tx, a10*u + a11*v + ty)`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AffineTransform2D {
    pub a00: f64,
    pub a01: f64,
    pub tx: f64,
    pub a10: f64,
    pub a11: f64,
    pub ty: f64,
}

impl Default for AffineTransform2D {
    fn default() -> Self {
        Self::identity()
    }
}

impl AffineTransform2D {
    pub fn identity() -> Self {
        Self {
            a00: 1.0,
            a01: 0.0,
            tx: 0.0,
            a10: 0.0,
            a11: 1.0,
            ty: 0.0,
        }
    }

    pub fn translation(tx: f64, ty: f64) -> Self {
        Self {
            a00: 1.0,
            a01: 0.0,
            tx,
            a10: 0.0,
            a11: 1.0,
            ty,
        }
    }

    #[inline]
    pub fn apply(&self, u: f64, v: f64) -> [f64; 2] {
        [
            self.a00 * u + self.a01 * v + self.tx,
            self.a10 * u + self.a11 * v + self.ty,
        ]
    }

    #[inline]
    pub fn determinant(&self) -> f64 {
        self.a00 * self.a11 - self.a01 * self.a10
    }

    #[inline]
    pub fn rotation_deg(&self) -> f64 {
        det_atan2(self.a10, self.a00) * (180.0 / PI)
    }

    pub fn inverse(&self) -> Option<Self> {
        let det = self.determinant();
        if !det.is_finite() || det_fabs(det) < 1e-12 {
            return None;
        }
        let inv_det = 1.0 / det;
        let ia00 = self.a11 * inv_det;
        let ia01 = -self.a01 * inv_det;
        let ia10 = -self.a10 * inv_det;
        let ia11 = self.a00 * inv_det;
        let itx = -(ia00 * self.tx + ia01 * self.ty);
        let ity = -(ia10 * self.tx + ia11 * self.ty);
        Some(Self {
            a00: ia00,
            a01: ia01,
            tx: itx,
            a10: ia10,
            a11: ia11,
            ty: ity,
        })
    }
}

/// Weighted least-squares 2D affine fit from `(src_u, src_v) -> (dst_x, dst_y)` pairs.
fn fit_affine_weighted(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    weights: &[f64],
) -> Option<AffineTransform2D> {
    let n = src.len();
    if n < 3 || dst.len() != n || weights.len() != n {
        return None;
    }
    let mut ata = [0.0_f64; 9];
    let mut atx = [0.0_f64; 3];
    let mut aty = [0.0_f64; 3];
    for i in 0..n {
        let w = weights[i];
        if !w.is_finite() || w <= 0.0 {
            continue;
        }
        let row = [src[i][0], src[i][1], 1.0];
        for r in 0..3 {
            atx[r] += w * row[r] * dst[i][0];
            aty[r] += w * row[r] * dst[i][1];
            for c in 0..3 {
                ata[r * 3 + c] += w * row[r] * row[c];
            }
        }
    }
    let px = solve_linear_system(&ata, &atx, 3)?;
    let py = solve_linear_system(&ata, &aty, 3)?;
    Some(AffineTransform2D {
        a00: px[0],
        a01: px[1],
        tx: px[2],
        a10: py[0],
        a11: py[1],
        ty: py[2],
    })
}

/// Huber-IRLS robust 2D affine fit from `(src, dst)` point correspondences.
fn fit_affine_irls(
    src: &[[f64; 2]],
    dst: &[[f64; 2]],
    huber_delta: f64,
) -> Option<AffineTransform2D> {
    let n = src.len();
    if n < 3 || dst.len() != n {
        return None;
    }
    let mut weights = vec![1.0_f64; n];
    let mut tf = fit_affine_weighted(src, dst, &weights)?;
    if n == 3 {
        return Some(tf);
    }
    let delta = huber_delta.max(0.5);
    for _ in 0..5 {
        for i in 0..n {
            let p = tf.apply(src[i][0], src[i][1]);
            let r = det_hypot(p[0] - dst[i][0], p[1] - dst[i][1]);
            weights[i] = if r <= delta { 1.0 } else { delta / r };
        }
        if let Some(next) = fit_affine_weighted(src, dst, &weights) {
            tf = next;
        } else {
            break;
        }
    }
    Some(tf)
}

/// Segment `expected_lanes` (or auto-detected) vertical lanes returning non-overlapping `[x0, x1)` bounds.
#[allow(clippy::too_many_arguments)]
fn segment_vertical_lanes(
    signal: &[f64],
    width: usize,
    height: usize,
    y_top: usize,
    y_bot: usize,
    expected_lanes: Option<usize>,
    explicit_bounds: Option<&[[usize; 2]]>,
    hint_lane_width_px: Option<f64>,
) -> EngineResult<Vec<[usize; 2]>> {
    if let Some(bounds) = explicit_bounds {
        if bounds.is_empty() {
            return Err(EngineError::EmptyData(
                "explicit lane_bounds is empty".into(),
            ));
        }
        for &[x0, x1] in bounds {
            if x0 >= x1 || x1 > width {
                return Err(EngineError::InvalidInput(format!(
                    "invalid lane bound [{x0}, {x1}) for image width {width}"
                )));
            }
        }
        return Ok(bounds.to_vec());
    }

    let y0 = y_top.min(height.saturating_sub(1));
    let y1 = y_bot.max(y0 + 1).min(height);
    let sub_h = y1 - y0;
    let sub_img = &signal[y0 * width..y1 * width];

    // Subtract smooth background so projection reflects band/spot density cleanly
    let bg_r = (sub_h as f64 * 0.25).clamp(15.0, 60.0);
    let bg_sub = sliding_paraboloid_background(sub_img, width, sub_h, bg_r, false, false)
        .map(|(corr, _)| corr)
        .unwrap_or_else(|_| sub_img.to_vec());

    // Build positive vertical projection
    let mut proj = vec![0.0_f64; width];
    for y in 0..sub_h {
        let row = y * width;
        for x in 0..width {
            let v = bg_sub[row + x];
            if v > 0.0 {
                proj[x] += v;
            }
        }
    }

    let approx_w = match (hint_lane_width_px, expected_lanes) {
        (Some(w), _) if w.is_finite() && w >= 2.0 => w,
        (_, Some(k)) if k > 0 => {
            let max_w = ((width as f64) * 0.5).max(1.0);
            let min_w = 4.0_f64.min(max_w);
            ((width as f64) / (k as f64) * 0.72).clamp(min_w, max_w)
        }
        _ => estimate_lane_width_px(&bg_sub, width, sub_h),
    };

    let centers: Vec<f64> = if let Some(k) = expected_lanes {
        if k == 0 {
            return Err(EngineError::EmptyData("expected_lanes must be >= 1".into()));
        }
        let sigma = (0.14 * approx_w).clamp(1.0, 8.0);
        let smooth = gaussian_smooth_1d(&proj, sigma);
        let p10 = percentile_f64(&smooth, 10.0).unwrap_or(0.0);
        let p99 = percentile_f64(&smooth, 99.0).unwrap_or(0.0);
        let span = (p99 - p10).max(0.0);
        let min_sep = (((width as f64) / (k as f64)) * 0.45).max(3.0) as usize;

        let mut cands: Vec<(usize, f64)> = Vec::new();
        if span > 1e-9 {
            let gate = p10 + 0.05 * span;
            for x in 1..(width.saturating_sub(1)) {
                if smooth[x] >= gate && smooth[x] >= smooth[x - 1] && smooth[x] > smooth[x + 1] {
                    cands.push((x, smooth[x]));
                }
            }
        }
        cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        let mut kept: Vec<usize> = Vec::new();
        for (x, _) in cands {
            if kept.iter().all(|&kx| kx.abs_diff(x) >= min_sep) {
                kept.push(x);
                if kept.len() == k {
                    break;
                }
            }
        }
        if kept.len() == k {
            kept.sort_unstable();
            kept.into_iter().map(|x| x as f64).collect()
        } else {
            // Evenly spaced fallback across image width when lanes are faint or empty
            let step = (width as f64) / (k as f64);
            (0..k).map(|i| ((i as f64) + 0.5) * step).collect()
        }
    } else {
        let mut detected = detect_lane_centers(&bg_sub, width, sub_h, approx_w)?;
        if detected.is_empty() {
            // Fallback single lane spanning central 80% if signal exists
            let max_p = proj.iter().copied().fold(0.0_f64, f64::max);
            if max_p > 1e-9 {
                detected.push(0.5 * (width as f64));
            }
        }
        detected
    };

    if centers.is_empty() {
        return Ok(Vec::new());
    }

    let k = centers.len();
    let half_w = if let Some(w) = hint_lane_width_px.filter(|&w| w.is_finite() && w >= 2.0) {
        0.5 * w
    } else if k >= 2 {
        let gaps: Vec<f64> = centers.windows(2).map(|w| w[1] - w[0]).collect();
        let med_gap = median_f64(&gaps).unwrap_or((width as f64) / (k as f64));
        (0.38 * med_gap).max(2.0)
    } else {
        (0.35 * (width as f64)).clamp(2.0, 32.0)
    };

    let mut bounds = Vec::with_capacity(k);
    for i in 0..k {
        let cx = centers[i];
        let left_limit = if i == 0 {
            0.0
        } else {
            0.5 * (centers[i - 1] + cx)
        };
        let right_limit = if i + 1 == k {
            width as f64
        } else {
            0.5 * (cx + centers[i + 1])
        };
        let x0 = (det_floor((cx - half_w).max(left_limit)) as isize).clamp(0, (width - 1) as isize)
            as usize;
        let x1 = (det_ceil((cx + half_w).min(right_limit)) as isize)
            .clamp((x0 + 1) as isize, width as isize) as usize;
        bounds.push([x0, x1]);
    }
    Ok(bounds)
}

// ===========================================================================
// 1. EMSA / Gel-Shift Binding Assay (`analyze_emsa`)
// ===========================================================================

/// Background subtraction strategy for EMSA lane profiles.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EmsaBackgroundMode {
    /// Local top/bottom band margin linear chord with rolling baseline fallback on overlapping bands.
    #[default]
    LocalMarginRolling,
    /// Pure 1D rolling-paraboloid lower baseline along each lane profile.
    RollingBaseline,
    /// Inter-lane horizontal margin median per row.
    LaneMarginMedian,
    /// No additional background subtraction (input already background-subtracted).
    None,
}

fn default_true() -> bool {
    true
}

fn default_emsa_margin_px() -> usize {
    5
}

/// Configuration for `analyze_emsa`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmsaParams {
    /// Ligand/protein concentrations per lane in nM (`>= 0.0`, ordered left-to-right matching lanes).
    pub concentrations_nm: Vec<f64>,
    /// Optional explicit `[x_start, x_end)` column bounds per lane. Auto-segmented when `None`.
    #[serde(default)]
    pub lane_bounds: Option<Vec<[usize; 2]>>,
    /// Optional lane width hint in pixels for auto lane segmentation.
    #[serde(default)]
    pub lane_width_px: Option<f64>,
    /// Optional explicit `[y_start, y_end]` vertical band window for the shifted (bound, upper) band.
    #[serde(default)]
    pub bound_y_range: Option<[usize; 2]>,
    /// Optional explicit `[y_start, y_end]` vertical band window for the free (unbound, lower) band.
    #[serde(default)]
    pub unbound_y_range: Option<[usize; 2]>,
    /// Contrast polarity (`Auto` default).
    #[serde(default)]
    pub polarity: PolarityMode,
    /// Local background subtraction strategy.
    #[serde(default)]
    pub background_mode: EmsaBackgroundMode,
    /// Rolling baseline radius in pixels (`0.0` = auto `0.30 * height`).
    #[serde(default)]
    pub rolling_radius_px: f64,
    /// Margin strip thickness (px) above/below bands for local margin chord subtraction.
    #[serde(default = "default_emsa_margin_px")]
    pub margin_px: usize,
    /// If `true`, constrain Hill isotherm to $B_{\min}=0, B_{\max}=1$; if `false`, fit all 4 params.
    #[serde(default = "default_true")]
    pub constrain_bounds: bool,
}

impl Default for EmsaParams {
    fn default() -> Self {
        Self {
            concentrations_nm: Vec::new(),
            lane_bounds: None,
            lane_width_px: None,
            bound_y_range: None,
            unbound_y_range: None,
            polarity: PolarityMode::Auto,
            background_mode: EmsaBackgroundMode::LocalMarginRolling,
            rolling_radius_px: 0.0,
            margin_px: default_emsa_margin_px(),
            constrain_bounds: true,
        }
    }
}

/// Nonlinear Hill / Langmuir binding isotherm fit parameters & diagnostics:
/// $f(c) = B_{\min} + (B_{\max} - B_{\min}) \frac{c^n}{K_d^n + c^n}$.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HillFitResult {
    pub kd: f64,
    pub hill_n: f64,
    pub b_min: f64,
    pub b_max: f64,
    pub r_squared: f64,
    pub rmse: f64,
    pub constrained_bounds: bool,
    pub converged: bool,
    pub iterations: usize,
    /// `true` when observed bound fractions span sufficient binding dynamic range (`>= 0.08`)
    /// across `>= 2` distinct positive concentrations to identify $K_d$.
    #[serde(default)]
    pub kd_identifiable: bool,
    /// Per-lane fit residuals (`fitted - observed`) in input lane order.
    pub residuals: Vec<f64>,
}

/// Per-lane quantification in an EMSA / gel-shift binding assay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmsaLaneResult {
    pub lane_index: usize,
    pub x_start: usize,
    pub x_end: usize,
    pub concentration_nm: f64,
    pub bound_y: f64,
    pub unbound_y: f64,
    pub bound_signal: f64,
    pub unbound_signal: f64,
    pub total_signal: f64,
    pub bound_fraction: f64,
    pub fitted_fraction: f64,
    pub residual: f64,
    pub background_per_row: f64,
}

/// Complete EMSA / gel-shift assay report with `SigCurve`-ready dose-response arrays.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmsaResult {
    pub width: usize,
    pub height: usize,
    pub light_background: bool,
    pub bound_y_center: f64,
    pub unbound_y_center: f64,
    pub bound_y_range: [usize; 2],
    pub unbound_y_range: [usize; 2],
    pub lanes: Vec<EmsaLaneResult>,
    pub fit: HillFitResult,
    /// `SigCurve`-ready observed concentrations (nM), aligned 1:1 with `sigcurve_response`.
    pub sigcurve_dose_nm: Vec<f64>,
    /// `SigCurve`-ready observed bound fractions in `[0, 1]`.
    pub sigcurve_response: Vec<f64>,
    /// Smooth log-spaced fitted isotherm X coordinates (nM) for direct curve rendering.
    pub sigcurve_curve_x_nm: Vec<f64>,
    /// Smooth fitted isotherm Y values corresponding to `sigcurve_curve_x_nm`.
    pub sigcurve_curve_y: Vec<f64>,
    /// Deterministic SHA-256 over canonical IEEE-754 output floats (0-bit Native↔WASM parity).
    pub result_sha256: String,
}

#[inline]
fn eval_hill_logistic(c: f64, ln_kd: f64, ln_n: f64, b_min: f64, b_max: f64) -> (f64, f64, f64) {
    if c <= 0.0 || !c.is_finite() {
        return (b_min, 0.0, 0.0);
    }
    let n = det_exp(ln_n);
    let u = (n * (det_ln(c) - ln_kd)).clamp(-60.0, 60.0);
    let h = if u >= 0.0 {
        1.0 / (1.0 + det_exp(-u))
    } else {
        let eu = det_exp(u);
        eu / (1.0 + eu)
    };
    let f = b_min + (b_max - b_min) * h;
    (f, h, u)
}

/// Evaluate the fitted Hill / Langmuir binding isotherm at concentration `c >= 0`.
pub fn eval_hill_isotherm(c: f64, kd: f64, hill_n: f64, b_min: f64, b_max: f64) -> f64 {
    if c <= 0.0 || !c.is_finite() || kd <= 0.0 || !kd.is_finite() || hill_n <= 0.0 {
        return b_min;
    }
    let (f, _, _) = eval_hill_logistic(c, det_ln(kd), det_ln(hill_n), b_min, b_max);
    f
}

/// Fit a nonlinear Hill / Langmuir binding isotherm via deterministic multi-start
/// Levenberg–Marquardt (`libm`).
pub fn fit_hill_binding_isotherm(
    concentrations_nm: &[f64],
    bound_fractions: &[f64],
    constrain_bounds: bool,
) -> EngineResult<HillFitResult> {
    let n_pts = concentrations_nm.len();
    if n_pts == 0 || n_pts != bound_fractions.len() {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{n_pts} concentrations"),
            actual: format!("{} bound_fractions", bound_fractions.len()),
        });
    }
    for &c in concentrations_nm {
        if !c.is_finite() || c < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "concentration must be finite and >= 0 (got {c})"
            )));
        }
    }
    for &y in bound_fractions {
        if !y.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "bound_fraction must be finite (got {y})"
            )));
        }
    }

    let mut pos_concs: Vec<f64> = concentrations_nm
        .iter()
        .copied()
        .filter(|&c| c > 0.0)
        .collect();
    pos_concs.sort_by(f64::total_cmp);

    let y_min_obs = bound_fractions
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let y_max_obs = bound_fractions
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);

    // Degenerate / unidentifiable case: fewer than 2 distinct positive concentrations or
    // flat/near-flat binding response (< 0.08 fraction span). Never fabricate a spurious `Kd = 1.0 nM`
    // or force `[0, 1]` bounds on non-binding negative controls!
    let mean_y = bound_fractions.iter().copied().sum::<f64>() / (n_pts as f64);
    let flat_y = mean_y.clamp(0.0, 1.0);
    if pos_concs.len() < 2
        || (pos_concs.last().unwrap() - pos_concs[0]) <= 1e-15
        || (y_max_obs - y_min_obs) < 0.08
    {
        let mut residuals = Vec::with_capacity(n_pts);
        let mut rss = NeumaierSum::new();
        for &obs in bound_fractions {
            let r = flat_y - obs;
            residuals.push(r);
            rss.add(r * r);
        }
        return Ok(HillFitResult {
            kd: 0.0,
            hill_n: 0.0,
            b_min: flat_y,
            b_max: flat_y,
            r_squared: 0.0,
            rmse: det_sqrt(rss.total() / (n_pts as f64)),
            constrained_bounds: constrain_bounds,
            converged: false,
            iterations: 0,
            kd_identifiable: false,
            residuals,
        });
    }

    let c_min_pos = pos_concs[0];
    let c_max_pos = *pos_concs.last().unwrap();
    let ln_kd_lo = det_ln(c_min_pos) - 6.0;
    let ln_kd_hi = det_ln(c_max_pos) + 6.0;
    let ln_n_lo = det_ln(0.1);
    let ln_n_hi = det_ln(10.0);

    // Estimate initial Kd by crossing midpoint of response across sorted (c, y)
    let mut pairs: Vec<(f64, f64)> = concentrations_nm
        .iter()
        .copied()
        .zip(bound_fractions.iter().copied())
        .filter(|&(c, _)| c > 0.0)
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mid_y = if constrain_bounds {
        0.5
    } else {
        0.5 * (y_min_obs + y_max_obs)
    };
    let mut kd_cross = det_exp(0.5 * (det_ln(c_min_pos) + det_ln(c_max_pos)));
    for w in pairs.windows(2) {
        let (c0, y0) = w[0];
        let (c1, y1) = w[1];
        if (y0 <= mid_y && y1 >= mid_y) || (y0 >= mid_y && y1 <= mid_y) {
            let denom = y1 - y0;
            if det_fabs(denom) > 1e-12 && c1 > c0 {
                let t = ((mid_y - y0) / denom).clamp(0.0, 1.0);
                kd_cross = det_exp(det_ln(c0) * (1.0 - t) + det_ln(c1) * t);
                break;
            }
        }
    }

    let p25 = percentile_f64(&pos_concs, 25.0)
        .unwrap_or(c_min_pos)
        .max(1e-12);
    let p50 = percentile_f64(&pos_concs, 50.0)
        .unwrap_or(kd_cross)
        .max(1e-12);
    let p75 = percentile_f64(&pos_concs, 75.0)
        .unwrap_or(c_max_pos)
        .max(1e-12);
    let kd_starts = [kd_cross, p50, p25, p75];
    let n_starts = [0.75, 1.0, 1.8, 3.0];

    let init_bmin = if constrain_bounds {
        0.0
    } else {
        y_min_obs.clamp(-0.05, 0.5)
    };
    let init_bmax = if constrain_bounds {
        1.0
    } else {
        y_max_obs.clamp((init_bmin + 0.05).min(1.0), 1.15)
    };

    let m = if constrain_bounds { 2usize } else { 4usize };
    let mut best_params = [det_ln(kd_cross), 0.0, init_bmin, init_bmax];
    let mut best_rss = f64::INFINITY;
    let mut best_iters = 0usize;
    let mut best_conv = false;

    let eval_rss = |par: &[f64; 4]| -> f64 {
        let mut rss = NeumaierSum::new();
        for i in 0..n_pts {
            let (pred, _, _) =
                eval_hill_logistic(concentrations_nm[i], par[0], par[1], par[2], par[3]);
            let r = pred - bound_fractions[i];
            rss.add(r * r);
        }
        rss.total()
    };

    for &kd0 in &kd_starts {
        let ln_kd0 = det_ln(kd0.max(1e-15)).clamp(ln_kd_lo, ln_kd_hi);
        for &n0 in &n_starts {
            let mut par = [ln_kd0, det_ln(n0), init_bmin, init_bmax];
            let mut cur_rss = eval_rss(&par);
            let mut lambda = 1e-2_f64;
            let mut converged = false;
            let mut iters_run = 0usize;

            for iter in 0..80 {
                iters_run = iter + 1;
                let mut jtj = vec![0.0_f64; m * m];
                let mut jtr = vec![0.0_f64; m];
                let n_val = det_exp(par[1]);
                let db = par[3] - par[2];

                for i in 0..n_pts {
                    let c = concentrations_nm[i];
                    let (pred, h, u) = eval_hill_logistic(c, par[0], par[1], par[2], par[3]);
                    let res = pred - bound_fractions[i];
                    let hp = h * (1.0 - h);
                    let mut j = [0.0_f64; 4];
                    if c > 0.0 {
                        j[0] = -db * hp * n_val;
                        j[1] = db * hp * u;
                    }
                    j[2] = 1.0 - h;
                    j[3] = h;

                    for r in 0..m {
                        jtr[r] -= j[r] * res;
                        for col in r..m {
                            jtj[r * m + col] += j[r] * j[col];
                        }
                    }
                }
                let grad_norm = jtr.iter().map(|&g| det_fabs(g)).fold(0.0_f64, f64::max);
                if grad_norm < 1e-9 {
                    converged = true;
                    break;
                }

                for r in 0..m {
                    for col in 0..r {
                        jtj[r * m + col] = jtj[col * m + r];
                    }
                    let d = jtj[r * m + r];
                    jtj[r * m + r] = d + lambda * d.max(1e-6);
                }

                let Some(delta) = solve_linear_system(&jtj, &jtr, m) else {
                    lambda = (lambda * 10.0).min(1e9);
                    continue;
                };

                let step_norm = delta.iter().map(|&d| det_fabs(d)).fold(0.0_f64, f64::max);
                let mut cand = par;
                cand[0] = (par[0] + delta[0].clamp(-2.0, 2.0)).clamp(ln_kd_lo, ln_kd_hi);
                cand[1] = (par[1] + delta[1].clamp(-1.0, 1.0)).clamp(ln_n_lo, ln_n_hi);
                if !constrain_bounds {
                    cand[2] = (par[2] + delta[2].clamp(-0.3, 0.3)).clamp(-0.15, 0.85);
                    cand[3] =
                        (par[3] + delta[3].clamp(-0.3, 0.3)).clamp((cand[2] + 0.02).min(1.2), 1.25);
                }

                let cand_rss = eval_rss(&cand);
                if step_norm < 1e-8 {
                    if cand_rss <= cur_rss {
                        par = cand;
                        cur_rss = cand_rss;
                    }
                    converged = true;
                    break;
                }
                if cand_rss < cur_rss {
                    let rel_improv = (cur_rss - cand_rss) / cur_rss.max(1e-15);
                    par = cand;
                    cur_rss = cand_rss;
                    lambda = (lambda * 0.3).max(1e-8);
                    if rel_improv < 1e-11 {
                        converged = true;
                        break;
                    }
                } else {
                    lambda = (lambda * 5.0).min(1e9);
                    if lambda >= 1e9 {
                        break;
                    }
                }
            }

            if cur_rss < best_rss {
                best_rss = cur_rss;
                best_params = par;
                best_iters = iters_run;
                best_conv = converged || cur_rss < 1e-10;
            }
        }
    }

    let kd = det_exp(best_params[0]);
    let hill_n = det_exp(best_params[1]);
    let b_min = best_params[2];
    let b_max = best_params[3];

    let mut mean_y_acc = NeumaierSum::new();
    for &y in bound_fractions {
        mean_y_acc.add(y);
    }
    let mean_y = mean_y_acc.total() / (n_pts as f64);
    let mut tss_acc = NeumaierSum::new();
    let mut residuals = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        let (pred, _, _) = eval_hill_logistic(
            concentrations_nm[i],
            best_params[0],
            best_params[1],
            b_min,
            b_max,
        );
        residuals.push(pred - bound_fractions[i]);
        let dy = bound_fractions[i] - mean_y;
        tss_acc.add(dy * dy);
    }
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-15 {
        (1.0 - best_rss / tss).clamp(0.0, 1.0)
    } else if best_rss < 1e-12 {
        1.0
    } else {
        0.0
    };
    let rmse = det_sqrt((best_rss / (n_pts as f64)).max(0.0));

    Ok(HillFitResult {
        kd,
        hill_n,
        b_min,
        b_max,
        r_squared,
        rmse,
        constrained_bounds: constrain_bounds,
        converged: best_conv,
        iterations: best_iters,
        kd_identifiable: true,
        residuals,
    })
}

/// Detect global `(bound_y_center, unbound_y_center, bound_range, unbound_range)` across EMSA lanes.
fn detect_emsa_band_windows(
    lane_profiles: &[Vec<f64>],
    concentrations: &[f64],
    height: usize,
    explicit_bound: Option<[usize; 2]>,
    explicit_unbound: Option<[usize; 2]>,
) -> EngineResult<(f64, f64, [usize; 2], [usize; 2])> {
    if let (Some(br), Some(ur)) = (explicit_bound, explicit_unbound) {
        if br[0] > br[1] || br[1] >= height || ur[0] > ur[1] || ur[1] >= height {
            return Err(EngineError::InvalidInput(
                "explicit EMSA band y-ranges out of image height bounds".into(),
            ));
        }
        return Ok((
            0.5 * ((br[0] + br[1]) as f64),
            0.5 * ((ur[0] + ur[1]) as f64),
            br,
            ur,
        ));
    }

    let k = lane_profiles.len();
    let mut pooled = vec![0.0_f64; height];
    for prof in lane_profiles {
        for y in 0..height {
            pooled[y] += prof[y].max(0.0);
        }
    }
    let smooth_all = gaussian_smooth_1d(&pooled, 1.5);
    let max_all = smooth_all.iter().copied().fold(0.0_f64, f64::max);
    if max_all <= 1e-12 {
        let mid = height / 2;
        let b_range = [0, mid.saturating_sub(1)];
        let u_range = [mid, height.saturating_sub(1)];
        return Ok((
            0.5 * ((b_range[0] + b_range[1]) as f64),
            0.5 * ((u_range[0] + u_range[1]) as f64),
            b_range,
            u_range,
        ));
    }

    // Build low-concentration (free-rich) and high-concentration (bound-rich) averaged profiles
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a, &b| {
        concentrations[a]
            .total_cmp(&concentrations[b])
            .then_with(|| a.cmp(&b))
    });
    let group_sz = (k / 3).max(1);
    let mut low_prof = vec![0.0_f64; height];
    let mut high_prof = vec![0.0_f64; height];
    for &idx in order.iter().take(group_sz) {
        for y in 0..height {
            low_prof[y] += lane_profiles[idx][y].max(0.0) / (group_sz as f64);
        }
    }
    for &idx in order.iter().rev().take(group_sz) {
        for y in 0..height {
            high_prof[y] += lane_profiles[idx][y].max(0.0) / (group_sz as f64);
        }
    }
    let smooth_low = gaussian_smooth_1d(&low_prof, 1.5);
    let smooth_high = gaussian_smooth_1d(&high_prof, 1.5);

    // Find prominent peaks in pooled profile
    let min_sep = ((height as f64) * 0.06).clamp(4.0, 20.0) as usize;
    let mut cands: Vec<(usize, f64)> = Vec::new();
    let gate = 0.04 * max_all;
    for y in 1..(height.saturating_sub(1)) {
        if smooth_all[y] >= gate
            && smooth_all[y] >= smooth_all[y - 1]
            && smooth_all[y] > smooth_all[y + 1]
        {
            cands.push((y, smooth_all[y]));
        }
    }
    cands.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let mut peaks: Vec<(usize, f64)> = Vec::new();
    for (y, val) in cands {
        if peaks.iter().all(|&(py, _)| py.abs_diff(y) >= min_sep) {
            peaks.push((y, val));
            if peaks.len() >= 6 {
                break;
            }
        }
    }

    let (mut y_bound_idx, mut y_unbound_idx) = if peaks.len() >= 2 {
        // Pick the pair (y_upper < y_lower) best matching shift physics (upper rises with conc, lower drops)
        let mut best_pair = (peaks[0].0.min(peaks[1].0), peaks[0].0.max(peaks[1].0));
        let mut best_score = f64::NEG_INFINITY;
        for a in 0..peaks.len() {
            for b in (a + 1)..peaks.len() {
                let (yu, vu, yl, vl) = if peaks[a].0 < peaks[b].0 {
                    (peaks[a].0, peaks[a].1, peaks[b].0, peaks[b].1)
                } else {
                    (peaks[b].0, peaks[b].1, peaks[a].0, peaks[a].1)
                };
                let shift_gain_u =
                    (smooth_high[yu] - smooth_low[yu]) / (smooth_high[yu] + smooth_low[yu] + 1e-9);
                let shift_drop_l =
                    (smooth_low[yl] - smooth_high[yl]) / (smooth_low[yl] + smooth_high[yl] + 1e-9);
                let physics_bonus = 1.0 + 0.75 * (shift_gain_u.max(-0.5) + shift_drop_l.max(-0.5));
                let score = det_sqrt(vu * vl) * physics_bonus;
                if score > best_score {
                    best_score = score;
                    best_pair = (yu, yl);
                }
            }
        }
        best_pair
    } else if peaks.len() == 1 {
        let p = peaks[0].0;
        if p >= height / 2 {
            (p / 2, p)
        } else {
            (p, ((p + height) / 2).min(height - 1))
        }
    } else {
        (height / 3, (2 * height) / 3)
    };

    if let Some(br) = explicit_bound {
        y_bound_idx = (br[0] + br[1]) / 2;
    }
    if let Some(ur) = explicit_unbound {
        y_unbound_idx = (ur[0] + ur[1]) / 2;
    }
    if y_bound_idx >= y_unbound_idx {
        y_bound_idx = (height / 3).min(height.saturating_sub(2));
        y_unbound_idx = ((2 * height) / 3).max(y_bound_idx + 1).min(height - 1);
    }

    // Locate inter-band valley midpoint
    let mut y_split = (y_bound_idx + y_unbound_idx) / 2;
    let mut min_valley = f64::INFINITY;
    for (y, &v) in smooth_all
        .iter()
        .enumerate()
        .take(y_unbound_idx)
        .skip(y_bound_idx + 1)
    {
        if v < min_valley {
            min_valley = v;
            y_split = y;
        }
    }

    // Estimate band half-widths from FWHM -> 3.5 * sigma (captures > 99.95% of Gaussian mass)
    let estimate_window = |yc: usize, lo_lim: usize, hi_lim: usize| -> [usize; 2] {
        let peak_v = smooth_all[yc].max(1e-12);
        let half_v = 0.5 * peak_v;
        let mut l = yc;
        while l > lo_lim && smooth_all[l] > half_v {
            l -= 1;
        }
        let mut r = yc;
        while r < hi_lim && smooth_all[r] > half_v {
            r += 1;
        }
        let fwhm = ((r - l).max(2) as f64).max(2.0);
        let sigma_est = fwhm / 2.35482;
        let half_span = (det_ceil(3.5 * sigma_est) as usize).clamp(4, 32);
        let w0 = yc.saturating_sub(half_span).max(lo_lim);
        let w1 = (yc + half_span).min(hi_lim);
        [w0, w1]
    };

    let bound_range = explicit_bound.unwrap_or_else(|| estimate_window(y_bound_idx, 0, y_split));
    let unbound_range =
        explicit_unbound.unwrap_or_else(|| estimate_window(y_unbound_idx, y_split, height - 1));

    Ok((
        y_bound_idx as f64,
        y_unbound_idx as f64,
        bound_range,
        unbound_range,
    ))
}

/// Integrate one EMSA band window `[y0, y1]` from a raw lane profile with local margin linear
/// baseline subtraction (falling back cleanly to rolling baseline if margins sit on a neighboring band).
fn integrate_emsa_band(
    raw_profile: &[f64],
    roll_bg: &[f64],
    y0: usize,
    y1: usize,
    margin_px: usize,
    noise_sigma: f64,
    mode: EmsaBackgroundMode,
) -> (f64, f64, f64) {
    let h = raw_profile.len();
    if y0 > y1 || y1 >= h {
        return (0.0, 0.5 * ((y0 + y1) as f64), 0.0);
    }
    let m = margin_px.clamp(2, 16);

    // Build per-row baseline across [y0, y1]
    let (base_top, base_bot, use_linear_chord) = match mode {
        EmsaBackgroundMode::None => (0.0, 0.0, true),
        EmsaBackgroundMode::RollingBaseline | EmsaBackgroundMode::LaneMarginMedian => {
            (0.0, 0.0, false)
        }
        EmsaBackgroundMode::LocalMarginRolling => {
            let top_lo = y0.saturating_sub(m);
            let top_hi = y0;
            let bot_lo = (y1 + 1).min(h);
            let bot_hi = (y1 + 1 + m).min(h);

            let top_med = if top_hi > top_lo {
                median_f64(&raw_profile[top_lo..top_hi])
            } else {
                None
            };
            let bot_med = if bot_hi > bot_lo {
                median_f64(&raw_profile[bot_lo..bot_hi])
            } else {
                None
            };
            let roll_top = roll_bg[y0];
            let roll_bot = roll_bg[y1];
            let tol = (4.0 * noise_sigma).max(1e-6);

            let b_top = match top_med {
                Some(tm) if (tm - roll_top) <= tol => tm,
                _ => roll_top,
            };
            let b_bot = match bot_med {
                Some(bm) if (bm - roll_bot) <= tol => bm,
                _ => roll_bot,
            };
            (b_top, b_bot, true)
        }
    };

    let span = (y1 - y0).max(1) as f64;
    let mut sig_sum = NeumaierSum::new();
    let mut y_weighted = NeumaierSum::new();
    let mut pos_weight = NeumaierSum::new();
    let mut bg_sum = NeumaierSum::new();

    for y in y0..=y1 {
        let bg = if use_linear_chord {
            let t = ((y - y0) as f64) / span;
            base_top * (1.0 - t) + base_bot * t
        } else {
            roll_bg[y]
        };
        let net = raw_profile[y] - bg;
        sig_sum.add(net);
        bg_sum.add(bg);
        if net > 0.0 {
            y_weighted.add((y as f64) * net);
            pos_weight.add(net);
        }
    }

    let net_total = sig_sum.total().max(0.0);
    let centroid_y = if pos_weight.total() > 1e-12 {
        y_weighted.total() / pos_weight.total()
    } else {
        0.5 * ((y0 + y1) as f64)
    };
    let mean_bg = bg_sum.total() / ((y1 - y0 + 1) as f64);
    (net_total, centroid_y, mean_bg)
}

/// Analyze an EMSA / Gel-Shift binding assay gel image across a ligand/protein concentration series.
pub fn analyze_emsa(
    image: &[f64],
    width: usize,
    height: usize,
    params: &EmsaParams,
) -> EngineResult<EmsaResult> {
    validate_2d_dims(width, height, image.len())?;
    let k = params.concentrations_nm.len();
    if k < 2 {
        return Err(EngineError::InvalidInput(
            "EMSA requires at least 2 lanes / concentrations".into(),
        ));
    }
    for &c in &params.concentrations_nm {
        if !c.is_finite() || c < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "EMSA concentration must be finite and >= 0 (got {c})"
            )));
        }
    }
    if let Some(ref bounds) = params.lane_bounds {
        if bounds.len() != k {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{k} lane_bounds matching concentrations_nm"),
                actual: bounds.len().to_string(),
            });
        }
    }
    if !params.rolling_radius_px.is_finite() || params.rolling_radius_px < 0.0 {
        return Err(EngineError::InvalidInput(
            "rolling_radius_px must be finite and >= 0".into(),
        ));
    }

    let (sanitized, has_finite) = sanitize_plane(image);
    if !has_finite {
        let fit = fit_hill_binding_isotherm(
            &params.concentrations_nm,
            &vec![0.0; k],
            params.constrain_bounds,
        )?;
        let lanes: Vec<EmsaLaneResult> = (0..k)
            .map(|i| EmsaLaneResult {
                lane_index: i + 1,
                x_start: 0,
                x_end: 1.min(width),
                concentration_nm: params.concentrations_nm[i],
                bound_y: (height as f64) * 0.33,
                unbound_y: (height as f64) * 0.67,
                bound_signal: 0.0,
                unbound_signal: 0.0,
                total_signal: 0.0,
                bound_fraction: 0.0,
                fitted_fraction: fit.residuals[i],
                residual: fit.residuals[i],
                background_per_row: 0.0,
            })
            .collect();
        return Ok(finalize_emsa_result(
            width,
            height,
            false,
            (height as f64) * 0.33,
            (height as f64) * 0.67,
            [0, height / 2],
            [height / 2, height.saturating_sub(1)],
            lanes,
            fit,
        ));
    }

    let (signal, light_background) =
        orient_positive_signal(&sanitized, width, height, params.polarity)?;

    let lane_bounds = segment_vertical_lanes(
        &signal,
        width,
        height,
        0,
        height,
        Some(k),
        params.lane_bounds.as_deref(),
        params.lane_width_px,
    )?;

    // Identify inter-lane margin columns for optional LaneMarginMedian background mode
    let mut in_any_lane = vec![false; width];
    for &[x0, x1] in &lane_bounds {
        for flag in in_any_lane.iter_mut().take(x1).skip(x0) {
            *flag = true;
        }
    }
    let margin_cols: Vec<usize> = (0..width).filter(|&x| !in_any_lane[x]).collect();

    let roll_r = if params.rolling_radius_px > 0.5 {
        params.rolling_radius_px
    } else {
        ((height as f64) * 0.30).clamp(24.0, 100.0)
    };

    // Extract raw 1D lane profiles and rolling baselines
    let mut raw_profiles = Vec::with_capacity(k);
    let mut roll_baselines = Vec::with_capacity(k);
    let mut sub_profiles = Vec::with_capacity(k);

    for &[x0, x1] in &lane_bounds {
        let lane_w = (x1 - x0) as f64;
        let mut raw = vec![0.0_f64; height];
        for (y, slot) in raw.iter_mut().enumerate().take(height) {
            let row = y * width;
            let mut sum = NeumaierSum::new();
            for x in x0..x1 {
                sum.add(signal[row + x]);
            }
            *slot = sum.total();
        }

        let bg = match params.background_mode {
            EmsaBackgroundMode::None => vec![0.0; height],
            EmsaBackgroundMode::LaneMarginMedian if !margin_cols.is_empty() => {
                let mut mbg = vec![0.0_f64; height];
                let mut vals = Vec::with_capacity(margin_cols.len());
                for (y, slot) in mbg.iter_mut().enumerate().take(height) {
                    vals.clear();
                    let row = y * width;
                    for &mx in &margin_cols {
                        vals.push(signal[row + mx]);
                    }
                    *slot = median_f64(&vals).unwrap_or(0.0) * lane_w;
                }
                mbg
            }
            _ => rolling_disk_1d_baseline(&raw, roll_r),
        };

        let sub: Vec<f64> = raw.iter().zip(bg.iter()).map(|(&r, &b)| r - b).collect();
        raw_profiles.push(raw);
        roll_baselines.push(bg);
        sub_profiles.push(sub);
    }

    let (bound_y_center, unbound_y_center, bound_y_range, unbound_y_range) =
        detect_emsa_band_windows(
            &sub_profiles,
            &params.concentrations_nm,
            height,
            params.bound_y_range,
            params.unbound_y_range,
        )?;

    // Integrate bound & unbound band signals per lane
    let mut bound_fractions = Vec::with_capacity(k);
    let mut interim = Vec::with_capacity(k);
    for i in 0..k {
        let diffs: Vec<f64> = raw_profiles[i].windows(2).map(|w| w[1] - w[0]).collect();
        let noise_sigma = mad_sigma_f64(&diffs).unwrap_or(0.0) / det_sqrt(2.0);
        let (b_sig, b_cy, b_bg) = integrate_emsa_band(
            &raw_profiles[i],
            &roll_baselines[i],
            bound_y_range[0],
            bound_y_range[1],
            params.margin_px,
            noise_sigma,
            params.background_mode,
        );
        let (u_sig, u_cy, u_bg) = integrate_emsa_band(
            &raw_profiles[i],
            &roll_baselines[i],
            unbound_y_range[0],
            unbound_y_range[1],
            params.margin_px,
            noise_sigma,
            params.background_mode,
        );
        let total = b_sig + u_sig;
        let frac = if total > 1e-12 {
            (b_sig / total).clamp(0.0, 1.0)
        } else {
            0.0
        };
        bound_fractions.push(frac);
        interim.push((b_cy, u_cy, b_sig, u_sig, total, frac, 0.5 * (b_bg + u_bg)));
    }

    let fit = fit_hill_binding_isotherm(
        &params.concentrations_nm,
        &bound_fractions,
        params.constrain_bounds,
    )?;

    let mut lanes = Vec::with_capacity(k);
    for i in 0..k {
        let (b_cy, u_cy, b_sig, u_sig, total, frac, mean_bg) = interim[i];
        let fitted = eval_hill_isotherm(
            params.concentrations_nm[i],
            fit.kd,
            fit.hill_n,
            fit.b_min,
            fit.b_max,
        );
        lanes.push(EmsaLaneResult {
            lane_index: i + 1,
            x_start: lane_bounds[i][0],
            x_end: lane_bounds[i][1],
            concentration_nm: params.concentrations_nm[i],
            bound_y: b_cy,
            unbound_y: u_cy,
            bound_signal: b_sig,
            unbound_signal: u_sig,
            total_signal: total,
            bound_fraction: frac,
            fitted_fraction: fitted,
            residual: fit.residuals[i],
            background_per_row: mean_bg,
        });
    }

    Ok(finalize_emsa_result(
        width,
        height,
        light_background,
        bound_y_center,
        unbound_y_center,
        bound_y_range,
        unbound_y_range,
        lanes,
        fit,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finalize_emsa_result(
    width: usize,
    height: usize,
    light_background: bool,
    bound_y_center: f64,
    unbound_y_center: f64,
    bound_y_range: [usize; 2],
    unbound_y_range: [usize; 2],
    lanes: Vec<EmsaLaneResult>,
    fit: HillFitResult,
) -> EmsaResult {
    let sigcurve_dose_nm: Vec<f64> = lanes.iter().map(|l| l.concentration_nm).collect();
    let sigcurve_response: Vec<f64> = lanes.iter().map(|l| l.bound_fraction).collect();

    let pos_min = sigcurve_dose_nm
        .iter()
        .copied()
        .filter(|&c| c > 0.0)
        .fold(f64::INFINITY, f64::min);
    let pos_max = sigcurve_dose_nm
        .iter()
        .copied()
        .filter(|&c| c > 0.0)
        .fold(0.0_f64, f64::max);

    let (sigcurve_curve_x_nm, sigcurve_curve_y) = if pos_min.is_finite() && pos_max > pos_min {
        let lo = det_ln(pos_min / 3.0);
        let hi = det_ln(pos_max * 3.0);
        let n_curve = 64usize;
        let mut xs = Vec::with_capacity(n_curve);
        let mut ys = Vec::with_capacity(n_curve);
        for i in 0..n_curve {
            let t = (i as f64) / ((n_curve - 1) as f64);
            let x = det_exp(lo + t * (hi - lo));
            let y = eval_hill_isotherm(x, fit.kd, fit.hill_n, fit.b_min, fit.b_max);
            xs.push(x);
            ys.push(y);
        }
        (xs, ys)
    } else {
        (Vec::new(), Vec::new())
    };

    let mut hash_buf = Vec::with_capacity(128 + lanes.len() * 40);
    for v in [
        fit.kd,
        fit.hill_n,
        fit.b_min,
        fit.b_max,
        fit.r_squared,
        fit.rmse,
        bound_y_center,
        unbound_y_center,
    ] {
        push_f64_hash(&mut hash_buf, v);
    }
    for l in &lanes {
        push_f64_hash(&mut hash_buf, l.bound_signal);
        push_f64_hash(&mut hash_buf, l.unbound_signal);
        push_f64_hash(&mut hash_buf, l.bound_fraction);
        push_f64_hash(&mut hash_buf, l.fitted_fraction);
        push_f64_hash(&mut hash_buf, l.residual);
    }
    let result_sha256 = hash_bytes_sha256(&hash_buf);

    EmsaResult {
        width,
        height,
        light_background,
        bound_y_center,
        unbound_y_center,
        bound_y_range,
        unbound_y_range,
        lanes,
        fit,
        sigcurve_dose_nm,
        sigcurve_response,
        sigcurve_curve_x_nm,
        sigcurve_curve_y,
        result_sha256,
    }
}

// ===========================================================================
// 2. 2D-PAGE / DIGE Spot Matching (`analyze_2d_page_dige`)
// ===========================================================================

/// Global registration mode between reference and test 2D gels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DigeAlignmentMode {
    /// Coarse translation (phase correlation + Hough voting) followed by Huber-IRLS 2D affine refinement.
    #[default]
    AutoAffine,
    /// Global translation only (no rotation/scale/shear).
    TranslationOnly,
    /// Assume gels are already registered (identity transform).
    None,
}

fn default_dige_sigma_min() -> f64 {
    1.5
}
fn default_dige_sigma_max() -> f64 {
    6.0
}
fn default_dige_num_scales() -> usize {
    6
}
fn default_dige_min_snr() -> f64 {
    4.0
}
fn default_dige_nms_radius() -> usize {
    4
}
fn default_dige_max_match_dist() -> f64 {
    15.0
}
fn default_dige_fc_threshold() -> f64 {
    1.5
}

/// Configuration for `analyze_2d_page_dige`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeParams {
    #[serde(default)]
    pub polarity: PolarityMode,
    #[serde(default = "default_dige_sigma_min")]
    pub sigma_min: f64,
    #[serde(default = "default_dige_sigma_max")]
    pub sigma_max: f64,
    #[serde(default = "default_dige_num_scales")]
    pub num_scales: usize,
    #[serde(default = "default_dige_min_snr")]
    pub min_snr: f64,
    #[serde(default = "default_dige_nms_radius")]
    pub nms_radius_px: usize,
    #[serde(default = "default_dige_max_match_dist")]
    pub max_match_dist_px: f64,
    #[serde(default)]
    pub alignment_mode: DigeAlignmentMode,
    /// Fold-change threshold (`>= 1.0`, default `1.5`) for up-/down-regulated summary counts.
    #[serde(default = "default_dige_fc_threshold")]
    pub fold_change_threshold: f64,
}

impl Default for DigeParams {
    fn default() -> Self {
        Self {
            polarity: PolarityMode::Auto,
            sigma_min: default_dige_sigma_min(),
            sigma_max: default_dige_sigma_max(),
            num_scales: default_dige_num_scales(),
            min_snr: default_dige_min_snr(),
            nms_radius_px: default_dige_nms_radius(),
            max_match_dist_px: default_dige_max_match_dist(),
            alignment_mode: DigeAlignmentMode::AutoAffine,
            fold_change_threshold: default_dige_fc_threshold(),
        }
    }
}

/// Individual detected 2D-PAGE/DIGE spot (used for unmatched spots).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeSpot {
    pub spot_index: usize,
    pub xy: [f64; 2],
    pub sigma_x: f64,
    pub sigma_y: f64,
    pub amplitude: f64,
    pub volume: f64,
    pub cy2_vol: Option<f64>,
    pub snr: f64,
}

/// Matched spot pair across reference and test 2D gels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeMatchedSpot {
    pub spot_id: u32,
    pub ref_xy: [f64; 2],
    pub test_xy: [f64; 2],
    pub ref_vol: f64,
    pub test_vol: f64,
    pub cy2_ref_vol: Option<f64>,
    pub cy2_test_vol: Option<f64>,
    pub norm_ref_vol: f64,
    pub norm_test_vol: f64,
    pub fold_change: f64,
    pub log2_fc: f64,
    pub match_dist_px: f64,
}

/// Alignment diagnostics for 2D-PAGE / DIGE registration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeAlignmentReport {
    pub transform: AffineTransform2D,
    pub translation_dx: f64,
    pub translation_dy: f64,
    pub rotation_deg: f64,
    pub rms_residual_px: f64,
}

/// Summary statistics for a 2D-PAGE / DIGE comparison.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeSummaryStats {
    pub ref_spot_count: usize,
    pub test_spot_count: usize,
    pub matched_count: usize,
    pub unmatched_ref_count: usize,
    pub unmatched_test_count: usize,
    pub match_rate: f64,
    pub median_match_dist_px: f64,
    pub median_log2_fc: f64,
    pub upregulated_count: usize,
    pub downregulated_count: usize,
    pub cy2_normalized: bool,
}

/// Complete 2D-PAGE / DIGE spot matching report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DigeResult {
    pub width: usize,
    pub height: usize,
    pub light_background: bool,
    pub alignment: DigeAlignmentReport,
    pub matched_spots: Vec<DigeMatchedSpot>,
    pub unmatched_ref_spots: Vec<DigeSpot>,
    pub unmatched_test_spots: Vec<DigeSpot>,
    pub summary: DigeSummaryStats,
    pub result_sha256: String,
}

/// Measure Cy2 internal standard 2D Gaussian volume at a detected spot's location.
fn measure_cy2_spot_volume(
    cy2_signal: &[f64],
    width: usize,
    height: usize,
    spot: &FittedSpot2D,
    sigma_min: f64,
    sigma_max: f64,
    cy2_noise: f64,
) -> f64 {
    fit_elliptical_gaussian_2d(
        cy2_signal,
        width,
        height,
        spot.x,
        spot.y,
        spot.sigma_x,
        spot.sigma_y,
        sigma_min * 0.5,
        sigma_max * 1.8,
        1.5,
        cy2_noise,
    )
    .map(|f| f.volume.max(0.0))
    .unwrap_or(0.0)
}

/// Score a candidate transform by gated Hungarian matching count and negative total squared error.
fn score_spot_transform(
    ref_spots: &[FittedSpot2D],
    test_spots: &[FittedSpot2D],
    tf: AffineTransform2D,
    max_dist: f64,
) -> (usize, f64, Vec<(usize, usize)>) {
    let max_d2 = max_dist * max_dist;
    let mut edges = Vec::new();
    for (i, rs) in ref_spots.iter().enumerate() {
        let p = tf.apply(rs.x, rs.y);
        for (j, ts) in test_spots.iter().enumerate() {
            let dx = ts.x - p[0];
            let dy = ts.y - p[1];
            let d2 = dx * dx + dy * dy;
            if d2 <= max_d2 {
                edges.push((i, j, d2));
            }
        }
    }
    let matches = solve_gated_hungarian(ref_spots.len(), test_spots.len(), &edges, max_d2);
    let mut sq_sum = NeumaierSum::new();
    for &(i, j) in &matches {
        let p = tf.apply(ref_spots[i].x, ref_spots[i].y);
        let dx = test_spots[j].x - p[0];
        let dy = test_spots[j].y - p[1];
        sq_sum.add(dx * dx + dy * dy);
    }
    (matches.len(), sq_sum.total(), matches)
}

/// Estimate coarse translation `(tx, ty)` mapping `ref -> test` using both FFT phase
/// cross-correlation and pairwise spot displacement Hough voting.
fn estimate_dige_coarse_translation(
    align_ref_img: &[f64],
    align_test_img: &[f64],
    width: usize,
    height: usize,
    ref_spots: &[FittedSpot2D],
    test_spots: &[FittedSpot2D],
    max_match_dist: f64,
) -> AffineTransform2D {
    let mut candidates: Vec<[f64; 2]> = vec![[0.0, 0.0]];

    // Candidate 1: FFT sub-pixel phase cross-correlation
    // Note: phase_cross_correlation_2d(reference, moving) returns shift to align `moving` -> `reference`,
    // so `ref -> test` translation is `(-shift_x, -shift_y)`.
    if width >= 4 && height >= 4 {
        if let Ok(pc) =
            phase_cross_correlation_2d(align_ref_img, align_test_img, width, height, 4, true)
        {
            if pc.shift_x.is_finite() && pc.shift_y.is_finite() {
                candidates.push([-pc.shift_x, -pc.shift_y]);
                candidates.push([pc.shift_x, pc.shift_y]);
            }
        }
    }

    // Candidate 2: Pairwise displacement Hough voting over top spots by volume
    let mut ref_idx: Vec<usize> = (0..ref_spots.len()).collect();
    ref_idx.sort_by(|&a, &b| ref_spots[b].volume.total_cmp(&ref_spots[a].volume));
    ref_idx.truncate(60);

    let mut test_idx: Vec<usize> = (0..test_spots.len()).collect();
    test_idx.sort_by(|&a, &b| test_spots[b].volume.total_cmp(&test_spots[a].volume));
    test_idx.truncate(60);

    let max_shift = ((width.min(height) as f64) * 0.40).max(max_match_dist * 2.0);
    let bin_sz = 3.0_f64;
    let mut bins: BTreeMap<(i32, i32), usize> = BTreeMap::new();
    let mut disp_pairs: Vec<[f64; 2]> = Vec::new();
    for &i in &ref_idx {
        for &j in &test_idx {
            let dx = test_spots[j].x - ref_spots[i].x;
            let dy = test_spots[j].y - ref_spots[i].y;
            if det_fabs(dx) <= max_shift && det_fabs(dy) <= max_shift {
                disp_pairs.push([dx, dy]);
                let bx = det_round(dx / bin_sz) as i32;
                let by = det_round(dy / bin_sz) as i32;
                for oy in -1..=1 {
                    for ox in -1..=1 {
                        *bins.entry((bx + ox, by + oy)).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let mut top_bins: Vec<((i32, i32), usize)> = bins.into_iter().collect();
    top_bins.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let refine_r = (max_match_dist * 0.75).max(4.5);
    for ((bx, by), _) in top_bins.into_iter().take(6) {
        let cx = (bx as f64) * bin_sz;
        let cy = (by as f64) * bin_sz;
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for &[dx, dy] in &disp_pairs {
            if det_hypot(dx - cx, dy - cy) <= refine_r {
                xs.push(dx);
                ys.push(dy);
            }
        }
        if let (Some(mx), Some(my)) = (median_f64(&xs), median_f64(&ys)) {
            candidates.push([mx, my]);
        }
    }

    let mut best_tf = AffineTransform2D::identity();
    let mut best_count = 0usize;
    let mut best_sq = f64::INFINITY;
    for [tx, ty] in candidates {
        let tf = AffineTransform2D::translation(tx, ty);
        let (cnt, sq, _) = score_spot_transform(ref_spots, test_spots, tf, max_match_dist);
        if cnt > best_count || (cnt == best_count && sq < best_sq) {
            best_count = cnt;
            best_sq = sq;
            best_tf = tf;
        }
    }
    best_tf
}

/// Analyze 2D-PAGE or DIGE gel pair: multi-scale LoG + 2D Gaussian integration, global
/// translation/affine alignment, exact Kuhn–Munkres Hungarian spot matching, and optional
/// Cy2 internal-standard ratio normalization.
pub fn analyze_2d_page_dige(
    ref_gel: &[f64],
    test_gel: &[f64],
    width: usize,
    height: usize,
    cy2_ref: Option<&[f64]>,
    cy2_test: Option<&[f64]>,
    params: &DigeParams,
) -> EngineResult<DigeResult> {
    validate_2d_dims(width, height, ref_gel.len())?;
    validate_2d_dims(width, height, test_gel.len())?;
    if let Some(c) = cy2_ref {
        validate_2d_dims(width, height, c.len())?;
    }
    if let Some(c) = cy2_test {
        validate_2d_dims(width, height, c.len())?;
    }
    if !params.sigma_min.is_finite()
        || !params.sigma_max.is_finite()
        || !params.min_snr.is_finite()
        || !params.max_match_dist_px.is_finite()
        || !params.fold_change_threshold.is_finite()
        || params.sigma_min <= 0.0
        || params.sigma_min > params.sigma_max
        || params.sigma_max > 128.0
        || params.min_snr < 0.0
        || params.max_match_dist_px <= 0.0
        || params.fold_change_threshold < 1.0
    {
        return Err(EngineError::InvalidInput(
            "invalid DigeParams (0 < sigma_min <= sigma_max <= 128.0 required)".into(),
        ));
    }

    if cy2_ref.is_none() && cy2_test.is_some() {
        return Err(EngineError::InvalidInput(
            "cy2_test cannot be supplied without cy2_ref in analyze_2d_page_dige".into(),
        ));
    }

    let (san_ref, ref_ok) = sanitize_plane(ref_gel);
    let (san_test, test_ok) = sanitize_plane(test_gel);
    let cy2_normalized = cy2_ref.is_some();

    if !ref_ok || !test_ok {
        return Ok(finalize_dige_result(
            width,
            height,
            false,
            AffineTransform2D::identity(),
            0.0,
            Vec::new(),
            Vec::new(),
            Vec::new(),
            params.fold_change_threshold,
            cy2_normalized,
        ));
    }

    let (mut sig_ref, light_bg) = orient_positive_signal(&san_ref, width, height, params.polarity)?;
    let test_pol = if light_bg {
        PolarityMode::DarkOnLight
    } else {
        PolarityMode::LightOnDark
    };
    let (mut sig_test, _) = orient_positive_signal(&san_test, width, height, test_pol)?;

    // Subtract uneven 2D gel stain / illumination background via 2D rolling ball whenever the
    // background plane is non-flat (preserving exact 0-bit parity on flat algebraic phantoms).
    let rb_radius = (6.0 * params.sigma_max).clamp(24.0, 96.0);
    let subtract_nonflat_2d = |plane: &[f64]| -> Vec<f64> {
        let p05 = percentile_f64(plane, 5.0).unwrap_or(0.0);
        let p75 = percentile_f64(plane, 75.0).unwrap_or(0.0);
        if (p75 - p05) > 1e-6 && width >= 16 && height >= 16 {
            if let Ok((corr, _)) =
                crate::blot::rolling_ball_background(plane, width, height, rb_radius, false, false)
            {
                return corr.into_iter().map(|v| v.max(0.0)).collect();
            }
        }
        plane.to_vec()
    };
    sig_ref = subtract_nonflat_2d(&sig_ref);
    sig_test = subtract_nonflat_2d(&sig_test);

    // Optional Cy2 planes (if only cy2_ref is given, use it as shared Cy2 for same-gel DIGE)
    let cy2_ref_sig = match cy2_ref {
        Some(raw) => {
            let (s, _) = sanitize_plane(raw);
            let oriented = orient_positive_signal(&s, width, height, test_pol)?.0;
            Some(subtract_nonflat_2d(&oriented))
        }
        None => None,
    };
    let cy2_test_sig = match cy2_test {
        Some(raw) => {
            let (s, _) = sanitize_plane(raw);
            let oriented = orient_positive_signal(&s, width, height, test_pol)?.0;
            Some(subtract_nonflat_2d(&oriented))
        }
        None => cy2_ref_sig.clone(),
    };

    let ref_spots = detect_spots_log_2d(
        &sig_ref,
        width,
        height,
        params.sigma_min,
        params.sigma_max,
        params.num_scales,
        params.min_snr,
        params.nms_radius_px,
        0.015,
    );
    let test_spots = detect_spots_log_2d(
        &sig_test,
        width,
        height,
        params.sigma_min,
        params.sigma_max,
        params.num_scales,
        params.min_snr,
        params.nms_radius_px,
        0.015,
    );

    if ref_spots.is_empty() || test_spots.is_empty() {
        let unmatched_ref: Vec<DigeSpot> = ref_spots
            .iter()
            .enumerate()
            .map(|(i, s)| DigeSpot {
                spot_index: i + 1,
                xy: [s.x, s.y],
                sigma_x: s.sigma_x,
                sigma_y: s.sigma_y,
                amplitude: s.amplitude,
                volume: s.volume,
                cy2_vol: None,
                snr: s.snr,
            })
            .collect();
        let unmatched_test: Vec<DigeSpot> = test_spots
            .iter()
            .enumerate()
            .map(|(i, s)| DigeSpot {
                spot_index: i + 1,
                xy: [s.x, s.y],
                sigma_x: s.sigma_x,
                sigma_y: s.sigma_y,
                amplitude: s.amplitude,
                volume: s.volume,
                cy2_vol: None,
                snr: s.snr,
            })
            .collect();
        return Ok(finalize_dige_result(
            width,
            height,
            light_bg,
            AffineTransform2D::identity(),
            0.0,
            Vec::new(),
            unmatched_ref,
            unmatched_test,
            params.fold_change_threshold,
            cy2_normalized,
        ));
    }

    // Global registration: use Cy2 pair if both Cy2 gels are provided (invariant spot ratios!)
    let align_ref = cy2_ref_sig.as_deref().unwrap_or(&sig_ref);
    let align_test = cy2_test_sig.as_deref().unwrap_or(&sig_test);

    let mut tf = match params.alignment_mode {
        DigeAlignmentMode::None => AffineTransform2D::identity(),
        DigeAlignmentMode::TranslationOnly | DigeAlignmentMode::AutoAffine => {
            estimate_dige_coarse_translation(
                align_ref,
                align_test,
                width,
                height,
                &ref_spots,
                &test_spots,
                params.max_match_dist_px,
            )
        }
    };

    // Iterative Huber-IRLS affine (or median translation) refinement
    if params.alignment_mode != DigeAlignmentMode::None {
        for _ in 0..3 {
            let (cnt, _, pairs) =
                score_spot_transform(&ref_spots, &test_spots, tf, params.max_match_dist_px);
            if cnt == 0 {
                break;
            }
            if params.alignment_mode == DigeAlignmentMode::AutoAffine && cnt >= 4 {
                let src: Vec<[f64; 2]> = pairs
                    .iter()
                    .map(|&(i, _)| [ref_spots[i].x, ref_spots[i].y])
                    .collect();
                let dst: Vec<[f64; 2]> = pairs
                    .iter()
                    .map(|&(_, j)| [test_spots[j].x, test_spots[j].y])
                    .collect();
                if let Some(cand_tf) = fit_affine_irls(&src, &dst, 2.0) {
                    let det = cand_tf.determinant();
                    if det.is_finite() && (0.5..=2.0).contains(&det) {
                        let (new_cnt, new_sq, _) = score_spot_transform(
                            &ref_spots,
                            &test_spots,
                            cand_tf,
                            params.max_match_dist_px,
                        );
                        let (old_cnt, old_sq, _) = score_spot_transform(
                            &ref_spots,
                            &test_spots,
                            tf,
                            params.max_match_dist_px,
                        );
                        if new_cnt > old_cnt || (new_cnt == old_cnt && new_sq <= old_sq) {
                            tf = cand_tf;
                        }
                    }
                }
            } else {
                let dxs: Vec<f64> = pairs
                    .iter()
                    .map(|&(i, j)| test_spots[j].x - ref_spots[i].x)
                    .collect();
                let dys: Vec<f64> = pairs
                    .iter()
                    .map(|&(i, j)| test_spots[j].y - ref_spots[i].y)
                    .collect();
                if let (Some(mx), Some(my)) = (median_f64(&dxs), median_f64(&dys)) {
                    tf = AffineTransform2D::translation(mx, my);
                }
            }
        }
    }

    // Final exact Kuhn–Munkres Hungarian assignment
    let (_, sq_sum, matches) =
        score_spot_transform(&ref_spots, &test_spots, tf, params.max_match_dist_px);
    let rms_residual_px = if !matches.is_empty() {
        det_sqrt(sq_sum / (matches.len() as f64))
    } else {
        0.0
    };

    let cy2_ref_noise = cy2_ref_sig
        .as_deref()
        .and_then(mad_sigma_f64)
        .unwrap_or(0.0);
    let cy2_test_noise = cy2_test_sig
        .as_deref()
        .and_then(mad_sigma_f64)
        .unwrap_or(0.0);

    let mut matched_ref_flags = vec![false; ref_spots.len()];
    let mut matched_test_flags = vec![false; test_spots.len()];
    let mut matched_spots = Vec::with_capacity(matches.len());

    let mut sorted_matches = matches;
    sorted_matches.sort_by(|a, b| {
        ref_spots[a.0]
            .y
            .total_cmp(&ref_spots[b.0].y)
            .then_with(|| ref_spots[a.0].x.total_cmp(&ref_spots[b.0].x))
    });

    for (idx, (ri, ti)) in sorted_matches.into_iter().enumerate() {
        matched_ref_flags[ri] = true;
        matched_test_flags[ti] = true;
        let rs = &ref_spots[ri];
        let ts = &test_spots[ti];
        let aligned = tf.apply(rs.x, rs.y);
        let match_dist_px = det_hypot(ts.x - aligned[0], ts.y - aligned[1]);

        let cy2_r = cy2_ref_sig.as_deref().map(|img| {
            measure_cy2_spot_volume(
                img,
                width,
                height,
                rs,
                params.sigma_min,
                params.sigma_max,
                cy2_ref_noise,
            )
        });
        let cy2_t = cy2_test_sig.as_deref().map(|img| {
            measure_cy2_spot_volume(
                img,
                width,
                height,
                ts,
                params.sigma_min,
                params.sigma_max,
                cy2_test_noise,
            )
        });

        let norm_ref_vol = match cy2_r {
            Some(cv) if cv > 1e-9 => rs.volume / cv,
            Some(_) => 0.0,
            None => rs.volume,
        };
        let norm_test_vol = match cy2_t {
            Some(cv) if cv > 1e-9 => ts.volume / cv,
            Some(_) => 0.0,
            None => ts.volume,
        };

        let fold_change = if norm_ref_vol > 1e-12 {
            norm_test_vol / norm_ref_vol
        } else {
            0.0
        };
        let log2_fc = if fold_change > 1e-12 {
            det_log2(fold_change)
        } else {
            0.0
        };

        matched_spots.push(DigeMatchedSpot {
            spot_id: (idx + 1) as u32,
            ref_xy: [rs.x, rs.y],
            test_xy: [ts.x, ts.y],
            ref_vol: rs.volume,
            test_vol: ts.volume,
            cy2_ref_vol: cy2_r,
            cy2_test_vol: cy2_t,
            norm_ref_vol,
            norm_test_vol,
            fold_change,
            log2_fc,
            match_dist_px,
        });
    }

    let mut unmatched_ref_spots = Vec::new();
    for (i, rs) in ref_spots.iter().enumerate() {
        if !matched_ref_flags[i] {
            let cy2_v = cy2_ref_sig.as_deref().map(|img| {
                measure_cy2_spot_volume(
                    img,
                    width,
                    height,
                    rs,
                    params.sigma_min,
                    params.sigma_max,
                    cy2_ref_noise,
                )
            });
            unmatched_ref_spots.push(DigeSpot {
                spot_index: i + 1,
                xy: [rs.x, rs.y],
                sigma_x: rs.sigma_x,
                sigma_y: rs.sigma_y,
                amplitude: rs.amplitude,
                volume: rs.volume,
                cy2_vol: cy2_v,
                snr: rs.snr,
            });
        }
    }

    let mut unmatched_test_spots = Vec::new();
    for (j, ts) in test_spots.iter().enumerate() {
        if !matched_test_flags[j] {
            let cy2_v = cy2_test_sig.as_deref().map(|img| {
                measure_cy2_spot_volume(
                    img,
                    width,
                    height,
                    ts,
                    params.sigma_min,
                    params.sigma_max,
                    cy2_test_noise,
                )
            });
            unmatched_test_spots.push(DigeSpot {
                spot_index: j + 1,
                xy: [ts.x, ts.y],
                sigma_x: ts.sigma_x,
                sigma_y: ts.sigma_y,
                amplitude: ts.amplitude,
                volume: ts.volume,
                cy2_vol: cy2_v,
                snr: ts.snr,
            });
        }
    }

    Ok(finalize_dige_result(
        width,
        height,
        light_bg,
        tf,
        rms_residual_px,
        matched_spots,
        unmatched_ref_spots,
        unmatched_test_spots,
        params.fold_change_threshold,
        cy2_normalized,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finalize_dige_result(
    width: usize,
    height: usize,
    light_background: bool,
    transform: AffineTransform2D,
    rms_residual_px: f64,
    matched_spots: Vec<DigeMatchedSpot>,
    unmatched_ref_spots: Vec<DigeSpot>,
    unmatched_test_spots: Vec<DigeSpot>,
    fc_thresh: f64,
    cy2_normalized: bool,
) -> DigeResult {
    let matched_count = matched_spots.len();
    let ref_spot_count = matched_count + unmatched_ref_spots.len();
    let test_spot_count = matched_count + unmatched_test_spots.len();
    let denom = ref_spot_count.max(test_spot_count);
    let match_rate = if denom > 0 {
        (matched_count as f64) / (denom as f64)
    } else {
        0.0
    };
    let dists: Vec<f64> = matched_spots.iter().map(|m| m.match_dist_px).collect();
    let log2s: Vec<f64> = matched_spots.iter().map(|m| m.log2_fc).collect();
    let inv_thresh = 1.0 / fc_thresh.max(1.0);
    let upregulated_count = matched_spots
        .iter()
        .filter(|m| m.fold_change >= fc_thresh)
        .count();
    let downregulated_count = matched_spots
        .iter()
        .filter(|m| m.fold_change > 0.0 && m.fold_change <= inv_thresh)
        .count();

    let alignment = DigeAlignmentReport {
        transform,
        translation_dx: transform.tx,
        translation_dy: transform.ty,
        rotation_deg: transform.rotation_deg(),
        rms_residual_px,
    };

    let summary = DigeSummaryStats {
        ref_spot_count,
        test_spot_count,
        matched_count,
        unmatched_ref_count: unmatched_ref_spots.len(),
        unmatched_test_count: unmatched_test_spots.len(),
        match_rate,
        median_match_dist_px: median_f64(&dists).unwrap_or(0.0),
        median_log2_fc: median_f64(&log2s).unwrap_or(0.0),
        upregulated_count,
        downregulated_count,
        cy2_normalized,
    };

    let mut hash_buf = Vec::with_capacity(128 + matched_spots.len() * 72);
    for v in [
        transform.a00,
        transform.a01,
        transform.tx,
        transform.a10,
        transform.a11,
        transform.ty,
        rms_residual_px,
    ] {
        push_f64_hash(&mut hash_buf, v);
    }
    push_u64_hash(&mut hash_buf, unmatched_ref_spots.len() as u64);
    push_u64_hash(&mut hash_buf, unmatched_test_spots.len() as u64);
    for m in &matched_spots {
        for v in [
            m.ref_xy[0],
            m.ref_xy[1],
            m.test_xy[0],
            m.test_xy[1],
            m.ref_vol,
            m.test_vol,
            m.fold_change,
            m.log2_fc,
            m.match_dist_px,
        ] {
            push_f64_hash(&mut hash_buf, v);
        }
    }
    let result_sha256 = hash_bytes_sha256(&hash_buf);

    DigeResult {
        width,
        height,
        light_background,
        alignment,
        matched_spots,
        unmatched_ref_spots,
        unmatched_test_spots,
        summary,
        result_sha256,
    }
}

// ===========================================================================
// 3. Cytokine / Proteome Array Profiler (`analyze_cytokine_array`)
// ===========================================================================

/// Pairing layout for duplicate analyte spots on a proteome / cytokine membrane array.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DuplicateAxis {
    /// Adjacent horizontal spots `(r, 2k)` and `(r, 2k+1)` (R&D Proteome Profiler standard).
    #[default]
    Horizontal,
    /// Adjacent vertical spots `(2k, c)` and `(2k+1, c)`.
    Vertical,
    /// Single spot per analyte (no duplicate pairing).
    None,
}

/// Optional explicit corner anchor coordinates for a tilted/skewed membrane grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineGridCorners {
    /// Image `(x, y)` of grid cell `(row = 0, col = 0)`.
    pub top_left: [f64; 2],
    /// Image `(x, y)` of grid cell `(row = 0, col = cols - 1)`.
    pub top_right: [f64; 2],
    /// Image `(x, y)` of grid cell `(row = rows - 1, col = 0)`.
    pub bottom_left: [f64; 2],
    /// Optional image `(x, y)` of grid cell `(row = rows - 1, col = cols - 1)`.
    #[serde(default)]
    pub bottom_right: Option<[f64; 2]>,
}

fn default_cytokine_inner_pad() -> f64 {
    1.5
}
fn default_cytokine_outer_pad() -> f64 {
    4.5
}

/// Configuration for `analyze_cytokine_array`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineArrayParams {
    pub rows: usize,
    pub cols: usize,
    pub spot_radius_px: f64,
    #[serde(default = "default_cytokine_inner_pad")]
    pub bg_ring_inner_pad_px: f64,
    #[serde(default = "default_cytokine_outer_pad")]
    pub bg_ring_outer_pad_px: f64,
    #[serde(default)]
    pub duplicate_axis: DuplicateAxis,
    /// Optional explicit corner anchors for the primary membrane; auto-detected when `None`.
    #[serde(default)]
    pub corners: Option<CytokineGridCorners>,
    /// Optional explicit corner anchors for the control membrane (defaults to `corners` or auto).
    #[serde(default)]
    pub control_corners: Option<CytokineGridCorners>,
    /// Grid `[row, col]` coordinates of positive control reference spots.
    #[serde(default)]
    pub positive_ref_spots: Vec<[usize; 2]>,
    /// Grid `[row, col]` coordinates of negative control reference spots.
    #[serde(default)]
    pub negative_ref_spots: Vec<[usize; 2]>,
    /// Optional analyte labels keyed by `"row,col"` (0-indexed, e.g. `"0,2": "IL-6"`).
    #[serde(default)]
    pub analyte_labels: BTreeMap<String, String>,
    #[serde(default)]
    pub polarity: PolarityMode,
}

impl Default for CytokineArrayParams {
    fn default() -> Self {
        Self {
            rows: 8,
            cols: 12,
            spot_radius_px: 6.0,
            bg_ring_inner_pad_px: default_cytokine_inner_pad(),
            bg_ring_outer_pad_px: default_cytokine_outer_pad(),
            duplicate_axis: DuplicateAxis::Horizontal,
            corners: None,
            control_corners: None,
            positive_ref_spots: Vec::new(),
            negative_ref_spots: Vec::new(),
            analyte_labels: BTreeMap::new(),
            polarity: PolarityMode::Auto,
        }
    }
}

/// Per-spot measurement on a cytokine / proteome membrane array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineSpotResult {
    pub row: usize,
    pub col: usize,
    pub center_x: f64,
    pub center_y: f64,
    pub effective_area_px: f64,
    pub raw_integrated_signal: f64,
    pub bg_ring_median: f64,
    pub net_signal: f64,
    pub is_positive_ref: bool,
    pub is_negative_ref: bool,
}

/// Aggregated analyte result (averaged over duplicate spot pair when applicable).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineAnalyteResult {
    pub analyte_id: String,
    pub label: String,
    pub spot_coords: Vec<[usize; 2]>,
    pub spot_net_signals: Vec<f64>,
    pub mean_net_signal: f64,
    pub std_net_signal: f64,
    pub cv_pct: f64,
    pub normalized_signal: f64,
    pub control_mean_net_signal: Option<f64>,
    pub control_normalized_signal: Option<f64>,
    pub fold_change: Option<f64>,
    pub log2_fold_change: Option<f64>,
    pub is_reference: bool,
}

/// Ranked differential expression entry when a control membrane is supplied.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineRankingEntry {
    pub rank: usize,
    pub analyte_id: String,
    pub label: String,
    pub fold_change: f64,
    pub log2_fold_change: f64,
    pub normalized_signal: f64,
    pub control_normalized_signal: f64,
    pub cv_pct: f64,
}

/// Complete Cytokine / Proteome Array Profiler report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CytokineArrayResult {
    pub width: usize,
    pub height: usize,
    pub rows: usize,
    pub cols: usize,
    pub light_background: bool,
    /// Affine transform mapping `(col, row) -> (x, y)` on the primary membrane.
    pub grid_transform: AffineTransform2D,
    pub estimated_tilt_deg: f64,
    pub grid_auto_detected: bool,
    pub positive_ref_mean: f64,
    pub negative_ref_mean: f64,
    pub control_positive_ref_mean: Option<f64>,
    pub control_negative_ref_mean: Option<f64>,
    pub spots: Vec<CytokineSpotResult>,
    pub analytes: Vec<CytokineAnalyteResult>,
    /// Differential expression ranking sorted by descending `|log2_fold_change|` (non-reference analytes).
    pub rankings: Vec<CytokineRankingEntry>,
    pub median_duplicate_cv_pct: f64,
    pub result_sha256: String,
}

/// Fit an affine transform `(col, row) -> (x, y)` from 3 or 4 explicit corner coordinates.
fn fit_grid_from_corners(
    rows: usize,
    cols: usize,
    corners: &CytokineGridCorners,
) -> EngineResult<AffineTransform2D> {
    let check_pt = |pt: [f64; 2], name: &str| -> EngineResult<()> {
        if !pt[0].is_finite() || !pt[1].is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "corner `{name}` must have finite coordinates"
            )));
        }
        Ok(())
    };
    check_pt(corners.top_left, "top_left")?;
    check_pt(corners.top_right, "top_right")?;
    check_pt(corners.bottom_left, "bottom_left")?;
    if let Some(br) = corners.bottom_right {
        check_pt(br, "bottom_right")?;
    }

    let c_max = (cols.saturating_sub(1)) as f64;
    let r_max = (rows.saturating_sub(1)) as f64;

    if cols == 1 && rows == 1 {
        return Ok(AffineTransform2D::translation(
            corners.top_left[0],
            corners.top_left[1],
        ));
    }
    if cols == 1 {
        return Ok(AffineTransform2D {
            a00: 0.0,
            a01: (corners.bottom_left[0] - corners.top_left[0]) / r_max,
            tx: corners.top_left[0],
            a10: 0.0,
            a11: (corners.bottom_left[1] - corners.top_left[1]) / r_max,
            ty: corners.top_left[1],
        });
    }
    if rows == 1 {
        return Ok(AffineTransform2D {
            a00: (corners.top_right[0] - corners.top_left[0]) / c_max,
            a01: 0.0,
            tx: corners.top_left[0],
            a10: (corners.top_right[1] - corners.top_left[1]) / c_max,
            a11: 0.0,
            ty: corners.top_left[1],
        });
    }

    let mut src = vec![[0.0, 0.0], [c_max, 0.0], [0.0, r_max]];
    let mut dst = vec![corners.top_left, corners.top_right, corners.bottom_left];
    if let Some(br) = corners.bottom_right {
        src.push([c_max, r_max]);
        dst.push(br);
    }
    let weights = vec![1.0; src.len()];
    fit_affine_weighted(&src, &dst, &weights).ok_or_else(|| {
        EngineError::CalibrationError("degenerate cytokine array corner coordinates".into())
    })
}

/// Auto-register a potentially tilted/skewed `rows x cols` proteome array from bright detected spots.
fn auto_register_cytokine_grid(
    signal: &[f64],
    width: usize,
    height: usize,
    rows: usize,
    cols: usize,
    spot_radius_px: f64,
) -> AffineTransform2D {
    let fallback = || {
        let sx = (width as f64) / ((cols + 1) as f64);
        let sy = (height as f64) / ((rows + 1) as f64);
        AffineTransform2D {
            a00: sx,
            a01: 0.0,
            tx: sx,
            a10: 0.0,
            a11: sy,
            ty: sy,
        }
    };

    let sigma_est = (0.55 * spot_radius_px).clamp(1.2, 8.0);
    let nms_r = (det_round(1.3 * spot_radius_px) as usize).clamp(2, 16);
    let spots = detect_spots_log_2d(
        signal,
        width,
        height,
        (sigma_est * 0.65).max(0.8),
        (sigma_est * 1.6).max(1.8),
        4,
        3.5,
        nms_r,
        0.04,
    );

    if spots.len() < 3 {
        return fallback();
    }

    // Step 1: Estimate membrane tilt angle theta in [-pi/4, pi/4) using 4-fold circular mean
    // of nearest-neighbor spot displacement vectors (immune to 90-degree row/col mixing!)
    let mut nn_vecs: Vec<(f64, f64, f64)> = Vec::with_capacity(spots.len());
    for (i, si) in spots.iter().enumerate() {
        let mut best_d = f64::INFINITY;
        let mut best_dx = 0.0;
        let mut best_dy = 0.0;
        for (j, sj) in spots.iter().enumerate() {
            if i == j {
                continue;
            }
            let dx = sj.x - si.x;
            let dy = sj.y - si.y;
            let d = det_hypot(dx, dy);
            if d < best_d {
                best_d = d;
                best_dx = dx;
                best_dy = dy;
            }
        }
        if best_d.is_finite() && best_d > 1e-6 {
            nn_vecs.push((best_d, best_dx, best_dy));
        }
    }

    let nn_dists: Vec<f64> = nn_vecs.iter().map(|v| v.0).collect();
    let d_med = median_f64(&nn_dists).unwrap_or(2.0 * spot_radius_px);
    let mut cos4_sum = NeumaierSum::new();
    let mut sin4_sum = NeumaierSum::new();
    for &(d, dx, dy) in &nn_vecs {
        if d <= 1.30 * d_med && d >= 0.55 * d_med {
            let ang = det_atan2(dy, dx);
            cos4_sum.add(det_cos(4.0 * ang));
            sin4_sum.add(det_sin(4.0 * ang));
        }
    }
    let theta = if det_hypot(cos4_sum.total(), sin4_sum.total()) > 1e-9 {
        0.25 * det_atan2(sin4_sum.total(), cos4_sum.total())
    } else {
        0.0
    };

    // Step 2: De-rotate spots by -theta into grid-aligned (u, v) coordinates
    let ct = det_cos(theta);
    let st = det_sin(theta);
    let uv: Vec<[f64; 2]> = spots
        .iter()
        .map(|s| [s.x * ct + s.y * st, -s.x * st + s.y * ct])
        .collect();

    let u_min = uv.iter().map(|p| p[0]).fold(f64::INFINITY, f64::min);
    let u_max = uv.iter().map(|p| p[0]).fold(f64::NEG_INFINITY, f64::max);
    let v_min = uv.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let v_max = uv.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);

    let c_span = (cols.saturating_sub(1)).max(1) as f64;
    let r_span = (rows.saturating_sub(1)).max(1) as f64;
    let pitch_floor = d_med.max(2.0 * spot_radius_px);

    // Guard against missing/unexpressed edge columns or rows: if `(u_max - u_min) / c_span` is
    // clearly narrower than the observed nearest-neighbor pitch `d_med`, infer the integer span
    // `k_u < cols - 1` of occupied columns and center/anchor `u_origin` using `d_med`.
    let (u_origin, u_step) = if cols > 1 && (u_max - u_min) > spot_radius_px {
        let naive_step = (u_max - u_min) / c_span;
        if d_med > 1.5 * spot_radius_px && naive_step < 0.78 * d_med {
            let k_u = (det_round((u_max - u_min) / d_med) as usize).clamp(1, cols - 1);
            let step = (u_max - u_min) / (k_u as f64);
            let u_center_img = 0.5 * ((width - 1) as f64) * ct + 0.5 * ((height - 1) as f64) * st;
            let expected_u0 = u_center_img - 0.5 * c_span * step;
            let c0 = det_round((u_min - expected_u0) / step).clamp(0.0, (cols - 1 - k_u) as f64);
            (u_min - c0 * step, step)
        } else {
            (u_min, naive_step)
        }
    } else {
        let u_center_img = 0.5 * ((width - 1) as f64) * ct + 0.5 * ((height - 1) as f64) * st;
        let expected_u0 = u_center_img - 0.5 * c_span * pitch_floor;
        let c0 = if cols > 1 && u_min.is_finite() {
            det_round((u_min - expected_u0) / pitch_floor).clamp(0.0, c_span)
        } else {
            0.0
        };
        (u_min - c0 * pitch_floor, pitch_floor)
    };

    let (v_origin, v_step) = if rows > 1 && (v_max - v_min) > spot_radius_px {
        let naive_step = (v_max - v_min) / r_span;
        if d_med > 1.5 * spot_radius_px && naive_step < 0.78 * d_med {
            let k_v = (det_round((v_max - v_min) / d_med) as usize).clamp(1, rows - 1);
            let step = (v_max - v_min) / (k_v as f64);
            let v_center_img = -0.5 * ((width - 1) as f64) * st + 0.5 * ((height - 1) as f64) * ct;
            let expected_v0 = v_center_img - 0.5 * r_span * step;
            let r0 = det_round((v_min - expected_v0) / step).clamp(0.0, (rows - 1 - k_v) as f64);
            (v_min - r0 * step, step)
        } else {
            (v_min, naive_step)
        }
    } else {
        let v_center_img = -0.5 * ((width - 1) as f64) * st + 0.5 * ((height - 1) as f64) * ct;
        let expected_v0 = v_center_img - 0.5 * r_span * pitch_floor;
        let r0 = if rows > 1 && v_min.is_finite() {
            det_round((v_min - expected_v0) / pitch_floor).clamp(0.0, r_span)
        } else {
            0.0
        };
        (v_min - r0 * pitch_floor, pitch_floor)
    };

    // Initial rigid affine guess from (u_origin, v_origin, u_step, v_step, theta)
    let mut tf = AffineTransform2D {
        a00: u_step * ct,
        a01: -v_step * st,
        tx: u_origin * ct - v_origin * st,
        a10: u_step * st,
        a11: v_step * ct,
        ty: u_origin * st + v_origin * ct,
    };

    // Step 3: Iteratively snap detected spots to unique integer (c, r) nodes and refine full 2D affine via IRLS
    if rows >= 2 && cols >= 2 {
        for _ in 0..3 {
            let Some(inv) = tf.inverse() else {
                break;
            };
            // Keep best (closest) spot per unique integer grid cell (r, c)
            let mut cell_best: BTreeMap<(usize, usize), (f64, [f64; 2])> = BTreeMap::new();
            for s in &spots {
                let cr = inv.apply(s.x, s.y);
                let ci = det_round(cr[0]) as isize;
                let ri = det_round(cr[1]) as isize;
                if ci < 0 || ri < 0 || (ci as usize) >= cols || (ri as usize) >= rows {
                    continue;
                }
                let err_c = det_fabs(cr[0] - (ci as f64));
                let err_r = det_fabs(cr[1] - (ri as f64));
                if err_c <= 0.38 && err_r <= 0.38 {
                    let err = det_hypot(err_c, err_r);
                    let key = (ri as usize, ci as usize);
                    match cell_best.get(&key) {
                        Some(&(prev_err, _)) if prev_err <= err => {}
                        _ => {
                            cell_best.insert(key, (err, [s.x, s.y]));
                        }
                    }
                }
            }
            if cell_best.len() >= 3 {
                let mut src = Vec::with_capacity(cell_best.len());
                let mut dst = Vec::with_capacity(cell_best.len());
                for ((r, c), (_, xy)) in cell_best {
                    src.push([c as f64, r as f64]);
                    dst.push(xy);
                }
                if let Some(refined) = fit_affine_irls(&src, &dst, 1.5) {
                    if refined.determinant().is_finite() && det_fabs(refined.determinant()) > 1.0 {
                        tf = refined;
                    }
                }
            }
        }
    }

    tf
}

/// Integrate circular spot at `(cx, cy)` with smooth sub-pixel boundary anti-aliasing and
/// local annular ring median background subtraction.
#[allow(clippy::too_many_arguments)]
fn integrate_cytokine_spot(
    signal: &[f64],
    width: usize,
    height: usize,
    cx: f64,
    cy: f64,
    r_spot: f64,
    r_in: f64,
    r_out: f64,
) -> (f64, f64, f64, f64) {
    let w_max = (width - 1) as isize;
    let h_max = (height - 1) as isize;
    let x_lo_i = det_floor(cx - r_out - 1.0) as isize;
    let x_hi_i = det_ceil(cx + r_out + 1.0) as isize;
    let y_lo_i = det_floor(cy - r_out - 1.0) as isize;
    let y_hi_i = det_ceil(cy + r_out + 1.0) as isize;
    if x_hi_i < 0 || x_lo_i > w_max || y_hi_i < 0 || y_lo_i > h_max {
        return (0.0, 0.0, 0.0, 0.0);
    }
    let x0 = x_lo_i.clamp(0, w_max) as usize;
    let x1 = x_hi_i.clamp(0, w_max) as usize;
    let y0 = y_lo_i.clamp(0, h_max) as usize;
    let y1 = y_hi_i.clamp(0, h_max) as usize;

    let mut raw_sum = NeumaierSum::new();
    let mut area_sum = NeumaierSum::new();
    let mut ring_vals = Vec::new();

    for y in y0..=y1 {
        let dy = (y as f64) - cy;
        let row = y * width;
        for x in x0..=x1 {
            let dx = (x as f64) - cx;
            let d = det_hypot(dx, dy);
            let v = signal[row + x];
            if d <= r_spot + 0.5 {
                // Smooth sub-pixel boundary weight eliminates pixel-grid quantization jitter on tilted grids
                let w = (r_spot + 0.5 - d).clamp(0.0, 1.0);
                raw_sum.add(v * w);
                area_sum.add(w);
            } else if d >= r_in && d <= r_out {
                ring_vals.push(v);
            }
        }
    }

    let bg_med = median_f64(&ring_vals).unwrap_or(0.0);
    let eff_area = area_sum.total();
    let raw_int = raw_sum.total();
    let net_int = raw_int - bg_med * eff_area;
    (eff_area, raw_int, bg_med, net_int)
}

fn quantify_cytokine_membrane(
    signal: &[f64],
    width: usize,
    height: usize,
    params: &CytokineArrayParams,
    explicit_corners: Option<&CytokineGridCorners>,
) -> EngineResult<(AffineTransform2D, bool, Vec<CytokineSpotResult>, f64, f64)> {
    let (tf, auto_detected) = match explicit_corners {
        Some(c) => (fit_grid_from_corners(params.rows, params.cols, c)?, false),
        None => (
            auto_register_cytokine_grid(
                signal,
                width,
                height,
                params.rows,
                params.cols,
                params.spot_radius_px,
            ),
            true,
        ),
    };

    let r_spot = params.spot_radius_px;
    let r_in = r_spot + params.bg_ring_inner_pad_px.max(0.5);
    let r_out = (r_spot
        + params
            .bg_ring_outer_pad_px
            .max(params.bg_ring_inner_pad_px + 1.5))
    .max(r_in + 1.0);

    let mut spots = Vec::with_capacity(params.rows * params.cols);
    let mut pos_vals = Vec::new();
    let mut neg_vals = Vec::new();

    for r in 0..params.rows {
        for c in 0..params.cols {
            let [cx, cy] = tf.apply(c as f64, r as f64);
            let (eff_area, raw_int, bg_med, net_int) =
                integrate_cytokine_spot(signal, width, height, cx, cy, r_spot, r_in, r_out);
            let is_pos = params.positive_ref_spots.contains(&[r, c]);
            let is_neg = params.negative_ref_spots.contains(&[r, c]);
            if is_pos {
                pos_vals.push(net_int);
            }
            if is_neg {
                neg_vals.push(net_int);
            }
            spots.push(CytokineSpotResult {
                row: r,
                col: c,
                center_x: cx,
                center_y: cy,
                effective_area_px: eff_area,
                raw_integrated_signal: raw_int,
                bg_ring_median: bg_med,
                net_signal: net_int,
                is_positive_ref: is_pos,
                is_negative_ref: is_neg,
            });
        }
    }

    let pos_mean = if !pos_vals.is_empty() {
        pos_vals.iter().copied().sum::<f64>() / (pos_vals.len() as f64)
    } else {
        1.0
    };
    let neg_mean = if !neg_vals.is_empty() {
        neg_vals.iter().copied().sum::<f64>() / (neg_vals.len() as f64)
    } else {
        0.0
    };

    Ok((tf, auto_detected, spots, pos_mean, neg_mean))
}

/// Analyze a cytokine / proteome array membrane (optionally comparing against a control membrane).
pub fn analyze_cytokine_array(
    membrane: &[f64],
    width: usize,
    height: usize,
    control_membrane: Option<&[f64]>,
    params: &CytokineArrayParams,
) -> EngineResult<CytokineArrayResult> {
    validate_2d_dims(width, height, membrane.len())?;
    if let Some(ctrl) = control_membrane {
        validate_2d_dims(width, height, ctrl.len())?;
    }
    if params.rows == 0
        || params.cols == 0
        || !params.spot_radius_px.is_finite()
        || params.spot_radius_px <= 0.5
        || !params.bg_ring_inner_pad_px.is_finite()
        || !params.bg_ring_outer_pad_px.is_finite()
        || params.bg_ring_inner_pad_px < 0.0
        || params.bg_ring_outer_pad_px < 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid CytokineArrayParams".into(),
        ));
    }

    let (san_treat, treat_ok) = sanitize_plane(membrane);
    let (sig_treat, light_bg) = if treat_ok {
        orient_positive_signal(&san_treat, width, height, params.polarity)?
    } else {
        (vec![0.0; membrane.len()], false)
    };

    let (tf, auto_detected, spots, pos_mean, neg_mean) =
        quantify_cytokine_membrane(&sig_treat, width, height, params, params.corners.as_ref())?;

    let ctrl_quant = match control_membrane {
        Some(ctrl_raw) => {
            let (san_ctrl, ctrl_ok) = sanitize_plane(ctrl_raw);
            let ctrl_pol = if light_bg {
                PolarityMode::DarkOnLight
            } else {
                PolarityMode::LightOnDark
            };
            let sig_ctrl = if ctrl_ok {
                orient_positive_signal(&san_ctrl, width, height, ctrl_pol)?.0
            } else {
                vec![0.0; ctrl_raw.len()]
            };
            let ctrl_corners = params.control_corners.as_ref().or(params.corners.as_ref());
            let (_, _, c_spots, c_pos, c_neg) =
                quantify_cytokine_membrane(&sig_ctrl, width, height, params, ctrl_corners)?;
            Some((c_spots, c_pos, c_neg))
        }
        None => None,
    };

    // Group spot indices into analytes according to duplicate_axis
    let mut groups: Vec<Vec<[usize; 2]>> = Vec::new();
    match params.duplicate_axis {
        DuplicateAxis::Horizontal => {
            for r in 0..params.rows {
                let mut c = 0usize;
                while c < params.cols {
                    if c + 1 < params.cols {
                        groups.push(vec![[r, c], [r, c + 1]]);
                        c += 2;
                    } else {
                        groups.push(vec![[r, c]]);
                        c += 1;
                    }
                }
            }
        }
        DuplicateAxis::Vertical => {
            for c in 0..params.cols {
                let mut r = 0usize;
                while r < params.rows {
                    if r + 1 < params.rows {
                        groups.push(vec![[r, c], [r + 1, c]]);
                        r += 2;
                    } else {
                        groups.push(vec![[r, c]]);
                        r += 1;
                    }
                }
            }
        }
        DuplicateAxis::None => {
            for r in 0..params.rows {
                for c in 0..params.cols {
                    groups.push(vec![[r, c]]);
                }
            }
        }
    }

    let denom_treat = if !params.positive_ref_spots.is_empty() {
        pos_mean - neg_mean
    } else {
        1.0
    };
    let denom_ctrl = ctrl_quant.as_ref().map(|(_, cp, cn)| {
        if !params.positive_ref_spots.is_empty() {
            cp - cn
        } else {
            1.0
        }
    });

    let mut analytes = Vec::with_capacity(groups.len());
    let mut dup_cvs = Vec::new();

    for coords in groups {
        let mut sigs = Vec::with_capacity(coords.len());
        let mut is_ref = false;
        let mut label: Option<String> = None;

        for &[r, c] in &coords {
            let sp = &spots[r * params.cols + c];
            sigs.push(sp.net_signal);
            if sp.is_positive_ref || sp.is_negative_ref {
                is_ref = true;
            }
            if label.is_none() {
                let key = format!("{r},{c}");
                if let Some(name) = params.analyte_labels.get(&key) {
                    label = Some(name.clone());
                }
            }
        }

        let analyte_id = if coords.len() == 2 {
            format!(
                "R{}C{}-R{}C{}",
                coords[0][0] + 1,
                coords[0][1] + 1,
                coords[1][0] + 1,
                coords[1][1] + 1
            )
        } else {
            format!("R{}C{}", coords[0][0] + 1, coords[0][1] + 1)
        };
        let resolved_label = label.unwrap_or_else(|| analyte_id.clone());

        let (mean_net, std_net) = mean_std_f64(&sigs).unwrap_or((0.0, 0.0));
        let cv_pct = if coords.len() >= 2 && det_fabs(mean_net) > 1e-9 {
            100.0 * std_net / det_fabs(mean_net)
        } else {
            0.0
        };
        if coords.len() >= 2 && !is_ref && mean_net > 1e-6 {
            dup_cvs.push(cv_pct);
        }

        let normalized_signal = if denom_treat > 1e-12 {
            ((mean_net - neg_mean) / denom_treat).max(0.0)
        } else {
            0.0
        };

        let (ctrl_mean_net, ctrl_norm, fold_change, log2_fc) = match (&ctrl_quant, denom_ctrl) {
            (Some((c_spots, _, c_neg)), Some(d_ctrl)) => {
                let c_sigs: Vec<f64> = coords
                    .iter()
                    .map(|&[r, c]| c_spots[r * params.cols + c].net_signal)
                    .collect();
                let (cm, _) = mean_std_f64(&c_sigs).unwrap_or((0.0, 0.0));
                let cn = if d_ctrl > 1e-12 {
                    ((cm - c_neg) / d_ctrl).max(0.0)
                } else {
                    0.0
                };
                // Exact ratio when both control & treated are detected (> 1e-4); regularized
                // detection-floor pseudocount (`1e-3`) for de-novo induced (`0 -> S`) or completely
                // silenced (`C -> 0`) non-reference cytokines so neither is dropped from `rankings`.
                let pseudo = 1e-3_f64;
                let (fc, l2) = if normalized_signal > 1e-4 && cn > 1e-4 {
                    let ratio = normalized_signal / cn;
                    (Some(ratio), Some(det_log2(ratio)))
                } else if !is_ref && (normalized_signal > 1e-4 || cn > 1e-4) {
                    let ratio = (normalized_signal + pseudo) / (cn + pseudo);
                    (Some(ratio), Some(det_log2(ratio)))
                } else if cn > 1e-12 && normalized_signal > 1e-12 {
                    let ratio = normalized_signal / cn;
                    (Some(ratio), Some(det_log2(ratio)))
                } else {
                    (None, None)
                };
                (Some(cm), Some(cn), fc, l2)
            }
            _ => (None, None, None, None),
        };

        analytes.push(CytokineAnalyteResult {
            analyte_id,
            label: resolved_label,
            spot_coords: coords,
            spot_net_signals: sigs,
            mean_net_signal: mean_net,
            std_net_signal: std_net,
            cv_pct,
            normalized_signal,
            control_mean_net_signal: ctrl_mean_net,
            control_normalized_signal: ctrl_norm,
            fold_change,
            log2_fold_change: log2_fc,
            is_reference: is_ref,
        });
    }

    // Build fold-change ranking table for non-reference analytes when control membrane is present
    let mut rankings: Vec<CytokineRankingEntry> = analytes
        .iter()
        .filter(|a| !a.is_reference)
        .filter_map(|a| {
            let fc = a.fold_change?;
            let l2 = a.log2_fold_change?;
            let cn = a.control_normalized_signal?;
            Some(CytokineRankingEntry {
                rank: 0,
                analyte_id: a.analyte_id.clone(),
                label: a.label.clone(),
                fold_change: fc,
                log2_fold_change: l2,
                normalized_signal: a.normalized_signal,
                control_normalized_signal: cn,
                cv_pct: a.cv_pct,
            })
        })
        .collect();
    rankings.sort_by(|a, b| {
        det_fabs(b.log2_fold_change)
            .total_cmp(&det_fabs(a.log2_fold_change))
            .then_with(|| a.analyte_id.cmp(&b.analyte_id))
    });
    for (i, r) in rankings.iter_mut().enumerate() {
        r.rank = i + 1;
    }

    let median_duplicate_cv_pct = median_f64(&dup_cvs).unwrap_or(0.0);
    let estimated_tilt_deg = tf.rotation_deg();

    let mut hash_buf = Vec::with_capacity(128 + analytes.len() * 40);
    for v in [
        tf.a00, tf.a01, tf.tx, tf.a10, tf.a11, tf.ty, pos_mean, neg_mean,
    ] {
        push_f64_hash(&mut hash_buf, v);
    }
    for a in &analytes {
        push_f64_hash(&mut hash_buf, a.mean_net_signal);
        push_f64_hash(&mut hash_buf, a.cv_pct);
        push_f64_hash(&mut hash_buf, a.normalized_signal);
        push_f64_hash(&mut hash_buf, a.fold_change.unwrap_or(0.0));
        push_f64_hash(&mut hash_buf, a.log2_fold_change.unwrap_or(0.0));
    }
    let result_sha256 = hash_bytes_sha256(&hash_buf);

    Ok(CytokineArrayResult {
        width,
        height,
        rows: params.rows,
        cols: params.cols,
        light_background: light_bg,
        grid_transform: tf,
        estimated_tilt_deg,
        grid_auto_detected: auto_detected,
        positive_ref_mean: pos_mean,
        negative_ref_mean: neg_mean,
        control_positive_ref_mean: ctrl_quant.as_ref().map(|x| x.1),
        control_negative_ref_mean: ctrl_quant.as_ref().map(|x| x.2),
        spots,
        analytes,
        rankings,
        median_duplicate_cv_pct,
        result_sha256,
    })
}

// ===========================================================================
// 4. TLC Plate Quantifier (`analyze_tlc_plate`)
// ===========================================================================

fn default_tlc_min_snr() -> f64 {
    3.5
}
fn default_tlc_smooth_sigma() -> f64 {
    1.2
}
fn default_tlc_min_area_pct() -> f64 {
    0.5
}
fn default_tlc_min_rf() -> f64 {
    -0.05
}
fn default_tlc_max_rf() -> f64 {
    1.05
}

/// Configuration for `analyze_tlc_plate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcParams {
    /// Explicit origin line Y coordinate (bottom of plate, larger Y). Auto-detected if `None`.
    #[serde(default)]
    pub y_origin: Option<f64>,
    /// Explicit solvent front Y coordinate (top of plate, smaller Y). Auto-detected if `None`.
    #[serde(default)]
    pub y_front: Option<f64>,
    /// Optional explicit vertical lane column bounds `[x_start, x_end)`. Auto-segmented if `None`.
    #[serde(default)]
    pub lane_bounds: Option<Vec<[usize; 2]>>,
    /// Optional hint for expected lane count during auto-segmentation.
    #[serde(default)]
    pub expected_lanes: Option<usize>,
    /// Optional lane width hint in pixels.
    #[serde(default)]
    pub lane_width_px: Option<f64>,
    #[serde(default)]
    pub polarity: PolarityMode,
    /// Rolling baseline radius in pixels (`0.0` = auto `0.25 * (y_origin - y_front)`).
    #[serde(default)]
    pub baseline_radius_px: f64,
    #[serde(default = "default_tlc_min_snr")]
    pub min_snr: f64,
    #[serde(default = "default_tlc_smooth_sigma")]
    pub smooth_sigma_px: f64,
    /// Minimum spot `% relative area` within its lane to retain (filters tiny baseline ripples).
    #[serde(default = "default_tlc_min_area_pct")]
    pub min_spot_area_pct: f64,
    #[serde(default = "default_tlc_min_rf")]
    pub min_rf: f64,
    #[serde(default = "default_tlc_max_rf")]
    pub max_rf: f64,
}

impl Default for TlcParams {
    fn default() -> Self {
        Self {
            y_origin: None,
            y_front: None,
            lane_bounds: None,
            expected_lanes: None,
            lane_width_px: None,
            polarity: PolarityMode::Auto,
            baseline_radius_px: 0.0,
            min_snr: default_tlc_min_snr(),
            smooth_sigma_px: default_tlc_smooth_sigma(),
            min_spot_area_pct: default_tlc_min_area_pct(),
            min_rf: default_tlc_min_rf(),
            max_rf: default_tlc_max_rf(),
        }
    }
}

/// Detected TLC chromatographic spot within a vertical lane.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcSpot {
    pub spot_index: usize,
    pub y_px: f64,
    /// Exact retardation factor $R_f = (y_{\text{origin}} - y_{\text{spot}}) / (y_{\text{origin}} - y_{\text{front}})$.
    pub rf: f64,
    pub peak_intensity: f64,
    pub integrated_area: f64,
    pub relative_area_pct: f64,
    pub fwhm_px: f64,
    pub snr: f64,
    pub y_start: usize,
    pub y_end: usize,
}

/// Per-lane quantification on a TLC plate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcLaneResult {
    pub lane_index: usize,
    pub x_start: usize,
    pub x_end: usize,
    pub total_area: f64,
    pub spot_count: usize,
    /// Spots ordered by ascending $R_f$ (from origin toward solvent front).
    pub spots: Vec<TlcSpot>,
    pub profile: Vec<f64>,
    pub baseline: Vec<f64>,
}

/// Complete TLC Plate Quantifier report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TlcResult {
    pub width: usize,
    pub height: usize,
    pub y_origin: f64,
    pub y_front: f64,
    pub origin_auto_detected: bool,
    pub front_auto_detected: bool,
    pub migration_span_px: f64,
    pub light_background: bool,
    pub lanes: Vec<TlcLaneResult>,
    pub total_spots: usize,
    pub result_sha256: String,
}

/// Detect horizontal pencil origin line or solvent front line/edge from row-wise medians
/// (row medians reject localized spots while preserving plate-wide horizontal markings/edges).
fn detect_horizontal_marker_line(
    row_med: &[f64],
    y_start: usize,
    y_end: usize,
    interior_noise: f64,
    fallback_y: f64,
) -> (f64, bool) {
    let h = row_med.len();
    if h < 12 || y_start >= y_end || y_end >= h {
        return (fallback_y, false);
    }

    let mut scores = vec![0.0_f64; h];
    let mut best_y = y_start;
    let mut best_score = 0.0_f64;

    for y in y_start..=y_end {
        let up_lo = y.saturating_sub(5);
        let up_hi = y.saturating_sub(2);
        let dn_lo = (y + 2).min(h - 1);
        let dn_hi = (y + 5).min(h - 1);
        if up_lo > up_hi || dn_lo > dn_hi {
            continue;
        }
        let up_avg =
            row_med[up_lo..=up_hi].iter().copied().sum::<f64>() / ((up_hi - up_lo + 1) as f64);
        let dn_avg =
            row_med[dn_lo..=dn_hi].iter().copied().sum::<f64>() / ((dn_hi - dn_lo + 1) as f64);
        let line_resp = det_fabs(row_med[y] - 0.5 * (up_avg + dn_avg));
        let step_resp = 0.5 * det_fabs(dn_avg - up_avg);
        let sc = line_resp.max(step_resp);
        scores[y] = sc;
        if sc > best_score {
            best_score = sc;
            best_y = y;
        }
    }

    let gate = (4.5 * interior_noise).max(1e-6);
    if best_score < gate {
        return (fallback_y, false);
    }

    // Parabolic sub-pixel peak refinement around best_y
    let refined = if best_y > y_start && best_y < y_end {
        let s_m = scores[best_y - 1];
        let s_0 = scores[best_y];
        let s_p = scores[best_y + 1];
        let denom = s_m - 2.0 * s_0 + s_p;
        if det_fabs(denom) > 1e-12 {
            let offset = (0.5 * (s_m - s_p) / denom).clamp(-0.5, 0.5);
            (best_y as f64) + offset
        } else {
            best_y as f64
        }
    } else {
        best_y as f64
    };
    (refined, true)
}

/// Analyze a Thin-Layer Chromatography (TLC) plate image, recovering origin & solvent front lines,
/// vertical lanes, chromatographic spots, exact retardation factors ($R_f$), integrated areas,
/// peak intensities, and per-lane `% relative area`.
pub fn analyze_tlc_plate(
    image: &[f64],
    width: usize,
    height: usize,
    params: &TlcParams,
) -> EngineResult<TlcResult> {
    validate_2d_dims(width, height, image.len())?;
    if !params.baseline_radius_px.is_finite()
        || params.baseline_radius_px < 0.0
        || !params.min_snr.is_finite()
        || params.min_snr < 0.0
        || !params.smooth_sigma_px.is_finite()
        || params.smooth_sigma_px < 0.0
        || !params.min_spot_area_pct.is_finite()
        || params.min_spot_area_pct < 0.0
        || !params.min_rf.is_finite()
        || !params.max_rf.is_finite()
        || params.min_rf >= params.max_rf
    {
        return Err(EngineError::InvalidInput("invalid TlcParams".into()));
    }
    if let Some(yo) = params.y_origin {
        if !yo.is_finite() || yo <= 0.0 || yo >= height as f64 {
            return Err(EngineError::InvalidInput(format!(
                "y_origin {yo} out of range (0, {height})"
            )));
        }
    }
    if let Some(yf) = params.y_front {
        if !yf.is_finite() || yf < 0.0 || yf >= (height - 1) as f64 {
            return Err(EngineError::InvalidInput(format!(
                "y_front {yf} out of range [0, {})",
                height - 1
            )));
        }
    }

    let (sanitized, has_finite) = sanitize_plane(image);
    if !has_finite {
        let yf = params.y_front.unwrap_or(0.10 * ((height - 1) as f64));
        let yo = params.y_origin.unwrap_or(0.90 * ((height - 1) as f64));
        if yo <= yf + 1.0 {
            return Err(EngineError::CalibrationError(
                "y_origin must be strictly greater than y_front".into(),
            ));
        }
        return Ok(finalize_tlc_result(
            width,
            height,
            yo,
            yf,
            params.y_origin.is_none(),
            params.y_front.is_none(),
            false,
            Vec::new(),
        ));
    }

    let (signal, light_bg) = orient_positive_signal(&sanitized, width, height, params.polarity)?;

    // Row medians on raw sanitized image for origin & solvent front detection
    let mut row_med = vec![0.0_f64; height];
    let mut row_buf = Vec::with_capacity(width);
    for (y, slot) in row_med.iter_mut().enumerate().take(height) {
        row_buf.clear();
        let start = y * width;
        row_buf.extend_from_slice(&sanitized[start..start + width]);
        *slot = median_f64(&row_buf).unwrap_or(0.0);
    }

    let int_lo = ((height as f64) * 0.30) as usize;
    let int_hi = (((height as f64) * 0.70) as usize)
        .max(int_lo + 2)
        .min(height);
    let int_diffs: Vec<f64> = row_med[int_lo..int_hi]
        .windows(2)
        .map(|w| w[1] - w[0])
        .collect();
    let interior_noise = mad_sigma_f64(&int_diffs).unwrap_or(0.0) / det_sqrt(2.0);
    let fallback_front = 0.10 * ((height - 1) as f64);
    let fallback_origin = 0.90 * ((height - 1) as f64);

    let (y_front, front_auto_detected) = match params.y_front {
        Some(yf) => (yf, false),
        None => {
            let z0 = (((height as f64) * 0.03) as usize).max(2);
            let z1 = (((height as f64) * 0.28) as usize)
                .max(z0 + 1)
                .min(height.saturating_sub(4));
            let (yf, found) =
                detect_horizontal_marker_line(&row_med, z0, z1, interior_noise, fallback_front);
            (yf, found)
        }
    };

    let (y_origin, origin_auto_detected) = match params.y_origin {
        Some(yo) => (yo, false),
        None => {
            let z0 = (((height as f64) * 0.72) as usize).max(3);
            let z1 = (((height as f64) * 0.97) as usize)
                .max(z0 + 1)
                .min(height.saturating_sub(3));
            let (yo, found) =
                detect_horizontal_marker_line(&row_med, z0, z1, interior_noise, fallback_origin);
            (yo, found)
        }
    };

    let migration_span = y_origin - y_front;
    if !migration_span.is_finite() || migration_span < 4.0 {
        return Err(EngineError::CalibrationError(format!(
            "TLC y_origin ({y_origin:.2}) must be at least 4 px below y_front ({y_front:.2})"
        )));
    }

    // Subtract row-median from positive signal before lane detection so drawn origin/front lines don't skew lane projection
    let mut sig_row_med = vec![0.0_f64; height];
    for (y, slot) in sig_row_med.iter_mut().enumerate().take(height) {
        row_buf.clear();
        let start = y * width;
        row_buf.extend_from_slice(&signal[start..start + width]);
        *slot = median_f64(&row_buf).unwrap_or(0.0);
    }
    let mut det_signal = vec![0.0_f64; width * height];
    for (y, &rm) in sig_row_med.iter().enumerate().take(height) {
        let row = y * width;
        for x in 0..width {
            det_signal[row + x] = (signal[row + x] - rm).max(0.0);
        }
    }

    let y_scan_top = (det_ceil(y_front) as usize)
        .saturating_add(2)
        .min(height.saturating_sub(2));
    let y_scan_bot = (det_floor(y_origin) as usize)
        .saturating_sub(2)
        .max(y_scan_top + 1)
        .min(height);

    let lane_bounds = segment_vertical_lanes(
        &det_signal,
        width,
        height,
        y_scan_top,
        y_scan_bot,
        params.expected_lanes,
        params.lane_bounds.as_deref(),
        params.lane_width_px,
    )?;

    // Global non-lane margin columns for row-wise background & horizontal marker cancellation
    let mut in_lane = vec![false; width];
    for &[x0, x1] in &lane_bounds {
        for flag in in_lane.iter_mut().take(x1).skip(x0) {
            *flag = true;
        }
    }
    let global_bg_cols: Vec<usize> = (0..width).filter(|&x| !in_lane[x]).collect();

    // Vertical scan bounds covering [min_rf, max_rf]
    let y_hi_f = y_origin - params.min_rf * migration_span;
    let y_lo_f = y_origin - params.max_rf * migration_span;
    let y_lo_idx = (det_floor(y_lo_f) as isize).clamp(0, (height - 1) as isize) as usize;
    let y_hi_idx =
        (det_ceil(y_hi_f) as isize).clamp(y_lo_idx as isize, (height - 1) as isize) as usize;

    let roll_r = if params.baseline_radius_px > 0.5 {
        params.baseline_radius_px
    } else {
        (0.25 * migration_span).clamp(18.0, 90.0)
    };

    let mut lanes = Vec::with_capacity(lane_bounds.len());
    let sqrt_2pi = det_sqrt(2.0 * PI);

    for (lane_i, &[x0, x1]) in lane_bounds.iter().enumerate() {
        let lane_w = (x1 - x0) as f64;
        // Identify local left & right background margin columns outside this lane (and outside other lanes)
        let pad = 6usize;
        let left_cols: Vec<usize> = (x0.saturating_sub(pad)..x0)
            .filter(|&x| !in_lane[x])
            .collect();
        let right_cols: Vec<usize> = (x1..(x1 + pad).min(width))
            .filter(|&x| !in_lane[x])
            .collect();

        let mut raw_profile = vec![0.0_f64; height];
        let mut margin_bg = vec![0.0_f64; height];
        let mut tmp_l = Vec::new();
        let mut tmp_r = Vec::new();

        for y in 0..height {
            let row = y * width;
            let mut sum = NeumaierSum::new();
            for x in x0..x1 {
                sum.add(signal[row + x]);
            }
            raw_profile[y] = sum.total();

            let bg_px = if !left_cols.is_empty() && !right_cols.is_empty() {
                tmp_l.clear();
                tmp_r.clear();
                for &x in &left_cols {
                    tmp_l.push(signal[row + x]);
                }
                for &x in &right_cols {
                    tmp_r.push(signal[row + x]);
                }
                0.5 * (median_f64(&tmp_l).unwrap_or(0.0) + median_f64(&tmp_r).unwrap_or(0.0))
            } else if !left_cols.is_empty() {
                tmp_l.clear();
                for &x in &left_cols {
                    tmp_l.push(signal[row + x]);
                }
                median_f64(&tmp_l).unwrap_or(0.0)
            } else if !right_cols.is_empty() {
                tmp_r.clear();
                for &x in &right_cols {
                    tmp_r.push(signal[row + x]);
                }
                median_f64(&tmp_r).unwrap_or(0.0)
            } else if !global_bg_cols.is_empty() {
                tmp_l.clear();
                for &x in &global_bg_cols {
                    tmp_l.push(signal[row + x]);
                }
                median_f64(&tmp_l).unwrap_or(0.0)
            } else {
                0.0
            };
            margin_bg[y] = bg_px * lane_w;
        }

        // Residual profile after margin subtraction, plus gentle smoothed 1D rolling baseline for lane-specific drift
        let resid: Vec<f64> =
            if !left_cols.is_empty() || !right_cols.is_empty() || !global_bg_cols.is_empty() {
                raw_profile
                    .iter()
                    .zip(margin_bg.iter())
                    .map(|(&r, &b)| r - b)
                    .collect()
            } else {
                let rb = rolling_disk_1d_baseline(&raw_profile, roll_r);
                margin_bg = rb;
                raw_profile
                    .iter()
                    .zip(margin_bg.iter())
                    .map(|(&r, &b)| r - b)
                    .collect()
            };

        // Smooth before secondary rolling baseline so zero-mean noise doesn't bias baseline downward
        let resid_smooth = gaussian_smooth_1d(&resid, 2.0);
        let drift_bg = rolling_disk_1d_baseline(&resid_smooth, roll_r);
        let mut baseline = vec![0.0_f64; height];
        let mut net_profile = vec![0.0_f64; height];
        for y in 0..height {
            // Only remove non-negative smooth drift (never invent signal from negative noise troughs)
            let d = drift_bg[y].max(0.0);
            baseline[y] = margin_bg[y] + d;
            net_profile[y] = raw_profile[y] - baseline[y];
        }

        // Run BIC-gated multi-Gaussian deconvolution over the chromatographic migration window
        let slice_len = y_hi_idx.saturating_sub(y_lo_idx) + 1;
        let mut raw_spots: Vec<TlcSpot> = Vec::new();
        if slice_len >= 5 {
            let sub_prof = &net_profile[y_lo_idx..=y_hi_idx];
            let deconv_params = PeakDeconvParams {
                min_snr: params.min_snr.max(1.5),
                min_sigma_px: 1.0,
                max_sigma_px: (migration_span * 0.25).clamp(8.0, 50.0),
                max_peaks_per_cluster: 6,
                delta_bic_threshold: -10.0,
                smooth_sigma_px: params.smooth_sigma_px.max(0.5),
            };

            if let Ok(peaks) = deconvolve_lane_peaks(sub_prof, &deconv_params) {
                // Group peaks by cluster so non-Gaussian clusters can use expectation-weighted direct integration
                let mut clusters: BTreeMap<(usize, usize), Vec<usize>> = BTreeMap::new();
                for (pi, pk) in peaks.iter().enumerate() {
                    clusters
                        .entry((pk.cluster_y_start, pk.cluster_y_end))
                        .or_default()
                        .push(pi);
                }

                for ((cs, ce), pk_indices) in clusters {
                    let cluster_r2 = peaks[pk_indices[0]].cluster_r_squared;
                    let use_parametric = cluster_r2 >= 0.90;

                    let mut direct_areas = vec![0.0_f64; pk_indices.len()];
                    if !use_parametric {
                        for (y_rel, &raw_v) in sub_prof.iter().enumerate().take(ce + 1).skip(cs) {
                            let val = raw_v.max(0.0);
                            if val <= 0.0 {
                                continue;
                            }
                            let mut w_sum = 0.0_f64;
                            let mut ws = vec![0.0_f64; pk_indices.len()];
                            for (k_i, &pi) in pk_indices.iter().enumerate() {
                                let pk = &peaks[pi];
                                let d = ((y_rel as f64) - pk.center_y) / pk.sigma.max(1e-6);
                                let w = pk.amplitude * det_exp(-0.5 * d * d);
                                ws[k_i] = w;
                                w_sum += w;
                            }
                            if w_sum > 1e-12 {
                                for k_i in 0..pk_indices.len() {
                                    direct_areas[k_i] += val * (ws[k_i] / w_sum);
                                }
                            } else {
                                let share = val / (pk_indices.len() as f64);
                                for a in &mut direct_areas {
                                    *a += share;
                                }
                            }
                        }
                    }

                    for (k_i, &pi) in pk_indices.iter().enumerate() {
                        let pk = &peaks[pi];
                        let y_abs = (y_lo_idx as f64) + pk.center_y;
                        let rf = (y_origin - y_abs) / migration_span;
                        if rf < params.min_rf || rf > params.max_rf {
                            continue;
                        }
                        let area = if use_parametric {
                            pk.amplitude * pk.sigma * sqrt_2pi
                        } else {
                            direct_areas[k_i]
                        };
                        if area <= 1e-12 {
                            continue;
                        }
                        let peak_intensity = pk.amplitude / lane_w.max(1.0);
                        raw_spots.push(TlcSpot {
                            spot_index: 0,
                            y_px: y_abs,
                            rf,
                            peak_intensity,
                            integrated_area: area,
                            relative_area_pct: 0.0,
                            fwhm_px: pk.fwhm,
                            snr: pk.snr,
                            y_start: y_lo_idx + cs,
                            y_end: y_lo_idx + ce,
                        });
                    }
                }
            }
        }

        // Filter tiny spots below min_spot_area_pct, sort by ascending Rf, compute exact % relative area
        let pre_total: f64 = raw_spots.iter().map(|s| s.integrated_area).sum();
        if pre_total > 1e-12 && params.min_spot_area_pct > 0.0 {
            let min_area = pre_total * (params.min_spot_area_pct / 100.0);
            raw_spots.retain(|s| s.integrated_area >= min_area);
        }

        raw_spots.sort_by(|a, b| {
            a.rf.total_cmp(&b.rf)
                .then_with(|| a.y_px.total_cmp(&b.y_px))
        });
        let mut total_area_acc = NeumaierSum::new();
        for s in &raw_spots {
            total_area_acc.add(s.integrated_area);
        }
        let total_area = total_area_acc.total();
        for (si, s) in raw_spots.iter_mut().enumerate() {
            s.spot_index = si + 1;
            s.relative_area_pct = if total_area > 1e-12 {
                100.0 * s.integrated_area / total_area
            } else {
                0.0
            };
        }

        lanes.push(TlcLaneResult {
            lane_index: lane_i + 1,
            x_start: x0,
            x_end: x1,
            total_area,
            spot_count: raw_spots.len(),
            spots: raw_spots,
            profile: net_profile,
            baseline,
        });
    }

    Ok(finalize_tlc_result(
        width,
        height,
        y_origin,
        y_front,
        origin_auto_detected,
        front_auto_detected,
        light_bg,
        lanes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn finalize_tlc_result(
    width: usize,
    height: usize,
    y_origin: f64,
    y_front: f64,
    origin_auto_detected: bool,
    front_auto_detected: bool,
    light_background: bool,
    lanes: Vec<TlcLaneResult>,
) -> TlcResult {
    let total_spots: usize = lanes.iter().map(|l| l.spot_count).sum();
    let migration_span_px = y_origin - y_front;

    let mut hash_buf = Vec::with_capacity(64 + total_spots * 40);
    push_f64_hash(&mut hash_buf, y_origin);
    push_f64_hash(&mut hash_buf, y_front);
    push_u64_hash(&mut hash_buf, lanes.len() as u64);
    for l in &lanes {
        push_u64_hash(&mut hash_buf, l.spot_count as u64);
        push_f64_hash(&mut hash_buf, l.total_area);
        for s in &l.spots {
            for v in [
                s.rf,
                s.y_px,
                s.integrated_area,
                s.peak_intensity,
                s.relative_area_pct,
            ] {
                push_f64_hash(&mut hash_buf, v);
            }
        }
    }
    let result_sha256 = hash_bytes_sha256(&hash_buf);

    TlcResult {
        width,
        height,
        y_origin,
        y_front,
        origin_auto_detected,
        front_auto_detected,
        migration_span_px,
        light_background,
        lanes,
        total_spots,
        result_sha256,
    }
}
