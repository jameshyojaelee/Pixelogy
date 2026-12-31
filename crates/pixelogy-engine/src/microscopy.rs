//! Quantitative Fluorescence Microscopy & Z-Stack Algorithms (M1.4).
//!
//! 100% pure-Rust, `libm`-backed, `ChaCha8Rng`-seeded (0-bit drift native <-> WASM):
//! - Prospective flat-field / dark-field illumination correction
//! - 2D subpixel phase cross-correlation (Guizar-Sicairos local upsampled DFT)
//! - Lawson-Hanson NNLS spectral unmixing with condition-number audit
//! - Scale-normalized LoG & DoG puncta detection + 2D Levenberg-Marquardt Gaussian fit
//! - Full Colocalization suite: Pearson r, Manders M1/M2 & tM1/tM2, Costes orthogonal
//!   auto-threshold + PSF-block randomization p-value, Li's ICQ
//! - Auto-thresholding: Otsu, Yen, Triangle, Li
//! - Exact Felzenszwalb-Huttenlocher 2D EDT, H-maxima suppression, Meyer priority-queue
//!   watershed, Voronoi cytoplasmic rings & N/C translocation ratios
//! - Calibrated multi-pixel line profiles & time-lapse kymographs

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::blot::parabolic_envelope_1d_min;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_ln, det_log2,
    det_round, det_sin, det_sqrt, deterministic_rng, deterministic_shuffle, fft_2d, mad_sigma_f64,
    median_f64, solve_linear_system, trimmed_mean_f64, NeumaierSum, PI, TAU,
};

// ---------------------------------------------------------------------------
// 1. Prospective Flat-Field & Dark-Field Illumination Correction
// ---------------------------------------------------------------------------

/// Prospective calibration-frame flat-field correction:
/// `I_corr = max(0, I_raw - D) / max(F - D, eps) * mean(F - D)`.
pub fn flat_field_correct(
    raw: &[f64],
    flat_field: &[f64],
    dark_frame: Option<&[f64]>,
    eps: f64,
) -> EngineResult<Vec<f64>> {
    let n = raw.len();
    if n == 0 {
        return Err(EngineError::EmptyData("empty image buffer".into()));
    }
    if flat_field.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: flat_field.len().to_string(),
        });
    }
    if let Some(d) = dark_frame {
        if d.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: d.len().to_string(),
            });
        }
        if d.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(
                "dark_frame contains non-finite values".into(),
            ));
        }
    }
    if !eps.is_finite() || eps < 0.0 {
        return Err(EngineError::InvalidInput(
            "eps must be finite and >= 0".into(),
        ));
    }
    if raw.iter().any(|v| !v.is_finite()) || flat_field.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "flat_field_correct requires finite pixel values".into(),
        ));
    }
    let eps_safe = eps.max(1e-9);
    let mut denom_sum = NeumaierSum::new();
    for i in 0..n {
        let d = dark_frame.map(|df| df[i]).unwrap_or(0.0);
        denom_sum.add((flat_field[i] - d).max(eps_safe));
    }
    let mean_flat = denom_sum.total() / (n as f64);

    let mut out = vec![0.0_f64; n];
    for i in 0..n {
        let d = dark_frame.map(|df| df[i]).unwrap_or(0.0);
        let num = (raw[i] - d).max(0.0);
        let den = (flat_field[i] - d).max(eps_safe);
        out[i] = (num / den) * mean_flat;
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. 2D Subpixel Phase Cross-Correlation (Guizar-Sicairos 2008)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhaseCorrelationResult {
    /// Subpixel shift `(shift_x, shift_y)` required to align `moving` onto `reference`
    /// (matching `skimage.registration.phase_cross_correlation` convention).
    pub shift_x: f64,
    pub shift_y: f64,
    pub peak_correlation: f64,
    pub upsample_factor: usize,
}

/// 2D subpixel phase cross-correlation using exact FFT cross-power spectrum followed by
/// Guizar-Sicairos (2008) local matrix-multiply upsampled DFT refinement (`1 / upsample_factor` px).
pub fn phase_cross_correlation_2d(
    reference: &[f64],
    moving: &[f64],
    width: usize,
    height: usize,
    upsample_factor: usize,
    apply_hann_window: bool,
) -> EngineResult<PhaseCorrelationResult> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: format!("{}/{}", reference.len(), moving.len()),
        });
    };
    if width < 4 || height < 4 || reference.len() != n || moving.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (>=4x4)", width, height),
            actual: format!("{}/{}", reference.len(), moving.len()),
        });
    }
    let upsample = upsample_factor.clamp(1, 200);

    // Optional 2D Hann window around border baseline (avoids injecting a stationary dome on dark-bg images)
    let border_med = |img: &[f64]| -> f64 {
        let mut b = Vec::with_capacity(2 * (width + height));
        for x in 0..width {
            b.push(img[x]);
            b.push(img[(height - 1) * width + x]);
        }
        for y in 1..(height - 1) {
            b.push(img[y * width]);
            b.push(img[y * width + (width - 1)]);
        }
        median_f64(&b).unwrap_or(0.0)
    };
    let base_ref = if apply_hann_window {
        border_med(reference)
    } else {
        reference.iter().sum::<f64>() / (n as f64)
    };
    let base_mov = if apply_hann_window {
        border_med(moving)
    } else {
        moving.iter().sum::<f64>() / (n as f64)
    };

    let mut ref_re = vec![0.0_f64; n];
    let mut mov_re = vec![0.0_f64; n];
    // Tukey (alpha = 0.20) flat-top edge taper: eliminates boundary wraparound without
    // shifting interior object centroids (unlike a full Hann dome).
    let tukey_weight = |idx: usize, len: usize| -> f64 {
        let alpha = 0.20_f64;
        let t = (idx as f64) / ((len - 1) as f64);
        let half_a = 0.5 * alpha;
        if t < half_a {
            0.5 * (1.0 - det_cos(TAU * t / alpha))
        } else if t > 1.0 - half_a {
            0.5 * (1.0 - det_cos(TAU * (1.0 - t) / alpha))
        } else {
            1.0
        }
    };
    for y in 0..height {
        let wy = if apply_hann_window {
            tukey_weight(y, height)
        } else {
            1.0
        };
        for x in 0..width {
            let wx = if apply_hann_window {
                tukey_weight(x, width)
            } else {
                1.0
            };
            let w = wx * wy;
            let idx = y * width + x;
            ref_re[idx] = (reference[idx] - base_ref) * w;
            mov_re[idx] = (moving[idx] - base_mov) * w;
        }
    }

    let mut ref_im = vec![0.0_f64; n];
    let mut mov_im = vec![0.0_f64; n];
    fft_2d(&mut ref_re, &mut ref_im, width, height, false);
    fft_2d(&mut mov_re, &mut mov_im, width, height, false);

    // Regularized normalized cross-power spectrum:
    // R = F_ref * conj(F_mov) / (|F_ref * conj(F_mov)| + 1e-2 * max_mag)
    // prevents zero-energy high-frequency noise from dominating band-limited microscopy images!
    let mut raw_re = vec![0.0_f64; n];
    let mut raw_im = vec![0.0_f64; n];
    let mut mags = vec![0.0_f64; n];
    let mut max_mag = 0.0_f64;
    for i in 0..n {
        let pr = ref_re[i] * mov_re[i] + ref_im[i] * mov_im[i];
        let pi = ref_im[i] * mov_re[i] - ref_re[i] * mov_im[i];
        let mag = det_hypot(pr, pi);
        raw_re[i] = pr;
        raw_im[i] = pi;
        mags[i] = mag;
        if mag > max_mag {
            max_mag = mag;
        }
    }
    if max_mag <= 1e-15 {
        return Ok(PhaseCorrelationResult {
            shift_x: 0.0,
            shift_y: 0.0,
            peak_correlation: 0.0,
            upsample_factor: upsample,
        });
    }
    let reg = (1e-2 * max_mag).max(1e-15);
    let mut cps_re = vec![0.0_f64; n];
    let mut cps_im = vec![0.0_f64; n];
    for i in 0..n {
        let denom = mags[i] + reg;
        cps_re[i] = raw_re[i] / denom;
        cps_im[i] = raw_im[i] / denom;
    }

    // Coarse integer peak via inverse 2D FFT
    let mut corr_re = cps_re.clone();
    let mut corr_im = cps_im.clone();
    fft_2d(&mut corr_re, &mut corr_im, width, height, true);

    let mut best_idx = 0usize;
    let mut best_mag = f64::NEG_INFINITY;
    for i in 0..n {
        let mag = det_hypot(corr_re[i], corr_im[i]);
        if mag > best_mag {
            best_mag = mag;
            best_idx = i;
        }
    }
    let peak_x = best_idx % width;
    let peak_y = best_idx / width;
    let mut shift_x = if peak_x > width / 2 {
        (peak_x as f64) - (width as f64)
    } else {
        peak_x as f64
    };
    let mut shift_y = if peak_y > height / 2 {
        (peak_y as f64) - (height as f64)
    } else {
        peak_y as f64
    };

    // Guizar-Sicairos local matrix-multiply upsampled DFT refinement in a 1.5 px window
    if upsample > 1 {
        let n_up = ((1.5 * (upsample as f64)) as usize).max(3);
        let dft_shift = (n_up / 2) as f64;
        let row_offset = dft_shift - shift_y * (upsample as f64);
        let col_offset = dft_shift - shift_x * (upsample as f64);

        // Signed frequency indices (fftfreq * N)
        let freq_x: Vec<f64> = (0..width)
            .map(|k| {
                if k < width.div_ceil(2) {
                    k as f64
                } else {
                    (k as f64) - (width as f64)
                }
            })
            .collect();
        let freq_y: Vec<f64> = (0..height)
            .map(|k| {
                if k < height.div_ceil(2) {
                    k as f64
                } else {
                    (k as f64) - (height as f64)
                }
            })
            .collect();

        // Kernel matrices:
        // K_y[m, v] = exp(+2pi i * freq_y[v] * (m - row_offset) / (height * upsample))
        // K_x[u, l] = exp(+2pi i * freq_x[u] * (l - col_offset) / (width * upsample))
        let denom_y = (height * upsample) as f64;
        let denom_x = (width * upsample) as f64;

        // First multiply along rows: T[v, l] = sum_u CPS[v, u] * K_x[u, l]
        let mut kx_re = vec![0.0_f64; width * n_up];
        let mut kx_im = vec![0.0_f64; width * n_up];
        for u in 0..width {
            let base_ang = TAU * freq_x[u] / denom_x;
            for l in 0..n_up {
                let ang = base_ang * ((l as f64) - col_offset);
                kx_re[u * n_up + l] = det_cos(ang);
                kx_im[u * n_up + l] = det_sin(ang);
            }
        }

        let mut tmp_re = vec![0.0_f64; height * n_up];
        let mut tmp_im = vec![0.0_f64; height * n_up];
        for v in 0..height {
            for l in 0..n_up {
                let mut sr = 0.0;
                let mut si = 0.0;
                for u in 0..width {
                    let c_re = cps_re[v * width + u];
                    let c_im = cps_im[v * width + u];
                    let e_re = kx_re[u * n_up + l];
                    let e_im = kx_im[u * n_up + l];
                    sr += c_re * e_re - c_im * e_im;
                    si += c_re * e_im + c_im * e_re;
                }
                tmp_re[v * n_up + l] = sr;
                tmp_im[v * n_up + l] = si;
            }
        }

        // Then multiply along columns: Out[m, l] = sum_v K_y[m, v] * T[v, l]
        let mut best_m = 0usize;
        let mut best_l = 0usize;
        let mut best_up_mag = f64::NEG_INFINITY;
        let norm_factor = 1.0 / (n as f64);

        for m in 0..n_up {
            let ym = (m as f64) - row_offset;
            for l in 0..n_up {
                let mut sr = 0.0;
                let mut si = 0.0;
                for v in 0..height {
                    let ang = TAU * freq_y[v] * ym / denom_y;
                    let e_re = det_cos(ang);
                    let e_im = det_sin(ang);
                    let t_re = tmp_re[v * n_up + l];
                    let t_im = tmp_im[v * n_up + l];
                    sr += e_re * t_re - e_im * t_im;
                    si += e_re * t_im + e_im * t_re;
                }
                let mag = det_hypot(sr, si) * norm_factor;
                if mag > best_up_mag {
                    best_up_mag = mag;
                    best_m = m;
                    best_l = l;
                }
            }
        }

        shift_y = ((best_m as f64) - row_offset) / (upsample as f64);
        shift_x = ((best_l as f64) - col_offset) / (upsample as f64);
        best_mag = best_up_mag;
    }

    Ok(PhaseCorrelationResult {
        shift_x,
        shift_y,
        peak_correlation: best_mag,
        upsample_factor: upsample,
    })
}

// ---------------------------------------------------------------------------
// 3. Lawson-Hanson NNLS Spectral Linear Unmixing
// ---------------------------------------------------------------------------

/// Exact Lawson-Hanson active-set Non-Negative Least Squares solver:
/// finds `c >= 0` minimizing `||M * c - y||_2^2`, where `matrix` is row-major `rows x cols`.
pub fn nnls_solve(matrix: &[f64], rows: usize, cols: usize, y: &[f64]) -> EngineResult<Vec<f64>> {
    if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(matrix.len()) || y.len() != rows {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} and y len {}", rows, cols, rows),
            actual: format!("mat {} and y {}", matrix.len(), y.len()),
        });
    }

    let mut x = vec![0.0_f64; cols];
    let mut passive = vec![false; cols];
    let max_outer = cols * 10 + 20;

    for _outer in 0..max_outer {
        // Compute dual gradient w = M^T (y - M x)
        let mut r = vec![0.0_f64; rows];
        for i in 0..rows {
            let mut pred = 0.0;
            for j in 0..cols {
                pred += matrix[i * cols + j] * x[j];
            }
            r[i] = y[i] - pred;
        }
        let mut best_j = None;
        let mut best_w = 1e-12_f64;
        for j in 0..cols {
            if passive[j] {
                continue;
            }
            let mut wj = 0.0;
            for i in 0..rows {
                wj += matrix[i * cols + j] * r[i];
            }
            if wj > best_w {
                best_w = wj;
                best_j = Some(j);
            }
        }
        let Some(t) = best_j else {
            break;
        };
        passive[t] = true;

        // Inner active-set feasibility loop
        for _inner in 0..(cols * 10 + 20) {
            let p_idx: Vec<usize> = (0..cols).filter(|&j| passive[j]).collect();
            let k = p_idx.len();
            if k == 0 {
                break;
            }
            // Normal equations (M_P^T M_P) s_P = M_P^T y
            let mut ata = vec![0.0_f64; k * k];
            let mut aty = vec![0.0_f64; k];
            for a in 0..k {
                let ja = p_idx[a];
                let mut sy = 0.0;
                for i in 0..rows {
                    sy += matrix[i * cols + ja] * y[i];
                }
                aty[a] = sy;
                for b in a..k {
                    let jb = p_idx[b];
                    let mut sab = 0.0;
                    for i in 0..rows {
                        sab += matrix[i * cols + ja] * matrix[i * cols + jb];
                    }
                    ata[a * k + b] = sab;
                    ata[b * k + a] = sab;
                }
            }
            let Some(s_p) = solve_linear_system(&ata, &aty, k) else {
                // Singular subset: add tiny Tikhonov damping and retry
                for d in 0..k {
                    ata[d * k + d] += 1e-12;
                }
                let Some(s_p_reg) = solve_linear_system(&ata, &aty, k) else {
                    passive[t] = false;
                    break;
                };
                if s_p_reg.iter().all(|&v| v > 0.0) {
                    x.fill(0.0);
                    for (idx, &j) in p_idx.iter().enumerate() {
                        x[j] = s_p_reg[idx];
                    }
                    break;
                }
                passive[t] = false;
                break;
            };

            if s_p.iter().all(|&v| v > 0.0) {
                x.fill(0.0);
                for (idx, &j) in p_idx.iter().enumerate() {
                    x[j] = s_p[idx];
                }
                break;
            }

            let mut alpha = f64::INFINITY;
            for (idx, &j) in p_idx.iter().enumerate() {
                if s_p[idx] <= 0.0 {
                    let denom = x[j] - s_p[idx];
                    if denom > 1e-15 {
                        let cand = x[j] / denom;
                        if cand < alpha {
                            alpha = cand;
                        }
                    }
                }
            }
            if !alpha.is_finite() {
                alpha = 0.0;
            }
            for (idx, &j) in p_idx.iter().enumerate() {
                x[j] += alpha * (s_p[idx] - x[j]);
                if x[j] <= 1e-14 {
                    x[j] = 0.0;
                    passive[j] = false;
                }
            }
        }
    }

    for v in &mut x {
        if *v < 0.0 {
            *v = 0.0;
        }
    }
    Ok(x)
}

/// Compute 2-norm condition number $\kappa_2(M) = \sigma_{\max} / \sigma_{\min}$ via symmetric
/// Jacobi eigenvalues of $M^T M$.
fn condition_number_2(matrix: &[f64], rows: usize, cols: usize) -> f64 {
    if cols == 0 || rows < cols {
        return f64::INFINITY;
    }
    let mut a = vec![0.0_f64; cols * cols];
    for r in 0..cols {
        for c in r..cols {
            let mut s = 0.0;
            for i in 0..rows {
                s += matrix[i * cols + r] * matrix[i * cols + c];
            }
            a[r * cols + c] = s;
            a[c * cols + r] = s;
        }
    }
    if cols == 1 {
        return if a[0] > 0.0 { 1.0 } else { f64::INFINITY };
    }
    // Classic cyclic Jacobi symmetric diagonalization
    for _sweep in 0..50 {
        let mut max_off = 0.0_f64;
        for p in 0..cols {
            for q in (p + 1)..cols {
                let apq = a[p * cols + q];
                let abs_apq = det_fabs(apq);
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-15 {
                    continue;
                }
                let app = a[p * cols + p];
                let aqq = a[q * cols + q];
                let theta = 0.5 * det_atan2(2.0 * apq, aqq - app);
                let c = det_cos(theta);
                let s = det_sin(theta);

                for k in 0..cols {
                    if k != p && k != q {
                        let akp = a[k * cols + p];
                        let akq = a[k * cols + q];
                        a[k * cols + p] = c * akp - s * akq;
                        a[p * cols + k] = a[k * cols + p];
                        a[k * cols + q] = s * akp + c * akq;
                        a[q * cols + k] = a[k * cols + q];
                    }
                }
                a[p * cols + p] = c * c * app - 2.0 * s * c * apq + s * s * aqq;
                a[q * cols + q] = s * s * app + 2.0 * s * c * apq + c * c * aqq;
                a[p * cols + q] = 0.0;
                a[q * cols + p] = 0.0;
            }
        }
        if max_off < 1e-13 {
            break;
        }
    }
    let mut min_ev = f64::INFINITY;
    let mut max_ev = 0.0_f64;
    for i in 0..cols {
        let ev = a[i * cols + i].max(0.0);
        if ev < min_ev {
            min_ev = ev;
        }
        if ev > max_ev {
            max_ev = ev;
        }
    }
    if min_ev <= 1e-15 {
        f64::INFINITY
    } else {
        det_sqrt(max_ev / min_ev)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectralUnmixResult {
    pub unmixed_channels: Vec<Vec<f64>>,
    pub condition_number: f64,
    pub conditioning_warning: Option<String>,
}

/// Per-pixel Lawson-Hanson NNLS spectral unmixing across `M` observed channels into `K <= M`
/// fluorophore abundances, with matrix conditioning audit ($\kappa_2 > 15$ warning, $> 30$ severe).
pub fn spectral_unmix_nnls(
    channels: &[&[f64]],
    mixing_matrix: &[f64],
    num_fluorophores: usize,
    channel_weights: Option<&[f64]>,
) -> EngineResult<SpectralUnmixResult> {
    let m = channels.len();
    let k = num_fluorophores;
    if m == 0 || k == 0 || k > m {
        return Err(EngineError::InvalidInput(
            "require 1 <= num_fluorophores <= num_channels".into(),
        ));
    }
    let n_pix = channels[0].len();
    if channels.iter().any(|c| c.len() != n_pix) {
        return Err(EngineError::DimensionMismatch {
            expected: n_pix.to_string(),
            actual: "mismatched channel lengths".into(),
        });
    }
    if m.checked_mul(k) != Some(mixing_matrix.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", m, k),
            actual: mixing_matrix.len().to_string(),
        });
    }

    // Apply optional diagonal weights W^{1/2}
    let mut w_sqrt = vec![1.0_f64; m];
    if let Some(w) = channel_weights {
        if w.len() != m {
            return Err(EngineError::DimensionMismatch {
                expected: m.to_string(),
                actual: w.len().to_string(),
            });
        }
        for i in 0..m {
            w_sqrt[i] = det_sqrt(w[i].max(0.0));
        }
    }
    let mut mat_w = vec![0.0_f64; m * k];
    for i in 0..m {
        for j in 0..k {
            mat_w[i * k + j] = mixing_matrix[i * k + j] * w_sqrt[i];
        }
    }

    let cond = condition_number_2(mixing_matrix, m, k);
    let warning = if !cond.is_finite() || cond > 30.0 {
        Some(format!(
            "Severe spectral collinearity: condition number kappa = {:.2} (> 30); expect high unmixing noise amplification.",
            cond
        ))
    } else if cond > 15.0 {
        Some(format!(
            "Moderate spectral overlap: condition number kappa = {:.2} (> 15).",
            cond
        ))
    } else {
        None
    };

    let mut out = vec![vec![0.0_f64; n_pix]; k];
    let mut y_pix = vec![0.0_f64; m];
    for p in 0..n_pix {
        for i in 0..m {
            y_pix[i] = channels[i][p] * w_sqrt[i];
        }
        let c = nnls_solve(&mat_w, m, k, &y_pix)?;
        for j in 0..k {
            out[j][p] = c[j];
        }
    }

    Ok(SpectralUnmixResult {
        unmixed_channels: out,
        condition_number: cond,
        conditioning_warning: warning,
    })
}

// ---------------------------------------------------------------------------
// 4. LoG / DoG Puncta Detection + 2D Subpixel Gaussian Fitting
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Punctum {
    pub x: f64,
    pub y: f64,
    pub sigma: f64,
    pub radius_px: f64,
    pub amplitude: f64,
    pub background: f64,
    pub integrated_flux: f64,
    pub snr: f64,
    pub r_squared: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PunctaDetectParams {
    pub sigma_min: f64,
    pub sigma_max: f64,
    pub num_scales: usize,
    pub min_snr: f64,
    pub nms_radius_px: usize,
}

impl Default for PunctaDetectParams {
    fn default() -> Self {
        Self {
            sigma_min: 1.0,
            sigma_max: 4.0,
            num_scales: 6,
            min_snr: 3.5,
            nms_radius_px: 3,
        }
    }
}

fn convolve_separable_2d(
    img: &[f64],
    width: usize,
    height: usize,
    kx: &[f64],
    ky: &[f64],
) -> Vec<f64> {
    let rx = kx.len() / 2;
    let ry = ky.len() / 2;
    let mut tmp = vec![0.0_f64; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut s = 0.0;
            for (i, &w) in kx.iter().enumerate() {
                let xx =
                    (x as isize + i as isize - rx as isize).clamp(0, (width - 1) as isize) as usize;
                s += img[row + xx] * w;
            }
            tmp[row + x] = s;
        }
    }
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut s = 0.0;
            for (i, &w) in ky.iter().enumerate() {
                let yy = (y as isize + i as isize - ry as isize).clamp(0, (height - 1) as isize)
                    as usize;
                s += tmp[yy * width + x] * w;
            }
            out[y * width + x] = s;
        }
    }
    out
}

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut sum = 0.0;
    for (i, slot) in k.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) / (2.0 * sigma * sigma));
        *slot = w;
        sum += w;
    }
    for w in &mut k {
        *w /= sum;
    }
    k
}

fn gaussian_d2_kernel_1d(sigma: f64) -> Vec<f64> {
    let r = (det_ceil(3.0 * sigma) as usize).max(1);
    let s2 = sigma * sigma;
    let mut g = vec![0.0_f64; 2 * r + 1];
    let mut gsum = 0.0;
    for (i, slot) in g.iter_mut().enumerate() {
        let d = (i as isize - r as isize) as f64;
        let w = det_exp(-(d * d) / (2.0 * s2));
        *slot = w;
        gsum += w;
    }
    let mut k = vec![0.0_f64; 2 * r + 1];
    let mut mean_k = 0.0;
    for i in 0..k.len() {
        let d = (i as isize - r as isize) as f64;
        k[i] = ((d * d - s2) / (s2 * s2)) * (g[i] / gsum);
        mean_k += k[i];
    }
    mean_k /= k.len() as f64;
    for v in &mut k {
        *v -= mean_k;
    }
    k
}

/// Fit an isotropic 2D Gaussian + flat background `B + A * exp(-((x-x0)^2 + (y-y0)^2)/(2*sigma^2))`
/// inside a local patch around `(init_x, init_y)` via damped Levenberg-Marquardt.
#[allow(clippy::too_many_arguments)]
pub fn fit_gaussian_2d(
    image: &[f64],
    width: usize,
    height: usize,
    init_x: f64,
    init_y: f64,
    init_sigma: f64,
    sigma_min: f64,
    sigma_max: f64,
) -> Option<Punctum> {
    if width == 0
        || height == 0
        || width.checked_mul(height) != Some(image.len())
        || !init_x.is_finite()
        || !init_y.is_finite()
        || !init_sigma.is_finite()
        || !sigma_min.is_finite()
        || !sigma_max.is_finite()
        || init_sigma <= 0.0
        || sigma_min <= 0.0
        || sigma_min > sigma_max
    {
        return None;
    }
    let r_fit = (det_ceil(3.0 * init_sigma) as usize).clamp(3, 16) as isize;
    let cx = det_round(init_x) as isize;
    let cy = det_round(init_y) as isize;
    let w_max = (width - 1) as isize;
    let h_max = (height - 1) as isize;
    let x_lo_i = cx.saturating_sub(r_fit);
    let x_hi_i = cx.saturating_add(r_fit);
    let y_lo_i = cy.saturating_sub(r_fit);
    let y_hi_i = cy.saturating_add(r_fit);
    if x_hi_i < 0 || x_lo_i > w_max || y_hi_i < 0 || y_lo_i > h_max {
        return None;
    }
    let x0 = x_lo_i.clamp(0, w_max) as usize;
    let x1 = x_hi_i.clamp(0, w_max) as usize;
    let y0 = y_lo_i.clamp(0, h_max) as usize;
    let y1 = y_hi_i.clamp(0, h_max) as usize;

    let mut pts = Vec::new();
    let mut ring_vals = Vec::new();
    let mut max_v = f64::NEG_INFINITY;
    for y in y0..=y1 {
        for x in x0..=x1 {
            let v = image[y * width + x];
            pts.push((x as f64, y as f64, v));
            if v > max_v {
                max_v = v;
            }
            let d = det_hypot((x as f64) - init_x, (y as f64) - init_y);
            if d >= 2.2 * init_sigma || x == x0 || x == x1 || y == y0 || y == y1 {
                ring_vals.push(v);
            }
        }
    }
    if pts.len() < 9 {
        return None;
    }

    let bg_init = median_f64(&ring_vals).unwrap_or(0.0);
    let bg_noise = mad_sigma_f64(&ring_vals).unwrap_or(1.0).max(1e-6);

    // Parameters: [B, A, x0, y0, sigma]
    let mut p = [
        bg_init,
        (max_v - bg_init).max(1e-3),
        init_x,
        init_y,
        init_sigma.clamp(sigma_min, sigma_max),
    ];

    let eval_rss = |par: &[f64; 5]| -> f64 {
        let mut rss = 0.0;
        let inv2s2 = 0.5 / (par[4] * par[4]);
        for &(x, y, v) in &pts {
            let dx = x - par[2];
            let dy = y - par[3];
            let pred = par[0] + par[1] * det_exp(-(dx * dx + dy * dy) * inv2s2);
            let e = pred - v;
            rss += e * e;
        }
        rss
    };

    let mut cur_rss = eval_rss(&p);
    let mut lambda = 1e-2_f64;

    for _iter in 0..30 {
        let mut jtj = [0.0_f64; 25];
        let mut jtr = [0.0_f64; 5];
        let inv_s = 1.0 / p[4];
        let inv_s2 = inv_s * inv_s;

        for &(x, y, v) in &pts {
            let dx = x - p[2];
            let dy = y - p[3];
            let r2 = dx * dx + dy * dy;
            let g = det_exp(-0.5 * r2 * inv_s2);
            let res = (p[0] + p[1] * g) - v;
            let j = [
                1.0,
                g,
                p[1] * g * dx * inv_s2,
                p[1] * g * dy * inv_s2,
                p[1] * g * r2 * inv_s2 * inv_s,
            ];
            for r in 0..5 {
                jtr[r] -= j[r] * res;
                for c in r..5 {
                    jtj[r * 5 + c] += j[r] * j[c];
                }
            }
        }
        for r in 0..5 {
            for c in 0..r {
                jtj[r * 5 + c] = jtj[c * 5 + r];
            }
            let d = jtj[r * 5 + r];
            jtj[r * 5 + r] = d + lambda * d.max(1e-6);
        }

        let Some(delta) = solve_linear_system(&jtj, &jtr, 5) else {
            lambda *= 10.0;
            continue;
        };

        let cand = [
            p[0] + delta[0],
            (p[1] + delta[1]).max(1e-6),
            (p[2] + delta[2]).clamp(init_x - 1.5, init_x + 1.5),
            (p[3] + delta[3]).clamp(init_y - 1.5, init_y + 1.5),
            (p[4] + delta[4]).clamp(sigma_min, sigma_max),
        ];
        let cand_rss = eval_rss(&cand);
        if cand_rss < cur_rss {
            let rel = (cur_rss - cand_rss) / cur_rss.max(1e-12);
            p = cand;
            cur_rss = cand_rss;
            lambda = (lambda * 0.3).max(1e-7);
            if rel < 1e-8 {
                break;
            }
        } else {
            lambda = (lambda * 5.0).min(1e8);
        }
    }

    let mean_v = pts.iter().map(|t| t.2).sum::<f64>() / (pts.len() as f64);
    let tss: f64 = pts.iter().map(|t| (t.2 - mean_v).powi(2)).sum();
    let r2 = if tss > 1e-12 {
        (1.0 - cur_rss / tss).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let snr = p[1] / bg_noise;

    Some(Punctum {
        x: p[2],
        y: p[3],
        sigma: p[4],
        radius_px: p[4] * det_sqrt(2.0),
        amplitude: p[1],
        background: p[0],
        integrated_flux: TAU * p[1] * p[4] * p[4],
        snr,
        r_squared: r2,
    })
}

fn detect_puncta_impl(
    image: &[f64],
    width: usize,
    height: usize,
    params: &PunctaDetectParams,
    use_dog: bool,
) -> EngineResult<Vec<Punctum>> {
    if width < 5 || height < 5 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if !params.sigma_min.is_finite()
        || !params.sigma_max.is_finite()
        || !params.min_snr.is_finite()
        || params.sigma_min <= 0.0
        || params.sigma_min > params.sigma_max
        || params.sigma_max > 128.0
        || params.min_snr < 0.0
    {
        return Err(EngineError::InvalidInput(
            "invalid PunctaDetectParams: require finite 0 < sigma_min <= sigma_max <= 128.0 and min_snr >= 0".into(),
        ));
    }
    let n_scales = params.num_scales.clamp(1, 16);
    let s_min = params.sigma_min.max(0.5);
    let s_max = params.sigma_max.max(s_min);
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
    for &sigma in &sigmas {
        let resp = if use_dog {
            let k1 = gaussian_kernel_1d(sigma);
            let k2 = gaussian_kernel_1d(sigma * 1.6);
            let g1 = convolve_separable_2d(image, width, height, &k1, &k1);
            let g2 = convolve_separable_2d(image, width, height, &k2, &k2);
            g1.into_iter().zip(g2).map(|(a, b)| a - b).collect()
        } else {
            let kg = gaussian_kernel_1d(sigma);
            let kd2 = gaussian_d2_kernel_1d(sigma);
            let dxx = convolve_separable_2d(image, width, height, &kd2, &kg);
            let dyy = convolve_separable_2d(image, width, height, &kg, &kd2);
            let s2 = sigma * sigma;
            dxx.into_iter()
                .zip(dyy)
                .map(|(xx, yy)| -s2 * (xx + yy))
                .collect()
        };
        responses.push(resp);
    }

    // Estimate global response noise scale for candidate pre-filtering
    let bg_noise = mad_sigma_f64(image).unwrap_or(1.0).max(1e-6);
    let min_resp = if use_dog {
        0.15 * params.min_snr * bg_noise
    } else {
        0.25 * params.min_snr * bg_noise
    };

    let r_nms = params.nms_radius_px.clamp(1, 16) as isize;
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

    // Sort strongest first and suppress spatially overlapping detections
    cands.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
    });
    let mut puncta: Vec<Punctum> = Vec::new();
    for (_, x, y, sigma) in cands {
        let xf = x as f64;
        let yf = y as f64;
        if puncta
            .iter()
            .any(|p| det_hypot(p.x - xf, p.y - yf) < (params.nms_radius_px as f64).max(1.5 * sigma))
        {
            continue;
        }
        if let Some(fit) = fit_gaussian_2d(
            image,
            width,
            height,
            xf,
            yf,
            sigma,
            s_min * 0.5,
            s_max * 1.5,
        ) {
            if fit.snr >= params.min_snr {
                puncta.push(fit);
            }
        }
    }

    puncta.sort_by(|a, b| a.y.total_cmp(&b.y).then_with(|| a.x.total_cmp(&b.x)));
    Ok(puncta)
}

/// Scale-normalized Laplacian of Gaussian (LoG) puncta detection + 2D subpixel Gaussian fit.
pub fn detect_puncta_log(
    image: &[f64],
    width: usize,
    height: usize,
    params: &PunctaDetectParams,
) -> EngineResult<Vec<Punctum>> {
    detect_puncta_impl(image, width, height, params, false)
}

/// Difference of Gaussians (DoG) puncta detection + 2D subpixel Gaussian fit.
pub fn detect_puncta_dog(
    image: &[f64],
    width: usize,
    height: usize,
    params: &PunctaDetectParams,
) -> EngineResult<Vec<Punctum>> {
    detect_puncta_impl(image, width, height, params, true)
}

fn filter_puncta_by_roi(
    puncta: Vec<Punctum>,
    width: usize,
    height: usize,
    roi_mask: Option<&[bool]>,
) -> EngineResult<Vec<Punctum>> {
    let Some(mask) = roi_mask else {
        return Ok(puncta);
    };
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: mask.len().to_string(),
        });
    };
    if mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: mask.len().to_string(),
        });
    }
    Ok(puncta
        .into_iter()
        .filter(|p| {
            let x = (det_round(p.x) as isize).clamp(0, (width - 1) as isize) as usize;
            let y = (det_round(p.y) as isize).clamp(0, (height - 1) as isize) as usize;
            mask[y * width + x]
        })
        .collect())
}

/// LoG puncta detection restricted to an optional ROI mask.
pub fn detect_puncta_log_in_roi(
    image: &[f64],
    width: usize,
    height: usize,
    roi_mask: Option<&[bool]>,
    params: &PunctaDetectParams,
) -> EngineResult<Vec<Punctum>> {
    let all = detect_puncta_impl(image, width, height, params, false)?;
    filter_puncta_by_roi(all, width, height, roi_mask)
}

/// DoG puncta detection restricted to an optional ROI mask.
pub fn detect_puncta_dog_in_roi(
    image: &[f64],
    width: usize,
    height: usize,
    roi_mask: Option<&[bool]>,
    params: &PunctaDetectParams,
) -> EngineResult<Vec<Punctum>> {
    let all = detect_puncta_impl(image, width, height, params, true)?;
    filter_puncta_by_roi(all, width, height, roi_mask)
}

// ---------------------------------------------------------------------------
// 5. Full Quantitative Colocalization Suite
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColocalizationParams {
    /// Manual channel thresholds `(T_a, T_b)` for Manders; if `None`, Costes auto-thresholds are used.
    pub manual_thresholds: Option<(f64, f64)>,
    /// PSF block width in pixels (`>= 2`); if `None`, auto-estimated from channel B autocorrelation.
    pub psf_block_size_px: Option<usize>,
    /// Number of Costes PSF-block randomization permutations (`default = 200`).
    pub n_permutations: usize,
    /// Deterministic `ChaCha8Rng` seed.
    pub seed: u64,
}

impl Default for ColocalizationParams {
    fn default() -> Self {
        Self {
            manual_thresholds: None,
            psf_block_size_px: None,
            n_permutations: 200,
            seed: 42,
        }
    }
}

fn default_coloc_true() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ColocalizationResult {
    pub roi_pixel_count: usize,
    pub pearson_r: f64,
    pub manders_m1_unthresholded: f64,
    pub manders_m2_unthresholded: f64,
    /// Thresholded Manders (Fiji Coloc2 convention: numerator gated by other channel > T).
    pub manders_tm1: f64,
    pub manders_tm2: f64,
    /// Strict dual-thresholded Manders (numerator `A>Ta && B>Tb`, denominator `A>Ta`).
    pub manders_tm1_strict: f64,
    pub manders_tm2_strict: f64,
    pub costes_status: String,
    /// `true` when Costes thresholds converged (or manual thresholds were supplied);
    /// `false` when Costes failed (e.g. `no_positive_correlation`) so `manders_tm1/tm2` are invalidated.
    #[serde(default = "default_coloc_true")]
    pub costes_thresholds_valid: bool,
    pub costes_slope_a: f64,
    pub costes_intercept_b: f64,
    pub costes_threshold_a: f64,
    pub costes_threshold_b: f64,
    pub costes_psf_block_size_px: usize,
    pub costes_p_value: f64,
    pub costes_z_score: f64,
    pub costes_null_mean_r: f64,
    pub costes_null_std_r: f64,
    pub li_icq: f64,
    pub unmasked_background_warning: bool,
}

/// Estimate PSF autocorrelation FWHM block width strictly over finite in-ROI pixels
/// (strictly `>= 2` px, never reading outside-ROI NaNs or returning `1`).
fn estimate_psf_block_size(
    img: &[f64],
    width: usize,
    height: usize,
    roi_mask: Option<&[bool]>,
    mean_b: f64,
    var_b: f64,
    m_roi: usize,
) -> usize {
    if m_roi < 4 || var_b < 1e-12 || !var_b.is_finite() {
        return 3;
    }
    let var_mean = var_b / (m_roi as f64);
    let max_lag = 8usize.min(width / 4).min(height / 4);
    if max_lag == 0 {
        return 2;
    }
    if let Some(mask) = roi_mask {
        for lag in 1..=max_lag {
            let mut num = 0.0_f64;
            let mut cnt = 0usize;
            for y in 0..height {
                let row = y * width;
                for x in 0..(width - lag) {
                    let i0 = row + x;
                    let i1 = i0 + lag;
                    if mask[i0] && mask[i1] {
                        let v0 = img[i0];
                        let v1 = img[i1];
                        if v0.is_finite() && v1.is_finite() {
                            num += (v0 - mean_b) * (v1 - mean_b);
                            cnt += 1;
                        }
                    }
                }
            }
            let acf = if cnt > 0 {
                (num / (cnt as f64)) / var_mean
            } else {
                0.0
            };
            if acf <= 0.5 {
                return (2 * lag).clamp(2, 16);
            }
        }
    } else {
        let y_step = if width.saturating_mul(height) > 524_288 {
            (height / 512).max(1)
        } else {
            1
        };
        for lag in 1..=max_lag {
            let mut num = 0.0_f64;
            let mut cnt = 0usize;
            for y in (0..height).step_by(y_step) {
                let row = y * width;
                let s0 = &img[row..row + width - lag];
                let s1 = &img[row + lag..row + width];
                for k in 0..s0.len() {
                    num += (s0[k] - mean_b) * (s1[k] - mean_b);
                }
                cnt += s0.len();
            }
            let acf = if cnt > 0 {
                (num / (cnt as f64)) / var_mean
            } else {
                0.0
            };
            if acf <= 0.5 {
                return (2 * lag).clamp(2, 16);
            }
        }
    }
    (2 * max_lag).clamp(2, 16)
}

#[derive(Clone, Copy, Default)]
struct CostesBucket {
    cnt: u64,
    sa: f64,
    sb: f64,
    saa: f64,
    sbb: f64,
    sab: f64,
}

impl CostesBucket {
    #[inline]
    fn add_pair(&mut self, da: f64, db: f64) {
        self.cnt += 1;
        self.sa += da;
        self.sb += db;
        self.saa += da * da;
        self.sbb += db * db;
        self.sab += da * db;
    }

    #[inline]
    fn add_bucket(&mut self, other: &Self) {
        self.cnt += other.cnt;
        self.sa += other.sa;
        self.sb += other.sb;
        self.saa += other.saa;
        self.sbb += other.sbb;
        self.sab += other.sab;
    }

    #[inline]
    fn pearson_r(&self) -> f64 {
        if self.cnt < 3 {
            return -1.0;
        }
        let nf = self.cnt as f64;
        let va = (self.saa - (self.sa * self.sa) / nf).max(0.0);
        let vb = (self.sbb - (self.sb * self.sb) / nf).max(0.0);
        let cov = self.sab - (self.sa * self.sb) / nf;
        let denom = det_sqrt(va * vb);
        if denom < 1e-15 {
            0.0
        } else {
            (cov / denom).clamp(-1.0, 1.0)
        }
    }
}

/// Fast deterministic Costes threshold bisection over `[lo0, hi0]` using exact power-of-two
/// radix bucketing on `k_i = min(a_i, (b_i - intercept_b) / slope_a)`:
/// Because `{a_i <= T || b_i <= slope * T + intercept} == {k_i <= T}` for `slope > 0`,
/// each 1024-bin (`2^10`) pass resolves 10 exact bisection steps in O(1) prefix lookups,
/// cutting 32 full-image scans down to ~2 linear passes on multi-megapixel slides.
#[allow(clippy::too_many_arguments)]
fn costes_bisect_fast(
    a_roi: &[f64],
    b_roi: &[f64],
    mean_a: f64,
    mean_b: f64,
    slope_a: f64,
    intercept_b: f64,
    lo0: f64,
    hi0: f64,
) -> (f64, f64) {
    const BINS: usize = 1024;
    let m_roi = a_roi.len();
    let inv_slope = 1.0 / slope_a;

    // Small-ROI fast path: direct single-pass evaluation without bucket overhead.
    if m_roi <= 8192 {
        let eval = |cand_ta: f64| -> f64 {
            let cand_tb = slope_a * cand_ta + intercept_b;
            let mut acc = CostesBucket::default();
            for i in 0..m_roi {
                if a_roi[i] <= cand_ta || b_roi[i] <= cand_tb {
                    acc.add_pair(a_roi[i] - mean_a, b_roi[i] - mean_b);
                }
            }
            acc.pearson_r()
        };
        let mut lo = lo0;
        let mut hi = hi0;
        for _ in 0..32 {
            let mid = 0.5 * (lo + hi);
            if eval(mid) <= 0.0 {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        return (lo, eval(lo));
    }

    let mut cur_lo = lo0;
    let mut cur_hi = hi0;
    let mut base = CostesBucket::default();
    let mut steps_done = 0usize;
    let mut buckets = vec![CostesBucket::default(); BINS + 1];

    // Stage 1: 1024-bin exact prefix-sum pass resolves the first 10 bisection steps.
    let span1 = cur_hi - cur_lo;
    if span1 > 0.0 && span1.is_finite() {
        let inv_span = (BINS as f64) / span1;
        for i in 0..m_roi {
            let a = a_roi[i];
            let b = b_roi[i];
            let k = a.min((b - intercept_b) * inv_slope);
            if k <= cur_lo {
                buckets[0].add_pair(a - mean_a, b - mean_b);
            } else if k <= cur_hi {
                let raw = det_ceil((k - cur_lo) * inv_span) as usize;
                let bi = raw.clamp(1, BINS);
                buckets[bi].add_pair(a - mean_a, b - mean_b);
            }
        }
        let mut prefix = vec![CostesBucket::default(); BINS + 1];
        prefix[0] = buckets[0];
        for j in 1..=BINS {
            let mut acc = prefix[j - 1];
            acc.add_bucket(&buckets[j]);
            prefix[j] = acc;
        }
        let mut lo_b = 0usize;
        let mut hi_b = BINS;
        for _ in 0..10 {
            let mid_b = (lo_b + hi_b) / 2;
            if prefix[mid_b].pearson_r() <= 0.0 {
                lo_b = mid_b;
            } else {
                hi_b = mid_b;
            }
        }
        let step1 = span1 / (BINS as f64);
        cur_lo = lo0 + (lo_b as f64) * step1;
        cur_hi = lo0 + (hi_b as f64) * step1;
        base = prefix[lo_b];
        steps_done = 10;

        let active_cnt = buckets[hi_b].cnt;
        if active_cnt == 0 {
            let r_base = base.pearson_r();
            let mut lo = cur_lo;
            let mut hi = cur_hi;
            for _ in steps_done..32 {
                let mid = 0.5 * (lo + hi);
                if r_base <= 0.0 {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return (lo, r_base);
        }

        // Stage 2: if active bin is still large (> 8192 pixels), do a second 1024-bin zoom pass.
        if active_cnt > 8192 {
            let span2 = cur_hi - cur_lo;
            if span2 > 0.0 && span2.is_finite() {
                buckets.fill(CostesBucket::default());
                let inv_span2 = (BINS as f64) / span2;
                for i in 0..m_roi {
                    let a = a_roi[i];
                    let b = b_roi[i];
                    let k = a.min((b - intercept_b) * inv_slope);
                    if k > cur_lo && k <= cur_hi {
                        let raw = det_ceil((k - cur_lo) * inv_span2) as usize;
                        let bi = raw.clamp(1, BINS);
                        buckets[bi].add_pair(a - mean_a, b - mean_b);
                    }
                }
                prefix[0] = base;
                for j in 1..=BINS {
                    let mut acc = prefix[j - 1];
                    acc.add_bucket(&buckets[j]);
                    prefix[j] = acc;
                }
                let mut lo_b2 = 0usize;
                let mut hi_b2 = BINS;
                for _ in 0..10 {
                    let mid_b = (lo_b2 + hi_b2) / 2;
                    if prefix[mid_b].pearson_r() <= 0.0 {
                        lo_b2 = mid_b;
                    } else {
                        hi_b2 = mid_b;
                    }
                }
                let step2 = span2 / (BINS as f64);
                let new_lo = cur_lo + (lo_b2 as f64) * step2;
                let new_hi = cur_lo + (hi_b2 as f64) * step2;
                cur_lo = new_lo;
                cur_hi = new_hi;
                base = prefix[lo_b2];
                steps_done = 20;
            }
        }
    }

    // Final stage: collect only the pixels in `(cur_lo, cur_hi]` and finish remaining bisection steps.
    let mut rem_pts: Vec<(f64, f64, f64)> = Vec::new();
    for i in 0..m_roi {
        let a = a_roi[i];
        let b = b_roi[i];
        let k = a.min((b - intercept_b) * inv_slope);
        if k > cur_lo && k <= cur_hi {
            rem_pts.push((k, a - mean_a, b - mean_b));
        }
    }
    let mut lo = cur_lo;
    let mut hi = cur_hi;
    let eval_rem = |cand: f64| -> f64 {
        let mut acc = base;
        for &(k, da, db) in &rem_pts {
            if k <= cand {
                acc.add_pair(da, db);
            }
        }
        acc.pearson_r()
    };
    for _ in steps_done..32 {
        let mid = 0.5 * (lo + hi);
        if eval_rem(mid) <= 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (lo, eval_rem(lo))
}

/// Bit-exact O(N) median on finite values (permutes `buf` in-place).
fn median_in_place_f64(buf: &mut [f64]) -> f64 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n % 2 == 1 {
        let (_, mid, _) = buf.select_nth_unstable_by(n / 2, f64::total_cmp);
        *mid
    } else {
        let half = n / 2;
        let (left, hi_ref, _) = buf.select_nth_unstable_by(half, f64::total_cmp);
        let hi_v = *hi_ref;
        let mut lo_v = left[0];
        for &x in &left[1..] {
            if x.total_cmp(&lo_v) == Ordering::Greater {
                lo_v = x;
            }
        }
        0.5 * (lo_v + hi_v)
    }
}

/// Deterministic 4-lane unrolled `f32` dot product (identical reduction tree on native & WASM).
#[inline]
fn dot_f32_4lane(a: &[f32], b: &[f32]) -> f64 {
    let len = a.len().min(b.len());
    let mut s0 = 0.0_f32;
    let mut s1 = 0.0_f32;
    let mut s2 = 0.0_f32;
    let mut s3 = 0.0_f32;
    let mut k = 0usize;
    let end4 = len & !3usize;
    while k < end4 {
        s0 += a[k] * b[k];
        s1 += a[k + 1] * b[k + 1];
        s2 += a[k + 2] * b[k + 2];
        s3 += a[k + 3] * b[k + 3];
        k += 4;
    }
    let mut rem = 0.0_f32;
    while k < len {
        rem += a[k] * b[k];
        k += 1;
    }
    ((s0 + s1) as f64) + ((s2 + s3) as f64) + (rem as f64)
}

/// Full quantitative colocalization suite over an optional ROI mask:
/// Pearson $r$, Manders $M_1/M_2$ & $tM_1/tM_2$, Costes orthogonal auto-threshold +
/// seeded PSF-block randomization $p$-value, and Li's ICQ.
pub fn compute_colocalization(
    channel_a: &[f64],
    channel_b: &[f64],
    width: usize,
    height: usize,
    roi_mask: Option<&[bool]>,
    params: &ColocalizationParams,
) -> EngineResult<ColocalizationResult> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: format!("{}/{}", channel_a.len(), channel_b.len()),
        });
    };
    if width == 0 || height == 0 || channel_a.len() != n || channel_b.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: format!("{}/{}", channel_a.len(), channel_b.len()),
        });
    }
    if let Some(m) = roi_mask {
        if m.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: m.len().to_string(),
            });
        }
    }

    let mut a_roi_owned = Vec::new();
    let mut b_roi_owned = Vec::new();
    let mut roi_indices = Vec::new();
    if let Some(m) = roi_mask {
        for i in 0..n {
            if m[i] {
                if !channel_a[i].is_finite() || !channel_b[i].is_finite() {
                    return Err(EngineError::NumericalError(
                        "compute_colocalization requires finite channel intensities within ROI"
                            .into(),
                    ));
                }
                a_roi_owned.push(channel_a[i]);
                b_roi_owned.push(channel_b[i]);
                roi_indices.push(i);
            }
        }
    } else {
        for i in 0..n {
            if !channel_a[i].is_finite() || !channel_b[i].is_finite() {
                return Err(EngineError::NumericalError(
                    "compute_colocalization requires finite channel intensities within ROI".into(),
                ));
            }
        }
    }
    let a_roi: &[f64] = if roi_mask.is_some() {
        &a_roi_owned
    } else {
        channel_a
    };
    let b_roi: &[f64] = if roi_mask.is_some() {
        &b_roi_owned
    } else {
        channel_b
    };
    let m_roi = a_roi.len();
    if m_roi < 4 {
        return Err(EngineError::EmptyData(
            "ROI must contain at least 4 pixels for colocalization".into(),
        ));
    }

    // Background domination warning when unmasked (O(N) exact median & MAD via quickselect;
    // deterministic uniform spatial stride on multi-megapixel slides > 524K px).
    let unmasked_background_warning = if roi_mask.is_none() {
        let step = if m_roi > 524_288 {
            (m_roi / 262_144).max(1)
        } else {
            1
        };
        let mut scratch: Vec<f64> = if step == 1 {
            a_roi.to_vec()
        } else {
            a_roi.iter().step_by(step).copied().collect()
        };
        let med_a = median_in_place_f64(&mut scratch);
        for v in &mut scratch {
            *v = det_fabs(*v - med_a);
        }
        let sig_a = 1.4826 * median_in_place_f64(&mut scratch);
        let cutoff = med_a + 2.0 * sig_a;
        let (bg_cnt, denom_cnt) = if step == 1 {
            (a_roi.iter().filter(|&&v| v <= cutoff).count(), m_roi)
        } else {
            let mut c = 0usize;
            let mut t = 0usize;
            for &v in a_roi.iter().step_by(step) {
                t += 1;
                if v <= cutoff {
                    c += 1;
                }
            }
            (c, t)
        };
        (bg_cnt as f64) / (denom_cnt.max(1) as f64) > 0.60
    } else {
        false
    };

    // Means, variances, covariance (compensated two-pass)
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    for i in 0..m_roi {
        sa.add(a_roi[i]);
        sb.add(b_roi[i]);
    }
    let mean_a = sa.total() / (m_roi as f64);
    let mean_b = sb.total() / (m_roi as f64);

    let mut s_aa = NeumaierSum::new();
    let mut s_bb = NeumaierSum::new();
    let mut s_ab = NeumaierSum::new();
    let mut pdm_pos: usize = 0;
    let mut pdm_nonzero: usize = 0;
    for i in 0..m_roi {
        let da = a_roi[i] - mean_a;
        let db = b_roi[i] - mean_b;
        s_aa.add(da * da);
        s_bb.add(db * db);
        s_ab.add(da * db);
        let pdm = da * db;
        if pdm != 0.0 {
            pdm_nonzero += 1;
            if pdm > 0.0 {
                pdm_pos += 1;
            }
        }
    }
    let var_a = s_aa.total();
    let var_b = s_bb.total();
    let cov_ab = s_ab.total();
    let pearson_r = if var_a * var_b > 1e-18 {
        (cov_ab / det_sqrt(var_a * var_b)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let li_icq = if pdm_nonzero > 0 {
        (pdm_pos as f64) / (pdm_nonzero as f64) - 0.5
    } else {
        0.0
    };

    // Costes Orthogonal (Total Least Squares) regression & automatic threshold bisection
    let mut costes_status = "ok".to_string();
    let mut slope_a = 0.0_f64;
    let mut intercept_b = 0.0_f64;
    let mut t_a = 0.0_f64;
    let mut t_b = 0.0_f64;

    if cov_ab <= 1e-15 || pearson_r <= 0.0 {
        costes_status = "no_positive_correlation".into();
    } else {
        let diff = var_b - var_a;
        let disc = det_sqrt(diff * diff + 4.0 * cov_ab * cov_ab);
        slope_a = if diff >= 0.0 {
            (diff + disc) / (2.0 * cov_ab)
        } else {
            (2.0 * cov_ab) / (-diff + disc)
        };
        intercept_b = mean_b - slope_a * mean_a;
        if slope_a <= 0.0 || !slope_a.is_finite() {
            costes_status = "no_positive_correlation".into();
        } else {
            let mut min_a = f64::INFINITY;
            let mut max_a = f64::NEG_INFINITY;
            let mut min_b = f64::INFINITY;
            let mut max_b = f64::NEG_INFINITY;
            for i in 0..m_roi {
                let va = a_roi[i];
                let vb = b_roi[i];
                if va < min_a {
                    min_a = va;
                }
                if va > max_a {
                    max_a = va;
                }
                if vb < min_b {
                    min_b = vb;
                }
                if vb > max_b {
                    max_b = vb;
                }
            }
            // Restrict Costes line search to the geometrically valid intersection with
            // [min_a, max_a] x [min_b, max_b] so a steep negative intercept cannot drive
            // Tb below min_b and produce bogus tM1 = 1.0000 on weakly correlated channels.
            let ta_at_min_b = (min_b - intercept_b) / slope_a;
            let ta_at_max_b = (max_b - intercept_b) / slope_a;
            let valid_lo = min_a.max(ta_at_min_b);
            let valid_hi = max_a.min(ta_at_max_b);
            if !valid_lo.is_finite() || !valid_hi.is_finite() || valid_lo >= valid_hi {
                costes_status = "threshold_below_min".into();
            } else {
                let (lo, r_at_lo) = costes_bisect_fast(
                    a_roi,
                    b_roi,
                    mean_a,
                    mean_b,
                    slope_a,
                    intercept_b,
                    valid_lo,
                    valid_hi,
                );
                let raw_tb = slope_a * lo + intercept_b;
                let span_b = (max_b - min_b).max(1e-12);
                let b_le_min = b_roi.iter().filter(|&&v| v <= min_b).count();
                // Guard negative-intercept collapse (Tb <= min_b):
                // - If raw_tb <= min_b on a positive-offset channel (min_b > 0) AND r_below did
                //   not converge <= 0 (or zero pixels sit at/below raw_tb), invalidate Costes.
                // - Preserve exact zero-background colocalization (e.g. A == B with min_b == 0
                //   and substantial zero background).
                let tb_collapsed = (raw_tb < min_b - 1e-9 * span_b)
                    || (raw_tb <= min_b + 1e-9 * span_b
                        && (min_b > 0.0 || b_le_min < 3)
                        && (r_at_lo > 1e-6 || b_le_min < 3));
                if tb_collapsed {
                    costes_status = "threshold_below_min".into();
                } else {
                    t_a = lo;
                    t_b = raw_tb.max(0.0);
                }
            }
        }
    }

    let costes_thresholds_valid = params.manual_thresholds.is_some() || costes_status == "ok";
    let (eff_ta, eff_tb) = params.manual_thresholds.unwrap_or((t_a, t_b));

    // Unthresholded and Thresholded Manders (Coloc2 & strict dual-threshold)
    let mut sum_a_all = NeumaierSum::new();
    let mut sum_b_all = NeumaierSum::new();
    let mut sum_a_bpos = NeumaierSum::new();
    let mut sum_b_apos = NeumaierSum::new();
    let mut sum_a_bt = NeumaierSum::new();
    let mut sum_b_at = NeumaierSum::new();
    let mut sum_a_at = NeumaierSum::new();
    let mut sum_b_bt = NeumaierSum::new();
    let mut sum_a_both = NeumaierSum::new();
    let mut sum_b_both = NeumaierSum::new();

    for i in 0..m_roi {
        let av = a_roi[i].max(0.0);
        let bv = b_roi[i].max(0.0);
        sum_a_all.add(av);
        sum_b_all.add(bv);
        if bv > 0.0 {
            sum_a_bpos.add(av);
        }
        if av > 0.0 {
            sum_b_apos.add(bv);
        }
        if costes_thresholds_valid {
            if bv > eff_tb {
                sum_a_bt.add(av);
                sum_b_bt.add(bv);
            }
            if av > eff_ta {
                sum_b_at.add(bv);
                sum_a_at.add(av);
            }
            if av > eff_ta && bv > eff_tb {
                sum_a_both.add(av);
                sum_b_both.add(bv);
            }
        }
    }

    let m1_un = if sum_a_all.total() > 0.0 {
        sum_a_bpos.total() / sum_a_all.total()
    } else {
        0.0
    };
    let m2_un = if sum_b_all.total() > 0.0 {
        sum_b_apos.total() / sum_b_all.total()
    } else {
        0.0
    };
    // When Costes failed (and no manual thresholds were supplied), do NOT emit bogus tM1 = tM2 = 1.0.
    let tm1 = if costes_thresholds_valid && sum_a_all.total() > 0.0 {
        sum_a_bt.total() / sum_a_all.total()
    } else {
        0.0
    };
    let tm2 = if costes_thresholds_valid && sum_b_all.total() > 0.0 {
        sum_b_at.total() / sum_b_all.total()
    } else {
        0.0
    };
    let tm1_strict = if costes_thresholds_valid && sum_a_at.total() > 0.0 {
        sum_a_both.total() / sum_a_at.total()
    } else {
        0.0
    };
    let tm2_strict = if costes_thresholds_valid && sum_b_bt.total() > 0.0 {
        sum_b_both.total() / sum_b_bt.total()
    } else {
        0.0
    };

    // Costes PSF-block randomization significance test (strictly finite in-ROI pixels only;
    // never reads outside-ROI NaNs or unmasked background).
    let block_w = params
        .psf_block_size_px
        .unwrap_or_else(|| {
            estimate_psf_block_size(channel_b, width, height, roi_mask, mean_b, var_b, m_roi)
        })
        .max(2)
        .min(width.min(height).max(2));

    // Short-circuit Costes one-sided right-tail permutations when Pearson r <= 0:
    // positive colocalization is already refuted without running 200 PSF-block shuffles.
    let denom = det_sqrt(var_a * var_b);
    let (p_costes, z_costes, null_mean, null_std) = if pearson_r <= 0.0 || denom < 1e-15 {
        (1.0, 0.0, 0.0, 0.0)
    } else {
        let bx_count = width.div_ceil(block_w);
        let by_count = height.div_ceil(block_w);
        // Partition into (1) fully in-ROI 2D PSF blocks grouped by exact (bw, bh) dimensions,
        // and (2) remaining boundary/partial in-ROI pixels grouped into strictly in-ROI contiguous chunks.
        let mut full_block_groups: BTreeMap<(usize, usize), Vec<(usize, usize)>> = BTreeMap::new();
        for by in 0..by_count {
            let y0 = by * block_w;
            let y1 = (y0 + block_w).min(height);
            let bh = y1 - y0;
            for bx in 0..bx_count {
                let x0 = bx * block_w;
                let x1 = (x0 + block_w).min(width);
                let bw = x1 - x0;
                let all_in_roi = if let Some(mask) = roi_mask {
                    let mut ok = true;
                    'check_blk: for y in y0..y1 {
                        let row = y * width;
                        for x in x0..x1 {
                            if !mask[row + x] {
                                ok = false;
                                break 'check_blk;
                            }
                        }
                    }
                    ok
                } else {
                    true
                };
                if all_in_roi {
                    full_block_groups
                        .entry((bw, bh))
                        .or_default()
                        .push((x0, y0));
                }
            }
        }

        // Pack unit-variance centered `(a - mean_a)/sqrt(var_a)` and `(b - mean_b)/sqrt(var_b)`
        // into contiguous `f32` blocks (overflow/underflow-immune, 2x less RAM traffic, and
        // O(1) variance because block permutation preserves mean_b and var_b identically).
        // On gigantic multi-megapixel slides (> 524K ROI pixels with >= 512 blocks), deterministically
        // stride PSF blocks to ~524K L3-resident pixels and apply exact Hoeffding variance rescaling
        // `sqrt(sub_pixels / m_roi)` so null mean, null std, z-score, and p-value stay calibrated
        // while keeping full-slide permutations sub-second.
        const SUBSAMPLE_TARGET_PX: usize = 524_288;
        let mut use_block_subsample = false;
        let mut sub_stride = 1usize;
        if m_roi > SUBSAMPLE_TARGET_PX {
            let max_grp_blocks = full_block_groups.values().map(Vec::len).max().unwrap_or(0);
            if max_grp_blocks >= 512 {
                sub_stride = m_roi
                    .div_ceil(SUBSAMPLE_TARGET_PX)
                    .min(max_grp_blocks / 256)
                    .max(1);
                use_block_subsample = sub_stride > 1;
            }
        }

        struct PackedBlockGroup {
            blen: usize,
            n_blk: usize,
            da_packed: Vec<f32>,
            db_packed: Vec<f32>,
            perm_indices: Vec<usize>,
        }
        let mut grouped_perms: Vec<PackedBlockGroup> = Vec::new();
        let mut rem_da_packed: Vec<f32> = Vec::new();
        let mut rem_db_packed: Vec<f32> = Vec::new();
        let mut rem_chunk_perm: Vec<usize> = Vec::new();
        let mut r_fixed = 0.0_f64;
        let psf_block_area = block_w.saturating_mul(block_w).max(4);
        let mut r_scale = 1.0_f64;

        if use_block_subsample {
            struct SubCoordsGroup {
                bw: usize,
                bh: usize,
                picked: Vec<(usize, usize)>,
            }
            let mut sub_coords_groups: Vec<SubCoordsGroup> = Vec::new();
            let mut sub_px: usize = 0;
            let mut sub_sa = NeumaierSum::new();
            let mut sub_sb = NeumaierSum::new();
            for (&(bw, bh), coords) in &full_block_groups {
                if coords.len() < 2 {
                    continue;
                }
                let step = if coords.len() >= 256 * sub_stride {
                    sub_stride
                } else if coords.len() >= 512 {
                    (coords.len() / 256).min(sub_stride).max(1)
                } else {
                    1
                };
                let picked: Vec<(usize, usize)> = coords.iter().copied().step_by(step).collect();
                if picked.len() < 2 {
                    continue;
                }
                for &(x0, y0) in &picked {
                    for oy in 0..bh {
                        let row = (y0 + oy) * width + x0;
                        for ox in 0..bw {
                            let idx = row + ox;
                            sub_sa.add(channel_a[idx]);
                            sub_sb.add(channel_b[idx]);
                        }
                    }
                }
                sub_px += picked.len() * bw * bh;
                sub_coords_groups.push(SubCoordsGroup { bw, bh, picked });
            }
            if sub_px >= 4 {
                let s_ma = sub_sa.total() / (sub_px as f64);
                let s_mb = sub_sb.total() / (sub_px as f64);
                let mut s_va = NeumaierSum::new();
                let mut s_vb = NeumaierSum::new();
                for grp in &sub_coords_groups {
                    for &(x0, y0) in &grp.picked {
                        for oy in 0..grp.bh {
                            let row = (y0 + oy) * width + x0;
                            for ox in 0..grp.bw {
                                let idx = row + ox;
                                let da = channel_a[idx] - s_ma;
                                let db = channel_b[idx] - s_mb;
                                s_va.add(da * da);
                                s_vb.add(db * db);
                            }
                        }
                    }
                }
                let va_s = s_va.total();
                let vb_s = s_vb.total();
                if va_s > 1e-18 && vb_s > 1e-18 {
                    let inv_sa = 1.0 / det_sqrt(va_s);
                    let inv_sb = 1.0 / det_sqrt(vb_s);
                    r_scale = det_sqrt((sub_px as f64) / (m_roi as f64));
                    for SubCoordsGroup { bw, bh, picked } in sub_coords_groups {
                        let blen = bw * bh;
                        let n_blk = picked.len();
                        let mut da_packed = Vec::with_capacity(n_blk * blen);
                        let mut db_packed = Vec::with_capacity(n_blk * blen);
                        for &(x0, y0) in &picked {
                            for oy in 0..bh {
                                let row = (y0 + oy) * width + x0;
                                for ox in 0..bw {
                                    let idx = row + ox;
                                    da_packed.push(((channel_a[idx] - s_ma) * inv_sa) as f32);
                                    db_packed.push(((channel_b[idx] - s_mb) * inv_sb) as f32);
                                }
                            }
                        }
                        grouped_perms.push(PackedBlockGroup {
                            blen,
                            n_blk,
                            da_packed,
                            db_packed,
                            perm_indices: (0..n_blk).collect(),
                        });
                    }
                }
            }
        }
        if grouped_perms.is_empty() {
            let mut covered_by_full_block = vec![false; n];
            let inv_std_a = 1.0 / det_sqrt(var_a);
            let inv_std_b = 1.0 / det_sqrt(var_b);
            for ((bw, bh), coords) in full_block_groups {
                if coords.len() >= 2 {
                    let blen = bw * bh;
                    let n_blk = coords.len();
                    let mut da_packed = Vec::with_capacity(n_blk * blen);
                    let mut db_packed = Vec::with_capacity(n_blk * blen);
                    for &(x0, y0) in &coords {
                        for oy in 0..bh {
                            let row = (y0 + oy) * width + x0;
                            for ox in 0..bw {
                                let idx = row + ox;
                                covered_by_full_block[idx] = true;
                                da_packed.push(((channel_a[idx] - mean_a) * inv_std_a) as f32);
                                db_packed.push(((channel_b[idx] - mean_b) * inv_std_b) as f32);
                            }
                        }
                    }
                    let perm_indices: Vec<usize> = (0..n_blk).collect();
                    grouped_perms.push(PackedBlockGroup {
                        blen,
                        n_blk,
                        da_packed,
                        db_packed,
                        perm_indices,
                    });
                }
            }

            // Collect any remaining in-ROI pixels (partial boundary blocks or singleton full blocks)
            // and partition strictly into full PSF-area chunks (`block_w * block_w`) so permutation
            // never breaks PSF block size and never reads outside-ROI NaNs.
            let mut rem_roi_indices: Vec<usize> = Vec::new();
            if roi_mask.is_some() {
                for &idx in &roi_indices {
                    if !covered_by_full_block[idx] {
                        rem_roi_indices.push(idx);
                    }
                }
            } else {
                for (idx, &cov_blk) in covered_by_full_block.iter().enumerate() {
                    if !cov_blk {
                        rem_roi_indices.push(idx);
                    }
                }
            }
            let full_chunks = rem_roi_indices.len() / psf_block_area;
            if full_chunks >= 2 {
                let chunked_len = full_chunks * psf_block_area;
                rem_da_packed.reserve(chunked_len);
                rem_db_packed.reserve(chunked_len);
                for &idx in &rem_roi_indices[..chunked_len] {
                    rem_da_packed.push(((channel_a[idx] - mean_a) * inv_std_a) as f32);
                    rem_db_packed.push(((channel_b[idx] - mean_b) * inv_std_b) as f32);
                }
                rem_chunk_perm = (0..full_chunks).collect();
                for &idx in &rem_roi_indices[chunked_len..] {
                    r_fixed += ((channel_a[idx] - mean_a) * inv_std_a)
                        * ((channel_b[idx] - mean_b) * inv_std_b);
                }
            } else {
                for &idx in &rem_roi_indices {
                    r_fixed += ((channel_a[idx] - mean_a) * inv_std_a)
                        * ((channel_b[idx] - mean_b) * inv_std_b);
                }
            }
        }

        let has_permutable_blocks = !grouped_perms.is_empty() || rem_chunk_perm.len() >= 2;
        if !has_permutable_blocks {
            if costes_status == "ok" {
                costes_status = "insufficient_psf_blocks".into();
            }
            (1.0, 0.0, pearson_r, 0.0)
        } else {
            let n_perm = params.n_permutations.max(1);
            let mut rng = deterministic_rng(params.seed);
            let mut ge_count: usize = 0;
            let mut null_rs = Vec::with_capacity(n_perm);

            // Tile 8 permutations per pass so each `da_packed` block is loaded once per 8
            // permutations while keeping the exact sequential `deterministic_shuffle` RNG order.
            const PERM_TILE: usize = 8;
            let n_grps = grouped_perms.len();
            let mut grp_batch_perms: Vec<Vec<Vec<usize>>> = grouped_perms
                .iter()
                .map(|g| vec![vec![0usize; g.n_blk]; PERM_TILE])
                .collect();
            let mut rem_batch_perms: Vec<Vec<usize>> = if rem_chunk_perm.len() >= 2 {
                vec![vec![0usize; rem_chunk_perm.len()]; PERM_TILE]
            } else {
                Vec::new()
            };

            let mut p0 = 0usize;
            while p0 < n_perm {
                let batch = (n_perm - p0).min(PERM_TILE);
                for t in 0..batch {
                    for g in 0..n_grps {
                        deterministic_shuffle(&mut rng, &mut grouped_perms[g].perm_indices);
                        grp_batch_perms[g][t].copy_from_slice(&grouped_perms[g].perm_indices);
                    }
                    if rem_chunk_perm.len() >= 2 {
                        deterministic_shuffle(&mut rng, &mut rem_chunk_perm);
                        rem_batch_perms[t].copy_from_slice(&rem_chunk_perm);
                    }
                }

                let mut batch_r = [r_fixed; PERM_TILE];
                for g in 0..n_grps {
                    let grp = &grouped_perms[g];
                    let blen = grp.blen;
                    let perms_g = &grp_batch_perms[g];
                    for dst_slot in 0..grp.n_blk {
                        let da_s = &grp.da_packed[dst_slot * blen..(dst_slot + 1) * blen];
                        for t in 0..batch {
                            let src_slot = perms_g[t][dst_slot];
                            let db_s = &grp.db_packed[src_slot * blen..(src_slot + 1) * blen];
                            batch_r[t] += dot_f32_4lane(da_s, db_s);
                        }
                    }
                }
                if rem_chunk_perm.len() >= 2 {
                    let n_chunks = rem_chunk_perm.len();
                    for dst_c in 0..n_chunks {
                        let da_s =
                            &rem_da_packed[dst_c * psf_block_area..(dst_c + 1) * psf_block_area];
                        for t in 0..batch {
                            let src_c = rem_batch_perms[t][dst_c];
                            let db_s = &rem_db_packed
                                [src_c * psf_block_area..(src_c + 1) * psf_block_area];
                            batch_r[t] += dot_f32_4lane(da_s, db_s);
                        }
                    }
                }

                for &raw_r in &batch_r[..batch] {
                    let r_m = (raw_r * r_scale).clamp(-1.0, 1.0);
                    if r_m >= pearson_r {
                        ge_count += 1;
                    }
                    null_rs.push(r_m);
                }
                p0 += batch;
            }

            let p_c = ((1 + ge_count) as f64) / ((1 + n_perm) as f64);
            let (nm, ns) = crate::math::mean_std_f64(&null_rs).unwrap_or((0.0, 0.0));
            let z_c = if ns > 1e-12 {
                (pearson_r - nm) / ns
            } else {
                0.0
            };
            (p_c, z_c, nm, ns)
        }
    };

    Ok(ColocalizationResult {
        roi_pixel_count: m_roi,
        pearson_r,
        manders_m1_unthresholded: m1_un,
        manders_m2_unthresholded: m2_un,
        manders_tm1: tm1,
        manders_tm2: tm2,
        manders_tm1_strict: tm1_strict,
        manders_tm2_strict: tm2_strict,
        costes_status,
        costes_thresholds_valid,
        costes_slope_a: slope_a,
        costes_intercept_b: intercept_b,
        costes_threshold_a: t_a,
        costes_threshold_b: t_b,
        costes_psf_block_size_px: block_w,
        costes_p_value: p_costes,
        costes_z_score: z_costes,
        costes_null_mean_r: null_mean,
        costes_null_std_r: null_std,
        li_icq,
        unmasked_background_warning,
    })
}

/// 2D joint intensity scatter / cytofluorogram matrix (default 64×64) with normalized
/// log-density heatmap and optional Costes orthogonal regression / threshold overlay.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cytofluorogram2D {
    pub bins: usize,
    pub min_a: f64,
    pub max_a: f64,
    pub min_b: f64,
    pub max_b: f64,
    pub total_pixels: usize,
    pub max_bin_count: u32,
    /// Row-major `bins * bins` joint counts (`row = bin_b`, `col = bin_a`).
    pub counts: Vec<u32>,
    /// Row-major `bins * bins` normalized log-density `ln(1 + count) / ln(1 + max_bin_count)` in `[0, 1]`.
    pub log_density: Vec<f32>,
    pub costes_threshold_a: Option<f64>,
    pub costes_threshold_b: Option<f64>,
    pub costes_slope_a: Option<f64>,
    pub costes_intercept_b: Option<f64>,
}

/// Compute a deterministic 2D joint cytofluorogram scatter matrix (e.g. `bins = 64`)
/// over an optional ROI mask, attaching Costes thresholds & orthogonal regression line if provided.
pub fn compute_cytofluorogram_2d(
    channel_a: &[f64],
    channel_b: &[f64],
    roi_mask: Option<&[bool]>,
    bins: usize,
    costes_overlay: Option<&ColocalizationResult>,
) -> EngineResult<Cytofluorogram2D> {
    let n = channel_a.len();
    if n == 0 || channel_b.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: channel_b.len().to_string(),
        });
    }
    if let Some(m) = roi_mask {
        if m.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: m.len().to_string(),
            });
        }
    }
    let nb = bins.clamp(8, 256);

    let mut min_a = f64::INFINITY;
    let mut max_a = f64::NEG_INFINITY;
    let mut min_b = f64::INFINITY;
    let mut max_b = f64::NEG_INFINITY;
    let mut total_pixels = 0usize;

    for i in 0..n {
        if let Some(m) = roi_mask {
            if !m[i] {
                continue;
            }
        }
        let va = channel_a[i];
        let vb = channel_b[i];
        if !va.is_finite() || !vb.is_finite() {
            continue;
        }
        if va < min_a {
            min_a = va;
        }
        if va > max_a {
            max_a = va;
        }
        if vb < min_b {
            min_b = vb;
        }
        if vb > max_b {
            max_b = vb;
        }
        total_pixels += 1;
    }

    if total_pixels == 0 {
        return Err(EngineError::EmptyData(
            "ROI contains zero finite pixels for cytofluorogram".into(),
        ));
    }
    let span_a = if max_a > min_a { max_a - min_a } else { 1.0 };
    let span_b = if max_b > min_b { max_b - min_b } else { 1.0 };

    let mut counts = vec![0u32; nb * nb];
    let mut max_bin_count = 0u32;
    let nb_f = nb as f64;
    for i in 0..n {
        if let Some(m) = roi_mask {
            if !m[i] {
                continue;
            }
        }
        let va = channel_a[i];
        let vb = channel_b[i];
        if !va.is_finite() || !vb.is_finite() {
            continue;
        }
        let ba = (det_floor(((va - min_a) / span_a) * nb_f) as isize).clamp(0, (nb - 1) as isize)
            as usize;
        let bb = (det_floor(((vb - min_b) / span_b) * nb_f) as isize).clamp(0, (nb - 1) as isize)
            as usize;
        let idx = bb * nb + ba;
        counts[idx] = counts[idx].saturating_add(1);
        if counts[idx] > max_bin_count {
            max_bin_count = counts[idx];
        }
    }

    let log_denom = det_ln(1.0 + (max_bin_count as f64)).max(1e-12);
    let log_density: Vec<f32> = counts
        .iter()
        .map(|&c| {
            if c == 0 {
                0.0
            } else {
                (det_ln(1.0 + (c as f64)) / log_denom).clamp(0.0, 1.0) as f32
            }
        })
        .collect();

    let (ct_a, ct_b, cs_a, ci_b) = match costes_overlay {
        Some(c) if c.costes_status == "ok" => (
            Some(c.costes_threshold_a),
            Some(c.costes_threshold_b),
            Some(c.costes_slope_a),
            Some(c.costes_intercept_b),
        ),
        _ => (None, None, None, None),
    };

    Ok(Cytofluorogram2D {
        bins: nb,
        min_a,
        max_a,
        min_b,
        max_b,
        total_pixels,
        max_bin_count,
        counts,
        log_density,
        costes_threshold_a: ct_a,
        costes_threshold_b: ct_b,
        costes_slope_a: cs_a,
        costes_intercept_b: ci_b,
    })
}

// ---------------------------------------------------------------------------
// 6. Auto-Thresholding: Otsu, Yen, Triangle, Li
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThresholdMethod {
    Otsu,
    Yen,
    Triangle,
    Li,
}

fn build_norm_hist(values: &[f64], bins: usize) -> Option<(Vec<f64>, f64, f64)> {
    let mut finite: Vec<f64> = Vec::with_capacity(values.len());
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    for &v in values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            finite.push(v);
        }
    }
    let count = finite.len();
    if count == 0 || max_v <= min_v {
        return None;
    }

    // Guard 256-bin histogram against isolated extreme hot/dead pixels (<= 0.01% extreme tails)
    // without clamping genuine sparse nuclear fluorescence (scale-invariant, bit-exact with 3D).
    let mut eff_min = min_v;
    let mut eff_max = max_v;
    if count >= 32 {
        let k = (count / 10_000).max(1).min(count / 4);
        let hi_idx = count - 1 - k;
        let (_, lo_ref, right) = finite.select_nth_unstable_by(k, |a, b| a.total_cmp(b));
        let robust_lo = *lo_ref;
        let robust_hi = if hi_idx == k {
            robust_lo
        } else {
            *right
                .select_nth_unstable_by(hi_idx - k - 1, |a, b| a.total_cmp(b))
                .1
        };
        let robust_span = robust_hi - robust_lo;
        if robust_span > 0.0 && (8.0 * robust_span).is_finite() {
            let hi_gap = max_v - robust_lo;
            if !hi_gap.is_finite() || hi_gap > 8.0 * robust_span {
                eff_max = robust_hi;
            }
            let lo_gap = robust_hi - min_v;
            if !lo_gap.is_finite() || lo_gap > 8.0 * robust_span {
                eff_min = robust_lo;
            }
        }
    }
    if eff_max <= eff_min {
        eff_min = min_v;
        eff_max = max_v;
    }

    let span = eff_max - eff_min;
    let bins_f = bins as f64;
    let mut h_counts = vec![0u64; bins];
    if span.is_finite() && span > 0.0 {
        for &v in &finite {
            let clamped = v.clamp(eff_min, eff_max);
            let idx = (det_floor(((clamped - eff_min) / span) * bins_f) as usize).min(bins - 1);
            h_counts[idx] += 1;
        }
    } else {
        let half_span = 0.5 * eff_max - 0.5 * eff_min;
        if !half_span.is_finite() || half_span <= 0.0 {
            return None;
        }
        let half_min = 0.5 * eff_min;
        for &v in &finite {
            let clamped = v.clamp(eff_min, eff_max);
            let frac = ((0.5 * clamped - half_min) / half_span).clamp(0.0, 1.0);
            let idx = (det_floor(frac * bins_f) as usize).min(bins - 1);
            h_counts[idx] += 1;
        }
    }
    let inv = 1.0 / (count as f64);
    let h: Vec<f64> = h_counts.into_iter().map(|c| (c as f64) * inv).collect();
    Some((h, eff_min, eff_max))
}

#[inline]
fn bin_pos_to_value(bin_pos: f64, bins: usize, min_v: f64, max_v: f64) -> f64 {
    let span = max_v - min_v;
    if span.is_finite() {
        min_v + (bin_pos + 0.5) * span / (bins as f64)
    } else {
        let t = ((bin_pos + 0.5) / (bins as f64)).clamp(0.0, 1.0);
        min_v * (1.0 - t) + max_v * t
    }
}

#[inline]
fn bin_to_value(bin: usize, bins: usize, min_v: f64, max_v: f64) -> f64 {
    bin_pos_to_value(bin as f64, bins, min_v, max_v)
}

/// Otsu (1979) maximum between-class variance threshold.
pub fn threshold_otsu(values: &[f64]) -> EngineResult<f64> {
    const BINS: usize = 256;
    let Some((p, min_v, max_v)) = build_norm_hist(values, BINS) else {
        return Err(EngineError::EmptyData(
            "cannot threshold empty or constant data".into(),
        ));
    };
    let mut total_mean = 0.0;
    for (i, &pi) in p.iter().enumerate() {
        total_mean += (i as f64) * pi;
    }
    let mut w0 = 0.0;
    let mut mu0_num = 0.0;
    let mut best_var = -1.0_f64;
    let mut first_best = 0usize;
    let mut last_best = 0usize;

    for (t, &pt) in p.iter().enumerate().take(BINS - 1) {
        w0 += pt;
        mu0_num += (t as f64) * pt;
        let w1 = 1.0 - w0;
        if w0 <= 1e-12 || w1 <= 1e-12 {
            continue;
        }
        let mu0 = mu0_num / w0;
        let mu1 = (total_mean - mu0_num) / w1;
        let between = w0 * w1 * (mu0 - mu1) * (mu0 - mu1);
        if between > best_var + 1e-12 {
            best_var = between;
            first_best = t;
            last_best = t;
        } else if best_var >= 0.0 && det_fabs(between - best_var) <= 1e-12 {
            last_best = t;
        }
    }
    let mid_bin = 0.5 * ((first_best + last_best) as f64);
    Ok(bin_pos_to_value(mid_bin, BINS, min_v, max_v))
}

/// Yen (1995) maximum entropic correlation threshold.
pub fn threshold_yen(values: &[f64]) -> EngineResult<f64> {
    const BINS: usize = 256;
    let Some((p, min_v, max_v)) = build_norm_hist(values, BINS) else {
        return Err(EngineError::EmptyData(
            "cannot threshold empty or constant data".into(),
        ));
    };
    let mut p1 = vec![0.0_f64; BINS];
    let mut p1_sq = vec![0.0_f64; BINS];
    let mut p2_sq = vec![0.0_f64; BINS];

    p1[0] = p[0];
    p1_sq[0] = p[0] * p[0];
    for i in 1..BINS {
        p1[i] = p1[i - 1] + p[i];
        p1_sq[i] = p1_sq[i - 1] + p[i] * p[i];
    }
    p2_sq[BINS - 1] = 0.0;
    for i in (0..(BINS - 1)).rev() {
        p2_sq[i] = p2_sq[i + 1] + p[i + 1] * p[i + 1];
    }

    let mut best_tc = f64::NEG_INFINITY;
    let mut first_best = 0usize;
    let mut last_best = 0usize;
    for t in 0..(BINS - 1) {
        let w1 = p1[t];
        let w2 = 1.0 - w1;
        if w1 <= 1e-12 || w2 <= 1e-12 || p1_sq[t] <= 1e-18 || p2_sq[t] <= 1e-18 {
            continue;
        }
        let crit = -det_ln(p1_sq[t] * p2_sq[t]) + 2.0 * det_ln(w1 * w2);
        if crit > best_tc + 1e-12 {
            best_tc = crit;
            first_best = t;
            last_best = t;
        } else if best_tc.is_finite() && det_fabs(crit - best_tc) <= 1e-12 {
            last_best = t;
        }
    }
    let mid_bin = 0.5 * ((first_best + last_best) as f64);
    Ok(bin_pos_to_value(mid_bin, BINS, min_v, max_v))
}

/// Zack (1977) Triangle threshold (ideal for sparse fluorescence / puncta).
pub fn threshold_triangle(values: &[f64]) -> EngineResult<f64> {
    const BINS: usize = 256;
    let Some((p, min_v, max_v)) = build_norm_hist(values, BINS) else {
        return Err(EngineError::EmptyData(
            "cannot threshold empty or constant data".into(),
        ));
    };
    let mut peak_idx = 0usize;
    let mut peak_val = -1.0_f64;
    let mut first_nz = BINS;
    let mut last_nz = 0usize;
    for (i, &pi) in p.iter().enumerate() {
        if pi > 0.0 {
            if first_nz == BINS {
                first_nz = i;
            }
            last_nz = i;
        }
        if pi > peak_val {
            peak_val = pi;
            peak_idx = i;
        }
    }

    // Choose longer tail from peak
    let (start, end, step_dir) = if last_nz - peak_idx >= peak_idx - first_nz {
        (peak_idx, last_nz, 1isize)
    } else {
        (peak_idx, first_nz, -1isize)
    };
    if start == end {
        return Ok(bin_to_value(peak_idx, BINS, min_v, max_v));
    }

    let x1 = start as f64;
    let y1 = p[start];
    let x2 = end as f64;
    let y2 = p[end];
    let dx_chord = x2 - x1;

    // Maximize signed distance strictly below the peak-to-tail chord (y_chord - p[i])
    let mut best_dist = f64::NEG_INFINITY;
    let mut best_t = start;
    let mut cur = start as isize;
    loop {
        let i = cur as usize;
        let x0 = i as f64;
        let y0 = p[i];
        let frac = (x0 - x1) / dx_chord;
        let y_chord = y1 + (y2 - y1) * frac;
        let dist = y_chord - y0;
        if dist > best_dist {
            best_dist = dist;
            best_t = i;
        }
        if i == end {
            break;
        }
        cur += step_dir;
    }

    Ok(bin_to_value(best_t, BINS, min_v, max_v))
}

/// Li (1993/1998) iterative minimum cross-entropy thresholding.
pub fn threshold_li(values: &[f64]) -> EngineResult<f64> {
    let mut min_v = f64::INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut sum = NeumaierSum::new();
    let mut cnt = 0usize;
    for &v in values {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
            sum.add(v);
            cnt += 1;
        }
    }
    if cnt == 0 || max_v <= min_v {
        return Err(EngineError::EmptyData(
            "cannot threshold empty or constant data".into(),
        ));
    }
    let span = max_v - min_v;
    if !span.is_finite() || span <= 0.0 {
        return Err(EngineError::NumericalError(
            "cannot compute Li threshold on non-finite intensity span".into(),
        ));
    }
    // Shift strictly positive using a scale-relative offset to preserve scale equivariance
    let shift = if min_v <= 0.0 {
        -min_v + (1e-6 * span).max(1e-12)
    } else {
        0.0
    };
    let mut t = sum.total() / (cnt as f64) + shift;
    let tol = 1e-4 * span;
    let min_sep = (1e-12 * span).max(1e-15);

    for _ in 0..100 {
        let mut s_bg = NeumaierSum::new();
        let mut n_bg = 0usize;
        let mut s_fg = NeumaierSum::new();
        let mut n_fg = 0usize;
        for &v in values {
            if !v.is_finite() {
                continue;
            }
            let x = v + shift;
            if x <= t {
                s_bg.add(x);
                n_bg += 1;
            } else {
                s_fg.add(x);
                n_fg += 1;
            }
        }
        if n_bg == 0 || n_fg == 0 {
            break;
        }
        let mu_bg = s_bg.total() / (n_bg as f64);
        let mu_fg = s_fg.total() / (n_fg as f64);
        if mu_fg <= mu_bg + min_sep {
            break;
        }
        let next_t = (mu_fg - mu_bg) / (det_ln(mu_fg) - det_ln(mu_bg));
        if det_fabs(next_t - t) <= tol {
            t = next_t;
            break;
        }
        t = next_t;
    }
    Ok(t - shift)
}

/// Dispatch auto-thresholding by `ThresholdMethod`.
pub fn auto_threshold(values: &[f64], method: ThresholdMethod) -> EngineResult<f64> {
    match method {
        ThresholdMethod::Otsu => threshold_otsu(values),
        ThresholdMethod::Yen => threshold_yen(values),
        ThresholdMethod::Triangle => threshold_triangle(values),
        ThresholdMethod::Li => threshold_li(values),
    }
}

// ---------------------------------------------------------------------------
// 7. Exact 2D EDT, H-Maxima Suppression, Watershed & Voronoi Cytoplasmic Rings
// ---------------------------------------------------------------------------

/// Exact 2D Euclidean Distance Transform (`O(W * H)`) via separable Felzenszwalb-Huttenlocher
/// parabolic lower envelope. Computes exact distance from every `true` foreground pixel to
/// the nearest `false` background pixel (or image exterior border if `border_is_bg`).
pub fn euclidean_distance_transform_2d(mask: &[bool], width: usize, height: usize) -> Vec<f64> {
    let n = width * height;
    debug_assert_eq!(mask.len(), n);
    if n == 0 {
        return Vec::new();
    }
    const INF: f64 = 1e15;
    let mut f = vec![INF; n];
    for i in 0..n {
        if !mask[i] {
            f[i] = 0.0;
        }
    }

    let mut tmp = vec![0.0_f64; n];
    for y in 0..height {
        let s = y * width;
        parabolic_envelope_1d_min(&f[s..s + width], 1.0, &mut tmp[s..s + width]);
    }
    let mut out = vec![0.0_f64; n];
    let mut col_in = vec![0.0_f64; height];
    let mut col_out = vec![0.0_f64; height];
    for x in 0..width {
        for y in 0..height {
            col_in[y] = tmp[y * width + x];
        }
        parabolic_envelope_1d_min(&col_in, 1.0, &mut col_out);
        for y in 0..height {
            let d2 = col_out[y];
            out[y * width + x] = if d2 >= INF * 0.5 {
                0.0
            } else {
                det_sqrt(d2.max(0.0))
            };
        }
    }
    out
}

/// Morphological geodesic reconstruction by dilation of `marker <= mask` (8-connected)
/// via Vincent (1993) hybrid raster + FIFO queue propagation until exact convergence.
pub fn morphological_reconstruction_dilation(
    marker: &[f64],
    mask: &[f64],
    width: usize,
    height: usize,
) -> Vec<f64> {
    let mut rec: Vec<f64> = marker
        .iter()
        .zip(mask.iter())
        .map(|(&mk, &ms)| mk.min(ms))
        .collect();
    if width == 0 || height == 0 {
        return rec;
    }
    let n = width * height;
    let mut min_m = f64::INFINITY;
    let mut max_m = f64::NEG_INFINITY;
    for &mv in mask {
        if mv.is_finite() {
            if mv < min_m {
                min_m = mv;
            }
            if mv > max_m {
                max_m = mv;
            }
        }
    }
    let span = if min_m.is_finite() && max_m.is_finite() {
        let s = max_m - min_m;
        if s.is_finite() {
            s.max(0.0)
        } else {
            (0.5 * max_m - 0.5 * min_m).max(0.0)
        }
    } else {
        0.0
    };
    let eps = if span > 0.0 {
        (span * 1e-12).max(f64::MIN_POSITIVE)
    } else {
        1e-12
    };

    // Pass 1: forward raster scan over N+ (W, NW, N, NE)
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let mut m = rec[idx];
            if x > 0 {
                m = m.max(rec[idx - 1]);
            }
            if y > 0 {
                let up = idx - width;
                m = m.max(rec[up]);
                if x > 0 {
                    m = m.max(rec[up - 1]);
                }
                if x + 1 < width {
                    m = m.max(rec[up + 1]);
                }
            }
            let nv = m.min(mask[idx]);
            if nv > rec[idx] {
                rec[idx] = nv;
            }
        }
    }

    // Pass 2: backward raster scan over N- (E, SW, S, SE) + seed FIFO queue
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue = vec![false; n];
    for y in (0..height).rev() {
        let row = y * width;
        for x in (0..width).rev() {
            let idx = row + x;
            let mut m = rec[idx];
            if x + 1 < width {
                m = m.max(rec[idx + 1]);
            }
            if y + 1 < height {
                let dn = idx + width;
                m = m.max(rec[dn]);
                if x > 0 {
                    m = m.max(rec[dn - 1]);
                }
                if x + 1 < width {
                    m = m.max(rec[dn + 1]);
                }
            }
            let nv = m.min(mask[idx]);
            if nv > rec[idx] {
                rec[idx] = nv;
            }

            let cur = rec[idx];
            let mut needs_prop = false;
            if x + 1 < width {
                let q = idx + 1;
                if rec[q] + eps < cur && rec[q] + eps < mask[q] {
                    needs_prop = true;
                }
            }
            if !needs_prop && y + 1 < height {
                let dn = idx + width;
                let center_needs = rec[dn] + eps < cur && rec[dn] + eps < mask[dn];
                let left_needs =
                    x > 0 && rec[dn - 1] + eps < cur && rec[dn - 1] + eps < mask[dn - 1];
                let right_needs =
                    x + 1 < width && rec[dn + 1] + eps < cur && rec[dn + 1] + eps < mask[dn + 1];
                if center_needs || left_needs || right_needs {
                    needs_prop = true;
                }
            }
            if needs_prop && !in_queue[idx] {
                in_queue[idx] = true;
                queue.push_back(idx);
            }
        }
    }

    // Pass 3: exact 8-connected FIFO propagation
    let max_pops = n.saturating_mul(64);
    let mut pops = 0usize;
    while let Some(p) = queue.pop_front() {
        in_queue[p] = false;
        pops += 1;
        if pops > max_pops {
            break;
        }
        let rp = rec[p];
        let px = p % width;
        let py = p / width;
        let y0 = py.saturating_sub(1);
        let y1 = (py + 1).min(height - 1);
        let x0 = px.saturating_sub(1);
        let x1 = (px + 1).min(width - 1);
        for ny in y0..=y1 {
            let nrow = ny * width;
            for nx in x0..=x1 {
                let q = nrow + nx;
                if q == p {
                    continue;
                }
                if rec[q] + eps < rp && rec[q] + eps < mask[q] {
                    let nv = rp.min(mask[q]);
                    if nv > rec[q] + eps {
                        rec[q] = nv;
                        if !in_queue[q] {
                            in_queue[q] = true;
                            queue.push_back(q);
                        }
                    }
                }
            }
        }
    }
    rec
}

/// H-maxima suppression: returns boolean mask of regional maxima with prominence `>= h`.
pub fn h_maxima_2d(image: &[f64], width: usize, height: usize, h: f64) -> Vec<bool> {
    if !h.is_finite() || h <= 0.0 || width.checked_mul(height) != Some(image.len()) {
        return vec![false; image.len()];
    }
    let marker: Vec<f64> = image.iter().map(|&v| v - h).collect();
    let recon = morphological_reconstruction_dilation(&marker, image, width, height);

    // Regional maxima of `recon`: connected plateaus with NO higher neighbor and AT LEAST ONE
    // strictly lower neighbor (handles signed images and suppresses flat constant images).
    let n = image.len();
    let mut visited = vec![false; n];
    let mut is_hmax = vec![false; n];
    let mut queue = VecDeque::new();
    let mut comp = Vec::new();
    let plateau_tol = (h * 1e-6).max(f64::MIN_POSITIVE);

    for idx in 0..n {
        if visited[idx] {
            continue;
        }
        let val = recon[idx];
        visited[idx] = true;
        queue.push_back(idx);
        comp.clear();
        let mut higher_neighbor = false;
        let mut lower_neighbor = false;

        while let Some(cur) = queue.pop_front() {
            comp.push(cur);
            let cx = cur % width;
            let cy = cur / width;
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    let nv = recon[nidx];
                    if nv > val + plateau_tol {
                        higher_neighbor = true;
                    } else if nv < val - plateau_tol {
                        lower_neighbor = true;
                    } else if !visited[nidx] {
                        visited[nidx] = true;
                        queue.push_back(nidx);
                    }
                }
            }
        }
        if !higher_neighbor && lower_neighbor {
            for &c in &comp {
                is_hmax[c] = true;
            }
        }
    }
    is_hmax
}

/// 8-connected component labeling of a boolean mask into deterministic `u32` IDs `1..=K`.
pub fn connected_components_2d(mask: &[bool], width: usize, height: usize) -> (Vec<u32>, u32) {
    let n = width * height;
    let mut labels = vec![0u32; n];
    let mut next_id = 0u32;
    let mut queue = VecDeque::new();

    for idx in 0..n {
        if !mask[idx] || labels[idx] != 0 {
            continue;
        }
        next_id += 1;
        labels[idx] = next_id;
        queue.push_back(idx);
        while let Some(cur) = queue.pop_front() {
            let cx = cur % width;
            let cy = cur / width;
            for dy in -1isize..=1 {
                let ny = cy as isize + dy;
                if ny < 0 || ny >= height as isize {
                    continue;
                }
                for dx in -1isize..=1 {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let nx = cx as isize + dx;
                    if nx < 0 || nx >= width as isize {
                        continue;
                    }
                    let nidx = (ny as usize) * width + (nx as usize);
                    if mask[nidx] && labels[nidx] == 0 {
                        labels[nidx] = next_id;
                        queue.push_back(nidx);
                    }
                }
            }
        }
    }
    (labels, next_id)
}

#[derive(Clone, Copy, Debug)]
struct WatershedEntry {
    elevation: f64,
    age: u64,
    idx: usize,
    label: u32,
}

impl PartialEq for WatershedEntry {
    fn eq(&self, other: &Self) -> bool {
        self.elevation.total_cmp(&other.elevation) == Ordering::Equal
            && self.age == other.age
            && self.idx == other.idx
    }
}
impl Eq for WatershedEntry {}
impl PartialOrd for WatershedEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for WatershedEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by elevation, then FIFO age, then canonical pixel index (100% deterministic)
        other
            .elevation
            .total_cmp(&self.elevation)
            .then_with(|| other.age.cmp(&self.age))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Deterministic Meyer priority-queue marker-controlled watershed on `elevation`
/// restricted to `mask`, returning `u32` instance labels (`0` = background).
pub fn watershed_2d(
    elevation: &[f64],
    markers: &[u32],
    mask: &[bool],
    width: usize,
    height: usize,
) -> Vec<u32> {
    let n = width * height;
    let mut labels = vec![0u32; n];
    let mut queued = vec![false; n];
    let mut heap = BinaryHeap::new();
    let mut age: u64 = 0;

    for i in 0..n {
        if markers[i] > 0 && mask[i] {
            labels[i] = markers[i];
            queued[i] = true;
            heap.push(WatershedEntry {
                elevation: elevation[i],
                age,
                idx: i,
                label: markers[i],
            });
            age += 1;
        }
    }

    while let Some(cur) = heap.pop() {
        let cx = cur.idx % width;
        let cy = cur.idx / width;
        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
            let nx = cx as isize + dx;
            let ny = cy as isize + dy;
            if nx < 0 || ny < 0 || nx >= width as isize || ny >= height as isize {
                continue;
            }
            let nidx = (ny as usize) * width + (nx as usize);
            if mask[nidx] && !queued[nidx] {
                queued[nidx] = true;
                labels[nidx] = cur.label;
                heap.push(WatershedEntry {
                    elevation: elevation[nidx],
                    age,
                    idx: nidx,
                    label: cur.label,
                });
                age += 1;
            }
        }
    }
    labels
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NucleiWatershedParams {
    pub threshold_method: ThresholdMethod,
    pub manual_threshold: Option<f64>,
    pub h_maxima_h: f64,
    pub edt_smooth_sigma: f64,
    pub min_area_px: usize,
}

impl Default for NucleiWatershedParams {
    fn default() -> Self {
        Self {
            threshold_method: ThresholdMethod::Otsu,
            manual_threshold: None,
            h_maxima_h: 1.5,
            edt_smooth_sigma: 1.0,
            min_area_px: 12,
        }
    }
}

#[inline]
fn quantile_from_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let pos = (p / 100.0).clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = det_floor(pos) as usize;
    let hi = det_ceil(pos) as usize;
    let frac = pos - (lo as f64);
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// Scale-equivariant background noise sigma estimate from a sorted intensity slice.
/// Guards against integer quantization collapse (`p10 == p25 == p50`) using the observed
/// quantization step above `p50` (100% invariant under positive linear rescaling, including
/// float32 `[0, 1]` vs uint8 `[0, 255]` and uint16 `[0, 65535]`).
fn robust_bg_sigma_from_sorted(sorted: &[f64], total_span: f64) -> f64 {
    let p10 = quantile_from_sorted(sorted, 10.0);
    let p25 = quantile_from_sorted(sorted, 25.0);
    let p50 = quantile_from_sorted(sorted, 50.0);
    let raw_s = (1.4826 * (p50 - p25).max(0.0)).max(0.78 * (p50 - p10).max(0.0));
    let span_safe = if total_span.is_finite() && total_span > 0.0 {
        total_span
    } else {
        1.0
    };
    if raw_s > 1e-9 * span_safe {
        return raw_s;
    }
    // Quantization collapse: recover the exact quantization quantum above `p50`.
    let tol = 1e-9 * span_safe;
    let next_idx = sorted.partition_point(|&v| v <= p50 + tol);
    let q_step = if next_idx < sorted.len() {
        (sorted[next_idx] - p50).max(0.0)
    } else {
        0.0
    };
    q_step.min(0.02 * span_safe).max(1e-3 * span_safe)
}

/// Detect pure background / blank fluorescence fields (symmetric camera noise or smooth
/// flat-field shading with no biological signal) while never rejecting confluent (`> 50%` fg)
/// bimodal fluorescence fields. 100% invariant to positive affine intensity rescaling.
fn is_blank_fluorescence_field(sorted: &[f64]) -> bool {
    if sorted.len() < 64 {
        return false;
    }
    let gmin = sorted[0];
    let gmax = sorted[sorted.len() - 1];
    if gmax <= gmin {
        return true;
    }
    let total_span = gmax - gmin;
    if !total_span.is_finite() || total_span <= 0.0 {
        return false;
    }

    // 1. Compute scale-invariant Otsu separability (eta = sigma_b^2 / sigma_t^2) and
    //    bimodality metrics over [p0.1, p99.9] so confluent (> 50% fg) bimodal fields
    //    are never falsely rejected as blank even when p50 sits inside foreground.
    let lo_h = quantile_from_sorted(sorted, 0.1);
    let hi_h = quantile_from_sorted(sorted, 99.9);
    let (h_min, h_max) = if hi_h > lo_h {
        (lo_h, hi_h)
    } else {
        (gmin, gmax)
    };
    const BINS: usize = 256;
    let mut hist = [0u64; BINS];
    let h_span = h_max - h_min;
    let inv_h_span = (BINS as f64) / h_span;
    for &v in sorted {
        let clamped = v.clamp(h_min, h_max);
        let idx = (det_floor((clamped - h_min) * inv_h_span) as usize).min(BINS - 1);
        hist[idx] += 1;
    }
    let inv_n = 1.0 / (sorted.len() as f64);
    let mut p = [0.0_f64; BINS];
    let mut total_mean = 0.0_f64;
    for i in 0..BINS {
        p[i] = (hist[i] as f64) * inv_n;
        total_mean += (i as f64) * p[i];
    }
    let mut total_var = 0.0_f64;
    for (i, &pi) in p.iter().enumerate() {
        let d = (i as f64) - total_mean;
        total_var += pi * d * d;
    }
    let mut w0 = 0.0_f64;
    let mut mu0_num = 0.0_f64;
    let mut best_sb2 = -1.0_f64;
    let mut best_bin = 0usize;
    for (t, &pt) in p.iter().enumerate().take(BINS - 1) {
        w0 += pt;
        mu0_num += (t as f64) * pt;
        let w1 = 1.0 - w0;
        if w0 <= 1e-12 || w1 <= 1e-12 {
            continue;
        }
        let mu0 = mu0_num / w0;
        let mu1 = (total_mean - mu0_num) / w1;
        let sb2 = w0 * w1 * (mu0 - mu1) * (mu0 - mu1);
        if sb2 > best_sb2 {
            best_sb2 = sb2;
            best_bin = t;
        }
    }
    let eta = if total_var > 1e-15 && best_sb2 > 0.0 {
        (best_sb2 / total_var).clamp(0.0, 1.0)
    } else {
        0.0
    };
    // Any Gaussian noise has eta = 2/pi (~0.637) and Uniform shading has eta = 0.750;
    // strongly separated bimodal / confluent fluorescence fields exceed eta >= 0.76.
    if eta >= 0.76 {
        return false;
    }

    // Check lower-mode vs upper-mode separation around the Otsu split (handles confluent
    // >50% fg fields even under heavy noise where p50 sits in foreground).
    let t_otsu = h_min + ((best_bin as f64) + 0.5) * h_span / (BINS as f64);
    let split = sorted.partition_point(|&v| v <= t_otsu);
    if split >= 32 && sorted.len().saturating_sub(split) >= 32 {
        let c0 = &sorted[..split];
        let c1 = &sorted[split..];
        let m0 = c0.iter().sum::<f64>() / (c0.len() as f64);
        let m1 = c1.iter().sum::<f64>() / (c1.len() as f64);
        let v0 = c0.iter().map(|&x| (x - m0) * (x - m0)).sum::<f64>() / (c0.len() as f64);
        let v1 = c1.iter().map(|&x| (x - m1) * (x - m1)).sum::<f64>() / (c1.len() as f64);
        let ashman_d =
            det_sqrt(2.0) * det_fabs(m1 - m0) / det_sqrt(v0 + v1 + 1e-18 * total_span * total_span);
        if ashman_d >= 3.6 {
            return false;
        }
        let c0_med = quantile_from_sorted(c0, 50.0);
        let c0_sig = robust_bg_sigma_from_sorted(c0, total_span);
        let c1_med = quantile_from_sorted(c1, 50.0);
        if (c1_med - c0_med) / c0_sig >= 5.0 {
            return false;
        }
        // Check 32-bin histogram valley (bimodality dip) around Otsu split
        let mut h32 = [0.0_f64; 32];
        for (i, &pi) in p.iter().enumerate() {
            h32[i / 8] += pi;
        }
        let ob32 = (best_bin / 8).clamp(1, 30);
        let left_pk = h32[..=ob32].iter().copied().fold(0.0_f64, f64::max);
        let right_pk = h32[ob32..].iter().copied().fold(0.0_f64, f64::max);
        let valley = h32[ob32.saturating_sub(1)..=(ob32 + 1).min(31)]
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min);
        let min_pk = left_pk.min(right_pk);
        if min_pk > 1e-9 && (valley / min_pk) < 0.35 && eta >= 0.65 && ashman_d >= 3.1 {
            return false;
        }
    }

    // 2. Unimodal blank-well tail check (scale-invariant): rejects pure camera noise / smooth
    //    vignetting domes (e.g. BBBC039 empty wells IXMtest_F13_s7, L01_s2, L10_s6).
    let p10 = quantile_from_sorted(sorted, 10.0);
    let p50 = quantile_from_sorted(sorted, 50.0);
    let p999 = quantile_from_sorted(sorted, 99.9);
    let lower_sigma = robust_bg_sigma_from_sorted(sorted, total_span);
    let upper_asym = (p999 - p50) / (p50 - p10).max(1e-6 * total_span);
    let snr_999 = (p999 - p50) / lower_sigma;
    let snr_max = (gmax - p50) / lower_sigma;
    snr_999 < 4.5 && upper_asym < 2.2 && snr_max < 8.0
}

/// Compute a sparse-safe upper clamp for hyper-bright fluorescence debris outliers
/// (`< 1%` saturated dust specks/blobs) without clipping genuine sparse nuclei (`1–7` cells).
fn compute_safe_debris_cap(sorted: &[f64]) -> Option<f64> {
    if sorted.len() < 16 {
        return None;
    }
    let min_val = sorted[0];
    let max_val = sorted[sorted.len() - 1];
    let total_span = max_val - min_val;
    if !total_span.is_finite() || total_span <= 0.0 {
        return None;
    }
    let p50 = quantile_from_sorted(sorted, 50.0);
    let p95 = quantile_from_sorted(sorted, 95.0);
    let p98 = quantile_from_sorted(sorted, 98.0);
    let p99 = quantile_from_sorted(sorted, 99.0);
    let p995 = quantile_from_sorted(sorted, 99.5);

    let bg_sigma = robust_bg_sigma_from_sorted(sorted, total_span);
    let signal_floor = (5.0 * bg_sigma).max(1e-6 * total_span);
    let d95 = p95 - p50;
    let d98 = p98 - p50;
    let d99 = p99 - p50;
    let d995 = p995 - p50;
    let dmax = max_val - p50;

    let mut cap: Option<f64> = None;
    // Sparse (< 0.5%) hyper-bright speck: require p98 is already genuine foreground.
    if d98 > signal_floor
        && d995 > signal_floor
        && dmax > 1.5 * d995
        && (max_val - p995) > 6.0 * bg_sigma
    {
        cap = Some(p995);
    }
    // Larger (0.5%–1.0%) saturated debris blob: require p95 and p99 are genuine foreground.
    if d95 > signal_floor && d99 > signal_floor && d995 > 1.5 * d99 {
        cap = Some(match cap {
            Some(c) => c.min(p99),
            None => p99,
        });
    }
    cap
}

/// Compute an auto-threshold guarded against extreme sparse bright debris outliers
/// (e.g., hyper-bright fluorescence dust specks occupying `< 1%` of pixels).
///
/// Never mutates `image`; only allocates a temporary clamped copy for threshold
/// estimation when an extreme upper-tail spike is detected above genuine foreground.
fn robust_auto_threshold(image: &[f64], method: ThresholdMethod) -> EngineResult<f64> {
    let mut sorted: Vec<f64> = image.iter().copied().filter(|v| v.is_finite()).collect();
    if sorted.len() < 16 {
        return auto_threshold(image, method);
    }
    sorted.sort_by(|a, b| a.total_cmp(b));
    match compute_safe_debris_cap(&sorted) {
        Some(hi) => {
            let clamped: Vec<f64> = image
                .iter()
                .map(|&v| if v.is_finite() { v.min(hi) } else { v })
                .collect();
            auto_threshold(&clamped, method)
        }
        None => auto_threshold(image, method),
    }
}

/// Exact `O(W * H)` separable 2D rectangular sliding-window minimum or maximum (`2*rad+1` square).
fn sliding_extrema_2d(
    src: &[f64],
    width: usize,
    height: usize,
    rad: usize,
    is_max: bool,
) -> Vec<f64> {
    let n = width * height;
    if n == 0 || rad == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0_f64; n];
    let mut dq: VecDeque<usize> = VecDeque::with_capacity(2 * rad + 2);

    for y in 0..height {
        let row = y * width;
        dq.clear();
        let init_end = rad.min(width - 1);
        for x in 0..=init_end {
            let v = src[row + x];
            while let Some(&back) = dq.back() {
                let b = src[row + back];
                if (is_max && b <= v) || (!is_max && b >= v) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(x);
        }
        for x in 0..width {
            let add_x = x + rad;
            if add_x > init_end && add_x < width {
                let v = src[row + add_x];
                while let Some(&back) = dq.back() {
                    let b = src[row + back];
                    if (is_max && b <= v) || (!is_max && b >= v) {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_x);
            }
            let min_x = x.saturating_sub(rad);
            while let Some(&front) = dq.front() {
                if front < min_x {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&front) = dq.front() {
                tmp[row + x] = src[row + front];
            }
        }
    }

    let mut out = vec![0.0_f64; n];
    for x in 0..width {
        dq.clear();
        let init_end = rad.min(height - 1);
        for y in 0..=init_end {
            let v = tmp[y * width + x];
            while let Some(&back) = dq.back() {
                let b = tmp[back * width + x];
                if (is_max && b <= v) || (!is_max && b >= v) {
                    dq.pop_back();
                } else {
                    break;
                }
            }
            dq.push_back(y);
        }
        for y in 0..height {
            let add_y = y + rad;
            if add_y > init_end && add_y < height {
                let v = tmp[add_y * width + x];
                while let Some(&back) = dq.back() {
                    let b = tmp[back * width + x];
                    if (is_max && b <= v) || (!is_max && b >= v) {
                        dq.pop_back();
                    } else {
                        break;
                    }
                }
                dq.push_back(add_y);
            }
            let min_y = y.saturating_sub(rad);
            while let Some(&front) = dq.front() {
                if front < min_y {
                    dq.pop_front();
                } else {
                    break;
                }
            }
            if let Some(&front) = dq.front() {
                out[y * width + x] = tmp[front * width + x];
            }
        }
    }
    out
}

/// Detect strong spatial background non-uniformity (e.g. uneven illumination or cytoplasmic
/// autofluorescence halos) on a 6×6 tile grid and flatten via fast 2×-downsampled `O(W * H)`
/// morphological white top-hat. Leaves uniform-background images untouched.
fn maybe_flatten_uneven_background(
    image: &[f64],
    width: usize,
    height: usize,
    sorted_full: &[f64],
) -> Option<Vec<f64>> {
    if width < 64 || height < 64 || sorted_full.len() < 64 {
        return None;
    }
    let total_span = sorted_full[sorted_full.len() - 1] - sorted_full[0];
    if !total_span.is_finite() || total_span <= 0.0 {
        return None;
    }
    let p10 = quantile_from_sorted(sorted_full, 10.0);
    let p99 = quantile_from_sorted(sorted_full, 99.0);
    let dyn_span = (p99 - p10).max(1e-6 * total_span);

    let gh = (height / 6).max(1);
    let gw = (width / 6).max(1);
    let mut tile_min = f64::INFINITY;
    let mut tile_max = f64::NEG_INFINITY;
    let mut patch = Vec::with_capacity(gh * gw);
    for ty in 0..6 {
        let y0 = ty * gh;
        let y1 = ((ty + 1) * gh).min(height);
        for tx in 0..6 {
            let x0 = tx * gw;
            let x1 = ((tx + 1) * gw).min(width);
            patch.clear();
            for y in y0..y1 {
                let row = y * width;
                for x in x0..x1 {
                    let v = image[row + x];
                    if v.is_finite() {
                        patch.push(v);
                    }
                }
            }
            if !patch.is_empty() {
                patch.sort_by(|a, b| a.total_cmp(b));
                let tp15 = quantile_from_sorted(&patch, 15.0);
                if tp15 < tile_min {
                    tile_min = tp15;
                }
                if tp15 > tile_max {
                    tile_max = tp15;
                }
            }
        }
    }
    if !tile_min.is_finite() || !tile_max.is_finite() {
        return None;
    }
    let bg_nu = (tile_max - tile_min) / dyn_span;
    if bg_nu < 0.22 {
        return None;
    }

    // 2× downsampled separable grey opening (radius = 10 -> 20 px full-res) + smooth Gaussian.
    // Non-finite pixels are seeded with +INFINITY prior to erosion (minimum filter) so they
    // never carve a 0.0 trough / bright subtraction halo into the estimated background.
    let sw = width.div_ceil(2);
    let sh = height.div_ceil(2);
    let mut small = vec![0.0_f64; sw * sh];
    for sy in 0..sh {
        let y = (sy * 2).min(height - 1);
        for sx in 0..sw {
            let x = (sx * 2).min(width - 1);
            let v = image[y * width + x];
            small[sy * sw + sx] = if v.is_finite() { v } else { f64::INFINITY };
        }
    }
    let rad = 10usize.min(sw.min(sh) / 3).max(4);
    let mut eroded = sliding_extrema_2d(&small, sw, sh, rad, false);
    for v in &mut eroded {
        if !v.is_finite() {
            *v = p10;
        }
    }
    let opened = sliding_extrema_2d(&eroded, sw, sh, rad, true);
    let k_bg = gaussian_kernel_1d((rad as f64) * 0.5);
    let bg_s = convolve_separable_2d(&opened, sw, sh, &k_bg, &k_bg);

    // Bilinear upsample back to (width, height) and subtract
    let scale_x = if width > 1 {
        ((sw - 1) as f64) / ((width - 1) as f64)
    } else {
        0.0
    };
    let scale_y = if height > 1 {
        ((sh - 1) as f64) / ((height - 1) as f64)
    } else {
        0.0
    };
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        let fy = (y as f64) * scale_y;
        let y0 = (det_floor(fy) as usize).min(sh - 1);
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - (y0 as f64);
        let row_out = y * width;
        let row0 = y0 * sw;
        let row1 = y1 * sw;
        for x in 0..width {
            let fx = (x as f64) * scale_x;
            let x0 = (det_floor(fx) as usize).min(sw - 1);
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - (x0 as f64);
            let bg_val = (bg_s[row0 + x0] * (1.0 - wx) + bg_s[row0 + x1] * wx) * (1.0 - wy)
                + (bg_s[row1 + x0] * (1.0 - wx) + bg_s[row1 + x1] * wx) * wy;
            let raw = image[row_out + x];
            out[row_out + x] = if raw.is_finite() {
                (raw - bg_val).max(0.0)
            } else {
                f64::NAN
            };
        }
    }
    Some(out)
}

/// Fast 512-bin histogram-accelerated Li minimum cross-entropy threshold with an explicit
/// positive pedestal offset `pedestal` above `base` (stabilizes zero-pedestal 8-bit images).
fn threshold_li_with_pedestal(values: &[f64], base: f64, pedestal: f64) -> Option<f64> {
    const BINS: usize = 512;
    let mut max_s = 0.0_f64;
    let mut count = 0usize;
    for &v in values {
        if v.is_finite() {
            let s = (v - base).max(0.0);
            if s > max_s {
                max_s = s;
            }
            count += 1;
        }
    }
    if count == 0 || max_s <= 0.0 {
        return None;
    }
    let mut hist = [0.0_f64; BINS];
    let inv_span = (BINS as f64) / max_s;
    let mut total_sum = 0.0;
    for &v in values {
        if v.is_finite() {
            let s = (v - base).max(0.0);
            let idx = (det_floor(s * inv_span) as usize).min(BINS - 1);
            hist[idx] += 1.0;
            total_sum += s + pedestal;
        }
    }
    let bin_w = max_s / (BINS as f64);
    let mut centers = [0.0_f64; BINS];
    for (i, c) in centers.iter_mut().enumerate() {
        *c = pedestal + ((i as f64) + 0.5) * bin_w;
    }

    let mut t = total_sum / (count as f64);
    let tol = 1e-4 * max_s;
    let min_sep = (1e-12 * max_s).max(1e-15);
    for _ in 0..100 {
        let mut s_bg = 0.0;
        let mut n_bg = 0.0;
        let mut s_fg = 0.0;
        let mut n_fg = 0.0;
        for i in 0..BINS {
            let c = hist[i];
            if c == 0.0 {
                continue;
            }
            let x = centers[i];
            if x <= t {
                s_bg += c * x;
                n_bg += c;
            } else {
                s_fg += c * x;
                n_fg += c;
            }
        }
        if n_bg <= 0.0 || n_fg <= 0.0 {
            break;
        }
        let mu_bg = s_bg / n_bg;
        let mu_fg = s_fg / n_fg;
        if mu_fg <= mu_bg + min_sep {
            break;
        }
        let next_t = (mu_fg - mu_bg) / (det_ln(mu_fg) - det_ln(mu_bg));
        if det_fabs(next_t - t) <= tol {
            t = next_t;
            break;
        }
        t = next_t;
    }
    Some(base + (t - pedestal))
}

/// 4-connected interior binary hole-filling via border flood-fill (`O(W * H)`).
fn fill_holes_2d(mask: &[bool], width: usize, height: usize) -> Vec<bool> {
    let n = width * height;
    if width < 3 || height < 3 || mask.len() != n {
        return mask.to_vec();
    }
    let mut outside = vec![false; n];
    let mut queue = VecDeque::new();

    for x in 0..width {
        let top = x;
        if !mask[top] && !outside[top] {
            outside[top] = true;
            queue.push_back(top);
        }
        let bot = (height - 1) * width + x;
        if !mask[bot] && !outside[bot] {
            outside[bot] = true;
            queue.push_back(bot);
        }
    }
    for y in 1..height.saturating_sub(1) {
        let left = y * width;
        if !mask[left] && !outside[left] {
            outside[left] = true;
            queue.push_back(left);
        }
        let right = left + width - 1;
        if !mask[right] && !outside[right] {
            outside[right] = true;
            queue.push_back(right);
        }
    }

    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        if cx > 0 {
            let ni = cur - 1;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cx + 1 < width {
            let ni = cur + 1;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cy > 0 {
            let ni = cur - width;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
        if cy + 1 < height {
            let ni = cur + width;
            if !mask[ni] && !outside[ni] {
                outside[ni] = true;
                queue.push_back(ni);
            }
        }
    }

    (0..n).map(|i| mask[i] || !outside[i]).collect()
}

/// Output of 8-connected magic-wand flood-fill region growing with Moore-neighbor outer contour.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MagicWandResult {
    pub width: usize,
    pub height: usize,
    pub mask: Vec<u8>,
    pub area_px: usize,
    /// Bounding box `[x, y, w, h]`.
    pub bbox: [usize; 4],
    /// Ordered outer boundary polygon vertices `[x, y]`.
    pub contour: Vec<[usize; 2]>,
}

/// 8-connected BFS magic-wand flood-fill around `(seed_x, seed_y)` with `|I - I_seed| <= tolerance`,
/// returning binary mask, bounding box, area, and Moore-neighbor traced outer boundary contour.
pub fn magic_wand_flood_fill(
    image: &[f64],
    width: usize,
    height: usize,
    seed_x: usize,
    seed_y: usize,
    tolerance: f64,
) -> EngineResult<MagicWandResult> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}"),
            actual: image.len().to_string(),
        });
    }
    if seed_x >= width || seed_y >= height {
        return Err(EngineError::InvalidInput(format!(
            "seed ({seed_x}, {seed_y}) outside {width}x{height}"
        )));
    }
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(EngineError::InvalidInput(
            "tolerance must be finite and >= 0".into(),
        ));
    }
    let seed_idx = seed_y * width + seed_x;
    let seed_val = image[seed_idx];
    if !seed_val.is_finite() {
        return Err(EngineError::InvalidInput(
            "seed pixel value is non-finite".into(),
        ));
    }

    let n = width * height;
    let mut mask = vec![0u8; n];
    let mut queue = VecDeque::new();
    mask[seed_idx] = 1;
    queue.push_back(seed_idx);

    let mut min_x = seed_x;
    let mut max_x = seed_x;
    let mut min_y = seed_y;
    let mut max_y = seed_y;
    let mut area_px = 0usize;

    while let Some(cur) = queue.pop_front() {
        let cx = cur % width;
        let cy = cur / width;
        area_px += 1;
        min_x = min_x.min(cx);
        max_x = max_x.max(cx);
        min_y = min_y.min(cy);
        max_y = max_y.max(cy);

        for dy in -1isize..=1 {
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = cx as isize + dx;
                let ny = cy as isize + dy;
                if nx < 0 || ny < 0 || (nx as usize) >= width || (ny as usize) >= height {
                    continue;
                }
                let nidx = (ny as usize) * width + (nx as usize);
                if mask[nidx] == 0 {
                    let v = image[nidx];
                    if v.is_finite() && det_fabs(v - seed_val) <= tolerance {
                        mask[nidx] = 1;
                        queue.push_back(nidx);
                    }
                }
            }
        }
    }

    // Moore-neighbor outer contour trace starting at top-most, left-most foreground pixel
    let mut start = None;
    'find_start: for y in min_y..=max_y {
        for x in min_x..=max_x {
            if mask[y * width + x] > 0 {
                start = Some((x, y));
                break 'find_start;
            }
        }
    }
    let mut contour = Vec::new();
    if let Some((sx, sy)) = start {
        // Clockwise Moore neighborhood: W, NW, N, NE, E, SE, S, SW
        const DIRS: [(isize, isize); 8] = [
            (-1, 0),
            (-1, -1),
            (0, -1),
            (1, -1),
            (1, 0),
            (1, 1),
            (0, 1),
            (-1, 1),
        ];
        contour.push([sx, sy]);
        let mut cx = sx;
        let mut cy = sy;
        // Entered from West (dir 0) since (sx, sy) is top-most then left-most
        let mut backtrack_dir = 0usize;
        let max_steps = (area_px * 4 + 16).min(width * height * 4);
        for _ in 0..max_steps {
            let mut found = None;
            for step in 0..8 {
                let d = (backtrack_dir + 1 + step) % 8;
                let nx = cx as isize + DIRS[d].0;
                let ny = cy as isize + DIRS[d].1;
                if nx >= 0
                    && ny >= 0
                    && (nx as usize) < width
                    && (ny as usize) < height
                    && mask[(ny as usize) * width + (nx as usize)] > 0
                {
                    found = Some((nx as usize, ny as usize, d));
                    break;
                }
            }
            match found {
                Some((nx, ny, d)) => {
                    if nx == sx && ny == sy && contour.len() > 2 {
                        break;
                    }
                    cx = nx;
                    cy = ny;
                    // Opposite direction of move `d` is `(d + 4) % 8`
                    backtrack_dir = (d + 4) % 8;
                    if contour.last() != Some(&[cx, cy]) {
                        contour.push([cx, cy]);
                    }
                    if cx == sx && cy == sy {
                        break;
                    }
                }
                None => break,
            }
        }
    }

    Ok(MagicWandResult {
        width,
        height,
        mask,
        area_px,
        bbox: [min_x, min_y, max_x - min_x + 1, max_y - min_y + 1],
        contour,
    })
}

/// Exact continuous unit-square pixel convex-hull solidity (`area_px / hull_area` in `(0, 1]`)
/// via Andrew's monotone chain on row extremes (pure `i64` arithmetic, O(h log h), 0-bit drift).
fn pixel_hull_solidity_2d(mask: &[bool], width: usize, height: usize) -> f64 {
    let mut area: usize = 0;
    let mut pts: Vec<(i64, i64)> = Vec::with_capacity(height * 4);
    for y in 0..height {
        let row = y * width;
        let mut first = usize::MAX;
        let mut last = 0usize;
        for x in 0..width {
            if mask[row + x] {
                area += 1;
                if first == usize::MAX {
                    first = x;
                }
                last = x;
            }
        }
        if first != usize::MAX {
            let x0 = first as i64;
            let x1 = (last + 1) as i64;
            let y0 = y as i64;
            let y1 = y0 + 1;
            pts.push((x0, y0));
            pts.push((x0, y1));
            pts.push((x1, y0));
            pts.push((x1, y1));
        }
    }
    if area < 4 {
        return 1.0;
    }
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return 1.0;
    }

    #[inline]
    fn cross_i64(o: (i64, i64), a: (i64, i64), b: (i64, i64)) -> i64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }

    let mut lower: Vec<(i64, i64)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross_i64(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i64, i64)> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_i64(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend_from_slice(&upper);
    let nh = lower.len();
    if nh < 3 {
        return 1.0;
    }
    let mut area2: i64 = 0;
    for i in 0..nh {
        let p1 = lower[i];
        let p2 = lower[(i + 1) % nh];
        area2 += p1.0 * p2.1 - p2.0 * p1.1;
    }
    let hull_area = 0.5 * (area2.unsigned_abs() as f64);
    ((area as f64) / hull_area.max(1.0)).min(1.0)
}

/// Complete H-maxima distance-transform watershed nuclear segmentation returning `(labels, object_count)`.
///
/// When called with default automatic parameters (`manual_threshold: None`, `ThresholdMethod::Otsu`,
/// `h_maxima_h == 1.5`, `edt_smooth_sigma == 1.0`), activates adaptive fluorescence hardening:
/// - Blank / background-only field rejection (avoids thresholding camera noise on empty wells)
/// - Conditional 2×-downsampled morphological white top-hat when background varies strongly spatially
/// - Sparse-safe hyper-bright debris capping + skewness-adaptive Otsu / pedestal-Li thresholding
///   with background-flood protection
/// - 4-connected interior hole filling + scale-adaptive EDT smoothing & H-maxima prominence
///   with log-compressed intensity modulation and isolated-component peak fallback
///
/// Explicit `manual_threshold`, non-Otsu `threshold_method`, or custom `h_maxima_h` /
/// `edt_smooth_sigma` values are strictly honored.
pub fn segment_nuclei_watershed(
    image: &[f64],
    width: usize,
    height: usize,
    params: &NucleiWatershedParams,
) -> EngineResult<(Vec<u32>, u32)> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: image.len().to_string(),
        });
    };
    if width == 0 || height == 0 || image.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if let Some(t) = params.manual_threshold {
        if !t.is_finite() {
            return Err(EngineError::InvalidInput(
                "manual_threshold must be finite".into(),
            ));
        }
    }
    if !params.h_maxima_h.is_finite() || params.h_maxima_h < 0.0 {
        return Err(EngineError::InvalidInput(
            "h_maxima_h must be finite and >= 0".into(),
        ));
    }
    if !params.edt_smooth_sigma.is_finite()
        || params.edt_smooth_sigma < 0.0
        || params.edt_smooth_sigma > 128.0
    {
        return Err(EngineError::InvalidInput(
            "edt_smooth_sigma must be finite and in [0, 128]".into(),
        ));
    }

    let default_params = NucleiWatershedParams::default();
    let use_smart_auto_thresh =
        params.manual_threshold.is_none() && params.threshold_method == ThresholdMethod::Otsu;
    let use_adaptive_watershed = params.manual_threshold.is_none()
        && det_fabs(params.h_maxima_h - default_params.h_maxima_h) < 1e-9
        && det_fabs(params.edt_smooth_sigma - default_params.edt_smooth_sigma) < 1e-9;

    let mut work_owned: Option<Vec<f64>> = None;
    let mut work_cap_owned: Option<Vec<f64>> = None;

    let thresh = if let Some(t) = params.manual_threshold {
        t
    } else if use_smart_auto_thresh {
        let mut sorted_raw: Vec<f64> = image.iter().copied().filter(|v| v.is_finite()).collect();
        if sorted_raw.is_empty() {
            return Err(EngineError::EmptyData(
                "cannot threshold empty or non-finite data".into(),
            ));
        }
        sorted_raw.sort_by(|a, b| a.total_cmp(b));
        if sorted_raw[0] >= sorted_raw[sorted_raw.len() - 1] {
            return Err(EngineError::EmptyData(
                "cannot threshold empty or constant data".into(),
            ));
        }
        if is_blank_fluorescence_field(&sorted_raw) {
            return Ok((vec![0u32; n], 0));
        }

        let bg_flat = if let Some(flat) =
            maybe_flatten_uneven_background(image, width, height, &sorted_raw)
        {
            work_owned = Some(flat);
            true
        } else {
            false
        };
        let work_slice: &[f64] = work_owned.as_deref().unwrap_or(image);

        let mut sorted_work: Vec<f64> = if bg_flat {
            let mut v: Vec<f64> = work_slice
                .iter()
                .copied()
                .filter(|x| x.is_finite())
                .collect();
            v.sort_by(|a, b| a.total_cmp(b));
            v
        } else {
            sorted_raw
        };
        if sorted_work.is_empty() || sorted_work[0] >= sorted_work[sorted_work.len() - 1] {
            return Ok((vec![0u32; n], 0));
        }

        let cap = compute_safe_debris_cap(&sorted_work);
        if let Some(hi) = cap {
            work_cap_owned = Some(
                work_slice
                    .iter()
                    .map(|&v| if v.is_finite() { v.min(hi) } else { v })
                    .collect(),
            );
            for v in &mut sorted_work {
                if *v > hi {
                    *v = hi;
                }
            }
        }
        let work_cap_slice: &[f64] = work_cap_owned.as_deref().unwrap_or(work_slice);

        let wmin = sorted_work[0];
        let wmax = sorted_work[sorted_work.len() - 1];
        let p10 = quantile_from_sorted(&sorted_work, 10.0);
        let p50 = quantile_from_sorted(&sorted_work, 50.0);
        let p99 = quantile_from_sorted(&sorted_work, 99.0);
        let total_span = (wmax - wmin).max(1e-12);

        let t_o = threshold_otsu(work_cap_slice)?;
        let inv_n = 1.0 / (sorted_work.len() as f64);
        let fg_o_cnt = sorted_work.partition_point(|&v| v <= t_o);

        // Estimate background median & spread from the lower Otsu mode when sufficiently
        // populated so dense/confluent nuclear fields (>25% fg) do not inflate `bg_sigma`.
        let (bg_med, bg_sigma) = if fg_o_cnt >= 32 {
            let bg_slice = &sorted_work[..fg_o_cnt];
            (
                quantile_from_sorted(bg_slice, 50.0),
                robust_bg_sigma_from_sorted(bg_slice, total_span),
            )
        } else {
            (p50, robust_bg_sigma_from_sorted(&sorted_work, total_span))
        };

        let span = (p99 - p10).max(0.5 * (wmax - p10)).max(1e-6 * total_span);
        let ped = (0.15 * span).max(2.0 * bg_sigma);
        let t_l = threshold_li_with_pedestal(work_cap_slice, p10, ped).unwrap_or(t_o);

        let fg_l_cnt = sorted_work.partition_point(|&v| v <= t_l);
        let fg_o_len = sorted_work.len().saturating_sub(fg_o_cnt);
        let fg_o = (fg_o_len as f64) * inv_n;
        let fg_l = (sorted_work.len().saturating_sub(fg_l_cnt) as f64) * inv_n;
        let flood_ratio = fg_l / fg_o.max(1e-5);

        // Genuine high-DR dim-nuclei rescue: when linear Otsu only captures bright mitotic
        // nuclei while Li sits cleanly (> 6 sigma) above the lower-mode background median and
        // recovers a realistic (2.5%..=55%) nuclear population without background flooding.
        let clean_high_dr_rescue =
            !bg_flat && t_l > bg_med + 6.0 * bg_sigma && (0.025..=0.55).contains(&fg_l);
        let mut w_li = if (fg_o < 0.015 || flood_ratio > 3.0) && !clean_high_dr_rescue {
            0.0
        } else if clean_high_dr_rescue && (fg_o < 0.015 || flood_ratio > 2.5) {
            1.0
        } else {
            let fg_slice = &sorted_work[fg_o_cnt..];
            let mut w = if fg_slice.len() >= 32 {
                let fg_p50 = quantile_from_sorted(fg_slice, 50.0);
                let fg_p95 = quantile_from_sorted(fg_slice, 95.0);
                let skew = (fg_p95 - t_o) / (fg_p50 - t_o).max(1e-6 * total_span);
                ((skew - 1.3) / 1.5).clamp(0.60, 1.0)
            } else {
                0.60
            };
            if flood_ratio > 2.0 && !clean_high_dr_rescue {
                w *= ((3.0 - flood_ratio) / 1.0).max(0.0);
            }
            if bg_flat {
                w = w.min(0.40);
            }
            w
        };
        if !w_li.is_finite() {
            w_li = 0.0;
        }
        w_li * t_l + (1.0 - w_li) * t_o
    } else {
        robust_auto_threshold(image, params.threshold_method)?
    };

    let work_slice: &[f64] = work_owned.as_deref().unwrap_or(image);
    let raw_mask: Vec<bool> = work_slice
        .iter()
        .map(|&v| v.is_finite() && v > thresh)
        .collect();
    if !raw_mask.iter().any(|&m| m) {
        return Ok((vec![0u32; n], 0));
    }

    let mask = if use_adaptive_watershed {
        fill_holes_2d(&raw_mask, width, height)
    } else {
        raw_mask
    };

    let dist = euclidean_distance_transform_2d(&mask, width, height);

    let mut adaptive_char_r = 0.0_f64;
    let mut adaptive_ispan = 0.0_f64;
    let mut adaptive_use_int = false;
    let work_cap_slice: &[f64] = work_cap_owned.as_deref().unwrap_or(work_slice);

    let (surface, h_eff) = if use_adaptive_watershed {
        let mut dist_fg: Vec<f64> = (0..n).filter(|&i| mask[i]).map(|i| dist[i]).collect();
        dist_fg.sort_by(|a, b| a.total_cmp(b));
        let char_r = (2.0 * quantile_from_sorted(&dist_fg, 75.0)).clamp(2.0, 40.0);
        adaptive_char_r = char_r;
        let sigma = (0.07 * char_r).clamp(0.4, 2.5);
        let h_base = (0.075 * char_r).clamp(0.35, 3.0);

        let k_edt = gaussian_kernel_1d(sigma);
        let dist_smooth = convolve_separable_2d(&dist, width, height, &k_edt, &k_edt);

        // Log-compressed intensity modulation deepens valleys between touching fluorescent nuclei
        // while remaining a no-op on flat uniform synthetic masks (`ispan <= 1e-6 * work_span`).
        let mut fg_int: Vec<f64> = (0..n)
            .filter(|&i| mask[i] && work_cap_slice[i].is_finite())
            .map(|i| work_cap_slice[i])
            .collect();
        fg_int.sort_by(|a, b| a.total_cmp(b));
        let ip10 = quantile_from_sorted(&fg_int, 10.0);
        let ip95 = quantile_from_sorted(&fg_int, 95.0);
        let ispan = ip95 - ip10;
        let mut w_min_all = f64::INFINITY;
        let mut w_max_all = f64::NEG_INFINITY;
        for &v in work_cap_slice {
            if v.is_finite() {
                if v < w_min_all {
                    w_min_all = v;
                }
                if v > w_max_all {
                    w_max_all = v;
                }
            }
        }
        let work_span = (w_max_all - w_min_all).max(f64::MIN_POSITIVE);

        if ispan > 1e-6 * work_span {
            adaptive_ispan = ispan;
            adaptive_use_int = true;
            let ibeta = 0.55_f64;
            let inv_ln6 = 1.0 / det_ln(6.0);
            let mut inorm = vec![0.0_f64; n];
            for i in 0..n {
                let v = work_cap_slice[i];
                if v.is_finite() {
                    let u = ((v - ip10) / ispan).clamp(0.0, 1.0);
                    inorm[i] = det_ln(1.0 + 5.0 * u) * inv_ln6;
                }
            }
            let k_int = gaussian_kernel_1d(sigma.max(0.7));
            let inorm_s = convolve_separable_2d(&inorm, width, height, &k_int, &k_int);
            let mut surf = vec![0.0_f64; n];
            for i in 0..n {
                surf[i] = dist_smooth[i] * (1.0 + ibeta * inorm_s[i]);
            }
            (surf, h_base * (1.0 + 0.35 * ibeta))
        } else {
            (dist_smooth, h_base)
        }
    } else {
        let dist_smooth = if params.edt_smooth_sigma > 0.1 {
            let k = gaussian_kernel_1d(params.edt_smooth_sigma);
            convolve_separable_2d(&dist, width, height, &k, &k)
        } else {
            dist.clone()
        };
        (dist_smooth, params.h_maxima_h)
    };

    let mut seeds_mask = h_maxima_2d(&surface, width, height, h_eff);
    if use_adaptive_watershed {
        for i in 0..n {
            if !mask[i] {
                seeds_mask[i] = false;
            }
        }
    }
    let (mut markers, mut next_m) = connected_components_2d(&seeds_mask, width, height);

    // Guarantee every isolated foreground component with area >= min_area_px receives at least
    // one peak marker so tiny nuclei with peak EDT < h_eff are never silently dropped.
    // Also estimate the single-nucleus reference area from compact isolated CCs for clump rescue.
    let mut compact_cc_areas: Vec<f64> = Vec::new();
    if use_adaptive_watershed {
        let (cc_labels, cc_count) = connected_components_2d(&mask, width, height);
        let cc_n = cc_count as usize;
        let mut cc_has_seed = vec![false; cc_n + 1];
        let mut cc_area = vec![0usize; cc_n + 1];
        let mut cc_rmax = vec![0.0_f64; cc_n + 1];
        let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, f64::NEG_INFINITY); cc_n + 1];
        for i in 0..n {
            let c = cc_labels[i] as usize;
            if c > 0 {
                cc_area[c] += 1;
                if dist[i] > cc_rmax[c] {
                    cc_rmax[c] = dist[i];
                }
                if markers[i] > 0 {
                    cc_has_seed[c] = true;
                }
                if surface[i] > cc_peak[c].1 {
                    cc_peak[c] = (i, surface[i]);
                }
            }
        }
        for c in 1..=cc_n {
            if !cc_has_seed[c] && cc_area[c] >= params.min_area_px && cc_peak[c].0 != usize::MAX {
                next_m += 1;
                markers[cc_peak[c].0] = next_m;
            }
            let a_f = cc_area[c] as f64;
            let rm = cc_rmax[c];
            if cc_area[c] >= params.min_area_px && rm >= 1.5 && a_f <= 2.2 * PI * rm * rm {
                compact_cc_areas.push(a_f);
            }
        }
    }

    let neg_surface: Vec<f64> = surface.iter().map(|&d| -d).collect();
    let mut raw_labels = watershed_2d(&neg_surface, &markers, &mask, width, height);

    // Solidity-and-area-gated self-verifying Pass-2 clump splitting:
    // Strictly protects convex single nuclei (including large G2 nuclei) and small/noisy
    // singletons while recursively splitting concave multi-nucleus clumps at the single-nucleus
    // spatial scale `r_single` whenever the split produces genuine convexity gain.
    if use_adaptive_watershed && next_m > 0 {
        let mut p1_counts = vec![0usize; (next_m as usize) + 1];
        for &l in &raw_labels {
            if l > 0 {
                p1_counts[l as usize] += 1;
            }
        }
        let mut p1_valid: Vec<f64> = p1_counts
            .iter()
            .skip(1)
            .filter(|&&c| c >= params.min_area_px)
            .map(|&c| c as f64)
            .collect();
        let a_single_est = if compact_cc_areas.len() >= 3 {
            median_in_place_f64(&mut compact_cc_areas)
        } else {
            PI * (0.5 * adaptive_char_r) * (0.5 * adaptive_char_r)
        };
        let mut ref_area = if p1_valid.len() >= 3 {
            median_in_place_f64(&mut p1_valid)
        } else {
            a_single_est
        };
        if compact_cc_areas.len() >= 3 {
            ref_area = ref_area.min(a_single_est);
        }
        let r_single = det_sqrt(ref_area.max(12.0) / PI);
        let min_piece_area = params
            .min_area_px
            .max(det_floor(0.28 * ref_area).max(0.0) as usize);
        let min_clump_area = (1.40 * ref_area).max(30.0);
        let inv_ln6 = 1.0 / det_ln(6.0);

        let mut cur_max_lbl = next_m;
        for _pass in 0..3 {
            let max_u = cur_max_lbl as usize;
            let mut l_area = vec![0usize; max_u + 1];
            let mut l_x0 = vec![width; max_u + 1];
            let mut l_x1 = vec![0usize; max_u + 1];
            let mut l_y0 = vec![height; max_u + 1];
            let mut l_y1 = vec![0usize; max_u + 1];
            for y in 0..height {
                let row = y * width;
                for x in 0..width {
                    let l = raw_labels[row + x] as usize;
                    if l > 0 {
                        l_area[l] += 1;
                        if x < l_x0[l] {
                            l_x0[l] = x;
                        }
                        if x + 1 > l_x1[l] {
                            l_x1[l] = x + 1;
                        }
                        if y < l_y0[l] {
                            l_y0[l] = y;
                        }
                        if y + 1 > l_y1[l] {
                            l_y1[l] = y + 1;
                        }
                    }
                }
            }

            let mut any_split = false;
            for lid in 1..=max_u {
                let area = l_area[lid];
                if (area as f64) < min_clump_area {
                    continue;
                }
                let x0 = l_x0[lid];
                let x1 = l_x1[lid];
                let y0 = l_y0[lid];
                let y1 = l_y1[lid];
                let bw = x1 - x0;
                let bh = y1 - y0;
                let lid_u32 = lid as u32;
                let mut sub_m = vec![false; bw * bh];
                for sy in 0..bh {
                    let gr = (y0 + sy) * width + x0;
                    let sr = sy * bw;
                    for sx in 0..bw {
                        if raw_labels[gr + sx] == lid_u32 {
                            sub_m[sr + sx] = true;
                        }
                    }
                }
                let sol = pixel_hull_solidity_2d(&sub_m, bw, bh);
                let huge_clump = (area as f64) > 2.5 * ref_area && sol < 0.94;
                if sol >= 0.90 && !huge_clump {
                    continue;
                }

                // 1-px padded local mask for clean boundary EDT inside this concave clump.
                let pw = bw + 2;
                let ph = bh + 2;
                let mut pad_m = vec![false; pw * ph];
                for sy in 0..bh {
                    let sr = sy * bw;
                    let pr = (sy + 1) * pw + 1;
                    pad_m[pr..pr + bw].copy_from_slice(&sub_m[sr..sr + bw]);
                }
                let pad_dist = euclidean_distance_transform_2d(&pad_m, pw, ph);
                let mut ldist = vec![0.0_f64; bw * bh];
                let mut lrmax = 0.0_f64;
                for sy in 0..bh {
                    let pr = (sy + 1) * pw + 1;
                    let sr = sy * bw;
                    for sx in 0..bw {
                        let d = pad_dist[pr + sx];
                        ldist[sr + sx] = d;
                        if d > lrmax {
                            lrmax = d;
                        }
                    }
                }
                if lrmax < 1.5 {
                    continue;
                }

                let r_loc = lrmax.min(r_single);
                let lsig = (0.05 * (2.0 * r_loc)).clamp(0.35, 1.5);
                let k_ld = gaussian_kernel_1d(lsig);
                let ldist_s = convolve_separable_2d(&ldist, bw, bh, &k_ld, &k_ld);

                let lsurf = if adaptive_use_int {
                    let mut cv = Vec::with_capacity(area);
                    for sy in 0..bh {
                        let gr = (y0 + sy) * width + x0;
                        let sr = sy * bw;
                        for sx in 0..bw {
                            if sub_m[sr + sx] {
                                let v = work_cap_slice[gr + sx];
                                if v.is_finite() {
                                    cv.push(v);
                                }
                            }
                        }
                    }
                    if cv.len() >= 4 {
                        cv.sort_by(|a, b| a.total_cmp(b));
                        let c10 = quantile_from_sorted(&cv, 10.0);
                        let c95 = quantile_from_sorted(&cv, 95.0);
                        let cspan = (c95 - c10).max(0.12 * adaptive_ispan);
                        let mut cu_log = vec![0.0_f64; bw * bh];
                        for sy in 0..bh {
                            let gr = (y0 + sy) * width + x0;
                            let sr = sy * bw;
                            for sx in 0..bw {
                                let v = work_cap_slice[gr + sx];
                                if v.is_finite() {
                                    let u = ((v - c10) / cspan).clamp(0.0, 1.0);
                                    cu_log[sr + sx] = det_ln(1.0 + 5.0 * u) * inv_ln6;
                                }
                            }
                        }
                        let k_ci = gaussian_kernel_1d(lsig.max(0.5));
                        let cin = convolve_separable_2d(&cu_log, bw, bh, &k_ci, &k_ci);
                        let mut s = vec![0.0_f64; bw * bh];
                        for i in 0..(bw * bh) {
                            if sub_m[i] {
                                s[i] = ldist_s[i] * (1.0 + 0.65 * cin[i]);
                            }
                        }
                        s
                    } else {
                        let mut s = vec![0.0_f64; bw * bh];
                        for i in 0..(bw * bh) {
                            if sub_m[i] {
                                s[i] = ldist_s[i];
                            }
                        }
                        s
                    }
                } else {
                    let mut s = vec![0.0_f64; bw * bh];
                    for i in 0..(bw * bh) {
                        if sub_m[i] {
                            s[i] = ldist_s[i];
                        }
                    }
                    s
                };

                let lh = (0.30 * h_eff.min(0.09 * (2.0 * r_loc))).max(0.16);
                let mut lhmax = h_maxima_2d(&lsurf, bw, bh, lh);
                for i in 0..(bw * bh) {
                    if !sub_m[i] {
                        lhmax[i] = false;
                    }
                }
                let (lm, nlm) = connected_components_2d(&lhmax, bw, bh);
                if nlm < 2 {
                    continue;
                }
                let neg_lsurf: Vec<f64> = lsurf.iter().map(|&v| -v).collect();
                let sub_ws = watershed_2d(&neg_lsurf, &lm, &sub_m, bw, bh);
                let mut sub_areas = vec![0usize; (nlm as usize) + 1];
                for &sl in &sub_ws {
                    if sl > 0 {
                        sub_areas[sl as usize] += 1;
                    }
                }
                let valid_pieces: Vec<usize> = (1..=(nlm as usize))
                    .filter(|&k| sub_areas[k] >= min_piece_area)
                    .collect();
                if valid_pieces.len() < 2 {
                    continue;
                }

                let mut w_sol = 0.0_f64;
                let mut tot_a = 0usize;
                let mut piece_mask = vec![false; bw * bh];
                for &k in &valid_pieces {
                    let ku = k as u32;
                    for i in 0..(bw * bh) {
                        piece_mask[i] = sub_ws[i] == ku;
                    }
                    let pa = sub_areas[k];
                    w_sol += (pa as f64) * pixel_hull_solidity_2d(&piece_mask, bw, bh);
                    tot_a += pa;
                }
                let mean_sol = w_sol / (tot_a.max(1) as f64);
                let req_gain = if huge_clump { 0.015 } else { 0.025 };
                if mean_sol >= sol + req_gain && (tot_a as f64) >= 0.85 * (area as f64) {
                    let mut piece_id_map = vec![0u32; (nlm as usize) + 1];
                    for (idx_k, &k) in valid_pieces.iter().enumerate() {
                        piece_id_map[k] = if idx_k == 0 {
                            lid_u32
                        } else {
                            cur_max_lbl += 1;
                            cur_max_lbl
                        };
                    }
                    for sy in 0..bh {
                        let gr = (y0 + sy) * width + x0;
                        let sr = sy * bw;
                        for sx in 0..bw {
                            if sub_m[sr + sx] {
                                let sl = sub_ws[sr + sx] as usize;
                                raw_labels[gr + sx] = piece_id_map[sl];
                            }
                        }
                    }
                    any_split = true;
                }
            }
            if !any_split {
                break;
            }
        }
    }

    // Filter tiny objects and compact label IDs to 1..=K
    let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &l in &raw_labels {
        if l > 0 {
            *areas.entry(l).or_insert(0) += 1;
        }
    }
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    let mut next_id = 0u32;
    for (id, area) in areas {
        if area >= params.min_area_px {
            next_id += 1;
            remap.insert(id, next_id);
        }
    }
    let labels: Vec<u32> = raw_labels
        .into_iter()
        .map(|l| remap.get(&l).copied().unwrap_or(0))
        .collect();
    Ok((labels, next_id))
}

#[derive(Clone, Copy, Debug)]
struct VoronoiEntry {
    dist_sq: u64,
    idx: usize,
    seed_x: u32,
    seed_y: u32,
    label: u32,
}

impl PartialEq for VoronoiEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist_sq == other.dist_sq && self.label == other.label && self.idx == other.idx
    }
}
impl Eq for VoronoiEntry {}
impl PartialOrd for VoronoiEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for VoronoiEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist_sq
            .cmp(&self.dist_sq)
            .then_with(|| other.label.cmp(&self.label))
            .then_with(|| other.idx.cmp(&self.idx))
    }
}

/// Multi-source exact Euclidean Voronoi expansion from nuclear labels `nuc_labels`, producing
/// `(whole_cell_labels, cytoplasmic_ring_labels)` bounded by `[gap_um, gap_um + ring_width_um]`
/// and optionally intersected with `foreground_mask`.
#[allow(clippy::too_many_arguments)]
pub fn voronoi_cytoplasmic_rings(
    nuc_labels: &[u32],
    width: usize,
    height: usize,
    pixel_size_um: f64,
    gap_um: f64,
    ring_width_um: f64,
    foreground_mask: Option<&[bool]>,
) -> EngineResult<(Vec<u32>, Vec<u32>)> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} (overflow)", width, height),
            actual: nuc_labels.len().to_string(),
        });
    };
    if width == 0 || height == 0 || nuc_labels.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: nuc_labels.len().to_string(),
        });
    }
    if let Some(m) = foreground_mask {
        if m.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: m.len().to_string(),
            });
        }
    }
    if !pixel_size_um.is_finite()
        || pixel_size_um <= 0.0
        || !gap_um.is_finite()
        || gap_um < 0.0
        || !ring_width_um.is_finite()
        || ring_width_um <= 0.0
    {
        return Err(EngineError::CalibrationError(
            "pixel_size_um and ring_width_um must be finite and > 0, and gap_um must be finite and >= 0".into(),
        ));
    }
    let gap_px = gap_um / pixel_size_um;
    let outer_px = (gap_um + ring_width_um) / pixel_size_um;
    let gap_sq = gap_px * gap_px;
    let outer_sq = outer_px * outer_px;
    let outer_sq_u64 = det_ceil(outer_sq) as u64;

    let mut best_d2 = vec![u64::MAX; n];
    let mut voronoi_label = vec![0u32; n];
    let mut heap = BinaryHeap::new();

    // Seed from nuclear boundary pixels (or all nuclear pixels)
    for y in 0..height {
        for x in 0..width {
            let idx = y * width + x;
            let lbl = nuc_labels[idx];
            if lbl > 0 {
                best_d2[idx] = 0;
                voronoi_label[idx] = lbl;
                // Only push boundary pixels to keep heap lean
                let is_boundary = x == 0
                    || x + 1 == width
                    || y == 0
                    || y + 1 == height
                    || nuc_labels[idx - 1] != lbl
                    || nuc_labels[idx + 1] != lbl
                    || nuc_labels[idx - width] != lbl
                    || nuc_labels[idx + width] != lbl;
                if is_boundary {
                    heap.push(VoronoiEntry {
                        dist_sq: 0,
                        idx,
                        seed_x: x as u32,
                        seed_y: y as u32,
                        label: lbl,
                    });
                }
            }
        }
    }

    while let Some(cur) = heap.pop() {
        if cur.dist_sq > best_d2[cur.idx] || cur.dist_sq > outer_sq_u64 {
            continue;
        }
        let cx = cur.idx % width;
        let cy = cur.idx / width;
        for dy in -1isize..=1 {
            let ny = cy as isize + dy;
            if ny < 0 || ny >= height as isize {
                continue;
            }
            for dx in -1isize..=1 {
                if dx == 0 && dy == 0 {
                    continue;
                }
                let nx = cx as isize + dx;
                if nx < 0 || nx >= width as isize {
                    continue;
                }
                let nidx = (ny as usize) * width + (nx as usize);
                if nuc_labels[nidx] > 0 {
                    continue;
                }
                let ddx = (nx as i64) - (cur.seed_x as i64);
                let ddy = (ny as i64) - (cur.seed_y as i64);
                let d2 = (ddx * ddx + ddy * ddy) as u64;
                if d2 <= outer_sq_u64 && d2 < best_d2[nidx] {
                    best_d2[nidx] = d2;
                    voronoi_label[nidx] = cur.label;
                    heap.push(VoronoiEntry {
                        dist_sq: d2,
                        idx: nidx,
                        seed_x: cur.seed_x,
                        seed_y: cur.seed_y,
                        label: cur.label,
                    });
                }
            }
        }
    }

    let mut whole_cell = vec![0u32; n];
    let mut cyto_ring = vec![0u32; n];
    for i in 0..n {
        let fg_ok = foreground_mask.map(|m| m[i]).unwrap_or(true);
        if nuc_labels[i] > 0 {
            whole_cell[i] = nuc_labels[i];
        } else if voronoi_label[i] > 0 && fg_ok {
            let d2_f = best_d2[i] as f64;
            if d2_f <= outer_sq {
                whole_cell[i] = voronoi_label[i];
                let past_gap = if gap_px > 0.0 {
                    d2_f > gap_sq
                } else {
                    d2_f >= 0.0
                };
                if past_gap {
                    cyto_ring[i] = voronoi_label[i];
                }
            }
        }
    }

    Ok((whole_cell, cyto_ring))
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NcTranslocationCell {
    pub cell_id: u32,
    pub nuc_area_px: usize,
    pub cyto_area_px: usize,
    pub nuc_median: f64,
    pub cyto_median: f64,
    pub nuc_trimmed_mean: f64,
    pub cyto_trimmed_mean: f64,
    pub nc_ratio: Option<f64>,
    pub log2_nc_ratio: Option<f64>,
    pub nci: Option<f64>,
}

/// Compute Nuclear/Cytoplasmic (N/C) translocation ratios per cell after subtracting `local_bg`.
pub fn compute_nc_translocation(
    signal: &[f64],
    nuc_labels: &[u32],
    cyto_labels: &[u32],
    local_bg: f64,
) -> EngineResult<Vec<NcTranslocationCell>> {
    let n = signal.len();
    if nuc_labels.len() != n || cyto_labels.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: format!("{}/{}", nuc_labels.len(), cyto_labels.len()),
        });
    }
    if !local_bg.is_finite() {
        return Err(EngineError::InvalidInput("local_bg must be finite".into()));
    }
    if signal.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "compute_nc_translocation requires finite signal values".into(),
        ));
    }
    let mut nuc_vals: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    let mut cyto_vals: BTreeMap<u32, Vec<f64>> = BTreeMap::new();
    for i in 0..n {
        let v = signal[i];
        if nuc_labels[i] > 0 {
            nuc_vals.entry(nuc_labels[i]).or_default().push(v);
        }
        if cyto_labels[i] > 0 {
            cyto_vals.entry(cyto_labels[i]).or_default().push(v);
        }
    }

    let eps = 1e-6_f64;
    let mut out = Vec::with_capacity(nuc_vals.len());
    for (cell_id, nv) in nuc_vals {
        let cv = cyto_vals.get(&cell_id).map(|v| v.as_slice()).unwrap_or(&[]);
        let nm = median_f64(&nv).unwrap_or(0.0);
        let cm = median_f64(cv).unwrap_or(0.0);
        let nt = trimmed_mean_f64(&nv, 0.10).unwrap_or(nm);
        let ct = trimmed_mean_f64(cv, 0.10).unwrap_or(cm);
        let (nc_ratio, log2_nc_ratio, nci) = if cv.is_empty() {
            (None, None, None)
        } else {
            let net_n = nm - local_bg;
            let net_c = cm - local_bg;
            if net_c <= eps {
                // Cytoplasm net signal is at or below background/noise floor:
                // N/C ratio is indeterminate (never divide by 1e-6 to emit 1e7).
                let nci_val = if net_n > eps { Some(1.0) } else { None };
                (None, None, nci_val)
            } else if net_n <= eps {
                // Nuclear signal at or below background while cytoplasm is positive.
                (Some(0.0), None, Some(-1.0))
            } else {
                let ratio = net_n / net_c;
                (
                    Some(ratio),
                    Some(det_log2(ratio)),
                    Some((net_n - net_c) / (net_n + net_c)),
                )
            }
        };
        out.push(NcTranslocationCell {
            cell_id,
            nuc_area_px: nv.len(),
            cyto_area_px: cv.len(),
            nuc_median: nm,
            cyto_median: cm,
            nuc_trimmed_mean: nt,
            cyto_trimmed_mean: ct,
            nc_ratio,
            log2_nc_ratio,
            nci,
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// 8. Calibrated Multi-Pixel Line Profiles & Time-Lapse Kymographs
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LineProfileResult {
    pub pixel_size_um: f64,
    pub total_length_um: f64,
    pub distances_um: Vec<f64>,
    pub mean: Vec<f64>,
    pub std_dev: Vec<f64>,
    pub min: Vec<f64>,
    pub max: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KymographResult {
    pub num_frames: usize,
    pub num_spatial_samples: usize,
    pub dt_s: f64,
    pub ds_um: f64,
    /// Row-major `(t * num_spatial_samples + s)` space-time kymograph intensity matrix.
    pub data: Vec<f64>,
    /// Estimated peak ridge velocity in `um / s` (OLS slope of per-frame peak position vs time).
    pub estimated_ridge_velocity_um_per_s: f64,
}

fn bilinear_sample(image: &[f64], width: usize, height: usize, x: f64, y: f64) -> f64 {
    let xc = x.clamp(0.0, (width - 1) as f64);
    let yc = y.clamp(0.0, (height - 1) as f64);
    let x0 = det_floor(xc) as usize;
    let y0 = det_floor(yc) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let wx = xc - (x0 as f64);
    let wy = yc - (y0 as f64);
    let v00 = image[y0 * width + x0];
    let v10 = image[y0 * width + x1];
    let v01 = image[y1 * width + x0];
    let v11 = image[y1 * width + x1];
    (v00 * (1.0 - wx) + v10 * wx) * (1.0 - wy) + (v01 * (1.0 - wx) + v11 * wx) * wy
}

/// Extract a physically calibrated multi-pixel-wide intensity profile along a 2D polyline.
pub fn calibrated_line_profile(
    image: &[f64],
    width: usize,
    height: usize,
    polyline: &[(f64, f64)],
    line_width_px: usize,
    pixel_size_um: f64,
) -> EngineResult<LineProfileResult> {
    if width == 0 || height == 0 || width.checked_mul(height) != Some(image.len()) {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", width, height),
            actual: image.len().to_string(),
        });
    }
    if polyline.len() < 2 {
        return Err(EngineError::InvalidInput(
            "polyline requires at least 2 points".into(),
        ));
    }
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(EngineError::CalibrationError(
            "pixel_size_um must be positive".into(),
        ));
    }
    if image.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::NumericalError(
            "calibrated_line_profile requires finite pixel values".into(),
        ));
    }
    if polyline
        .iter()
        .any(|&(x, y)| !x.is_finite() || !y.is_finite())
    {
        return Err(EngineError::InvalidInput(
            "polyline coordinates must be finite".into(),
        ));
    }

    // Deduplicate zero-length consecutive vertices so every segment has a unit normal
    let mut clean_poly: Vec<(f64, f64)> = Vec::with_capacity(polyline.len());
    for &pt in polyline {
        if let Some(&(px, py)) = clean_poly.last() {
            if det_hypot(pt.0 - px, pt.1 - py) <= 1e-12 {
                continue;
            }
        }
        clean_poly.push(pt);
    }
    if clean_poly.len() < 2 {
        return Err(EngineError::InvalidInput(
            "polyline has zero total length".into(),
        ));
    }

    let lw = line_width_px.max(1);
    let mut cum_len = vec![0.0_f64; clean_poly.len()];
    for i in 1..clean_poly.len() {
        let seg = det_hypot(
            clean_poly[i].0 - clean_poly[i - 1].0,
            clean_poly[i].1 - clean_poly[i - 1].1,
        );
        cum_len[i] = cum_len[i - 1] + seg;
    }
    let total_px = *cum_len.last().unwrap_or(&0.0);
    if !total_px.is_finite() || total_px < 1e-6 {
        return Err(EngineError::InvalidInput(
            "polyline has zero total length".into(),
        ));
    }

    let n_steps = (det_floor(total_px) as usize) + 1;
    let mut distances_um = Vec::with_capacity(n_steps);
    let mut means = Vec::with_capacity(n_steps);
    let mut stds = Vec::with_capacity(n_steps);
    let mut mins = Vec::with_capacity(n_steps);
    let mut maxs = Vec::with_capacity(n_steps);

    let mut seg_idx = 0usize;
    let mut perp_vals = Vec::with_capacity(lw);
    for step in 0..n_steps {
        let s = (step as f64).min(total_px);
        while seg_idx + 1 < clean_poly.len() - 1 && cum_len[seg_idx + 1] < s {
            seg_idx += 1;
        }
        let s0 = cum_len[seg_idx];
        let s1 = cum_len[seg_idx + 1];
        let seg_len = (s1 - s0).max(1e-9);
        let t = ((s - s0) / seg_len).clamp(0.0, 1.0);
        let (x0, y0) = clean_poly[seg_idx];
        let (x1, y1) = clean_poly[seg_idx + 1];
        let px = x0 + t * (x1 - x0);
        let py = y0 + t * (y1 - y0);
        // Unit perpendicular normal
        let nx = -(y1 - y0) / seg_len;
        let ny = (x1 - x0) / seg_len;

        perp_vals.clear();
        let half = 0.5 * ((lw - 1) as f64);
        for m in 0..lw {
            let off = (m as f64) - half;
            let v = bilinear_sample(image, width, height, px + off * nx, py + off * ny);
            perp_vals.push(v);
        }
        let (mu, sd) = crate::math::mean_std_f64(&perp_vals).unwrap_or((0.0, 0.0));
        let mn = perp_vals.iter().copied().fold(f64::INFINITY, f64::min);
        let mx = perp_vals.iter().copied().fold(f64::NEG_INFINITY, f64::max);

        distances_um.push(s * pixel_size_um);
        means.push(mu);
        stds.push(sd);
        mins.push(mn);
        maxs.push(mx);
    }

    Ok(LineProfileResult {
        pixel_size_um,
        total_length_um: total_px * pixel_size_um,
        distances_um,
        mean: means,
        std_dev: stds,
        min: mins,
        max: maxs,
    })
}

/// Build a calibrated 2D space-time kymograph across `T` frames along `polyline` and estimate
/// peak ridge velocity (`um/s`).
pub fn build_kymograph(
    frames: &[&[f64]],
    width: usize,
    height: usize,
    polyline: &[(f64, f64)],
    line_width_px: usize,
    pixel_size_um: f64,
    dt_s: f64,
) -> EngineResult<KymographResult> {
    if frames.is_empty() {
        return Err(EngineError::EmptyData("no frames for kymograph".into()));
    }
    if !dt_s.is_finite() || dt_s <= 0.0 {
        return Err(EngineError::CalibrationError(
            "dt_s must be positive".into(),
        ));
    }

    let first = calibrated_line_profile(
        frames[0],
        width,
        height,
        polyline,
        line_width_px,
        pixel_size_um,
    )?;
    let n_s = first.mean.len();
    let n_t = frames.len();
    let mut data = Vec::with_capacity(n_t * n_s);
    let mut peak_pos_um = Vec::with_capacity(n_t);

    let peak_x = |row: &[f64]| -> f64 {
        let mut best_i = 0usize;
        let mut best_v = f64::NEG_INFINITY;
        for (i, &v) in row.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        (best_i as f64) * pixel_size_um
    };

    peak_pos_um.push(peak_x(&first.mean));
    data.extend_from_slice(&first.mean);

    for frame in &frames[1..] {
        let prof =
            calibrated_line_profile(frame, width, height, polyline, line_width_px, pixel_size_um)?;
        peak_pos_um.push(peak_x(&prof.mean));
        data.extend_from_slice(&prof.mean);
    }

    // OLS ridge velocity ds/dt
    let velocity = if n_t >= 2 {
        let mean_t = 0.5 * ((n_t - 1) as f64) * dt_s;
        let mean_s = peak_pos_um.iter().sum::<f64>() / (n_t as f64);
        let mut num = 0.0;
        let mut den = 0.0;
        for (t_idx, &s_um) in peak_pos_um.iter().enumerate() {
            let dt = (t_idx as f64) * dt_s - mean_t;
            num += dt * (s_um - mean_s);
            den += dt * dt;
        }
        if den > 1e-12 {
            num / den
        } else {
            0.0
        }
    } else {
        0.0
    };

    Ok(KymographResult {
        num_frames: n_t,
        num_spatial_samples: n_s,
        dt_s,
        ds_um: pixel_size_um,
        data,
        estimated_ridge_velocity_um_per_s: velocity,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_prospective_flat_field_correction() {
        let raw = vec![1100.0, 600.0, 2100.0, 1100.0];
        let flat = vec![1100.0, 600.0, 2100.0, 1100.0];
        let dark = vec![100.0; 4];
        let corr = flat_field_correct(&raw, &flat, Some(&dark), 1e-6).unwrap();
        // Uniform sample under vignetting should flatten to constant mean(F - D) = 1125.0
        for v in corr {
            assert!((v - 1125.0).abs() < 1e-9);
        }
    }

    #[test]
    fn test_subpixel_phase_cross_correlation() {
        let w = 64usize;
        let h = 64usize;
        let true_dx = 3.37_f64;
        let true_dy = -1.82_f64;
        let mut img_ref = vec![0.0_f64; w * h];
        let mut img_mov = vec![0.0_f64; w * h];
        let spots = [(20.0, 22.0, 3.0), (42.0, 36.0, 4.0), (30.0, 48.0, 2.5)];
        for y in 0..h {
            for x in 0..w {
                let mut vr = 0.0;
                let mut vm = 0.0;
                for &(cx, cy, s) in &spots {
                    let dr2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    vr += 1000.0 * det_exp(-dr2 / (2.0 * s * s));
                    // Moving shifted by (+true_dx, +true_dy)
                    let dm2 = ((x as f64) - (cx + true_dx)).powi(2)
                        + ((y as f64) - (cy + true_dy)).powi(2);
                    vm += 1000.0 * det_exp(-dm2 / (2.0 * s * s));
                }
                img_ref[y * w + x] = vr;
                img_mov[y * w + x] = vm;
            }
        }
        let res = phase_cross_correlation_2d(&img_ref, &img_mov, w, h, 100, true).unwrap();
        // Shift aligning moving -> ref is (-true_dx, -true_dy)
        assert!(
            (res.shift_x - (-true_dx)).abs() < 0.05,
            "got {}",
            res.shift_x
        );
        assert!(
            (res.shift_y - (-true_dy)).abs() < 0.05,
            "got {}",
            res.shift_y
        );
    }

    #[test]
    fn test_lawson_hanson_nnls_spectral_unmixing() {
        // 3x3 spillover matrix
        let m = [
            0.85, 0.15, 0.02, // ch0
            0.12, 0.80, 0.10, // ch1
            0.03, 0.05, 0.88, // ch2
        ];
        let true_c0 = [1000.0, 0.0, 500.0, 200.0];
        let true_c1 = [0.0, 800.0, 500.0, 100.0];
        let true_c2 = [250.0, 0.0, 0.0, 600.0];
        let mut ch0 = vec![0.0; 4];
        let mut ch1 = vec![0.0; 4];
        let mut ch2 = vec![0.0; 4];
        for i in 0..4 {
            ch0[i] = m[0] * true_c0[i] + m[1] * true_c1[i] + m[2] * true_c2[i];
            ch1[i] = m[3] * true_c0[i] + m[4] * true_c1[i] + m[5] * true_c2[i];
            ch2[i] = m[6] * true_c0[i] + m[7] * true_c1[i] + m[8] * true_c2[i];
        }
        let res = spectral_unmix_nnls(&[&ch0, &ch1, &ch2], &m, 3, None).unwrap();
        assert!(res.condition_number < 5.0);
        assert!(res.conditioning_warning.is_none());
        for i in 0..4 {
            assert!((res.unmixed_channels[0][i] - true_c0[i]).abs() < 1e-6);
            assert!((res.unmixed_channels[1][i] - true_c1[i]).abs() < 1e-6);
            assert!((res.unmixed_channels[2][i] - true_c2[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn test_log_puncta_detection_subpixel_accuracy() {
        let w = 64usize;
        let h = 64usize;
        let mut img = vec![100.0_f64; w * h];
        let truth = [(18.3, 21.7, 1.8, 1200.0), (44.6, 39.2, 2.0, 1500.0)];
        for &(cx, cy, sig, amp) in &truth {
            for y in 0..h {
                for x in 0..w {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    img[y * w + x] += amp * det_exp(-d2 / (2.0 * sig * sig));
                }
            }
        }
        let puncta = detect_puncta_log(&img, w, h, &PunctaDetectParams::default()).unwrap();
        assert_eq!(puncta.len(), 2);
        assert!((puncta[0].x - 18.3).abs() < 0.05);
        assert!((puncta[0].y - 21.7).abs() < 0.05);
        assert!((puncta[1].x - 44.6).abs() < 0.05);
        assert!((puncta[1].y - 39.2).abs() < 0.05);
    }

    #[test]
    fn test_colocalization_pearson_manders_costes_icq() {
        let w = 48usize;
        let h = 48usize;
        let mut a = vec![10.0_f64; w * h];
        let mut b = vec![10.0_f64; w * h];
        let mut mask = vec![false; w * h];
        for y in 4..44 {
            for x in 4..44 {
                mask[y * w + x] = true;
            }
        }
        // 8 bright spots in A, 6 of which overlap with B (75% Manders overlap)
        let spots_a = [
            (10.0, 10.0),
            (20.0, 10.0),
            (30.0, 10.0),
            (38.0, 10.0),
            (10.0, 26.0),
            (20.0, 26.0),
            (30.0, 26.0),
            (38.0, 26.0),
        ];
        for (i, &(cx, cy)) in spots_a.iter().enumerate() {
            for y in 0..h {
                for x in 0..w {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - cy).powi(2);
                    let g = 1000.0 * det_exp(-d2 / 8.0);
                    a[y * w + x] += g;
                    if i < 6 {
                        b[y * w + x] += g;
                    }
                }
            }
        }
        let res = compute_colocalization(
            &a,
            &b,
            w,
            h,
            Some(&mask),
            &ColocalizationParams {
                psf_block_size_px: Some(4),
                n_permutations: 100,
                seed: 42,
                manual_thresholds: None,
            },
        )
        .unwrap();
        assert!(res.pearson_r > 0.8);
        assert_eq!(res.costes_status, "ok");
        assert!(res.costes_p_value < 0.05);
        assert!(res.li_icq > 0.1);
        assert!(res.manders_tm1 > 0.65 && res.manders_tm1 < 0.90);
    }

    #[test]
    fn test_watershed_splits_touching_nuclei_and_nc_translocation() {
        let w = 64usize;
        let h = 48usize;
        let mut dapi = vec![20.0_f64; w * h];
        let mut cargo = vec![50.0_f64; w * h];
        // Two touching circular nuclei at (22, 24) and (36, 24), radius 8
        for y in 0..h {
            for x in 0..w {
                let d1 = det_hypot((x as f64) - 22.0, (y as f64) - 24.0);
                let d2 = det_hypot((x as f64) - 36.0, (y as f64) - 24.0);
                if d1 <= 8.0 || d2 <= 8.0 {
                    dapi[y * w + x] = 2000.0;
                }
                // Cell 1 nuclear-enriched (N/C ~ 4.0); Cell 2 cytoplasmic-enriched (N/C ~ 0.25)
                if d1 <= 8.0 {
                    cargo[y * w + x] = 450.0;
                } else if d1 <= 14.0 && d1 < d2 {
                    cargo[y * w + x] = 150.0;
                }
                if d2 <= 8.0 {
                    cargo[y * w + x] = 150.0;
                } else if d2 <= 14.0 && d2 < d1 {
                    cargo[y * w + x] = 450.0;
                }
            }
        }
        let (nuc_labels, count) =
            segment_nuclei_watershed(&dapi, w, h, &NucleiWatershedParams::default()).unwrap();
        assert_eq!(count, 2, "watershed must split touching dumbbell nuclei");

        let (_cells, rings) =
            voronoi_cytoplasmic_rings(&nuc_labels, w, h, 0.5, 0.5, 2.0, None).unwrap();
        let nc = compute_nc_translocation(&cargo, &nuc_labels, &rings, 50.0).unwrap();
        assert_eq!(nc.len(), 2);
        let ratios: Vec<f64> = nc.iter().map(|c| c.nc_ratio.unwrap()).collect();
        let max_r = ratios.iter().copied().fold(0.0_f64, f64::max);
        let min_r = ratios.iter().copied().fold(f64::INFINITY, f64::min);
        assert!((max_r - 4.0).abs() < 0.2, "got max_r={max_r}");
        assert!((min_r - 0.25).abs() < 0.05, "got min_r={min_r}");
    }

    #[test]
    fn test_auto_thresholds_and_kymograph_velocity() {
        let mut bimodal = vec![100.0; 400];
        bimodal.extend(vec![1000.0; 100]);
        let t_otsu = threshold_otsu(&bimodal).unwrap();
        let t_yen = threshold_yen(&bimodal).unwrap();
        let t_tri = threshold_triangle(&bimodal).unwrap();
        let t_li = threshold_li(&bimodal).unwrap();
        for t in [t_otsu, t_yen, t_tri, t_li] {
            assert!(t > 100.0 && t < 1000.0, "threshold {t} out of valley");
        }

        // Moving spot along y=16 from x=8 at 2 px/frame (dt=1s, pixel_size=0.5um => 1.0 um/s)
        let w = 48usize;
        let h = 32usize;
        let mut f_vecs = Vec::new();
        for t in 0..6 {
            let mut img = vec![10.0; w * h];
            let cx = 8.0 + 2.0 * (t as f64);
            for y in 0..h {
                for x in 0..w {
                    let d2 = ((x as f64) - cx).powi(2) + ((y as f64) - 16.0).powi(2);
                    img[y * w + x] += 500.0 * det_exp(-d2 / 4.0);
                }
            }
            f_vecs.push(img);
        }
        let refs: Vec<&[f64]> = f_vecs.iter().map(|v| v.as_slice()).collect();
        let kymo = build_kymograph(&refs, w, h, &[(0.0, 16.0), (47.0, 16.0)], 3, 0.5, 1.0).unwrap();
        assert!((kymo.estimated_ridge_velocity_um_per_s - 1.0).abs() < 0.05);
    }

    #[test]
    fn test_magic_wand_flood_fill_and_moore_contour() {
        let w = 32usize;
        let h = 32usize;
        let mut img = vec![10.0_f64; w * h];
        // Bright 10x8 rectangle at x=10..20, y=8..16 with slight gradient
        for y in 8..16 {
            for x in 10..20 {
                img[y * w + x] = 500.0 + ((x - 10) as f64) * 2.0;
            }
        }
        let res = magic_wand_flood_fill(&img, w, h, 14, 11, 25.0).unwrap();
        assert_eq!(res.area_px, 80);
        assert_eq!(res.bbox, [10, 8, 10, 8]);
        assert!(res.contour.len() >= 16);
        // Every contour vertex must be inside the filled mask
        for &[cx, cy] in &res.contour {
            assert_eq!(res.mask[cy * w + cx], 1);
        }
        // Out-of-bounds seed must fail cleanly
        assert!(magic_wand_flood_fill(&img, w, h, 32, 0, 10.0).is_err());
    }

    #[test]
    fn test_nc_translocation_cyto_at_or_below_bg_returns_none() {
        // 4 pixels: 2 nuclear (signal=500), 2 cytoplasmic (signal=95 <= local_bg=100)
        let signal = vec![500.0, 500.0, 95.0, 95.0];
        let nuc = vec![1, 1, 0, 0];
        let cyto = vec![0, 0, 1, 1];
        let cells = compute_nc_translocation(&signal, &nuc, &cyto, 100.0).unwrap();
        assert_eq!(cells.len(), 1);
        assert!(
            cells[0].nc_ratio.is_none(),
            "cytoplasm <= background must return nc_ratio=None, not 1e7, got {:?}",
            cells[0].nc_ratio
        );
        assert!(cells[0].log2_nc_ratio.is_none());
    }

    #[test]
    fn test_costes_failed_invalid_tm_and_outside_roi_nans() {
        // Anti-correlated channels: Costes fails with no_positive_correlation; tM1/tM2 must not be 1.0
        let (w, h) = (16usize, 16usize);
        let mut a = vec![0.0_f64; w * h];
        let mut b = vec![0.0_f64; w * h];
        for i in 0..(w * h) {
            let v = ((i % w) as f64) * 10.0 + ((i / w) as f64) * 5.0;
            a[i] = v + 10.0;
            b[i] = 300.0 - v;
        }
        let params = ColocalizationParams {
            n_permutations: 20,
            ..ColocalizationParams::default()
        };
        let res = compute_colocalization(&a, &b, w, h, None, &params).unwrap();
        assert!(!res.costes_thresholds_valid);
        assert!(
            res.manders_tm1 < 1e-6 && res.manders_tm2 < 1e-6,
            "failed Costes must not report tM1=tM2=1.0, got ({}, {})",
            res.manders_tm1,
            res.manders_tm2
        );

        // Positive correlation inside ROI with NaN outside ROI: Costes must ignore outside-ROI NaNs
        let mut ch_a = vec![f64::NAN; w * h];
        let mut ch_b = vec![f64::NAN; w * h];
        let mut roi = vec![false; w * h];
        for y in 2..14 {
            for x in 2..14 {
                let idx = y * w + x;
                roi[idx] = true;
                let v = ((x * 7 + y * 13) % 50) as f64 + 20.0;
                ch_a[idx] = v;
                ch_b[idx] = v * 1.1 + ((x + y) % 5) as f64;
            }
        }
        let res_roi = compute_colocalization(&ch_a, &ch_b, w, h, Some(&roi), &params).unwrap();
        assert!(res_roi.costes_p_value.is_finite());
        assert!(res_roi.costes_z_score.is_finite());
        assert!(res_roi.pearson_r > 0.95);
    }

    #[test]
    fn test_hot_pixel_65535_otsu_yen_triangle_robustness() {
        let mut vals = Vec::with_capacity(501);
        for i in 0..250 {
            vals.push(20.0 + (i % 10) as f64);
        }
        for i in 0..250 {
            vals.push(180.0 + (i % 10) as f64);
        }
        vals.push(65535.0); // single extreme hot pixel
        let t_otsu = threshold_otsu(&vals).unwrap();
        let t_yen = threshold_yen(&vals).unwrap();
        let t_tri = threshold_triangle(&vals).unwrap();
        assert!(
            t_otsu > 30.0 && t_otsu < 185.0,
            "hot pixel corrupted Otsu threshold: {t_otsu}"
        );
        assert!(
            t_yen > 25.0 && t_yen < 200.0,
            "hot pixel corrupted Yen threshold: {t_yen}"
        );
        assert!(
            t_tri > 20.0 && t_tri < 200.0,
            "hot pixel corrupted Triangle threshold: {t_tri}"
        );
    }
}
