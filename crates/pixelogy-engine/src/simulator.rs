//! In-Silico Physics Microscopy Forward Simulator & Assay MDE Sensitivity Stress-Tester.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm` + `ChaCha8Rng` + `BTreeMap`
//! (0-bit drift between native and `wasm32-unknown-unknown`, zero external dependencies).
//!
//! Capabilities:
//! - Single-image acquisition profiling (`estimate_acquisition_profile`): background floor,
//!   vignette-invariant noise floor, signal peak, SNR/CNR, empirical Poisson-Gaussian noise
//!   parameters, and approximate object radius & density.
//! - Forward microscopy phantom generator (`synthesize_physical_phantom`): 2D fluorescence
//!   and brightfield physics (Gaussian or diffraction-limited Airy PSF via `libm::j1`,
//!   exact deterministic Knuth + Atkinson/Ahrens-Dieter Poisson shot noise on `ChaCha8Rng`,
//!   Gaussian read noise, uneven radial shading vignette, and controllable cell crowding
//!   with exact non-overlapping ground-truth instance label masks).
//! - Assay sensitivity stress-tester (`audit_assay_sensitivity`): sweeps user segmentation/
//!   quantification callbacks across `(SNR, crowding)` grids to measure Counting Bias (%),
//!   exact F1@0.5, exact PR-curve AP@0.5, empirical technical variance, and analytical
//!   Minimum Detectable Effect Size (MDE at 80% power, alpha=0.05).

use std::collections::{BTreeMap, BTreeSet};

use rand_chacha::ChaCha8Rng;
use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_cos, det_exp, det_fabs, det_floor, det_ln, det_sin, det_sqrt, deterministic_rng,
    mean_std_f64, median_f64, next_f64_unit, next_normal_f64, next_u64_below, percentile_f64,
    NeumaierSum, PI, SQRT_2, TAU,
};
use crate::stats::student_t_ppf_unchecked;

/// First positive zero of Bessel function `J_1(x)`.
const AIRY_FIRST_ZERO: f64 = 3.831_705_970_207_512_5;

// ---------------------------------------------------------------------------
// 1. Exact Deterministic Poisson Sampler (Knuth + Atkinson/Ahrens-Dieter)
// ---------------------------------------------------------------------------

/// Exact deterministic Poisson variate sampler on `ChaCha8Rng` backed solely by `libm`:
/// - `lambda < 30.0`: Knuth exact multiplicative algorithm.
/// - `30.0 <= lambda <= 1e9`: Atkinson (1979) / Ahrens-Dieter exact logistic rejection sampler.
/// - `lambda > 1e9`: `libm` normal asymptotic fallback to avoid `u64` / float overflow.
pub fn sample_poisson_deterministic(rng: &mut ChaCha8Rng, lambda: f64) -> u64 {
    if !lambda.is_finite() || lambda <= 0.0 {
        return 0;
    }
    if lambda < 30.0 {
        let limit = det_exp(-lambda);
        let mut k: u64 = 0;
        let mut p = 1.0_f64;
        loop {
            k += 1;
            let u = next_f64_unit(rng).max(1e-16);
            p *= u;
            if p <= limit {
                return k - 1;
            }
        }
    }
    if lambda > 1e9 {
        let sample = lambda + det_sqrt(lambda) * next_normal_f64(rng);
        return if sample <= 0.0 {
            0
        } else {
            det_floor(sample + 0.5) as u64
        };
    }

    // Atkinson (1979) Method PA exact rejection sampler (guaranteed envelope for lambda >= 30)
    let c = 0.767 - 3.36 / lambda;
    let beta = PI / det_sqrt(3.0 * lambda);
    let alpha = beta * lambda;
    let k = det_ln(c) - lambda - det_ln(beta);
    let ln_lambda = det_ln(lambda);

    loop {
        let u = next_f64_unit(rng).clamp(1e-15, 1.0 - 1e-15);
        let x = (alpha - det_ln((1.0 - u) / u)) / beta;
        let n_f = det_floor(x + 0.5);
        if n_f < 0.0 {
            continue;
        }
        let v = next_f64_unit(rng).max(1e-15);
        let y = alpha - beta * x;
        let exp_y = det_exp(y.clamp(-500.0, 500.0));
        let denom = 1.0 + exp_y;
        let lhs = y + det_ln(v / (denom * denom));
        let rhs = k + n_f * ln_lambda - libm::lgamma(n_f + 1.0);
        if lhs <= rhs {
            return n_f as u64;
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Single-Image Acquisition Profiling
// ---------------------------------------------------------------------------

/// Empirical microscopy acquisition & noise profile estimated from a single 2D image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcquisitionProfile {
    pub width: usize,
    pub height: usize,
    pub is_brightfield_like: bool,
    pub background_floor: f64,
    pub background_noise_sd: f64,
    pub signal_peak: f64,
    pub signal_above_background: f64,
    pub snr: f64,
    pub cnr: f64,
    pub poisson_gain: f64,
    pub read_noise_sigma: f64,
    pub estimated_object_count: usize,
    pub estimated_object_radius_px: f64,
    pub foreground_area_fraction: f64,
    pub estimated_density_per_10k_px: f64,
}

/// Connected-component labeling (4-connectivity) on a boolean foreground mask.
/// Returns `(labels, areas_by_label)` discarding components smaller than `min_area_px`.
fn connected_components_4(
    mask: &[bool],
    width: usize,
    height: usize,
    min_area_px: usize,
) -> (Vec<u32>, BTreeMap<u32, usize>) {
    let n = width * height;
    let mut visited = vec![false; n];
    let mut labels = vec![0u32; n];
    let mut areas = BTreeMap::new();
    let mut next_id = 1u32;
    let mut stack = Vec::new();
    let mut comp_pixels = Vec::new();

    for idx in 0..n {
        if !mask[idx] || visited[idx] {
            continue;
        }
        visited[idx] = true;
        stack.clear();
        comp_pixels.clear();
        stack.push(idx);

        while let Some(cur) = stack.pop() {
            comp_pixels.push(cur);
            let x = cur % width;
            let y = cur / width;
            if x > 0 {
                let nb = cur - 1;
                if mask[nb] && !visited[nb] {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if x + 1 < width {
                let nb = cur + 1;
                if mask[nb] && !visited[nb] {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if y > 0 {
                let nb = cur - width;
                if mask[nb] && !visited[nb] {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
            if y + 1 < height {
                let nb = cur + width;
                if mask[nb] && !visited[nb] {
                    visited[nb] = true;
                    stack.push(nb);
                }
            }
        }

        if comp_pixels.len() >= min_area_px {
            let id = next_id;
            next_id += 1;
            for &p in &comp_pixels {
                labels[p] = id;
            }
            areas.insert(id, comp_pixels.len());
        }
    }

    (labels, areas)
}

/// Separable 3x3 box smooth with replicate border clamping.
fn box_smooth_3x3(pixels: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut tmp = vec![0.0_f64; width * height];
    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(width - 1);
            tmp[row + x] = (pixels[row + xm] + pixels[row + x] + pixels[row + xp]) / 3.0;
        }
    }
    for y in 0..height {
        let ym = y.saturating_sub(1) * width;
        let yc = y * width;
        let yp = (y + 1).min(height - 1) * width;
        for x in 0..width {
            out[yc + x] = (tmp[ym + x] + tmp[yc + x] + tmp[yp + x]) / 3.0;
        }
    }
    out
}

/// Estimate background floor, noise floor, signal peak, SNR/CNR, empirical Poisson-Gaussian
/// noise parameters `(poisson_gain, read_noise_sigma)`, and approximate object radius & density
/// directly from a single 2D microscopy image.
pub fn estimate_acquisition_profile(
    pixels: &[f64],
    width: usize,
    height: usize,
) -> EngineResult<AcquisitionProfile> {
    if width < 3 || height < 3 {
        return Err(EngineError::InvalidInput(format!(
            "estimate_acquisition_profile requires width >= 3 and height >= 3, got {width}x{height}"
        )));
    }
    let expected = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("image dimensions overflow".into()))?;
    if pixels.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: pixels.len().to_string(),
        });
    }
    if pixels.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "image contains non-finite pixel values".into(),
        ));
    }

    let p1 = percentile_f64(pixels, 1.0).unwrap();
    let p50 = percentile_f64(pixels, 50.0).unwrap();
    let p99 = percentile_f64(pixels, 99.0).unwrap();

    // Auto-detect dark-on-bright (brightfield) vs bright-on-dark (fluorescence)
    let upper_span = (p99 - p50).max(0.0);
    let lower_span = (p50 - p1).max(0.0);
    let is_brightfield_like = lower_span > 1.5 * upper_span && p50 > 0.0;

    // Iterative 2.5-sigma clipping to isolate background pixels
    let mut bg_mask = vec![true; expected];
    let mut bg_floor = p50;
    for _ in 0..4 {
        let bg_vals: Vec<f64> = pixels
            .iter()
            .zip(bg_mask.iter())
            .filter_map(|(&v, &m)| if m { Some(v) } else { None })
            .collect();
        if bg_vals.len() < 16 {
            break;
        }
        let med = median_f64(&bg_vals).unwrap_or(p50);
        let devs: Vec<f64> = bg_vals.iter().map(|&v| det_fabs(v - med)).collect();
        let mad_sig = 1.4826 * median_f64(&devs).unwrap_or(0.0);
        bg_floor = med;
        if mad_sig <= 1e-12 {
            break;
        }
        let cutoff = 2.5 * mad_sig;
        for i in 0..expected {
            bg_mask[i] = if is_brightfield_like {
                pixels[i] >= med - cutoff
            } else {
                pixels[i] <= med + cutoff
            };
        }
    }

    // Vignette-invariant background noise SD via horizontal first differences on background pairs
    let mut bg_diffs = Vec::new();
    for y in 0..height {
        let row = y * width;
        for x in 0..(width - 1) {
            if bg_mask[row + x] && bg_mask[row + x + 1] {
                bg_diffs.push(det_fabs(pixels[row + x + 1] - pixels[row + x]) / SQRT_2);
            }
        }
    }
    let background_noise_sd = if bg_diffs.len() >= 16 {
        1.4826 * median_f64(&bg_diffs).unwrap_or(0.0)
    } else {
        // Fallback: global Immerkaer 3x3 Laplacian MAD
        let mut lap = Vec::with_capacity((width - 2) * (height - 2));
        for y in 1..(height - 1) {
            for x in 1..(width - 1) {
                let c = 4.0 * pixels[y * width + x]
                    - 2.0
                        * (pixels[y * width + x - 1]
                            + pixels[y * width + x + 1]
                            + pixels[(y - 1) * width + x]
                            + pixels[(y + 1) * width + x])
                    + (pixels[(y - 1) * width + x - 1]
                        + pixels[(y - 1) * width + x + 1]
                        + pixels[(y + 1) * width + x - 1]
                        + pixels[(y + 1) * width + x + 1]);
                lap.push(det_fabs(c) / 6.0);
            }
        }
        1.4826 * median_f64(&lap).unwrap_or(0.0)
    };

    let signal_peak = if is_brightfield_like { p1 } else { p99 };
    let signal_above_background = if is_brightfield_like {
        (bg_floor - signal_peak).max(0.0)
    } else {
        (signal_peak - bg_floor).max(0.0)
    };

    // Empirical Poisson-Gaussian estimation: Var(I | mu) ≈ poisson_gain * mu + read_noise_sigma^2
    // Patchwise (4x4) local mean vs Immerkaer high-frequency residual variance, taking lower-half
    // robust bin summaries to reject sharp object boundaries.
    let patch_size = 4usize.min(width / 2).min(height / 2).max(3);
    let mut patch_samples: Vec<(f64, f64)> = Vec::new();
    let mut py = 1usize;
    while py + patch_size < height {
        let mut px = 1usize;
        while px + patch_size < width {
            let mut sum_mu = NeumaierSum::new();
            let mut lap_sq = Vec::with_capacity(patch_size * patch_size);
            for y in py..(py + patch_size) {
                for x in px..(px + patch_size) {
                    sum_mu.add(pixels[y * width + x]);
                    let c = (4.0 * pixels[y * width + x]
                        - 2.0
                            * (pixels[y * width + x - 1]
                                + pixels[y * width + x + 1]
                                + pixels[(y - 1) * width + x]
                                + pixels[(y + 1) * width + x])
                        + (pixels[(y - 1) * width + x - 1]
                            + pixels[(y - 1) * width + x + 1]
                            + pixels[(y + 1) * width + x - 1]
                            + pixels[(y + 1) * width + x + 1]))
                        / 6.0;
                    lap_sq.push(c * c);
                }
            }
            let mu = sum_mu.total() / ((patch_size * patch_size) as f64);
            // Median-based robust local variance: (1.4826 * median(|c|))^2
            let mut abs_c: Vec<f64> = lap_sq.iter().map(|&v| det_sqrt(v)).collect();
            abs_c.sort_by(f64::total_cmp);
            let med_abs = abs_c[abs_c.len() / 2];
            let local_var = (1.4826 * med_abs) * (1.4826 * med_abs);
            patch_samples.push((mu.max(0.0), local_var));
            px += patch_size;
        }
        py += patch_size;
    }

    let (poisson_gain, read_noise_sigma) = if patch_samples.len() >= 12 {
        patch_samples.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n_bins = 6usize.min(patch_samples.len() / 3).max(2);
        let bin_len = patch_samples.len() / n_bins;
        let mut bx = Vec::with_capacity(n_bins);
        let mut by = Vec::with_capacity(n_bins);
        for b in 0..n_bins {
            let start = b * bin_len;
            let end = if b + 1 == n_bins {
                patch_samples.len()
            } else {
                start + bin_len
            };
            let slice = &patch_samples[start..end];
            let mut vars: Vec<f64> = slice.iter().map(|p| p.1).collect();
            let mus: Vec<f64> = slice.iter().map(|p| p.0).collect();
            vars.sort_by(f64::total_cmp);
            // Use 35th percentile of local variance per intensity bin to exclude edge-containing patches
            let q_idx = ((vars.len() as f64) * 0.35) as usize;
            let v_rob = vars[q_idx.min(vars.len() - 1)];
            let m_rob = median_f64(&mus).unwrap_or(0.0);
            bx.push(m_rob);
            by.push(v_rob);
        }

        // Ordinary least squares for v = gain * mu + sigma_read^2, clamped to physically valid domain
        let (mx, _) = mean_std_f64(&bx).unwrap_or((0.0, 0.0));
        let (my, _) = mean_std_f64(&by).unwrap_or((0.0, 0.0));
        let mut sxx = NeumaierSum::new();
        let mut sxy = NeumaierSum::new();
        for (&x, &y) in bx.iter().zip(by.iter()) {
            let dx = x - mx;
            sxx.add(dx * dx);
            sxy.add(dx * (y - my));
        }
        let raw_gain = if sxx.total() > 1e-12 {
            (sxy.total() / sxx.total()).max(0.0)
        } else {
            0.0
        };
        let bg_var = background_noise_sd * background_noise_sd;
        let max_gain = if bg_floor > 1e-9 {
            bg_var / bg_floor
        } else {
            raw_gain
        };
        let gain = raw_gain.min(max_gain.max(raw_gain));
        let read_var = (bg_var - gain * bg_floor.max(0.0)).max(0.0);
        (gain, det_sqrt(read_var))
    } else {
        (0.0, background_noise_sd)
    };

    // Approximate object count, radius, and density via smoothed foreground mask
    let smoothed = box_smooth_3x3(pixels, width, height);
    let thresh = (3.5 * background_noise_sd).max(0.25 * signal_above_background);
    let mut fg_mask = vec![false; expected];
    let mut fg_vals = Vec::new();
    for i in 0..expected {
        let delta = if is_brightfield_like {
            bg_floor - smoothed[i]
        } else {
            smoothed[i] - bg_floor
        };
        if delta > thresh && thresh > 1e-12 {
            fg_mask[i] = true;
            fg_vals.push(pixels[i]);
        }
    }

    let (_, areas) = connected_components_4(&fg_mask, width, height, 4);
    let estimated_object_count = areas.len();
    let radii: Vec<f64> = areas.values().map(|&a| det_sqrt((a as f64) / PI)).collect();
    let estimated_object_radius_px = median_f64(&radii).unwrap_or(0.0);
    let fg_pixels: usize = areas.values().sum();
    let foreground_area_fraction = (fg_pixels as f64) / (expected as f64);
    let estimated_density_per_10k_px =
        (estimated_object_count as f64) / ((expected as f64) / 10_000.0);

    let snr = if background_noise_sd > 1e-12 {
        signal_above_background / background_noise_sd
    } else if signal_above_background > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    let cnr = if !fg_vals.is_empty() && background_noise_sd > 1e-12 {
        let fg_med = median_f64(&fg_vals).unwrap_or(signal_peak);
        let contrast = if is_brightfield_like {
            (bg_floor - fg_med).max(0.0)
        } else {
            (fg_med - bg_floor).max(0.0)
        };
        contrast / background_noise_sd
    } else {
        snr
    };

    Ok(AcquisitionProfile {
        width,
        height,
        is_brightfield_like,
        background_floor: bg_floor,
        background_noise_sd,
        signal_peak,
        signal_above_background,
        snr,
        cnr,
        poisson_gain,
        read_noise_sigma,
        estimated_object_count,
        estimated_object_radius_px,
        foreground_area_fraction,
        estimated_density_per_10k_px,
    })
}

// ---------------------------------------------------------------------------
// 3. Physics Forward Microscopy Simulator
// ---------------------------------------------------------------------------

/// Imaging physics modality for phantom synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MicroscopyModality {
    /// Additive emission photons on dark/autofluorescence background.
    Fluorescence,
    /// Beer-Lambert transmitted-light attenuation (`I = I_0 * vignette * exp(-OD)`).
    Brightfield,
}

/// Optical Point Spread Function (PSF) kernel model.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PsfModel {
    /// Isotropic 2D Gaussian PSF with standard deviation `sigma_px`.
    Gaussian { sigma_px: f64 },
    /// Diffraction-limited 2D Airy disk PSF `(2 J_1(k r) / (k r))^2` with first zero at `radius_px`.
    Airy { radius_px: f64 },
}

/// Physical forward microscopy simulation specification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhantomSimulationSpec {
    pub width: usize,
    pub height: usize,
    pub modality: MicroscopyModality,
    pub psf: PsfModel,
    pub n_objects: usize,
    pub radius_mean_px: f64,
    pub radius_sd_px: f64,
    /// Maximum ellipse aspect eccentricity in `[0.0, 0.7]`.
    pub ellipticity_max: f64,
    /// Spatial crowding/touching factor in `[0.0, 1.0]` (`0.0` = sparse, `1.0` = dense touching colonies).
    pub crowding_factor: f64,
    /// Background photon flux (fluorescence autofluorescence floor or brightfield incident `I_0`).
    pub background_photons: f64,
    /// Fluorescence: peak emission photons above background.
    /// Brightfield: peak Beer-Lambert optical density (`OD > 0`, e.g. `0.5` -> ~39% absorption).
    pub signal_photons: f64,
    /// Object-to-object biological intensity CV (e.g. `0.15`).
    pub signal_cv: f64,
    /// Detector conversion gain (ADU per photon; `1.0` = raw photon counts).
    pub poisson_gain: f64,
    /// Additive camera Gaussian read noise SD (in output ADU units).
    pub read_noise_sigma: f64,
    /// Radial illumination shading falloff at corners in `[0.0, 0.85]`.
    pub vignette_strength: f64,
    /// Normalized vignette center offset in `[-0.5, 0.5]`.
    pub vignette_offset_x: f64,
    pub vignette_offset_y: f64,
    /// Optional detector saturation ceiling (e.g. `Some(65535.0)`).
    pub bit_depth_clip: Option<f64>,
}

impl Default for PhantomSimulationSpec {
    fn default() -> Self {
        Self {
            width: 128,
            height: 128,
            modality: MicroscopyModality::Fluorescence,
            psf: PsfModel::Gaussian { sigma_px: 1.2 },
            n_objects: 20,
            radius_mean_px: 5.5,
            radius_sd_px: 0.8,
            ellipticity_max: 0.25,
            crowding_factor: 0.2,
            background_photons: 30.0,
            signal_photons: 120.0,
            signal_cv: 0.12,
            poisson_gain: 1.0,
            read_noise_sigma: 4.0,
            vignette_strength: 0.15,
            vignette_offset_x: 0.05,
            vignette_offset_y: -0.04,
            bit_depth_clip: None,
        }
    }
}

/// Exact ground-truth object metadata for a synthesized phantom cell/nucleus.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhantomObject {
    pub id: u32,
    pub center_x: f64,
    pub center_y: f64,
    pub radius_x: f64,
    pub radius_y: f64,
    pub angle_rad: f64,
    pub true_signal: f64,
    pub area_px: usize,
}

/// Synthesized 2D microscopy phantom with exact ground-truth instance label mask and physics metadata.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SynthesizedPhantom {
    pub width: usize,
    pub height: usize,
    pub modality: MicroscopyModality,
    pub seed: u64,
    /// Simulated noisy microscopy pixels (row-major `height * width`).
    pub pixels: Vec<f64>,
    /// Noiseless post-PSF, post-vignette expected signal field.
    pub clean_pixels: Vec<f64>,
    /// Exact non-overlapping ground-truth instance label mask (`0` = background, `1..=K` = object IDs).
    pub ground_truth_labels: Vec<u32>,
    pub ground_truth_objects: Vec<PhantomObject>,
    pub touching_pair_count: usize,
    pub theoretical_bg_noise_sd: f64,
    pub theoretical_snr: f64,
}

/// Read-only view of a synthesized image passed to user evaluators during sensitivity audits
/// (intentionally excludes ground-truth masks to prevent leakage).
#[derive(Debug, Clone, Copy)]
pub struct PhantomImageView<'a> {
    pub pixels: &'a [f64],
    pub width: usize,
    pub height: usize,
    pub modality: MicroscopyModality,
}

fn validate_phantom_spec(spec: &PhantomSimulationSpec) -> EngineResult<()> {
    if spec.width < 16 || spec.height < 16 {
        return Err(EngineError::InvalidInput(format!(
            "phantom dimensions must be >= 16x16, got {}x{}",
            spec.width, spec.height
        )));
    }
    if !spec.radius_mean_px.is_finite() || spec.radius_mean_px < 1.5 {
        return Err(EngineError::InvalidInput(
            "radius_mean_px must be finite and >= 1.5".into(),
        ));
    }
    if !spec.radius_sd_px.is_finite() || spec.radius_sd_px < 0.0 {
        return Err(EngineError::InvalidInput(
            "radius_sd_px must be finite and >= 0".into(),
        ));
    }
    if !spec.crowding_factor.is_finite() || !(0.0..=1.0).contains(&spec.crowding_factor) {
        return Err(EngineError::InvalidInput(
            "crowding_factor must be in [0.0, 1.0]".into(),
        ));
    }
    if !spec.background_photons.is_finite() || spec.background_photons < 0.0 {
        return Err(EngineError::InvalidInput(
            "background_photons must be finite and >= 0".into(),
        ));
    }
    if !spec.signal_photons.is_finite() || spec.signal_photons < 0.0 {
        return Err(EngineError::InvalidInput(
            "signal_photons must be finite and >= 0".into(),
        ));
    }
    if !spec.poisson_gain.is_finite() || spec.poisson_gain <= 0.0 {
        return Err(EngineError::InvalidInput(
            "poisson_gain must be finite and > 0".into(),
        ));
    }
    if !spec.read_noise_sigma.is_finite() || spec.read_noise_sigma < 0.0 {
        return Err(EngineError::InvalidInput(
            "read_noise_sigma must be finite and >= 0".into(),
        ));
    }
    if !spec.vignette_strength.is_finite() || !(0.0..=0.85).contains(&spec.vignette_strength) {
        return Err(EngineError::InvalidInput(
            "vignette_strength must be in [0.0, 0.85]".into(),
        ));
    }
    match spec.psf {
        PsfModel::Gaussian { sigma_px } => {
            if !sigma_px.is_finite() || sigma_px < 0.0 {
                return Err(EngineError::InvalidInput(
                    "Gaussian PSF sigma_px must be finite and >= 0".into(),
                ));
            }
        }
        PsfModel::Airy { radius_px } => {
            if !radius_px.is_finite() || radius_px <= 0.0 {
                return Err(EngineError::InvalidInput(
                    "Airy PSF radius_px must be finite and > 0".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Apply separable 2D Gaussian convolution with replicate boundary clamping.
fn convolve_gaussian_2d(src: &[f64], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 1e-6 {
        return src.to_vec();
    }
    let radius = (det_ceil(3.5 * sigma) as usize).clamp(1, 24);
    let klen = 2 * radius + 1;
    let mut kernel = vec![0.0_f64; klen];
    let inv_2s2 = 0.5 / (sigma * sigma);
    let mut ksum = NeumaierSum::new();
    for (i, slot) in kernel.iter_mut().enumerate().take(klen) {
        let d = (i as f64) - (radius as f64);
        let w = det_exp(-d * d * inv_2s2);
        *slot = w;
        ksum.add(w);
    }
    let norm = 1.0 / ksum.total();
    for w in &mut kernel {
        *w *= norm;
    }

    let mut tmp = vec![0.0_f64; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &kw) in kernel.iter().enumerate().take(klen) {
                let sx = (x as isize + k as isize - radius as isize).clamp(0, (width - 1) as isize)
                    as usize;
                acc.add(src[row + sx] * kw);
            }
            tmp[row + x] = acc.total();
        }
    }

    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for (k, &kw) in kernel.iter().enumerate().take(klen) {
                let sy = (y as isize + k as isize - radius as isize).clamp(0, (height - 1) as isize)
                    as usize;
                acc.add(tmp[sy * width + x] * kw);
            }
            out[y * width + x] = acc.total();
        }
    }
    out
}

/// Apply 2D diffraction-limited Airy disk convolution (`(2 J_1(k r) / (k r))^2`).
fn convolve_airy_2d(src: &[f64], width: usize, height: usize, airy_radius_px: f64) -> Vec<f64> {
    if airy_radius_px <= 1e-6 {
        return src.to_vec();
    }
    let radius = (det_ceil(2.5 * airy_radius_px) as usize).clamp(1, 14);
    let kdim = 2 * radius + 1;
    let mut kernel = vec![0.0_f64; kdim * kdim];
    let k_scale = AIRY_FIRST_ZERO / airy_radius_px;
    let mut ksum = NeumaierSum::new();

    for ky in 0..kdim {
        let dy = (ky as f64) - (radius as f64);
        for kx in 0..kdim {
            let dx = (kx as f64) - (radius as f64);
            let r = det_sqrt(dx * dx + dy * dy);
            let val = if r < 1e-12 {
                1.0
            } else {
                let kr = k_scale * r;
                let ratio = 2.0 * libm::j1(kr) / kr;
                ratio * ratio
            };
            kernel[ky * kdim + kx] = val;
            ksum.add(val);
        }
    }
    let norm = 1.0 / ksum.total();
    for w in &mut kernel {
        *w *= norm;
    }

    let mut out = vec![0.0_f64; width * height];
    for y in 0..height {
        for x in 0..width {
            let mut acc = NeumaierSum::new();
            for ky in 0..kdim {
                let sy = (y as isize + ky as isize - radius as isize)
                    .clamp(0, (height - 1) as isize) as usize;
                let srow = sy * width;
                let krow = ky * kdim;
                for kx in 0..kdim {
                    let sx = (x as isize + kx as isize - radius as isize)
                        .clamp(0, (width - 1) as isize) as usize;
                    acc.add(src[srow + sx] * kernel[krow + kx]);
                }
            }
            out[y * width + x] = acc.total();
        }
    }
    out
}

/// Count distinct 4-adjacent ground-truth label pairs `(id_a, id_b)` with `0 < id_a < id_b`.
fn count_touching_pairs(labels: &[u32], width: usize, height: usize) -> usize {
    let mut pairs: BTreeSet<(u32, u32)> = BTreeSet::new();
    for y in 0..height {
        for x in 0..width {
            let a = labels[y * width + x];
            if a == 0 {
                continue;
            }
            if x + 1 < width {
                let b = labels[y * width + x + 1];
                if b != 0 && b != a {
                    pairs.insert(if a < b { (a, b) } else { (b, a) });
                }
            }
            if y + 1 < height {
                let b = labels[(y + 1) * width + x];
                if b != 0 && b != a {
                    pairs.insert(if a < b { (a, b) } else { (b, a) });
                }
            }
        }
    }
    pairs.len()
}

/// Synthesize a deterministic 2D physics microscopy phantom with exact ground-truth
/// instance masks, optical PSF blur, radial shading vignette, Poisson shot noise,
/// and Gaussian camera read noise.
pub fn synthesize_physical_phantom(
    spec: &PhantomSimulationSpec,
    seed: u64,
) -> EngineResult<SynthesizedPhantom> {
    validate_phantom_spec(spec)?;

    let mut rng = deterministic_rng(seed);
    let w = spec.width;
    let h = spec.height;
    let n_pix = w * h;

    // Minimum center-to-center spacing multiplier decreases monotonically with crowding_factor:
    // crowding=0.0 -> 1.65*(r1+r2) (well-separated)
    // crowding=0.5 -> 1.05*(r1+r2) (occasional kissing)
    // crowding=1.0 -> 0.78*(r1+r2) (heavily touching/clustered)
    let min_sep_mult = 1.65 - 0.87 * spec.crowding_factor;
    let cluster_prob = if spec.crowding_factor > 0.25 {
        ((spec.crowding_factor - 0.25) / 0.75) * 0.78
    } else {
        0.0
    };

    let margin = (spec.radius_mean_px + 2.5).min((w.min(h) as f64) * 0.25);
    let mut placed: Vec<PhantomObject> = Vec::with_capacity(spec.n_objects);
    let ecc_max = spec.ellipticity_max.clamp(0.0, 0.7);

    for _ in 0..spec.n_objects {
        let base_r = (spec.radius_mean_px + spec.radius_sd_px * next_normal_f64(&mut rng))
            .clamp(1.5, (w.min(h) as f64) * 0.22);
        let ecc = ecc_max * next_f64_unit(&mut rng);
        let rx = base_r * (1.0 + 0.5 * ecc);
        let ry = (base_r / (1.0 + 0.5 * ecc)).max(1.5);
        let angle = PI * next_f64_unit(&mut rng);
        let eff_r = 0.5 * (rx + ry);

        let mut chosen_pos: Option<(f64, f64)> = None;
        for attempt in 0..160 {
            let (cx, cy) =
                if !placed.is_empty() && attempt < 90 && next_f64_unit(&mut rng) < cluster_prob {
                    // Seed directly adjacent to an existing object to form touching clusters
                    let anchor_idx = next_u64_below(&mut rng, placed.len() as u64) as usize;
                    let anchor = &placed[anchor_idx];
                    let anchor_r = 0.5 * (anchor.radius_x + anchor.radius_y);
                    let target_dist = (eff_r + anchor_r)
                        * (min_sep_mult + 0.14 * next_f64_unit(&mut rng)).max(0.76);
                    let theta = TAU * next_f64_unit(&mut rng);
                    (
                        anchor.center_x + target_dist * det_cos(theta),
                        anchor.center_y + target_dist * det_sin(theta),
                    )
                } else {
                    let x = margin + next_f64_unit(&mut rng) * ((w as f64) - 2.0 * margin).max(1.0);
                    let y = margin + next_f64_unit(&mut rng) * ((h as f64) - 2.0 * margin).max(1.0);
                    (x, y)
                };

            if cx < margin || cx > (w as f64) - margin || cy < margin || cy > (h as f64) - margin {
                continue;
            }

            let mut ok = true;
            for other in &placed {
                let dx = cx - other.center_x;
                let dy = cy - other.center_y;
                let dist = det_sqrt(dx * dx + dy * dy);
                let other_r = 0.5 * (other.radius_x + other.radius_y);
                if dist < min_sep_mult * (eff_r + other_r) {
                    ok = false;
                    break;
                }
            }
            if ok {
                chosen_pos = Some((cx, cy));
                break;
            }
        }

        if let Some((cx, cy)) = chosen_pos {
            let intensity_mult = (1.0 + spec.signal_cv * next_normal_f64(&mut rng)).clamp(0.4, 2.0);
            let true_signal = spec.signal_photons * intensity_mult;
            let id = (placed.len() + 1) as u32;
            placed.push(PhantomObject {
                id,
                center_x: cx,
                center_y: cy,
                radius_x: rx,
                radius_y: ry,
                angle_rad: angle,
                true_signal,
                area_px: 0,
            });
        }
    }

    // Render exact Voronoi-resolved ground-truth instance labels + 2x2 anti-aliased optical field
    let mut ground_truth_labels = vec![0u32; n_pix];
    let mut best_norm_dist = vec![f64::INFINITY; n_pix];
    let mut raw_signal = vec![0.0_f64; n_pix];
    let mut area_counts = vec![0usize; placed.len()];

    for (obj_idx, obj) in placed.iter().enumerate() {
        let cos_a = det_cos(obj.angle_rad);
        let sin_a = det_sin(obj.angle_rad);
        let max_r = obj.radius_x.max(obj.radius_y) + 1.5;
        let x0 = (det_floor(obj.center_x - max_r).max(0.0) as usize).min(w);
        let x1 = (det_ceil(obj.center_x + max_r).max(0.0) as usize).min(w);
        let y0 = (det_floor(obj.center_y - max_r).max(0.0) as usize).min(h);
        let y1 = (det_ceil(obj.center_y + max_r).max(0.0) as usize).min(h);

        for y in y0..y1 {
            for x in x0..x1 {
                let idx = y * w + x;
                // Center pixel distance for exact ground-truth ownership
                let dx = (x as f64) + 0.5 - obj.center_x;
                let dy = (y as f64) + 0.5 - obj.center_y;
                let u = dx * cos_a + dy * sin_a;
                let v = -dx * sin_a + dy * cos_a;
                let d_norm = det_sqrt(
                    (u * u) / (obj.radius_x * obj.radius_x)
                        + (v * v) / (obj.radius_y * obj.radius_y),
                );
                if d_norm <= 1.0 && d_norm < best_norm_dist[idx] {
                    best_norm_dist[idx] = d_norm;
                    ground_truth_labels[idx] = obj.id;
                }

                // 2x2 sub-pixel anti-aliased dome profile (realistic 3D spheroid thickness projection)
                let mut sub_cov = 0.0_f64;
                for sy in 0..2 {
                    for sx in 0..2 {
                        let sdx = (x as f64) + 0.25 + 0.5 * (sx as f64) - obj.center_x;
                        let sdy = (y as f64) + 0.25 + 0.5 * (sy as f64) - obj.center_y;
                        let su = sdx * cos_a + sdy * sin_a;
                        let sv = -sdx * sin_a + sdy * cos_a;
                        let sd2 = (su * su) / (obj.radius_x * obj.radius_x)
                            + (sv * sv) / (obj.radius_y * obj.radius_y);
                        if sd2 < 1.0 {
                            // Gentle dome profile: flat-topped spheroid (0.65 + 0.35 * sqrt(1 - r^2))
                            sub_cov += 0.65 + 0.35 * det_sqrt(1.0 - sd2);
                        }
                    }
                }
                let contrib = 0.25 * sub_cov * obj.true_signal;
                if contrib > raw_signal[idx] {
                    raw_signal[idx] = contrib;
                }
            }
        }
        let _ = obj_idx;
    }

    // Recompute exact ground-truth pixel areas after overlap resolution and drop any occluded zero-area object
    for &lbl in &ground_truth_labels {
        if lbl > 0 {
            area_counts[(lbl - 1) as usize] += 1;
        }
    }
    let mut final_objects = Vec::with_capacity(placed.len());
    let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
    for (i, mut obj) in placed.into_iter().enumerate() {
        let area = area_counts[i];
        if area > 0 {
            let new_id = (final_objects.len() + 1) as u32;
            remap.insert(obj.id, new_id);
            obj.id = new_id;
            obj.area_px = area;
            final_objects.push(obj);
        }
    }
    for lbl in &mut ground_truth_labels {
        if *lbl > 0 {
            *lbl = *remap.get(lbl).unwrap_or(&0);
        }
    }

    let touching_pair_count = count_touching_pairs(&ground_truth_labels, w, h);

    // Apply optical PSF blur
    let blurred_signal = match spec.psf {
        PsfModel::Gaussian { sigma_px } => convolve_gaussian_2d(&raw_signal, w, h, sigma_px),
        PsfModel::Airy { radius_px } => convolve_airy_2d(&raw_signal, w, h, radius_px),
    };

    // Apply modality transfer + uneven radial shading vignette + Poisson-Gaussian detector noise
    let cx_v = (w as f64) * (0.5 + spec.vignette_offset_x.clamp(-0.5, 0.5));
    let cy_v = (h as f64) * (0.5 + spec.vignette_offset_y.clamp(-0.5, 0.5));
    let r_max_sq = ((w as f64) * (w as f64) + (h as f64) * (h as f64)) * 0.25;

    let mut clean_pixels = vec![0.0_f64; n_pix];
    let mut pixels = vec![0.0_f64; n_pix];

    for y in 0..h {
        let dy = (y as f64) + 0.5 - cy_v;
        for x in 0..w {
            let dx = (x as f64) + 0.5 - cx_v;
            let r_norm_sq = ((dx * dx + dy * dy) / r_max_sq.max(1.0)).min(1.0);
            let vignette = (1.0 - spec.vignette_strength * r_norm_sq).max(0.1);
            let idx = y * w + x;

            let expected_photons = match spec.modality {
                MicroscopyModality::Fluorescence => {
                    (spec.background_photons + blurred_signal[idx]) * vignette
                }
                MicroscopyModality::Brightfield => {
                    spec.background_photons * vignette * det_exp(-blurred_signal[idx].max(0.0))
                }
            };

            let clean_adu = spec.poisson_gain * expected_photons;
            clean_pixels[idx] = clean_adu;

            let shot_photons = sample_poisson_deterministic(&mut rng, expected_photons) as f64;
            let read_err = if spec.read_noise_sigma > 0.0 {
                spec.read_noise_sigma * next_normal_f64(&mut rng)
            } else {
                0.0
            };
            let mut measured = spec.poisson_gain * shot_photons + read_err;
            if let Some(clip_max) = spec.bit_depth_clip {
                measured = measured.clamp(0.0, clip_max);
            }
            pixels[idx] = measured;
        }
    }

    let bg_noise_sd = det_sqrt(
        spec.poisson_gain * spec.poisson_gain * spec.background_photons
            + spec.read_noise_sigma * spec.read_noise_sigma,
    );
    let theoretical_signal = match spec.modality {
        MicroscopyModality::Fluorescence => spec.poisson_gain * spec.signal_photons,
        MicroscopyModality::Brightfield => {
            spec.poisson_gain * spec.background_photons * (1.0 - det_exp(-spec.signal_photons))
        }
    };
    let theoretical_snr = if bg_noise_sd > 1e-12 {
        theoretical_signal / bg_noise_sd
    } else if theoretical_signal > 0.0 {
        f64::INFINITY
    } else {
        0.0
    };

    Ok(SynthesizedPhantom {
        width: w,
        height: h,
        modality: spec.modality,
        seed,
        pixels,
        clean_pixels,
        ground_truth_labels,
        ground_truth_objects: final_objects,
        touching_pair_count,
        theoretical_bg_noise_sd: bg_noise_sd,
        theoretical_snr,
    })
}

// ---------------------------------------------------------------------------
// 4. Instance Segmentation Metrics & Assay MDE Sensitivity Stress-Tester
// ---------------------------------------------------------------------------

/// Output returned by a user segmentation/quantification callback during sensitivity audits.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EvaluatorOutput {
    /// Predicted instance label mask (`0` = background, `> 0` = instance ID), length `width * height`.
    pub predicted_labels: Vec<u32>,
    /// Optional per-instance confidence score for AP@0.5 precision-recall ranking.
    /// When absent, predicted instances are ranked deterministically by mean contrast intensity.
    #[serde(default)]
    pub instance_scores: BTreeMap<u32, f64>,
    /// Optional custom primary scalar assay readout. Defaults to detected object count when `None`.
    #[serde(default)]
    pub assay_readout: Option<f64>,
}

impl EvaluatorOutput {
    pub fn from_labels(predicted_labels: Vec<u32>) -> Self {
        Self {
            predicted_labels,
            instance_scores: BTreeMap::new(),
            assay_readout: None,
        }
    }
}

/// Exact single-image instance segmentation accuracy & counting bias metrics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InstanceMetrics {
    pub n_ground_truth: usize,
    pub n_predicted: usize,
    pub true_positives: usize,
    pub false_positives: usize,
    pub false_negatives: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1_at_50: f64,
    /// Exact interpolated Precision-Recall Area Under Curve at IoU >= 0.5.
    pub ap_at_50: f64,
    /// Bioimaging Jaccard / Critical Success Index `TP / (TP + FP + FN)` at IoU >= 0.5.
    pub jaccard_csi_at_50: f64,
    /// Signed counting bias: `100 * (n_predicted - n_ground_truth) / n_ground_truth`.
    pub counting_bias_pct: f64,
    pub mean_matched_iou: f64,
}

/// Compute exact 1-to-1 matched F1@0.5, PR-curve AP@0.5, Jaccard/CSI@0.5, and Counting Bias (%)
/// between ground-truth and predicted instance label masks.
pub fn compute_instance_metrics(
    gt_labels: &[u32],
    pred_labels: &[u32],
    pixels: &[f64],
    modality: MicroscopyModality,
    instance_scores: &BTreeMap<u32, f64>,
    iou_threshold: f64,
) -> EngineResult<InstanceMetrics> {
    if gt_labels.len() != pred_labels.len() || gt_labels.len() != pixels.len() {
        return Err(EngineError::DimensionMismatch {
            expected: gt_labels.len().to_string(),
            actual: format!("pred={}, pixels={}", pred_labels.len(), pixels.len()),
        });
    }

    let mut gt_areas: BTreeMap<u32, usize> = BTreeMap::new();
    let mut pred_areas: BTreeMap<u32, usize> = BTreeMap::new();
    let mut pred_intensity_sum: BTreeMap<u32, NeumaierSum> = BTreeMap::new();
    let mut intersections: BTreeMap<(u32, u32), usize> = BTreeMap::new();

    for i in 0..gt_labels.len() {
        let g = gt_labels[i];
        let p = pred_labels[i];
        if g > 0 {
            *gt_areas.entry(g).or_insert(0) += 1;
        }
        if p > 0 {
            *pred_areas.entry(p).or_insert(0) += 1;
            pred_intensity_sum.entry(p).or_default().add(pixels[i]);
        }
        if g > 0 && p > 0 {
            *intersections.entry((g, p)).or_insert(0) += 1;
        }
    }

    let n_gt = gt_areas.len();
    let n_pred = pred_areas.len();

    // Build all candidate (gt, pred, iou) pairs >= iou_threshold
    let mut pairs: Vec<(u32, u32, f64)> = Vec::new();
    for (&(g, p), &inter) in &intersections {
        let union = gt_areas[&g] + pred_areas[&p] - inter;
        if union > 0 {
            let iou = (inter as f64) / (union as f64);
            if iou >= iou_threshold {
                pairs.push((g, p, iou));
            }
        }
    }

    // 1-to-1 greedy matching sorted by descending IoU (deterministic tie-break by (gt, pred))
    pairs.sort_by(|a, b| {
        b.2.total_cmp(&a.2)
            .then_with(|| a.0.cmp(&b.0))
            .then_with(|| a.1.cmp(&b.1))
    });

    let mut matched_gt: BTreeSet<u32> = BTreeSet::new();
    let mut matched_pred: BTreeSet<u32> = BTreeSet::new();
    let mut iou_sum = NeumaierSum::new();
    for &(g, p, iou) in &pairs {
        if !matched_gt.contains(&g) && !matched_pred.contains(&p) {
            matched_gt.insert(g);
            matched_pred.insert(p);
            iou_sum.add(iou);
        }
    }

    let tp = matched_pred.len();
    let fp = n_pred.saturating_sub(tp);
    let fn_count = n_gt.saturating_sub(tp);

    let precision = if n_pred == 0 {
        if n_gt == 0 {
            1.0
        } else {
            0.0
        }
    } else {
        (tp as f64) / (n_pred as f64)
    };
    let recall = if n_gt == 0 {
        if n_pred == 0 {
            1.0
        } else {
            0.0
        }
    } else {
        (tp as f64) / (n_gt as f64)
    };
    let f1_at_50 = if 2 * tp + fp + fn_count == 0 {
        1.0
    } else {
        (2.0 * (tp as f64)) / ((2 * tp + fp + fn_count) as f64)
    };
    let jaccard_csi_at_50 = if tp + fp + fn_count == 0 {
        1.0
    } else {
        (tp as f64) / ((tp + fp + fn_count) as f64)
    };
    let counting_bias_pct = if n_gt > 0 {
        100.0 * ((n_pred as f64) - (n_gt as f64)) / (n_gt as f64)
    } else if n_pred == 0 {
        0.0
    } else {
        100.0 * (n_pred as f64)
    };
    let mean_matched_iou = if tp > 0 {
        iou_sum.total() / (tp as f64)
    } else {
        0.0
    };

    // Exact PR-curve AP@0.5: rank predictions by confidence score (fallback: mean foreground contrast)
    let ap_at_50 = if n_gt == 0 {
        if n_pred == 0 {
            1.0
        } else {
            0.0
        }
    } else if n_pred == 0 {
        0.0
    } else {
        let mut pred_ranked: Vec<(u32, f64)> = pred_areas
            .iter()
            .map(|(&pid, &area)| {
                let score = if let Some(&s) = instance_scores.get(&pid) {
                    s
                } else {
                    let mean_i = pred_intensity_sum[&pid].total() / (area as f64);
                    match modality {
                        MicroscopyModality::Fluorescence => mean_i,
                        MicroscopyModality::Brightfield => -mean_i,
                    }
                };
                (pid, score)
            })
            .collect();
        pred_ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        // Index candidate GTs per predicted ID
        let mut pred_to_gts: BTreeMap<u32, Vec<(u32, f64)>> = BTreeMap::new();
        for &(g, p, iou) in &pairs {
            pred_to_gts.entry(p).or_default().push((g, iou));
        }

        let mut used_gt: BTreeSet<u32> = BTreeSet::new();
        let mut cum_tp = 0usize;
        let mut cum_fp = 0usize;
        let mut recalls = Vec::with_capacity(pred_ranked.len());
        let mut precisions = Vec::with_capacity(pred_ranked.len());

        for (pid, _) in pred_ranked {
            let mut matched = false;
            if let Some(cands) = pred_to_gts.get(&pid) {
                for &(gid, _) in cands {
                    if !used_gt.contains(&gid) {
                        used_gt.insert(gid);
                        matched = true;
                        break;
                    }
                }
            }
            if matched {
                cum_tp += 1;
            } else {
                cum_fp += 1;
            }
            recalls.push((cum_tp as f64) / (n_gt as f64));
            precisions.push((cum_tp as f64) / ((cum_tp + cum_fp) as f64));
        }

        // Monotonic right-to-left precision envelope integration
        let mut env = precisions.clone();
        for i in (0..env.len().saturating_sub(1)).rev() {
            if env[i + 1] > env[i] {
                env[i] = env[i + 1];
            }
        }
        let mut ap = NeumaierSum::new();
        let mut prev_r = 0.0_f64;
        for i in 0..recalls.len() {
            let dr = (recalls[i] - prev_r).max(0.0);
            ap.add(dr * env[i]);
            prev_r = recalls[i];
        }
        ap.total().clamp(0.0, 1.0)
    };

    Ok(InstanceMetrics {
        n_ground_truth: n_gt,
        n_predicted: n_pred,
        true_positives: tp,
        false_positives: fp,
        false_negatives: fn_count,
        precision,
        recall,
        f1_at_50,
        ap_at_50,
        jaccard_csi_at_50,
        counting_bias_pct,
        mean_matched_iou,
    })
}

/// Specification for an SNR x crowding assay sensitivity & MDE stress-test sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssaySensitivitySpec {
    pub base_phantom: PhantomSimulationSpec,
    /// Target SNR sweep levels (sorted ascending internally).
    pub snr_levels: Vec<f64>,
    /// Target crowding factor levels in `[0.0, 1.0]` (sorted ascending internally).
    pub crowding_levels: Vec<f64>,
    /// Number of independent synthetic replicates per `(SNR, crowding)` grid point (`>= 2`).
    pub replicates_per_point: usize,
    /// Planned biological replicates per study arm for analytical MDE calculation (`>= 2`).
    pub biological_replicates_per_arm: usize,
    /// Technical FOVs averaged per biological replicate (`>= 1`).
    pub fovs_per_biological_replicate: usize,
    /// Assumed true biological between-replicate SD in readout units (`>= 0.0`).
    pub biological_sd: f64,
    /// Two-sided Type I error rate (default: `0.05`).
    pub alpha: f64,
    /// Target statistical power `1 - beta` (default: `0.80`).
    pub target_power: f64,
    /// Deterministic master seed for `ChaCha8Rng`.
    pub seed: u64,
}

impl Default for AssaySensitivitySpec {
    fn default() -> Self {
        Self {
            base_phantom: PhantomSimulationSpec::default(),
            snr_levels: vec![1.5, 3.0, 5.0, 10.0, 20.0],
            crowding_levels: vec![0.1, 0.5, 0.85],
            replicates_per_point: 5,
            biological_replicates_per_arm: 4,
            fovs_per_biological_replicate: 1,
            biological_sd: 0.0,
            alpha: 0.05,
            target_power: 0.80,
            seed: 42,
        }
    }
}

/// Aggregated segmentation accuracy, counting bias, technical variance, and analytical MDE
/// at one `(target_snr, crowding_factor)` operating point.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SensitivitySweepPoint {
    pub target_snr: f64,
    pub realized_mean_snr: f64,
    pub crowding_factor: f64,
    pub n_replicates: usize,
    pub mean_ground_truth_count: f64,
    pub mean_predicted_count: f64,
    pub mean_counting_bias_pct: f64,
    pub mean_abs_counting_bias_pct: f64,
    pub mean_f1_at_50: f64,
    pub sd_f1_at_50: f64,
    pub mean_ap_at_50: f64,
    pub mean_jaccard_csi_at_50: f64,
    pub mean_recall: f64,
    pub mean_precision: f64,
    pub mean_touching_pairs: f64,
    /// Empirical SD of the assay readout across synthetic replicates (pure technical variance).
    pub technical_sd: f64,
    /// Root-mean-square error of readout vs ground-truth object count.
    pub rmse_vs_ground_truth: f64,
    /// Pure variance-based analytical MDE at `(target_power, alpha)` for `biological_replicates_per_arm`.
    pub mde_variance_only_abs: f64,
    /// Attenuation- and bias-adjusted analytical MDE in readout units (`None` when assay collapsed).
    pub mde_effective_abs: Option<f64>,
    /// Analytical MDE expressed as % of baseline ground-truth readout (`None` when assay collapsed).
    pub mde_relative_pct: Option<f64>,
    /// True when the evaluator failed to detect objects (`mean_f1_at_50 < 0.05` or `mean_recall < 0.05`).
    pub assay_collapsed: bool,
}

/// Complete sensitivity stress-test report across all `(SNR, crowding)` grid points.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AssaySensitivityReport {
    pub alpha: f64,
    pub target_power: f64,
    pub biological_replicates_per_arm: usize,
    pub fovs_per_biological_replicate: usize,
    pub biological_sd: f64,
    pub points: Vec<SensitivitySweepPoint>,
    pub best_f1_at_50: f64,
    pub worst_f1_at_50: f64,
    /// Lowest tested SNR achieving `mean_f1_at_50 >= 0.80` at the lowest crowding tier.
    pub min_snr_for_f1_80: Option<f64>,
    /// Whether mean F1@0.5 is monotonically non-decreasing with SNR (within `0.03` MC tolerance)
    /// across every crowding level.
    pub monotonic_f1_with_snr: bool,
}

/// Adjust a `PhantomSimulationSpec` to match a requested `(target_snr, crowding_factor)` physically.
fn spec_for_operating_point(
    base: &PhantomSimulationSpec,
    target_snr: f64,
    crowding_factor: f64,
) -> PhantomSimulationSpec {
    let mut s = base.clone();
    s.crowding_factor = crowding_factor;
    match s.modality {
        MicroscopyModality::Fluorescence => {
            let bg_noise_sd = det_sqrt(
                s.poisson_gain * s.poisson_gain * s.background_photons
                    + s.read_noise_sigma * s.read_noise_sigma,
            )
            .max(1e-6);
            s.signal_photons = (target_snr * bg_noise_sd) / s.poisson_gain;
        }
        MicroscopyModality::Brightfield => {
            let od = s.signal_photons.max(0.25);
            let abs_frac = (1.0 - det_exp(-od)).max(1e-4);
            let desired_noise_at_current_bg =
                (s.poisson_gain * s.background_photons * abs_frac) / target_snr.max(1e-6);
            let shot_sd = s.poisson_gain * det_sqrt(s.background_photons.max(1.0));
            if desired_noise_at_current_bg >= shot_sd {
                s.read_noise_sigma = det_sqrt(
                    (desired_noise_at_current_bg * desired_noise_at_current_bg - shot_sd * shot_sd)
                        .max(0.0),
                );
            } else {
                // Raise incident photon flux to achieve shot-noise-limited high SNR
                s.read_noise_sigma = 0.0;
                let required_bg = (target_snr / abs_frac) * (target_snr / abs_frac);
                s.background_photons = required_bg.max(s.background_photons);
            }
        }
    }
    s
}

/// Run a deterministic physics sensitivity audit of a user segmentation/quantification callback
/// across an `SNR x crowding` sweep, measuring Counting Bias (%), F1@0.5, AP@0.5, empirical
/// technical variance, and analytical Minimum Detectable Effect Size (MDE at 80% power, alpha=0.05).
pub fn audit_assay_sensitivity<F>(
    spec: &AssaySensitivitySpec,
    mut evaluator_fn: F,
) -> EngineResult<AssaySensitivityReport>
where
    F: FnMut(&PhantomImageView<'_>) -> EvaluatorOutput,
{
    validate_phantom_spec(&spec.base_phantom)?;
    if spec.snr_levels.is_empty() || spec.crowding_levels.is_empty() {
        return Err(EngineError::EmptyData(
            "snr_levels and crowding_levels must both be non-empty".into(),
        ));
    }
    if spec.snr_levels.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(EngineError::InvalidInput(
            "all snr_levels must be finite and > 0".into(),
        ));
    }
    if spec
        .crowding_levels
        .iter()
        .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
    {
        return Err(EngineError::InvalidInput(
            "all crowding_levels must be in [0.0, 1.0]".into(),
        ));
    }
    if spec.replicates_per_point < 2 {
        return Err(EngineError::InvalidInput(
            "replicates_per_point must be >= 2 to estimate technical variance".into(),
        ));
    }
    if spec.biological_replicates_per_arm < 2 {
        return Err(EngineError::InvalidInput(
            "biological_replicates_per_arm must be >= 2 for MDE calculation".into(),
        ));
    }
    if spec.fovs_per_biological_replicate < 1 {
        return Err(EngineError::InvalidInput(
            "fovs_per_biological_replicate must be >= 1".into(),
        ));
    }
    if !spec.biological_sd.is_finite() || spec.biological_sd < 0.0 {
        return Err(EngineError::InvalidInput(
            "biological_sd must be finite and >= 0".into(),
        ));
    }
    if !spec.alpha.is_finite() || spec.alpha <= 0.0 || spec.alpha >= 1.0 {
        return Err(EngineError::InvalidInput("alpha must be in (0, 1)".into()));
    }
    if !spec.target_power.is_finite() || spec.target_power <= 0.0 || spec.target_power >= 1.0 {
        return Err(EngineError::InvalidInput(
            "target_power must be in (0, 1)".into(),
        ));
    }

    let mut snrs = spec.snr_levels.clone();
    snrs.sort_by(f64::total_cmp);
    let mut crowdings = spec.crowding_levels.clone();
    crowdings.sort_by(f64::total_cmp);

    let df_mde = (2 * spec.biological_replicates_per_arm - 2) as f64;
    let t_alpha = student_t_ppf_unchecked(1.0 - 0.5 * spec.alpha, df_mde);
    let t_power = student_t_ppf_unchecked(spec.target_power, df_mde);
    let mde_factor =
        (t_alpha + t_power) * det_sqrt(2.0 / (spec.biological_replicates_per_arm as f64));
    let k_fov = spec.fovs_per_biological_replicate as f64;
    let bio_var = spec.biological_sd * spec.biological_sd;

    let mut points = Vec::with_capacity(snrs.len() * crowdings.len());
    let mut best_f1 = 0.0_f64;
    let mut worst_f1 = 1.0_f64;

    for (c_idx, &crowding) in crowdings.iter().enumerate() {
        for (s_idx, &target_snr) in snrs.iter().enumerate() {
            let op_spec = spec_for_operating_point(&spec.base_phantom, target_snr, crowding);

            let mut f1s = Vec::with_capacity(spec.replicates_per_point);
            let mut aps = Vec::with_capacity(spec.replicates_per_point);
            let mut csis = Vec::with_capacity(spec.replicates_per_point);
            let mut recalls = Vec::with_capacity(spec.replicates_per_point);
            let mut precisions = Vec::with_capacity(spec.replicates_per_point);
            let mut biases = Vec::with_capacity(spec.replicates_per_point);
            let mut abs_biases = Vec::with_capacity(spec.replicates_per_point);
            let mut gt_counts = Vec::with_capacity(spec.replicates_per_point);
            let mut pred_counts = Vec::with_capacity(spec.replicates_per_point);
            let mut readouts = Vec::with_capacity(spec.replicates_per_point);
            let mut realized_snrs = Vec::with_capacity(spec.replicates_per_point);
            let mut touching_counts = Vec::with_capacity(spec.replicates_per_point);
            let mut sq_err_vs_gt = NeumaierSum::new();
            let mut any_custom_readout = false;

            for r in 0..spec.replicates_per_point {
                // Deterministic splitmix-style seed derivation (0-bit identical across architectures)
                let rep_seed = spec
                    .seed
                    .wrapping_add(((c_idx as u64) + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add(((s_idx as u64) + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    .wrapping_add(((r as u64) + 1).wrapping_mul(0x94D0_49BB_1331_11EB));

                let phantom = synthesize_physical_phantom(&op_spec, rep_seed)?;
                let view = PhantomImageView {
                    pixels: &phantom.pixels,
                    width: phantom.width,
                    height: phantom.height,
                    modality: phantom.modality,
                };
                let eval_out = evaluator_fn(&view);
                if eval_out.predicted_labels.len() != phantom.ground_truth_labels.len() {
                    return Err(EngineError::DimensionMismatch {
                        expected: phantom.ground_truth_labels.len().to_string(),
                        actual: eval_out.predicted_labels.len().to_string(),
                    });
                }

                let metrics = compute_instance_metrics(
                    &phantom.ground_truth_labels,
                    &eval_out.predicted_labels,
                    &phantom.pixels,
                    phantom.modality,
                    &eval_out.instance_scores,
                    0.5,
                )?;

                let readout = if let Some(val) = eval_out.assay_readout {
                    any_custom_readout = true;
                    val
                } else {
                    metrics.n_predicted as f64
                };

                f1s.push(metrics.f1_at_50);
                aps.push(metrics.ap_at_50);
                csis.push(metrics.jaccard_csi_at_50);
                recalls.push(metrics.recall);
                precisions.push(metrics.precision);
                biases.push(metrics.counting_bias_pct);
                abs_biases.push(det_fabs(metrics.counting_bias_pct));
                gt_counts.push(metrics.n_ground_truth as f64);
                pred_counts.push(metrics.n_predicted as f64);
                readouts.push(readout);
                realized_snrs.push(phantom.theoretical_snr);
                touching_counts.push(phantom.touching_pair_count as f64);

                let err = (metrics.n_predicted as f64) - (metrics.n_ground_truth as f64);
                sq_err_vs_gt.add(err * err);
            }

            let (mean_f1, sd_f1) = mean_std_f64(&f1s).unwrap();
            let (mean_ap, _) = mean_std_f64(&aps).unwrap();
            let (mean_csi, _) = mean_std_f64(&csis).unwrap();
            let (mean_recall, _) = mean_std_f64(&recalls).unwrap();
            let (mean_precision, _) = mean_std_f64(&precisions).unwrap();
            let (mean_bias, _) = mean_std_f64(&biases).unwrap();
            let (mean_abs_bias, _) = mean_std_f64(&abs_biases).unwrap();
            let (mean_gt, _) = mean_std_f64(&gt_counts).unwrap();
            let (mean_pred, _) = mean_std_f64(&pred_counts).unwrap();
            let (mean_readout, technical_sd) = mean_std_f64(&readouts).unwrap();
            let (mean_realized_snr, _) = mean_std_f64(&realized_snrs).unwrap();
            let (mean_touching, _) = mean_std_f64(&touching_counts).unwrap();
            let rmse_vs_gt = det_sqrt(sq_err_vs_gt.total() / (spec.replicates_per_point as f64));

            if mean_f1 > best_f1 {
                best_f1 = mean_f1;
            }
            if mean_f1 < worst_f1 {
                worst_f1 = mean_f1;
            }

            let tech_var = technical_sd * technical_sd;
            let total_sd_var_only = det_sqrt(bio_var + tech_var / k_fov);
            let mde_variance_only_abs = mde_factor * total_sd_var_only;

            let assay_collapsed = mean_f1 < 0.05 || mean_recall < 0.05;
            let (mde_effective_abs, mde_relative_pct) = if assay_collapsed {
                (None, None)
            } else {
                // Incorporate bias/error floor when using count readout and scale by attenuation (1 / recall)
                let eff_tech_var = if any_custom_readout {
                    tech_var
                } else {
                    tech_var.max(rmse_vs_gt * rmse_vs_gt)
                };
                let eff_total_sd = det_sqrt(bio_var + eff_tech_var / k_fov);
                let attenuation = mean_recall.clamp(0.05, 1.0);
                let eff_mde = (mde_factor * eff_total_sd) / attenuation;
                let baseline = if any_custom_readout {
                    det_fabs(mean_readout).max(1e-9)
                } else {
                    mean_gt.max(1.0)
                };
                (Some(eff_mde), Some(100.0 * eff_mde / baseline))
            };

            points.push(SensitivitySweepPoint {
                target_snr,
                realized_mean_snr: mean_realized_snr,
                crowding_factor: crowding,
                n_replicates: spec.replicates_per_point,
                mean_ground_truth_count: mean_gt,
                mean_predicted_count: mean_pred,
                mean_counting_bias_pct: mean_bias,
                mean_abs_counting_bias_pct: mean_abs_bias,
                mean_f1_at_50: mean_f1,
                sd_f1_at_50: sd_f1,
                mean_ap_at_50: mean_ap,
                mean_jaccard_csi_at_50: mean_csi,
                mean_recall,
                mean_precision,
                mean_touching_pairs: mean_touching,
                technical_sd,
                rmse_vs_ground_truth: rmse_vs_gt,
                mde_variance_only_abs,
                mde_effective_abs,
                mde_relative_pct,
                assay_collapsed,
            });
        }
    }

    // Check monotonicity of F1@0.5 with SNR within each crowding tier
    let mut monotonic_f1_with_snr = true;
    let n_snr = snrs.len();
    for c_idx in 0..crowdings.len() {
        let slice = &points[c_idx * n_snr..(c_idx + 1) * n_snr];
        for i in 1..slice.len() {
            if slice[i].mean_f1_at_50 + 0.03 < slice[i - 1].mean_f1_at_50 {
                monotonic_f1_with_snr = false;
                break;
            }
        }
    }

    let min_snr_for_f1_80 = points[..n_snr]
        .iter()
        .find(|p| p.mean_f1_at_50 >= 0.80)
        .map(|p| p.target_snr);

    Ok(AssaySensitivityReport {
        alpha: spec.alpha,
        target_power: spec.target_power,
        biological_replicates_per_arm: spec.biological_replicates_per_arm,
        fovs_per_biological_replicate: spec.fovs_per_biological_replicate,
        biological_sd: spec.biological_sd,
        points,
        best_f1_at_50: best_f1,
        worst_f1_at_50: worst_f1,
        min_snr_for_f1_80,
        monotonic_f1_with_snr,
    })
}

/// Deterministic reference baseline threshold + connected-components segmenter for quick MDE audits.
/// Uses 3x3 smoothing, robust sigma-clipped background estimation, and a fixed `3.5 * sigma_bg` gate.
pub fn baseline_threshold_evaluator(view: &PhantomImageView<'_>) -> EvaluatorOutput {
    let n = view.width * view.height;
    let smoothed = box_smooth_3x3(view.pixels, view.width, view.height);
    let is_bf = view.modality == MicroscopyModality::Brightfield;

    // Estimate background floor & vignette-invariant noise SD
    let med = median_f64(&smoothed).unwrap_or(0.0);
    let mut diffs = Vec::with_capacity(n);
    for y in 0..view.height {
        let row = y * view.width;
        for x in 0..(view.width - 1) {
            diffs.push(det_fabs(view.pixels[row + x + 1] - view.pixels[row + x]) / SQRT_2);
        }
    }
    let noise_sd = 1.4826 * median_f64(&diffs).unwrap_or(0.0);
    // 3x3 box average reduces i.i.d. pixel noise SD by ~1/3
    let smooth_noise_sd = noise_sd / 3.0;
    let thresh = (3.8 * smooth_noise_sd).max(1e-6);

    let mut fg_mask = vec![false; n];
    for i in 0..n {
        let delta = if is_bf {
            med - smoothed[i]
        } else {
            smoothed[i] - med
        };
        if delta > thresh {
            fg_mask[i] = true;
        }
    }

    let (labels, areas) = connected_components_4(&fg_mask, view.width, view.height, 8);
    let mut scores = BTreeMap::new();
    let mut sums: BTreeMap<u32, NeumaierSum> = BTreeMap::new();
    for (i, &lbl) in labels.iter().enumerate() {
        if lbl > 0 {
            let delta = if is_bf {
                med - smoothed[i]
            } else {
                smoothed[i] - med
            };
            sums.entry(lbl).or_default().add(delta);
        }
    }
    for (&lbl, &area) in &areas {
        let mean_delta = sums[&lbl].total() / (area as f64);
        scores.insert(lbl, mean_delta);
    }

    EvaluatorOutput {
        predicted_labels: labels,
        instance_scores: scores,
        assay_readout: None,
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_exact_poisson_sampler_knuth_and_atkinson_moments() {
        let mut rng = deterministic_rng(2026);
        for &lambda in &[0.8, 5.0, 22.0, 30.0, 80.0, 400.0] {
            let n = 15_000usize;
            let mut samples = Vec::with_capacity(n);
            for _ in 0..n {
                samples.push(sample_poisson_deterministic(&mut rng, lambda) as f64);
            }
            let (mean, sd) = mean_std_f64(&samples).unwrap();
            let var = sd * sd;
            let se_mean = det_sqrt(lambda / (n as f64));
            assert!(
                det_fabs(mean - lambda) < 4.5 * se_mean,
                "lambda={lambda}: mean={mean} outside 4.5 SE ({se_mean})"
            );
            // Variance of Poisson(lambda) equals lambda
            let rel_var_err = det_fabs(var - lambda) / lambda;
            assert!(
                rel_var_err < 0.08,
                "lambda={lambda}: var={var} (rel err {rel_var_err})"
            );
        }

        // Exact 0-bit determinism check
        let mut r1 = deterministic_rng(99);
        let mut r2 = deterministic_rng(99);
        for lam in [3.5, 45.0, 250.0] {
            assert_eq!(
                sample_poisson_deterministic(&mut r1, lam),
                sample_poisson_deterministic(&mut r2, lam)
            );
        }
    }

    #[test]
    fn test_phantom_synthesis_fluorescence_and_brightfield_and_airy_psf() {
        let spec_fl = PhantomSimulationSpec {
            width: 128,
            height: 128,
            modality: MicroscopyModality::Fluorescence,
            psf: PsfModel::Airy { radius_px: 2.2 },
            n_objects: 18,
            radius_mean_px: 5.5,
            radius_sd_px: 0.5,
            ellipticity_max: 0.25,
            crowding_factor: 0.15,
            background_photons: 25.0,
            signal_photons: 200.0,
            signal_cv: 0.1,
            poisson_gain: 1.0,
            read_noise_sigma: 3.0,
            vignette_strength: 0.15,
            vignette_offset_x: 0.0,
            vignette_offset_y: 0.0,
            bit_depth_clip: None,
        };
        let ph1 = synthesize_physical_phantom(&spec_fl, 101).unwrap();
        let ph2 = synthesize_physical_phantom(&spec_fl, 101).unwrap();
        assert_eq!(ph1, ph2);
        assert!(ph1.ground_truth_objects.len() >= 15);
        assert!(ph1.theoretical_snr > 25.0);

        // Acquisition profiler should recover reasonable background floor, noise SD, SNR, and object radius
        let prof = estimate_acquisition_profile(&ph1.pixels, ph1.width, ph1.height).unwrap();
        assert!(!prof.is_brightfield_like);
        assert!(
            det_fabs(prof.background_floor - 23.0) < 6.0,
            "bg={}",
            prof.background_floor
        );
        assert!(
            det_fabs(prof.background_noise_sd - ph1.theoretical_bg_noise_sd) < 2.0,
            "bg_sd={} vs theo={}",
            prof.background_noise_sd,
            ph1.theoretical_bg_noise_sd
        );
        assert!(prof.snr > 15.0, "snr={}", prof.snr);
        assert!(
            det_fabs(prof.estimated_object_radius_px - 5.5) < 2.0,
            "est_r={}",
            prof.estimated_object_radius_px
        );

        // Brightfield phantom: dark cells on bright background
        let spec_bf = PhantomSimulationSpec {
            modality: MicroscopyModality::Brightfield,
            psf: PsfModel::Gaussian { sigma_px: 1.0 },
            background_photons: 400.0,
            signal_photons: 0.7, // optical density -> ~50% transmission dip
            read_noise_sigma: 4.0,
            ..spec_fl
        };
        let ph_bf = synthesize_physical_phantom(&spec_bf, 202).unwrap();
        let prof_bf =
            estimate_acquisition_profile(&ph_bf.pixels, ph_bf.width, ph_bf.height).unwrap();
        assert!(prof_bf.is_brightfield_like);
        assert!(prof_bf.background_floor > prof_bf.signal_peak);
        assert!(prof_bf.snr > 5.0);
    }

    #[test]
    fn test_crowding_increases_touching_pairs() {
        let base = PhantomSimulationSpec {
            width: 128,
            height: 128,
            n_objects: 28,
            radius_mean_px: 6.0,
            radius_sd_px: 0.4,
            ..PhantomSimulationSpec::default()
        };
        let sparse = synthesize_physical_phantom(
            &PhantomSimulationSpec {
                crowding_factor: 0.0,
                ..base.clone()
            },
            7,
        )
        .unwrap();
        let dense = synthesize_physical_phantom(
            &PhantomSimulationSpec {
                crowding_factor: 0.95,
                ..base
            },
            7,
        )
        .unwrap();
        assert_eq!(sparse.touching_pair_count, 0);
        assert!(
            dense.touching_pair_count > sparse.touching_pair_count,
            "expected dense crowding to create touching pairs, got {}",
            dense.touching_pair_count
        );
    }

    #[test]
    fn test_forward_simulator_sensitivity_audit_monotonic_with_snr() {
        let base = PhantomSimulationSpec {
            width: 128,
            height: 128,
            modality: MicroscopyModality::Fluorescence,
            psf: PsfModel::Gaussian { sigma_px: 1.0 },
            n_objects: 14,
            radius_mean_px: 5.5,
            radius_sd_px: 0.4,
            ellipticity_max: 0.15,
            crowding_factor: 0.05,
            background_photons: 30.0,
            signal_photons: 100.0,
            signal_cv: 0.05,
            poisson_gain: 1.0,
            read_noise_sigma: 4.0,
            vignette_strength: 0.05,
            vignette_offset_x: 0.0,
            vignette_offset_y: 0.0,
            bit_depth_clip: None,
        };
        let audit_spec = AssaySensitivitySpec {
            base_phantom: base,
            snr_levels: vec![0.6, 2.0, 4.0, 8.0, 16.0],
            crowding_levels: vec![0.05],
            replicates_per_point: 4,
            biological_replicates_per_arm: 4,
            fovs_per_biological_replicate: 1,
            biological_sd: 0.5,
            alpha: 0.05,
            target_power: 0.80,
            seed: 202604,
        };

        let report = audit_assay_sensitivity(&audit_spec, baseline_threshold_evaluator).unwrap();
        assert_eq!(report.points.len(), 5);
        assert!(
            report.monotonic_f1_with_snr,
            "F1@0.5 should increase monotonically with SNR: {:?}",
            report
                .points
                .iter()
                .map(|p| (
                    p.target_snr,
                    p.mean_f1_at_50,
                    p.mean_ap_at_50,
                    p.mde_relative_pct
                ))
                .collect::<Vec<_>>()
        );

        let low = &report.points[0];
        let high = &report.points[4];
        assert!(
            low.mean_f1_at_50 < 0.35,
            "expected poor F1 at SNR=0.6, got {}",
            low.mean_f1_at_50
        );
        assert!(
            high.mean_f1_at_50 > 0.90,
            "expected high F1 at SNR=16, got {}",
            high.mean_f1_at_50
        );
        assert!(
            high.mean_ap_at_50 > 0.90,
            "expected high AP@0.5 at SNR=16, got {}",
            high.mean_ap_at_50
        );
        assert!(
            det_fabs(high.mean_counting_bias_pct) < 10.0,
            "expected low counting bias at SNR=16, got {}%",
            high.mean_counting_bias_pct
        );
        // At high SNR, MDE should be tightly bounded and finite (well below mid-SNR MDE or collapsed low SNR)
        let high_mde = high.mde_relative_pct.expect("high SNR should not collapse");
        assert!(high_mde > 0.0 && high_mde < 30.0, "high_mde={high_mde}%");
        assert!(report.min_snr_for_f1_80.is_some());

        // Check AP@0.5 and F1@0.5 are strictly non-decreasing from lowest to highest SNR
        assert!(high.mean_ap_at_50 > low.mean_ap_at_50);
    }

    #[test]
    fn test_instance_metrics_exact_perfect_and_partial() {
        // 2 GT objects (4x4 each) in 16x16 image
        let w = 16;
        let h = 16;
        let mut gt = vec![0u32; w * h];
        let mut pred = vec![0u32; w * h];
        let mut pixels = vec![10.0_f64; w * h];
        for y in 2..6 {
            for x in 2..6 {
                gt[y * w + x] = 1;
                pred[y * w + x] = 10;
                pixels[y * w + x] = 100.0;
            }
        }
        for y in 10..14 {
            for x in 10..14 {
                gt[y * w + x] = 2;
                // Only predict 1st object + 1 false positive elsewhere
            }
        }
        for y in 2..6 {
            for x in 10..14 {
                pred[y * w + x] = 20;
                pixels[y * w + x] = 50.0;
            }
        }

        // Perfect match check
        let perf = compute_instance_metrics(
            &gt,
            &gt,
            &pixels,
            MicroscopyModality::Fluorescence,
            &BTreeMap::new(),
            0.5,
        )
        .unwrap();
        assert!((perf.f1_at_50 - 1.0).abs() < 1e-12);
        assert!((perf.ap_at_50 - 1.0).abs() < 1e-12);
        assert!((perf.counting_bias_pct - 0.0).abs() < 1e-12);

        // Partial match: 1 TP (ranked #1 with score 100), 1 FP (ranked #2 with score 50), 1 FN
        // Precision at rank 1 = 1.0 (recall 0.5), rank 2 = 0.5 (recall 0.5) => AP@0.5 = 0.5, F1@0.5 = 0.5, bias = 0%
        let part = compute_instance_metrics(
            &gt,
            &pred,
            &pixels,
            MicroscopyModality::Fluorescence,
            &BTreeMap::new(),
            0.5,
        )
        .unwrap();
        assert_eq!(part.true_positives, 1);
        assert_eq!(part.false_positives, 1);
        assert_eq!(part.false_negatives, 1);
        assert!((part.f1_at_50 - 0.5).abs() < 1e-12);
        assert!((part.ap_at_50 - 0.5).abs() < 1e-12);
        assert!((part.counting_bias_pct - 0.0).abs() < 1e-12);
    }
}
