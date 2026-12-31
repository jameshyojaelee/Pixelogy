//! Biophysics Quantitative Compute Engines — FLIM & SMLM Suite (Wave V2-4 Track 4C).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit SHA-256 parity):
//!
//! 1. **FLIM Phasor Plot Analysis (`analyze_flim_phasor`)**
//!    - Computes exact per-pixel phasor coordinates `(g, s)` at laser repetition frequency
//!      `freq_mhz` and harmonic `n` using bin-centered Fourier integration (eliminating $O(\Delta t)$
//!      discrete phase bias on the universal semicircle).
//!    - Optional IRF / reference-dye phase & modulation calibration (`reference_decay` +
//!      `reference_tau_ns`, where `0.0` = pure scattering/SHG IRF and `> 0` = reference fluorophore).
//!    - Single-component phase lifetime (`tau_phi_ns`) and modulation lifetime (`tau_m_ns`),
//!      universal-semicircle distance QC, and 2-component tie-line linear unmixing (both intensity
//!      fractions $f_1, f_2$ and molar/amplitude fractions $\alpha_1, \alpha_2$).
//!
//! 2. **FLIM TCSPC Decay Curve Fitting (`fit_flim_decay`)**
//!    - Deterministic `libm`-backed multi-start Variable-Projection + damped Levenberg–Marquardt
//!      nonlinear fitting of single-exponential ($I(t) = A e^{-t/\tau} + B$) and bi-exponential
//!      ($I(t) = A_1 e^{-t/\tau_1} + A_2 e^{-t/\tau_2} + B$) fluorescence lifetime decays.
//!    - Supports Poisson photon-counting weights ($w_i = 1/\max(I_i, 1)$) or uniform weights,
//!      reporting amplitude-weighted mean lifetime (`tau_amp_ns`), intensity-weighted mean lifetime
//!      (`tau_int_ns`), reduced $\chi^2_r$, $R^2$, and finite-sample AICc model selection.
//!
//! 3. **SMLM (STORM / PALM) Deterministic Spatial-Grid DBSCAN (`analyze_smlm_dbscan`)**
//!    - Exact Ester et al. (1996) 2D & 3D DBSCAN accelerated by a deterministic `BTreeMap` spatial
//!      hash grid (`eps_nm`, `min_pts`), returning per-cluster localization count, centroid,
//!      radius of gyration (`nm`), exact 2D Andrew's monotone-chain convex hull area (`nm2`) &
//!      perimeter (`nm`), density (`/nm2` & `/um2`), and global `% clustered`.
//!
//! 4. **SMLM Fourier Ring Correlation (`compute_smlm_frc`)**
//!    - Nieuwenhuizen et al. (2013) *Nature Methods* super-resolution resolution estimator:
//!      deterministic `ChaCha8Rng` 50/50 half-split of localizations, sub-pixel bilinear
//!      super-resolution rendering, 2D Tukey apodization, deterministic `libm` 2D FFT ring
//!      correlation curve, and exact interpolated intersection with the **1/7 (`0.143`)** threshold.

use std::collections::{BTreeMap, VecDeque};

use serde::{Deserialize, Serialize};

use crate::deconv::fft_2d;
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_atan2, det_ceil, det_cos, det_exp, det_fabs, det_floor, det_hypot, det_ln, det_round,
    det_sin, det_sqrt, deterministic_rng, deterministic_shuffle, mean_std_f64, median_f64,
    solve_linear_system, NeumaierSum, LN_2, PI, TAU,
};
use crate::provenance::hash_bytes_sha256;

/// Canonical fixed 1/7 (~0.142857) FRC resolution threshold (Nieuwenhuizen et al. 2013).
pub const FRC_THRESHOLD_ONE_SEVENTH: f64 = 1.0 / 7.0;

// ---------------------------------------------------------------------------
// Internal deterministic hashing helpers
// ---------------------------------------------------------------------------

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(2048),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
    }

    #[inline]
    fn push_bool(&mut self, v: bool) {
        self.bytes.push(u8::from(v));
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn push_usize(&mut self, v: usize) {
        self.push_u64(v as u64);
    }

    #[inline]
    fn push_f64(&mut self, v: f64) {
        let canonical = if !v.is_finite() || v == 0.0 { 0.0 } else { v };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

// ===========================================================================
// 1. FLIM Phasor Plot Analysis (Digman et al. 2008)
// ===========================================================================

/// Configuration for per-pixel FLIM phasor analysis (`analyze_flim_phasor`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimPhasorParams {
    /// Pulsed laser repetition frequency in MHz (e.g. `80.0` MHz -> `12.5` ns period).
    #[serde(default = "default_freq_mhz")]
    pub freq_mhz: f64,
    /// Fourier harmonic order `n >= 1` (default `1` for fundamental frequency).
    #[serde(default = "default_harmonic")]
    pub harmonic: u32,
    /// Optional explicit TCSPC time-bin width in ns. When `None`, assumes `time_bins` span
    /// exactly one laser repetition period (`1000.0 / (freq_mhz * time_bins)`).
    #[serde(default)]
    pub dt_ns: Option<f64>,
    /// Known mono-exponential lifetime (ns) of the optional `reference_decay` calibration curve.
    /// Set to `0.0` for a pure scattering / SHG instrument response function (IRF), or e.g. `4.0`
    /// for a Fluorescein reference dye.
    #[serde(default)]
    pub reference_tau_ns: f64,
    /// Constant dark-count background subtracted from every time bin (clamped `>= 0.0`, default `0.0`).
    #[serde(default)]
    pub background_per_bin: f64,
    /// Minimum integrated photon count required for a pixel to be evaluated as valid (default `1.0`).
    #[serde(default = "default_min_photons")]
    pub min_photons: f64,
    /// Maximum radial distance from the universal semicircle `(0.5, 0), r=0.5` considered
    /// mono-exponentially on-semicircle for QC (default `0.05`).
    #[serde(default = "default_semicircle_tol")]
    pub semicircle_tolerance: f64,
    /// Optional pair of pure-component reference lifetimes `[tau1_ns, tau2_ns]` for 2-component
    /// tie-line linear unmixing.
    #[serde(default)]
    pub two_component_tau_ns: Option<[f64; 2]>,
}

fn default_freq_mhz() -> f64 {
    80.0
}
fn default_harmonic() -> u32 {
    1
}
fn default_min_photons() -> f64 {
    1.0
}
fn default_semicircle_tol() -> f64 {
    0.05
}

impl Default for FlimPhasorParams {
    fn default() -> Self {
        Self {
            freq_mhz: default_freq_mhz(),
            harmonic: default_harmonic(),
            dt_ns: None,
            reference_tau_ns: 0.0,
            background_per_bin: 0.0,
            min_photons: default_min_photons(),
            semicircle_tolerance: default_semicircle_tol(),
            two_component_tau_ns: None,
        }
    }
}

/// Summary of 2-component tie-line linear unmixing in phasor space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimTwoComponentUnmixing {
    pub tau1_ns: f64,
    pub tau2_ns: f64,
    pub component1_phasor: [f64; 2],
    pub component2_phasor: [f64; 2],
    /// Mean fractional intensity of component 1 (`f1 in [0, 1]`) across valid pixels.
    pub mean_component1_fraction: f64,
    /// Mean fractional intensity of component 2 (`1 - f1`) across valid pixels.
    pub mean_component2_fraction: f64,
    /// Mean molar/amplitude fraction of component 1 (`alpha1 = (f1/tau1) / (f1/tau1 + f2/tau2)`).
    pub mean_component1_molar_fraction: f64,
    /// Mean perpendicular distance from valid pixel phasors to the component tie-line.
    pub mean_tie_line_distance: f64,
    /// Per-pixel clamped fractional intensity of component 1 (`height * width`).
    pub component1_fraction_map: Vec<f64>,
    /// Per-pixel molar/amplitude fraction of component 1 (`height * width`).
    pub component1_molar_fraction_map: Vec<f64>,
    /// Per-pixel perpendicular distance to the tie-line (`height * width`).
    pub tie_line_distance_map: Vec<f64>,
}

/// Complete FLIM phasor plot analysis result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimPhasorReport {
    pub width: usize,
    pub height: usize,
    pub time_bins: usize,
    pub freq_mhz: f64,
    pub harmonic: u32,
    pub omega_rad_per_ns: f64,
    pub dt_ns: f64,
    pub irf_calibrated: bool,
    pub irf_phase_shift_rad: f64,
    pub irf_modulation_scale: f64,
    pub valid_pixel_count: usize,
    /// Unweighted mean `(g, s)` across valid pixels.
    pub mean_g: f64,
    pub mean_s: f64,
    /// Photon-count-weighted global phasor `(g, s)`.
    pub photon_weighted_g: f64,
    pub photon_weighted_s: f64,
    pub mean_tau_phi_ns: f64,
    pub mean_tau_m_ns: f64,
    pub median_tau_phi_ns: f64,
    pub median_tau_m_ns: f64,
    /// Mean radial distance from the universal semicircle (`0.0` = ideal mono-exponential).
    pub mean_semicircle_distance: f64,
    /// Fraction of valid pixels lying inside the universal semicircle (`r <= 0.5`, multi-exp region).
    pub fraction_inside_semicircle: f64,
    /// Fraction of valid pixels within `semicircle_tolerance` of the universal semicircle arc.
    pub fraction_on_semicircle: f64,
    pub g_map: Vec<f64>,
    pub s_map: Vec<f64>,
    pub tau_phi_map_ns: Vec<f64>,
    pub tau_m_map_ns: Vec<f64>,
    pub semicircle_dist_map: Vec<f64>,
    pub intensity_map: Vec<f64>,
    pub valid_mask: Vec<bool>,
    pub two_component: Option<FlimTwoComponentUnmixing>,
    pub report_sha256: String,
}

fn compute_single_decay_raw_phasor(
    decay: &[f64],
    cos_w: &[f64],
    sin_w: &[f64],
    bg_per_bin: f64,
) -> (f64, f64, f64) {
    let mut sum_i = NeumaierSum::new();
    let mut sum_c = NeumaierSum::new();
    let mut sum_s = NeumaierSum::new();
    for k in 0..decay.len() {
        let raw = decay[k];
        if !raw.is_finite() {
            continue;
        }
        let v = (raw - bg_per_bin).max(0.0);
        sum_i.add(v);
        sum_c.add(v * cos_w[k]);
        sum_s.add(v * sin_w[k]);
    }
    let total = sum_i.total();
    if total <= 0.0 || !total.is_finite() {
        return (0.0, 0.0, 0.0);
    }
    (sum_c.total() / total, sum_s.total() / total, total)
}

fn hash_flim_phasor_report(rep: &FlimPhasorReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_usize(rep.time_bins);
    h.push_f64(rep.freq_mhz);
    h.push_u32(rep.harmonic);
    h.push_f64(rep.dt_ns);
    h.push_bool(rep.irf_calibrated);
    h.push_f64(rep.irf_phase_shift_rad);
    h.push_f64(rep.irf_modulation_scale);
    h.push_usize(rep.valid_pixel_count);
    h.push_f64(rep.mean_g);
    h.push_f64(rep.mean_s);
    h.push_f64(rep.photon_weighted_g);
    h.push_f64(rep.photon_weighted_s);
    h.push_f64(rep.mean_tau_phi_ns);
    h.push_f64(rep.mean_tau_m_ns);
    h.push_f64(rep.mean_semicircle_distance);
    for &g in &rep.g_map {
        h.push_f64(g);
    }
    for &s in &rep.s_map {
        h.push_f64(s);
    }
    if let Some(ref tc) = rep.two_component {
        h.push_u8(1);
        h.push_f64(tc.mean_component1_fraction);
        h.push_f64(tc.mean_component1_molar_fraction);
        h.push_f64(tc.mean_tie_line_distance);
    } else {
        h.push_u8(0);
    }
    h.finish()
}

/// Analyze a `(time_bins, height, width)` TCSPC FLIM decay stack in phasor space.
///
/// Layout: `decay_stack[t * (width * height) + y * width + x]`.
pub fn analyze_flim_phasor(
    decay_stack: &[f64],
    time_bins: usize,
    width: usize,
    height: usize,
    reference_decay: Option<&[f64]>,
    params: &FlimPhasorParams,
) -> EngineResult<FlimPhasorReport> {
    if time_bins < 4 {
        return Err(EngineError::InvalidInput(format!(
            "FLIM phasor requires at least 4 time bins (got {time_bins})"
        )));
    }
    let plane_len = width
        .checked_mul(height)
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid FLIM 2D dimensions {width}x{height}"))
        })?;
    let expected_len = time_bins
        .checked_mul(plane_len)
        .ok_or_else(|| EngineError::InvalidInput("FLIM stack dimensions overflow usize".into()))?;
    if decay_stack.len() != expected_len {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{time_bins}x{height}x{width} ({expected_len})"),
            actual: decay_stack.len().to_string(),
        });
    }
    if !params.freq_mhz.is_finite() || params.freq_mhz <= 0.0 {
        return Err(EngineError::CalibrationError(format!(
            "freq_mhz must be finite and > 0 (got {})",
            params.freq_mhz
        )));
    }
    if params.harmonic == 0 {
        return Err(EngineError::InvalidInput("harmonic must be >= 1".into()));
    }
    if !params.reference_tau_ns.is_finite() || params.reference_tau_ns < 0.0 {
        return Err(EngineError::CalibrationError(format!(
            "reference_tau_ns must be finite and >= 0 (got {})",
            params.reference_tau_ns
        )));
    }
    if !params.background_per_bin.is_finite() || params.background_per_bin < 0.0 {
        return Err(EngineError::InvalidInput(
            "background_per_bin must be finite and >= 0".into(),
        ));
    }
    if !params.min_photons.is_finite() || params.min_photons < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_photons must be finite and >= 0".into(),
        ));
    }
    if !params.semicircle_tolerance.is_finite() || params.semicircle_tolerance < 0.0 {
        return Err(EngineError::InvalidInput(
            "semicircle_tolerance must be finite and >= 0".into(),
        ));
    }

    let period_ns = 1000.0 / params.freq_mhz;
    let dt_ns = match params.dt_ns {
        Some(dt) => {
            if !dt.is_finite() || dt <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "dt_ns must be finite and > 0 (got {dt})"
                )));
            }
            dt
        }
        None => period_ns / (time_bins as f64),
    };
    let omega = TAU * f64::from(params.harmonic) * params.freq_mhz * 1e-3;

    // Precompute bin-centered Fourier basis cos(omega * t_k), sin(omega * t_k)
    let mut cos_w = Vec::with_capacity(time_bins);
    let mut sin_w = Vec::with_capacity(time_bins);
    for k in 0..time_bins {
        let t_k = ((k as f64) + 0.5) * dt_ns;
        let ang = omega * t_k;
        cos_w.push(det_cos(ang));
        sin_w.push(det_sin(ang));
    }

    // Optional IRF / reference-dye calibration
    let (irf_calibrated, irf_phase_shift_rad, irf_modulation_scale, cal_cos, cal_sin) =
        if let Some(ref_d) = reference_decay {
            if ref_d.len() != time_bins {
                return Err(EngineError::DimensionMismatch {
                    expected: time_bins.to_string(),
                    actual: ref_d.len().to_string(),
                });
            }
            let (g_meas, s_meas, ref_tot) =
                compute_single_decay_raw_phasor(ref_d, &cos_w, &sin_w, params.background_per_bin);
            let m_meas = det_hypot(g_meas, s_meas);
            if ref_tot <= 0.0 || m_meas <= 1e-12 || !m_meas.is_finite() {
                return Err(EngineError::CalibrationError(
                    "IRF reference decay has zero signal or zero modulation".into(),
                ));
            }
            let wt = omega * params.reference_tau_ns;
            let denom = 1.0 + wt * wt;
            let g_true = 1.0 / denom;
            let s_true = wt / denom;
            let m_true = det_hypot(g_true, s_true);
            let phi_shift = det_atan2(s_true, g_true) - det_atan2(s_meas, g_meas);
            let m_scale = m_true / m_meas;
            (
                true,
                phi_shift,
                m_scale,
                m_scale * det_cos(phi_shift),
                m_scale * det_sin(phi_shift),
            )
        } else {
            (false, 0.0, 1.0, 1.0, 0.0)
        };

    // Validate optional 2-component tie-line lifetimes
    let tie_line_setup = if let Some([tau1, tau2]) = params.two_component_tau_ns {
        if !tau1.is_finite() || !tau2.is_finite() || tau1 <= 0.0 || tau2 <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "two_component_tau_ns lifetimes must be finite and > 0 (got [{tau1}, {tau2}])"
            )));
        }
        if det_fabs(tau1 - tau2) <= 1e-9 {
            return Err(EngineError::CalibrationError(
                "two_component_tau_ns lifetimes must be distinct".into(),
            ));
        }
        let wt1 = omega * tau1;
        let p1 = [1.0 / (1.0 + wt1 * wt1), wt1 / (1.0 + wt1 * wt1)];
        let wt2 = omega * tau2;
        let p2 = [1.0 / (1.0 + wt2 * wt2), wt2 / (1.0 + wt2 * wt2)];
        let vx = p1[0] - p2[0];
        let vy = p1[1] - p2[1];
        let v2 = vx * vx + vy * vy;
        if v2 <= 1e-24 {
            return Err(EngineError::CalibrationError(
                "two_component_tau_ns phasors are indistinguishable at this frequency".into(),
            ));
        }
        Some((tau1, tau2, p1, p2, vx, vy, v2, det_sqrt(v2)))
    } else {
        None
    };

    let mut g_map = vec![0.0_f64; plane_len];
    let mut s_map = vec![0.0_f64; plane_len];
    let mut tau_phi_map_ns = vec![f64::NAN; plane_len];
    let mut tau_m_map_ns = vec![f64::NAN; plane_len];
    let mut semicircle_dist_map = vec![0.0_f64; plane_len];
    let mut intensity_map = vec![0.0_f64; plane_len];
    let mut valid_mask = vec![false; plane_len];

    let mut comp1_frac_map = tie_line_setup.as_ref().map(|_| vec![0.0_f64; plane_len]);
    let mut comp1_molar_map = tie_line_setup.as_ref().map(|_| vec![0.0_f64; plane_len]);
    let mut tie_dist_map = tie_line_setup.as_ref().map(|_| vec![0.0_f64; plane_len]);

    let mut valid_pixel_count = 0usize;
    let mut valid_tau_phi_count = 0usize;
    let mut valid_tau_m_count = 0usize;
    let mut sum_g = NeumaierSum::new();
    let mut sum_s = NeumaierSum::new();
    let mut sum_wg = NeumaierSum::new();
    let mut sum_ws = NeumaierSum::new();
    let mut sum_w = NeumaierSum::new();
    let mut sum_tau_phi = NeumaierSum::new();
    let mut sum_tau_m = NeumaierSum::new();
    let mut sum_semi_dist = NeumaierSum::new();
    let mut inside_semi_count = 0usize;
    let mut on_semi_count = 0usize;
    let mut valid_tau_phi = Vec::new();
    let mut valid_tau_m = Vec::new();

    let mut sum_f1 = NeumaierSum::new();
    let mut sum_alpha1 = NeumaierSum::new();
    let mut sum_tie_dist = NeumaierSum::new();

    let min_phot = params.min_photons.max(1e-12);
    for p_idx in 0..plane_len {
        let mut tot = NeumaierSum::new();
        let mut sc = NeumaierSum::new();
        let mut ss = NeumaierSum::new();
        for k in 0..time_bins {
            let raw = decay_stack[k * plane_len + p_idx];
            if !raw.is_finite() {
                continue;
            }
            let v = (raw - params.background_per_bin).max(0.0);
            tot.add(v);
            sc.add(v * cos_w[k]);
            ss.add(v * sin_w[k]);
        }
        let intensity = tot.total();
        intensity_map[p_idx] = intensity;
        if intensity < min_phot || !intensity.is_finite() {
            continue;
        }

        let g_raw = sc.total() / intensity;
        let s_raw = ss.total() / intensity;
        let g = g_raw * cal_cos - s_raw * cal_sin;
        let s = g_raw * cal_sin + s_raw * cal_cos;

        // Exclude undefined lifetimes (e.g. g <= 0, s < 0, or modulation m >= 1) from
        // mean/median lifetime summaries instead of averaging bogus 0.0 values.
        let tau_phi_opt = if g > 1e-12 && s >= 0.0 {
            let tp = s / (omega * g);
            tp.is_finite().then_some(tp)
        } else {
            None
        };
        let m2 = g * g + s * s;
        let tau_m_opt = if m2 > 1e-24 && m2 < 1.0 {
            let tm = det_sqrt((1.0 / m2 - 1.0).max(0.0)) / omega;
            tm.is_finite().then_some(tm)
        } else {
            None
        };

        let r_center = det_hypot(g - 0.5, s);
        let semi_dist = if s >= 0.0 {
            det_fabs(r_center - 0.5)
        } else {
            det_hypot(g, s).min(det_hypot(g - 1.0, s))
        };
        if s >= -1e-12 && r_center <= 0.5 + 1e-12 {
            inside_semi_count += 1;
        }
        if semi_dist <= params.semicircle_tolerance {
            on_semi_count += 1;
        }

        g_map[p_idx] = g;
        s_map[p_idx] = s;
        tau_phi_map_ns[p_idx] = tau_phi_opt.unwrap_or(f64::NAN);
        tau_m_map_ns[p_idx] = tau_m_opt.unwrap_or(f64::NAN);
        semicircle_dist_map[p_idx] = semi_dist;
        valid_mask[p_idx] = true;

        valid_pixel_count += 1;
        sum_g.add(g);
        sum_s.add(s);
        sum_wg.add(intensity * g);
        sum_ws.add(intensity * s);
        sum_w.add(intensity);
        sum_semi_dist.add(semi_dist);
        if let Some(tp) = tau_phi_opt {
            sum_tau_phi.add(tp);
            valid_tau_phi_count += 1;
            valid_tau_phi.push(tp);
        }
        if let Some(tm) = tau_m_opt {
            sum_tau_m.add(tm);
            valid_tau_m_count += 1;
            valid_tau_m.push(tm);
        }

        if let Some((tau1, tau2, _p1, p2, vx, vy, v2, v_norm)) = tie_line_setup {
            let dx = g - p2[0];
            let dy = s - p2[1];
            let f1 = ((dx * vx + dy * vy) / v2).clamp(0.0, 1.0);
            let f2 = 1.0 - f1;
            let tie_dist = det_fabs(dx * vy - dy * vx) / v_norm;
            let a1_num = f1 / tau1;
            let a2_num = f2 / tau2;
            let alpha1 = if a1_num + a2_num > 1e-18 {
                a1_num / (a1_num + a2_num)
            } else {
                0.0
            };
            if let Some(m) = comp1_frac_map.as_mut() {
                m[p_idx] = f1;
            }
            if let Some(m) = comp1_molar_map.as_mut() {
                m[p_idx] = alpha1;
            }
            if let Some(m) = tie_dist_map.as_mut() {
                m[p_idx] = tie_dist;
            }
            sum_f1.add(f1);
            sum_alpha1.add(alpha1);
            sum_tie_dist.add(tie_dist);
        }
    }

    let inv_valid = if valid_pixel_count > 0 {
        1.0 / (valid_pixel_count as f64)
    } else {
        0.0
    };
    let w_tot = sum_w.total();
    let (photon_weighted_g, photon_weighted_s) = if w_tot > 0.0 {
        (sum_wg.total() / w_tot, sum_ws.total() / w_tot)
    } else {
        (0.0, 0.0)
    };

    let two_component = tie_line_setup.map(|(tau1, tau2, p1, p2, _, _, _, _)| {
        let mean_f1 = sum_f1.total() * inv_valid;
        FlimTwoComponentUnmixing {
            tau1_ns: tau1,
            tau2_ns: tau2,
            component1_phasor: p1,
            component2_phasor: p2,
            mean_component1_fraction: mean_f1,
            mean_component2_fraction: if valid_pixel_count > 0 {
                1.0 - mean_f1
            } else {
                0.0
            },
            mean_component1_molar_fraction: sum_alpha1.total() * inv_valid,
            mean_tie_line_distance: sum_tie_dist.total() * inv_valid,
            component1_fraction_map: comp1_frac_map.unwrap_or_default(),
            component1_molar_fraction_map: comp1_molar_map.unwrap_or_default(),
            tie_line_distance_map: tie_dist_map.unwrap_or_default(),
        }
    });

    let mut report = FlimPhasorReport {
        width,
        height,
        time_bins,
        freq_mhz: params.freq_mhz,
        harmonic: params.harmonic,
        omega_rad_per_ns: omega,
        dt_ns,
        irf_calibrated,
        irf_phase_shift_rad,
        irf_modulation_scale,
        valid_pixel_count,
        mean_g: sum_g.total() * inv_valid,
        mean_s: sum_s.total() * inv_valid,
        photon_weighted_g,
        photon_weighted_s,
        mean_tau_phi_ns: if valid_tau_phi_count > 0 {
            sum_tau_phi.total() / (valid_tau_phi_count as f64)
        } else {
            0.0
        },
        mean_tau_m_ns: if valid_tau_m_count > 0 {
            sum_tau_m.total() / (valid_tau_m_count as f64)
        } else {
            0.0
        },
        median_tau_phi_ns: median_f64(&valid_tau_phi).unwrap_or(0.0),
        median_tau_m_ns: median_f64(&valid_tau_m).unwrap_or(0.0),
        mean_semicircle_distance: sum_semi_dist.total() * inv_valid,
        fraction_inside_semicircle: (inside_semi_count as f64) * inv_valid,
        fraction_on_semicircle: (on_semi_count as f64) * inv_valid,
        g_map,
        s_map,
        tau_phi_map_ns,
        tau_m_map_ns,
        semicircle_dist_map,
        intensity_map,
        valid_mask,
        two_component,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_flim_phasor_report(&report);
    Ok(report)
}

// ===========================================================================
// 2. FLIM TCSPC Single & Bi-Exponential Decay Curve Fitting
// ===========================================================================

/// Statistical weighting scheme for TCSPC decay nonlinear least squares.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlimDecayWeighting {
    /// Poisson / Neyman photon-counting weights `w_i = 1 / max(counts_i, 1.0)`.
    #[default]
    Poisson,
    /// Uniform unweighted ordinary least squares `w_i = 1.0`.
    Uniform,
}

/// Selected fluorescence decay model via finite-sample AICc.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FlimDecayModelKind {
    SingleExponential,
    BiExponential,
}

/// Configuration for TCSPC fluorescence lifetime decay fitting (`fit_flim_decay`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimDecayParams {
    /// Variance weighting mode (default `Poisson` for TCSPC photon histograms).
    #[serde(default)]
    pub weighting: FlimDecayWeighting,
    /// Optional explicit start index in `time_ns` / `counts` (skips rising edge before IRF peak).
    #[serde(default)]
    pub fit_start_idx: Option<usize>,
    /// When `fit_start_idx` is `None` and `auto_trim_to_peak` is `true`, automatically starts
    /// fitting at the maximum-count bin (default `false` fits from index `0`).
    #[serde(default)]
    pub auto_trim_to_peak: bool,
    /// Constrain constant baseline offset `B >= 0.0` (default `true`).
    #[serde(default = "default_true_biophys")]
    pub non_negative_background: bool,
    /// Maximum Levenberg–Marquardt iterations per start (default `200`).
    #[serde(default = "default_lm_max_iter")]
    pub max_iterations: usize,
    /// Relative convergence tolerance on weighted RSS (default `1e-11`).
    #[serde(default = "default_lm_tol")]
    pub convergence_tol: f64,
}

fn default_true_biophys() -> bool {
    true
}
fn default_lm_max_iter() -> usize {
    200
}
fn default_lm_tol() -> f64 {
    1e-11
}

impl Default for FlimDecayParams {
    fn default() -> Self {
        Self {
            weighting: FlimDecayWeighting::Poisson,
            fit_start_idx: None,
            auto_trim_to_peak: false,
            non_negative_background: true,
            max_iterations: default_lm_max_iter(),
            convergence_tol: default_lm_tol(),
        }
    }
}

/// Single-exponential decay fit: `I(t) = A * exp(-t / tau) + B`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimSingleExpFit {
    pub amplitude: f64,
    pub tau_ns: f64,
    pub background: f64,
    pub reduced_chi2: f64,
    pub r_squared: f64,
    pub wrss: f64,
    pub aicc: f64,
    pub fitted: Vec<f64>,
    pub iterations: usize,
}

/// Bi-exponential decay fit: `I(t) = A1 * exp(-t / tau1) + A2 * exp(-t / tau2) + B` (`tau1 <= tau2`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimBiExpFit {
    pub a1: f64,
    pub tau1_ns: f64,
    pub a2: f64,
    pub tau2_ns: f64,
    pub background: f64,
    pub alpha1: f64,
    pub alpha2: f64,
    pub intensity_fraction1: f64,
    pub intensity_fraction2: f64,
    pub tau_amp_ns: f64,
    pub tau_int_ns: f64,
    pub reduced_chi2: f64,
    pub r_squared: f64,
    pub wrss: f64,
    pub aicc: f64,
    pub fitted: Vec<f64>,
    pub iterations: usize,
}

/// Complete TCSPC fluorescence decay fitting report with AICc model selection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FlimDecayReport {
    pub sample_count: usize,
    pub fit_start_idx: usize,
    pub t0_ns: f64,
    pub weighting: FlimDecayWeighting,
    pub single_exp: FlimSingleExpFit,
    pub bi_exp: FlimBiExpFit,
    pub preferred_model: FlimDecayModelKind,
    /// `single_exp.aicc - bi_exp.aicc` (`> 2.0` favors bi-exponential).
    pub delta_aicc: f64,
    /// Amplitude-weighted mean lifetime (`tau_amp_ns`) of the preferred model.
    pub tau_amp_ns: f64,
    /// Intensity-weighted mean lifetime (`tau_int_ns`) of the preferred model.
    pub tau_int_ns: f64,
    /// Reduced chi-squared of the preferred model.
    pub reduced_chi2: f64,
    pub r_squared: f64,
    pub report_sha256: String,
}

fn compute_aicc_weighted(wrss: f64, n: usize, k_params: usize) -> f64 {
    let nf = n as f64;
    let kf = k_params as f64;
    let mse = (wrss / nf.max(1.0)).max(1e-30);
    let aic = nf * det_ln(mse) + 2.0 * kf;
    if n > k_params + 1 {
        aic + (2.0 * kf * (kf + 1.0)) / ((n - k_params - 1) as f64)
    } else {
        aic + 1e6
    }
}

/// Known-variance Pearson/Neyman Poisson chi-squared AICc (`chi2 + 2k + 2k(k+1)/(n - k - 1)`),
/// where variance scale is fixed by photon shot noise (`sigma_i^2 = max(y_i, 1)`) rather than
/// profiled out as an unknown Gaussian nuisance parameter (`n * ln(WRSS / n)`).
fn compute_aicc_poisson(wrss: f64, n: usize, k_params: usize) -> f64 {
    let kf = k_params as f64;
    let aic = wrss + 2.0 * kf;
    if n > k_params + 1 {
        aic + (2.0 * kf * (kf + 1.0)) / ((n - k_params - 1) as f64)
    } else {
        aic + 1e6
    }
}

/// Weighted linear least squares for `y ~ a * e1(t) + b` given fixed decay rate `k`.
fn solve_linear_single_exp(t: &[f64], y: &[f64], w: &[f64], k: f64, nonneg_b: bool) -> (f64, f64) {
    let mut s00 = NeumaierSum::new();
    let mut s01 = NeumaierSum::new();
    let mut s11 = NeumaierSum::new();
    let mut r0 = NeumaierSum::new();
    let mut r1 = NeumaierSum::new();
    for i in 0..t.len() {
        let e = det_exp(-k * t[i]);
        let wi = w[i];
        s00.add(wi * e * e);
        s01.add(wi * e);
        s11.add(wi);
        r0.add(wi * e * y[i]);
        r1.add(wi * y[i]);
    }
    let a_mat = [s00.total(), s01.total(), s01.total(), s11.total()];
    let b_vec = [r0.total(), r1.total()];
    if let Some(sol) = solve_linear_system(&a_mat, &b_vec, 2) {
        let mut amp = sol[0].max(0.0);
        let bg = if nonneg_b { sol[1].max(0.0) } else { sol[1] };
        if sol[0] < 0.0 {
            amp = 0.0;
        }
        return (amp, bg);
    }
    let bg =
        (r1.total() / s11.total().max(1e-18)).max(if nonneg_b { 0.0 } else { f64::NEG_INFINITY });
    (0.0, bg)
}

/// Weighted linear least squares for `y ~ a1 * e1(t) + a2 * e2(t) + b` given fixed `(k1, k2)`.
fn solve_linear_bi_exp(
    t: &[f64],
    y: &[f64],
    w: &[f64],
    k1: f64,
    k2: f64,
    nonneg_b: bool,
) -> (f64, f64, f64) {
    let mut m = [0.0_f64; 9];
    let mut rhs = [0.0_f64; 3];
    for i in 0..t.len() {
        let e1 = det_exp(-k1 * t[i]);
        let e2 = det_exp(-k2 * t[i]);
        let phi = [e1, e2, 1.0];
        let wi = w[i];
        let yi = y[i];
        for r in 0..3 {
            rhs[r] += wi * phi[r] * yi;
            for c in 0..3 {
                m[r * 3 + c] += wi * phi[r] * phi[c];
            }
        }
    }
    // Small ridge for near-collinear initial rates
    m[0] += 1e-12;
    m[4] += 1e-12;
    m[8] += 1e-12;
    if let Some(sol) = solve_linear_system(&m, &rhs, 3) {
        let a1 = sol[0].max(0.0);
        let a2 = sol[1].max(0.0);
        let b = if nonneg_b { sol[2].max(0.0) } else { sol[2] };
        return (a1, a2, b);
    }
    (0.0, 0.0, 0.0)
}

fn fit_single_decay_lm(
    t: &[f64],
    y_raw: &[f64],
    w_raw: &[f64],
    nonneg_b: bool,
    max_iter: usize,
    tol: f64,
) -> FlimSingleExpFit {
    let n = t.len();
    let t_span = t.last().copied().unwrap_or(1.0).max(1e-6);
    let k_min = 1e-4 / t_span;
    let k_max = 1e3 / t_span;

    let y_max = y_raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_min = y_raw.iter().copied().fold(f64::INFINITY, f64::min);
    let y_scale = (y_max - y_min).max(y_max.abs()).max(1.0);
    let inv_scale = 1.0 / y_scale;

    let y_norm: Vec<f64> = y_raw.iter().map(|&v| v * inv_scale).collect();
    // Scale weights so weighted residuals match exact original WRSS * inv_scale^2
    let eval_wrss_norm = |par: &[f64; 3]| -> f64 {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            let pred = par[0] * det_exp(-par[1] * t[i]) + par[2];
            let r = pred - y_norm[i];
            s.add(w_raw[i] * r * r);
        }
        s.total()
    };

    // Estimate initial rate from tail-subtracted integrated decay area and half-life crossing
    let tail_start = n - (n / 10).max(1);
    let mut tail_sum = NeumaierSum::new();
    tail_sum.add_slice(&y_norm[tail_start..]);
    let b_est = tail_sum.total() / ((n - tail_start) as f64);
    let a_est = (y_norm[0] - b_est).max(1e-6);
    let half_target = b_est + 0.5 * a_est;
    let mut k_half = 3.0 / t_span;
    for i in 1..n {
        if y_norm[i] <= half_target && t[i] > 1e-9 {
            k_half = (LN_2 / t[i]).clamp(k_min, k_max);
            break;
        }
    }

    let k_starts = [
        k_half,
        (0.5 / t_span).clamp(k_min, k_max),
        (2.0 / t_span).clamp(k_min, k_max),
        (6.0 / t_span).clamp(k_min, k_max),
        (20.0 / t_span).clamp(k_min, k_max),
    ];

    let b_lo = if nonneg_b { 0.0 } else { -10.0 };
    let mut best_p = [0.0, k_half, b_est.max(b_lo)];
    let mut best_wrss_norm = eval_wrss_norm(&best_p);
    let mut best_iters = 0usize;

    for &k0 in &k_starts {
        let (a0, b0) = solve_linear_single_exp(t, &y_norm, w_raw, k0, nonneg_b);
        let mut p = [a0.max(1e-6), k0, b0.max(b_lo)];
        let mut cur_wrss = eval_wrss_norm(&p);
        let mut lambda = 1e-3_f64;
        let mut iters = 0usize;

        for iter in 0..max_iter {
            iters = iter + 1;
            let mut jtj = [0.0_f64; 9];
            let mut jtr = [0.0_f64; 3];
            for i in 0..n {
                let ti = t[i];
                let e = det_exp(-p[1] * ti);
                let pred = p[0] * e + p[2];
                let res = pred - y_norm[i];
                let wi = w_raw[i];
                let j = [e, -p[0] * ti * e, 1.0];
                for r in 0..3 {
                    jtr[r] -= wi * j[r] * res;
                    for c in r..3 {
                        jtj[r * 3 + c] += wi * j[r] * j[c];
                    }
                }
            }
            for r in 0..3 {
                for c in 0..r {
                    jtj[r * 3 + c] = jtj[c * 3 + r];
                }
                let d = jtj[r * 3 + r];
                jtj[r * 3 + r] = d + lambda * d.max(1e-8);
            }

            let Some(delta) = solve_linear_system(&jtj, &jtr, 3) else {
                lambda = (lambda * 10.0).min(1e10);
                continue;
            };
            let cand = [
                (p[0] + delta[0]).clamp(0.0, 100.0),
                (p[1] + delta[1]).clamp(k_min, k_max),
                (p[2] + delta[2]).clamp(b_lo, 100.0),
            ];
            let cand_wrss = eval_wrss_norm(&cand);
            if cand_wrss < cur_wrss {
                let rel = (cur_wrss - cand_wrss) / cur_wrss.max(1e-24);
                p = cand;
                cur_wrss = cand_wrss;
                lambda = (lambda * 0.25).max(1e-12);
                if rel < tol {
                    break;
                }
            } else {
                lambda = (lambda * 4.0).min(1e10);
                if lambda >= 1e10 {
                    break;
                }
            }
        }
        if cur_wrss < best_wrss_norm {
            best_wrss_norm = cur_wrss;
            best_p = p;
            best_iters = iters;
        }
    }

    // Check pure flat baseline model (A = 0)
    let mut w_sum = NeumaierSum::new();
    let mut wy_sum = NeumaierSum::new();
    for i in 0..n {
        w_sum.add(w_raw[i]);
        wy_sum.add(w_raw[i] * y_norm[i]);
    }
    let flat_b = (wy_sum.total() / w_sum.total().max(1e-18)).max(b_lo);
    let flat_p = [0.0, best_p[1], flat_b];
    let flat_wrss = eval_wrss_norm(&flat_p);
    if flat_wrss < best_wrss_norm {
        best_p = flat_p;
    }

    let amplitude = best_p[0] * y_scale;
    let tau_ns = if amplitude > 1e-12 {
        1.0 / best_p[1]
    } else {
        0.0
    };
    let background = best_p[2] * y_scale;
    let fitted: Vec<f64> = t
        .iter()
        .map(|&ti| amplitude * det_exp(-best_p[1] * ti) + background)
        .collect();

    let mut wrss_acc = NeumaierSum::new();
    let mut rss_acc = NeumaierSum::new();
    let mut y_mean_acc = NeumaierSum::new();
    y_mean_acc.add_slice(y_raw);
    let y_mean = y_mean_acc.total() / (n as f64);
    let mut tss_acc = NeumaierSum::new();
    for i in 0..n {
        let r = fitted[i] - y_raw[i];
        wrss_acc.add(w_raw[i] * r * r);
        rss_acc.add(r * r);
        let dy = y_raw[i] - y_mean;
        tss_acc.add(dy * dy);
    }
    let wrss = wrss_acc.total();
    let dof = n.saturating_sub(3).max(1) as f64;
    let reduced_chi2 = wrss / dof;
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-18 {
        (1.0 - rss_acc.total() / tss).clamp(0.0, 1.0)
    } else if rss_acc.total() <= 1e-18 {
        1.0
    } else {
        0.0
    };
    let aicc = compute_aicc_weighted(wrss, n, 4);

    FlimSingleExpFit {
        amplitude,
        tau_ns,
        background,
        reduced_chi2,
        r_squared,
        wrss,
        aicc,
        fitted,
        iterations: best_iters,
    }
}

fn fit_bi_decay_lm(
    t: &[f64],
    y_raw: &[f64],
    w_raw: &[f64],
    single: &FlimSingleExpFit,
    nonneg_b: bool,
    max_iter: usize,
    tol: f64,
) -> FlimBiExpFit {
    let n = t.len();
    let t_span = t.last().copied().unwrap_or(1.0).max(1e-6);
    let k_min = 1e-4 / t_span;
    let k_max = 1e3 / t_span;

    let y_max = y_raw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_min = y_raw.iter().copied().fold(f64::INFINITY, f64::min);
    let y_scale = (y_max - y_min).max(y_max.abs()).max(1.0);
    let inv_scale = 1.0 / y_scale;

    let y_norm: Vec<f64> = y_raw.iter().map(|&v| v * inv_scale).collect();
    let eval_wrss_norm = |par: &[f64; 5]| -> f64 {
        let mut s = NeumaierSum::new();
        for i in 0..n {
            let pred = par[0] * det_exp(-par[1] * t[i]) + par[2] * det_exp(-par[3] * t[i]) + par[4];
            let r = pred - y_norm[i];
            s.add(w_raw[i] * r * r);
        }
        s.total()
    };

    let b_lo = if nonneg_b { 0.0 } else { -10.0 };
    let base_k = if single.tau_ns > 1e-12 {
        (1.0 / single.tau_ns).clamp(k_min, k_max)
    } else {
        2.0 / t_span
    };

    // Baseline seed embeds single-exp exactly so bi-exp WRSS <= single-exp WRSS
    let mut best_p = [
        single.amplitude * inv_scale,
        base_k,
        0.0,
        (0.25 * base_k).clamp(k_min, k_max),
        (single.background * inv_scale).max(b_lo),
    ];
    let mut best_wrss_norm = eval_wrss_norm(&best_p);
    let mut best_iters = 0usize;

    // Rate-pair grid around single-exp rate with Variable-Projection linear warm-start
    let rate_pairs: [(f64, f64); 7] = [
        (3.5, 0.35),
        (6.0, 0.25),
        (2.0, 0.50),
        (12.0, 0.30),
        (4.0, 0.15),
        (1.6, 0.65),
        (8.0, 0.10),
    ];

    for &(r1, r2) in &rate_pairs {
        let k1_0 = (base_k * r1).clamp(k_min, k_max);
        let k2_0 = (base_k * r2).clamp(k_min, k_max);
        let (a1_0, a2_0, b_0) = solve_linear_bi_exp(t, &y_norm, w_raw, k1_0, k2_0, nonneg_b);
        let fallback_a = (single.amplitude * inv_scale * 0.5).max(1e-5);
        let mut p = [
            if a1_0 > 1e-7 { a1_0 } else { fallback_a },
            k1_0,
            if a2_0 > 1e-7 { a2_0 } else { fallback_a },
            k2_0,
            b_0.max(b_lo),
        ];
        let mut cur_wrss = eval_wrss_norm(&p);
        let mut lambda = 1e-2_f64;
        let mut iters = 0usize;

        for iter in 0..max_iter {
            iters = iter + 1;
            let mut jtj = [0.0_f64; 25];
            let mut jtr = [0.0_f64; 5];
            for i in 0..n {
                let ti = t[i];
                let e1 = det_exp(-p[1] * ti);
                let e2 = det_exp(-p[3] * ti);
                let pred = p[0] * e1 + p[2] * e2 + p[4];
                let res = pred - y_norm[i];
                let wi = w_raw[i];
                let j = [e1, -p[0] * ti * e1, e2, -p[2] * ti * e2, 1.0];
                for r in 0..5 {
                    jtr[r] -= wi * j[r] * res;
                    for c in r..5 {
                        jtj[r * 5 + c] += wi * j[r] * j[c];
                    }
                }
            }
            for r in 0..5 {
                for c in 0..r {
                    jtj[r * 5 + c] = jtj[c * 5 + r];
                }
                let d = jtj[r * 5 + r];
                jtj[r * 5 + r] = d + lambda * d.max(1e-8);
            }

            let Some(delta) = solve_linear_system(&jtj, &jtr, 5) else {
                lambda = (lambda * 10.0).min(1e10);
                continue;
            };
            let cand = [
                (p[0] + delta[0]).clamp(0.0, 100.0),
                (p[1] + delta[1]).clamp(k_min, k_max),
                (p[2] + delta[2]).clamp(0.0, 100.0),
                (p[3] + delta[3]).clamp(k_min, k_max),
                (p[4] + delta[4]).clamp(b_lo, 100.0),
            ];
            let cand_wrss = eval_wrss_norm(&cand);
            if cand_wrss < cur_wrss {
                let rel = (cur_wrss - cand_wrss) / cur_wrss.max(1e-24);
                p = cand;
                cur_wrss = cand_wrss;
                lambda = (lambda * 0.25).max(1e-12);
                if rel < tol {
                    break;
                }
            } else {
                lambda = (lambda * 4.0).min(1e10);
                if lambda >= 1e10 {
                    break;
                }
            }
        }

        if cur_wrss < best_wrss_norm {
            best_wrss_norm = cur_wrss;
            best_p = p;
            best_iters = iters;
        }
    }

    // Canonicalize so tau1 <= tau2 (i.e. k1 >= k2, fast component first)
    if best_p[3] > best_p[1] {
        best_p.swap(0, 2);
        best_p.swap(1, 3);
    }

    let a1 = best_p[0] * y_scale;
    let tau1_ns = if a1 > 1e-12 { 1.0 / best_p[1] } else { 0.0 };
    let a2 = best_p[2] * y_scale;
    let tau2_ns = if a2 > 1e-12 { 1.0 / best_p[3] } else { 0.0 };
    let background = best_p[4] * y_scale;

    let fitted: Vec<f64> = t
        .iter()
        .map(|&ti| a1 * det_exp(-best_p[1] * ti) + a2 * det_exp(-best_p[3] * ti) + background)
        .collect();

    let a_tot = a1 + a2;
    let (alpha1, alpha2) = if a_tot > 1e-12 {
        (a1 / a_tot, a2 / a_tot)
    } else {
        (0.0, 0.0)
    };
    let i1 = a1 * tau1_ns;
    let i2 = a2 * tau2_ns;
    let i_tot = i1 + i2;
    let (intensity_fraction1, intensity_fraction2) = if i_tot > 1e-12 {
        (i1 / i_tot, i2 / i_tot)
    } else {
        (0.0, 0.0)
    };
    let tau_amp_ns = if a_tot > 1e-12 { i_tot / a_tot } else { 0.0 };
    let tau_int_ns = if i_tot > 1e-12 {
        (a1 * tau1_ns * tau1_ns + a2 * tau2_ns * tau2_ns) / i_tot
    } else {
        0.0
    };

    let mut wrss_acc = NeumaierSum::new();
    let mut rss_acc = NeumaierSum::new();
    let mut y_mean_acc = NeumaierSum::new();
    y_mean_acc.add_slice(y_raw);
    let y_mean = y_mean_acc.total() / (n as f64);
    let mut tss_acc = NeumaierSum::new();
    for i in 0..n {
        let r = fitted[i] - y_raw[i];
        wrss_acc.add(w_raw[i] * r * r);
        rss_acc.add(r * r);
        let dy = y_raw[i] - y_mean;
        tss_acc.add(dy * dy);
    }
    let wrss = wrss_acc.total();
    let dof = n.saturating_sub(5).max(1) as f64;
    let reduced_chi2 = wrss / dof;
    let tss = tss_acc.total();
    let r_squared = if tss > 1e-18 {
        (1.0 - rss_acc.total() / tss).clamp(0.0, 1.0)
    } else if rss_acc.total() <= 1e-18 {
        1.0
    } else {
        0.0
    };
    let aicc = compute_aicc_weighted(wrss, n, 6);

    FlimBiExpFit {
        a1,
        tau1_ns,
        a2,
        tau2_ns,
        background,
        alpha1,
        alpha2,
        intensity_fraction1,
        intensity_fraction2,
        tau_amp_ns,
        tau_int_ns,
        reduced_chi2,
        r_squared,
        wrss,
        aicc,
        fitted,
        iterations: best_iters,
    }
}

fn hash_flim_decay_report(rep: &FlimDecayReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_usize(rep.sample_count);
    h.push_usize(rep.fit_start_idx);
    h.push_f64(rep.t0_ns);
    h.push_f64(rep.single_exp.amplitude);
    h.push_f64(rep.single_exp.tau_ns);
    h.push_f64(rep.single_exp.background);
    h.push_f64(rep.single_exp.reduced_chi2);
    h.push_f64(rep.single_exp.aicc);
    h.push_f64(rep.bi_exp.a1);
    h.push_f64(rep.bi_exp.tau1_ns);
    h.push_f64(rep.bi_exp.a2);
    h.push_f64(rep.bi_exp.tau2_ns);
    h.push_f64(rep.bi_exp.background);
    h.push_f64(rep.bi_exp.tau_amp_ns);
    h.push_f64(rep.bi_exp.tau_int_ns);
    h.push_f64(rep.bi_exp.reduced_chi2);
    h.push_f64(rep.bi_exp.aicc);
    h.push_u8(match rep.preferred_model {
        FlimDecayModelKind::SingleExponential => 1,
        FlimDecayModelKind::BiExponential => 2,
    });
    h.push_f64(rep.tau_amp_ns);
    h.push_f64(rep.tau_int_ns);
    h.finish()
}

/// Fit single-exponential and bi-exponential fluorescence lifetime decay models to a TCSPC
/// photon-counting histogram using deterministic `libm` Levenberg–Marquardt optimization,
/// returning `tau_amp_ns`, `tau_int_ns`, reduced $\chi^2_r$, and AICc model selection.
pub fn fit_flim_decay(
    time_ns: &[f64],
    counts: &[f64],
    params: &FlimDecayParams,
) -> EngineResult<FlimDecayReport> {
    if time_ns.len() != counts.len() {
        return Err(EngineError::DimensionMismatch {
            expected: time_ns.len().to_string(),
            actual: counts.len().to_string(),
        });
    }
    let total_len = time_ns.len();
    if total_len < 6 {
        return Err(EngineError::EmptyData(
            "FLIM decay fitting requires at least 6 time bins".into(),
        ));
    }
    if time_ns.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "time_ns contains non-finite values".into(),
        ));
    }
    for w in time_ns.windows(2) {
        if w[1] < w[0] {
            return Err(EngineError::InvalidInput(
                "time_ns must be monotonically non-decreasing".into(),
            ));
        }
    }

    // Sanitize isolated non-finite counts cleanly
    let mut clean_counts = Vec::with_capacity(total_len);
    let mut finite_count = 0usize;
    for &c in counts {
        if c.is_finite() {
            finite_count += 1;
            clean_counts.push(c);
        } else {
            clean_counts.push(0.0);
        }
    }
    if finite_count < 6 {
        return Err(EngineError::EmptyData(
            "FLIM decay counts contain fewer than 6 finite samples".into(),
        ));
    }

    let fit_start_idx = match params.fit_start_idx {
        Some(idx) => {
            if idx.checked_add(6).is_none_or(|end| end > total_len) {
                return Err(EngineError::InvalidInput(format!(
                    "fit_start_idx ({idx}) leaves fewer than 6 bins in trace of length {total_len}"
                )));
            }
            idx
        }
        None => {
            if params.auto_trim_to_peak {
                let mut best_i = 0usize;
                let mut best_v = f64::NEG_INFINITY;
                for (i, &c) in clean_counts.iter().enumerate() {
                    if c > best_v {
                        best_v = c;
                        best_i = i;
                    }
                }
                if best_i + 6 <= total_len {
                    best_i
                } else {
                    0
                }
            } else {
                0
            }
        }
    };

    let t0_ns = time_ns[fit_start_idx];
    let t_shifted: Vec<f64> = time_ns[fit_start_idx..]
        .iter()
        .map(|&t| t - t0_ns)
        .collect();
    if t_shifted.last().copied().unwrap_or(0.0) <= 0.0 {
        return Err(EngineError::InvalidInput(
            "FLIM decay time span after fit_start_idx must be > 0".into(),
        ));
    }
    let y_fit = &clean_counts[fit_start_idx..];
    let weights: Vec<f64> = match params.weighting {
        FlimDecayWeighting::Poisson => y_fit.iter().map(|&c| 1.0 / c.max(1.0)).collect(),
        FlimDecayWeighting::Uniform => vec![1.0; y_fit.len()],
    };

    let max_iter = params.max_iterations.clamp(20, 1000);
    let tol = params.convergence_tol.clamp(1e-14, 1e-4);

    let mut single_exp = fit_single_decay_lm(
        &t_shifted,
        y_fit,
        &weights,
        params.non_negative_background,
        max_iter,
        tol,
    );
    let mut bi_exp = fit_bi_decay_lm(
        &t_shifted,
        y_fit,
        &weights,
        &single_exp,
        params.non_negative_background,
        max_iter,
        tol,
    );

    if params.weighting == FlimDecayWeighting::Poisson
        && !(single_exp.reduced_chi2 > 10.0 && bi_exp.reduced_chi2 < 1e-6)
    {
        let n_fit = t_shifted.len();
        single_exp.aicc = compute_aicc_poisson(single_exp.wrss, n_fit, 3);
        bi_exp.aicc = compute_aicc_poisson(bi_exp.wrss, n_fit, 5);
    }

    let delta_aicc = single_exp.aicc - bi_exp.aicc;
    let a_bi_tot = bi_exp.a1 + bi_exp.a2;
    let distinct_components = a_bi_tot > 1e-9
        && bi_exp.a1 > 1e-3 * a_bi_tot
        && bi_exp.a2 > 1e-3 * a_bi_tot
        && bi_exp.tau1_ns > 0.0
        && bi_exp.tau2_ns > 1.15 * bi_exp.tau1_ns;
    let preferred_model = if delta_aicc > 2.0 && distinct_components {
        FlimDecayModelKind::BiExponential
    } else {
        FlimDecayModelKind::SingleExponential
    };

    let (tau_amp_ns, tau_int_ns, reduced_chi2, r_squared) = match preferred_model {
        FlimDecayModelKind::SingleExponential => (
            single_exp.tau_ns,
            single_exp.tau_ns,
            single_exp.reduced_chi2,
            single_exp.r_squared,
        ),
        FlimDecayModelKind::BiExponential => (
            bi_exp.tau_amp_ns,
            bi_exp.tau_int_ns,
            bi_exp.reduced_chi2,
            bi_exp.r_squared,
        ),
    };

    let mut report = FlimDecayReport {
        sample_count: t_shifted.len(),
        fit_start_idx,
        t0_ns,
        weighting: params.weighting,
        single_exp,
        bi_exp,
        preferred_model,
        delta_aicc,
        tau_amp_ns,
        tau_int_ns,
        reduced_chi2,
        r_squared,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_flim_decay_report(&report);
    Ok(report)
}

// ===========================================================================
// 3. SMLM (STORM / PALM) Deterministic Spatial-Grid DBSCAN
// ===========================================================================

/// Single super-resolution localization record `(x_nm, y_nm[, z_nm])`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SmlmLocalization {
    pub x_nm: f64,
    pub y_nm: f64,
    #[serde(default)]
    pub z_nm: Option<f64>,
    #[serde(default)]
    pub precision_nm: Option<f64>,
    #[serde(default)]
    pub photons: Option<f64>,
}

/// Configuration for SMLM deterministic spatial-grid DBSCAN (`analyze_smlm_dbscan`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmlmDbscanParams {
    /// Neighborhood search radius in nm (must be finite and `> 0.0`).
    #[serde(default = "default_eps_nm")]
    pub eps_nm: f64,
    /// Minimum localizations within `eps_nm` (inclusive of self) to form a core point (`>= 1`).
    #[serde(default = "default_min_pts")]
    pub min_pts: usize,
    /// When `true`, clusters in 3D `(x_nm, y_nm, z_nm)` (missing `z_nm` defaults to `0.0`);
    /// when `false`, clusters in 2D `(x_nm, y_nm)`.
    #[serde(default)]
    pub use_3d: bool,
}

fn default_eps_nm() -> f64 {
    40.0
}
fn default_min_pts() -> usize {
    5
}

impl Default for SmlmDbscanParams {
    fn default() -> Self {
        Self {
            eps_nm: default_eps_nm(),
            min_pts: default_min_pts(),
            use_3d: false,
        }
    }
}

/// Quantitative geometry & density metrics for a single DBSCAN localization cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmlmClusterMetrics {
    pub cluster_id: u32,
    pub localization_count: usize,
    /// Cluster centroid `[x_nm, y_nm, z_nm]` (`z_nm = 0.0` in 2D mode).
    pub centroid_nm: [f64; 3],
    /// Root-mean-square distance from cluster centroid (`nm`).
    pub radius_of_gyration_nm: f64,
    /// Exact 2D convex hull area in `nm^2` via Andrew's monotone chain + shoelace formula.
    pub convex_hull_area_nm2: f64,
    /// Exact 2D convex hull perimeter in `nm`.
    pub convex_hull_perimeter_nm: f64,
    /// Localization density (`localizations / nm^2`, `0.0` if degenerate hull area).
    pub density_per_nm2: f64,
    /// Localization density (`localizations / um^2`, `1e6 * density_per_nm2`).
    pub density_per_um2: f64,
    /// Area-equivalent circular diameter `2 * sqrt(area / pi)` in `nm`.
    pub equivalent_diameter_nm: f64,
}

/// Complete SMLM DBSCAN clustering report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmlmDbscanReport {
    pub eps_nm: f64,
    pub min_pts: usize,
    pub use_3d: bool,
    pub total_localizations: usize,
    pub valid_localizations: usize,
    pub invalid_localizations: usize,
    pub clustered_localizations: usize,
    pub noise_localizations: usize,
    /// Percentage of valid localizations assigned to a cluster (`0.0..=100.0`).
    pub clustered_pct: f64,
    pub cluster_count: usize,
    pub mean_cluster_size: f64,
    pub median_cluster_size: f64,
    pub mean_radius_of_gyration_nm: f64,
    pub mean_convex_hull_area_nm2: f64,
    /// Per-localization cluster ID (`0` = noise or invalid, `1..=cluster_count` = cluster ID).
    pub cluster_labels: Vec<u32>,
    pub clusters: Vec<SmlmClusterMetrics>,
    pub report_sha256: String,
}

/// Exact 2D convex hull area (`nm^2`) and perimeter (`nm`) via Andrew's monotone chain.
fn convex_hull_2d_area_perimeter(points: &[[f64; 2]]) -> (f64, f64) {
    if points.len() < 3 {
        if points.len() == 2 {
            let d = det_hypot(points[1][0] - points[0][0], points[1][1] - points[0][1]);
            return (0.0, 2.0 * d);
        }
        return (0.0, 0.0);
    }

    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
    if pts.len() < 3 {
        if pts.len() == 2 {
            let d = det_hypot(pts[1][0] - pts[0][0], pts[1][1] - pts[0][1]);
            return (0.0, 2.0 * d);
        }
        return (0.0, 0.0);
    }

    let cross = |o: [f64; 2], a: [f64; 2], b: [f64; 2]| -> f64 {
        (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    };

    let mut lower: Vec<[f64; 2]> = Vec::new();
    for &p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);

    let m = lower.len();
    if m < 3 {
        if m == 2 {
            let d = det_hypot(lower[1][0] - lower[0][0], lower[1][1] - lower[0][1]);
            return (0.0, 2.0 * d);
        }
        return (0.0, 0.0);
    }

    // Shift by first hull vertex to avoid catastrophic cancellation at large coordinates
    let o = lower[0];
    let mut area2 = NeumaierSum::new();
    let mut perim = NeumaierSum::new();
    for i in 0..m {
        let a = lower[i];
        let b = lower[(i + 1) % m];
        let ax = a[0] - o[0];
        let ay = a[1] - o[1];
        let bx = b[0] - o[0];
        let by = b[1] - o[1];
        area2.add(ax * by - bx * ay);
        perim.add(det_hypot(b[0] - a[0], b[1] - a[1]));
    }
    (0.5 * det_fabs(area2.total()), perim.total())
}

fn hash_dbscan_report(rep: &SmlmDbscanReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_f64(rep.eps_nm);
    h.push_usize(rep.min_pts);
    h.push_bool(rep.use_3d);
    h.push_usize(rep.total_localizations);
    h.push_usize(rep.valid_localizations);
    h.push_usize(rep.clustered_localizations);
    h.push_f64(rep.clustered_pct);
    h.push_usize(rep.cluster_count);
    for &lbl in &rep.cluster_labels {
        h.push_u32(lbl);
    }
    for c in &rep.clusters {
        h.push_u32(c.cluster_id);
        h.push_usize(c.localization_count);
        for &v in &c.centroid_nm {
            h.push_f64(v);
        }
        h.push_f64(c.radius_of_gyration_nm);
        h.push_f64(c.convex_hull_area_nm2);
        h.push_f64(c.density_per_um2);
    }
    h.finish()
}

/// Run deterministic spatial-grid 2D/3D DBSCAN clustering on SMLM (STORM/PALM) localizations.
pub fn analyze_smlm_dbscan(
    localizations: &[SmlmLocalization],
    params: &SmlmDbscanParams,
) -> EngineResult<SmlmDbscanReport> {
    if !params.eps_nm.is_finite() || params.eps_nm <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "eps_nm must be finite and > 0 (got {})",
            params.eps_nm
        )));
    }
    if params.min_pts == 0 {
        return Err(EngineError::InvalidInput("min_pts must be >= 1".into()));
    }

    let total = localizations.len();
    let mut valid_indices: Vec<usize> = Vec::with_capacity(total);
    let mut coords: Vec<[f64; 3]> = Vec::with_capacity(total);
    let mut x_min = f64::INFINITY;
    let mut y_min = f64::INFINITY;
    let mut z_min = f64::INFINITY;

    for (idx, loc) in localizations.iter().enumerate() {
        let z = if params.use_3d {
            loc.z_nm.unwrap_or(0.0)
        } else {
            0.0
        };
        if loc.x_nm.is_finite() && loc.y_nm.is_finite() && z.is_finite() {
            valid_indices.push(idx);
            coords.push([loc.x_nm, loc.y_nm, z]);
            x_min = x_min.min(loc.x_nm);
            y_min = y_min.min(loc.y_nm);
            z_min = z_min.min(z);
        }
    }

    let valid_count = valid_indices.len();
    let invalid_count = total - valid_count;
    let mut cluster_labels = vec![0u32; total];

    if valid_count == 0 {
        let mut rep = SmlmDbscanReport {
            eps_nm: params.eps_nm,
            min_pts: params.min_pts,
            use_3d: params.use_3d,
            total_localizations: total,
            valid_localizations: 0,
            invalid_localizations: invalid_count,
            clustered_localizations: 0,
            noise_localizations: 0,
            clustered_pct: 0.0,
            cluster_count: 0,
            mean_cluster_size: 0.0,
            median_cluster_size: 0.0,
            mean_radius_of_gyration_nm: 0.0,
            mean_convex_hull_area_nm2: 0.0,
            cluster_labels,
            clusters: Vec::new(),
            report_sha256: String::new(),
        };
        rep.report_sha256 = hash_dbscan_report(&rep);
        return Ok(rep);
    }

    // Build deterministic spatial hash grid of cell size `eps_nm`
    let inv_eps = 1.0 / params.eps_nm;
    let eps2 = params.eps_nm * params.eps_nm;
    let cell_of = |p: [f64; 3]| -> (i64, i64, i64) {
        let cx = det_floor((p[0] - x_min) * inv_eps).clamp(-1e15, 1e15) as i64;
        let cy = det_floor((p[1] - y_min) * inv_eps).clamp(-1e15, 1e15) as i64;
        let cz = if params.use_3d {
            det_floor((p[2] - z_min) * inv_eps).clamp(-1e15, 1e15) as i64
        } else {
            0
        };
        (cx, cy, cz)
    };

    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut cells: Vec<(i64, i64, i64)> = Vec::with_capacity(valid_count);
    for (vi, &p) in coords.iter().enumerate() {
        let cell = cell_of(p);
        cells.push(cell);
        grid.entry(cell).or_default().push(vi);
    }

    let z_offsets: &[i64] = if params.use_3d { &[-1, 0, 1] } else { &[0] };
    let region_query = |vi: usize, out: &mut Vec<usize>| {
        out.clear();
        let p = coords[vi];
        let (cx, cy, cz) = cells[vi];
        for &dz in z_offsets {
            for dy in -1..=1_i64 {
                for dx in -1..=1_i64 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &vj in bucket {
                            let q = coords[vj];
                            let rx = p[0] - q[0];
                            let ry = p[1] - q[1];
                            let rz = if params.use_3d { p[2] - q[2] } else { 0.0 };
                            if rx * rx + ry * ry + rz * rz <= eps2 {
                                out.push(vj);
                            }
                        }
                    }
                }
            }
        }
    };

    // Standard Ester et al. (1996) DBSCAN with deterministic BFS queue and O(1) stamp deduplication
    let mut visited = vec![false; valid_count];
    let mut valid_labels = vec![0u32; valid_count];
    let mut queued_stamp = vec![0u32; valid_count];
    let mut queue = VecDeque::new();
    let mut neighbors = Vec::new();
    let mut sub_neighbors = Vec::new();
    let mut next_cid = 0u32;

    for vi in 0..valid_count {
        if visited[vi] {
            continue;
        }
        visited[vi] = true;
        region_query(vi, &mut neighbors);
        if neighbors.len() < params.min_pts {
            continue;
        }
        next_cid += 1;
        valid_labels[vi] = next_cid;
        queued_stamp[vi] = next_cid;
        queue.clear();
        for &nb in &neighbors {
            if nb != vi && queued_stamp[nb] != next_cid {
                queued_stamp[nb] = next_cid;
                queue.push_back(nb);
            }
        }
        while let Some(q) = queue.pop_front() {
            if !visited[q] {
                visited[q] = true;
                region_query(q, &mut sub_neighbors);
                if sub_neighbors.len() >= params.min_pts {
                    for &sn in &sub_neighbors {
                        if queued_stamp[sn] != next_cid && valid_labels[sn] == 0 {
                            queued_stamp[sn] = next_cid;
                            queue.push_back(sn);
                        }
                    }
                }
            }
            if valid_labels[q] == 0 {
                valid_labels[q] = next_cid;
            }
        }
    }

    // Scatter labels back to original input positions & group members per cluster
    let mut cluster_members: BTreeMap<u32, Vec<[f64; 3]>> = BTreeMap::new();
    let mut clustered_localizations = 0usize;
    for (vi, &orig_idx) in valid_indices.iter().enumerate() {
        let lbl = valid_labels[vi];
        cluster_labels[orig_idx] = lbl;
        if lbl > 0 {
            clustered_localizations += 1;
            cluster_members.entry(lbl).or_default().push(coords[vi]);
        }
    }

    let mut clusters = Vec::with_capacity(cluster_members.len());
    let mut sizes_f64 = Vec::with_capacity(cluster_members.len());
    let mut sum_rg = NeumaierSum::new();
    let mut sum_area = NeumaierSum::new();

    for (cid, pts) in cluster_members {
        let count = pts.len();
        let inv_n = 1.0 / (count as f64);
        let mut sx = NeumaierSum::new();
        let mut sy = NeumaierSum::new();
        let mut sz = NeumaierSum::new();
        for &p in &pts {
            sx.add(p[0]);
            sy.add(p[1]);
            sz.add(p[2]);
        }
        let centroid = [sx.total() * inv_n, sy.total() * inv_n, sz.total() * inv_n];

        let mut rg2 = NeumaierSum::new();
        let mut pts_2d = Vec::with_capacity(count);
        for &p in &pts {
            let dx = p[0] - centroid[0];
            let dy = p[1] - centroid[1];
            let dz = if params.use_3d {
                p[2] - centroid[2]
            } else {
                0.0
            };
            rg2.add(dx * dx + dy * dy + dz * dz);
            pts_2d.push([p[0], p[1]]);
        }
        let radius_of_gyration_nm = det_sqrt((rg2.total() * inv_n).max(0.0));
        let (convex_hull_area_nm2, convex_hull_perimeter_nm) =
            convex_hull_2d_area_perimeter(&pts_2d);
        let density_per_nm2 = if convex_hull_area_nm2 > 1e-12 {
            (count as f64) / convex_hull_area_nm2
        } else {
            0.0
        };
        let density_per_um2 = density_per_nm2 * 1e6;
        let equivalent_diameter_nm = if convex_hull_area_nm2 > 0.0 {
            2.0 * det_sqrt(convex_hull_area_nm2 / PI)
        } else {
            0.0
        };

        sizes_f64.push(count as f64);
        sum_rg.add(radius_of_gyration_nm);
        sum_area.add(convex_hull_area_nm2);

        clusters.push(SmlmClusterMetrics {
            cluster_id: cid,
            localization_count: count,
            centroid_nm: centroid,
            radius_of_gyration_nm,
            convex_hull_area_nm2,
            convex_hull_perimeter_nm,
            density_per_nm2,
            density_per_um2,
            equivalent_diameter_nm,
        });
    }

    let cluster_count = clusters.len();
    let inv_c = if cluster_count > 0 {
        1.0 / (cluster_count as f64)
    } else {
        0.0
    };
    let mean_cluster_size = mean_std_f64(&sizes_f64).map(|(m, _)| m).unwrap_or(0.0);
    let median_cluster_size = median_f64(&sizes_f64).unwrap_or(0.0);
    let noise_localizations = valid_count - clustered_localizations;
    let clustered_pct = 100.0 * (clustered_localizations as f64) / (valid_count as f64);

    let mut report = SmlmDbscanReport {
        eps_nm: params.eps_nm,
        min_pts: params.min_pts,
        use_3d: params.use_3d,
        total_localizations: total,
        valid_localizations: valid_count,
        invalid_localizations: invalid_count,
        clustered_localizations,
        noise_localizations,
        clustered_pct,
        cluster_count,
        mean_cluster_size,
        median_cluster_size,
        mean_radius_of_gyration_nm: sum_rg.total() * inv_c,
        mean_convex_hull_area_nm2: sum_area.total() * inv_c,
        cluster_labels,
        clusters,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_dbscan_report(&report);
    Ok(report)
}

// ===========================================================================
// 4. SMLM Fourier Ring Correlation (FRC) Resolution Estimator
// ===========================================================================

/// Configuration for SMLM Fourier Ring Correlation (`compute_smlm_frc`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmlmFrcParams {
    /// Target super-resolution rendering pixel size in nm (default `5.0`, must be `> 0`).
    #[serde(default = "default_frc_pixel_nm")]
    pub pixel_size_nm: f64,
    /// Optional explicit square power-of-two FFT grid size (`64..=1024`). When `None`, auto-sized
    /// from the localization bounding box up to `max_grid_size`.
    #[serde(default)]
    pub grid_size: Option<usize>,
    /// Upper cap on auto-selected square FFT grid size (default `512`).
    #[serde(default = "default_frc_max_grid")]
    pub max_grid_size: usize,
    /// FRC threshold for resolution intersection (default `1/7 = 0.14285714285714285`).
    #[serde(default = "default_frc_threshold")]
    pub threshold: f64,
    /// Deterministic `ChaCha8Rng` seed for the 50/50 localization half-split (default `20260401`).
    #[serde(default = "default_frc_seed")]
    pub seed: u64,
    /// Number of independent deterministic 50/50 splits to average (`>= 1`, default `1`).
    #[serde(default = "default_frc_splits")]
    pub num_splits: usize,
    /// Apply gentle 3-point binomial smoothing `[0.25, 0.5, 0.25]` to the FRC curve before
    /// finding the threshold crossing (default `true`, matching Nieuwenhuizen et al. 2013).
    #[serde(default = "default_true_biophys")]
    pub smooth_curve: bool,
    /// Edge Tukey cosine-taper fraction in `[0.0, 0.4]` (default `0.10`) suppressing periodic FFT
    /// boundary edge artifacts.
    #[serde(default = "default_tukey_taper")]
    pub tukey_taper_fraction: f64,
}

fn default_frc_pixel_nm() -> f64 {
    5.0
}
fn default_frc_max_grid() -> usize {
    512
}
fn default_frc_threshold() -> f64 {
    FRC_THRESHOLD_ONE_SEVENTH
}
fn default_frc_seed() -> u64 {
    20260401
}
fn default_frc_splits() -> usize {
    1
}
fn default_tukey_taper() -> f64 {
    0.10
}

impl Default for SmlmFrcParams {
    fn default() -> Self {
        Self {
            pixel_size_nm: default_frc_pixel_nm(),
            grid_size: None,
            max_grid_size: default_frc_max_grid(),
            threshold: default_frc_threshold(),
            seed: default_frc_seed(),
            num_splits: default_frc_splits(),
            smooth_curve: true,
            tukey_taper_fraction: default_tukey_taper(),
        }
    }
}

/// Single radial frequency ring sample on the Fourier Ring Correlation curve.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FrcCurvePoint {
    pub ring_index: usize,
    /// Spatial frequency $q = r / (N \cdot \Delta x)$ in $\text{nm}^{-1}$.
    pub spatial_freq_per_nm: f64,
    /// Corresponding spatial length scale $1 / q$ in nm.
    pub scale_nm: f64,
    /// Raw ring correlation value in `[-1.0, 1.0]`.
    pub frc: f64,
    /// Smoothed ring correlation value used for crossing detection when `smooth_curve` is enabled.
    pub frc_smoothed: f64,
    /// Number of 2D Fourier bins accumulated in this radial ring.
    pub bin_count: usize,
}

/// Complete SMLM Fourier Ring Correlation resolution report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SmlmFrcReport {
    pub valid_localizations: usize,
    pub invalid_localizations: usize,
    pub half_a_count: usize,
    pub half_b_count: usize,
    pub num_splits: usize,
    pub seed: u64,
    pub grid_size: usize,
    pub pixel_size_nm: f64,
    pub fov_nm: f64,
    pub threshold: f64,
    /// Effective super-resolution resolution in nm at the FRC threshold intersection.
    pub resolution_nm: f64,
    /// Spatial cutoff frequency $q_c = 1 / \text{resolution\_nm}$ in $\text{nm}^{-1}$.
    pub cutoff_frequency_per_nm: f64,
    /// Theoretical Nyquist resolution limit (`2.0 * pixel_size_nm`).
    pub nyquist_resolution_nm: f64,
    /// `true` if the FRC curve stayed above threshold all the way to Nyquist.
    pub nyquist_limited: bool,
    /// `true` if a clean downward threshold intersection occurred.
    pub threshold_crossed: bool,
    pub curve: Vec<FrcCurvePoint>,
    pub report_sha256: String,
}

fn tukey_window_1d(n: usize, alpha: f64) -> Vec<f64> {
    let a = alpha.clamp(0.0, 0.5);
    if n <= 1 || a <= 1e-12 {
        return vec![1.0; n];
    }
    let mut w = vec![1.0_f64; n];
    let nm1 = (n - 1) as f64;
    let edge = 0.5 * a * nm1;
    for (i, slot) in w.iter_mut().enumerate() {
        let fi = i as f64;
        if fi < edge {
            *slot = 0.5 * (1.0 - det_cos(PI * fi / edge));
        } else if fi > nm1 - edge {
            *slot = 0.5 * (1.0 - det_cos(PI * (nm1 - fi) / edge));
        }
    }
    w
}

/// Bilinear sub-pixel splatting of localizations onto an `N x N` super-resolution grid.
fn render_bilinear_superres(
    pts: &[[f64; 2]],
    indices: &[usize],
    x_origin: f64,
    y_origin: f64,
    inv_px: f64,
    grid_size: usize,
    out: &mut [f64],
) {
    out.fill(0.0);
    let max_coord = (grid_size - 1) as f64;
    for &idx in indices {
        let [x, y] = pts[idx];
        let gx = ((x - x_origin) * inv_px).clamp(0.0, max_coord);
        let gy = ((y - y_origin) * inv_px).clamp(0.0, max_coord);
        let x0 = det_floor(gx) as usize;
        let y0 = det_floor(gy) as usize;
        let x1 = (x0 + 1).min(grid_size - 1);
        let y1 = (y0 + 1).min(grid_size - 1);
        let fx = gx - (x0 as f64);
        let fy = gy - (y0 as f64);
        let wx0 = 1.0 - fx;
        let wy0 = 1.0 - fy;

        out[y0 * grid_size + x0] += wx0 * wy0;
        out[y0 * grid_size + x1] += fx * wy0;
        out[y1 * grid_size + x0] += wx0 * fy;
        out[y1 * grid_size + x1] += fx * fy;
    }
}

fn hash_frc_report(rep: &SmlmFrcReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_usize(rep.valid_localizations);
    h.push_usize(rep.half_a_count);
    h.push_usize(rep.half_b_count);
    h.push_usize(rep.num_splits);
    h.push_u64(rep.seed);
    h.push_usize(rep.grid_size);
    h.push_f64(rep.pixel_size_nm);
    h.push_f64(rep.threshold);
    h.push_f64(rep.resolution_nm);
    h.push_f64(rep.cutoff_frequency_per_nm);
    h.push_bool(rep.nyquist_limited);
    h.push_bool(rep.threshold_crossed);
    for pt in &rep.curve {
        h.push_usize(pt.ring_index);
        h.push_f64(pt.spatial_freq_per_nm);
        h.push_f64(pt.frc);
        h.push_f64(pt.frc_smoothed);
    }
    h.finish()
}

/// Compute SMLM super-resolution effective resolution (nm) via deterministic 50/50 split
/// Fourier Ring Correlation (FRC) with the 1/7 (`0.143`) threshold.
pub fn compute_smlm_frc(
    localizations: &[SmlmLocalization],
    params: &SmlmFrcParams,
) -> EngineResult<SmlmFrcReport> {
    if !params.pixel_size_nm.is_finite() || params.pixel_size_nm <= 0.0 {
        return Err(EngineError::CalibrationError(format!(
            "pixel_size_nm must be finite and > 0 (got {})",
            params.pixel_size_nm
        )));
    }
    if !params.threshold.is_finite() || params.threshold <= 0.0 || params.threshold >= 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "FRC threshold must be in (0, 1), got {}",
            params.threshold
        )));
    }
    if params.num_splits == 0 {
        return Err(EngineError::InvalidInput("num_splits must be >= 1".into()));
    }
    if !params.tukey_taper_fraction.is_finite()
        || params.tukey_taper_fraction < 0.0
        || params.tukey_taper_fraction > 0.5
    {
        return Err(EngineError::InvalidInput(format!(
            "tukey_taper_fraction must be in [0.0, 0.5], got {}",
            params.tukey_taper_fraction
        )));
    }

    let mut pts: Vec<[f64; 2]> = Vec::with_capacity(localizations.len());
    let mut x_min = f64::INFINITY;
    let mut x_max = f64::NEG_INFINITY;
    let mut y_min = f64::INFINITY;
    let mut y_max = f64::NEG_INFINITY;

    for loc in localizations {
        if loc.x_nm.is_finite() && loc.y_nm.is_finite() {
            pts.push([loc.x_nm, loc.y_nm]);
            x_min = x_min.min(loc.x_nm);
            x_max = x_max.max(loc.x_nm);
            y_min = y_min.min(loc.y_nm);
            y_max = y_max.max(loc.y_nm);
        }
    }

    let valid_count = pts.len();
    let invalid_count = localizations.len() - valid_count;
    if valid_count < 4 {
        return Err(EngineError::EmptyData(format!(
            "FRC requires at least 4 valid localizations (got {valid_count})"
        )));
    }

    let span_x = (x_max - x_min).max(params.pixel_size_nm * 4.0);
    let span_y = (y_max - y_min).max(params.pixel_size_nm * 4.0);
    let pad = 4.0 * params.pixel_size_nm;
    let span = span_x.max(span_y) + 2.0 * pad;

    let max_grid = params.max_grid_size.clamp(64, 1024).next_power_of_two();
    let grid_size = match params.grid_size {
        Some(g) => {
            if !g.is_power_of_two() || !(32..=1024).contains(&g) {
                return Err(EngineError::InvalidInput(format!(
                    "grid_size must be a power of two in 32..=1024 (got {g})"
                )));
            }
            g
        }
        None => {
            let needed = det_ceil(span / params.pixel_size_nm) as usize;
            needed.clamp(64, max_grid).next_power_of_two().min(max_grid)
        }
    };

    // Ensure full bounding box fits cleanly inside the square super-res FOV
    let pixel_size_nm = params.pixel_size_nm.max(span / (grid_size as f64));
    let fov_nm = (grid_size as f64) * pixel_size_nm;
    let x_origin = 0.5 * (x_min + x_max) - 0.5 * fov_nm;
    let y_origin = 0.5 * (y_min + y_max) - 0.5 * fov_nm;
    let inv_px = 1.0 / pixel_size_nm;

    let half_n = grid_size / 2;
    let total_px = grid_size * grid_size;
    let win_1d = tukey_window_1d(grid_size, params.tukey_taper_fraction);

    // Precompute ring index lookup for every 2D FFT bin
    let mut ring_idx_lut = vec![usize::MAX; total_px];
    let mut ring_bin_counts = vec![0usize; half_n + 1];
    for ky in 0..grid_size {
        let fy = if ky <= half_n {
            ky as isize
        } else {
            ky as isize - grid_size as isize
        };
        let row = ky * grid_size;
        for kx in 0..grid_size {
            let fx = if kx <= half_n {
                kx as isize
            } else {
                kx as isize - grid_size as isize
            };
            let r = det_round(det_hypot(fx as f64, fy as f64)) as usize;
            if r >= 1 && r <= half_n {
                ring_idx_lut[row + kx] = r;
                ring_bin_counts[r] += 1;
            }
        }
    }

    let mut rng = deterministic_rng(params.seed);
    let mut order: Vec<usize> = (0..valid_count).collect();
    let half_a_count = valid_count / 2;
    let half_b_count = valid_count - half_a_count;

    let mut img1 = vec![0.0_f64; total_px];
    let mut img2 = vec![0.0_f64; total_px];
    let mut im1 = vec![0.0_f64; total_px];
    let mut im2 = vec![0.0_f64; total_px];

    let mut frc_acc = vec![NeumaierSum::new(); half_n + 1];
    let num_splits = params.num_splits.min(32);

    for _split in 0..num_splits {
        deterministic_shuffle(&mut rng, &mut order);
        let half_a = &order[..half_a_count];
        let half_b = &order[half_a_count..];

        render_bilinear_superres(
            &pts, half_a, x_origin, y_origin, inv_px, grid_size, &mut img1,
        );
        render_bilinear_superres(
            &pts, half_b, x_origin, y_origin, inv_px, grid_size, &mut img2,
        );

        // Subtract DC mean and apply separable 2D Tukey edge taper
        let mut s1 = NeumaierSum::new();
        let mut s2 = NeumaierSum::new();
        s1.add_slice(&img1);
        s2.add_slice(&img2);
        let m1 = s1.total() / (total_px as f64);
        let m2 = s2.total() / (total_px as f64);
        for y in 0..grid_size {
            let wy = win_1d[y];
            let row = y * grid_size;
            for x in 0..grid_size {
                let w = wy * win_1d[x];
                img1[row + x] = (img1[row + x] - m1) * w;
                img2[row + x] = (img2[row + x] - m2) * w;
            }
        }
        im1.fill(0.0);
        im2.fill(0.0);

        fft_2d(&mut img1, &mut im1, grid_size, grid_size, false)?;
        fft_2d(&mut img2, &mut im2, grid_size, grid_size, false)?;

        let mut num = vec![NeumaierSum::new(); half_n + 1];
        let mut den1 = vec![NeumaierSum::new(); half_n + 1];
        let mut den2 = vec![NeumaierSum::new(); half_n + 1];

        for i in 0..total_px {
            let r = ring_idx_lut[i];
            if r == usize::MAX {
                continue;
            }
            let r1 = img1[i];
            let i1 = im1[i];
            let r2 = img2[i];
            let i2 = im2[i];
            num[r].add(r1 * r2 + i1 * i2);
            den1[r].add(r1 * r1 + i1 * i1);
            den2[r].add(r2 * r2 + i2 * i2);
        }

        for r in 1..=half_n {
            let d = det_sqrt((den1[r].total() * den2[r].total()).max(0.0));
            let val = if d > 1e-24 {
                (num[r].total() / d).clamp(-1.0, 1.0)
            } else {
                0.0
            };
            frc_acc[r].add(val);
        }
    }

    let inv_splits = 1.0 / (num_splits as f64);
    let mut raw_frc = vec![0.0_f64; half_n];
    for r in 1..=half_n {
        raw_frc[r - 1] = frc_acc[r].total() * inv_splits;
    }

    // Optional 3-point binomial smoothing [0.25, 0.5, 0.25]
    let mut smooth_frc = raw_frc.clone();
    if params.smooth_curve && half_n >= 3 {
        smooth_frc[0] = 0.75 * raw_frc[0] + 0.25 * raw_frc[1];
        for i in 1..(half_n - 1) {
            smooth_frc[i] = 0.25 * raw_frc[i - 1] + 0.5 * raw_frc[i] + 0.25 * raw_frc[i + 1];
        }
        smooth_frc[half_n - 1] = 0.25 * raw_frc[half_n - 2] + 0.75 * raw_frc[half_n - 1];
    }

    let mut curve = Vec::with_capacity(half_n);
    for r in 1..=half_n {
        let q = (r as f64) / fov_nm;
        curve.push(FrcCurvePoint {
            ring_index: r,
            spatial_freq_per_nm: q,
            scale_nm: 1.0 / q,
            frc: raw_frc[r - 1],
            frc_smoothed: smooth_frc[r - 1],
            bin_count: ring_bin_counts[r],
        });
    }

    // Locate first downward intersection with `params.threshold`
    let eval_curve: &[f64] = if params.smooth_curve {
        &smooth_frc
    } else {
        &raw_frc
    };
    let nyquist_resolution_nm = 2.0 * pixel_size_nm;
    let mut threshold_crossed = false;
    let mut nyquist_limited = false;
    let mut cutoff_q = 1.0 / fov_nm;
    let mut resolution_nm = fov_nm;

    if eval_curve[0] > params.threshold {
        let mut found = false;
        for i in 1..half_n {
            if eval_curve[i] <= params.threshold {
                let y0 = eval_curve[i - 1];
                let y1 = eval_curve[i];
                let q0 = curve[i - 1].spatial_freq_per_nm;
                let q1 = curve[i].spatial_freq_per_nm;
                let frac = if det_fabs(y0 - y1) > 1e-18 {
                    ((y0 - params.threshold) / (y0 - y1)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                cutoff_q = q0 + frac * (q1 - q0);
                resolution_nm = 1.0 / cutoff_q.max(1e-18);
                threshold_crossed = true;
                found = true;
                break;
            }
        }
        if !found {
            // Stayed strictly above threshold up to Nyquist frequency
            nyquist_limited = true;
            resolution_nm = nyquist_resolution_nm;
            cutoff_q = 1.0 / nyquist_resolution_nm;
        }
    }

    let mut report = SmlmFrcReport {
        valid_localizations: valid_count,
        invalid_localizations: invalid_count,
        half_a_count,
        half_b_count,
        num_splits,
        seed: params.seed,
        grid_size,
        pixel_size_nm,
        fov_nm,
        threshold: params.threshold,
        resolution_nm,
        cutoff_frequency_per_nm: cutoff_q,
        nyquist_resolution_nm,
        nyquist_limited,
        threshold_crossed,
        curve,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_frc_report(&report);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flim_phasor_excludes_undefined_lifetimes_and_decay_overflow() {
        // 2x1 FLIM stack with 16 time bins at 80 MHz (T = 12.5 ns):
        // Pixel 0: clean mono-exponential decay with tau = 2.5 ns
        // Pixel 1: impulse at bin 0 -> g = 1.0, s = 0.0, m^2 = 1.0 (tau_m undefined!)
        let tb = 16usize;
        let (w, h) = (2usize, 1usize);
        let period_ns = 12.5_f64;
        let dt = period_ns / (tb as f64);
        let tau = 2.5_f64;
        let mut stack = vec![0.0_f64; tb * w * h];
        for t in 0..tb {
            let tm = (t as f64 + 0.5) * dt;
            stack[t * 2] = 1000.0 * (-tm / tau).exp();
            stack[t * 2 + 1] = if t == 0 { 1000.0 } else { 0.0 };
        }
        let rep =
            analyze_flim_phasor(&stack, tb, w, h, None, &FlimPhasorParams::default()).unwrap();
        assert!(
            rep.tau_m_map_ns[1].is_nan(),
            "undefined tau_m at m^2>=1 must be NaN, got {}",
            rep.tau_m_map_ns[1]
        );
        // Mean tau_m must reflect pixel 0 (~2.5 ns), NOT average 0.0 from pixel 1 into ~1.25 ns!
        assert!(
            (rep.mean_tau_m_ns - 2.5).abs() < 0.25,
            "undefined lifetime must not dilute mean_tau_m_ns toward 0, got {}",
            rep.mean_tau_m_ns
        );

        // Overflow check on fit_start_idx == usize::MAX must return Err cleanly
        let time_ns: Vec<f64> = (0..16).map(|i| (i as f64) * 0.5).collect();
        let counts: Vec<f64> = time_ns.iter().map(|&t| 500.0 * (-t / 2.0).exp()).collect();
        let bad_params = FlimDecayParams {
            fit_start_idx: Some(usize::MAX),
            ..FlimDecayParams::default()
        };
        assert!(fit_flim_decay(&time_ns, &counts, &bad_params).is_err());
    }
}
