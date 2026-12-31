//! Calcium, FRET & Ratiometric Time-Lapse Kinetics Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic kinetics:
//! - Baseline `F0` (first-N frames mean or `p10` percentile) and normalized `ΔF / F0`
//! - Prominence- & distance-gated calcium spike/transient detection, FWHM, frequency & AUC
//! - Finite-clamped pixelwise ratiometric planes (`Ch1 / max(Ch2, floor)` for FRET / Fura-2).

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_fabs, mad_sigma_f64, mean_std_f64, percentile_f64, NeumaierSum};

/// Single ROI intensity time-series input.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoiTraceInput {
    pub roi_id: String,
    pub values: Vec<f64>,
}

fn default_baseline_frames() -> usize {
    10
}
fn default_min_prominence_sd() -> f64 {
    3.0
}
fn default_min_distance_frames() -> usize {
    3
}
fn default_f0_floor() -> f64 {
    1e-6
}

/// Parameters controlling baseline normalization and spike detection.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KineticsParams {
    #[serde(default = "default_baseline_frames")]
    pub baseline_frames: usize,
    #[serde(default)]
    pub use_p10_baseline: bool,
    #[serde(default = "default_min_prominence_sd")]
    pub min_prominence_sd: f64,
    #[serde(default = "default_min_distance_frames")]
    pub min_distance_frames: usize,
    #[serde(default)]
    pub dt_seconds: Option<f64>,
    #[serde(default = "default_f0_floor")]
    pub f0_floor: f64,
}

impl Default for KineticsParams {
    fn default() -> Self {
        Self {
            baseline_frames: default_baseline_frames(),
            use_p10_baseline: false,
            min_prominence_sd: default_min_prominence_sd(),
            min_distance_frames: default_min_distance_frames(),
            dt_seconds: None,
            f0_floor: default_f0_floor(),
        }
    }
}

/// Per-ROI ΔF/F0 trace and detected transient kinetics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoiKineticsResult {
    pub roi_id: String,
    pub f0: f64,
    pub baseline_sd: f64,
    pub df_f0: Vec<f64>,
    pub peak_frames: Vec<usize>,
    pub peak_amplitudes: Vec<f64>,
    pub spike_count: usize,
    pub mean_fwhm_frames: f64,
    pub frequency_hz: Option<f64>,
    pub auc: f64,
}

/// Aggregate multi-ROI kinetics report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KineticsReport {
    pub frame_count: usize,
    pub dt_seconds: Option<f64>,
    pub rois: Vec<RoiKineticsResult>,
    pub mean_peak_df_f0: f64,
    pub mean_frequency_hz: Option<f64>,
}

/// Analyze one or more ROI intensity time-series for `ΔF/F0`, spikes, FWHM, frequency, and AUC.
pub fn analyze_df_f0_series(
    roi_traces: &[RoiTraceInput],
    params: &KineticsParams,
) -> EngineResult<KineticsReport> {
    if roi_traces.is_empty() {
        return Err(EngineError::EmptyData(
            "roi_traces must not be empty".into(),
        ));
    }
    if !params.min_prominence_sd.is_finite() || params.min_prominence_sd <= 0.0 {
        return Err(EngineError::InvalidInput(
            "min_prominence_sd must be finite and > 0".into(),
        ));
    }
    if !params.f0_floor.is_finite() || params.f0_floor <= 0.0 {
        return Err(EngineError::InvalidInput(
            "f0_floor must be finite and > 0".into(),
        ));
    }
    if let Some(dt) = params.dt_seconds {
        if !dt.is_finite() || dt <= 0.0 {
            return Err(EngineError::InvalidInput(
                "dt_seconds must be finite and > 0 when provided".into(),
            ));
        }
    }

    let mut max_frames = 0usize;
    let mut results = Vec::with_capacity(roi_traces.len());
    let mut all_peak_amps = NeumaierSum::new();
    let mut total_peaks = 0usize;
    let mut freq_sum = NeumaierSum::new();
    let mut freq_count = 0usize;

    for trace in roi_traces {
        if trace.values.is_empty() {
            return Err(EngineError::EmptyData(format!(
                "ROI '{}' has an empty time-series",
                trace.roi_id
            )));
        }
        if trace.values.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "ROI '{}' contains non-finite values",
                trace.roi_id
            )));
        }
        let n = trace.values.len();
        max_frames = max_frames.max(n);

        // Baseline F0 (spike-guarded when an early transient contaminates `0..baseline_frames`)
        let abs_step_diffs: Vec<f64> = trace
            .values
            .windows(2)
            .map(|w| det_fabs(w[1] - w[0]))
            .collect();
        // For i.i.d. N(0, sigma^2), median(|X_t - X_{t-1}|) = 0.67449 * sqrt(2) * sigma = 0.95387 * sigma.
        let step_sigma = crate::math::median_f64(&abs_step_diffs).unwrap_or(0.0) / 0.953_872_6;

        let mut early_spike_contaminated = false;
        let mut quiet_base: Vec<f64> = Vec::new();
        let f0 = if params.use_p10_baseline || params.baseline_frames == 0 {
            percentile_f64(&trace.values, 10.0).unwrap_or(trace.values[0])
        } else {
            let k = params.baseline_frames.min(n);
            if k >= 4 {
                let b_min = trace.values[..k]
                    .iter()
                    .copied()
                    .fold(f64::INFINITY, f64::min);
                let b_max = trace.values[..k]
                    .iter()
                    .copied()
                    .fold(f64::NEG_INFINITY, f64::max);
                let noise_ref = step_sigma.max(1e-6 * det_fabs(b_min).max(1.0));
                if (b_max - b_min) > 8.0 * noise_ref {
                    early_spike_contaminated = true;
                    let q_ref = percentile_f64(&trace.values[..k], 20.0).unwrap_or(b_min);
                    let gate = q_ref + 4.0 * noise_ref;
                    for &v in &trace.values[..k] {
                        if v <= gate {
                            quiet_base.push(v);
                        }
                    }
                }
            }
            if early_spike_contaminated {
                if quiet_base.len() >= 2 {
                    let mut s = NeumaierSum::new();
                    for &v in &quiet_base {
                        s.add(v);
                    }
                    s.total() / (quiet_base.len() as f64)
                } else {
                    percentile_f64(&trace.values, 10.0).unwrap_or(trace.values[0])
                }
            } else {
                let mut s = NeumaierSum::new();
                for &v in &trace.values[..k] {
                    s.add(v);
                }
                s.total() / (k as f64)
            }
        };
        let denom = det_fabs(f0).max(params.f0_floor);
        let df_f0: Vec<f64> = trace.values.iter().map(|&v| (v - f0) / denom).collect();

        // Robust baseline noise SD on ΔF/F0 (uses unspiked frames + step_sigma when `0..k` had an early spike)
        let has_explicit_baseline = !params.use_p10_baseline && params.baseline_frames >= 3;
        let mut baseline_sd = if has_explicit_baseline && early_spike_contaminated {
            let step_sd_df = step_sigma / denom;
            if quiet_base.len() >= 3 {
                let quiet_df: Vec<f64> = quiet_base.iter().map(|&v| (v - f0) / denom).collect();
                let q_std = mean_std_f64(&quiet_df).map(|(_, sd)| sd).unwrap_or(0.0);
                q_std.max(step_sd_df)
            } else {
                step_sd_df.max(mad_sigma_f64(&df_f0).unwrap_or(0.0))
            }
        } else if has_explicit_baseline {
            let base_window = &df_f0[..params.baseline_frames.min(n)];
            let mad_sd = mad_sigma_f64(base_window).unwrap_or(0.0);
            let std_sd = mean_std_f64(base_window).map(|(_, sd)| sd).unwrap_or(0.0);
            mad_sd.max(std_sd)
        } else {
            let mad_sd = mad_sigma_f64(&df_f0).unwrap_or(0.0);
            let std_sd = mean_std_f64(&df_f0).map(|(_, sd)| sd).unwrap_or(0.0);
            if mad_sd > 1e-6 {
                mad_sd
            } else {
                std_sd
            }
        };
        if baseline_sd <= 1e-9 {
            baseline_sd = mad_sigma_f64(&df_f0).unwrap_or(0.0);
        }
        let prom_thresh = (params.min_prominence_sd * baseline_sd).max(1e-4);

        // Detect candidate local maxima
        let mut candidates: Vec<(usize, f64)> = Vec::new();
        if n >= 3 {
            for t in 1..(n - 1) {
                let y = df_f0[t];
                if y > prom_thresh && y >= df_f0[t - 1] && y > df_f0[t + 1] {
                    // Prominence: vertical drop to nearest higher peak or trace end
                    let mut left_min = y;
                    for j in (0..t).rev() {
                        if df_f0[j] < left_min {
                            left_min = df_f0[j];
                        }
                        if df_f0[j] > y {
                            break;
                        }
                    }
                    let mut right_min = y;
                    for &val in &df_f0[(t + 1)..n] {
                        if val < right_min {
                            right_min = val;
                        }
                        if val > y {
                            break;
                        }
                    }
                    let prom = y - left_min.max(right_min);
                    if prom >= prom_thresh {
                        candidates.push((t, y));
                    }
                }
            }
        }

        // Greedy non-maximum suppression by descending amplitude within `min_distance_frames`
        candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        let min_dist = params.min_distance_frames.max(1);
        let mut selected: Vec<(usize, f64)> = Vec::new();
        for (t, amp) in candidates {
            if selected.iter().all(|&(st, _)| st.abs_diff(t) >= min_dist) {
                selected.push((t, amp));
            }
        }
        selected.sort_by_key(|&(t, _)| t);

        let mut peak_frames = Vec::with_capacity(selected.len());
        let mut peak_amplitudes = Vec::with_capacity(selected.len());
        let mut fwhm_sum = NeumaierSum::new();
        for (t, amp) in &selected {
            peak_frames.push(*t);
            peak_amplitudes.push(*amp);
            all_peak_amps.add(*amp);
            total_peaks += 1;

            // Measure FWHM at half local prominence (`local_base + 0.5 * (amp - local_base)`)
            // so slow baseline drift / sustained plateau never causes FWHM to span the whole trace.
            let mut left_min = *amp;
            for j in (0..*t).rev() {
                if df_f0[j] < left_min {
                    left_min = df_f0[j];
                }
                if df_f0[j] > *amp {
                    break;
                }
            }
            let mut right_min = *amp;
            for &val in &df_f0[(*t + 1)..n] {
                if val < right_min {
                    right_min = val;
                }
                if val > *amp {
                    break;
                }
            }
            let local_base = left_min.max(right_min).max(0.0);
            let half = local_base + 0.5 * ((*amp) - local_base).max(0.0);
            let mut left_x = *t as f64;
            for j in (0..*t).rev() {
                if df_f0[j] <= half {
                    let y0 = df_f0[j];
                    let y1 = df_f0[j + 1];
                    let frac = if det_fabs(y1 - y0) > 1e-12 {
                        ((half - y0) / (y1 - y0)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    left_x = (j as f64) + frac;
                    break;
                }
                left_x = j as f64;
            }
            let mut right_x = *t as f64;
            for j in (*t + 1)..n {
                if df_f0[j] <= half {
                    let y0 = df_f0[j - 1];
                    let y1 = df_f0[j];
                    let frac = if det_fabs(y0 - y1) > 1e-12 {
                        ((y0 - half) / (y0 - y1)).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    right_x = ((j - 1) as f64) + frac;
                    break;
                }
                right_x = j as f64;
            }
            fwhm_sum.add((right_x - left_x).max(0.0));
        }
        let mean_fwhm_frames = if !selected.is_empty() {
            fwhm_sum.total() / (selected.len() as f64)
        } else {
            0.0
        };
        let frequency_hz = params.dt_seconds.map(|dt| {
            let duration_s = (n as f64) * dt;
            let hz = (selected.len() as f64) / duration_s;
            freq_sum.add(hz);
            freq_count += 1;
            hz
        });

        let dt_scale = params.dt_seconds.unwrap_or(1.0);
        let mut auc_sum = NeumaierSum::new();
        for win in df_f0.windows(2) {
            auc_sum.add(0.5 * (win[0].max(0.0) + win[1].max(0.0)) * dt_scale);
        }

        results.push(RoiKineticsResult {
            roi_id: trace.roi_id.clone(),
            f0,
            baseline_sd,
            df_f0,
            spike_count: peak_frames.len(),
            peak_frames,
            peak_amplitudes,
            mean_fwhm_frames,
            frequency_hz,
            auc: auc_sum.total(),
        });
    }

    let mean_peak_df_f0 = if total_peaks > 0 {
        all_peak_amps.total() / (total_peaks as f64)
    } else {
        0.0
    };
    let mean_frequency_hz = if freq_count > 0 {
        Some(freq_sum.total() / (freq_count as f64))
    } else {
        None
    };

    Ok(KineticsReport {
        frame_count: max_frames,
        dt_seconds: params.dt_seconds,
        rois: results,
        mean_peak_df_f0,
        mean_frequency_hz,
    })
}

/// Compute a safe, finite pixelwise ratiometric plane (`numerator / max(denominator, denom_floor)`)
/// for FRET donor/acceptor or Fura-2 `340/380 nm` imaging.
pub fn compute_ratiometric_plane(
    numerator: &[f64],
    denominator: &[f64],
    denom_floor: f64,
) -> Vec<f32> {
    let n = numerator.len().min(denominator.len());
    let floor = if denom_floor.is_finite() {
        det_fabs(denom_floor).max(1e-6)
    } else {
        1e-6
    };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let num = numerator[i];
        let den = denominator[i];
        if !num.is_finite() || !den.is_finite() {
            out.push(0.0);
            continue;
        }
        let ratio = num / den.max(floor);
        if ratio.is_finite() {
            out.push(ratio.clamp(-1e6, 1e6) as f32);
        } else {
            out.push(0.0);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::det_exp;

    #[test]
    fn test_calcium_df_f0_detects_three_spikes_fwhm_and_frequency() {
        let n = 100usize;
        let mut trace = vec![200.0_f64; n];
        for (t, v) in trace.iter_mut().enumerate() {
            // Tiny deterministic baseline ripple (~1.0 AU -> 0.005 ΔF/F0)
            *v += if t % 2 == 0 { 0.8 } else { -0.8 };
            for &center in &[25.0_f64, 55.0, 82.0] {
                let dt = (t as f64) - center;
                *v += 300.0 * det_exp(-0.5 * (dt / 2.5) * (dt / 2.5));
            }
        }
        let rep = analyze_df_f0_series(
            &[RoiTraceInput {
                roi_id: "neuron_1".into(),
                values: trace,
            }],
            &KineticsParams {
                baseline_frames: 15,
                dt_seconds: Some(0.1),
                min_prominence_sd: 5.0,
                min_distance_frames: 10,
                ..KineticsParams::default()
            },
        )
        .unwrap();
        assert_eq!(rep.rois.len(), 1);
        let r = &rep.rois[0];
        assert!((r.f0 - 200.0).abs() < 1.0);
        assert_eq!(r.peak_frames, vec![25, 55, 82]);
        assert!((r.peak_amplitudes[0] - 1.5).abs() < 0.05);
        // Gaussian sigma=2.5 -> FWHM ≈ 2.3548 * 2.5 ≈ 5.89 frames
        assert!((r.mean_fwhm_frames - 5.89).abs() < 0.6);
        assert!((r.frequency_hz.unwrap() - 0.3).abs() < 1e-9);
        assert!(r.auc > 1.0);
    }

    #[test]
    fn test_ratiometric_plane_clamps_floor_and_non_finite() {
        let num = [100.0, 200.0, f64::NAN, 50.0];
        let den = [50.0, 0.0, 10.0, 25.0];
        let ratio = compute_ratiometric_plane(&num, &den, 10.0);
        assert_eq!(ratio.len(), 4);
        assert!((ratio[0] - 2.0).abs() < 1e-6);
        assert!((ratio[1] - 20.0).abs() < 1e-5);
        assert_eq!(ratio[2], 0.0);
        assert!((ratio[3] - 2.0).abs() < 1e-6);
    }
}
