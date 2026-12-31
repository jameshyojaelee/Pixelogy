//! 96/384-Well High-Content Screening (HCS) Plate QC & DNA Content Cell-Cycle Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic analytics:
//! - Plate-level Z'-factor (Zhang et al. 1999), SSMD, signal-to-background, QC verdict,
//!   and per-well normalized `% activity`
//! - 64-bin integrated-DAPI histogram DNA content cell-cycle staging (`Sub-G1`, `G1`, `S`,
//!   `G2/M`, `Polyploid`) with detached micronucleus candidate flagging.

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_fabs, det_floor, det_sqrt, mean_std_f64, median_f64, percentile_f64};

/// Experimental role of a well on a 96- or 384-well HCS plate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum WellRole {
    PositiveControl,
    NegativeControl,
    Sample,
}

/// Input readout for a single well.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HcsWellInput {
    pub well_id: String,
    pub row: usize,
    pub col: usize,
    pub role: WellRole,
    pub value: f64,
}

/// Normalized well result returned by `compute_hcs_plate_qc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HcsWellScored {
    pub well_id: String,
    pub row: usize,
    pub col: usize,
    pub role: WellRole,
    pub value: f64,
    pub pct_activity: f64,
    pub z_score_vs_neg: f64,
}

/// Zhang et al. (1999) Z'-factor assay quality tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HcsQcVerdict {
    Excellent,
    Marginal,
    Poor,
}

/// Complete HCS plate QC and normalized well activity report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HcsPlateReport {
    pub well_count: usize,
    pub positive_count: usize,
    pub negative_count: usize,
    pub sample_count: usize,
    pub mean_pos: f64,
    pub sd_pos: f64,
    pub mean_neg: f64,
    pub sd_neg: f64,
    pub z_prime: f64,
    pub ssmd: f64,
    pub signal_to_background: f64,
    pub verdict: HcsQcVerdict,
    pub wells: Vec<HcsWellScored>,
}

/// Compute plate-level Z'-factor, SSMD, S/B, QC verdict, and normalized `% activity` per well.
pub fn compute_hcs_plate_qc(wells: &[HcsWellInput]) -> EngineResult<HcsPlateReport> {
    if wells.is_empty() {
        return Err(EngineError::EmptyData("wells must not be empty".into()));
    }
    let mut pos = Vec::new();
    let mut neg = Vec::new();
    let mut sample_count = 0usize;
    for w in wells {
        if !w.value.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "well '{}' has non-finite value",
                w.well_id
            )));
        }
        match w.role {
            WellRole::PositiveControl => pos.push(w.value),
            WellRole::NegativeControl => neg.push(w.value),
            WellRole::Sample => sample_count += 1,
        }
    }
    if pos.len() < 2 || neg.len() < 2 {
        return Err(EngineError::InvalidInput(
            "HCS plate QC requires >= 2 positive_control and >= 2 negative_control wells".into(),
        ));
    }

    let (mean_pos, sd_pos) = mean_std_f64(&pos).ok_or_else(|| {
        EngineError::NumericalError("failed to compute positive control stats".into())
    })?;
    let (mean_neg, sd_neg) = mean_std_f64(&neg).ok_or_else(|| {
        EngineError::NumericalError("failed to compute negative control stats".into())
    })?;
    let sep = det_fabs(mean_pos - mean_neg);
    if sep <= 1e-12 {
        return Err(EngineError::NumericalError(
            "positive and negative control means are indistinguishable".into(),
        ));
    }

    let z_prime = 1.0 - 3.0 * (sd_pos + sd_neg) / sep;
    let ssmd_denom = det_sqrt(sd_pos * sd_pos + sd_neg * sd_neg).max(1e-12);
    let ssmd = (mean_pos - mean_neg) / ssmd_denom;
    let signal_to_background = if det_fabs(mean_neg) > 1e-12 {
        mean_pos / mean_neg
    } else {
        0.0
    };
    let verdict = if z_prime >= 0.5 {
        HcsQcVerdict::Excellent
    } else if z_prime >= 0.0 {
        HcsQcVerdict::Marginal
    } else {
        HcsQcVerdict::Poor
    };

    let delta = mean_pos - mean_neg;
    let scored: Vec<HcsWellScored> = wells
        .iter()
        .map(|w| HcsWellScored {
            well_id: w.well_id.clone(),
            row: w.row,
            col: w.col,
            role: w.role,
            value: w.value,
            pct_activity: 100.0 * (w.value - mean_neg) / delta,
            z_score_vs_neg: if sd_neg > 1e-12 {
                (w.value - mean_neg) / sd_neg
            } else {
                0.0
            },
        })
        .collect();

    Ok(HcsPlateReport {
        well_count: wells.len(),
        positive_count: pos.len(),
        negative_count: neg.len(),
        sample_count,
        mean_pos,
        sd_pos,
        mean_neg,
        sd_neg,
        z_prime,
        ssmd,
        signal_to_background,
        verdict,
        wells: scored,
    })
}

/// DNA-content cell-cycle phase classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellCyclePhase {
    SubG1,
    G1,
    S,
    G2M,
    Polyploid,
}

/// DNA content cell-cycle distribution and micronucleus screening report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellCycleReport {
    pub total_nuclei: usize,
    pub g1_peak_intensity: f64,
    pub g2m_peak_intensity: f64,
    pub g2_g1_ratio: f64,
    pub hist_edges: Vec<f64>,
    pub hist_counts: Vec<u64>,
    pub sub_g1_count: usize,
    pub g1_count: usize,
    pub s_count: usize,
    pub g2_m_count: usize,
    pub polyploid_count: usize,
    pub sub_g1_pct: f64,
    pub g1_pct: f64,
    pub s_pct: f64,
    pub g2_m_pct: f64,
    pub polyploid_pct: f64,
    pub phases: Vec<CellCyclePhase>,
    pub median_area_px: f64,
    pub micronucleus_candidates: Vec<usize>,
    pub micronucleus_count: usize,
}

/// Classify nuclear integrated DAPI intensities into DNA-content cell-cycle phases
/// (`Sub-G1`, `G1`, `S`, `G2/M`, `Polyploid`) and flag small detached micronucleus candidates.
pub fn analyze_dna_cell_cycle(
    integrated_dapi: &[f64],
    areas_px: &[f64],
) -> EngineResult<CellCycleReport> {
    if integrated_dapi.is_empty() {
        return Err(EngineError::EmptyData(
            "integrated_dapi must not be empty".into(),
        ));
    }
    if integrated_dapi.len() != areas_px.len() {
        return Err(EngineError::DimensionMismatch {
            expected: integrated_dapi.len().to_string(),
            actual: areas_px.len().to_string(),
        });
    }
    if integrated_dapi.iter().any(|v| !v.is_finite() || *v < 0.0)
        || areas_px.iter().any(|v| !v.is_finite() || *v < 0.0)
    {
        return Err(EngineError::InvalidInput(
            "integrated_dapi and areas_px must be finite and >= 0".into(),
        ));
    }

    const BINS: usize = 64;
    let n = integrated_dapi.len();
    let max_raw = integrated_dapi
        .iter()
        .copied()
        .fold(0.0_f64, |acc, v| acc.max(v));
    if max_raw <= 0.0 {
        return Err(EngineError::InvalidInput(
            "integrated_dapi must contain positive intensities".into(),
        ));
    }
    let p98 = percentile_f64(integrated_dapi, 98.0).unwrap_or(max_raw);
    let hist_max = if p98 > 0.0 {
        (p98 * 1.15).min(max_raw)
    } else {
        max_raw
    }
    .max(1e-6);
    let bin_w = hist_max / (BINS as f64);

    let mut hist_edges = Vec::with_capacity(BINS + 1);
    for b in 0..=BINS {
        hist_edges.push((b as f64) * bin_w);
    }
    let mut hist_counts = vec![0u64; BINS];
    for &v in integrated_dapi {
        let idx = if v >= hist_max {
            BINS - 1
        } else {
            (det_floor(v / bin_w) as usize).min(BINS - 1)
        };
        hist_counts[idx] += 1;
    }

    // Light binomial smoothing [0.25, 0.5, 0.25] x2 for robust G1 / G2 mode detection
    // (zero-padded outside [0..BINS) so piled-up right-tail bins at BINS-1 are not artificially
    // amplified 1.67x relative to interior modes).
    let mut smooth: Vec<f64> = hist_counts.iter().map(|&c| c as f64).collect();
    for _ in 0..2 {
        let prev = smooth.clone();
        for i in 0..BINS {
            let l = if i > 0 { prev[i - 1] } else { 0.0 };
            let r = if i + 1 < BINS { prev[i + 1] } else { 0.0 };
            smooth[i] = 0.25 * l + 0.5 * prev[i] + 0.25 * r;
        }
    }

    // Find global mode across all 0..BINS, then check whether global_bin already has a valid ~2x
    // upper G2/M harmonic peak. Only consider reassigning G1 to a lower-harmonic ~0.5x peak (for
    // genuinely G2-arrested plates) when NO upper 2x peak exists AND the lower peak has plausible
    // 2x modal ratio + substantial integrated nuclear mass (never hijacked by a minor apoptotic
    // Sub-G1 peak on height alone).
    let mut global_bin = 0usize;
    let mut global_val = -1.0_f64;
    for (b, &v) in smooth.iter().enumerate() {
        if v > global_val {
            global_val = v;
            global_bin = b;
        }
    }

    let median_area_prelim = median_f64(areas_px).unwrap_or(0.0);
    let mn_thresh_prelim = 0.25 * median_area_prelim;

    let global_intensity = ((global_bin as f64) + 0.5) * bin_w;
    let count_around = |center: f64| -> usize {
        let lo_v = 0.80 * center;
        let hi_v = 1.20 * center;
        integrated_dapi
            .iter()
            .filter(|&&v| v >= lo_v && v <= hi_v)
            .count()
    };
    let non_mn_count_around = |center: f64| -> usize {
        let lo_v = 0.80 * center;
        let hi_v = 1.20 * center;
        integrated_dapi
            .iter()
            .zip(areas_px.iter())
            .filter(|(&v, &a)| {
                v >= lo_v && v <= hi_v && (mn_thresh_prelim <= 0.0 || a >= mn_thresh_prelim)
            })
            .count()
    };
    let local_cv_around = |center: f64| -> f64 {
        let lo_v = 0.80 * center;
        let hi_v = 1.20 * center;
        let vals: Vec<f64> = integrated_dapi
            .iter()
            .zip(areas_px.iter())
            .filter(|(&v, &a)| {
                v >= lo_v && v <= hi_v && (mn_thresh_prelim <= 0.0 || a >= mn_thresh_prelim)
            })
            .map(|(&v, _)| v)
            .collect();
        if vals.len() < 2 {
            return 0.0;
        }
        let (m, sd) = mean_std_f64(&vals).unwrap_or((0.0, 0.0));
        if m > 1e-12 {
            sd / m
        } else {
            1.0
        }
    };
    let global_mass = count_around(global_intensity);
    let global_cv = local_cv_around(global_intensity);

    // Check whether an upper ~2x harmonic peak exists above global_bin
    let mut has_upper_2x_peak = false;
    let mut upper_2x_modal_ratio = 0.0_f64;
    if global_intensity > 0.0 {
        let lo_u = det_floor((1.65 * global_intensity) / bin_w) as usize;
        let hi_u = (det_floor((2.35 * global_intensity) / bin_w) as usize).min(BINS - 1);
        if lo_u < BINS && lo_u > global_bin + 1 {
            let mut upper_best_val = 0.0_f64;
            let mut upper_best_bin = None;
            for (b, &v) in smooth.iter().enumerate().take(hi_u + 1).skip(lo_u) {
                if v > upper_best_val {
                    upper_best_val = v;
                    upper_best_bin = Some(b);
                }
            }
            if let Some(ub) = upper_best_bin {
                let upper_intensity = ((ub as f64) + 0.5) * bin_w;
                let upper_mass = count_around(upper_intensity);
                if upper_best_val >= 0.08 * global_val && upper_mass * 20 >= global_mass.max(1) {
                    has_upper_2x_peak = true;
                    upper_2x_modal_ratio = upper_intensity / global_intensity;
                }
            }
        }
    }

    let mut g1_bin = global_bin;
    if global_bin >= 4 && global_val > 0.0 {
        let lo_h = (det_floor(0.44 * (global_bin as f64)) as usize).max(1);
        let hi_h = (crate::math::det_ceil(0.56 * (global_bin as f64)) as usize).min(global_bin - 2);
        let min_lower_val = if has_upper_2x_peak {
            0.08 * global_val
        } else {
            0.12 * global_val
        };
        let mut best_lower_bin = None;
        let mut best_lower_val = 0.0_f64;
        for b in lo_h..=hi_h {
            let v = smooth[b];
            let left_ok = v >= smooth[b - 1];
            let right_ok = b + 1 >= BINS || v >= smooth[b + 1];
            if left_ok && right_ok && v >= min_lower_val && v > best_lower_val {
                let cand_intensity = ((b as f64) + 0.5) * bin_w;
                let modal_ratio = global_intensity / cand_intensity.max(1e-12);
                if !(1.80..=2.22).contains(&modal_ratio) {
                    continue;
                }
                let cand_mass = non_mn_count_around(cand_intensity);
                let cand_cv = local_cv_around(cand_intensity);
                let s_lo = 1.22 * cand_intensity;
                let s_hi = 1.65 * cand_intensity;
                let s_bridge = integrated_dapi
                    .iter()
                    .filter(|&&val| val > s_lo && val < s_hi)
                    .count();

                let accept = if has_upper_2x_peak {
                    // 3-rung 1 : 2 : 4 ploidy ladder (e.g. endoreduplication / Aurora-B arrest:
                    // 2N @ 1000, dominant 4N @ 2000, 8N @ 4000): require crisp ~2x upper harmonic,
                    // >= 15% intact (non-micronucleus) diploid mass relative to 4N mode, and tight
                    // diploid peak CV so minor Sub-G1/micronucleus debris never shifts G1.
                    (1.80..=2.22).contains(&upper_2x_modal_ratio)
                        && cand_mass * 20 >= global_mass * 3
                        && (cand_cv <= 0.022 || cand_cv <= 1.35 * global_cv)
                } else {
                    // 2-rung G2/M mitotic arrest (e.g. nocodazole/taxol: 15-40% 2N G1, 60-85% 4N G2/M):
                    // accept when intact lower mode has >= 30% mass of 4N mode OR has >= 10% mass
                    // with crisp diploid peak sharpness / S-phase bridge (distinguishing true 2N G1
                    // from broad heterogeneous apoptotic Sub-G1 DNA fragmentation).
                    cand_mass * 10 >= global_mass * 3
                        || (cand_mass * 10 >= global_mass
                            && (cand_cv <= 0.022
                                || cand_cv <= 1.45 * global_cv
                                || s_bridge * 40 >= n))
                };

                if accept {
                    best_lower_val = v;
                    best_lower_bin = Some(b);
                }
            }
        }
        if let Some(lb) = best_lower_bin {
            g1_bin = lb;
        }
    }
    let g1_val = smooth[g1_bin];
    let g1_peak_intensity = ((g1_bin as f64) + 0.5) * bin_w;

    // Find G2/M peak near ~2x G1 in [1.65 * G1, 2.35 * G1] (only when within histogram range)
    let lo_g2_raw = det_floor((1.65 * g1_peak_intensity) / bin_w) as usize;
    let hi_g2_raw = det_floor((2.35 * g1_peak_intensity) / bin_w) as usize;
    let mut g2_bin = None;
    let mut g2_val = 0.0_f64;
    if lo_g2_raw < BINS && lo_g2_raw > g1_bin {
        let hi_g2 = hi_g2_raw.min(BINS - 1);
        for (b, &v) in smooth.iter().enumerate().take(hi_g2 + 1).skip(lo_g2_raw) {
            if v > g2_val {
                g2_val = v;
                g2_bin = Some(b);
            }
        }
    }
    let g2m_peak_intensity = match g2_bin {
        Some(b) if g2_val >= 0.05 * g1_val.max(1.0) => ((b as f64) + 0.5) * bin_w,
        _ => 2.0 * g1_peak_intensity,
    };
    let g2_g1_ratio = if g1_peak_intensity > 1e-12 {
        g2m_peak_intensity / g1_peak_intensity
    } else {
        2.0
    };

    // Estimate G1 half-width from left side of G1 peak (uncontaminated by S-phase)
    let half_g1 = 0.5 * smooth[g1_bin];
    let mut left_b = g1_bin;
    while left_b > 0 && smooth[left_b] > half_g1 {
        left_b -= 1;
    }
    let fwhm_half = ((g1_bin - left_b).max(1) as f64) * bin_w;
    let sigma_g1 = (fwhm_half / 1.1774).clamp(0.08 * g1_peak_intensity, 0.22 * g1_peak_intensity);

    let sub_g1_cut = (g1_peak_intensity - 2.5 * sigma_g1).max(0.55 * g1_peak_intensity);
    let g1_hi_cut = (g1_peak_intensity + 2.0 * sigma_g1)
        .min(0.5 * (g1_peak_intensity + g2m_peak_intensity) - 0.1 * g1_peak_intensity);
    let g2_lo_cut = (g2m_peak_intensity - 2.2 * sigma_g1).max(g1_hi_cut + 0.15 * g1_peak_intensity);
    let g2_hi_cut = (g2m_peak_intensity + 2.5 * sigma_g1).max(2.45 * g1_peak_intensity);

    let mut phases = Vec::with_capacity(n);
    let mut sub_g1_count = 0usize;
    let mut g1_count = 0usize;
    let mut s_count = 0usize;
    let mut g2_m_count = 0usize;
    let mut polyploid_count = 0usize;

    for &v in integrated_dapi {
        let ph = if v < sub_g1_cut {
            sub_g1_count += 1;
            CellCyclePhase::SubG1
        } else if v <= g1_hi_cut {
            g1_count += 1;
            CellCyclePhase::G1
        } else if v < g2_lo_cut {
            s_count += 1;
            CellCyclePhase::S
        } else if v <= g2_hi_cut {
            g2_m_count += 1;
            CellCyclePhase::G2M
        } else {
            polyploid_count += 1;
            CellCyclePhase::Polyploid
        };
        phases.push(ph);
    }

    let median_area_px = median_f64(areas_px).unwrap_or(0.0);
    let mn_thresh = 0.25 * median_area_px;
    let micronucleus_candidates: Vec<usize> = areas_px
        .iter()
        .enumerate()
        .filter_map(|(i, &a)| {
            if a > 0.0 && a < mn_thresh {
                Some(i)
            } else {
                None
            }
        })
        .collect();
    let micronucleus_count = micronucleus_candidates.len();
    let nf = n as f64;

    Ok(CellCycleReport {
        total_nuclei: n,
        g1_peak_intensity,
        g2m_peak_intensity,
        g2_g1_ratio,
        hist_edges,
        hist_counts,
        sub_g1_count,
        g1_count,
        s_count,
        g2_m_count,
        polyploid_count,
        sub_g1_pct: 100.0 * (sub_g1_count as f64) / nf,
        g1_pct: 100.0 * (g1_count as f64) / nf,
        s_pct: 100.0 * (s_count as f64) / nf,
        g2_m_pct: 100.0 * (g2_m_count as f64) / nf,
        polyploid_pct: 100.0 * (polyploid_count as f64) / nf,
        phases,
        median_area_px,
        micronucleus_candidates,
        micronucleus_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hcs_plate_qc_z_prime_ssmd_and_activity() {
        let mut wells = Vec::new();
        for i in 0..8 {
            wells.push(HcsWellInput {
                well_id: format!("A{}", i + 1),
                row: 0,
                col: i,
                role: WellRole::PositiveControl,
                value: 100.0 + (i as f64 - 3.5) * 1.5,
            });
            wells.push(HcsWellInput {
                well_id: format!("H{}", i + 1),
                row: 7,
                col: i,
                role: WellRole::NegativeControl,
                value: 10.0 + (i as f64 - 3.5) * 0.8,
            });
        }
        wells.push(HcsWellInput {
            well_id: "D5".into(),
            row: 3,
            col: 4,
            role: WellRole::Sample,
            value: 55.0,
        });

        let rep = compute_hcs_plate_qc(&wells).unwrap();
        assert_eq!(rep.verdict, HcsQcVerdict::Excellent);
        assert!(
            rep.z_prime > 0.75,
            "expected Z' > 0.75, got {}",
            rep.z_prime
        );
        assert!(rep.ssmd > 15.0);
        assert!((rep.signal_to_background - 10.0).abs() < 1e-6);
        let d5 = rep.wells.iter().find(|w| w.well_id == "D5").unwrap();
        assert!((d5.pct_activity - 50.0).abs() < 1e-6);
    }

    #[test]
    fn test_dna_cell_cycle_bimodal_g1_g2m_and_micronuclei() {
        let mut dapi = Vec::new();
        let mut areas = Vec::new();
        // 10 Sub-G1 (and 5 micronuclei with small area)
        for i in 0..10 {
            dapi.push(400.0 + (i as f64) * 10.0);
            areas.push(if i < 5 { 18.0 } else { 95.0 });
        }
        // 100 G1 around 1000
        for i in 0..100 {
            let off = ((i % 11) as f64 - 5.0) * 14.0;
            dapi.push(1000.0 + off);
            areas.push(120.0);
        }
        // 30 S-phase between 1350 and 1650
        for i in 0..30 {
            dapi.push(1350.0 + (i as f64) * 10.0);
            areas.push(150.0);
        }
        // 50 G2/M around 2000
        for i in 0..50 {
            let off = ((i % 11) as f64 - 5.0) * 18.0;
            dapi.push(2000.0 + off);
            areas.push(190.0);
        }
        // 10 Polyploid around 3200
        for i in 0..10 {
            dapi.push(3100.0 + (i as f64) * 20.0);
            areas.push(260.0);
        }

        let rep = analyze_dna_cell_cycle(&dapi, &areas).unwrap();
        assert_eq!(rep.total_nuclei, 200);
        assert!((rep.g1_peak_intensity - 1000.0).abs() < 80.0);
        assert!((rep.g2m_peak_intensity - 2000.0).abs() < 120.0);
        assert!((rep.g2_g1_ratio - 2.0).abs() < 0.2);
        assert_eq!(rep.sub_g1_count, 10);
        assert!(rep.g1_count >= 95);
        assert!(rep.s_count >= 25);
        assert!(rep.g2_m_count >= 45);
        assert_eq!(rep.polyploid_count, 10);
        assert_eq!(rep.micronucleus_count, 5);
    }

    #[test]
    fn test_dna_cell_cycle_sparse_zero_heavy_input_does_not_collapse_bins() {
        let mut dapi = vec![0.0_f64; 99];
        dapi.push(1000.0);
        let areas = vec![100.0_f64; 100];
        let rep = analyze_dna_cell_cycle(&dapi, &areas).unwrap();
        assert!((rep.hist_edges[64] - 1000.0).abs() < 1e-6);
        assert_eq!(rep.total_nuclei, 100);
    }

    #[test]
    fn test_dna_cell_cycle_apoptotic_subg1_vs_g1() {
        // 25 apoptotic nuclei around 500 + 100 G1 nuclei around 1000:
        // must keep G1 at ~1000 and place the 25 apoptotic nuclei in sub-G1.
        let mut dapi = Vec::with_capacity(125);
        for i in 0..25 {
            dapi.push(480.0 + ((i % 5) as f64) * 10.0);
        }
        for i in 0..100 {
            dapi.push(980.0 + ((i % 5) as f64) * 10.0);
        }
        let areas = vec![100.0_f64; dapi.len()];
        let rep = analyze_dna_cell_cycle(&dapi, &areas).unwrap();
        assert!(
            (rep.g1_peak_intensity - 1000.0).abs() < 80.0,
            "G1 peak should remain near 1000, got {}",
            rep.g1_peak_intensity
        );
        assert_eq!(
            rep.sub_g1_count, 25,
            "25 apoptotic nuclei at 500 must be classified as sub-G1, got {}",
            rep.sub_g1_count
        );
        assert_eq!(
            rep.g1_count, 100,
            "100 G1 nuclei at 1000 must remain in G1, got {}",
            rep.g1_count
        );
    }
}
