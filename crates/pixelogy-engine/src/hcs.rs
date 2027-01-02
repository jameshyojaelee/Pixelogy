//! 96/384-Well High-Content Screening (HCS) Plate QC, DNA Content Cell-Cycle, and
//! Cell Painting Morphological Profiling & Phenotypic Screening Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm` + `ChaCha8Rng` + `BTreeMap` deterministic
//! analytics (0-bit drift native <-> `wasm32-unknown-unknown`):
//! - Plate-level Z'-factor (Zhang et al. 1999), SSMD, signal-to-background, QC verdict,
//!   and per-well normalized `% activity`
//! - 64-bin integrated-DAPI histogram DNA content cell-cycle staging (`Sub-G1`, `G1`, `S`,
//!   `G2/M`, `Polyploid`) with detached micronucleus candidate flagging
//! - Multi-compartment Cell Painting single-cell to per-well consensus aggregation
//!   (`aggregate_well_profiles`) with cell-count viability & low-cell-count QC flagging
//! - Plate-level robust MAD standardization against DMSO controls, zero-variance pruning, and
//!   regularized ZCA Whitening / Sphering (`normalize_and_sphere_plates`) via deterministic
//!   pure-Rust Jacobi symmetric eigendecomposition
//! - Replicate reproducibility hit calling via JUMP-CP `mAP` (`compute_perturbation_map`) with
//!   `ChaCha8Rng` permutation p-values and Benjamini-Hochberg FDR q-values
//! - Toxicity vs. on-target phenotype separation and 4-parameter log-logistic Hill `EC50`/`IC50`
//!   curve fitting (`compute_morphological_dose_response`) with direct `SigCurveTable` export
//! - Local phenotypic similarity & opposite-direction reversal lookup (`search_morphological_atlas`).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cellbio::{SigCurveColumn, SigCurveTable};
use crate::error::{EngineError, EngineResult};
use crate::math::{
    benjamini_hochberg_fdr, det_exp, det_fabs, det_floor, det_ln, det_sqrt, deterministic_rng,
    mad_sigma_f64, mean_std_f64, median_f64, next_u64_below, percentile_f64, solve_linear_system,
    trimmed_mean_f64, NeumaierSum,
};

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

// ===========================================================================
// Cell Painting Morphological Profiling & Phenotypic Screening Engine
// ===========================================================================

/// Subcellular or representation compartment for multi-compartment Cell Painting features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellCompartment {
    Nucleus,
    Cytoplasm,
    Ring,
    WholeCell,
    DeepEmbedding,
}

impl CellCompartment {
    fn prefix(self) -> &'static str {
        match self {
            Self::Nucleus => "nucleus",
            Self::Cytoplasm => "cytoplasm",
            Self::Ring => "ring",
            Self::WholeCell => "whole_cell",
            Self::DeepEmbedding => "deep_embedding",
        }
    }
}

/// Consensus aggregation strategy for collapsing single-cell features into per-well profiles.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProfileAggregationMethod {
    /// Per-feature median across cells in a well (Cell Painting / pycytominer standard).
    #[default]
    Median,
    /// Per-feature arithmetic mean across cells in a well.
    Mean,
    /// Symmetric trimmed mean dropping `trim_fraction` in `[0.0, 0.49]` from each tail.
    TrimmedMean { trim_fraction: f64 },
}

/// Single-cell multi-compartment feature observation (morphology, intensity, texture,
/// radial distribution, or deep DINOv2/OpenPhenom embedding).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleCellFeatures {
    pub plate_id: String,
    pub well_id: String,
    pub perturbation_id: String,
    pub role: WellRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose: Option<f64>,
    pub compartments: BTreeMap<CellCompartment, Vec<f64>>,
}

/// Configuration for `aggregate_well_profiles`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellAggregationConfig {
    pub method: ProfileAggregationMethod,
    /// Wells with `cell_count < min_cell_count` are flagged with `low_cell_count_flag = true`.
    pub min_cell_count: usize,
    /// Wells with `viability_ratio < min_viability_ratio` are flagged with `low_viability_flag = true`.
    pub min_viability_ratio: f64,
    /// Optional explicit feature names aligned to the deterministic `CellCompartment` concatenation order.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_names: Option<Vec<String>>,
    /// If `true`, ignore individual non-finite feature values per cell as long as >= 1 cell is finite
    /// for that feature in the well; if `false` (default), fail fast on any non-finite value.
    pub allow_non_finite_features: bool,
}

impl Default for WellAggregationConfig {
    fn default() -> Self {
        Self {
            method: ProfileAggregationMethod::Median,
            min_cell_count: 20,
            min_viability_ratio: 0.50,
            feature_names: None,
            allow_non_finite_features: false,
        }
    }
}

/// Consensus per-well morphological profile with cell-count viability and QC flags.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellProfile {
    pub plate_id: String,
    pub well_id: String,
    pub perturbation_id: String,
    pub role: WellRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose: Option<f64>,
    pub cell_count: usize,
    /// `cell_count / plate_dmso_median_cell_count` (`1.0` if no negative controls exist on the plate).
    pub viability_ratio: f64,
    pub low_cell_count_flag: bool,
    pub low_viability_flag: bool,
    pub features: Vec<f64>,
}

/// Aggregated multi-plate Cell Painting consensus report returned by `aggregate_well_profiles`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellAggregationReport {
    pub aggregation: ProfileAggregationMethod,
    pub total_cells: usize,
    pub total_wells: usize,
    pub flagged_low_cell_count_wells: usize,
    pub flagged_low_viability_wells: usize,
    pub feature_dim: usize,
    pub feature_names: Vec<String>,
    /// Inclusive-exclusive `[start, end)` feature index span for each present compartment.
    pub compartment_ranges: BTreeMap<CellCompartment, (usize, usize)>,
    pub plate_dmso_median_cell_count: BTreeMap<String, f64>,
    pub wells: Vec<WellProfile>,
}

fn opt_dose_eq(a: Option<f64>, b: Option<f64>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(x), Some(y)) => det_fabs(x - y) <= 1e-12 * det_fabs(x).max(det_fabs(y)).max(1.0),
        _ => false,
    }
}

/// Aggregate per-cell multi-compartment Cell Painting feature vectors (nucleus/cytoplasm/ring
/// morphology, intensity, texture, radial distribution, or deep DINOv2/OpenPhenom embeddings)
/// into deterministic per-well consensus profiles with plate-relative cell-count viability
/// tracking and low-cell-count QC flagging.
pub fn aggregate_well_profiles(
    cells: &[SingleCellFeatures],
    config: &WellAggregationConfig,
) -> EngineResult<WellAggregationReport> {
    if cells.is_empty() {
        return Err(EngineError::EmptyData("cells must not be empty".into()));
    }
    if !config.min_viability_ratio.is_finite() || config.min_viability_ratio < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_viability_ratio must be finite and >= 0".into(),
        ));
    }
    if let ProfileAggregationMethod::TrimmedMean { trim_fraction } = config.method {
        if !trim_fraction.is_finite() || !(0.0..0.5).contains(&trim_fraction) {
            return Err(EngineError::InvalidInput(
                "trim_fraction must be finite and in [0.0, 0.5)".into(),
            ));
        }
    }

    // Establish deterministic compartment schema from the first cell
    let first = &cells[0];
    if first.compartments.is_empty() {
        return Err(EngineError::InvalidInput(
            "cells must contain at least one feature compartment".into(),
        ));
    }
    let mut schema: Vec<(CellCompartment, usize)> = Vec::with_capacity(first.compartments.len());
    let mut compartment_ranges: BTreeMap<CellCompartment, (usize, usize)> = BTreeMap::new();
    let mut offset = 0usize;
    for (&comp, vals) in &first.compartments {
        if vals.is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "compartment '{}' must not be empty",
                comp.prefix()
            )));
        }
        schema.push((comp, vals.len()));
        compartment_ranges.insert(comp, (offset, offset + vals.len()));
        offset += vals.len();
    }
    let feature_dim = offset;

    let feature_names = if let Some(names) = &config.feature_names {
        if names.len() != feature_dim {
            return Err(EngineError::DimensionMismatch {
                expected: feature_dim.to_string(),
                actual: names.len().to_string(),
            });
        }
        names.clone()
    } else {
        let mut generated = Vec::with_capacity(feature_dim);
        for &(comp, len) in &schema {
            for j in 0..len {
                generated.push(format!("{}_{}", comp.prefix(), j));
            }
        }
        generated
    };

    // Validate every cell against the schema and group deterministically by (plate_id, well_id)
    let mut grouped: BTreeMap<(String, String), Vec<&SingleCellFeatures>> = BTreeMap::new();
    for (idx, cell) in cells.iter().enumerate() {
        if cell.plate_id.is_empty() || cell.well_id.is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "cell {idx} has empty plate_id or well_id"
            )));
        }
        if let Some(d) = cell.dose {
            if !d.is_finite() || d < 0.0 {
                return Err(EngineError::InvalidInput(format!(
                    "cell {idx} in well '{}:{}' has invalid dose {d}",
                    cell.plate_id, cell.well_id
                )));
            }
        }
        if cell.compartments.len() != schema.len() {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{} compartments", schema.len()),
                actual: format!("{} compartments", cell.compartments.len()),
            });
        }
        for &(comp, expected_len) in &schema {
            let Some(vals) = cell.compartments.get(&comp) else {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("compartment '{}'", comp.prefix()),
                    actual: "missing compartment".into(),
                });
            };
            if vals.len() != expected_len {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{} features in {}", expected_len, comp.prefix()),
                    actual: format!("{} features in {}", vals.len(), comp.prefix()),
                });
            }
            if !config.allow_non_finite_features && vals.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::InvalidInput(format!(
                    "cell {idx} in well '{}:{}' contains non-finite feature value in {}",
                    cell.plate_id,
                    cell.well_id,
                    comp.prefix()
                )));
            }
        }
        grouped
            .entry((cell.plate_id.clone(), cell.well_id.clone()))
            .or_default()
            .push(cell);
    }

    // First pass: validate per-well metadata consistency and gather DMSO cell counts per plate
    let mut plate_dmso_counts: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for ((plate_id, well_id), well_cells) in &grouped {
        let ref_cell = well_cells[0];
        for c in well_cells.iter().skip(1) {
            if c.perturbation_id != ref_cell.perturbation_id
                || c.role != ref_cell.role
                || !opt_dose_eq(c.dose, ref_cell.dose)
            {
                return Err(EngineError::InvalidInput(format!(
                    "inconsistent metadata within well '{plate_id}:{well_id}'"
                )));
            }
        }
        if ref_cell.role == WellRole::NegativeControl {
            plate_dmso_counts
                .entry(plate_id.clone())
                .or_default()
                .push(well_cells.len() as f64);
        }
    }

    let mut plate_dmso_median_cell_count: BTreeMap<String, f64> = BTreeMap::new();
    for (plate_id, counts) in &plate_dmso_counts {
        if let Some(med) = median_f64(counts) {
            plate_dmso_median_cell_count.insert(plate_id.clone(), med);
        }
    }

    // Second pass: aggregate per-well consensus profiles
    let mut wells = Vec::with_capacity(grouped.len());
    let mut flagged_low_cell_count_wells = 0usize;
    let mut flagged_low_viability_wells = 0usize;
    let mut col_buf: Vec<f64> = Vec::new();

    for ((plate_id, well_id), well_cells) in &grouped {
        let ref_cell = well_cells[0];
        let cell_count = well_cells.len();
        let mut consensus = Vec::with_capacity(feature_dim);

        for &(comp, len) in &schema {
            for j in 0..len {
                col_buf.clear();
                col_buf.reserve(cell_count);
                for c in well_cells {
                    let val = c.compartments[&comp][j];
                    if val.is_finite() {
                        col_buf.push(val);
                    }
                }
                if col_buf.is_empty() {
                    return Err(EngineError::NumericalError(format!(
                        "well '{plate_id}:{well_id}' has no finite observations for {}_{j}",
                        comp.prefix()
                    )));
                }
                let agg_val = match config.method {
                    ProfileAggregationMethod::Median => median_f64(&col_buf),
                    ProfileAggregationMethod::Mean => mean_std_f64(&col_buf).map(|(m, _)| m),
                    ProfileAggregationMethod::TrimmedMean { trim_fraction } => {
                        trimmed_mean_f64(&col_buf, trim_fraction)
                    }
                }
                .ok_or_else(|| {
                    EngineError::NumericalError(format!(
                        "failed to aggregate feature {}_{j} for well '{plate_id}:{well_id}'",
                        comp.prefix()
                    ))
                })?;
                consensus.push(agg_val);
            }
        }

        let viability_ratio = match plate_dmso_median_cell_count.get(plate_id) {
            Some(&dmso_med) if dmso_med > 0.0 => (cell_count as f64) / dmso_med,
            _ => 1.0,
        };
        let low_cell_count_flag = cell_count < config.min_cell_count;
        let low_viability_flag = viability_ratio < config.min_viability_ratio;
        if low_cell_count_flag {
            flagged_low_cell_count_wells += 1;
        }
        if low_viability_flag {
            flagged_low_viability_wells += 1;
        }

        wells.push(WellProfile {
            plate_id: plate_id.clone(),
            well_id: well_id.clone(),
            perturbation_id: ref_cell.perturbation_id.clone(),
            role: ref_cell.role,
            dose: ref_cell.dose,
            cell_count,
            viability_ratio,
            low_cell_count_flag,
            low_viability_flag,
            features: consensus,
        });
    }

    Ok(WellAggregationReport {
        aggregation: config.method,
        total_cells: cells.len(),
        total_wells: wells.len(),
        flagged_low_cell_count_wells,
        flagged_low_viability_wells,
        feature_dim,
        feature_names,
        compartment_ranges,
        plate_dmso_median_cell_count,
        wells,
    })
}

// ---------------------------------------------------------------------------
// Deterministic Pure-Rust Jacobi Symmetric Eigendecomposition (libm-only)
// ---------------------------------------------------------------------------

/// Deterministic cyclic Jacobi symmetric eigendecomposition `A = U diag(lambda) U^T`
/// using Rutishauser Givens rotations (`libm::sqrt` only, 0-bit drift native <-> WASM).
/// Returns `(eigenvalues_desc, eigenvectors_row_major_d_by_d, sweeps_used, final_max_off_diag)`.
/// Column `k` of `U` (entries `u[row * d + k]`) is the unit eigenvector for `eigenvalues[k]`.
fn jacobi_symmetric_eigen(
    sym_matrix: &[f64],
    d: usize,
    max_sweeps: usize,
) -> EngineResult<(Vec<f64>, Vec<f64>, usize, f64)> {
    if d == 0 || sym_matrix.len() != d * d {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{}", d, d),
            actual: sym_matrix.len().to_string(),
        });
    }
    if sym_matrix.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "symmetric matrix contains non-finite values".into(),
        ));
    }
    if d == 1 {
        return Ok((vec![sym_matrix[0]], vec![1.0], 0, 0.0));
    }

    // Symmetrize explicitly and compute Frobenius scale for relative tolerance
    let mut a = vec![0.0_f64; d * d];
    let mut frob_sq = NeumaierSum::new();
    for i in 0..d {
        a[i * d + i] = sym_matrix[i * d + i];
        frob_sq.add(a[i * d + i] * a[i * d + i]);
        for j in (i + 1)..d {
            let avg = 0.5 * (sym_matrix[i * d + j] + sym_matrix[j * d + i]);
            a[i * d + j] = avg;
            a[j * d + i] = avg;
            frob_sq.add(2.0 * avg * avg);
        }
    }
    let scale = det_sqrt(frob_sq.total().max(0.0)).max(1.0);
    let tol = 1e-13 * scale;

    // Eigenvector matrix V initialized to identity
    let mut v = vec![0.0_f64; d * d];
    for i in 0..d {
        v[i * d + i] = 1.0;
    }

    let mut sweeps_used = 0usize;
    let mut last_max_off = 0.0_f64;
    let sweeps_cap = max_sweeps.max(1);

    for sweep in 0..sweeps_cap {
        let mut max_off = 0.0_f64;
        for p in 0..d {
            for q in (p + 1)..d {
                let apq = a[p * d + q];
                let abs_apq = det_fabs(apq);
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq <= 1e-15 * scale {
                    continue;
                }
                let app = a[p * d + p];
                let aqq = a[q * d + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + det_sqrt(1.0 + tau * tau))
                } else {
                    -1.0 / (-tau + det_sqrt(1.0 + tau * tau))
                };
                let c = 1.0 / det_sqrt(1.0 + t * t);
                let s = t * c;

                a[p * d + p] = app - t * apq;
                a[q * d + q] = aqq + t * apq;
                a[p * d + q] = 0.0;
                a[q * d + p] = 0.0;

                for k in 0..d {
                    if k != p && k != q {
                        let akp = a[k * d + p];
                        let akq = a[k * d + q];
                        let new_kp = c * akp - s * akq;
                        let new_kq = s * akp + c * akq;
                        a[k * d + p] = new_kp;
                        a[p * d + k] = new_kp;
                        a[k * d + q] = new_kq;
                        a[q * d + k] = new_kq;
                    }
                }
                for k in 0..d {
                    let vkp = v[k * d + p];
                    let vkq = v[k * d + q];
                    v[k * d + p] = c * vkp - s * vkq;
                    v[k * d + q] = s * vkp + c * vkq;
                }
            }
        }
        sweeps_used = sweep + 1;
        last_max_off = max_off;
        if max_off <= tol {
            break;
        }
    }

    // Sort eigenvalues descending with deterministic tie-breaking by column index
    let mut order: Vec<(f64, usize)> = (0..d).map(|i| (a[i * d + i], i)).collect();
    order.sort_by(|x, y| y.0.total_cmp(&x.0).then_with(|| x.1.cmp(&y.1)));

    let mut eigenvalues = Vec::with_capacity(d);
    let mut u = vec![0.0_f64; d * d];
    for (new_col, &(ev, old_col)) in order.iter().enumerate() {
        eigenvalues.push(ev);
        // Canonicalize eigenvector sign: largest-magnitude entry is positive
        let mut max_abs = -1.0_f64;
        let mut sign = 1.0_f64;
        for row in 0..d {
            let val = v[row * d + old_col];
            let av = det_fabs(val);
            if av > max_abs {
                max_abs = av;
                sign = if val < 0.0 { -1.0 } else { 1.0 };
            }
        }
        for row in 0..d {
            u[row * d + new_col] = sign * v[row * d + old_col];
        }
    }

    Ok((eigenvalues, u, sweeps_used, last_max_off))
}

/// Compute sample mean vector and symmetric sample covariance matrix `Sigma` (`d x d`)
/// over `rows` (each of length `d`) using Neumaier compensated summation.
fn compute_mean_and_covariance(rows: &[&[f64]], d: usize) -> (Vec<f64>, Vec<f64>) {
    let n = rows.len();
    let nf = n.max(1) as f64;
    let mut mean = vec![0.0_f64; d];
    for j in 0..d {
        let mut acc = NeumaierSum::new();
        for r in rows {
            acc.add(r[j]);
        }
        mean[j] = acc.total() / nf;
    }

    let mut cov = vec![0.0_f64; d * d];
    let denom = if n > 1 { (n - 1) as f64 } else { 1.0 };
    for i in 0..d {
        for j in i..d {
            let mut acc = NeumaierSum::new();
            for r in rows {
                acc.add((r[i] - mean[i]) * (r[j] - mean[j]));
            }
            let c = acc.total() / denom;
            cov[i * d + j] = c;
            cov[j * d + i] = c;
        }
    }
    (mean, cov)
}

// ---------------------------------------------------------------------------
// Pillar 2: Plate-Level Robust MAD Normalization & ZCA Sphering
// ---------------------------------------------------------------------------

/// Configuration for `normalize_and_sphere_plates`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateSpheringConfig {
    /// Regularization constant `eps > 0` in `W = U (Lambda + eps * I)^(-1/2) U^T` (default `1e-2`).
    pub zca_regularization: f64,
    /// Minimum normal-consistent MAD (`1.4826 * MAD_dmso`) required on every plate; features at or
    /// below this threshold on any plate are pruned as zero-variance (default `1e-9`).
    pub min_mad_scale: f64,
    /// Exclude negative-control wells with `low_cell_count_flag == true` when estimating plate
    /// median/MAD and control covariance (falls back to all plate controls if `< 2` remain).
    pub exclude_low_cell_count_controls: bool,
    /// Optional symmetric z-score clipping applied after MAD standardization prior to sphering.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clip_standardized_z: Option<f64>,
    /// Maximum cyclic Jacobi sweeps for symmetric eigendecomposition (default `100`).
    pub max_jacobi_sweeps: usize,
}

impl Default for PlateSpheringConfig {
    fn default() -> Self {
        Self {
            zca_regularization: 1e-2,
            min_mad_scale: 1e-9,
            exclude_low_cell_count_controls: true,
            clip_standardized_z: None,
            max_jacobi_sweeps: 100,
        }
    }
}

/// Per-plate robust DMSO location and scale statistics retained after feature pruning.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlateNormalizationStats {
    pub plate_id: String,
    pub control_well_count: usize,
    pub total_well_count: usize,
    pub dmso_medians: Vec<f64>,
    pub dmso_mad_sigmas: Vec<f64>,
}

/// Complete MAD-standardized and ZCA-sphered plate normalization report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPlateReport {
    pub original_feature_dim: usize,
    pub kept_feature_dim: usize,
    pub kept_feature_indices: Vec<usize>,
    pub kept_feature_names: Vec<String>,
    pub pruned_feature_indices: Vec<usize>,
    pub pruned_feature_names: Vec<String>,
    pub plate_stats: BTreeMap<String, PlateNormalizationStats>,
    /// Control-well mean vector in MAD-standardized kept-feature space.
    pub control_mean: Vec<f64>,
    /// Descending eigenvalues `Lambda` of the control covariance matrix.
    pub zca_eigenvalues: Vec<f64>,
    pub zca_regularization: f64,
    /// Symmetric `kept_feature_dim x kept_feature_dim` row-major ZCA whitening matrix
    /// `W = U (Lambda + eps * I)^(-1/2) U^T`.
    pub zca_matrix: Vec<f64>,
    pub jacobi_sweeps_used: usize,
    pub jacobi_max_off_diag: f64,
    pub wells: Vec<WellProfile>,
}

/// Perform per-plate robust MAD standardization against DMSO/negative-control wells
/// (`(x - median_dmso) / (1.4826 * MAD_dmso)`), prune zero-variance features, and apply
/// regularized ZCA Whitening / Sphering (`W = U (Lambda + eps * I)^(-1/2) U^T`) fitted on
/// negative-control wells via deterministic pure-Rust Jacobi symmetric eigendecomposition.
pub fn normalize_and_sphere_plates(
    wells: &[WellProfile],
    feature_names: Option<&[String]>,
    config: &PlateSpheringConfig,
) -> EngineResult<NormalizedPlateReport> {
    if wells.is_empty() {
        return Err(EngineError::EmptyData("wells must not be empty".into()));
    }
    if !config.zca_regularization.is_finite() || config.zca_regularization <= 0.0 {
        return Err(EngineError::InvalidInput(
            "zca_regularization must be finite and > 0".into(),
        ));
    }
    if !config.min_mad_scale.is_finite() || config.min_mad_scale < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_mad_scale must be finite and >= 0".into(),
        ));
    }
    if let Some(clip) = config.clip_standardized_z {
        if !clip.is_finite() || clip <= 0.0 {
            return Err(EngineError::InvalidInput(
                "clip_standardized_z must be finite and > 0".into(),
            ));
        }
    }

    let orig_dim = wells[0].features.len();
    if orig_dim == 0 {
        return Err(EngineError::InvalidInput(
            "well profiles must contain at least 1 feature".into(),
        ));
    }
    if let Some(names) = feature_names {
        if names.len() != orig_dim {
            return Err(EngineError::DimensionMismatch {
                expected: orig_dim.to_string(),
                actual: names.len().to_string(),
            });
        }
    }
    for (idx, w) in wells.iter().enumerate() {
        if w.features.len() != orig_dim {
            return Err(EngineError::DimensionMismatch {
                expected: orig_dim.to_string(),
                actual: w.features.len().to_string(),
            });
        }
        if w.features.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "well index {idx} ('{}:{}') contains non-finite feature values",
                w.plate_id, w.well_id
            )));
        }
    }

    // Group wells deterministically by plate_id
    let mut plate_indices: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, w) in wells.iter().enumerate() {
        plate_indices
            .entry(w.plate_id.clone())
            .or_default()
            .push(idx);
    }

    // Compute per-plate DMSO median & 1.4826 * MAD for every original feature
    let mut raw_plate_med: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut raw_plate_mad: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    let mut plate_ctrl_indices: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    let mut keep_mask = vec![true; orig_dim];

    for (plate_id, idxs) in &plate_indices {
        let mut ctrls: Vec<usize> = idxs
            .iter()
            .copied()
            .filter(|&i| {
                wells[i].role == WellRole::NegativeControl
                    && (!config.exclude_low_cell_count_controls || !wells[i].low_cell_count_flag)
            })
            .collect();
        if ctrls.len() < 2 {
            ctrls = idxs
                .iter()
                .copied()
                .filter(|&i| wells[i].role == WellRole::NegativeControl)
                .collect();
        }
        if ctrls.len() < 2 {
            return Err(EngineError::InvalidInput(format!(
                "plate '{plate_id}' requires >= 2 negative_control wells for MAD normalization (found {})",
                ctrls.len()
            )));
        }

        let mut meds = Vec::with_capacity(orig_dim);
        let mut mads = Vec::with_capacity(orig_dim);
        let mut buf = Vec::with_capacity(ctrls.len());
        for j in 0..orig_dim {
            buf.clear();
            for &ci in &ctrls {
                buf.push(wells[ci].features[j]);
            }
            let med = median_f64(&buf).ok_or_else(|| {
                EngineError::NumericalError(format!(
                    "failed to compute DMSO median on plate '{plate_id}' feature {j}"
                ))
            })?;
            let mad_s = mad_sigma_f64(&buf).unwrap_or(0.0);
            if !mad_s.is_finite() || mad_s <= config.min_mad_scale {
                keep_mask[j] = false;
            }
            meds.push(med);
            mads.push(mad_s);
        }

        raw_plate_med.insert(plate_id.clone(), meds);
        raw_plate_mad.insert(plate_id.clone(), mads);
        plate_ctrl_indices.insert(plate_id.clone(), ctrls);
    }

    let mut kept_feature_indices = Vec::new();
    let mut kept_feature_names = Vec::new();
    let mut pruned_feature_indices = Vec::new();
    let mut pruned_feature_names = Vec::new();
    for j in 0..orig_dim {
        let name = feature_names
            .map(|ns| ns[j].clone())
            .unwrap_or_else(|| format!("feature_{j}"));
        if keep_mask[j] {
            kept_feature_indices.push(j);
            kept_feature_names.push(name);
        } else {
            pruned_feature_indices.push(j);
            pruned_feature_names.push(name);
        }
    }

    let kept_dim = kept_feature_indices.len();
    if kept_dim == 0 {
        return Err(EngineError::NumericalError(
            "all features were pruned as zero-variance across DMSO controls".into(),
        ));
    }

    // Standardize every well on its own plate using kept features
    let mut mad_features: Vec<Vec<f64>> = Vec::with_capacity(wells.len());
    for w in wells {
        let meds = &raw_plate_med[&w.plate_id];
        let mads = &raw_plate_mad[&w.plate_id];
        let mut z = Vec::with_capacity(kept_dim);
        for &j in &kept_feature_indices {
            let mut val = (w.features[j] - meds[j]) / mads[j];
            if let Some(clip) = config.clip_standardized_z {
                val = val.clamp(-clip, clip);
            }
            z.push(val);
        }
        mad_features.push(z);
    }

    // Assemble plate stats for kept features and collect all qualifying control rows
    let mut plate_stats: BTreeMap<String, PlateNormalizationStats> = BTreeMap::new();
    let mut all_ctrl_indices = Vec::new();
    for (plate_id, idxs) in &plate_indices {
        let ctrls = &plate_ctrl_indices[plate_id];
        all_ctrl_indices.extend_from_slice(ctrls);
        let meds = &raw_plate_med[plate_id];
        let mads = &raw_plate_mad[plate_id];
        plate_stats.insert(
            plate_id.clone(),
            PlateNormalizationStats {
                plate_id: plate_id.clone(),
                control_well_count: ctrls.len(),
                total_well_count: idxs.len(),
                dmso_medians: kept_feature_indices.iter().map(|&j| meds[j]).collect(),
                dmso_mad_sigmas: kept_feature_indices.iter().map(|&j| mads[j]).collect(),
            },
        );
    }
    all_ctrl_indices.sort_unstable();

    let ctrl_rows: Vec<&[f64]> = all_ctrl_indices
        .iter()
        .map(|&i| mad_features[i].as_slice())
        .collect();
    let (control_mean, cov_ctrl) = compute_mean_and_covariance(&ctrl_rows, kept_dim);

    // Deterministic Jacobi symmetric eigendecomposition: Sigma_ctrl = U diag(Lambda) U^T
    let (raw_eigenvalues, u, jacobi_sweeps_used, jacobi_max_off_diag) =
        jacobi_symmetric_eigen(&cov_ctrl, kept_dim, config.max_jacobi_sweeps)?;
    let zca_eigenvalues: Vec<f64> = raw_eigenvalues.into_iter().map(|ev| ev.max(0.0)).collect();

    // Build symmetric ZCA whitening matrix W = U (Lambda + eps * I)^(-1/2) U^T
    let eps = config.zca_regularization;
    let inv_sqrt_lambda: Vec<f64> = zca_eigenvalues
        .iter()
        .map(|&lam| 1.0 / det_sqrt(lam + eps))
        .collect();

    let mut zca_matrix = vec![0.0_f64; kept_dim * kept_dim];
    for i in 0..kept_dim {
        for j in i..kept_dim {
            let mut acc = NeumaierSum::new();
            for k in 0..kept_dim {
                acc.add(u[i * kept_dim + k] * u[j * kept_dim + k] * inv_sqrt_lambda[k]);
            }
            let wij = acc.total();
            zca_matrix[i * kept_dim + j] = wij;
            zca_matrix[j * kept_dim + i] = wij;
        }
    }

    // Apply sphering transform z_i = W * (x_i_mad - control_mean) to every well
    let mut sphered_wells = Vec::with_capacity(wells.len());
    let mut centered = vec![0.0_f64; kept_dim];
    for (idx, w) in wells.iter().enumerate() {
        for j in 0..kept_dim {
            centered[j] = mad_features[idx][j] - control_mean[j];
        }
        let mut z = Vec::with_capacity(kept_dim);
        for row in 0..kept_dim {
            let mut acc = NeumaierSum::new();
            let row_off = row * kept_dim;
            for col in 0..kept_dim {
                acc.add(zca_matrix[row_off + col] * centered[col]);
            }
            z.push(acc.total());
        }
        let mut out = w.clone();
        out.features = z;
        sphered_wells.push(out);
    }

    Ok(NormalizedPlateReport {
        original_feature_dim: orig_dim,
        kept_feature_dim: kept_dim,
        kept_feature_indices,
        kept_feature_names,
        pruned_feature_indices,
        pruned_feature_names,
        plate_stats,
        control_mean,
        zca_eigenvalues,
        zca_regularization: eps,
        zca_matrix,
        jacobi_sweeps_used,
        jacobi_max_off_diag,
        wells: sphered_wells,
    })
}

// ---------------------------------------------------------------------------
// Vector Similarity Helpers (Deterministic Neumaier + libm)
// ---------------------------------------------------------------------------

fn cosine_similarity_f64(a: &[f64], b: &[f64]) -> f64 {
    let mut dot = NeumaierSum::new();
    let mut na = NeumaierSum::new();
    let mut nb = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        dot.add(x * y);
        na.add(x * x);
        nb.add(y * y);
    }
    let denom = det_sqrt(na.total().max(0.0)) * det_sqrt(nb.total().max(0.0));
    if denom <= 1e-15 {
        0.0
    } else {
        (dot.total() / denom).clamp(-1.0, 1.0)
    }
}

fn pearson_correlation_f64(a: &[f64], b: &[f64]) -> f64 {
    let n = a.len();
    if n < 2 || b.len() != n {
        return 0.0;
    }
    let nf = n as f64;
    let mut sa = NeumaierSum::new();
    let mut sb = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        sa.add(x);
        sb.add(y);
    }
    let ma = sa.total() / nf;
    let mb = sb.total() / nf;
    let mut cov = NeumaierSum::new();
    let mut va = NeumaierSum::new();
    let mut vb = NeumaierSum::new();
    for (&x, &y) in a.iter().zip(b.iter()) {
        let dx = x - ma;
        let dy = y - mb;
        cov.add(dx * dy);
        va.add(dx * dx);
        vb.add(dy * dy);
    }
    let denom = det_sqrt(va.total().max(0.0)) * det_sqrt(vb.total().max(0.0));
    if denom <= 1e-15 {
        0.0
    } else {
        (cov.total() / denom).clamp(-1.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// Pillar 3: Replicate Reproducibility Hit Calling via JUMP-CP `mAP`
// ---------------------------------------------------------------------------

/// Configuration for `compute_perturbation_map`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbationMapConfig {
    /// Number of deterministic `ChaCha8Rng` permutations per perturbation (default `1000`).
    pub n_permutations: usize,
    /// Deterministic `ChaCha8Rng` seed (default `42`).
    pub seed: u64,
    /// Benjamini-Hochberg FDR threshold for hit calling (default `0.05`).
    pub fdr_alpha: f64,
    /// Minimum biological replicates required to score a perturbation (default `2`).
    pub min_replicates: usize,
    /// Optional minimum `mAP` score required alongside `q_value <= fdr_alpha` (default `0.0`).
    pub min_map_threshold: f64,
    /// Exclude wells flagged with `low_cell_count_flag == true` from `mAP` retrieval (default `false`).
    pub exclude_low_cell_count: bool,
}

impl Default for PerturbationMapConfig {
    fn default() -> Self {
        Self {
            n_permutations: 1000,
            seed: 42,
            fdr_alpha: 0.05,
            min_replicates: 2,
            min_map_threshold: 0.0,
            exclude_low_cell_count: false,
        }
    }
}

/// Per-perturbation JUMP-CP phenotypic activity `mAP` hit-calling result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbationMapScore {
    pub perturbation_id: String,
    pub replicate_count: usize,
    pub negative_control_count: usize,
    /// Mean Average Precision (`mAP`) of retrieving biological replicates against negative controls.
    pub map_score: f64,
    /// Individual Average Precision (`AP`) score for each replicate query well.
    pub replicate_ap_scores: Vec<f64>,
    /// Mean pairwise cosine similarity across replicates of this perturbation.
    pub mean_replicate_cosine: f64,
    /// Mean cosine similarity between this perturbation's replicates and negative controls.
    pub mean_control_cosine: f64,
    /// Empirical mean of the permutation null `mAP` distribution.
    pub expected_null_map: f64,
    /// Exact permutation p-value `(1 + #{mAP_null >= mAP_obs}) / (1 + n_permutations)`.
    pub p_value: f64,
    /// Benjamini-Hochberg FDR-adjusted q-value across all tested perturbations.
    pub q_value: f64,
    pub is_hit: bool,
}

/// Complete screen-wide JUMP-CP `mAP` replicate reproducibility report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbationMapReport {
    pub total_wells: usize,
    pub negative_control_count: usize,
    pub tested_perturbation_count: usize,
    pub hit_count: usize,
    pub fdr_alpha: f64,
    pub n_permutations: usize,
    pub seed: u64,
    pub well_keys: Vec<String>,
    /// Flattened `total_wells x total_wells` row-major pairwise cosine similarity matrix.
    pub cosine_similarity_matrix: Vec<f64>,
    /// Tested perturbations sorted deterministically by `q_value` asc, `map_score` desc,
    /// then `perturbation_id` asc.
    pub perturbations: Vec<PerturbationMapScore>,
}

/// Compute JUMP-CP standard replicate reproducibility mean Average Precision (`mAP`)
/// across all wells, with exact per-perturbation Average Precision (`AP`), deterministic
/// `ChaCha8Rng` permutation p-values, and Benjamini-Hochberg FDR q-values.
pub fn compute_perturbation_map(
    wells: &[WellProfile],
    config: &PerturbationMapConfig,
) -> EngineResult<PerturbationMapReport> {
    if wells.is_empty() {
        return Err(EngineError::EmptyData("wells must not be empty".into()));
    }
    if config.n_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "n_permutations must be >= 1".into(),
        ));
    }
    if !config.fdr_alpha.is_finite() || config.fdr_alpha <= 0.0 || config.fdr_alpha > 1.0 {
        return Err(EngineError::InvalidInput(
            "fdr_alpha must be finite and in (0.0, 1.0]".into(),
        ));
    }
    if config.min_replicates < 2 {
        return Err(EngineError::InvalidInput(
            "min_replicates must be >= 2".into(),
        ));
    }
    if !config.min_map_threshold.is_finite() || !(0.0..=1.0).contains(&config.min_map_threshold) {
        return Err(EngineError::InvalidInput(
            "min_map_threshold must be finite and in [0.0, 1.0]".into(),
        ));
    }

    let dim = wells[0].features.len();
    if dim == 0 {
        return Err(EngineError::InvalidInput(
            "well profiles must contain at least 1 feature".into(),
        ));
    }
    for (idx, w) in wells.iter().enumerate() {
        if w.features.len() != dim {
            return Err(EngineError::DimensionMismatch {
                expected: dim.to_string(),
                actual: w.features.len().to_string(),
            });
        }
        if w.features.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "well index {idx} ('{}:{}') contains non-finite features",
                w.plate_id, w.well_id
            )));
        }
    }

    let n = wells.len();
    let well_keys: Vec<String> = wells
        .iter()
        .map(|w| format!("{}:{}", w.plate_id, w.well_id))
        .collect();

    // Precompute full n x n pairwise cosine similarity matrix
    let mut cos_mat = vec![0.0_f64; n * n];
    for i in 0..n {
        cos_mat[i * n + i] = 1.0;
        for j in (i + 1)..n {
            let s = cosine_similarity_f64(&wells[i].features, &wells[j].features);
            cos_mat[i * n + j] = s;
            cos_mat[j * n + i] = s;
        }
    }

    // Partition negative controls vs testable non-control perturbations deterministically
    let mut neg_controls: Vec<usize> = Vec::new();
    let mut pert_groups: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, w) in wells.iter().enumerate() {
        if config.exclude_low_cell_count && w.low_cell_count_flag {
            continue;
        }
        match w.role {
            WellRole::NegativeControl => neg_controls.push(idx),
            WellRole::Sample | WellRole::PositiveControl => {
                pert_groups
                    .entry(w.perturbation_id.clone())
                    .or_default()
                    .push(idx);
            }
        }
    }
    if neg_controls.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "compute_perturbation_map requires >= 2 negative_control wells (found {})",
            neg_controls.len()
        )));
    }

    let mut rng = deterministic_rng(config.seed);
    let mut raw_scores: Vec<PerturbationMapScore> = Vec::new();
    let mut p_values: Vec<f64> = Vec::new();
    let n_neg = neg_controls.len();

    for (pert_id, reps) in &pert_groups {
        let k = reps.len();
        if k < config.min_replicates {
            continue;
        }
        let n_pos = k - 1;
        let pool_len = n_pos + n_neg;
        let mut ap_scores = Vec::with_capacity(k);
        let mut candidates: Vec<(f64, bool, usize)> = Vec::with_capacity(pool_len);

        for &q_idx in reps {
            candidates.clear();
            for &r_idx in reps {
                if r_idx != q_idx {
                    candidates.push((cos_mat[q_idx * n + r_idx], true, r_idx));
                }
            }
            for &c_idx in &neg_controls {
                candidates.push((cos_mat[q_idx * n + c_idx], false, c_idx));
            }
            // Sort descending by similarity; on exact ties put negatives first so degenerate
            // constant/zero profiles cannot inflate AP.
            candidates.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| a.1.cmp(&b.1))
                    .then_with(|| a.2.cmp(&b.2))
            });

            let mut hits = 0usize;
            let mut ap_sum = NeumaierSum::new();
            for (rank0, &(_, is_pos, _)) in candidates.iter().enumerate() {
                if is_pos {
                    hits += 1;
                    ap_sum.add((hits as f64) / ((rank0 + 1) as f64));
                }
            }
            ap_scores.push(ap_sum.total() / (n_pos as f64));
        }

        let mut map_acc = NeumaierSum::new();
        for &ap in &ap_scores {
            map_acc.add(ap);
        }
        let map_score = map_acc.total() / (k as f64);

        // Mean pairwise replicate cosine and replicate-vs-control cosine
        let mut rep_cos_acc = NeumaierSum::new();
        let mut rep_pair_count = 0usize;
        for a_i in 0..k {
            for b_i in (a_i + 1)..k {
                rep_cos_acc.add(cos_mat[reps[a_i] * n + reps[b_i]]);
                rep_pair_count += 1;
            }
        }
        let mean_replicate_cosine = if rep_pair_count > 0 {
            rep_cos_acc.total() / (rep_pair_count as f64)
        } else {
            0.0
        };

        let mut ctrl_cos_acc = NeumaierSum::new();
        for &r_idx in reps {
            for &c_idx in &neg_controls {
                ctrl_cos_acc.add(cos_mat[r_idx * n + c_idx]);
            }
        }
        let mean_control_cosine = ctrl_cos_acc.total() / ((k * n_neg) as f64);

        // JUMP-CP rank-permutation null using deterministic partial Fisher-Yates (ChaCha8Rng)
        let mut perm_buf: Vec<usize> = (0..pool_len).collect();
        let mut chosen: Vec<usize> = vec![0; n_pos];
        let mut exceed_count = 0usize;
        let mut null_map_acc = NeumaierSum::new();

        for _ in 0..config.n_permutations {
            let mut perm_map_sum = NeumaierSum::new();
            for _ in 0..k {
                for r in 0..n_pos {
                    let j = r + (next_u64_below(&mut rng, (pool_len - r) as u64) as usize);
                    perm_buf.swap(r, j);
                }
                chosen.copy_from_slice(&perm_buf[..n_pos]);
                chosen.sort_unstable();
                let mut ap_p = NeumaierSum::new();
                for (h, &pos_rank0) in chosen.iter().enumerate() {
                    ap_p.add(((h + 1) as f64) / ((pos_rank0 + 1) as f64));
                }
                perm_map_sum.add(ap_p.total() / (n_pos as f64));
            }
            let null_map = perm_map_sum.total() / (k as f64);
            null_map_acc.add(null_map);
            if null_map >= map_score - 1e-12 {
                exceed_count += 1;
            }
        }

        let expected_null_map = null_map_acc.total() / (config.n_permutations as f64);
        let p_value = ((1 + exceed_count) as f64) / ((1 + config.n_permutations) as f64);
        p_values.push(p_value);

        raw_scores.push(PerturbationMapScore {
            perturbation_id: pert_id.clone(),
            replicate_count: k,
            negative_control_count: n_neg,
            map_score,
            replicate_ap_scores: ap_scores,
            mean_replicate_cosine,
            mean_control_cosine,
            expected_null_map,
            p_value,
            q_value: 1.0,
            is_hit: false,
        });
    }

    // Benjamini-Hochberg FDR q-values across all tested perturbations
    let q_values = benjamini_hochberg_fdr(&p_values);
    let mut hit_count = 0usize;
    for (score, &q) in raw_scores.iter_mut().zip(q_values.iter()) {
        score.q_value = q;
        score.is_hit = q <= config.fdr_alpha && score.map_score >= config.min_map_threshold;
        if score.is_hit {
            hit_count += 1;
        }
    }

    raw_scores.sort_by(|a, b| {
        a.q_value
            .total_cmp(&b.q_value)
            .then_with(|| b.map_score.total_cmp(&a.map_score))
            .then_with(|| a.perturbation_id.cmp(&b.perturbation_id))
    });

    Ok(PerturbationMapReport {
        total_wells: n,
        negative_control_count: n_neg,
        tested_perturbation_count: raw_scores.len(),
        hit_count,
        fdr_alpha: config.fdr_alpha,
        n_permutations: config.n_permutations,
        seed: config.seed,
        well_keys,
        cosine_similarity_matrix: cos_mat,
        perturbations: raw_scores,
    })
}

// ---------------------------------------------------------------------------
// Pillar 4: Toxicity Separation & 4-Parameter Log-Logistic Hill Dose-Response
// ---------------------------------------------------------------------------

/// Distance metric measuring phenotypic deviation from DMSO controls.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MorphologicalDistanceMetric {
    /// Regularized Mahalanobis distance `sqrt((x - mu)^T (Sigma_dmso + reg*I)^(-1) (x - mu))`.
    #[default]
    Mahalanobis,
    /// Cosine phenotypic distance relative to DMSO controls (`[0, 2]`).
    Cosine,
    /// Euclidean distance `||x - mu_dmso||_2`.
    Euclidean,
}

/// Separation of on-target viable bioactivity from cytotoxicity.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PhenotypicToxicityClass {
    Control,
    Inactive,
    ViableBioactive,
    Cytotoxic,
}

/// Configuration for `compute_morphological_dose_response`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DoseResponseConfig {
    pub distance_metric: MorphologicalDistanceMetric,
    /// Diagonal ridge regularization for control covariance inversion in Mahalanobis distance.
    pub covariance_regularization: f64,
    /// Viability threshold (`cell_count / dmso_cell_count`) below which a well is classified cytotoxic (default `0.50`).
    pub cytotoxicity_viability_threshold: f64,
    /// Explicit phenotypic activity distance threshold; when `None`, uses
    /// `dmso_median + activity_mad_multiplier * dmso_mad_sigma`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phenotypic_activity_threshold: Option<f64>,
    /// Multiplier on DMSO MAD-sigma for adaptive phenotypic activity thresholding (default `3.0`).
    pub activity_mad_multiplier: f64,
    /// When `true`, fit phenotypic 4PL `EC50` using only viable (`!is_cytotoxic`) dosed wells.
    pub fit_viable_doses_only: bool,
    /// When `true` (default), anchor `dose = 0.0` with the DMSO control median baseline during 4PL fitting
    /// if the perturbation does not already contain a `dose == 0.0` well.
    pub include_dmso_zero_dose: bool,
    /// Number of log-spaced grid points emitted on `Hill4PlFit::curve_doses` / `curve_responses`.
    pub sigcurve_grid_points: usize,
}

impl Default for DoseResponseConfig {
    fn default() -> Self {
        Self {
            distance_metric: MorphologicalDistanceMetric::Mahalanobis,
            covariance_regularization: 1e-2,
            cytotoxicity_viability_threshold: 0.50,
            phenotypic_activity_threshold: None,
            activity_mad_multiplier: 3.0,
            fit_viable_doses_only: false,
            include_dmso_zero_dose: true,
            sigcurve_grid_points: 64,
        }
    }
}

/// Fitted 4-parameter log-logistic Hill curve (`EC50` for increasing, `IC50` for decreasing).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Hill4PlFit {
    pub bottom: f64,
    pub top: f64,
    pub ec50: f64,
    pub hill_slope: f64,
    pub increasing: bool,
    pub r_squared: f64,
    pub rmse: f64,
    pub converged: bool,
    pub identifiable: bool,
    pub iterations: usize,
    pub curve_doses: Vec<f64>,
    pub curve_responses: Vec<f64>,
}

/// Per-well morphological distance, viability, and toxicity classification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WellPhenotypeToxicity {
    pub plate_id: String,
    pub well_id: String,
    pub perturbation_id: String,
    pub role: WellRole,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dose: Option<f64>,
    pub cell_count: usize,
    pub viability_ratio: f64,
    pub mahalanobis_distance: f64,
    pub cosine_distance: f64,
    pub euclidean_distance: f64,
    pub primary_distance: f64,
    pub phenotypically_active: bool,
    pub is_cytotoxic: bool,
    pub classification: PhenotypicToxicityClass,
}

/// Per-perturbation toxicity separation, 4PL Hill `EC50`/`IC50` fits, and `SigCurveTable` export.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerturbationDoseResponse {
    pub perturbation_id: String,
    pub dose_count: usize,
    pub well_count: usize,
    pub viable_well_count: usize,
    pub cytotoxic_well_count: usize,
    pub viable_bioactive_well_count: usize,
    pub max_phenotypic_distance: f64,
    pub max_viable_phenotypic_distance: f64,
    pub min_viability_ratio: f64,
    pub overall_classification: PhenotypicToxicityClass,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phenotypic_fit: Option<Hill4PlFit>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub viability_fit: Option<Hill4PlFit>,
    /// Therapeutic / selectivity window `viability_ic50 / phenotypic_ec50` when both are identifiable.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub selectivity_index: Option<f64>,
    /// Directly exportable `SigCurve` XY table (`sigcurve-handoff-v1` compatible).
    pub sigcurve_table: SigCurveTable,
}

/// Complete morphological dose-response and cytotoxicity separation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologicalDoseResponseReport {
    pub distance_metric: MorphologicalDistanceMetric,
    pub dmso_well_count: usize,
    pub dmso_distance_median: f64,
    pub dmso_distance_mad_sigma: f64,
    pub active_distance_threshold: f64,
    pub cytotoxicity_viability_threshold: f64,
    pub wells: Vec<WellPhenotypeToxicity>,
    pub perturbations: Vec<PerturbationDoseResponse>,
}

#[inline]
fn eval_hill_4pl_internal(
    dose: f64,
    ln_ec50: f64,
    ln_hill: f64,
    bottom: f64,
    top: f64,
    increasing: bool,
) -> (f64, f64, f64) {
    if dose <= 0.0 || !dose.is_finite() {
        let s = if increasing { 0.0 } else { 1.0 };
        let y = bottom + (top - bottom) * s;
        return (y, s, 0.0);
    }
    let sign = if increasing { 1.0 } else { -1.0 };
    let hill = det_exp(ln_hill);
    let u = (sign * hill * (det_ln(dose) - ln_ec50)).clamp(-60.0, 60.0);
    let s = if u >= 0.0 {
        1.0 / (1.0 + det_exp(-u))
    } else {
        let eu = det_exp(u);
        eu / (1.0 + eu)
    };
    let y = bottom + (top - bottom) * s;
    (y, s, u)
}

/// Evaluate a 4-parameter log-logistic Hill curve (`bottom <= top`) at `dose >= 0`.
pub fn eval_hill_4pl(
    dose: f64,
    bottom: f64,
    top: f64,
    ec50: f64,
    hill_slope: f64,
    increasing: bool,
) -> f64 {
    if ec50 <= 0.0 || !ec50.is_finite() || hill_slope <= 0.0 || !hill_slope.is_finite() {
        return if increasing { bottom } else { top };
    }
    let (y, _, _) = eval_hill_4pl_internal(
        dose,
        det_ln(ec50),
        det_ln(hill_slope),
        bottom,
        top,
        increasing,
    );
    y
}

/// Fit an unconstrained-scale 4-parameter log-logistic Hill curve (`bottom`, `top`, `ec50`,
/// `hill_slope`) via deterministic multi-start Levenberg–Marquardt (`libm`).
pub fn fit_hill_4pl(
    doses: &[f64],
    responses: &[f64],
    increasing: bool,
) -> EngineResult<Hill4PlFit> {
    fit_hill_4pl_with_grid(doses, responses, increasing, 64)
}

fn fit_hill_4pl_with_grid(
    doses: &[f64],
    responses: &[f64],
    increasing: bool,
    grid_points: usize,
) -> EngineResult<Hill4PlFit> {
    let n_pts = doses.len();
    if n_pts == 0 {
        return Err(EngineError::EmptyData("doses must not be empty".into()));
    }
    if n_pts != responses.len() {
        return Err(EngineError::DimensionMismatch {
            expected: n_pts.to_string(),
            actual: responses.len().to_string(),
        });
    }
    for (&d, &y) in doses.iter().zip(responses.iter()) {
        if !d.is_finite() || d < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "dose must be finite and >= 0 (got {d})"
            )));
        }
        if !y.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "response must be finite (got {y})"
            )));
        }
    }

    let mut pos_doses: Vec<f64> = doses.iter().copied().filter(|&d| d > 0.0).collect();
    pos_doses.sort_by(f64::total_cmp);
    let mut distinct_pos: Vec<f64> = Vec::new();
    for &d in &pos_doses {
        if distinct_pos
            .last()
            .is_none_or(|&prev| det_fabs(d - prev) > 1e-12 * d.max(1.0))
        {
            distinct_pos.push(d);
        }
    }

    let y_min_obs = responses.iter().copied().fold(f64::INFINITY, f64::min);
    let y_max_obs = responses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let y_span = y_max_obs - y_min_obs;

    let mut mean_y_acc = NeumaierSum::new();
    for &y in responses {
        mean_y_acc.add(y);
    }
    let mean_y = mean_y_acc.total() / (n_pts as f64);

    // Unidentifiable flat or under-determined curve
    let has_zero = doses.contains(&0.0);
    let distinct_total = distinct_pos.len() + usize::from(has_zero);
    if distinct_pos.len() < 2 || distinct_total < 3 || y_span <= 1e-6 {
        let mut rss = NeumaierSum::new();
        for &y in responses {
            let r = mean_y - y;
            rss.add(r * r);
        }
        return Ok(Hill4PlFit {
            bottom: mean_y,
            top: mean_y,
            ec50: 0.0,
            hill_slope: 0.0,
            increasing,
            r_squared: 0.0,
            rmse: det_sqrt((rss.total() / (n_pts as f64)).max(0.0)),
            converged: false,
            identifiable: false,
            iterations: 0,
            curve_doses: Vec::new(),
            curve_responses: Vec::new(),
        });
    }

    let d_min_pos = distinct_pos[0];
    let d_max_pos = *distinct_pos.last().unwrap();
    let ln_ec50_lo = det_ln(d_min_pos) - 4.0;
    let ln_ec50_hi = det_ln(d_max_pos) + 4.0;
    let ln_hill_lo = det_ln(0.2);
    let ln_hill_hi = det_ln(10.0);

    let bottom_lo = if y_min_obs >= 0.0 {
        (y_min_obs - 0.5 * y_span).max(0.0)
    } else {
        y_min_obs - 0.5 * y_span
    };
    let bottom_hi = y_min_obs + 0.55 * y_span;
    let top_hi = y_max_obs + 0.5 * y_span;

    // Group positive doses by rounded value to find a robust midpoint-crossing initial EC50
    let mut dose_bins: Vec<(f64, Vec<f64>)> = Vec::new();
    let mut sorted_pairs: Vec<(f64, f64)> = doses
        .iter()
        .copied()
        .zip(responses.iter().copied())
        .filter(|&(d, _)| d > 0.0)
        .collect();
    sorted_pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    for (d, y) in sorted_pairs {
        if let Some(last) = dose_bins.last_mut() {
            if det_fabs(d - last.0) <= 1e-12 * d.max(1.0) {
                last.1.push(y);
                continue;
            }
        }
        dose_bins.push((d, vec![y]));
    }
    let mean_curve: Vec<(f64, f64)> = dose_bins
        .iter()
        .map(|(d, ys)| {
            let m = mean_std_f64(ys).map(|(m, _)| m).unwrap_or(mean_y);
            (*d, m)
        })
        .collect();

    let mid_y = 0.5 * (y_min_obs + y_max_obs);
    let geo_mid = det_exp(0.5 * (det_ln(d_min_pos) + det_ln(d_max_pos)));
    let mut ec50_cross = geo_mid;
    for w in mean_curve.windows(2) {
        let (d0, y0) = w[0];
        let (d1, y1) = w[1];
        if (y0 <= mid_y && y1 >= mid_y) || (y0 >= mid_y && y1 <= mid_y) {
            let denom = y1 - y0;
            if det_fabs(denom) > 1e-12 && d1 > d0 {
                let t = ((mid_y - y0) / denom).clamp(0.0, 1.0);
                ec50_cross = det_exp(det_ln(d0) * (1.0 - t) + det_ln(d1) * t);
                break;
            }
        }
    }

    let p25 = percentile_f64(&distinct_pos, 25.0)
        .unwrap_or(d_min_pos)
        .max(1e-15);
    let p50 = percentile_f64(&distinct_pos, 50.0)
        .unwrap_or(geo_mid)
        .max(1e-15);
    let p75 = percentile_f64(&distinct_pos, 75.0)
        .unwrap_or(d_max_pos)
        .max(1e-15);

    let ec50_starts = [ec50_cross, geo_mid, p50, p25, p75];
    let hill_starts = [0.6, 1.0, 1.5, 2.5, 4.0];

    let init_bottom = y_min_obs.clamp(bottom_lo, bottom_hi);
    let init_top = y_max_obs.clamp(init_bottom + 0.05 * y_span, top_hi);
    let step_y_cap = (0.5 * y_span).max(1e-3);
    let sign = if increasing { 1.0 } else { -1.0 };

    let eval_rss = |par: &[f64; 4]| -> f64 {
        let mut rss = NeumaierSum::new();
        for i in 0..n_pts {
            let (pred, _, _) =
                eval_hill_4pl_internal(doses[i], par[0], par[1], par[2], par[3], increasing);
            let r = pred - responses[i];
            rss.add(r * r);
        }
        rss.total()
    };

    let mut best_par = [det_ln(ec50_cross.max(1e-15)), 0.0, init_bottom, init_top];
    let mut best_rss = f64::INFINITY;
    let mut best_iters = 0usize;
    let mut best_conv = false;

    for &ec0 in &ec50_starts {
        let ln_ec0 = det_ln(ec0.max(1e-15)).clamp(ln_ec50_lo, ln_ec50_hi);
        for &h0 in &hill_starts {
            let mut par = [ln_ec0, det_ln(h0), init_bottom, init_top];
            let mut cur_rss = eval_rss(&par);
            let mut lambda = 1e-2_f64;
            let mut converged = false;
            let mut iters_run = 0usize;

            for iter in 0..120 {
                iters_run = iter + 1;
                let mut jtj = [0.0_f64; 16];
                let mut jtr = [0.0_f64; 4];
                let hill = det_exp(par[1]);
                let dy = par[3] - par[2];

                for i in 0..n_pts {
                    let c = doses[i];
                    let (pred, s, u) =
                        eval_hill_4pl_internal(c, par[0], par[1], par[2], par[3], increasing);
                    let res = pred - responses[i];
                    let sp = s * (1.0 - s);
                    let mut j = [0.0_f64; 4];
                    if c > 0.0 {
                        j[0] = -sign * dy * sp * hill;
                        j[1] = dy * sp * u;
                    }
                    j[2] = 1.0 - s;
                    j[3] = s;

                    for r in 0..4 {
                        jtr[r] -= j[r] * res;
                        for col in r..4 {
                            jtj[r * 4 + col] += j[r] * j[col];
                        }
                    }
                }

                let grad_norm = jtr.iter().map(|&g| det_fabs(g)).fold(0.0_f64, f64::max);
                if grad_norm < 1e-10 * y_span.max(1.0) {
                    converged = true;
                    break;
                }

                for r in 0..4 {
                    for col in 0..r {
                        jtj[r * 4 + col] = jtj[col * 4 + r];
                    }
                    let d = jtj[r * 4 + r];
                    jtj[r * 4 + r] = d + lambda * d.max(1e-6);
                }

                let Some(delta) = solve_linear_system(&jtj, &jtr, 4) else {
                    lambda = (lambda * 10.0).min(1e10);
                    continue;
                };

                let step_norm = delta.iter().map(|&d| det_fabs(d)).fold(0.0_f64, f64::max);
                let mut cand = par;
                cand[0] = (par[0] + delta[0].clamp(-2.0, 2.0)).clamp(ln_ec50_lo, ln_ec50_hi);
                cand[1] = (par[1] + delta[1].clamp(-1.0, 1.0)).clamp(ln_hill_lo, ln_hill_hi);
                cand[2] =
                    (par[2] + delta[2].clamp(-step_y_cap, step_y_cap)).clamp(bottom_lo, bottom_hi);
                cand[3] = (par[3] + delta[3].clamp(-step_y_cap, step_y_cap))
                    .clamp(cand[2] + 1e-6 * y_span.max(1.0), top_hi);

                let cand_rss = eval_rss(&cand);
                if step_norm < 1e-9 {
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
                    lambda = (lambda * 0.3).max(1e-9);
                    if rel_improv < 1e-12 {
                        converged = true;
                        break;
                    }
                } else {
                    lambda = (lambda * 5.0).min(1e10);
                    if lambda >= 1e10 {
                        break;
                    }
                }
            }

            if cur_rss < best_rss {
                best_rss = cur_rss;
                best_par = par;
                best_iters = iters_run;
                best_conv = converged || cur_rss < 1e-12;
            }
        }
    }

    let ec50 = det_exp(best_par[0]);
    let hill_slope = det_exp(best_par[1]);
    let bottom = best_par[2];
    let top = best_par[3];

    let mut tss_acc = NeumaierSum::new();
    for &y in responses {
        let d = y - mean_y;
        tss_acc.add(d * d);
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

    // Smooth log-spaced fitted curve grid
    let n_grid = grid_points.max(2);
    let ln_lo = det_ln(d_min_pos);
    let ln_hi = det_ln(d_max_pos);
    let mut curve_doses = Vec::with_capacity(n_grid);
    let mut curve_responses = Vec::with_capacity(n_grid);
    for g in 0..n_grid {
        let frac = (g as f64) / ((n_grid - 1) as f64);
        let d = det_exp(ln_lo + frac * (ln_hi - ln_lo));
        let y = eval_hill_4pl(d, bottom, top, ec50, hill_slope, increasing);
        curve_doses.push(d);
        curve_responses.push(y);
    }

    Ok(Hill4PlFit {
        bottom,
        top,
        ec50,
        hill_slope,
        increasing,
        r_squared,
        rmse,
        converged: best_conv,
        identifiable: true,
        iterations: best_iters,
        curve_doses,
        curve_responses,
    })
}

/// Separate cytotoxic hits from viable bioactive on-target hits by comparing regularized
/// Mahalanobis / cosine / Euclidean phenotypic distance from DMSO against relative viability
/// (`cell_count / dmso_cell_count`), and fit 4-parameter log-logistic Hill `EC50`/`IC50`
/// curves exportable directly to `SigCurveTable`.
pub fn compute_morphological_dose_response(
    wells: &[WellProfile],
    config: &DoseResponseConfig,
) -> EngineResult<MorphologicalDoseResponseReport> {
    if wells.is_empty() {
        return Err(EngineError::EmptyData("wells must not be empty".into()));
    }
    if !config.covariance_regularization.is_finite() || config.covariance_regularization <= 0.0 {
        return Err(EngineError::InvalidInput(
            "covariance_regularization must be finite and > 0".into(),
        ));
    }
    if !config.cytotoxicity_viability_threshold.is_finite()
        || config.cytotoxicity_viability_threshold <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "cytotoxicity_viability_threshold must be finite and > 0".into(),
        ));
    }
    if !config.activity_mad_multiplier.is_finite() || config.activity_mad_multiplier < 0.0 {
        return Err(EngineError::InvalidInput(
            "activity_mad_multiplier must be finite and >= 0".into(),
        ));
    }
    if let Some(th) = config.phenotypic_activity_threshold {
        if !th.is_finite() || th < 0.0 {
            return Err(EngineError::InvalidInput(
                "phenotypic_activity_threshold must be finite and >= 0".into(),
            ));
        }
    }

    let dim = wells[0].features.len();
    if dim == 0 {
        return Err(EngineError::InvalidInput(
            "well profiles must contain at least 1 feature".into(),
        ));
    }
    for (idx, w) in wells.iter().enumerate() {
        if w.features.len() != dim {
            return Err(EngineError::DimensionMismatch {
                expected: dim.to_string(),
                actual: w.features.len().to_string(),
            });
        }
        if w.features.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "well index {idx} ('{}:{}') contains non-finite features",
                w.plate_id, w.well_id
            )));
        }
        if let Some(d) = w.dose {
            if !d.is_finite() || d < 0.0 {
                return Err(EngineError::InvalidInput(format!(
                    "well index {idx} ('{}:{}') has invalid dose {d}",
                    w.plate_id, w.well_id
                )));
            }
        }
    }

    // Collect DMSO negative controls and plate-level DMSO cell counts for viability verification
    let mut ctrl_indices: Vec<usize> = Vec::new();
    let mut plate_dmso_counts: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for (idx, w) in wells.iter().enumerate() {
        if w.role == WellRole::NegativeControl {
            ctrl_indices.push(idx);
            if w.cell_count > 0 {
                plate_dmso_counts
                    .entry(w.plate_id.clone())
                    .or_default()
                    .push(w.cell_count as f64);
            }
        }
    }
    if ctrl_indices.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "compute_morphological_dose_response requires >= 2 negative_control wells (found {})",
            ctrl_indices.len()
        )));
    }
    let mut plate_dmso_med_cells: BTreeMap<String, f64> = BTreeMap::new();
    for (plate_id, counts) in &plate_dmso_counts {
        if let Some(m) = median_f64(counts) {
            if m > 0.0 {
                plate_dmso_med_cells.insert(plate_id.clone(), m);
            }
        }
    }

    // Compute DMSO centroid and regularized precision matrix (Sigma_dmso + reg*I)^(-1) via Jacobi
    let ctrl_rows: Vec<&[f64]> = ctrl_indices
        .iter()
        .map(|&i| wells[i].features.as_slice())
        .collect();
    let (mu_dmso, cov_dmso) = compute_mean_and_covariance(&ctrl_rows, dim);
    let (raw_ev, u, _, _) = jacobi_symmetric_eigen(&cov_dmso, dim, 100)?;
    let reg = config.covariance_regularization;
    let inv_ev: Vec<f64> = raw_ev
        .into_iter()
        .map(|ev| 1.0 / (ev.max(0.0) + reg))
        .collect();

    let mut precision = vec![0.0_f64; dim * dim];
    for i in 0..dim {
        for j in i..dim {
            let mut acc = NeumaierSum::new();
            for k in 0..dim {
                acc.add(u[i * dim + k] * u[j * dim + k] * inv_ev[k]);
            }
            let pij = acc.total();
            precision[i * dim + j] = pij;
            precision[j * dim + i] = pij;
        }
    }

    let mut mu_norm_sq = NeumaierSum::new();
    for &m in &mu_dmso {
        mu_norm_sq.add(m * m);
    }
    let mu_norm = det_sqrt(mu_norm_sq.total().max(0.0));

    // Compute distances and viability for every well
    let mut raw_mahal = Vec::with_capacity(wells.len());
    let mut raw_cos = Vec::with_capacity(wells.len());
    let mut raw_euc = Vec::with_capacity(wells.len());
    let mut raw_primary = Vec::with_capacity(wells.len());
    let mut raw_viability = Vec::with_capacity(wells.len());
    let mut diff = vec![0.0_f64; dim];

    for w in wells {
        let mut euc_sq = NeumaierSum::new();
        for j in 0..dim {
            let d = w.features[j] - mu_dmso[j];
            diff[j] = d;
            euc_sq.add(d * d);
        }
        let euc_dist = det_sqrt(euc_sq.total().max(0.0));

        let mut mahal_sq = NeumaierSum::new();
        for i in 0..dim {
            let mut row_acc = NeumaierSum::new();
            let row_off = i * dim;
            for j in 0..dim {
                row_acc.add(precision[row_off + j] * diff[j]);
            }
            mahal_sq.add(diff[i] * row_acc.total());
        }
        let mahal_dist = det_sqrt(mahal_sq.total().max(0.0));

        let cos_dist = if mu_norm > 1e-6 {
            (1.0 - cosine_similarity_f64(&w.features, &mu_dmso)).clamp(0.0, 2.0)
        } else {
            let mut c_acc = NeumaierSum::new();
            for &ci in &ctrl_indices {
                c_acc.add(cosine_similarity_f64(&w.features, &wells[ci].features));
            }
            (1.0 - c_acc.total() / (ctrl_indices.len() as f64)).clamp(0.0, 2.0)
        };

        let primary = match config.distance_metric {
            MorphologicalDistanceMetric::Mahalanobis => mahal_dist,
            MorphologicalDistanceMetric::Cosine => cos_dist,
            MorphologicalDistanceMetric::Euclidean => euc_dist,
        };

        let viability = match plate_dmso_med_cells.get(&w.plate_id) {
            Some(&dmso_med) if w.cell_count > 0 || w.viability_ratio == 0.0 => {
                (w.cell_count as f64) / dmso_med
            }
            _ if w.viability_ratio.is_finite() && w.viability_ratio >= 0.0 => w.viability_ratio,
            _ => 1.0,
        };

        raw_mahal.push(mahal_dist);
        raw_cos.push(cos_dist);
        raw_euc.push(euc_dist);
        raw_primary.push(primary);
        raw_viability.push(viability);
    }

    // Calibrate DMSO control baseline distance and activity threshold
    let ctrl_dists: Vec<f64> = ctrl_indices.iter().map(|&i| raw_primary[i]).collect();
    let dmso_distance_median = median_f64(&ctrl_dists).unwrap_or(0.0);
    let dmso_distance_mad_sigma = mad_sigma_f64(&ctrl_dists).unwrap_or(0.0);
    let active_distance_threshold = config.phenotypic_activity_threshold.unwrap_or_else(|| {
        let p95 = percentile_f64(&ctrl_dists, 95.0).unwrap_or(dmso_distance_median);
        let mad_cut =
            dmso_distance_median + config.activity_mad_multiplier * dmso_distance_mad_sigma;
        mad_cut.max(p95 + 1e-6)
    });

    // Classify every well
    let mut well_reports = Vec::with_capacity(wells.len());
    let mut pert_well_indices: BTreeMap<String, Vec<usize>> = BTreeMap::new();

    for (idx, w) in wells.iter().enumerate() {
        let viability = raw_viability[idx];
        let primary = raw_primary[idx];
        let is_cytotoxic = viability < config.cytotoxicity_viability_threshold;
        let phenotypically_active = primary >= active_distance_threshold;
        let classification = match w.role {
            WellRole::NegativeControl => PhenotypicToxicityClass::Control,
            WellRole::Sample | WellRole::PositiveControl => {
                if is_cytotoxic {
                    PhenotypicToxicityClass::Cytotoxic
                } else if phenotypically_active {
                    PhenotypicToxicityClass::ViableBioactive
                } else {
                    PhenotypicToxicityClass::Inactive
                }
            }
        };

        if w.role != WellRole::NegativeControl {
            pert_well_indices
                .entry(w.perturbation_id.clone())
                .or_default()
                .push(idx);
        }

        well_reports.push(WellPhenotypeToxicity {
            plate_id: w.plate_id.clone(),
            well_id: w.well_id.clone(),
            perturbation_id: w.perturbation_id.clone(),
            role: w.role,
            dose: w.dose,
            cell_count: w.cell_count,
            viability_ratio: viability,
            mahalanobis_distance: raw_mahal[idx],
            cosine_distance: raw_cos[idx],
            euclidean_distance: raw_euc[idx],
            primary_distance: primary,
            phenotypically_active,
            is_cytotoxic,
            classification,
        });
    }

    let (y_title, y_units) = match config.distance_metric {
        MorphologicalDistanceMetric::Mahalanobis => (
            "Morphological Mahalanobis Distance from DMSO".to_string(),
            Some("Mahalanobis D".to_string()),
        ),
        MorphologicalDistanceMetric::Cosine => (
            "Morphological Cosine Distance from DMSO".to_string(),
            Some("1 - cos".to_string()),
        ),
        MorphologicalDistanceMetric::Euclidean => (
            "Morphological Euclidean Distance from DMSO".to_string(),
            Some("L2 distance".to_string()),
        ),
    };

    // Per-perturbation toxicity summary, 4PL Hill EC50/IC50 fits, and SigCurveTable export
    let mut perturbations = Vec::with_capacity(pert_well_indices.len());
    for (pert_id, idxs) in &pert_well_indices {
        let mut viable_well_count = 0usize;
        let mut cytotoxic_well_count = 0usize;
        let mut viable_bioactive_well_count = 0usize;
        let mut max_phenotypic_distance = 0.0_f64;
        let mut max_viable_phenotypic_distance = 0.0_f64;
        let mut min_viability_ratio = f64::INFINITY;

        let mut phen_doses: Vec<f64> = Vec::new();
        let mut phen_resps: Vec<f64> = Vec::new();
        let mut viab_doses: Vec<f64> = Vec::new();
        let mut viab_resps: Vec<f64> = Vec::new();

        // Collect dose-binned observations for SigCurveTable export (ordered by bit-exact dose)
        let mut dose_obs: Vec<(f64, f64, f64)> = Vec::new();

        for &i in idxs {
            let wr = &well_reports[i];
            if wr.primary_distance > max_phenotypic_distance {
                max_phenotypic_distance = wr.primary_distance;
            }
            if wr.viability_ratio < min_viability_ratio {
                min_viability_ratio = wr.viability_ratio;
            }
            if wr.is_cytotoxic {
                cytotoxic_well_count += 1;
            } else {
                viable_well_count += 1;
                if wr.primary_distance > max_viable_phenotypic_distance {
                    max_viable_phenotypic_distance = wr.primary_distance;
                }
                if wr.phenotypically_active {
                    viable_bioactive_well_count += 1;
                }
            }

            if let Some(d) = wr.dose {
                dose_obs.push((d, wr.primary_distance, wr.viability_ratio));
                if !config.fit_viable_doses_only || !wr.is_cytotoxic {
                    phen_doses.push(d);
                    phen_resps.push(wr.primary_distance);
                }
                viab_doses.push(d);
                viab_resps.push(wr.viability_ratio);
            }
        }
        if !min_viability_ratio.is_finite() {
            min_viability_ratio = 1.0;
        }

        // Optional vehicle anchor at dose = 0.0 when perturbation has positive doses but no 0-dose well
        let has_zero_phen = phen_doses.contains(&0.0);
        if config.include_dmso_zero_dose && !phen_doses.is_empty() && !has_zero_phen {
            phen_doses.push(0.0);
            phen_resps.push(dmso_distance_median);
        }
        let has_zero_viab = viab_doses.contains(&0.0);
        if config.include_dmso_zero_dose && !viab_doses.is_empty() && !has_zero_viab {
            viab_doses.push(0.0);
            viab_resps.push(1.0);
        }

        let phenotypic_fit = if !phen_doses.is_empty() {
            let fit = fit_hill_4pl_with_grid(
                &phen_doses,
                &phen_resps,
                true,
                config.sigcurve_grid_points,
            )?;
            if fit.identifiable {
                Some(fit)
            } else {
                None
            }
        } else {
            None
        };

        // Only fit viability IC50 when viability exhibits a real drop (>= 0.15)
        let viab_min = viab_resps.iter().copied().fold(f64::INFINITY, f64::min);
        let viab_max = viab_resps.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let viability_fit = if !viab_doses.is_empty() && (viab_max - viab_min) >= 0.15 {
            let fit = fit_hill_4pl_with_grid(
                &viab_doses,
                &viab_resps,
                false,
                config.sigcurve_grid_points,
            )?;
            if fit.identifiable {
                Some(fit)
            } else {
                None
            }
        } else {
            None
        };

        let selectivity_index = match (&phenotypic_fit, &viability_fit) {
            (Some(pf), Some(vf)) if pf.ec50 > 0.0 && vf.ec50 > 0.0 => Some(vf.ec50 / pf.ec50),
            _ => None,
        };

        let overall_classification = if viable_bioactive_well_count > 0 {
            PhenotypicToxicityClass::ViableBioactive
        } else if cytotoxic_well_count > 0 {
            PhenotypicToxicityClass::Cytotoxic
        } else {
            PhenotypicToxicityClass::Inactive
        };

        // Aggregate sorted dose levels for clean SigCurve XY table export
        dose_obs.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut grouped_doses: Vec<(f64, Vec<f64>, Vec<f64>)> = Vec::new();
        for (d, dist, viab) in dose_obs {
            if let Some(last) = grouped_doses.last_mut() {
                if det_fabs(d - last.0) <= 1e-12 * d.max(1.0) {
                    last.1.push(dist);
                    last.2.push(viab);
                    continue;
                }
            }
            grouped_doses.push((d, vec![dist], vec![viab]));
        }

        let dose_count = grouped_doses.len();
        let mut row_titles = Vec::with_capacity(dose_count);
        let mut col_dose = Vec::with_capacity(dose_count);
        let mut col_obs_dist = Vec::with_capacity(dose_count);
        let mut col_fit_dist = Vec::with_capacity(dose_count);
        let mut col_obs_viab = Vec::with_capacity(dose_count);
        let mut col_fit_viab = Vec::with_capacity(dose_count);

        for (d, dists, viabs) in &grouped_doses {
            row_titles.push(format!("{d}"));
            col_dose.push(Some(*d));
            col_obs_dist.push(mean_std_f64(dists).map(|(m, _)| m));
            col_fit_dist.push(
                phenotypic_fit.as_ref().map(|f| {
                    eval_hill_4pl(*d, f.bottom, f.top, f.ec50, f.hill_slope, f.increasing)
                }),
            );
            col_obs_viab.push(mean_std_f64(viabs).map(|(m, _)| m));
            col_fit_viab.push(
                viability_fit.as_ref().map(|f| {
                    eval_hill_4pl(*d, f.bottom, f.top, f.ec50, f.hill_slope, f.increasing)
                }),
            );
        }

        let sigcurve_table = SigCurveTable {
            id: format!("cell_painting_dose_response_{pert_id}"),
            title: format!("Cell Painting Dose-Response: {pert_id}"),
            y_title: y_title.clone(),
            y_units: y_units.clone(),
            kind: "xy".to_string(),
            row_titles,
            columns: vec![
                SigCurveColumn {
                    id: "dose".to_string(),
                    name: "Dose".to_string(),
                    values: col_dose,
                },
                SigCurveColumn {
                    id: "observed_morphological_distance".to_string(),
                    name: "Observed Morphological Distance".to_string(),
                    values: col_obs_dist,
                },
                SigCurveColumn {
                    id: "fitted_4pl_morphological_distance".to_string(),
                    name: "4PL Hill Fit (Morphological Distance)".to_string(),
                    values: col_fit_dist,
                },
                SigCurveColumn {
                    id: "relative_viability".to_string(),
                    name: "Relative Viability (vs DMSO)".to_string(),
                    values: col_obs_viab,
                },
                SigCurveColumn {
                    id: "fitted_4pl_viability".to_string(),
                    name: "4PL Hill Fit (Relative Viability)".to_string(),
                    values: col_fit_viab,
                },
            ],
        };

        perturbations.push(PerturbationDoseResponse {
            perturbation_id: pert_id.clone(),
            dose_count,
            well_count: idxs.len(),
            viable_well_count,
            cytotoxic_well_count,
            viable_bioactive_well_count,
            max_phenotypic_distance,
            max_viable_phenotypic_distance,
            min_viability_ratio,
            overall_classification,
            phenotypic_fit,
            viability_fit,
            selectivity_index,
            sigcurve_table,
        });
    }

    Ok(MorphologicalDoseResponseReport {
        distance_metric: config.distance_metric,
        dmso_well_count: ctrl_indices.len(),
        dmso_distance_median,
        dmso_distance_mad_sigma,
        active_distance_threshold,
        cytotoxicity_viability_threshold: config.cytotoxicity_viability_threshold,
        wells: well_reports,
        perturbations,
    })
}

// ---------------------------------------------------------------------------
// Pillar 5: Local Phenotypic Similarity Retrieval (JUMP-CP Compact Index)
// ---------------------------------------------------------------------------

/// Ranking metric for local morphological atlas lookup.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AtlasSimilarityMetric {
    #[default]
    Cosine,
    Pearson,
    /// Arithmetic mean of cosine similarity and Pearson correlation.
    CombinedMean,
}

/// Reference perturbation entry in a local morphological atlas (e.g. JUMP-CP compact index).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologicalAtlasEntry {
    pub perturbation_id: String,
    pub name: String,
    pub perturbation_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moa: Option<String>,
    pub profile: Vec<f64>,
}

/// Configuration for `search_morphological_atlas`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasSearchConfig {
    pub top_k_similar: usize,
    pub top_k_reversing: usize,
    pub metric: AtlasSimilarityMetric,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub exclude_self_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_similarity: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_reversing_similarity: Option<f64>,
}

impl Default for AtlasSearchConfig {
    fn default() -> Self {
        Self {
            top_k_similar: 10,
            top_k_reversing: 10,
            metric: AtlasSimilarityMetric::Cosine,
            exclude_self_id: None,
            min_similarity: None,
            max_reversing_similarity: Some(0.0),
        }
    }
}

/// Single ranked match or reversing candidate returned by `search_morphological_atlas`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasMatch {
    pub rank: usize,
    pub perturbation_id: String,
    pub name: String,
    pub perturbation_type: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moa: Option<String>,
    pub cosine_similarity: f64,
    pub pearson_correlation: f64,
    pub ranking_score: f64,
}

/// Nearest-neighbor phenotypic similarity & opposite-direction reversal lookup report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AtlasSearchResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub query_id: Option<String>,
    pub atlas_size: usize,
    pub feature_dim: usize,
    pub metric: AtlasSimilarityMetric,
    pub top_similar: Vec<AtlasMatch>,
    pub top_reversing: Vec<AtlasMatch>,
}

/// Perform local cosine + Pearson nearest-neighbor retrieval against a reference perturbation
/// library (e.g. JUMP-CP compact index), returning both top matching compounds/genes and
/// opposite-direction phenotypic reversing candidates.
pub fn search_morphological_atlas(
    query_profile: &[f64],
    query_id: Option<&str>,
    atlas: &[MorphologicalAtlasEntry],
    config: &AtlasSearchConfig,
) -> EngineResult<AtlasSearchResult> {
    if query_profile.is_empty() {
        return Err(EngineError::EmptyData(
            "query_profile must not be empty".into(),
        ));
    }
    if atlas.is_empty() {
        return Err(EngineError::EmptyData("atlas must not be empty".into()));
    }
    if query_profile.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "query_profile contains non-finite values".into(),
        ));
    }
    if let Some(m) = config.min_similarity {
        if !m.is_finite() {
            return Err(EngineError::InvalidInput(
                "min_similarity must be finite".into(),
            ));
        }
    }
    if let Some(m) = config.max_reversing_similarity {
        if !m.is_finite() {
            return Err(EngineError::InvalidInput(
                "max_reversing_similarity must be finite".into(),
            ));
        }
    }

    let dim = query_profile.len();
    let mut scored: Vec<AtlasMatch> = Vec::with_capacity(atlas.len());

    for (idx, entry) in atlas.iter().enumerate() {
        if entry.profile.len() != dim {
            return Err(EngineError::DimensionMismatch {
                expected: dim.to_string(),
                actual: entry.profile.len().to_string(),
            });
        }
        if entry.profile.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "atlas entry {idx} ('{}') contains non-finite values",
                entry.perturbation_id
            )));
        }
        if let Some(ref excl) = config.exclude_self_id {
            if &entry.perturbation_id == excl {
                continue;
            }
        }

        let cos = cosine_similarity_f64(query_profile, &entry.profile);
        let pearson = pearson_correlation_f64(query_profile, &entry.profile);
        let ranking_score = match config.metric {
            AtlasSimilarityMetric::Cosine => cos,
            AtlasSimilarityMetric::Pearson => pearson,
            AtlasSimilarityMetric::CombinedMean => 0.5 * (cos + pearson),
        };

        scored.push(AtlasMatch {
            rank: 0,
            perturbation_id: entry.perturbation_id.clone(),
            name: entry.name.clone(),
            perturbation_type: entry.perturbation_type.clone(),
            moa: entry.moa.clone(),
            cosine_similarity: cos,
            pearson_correlation: pearson,
            ranking_score,
        });
    }

    // Top similar (descending ranking_score, tie-break by perturbation_id ascending)
    let mut top_similar: Vec<AtlasMatch> = scored
        .iter()
        .filter(|m| config.min_similarity.is_none_or(|th| m.ranking_score >= th))
        .cloned()
        .collect();
    top_similar.sort_by(|a, b| {
        b.ranking_score
            .total_cmp(&a.ranking_score)
            .then_with(|| a.perturbation_id.cmp(&b.perturbation_id))
    });
    top_similar.truncate(config.top_k_similar);
    for (i, m) in top_similar.iter_mut().enumerate() {
        m.rank = i + 1;
    }

    // Top opposite-direction reversing candidates (most negative ranking_score first)
    let mut top_reversing: Vec<AtlasMatch> = scored
        .iter()
        .filter(|m| {
            config
                .max_reversing_similarity
                .is_none_or(|th| m.ranking_score <= th)
        })
        .cloned()
        .collect();
    top_reversing.sort_by(|a, b| {
        a.ranking_score
            .total_cmp(&b.ranking_score)
            .then_with(|| a.perturbation_id.cmp(&b.perturbation_id))
    });
    top_reversing.truncate(config.top_k_reversing);
    for (i, m) in top_reversing.iter_mut().enumerate() {
        m.rank = i + 1;
    }

    Ok(AtlasSearchResult {
        query_id: query_id.map(|s| s.to_string()),
        atlas_size: atlas.len(),
        feature_dim: dim,
        metric: config.metric,
        top_similar,
        top_reversing,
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

    #[test]
    fn test_jacobi_symmetric_eigen_orthogonality_and_reconstruction() {
        let d = 5usize;
        // Symmetric positive-definite test matrix with strong off-diagonal correlation
        let sym = vec![
            4.2, 1.8, -0.7, 0.9, 0.4, 1.8, 3.5, 1.1, -0.3, 0.6, -0.7, 1.1, 2.8, 0.8, -0.5, 0.9,
            -0.3, 0.8, 2.1, 0.7, 0.4, 0.6, -0.5, 0.7, 1.9,
        ];
        let (evals, u, sweeps, max_off) = jacobi_symmetric_eigen(&sym, d, 100).unwrap();
        assert!(sweeps > 0 && sweeps <= 100);
        assert!(max_off < 1e-12, "max_off too large: {max_off}");
        for w in evals.windows(2) {
            assert!(w[0] >= w[1], "eigenvalues must be descending: {:?}", evals);
        }

        // Verify U^T U == I
        for i in 0..d {
            for j in 0..d {
                let mut dot = 0.0;
                for k in 0..d {
                    dot += u[k * d + i] * u[k * d + j];
                }
                let expected = if i == j { 1.0 } else { 0.0 };
                assert!(
                    det_fabs(dot - expected) < 1e-11,
                    "U^T U[{i},{j}] = {dot}, expected {expected}"
                );
            }
        }

        // Verify U diag(evals) U^T == sym
        for i in 0..d {
            for j in 0..d {
                let mut recon = 0.0;
                for k in 0..d {
                    recon += u[i * d + k] * evals[k] * u[j * d + k];
                }
                assert!(
                    det_fabs(recon - sym[i * d + j]) < 1e-11,
                    "recon[{i},{j}] = {recon}, expected {}",
                    sym[i * d + j]
                );
            }
        }
    }

    #[test]
    fn test_aggregate_well_profiles_multi_compartment_viability_and_qc() {
        let mut cells = Vec::new();
        // Plate 1 DMSO well A1: 40 cells
        for i in 0..40 {
            let mut comps = BTreeMap::new();
            comps.insert(
                CellCompartment::Nucleus,
                vec![10.0 + (i as f64) * 0.1, 20.0],
            );
            comps.insert(
                CellCompartment::Cytoplasm,
                vec![50.0, 60.0 + (i as f64) * 0.2],
            );
            comps.insert(CellCompartment::Ring, vec![5.0]);
            comps.insert(CellCompartment::DeepEmbedding, vec![0.1, -0.2, 0.3]);
            cells.push(SingleCellFeatures {
                plate_id: "P1".into(),
                well_id: "A1".into(),
                perturbation_id: "DMSO".into(),
                role: WellRole::NegativeControl,
                dose: Some(0.0),
                compartments: comps,
            });
        }
        // Plate 1 DMSO well A2: 40 cells
        for i in 0..40 {
            let mut comps = BTreeMap::new();
            comps.insert(
                CellCompartment::Nucleus,
                vec![10.5 + (i as f64) * 0.1, 20.5],
            );
            comps.insert(
                CellCompartment::Cytoplasm,
                vec![51.0, 60.5 + (i as f64) * 0.2],
            );
            comps.insert(CellCompartment::Ring, vec![5.2]);
            comps.insert(CellCompartment::DeepEmbedding, vec![0.12, -0.18, 0.31]);
            cells.push(SingleCellFeatures {
                plate_id: "P1".into(),
                well_id: "A2".into(),
                perturbation_id: "DMSO".into(),
                role: WellRole::NegativeControl,
                dose: Some(0.0),
                compartments: comps,
            });
        }
        // Plate 1 toxic / low-cell-count well B1: only 8 cells (viability = 8/40 = 0.20)
        for i in 0..8 {
            let mut comps = BTreeMap::new();
            comps.insert(CellCompartment::Nucleus, vec![30.0 + (i as f64), 40.0]);
            comps.insert(CellCompartment::Cytoplasm, vec![12.0, 15.0]);
            comps.insert(CellCompartment::Ring, vec![1.0]);
            comps.insert(CellCompartment::DeepEmbedding, vec![-0.8, 0.9, -0.5]);
            cells.push(SingleCellFeatures {
                plate_id: "P1".into(),
                well_id: "B1".into(),
                perturbation_id: "TOXIN_X".into(),
                role: WellRole::Sample,
                dose: Some(10.0),
                compartments: comps,
            });
        }

        let cfg = WellAggregationConfig {
            method: ProfileAggregationMethod::Median,
            min_cell_count: 20,
            min_viability_ratio: 0.50,
            ..WellAggregationConfig::default()
        };
        let rep = aggregate_well_profiles(&cells, &cfg).unwrap();
        assert_eq!(rep.total_cells, 88);
        assert_eq!(rep.total_wells, 3);
        assert_eq!(rep.feature_dim, 8);
        assert_eq!(rep.flagged_low_cell_count_wells, 1);
        assert_eq!(rep.flagged_low_viability_wells, 1);
        assert_eq!(rep.compartment_ranges[&CellCompartment::Nucleus], (0, 2));
        assert_eq!(rep.compartment_ranges[&CellCompartment::Cytoplasm], (2, 4));
        assert_eq!(rep.compartment_ranges[&CellCompartment::Ring], (4, 5));
        assert_eq!(
            rep.compartment_ranges[&CellCompartment::DeepEmbedding],
            (5, 8)
        );
        assert!((rep.plate_dmso_median_cell_count["P1"] - 40.0).abs() < 1e-12);

        let b1 = rep.wells.iter().find(|w| w.well_id == "B1").unwrap();
        assert_eq!(b1.cell_count, 8);
        assert!((b1.viability_ratio - 0.20).abs() < 1e-12);
        assert!(b1.low_cell_count_flag);
        assert!(b1.low_viability_flag);
        assert!((b1.features[0] - 33.5).abs() < 1e-12);
    }

    #[test]
    fn test_two_plate_zca_sphering_batch_removal_and_perturbation_map() {
        // Synthetic 2-plate Cell Painting screen (10 raw features: 9 active + 1 constant zero-var)
        // Plate 2 has a large additive batch offset + multiplicative scale shift, PLUS both plates
        // share a strong correlated nuisance factor across features 0..5.
        let mut rng = deterministic_rng(20260701);
        let dim = 10usize;
        let plate_offsets = [
            vec![0.0; dim],
            vec![12.0, -8.5, 15.0, 6.0, -10.0, 9.0, 4.5, -7.0, 11.0, 0.0],
        ];
        let plate_scales = [
            vec![1.0; dim],
            vec![2.2, 0.6, 1.8, 2.5, 0.7, 1.9, 1.4, 0.8, 2.1, 1.0],
        ];
        // Correlated technical nuisance vector in features 0..5
        let nuisance_dir = [1.0, 0.95, -0.9, 0.85, -0.8, 0.0, 0.0, 0.0, 0.0, 0.0];

        // True bioactive signatures orthogonal to dominant nuisance direction
        let bio_a = [0.0, 0.0, 0.0, 0.0, 0.0, 5.5, -4.8, 3.2, 2.1, 0.0];
        let bio_b = [0.0, 0.0, 0.0, 0.0, 0.0, -4.2, 2.0, 5.8, -4.5, 0.0];

        let mut make_well = |plate_idx: usize,
                             well_id: &str,
                             pert_id: &str,
                             role: WellRole,
                             signal: &[f64]|
         -> WellProfile {
            let tech_factor = 4.5 * crate::math::next_normal_f64(&mut rng);
            let mut feats = vec![0.0_f64; dim];
            for j in 0..9 {
                let base = signal[j]
                    + tech_factor * nuisance_dir[j]
                    + 0.35 * crate::math::next_normal_f64(&mut rng);
                feats[j] = plate_offsets[plate_idx][j] + plate_scales[plate_idx][j] * base;
            }
            // Feature 9 is constant zero-variance (must be pruned!)
            feats[9] = 7.0;
            WellProfile {
                plate_id: format!("PLATE_{}", plate_idx + 1),
                well_id: well_id.to_string(),
                perturbation_id: pert_id.to_string(),
                role,
                dose: if role == WellRole::NegativeControl {
                    Some(0.0)
                } else {
                    Some(1.0)
                },
                cell_count: 200,
                viability_ratio: 1.0,
                low_cell_count_flag: false,
                low_viability_flag: false,
                features: feats,
            }
        };

        let mut raw_wells = Vec::new();
        for p in 0..2 {
            // 20 DMSO controls per plate (40 total) for well-conditioned 9D ZCA covariance
            for c in 0..20 {
                raw_wells.push(make_well(
                    p,
                    &format!("A{}", c + 1),
                    "DMSO",
                    WellRole::NegativeControl,
                    &[0.0; 10],
                ));
            }
            // 2 replicates per plate (4 total across 2 plates) for 2 bioactive hits
            for r in 0..2 {
                raw_wells.push(make_well(
                    p,
                    &format!("B{}", r + 1),
                    "BIOACTIVE_A",
                    WellRole::Sample,
                    &bio_a,
                ));
                raw_wells.push(make_well(
                    p,
                    &format!("C{}", r + 1),
                    "BIOACTIVE_B",
                    WellRole::Sample,
                    &bio_b,
                ));
            }
            // 2 replicates per plate (4 total) for 4 inactive compounds (pure DMSO noise)
            for inact in 0..4 {
                for r in 0..2 {
                    raw_wells.push(make_well(
                        p,
                        &format!("D{}", inact * 2 + r + 1),
                        &format!("INACTIVE_{}", inact + 1),
                        WellRole::Sample,
                        &[0.0; 10],
                    ));
                }
            }
        }

        // Measure raw cross-plate DMSO centroid shift before batch correction
        let mean_vec = |ws: &[&WellProfile], d: usize| -> Vec<f64> {
            let mut m = vec![0.0; d];
            for w in ws {
                for j in 0..d {
                    m[j] += w.features[j] / (ws.len() as f64);
                }
            }
            m
        };
        let p1_raw_dmso: Vec<&WellProfile> = raw_wells
            .iter()
            .filter(|w| w.plate_id == "PLATE_1" && w.role == WellRole::NegativeControl)
            .collect();
        let p2_raw_dmso: Vec<&WellProfile> = raw_wells
            .iter()
            .filter(|w| w.plate_id == "PLATE_2" && w.role == WellRole::NegativeControl)
            .collect();
        let m1_raw = mean_vec(&p1_raw_dmso, dim);
        let m2_raw = mean_vec(&p2_raw_dmso, dim);
        let raw_plate_shift: f64 = det_sqrt(
            m1_raw
                .iter()
                .zip(m2_raw.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum(),
        );
        assert!(raw_plate_shift > 20.0, "raw batch shift should be large");

        // Run MAD normalization + ZCA sphering
        let names: Vec<String> = (0..dim).map(|j| format!("cp_feat_{j}")).collect();
        let sphere_cfg = PlateSpheringConfig {
            zca_regularization: 1e-2,
            ..PlateSpheringConfig::default()
        };
        let norm = normalize_and_sphere_plates(&raw_wells, Some(&names), &sphere_cfg).unwrap();

        // Zero-variance feature 9 must be pruned
        assert_eq!(norm.original_feature_dim, 10);
        assert_eq!(norm.kept_feature_dim, 9);
        assert_eq!(norm.pruned_feature_indices, vec![9]);
        assert_eq!(norm.pruned_feature_names, vec!["cp_feat_9".to_string()]);

        // Cross-plate DMSO shift must collapse near zero after normalization & sphering
        let p1_sph_dmso: Vec<&WellProfile> = norm
            .wells
            .iter()
            .filter(|w| w.plate_id == "PLATE_1" && w.role == WellRole::NegativeControl)
            .collect();
        let p2_sph_dmso: Vec<&WellProfile> = norm
            .wells
            .iter()
            .filter(|w| w.plate_id == "PLATE_2" && w.role == WellRole::NegativeControl)
            .collect();
        let m1_sph = mean_vec(&p1_sph_dmso, norm.kept_feature_dim);
        let m2_sph = mean_vec(&p2_sph_dmso, norm.kept_feature_dim);
        let sph_plate_shift: f64 = det_sqrt(
            m1_sph
                .iter()
                .zip(m2_sph.iter())
                .map(|(a, b)| (a - b) * (a - b))
                .sum(),
        );
        assert!(
            sph_plate_shift < 1.5,
            "sphered plate shift should collapse near 0, got {sph_plate_shift} (raw {raw_plate_shift})"
        );

        // Verify control covariance is strongly whitened:
        // Under regularized ZCA W = (Sigma + eps*I)^(-1/2), W * Sigma * W = U diag(lambda/(lambda+eps)) U^T,
        // which reduces near-unit nuisance correlations (~0.99) sharply while preserving exact
        // W * (Sigma + eps*I) * W = I.
        let ctrl_rows: Vec<&[f64]> = norm
            .wells
            .iter()
            .filter(|w| w.role == WellRole::NegativeControl)
            .map(|w| w.features.as_slice())
            .collect();
        let (_, cov_after) = compute_mean_and_covariance(&ctrl_rows, norm.kept_feature_dim);
        let kd = norm.kept_feature_dim;
        let mut max_off_cov = 0.0_f64;
        for i in 0..kd {
            for j in (i + 1)..kd {
                max_off_cov = max_off_cov.max(det_fabs(cov_after[i * kd + j]));
            }
        }
        assert!(
            max_off_cov < 0.25,
            "ZCA sphering should strongly reduce off-diagonal control correlation, max_off={max_off_cov}"
        );
        // With tiny regularization eps = 1e-4, off-diagonal covariance collapses below 0.05.
        let tight_cfg = PlateSpheringConfig {
            zca_regularization: 1e-4,
            ..PlateSpheringConfig::default()
        };
        let norm_tight = normalize_and_sphere_plates(&raw_wells, Some(&names), &tight_cfg).unwrap();
        let ctrl_tight: Vec<&[f64]> = norm_tight
            .wells
            .iter()
            .filter(|w| w.role == WellRole::NegativeControl)
            .map(|w| w.features.as_slice())
            .collect();
        let (_, cov_tight) = compute_mean_and_covariance(&ctrl_tight, norm_tight.kept_feature_dim);
        let mut max_off_tight = 0.0_f64;
        for i in 0..kd {
            for j in (i + 1)..kd {
                max_off_tight = max_off_tight.max(det_fabs(cov_tight[i * kd + j]));
            }
        }
        assert!(
            max_off_tight < 0.05,
            "low-eps ZCA sphering should whiten off-diagonal control covariance < 0.05, got {max_off_tight}"
        );

        // Run JUMP-CP mAP hit calling
        let map_cfg = PerturbationMapConfig {
            n_permutations: 1000,
            seed: 1337,
            fdr_alpha: 0.05,
            ..PerturbationMapConfig::default()
        };
        let map_rep = compute_perturbation_map(&norm.wells, &map_cfg).unwrap();
        let map_rep_repeat = compute_perturbation_map(&norm.wells, &map_cfg).unwrap();
        // 0-bit determinism check
        assert_eq!(map_rep, map_rep_repeat);

        let score_a = map_rep
            .perturbations
            .iter()
            .find(|p| p.perturbation_id == "BIOACTIVE_A")
            .unwrap();
        let score_b = map_rep
            .perturbations
            .iter()
            .find(|p| p.perturbation_id == "BIOACTIVE_B")
            .unwrap();
        assert!(
            score_a.map_score > 0.90 && score_a.q_value < 0.05 && score_a.is_hit,
            "BIOACTIVE_A should be a strong hit: {:?}",
            score_a
        );
        assert!(
            score_b.map_score > 0.90 && score_b.q_value < 0.05 && score_b.is_hit,
            "BIOACTIVE_B should be a strong hit: {:?}",
            score_b
        );
        assert!(
            score_a.mean_replicate_cosine > 0.90,
            "cross-plate replicate cosine for BIOACTIVE_A should exceed 0.90, got {}",
            score_a.mean_replicate_cosine
        );

        for inact in 1..=4 {
            let pid = format!("INACTIVE_{inact}");
            let sc = map_rep
                .perturbations
                .iter()
                .find(|p| p.perturbation_id == pid)
                .unwrap();
            assert!(
                !sc.is_hit && sc.q_value > 0.05 && sc.map_score < 0.70,
                "{pid} should stay near null, got {:?}",
                sc
            );
        }
    }

    #[test]
    fn test_toxicity_separation_and_hill_4pl_ec50_recovery_with_sigcurve() {
        let mut rng = deterministic_rng(20260702);
        let dim = 6usize;
        let mut wells = Vec::new();

        // 12 DMSO negative control wells (~200 cells each, small isotropic noise)
        for i in 0..12 {
            let feats: Vec<f64> = (0..dim)
                .map(|_| 0.15 * crate::math::next_normal_f64(&mut rng))
                .collect();
            wells.push(WellProfile {
                plate_id: "P1".into(),
                well_id: format!("A{}", i + 1),
                perturbation_id: "DMSO".into(),
                role: WellRole::NegativeControl,
                dose: Some(0.0),
                cell_count: 200,
                viability_ratio: 1.0,
                low_cell_count_flag: false,
                low_viability_flag: false,
                features: feats,
            });
        }

        // True viable bioactive drug with exact 4PL Hill response along unit direction e_0
        // True phenotypic EC50 = 0.50 uM, Hill slope = 1.6, top displacement = 12.0 * sigma
        let true_ec50 = 0.50_f64;
        let true_hill = 1.6_f64;
        let true_viab_ic50 = 15.0_f64;
        let doses = [0.005, 0.015, 0.05, 0.15, 0.5, 1.5, 5.0, 15.0, 50.0];

        // Compute exact DMSO precision scale so displacement magnitude matches true Hill curve cleanly
        let ctrl_rows: Vec<&[f64]> = wells.iter().map(|w| w.features.as_slice()).collect();
        let (mu, cov) = compute_mean_and_covariance(&ctrl_rows, dim);
        let reg = 1e-2_f64;
        let sd0 = det_sqrt(cov[0] + reg);

        for (di, &dose) in doses.iter().enumerate() {
            let target_dist = eval_hill_4pl(dose, 0.0, 18.0, true_ec50, true_hill, true);
            let viab = eval_hill_4pl(dose, 0.05, 1.0, true_viab_ic50, 2.0, false);
            let cell_count = (viab * 200.0) as usize;
            let mut feats = mu.clone();
            // Shift along feature 0 in control-whitened units so Mahalanobis distance == target_dist
            feats[0] += target_dist * sd0;
            wells.push(WellProfile {
                plate_id: "P1".into(),
                well_id: format!("B{}", di + 1),
                perturbation_id: "ON_TARGET_DRUG".into(),
                role: WellRole::Sample,
                dose: Some(dose),
                cell_count,
                viability_ratio: (cell_count as f64) / 200.0,
                low_cell_count_flag: cell_count < 20,
                low_viability_flag: viab < 0.50,
                features: feats,
            });
        }

        // Pure cytotoxic compound: kills cells (cell_count = 16 -> viability 0.08)
        let mut tox_feats = mu.clone();
        tox_feats[1] += 20.0 * det_sqrt(cov[dim + 1] + reg);
        wells.push(WellProfile {
            plate_id: "P1".into(),
            well_id: "C1".into(),
            perturbation_id: "PURE_CYTOTOXIN".into(),
            role: WellRole::Sample,
            dose: Some(10.0),
            cell_count: 16,
            viability_ratio: 0.08,
            low_cell_count_flag: true,
            low_viability_flag: true,
            features: tox_feats,
        });

        // Inactive compound: viable and near DMSO
        wells.push(WellProfile {
            plate_id: "P1".into(),
            well_id: "D1".into(),
            perturbation_id: "INACTIVE_CMPD".into(),
            role: WellRole::Sample,
            dose: Some(10.0),
            cell_count: 198,
            viability_ratio: 0.99,
            low_cell_count_flag: false,
            low_viability_flag: false,
            features: mu.clone(),
        });

        let dr_cfg = DoseResponseConfig {
            distance_metric: MorphologicalDistanceMetric::Mahalanobis,
            covariance_regularization: reg,
            cytotoxicity_viability_threshold: 0.50,
            include_dmso_zero_dose: false,
            ..DoseResponseConfig::default()
        };
        let dr = compute_morphological_dose_response(&wells, &dr_cfg).unwrap();

        // Cytotoxic well cleanly flagged
        let tox_well = dr.wells.iter().find(|w| w.well_id == "C1").unwrap();
        assert!(tox_well.is_cytotoxic);
        assert_eq!(tox_well.classification, PhenotypicToxicityClass::Cytotoxic);

        let tox_pert = dr
            .perturbations
            .iter()
            .find(|p| p.perturbation_id == "PURE_CYTOTOXIN")
            .unwrap();
        assert_eq!(
            tox_pert.overall_classification,
            PhenotypicToxicityClass::Cytotoxic
        );

        let inact_pert = dr
            .perturbations
            .iter()
            .find(|p| p.perturbation_id == "INACTIVE_CMPD")
            .unwrap();
        assert_eq!(
            inact_pert.overall_classification,
            PhenotypicToxicityClass::Inactive
        );

        // On-target drug: ViableBioactive, EC50 recovered within < 5%, wide selectivity window, SigCurve exported
        let drug_pert = dr
            .perturbations
            .iter()
            .find(|p| p.perturbation_id == "ON_TARGET_DRUG")
            .unwrap();
        assert_eq!(
            drug_pert.overall_classification,
            PhenotypicToxicityClass::ViableBioactive
        );
        let pfit = drug_pert
            .phenotypic_fit
            .as_ref()
            .expect("phenotypic 4PL fit must exist");
        assert!(pfit.converged && pfit.identifiable);
        let rel_err = det_fabs(pfit.ec50 - true_ec50) / true_ec50;
        assert!(
            rel_err < 0.05,
            "EC50 recovery error {:.2}% exceeds 5% (got {}, true {})",
            rel_err * 100.0,
            pfit.ec50,
            true_ec50
        );
        assert!(
            pfit.r_squared > 0.99,
            "R^2 should be > 0.99, got {}",
            pfit.r_squared
        );

        let si = drug_pert
            .selectivity_index
            .expect("selectivity_index should be computed when both EC50 and IC50 exist");
        assert!(
            si > 15.0,
            "selectivity index (IC50/EC50) should be > 15, got {si}"
        );

        // Verify SigCurveTable export schema
        let sc = &drug_pert.sigcurve_table;
        assert_eq!(sc.kind, "xy");
        assert_eq!(sc.row_titles.len(), doses.len());
        assert_eq!(sc.columns.len(), 5);
        for col in &sc.columns {
            assert_eq!(col.values.len(), doses.len());
        }
    }

    #[test]
    fn test_search_morphological_atlas_similar_and_reversing_candidates() {
        let query = vec![1.0, -0.8, 0.6, 0.4, -0.9, 0.5];
        let atlas = vec![
            MorphologicalAtlasEntry {
                perturbation_id: "SELF_QUERY".into(),
                name: "Self Compound".into(),
                perturbation_type: "compound".into(),
                moa: Some("Aurora kinase inhibitor".into()),
                profile: query.clone(),
            },
            MorphologicalAtlasEntry {
                perturbation_id: "JUMP_CMPD_AURKB".into(),
                name: "Barasertib".into(),
                perturbation_type: "compound".into(),
                moa: Some("Aurora kinase inhibitor".into()),
                profile: vec![0.98, -0.76, 0.62, 0.38, -0.88, 0.52],
            },
            MorphologicalAtlasEntry {
                perturbation_id: "JUMP_CRISPR_AURKB".into(),
                name: "AURKB_KO".into(),
                perturbation_type: "crispr".into(),
                moa: Some("Aurora kinase B knockout".into()),
                profile: vec![0.90, -0.70, 0.50, 0.30, -0.82, 0.40],
            },
            MorphologicalAtlasEntry {
                perturbation_id: "JUMP_ORTHO".into(),
                name: "Unrelated Compound".into(),
                perturbation_type: "compound".into(),
                moa: Some("HDAC inhibitor".into()),
                profile: vec![0.1, 0.2, 0.1, -0.1, 0.1, -0.2],
            },
            MorphologicalAtlasEntry {
                perturbation_id: "JUMP_REVERSER_1".into(),
                name: "Rescue Agonist".into(),
                perturbation_type: "compound".into(),
                moa: Some("Phenotypic reverser".into()),
                profile: vec![-0.96, 0.81, -0.58, -0.41, 0.89, -0.49],
            },
            MorphologicalAtlasEntry {
                perturbation_id: "JUMP_REVERSER_2".into(),
                name: "Partial Reverser".into(),
                perturbation_type: "orf".into(),
                moa: Some("AURKB overexpression".into()),
                profile: vec![-0.70, 0.55, -0.35, -0.20, 0.60, -0.30],
            },
        ];

        let cfg = AtlasSearchConfig {
            top_k_similar: 2,
            top_k_reversing: 2,
            metric: AtlasSimilarityMetric::CombinedMean,
            exclude_self_id: Some("SELF_QUERY".into()),
            min_similarity: Some(0.5),
            max_reversing_similarity: Some(-0.5),
        };
        let res = search_morphological_atlas(&query, Some("SELF_QUERY"), &atlas, &cfg).unwrap();
        assert_eq!(res.atlas_size, 6);
        assert_eq!(res.feature_dim, 6);
        assert_eq!(res.top_similar.len(), 2);
        assert_eq!(res.top_similar[0].perturbation_id, "JUMP_CMPD_AURKB");
        assert_eq!(res.top_similar[0].rank, 1);
        assert!(res.top_similar[0].cosine_similarity > 0.99);
        assert!(res.top_similar[0].pearson_correlation > 0.99);
        assert_eq!(res.top_similar[1].perturbation_id, "JUMP_CRISPR_AURKB");

        assert_eq!(res.top_reversing.len(), 2);
        assert_eq!(res.top_reversing[0].perturbation_id, "JUMP_REVERSER_1");
        assert_eq!(res.top_reversing[0].rank, 1);
        assert!(res.top_reversing[0].cosine_similarity < -0.99);
        assert!(res.top_reversing[0].pearson_correlation < -0.99);
        assert_eq!(res.top_reversing[1].perturbation_id, "JUMP_REVERSER_2");
    }
}
