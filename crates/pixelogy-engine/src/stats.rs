//! Replicate-Aware SuperPlots, Anti-Pseudoreplication Guard, Exact Parametric/Permutation
//! Inference, and Random-Intercept Linear Mixed-Effects (REML/MLE) Engine.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm` + `ChaCha8Rng` + `BTreeMap`
//! (0-bit drift between native and `wasm32-unknown-unknown`, zero external dependencies).
//!
//! Scientific foundations:
//! - Lord et al. (2020), *J. Cell Biol.* 219(6):e202001064 — SuperPlots & biological replication
//! - Patterson & Thompson (1971); Harville (1974) — Restricted Maximum Likelihood (REML)
//! - Satterthwaite (1946); Fai & Cornelius (1996) — Effective degrees of freedom for LME
//! - Hedges (1981); Cliff (1993) — Small-sample bias-corrected effect sizes & 95% CIs
//! - Phipson & Smyth (2010) — Valid Monte Carlo & exact permutation p-values

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_exp, det_fabs, det_ln, det_log2, det_sqrt, deterministic_rng, deterministic_shuffle,
    mean_std_f64, median_f64, percentile_f64, NeumaierSum, PI, SQRT_2,
};

// ---------------------------------------------------------------------------
// 1. Explicit Experimental Hierarchy Schema
// ---------------------------------------------------------------------------

/// A single quantitative observation carrying its full experimental nesting hierarchy.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchicalObservation {
    pub condition: String,
    pub biological_replicate_id: String,
    #[serde(default)]
    pub technical_replicate_id: Option<String>,
    #[serde(default)]
    pub fov_id: Option<String>,
    #[serde(default)]
    pub object_id: Option<String>,
    pub value: f64,
}

impl HierarchicalObservation {
    /// Construct a hierarchical observation at the `(condition, biological_replicate_id)` level.
    pub fn new(
        condition: impl Into<String>,
        biological_replicate_id: impl Into<String>,
        value: f64,
    ) -> Self {
        Self {
            condition: condition.into(),
            biological_replicate_id: biological_replicate_id.into(),
            technical_replicate_id: None,
            fov_id: None,
            object_id: None,
            value,
        }
    }

    pub fn with_technical_replicate(mut self, id: impl Into<String>) -> Self {
        self.technical_replicate_id = Some(id.into());
        self
    }

    pub fn with_fov(mut self, id: impl Into<String>) -> Self {
        self.fov_id = Some(id.into());
        self
    }

    pub fn with_object(mut self, id: impl Into<String>) -> Self {
        self.object_id = Some(id.into());
        self
    }
}

fn validate_observations(observations: &[HierarchicalObservation]) -> EngineResult<()> {
    if observations.is_empty() {
        return Err(EngineError::EmptyData(
            "hierarchical observations must not be empty".into(),
        ));
    }
    for (idx, obs) in observations.iter().enumerate() {
        if obs.condition.trim().is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "observation[{idx}] has empty condition"
            )));
        }
        if obs.biological_replicate_id.trim().is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "observation[{idx}] has empty biological_replicate_id"
            )));
        }
        if !obs.value.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "observation[{idx}] has non-finite value"
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 2. Exact `libm`-backed Special Functions & Distributions (0-bit native<->WASM)
// ---------------------------------------------------------------------------

/// Lentz's modified continued fraction for the regularized incomplete beta function.
fn betacf(a: f64, b: f64, x: f64) -> f64 {
    const MAX_ITER: usize = 500;
    const EPS: f64 = 1e-14;
    const FPMIN: f64 = 1e-300;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0_f64;
    let mut d = 1.0 - qab * x / qap;
    if det_fabs(d) < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let mf = m as f64;
        let m2 = 2.0 * mf;

        // Even step
        let aa = mf * (b - mf) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if det_fabs(d) < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if det_fabs(c) < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        // Odd step
        let aa = -(a + mf) * (qab + mf) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if det_fabs(d) < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if det_fabs(c) < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if det_fabs(del - 1.0) < EPS {
            break;
        }
    }
    h
}

/// Exact regularized incomplete beta function `I_x(a, b)` for `x in [0, 1]`, `a > 0`, `b > 0`.
pub fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> EngineResult<f64> {
    if !x.is_finite() || !a.is_finite() || !b.is_finite() || a <= 0.0 || b <= 0.0 {
        return Err(EngineError::InvalidInput(
            "regularized_incomplete_beta requires finite x in [0, 1], a > 0, b > 0".into(),
        ));
    }
    if !(0.0..=1.0).contains(&x) {
        return Err(EngineError::InvalidInput(format!(
            "regularized_incomplete_beta x={x} outside [0, 1]"
        )));
    }
    Ok(betai_unchecked(x, a, b))
}

fn betai_unchecked(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let log_bt = libm::lgamma(a + b) - libm::lgamma(a) - libm::lgamma(b)
        + a * det_ln(x)
        + b * det_ln(1.0 - x);
    let bt = if log_bt < -745.0 {
        0.0
    } else {
        det_exp(log_bt)
    };
    let val = if x < (a + 1.0) / (a + b + 2.0) {
        bt * betacf(a, b, x) / a
    } else {
        1.0 - bt * betacf(b, a, 1.0 - x) / b
    };
    val.clamp(0.0, 1.0)
}

/// Standard normal CDF `Phi(z)` via `libm::erfc`.
#[inline]
pub fn normal_cdf(z: f64) -> f64 {
    0.5 * libm::erfc(-z / SQRT_2)
}

/// Standard normal PDF `phi(z)`.
#[inline]
fn normal_pdf(z: f64) -> f64 {
    det_exp(-0.5 * z * z) / det_sqrt(2.0 * PI)
}

/// High-precision standard normal inverse CDF `Phi^{-1}(p)` for `p in (0, 1)`.
/// Acklam rational approximation followed by 2 Halley refinement steps (< 1e-14 error).
pub fn normal_ppf(p: f64) -> EngineResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 {
        return Err(EngineError::InvalidInput(format!(
            "normal_ppf requires p in (0, 1), got {p}"
        )));
    }
    Ok(normal_ppf_unchecked(p))
}

fn normal_ppf_unchecked(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239e0,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838e0,
        -2.549_732_539_343_734e0,
        4.374_664_141_464_968e0,
        2.938_163_982_698_783e0,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996e0,
        3.754_408_661_907_416e0,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let mut z = if p < P_LOW {
        let q = det_sqrt(-2.0 * det_ln(p));
        (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    } else if p <= P_HIGH {
        let q = p - 0.5;
        let r = q * q;
        (((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r + A[5]) * q
            / (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r + B[4]) * r + 1.0)
    } else {
        let q = det_sqrt(-2.0 * det_ln(1.0 - p));
        -(((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q + C[5])
            / ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q + 1.0)
    };

    // Two Halley refinement steps for full f64 precision
    for _ in 0..2 {
        let err = normal_cdf(z) - p;
        let pdf = normal_pdf(z);
        if pdf > 1e-300 {
            let u = err / pdf;
            z -= u / (1.0 + 0.5 * z * u);
        }
    }
    z
}

/// Student-t PDF for arbitrary real `df > 0`.
fn student_t_pdf_unchecked(t: f64, df: f64) -> f64 {
    let log_c = libm::lgamma(0.5 * (df + 1.0)) - libm::lgamma(0.5 * df) - 0.5 * det_ln(df * PI);
    det_exp(log_c - 0.5 * (df + 1.0) * det_ln(1.0 + (t * t) / df))
}

/// Exact two-sided Student-t p-value `P(|T_df| >= |t|)` via regularized incomplete beta.
pub fn student_t_two_sided_p(t: f64, df: f64) -> EngineResult<f64> {
    if !df.is_finite() || df <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "student_t_two_sided_p requires finite df > 0, got {df}"
        )));
    }
    if t.is_nan() {
        return Err(EngineError::InvalidInput(
            "student_t_two_sided_p received NaN t-statistic".into(),
        ));
    }
    Ok(student_t_two_sided_p_unchecked(t, df))
}

fn student_t_two_sided_p_unchecked(t: f64, df: f64) -> f64 {
    if !t.is_finite() {
        return 0.0;
    }
    let at = det_fabs(t);
    if at == 0.0 {
        return 1.0;
    }
    if df > 1e8 {
        return libm::erfc(at / SQRT_2).clamp(0.0, 1.0);
    }
    let x = df / (df + at * at);
    betai_unchecked(x, 0.5 * df, 0.5)
}

/// Exact Student-t cumulative distribution function `P(T_df <= t)`.
pub fn student_t_cdf(t: f64, df: f64) -> EngineResult<f64> {
    if !df.is_finite() || df <= 0.0 || t.is_nan() {
        return Err(EngineError::InvalidInput(
            "student_t_cdf requires non-NaN t and finite df > 0".into(),
        ));
    }
    Ok(student_t_cdf_unchecked(t, df))
}

fn student_t_cdf_unchecked(t: f64, df: f64) -> f64 {
    if t.is_infinite() {
        return if t > 0.0 { 1.0 } else { 0.0 };
    }
    let p_two = student_t_two_sided_p_unchecked(t, df);
    if t >= 0.0 {
        1.0 - 0.5 * p_two
    } else {
        0.5 * p_two
    }
}

/// High-precision Student-t quantile (inverse CDF) `t_{p, df}` for `p in (0, 1)`, `df > 0`.
pub fn student_t_ppf(p: f64, df: f64) -> EngineResult<f64> {
    if !p.is_finite() || p <= 0.0 || p >= 1.0 || !df.is_finite() || df <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "student_t_ppf requires p in (0, 1) and df > 0, got p={p}, df={df}"
        )));
    }
    Ok(student_t_ppf_unchecked(p, df))
}

pub(crate) fn student_t_ppf_unchecked(p: f64, df: f64) -> f64 {
    if det_fabs(p - 0.5) < 1e-16 {
        return 0.0;
    }
    if p < 0.5 {
        return -student_t_ppf_unchecked(1.0 - p, df);
    }
    // Exact closed forms for df = 1 (Cauchy) and df = 2
    if det_fabs(df - 1.0) < 1e-14 {
        return libm::tan(PI * (p - 0.5));
    }
    if det_fabs(df - 2.0) < 1e-14 {
        let a = 2.0 * p - 1.0;
        return a * det_sqrt(2.0 / (1.0 - a * a).max(1e-300));
    }
    if df > 1e8 {
        return normal_ppf_unchecked(p);
    }

    // Cornish-Fisher initial guess
    let z = normal_ppf_unchecked(p);
    let z2 = z * z;
    let g1 = (z * (z2 + 1.0)) / (4.0 * df);
    let g2 = (z * (5.0 * z2 * z2 + 16.0 * z2 + 3.0)) / (96.0 * df * df);
    let mut x = (z + g1 + g2).max(0.0);

    // Guarantee a valid bracket [lo, hi] with cdf(lo) <= p <= cdf(hi)
    let mut lo = 0.0_f64;
    let mut hi = x.max(1.0);
    while student_t_cdf_unchecked(hi, df) < p && hi < 1e12 {
        lo = hi;
        hi *= 2.0;
    }
    if x < lo || x > hi {
        x = 0.5 * (lo + hi);
    }

    // Hybrid safeguarded Newton-Raphson + bisection
    for _ in 0..80 {
        let cdf = student_t_cdf_unchecked(x, df);
        let diff = cdf - p;
        if det_fabs(diff) < 1e-13 {
            break;
        }
        if diff < 0.0 {
            lo = x;
        } else {
            hi = x;
        }
        let pdf = student_t_pdf_unchecked(x, df);
        let cand = if pdf > 1e-300 {
            x - diff / pdf
        } else {
            0.5 * (lo + hi)
        };
        if cand > lo && cand < hi {
            x = cand;
        } else {
            x = 0.5 * (lo + hi);
        }
        if (hi - lo) <= 1e-13 * (1.0 + det_fabs(x)) {
            break;
        }
    }
    x
}

// ---------------------------------------------------------------------------
// 3. SuperPlots Summary & Pseudoreplication Guard
// ---------------------------------------------------------------------------

/// Severity level for an automated pseudoreplication / study-design guard flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GuardSeverity {
    Info,
    Warning,
    Error,
}

/// Specific anti-pseudoreplication or experimental-hierarchy diagnostic flag.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PseudoreplicationFlagKind {
    SingleReplicateOnly,
    InsufficientBiologicalReplicates,
    UnequalReplicatePooling,
    CellLevelInferenceAttempted,
    CellLevelPoolingRisk,
    PairedReplicatesDetected,
}

/// One diagnostic entry produced by the Pseudoreplication Guard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PseudoreplicationFlag {
    pub kind: PseudoreplicationFlagKind,
    pub severity: GuardSeverity,
    pub condition: Option<String>,
    pub message: String,
}

/// Summary of all automated pseudoreplication checks on a hierarchical dataset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PseudoreplicationGuardReport {
    pub is_inference_safe: bool,
    pub min_bio_replicates_across_conditions: usize,
    pub max_replicate_imbalance_ratio: f64,
    pub max_pseudoreplication_inflation_factor: f64,
    pub flags: Vec<PseudoreplicationFlag>,
}

/// Options controlling SuperPlot aggregation and Pseudoreplication Guard thresholds.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperPlotOptions {
    /// Minimum biological replicates required per condition before flagging (default: 3).
    pub min_bio_replicates: usize,
    /// Maximum allowed `max_cells / min_cells` ratio across replicates before flagging (default: 2.0).
    pub max_imbalance_ratio: f64,
    /// Set to `true` if a caller explicitly attempted cell-level (`n_cells`) p-value inference.
    pub cell_level_inference_requested: bool,
}

impl Default for SuperPlotOptions {
    fn default() -> Self {
        Self {
            min_bio_replicates: 3,
            max_imbalance_ratio: 2.0,
            cell_level_inference_requested: false,
        }
    }
}

/// Summary for a single technical replicate within a biological replicate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TechnicalReplicateSummary {
    pub technical_replicate_id: String,
    pub n_objects: usize,
    pub mean: f64,
    pub median: f64,
    pub sd: f64,
}

/// Exact replicate-level summary plus preserved individual cell cloud for SuperPlot rendering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BiologicalReplicateSummary {
    pub biological_replicate_id: String,
    pub n_objects: usize,
    pub n_technical_replicates: usize,
    pub n_fovs: usize,
    pub mean: f64,
    /// Equal-weighted mean of technical-replicate means (equals `mean` if no technical replicates).
    pub technical_adjusted_mean: f64,
    pub median: f64,
    pub sd: f64,
    pub sem: f64,
    pub iqr: f64,
    pub min: f64,
    pub max: f64,
    /// Preserved individual cell/object measurements for SuperPlot swarm/violin rendering.
    pub cell_values: Vec<f64>,
    pub technical_replicates: Vec<TechnicalReplicateSummary>,
}

/// Condition-level SuperPlot summary computed strictly over biological replicates (`N_rep`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperPlotConditionSummary {
    pub condition: String,
    pub n_bio_replicates: usize,
    pub n_total_objects: usize,
    pub mean_of_replicate_means: f64,
    pub sd_of_replicate_means: f64,
    pub sem_of_replicate_means: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub median_of_replicate_medians: f64,
    pub pooled_cell_mean: f64,
    pub pooled_cell_sd: f64,
    pub min_cells_per_replicate: usize,
    pub max_cells_per_replicate: usize,
    pub imbalance_ratio: f64,
    pub replicates: Vec<BiologicalReplicateSummary>,
}

/// Complete SuperPlot summary across all experimental conditions with Pseudoreplication Guard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuperPlotSummary {
    pub total_observations: usize,
    pub total_biological_replicates: usize,
    pub conditions: BTreeMap<String, SuperPlotConditionSummary>,
    pub guard: PseudoreplicationGuardReport,
}

/// Aggregate hierarchical observations into exact per-biological-replicate summaries,
/// condition-level statistics across `N_rep`, preserved cell clouds, and an automated
/// Pseudoreplication Guard audit.
pub fn build_superplot_summary(
    observations: &[HierarchicalObservation],
    options: &SuperPlotOptions,
) -> EngineResult<SuperPlotSummary> {
    validate_observations(observations)?;

    // Group deterministically: condition -> bio_rep -> Vec<&HierarchicalObservation>
    let mut grouped: BTreeMap<String, BTreeMap<String, Vec<&HierarchicalObservation>>> =
        BTreeMap::new();
    for obs in observations {
        grouped
            .entry(obs.condition.clone())
            .or_default()
            .entry(obs.biological_replicate_id.clone())
            .or_default()
            .push(obs);
    }

    let mut conditions = BTreeMap::new();
    let mut flags = Vec::new();
    let mut total_biological_replicates = 0usize;
    let mut min_bio_replicates_across_conditions = usize::MAX;
    let mut max_replicate_imbalance_ratio = 1.0_f64;
    let mut max_inflation_factor = 1.0_f64;
    let mut bio_id_condition_counts: BTreeMap<String, usize> = BTreeMap::new();

    for (cond_name, bio_map) in &grouped {
        let mut replicates = Vec::with_capacity(bio_map.len());
        let mut rep_means = Vec::with_capacity(bio_map.len());
        let mut rep_medians = Vec::with_capacity(bio_map.len());
        let mut all_cells = Vec::new();
        let mut min_cells = usize::MAX;
        let mut max_cells = 0usize;

        for (bio_id, obs_list) in bio_map {
            *bio_id_condition_counts.entry(bio_id.clone()).or_insert(0) += 1;

            let values: Vec<f64> = obs_list.iter().map(|o| o.value).collect();
            let n_obj = values.len();
            all_cells.extend_from_slice(&values);
            min_cells = min_cells.min(n_obj);
            max_cells = max_cells.max(n_obj);

            let (mean, sd) = mean_std_f64(&values).unwrap_or((0.0, 0.0));
            let sem = if n_obj > 0 {
                sd / det_sqrt(n_obj as f64)
            } else {
                0.0
            };
            let median = median_f64(&values).unwrap_or(mean);
            let q25 = percentile_f64(&values, 25.0).unwrap_or(median);
            let q75 = percentile_f64(&values, 75.0).unwrap_or(median);
            let mut min_v = f64::INFINITY;
            let mut max_v = f64::NEG_INFINITY;
            for &v in &values {
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
            }

            // Technical replicate & FOV tracking
            let mut tech_map: BTreeMap<String, Vec<f64>> = BTreeMap::new();
            let mut fov_set: BTreeSet<String> = BTreeSet::new();
            for o in obs_list {
                if let Some(ref tid) = o.technical_replicate_id {
                    if !tid.trim().is_empty() {
                        tech_map.entry(tid.clone()).or_default().push(o.value);
                    }
                }
                if let Some(ref fid) = o.fov_id {
                    if !fid.trim().is_empty() {
                        fov_set.insert(fid.clone());
                    }
                }
            }

            let mut technical_replicates = Vec::with_capacity(tech_map.len());
            let mut tech_means = Vec::with_capacity(tech_map.len());
            for (tid, tvals) in &tech_map {
                let (tm, tsd) = mean_std_f64(tvals).unwrap_or((0.0, 0.0));
                let tmed = median_f64(tvals).unwrap_or(tm);
                tech_means.push(tm);
                technical_replicates.push(TechnicalReplicateSummary {
                    technical_replicate_id: tid.clone(),
                    n_objects: tvals.len(),
                    mean: tm,
                    median: tmed,
                    sd: tsd,
                });
            }
            let technical_adjusted_mean = if tech_means.is_empty() {
                mean
            } else {
                mean_std_f64(&tech_means).map(|(m, _)| m).unwrap_or(mean)
            };

            rep_means.push(mean);
            rep_medians.push(median);
            replicates.push(BiologicalReplicateSummary {
                biological_replicate_id: bio_id.clone(),
                n_objects: n_obj,
                n_technical_replicates: technical_replicates.len(),
                n_fovs: fov_set.len(),
                mean,
                technical_adjusted_mean,
                median,
                sd,
                sem,
                iqr: (q75 - q25).max(0.0),
                min: min_v,
                max: max_v,
                cell_values: values,
                technical_replicates,
            });
        }

        let n_rep = replicates.len();
        let n_cells = all_cells.len();
        total_biological_replicates += n_rep;
        min_bio_replicates_across_conditions = min_bio_replicates_across_conditions.min(n_rep);

        let (cond_mean, cond_sd) = mean_std_f64(&rep_means).unwrap_or((0.0, 0.0));
        let cond_sem = if n_rep > 0 {
            cond_sd / det_sqrt(n_rep as f64)
        } else {
            0.0
        };
        let (ci95_low, ci95_high) = if n_rep >= 2 {
            let t_crit = student_t_ppf_unchecked(0.975, (n_rep - 1) as f64);
            let half = t_crit * cond_sem;
            (cond_mean - half, cond_mean + half)
        } else {
            (cond_mean, cond_mean)
        };
        let median_of_rep_medians = median_f64(&rep_medians).unwrap_or(cond_mean);
        let (pooled_mean, pooled_sd) = mean_std_f64(&all_cells).unwrap_or((cond_mean, 0.0));
        let imbalance_ratio = if min_cells > 0 {
            (max_cells as f64) / (min_cells as f64)
        } else {
            1.0
        };
        if imbalance_ratio > max_replicate_imbalance_ratio {
            max_replicate_imbalance_ratio = imbalance_ratio;
        }
        let inflation = det_sqrt((n_cells as f64) / (n_rep.max(1) as f64));
        if inflation > max_inflation_factor {
            max_inflation_factor = inflation;
        }

        // Guard rules per condition
        if n_rep < 2 {
            flags.push(PseudoreplicationFlag {
                kind: PseudoreplicationFlagKind::SingleReplicateOnly,
                severity: GuardSeverity::Error,
                condition: Some(cond_name.clone()),
                message: format!(
                    "Condition '{cond_name}' has only {n_rep} biological replicate ({n_cells} objects); between-replicate variance is unidentifiable."
                ),
            });
        } else if n_rep < options.min_bio_replicates {
            flags.push(PseudoreplicationFlag {
                kind: PseudoreplicationFlagKind::InsufficientBiologicalReplicates,
                severity: GuardSeverity::Warning,
                condition: Some(cond_name.clone()),
                message: format!(
                    "Condition '{cond_name}' has N_rep = {n_rep} biological replicates (< recommended minimum {}); statistical power and normality checks are limited.",
                    options.min_bio_replicates
                ),
            });
        }

        if n_rep >= 2 && imbalance_ratio >= options.max_imbalance_ratio {
            flags.push(PseudoreplicationFlag {
                kind: PseudoreplicationFlagKind::UnequalReplicatePooling,
                severity: GuardSeverity::Warning,
                condition: Some(cond_name.clone()),
                message: format!(
                    "Condition '{cond_name}' has unequal cell counts across biological replicates ({min_cells}..{max_cells}, ratio {imbalance_ratio:.2}x); naive pooling weights larger replicates disproportionately (pooled mean={pooled_mean:.4} vs replicate mean={cond_mean:.4})."
                ),
            });
        }

        if n_cells > n_rep {
            flags.push(PseudoreplicationFlag {
                kind: PseudoreplicationFlagKind::CellLevelPoolingRisk,
                severity: GuardSeverity::Info,
                condition: Some(cond_name.clone()),
                message: format!(
                    "Condition '{cond_name}' has {n_cells} objects nested in {n_rep} biological replicates (naive cell-level SE deflation ~{inflation:.2}x); run inference on biological replicates or a random-intercept LME."
                ),
            });
        }

        conditions.insert(
            cond_name.clone(),
            SuperPlotConditionSummary {
                condition: cond_name.clone(),
                n_bio_replicates: n_rep,
                n_total_objects: n_cells,
                mean_of_replicate_means: cond_mean,
                sd_of_replicate_means: cond_sd,
                sem_of_replicate_means: cond_sem,
                ci95_low,
                ci95_high,
                median_of_replicate_medians: median_of_rep_medians,
                pooled_cell_mean: pooled_mean,
                pooled_cell_sd: pooled_sd,
                min_cells_per_replicate: min_cells,
                max_cells_per_replicate: max_cells,
                imbalance_ratio,
                replicates,
            },
        );
    }

    if options.cell_level_inference_requested && observations.len() > total_biological_replicates {
        flags.push(PseudoreplicationFlag {
            kind: PseudoreplicationFlagKind::CellLevelInferenceAttempted,
            severity: GuardSeverity::Error,
            condition: None,
            message: format!(
                "Pseudoreplication blocked: cell-level p-value requested on n_cells={} observations nested inside only N_rep={} biological replicates. Use replicate-level tests or random-intercept LME.",
                observations.len(),
                total_biological_replicates
            ),
        });
    }

    let n_shared_bio_ids = bio_id_condition_counts
        .values()
        .filter(|&&c| c >= 2)
        .count();
    if grouped.len() >= 2 && n_shared_bio_ids >= 2 {
        flags.push(PseudoreplicationFlag {
            kind: PseudoreplicationFlagKind::PairedReplicatesDetected,
            severity: GuardSeverity::Info,
            condition: None,
            message: format!(
                "Detected {n_shared_bio_ids} biological_replicate_id values shared across conditions; consider paired_t_test_hierarchical if replicates are matched donors/batches."
            ),
        });
    }

    if min_bio_replicates_across_conditions == usize::MAX {
        min_bio_replicates_across_conditions = 0;
    }

    let has_error = flags.iter().any(|f| f.severity == GuardSeverity::Error);
    let is_inference_safe =
        !has_error && min_bio_replicates_across_conditions >= options.min_bio_replicates;

    Ok(SuperPlotSummary {
        total_observations: observations.len(),
        total_biological_replicates,
        conditions,
        guard: PseudoreplicationGuardReport {
            is_inference_safe,
            min_bio_replicates_across_conditions,
            max_replicate_imbalance_ratio,
            max_pseudoreplication_inflation_factor: max_inflation_factor,
            flags,
        },
    })
}

// ---------------------------------------------------------------------------
// 4. Parametric & Permutation Inference on Biological Replicates
// ---------------------------------------------------------------------------

/// Result of a two-sample Welch or paired Student-t test.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TTestResult {
    pub test_name: String,
    pub n_control: usize,
    pub n_treatment: usize,
    pub mean_control: f64,
    pub mean_treatment: f64,
    /// `mean_treatment - mean_control` (or mean of `treatment_i - control_i` for paired).
    pub mean_difference: f64,
    pub standard_error: f64,
    pub t_statistic: f64,
    pub df: f64,
    pub p_value: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
}

fn validate_finite_slice(vals: &[f64], label: &str, min_len: usize) -> EngineResult<()> {
    if vals.len() < min_len {
        return Err(EngineError::InvalidInput(format!(
            "{label} requires at least {min_len} observations, got {}",
            vals.len()
        )));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(format!(
            "{label} contains non-finite values"
        )));
    }
    Ok(())
}

/// Exact Welch's unequal-variance two-sample t-test (`treatment - control`).
pub fn welch_t_test(control: &[f64], treatment: &[f64]) -> EngineResult<TTestResult> {
    validate_finite_slice(control, "control", 2)?;
    validate_finite_slice(treatment, "treatment", 2)?;

    let (m0, s0) = mean_std_f64(control).ok_or_else(|| EngineError::EmptyData("control".into()))?;
    let (m1, s1) =
        mean_std_f64(treatment).ok_or_else(|| EngineError::EmptyData("treatment".into()))?;
    let n0 = control.len() as f64;
    let n1 = treatment.len() as f64;
    let v0 = (s0 * s0) / n0;
    let v1 = (s1 * s1) / n1;
    let diff = m1 - m0;
    let se_sq = v0 + v1;
    let se = det_sqrt(se_sq);

    let (t_stat, df, p_value, ci_lo, ci_hi) = if se_sq <= 1e-30 {
        let df_fallback = n0 + n1 - 2.0;
        if det_fabs(diff) <= 1e-15 {
            (0.0, df_fallback, 1.0, 0.0, 0.0)
        } else {
            let sign = if diff > 0.0 { 1.0 } else { -1.0 };
            (sign * f64::INFINITY, df_fallback, 0.0, diff, diff)
        }
    } else {
        let denom = (v0 * v0) / (n0 - 1.0) + (v1 * v1) / (n1 - 1.0);
        let df = if denom > 0.0 {
            (se_sq * se_sq) / denom
        } else {
            n0 + n1 - 2.0
        };
        let t = diff / se;
        let p = student_t_two_sided_p_unchecked(t, df);
        let t_crit = student_t_ppf_unchecked(0.975, df);
        (t, df, p, diff - t_crit * se, diff + t_crit * se)
    };

    Ok(TTestResult {
        test_name: "welch_t_test".into(),
        n_control: control.len(),
        n_treatment: treatment.len(),
        mean_control: m0,
        mean_treatment: m1,
        mean_difference: diff,
        standard_error: se,
        t_statistic: t_stat,
        df,
        p_value,
        ci95_low: ci_lo,
        ci95_high: ci_hi,
    })
}

/// Exact paired Student-t test on matched pairs `(control[i], treatment[i])` (`treatment - control`).
pub fn paired_t_test(control: &[f64], treatment: &[f64]) -> EngineResult<TTestResult> {
    if control.len() != treatment.len() {
        return Err(EngineError::DimensionMismatch {
            expected: control.len().to_string(),
            actual: treatment.len().to_string(),
        });
    }
    validate_finite_slice(control, "control", 2)?;
    validate_finite_slice(treatment, "treatment", 2)?;

    let (m0, _) = mean_std_f64(control).unwrap();
    let (m1, _) = mean_std_f64(treatment).unwrap();
    let diffs: Vec<f64> = treatment
        .iter()
        .zip(control.iter())
        .map(|(&t, &c)| t - c)
        .collect();
    let (md, sd) = mean_std_f64(&diffs).unwrap();
    let n = diffs.len() as f64;
    let df = n - 1.0;
    let se = sd / det_sqrt(n);

    let (t_stat, p_value, ci_lo, ci_hi) = if se <= 1e-15 {
        if det_fabs(md) <= 1e-15 {
            (0.0, 1.0, 0.0, 0.0)
        } else {
            let sign = if md > 0.0 { 1.0 } else { -1.0 };
            (sign * f64::INFINITY, 0.0, md, md)
        }
    } else {
        let t = md / se;
        let p = student_t_two_sided_p_unchecked(t, df);
        let t_crit = student_t_ppf_unchecked(0.975, df);
        (t, p, md - t_crit * se, md + t_crit * se)
    };

    Ok(TTestResult {
        test_name: "paired_t_test".into(),
        n_control: control.len(),
        n_treatment: treatment.len(),
        mean_control: m0,
        mean_treatment: m1,
        mean_difference: md,
        standard_error: se,
        t_statistic: t_stat,
        df,
        p_value,
        ci95_low: ci_lo,
        ci95_high: ci_hi,
    })
}

/// Result of an exact or deterministic Monte Carlo permutation test on replicate means.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PermutationTestResult {
    pub observed_difference: f64,
    pub p_value: f64,
    pub is_exact: bool,
    pub n_permutations: usize,
    pub extreme_count: usize,
    pub n_control: usize,
    pub n_treatment: usize,
}

fn n_choose_k_capped(n: usize, k: usize, cap: usize) -> Option<usize> {
    let k = k.min(n.saturating_sub(k));
    let mut res: u128 = 1;
    for i in 0..k {
        res = res.checked_mul((n - i) as u128)?;
        res /= (i + 1) as u128;
        if res > cap as u128 {
            return None;
        }
    }
    Some(res as usize)
}

/// Advance lexicographic combination `comb` of length `k` from `0..n`. Returns `false` when done.
fn next_combination(comb: &mut [usize], n: usize) -> bool {
    let k = comb.len();
    if k == 0 {
        return false;
    }
    let mut i = k;
    while i > 0 {
        i -= 1;
        if comb[i] < n - k + i {
            comb[i] += 1;
            for j in (i + 1)..k {
                comb[j] = comb[j - 1] + 1;
            }
            return true;
        }
    }
    false
}

/// Two-sample permutation test on difference of means (`treatment - control`).
///
/// Uses **exact enumeration** whenever `C(n0 + n1, n1) <= max_exact_combinations`,
/// and otherwise runs `n_mc_permutations` deterministic `ChaCha8Rng` shuffles with
/// Phipson-Smyth (2010) valid Monte Carlo p-values `(1 + extreme) / (1 + B)`.
pub fn permutation_test(
    control: &[f64],
    treatment: &[f64],
    max_exact_combinations: usize,
    n_mc_permutations: usize,
    seed: u64,
) -> EngineResult<PermutationTestResult> {
    validate_finite_slice(control, "control", 1)?;
    validate_finite_slice(treatment, "treatment", 1)?;

    let n0 = control.len();
    let n1 = treatment.len();
    let n_total = n0 + n1;
    let mut pooled = Vec::with_capacity(n_total);
    pooled.extend_from_slice(control);
    pooled.extend_from_slice(treatment);

    let mut total_sum_acc = NeumaierSum::new();
    total_sum_acc.add_slice(&pooled);
    let total_sum = total_sum_acc.total();

    let mut treat_sum_acc = NeumaierSum::new();
    treat_sum_acc.add_slice(treatment);
    let obs_treat_sum = treat_sum_acc.total();
    let obs_ctrl_sum = total_sum - obs_treat_sum;
    let obs_diff = (obs_treat_sum / (n1 as f64)) - (obs_ctrl_sum / (n0 as f64));
    let abs_obs = det_fabs(obs_diff);
    let tol = 1e-12 * (1.0 + abs_obs);

    if let Some(exact_total) = n_choose_k_capped(n_total, n1, max_exact_combinations) {
        let mut comb: Vec<usize> = (0..n1).collect();
        let mut extreme = 0usize;
        let mut count = 0usize;
        loop {
            let mut s1 = NeumaierSum::new();
            for &idx in &comb {
                s1.add(pooled[idx]);
            }
            let sum1 = s1.total();
            let sum0 = total_sum - sum1;
            let diff = (sum1 / (n1 as f64)) - (sum0 / (n0 as f64));
            if det_fabs(diff) + tol >= abs_obs {
                extreme += 1;
            }
            count += 1;
            if !next_combination(&mut comb, n_total) {
                break;
            }
        }
        debug_assert_eq!(count, exact_total);
        let p_value = ((extreme as f64) / (count as f64)).clamp(0.0, 1.0);
        return Ok(PermutationTestResult {
            observed_difference: obs_diff,
            p_value,
            is_exact: true,
            n_permutations: count,
            extreme_count: extreme,
            n_control: n0,
            n_treatment: n1,
        });
    }

    if n_mc_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "n_mc_permutations must be > 0 when exact enumeration exceeds cap".into(),
        ));
    }

    let mut rng = deterministic_rng(seed);
    let mut work = pooled;
    let mut extreme = 0usize;
    for _ in 0..n_mc_permutations {
        deterministic_shuffle(&mut rng, &mut work);
        let mut s1 = NeumaierSum::new();
        for &v in &work[..n1] {
            s1.add(v);
        }
        let sum1 = s1.total();
        let sum0 = total_sum - sum1;
        let diff = (sum1 / (n1 as f64)) - (sum0 / (n0 as f64));
        if det_fabs(diff) + tol >= abs_obs {
            extreme += 1;
        }
    }
    let p_value = (((extreme + 1) as f64) / ((n_mc_permutations + 1) as f64)).clamp(0.0, 1.0);
    Ok(PermutationTestResult {
        observed_difference: obs_diff,
        p_value,
        is_exact: false,
        n_permutations: n_mc_permutations,
        extreme_count: extreme,
        n_control: n0,
        n_treatment: n1,
    })
}

/// Paired sign-flip permutation test on matched replicate pairs (`treatment[i] - control[i]`).
/// Uses exact enumeration of all `2^n` sign flips when `n <= 16`.
pub fn paired_permutation_test(
    control: &[f64],
    treatment: &[f64],
    n_mc_permutations: usize,
    seed: u64,
) -> EngineResult<PermutationTestResult> {
    if control.len() != treatment.len() {
        return Err(EngineError::DimensionMismatch {
            expected: control.len().to_string(),
            actual: treatment.len().to_string(),
        });
    }
    validate_finite_slice(control, "control", 1)?;
    validate_finite_slice(treatment, "treatment", 1)?;

    let n = control.len();
    let diffs: Vec<f64> = treatment
        .iter()
        .zip(control.iter())
        .map(|(&t, &c)| t - c)
        .collect();
    let mut sum_acc = NeumaierSum::new();
    sum_acc.add_slice(&diffs);
    let obs_mean = sum_acc.total() / (n as f64);
    let abs_obs = det_fabs(obs_mean);
    let tol = 1e-12 * (1.0 + abs_obs);

    if n <= 16 {
        let total = 1usize << n;
        let mut extreme = 0usize;
        for mask in 0..total {
            let mut s = NeumaierSum::new();
            for (i, &d) in diffs.iter().enumerate() {
                if ((mask >> i) & 1) == 1 {
                    s.add(-d);
                } else {
                    s.add(d);
                }
            }
            if det_fabs(s.total() / (n as f64)) + tol >= abs_obs {
                extreme += 1;
            }
        }
        return Ok(PermutationTestResult {
            observed_difference: obs_mean,
            p_value: ((extreme as f64) / (total as f64)).clamp(0.0, 1.0),
            is_exact: true,
            n_permutations: total,
            extreme_count: extreme,
            n_control: n,
            n_treatment: n,
        });
    }

    if n_mc_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "n_mc_permutations must be > 0 for n > 16".into(),
        ));
    }

    use rand_chacha::rand_core::Rng;
    let mut rng = deterministic_rng(seed);
    let mut extreme = 0usize;
    for _ in 0..n_mc_permutations {
        let mut s = NeumaierSum::new();
        let mut bits = rng.next_u64();
        let mut rem = 64usize;
        for &d in &diffs {
            if rem == 0 {
                bits = rng.next_u64();
                rem = 64;
            }
            if (bits & 1) == 1 {
                s.add(-d);
            } else {
                s.add(d);
            }
            bits >>= 1;
            rem -= 1;
        }
        if det_fabs(s.total() / (n as f64)) + tol >= abs_obs {
            extreme += 1;
        }
    }
    Ok(PermutationTestResult {
        observed_difference: obs_mean,
        p_value: (((extreme + 1) as f64) / ((n_mc_permutations + 1) as f64)).clamp(0.0, 1.0),
        is_exact: false,
        n_permutations: n_mc_permutations,
        extreme_count: extreme,
        n_control: n,
        n_treatment: n,
    })
}

// ---------------------------------------------------------------------------
// 5. Random-Intercept Linear Mixed-Effects Model (REML / MLE 1D Profile Solver)
// ---------------------------------------------------------------------------

/// Estimation criterion for the random-intercept linear mixed-effects model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LmeEstimationMethod {
    Reml,
    Mle,
}

/// Fitted random-intercept linear mixed-effects model:
/// `y_ijk = mu + beta * treatment_i + u_ij + e_ijk`,
/// with `u_ij ~ N(0, sigma_rep^2)` and `e_ijk ~ N(0, sigma_cell^2)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RandomInterceptLmeResult {
    pub method: LmeEstimationMethod,
    pub control_condition: String,
    pub treatment_condition: String,
    pub n_observations: usize,
    pub n_replicates_control: usize,
    pub n_replicates_treatment: usize,
    pub intercept: f64,
    pub fixed_effect: f64,
    pub se_fixed_effect: f64,
    pub t_statistic: f64,
    pub df_satterthwaite: f64,
    pub p_value: f64,
    pub ci95_low: f64,
    pub ci95_high: f64,
    pub sigma_rep: f64,
    pub sigma_cell: f64,
    pub var_rep: f64,
    pub var_cell: f64,
    /// Intraclass Correlation Coefficient: `sigma_rep^2 / (sigma_rep^2 + sigma_cell^2)`.
    pub icc: f64,
    pub log_likelihood: f64,
    pub deviance: f64,
    pub boundary_singular: bool,
    pub guard: PseudoreplicationGuardReport,
}

#[derive(Debug, Clone, Copy)]
struct ClusterStats {
    is_treatment: bool,
    n: usize,
    mean: f64,
}

struct ProfileEval {
    objective: f64, // -2 * log_lik (REML or MLE)
    mu0: f64,
    mu1: f64,
    sigma_e_sq: f64,
    sigma_u_sq: f64,
}

/// Evaluate exact profiled `-2 * log L(rho)` in `O(G)` operations for unbalanced cluster sizes.
fn evaluate_lme_profile(
    clusters: &[ClusterStats],
    ssw_total: f64,
    n_total: usize,
    rho: f64,
    method: LmeEstimationMethod,
) -> ProfileEval {
    let rho_c = rho.clamp(0.0, 1.0 - 1e-12);
    let lambda = rho_c / (1.0 - rho_c);

    let mut w0 = NeumaierSum::new();
    let mut w1 = NeumaierSum::new();
    let mut wy0 = NeumaierSum::new();
    let mut wy1 = NeumaierSum::new();
    let mut log_det_v = NeumaierSum::new();

    for c in clusters {
        let nf = c.n as f64;
        let denom = 1.0 + nf * lambda;
        let w = nf / denom;
        log_det_v.add(det_ln(denom));
        if c.is_treatment {
            w1.add(w);
            wy1.add(w * c.mean);
        } else {
            w0.add(w);
            wy0.add(w * c.mean);
        }
    }

    let w0_val = w0.total();
    let w1_val = w1.total();
    let mu0 = wy0.total() / w0_val;
    let mu1 = wy1.total() / w1_val;

    let mut q_between = NeumaierSum::new();
    for c in clusters {
        let nf = c.n as f64;
        let w = nf / (1.0 + nf * lambda);
        let mu = if c.is_treatment { mu1 } else { mu0 };
        let d = c.mean - mu;
        q_between.add(w * d * d);
    }

    let q_total = (ssw_total + q_between.total()).max(0.0);
    let denom_df = match method {
        LmeEstimationMethod::Reml => (n_total - 2) as f64,
        LmeEstimationMethod::Mle => n_total as f64,
    };
    let sigma_e_sq = q_total / denom_df;
    let sigma_u_sq = lambda * sigma_e_sq;

    let log_det_m = det_ln(w0_val) + det_ln(w1_val);
    let safe_sig = sigma_e_sq.max(1e-300);
    let objective = match method {
        LmeEstimationMethod::Reml => {
            denom_df * det_ln(2.0 * PI)
                + denom_df * det_ln(safe_sig)
                + log_det_v.total()
                + log_det_m
                + denom_df
        }
        LmeEstimationMethod::Mle => {
            denom_df * det_ln(2.0 * PI) + denom_df * det_ln(safe_sig) + log_det_v.total() + denom_df
        }
    };

    ProfileEval {
        objective,
        mu0,
        mu1,
        sigma_e_sq,
        sigma_u_sq,
    }
}

/// Deterministic Brent's 1D minimization on `[ax, bx]` (parabolic interpolation + golden section).
fn brent_minimize<F: Fn(f64) -> f64>(f: F, mut a: f64, mut b: f64, tol: f64) -> (f64, f64) {
    const CGOLD: f64 = 0.381_966_011_250_105_1; // 1 - 1/phi
    const ZEPS: f64 = 1e-15;
    const MAX_ITER: usize = 120;

    if a > b {
        core::mem::swap(&mut a, &mut b);
    }
    let mut x = a + CGOLD * (b - a);
    let mut w = x;
    let mut v = x;
    let mut fx = f(x);
    let mut fw = fx;
    let mut fv = fx;
    let mut d = 0.0_f64;
    let mut e = 0.0_f64;

    for _ in 0..MAX_ITER {
        let xm = 0.5 * (a + b);
        let tol1 = tol * det_fabs(x) + ZEPS;
        let tol2 = 2.0 * tol1;
        if det_fabs(x - xm) <= tol2 - 0.5 * (b - a) {
            break;
        }
        let mut use_golden = true;
        if det_fabs(e) > tol1 {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = det_fabs(q);
            let etemp = e;
            e = d;
            if det_fabs(p) < det_fabs(0.5 * q * etemp) && p > q * (a - x) && p < q * (b - x) {
                d = p / q;
                let u = x + d;
                if (u - a) < tol2 || (b - u) < tol2 {
                    d = if xm - x >= 0.0 { tol1 } else { -tol1 };
                }
                use_golden = false;
            }
        }
        if use_golden {
            e = if x >= xm { a - x } else { b - x };
            d = CGOLD * e;
        }
        let u = if det_fabs(d) >= tol1 {
            x + d
        } else if d >= 0.0 {
            x + tol1
        } else {
            x - tol1
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                a = x;
            } else {
                b = x;
            }
            v = w;
            fv = fw;
            w = x;
            fw = fx;
            x = u;
            fx = fu;
        } else {
            if u < x {
                a = u;
            } else {
                b = u;
            }
            if fu <= fw || w == x {
                v = w;
                fv = fw;
                w = u;
                fw = fu;
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

/// Compute exact Satterthwaite effective degrees of freedom for `Var(beta_hat)`
/// using the exact block-diagonal REML Fisher information matrix in `O(G)` operations.
fn compute_satterthwaite_df(
    clusters: &[ClusterStats],
    n_total: usize,
    sigma_u_sq: f64,
    sigma_e_sq: f64,
) -> (f64, f64) {
    let g_total = clusters.len();
    let df_min = 1.0_f64;
    let df_max = ((n_total - 2).max(1)) as f64;

    if sigma_e_sq <= 1e-30 && sigma_u_sq <= 1e-30 {
        return (0.0, ((g_total.saturating_sub(2)).max(1)) as f64);
    }

    // Effective per-cluster weight a_g = n_g / (sigma_e^2 + n_g * sigma_u^2)
    let mut a0 = NeumaierSum::new();
    let mut a1 = NeumaierSum::new();
    let mut g_u0 = NeumaierSum::new();
    let mut g_u1 = NeumaierSum::new();
    let mut g_e0 = NeumaierSum::new();
    let mut g_e1 = NeumaierSum::new();

    for c in clusters {
        let nf = c.n as f64;
        let denom = (sigma_e_sq + nf * sigma_u_sq).max(1e-300);
        let alpha = 1.0 / denom;
        let a = nf * alpha;
        let a_sq = a * a;
        if c.is_treatment {
            a1.add(a);
            g_u1.add(a_sq);
            g_e1.add(a_sq / nf);
        } else {
            a0.add(a);
            g_u0.add(a_sq);
            g_e0.add(a_sq / nf);
        }
    }

    let a0_val = a0.total();
    let a1_val = a1.total();
    let var_beta = (1.0 / a0_val) + (1.0 / a1_val);
    let grad_u = (g_u0.total() / (a0_val * a0_val)) + (g_u1.total() / (a1_val * a1_val));
    let grad_e = (g_e0.total() / (a0_val * a0_val)) + (g_e1.total() / (a1_val * a1_val));

    // Exact REML Fisher information I(sigma_u^2, sigma_e^2) = 0.5 * tr(P D_a P D_b)
    // Split into orthogonal within-cluster space (dim N - G) and per-group cluster-mean space.
    let mut tr_uu = 0.0_f64;
    let mut tr_ue = 0.0_f64;
    let mut tr_ee = 0.0_f64;

    for is_treat in [false, true] {
        let ak = if is_treat { a1_val } else { a0_val };
        let mut t1_uu = NeumaierSum::new();
        let mut t2_uu = NeumaierSum::new();
        let mut s_u = NeumaierSum::new();

        let mut t1_ue = NeumaierSum::new();
        let mut t2_ue = NeumaierSum::new();

        let mut t1_ee = NeumaierSum::new();
        let mut t2_ee = NeumaierSum::new();
        let mut s_e = NeumaierSum::new();

        for c in clusters.iter().filter(|c| c.is_treatment == is_treat) {
            let nf = c.n as f64;
            let alpha = 1.0 / (sigma_e_sq + nf * sigma_u_sq).max(1e-300);
            let alpha2 = alpha * alpha;
            let u2 = nf * alpha2; // (alpha_g * sqrt(n_g))^2

            // D_u has diagonal n_g; D_e has diagonal 1
            t1_uu.add(alpha2 * nf * nf);
            t2_uu.add(alpha * u2 * nf * nf);
            s_u.add(u2 * nf);

            t1_ue.add(alpha2 * nf);
            t2_ue.add(alpha * u2 * nf);

            t1_ee.add(alpha2);
            t2_ee.add(alpha * u2);
            s_e.add(u2);
        }

        let su = s_u.total();
        let se = s_e.total();
        let inv_ak = 1.0 / ak;
        let inv_ak2 = inv_ak * inv_ak;

        tr_uu += t1_uu.total() - 2.0 * inv_ak * t2_uu.total() + inv_ak2 * su * su;
        tr_ue += t1_ue.total() - 2.0 * inv_ak * t2_ue.total() + inv_ak2 * su * se;
        tr_ee += t1_ee.total() - 2.0 * inv_ak * t2_ee.total() + inv_ak2 * se * se;
    }

    let i_uu = 0.5 * tr_uu.max(0.0);
    let i_ue = 0.5 * tr_ue;
    let i_ee_within = if sigma_e_sq > 1e-30 {
        0.5 * ((n_total - g_total) as f64) / (sigma_e_sq * sigma_e_sq)
    } else {
        0.0
    };
    let i_ee = 0.5 * tr_ee.max(0.0) + i_ee_within;

    let det = i_uu * i_ee - i_ue * i_ue;
    let df_satt = if det > 1e-300 && sigma_e_sq > 1e-30 {
        let quad =
            (i_ee * grad_u * grad_u - 2.0 * i_ue * grad_u * grad_e + i_uu * grad_e * grad_e) / det;
        if quad > 1e-300 && quad.is_finite() {
            (2.0 * var_beta * var_beta / quad).clamp(df_min, df_max)
        } else {
            ((g_total.saturating_sub(2)).max(1) as f64).clamp(df_min, df_max)
        }
    } else if i_uu > 1e-300 && sigma_e_sq <= 1e-30 {
        // Pure cluster-level variance (SSW = 0)
        let quad = (grad_u * grad_u) / i_uu;
        if quad > 1e-300 {
            (2.0 * var_beta * var_beta / quad).clamp(df_min, df_max)
        } else {
            ((g_total.saturating_sub(2)).max(1) as f64).clamp(df_min, df_max)
        }
    } else {
        ((g_total.saturating_sub(2)).max(1) as f64).clamp(df_min, df_max)
    };

    (var_beta, df_satt)
}

/// Fit a 2-condition Random-Intercept Linear Mixed-Effects Model via exact 1D REML or MLE
/// profile-likelihood optimization over `ICC in [0, 1)`:
///
/// `y_ijk = mu + beta * treatment_i + u_ij + e_ijk`,
/// where `u_ij ~ N(0, sigma_rep^2)` and `e_ijk ~ N(0, sigma_cell^2)`.
pub fn fit_random_intercept_lme(
    observations: &[HierarchicalObservation],
    control_condition: &str,
    treatment_condition: &str,
    method: LmeEstimationMethod,
) -> EngineResult<RandomInterceptLmeResult> {
    validate_observations(observations)?;
    if control_condition == treatment_condition {
        return Err(EngineError::InvalidInput(
            "control_condition and treatment_condition must differ".into(),
        ));
    }

    let filtered: Vec<HierarchicalObservation> = observations
        .iter()
        .filter(|o| o.condition == control_condition || o.condition == treatment_condition)
        .cloned()
        .collect();
    if filtered.is_empty() {
        return Err(EngineError::EmptyData(format!(
            "no observations match conditions '{control_condition}' or '{treatment_condition}'"
        )));
    }

    let superplot = build_superplot_summary(&filtered, &SuperPlotOptions::default())?;

    // Group clusters deterministically by (is_treatment, biological_replicate_id)
    let mut cluster_map: BTreeMap<(bool, String), Vec<f64>> = BTreeMap::new();
    for obs in &filtered {
        let is_treat = obs.condition == treatment_condition;
        cluster_map
            .entry((is_treat, obs.biological_replicate_id.clone()))
            .or_default()
            .push(obs.value);
    }

    let mut n_rep_ctrl = 0usize;
    let mut n_rep_treat = 0usize;
    let mut clusters = Vec::with_capacity(cluster_map.len());
    let mut ssw_acc = NeumaierSum::new();
    let mut n_total = 0usize;

    for ((is_treat, _rep_id), vals) in &cluster_map {
        if *is_treat {
            n_rep_treat += 1;
        } else {
            n_rep_ctrl += 1;
        }
        let n = vals.len();
        n_total += n;
        let mean = mean_std_f64(vals).map(|(m, _)| m).unwrap_or(0.0);
        for &v in vals {
            let d = v - mean;
            ssw_acc.add(d * d);
        }
        clusters.push(ClusterStats {
            is_treatment: *is_treat,
            n,
            mean,
        });
    }

    if n_rep_ctrl < 1 || n_rep_treat < 1 {
        return Err(EngineError::InvalidInput(format!(
            "both conditions must have >= 1 biological replicate (got control={n_rep_ctrl}, treatment={n_rep_treat})"
        )));
    }
    let g_total = n_rep_ctrl + n_rep_treat;
    if g_total < 3 {
        return Err(EngineError::InvalidInput(format!(
            "random-intercept LME requires at least 3 total biological replicates across both conditions to identify between-replicate variance (got {g_total})"
        )));
    }
    if n_total <= g_total {
        return Err(EngineError::InvalidInput(format!(
            "random-intercept LME requires repeated within-replicate observations (n_observations={n_total} <= n_replicates={g_total}); use welch_t_test or paired_t_test on replicate values instead"
        )));
    }

    let ssw_total = ssw_acc.total().max(0.0);

    // Special degenerate case: zero within-cluster variance (all cells within each replicate identical)
    let (best_rho, eval, boundary_singular) = if ssw_total <= 1e-30 {
        let ctrl_means: Vec<f64> = clusters
            .iter()
            .filter(|c| !c.is_treatment)
            .map(|c| c.mean)
            .collect();
        let treat_means: Vec<f64> = clusters
            .iter()
            .filter(|c| c.is_treatment)
            .map(|c| c.mean)
            .collect();
        let (m0, _) = mean_std_f64(&ctrl_means).unwrap();
        let (m1, _) = mean_std_f64(&treat_means).unwrap();
        let mut ssb = NeumaierSum::new();
        for c in &clusters {
            let mu = if c.is_treatment { m1 } else { m0 };
            let d = c.mean - mu;
            ssb.add(d * d);
        }
        let denom = match method {
            LmeEstimationMethod::Reml => (g_total - 2) as f64,
            LmeEstimationMethod::Mle => g_total as f64,
        };
        let var_u = ssb.total() / denom;
        let icc = if var_u > 0.0 { 1.0 } else { 0.0 };
        let ev = ProfileEval {
            objective: f64::NAN,
            mu0: m0,
            mu1: m1,
            sigma_e_sq: 0.0,
            sigma_u_sq: var_u,
        };
        (icc, ev, var_u == 0.0)
    } else {
        // Dense global grid on rho in [0, 1 - 1e-9] (log-spaced tails + uniform interior)
        let mut grid = Vec::with_capacity(140);
        grid.push(0.0_f64);
        for k in (1..=8).rev() {
            grid.push(det_exp(-(k as f64) * det_ln(10.0)));
        }
        for i in 1..100 {
            let r = 0.01 + (i as f64) * (0.98 / 100.0);
            grid.push(r);
        }
        for k in 2..=9 {
            grid.push(1.0 - det_exp(-(k as f64) * det_ln(10.0)));
        }
        grid.sort_by(f64::total_cmp);
        grid.dedup_by(|a, b| det_fabs(*a - *b) < 1e-14);

        let obj_fn =
            |r: f64| evaluate_lme_profile(&clusters, ssw_total, n_total, r, method).objective;

        let mut best_idx = 0usize;
        let mut best_val = f64::INFINITY;
        for (idx, &r) in grid.iter().enumerate() {
            let val = obj_fn(r);
            if val < best_val {
                best_val = val;
                best_idx = idx;
            }
        }

        let lo = if best_idx > 0 {
            grid[best_idx - 1]
        } else {
            0.0
        };
        let hi = if best_idx + 1 < grid.len() {
            grid[best_idx + 1]
        } else {
            1.0 - 1e-9
        };

        let (brent_r, brent_val) = brent_minimize(obj_fn, lo, hi, 1e-12);
        let zero_val = obj_fn(0.0);

        let (opt_r, singular) = if zero_val <= brent_val + 1e-12 {
            (0.0, true)
        } else {
            (brent_r, brent_r <= 1e-11)
        };
        let ev = evaluate_lme_profile(&clusters, ssw_total, n_total, opt_r, method);
        (opt_r, ev, singular)
    };

    let beta = eval.mu1 - eval.mu0;
    let (var_beta, df_satt) =
        compute_satterthwaite_df(&clusters, n_total, eval.sigma_u_sq, eval.sigma_e_sq);
    let se_beta = det_sqrt(var_beta.max(0.0));
    let (t_stat, p_value, ci_lo, ci_hi) = if se_beta <= 1e-15 {
        if det_fabs(beta) <= 1e-15 {
            (0.0, 1.0, 0.0, 0.0)
        } else {
            let sign = if beta > 0.0 { 1.0 } else { -1.0 };
            (sign * f64::INFINITY, 0.0, beta, beta)
        }
    } else {
        let t = beta / se_beta;
        let p = student_t_two_sided_p_unchecked(t, df_satt);
        let t_crit = student_t_ppf_unchecked(0.975, df_satt);
        (t, p, beta - t_crit * se_beta, beta + t_crit * se_beta)
    };

    let total_var = eval.sigma_u_sq + eval.sigma_e_sq;
    let icc = if total_var > 0.0 {
        (eval.sigma_u_sq / total_var).clamp(0.0, 1.0)
    } else {
        best_rho
    };
    let log_lik = if eval.objective.is_finite() {
        -0.5 * eval.objective
    } else {
        f64::NAN
    };

    Ok(RandomInterceptLmeResult {
        method,
        control_condition: control_condition.to_string(),
        treatment_condition: treatment_condition.to_string(),
        n_observations: n_total,
        n_replicates_control: n_rep_ctrl,
        n_replicates_treatment: n_rep_treat,
        intercept: eval.mu0,
        fixed_effect: beta,
        se_fixed_effect: se_beta,
        t_statistic: t_stat,
        df_satterthwaite: df_satt,
        p_value,
        ci95_low: ci_lo,
        ci95_high: ci_hi,
        sigma_rep: det_sqrt(eval.sigma_u_sq.max(0.0)),
        sigma_cell: det_sqrt(eval.sigma_e_sq.max(0.0)),
        var_rep: eval.sigma_u_sq,
        var_cell: eval.sigma_e_sq,
        icc,
        log_likelihood: log_lik,
        deviance: eval.objective,
        boundary_singular,
        guard: superplot.guard,
    })
}

// ---------------------------------------------------------------------------
// 6. Effect Sizes (Hedges' g, Cliff's delta, Fold-Change & 95% CIs)
// ---------------------------------------------------------------------------

/// Comprehensive parametric & nonparametric effect-size summary (`treatment vs control`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EffectSizeSummary {
    pub n_control: usize,
    pub n_treatment: usize,
    pub mean_difference: f64,
    pub mean_difference_ci95_low: f64,
    pub mean_difference_ci95_high: f64,
    pub cohens_d: f64,
    pub hedges_g: f64,
    pub hedges_g_ci95_low: f64,
    pub hedges_g_ci95_high: f64,
    pub cliffs_delta: f64,
    pub cliffs_delta_ci95_low: f64,
    pub cliffs_delta_ci95_high: f64,
    /// Ratio `mean_treatment / mean_control` (if `|mean_control| > 1e-12`).
    pub fold_change: Option<f64>,
    pub fold_change_ci95_low: Option<f64>,
    pub fold_change_ci95_high: Option<f64>,
    /// `log2(mean_treatment / mean_control)` when both group means are strictly positive.
    pub log2_fold_change: Option<f64>,
    pub log2_fold_change_ci95_low: Option<f64>,
    pub log2_fold_change_ci95_high: Option<f64>,
}

/// Exact Hedges (1981) small-sample bias correction factor `J(df)`.
fn hedges_j_factor(df: f64) -> f64 {
    if df <= 1.0 {
        return 1.0;
    }
    if df > 200.0 {
        return 1.0 - 3.0 / (4.0 * df - 1.0);
    }
    det_exp(libm::lgamma(0.5 * df) - 0.5 * det_ln(0.5 * df) - libm::lgamma(0.5 * (df - 1.0)))
}

/// Compute Hedges' g, Cliff's delta, mean difference, fold-change, and 95% CIs
/// (`treatment` relative to `control`).
pub fn compute_effect_sizes(control: &[f64], treatment: &[f64]) -> EngineResult<EffectSizeSummary> {
    validate_finite_slice(control, "control", 2)?;
    validate_finite_slice(treatment, "treatment", 2)?;

    let welch = welch_t_test(control, treatment)?;
    let (m0, s0) = mean_std_f64(control).unwrap();
    let (m1, s1) = mean_std_f64(treatment).unwrap();
    let n0 = control.len() as f64;
    let n1 = treatment.len() as f64;
    let df_pooled = n0 + n1 - 2.0;

    // Pooled SD, Cohen's d, Hedges' g
    let sp_sq = (((n0 - 1.0) * s0 * s0) + ((n1 - 1.0) * s1 * s1)) / df_pooled;
    let sp = det_sqrt(sp_sq.max(0.0));
    let diff = m1 - m0;
    let (cohens_d, hedges_g, g_lo, g_hi) = if sp <= 1e-15 {
        if det_fabs(diff) <= 1e-15 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            let sign = if diff > 0.0 { 1.0 } else { -1.0 };
            (
                sign * f64::INFINITY,
                sign * f64::INFINITY,
                sign * f64::INFINITY,
                sign * f64::INFINITY,
            )
        }
    } else {
        let d = diff / sp;
        let g = hedges_j_factor(df_pooled) * d;
        // Hedges & Olkin (1985) variance of g, using t-critical for small-N conservatism
        let se_g = det_sqrt((n0 + n1) / (n0 * n1) + (g * g) / (2.0 * (n0 + n1)));
        let t_crit = student_t_ppf_unchecked(0.975, df_pooled);
        (d, g, g - t_crit * se_g, g + t_crit * se_g)
    };

    // Cliff's delta and consistent Feng-Cliff / Cliff (1993) 95% CI
    let n0_u = control.len();
    let n1_u = treatment.len();
    let mut row_sums = vec![0.0_f64; n1_u];
    let mut col_sums = vec![0.0_f64; n0_u];
    let mut total_dom = 0.0_f64;
    for (i, &xt) in treatment.iter().enumerate() {
        for (j, &xc) in control.iter().enumerate() {
            let sgn = if xt > xc {
                1.0
            } else if xt < xc {
                -1.0
            } else {
                0.0
            };
            row_sums[i] += sgn;
            col_sums[j] += sgn;
            total_dom += sgn;
        }
    }
    let delta = total_dom / (n0 * n1);
    let mut s_row_sq = NeumaierSum::new();
    for &rs in &row_sums {
        let d_i = rs / n0 - delta;
        s_row_sq.add(d_i * d_i);
    }
    let mut s_col_sq = NeumaierSum::new();
    for &cs in &col_sums {
        let d_j = cs / n1 - delta;
        s_col_sq.add(d_j * d_j);
    }
    let mut s_cell_sq = NeumaierSum::new();
    for &xt in treatment {
        for &xc in control {
            let sgn = if xt > xc {
                1.0
            } else if xt < xc {
                -1.0
            } else {
                0.0
            };
            let diff_ij = sgn - delta;
            s_cell_sq.add(diff_ij * diff_ij);
        }
    }
    let var_delta = {
        let num = n0 * n0 * s_row_sq.total() + n1 * n1 * s_col_sq.total() - s_cell_sq.total();
        let den = n0 * n1 * (n0 - 1.0) * (n1 - 1.0);
        let raw = if den > 0.0 { num / den } else { 0.0 };
        let floor_var = (1.0 - delta * delta) / (n0 * n1);
        raw.max(floor_var).max(0.0)
    };
    let se_delta = det_sqrt(var_delta);
    let z_crit = normal_ppf_unchecked(0.975);
    let (delta_lo, delta_hi) = if det_fabs(delta) >= 1.0 - 1e-12 {
        // Complete separation: asymmetric Cliff confidence bound
        let z2 = z_crit * z_crit;
        let denom = 1.0 + z2 * var_delta;
        let half = z_crit * det_sqrt(var_delta + (z2 * var_delta * var_delta) / 4.0);
        if delta > 0.0 {
            (((delta - half) / denom).clamp(-1.0, 1.0), 1.0)
        } else {
            (-1.0, ((delta + half) / denom).clamp(-1.0, 1.0))
        }
    } else {
        let d2 = delta * delta;
        let z2 = z_crit * z_crit;
        let denom = (1.0 - d2) * (1.0 - d2) + z2 * var_delta;
        if denom > 1e-15 {
            let num_center = delta - delta * d2;
            let rad = z_crit
                * det_sqrt(var_delta * (1.0 - d2) * (1.0 - d2) + 0.25 * z2 * var_delta * var_delta);
            // Fall back to symmetric if extreme
            let lo = ((num_center - rad) / denom).clamp(-1.0, 1.0);
            let hi = ((num_center + rad) / denom).clamp(-1.0, 1.0);
            if lo <= delta && delta <= hi {
                (lo, hi)
            } else {
                (
                    (delta - z_crit * se_delta).clamp(-1.0, 1.0),
                    (delta + z_crit * se_delta).clamp(-1.0, 1.0),
                )
            }
        } else {
            (
                (delta - z_crit * se_delta).clamp(-1.0, 1.0),
                (delta + z_crit * se_delta).clamp(-1.0, 1.0),
            )
        }
    };

    // Fold-change & log2 fold-change with delta-method 95% CI
    let fold_change = if det_fabs(m0) > 1e-12 {
        Some(m1 / m0)
    } else {
        None
    };
    let (fc_lo, fc_hi, log2_fc, log2_lo, log2_hi) = if m0 > 1e-12 && m1 > 1e-12 {
        let fc = m1 / m0;
        let lfc = det_log2(fc);
        let ln_fc = det_ln(fc);
        let se_ln = det_sqrt((s1 * s1) / (n1 * m1 * m1) + (s0 * s0) / (n0 * m0 * m0));
        let t_crit = student_t_ppf_unchecked(0.975, welch.df.max(1.0));
        let ln_lo = ln_fc - t_crit * se_ln;
        let ln_hi = ln_fc + t_crit * se_ln;
        let inv_ln2 = 1.0 / core::f64::consts::LN_2;
        (
            Some(det_exp(ln_lo)),
            Some(det_exp(ln_hi)),
            Some(lfc),
            Some(ln_lo * inv_ln2),
            Some(ln_hi * inv_ln2),
        )
    } else {
        (None, None, None, None, None)
    };

    Ok(EffectSizeSummary {
        n_control: control.len(),
        n_treatment: treatment.len(),
        mean_difference: welch.mean_difference,
        mean_difference_ci95_low: welch.ci95_low,
        mean_difference_ci95_high: welch.ci95_high,
        cohens_d,
        hedges_g,
        hedges_g_ci95_low: g_lo,
        hedges_g_ci95_high: g_hi,
        cliffs_delta: delta,
        cliffs_delta_ci95_low: delta_lo,
        cliffs_delta_ci95_high: delta_hi,
        fold_change,
        fold_change_ci95_low: fc_lo,
        fold_change_ci95_high: fc_hi,
        log2_fold_change: log2_fc,
        log2_fold_change_ci95_low: log2_lo,
        log2_fold_change_ci95_high: log2_hi,
    })
}

// ---------------------------------------------------------------------------
// 7. Hierarchical Two-Condition Comparison Convenience Wrappers
// ---------------------------------------------------------------------------

/// Extract biological replicate means for a single condition in deterministic `BTreeMap` order.
fn extract_replicate_means(
    observations: &[HierarchicalObservation],
    condition: &str,
) -> EngineResult<BTreeMap<String, f64>> {
    validate_observations(observations)?;
    let mut by_rep: BTreeMap<String, Vec<f64>> = BTreeMap::new();
    for obs in observations {
        if obs.condition == condition {
            by_rep
                .entry(obs.biological_replicate_id.clone())
                .or_default()
                .push(obs.value);
        }
    }
    if by_rep.is_empty() {
        return Err(EngineError::EmptyData(format!(
            "no observations found for condition '{condition}'"
        )));
    }
    let mut means = BTreeMap::new();
    for (rep_id, vals) in by_rep {
        let (m, _) = mean_std_f64(&vals).unwrap();
        means.insert(rep_id, m);
    }
    Ok(means)
}

/// Welch's t-test aggregated strictly to biological replicate means (`N_rep`).
pub fn welch_t_test_hierarchical(
    observations: &[HierarchicalObservation],
    control_condition: &str,
    treatment_condition: &str,
) -> EngineResult<TTestResult> {
    let ctrl_map = extract_replicate_means(observations, control_condition)?;
    let treat_map = extract_replicate_means(observations, treatment_condition)?;
    let ctrl: Vec<f64> = ctrl_map.values().copied().collect();
    let treat: Vec<f64> = treat_map.values().copied().collect();
    welch_t_test(&ctrl, &treat)
}

/// Paired t-test aligned strictly on matching `biological_replicate_id`s across conditions.
pub fn paired_t_test_hierarchical(
    observations: &[HierarchicalObservation],
    control_condition: &str,
    treatment_condition: &str,
) -> EngineResult<TTestResult> {
    let ctrl_map = extract_replicate_means(observations, control_condition)?;
    let treat_map = extract_replicate_means(observations, treatment_condition)?;
    let mut ctrl = Vec::new();
    let mut treat = Vec::new();
    for (rep_id, &c_val) in &ctrl_map {
        if let Some(&t_val) = treat_map.get(rep_id) {
            ctrl.push(c_val);
            treat.push(t_val);
        }
    }
    if ctrl.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "paired_t_test_hierarchical requires >= 2 shared biological_replicate_id pairs (found {})",
            ctrl.len()
        )));
    }
    paired_t_test(&ctrl, &treat)
}

/// End-to-end replicate-aware two-condition comparison combining SuperPlots, Pseudoreplication Guard,
/// Welch's t-test, optional paired t-test, permutation test, REML LME (when nested), and effect sizes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HierarchicalComparisonReport {
    pub control_condition: String,
    pub treatment_condition: String,
    pub superplot: SuperPlotSummary,
    pub welch_on_replicates: Option<TTestResult>,
    pub paired_on_replicates: Option<TTestResult>,
    pub permutation_on_replicates: Option<PermutationTestResult>,
    pub lme_reml: Option<RandomInterceptLmeResult>,
    pub effect_sizes_on_replicates: Option<EffectSizeSummary>,
}

/// Run a complete, anti-pseudoreplication two-condition analysis on hierarchical observations.
pub fn compare_conditions_hierarchical(
    observations: &[HierarchicalObservation],
    control_condition: &str,
    treatment_condition: &str,
    seed: u64,
) -> EngineResult<HierarchicalComparisonReport> {
    validate_observations(observations)?;
    let filtered: Vec<HierarchicalObservation> = observations
        .iter()
        .filter(|o| o.condition == control_condition || o.condition == treatment_condition)
        .cloned()
        .collect();
    let superplot = build_superplot_summary(&filtered, &SuperPlotOptions::default())?;

    let ctrl_map = extract_replicate_means(&filtered, control_condition)?;
    let treat_map = extract_replicate_means(&filtered, treatment_condition)?;
    let ctrl: Vec<f64> = ctrl_map.values().copied().collect();
    let treat: Vec<f64> = treat_map.values().copied().collect();

    let welch_on_replicates = if ctrl.len() >= 2 && treat.len() >= 2 {
        Some(welch_t_test(&ctrl, &treat)?)
    } else {
        None
    };
    let paired_on_replicates =
        paired_t_test_hierarchical(&filtered, control_condition, treatment_condition).ok();
    let permutation_on_replicates = if !ctrl.is_empty() && !treat.is_empty() {
        Some(permutation_test(&ctrl, &treat, 50_000, 10_000, seed)?)
    } else {
        None
    };
    let lme_reml = fit_random_intercept_lme(
        &filtered,
        control_condition,
        treatment_condition,
        LmeEstimationMethod::Reml,
    )
    .ok();
    let effect_sizes_on_replicates = if ctrl.len() >= 2 && treat.len() >= 2 {
        Some(compute_effect_sizes(&ctrl, &treat)?)
    } else {
        None
    };

    Ok(HierarchicalComparisonReport {
        control_condition: control_condition.to_string(),
        treatment_condition: treatment_condition.to_string(),
        superplot,
        welch_on_replicates,
        paired_on_replicates,
        permutation_on_replicates,
        lme_reml,
        effect_sizes_on_replicates,
    })
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::next_normal_f64;

    #[test]
    fn test_incomplete_beta_and_student_t_exact_analytical() {
        // Cauchy (df = 1): P(|T_1| >= 1) = 0.5
        let p1 = student_t_two_sided_p(1.0, 1.0).unwrap();
        assert!((p1 - 0.5).abs() < 1e-12, "p1={p1}");

        // df = 2: exact closed form P(|T_2| >= t) = 1 - |t| / sqrt(t^2 + 2)
        let p2 = student_t_two_sided_p(2.0, 2.0).unwrap();
        let exact_p2 = 1.0 - 2.0 / det_sqrt(6.0);
        assert!((p2 - exact_p2).abs() < 1e-12, "p2={p2} vs {exact_p2}");

        // Known critical values for two-sided alpha = 0.05
        assert!((student_t_two_sided_p(12.706_204_736_432_095, 1.0).unwrap() - 0.05).abs() < 1e-11);
        assert!((student_t_two_sided_p(4.302_652_729_911_275, 2.0).unwrap() - 0.05).abs() < 1e-11);
        assert!(
            (student_t_two_sided_p(2.228_138_851_964_938_5, 10.0).unwrap() - 0.05).abs() < 1e-11
        );
        assert!((student_t_two_sided_p(1.959_963_984_540_054, 1e9).unwrap() - 0.05).abs() < 1e-9);

        // Quantile roundtrip accuracy across df
        for df in [1.0, 2.0, 3.5, 10.0, 42.0, 500.0] {
            for p in [0.025, 0.2, 0.8, 0.975, 0.995] {
                let q = student_t_ppf(p, df).unwrap();
                let cdf = student_t_cdf(q, df).unwrap();
                assert!((cdf - p).abs() < 1e-10, "df={df} p={p} q={q} cdf={cdf}");
            }
        }
    }

    #[test]
    fn test_welch_and_paired_t_test_analytical() {
        // Exact analytical Welch t-test:
        // control = [10, 12, 14] -> mean=12, var=4, n=3, v0=4/3
        // treat   = [16, 18, 20, 22] -> mean=19, var=20/3, n=4, v1=5/3
        // diff = 7, se = sqrt(3), t = 7 / sqrt(3) = 4.041451884327381
        // df = 9 / ((16/9)/2 + (25/9)/3) = 9 / (8/9 + 25/27) = 9 / (49/27) = 243/49 = 4.959183673469388
        let ctrl = [10.0, 12.0, 14.0];
        let treat = [16.0, 18.0, 20.0, 22.0];
        let res = welch_t_test(&ctrl, &treat).unwrap();
        let expected_t = 7.0 / det_sqrt(3.0);
        let expected_df = 243.0 / 49.0;
        let expected_p = student_t_two_sided_p(expected_t, expected_df).unwrap();
        assert!((res.mean_difference - 7.0).abs() < 1e-12);
        assert!((res.t_statistic - expected_t).abs() < 1e-12);
        assert!((res.df - expected_df).abs() < 1e-12);
        assert!((res.p_value - expected_p).abs() < 1e-12);
        assert!(res.p_value < 0.011 && res.p_value > 0.009);
        assert!(res.ci95_low < 7.0 && res.ci95_high > 7.0);

        // Exact analytical Paired t-test:
        // diffs = [2, 4, 6] -> mean=4, sd=2, se=2/sqrt(3), t=2*sqrt(3)=3.4641016151377544, df=2
        // exact p = 1 - t/sqrt(t^2 + 2) = 1 - sqrt(12)/sqrt(14) = 1 - sqrt(6/7)
        let pre = [10.0, 20.0, 30.0];
        let post = [12.0, 24.0, 36.0];
        let pres = paired_t_test(&pre, &post).unwrap();
        let exact_paired_p = 1.0 - det_sqrt(6.0 / 7.0);
        assert!((pres.mean_difference - 4.0).abs() < 1e-12);
        assert!((pres.df - 2.0).abs() < 1e-12);
        assert!((pres.t_statistic - 2.0 * det_sqrt(3.0)).abs() < 1e-12);
        assert!((pres.p_value - exact_paired_p).abs() < 1e-12);
    }

    #[test]
    fn test_exact_and_mc_permutation_tests() {
        // Completely separated groups of size 4 each: C(8, 4) = 70
        // Exactly 2 extreme partitions (all treat vs all ctrl, and vice versa) => exact p = 2/70
        let ctrl = [1.0, 2.0, 3.0, 4.0];
        let treat = [10.0, 11.0, 12.0, 13.0];
        let exact = permutation_test(&ctrl, &treat, 1000, 1000, 42).unwrap();
        assert!(exact.is_exact);
        assert_eq!(exact.n_permutations, 70);
        assert_eq!(exact.extreme_count, 2);
        assert!((exact.p_value - 2.0 / 70.0).abs() < 1e-12);

        // Deterministic Monte Carlo mode (force cap = 10 < 70)
        let mc1 = permutation_test(&ctrl, &treat, 10, 2000, 12345).unwrap();
        let mc2 = permutation_test(&ctrl, &treat, 10, 2000, 12345).unwrap();
        assert!(!mc1.is_exact);
        assert_eq!(mc1, mc2);
        assert!(mc1.p_value < 0.05);

        // Paired exact sign-flip test: n = 5 all positive => 2 / 32 = 0.0625
        let paired_perm = paired_permutation_test(
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[2.0, 4.0, 6.0, 8.0, 10.0],
            1000,
            7,
        )
        .unwrap();
        assert!(paired_perm.is_exact);
        assert_eq!(paired_perm.n_permutations, 32);
        assert!((paired_perm.p_value - 2.0 / 32.0).abs() < 1e-12);
    }

    #[test]
    fn test_superplot_summary_and_pseudoreplication_guard() {
        let mut obs = Vec::new();
        // Control: only 2 biological replicates (triggers < 3 warning), unbalanced 10 vs 40 cells (ratio 4x)
        for i in 0..10 {
            obs.push(
                HierarchicalObservation::new("ctrl", "rep1", 10.0 + (i as f64) * 0.1)
                    .with_fov("fov1")
                    .with_object(format!("c{i}")),
            );
        }
        for i in 0..40 {
            obs.push(
                HierarchicalObservation::new("ctrl", "rep2", 20.0 + (i as f64) * 0.01)
                    .with_fov("fov2")
                    .with_object(format!("c{i}")),
            );
        }
        // Treatment: 3 balanced replicates
        for r in 1..=3 {
            for i in 0..15 {
                obs.push(
                    HierarchicalObservation::new("treat", format!("t_rep{r}"), 25.0 + (r as f64))
                        .with_technical_replicate(format!("tech{}", i % 2))
                        .with_object(format!("t{r}_{i}")),
                );
            }
        }

        let summary = build_superplot_summary(
            &obs,
            &SuperPlotOptions {
                min_bio_replicates: 3,
                max_imbalance_ratio: 2.0,
                cell_level_inference_requested: true,
            },
        )
        .unwrap();

        assert!(!summary.guard.is_inference_safe);
        let kinds: BTreeSet<PseudoreplicationFlagKind> =
            summary.guard.flags.iter().map(|f| f.kind).collect();
        assert!(kinds.contains(&PseudoreplicationFlagKind::InsufficientBiologicalReplicates));
        assert!(kinds.contains(&PseudoreplicationFlagKind::UnequalReplicatePooling));
        assert!(kinds.contains(&PseudoreplicationFlagKind::CellLevelInferenceAttempted));

        let ctrl_s = &summary.conditions["ctrl"];
        assert_eq!(ctrl_s.n_bio_replicates, 2);
        assert_eq!(ctrl_s.n_total_objects, 50);
        assert!((ctrl_s.imbalance_ratio - 4.0).abs() < 1e-12);
        // Condition mean across biological replicates weights rep1 (~10.45) and rep2 (~20.195) equally,
        // whereas pooled mean is pulled heavily toward rep2 (~18.25).
        assert!((ctrl_s.mean_of_replicate_means - 15.3225).abs() < 1e-6);
        assert!(ctrl_s.pooled_cell_mean > 18.0);
        assert_eq!(ctrl_s.replicates[0].cell_values.len(), 10);
        assert_eq!(ctrl_s.replicates[1].cell_values.len(), 40);
    }

    #[test]
    fn test_reml_lme_recovers_fixed_effect_and_icc_and_prevents_pseudoreplication() {
        // 1. Null-effect pseudoreplication trap:
        // True beta = 0.0, huge between-replicate variance (sigma_rep = 3.0), small within-cell noise (sigma_cell = 0.5).
        // 4 control replicates and 4 treatment replicates, 200 cells each (1,600 total cells).
        // Because of replicate random effects, replicate means differ slightly by chance (~2.0 units),
        // making a naive cell-level t-test scream p < 1e-10 while REML LME correctly stays non-significant!
        let mut rng = deterministic_rng(20260417);
        let ctrl_rep_offsets = [-2.5, -0.8, 1.2, 2.1]; // mean = 0.0
        let treat_rep_offsets = [-1.4, 0.7, 2.3, 3.6]; // mean = 1.3 (well within replicate SD ~ 2.1!)
        let mut obs_null = Vec::new();
        let mut ctrl_cells = Vec::new();
        let mut treat_cells = Vec::new();

        for (r, &u) in ctrl_rep_offsets.iter().enumerate() {
            for c in 0..200 {
                let y = 10.0 + u + 0.5 * next_normal_f64(&mut rng);
                ctrl_cells.push(y);
                obs_null.push(
                    HierarchicalObservation::new("ctrl", format!("c_{r}"), y)
                        .with_object(format!("cell_{c}")),
                );
            }
        }
        for (r, &u) in treat_rep_offsets.iter().enumerate() {
            for c in 0..200 {
                let y = 10.0 + u + 0.5 * next_normal_f64(&mut rng);
                treat_cells.push(y);
                obs_null.push(
                    HierarchicalObservation::new("treat", format!("t_{r}"), y)
                        .with_object(format!("cell_{c}")),
                );
            }
        }

        // Naive cell-level Welch t-test falsely produces p < 1e-10!
        let naive_cell_test = welch_t_test(&ctrl_cells, &treat_cells).unwrap();
        assert!(
            naive_cell_test.p_value < 1e-10,
            "expected naive cell-level p < 1e-10, got {}",
            naive_cell_test.p_value
        );

        // REML LME respects biological replicate hierarchy: df_satterthwaite == G - 2 = 6, p >> 0.05!
        let lme_null =
            fit_random_intercept_lme(&obs_null, "ctrl", "treat", LmeEstimationMethod::Reml)
                .unwrap();
        assert!(
            (lme_null.df_satterthwaite - 6.0).abs() < 1e-6,
            "balanced Satterthwaite df should be G-2=6, got {}",
            lme_null.df_satterthwaite
        );
        assert!(
            lme_null.p_value > 0.30,
            "REML LME should NOT be falsely significant, got p={}",
            lme_null.p_value
        );
        assert!(
            lme_null.icc > 0.90,
            "high ICC expected when sigma_rep >> sigma_cell, got {}",
            lme_null.icc
        );
        assert!(
            (lme_null.sigma_cell - 0.5).abs() < 0.05,
            "sigma_cell={}",
            lme_null.sigma_cell
        );

        // 2. Parameter recovery test on large nested simulation:
        // True mu = 5.0, beta = 3.5, sigma_rep = 2.0, sigma_cell = 1.0 => true ICC = 4 / (4 + 1) = 0.80
        // Balanced 30 control + 30 treatment replicates, 40 cells each (2,400 cells)
        let mut rng2 = deterministic_rng(777);
        let mut obs_rec = Vec::new();
        for cond_idx in 0..2 {
            let cond = if cond_idx == 0 { "ctrl" } else { "treat" };
            let beta_part = if cond_idx == 0 { 0.0 } else { 3.5 };
            for r in 0..30 {
                let u = 2.0 * next_normal_f64(&mut rng2);
                for c in 0..40 {
                    let y = 5.0 + beta_part + u + 1.0 * next_normal_f64(&mut rng2);
                    obs_rec.push(
                        HierarchicalObservation::new(cond, format!("{cond}_r{r}"), y)
                            .with_object(format!("o{c}")),
                    );
                }
            }
        }
        let lme_rec =
            fit_random_intercept_lme(&obs_rec, "ctrl", "treat", LmeEstimationMethod::Reml).unwrap();
        assert!(
            (lme_rec.fixed_effect - 3.5).abs() < 0.8,
            "fixed_effect={}",
            lme_rec.fixed_effect
        );
        assert!(
            (lme_rec.sigma_cell - 1.0).abs() < 0.08,
            "sigma_cell={}",
            lme_rec.sigma_cell
        );
        assert!(
            (lme_rec.sigma_rep - 2.0).abs() < 0.4,
            "sigma_rep={}",
            lme_rec.sigma_rep
        );
        assert!((lme_rec.icc - 0.80).abs() < 0.08, "icc={}", lme_rec.icc);
        assert!(lme_rec.p_value < 1e-6, "p_value={}", lme_rec.p_value);
        assert!((lme_rec.df_satterthwaite - 58.0).abs() < 1e-6);

        // Verify REML balanced ANOVA exactness against closed-form MSB/MSW!
        let mle_rec =
            fit_random_intercept_lme(&obs_rec, "ctrl", "treat", LmeEstimationMethod::Mle).unwrap();
        // MLE variance component is slightly smaller than REML (factor (G-2)/G)
        assert!(mle_rec.var_rep < lme_rec.var_rep);
        assert!((mle_rec.fixed_effect - lme_rec.fixed_effect).abs() < 1e-10);
    }

    #[test]
    fn test_reml_lme_exact_balanced_anova_and_unbalanced_satterthwaite() {
        // Exact balanced ANOVA identity check:
        // 3 control replicates (means 10, 12, 14) and 3 treatment replicates (means 16, 18, 20),
        // m = 5 cells per replicate with identical within-cluster deviations [-2, -1, 0, 1, 2].
        // SSW = 6 * 10 = 60, N - G = 24 => MSW = 60 / 24 = 2.5 => sigma_cell^2 = 2.5 exactly!
        // SSB = 5 * (4 + 0 + 4 + 4 + 0 + 4) = 80, G - 2 = 4 => MSB = 80 / 4 = 20.0
        // sigma_rep^2 = (MSB - MSW) / m = (20.0 - 2.5) / 5 = 3.5 exactly!
        // ICC = 3.5 / (3.5 + 2.5) = 7/12 exactly!
        // Var(beta_hat) = (sigma_rep^2 + sigma_cell^2 / 5) * (1/3 + 1/3) = (3.5 + 0.5) * 2/3 = 8/3
        let devs = [-2.0, -1.0, 0.0, 1.0, 2.0];
        let mut obs = Vec::new();
        for (i, &m) in [10.0, 12.0, 14.0].iter().enumerate() {
            for (k, &d) in devs.iter().enumerate() {
                obs.push(
                    HierarchicalObservation::new("ctrl", format!("c{i}"), m + d)
                        .with_object(format!("o{k}")),
                );
            }
        }
        for (i, &m) in [16.0, 18.0, 20.0].iter().enumerate() {
            for (k, &d) in devs.iter().enumerate() {
                obs.push(
                    HierarchicalObservation::new("treat", format!("t{i}"), m + d)
                        .with_object(format!("o{k}")),
                );
            }
        }
        let fit =
            fit_random_intercept_lme(&obs, "ctrl", "treat", LmeEstimationMethod::Reml).unwrap();
        assert!((fit.intercept - 12.0).abs() < 1e-10);
        assert!((fit.fixed_effect - 6.0).abs() < 1e-10);
        assert!(
            (fit.var_cell - 2.5).abs() < 1e-8,
            "var_cell={}",
            fit.var_cell
        );
        assert!((fit.var_rep - 3.5).abs() < 1e-8, "var_rep={}", fit.var_rep);
        assert!((fit.icc - 7.0 / 12.0).abs() < 1e-8, "icc={}", fit.icc);
        assert!((fit.se_fixed_effect - det_sqrt(8.0 / 3.0)).abs() < 1e-8);
        assert!((fit.df_satterthwaite - 4.0).abs() < 1e-7);

        // Unbalanced cluster sizes (5, 25, 100 cells per replicate) still produce valid Satterthwaite df
        let mut rng = deterministic_rng(555);
        let mut unbal = Vec::new();
        let sizes = [5usize, 25, 100, 12];
        for cond in ["ctrl", "treat"] {
            let shift = if cond == "treat" { 2.5 } else { 0.0 };
            for (r, &sz) in sizes.iter().enumerate() {
                let u = 1.5 * next_normal_f64(&mut rng);
                for c in 0..sz {
                    let y = 10.0 + shift + u + 1.0 * next_normal_f64(&mut rng);
                    unbal.push(
                        HierarchicalObservation::new(cond, format!("{cond}_{r}"), y)
                            .with_object(format!("{c}")),
                    );
                }
            }
        }
        let ufit =
            fit_random_intercept_lme(&unbal, "ctrl", "treat", LmeEstimationMethod::Reml).unwrap();
        assert!(
            ufit.df_satterthwaite >= 4.0 && ufit.df_satterthwaite <= 8.0,
            "df={}",
            ufit.df_satterthwaite
        );
        assert!(ufit.p_value.is_finite() && (0.0..=1.0).contains(&ufit.p_value));
    }

    #[test]
    fn test_effect_sizes_hedges_cliff_fold_change() {
        let ctrl = [10.0, 11.0, 9.0, 10.5, 9.5];
        let treat = [20.0, 21.0, 19.0, 20.5, 19.5];
        let es = compute_effect_sizes(&ctrl, &treat).unwrap();
        assert!((es.mean_difference - 10.0).abs() < 1e-12);
        assert!((es.cliffs_delta - 1.0).abs() < 1e-12);
        assert!(es.cliffs_delta_ci95_low > 0.0 && es.cliffs_delta_ci95_high <= 1.0);
        assert!(es.hedges_g > 8.0 && es.hedges_g < es.cohens_d);
        assert!((es.fold_change.unwrap() - 2.0).abs() < 1e-12);
        assert!((es.log2_fold_change.unwrap() - 1.0).abs() < 1e-12);
        assert!(es.fold_change_ci95_low.unwrap() < 2.0 && es.fold_change_ci95_high.unwrap() > 2.0);
    }
}
