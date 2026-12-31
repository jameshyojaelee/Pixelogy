//! Quantitative Pathology & Design-Based Stereology Suite (Wave V2-4 Track 4A).
//!
//! **Research Use Only — Not for Clinical Diagnosis (RUO).**
//! Every public report struct in this module permanently carries
//! `ruo_notice = "Research Use Only — Not for Clinical Diagnosis (RUO)"`.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit parity):
//!
//! 1. **Quantitative IHC Biomarker Scoring (`analyze_ihc_scoring`)**:
//!    - Beer–Lambert OD stain deconvolution (H-DAB / custom) + dedicated nuclear and Voronoi
//!      membrane compartments for:
//!      - **Ki-67** (% nuclear positive & nuclear H-score)
//!      - **HER2** (`0` / `1+` / `2+` / `3+` membrane completeness & intensity scoring)
//!      - **ER / PR Allred** (Proportion Score `0..=5` + Intensity Score `0..=3` = `0` or `2..=8`)
//!      - **PD-L1** Tumor Proportion Score (**TPS %**) & Combined Positive Score (**CPS**)
//! 2. **Calibrated Brightfield Special Stain Presets (`analyze_brightfield_stain`)**:
//!    - Ruifrok–Johnston / Beer–Lambert OD color deconvolution presets for:
//!      - **Masson's Trichrome** (collagen fibrosis %)
//!      - **Picrosirius Red** (collagen fibrosis %)
//!      - **Oil Red O** (lipid droplet % area & droplet count)
//!      - **Alizarin Red S** (mineralization % & integrated OD)
//!      - **SA-$\beta$-gal** (senescence % positive area & senescent cell fraction)
//! 3. **Unbiased Stereology — Cavalieri Volume Estimator (`analyze_stereology_cavalieri_*`)**:
//!    - Exact Cavalieri volume $\hat{V} = T \cdot a_p \cdot \sum P_i$ from either direct
//!      section point counts or SURS `ChaCha8Rng`-seeded point-grid sampling of 2D mask stacks,
//!      with exact **Gundersen Coefficient of Error (CE)** for smoothness classes $m = 0$ and $m = 1$.
//! 4. **Unbiased Stereology — Optical Fractionator (`analyze_stereology_fractionator`)**:
//!    - Exact Gundersen 2D unbiased counting frames with forbidden exclusion lines (left edge
//!      and upper extension, bottom edge, lower-right extension) and optical disector Z-gates,
//!      computing $\hat{N} = Q^- / (\text{ssf} \cdot \text{asf} \cdot \text{hsf})$ with
//!      Schmitz–Hof and Gundersen ($m=0, m=1$) CE.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::histology::{
    deconvolve_rgb_od, fill_holes_2d, od_channel_floor, segment_ihc_nuclei, StainPreset,
};
use crate::math::{
    det_atan2, det_fabs, det_floor, det_log10, det_round, det_sqrt, deterministic_rng, median_f64,
    next_f64_unit, percentile_f64, NeumaierSum, PI, TAU,
};
use crate::microbio::crofton_perimeter_mask;
use crate::microscopy::{
    connected_components_2d, euclidean_distance_transform_2d, h_maxima_2d, threshold_otsu,
    voronoi_cytoplasmic_rings, watershed_2d,
};
use crate::provenance::hash_bytes_sha256;

/// Mandatory permanent Research Use Only (RUO) notice embedded on every public pathology &
/// stereology report struct.
pub const RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

// ===========================================================================
// Shared Deterministic Helpers
// ===========================================================================

struct DigestBuilder {
    bytes: Vec<u8>,
}

impl DigestBuilder {
    fn new() -> Self {
        Self {
            bytes: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn push_u8(&mut self, v: u8) {
        self.bytes.push(v);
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
        let canonical = if !v.is_finite() || v == 0.0 {
            0.0_f64
        } else {
            v
        };
        self.bytes.extend_from_slice(&canonical.to_le_bytes());
    }

    #[inline]
    fn push_str(&mut self, s: &str) {
        self.push_usize(s.len());
        self.bytes.extend_from_slice(s.as_bytes());
    }

    fn finish(self) -> String {
        hash_bytes_sha256(&self.bytes)
    }
}

fn validate_dims(width: usize, height: usize, actual_len: usize) -> EngineResult<usize> {
    let Some(n) = width.checked_mul(height) else {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} (overflow)"),
            actual: actual_len.to_string(),
        });
    };
    if width == 0 || height == 0 || actual_len != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: actual_len.to_string(),
        });
    }
    Ok(n)
}

fn sanitize_rgb_channel(src: &[f32]) -> Vec<f64> {
    let finite: Vec<f64> = src
        .iter()
        .map(|&v| f64::from(v))
        .filter(|x| x.is_finite())
        .collect();
    let fallback = median_f64(&finite).unwrap_or(255.0).max(1e-6);
    src.iter()
        .map(|&v| {
            let x = f64::from(v);
            if x.is_finite() {
                x.max(0.0)
            } else {
                fallback
            }
        })
        .collect()
}

fn normalize_vec3(v: [f64; 3]) -> [f64; 3] {
    let norm = det_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if norm <= 1e-12 || !norm.is_finite() {
        [1.0, 0.0, 0.0]
    } else {
        [v[0] / norm, v[1] / norm, v[2] / norm]
    }
}

fn cross_vec3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

// ===========================================================================
// 1. Quantitative IHC Scoring (Ki-67, HER2, ER/PR Allred, PD-L1 TPS & CPS)
// ===========================================================================

/// Supported quantitative IHC biomarker scoring modes (Research Use Only).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IhcAssayMode {
    #[default]
    #[serde(rename = "ki67")]
    Ki67,
    #[serde(rename = "her2")]
    Her2,
    #[serde(rename = "er_pr_allred")]
    ErPrAllred,
    #[serde(rename = "pdl1")]
    PdL1,
}

/// Research HER2 membrane score (`0`, `1+`, `2+`, `3+`, or `non_evaluable`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Her2Score {
    #[serde(rename = "0")]
    Zero,
    #[serde(rename = "1+")]
    OnePlus,
    #[serde(rename = "2+")]
    TwoPlus,
    #[serde(rename = "3+")]
    ThreePlus,
    #[serde(rename = "non_evaluable")]
    NonEvaluable,
}

impl Her2Score {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Zero => "0",
            Self::OnePlus => "1+",
            Self::TwoPlus => "2+",
            Self::ThreePlus => "3+",
            Self::NonEvaluable => "non_evaluable",
        }
    }
}

/// Cell compartment lineage label used by PD-L1 TPS & CPS scoring.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IhcCellClass {
    Tumor,
    Immune,
}

fn default_ihc_tau_tissue() -> f64 {
    0.08
}
fn default_ihc_t1() -> f64 {
    0.10
}
fn default_ihc_t2() -> f64 {
    0.30
}
fn default_ihc_t3() -> f64 {
    0.60
}
fn default_ihc_mem_weak() -> f64 {
    0.10
}
fn default_ihc_mem_mod() -> f64 {
    0.25
}
fn default_ihc_mem_strong() -> f64 {
    0.50
}
fn default_ihc_min_nuc_area() -> usize {
    12
}
fn default_ihc_h_max() -> f64 {
    0.8
}
fn default_ihc_mem_ring_px() -> usize {
    4
}
fn default_ihc_mem_sectors() -> usize {
    12
}
fn default_ihc_complete_frac() -> f64 {
    0.80
}
fn default_ihc_incomplete_frac() -> f64 {
    0.25
}
fn default_ihc_her2_cutoff() -> f64 {
    10.0
}
fn default_ihc_immune_max_area() -> usize {
    45
}

/// Parameters for Beer–Lambert OD IHC biomarker scoring (`Ki-67`, `HER2`, `ER/PR Allred`, `PD-L1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IhcScoringParams {
    #[serde(default)]
    pub mode: IhcAssayMode,
    #[serde(default)]
    pub stain_preset: StainPreset,
    #[serde(default)]
    pub white_point_rgb: Option<[f64; 3]>,
    #[serde(default = "default_ihc_tau_tissue")]
    pub tau_tissue_od: f64,
    /// Nuclear 1+ DAB OD threshold (Ki-67 & ER/PR Allred, default `0.10`).
    #[serde(default = "default_ihc_t1")]
    pub tier_1_od: f64,
    /// Nuclear 2+ DAB OD threshold (default `0.30`).
    #[serde(default = "default_ihc_t2")]
    pub tier_2_od: f64,
    /// Nuclear 3+ DAB OD threshold (default `0.60`).
    #[serde(default = "default_ihc_t3")]
    pub tier_3_od: f64,
    /// Membrane weak/faint 1+ DAB OD threshold (HER2 & PD-L1, default `0.10`).
    #[serde(default = "default_ihc_mem_weak")]
    pub membrane_weak_od: f64,
    /// Membrane moderate 2+ DAB OD threshold (HER2, default `0.25`).
    #[serde(default = "default_ihc_mem_mod")]
    pub membrane_moderate_od: f64,
    /// Membrane intense 3+ DAB OD threshold (HER2, default `0.50`).
    #[serde(default = "default_ihc_mem_strong")]
    pub membrane_strong_od: f64,
    #[serde(default = "default_ihc_min_nuc_area")]
    pub min_nucleus_area_px: usize,
    #[serde(default = "default_ihc_h_max")]
    pub nuclei_h_maxima_h: f64,
    /// Membrane ring radial expansion in pixels around each nucleus (default `4`).
    #[serde(default = "default_ihc_mem_ring_px")]
    pub membrane_ring_px: usize,
    /// Number of angular sectors around each nucleus for membrane completeness (default `12`).
    #[serde(default = "default_ihc_mem_sectors")]
    pub membrane_sectors: usize,
    /// Minimum stained-sector fraction to call a complete circumferential membrane (default `0.80`).
    #[serde(default = "default_ihc_complete_frac")]
    pub membrane_complete_fraction: f64,
    /// Minimum stained-sector fraction to call partial/incomplete membrane staining (default `0.25`).
    #[serde(default = "default_ihc_incomplete_frac")]
    pub membrane_incomplete_fraction: f64,
    /// Slide-level positive cell % cutoff for HER2 research scoring (default `10.0%`).
    #[serde(default = "default_ihc_her2_cutoff")]
    pub her2_positive_cutoff_pct: f64,
    /// Maximum nuclear area (px) for automatic immune-cell classification in PD-L1 mode when no
    /// explicit `cell_class_mask` is supplied (default `45`).
    #[serde(default = "default_ihc_immune_max_area")]
    pub pdl1_immune_max_area_px: usize,
    /// Optional physical pixel size in µm/px (`None` = uncalibrated; physical mm² & cells/mm² stay `None`).
    #[serde(default, alias = "pixel_size_um")]
    pub um_per_px: Option<f64>,
}

impl Default for IhcScoringParams {
    fn default() -> Self {
        Self {
            mode: IhcAssayMode::Ki67,
            stain_preset: StainPreset::HDab,
            white_point_rgb: None,
            tau_tissue_od: default_ihc_tau_tissue(),
            tier_1_od: default_ihc_t1(),
            tier_2_od: default_ihc_t2(),
            tier_3_od: default_ihc_t3(),
            membrane_weak_od: default_ihc_mem_weak(),
            membrane_moderate_od: default_ihc_mem_mod(),
            membrane_strong_od: default_ihc_mem_strong(),
            min_nucleus_area_px: default_ihc_min_nuc_area(),
            nuclei_h_maxima_h: default_ihc_h_max(),
            membrane_ring_px: default_ihc_mem_ring_px(),
            membrane_sectors: default_ihc_mem_sectors(),
            membrane_complete_fraction: default_ihc_complete_frac(),
            membrane_incomplete_fraction: default_ihc_incomplete_frac(),
            her2_positive_cutoff_pct: default_ihc_her2_cutoff(),
            pdl1_immune_max_area_px: default_ihc_immune_max_area(),
            um_per_px: None,
        }
    }
}

/// Per-cell quantitative IHC compartment readout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IhcCellRecord {
    pub cell_id: u32,
    pub cell_class: IhcCellClass,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub nuclear_area_px: usize,
    pub membrane_area_px: usize,
    pub nuclear_dab_od: f64,
    pub membrane_dab_od: f64,
    pub membrane_completeness: f64,
    /// Fraction of angular membrane sectors around the nucleus that had observed ring pixels.
    pub observed_sector_fraction: f64,
    pub tier: u8,
    pub is_positive: bool,
}

/// HER2 membrane scoring summary (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Her2Summary {
    pub ruo_notice: String,
    pub evaluable: bool,
    pub score: Her2Score,
    pub score_label: String,
    pub tier_counts: [usize; 4],
    pub pct_3plus_complete_intense: Option<f64>,
    pub pct_2plus_or_higher_complete: Option<f64>,
    pub pct_1plus_or_higher: Option<f64>,
    pub mean_membrane_completeness_pct: Option<f64>,
    pub mean_membrane_od: Option<f64>,
}

/// ER/PR Allred scoring summary (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AllredSummary {
    pub ruo_notice: String,
    pub evaluable: bool,
    pub proportion_score: Option<u8>,
    pub intensity_score: Option<u8>,
    pub total_score: Option<u8>,
    pub positive_nuclear_pct: Option<f64>,
    pub positive_research_flag: Option<bool>,
}

/// PD-L1 TPS & CPS scoring summary (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdL1Summary {
    pub ruo_notice: String,
    pub evaluable: bool,
    pub total_tumor_cells: usize,
    pub positive_tumor_cells: usize,
    pub total_immune_cells: usize,
    pub positive_immune_cells: usize,
    /// Tumor Proportion Score: `100 * positive_tumor / total_tumor` in `[0, 100]` (`None` when `total_tumor == 0`).
    pub tps_pct: Option<f64>,
    /// Combined Positive Score capped at `100.0`: `min(100, 100 * (pos_tumor + pos_immune) / total_tumor)` (`None` when `total_tumor == 0`).
    pub cps: Option<f64>,
    /// Uncapped CPS ratio for numerical diagnostics (`None` when `total_tumor == 0`).
    pub cps_uncapped: Option<f64>,
}

/// Complete Quantitative IHC Biomarker Scoring Report (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IhcScoringReport {
    pub ruo_notice: String,
    pub mode: IhcAssayMode,
    pub evaluable: bool,
    pub evaluation_status: String,
    pub width: usize,
    pub height: usize,
    pub white_point_rgb: [f64; 3],
    pub condition_number: f64,
    pub reconstruction_rmse: f64,
    pub tissue_area_px: usize,
    pub tissue_fraction: f64,
    pub total_cells: usize,
    pub tumor_cell_count: usize,
    pub immune_cell_count: usize,
    pub positive_cell_count: usize,
    pub positive_cell_pct: Option<f64>,
    pub tier_counts: [usize; 4],
    pub h_score: Option<f64>,
    pub ki67_positive_pct: Option<f64>,
    pub her2: Option<Her2Summary>,
    pub allred: Option<AllredSummary>,
    pub pdl1: Option<PdL1Summary>,
    /// Physical calibration in µm/px (`None` when uncalibrated; physical mm² & cells/mm² stay `None`).
    pub um_per_px: Option<f64>,
    pub calibration_source: String,
    pub tissue_area_mm2: Option<f64>,
    pub cells_per_mm2: Option<f64>,
    pub positive_cells_per_mm2: Option<f64>,
    pub cells: Vec<IhcCellRecord>,
    pub report_sha256: String,
}

fn classify_od_tier(od: f64, t1: f64, t2: f64, t3: f64) -> u8 {
    if od >= t3 {
        3
    } else if od >= t2 {
        2
    } else if od >= t1 {
        1
    } else {
        0
    }
}

fn compute_allred_scores(pos_pct: f64, tier_counts: [usize; 4]) -> (u8, u8, u8) {
    let pos_count = tier_counts[1] + tier_counts[2] + tier_counts[3];
    if pos_count == 0 || pos_pct <= 0.0 {
        return (0, 0, 0);
    }
    let ps: u8 = if pos_pct < 1.0 {
        1
    } else if pos_pct < 10.0 {
        2
    } else if pos_pct < 33.0 {
        3
    } else if pos_pct <= 66.0 {
        4
    } else {
        5
    };
    let mean_pos_tier =
        (tier_counts[1] as f64 + 2.0 * (tier_counts[2] as f64) + 3.0 * (tier_counts[3] as f64))
            / (pos_count as f64);
    let is_score: u8 = if mean_pos_tier < 1.5 {
        1
    } else if mean_pos_tier < 2.5 {
        2
    } else {
        3
    };
    (ps, is_score, ps + is_score)
}

/// Analyze IHC brightfield RGB slides using Beer–Lambert OD stain separation and dedicated
/// nuclear/membrane compartments for **Ki-67**, **HER2 (0/1+/2+/3+)**, **ER/PR Allred (0–8)**,
/// and **PD-L1 (TPS & CPS)**.
#[allow(clippy::too_many_arguments)]
pub fn analyze_ihc_scoring(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    nuclei_labels_opt: Option<&[u32]>,
    cell_class_mask_opt: Option<&[u8]>,
    params: &IhcScoringParams,
) -> EngineResult<IhcScoringReport> {
    let n = validate_dims(width, height, r.len())?;
    validate_dims(width, height, g.len())?;
    validate_dims(width, height, b.len())?;
    if let Some(lbl) = nuclei_labels_opt {
        validate_dims(width, height, lbl.len())?;
    }
    if let Some(cm) = cell_class_mask_opt {
        validate_dims(width, height, cm.len())?;
    }
    if !params.tau_tissue_od.is_finite()
        || params.tau_tissue_od < 0.0
        || !params.tier_1_od.is_finite()
        || !params.tier_2_od.is_finite()
        || !params.tier_3_od.is_finite()
        || params.tier_1_od < 0.0
        || params.tier_2_od < params.tier_1_od
        || params.tier_3_od < params.tier_2_od
    {
        return Err(EngineError::InvalidInput(
            "invalid IHC OD thresholds: require finite 0 <= tier_1 <= tier_2 <= tier_3".into(),
        ));
    }
    if !params.membrane_weak_od.is_finite()
        || !params.membrane_moderate_od.is_finite()
        || !params.membrane_strong_od.is_finite()
        || params.membrane_weak_od < 0.0
        || params.membrane_moderate_od < params.membrane_weak_od
        || params.membrane_strong_od < params.membrane_moderate_od
    {
        return Err(EngineError::InvalidInput(
            "invalid IHC membrane OD thresholds: require finite 0 <= weak <= moderate <= strong"
                .into(),
        ));
    }
    if !params.membrane_incomplete_fraction.is_finite()
        || !params.membrane_complete_fraction.is_finite()
        || params.membrane_incomplete_fraction < 0.0
        || params.membrane_complete_fraction < params.membrane_incomplete_fraction
        || params.membrane_complete_fraction > 1.0
    {
        return Err(EngineError::InvalidInput(
            "invalid membrane completeness fractions: require finite 0 <= incomplete <= complete <= 1"
                .into(),
        ));
    }
    if !params.her2_positive_cutoff_pct.is_finite()
        || params.her2_positive_cutoff_pct <= 0.0
        || params.her2_positive_cutoff_pct > 100.0
    {
        return Err(EngineError::InvalidInput(
            "her2_positive_cutoff_pct must be finite in (0, 100]".into(),
        ));
    }
    match params.stain_preset {
        StainPreset::HDab | StainPreset::HAec | StainPreset::Custom(_) => {}
        StainPreset::HE => {
            return Err(EngineError::InvalidInput(
                "incompatible stain_preset 'he' for IHC biomarker scoring: stain 2 is Eosin, not an IHC chromogen (use 'hdab', 'haec', or 'custom')".into(),
            ));
        }
        StainPreset::FastRedFastBlueDab => {
            return Err(EngineError::InvalidInput(
                "incompatible stain_preset 'fast_red_fast_blue_dab' for 2-stain Hematoxylin+chromogen IHC scoring (use 'hdab', 'haec', or 'custom')".into(),
            ));
        }
    }

    let rf = sanitize_rgb_channel(r);
    let gf = sanitize_rgb_channel(g);
    let bf = sanitize_rgb_channel(b);

    let dec = deconvolve_rgb_od(
        &rf,
        &gf,
        &bf,
        width,
        height,
        params.stain_preset,
        params.white_point_rgb,
    )?;
    let wp = dec.white_point_rgb;

    let valid_um_per_px = params.um_per_px.filter(|v| v.is_finite() && *v > 0.0);

    // 1. Tissue mask (||OD||_2 >= tau_tissue_od) with scale-invariant physical sensor floor
    let floor_r = od_channel_floor(wp[0]);
    let floor_g = od_channel_floor(wp[1]);
    let floor_b = od_channel_floor(wp[2]);
    let mut tissue_mask = vec![false; n];
    let mut tissue_area_px = 0usize;
    let mut h_od = vec![0.0_f64; n];
    let mut dab_od = vec![0.0_f64; n];
    let mut od_norm_buf = vec![0.0_f64; n];
    let mut od_norm_tiss = Vec::new();
    let is_hdab = matches!(params.stain_preset, StainPreset::HDab);
    let check_pdl1_brown = matches!(params.mode, IhcAssayMode::PdL1) && is_hdab;
    let mut brown_nuc_ok = if check_pdl1_brown {
        vec![false; n]
    } else {
        Vec::new()
    };
    let mut brown_mem_ok = if check_pdl1_brown {
        vec![false; n]
    } else {
        Vec::new()
    };

    for i in 0..n {
        let od_r = (-det_log10((rf[i].max(floor_r) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gf[i].max(floor_g) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bf[i].max(floor_b) / wp[2]).clamp(1e-6, 10.0))).max(0.0);
        let od_norm = det_sqrt(od_r * od_r + od_g * od_g + od_b * od_b);
        od_norm_buf[i] = od_norm;
        h_od[i] = f64::from(dec.stain1_od[i]);
        dab_od[i] = f64::from(dec.stain2_od[i]);
        if check_pdl1_brown {
            // Physical Beer-Lambert H-DAB chromaticity guard: both Hematoxylin and DAB absorb more
            // green than red (od_g > od_r) with low orthogonal green-cast residual (`stain3_od`),
            // whereas cyan/mint-green microscope illumination casts have od_g <= od_r or high
            // positive residual along `H x DAB`.
            let is_sat_dark = rf[i] < 0.05 * wp[0] && gf[i] < 0.05 * wp[1];
            let res_od = f64::from(dec.stain3_od[i]);
            let low_res = res_od < 0.20 * dab_od[i].max(0.05);
            let g_gt_r = od_g > od_r + 0.015;
            brown_nuc_ok[i] = (g_gt_r && low_res) || is_sat_dark;
            brown_mem_ok[i] = (g_gt_r && low_res) || is_sat_dark;
        }
        if od_norm >= params.tau_tissue_od {
            tissue_mask[i] = true;
            tissue_area_px += 1;
            od_norm_tiss.push(od_norm);
        }
    }

    // Diffuse stroma DAB color-cast baseline subtraction (auto white-point H-DAB on dense tissue):
    // subtracts uniform warm/yellow illumination bleed from the brightest 25% of tissue pixels
    // without touching clean slides (where bg_dab <= 0.015).
    let tissue_fraction = (tissue_area_px as f64) / (n as f64);
    if is_hdab
        && params.white_point_rgb.is_none()
        && tissue_fraction > 0.50
        && !od_norm_tiss.is_empty()
    {
        if let Some(q25) = percentile_f64(&od_norm_tiss, 25.0) {
            let mut bright_dab = Vec::new();
            for i in 0..n {
                if tissue_mask[i] && od_norm_buf[i] <= q25 {
                    bright_dab.push(dab_od[i]);
                }
            }
            if let Some(bg_dab) = median_f64(&bright_dab) {
                if bg_dab > 0.015 {
                    let sub = bg_dab.min(0.09);
                    for v in &mut dab_od {
                        *v = (*v - sub).max(0.0);
                    }
                }
            }
        }
    }

    let is_membranous = matches!(params.mode, IhcAssayMode::Her2 | IhcAssayMode::PdL1);

    // Physical magnification scaling for PD-L1 nuclear area & immune cutoff (relative to 0.50 um/px)
    let eff_min_nuc_area = if matches!(params.mode, IhcAssayMode::PdL1)
        && params.min_nucleus_area_px == default_ihc_min_nuc_area()
    {
        if let Some(um) = valid_um_per_px {
            let s = 0.50 / um;
            det_round(((params.min_nucleus_area_px as f64) * s * s).clamp(3.0, 64.0)) as usize
        } else {
            params.min_nucleus_area_px
        }
    } else {
        params.min_nucleus_area_px
    };
    let eff_pdl1_immune_max_area = if matches!(params.mode, IhcAssayMode::PdL1)
        && params.pdl1_immune_max_area_px == default_ihc_immune_max_area()
    {
        if let Some(um) = valid_um_per_px {
            let s = 0.50 / um;
            det_round(((params.pdl1_immune_max_area_px as f64) * s * s).clamp(6.0, 400.0)) as usize
        } else {
            params.pdl1_immune_max_area_px
        }
    } else {
        params.pdl1_immune_max_area_px
    };

    // 2. Nuclear segmentation (explicit mask preserving original cell_ids OR Beer-Lambert watershed)
    let (nuclei_labels, nuclei_count, orig_cell_ids) = if let Some(lbl) = nuclei_labels_opt {
        let mut unique_ids: BTreeSet<u32> = BTreeSet::new();
        for &l in lbl {
            if l > 0 {
                unique_ids.insert(l);
            }
        }
        let mut to_dense: BTreeMap<u32, u32> = BTreeMap::new();
        let mut orig_ids: Vec<u32> = Vec::with_capacity(unique_ids.len() + 1);
        orig_ids.push(0);
        for orig_id in unique_ids {
            let dense_id = orig_ids.len() as u32;
            to_dense.insert(orig_id, dense_id);
            orig_ids.push(orig_id);
        }
        let remapped: Vec<u32> = lbl
            .iter()
            .map(|l| to_dense.get(l).copied().unwrap_or(0))
            .collect();
        let cnt = orig_ids.len() - 1;
        (remapped, cnt, orig_ids)
    } else if tissue_area_px == 0 {
        (vec![0u32; n], 0, vec![0u32])
    } else {
        // Nuclear IHC (Ki-67, ER/PR): independent dual-channel Hematoxylin + DAB thresholding so
        // intense brown DAB+ nuclei never suppress blue Hematoxylin-only negative nuclei.
        // Membranous IHC (HER2, PD-L1): segment from Hematoxylin (`nuclear_channel_only`) while
        // preserving blue tumor nuclei with mild cytoplasmic DAB blush.
        let (seg_lbl, seg_cnt) = segment_ihc_nuclei(
            &rf,
            &gf,
            &bf,
            width,
            height,
            wp,
            dec.stain_matrix,
            &tissue_mask,
            &h_od,
            &dab_od,
            params.tier_1_od,
            is_membranous,
            params.nuclei_h_maxima_h,
            eff_min_nuc_area,
        );
        let orig_ids: Vec<u32> = (0..=(seg_cnt as u32)).collect();
        (seg_lbl, seg_cnt, orig_ids)
    };

    // 3. Per-cell nuclear geometry & DAB statistics (computed before ring expansion so
    //    default membrane_ring_px can adapt to nuclear characteristic radius / um_per_px)
    let mut nuc_area = vec![0usize; nuclei_count + 1];
    let mut nuc_sx = vec![NeumaierSum::new(); nuclei_count + 1];
    let mut nuc_sy = vec![NeumaierSum::new(); nuclei_count + 1];
    let mut nuc_dab = vec![NeumaierSum::new(); nuclei_count + 1];
    let mut class_votes = vec![[0usize; 3]; nuclei_count + 1];

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let cid = nuclei_labels[idx] as usize;
            if cid > 0 && cid <= nuclei_count {
                nuc_area[cid] += 1;
                nuc_sx[cid].add(x as f64);
                nuc_sy[cid].add(y as f64);
                let d_val = if check_pdl1_brown && !brown_nuc_ok[idx] {
                    0.0
                } else {
                    dab_od[idx]
                };
                nuc_dab[cid].add(d_val);
                if let Some(cm) = cell_class_mask_opt {
                    let c = (cm[idx] as usize).min(2);
                    class_votes[cid][c] += 1;
                }
            }
        }
    }

    let centroids: Vec<(f64, f64)> = (0..=nuclei_count)
        .map(|cid| {
            if nuc_area[cid] > 0 {
                (
                    nuc_sx[cid].total() / (nuc_area[cid] as f64),
                    nuc_sy[cid].total() / (nuc_area[cid] as f64),
                )
            } else {
                (0.0, 0.0)
            }
        })
        .collect();

    // 4. Scale-adaptive Voronoi membrane ring expansion (for HER2 & PD-L1)
    let ring_px = if params.membrane_ring_px == default_ihc_mem_ring_px() && is_membranous {
        let areas_f64: Vec<f64> = nuc_area
            .iter()
            .skip(1)
            .filter(|&&a| a > 0)
            .map(|&a| a as f64)
            .collect();
        let med_area = median_f64(&areas_f64).unwrap_or(50.0);
        let char_r = det_sqrt(med_area / PI);
        match params.mode {
            IhcAssayMode::Her2 => {
                let r_char = det_round((0.75 * char_r).max(4.0)).clamp(4.0, 20.0) as usize;
                if let Some(um) = valid_um_per_px {
                    let r_um = det_round(5.0 / um).clamp(3.0, 20.0) as usize;
                    r_char.max(r_um)
                } else {
                    r_char
                }
            }
            IhcAssayMode::PdL1 => {
                if let Some(um) = valid_um_per_px {
                    det_round(2.0 / um).clamp(2.0, 16.0) as usize
                } else {
                    4
                }
            }
            _ => params.membrane_ring_px.max(1),
        }
    } else {
        params.membrane_ring_px.max(1)
    };
    let membrane_ring_labels: Vec<u32> = if nuclei_count > 0 && is_membranous {
        match voronoi_cytoplasmic_rings(
            &nuclei_labels,
            width,
            height,
            1.0,
            0.0,
            ring_px as f64,
            Some(&tissue_mask),
        ) {
            Ok((_whole, ring)) => ring,
            Err(_) => vec![0u32; n],
        }
    } else {
        vec![0u32; n]
    };

    let n_sectors = params.membrane_sectors.clamp(4, 36);
    let mut mem_area = vec![0usize; nuclei_count + 1];
    let mut mem_sector_vals: Vec<Vec<Vec<f64>>> = if is_membranous && nuclei_count > 0 {
        (0..=nuclei_count)
            .map(|_| vec![Vec::new(); n_sectors])
            .collect()
    } else {
        Vec::new()
    };

    if is_membranous && nuclei_count > 0 {
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                let idx = row + x;
                let cid = membrane_ring_labels[idx] as usize;
                if cid > 0 && cid <= nuclei_count {
                    mem_area[cid] += 1;
                    let (cx, cy) = centroids[cid];
                    let ang = det_atan2((y as f64) - cy, (x as f64) - cx);
                    let norm_ang = if ang < 0.0 { ang + TAU } else { ang };
                    let sec = (det_floor((norm_ang / TAU) * (n_sectors as f64)) as usize)
                        .min(n_sectors - 1);
                    let d_val = if check_pdl1_brown && !brown_mem_ok[idx] {
                        0.0
                    } else {
                        dab_od[idx]
                    };
                    mem_sector_vals[cid][sec].push(d_val);
                }
            }
        }
    }

    let mut cells = Vec::with_capacity(nuclei_count);
    let mut tier_counts = [0usize; 4];
    let mut tumor_tier_counts = [0usize; 4];
    let mut tumor_total = 0usize;
    let mut tumor_pos = 0usize;
    let mut immune_total = 0usize;
    let mut immune_pos = 0usize;
    let mut sum_completeness = NeumaierSum::new();
    let mut sum_mem_od = NeumaierSum::new();
    let mut tumor_sum_completeness = NeumaierSum::new();
    let mut tumor_sum_mem_od = NeumaierSum::new();

    // On intense-DAB Ki-67 slides (auto white-point, default tier_1_od = 0.10, p99.5 DAB >= 1.15),
    // faint 0.10-0.20 cytoplasmic/adjacent DAB spillover bleeds onto neighboring blue nuclei;
    // scaling the nuclear positivity floor modestly (`0.14 * p99.5`, capped at 0.21) suppresses
    // halo false positives while leaving light/moderate DAB slides (`p99.5 < 1.15`) and explicit
    // caller thresholds untouched.
    let eff_nuc_tier_1 = if matches!(params.mode, IhcAssayMode::Ki67)
        && is_hdab
        && params.white_point_rgb.is_none()
        && det_fabs(params.tier_1_od - default_ihc_t1()) < 1e-9
    {
        let d_p995 = percentile_f64(&dab_od, 99.5).unwrap_or(0.0);
        if d_p995 >= 1.15 {
            params.tier_1_od.max((0.14 * d_p995).min(0.21))
        } else {
            params.tier_1_od
        }
    } else {
        params.tier_1_od
    };

    for cid in 1..=nuclei_count {
        if nuc_area[cid] == 0 {
            continue;
        }
        let (cx, cy) = centroids[cid];
        let mean_nuc_dab = nuc_dab[cid].total() / (nuc_area[cid] as f64);

        let cell_class = if cell_class_mask_opt.is_some() {
            if class_votes[cid][2] > class_votes[cid][1] {
                IhcCellClass::Immune
            } else {
                IhcCellClass::Tumor
            }
        } else if matches!(params.mode, IhcAssayMode::PdL1)
            && nuc_area[cid] <= eff_pdl1_immune_max_area
        {
            IhcCellClass::Immune
        } else {
            IhcCellClass::Tumor
        };

        let (mem_od, completeness, observed_sector_fraction, tier, is_pos) = if is_membranous {
            let mut populated = 0usize;
            let mut weak_cnt = 0usize;
            let mut mod_cnt = 0usize;
            let mut strong_cnt = 0usize;
            let mut sec_od_sum = NeumaierSum::new();
            let mut pos_sec_od_sum = NeumaierSum::new();
            for sec_vals in &mem_sector_vals[cid] {
                if sec_vals.is_empty() {
                    continue;
                }
                populated += 1;
                // In HER2, 90th percentile inside each angular wedge captures thin 1-2px plasma
                // membrane ridges inside wider rings without stroma dilution; in PD-L1, 75th
                // percentile suppresses 1-2px isolated color-cast noise specks.
                let sec_od = if matches!(params.mode, IhcAssayMode::Her2) {
                    if sec_vals.len() <= 4 {
                        sec_vals.iter().copied().fold(0.0_f64, f64::max)
                    } else {
                        percentile_f64(sec_vals, 90.0).unwrap_or(0.0)
                    }
                } else if sec_vals.len() <= 3 {
                    sec_vals.iter().copied().fold(0.0_f64, f64::max)
                } else {
                    percentile_f64(sec_vals, 75.0).unwrap_or(0.0)
                };
                sec_od_sum.add(sec_od);
                if sec_od >= params.membrane_weak_od {
                    weak_cnt += 1;
                    pos_sec_od_sum.add(sec_od);
                }
                if sec_od >= params.membrane_moderate_od {
                    mod_cnt += 1;
                }
                if sec_od >= params.membrane_strong_od {
                    strong_cnt += 1;
                }
            }
            // Measure circumferential coverage against all angular sectors around the nucleus so
            // edge-clipped / sparsely observed membranes (`obs_frac < complete_fraction`) cannot
            // be called complete 2+/3+. When coverage is sufficient, evaluate stained completeness
            // over observed sectors (`populated`) to avoid 12-sector discretization bias.
            let total_sectors = n_sectors as f64;
            let obs_frac = (populated as f64) / total_sectors;
            let comp_weak = (weak_cnt as f64) / total_sectors;
            let sufficient_coverage = obs_frac >= params.membrane_complete_fraction;
            let eff_denom = if sufficient_coverage && populated > 0 {
                populated as f64
            } else {
                total_sectors
            };
            let comp_weak_eff = (weak_cnt as f64) / eff_denom;
            let comp_mod_eff = (mod_cnt as f64) / eff_denom;
            let comp_strong_eff = (strong_cnt as f64) / eff_denom;
            let mean_sec_od = if populated > 0 {
                sec_od_sum.total() / (populated as f64)
            } else {
                0.0
            };
            let mean_pos_sec_od = if weak_cnt > 0 {
                pos_sec_od_sum.total() / (weak_cnt as f64)
            } else {
                0.0
            };

            let cell_tier: u8 = if sufficient_coverage
                && mean_sec_od >= params.membrane_strong_od
                && (comp_strong_eff >= params.membrane_complete_fraction
                    || (comp_mod_eff >= params.membrane_complete_fraction
                        && comp_strong_eff >= 0.50))
            {
                3
            } else if sufficient_coverage
                && (comp_mod_eff >= params.membrane_complete_fraction
                    || (comp_weak_eff >= params.membrane_complete_fraction
                        && mean_sec_od >= params.membrane_moderate_od)
                    || (comp_strong_eff >= params.membrane_incomplete_fraction
                        && mean_pos_sec_od >= params.membrane_strong_od))
            {
                // Includes ASCO/CAP intense-but-incomplete basolateral / micropapillary 2+ staining
                // (when circumferential coverage is observed, preventing edge-clipped escalation).
                2
            } else if comp_weak >= params.membrane_incomplete_fraction
                && mean_pos_sec_od >= params.membrane_weak_od
            {
                1
            } else {
                0
            };

            let pos = match params.mode {
                IhcAssayMode::Her2 => cell_tier >= 1,
                IhcAssayMode::PdL1 => match cell_class {
                    IhcCellClass::Tumor => {
                        comp_weak >= params.membrane_incomplete_fraction
                            && mean_pos_sec_od >= params.membrane_weak_od
                    }
                    IhcCellClass::Immune => {
                        (comp_weak >= params.membrane_incomplete_fraction
                            && mean_pos_sec_od >= params.membrane_weak_od)
                            || mean_nuc_dab >= params.membrane_weak_od
                    }
                },
                _ => cell_tier >= 1,
            };
            let reported_comp = if sufficient_coverage {
                comp_weak_eff
            } else {
                comp_weak
            };
            (mean_sec_od, reported_comp, obs_frac, cell_tier, pos)
        } else {
            let t = classify_od_tier(
                mean_nuc_dab,
                eff_nuc_tier_1,
                params.tier_2_od.max(eff_nuc_tier_1),
                params.tier_3_od.max(eff_nuc_tier_1),
            );
            (0.0, 0.0, 0.0, t, t >= 1)
        };

        tier_counts[tier as usize] += 1;
        sum_completeness.add(completeness);
        sum_mem_od.add(mem_od);

        match cell_class {
            IhcCellClass::Tumor => {
                tumor_total += 1;
                tumor_tier_counts[tier as usize] += 1;
                tumor_sum_completeness.add(completeness);
                tumor_sum_mem_od.add(mem_od);
                if is_pos {
                    tumor_pos += 1;
                }
            }
            IhcCellClass::Immune => {
                immune_total += 1;
                if is_pos {
                    immune_pos += 1;
                }
            }
        }

        cells.push(IhcCellRecord {
            cell_id: orig_cell_ids[cid],
            cell_class,
            centroid_x: cx,
            centroid_y: cy,
            nuclear_area_px: nuc_area[cid],
            membrane_area_px: mem_area[cid],
            nuclear_dab_od: mean_nuc_dab,
            membrane_dab_od: mem_od,
            membrane_completeness: completeness,
            observed_sector_fraction,
            tier,
            is_positive: is_pos,
        });
    }

    let total_cells = cells.len();
    // When an explicit `cell_class_mask` is supplied for Ki-67, HER2, or ER/PR Allred,
    // restrict biomarker scoring denominators to `IhcCellClass::Tumor` per ASCO/CAP guidelines.
    let restrict_to_tumor =
        cell_class_mask_opt.is_some() && !matches!(params.mode, IhcAssayMode::PdL1);
    let scored_denom = if restrict_to_tumor {
        tumor_total
    } else {
        total_cells
    };
    let scored_tier_counts = if restrict_to_tumor {
        tumor_tier_counts
    } else {
        tier_counts
    };
    let positive_cell_count = if restrict_to_tumor {
        tumor_pos
    } else {
        cells.iter().filter(|c| c.is_positive).count()
    };
    let positive_cell_pct = if scored_denom > 0 {
        Some(100.0 * (positive_cell_count as f64) / (scored_denom as f64))
    } else {
        None
    };
    let h_score = if scored_denom > 0 {
        Some(
            100.0
                * ((scored_tier_counts[1] as f64)
                    + 2.0 * (scored_tier_counts[2] as f64)
                    + 3.0 * (scored_tier_counts[3] as f64))
                / (scored_denom as f64),
        )
    } else {
        None
    };

    // Detect low-magnification whole-slide macro biopsy sections for HER2 (framed by white slide
    // glass with uncalibrated / coarse >= 2 um/px resolution where tumor nests are partial-volume
    // solid brown regions rather than individually resolved membrane rings).
    let is_macro_her2_biopsy = if matches!(params.mode, IhcAssayMode::Her2)
        && nuclei_labels_opt.is_none()
        && cell_class_mask_opt.is_none()
        && valid_um_per_px.map(|u| u >= 2.0).unwrap_or(true)
        && width.max(height) >= 350
        && tissue_area_px > 0
        && tissue_fraction < 0.65
    {
        let mut border_glass = 0usize;
        let mut border_tot = 0usize;
        for x in 0..width {
            border_tot += 2;
            if !tissue_mask[x] {
                border_glass += 1;
            }
            if !tissue_mask[(height - 1) * width + x] {
                border_glass += 1;
            }
        }
        for y in 1..height.saturating_sub(1) {
            border_tot += 2;
            if !tissue_mask[y * width] {
                border_glass += 1;
            }
            if !tissue_mask[y * width + (width - 1)] {
                border_glass += 1;
            }
        }
        let border_glass_frac = if border_tot > 0 {
            (border_glass as f64) / (border_tot as f64)
        } else {
            0.0
        };
        border_glass_frac >= 0.40
    } else {
        false
    };

    let (evaluable, evaluation_status) = match params.mode {
        IhcAssayMode::PdL1 => {
            if total_cells == 0 {
                (false, "non_evaluable_no_cells".to_string())
            } else if tumor_total == 0 {
                (false, "non_evaluable_no_tumor_cells".to_string())
            } else {
                (true, "evaluable".to_string())
            }
        }
        IhcAssayMode::Her2 => {
            if is_macro_her2_biopsy {
                (true, "evaluable".to_string())
            } else if total_cells == 0 {
                (false, "non_evaluable_no_cells".to_string())
            } else if restrict_to_tumor && tumor_total == 0 {
                (false, "non_evaluable_no_tumor_cells".to_string())
            } else {
                (true, "evaluable".to_string())
            }
        }
        _ => {
            if total_cells == 0 {
                (false, "non_evaluable_no_cells".to_string())
            } else if restrict_to_tumor && tumor_total == 0 {
                (false, "non_evaluable_no_tumor_cells".to_string())
            } else {
                (true, "evaluable".to_string())
            }
        }
    };

    let ki67_positive_pct = match params.mode {
        IhcAssayMode::Ki67 => positive_cell_pct,
        _ => None,
    };

    let her2 = match params.mode {
        IhcAssayMode::Her2 => {
            if is_macro_her2_biopsy {
                // Macro whole-biopsy partial-volume Beer-Lambert tissue assessment:
                // scales membrane thresholds for low-mag spatial averaging across thin plasma
                // membranes + nuclei + lumen, evaluating the top-cutoff tissue fraction (>10% default).
                let macro_w = params.membrane_weak_od * 0.70;
                let macro_m = params.membrane_moderate_od * 0.52;
                let macro_s = params.membrane_strong_od * 0.64;
                let mut cnt_w = 0usize;
                let mut cnt_m = 0usize;
                let mut cnt_s = 0usize;
                let mut sum_tiss_dab = NeumaierSum::new();
                for i in 0..n {
                    if tissue_mask[i] {
                        let d = dab_od[i];
                        sum_tiss_dab.add(d);
                        if d >= macro_w {
                            cnt_w += 1;
                            if d >= macro_m {
                                cnt_m += 1;
                                if d >= macro_s {
                                    cnt_s += 1;
                                }
                            }
                        }
                    }
                }
                let denom = tissue_area_px as f64;
                let pct_3 = 100.0 * (cnt_s as f64) / denom;
                let pct_2p = 100.0 * (cnt_m as f64) / denom;
                let pct_1p = 100.0 * (cnt_w as f64) / denom;
                let cutoff = params.her2_positive_cutoff_pct;
                let score = if pct_3 > cutoff {
                    Her2Score::ThreePlus
                } else if pct_2p > cutoff {
                    Her2Score::TwoPlus
                } else if pct_1p > cutoff {
                    Her2Score::OnePlus
                } else {
                    Her2Score::Zero
                };
                let mean_comp = if scored_denom > 0 {
                    let sc = if restrict_to_tumor {
                        tumor_sum_completeness.total()
                    } else {
                        sum_completeness.total()
                    };
                    100.0 * sc / (scored_denom as f64)
                } else {
                    pct_1p.min(100.0)
                };
                Some(Her2Summary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: true,
                    score,
                    score_label: score.as_str().to_string(),
                    tier_counts: scored_tier_counts,
                    pct_3plus_complete_intense: Some(pct_3),
                    pct_2plus_or_higher_complete: Some(pct_2p),
                    pct_1plus_or_higher: Some(pct_1p),
                    mean_membrane_completeness_pct: Some(mean_comp),
                    mean_membrane_od: Some(sum_tiss_dab.total() / denom),
                })
            } else if scored_denom == 0 {
                Some(Her2Summary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: false,
                    score: Her2Score::NonEvaluable,
                    score_label: Her2Score::NonEvaluable.as_str().to_string(),
                    tier_counts: scored_tier_counts,
                    pct_3plus_complete_intense: None,
                    pct_2plus_or_higher_complete: None,
                    pct_1plus_or_higher: None,
                    mean_membrane_completeness_pct: None,
                    mean_membrane_od: None,
                })
            } else {
                let denom = scored_denom as f64;
                let pct_3 = 100.0 * (scored_tier_counts[3] as f64) / denom;
                let pct_2p =
                    100.0 * ((scored_tier_counts[2] + scored_tier_counts[3]) as f64) / denom;
                let pct_1p = 100.0
                    * ((scored_tier_counts[1] + scored_tier_counts[2] + scored_tier_counts[3])
                        as f64)
                    / denom;
                let cutoff = params.her2_positive_cutoff_pct;
                // Strict ASCO/CAP `> 10%` positivity threshold
                let score = if pct_3 > cutoff {
                    Her2Score::ThreePlus
                } else if pct_2p > cutoff {
                    Her2Score::TwoPlus
                } else if pct_1p > cutoff {
                    Her2Score::OnePlus
                } else {
                    Her2Score::Zero
                };
                let sc_tot = if restrict_to_tumor {
                    tumor_sum_completeness.total()
                } else {
                    sum_completeness.total()
                };
                let sm_tot = if restrict_to_tumor {
                    tumor_sum_mem_od.total()
                } else {
                    sum_mem_od.total()
                };
                Some(Her2Summary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: true,
                    score,
                    score_label: score.as_str().to_string(),
                    tier_counts: scored_tier_counts,
                    pct_3plus_complete_intense: Some(pct_3),
                    pct_2plus_or_higher_complete: Some(pct_2p),
                    pct_1plus_or_higher: Some(pct_1p),
                    mean_membrane_completeness_pct: Some(100.0 * sc_tot / denom),
                    mean_membrane_od: Some(sm_tot / denom),
                })
            }
        }
        _ => None,
    };

    let allred = match params.mode {
        IhcAssayMode::ErPrAllred => {
            if let Some(pos_pct) = positive_cell_pct {
                let (ps, is_s, tot) = compute_allred_scores(pos_pct, scored_tier_counts);
                Some(AllredSummary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: true,
                    proportion_score: Some(ps),
                    intensity_score: Some(is_s),
                    total_score: Some(tot),
                    positive_nuclear_pct: Some(pos_pct),
                    // ASCO/CAP ER/PR positivity requires both Allred >= 3 and >= 1% positive nuclei
                    positive_research_flag: Some(tot >= 3 && pos_pct >= 1.0),
                })
            } else {
                Some(AllredSummary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: false,
                    proportion_score: None,
                    intensity_score: None,
                    total_score: None,
                    positive_nuclear_pct: None,
                    positive_research_flag: None,
                })
            }
        }
        _ => None,
    };

    let pdl1 = match params.mode {
        IhcAssayMode::PdL1 => {
            if tumor_total > 0 {
                let tps_pct = 100.0 * (tumor_pos as f64) / (tumor_total as f64);
                let cps_uncapped = 100.0 * ((tumor_pos + immune_pos) as f64) / (tumor_total as f64);
                let cps = cps_uncapped.min(100.0);
                Some(PdL1Summary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: true,
                    total_tumor_cells: tumor_total,
                    positive_tumor_cells: tumor_pos,
                    total_immune_cells: immune_total,
                    positive_immune_cells: immune_pos,
                    tps_pct: Some(tps_pct),
                    cps: Some(cps),
                    cps_uncapped: Some(cps_uncapped),
                })
            } else {
                Some(PdL1Summary {
                    ruo_notice: RUO_NOTICE.to_string(),
                    evaluable: false,
                    total_tumor_cells: tumor_total,
                    positive_tumor_cells: tumor_pos,
                    total_immune_cells: immune_total,
                    positive_immune_cells: immune_pos,
                    tps_pct: None,
                    cps: None,
                    cps_uncapped: None,
                })
            }
        }
        _ => None,
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("ihc_scoring_v2");
    dig.push_str(RUO_NOTICE);
    dig.push_u8(params.mode as u8);
    dig.push_u8(u8::from(evaluable));
    dig.push_str(&evaluation_status);
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_usize(tissue_area_px);
    dig.push_usize(total_cells);
    dig.push_usize(positive_cell_count);
    dig.push_f64(positive_cell_pct.unwrap_or(-1.0));
    dig.push_f64(h_score.unwrap_or(-1.0));
    for &tc in &scored_tier_counts {
        dig.push_usize(tc);
    }
    dig.push_u8(u8::from(valid_um_per_px.is_some()));
    dig.push_f64(valid_um_per_px.unwrap_or(-1.0));
    for &w_c in &wp {
        dig.push_f64(w_c);
    }
    for col in &dec.stain_matrix {
        for &m_v in col {
            dig.push_f64(m_v);
        }
    }
    if let Some(h) = &her2 {
        dig.push_str(&h.score_label);
        dig.push_f64(h.mean_membrane_completeness_pct.unwrap_or(-1.0));
    }
    if let Some(a) = &allred {
        dig.push_u8(a.total_score.unwrap_or(255));
    }
    if let Some(p) = &pdl1 {
        dig.push_f64(p.tps_pct.unwrap_or(-1.0));
        dig.push_f64(p.cps.unwrap_or(-1.0));
    }

    let px_area_mm2 = valid_um_per_px.map(|u| (u * u) / 1_000_000.0);
    let tissue_area_mm2 = px_area_mm2.map(|a| (tissue_area_px as f64) * a);
    let cells_per_mm2 = tissue_area_mm2
        .filter(|&a| a > 0.0)
        .map(|a| (total_cells as f64) / a);
    let positive_cells_per_mm2 = tissue_area_mm2
        .filter(|&a| a > 0.0)
        .map(|a| (positive_cell_count as f64) / a);
    let calibration_source = if valid_um_per_px.is_some() {
        "calibrated".to_string()
    } else {
        "uncalibrated".to_string()
    };

    Ok(IhcScoringReport {
        ruo_notice: RUO_NOTICE.to_string(),
        mode: params.mode,
        evaluable,
        evaluation_status,
        width,
        height,
        white_point_rgb: wp,
        condition_number: dec.condition_number,
        reconstruction_rmse: dec.reconstruction_rmse,
        tissue_area_px,
        tissue_fraction,
        total_cells,
        tumor_cell_count: tumor_total,
        immune_cell_count: immune_total,
        positive_cell_count,
        positive_cell_pct,
        tier_counts: scored_tier_counts,
        h_score,
        ki67_positive_pct,
        her2,
        allred,
        pdl1,
        um_per_px: valid_um_per_px,
        calibration_source,
        tissue_area_mm2,
        cells_per_mm2,
        positive_cells_per_mm2,
        cells,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 2. Calibrated Brightfield Special Stains (Masson, Picrosirius, Oil Red O,
//    Alizarin Red, SA-beta-gal)
// ===========================================================================

/// Calibrated Ruifrok–Johnston / Beer–Lambert OD special-stain presets (RUO).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BrightfieldStainPreset {
    #[default]
    #[serde(rename = "massons_trichrome")]
    MassonsTrichrome,
    #[serde(rename = "picrosirius_red")]
    PicrosiriusRed,
    #[serde(rename = "oil_red_o")]
    OilRedO,
    #[serde(rename = "alizarin_red")]
    AlizarinRed,
    #[serde(rename = "sa_beta_gal")]
    SaBetaGal,
}

/// Area denominator used for `positive_area_pct`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StainAreaDenominator {
    /// Positive area as `%` of stained tissue area (excludes unstained white glass).
    #[default]
    Tissue,
    /// Positive area as `%` of the entire imaged field / well (useful for Alizarin Red wells).
    TotalImage,
}

/// Return calibrated unit-norm Beer–Lambert OD column vectors `[target, counterstain, residual]`
/// and stain names for each brightfield pathology preset.
pub fn brightfield_stain_vectors(preset: BrightfieldStainPreset) -> ([[f64; 3]; 3], [String; 3]) {
    let (v1_raw, v2_raw, names) = match preset {
        // Masson's Trichrome: Aniline/Methyl Blue (collagen) vs Biebrich Scarlet/Acid Fuchsin (muscle)
        BrightfieldStainPreset::MassonsTrichrome => (
            [0.799511, 0.591352, 0.105287],
            [0.099972, 0.737386, 0.668033],
            [
                "AnilineBlue_Collagen".to_string(),
                "BiebrichScarlet_Muscle".to_string(),
                "Residual".to_string(),
            ],
        ),
        // Picrosirius Red: Sirius Red F3B (collagen) vs Picric Acid (yellow cytoplasm/background)
        BrightfieldStainPreset::PicrosiriusRed => (
            [0.098000, 0.818000, 0.566800],
            [0.080000, 0.180000, 0.980400],
            [
                "SiriusRed_Collagen".to_string(),
                "PicricAcid_Background".to_string(),
                "Residual".to_string(),
            ],
        ),
        // Oil Red O: Crimson lipid droplets vs Hematoxylin counterstain
        BrightfieldStainPreset::OilRedO => (
            [0.090000, 0.835000, 0.542800],
            [0.650000, 0.704000, 0.286000],
            [
                "OilRedO_Lipid".to_string(),
                "Hematoxylin".to_string(),
                "Residual".to_string(),
            ],
        ),
        // Alizarin Red S: Orange-red/burgundy calcium mineralization vs Hematoxylin/counterstain
        BrightfieldStainPreset::AlizarinRed => (
            [0.155000, 0.790000, 0.593200],
            [0.650000, 0.704000, 0.286000],
            [
                "AlizarinRed_Calcium".to_string(),
                "Counterstain".to_string(),
                "Residual".to_string(),
            ],
        ),
        // SA-beta-gal: X-Gal blue-teal senescent signal vs Nuclear Fast Red / Eosin counterstain
        BrightfieldStainPreset::SaBetaGal => (
            [0.840000, 0.455000, 0.295600],
            [0.180000, 0.865000, 0.468400],
            [
                "XGal_Senescence".to_string(),
                "NuclearFastRed_Counterstain".to_string(),
                "Residual".to_string(),
            ],
        ),
    };
    let m0 = normalize_vec3(v1_raw);
    let m1 = normalize_vec3(v2_raw);
    let m2 = normalize_vec3(cross_vec3(m0, m1));
    ([m0, m1, m2], names)
}

fn default_bf_tau_tissue() -> f64 {
    0.08
}
fn default_bf_target_od() -> f64 {
    0.18
}
fn default_bf_min_obj_area() -> usize {
    6
}
fn default_bf_h_max() -> f64 {
    0.8
}

/// Parameters for calibrated brightfield special-stain OD quantification (RUO).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BrightfieldStainParams {
    pub preset: BrightfieldStainPreset,
    pub area_denominator: StainAreaDenominator,
    /// Optional physical pixel calibration (`um/px`). `None` leaves physical areas/densities as `None`.
    pub pixel_size_um: Option<f64>,
    pub white_point_rgb: Option<[f64; 3]>,
    pub tau_tissue_od: f64,
    /// Target stain OD threshold for positive area & droplet/nodule segmentation (default `0.18`).
    pub target_od_threshold: f64,
    pub min_object_area_px: usize,
    pub h_maxima_h: f64,
}

#[derive(Deserialize)]
struct BrightfieldStainParamsRaw {
    #[serde(default)]
    preset: BrightfieldStainPreset,
    #[serde(default)]
    area_denominator: Option<StainAreaDenominator>,
    #[serde(default, alias = "um_per_px")]
    pixel_size_um: Option<f64>,
    #[serde(default)]
    white_point_rgb: Option<[f64; 3]>,
    #[serde(default = "default_bf_tau_tissue")]
    tau_tissue_od: f64,
    #[serde(default = "default_bf_target_od")]
    target_od_threshold: f64,
    #[serde(default = "default_bf_min_obj_area")]
    min_object_area_px: usize,
    #[serde(default = "default_bf_h_max")]
    h_maxima_h: f64,
}

impl<'de> Deserialize<'de> for BrightfieldStainParams {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        let raw = BrightfieldStainParamsRaw::deserialize(deserializer)?;
        let area_denominator = raw.area_denominator.unwrap_or(match raw.preset {
            BrightfieldStainPreset::AlizarinRed => StainAreaDenominator::TotalImage,
            _ => StainAreaDenominator::Tissue,
        });
        Ok(Self {
            preset: raw.preset,
            area_denominator,
            pixel_size_um: raw.pixel_size_um,
            white_point_rgb: raw.white_point_rgb,
            tau_tissue_od: raw.tau_tissue_od,
            target_od_threshold: raw.target_od_threshold,
            min_object_area_px: raw.min_object_area_px,
            h_maxima_h: raw.h_maxima_h,
        })
    }
}

impl Default for BrightfieldStainParams {
    fn default() -> Self {
        Self {
            preset: BrightfieldStainPreset::MassonsTrichrome,
            area_denominator: StainAreaDenominator::Tissue,
            pixel_size_um: None,
            white_point_rgb: None,
            tau_tissue_od: default_bf_tau_tissue(),
            target_od_threshold: default_bf_target_od(),
            min_object_area_px: default_bf_min_obj_area(),
            h_maxima_h: default_bf_h_max(),
        }
    }
}

/// One segmented positive droplet, mineralized nodule, or senescent cell.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StainObjectRecord {
    pub object_id: u32,
    pub centroid_x: f64,
    pub centroid_y: f64,
    pub area_px: usize,
    pub area_um2: Option<f64>,
    pub equivalent_diameter_um: Option<f64>,
    pub mean_target_od: f64,
    pub integrated_od: f64,
}

/// Complete Brightfield Special Stain Quantification Report (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BrightfieldStainReport {
    pub ruo_notice: String,
    pub preset: BrightfieldStainPreset,
    pub area_denominator: StainAreaDenominator,
    pub stain_names: [String; 3],
    pub stain_matrix: [[f64; 3]; 3],
    pub condition_number: f64,
    pub reconstruction_rmse: f64,
    pub width: usize,
    pub height: usize,
    pub pixel_size_um: Option<f64>,
    pub calibration_source: String,
    pub white_point_rgb: [f64; 3],
    pub tissue_area_px: usize,
    pub tissue_fraction: f64,
    pub positive_area_px: usize,
    pub positive_area_um2: Option<f64>,
    pub positive_area_pct: f64,
    pub positive_pct_of_tissue: f64,
    pub positive_pct_of_image: f64,
    pub mean_target_od_positive: f64,
    pub mean_target_od_tissue: f64,
    pub mean_counterstain_od_tissue: f64,
    /// Sum of target-stain optical density across all positive pixels.
    pub integrated_od: f64,
    /// Integrated OD normalized per `mm^2` of tissue (or total image), or `None` when uncalibrated.
    pub integrated_od_per_mm2: Option<f64>,
    /// Number of segmented positive droplets / nodules / senescent cells.
    pub positive_object_count: usize,
    /// Number of total segmented cells (for SA-beta-gal / counterstained cell assays).
    pub total_object_count: usize,
    /// Percentage of segmented cells positive for the target stain.
    pub positive_object_pct: f64,
    pub mean_object_area_um2: Option<f64>,
    pub objects: Vec<StainObjectRecord>,
    pub report_sha256: String,
}

/// Quantify brightfield special stains (**Masson's Trichrome**, **Picrosirius Red**,
/// **Oil Red O**, **Alizarin Red S**, **SA-$\beta$-gal**) via calibrated Beer-Lambert OD
/// color deconvolution.
pub fn analyze_brightfield_stain(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params: &BrightfieldStainParams,
) -> EngineResult<BrightfieldStainReport> {
    let n = validate_dims(width, height, r.len())?;
    validate_dims(width, height, g.len())?;
    validate_dims(width, height, b.len())?;
    if let Some(px) = params.pixel_size_um {
        if !px.is_finite() || px <= 0.0 {
            return Err(EngineError::InvalidInput(
                "pixel_size_um must be finite and positive when provided".into(),
            ));
        }
    }
    if !params.tau_tissue_od.is_finite()
        || params.tau_tissue_od < 0.0
        || !params.target_od_threshold.is_finite()
        || params.target_od_threshold < 0.0
    {
        return Err(EngineError::InvalidInput(
            "tau_tissue_od and target_od_threshold must be finite and non-negative".into(),
        ));
    }

    let rf = sanitize_rgb_channel(r);
    let gf = sanitize_rgb_channel(g);
    let bf = sanitize_rgb_channel(b);

    let (matrix, stain_names) = brightfield_stain_vectors(params.preset);
    let dec = deconvolve_rgb_od(
        &rf,
        &gf,
        &bf,
        width,
        height,
        StainPreset::Custom(matrix),
        params.white_point_rgb,
    )?;
    let wp = dec.white_point_rgb;

    // Picrosirius Red uses pale yellow Picric Acid parenchyma (||OD||_2 ~ 0.05-0.075), which
    // falls below the generic 0.08 tissue threshold; lower the default threshold to 0.04 while
    // respecting any explicit caller override.
    let eff_tau_tissue = if matches!(params.preset, BrightfieldStainPreset::PicrosiriusRed)
        && det_fabs(params.tau_tissue_od - default_bf_tau_tissue()) < 1e-9
    {
        0.04
    } else {
        params.tau_tissue_od
    };

    let floor_r = od_channel_floor(wp[0]);
    let floor_g = od_channel_floor(wp[1]);
    let floor_b = od_channel_floor(wp[2]);
    let mut tissue_mask = vec![false; n];
    let mut pos_mask = vec![false; n];
    let mut target_od = vec![0.0_f64; n];
    let mut counter_od = vec![0.0_f64; n];
    let mut tissue_area_px = 0usize;
    let mut positive_area_px = 0usize;
    let mut sum_target_pos = NeumaierSum::new();
    let mut sum_target_tissue = NeumaierSum::new();
    let mut sum_counter_tissue = NeumaierSum::new();

    for i in 0..n {
        let od_r = (-det_log10((rf[i].max(floor_r) / wp[0]).clamp(1e-6, 10.0))).max(0.0);
        let od_g = (-det_log10((gf[i].max(floor_g) / wp[1]).clamp(1e-6, 10.0))).max(0.0);
        let od_b = (-det_log10((bf[i].max(floor_b) / wp[2]).clamp(1e-6, 10.0))).max(0.0);
        let od_norm = det_sqrt(od_r * od_r + od_g * od_g + od_b * od_b);
        let t_od = f64::from(dec.stain1_od[i]);
        let c_od = f64::from(dec.stain2_od[i]);
        target_od[i] = t_od;
        counter_od[i] = c_od;

        if od_norm >= eff_tau_tissue {
            tissue_mask[i] = true;
            tissue_area_px += 1;
            sum_target_tissue.add(t_od);
            sum_counter_tissue.add(c_od);
            // Masson's Trichrome: Aniline Blue collagen absorbs red strongly relative to blue
            // (`od_r > od_b`) and dominates Biebrich Scarlet (`t_od > 1.8 * c_od`, `od_r > 0.84 * od_g`),
            // rejecting purple/iron-black Weigert Hematoxylin nuclei while accepting collagen
            // mixed with counterstain.
            let is_positive_px =
                if matches!(params.preset, BrightfieldStainPreset::MassonsTrichrome) {
                    t_od >= params.target_od_threshold
                        && od_r > od_b
                        && od_r > 0.84 * od_g
                        && t_od > 1.8 * c_od
                } else {
                    t_od >= params.target_od_threshold
                };
            if is_positive_px {
                pos_mask[i] = true;
                positive_area_px += 1;
                sum_target_pos.add(t_od);
            }
        }
    }

    // Helper: H-maxima EDT watershed on a binary foreground mask with min-area filtering.
    let segment_binary_mask = |fg_mask: &[bool], min_area: usize| -> (Vec<u32>, usize) {
        if !fg_mask.iter().any(|&v| v) {
            return (vec![0u32; n], 0);
        }
        let dist = euclidean_distance_transform_2d(fg_mask, width, height);
        let h_val = if params.h_maxima_h.is_finite() && params.h_maxima_h > 0.0 {
            params.h_maxima_h
        } else {
            0.8
        };
        let seeds = h_maxima_2d(&dist, width, height, h_val);
        let (mut markers, seed_cnt) = connected_components_2d(&seeds, width, height);
        let (cc, cc_cnt) = connected_components_2d(fg_mask, width, height);
        let mut cc_has = vec![false; (cc_cnt as usize) + 1];
        for i in 0..n {
            if markers[i] > 0 && cc[i] > 0 {
                cc_has[cc[i] as usize] = true;
            }
        }
        let mut cc_peak: Vec<(usize, f64)> = vec![(usize::MAX, -1.0); (cc_cnt as usize) + 1];
        for i in 0..n {
            let c = cc[i] as usize;
            if c > 0 && !cc_has[c] && dist[i] > cc_peak[c].1 {
                cc_peak[c] = (i, dist[i]);
            }
        }
        let mut next_m = seed_cnt;
        for &(idx, _) in cc_peak.iter().skip(1) {
            if idx != usize::MAX {
                next_m += 1;
                markers[idx] = next_m;
            }
        }
        let neg_dist: Vec<f64> = dist.iter().map(|&d| -d).collect();
        let raw = watershed_2d(&neg_dist, &markers, fg_mask, width, height);

        let mut areas: BTreeMap<u32, usize> = BTreeMap::new();
        for &l in &raw {
            if l > 0 {
                *areas.entry(l).or_insert(0) += 1;
            }
        }
        let min_a = min_area.max(1);
        let mut remap: BTreeMap<u32, u32> = BTreeMap::new();
        let mut next_id = 0u32;
        for (id, area) in areas {
            if area >= min_a {
                next_id += 1;
                remap.insert(id, next_id);
            }
        }
        let mut compacted = vec![0u32; n];
        for i in 0..n {
            compacted[i] = remap.get(&raw[i]).copied().unwrap_or(0);
        }
        (compacted, next_id as usize)
    };

    // Segment discrete positive objects (for Oil Red O, fill interior specular highlight holes so
    // hollow-appearing refractile droplets remain intact rather than shattering into ring arcs).
    let pos_seg_mask: Vec<bool> =
        if matches!(params.preset, BrightfieldStainPreset::OilRedO) && positive_area_px > 0 {
            fill_holes_2d(&pos_mask, width, height)
        } else {
            pos_mask.clone()
        };
    let (pos_labels, pos_obj_count) = if positive_area_px > 0 {
        segment_binary_mask(&pos_seg_mask, params.min_object_area_px)
    } else {
        (vec![0u32; n], 0)
    };

    let mut obj_area = vec![0usize; pos_obj_count + 1];
    let mut obj_sx = vec![NeumaierSum::new(); pos_obj_count + 1];
    let mut obj_sy = vec![NeumaierSum::new(); pos_obj_count + 1];
    let mut obj_od = vec![NeumaierSum::new(); pos_obj_count + 1];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let oid = pos_labels[idx] as usize;
            if oid > 0 && oid <= pos_obj_count {
                obj_area[oid] += 1;
                obj_sx[oid].add(x as f64);
                obj_sy[oid].add(y as f64);
                obj_od[oid].add(target_od[idx]);
            }
        }
    }

    let valid_px_um = params.pixel_size_um;
    let px_area_um2 = valid_px_um.map(|u| u * u);
    let mut objects = Vec::with_capacity(pos_obj_count);
    let mut sum_obj_area_um2 = NeumaierSum::new();
    for oid in 1..=pos_obj_count {
        if obj_area[oid] == 0 {
            continue;
        }
        let a_px = obj_area[oid];
        let a_um2 = px_area_um2.map(|pa| (a_px as f64) * pa);
        if let Some(area) = a_um2 {
            sum_obj_area_um2.add(area);
        }
        let integ = obj_od[oid].total();
        objects.push(StainObjectRecord {
            object_id: oid as u32,
            centroid_x: obj_sx[oid].total() / (a_px as f64),
            centroid_y: obj_sy[oid].total() / (a_px as f64),
            area_px: a_px,
            area_um2: a_um2,
            equivalent_diameter_um: a_um2.map(|area| 2.0 * det_sqrt(area / PI)),
            mean_target_od: integ / (a_px as f64),
            integrated_od: integ,
        });
    }

    // Counterstained total-cell segmentation for cellular special stains:
    // - SA-beta-gal: independent dual-channel X-Gal + Nuclear Fast Red thresholding so intense
    //   X-Gal cytoplasm never swamps pale non-senescent counterstained nuclei.
    // - Oil Red O: segment discrete Hematoxylin nuclei when nuclear contrast is present above
    //   background, counting lipid-positive cells within each cell's Voronoi cytoplasmic ring.
    let (total_object_count, positive_object_pct) =
        if matches!(params.preset, BrightfieldStainPreset::SaBetaGal) && tissue_area_px > 0 {
            let mut c_non_t_all = Vec::with_capacity(n);
            let mut c_non_t_tiss = Vec::new();
            let mut c_max_tiss = 0.0_f64;
            for i in 0..n {
                if !pos_mask[i] {
                    let v = counter_od[i];
                    c_non_t_all.push(v);
                    if tissue_mask[i] {
                        c_non_t_tiss.push(v);
                        if v > c_max_tiss {
                            c_max_tiss = v;
                        }
                    }
                }
            }
            let mut fg_counter = vec![false; n];
            if !c_non_t_tiss.is_empty() {
                let non_t_frac = (c_non_t_tiss.len() as f64) / (n as f64);
                let c_base = if non_t_frac >= 0.40 {
                    percentile_f64(&c_non_t_tiss, 15.0).unwrap_or(0.0)
                } else {
                    percentile_f64(&c_non_t_all, 15.0).unwrap_or(0.0)
                };
                let c_floor = 0.12_f64.max(c_base + 0.05);
                if c_max_tiss >= c_floor {
                    let src = if non_t_frac >= 0.40 {
                        &c_non_t_tiss
                    } else {
                        &c_non_t_all
                    };
                    let p99 = percentile_f64(src, 99.0).unwrap_or(c_max_tiss);
                    let c_cap = p99.max(c_floor).min(1.5);
                    let clamped: Vec<f64> = src.iter().map(|&v| v.min(c_cap)).collect();
                    let t_c = threshold_otsu(&clamped).unwrap_or(c_floor).max(c_floor);
                    for i in 0..n {
                        if tissue_mask[i] && !pos_mask[i] && counter_od[i] > t_c {
                            fg_counter[i] = true;
                        }
                    }
                }
            }
            let fg_all: Vec<bool> = (0..n).map(|i| pos_mask[i] || fg_counter[i]).collect();
            let (all_labels, all_cnt) = segment_binary_mask(&fg_all, params.min_object_area_px);
            let mut cell_t_sum = vec![NeumaierSum::new(); all_cnt + 1];
            let mut cell_cnt = vec![0usize; all_cnt + 1];
            for i in 0..n {
                let cid = all_labels[i] as usize;
                if cid > 0 && cid <= all_cnt {
                    cell_t_sum[cid].add(target_od[i]);
                    cell_cnt[cid] += 1;
                }
            }
            let mut pos_cells = 0usize;
            for cid in 1..=all_cnt {
                if cell_cnt[cid] > 0
                    && (cell_t_sum[cid].total() / (cell_cnt[cid] as f64))
                        >= params.target_od_threshold
                {
                    pos_cells += 1;
                }
            }
            let pct = if all_cnt > 0 {
                100.0 * (pos_cells as f64) / (all_cnt as f64)
            } else {
                0.0
            };
            (all_cnt, pct)
        } else if matches!(params.preset, BrightfieldStainPreset::OilRedO) && tissue_area_px > 0 {
            let mut c_non_l_tiss = Vec::new();
            let mut c_max_tiss = 0.0_f64;
            for i in 0..n {
                if tissue_mask[i] && !pos_seg_mask[i] {
                    let v = counter_od[i];
                    c_non_l_tiss.push(v);
                    if v > c_max_tiss {
                        c_max_tiss = v;
                    }
                }
            }
            let c_p15 = percentile_f64(&c_non_l_tiss, 15.0).unwrap_or(0.0);
            let c_p95 = percentile_f64(&c_non_l_tiss, 95.0).unwrap_or(0.0);
            // Only count counterstained nuclei when discrete nuclear staining rises clearly above
            // the background cytoplasm/stroma (uniform counterstain falls back to droplet count).
            if !c_non_l_tiss.is_empty() && (c_max_tiss - c_p15) >= 0.12 && (c_p95 - c_p15) >= 0.05 {
                let c_floor = 0.12_f64.max(c_p15 + 0.06);
                let p99 = percentile_f64(&c_non_l_tiss, 99.0).unwrap_or(c_max_tiss);
                let c_cap = p99.max(c_floor).min(1.5);
                let clamped: Vec<f64> = c_non_l_tiss.iter().map(|&v| v.min(c_cap)).collect();
                let t_c = threshold_otsu(&clamped).unwrap_or(c_floor).max(c_floor);
                let fg_nuc: Vec<bool> = (0..n)
                    .map(|i| tissue_mask[i] && !pos_seg_mask[i] && counter_od[i] > t_c)
                    .collect();
                let (nuc_labels, nuc_cnt) =
                    segment_binary_mask(&fg_nuc, params.min_object_area_px.max(12));
                if nuc_cnt > 0 {
                    let whole_cell = match voronoi_cytoplasmic_rings(
                        &nuc_labels,
                        width,
                        height,
                        1.0,
                        0.0,
                        16.0,
                        Some(&tissue_mask),
                    ) {
                        Ok((whole, _ring)) => whole,
                        Err(_) => nuc_labels,
                    };
                    let mut cell_has_lipid = vec![false; nuc_cnt + 1];
                    // Assign each segmented lipid droplet to the cell owning the majority of its
                    // footprint (preventing a large refractile droplet from marking adjacent cells).
                    let mut drop_cell_votes: Vec<BTreeMap<usize, usize>> =
                        vec![BTreeMap::new(); pos_obj_count + 1];
                    for i in 0..n {
                        let oid = pos_labels[i] as usize;
                        if oid > 0 && oid <= pos_obj_count {
                            let cid = whole_cell[i] as usize;
                            if cid > 0 && cid <= nuc_cnt {
                                *drop_cell_votes[oid].entry(cid).or_insert(0) += 1;
                            }
                        }
                    }
                    for votes in drop_cell_votes.iter().skip(1) {
                        if let Some((&best_cid, _)) = votes.iter().max_by_key(|&(_, &cnt)| cnt) {
                            cell_has_lipid[best_cid] = true;
                        }
                    }
                    let pos_cells = cell_has_lipid.iter().skip(1).filter(|&&v| v).count();
                    let pct = 100.0 * (pos_cells as f64) / (nuc_cnt as f64);
                    (nuc_cnt, pct)
                } else {
                    (objects.len(), if objects.is_empty() { 0.0 } else { 100.0 })
                }
            } else {
                (objects.len(), if objects.is_empty() { 0.0 } else { 100.0 })
            }
        } else {
            (objects.len(), if objects.is_empty() { 0.0 } else { 100.0 })
        };

    let positive_pct_of_tissue = if tissue_area_px > 0 {
        100.0 * (positive_area_px as f64) / (tissue_area_px as f64)
    } else {
        0.0
    };
    let positive_pct_of_image = 100.0 * (positive_area_px as f64) / (n as f64);
    let positive_area_pct = match params.area_denominator {
        StainAreaDenominator::Tissue => positive_pct_of_tissue,
        StainAreaDenominator::TotalImage => positive_pct_of_image,
    };

    let denom_px = match params.area_denominator {
        StainAreaDenominator::Tissue => tissue_area_px,
        StainAreaDenominator::TotalImage => n,
    };
    let integrated_od = sum_target_pos.total();
    let integrated_od_per_mm2 = px_area_um2.and_then(|pa| {
        let denom_mm2 = (denom_px as f64) * pa * 1e-6;
        if denom_mm2 > 0.0 {
            Some(integrated_od / denom_mm2)
        } else {
            None
        }
    });
    let positive_area_um2 = px_area_um2.map(|pa| (positive_area_px as f64) * pa);
    let mean_object_area_um2 = if valid_px_um.is_some() && !objects.is_empty() {
        Some(sum_obj_area_um2.total() / (objects.len() as f64))
    } else {
        None
    };
    let calibration_source = if valid_px_um.is_some() {
        "calibrated".to_string()
    } else {
        "uncalibrated".to_string()
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("brightfield_stain_v1");
    dig.push_str(RUO_NOTICE);
    dig.push_u8(params.preset as u8);
    dig.push_usize(width);
    dig.push_usize(height);
    dig.push_usize(tissue_area_px);
    dig.push_usize(positive_area_px);
    dig.push_f64(positive_area_pct);
    dig.push_f64(integrated_od);
    dig.push_usize(objects.len());
    dig.push_usize(total_object_count);
    dig.push_f64(positive_object_pct);

    Ok(BrightfieldStainReport {
        ruo_notice: RUO_NOTICE.to_string(),
        preset: params.preset,
        area_denominator: params.area_denominator,
        stain_names,
        stain_matrix: dec.stain_matrix,
        condition_number: dec.condition_number,
        reconstruction_rmse: dec.reconstruction_rmse,
        width,
        height,
        pixel_size_um: valid_px_um,
        calibration_source,
        white_point_rgb: wp,
        tissue_area_px,
        tissue_fraction: (tissue_area_px as f64) / (n as f64),
        positive_area_px,
        positive_area_um2,
        positive_area_pct,
        positive_pct_of_tissue,
        positive_pct_of_image,
        mean_target_od_positive: if positive_area_px > 0 {
            integrated_od / (positive_area_px as f64)
        } else {
            0.0
        },
        mean_target_od_tissue: if tissue_area_px > 0 {
            sum_target_tissue.total() / (tissue_area_px as f64)
        } else {
            0.0
        },
        mean_counterstain_od_tissue: if tissue_area_px > 0 {
            sum_counter_tissue.total() / (tissue_area_px as f64)
        } else {
            0.0
        },
        integrated_od,
        integrated_od_per_mm2,
        positive_object_count: objects.len(),
        total_object_count,
        positive_object_pct,
        mean_object_area_um2,
        objects,
        report_sha256: dig.finish(),
    })
}

// ===========================================================================
// 3. Unbiased Stereology — Cavalieri Volume Estimator & Gundersen CE (m=0, m=1)
// ===========================================================================

/// Smoothness class $m$ for Gundersen et al. (1999) Cavalieri & Fractionator CE.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GundersenSmoothness {
    /// $m = 0$: piecewise-constant / rough / discontinuous cross-sectional area profile (divisor 12).
    M0,
    /// $m = 1$: smooth continuous cross-sectional area profile (divisor 240, e.g., organs/spheres).
    #[default]
    M1,
}

/// Direct section point-count entry for Cavalieri stereology.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CavalieriSectionInput {
    pub section_index: usize,
    pub point_count: usize,
}

fn default_cav_shape_factor() -> f64 {
    4.0
}
fn default_cav_grid_px() -> f64 {
    10.0
}
fn default_cav_seed() -> u64 {
    20_260_401
}

/// Parameters for Cavalieri point-counting volume estimation & Gundersen CE (RUO).
/// Physical geometry (`section_spacing_um`, and `area_per_point_um2` or `pixel_size_um`)
/// must be explicitly supplied by the caller; no silent defaults are fabricated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CavalieriParams {
    /// Distance $T$ between consecutive sampled sections in `um` (thickness * section interval).
    #[serde(default)]
    pub section_spacing_um: Option<f64>,
    /// Area per grid test point $a_p$ in `um^2` (required by direct point counts; auto-computed from
    /// `(grid_spacing_px * pixel_size_um)^2` when running on mask stacks).
    #[serde(default)]
    pub area_per_point_um2: Option<f64>,
    /// Dimensionless mean shape factor $b / \sqrt{a}$ for Gundersen (1999) point-counting nugget
    /// (`2 * sqrt(pi) ~= 3.545` for circles, default `4.0`; auto-measured when mask stacks are used).
    #[serde(default = "default_cav_shape_factor")]
    pub shape_factor: f64,
    /// Preferred smoothness class highlighted as `selected_ce` (both `ce_m0` & `ce_m1` are always computed).
    #[serde(default)]
    pub smoothness: GundersenSmoothness,
    /// Pixel calibration (`um/px`) required for 2D mask-stack SURS grid point counting.
    #[serde(default, alias = "um_per_px")]
    pub pixel_size_um: Option<f64>,
    /// Test-point grid spacing in pixels for 2D mask-stack sampling (default `10.0`).
    #[serde(default = "default_cav_grid_px")]
    pub grid_spacing_px: f64,
    /// Deterministic `ChaCha8Rng` seed for SURS grid phase offset `(ox, oy)` in `[0, grid_spacing_px)`.
    #[serde(default = "default_cav_seed")]
    pub rng_seed: u64,
}

impl Default for CavalieriParams {
    fn default() -> Self {
        Self {
            section_spacing_um: None,
            area_per_point_um2: None,
            shape_factor: default_cav_shape_factor(),
            smoothness: GundersenSmoothness::M1,
            pixel_size_um: None,
            grid_spacing_px: default_cav_grid_px(),
            rng_seed: default_cav_seed(),
        }
    }
}

/// Per-section Cavalieri measurement.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CavalieriSectionResult {
    pub section_index: usize,
    pub point_count: usize,
    pub estimated_area_um2: f64,
}

/// Complete Cavalieri Stereology Volume & Gundersen CE Report (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CavalieriStereologyReport {
    pub ruo_notice: String,
    pub section_count: usize,
    pub nonzero_section_count: usize,
    pub total_points: usize,
    pub section_spacing_um: f64,
    pub area_per_point_um2: f64,
    pub shape_factor: f64,
    pub grid_origin_offset_px: Option<[f64; 2]>,
    pub estimated_volume_um3: f64,
    pub estimated_volume_mm3: f64,
    pub sum_a: f64,
    pub sum_b: f64,
    pub sum_c: f64,
    /// Gundersen (1999) point-counting nugget variance `0.0724 * (b/sqrt(a)) * sqrt(n * sum(P_i))`.
    pub noise_variance: f64,
    pub var_surs_m0: f64,
    pub var_total_m0: f64,
    pub ce_m0: f64,
    pub var_surs_m1: f64,
    pub var_total_m1: f64,
    pub ce_m1: f64,
    pub selected_smoothness: GundersenSmoothness,
    pub selected_ce: f64,
    pub sections: Vec<CavalieriSectionResult>,
    pub report_sha256: String,
}

fn compute_gundersen_sums(counts: &[usize]) -> (f64, f64, f64) {
    let n = counts.len();
    let mut sum_a = NeumaierSum::new();
    let mut sum_b = NeumaierSum::new();
    let mut sum_c = NeumaierSum::new();
    for i in 0..n {
        let p = counts[i] as f64;
        sum_a.add(p * p);
        if i + 1 < n {
            sum_b.add(p * (counts[i + 1] as f64));
        }
        if i + 2 < n {
            sum_c.add(p * (counts[i + 2] as f64));
        }
    }
    (sum_a.total(), sum_b.total(), sum_c.total())
}

/// Core Cavalieri point-counting volume estimator ($\hat{V} = T \cdot a_p \cdot \sum P_i$)
/// with exact Gundersen et al. (1999) Coefficient of Error for both $m = 0$ and $m = 1$.
pub fn analyze_stereology_cavalieri(
    sections: &[CavalieriSectionInput],
    params: &CavalieriParams,
) -> EngineResult<CavalieriStereologyReport> {
    let section_spacing_um = params.section_spacing_um.ok_or_else(|| {
        EngineError::InvalidInput(
            "section_spacing_um must be explicitly provided for Cavalieri stereology".into(),
        )
    })?;
    let area_per_point_um2 = params.area_per_point_um2.ok_or_else(|| {
        EngineError::InvalidInput(
            "area_per_point_um2 must be explicitly provided for Cavalieri point-count stereology"
                .into(),
        )
    })?;
    analyze_stereology_cavalieri_internal(
        sections,
        section_spacing_um,
        area_per_point_um2,
        params.shape_factor,
        params.smoothness,
        None,
    )
}

fn analyze_stereology_cavalieri_internal(
    sections: &[CavalieriSectionInput],
    section_spacing_um: f64,
    area_per_point_um2: f64,
    shape_factor: f64,
    smoothness: GundersenSmoothness,
    grid_origin_offset_px: Option<[f64; 2]>,
) -> EngineResult<CavalieriStereologyReport> {
    if sections.is_empty() {
        return Err(EngineError::EmptyData(
            "Cavalieri stereology requires at least one section".into(),
        ));
    }
    if !section_spacing_um.is_finite() || section_spacing_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "section_spacing_um must be finite and positive".into(),
        ));
    }
    if !area_per_point_um2.is_finite() || area_per_point_um2 <= 0.0 {
        return Err(EngineError::InvalidInput(
            "area_per_point_um2 must be finite and positive".into(),
        ));
    }
    if !shape_factor.is_finite() || shape_factor <= 0.0 {
        return Err(EngineError::InvalidInput(
            "shape_factor must be finite and positive".into(),
        ));
    }

    let mut ordered = sections.to_vec();
    ordered.sort_by_key(|s| s.section_index);

    let counts: Vec<usize> = ordered.iter().map(|s| s.point_count).collect();
    let total_points: usize = counts.iter().sum();
    let nonzero_section_count = counts.iter().filter(|&&p| p > 0).count();

    let estimated_volume_um3 = section_spacing_um * area_per_point_um2 * (total_points as f64);
    let estimated_volume_mm3 = estimated_volume_um3 * 1e-9;

    let (sum_a, sum_b, sum_c) = compute_gundersen_sums(&counts);
    // Gundersen et al. (1999) J. Microsc. 193:199-211 Eq. 20:
    // Noise = 0.0724 * (b / sqrt(a)) * sqrt(n * sum(P_i))
    let noise_variance = if total_points > 0 && nonzero_section_count > 0 {
        0.0724 * shape_factor * det_sqrt((nonzero_section_count as f64) * (total_points as f64))
    } else {
        0.0
    };

    let raw_num = 3.0 * (sum_a - noise_variance) - 4.0 * sum_b + sum_c;
    let var_surs_m0 = (raw_num / 12.0).max(0.0);
    let var_surs_m1 = (raw_num / 240.0).max(0.0);
    let var_total_m0 = noise_variance + var_surs_m0;
    let var_total_m1 = noise_variance + var_surs_m1;

    let ce_m0 = if total_points > 0 {
        det_sqrt(var_total_m0) / (total_points as f64)
    } else {
        0.0
    };
    let ce_m1 = if total_points > 0 {
        det_sqrt(var_total_m1) / (total_points as f64)
    } else {
        0.0
    };
    let selected_ce = match smoothness {
        GundersenSmoothness::M0 => ce_m0,
        GundersenSmoothness::M1 => ce_m1,
    };

    let per_sec: Vec<CavalieriSectionResult> = ordered
        .iter()
        .map(|s| CavalieriSectionResult {
            section_index: s.section_index,
            point_count: s.point_count,
            estimated_area_um2: (s.point_count as f64) * area_per_point_um2,
        })
        .collect();

    let mut dig = DigestBuilder::new();
    dig.push_str("stereology_cavalieri_v1");
    dig.push_str(RUO_NOTICE);
    dig.push_usize(per_sec.len());
    dig.push_usize(total_points);
    dig.push_f64(section_spacing_um);
    dig.push_f64(area_per_point_um2);
    dig.push_f64(shape_factor);
    dig.push_f64(estimated_volume_um3);
    dig.push_f64(ce_m0);
    dig.push_f64(ce_m1);
    for s in &per_sec {
        dig.push_usize(s.section_index);
        dig.push_usize(s.point_count);
    }

    Ok(CavalieriStereologyReport {
        ruo_notice: RUO_NOTICE.to_string(),
        section_count: per_sec.len(),
        nonzero_section_count,
        total_points,
        section_spacing_um,
        area_per_point_um2,
        shape_factor,
        grid_origin_offset_px,
        estimated_volume_um3,
        estimated_volume_mm3,
        sum_a,
        sum_b,
        sum_c,
        noise_variance,
        var_surs_m0,
        var_total_m0,
        ce_m0,
        var_surs_m1,
        var_total_m1,
        ce_m1,
        selected_smoothness: smoothness,
        selected_ce,
        sections: per_sec,
        report_sha256: dig.finish(),
    })
}

/// Run Cavalieri stereology directly on a flat `(section_count, height, width)` binary mask stack
/// using a deterministic `ChaCha8Rng` SURS point grid and automatic Cauchy–Crofton shape-factor
/// estimation.
pub fn analyze_stereology_cavalieri_masks(
    masks_flat: &[u8],
    section_count: usize,
    width: usize,
    height: usize,
    params: &CavalieriParams,
) -> EngineResult<CavalieriStereologyReport> {
    if section_count == 0 {
        return Err(EngineError::EmptyData(
            "section_count must be > 0 for Cavalieri mask stack".into(),
        ));
    }
    let plane_n = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid section dims {width}x{height}"))
        })?;
    let expected =
        section_count
            .checked_mul(plane_n)
            .ok_or_else(|| EngineError::DimensionMismatch {
                expected: format!("{section_count}x{width}x{height} (overflow)"),
                actual: masks_flat.len().to_string(),
            })?;
    if masks_flat.len() != expected {
        return Err(EngineError::DimensionMismatch {
            expected: expected.to_string(),
            actual: masks_flat.len().to_string(),
        });
    }
    let section_spacing_um = params.section_spacing_um.ok_or_else(|| {
        EngineError::InvalidInput(
            "section_spacing_um must be explicitly provided for Cavalieri mask-stack stereology"
                .into(),
        )
    })?;
    let pixel_size_um = params.pixel_size_um.ok_or_else(|| {
        EngineError::InvalidInput(
            "pixel_size_um must be explicitly provided for Cavalieri mask-stack stereology".into(),
        )
    })?;
    if !pixel_size_um.is_finite() || pixel_size_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "pixel_size_um must be finite and positive".into(),
        ));
    }
    if !params.grid_spacing_px.is_finite() || params.grid_spacing_px < 1.0 {
        return Err(EngineError::InvalidInput(
            "grid_spacing_px must be finite and >= 1.0".into(),
        ));
    }

    let mut rng = deterministic_rng(params.rng_seed);
    let ox = next_f64_unit(&mut rng) * params.grid_spacing_px;
    let oy = next_f64_unit(&mut rng) * params.grid_spacing_px;
    let step = params.grid_spacing_px;
    let ap_um2 = (step * pixel_size_um) * (step * pixel_size_um);

    let mut sec_inputs = Vec::with_capacity(section_count);
    let mut shape_sum = NeumaierSum::new();
    let mut shape_n = 0usize;

    for s in 0..section_count {
        let plane = &masks_flat[s * plane_n..(s + 1) * plane_n];
        let mut pts = 0usize;
        let mut gy = oy;
        while gy < (height as f64) {
            let iy = (det_floor(gy) as usize).min(height - 1);
            let mut gx = ox;
            while gx < (width as f64) {
                let ix = (det_floor(gx) as usize).min(width - 1);
                if plane[iy * width + ix] != 0 {
                    pts += 1;
                }
                gx += step;
            }
            gy += step;
        }
        sec_inputs.push(CavalieriSectionInput {
            section_index: s,
            point_count: pts,
        });

        let bool_mask: Vec<bool> = plane.iter().map(|&v| v != 0).collect();
        let area_px = bool_mask.iter().filter(|&&v| v).count();
        if area_px > 0 {
            let perim = crofton_perimeter_mask(&bool_mask, width, height);
            shape_sum.add(perim / det_sqrt(area_px as f64));
            shape_n += 1;
        }
    }

    let measured_shape = if shape_n > 0 {
        (shape_sum.total() / (shape_n as f64)).max(2.0 * det_sqrt(PI))
    } else {
        params.shape_factor
    };

    analyze_stereology_cavalieri_internal(
        &sec_inputs,
        section_spacing_um,
        ap_um2,
        measured_shape,
        params.smoothness,
        Some([ox, oy]),
    )
}

// ===========================================================================
// 4. Unbiased Stereology — Optical Fractionator Counting Frames & CE
// ===========================================================================

/// 2D Gundersen unbiased counting frame rectangle `[x0, x1] x [y0, y1]`.
/// - **Forbidden (exclusion) lines**: left edge (`x = x0, y <= y1`), bottom edge (`y = y1, x0 <= x <= x1`),
///   and lower-right extension (`x = x1, y >= y1`).
/// - **Inclusion lines**: top edge (`y = y0, x0 < x <= x1`) and right edge (`x = x1, y0 <= y < y1`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GundersenCountingFrame {
    pub frame_id: String,
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
    /// Optional optical disector lower Z bound (`z > z_min`, top focal plane excluded).
    #[serde(default)]
    pub z_min: Option<f64>,
    /// Optional optical disector upper Z bound (`z <= z_max`, bottom focal plane included).
    #[serde(default)]
    pub z_max: Option<f64>,
}

/// Candidate biological object (cell / nucleus / nucleolus) evaluated against a counting frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StereologyObject {
    pub x: f64,
    pub y: f64,
    /// Optional object radius (`0.0` for point/unique-focus counting such as nucleolus).
    #[serde(default)]
    pub radius: f64,
    /// Optional Z focal depth (`um`) for 3D optical disector guard-zone filtering.
    #[serde(default)]
    pub z: Option<f64>,
}

/// One sampled tissue section containing one or more unbiased counting frames and candidate objects.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionatorSectionInput {
    pub section_index: usize,
    pub frames: Vec<GundersenCountingFrame>,
    pub objects: Vec<StereologyObject>,
}

/// Decision outcome when applying the Gundersen (1977) unbiased counting frame rule to one object.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountingFrameOutcome {
    Counted,
    ExcludedForbiddenLine,
    ExcludedZDisector,
    OutsideFrame,
}

/// Exact Gundersen (1977) unbiased 2D counting frame + optical disector Z-gate inclusion test.
///
/// For point objects (`radius <= 0`), uses strict half-open inclusion `x > x0 && x <= x1 && y >= y0 && y < y1`.
/// For circular finite-radius profiles (`radius > 0`), the circle must intersect the frame interior
/// `[x0, x1] x [y0, y1]` AND must not touch or cross ANY of the three forbidden exclusion segments:
/// 1. Left edge + upward infinite extension: `x = x0`, `y in (-inf, y1]`
/// 2. Bottom edge: `y = y1`, `x in [x0, x1]`
/// 3. Lower-right downward infinite extension: `x = x1`, `y in [y1, +inf)`.
///
/// This guarantees 100% unbiased zero-edge-effect counting when adjacent frames tile the plane!
pub fn evaluate_gundersen_frame(
    frame: &GundersenCountingFrame,
    obj: &StereologyObject,
) -> CountingFrameOutcome {
    if !frame.x0.is_finite()
        || !frame.x1.is_finite()
        || !frame.y0.is_finite()
        || !frame.y1.is_finite()
        || !obj.x.is_finite()
        || !obj.y.is_finite()
    {
        return CountingFrameOutcome::OutsideFrame;
    }

    let x0 = frame.x0.min(frame.x1);
    let x1 = frame.x0.max(frame.x1);
    let y0 = frame.y0.min(frame.y1);
    let y1 = frame.y0.max(frame.y1);
    let r = if obj.radius.is_finite() && obj.radius > 0.0 {
        obj.radius
    } else {
        0.0
    };

    // 1. Check 2D frame intersection & Gundersen forbidden exclusion lines
    let in_2d = if r == 0.0 {
        let on_forbidden = (det_fabs(obj.x - x0) <= 1e-12 && obj.y <= y1)
            || (det_fabs(obj.y - y1) <= 1e-12 && obj.x >= x0 && obj.x <= x1)
            || (det_fabs(obj.x - x1) <= 1e-12 && obj.y >= y1);
        if on_forbidden {
            return CountingFrameOutcome::ExcludedForbiddenLine;
        }
        obj.x > x0 && obj.x <= x1 && obj.y >= y0 && obj.y < y1
    } else {
        // Distance from circle center to closed frame rectangle [x0, x1] x [y0, y1]
        let cx = obj.x.clamp(x0, x1);
        let cy = obj.y.clamp(y0, y1);
        let dx_rect = obj.x - cx;
        let dy_rect = obj.y - cy;
        if dx_rect * dx_rect + dy_rect * dy_rect > r * r {
            return CountingFrameOutcome::OutsideFrame;
        }

        // Check contact with forbidden exclusion rays/segments:
        // (a) Left ray: x = x0, y <= y1
        let ly = obj.y.min(y1);
        let dlx = obj.x - x0;
        let dly = obj.y - ly;
        let hits_left = dlx * dlx + dly * dly <= r * r;

        // (b) Bottom segment: y = y1, x in [x0, x1]
        let bx = obj.x.clamp(x0, x1);
        let dbx = obj.x - bx;
        let dby = obj.y - y1;
        let hits_bottom = dbx * dbx + dby * dby <= r * r;

        // (c) Right lower extension ray: x = x1, y >= y1
        let ry = obj.y.max(y1);
        let drx = obj.x - x1;
        let dry = obj.y - ry;
        let hits_right_ext = drx * drx + dry * dry <= r * r;

        if hits_left || hits_bottom || hits_right_ext {
            return CountingFrameOutcome::ExcludedForbiddenLine;
        }
        true
    };

    if !in_2d {
        return CountingFrameOutcome::OutsideFrame;
    }

    // 2. Optical disector Z-gate (half-open (z_min, z_max]: top focal plane excluded, bottom included)
    if let Some(z) = obj.z {
        if !z.is_finite() {
            return CountingFrameOutcome::ExcludedZDisector;
        }
        if let Some(zmin) = frame.z_min {
            if z <= zmin {
                return CountingFrameOutcome::ExcludedZDisector;
            }
        }
        if let Some(zmax) = frame.z_max {
            if z > zmax {
                return CountingFrameOutcome::ExcludedZDisector;
            }
        }
    }

    CountingFrameOutcome::Counted
}

fn default_frac_sf() -> f64 {
    1.0
}

/// Parameters for Optical Fractionator unbiased population estimation (RUO).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionatorParams {
    /// Section Sampling Fraction `ssf` in `(0, 1]` (e.g. `0.1` for every 10th section).
    #[serde(default = "default_frac_sf")]
    pub ssf: f64,
    /// Area Sampling Fraction `asf = a_frame / a_step` in `(0, 1]`.
    #[serde(default = "default_frac_sf")]
    pub asf: f64,
    /// Height (thickness) Sampling Fraction `hsf = h_disector / t_measured` in `(0, 1]`.
    #[serde(default = "default_frac_sf")]
    pub hsf: f64,
    /// Preferred smoothness class highlighted as `selected_ce` (default `M1`).
    #[serde(default)]
    pub smoothness: GundersenSmoothness,
}

impl Default for FractionatorParams {
    fn default() -> Self {
        Self {
            ssf: default_frac_sf(),
            asf: default_frac_sf(),
            hsf: default_frac_sf(),
            smoothness: GundersenSmoothness::M1,
        }
    }
}

/// Per-section Optical Fractionator counting summary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionatorSectionResult {
    pub section_index: usize,
    pub frame_count: usize,
    pub counted_q: usize,
    pub excluded_by_forbidden_line: usize,
    pub excluded_by_z_disector: usize,
    pub outside_frame: usize,
}

/// Complete Optical Fractionator Unbiased Stereology Report (permanently carrying RUO notice).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FractionatorStereologyReport {
    pub ruo_notice: String,
    pub section_count: usize,
    pub frame_count: usize,
    pub ssf: f64,
    pub asf: f64,
    pub hsf: f64,
    pub combined_sampling_fraction: f64,
    pub total_counted_q: usize,
    pub excluded_by_forbidden_line: usize,
    pub excluded_by_z_disector: usize,
    pub outside_frame_count: usize,
    /// Unbiased total population estimate `N_hat = Q^- / (ssf * asf * hsf)`.
    pub estimated_total_n: f64,
    /// Schmitz–Hof (2000) Poisson floor CE: `1 / sqrt(Q^-)`.
    pub ce_schmitz_hof: f64,
    pub noise_variance_s2: f64,
    pub var_surs_m0: f64,
    pub ce_gundersen_m0: f64,
    pub var_surs_m1: f64,
    pub ce_gundersen_m1: f64,
    pub selected_smoothness: GundersenSmoothness,
    pub selected_ce: f64,
    pub sections: Vec<FractionatorSectionResult>,
    pub report_sha256: String,
}

/// Execute the Optical Fractionator unbiased stereology estimator across sampled sections and
/// Gundersen counting frames, computing estimated total population $\hat{N}$ and Schmitz–Hof /
/// Gundersen ($m = 0, m = 1$) Coefficient of Error.
pub fn analyze_stereology_fractionator(
    sections: &[FractionatorSectionInput],
    params: &FractionatorParams,
) -> EngineResult<FractionatorStereologyReport> {
    if sections.is_empty() {
        return Err(EngineError::EmptyData(
            "Optical Fractionator requires at least one sampled section".into(),
        ));
    }
    for (name, val) in [
        ("ssf", params.ssf),
        ("asf", params.asf),
        ("hsf", params.hsf),
    ] {
        if !val.is_finite() || val <= 0.0 || val > 1.0 {
            return Err(EngineError::InvalidInput(format!(
                "{name} must be finite and in (0, 1], got {val}"
            )));
        }
    }

    let mut ordered = sections.to_vec();
    ordered.sort_by_key(|s| s.section_index);

    let mut sec_results = Vec::with_capacity(ordered.len());
    let mut section_q_counts = Vec::with_capacity(ordered.len());
    let mut total_frames = 0usize;
    let mut total_q = 0usize;
    let mut total_excl_line = 0usize;
    let mut total_excl_z = 0usize;
    let mut total_outside = 0usize;

    for sec in &ordered {
        let mut q = 0usize;
        let mut excl_line = 0usize;
        let mut excl_z = 0usize;
        let mut outside = 0usize;
        total_frames += sec.frames.len();

        // Evaluate every object against each frame in this section (strictly honoring Gundersen's
        // unbiased frame rule; an object counted in one frame cannot be counted twice if frames tile).
        for obj in &sec.objects {
            let mut counted_here = false;
            let mut hit_forbidden = false;
            let mut hit_z = false;
            for frame in &sec.frames {
                match evaluate_gundersen_frame(frame, obj) {
                    CountingFrameOutcome::Counted => {
                        counted_here = true;
                        break;
                    }
                    CountingFrameOutcome::ExcludedForbiddenLine => {
                        hit_forbidden = true;
                    }
                    CountingFrameOutcome::ExcludedZDisector => {
                        hit_z = true;
                    }
                    CountingFrameOutcome::OutsideFrame => {}
                }
            }
            if counted_here {
                q += 1;
            } else if hit_z {
                excl_z += 1;
            } else if hit_forbidden {
                excl_line += 1;
            } else {
                outside += 1;
            }
        }

        total_q += q;
        total_excl_line += excl_line;
        total_excl_z += excl_z;
        total_outside += outside;
        section_q_counts.push(q);
        sec_results.push(FractionatorSectionResult {
            section_index: sec.section_index,
            frame_count: sec.frames.len(),
            counted_q: q,
            excluded_by_forbidden_line: excl_line,
            excluded_by_z_disector: excl_z,
            outside_frame: outside,
        });
    }

    let combined_sf = params.ssf * params.asf * params.hsf;
    let estimated_total_n = (total_q as f64) / combined_sf;

    // Gundersen et al. (1999) Optical Fractionator CE:
    // S^2 (nugget Poisson counting variance) = sum(Q_i^-) = Q^-
    // Var_SURS(m) = max(0, (3*(A - S^2) - 4*B + C) / denom(m))
    // CE(m) = sqrt(S^2 + Var_SURS(m)) / Q^-
    let (sum_a, sum_b, sum_c) = compute_gundersen_sums(&section_q_counts);
    let s2 = total_q as f64;
    let raw_num = 3.0 * (sum_a - s2) - 4.0 * sum_b + sum_c;
    let var_surs_m0 = (raw_num / 12.0).max(0.0);
    let var_surs_m1 = (raw_num / 240.0).max(0.0);

    let (ce_schmitz_hof, ce_gundersen_m0, ce_gundersen_m1) = if total_q > 0 {
        let qf = total_q as f64;
        (
            1.0 / det_sqrt(qf),
            det_sqrt(s2 + var_surs_m0) / qf,
            det_sqrt(s2 + var_surs_m1) / qf,
        )
    } else {
        (0.0, 0.0, 0.0)
    };
    let selected_ce = match params.smoothness {
        GundersenSmoothness::M0 => ce_gundersen_m0,
        GundersenSmoothness::M1 => ce_gundersen_m1,
    };

    let mut dig = DigestBuilder::new();
    dig.push_str("stereology_fractionator_v1");
    dig.push_str(RUO_NOTICE);
    dig.push_usize(sec_results.len());
    dig.push_usize(total_frames);
    dig.push_f64(params.ssf);
    dig.push_f64(params.asf);
    dig.push_f64(params.hsf);
    dig.push_usize(total_q);
    dig.push_usize(total_excl_line);
    dig.push_usize(total_excl_z);
    dig.push_f64(estimated_total_n);
    dig.push_f64(ce_schmitz_hof);
    dig.push_f64(ce_gundersen_m0);
    dig.push_f64(ce_gundersen_m1);
    for s in &sec_results {
        dig.push_usize(s.section_index);
        dig.push_usize(s.counted_q);
    }

    Ok(FractionatorStereologyReport {
        ruo_notice: RUO_NOTICE.to_string(),
        section_count: sec_results.len(),
        frame_count: total_frames,
        ssf: params.ssf,
        asf: params.asf,
        hsf: params.hsf,
        combined_sampling_fraction: combined_sf,
        total_counted_q: total_q,
        excluded_by_forbidden_line: total_excl_line,
        excluded_by_z_disector: total_excl_z,
        outside_frame_count: total_outside,
        estimated_total_n,
        ce_schmitz_hof,
        noise_variance_s2: s2,
        var_surs_m0,
        ce_gundersen_m0,
        var_surs_m1,
        ce_gundersen_m1,
        selected_smoothness: params.smoothness,
        selected_ce,
        sections: sec_results,
        report_sha256: dig.finish(),
    })
}
