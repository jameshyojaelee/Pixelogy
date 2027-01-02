//! Pure-Rust, `#![forbid(unsafe_code)]`, `libm`-deterministic **Quantitative Phase Imaging (QPI)
//! Cellular Dry-Mass & Epistemic-Uncertainty Virtual Staining Engine**.
//!
//! **Research Use Only — Not for Clinical Diagnosis (RUO).**
//!
//! Provides:
//! 1. **QPI Dry-Mass Engine** ([`quantify_qpi_dry_mass`]):
//!    Converts quantitative optical phase maps `phi(y, x)` (radians), illumination wavelength
//!    `lambda_nm`, specific refractive increment `alpha_ml_per_g` (default `0.19 mL/g` for
//!    cellular protein; `1 mL/g = 1 µm³/pg` identically), and pixel spacing `um_per_px` into:
//!    - exact per-pixel **Optical Path Difference (OPD)** in nm and µm,
//!    - exact per-pixel **surface dry-mass density** (`pg/µm²`),
//!    - exact per-cell **total dry mass** (`pg`), and
//!    - time-lapse **dry-mass growth rate** (`pg/hr`), specific exponential growth rate (`hr⁻¹`),
//!      and mass doubling time (`hr`).
//! 2. **Epistemic-Uncertainty Virtual Staining** ([`aggregate_virtual_stain_uncertainty`]):
//!    Aggregates `K >= 2` ensemble or MC-dropout virtual-staining prediction passes into a
//!    per-pixel mean virtual stain, calibrated epistemic variance / standard deviation /
//!    coefficient of variation, a calibrated **Hallucination-Risk Mask**, continuous risk &
//!    confidence maps, and mandatory RUO integrity disclaimer metadata ensuring uncertain neural
//!    predictions are never mistaken for measured fluorescence.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_exp, det_fabs, det_ln, det_sqrt, percentile_f64, NeumaierSum, LN_2, TAU};

const MAX_QPI_PIXELS: usize = 67_108_864;
const MAX_QPI_FRAMES: usize = 4_096;
const MAX_ENSEMBLE_PASSES: usize = 512;

/// Default specific refractive increment `alpha` for cellular protein (`0.19 mL/g = 0.19 µm³/pg`,
/// Barer 1952 / Davies & Wilkins 1952).
pub const DEFAULT_PROTEIN_ALPHA_ML_PER_G: f64 = 0.19;

/// Permanent Research Use Only notice attached to QPI quantification reports.
pub const QPI_RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

/// Permanent Research Use Only notice attached to virtual-staining uncertainty reports.
pub const VIRTUAL_STAIN_RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

/// Mandatory scientific integrity disclaimer embedded in every virtual-staining output so
/// downstream reports and UIs cannot conflate inferred neural predictions with measured photons.
pub const VIRTUAL_STAIN_INTEGRITY_DISCLAIMER: &str =
    "PREDICTED VIRTUAL STAIN (IN SILICO ESTIMATE, NOT MEASURED FLUORESCENCE): \
     Intensities are neural model predictions inferred from label-free contrast. \
     Pixels flagged in hallucination_risk_mask exhibit elevated epistemic disagreement \
     across ensemble or MC-dropout passes and MUST NOT be interpreted as measured \
     molecular fluorescence or clinical diagnostic evidence.";

// ---------------------------------------------------------------------------
// 1. Quantitative Phase Imaging (QPI) Dry-Mass Engine
// ---------------------------------------------------------------------------

/// Optical and physical calibration parameters for QPI dry-mass quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct QpiDryMassConfig {
    /// Illumination center wavelength in nanometers (e.g. `532.0`, `632.8`).
    pub lambda_nm: f64,
    /// Specific refractive increment `alpha` in `mL/g` (default `0.19 mL/g` for cellular protein).
    /// Note the exact unit identity: `1 mL/g = 1e12 µm³ / 1e12 pg = 1 µm³/pg`.
    pub alpha_ml_per_g: f64,
    /// Isotropic lateral pixel pitch in `µm/px`.
    pub um_per_px: f64,
    /// Optional constant background phase offset (radians) subtracted from `phi(y, x)` prior to
    /// OPD and dry-mass conversion (default `0.0`).
    pub background_phase_rad: f64,
}

impl Default for QpiDryMassConfig {
    fn default() -> Self {
        Self {
            lambda_nm: 532.0,
            alpha_ml_per_g: DEFAULT_PROTEIN_ALPHA_ML_PER_G,
            um_per_px: 0.1,
            background_phase_rad: 0.0,
        }
    }
}

impl QpiDryMassConfig {
    /// Validate physical positivity and finiteness of QPI calibration parameters.
    pub fn validate(&self) -> EngineResult<()> {
        if !self.lambda_nm.is_finite() || self.lambda_nm <= 0.0 {
            return Err(EngineError::CalibrationError(
                "QpiDryMassConfig.lambda_nm must be finite and > 0".to_string(),
            ));
        }
        if !self.alpha_ml_per_g.is_finite() || self.alpha_ml_per_g <= 0.0 {
            return Err(EngineError::CalibrationError(
                "QpiDryMassConfig.alpha_ml_per_g must be finite and > 0".to_string(),
            ));
        }
        if !self.um_per_px.is_finite() || self.um_per_px <= 0.0 {
            return Err(EngineError::CalibrationError(
                "QpiDryMassConfig.um_per_px must be finite and > 0".to_string(),
            ));
        }
        if !self.background_phase_rad.is_finite() {
            return Err(EngineError::CalibrationError(
                "QpiDryMassConfig.background_phase_rad must be finite".to_string(),
            ));
        }
        Ok(())
    }
}

/// Single time-point QPI input frame pairing a quantitative phase map (`radians`) with a
/// tracked cell instance label mask (`0` = background, `> 0` = cell ID).
#[derive(Debug, Clone, Copy)]
pub struct QpiFrameInput<'a> {
    /// Acquisition timestamp in hours (`hr`).
    pub time_hr: f64,
    /// Flattened `height x width` quantitative optical phase map `phi(y, x)` in radians.
    pub phase_rad: &'a [f64],
    /// Flattened `height x width` instance segmentation mask (`0` = background).
    pub labels: &'a [u32],
}

/// Per-cell dry-mass and OPD summary within a single QPI frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QpiCellFrameMetrics {
    pub cell_id: u32,
    pub area_px: usize,
    pub area_um2: f64,
    pub mean_phase_rad: f64,
    pub mean_opd_nm: f64,
    pub max_opd_nm: f64,
    pub mean_density_pg_per_um2: f64,
    /// Integrated cell dry mass `M = (lambda / (2*pi*alpha)) * sum(phi * dA)` in picograms (`pg`).
    pub total_dry_mass_pg: f64,
    pub centroid_px: [f64; 2],
}

/// Full per-pixel OPD / dry-mass density maps and per-cell dry-mass metrics for one QPI frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QpiFrameResult {
    pub frame_index: usize,
    pub time_hr: f64,
    /// Per-pixel Optical Path Difference in nanometers (`opd_nm = (lambda_nm / 2*pi) * phi`).
    pub opd_nm: Vec<f64>,
    /// Per-pixel Optical Path Difference in micrometers (`opd_nm * 1e-3`).
    pub opd_um: Vec<f64>,
    /// Per-pixel surface dry-mass density in `pg/µm²` (`opd_um / alpha_ml_per_g`).
    pub dry_mass_density_pg_per_um2: Vec<f64>,
    /// Integrated dry mass over the entire field of view in picograms (`pg`).
    pub total_field_dry_mass_pg: f64,
    /// Per-cell measurements keyed deterministically by `cell_id` (`> 0`).
    pub cells: BTreeMap<u32, QpiCellFrameMetrics>,
}

/// Per-cell time-lapse dry-mass trajectory and growth-rate metrics across frames.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QpiCellGrowthTrack {
    pub cell_id: u32,
    pub n_frames: usize,
    pub time_points_hr: Vec<f64>,
    pub dry_mass_pg: Vec<f64>,
    pub initial_mass_pg: f64,
    pub final_mass_pg: f64,
    pub net_mass_change_pg: f64,
    /// Ordinary least-squares linear dry-mass growth rate `dM/dt` in `pg/hr` (`None` if `< 2`
    /// frames or zero time span).
    pub linear_growth_rate_pg_per_hr: Option<f64>,
    /// Coefficient of determination `R²` of the linear dry-mass fit.
    pub linear_growth_r_squared: Option<f64>,
    /// Exponential specific growth rate `k = d(ln M)/dt` in `hr⁻¹` when all masses are `> 0`.
    pub specific_growth_rate_per_hr: Option<f64>,
    /// Mass doubling time `ln(2) / k` in hours when `k > 0`.
    pub mass_doubling_time_hr: Option<f64>,
    /// Consecutive finite-difference rates `(M_{i+1} - M_i) / (t_{i+1} - t_i)` in `pg/hr`.
    pub instantaneous_rates_pg_per_hr: Vec<f64>,
}

/// Complete QPI dry-mass & time-lapse growth quantification report (**RUO**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QpiDryMassReport {
    pub ruo_notice: String,
    pub width: usize,
    pub height: usize,
    pub config: QpiDryMassConfig,
    /// Physical area of one pixel in `µm²` (`um_per_px²`).
    pub pixel_area_um2: f64,
    /// Exact conversion factor `lambda_um / (2 * pi * alpha)` in `(pg / µm²) / rad`.
    pub phase_to_density_pg_per_um2_rad: f64,
    pub frames: Vec<QpiFrameResult>,
    /// Deterministic per-cell growth trajectories across all frames.
    pub cell_growth_tracks: BTreeMap<u32, QpiCellGrowthTrack>,
}

fn ols_slope_and_r2(xs: &[f64], ys: &[f64]) -> Option<(f64, f64)> {
    let n = xs.len();
    if n < 2 || n != ys.len() {
        return None;
    }
    let nf = n as f64;
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for i in 0..n {
        sx.add(xs[i]);
        sy.add(ys[i]);
    }
    let mx = sx.total() / nf;
    let my = sy.total() / nf;

    let mut sxx = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    for i in 0..n {
        let dx = xs[i] - mx;
        let dy = ys[i] - my;
        sxx.add(dx * dx);
        sxy.add(dx * dy);
        syy.add(dy * dy);
    }
    let denom = sxx.total();
    if !denom.is_finite() || denom <= 1e-18 {
        return None;
    }
    let slope = sxy.total() / denom;
    let intercept = my - slope * mx;
    let ss_tot = syy.total();
    let mut ss_res = NeumaierSum::new();
    for i in 0..n {
        let err = ys[i] - (intercept + slope * xs[i]);
        ss_res.add(err * err);
    }
    let r2 = if ss_tot <= 1e-18 {
        if ss_res.total() <= 1e-18 {
            1.0
        } else {
            0.0
        }
    } else {
        (1.0 - ss_res.total() / ss_tot).clamp(0.0, 1.0)
    };
    Some((slope, r2))
}

/// Quantify exact Optical Path Difference (OPD), per-pixel dry-mass density (`pg/µm²`), per-cell
/// total dry mass (`pg`), and time-lapse dry-mass growth rates (`pg/hr`) from quantitative phase
/// imaging (QPI) frames.
///
/// Exact physical relations:
/// - `OPD_nm(y, x) = (lambda_nm / (2 * pi)) * (phi(y, x) - background_phase_rad)`
/// - `sigma(y, x) [pg/µm²] = OPD_um(y, x) / alpha_ml_per_g` (using `1 mL/g == 1 µm³/pg`)
/// - `M_cell [pg] = sum_{(y,x) in cell} sigma(y, x) * (um_per_px)^2`
pub fn quantify_qpi_dry_mass(
    frames: &[QpiFrameInput<'_>],
    width: usize,
    height: usize,
    config: &QpiDryMassConfig,
) -> EngineResult<QpiDryMassReport> {
    config.validate()?;
    if frames.is_empty() {
        return Err(EngineError::EmptyData(
            "quantify_qpi_dry_mass requires at least 1 QPI frame".to_string(),
        ));
    }
    if frames.len() > MAX_QPI_FRAMES {
        return Err(EngineError::InvalidInput(format!(
            "quantify_qpi_dry_mass supports at most {} frames, got {}",
            MAX_QPI_FRAMES,
            frames.len()
        )));
    }
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "quantify_qpi_dry_mass requires non-zero width and height".to_string(),
        ));
    }
    let n_pix = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("QPI frame dimensions overflow".to_string()))?;
    if n_pix > MAX_QPI_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "QPI frame exceeds {} pixel limit",
            MAX_QPI_PIXELS
        )));
    }

    let mut prev_t: Option<f64> = None;
    for (idx, frame) in frames.iter().enumerate() {
        if !frame.time_hr.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "QPI frame {} has non-finite timestamp",
                idx
            )));
        }
        if let Some(pt) = prev_t {
            if frame.time_hr < pt {
                return Err(EngineError::InvalidInput(format!(
                    "QPI frame timestamps must be non-decreasing (frame {} has {} < {})",
                    idx, frame.time_hr, pt
                )));
            }
        }
        prev_t = Some(frame.time_hr);

        if frame.phase_rad.len() != n_pix || frame.labels.len() != n_pix {
            return Err(EngineError::DimensionMismatch {
                expected: n_pix.to_string(),
                actual: format!(
                    "frame {}: phase_rad={}, labels={}",
                    idx,
                    frame.phase_rad.len(),
                    frame.labels.len()
                ),
            });
        }
        if let Some(bad_idx) = frame.phase_rad.iter().position(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "QPI frame {} contains non-finite phase at pixel {}",
                idx, bad_idx
            )));
        }
    }

    let pixel_area_um2 = config.um_per_px * config.um_per_px;
    let phase_to_opd_nm = config.lambda_nm / TAU;
    let phase_to_opd_um = (config.lambda_nm * 1e-3) / TAU;
    let phase_to_density = phase_to_opd_um / config.alpha_ml_per_g;
    let bg = config.background_phase_rad;

    let mut frame_results = Vec::with_capacity(frames.len());
    // Track (time_hr, dry_mass_pg) history per cell_id across frames.
    let mut track_samples: BTreeMap<u32, Vec<(f64, f64)>> = BTreeMap::new();

    struct CellAcc {
        count: usize,
        sum_x: u64,
        sum_y: u64,
        sum_phase: NeumaierSum,
        sum_opd_nm: NeumaierSum,
        max_opd_nm: f64,
        sum_density: NeumaierSum,
    }

    for (frame_index, frame) in frames.iter().enumerate() {
        let mut opd_nm = vec![0.0_f64; n_pix];
        let mut opd_um = vec![0.0_f64; n_pix];
        let mut density = vec![0.0_f64; n_pix];
        let mut field_density_sum = NeumaierSum::new();
        let mut cell_accs: BTreeMap<u32, CellAcc> = BTreeMap::new();

        for y in 0..height {
            let row_off = y * width;
            for x in 0..width {
                let idx = row_off + x;
                let phi = frame.phase_rad[idx] - bg;
                let o_nm = phase_to_opd_nm * phi;
                let o_um = phase_to_opd_um * phi;
                let dens = phase_to_density * phi;

                opd_nm[idx] = o_nm;
                opd_um[idx] = o_um;
                density[idx] = dens;
                field_density_sum.add(dens);

                let id = frame.labels[idx];
                if id != 0 {
                    let acc = cell_accs.entry(id).or_insert_with(|| CellAcc {
                        count: 0,
                        sum_x: 0,
                        sum_y: 0,
                        sum_phase: NeumaierSum::new(),
                        sum_opd_nm: NeumaierSum::new(),
                        max_opd_nm: f64::NEG_INFINITY,
                        sum_density: NeumaierSum::new(),
                    });
                    acc.count += 1;
                    acc.sum_x += x as u64;
                    acc.sum_y += y as u64;
                    acc.sum_phase.add(phi);
                    acc.sum_opd_nm.add(o_nm);
                    if o_nm > acc.max_opd_nm {
                        acc.max_opd_nm = o_nm;
                    }
                    acc.sum_density.add(dens);
                }
            }
        }

        let total_field_dry_mass_pg = field_density_sum.total() * pixel_area_um2;
        let mut cells = BTreeMap::new();
        for (cell_id, acc) in cell_accs {
            let cf = acc.count as f64;
            let area_um2 = cf * pixel_area_um2;
            let total_dry_mass_pg = acc.sum_density.total() * pixel_area_um2;
            track_samples
                .entry(cell_id)
                .or_default()
                .push((frame.time_hr, total_dry_mass_pg));
            cells.insert(
                cell_id,
                QpiCellFrameMetrics {
                    cell_id,
                    area_px: acc.count,
                    area_um2,
                    mean_phase_rad: acc.sum_phase.total() / cf,
                    mean_opd_nm: acc.sum_opd_nm.total() / cf,
                    max_opd_nm: acc.max_opd_nm,
                    mean_density_pg_per_um2: acc.sum_density.total() / cf,
                    total_dry_mass_pg,
                    centroid_px: [(acc.sum_x as f64) / cf, (acc.sum_y as f64) / cf],
                },
            );
        }

        frame_results.push(QpiFrameResult {
            frame_index,
            time_hr: frame.time_hr,
            opd_nm,
            opd_um,
            dry_mass_density_pg_per_um2: density,
            total_field_dry_mass_pg,
            cells,
        });
    }

    let mut cell_growth_tracks = BTreeMap::new();
    for (cell_id, samples) in track_samples {
        let n_frames = samples.len();
        let time_points_hr: Vec<f64> = samples.iter().map(|s| s.0).collect();
        let dry_mass_pg: Vec<f64> = samples.iter().map(|s| s.1).collect();
        let initial_mass_pg = dry_mass_pg[0];
        let final_mass_pg = dry_mass_pg[n_frames - 1];
        let net_mass_change_pg = final_mass_pg - initial_mass_pg;

        let (linear_growth_rate_pg_per_hr, linear_growth_r_squared) =
            match ols_slope_and_r2(&time_points_hr, &dry_mass_pg) {
                Some((slope, r2)) => (Some(slope), Some(r2)),
                None => (None, None),
            };

        let (specific_growth_rate_per_hr, mass_doubling_time_hr) =
            if n_frames >= 2 && dry_mass_pg.iter().all(|&m| m > 0.0) {
                let ln_m: Vec<f64> = dry_mass_pg.iter().map(|&m| det_ln(m)).collect();
                match ols_slope_and_r2(&time_points_hr, &ln_m) {
                    Some((k, _)) => {
                        let td = if k > 1e-12 { Some(LN_2 / k) } else { None };
                        (Some(k), td)
                    }
                    None => (None, None),
                }
            } else {
                (None, None)
            };

        let mut instantaneous_rates_pg_per_hr = Vec::with_capacity(n_frames.saturating_sub(1));
        for i in 0..n_frames.saturating_sub(1) {
            let dt = time_points_hr[i + 1] - time_points_hr[i];
            if dt > 0.0 {
                instantaneous_rates_pg_per_hr.push((dry_mass_pg[i + 1] - dry_mass_pg[i]) / dt);
            }
        }

        cell_growth_tracks.insert(
            cell_id,
            QpiCellGrowthTrack {
                cell_id,
                n_frames,
                time_points_hr,
                dry_mass_pg,
                initial_mass_pg,
                final_mass_pg,
                net_mass_change_pg,
                linear_growth_rate_pg_per_hr,
                linear_growth_r_squared,
                specific_growth_rate_per_hr,
                mass_doubling_time_hr,
                instantaneous_rates_pg_per_hr,
            },
        );
    }

    Ok(QpiDryMassReport {
        ruo_notice: QPI_RUO_NOTICE.to_string(),
        width,
        height,
        config: config.clone(),
        pixel_area_um2,
        phase_to_density_pg_per_um2_rad: phase_to_density,
        frames: frame_results,
        cell_growth_tracks,
    })
}

// ---------------------------------------------------------------------------
// 2. Epistemic-Uncertainty Virtual Staining Aggregation
// ---------------------------------------------------------------------------

/// Calibration and thresholding parameters for epistemic-uncertainty virtual staining.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct VirtualStainUncertaintyConfig {
    /// Coefficient of variation threshold above which a pixel is flagged as hallucination-risk
    /// (provided its calibrated epistemic std also exceeds `min_std_threshold`). Default `0.25`.
    pub cv_threshold: f64,
    /// Minimum calibrated epistemic standard deviation required before CV triggers a flag,
    /// suppressing spurious high-CV alerts on dark zero-signal background pixels. Default `0.05`.
    pub min_std_threshold: f64,
    /// Optional absolute calibrated epistemic standard deviation threshold that unconditionally
    /// flags hallucination risk regardless of CV (useful for bright disagreements on bright
    /// structures or hallucinated features on dark background). Default `None`.
    pub abs_std_threshold: Option<f64>,
    /// Post-hoc temperature / conformal calibration multiplier applied to the raw ensemble
    /// standard deviation (`std_cal = calibration_scale * std_raw`). Default `1.0`.
    pub calibration_scale: f64,
    /// Small positive floor in `CV = std_cal / (|mean| + cv_epsilon)`. Default `1e-6`.
    pub cv_epsilon: f64,
}

impl Default for VirtualStainUncertaintyConfig {
    fn default() -> Self {
        Self {
            cv_threshold: 0.25,
            min_std_threshold: 0.05,
            abs_std_threshold: None,
            calibration_scale: 1.0,
            cv_epsilon: 1e-6,
        }
    }
}

impl VirtualStainUncertaintyConfig {
    /// Validate uncertainty aggregation parameters.
    pub fn validate(&self) -> EngineResult<()> {
        if !self.cv_threshold.is_finite() || self.cv_threshold < 0.0 {
            return Err(EngineError::InvalidInput(
                "VirtualStainUncertaintyConfig.cv_threshold must be finite and >= 0".to_string(),
            ));
        }
        if !self.min_std_threshold.is_finite() || self.min_std_threshold < 0.0 {
            return Err(EngineError::InvalidInput(
                "VirtualStainUncertaintyConfig.min_std_threshold must be finite and >= 0"
                    .to_string(),
            ));
        }
        if let Some(abs_t) = self.abs_std_threshold {
            if !abs_t.is_finite() || abs_t < 0.0 {
                return Err(EngineError::InvalidInput(
                    "VirtualStainUncertaintyConfig.abs_std_threshold must be finite and >= 0"
                        .to_string(),
                ));
            }
        }
        if !self.calibration_scale.is_finite() || self.calibration_scale <= 0.0 {
            return Err(EngineError::InvalidInput(
                "VirtualStainUncertaintyConfig.calibration_scale must be finite and > 0"
                    .to_string(),
            ));
        }
        if !self.cv_epsilon.is_finite() || self.cv_epsilon <= 0.0 {
            return Err(EngineError::InvalidInput(
                "VirtualStainUncertaintyConfig.cv_epsilon must be finite and > 0".to_string(),
            ));
        }
        Ok(())
    }
}

/// Coarse field-level epistemic risk tier derived from the fraction of flagged pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum VirtualStainQualityVerdict {
    /// `< 2%` of pixels flagged as hallucination-risk.
    LowRisk,
    /// `2% .. 10%` of pixels flagged as hallucination-risk; inspect flagged ROIs carefully.
    ModerateRisk,
    /// `>= 10%` of pixels flagged as hallucination-risk; do not rely on unverified structures.
    HighHallucinationRisk,
}

/// Mandatory scientific provenance and RUO integrity metadata attached to every virtual stain.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualStainIntegrityMetadata {
    /// Always `true`: marks this image as a neural prediction rather than raw microscopy data.
    pub is_synthetic_prediction: bool,
    /// Always `false`: prevents downstream tooling from treating virtual stains as measured photons.
    pub is_measured_fluorescence: bool,
    /// Permanent Research Use Only notice.
    pub ruo_notice: String,
    /// Mandatory scientific integrity disclaimer warning against hallucination misinterpretation.
    pub integrity_disclaimer: String,
    /// Number of ensemble / MC-dropout stochastic passes aggregated (`K >= 2`).
    pub ensemble_passes: usize,
    /// Applied post-hoc uncertainty calibration scale factor.
    pub calibration_scale: f64,
    pub flagged_pixel_count: usize,
    pub flagged_fraction: f64,
    pub mean_epistemic_std: f64,
    pub max_epistemic_std: f64,
    pub p95_epistemic_std: f64,
    pub mean_cv: f64,
    pub quality_verdict: VirtualStainQualityVerdict,
}

/// Complete epistemic-uncertainty virtual staining output (**RUO, in silico prediction**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VirtualStainUncertaintyReport {
    pub width: usize,
    pub height: usize,
    pub config: VirtualStainUncertaintyConfig,
    /// Mandatory RUO and synthetic-prediction integrity metadata.
    pub integrity: VirtualStainIntegrityMetadata,
    /// Per-pixel mean predicted virtual-stain intensity across all `K` passes.
    pub mean_virtual_stain: Vec<f64>,
    /// Per-pixel calibrated unbiased sample epistemic variance (`scale^2 * s^2`).
    pub epistemic_variance: Vec<f64>,
    /// Per-pixel calibrated epistemic standard deviation (`sqrt(epistemic_variance)`).
    pub epistemic_std: Vec<f64>,
    /// Per-pixel stabilized coefficient of variation (`epistemic_std / (|mean| + cv_epsilon)`).
    pub coefficient_of_variation: Vec<f64>,
    /// Calibrated binary Hallucination-Risk Mask (`true` = exceeds epistemic uncertainty threshold).
    pub hallucination_risk_mask: Vec<bool>,
    /// Smooth per-pixel hallucination risk score in `[0.0, 1.0)`.
    pub hallucination_risk_score: Vec<f64>,
    /// Complementary per-pixel epistemic confidence map (`1.0 - hallucination_risk_score`).
    pub confidence_map: Vec<f64>,
}

/// Aggregate `K >= 2` ensemble or MC-dropout virtual-staining prediction passes into a mean
/// virtual stain, pixel-wise epistemic variance / standard deviation / CV, calibrated
/// Hallucination-Risk Mask, and mandatory RUO scientific integrity metadata.
pub fn aggregate_virtual_stain_uncertainty(
    passes: &[&[f64]],
    width: usize,
    height: usize,
    config: &VirtualStainUncertaintyConfig,
) -> EngineResult<VirtualStainUncertaintyReport> {
    config.validate()?;
    let k = passes.len();
    if k < 2 {
        return Err(EngineError::InvalidInput(format!(
            "aggregate_virtual_stain_uncertainty requires K >= 2 ensemble/MC-dropout passes, got {}",
            k
        )));
    }
    if k > MAX_ENSEMBLE_PASSES {
        return Err(EngineError::InvalidInput(format!(
            "aggregate_virtual_stain_uncertainty supports at most {} passes, got {}",
            MAX_ENSEMBLE_PASSES, k
        )));
    }
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "aggregate_virtual_stain_uncertainty requires non-zero width and height".to_string(),
        ));
    }
    let n_pix = width.checked_mul(height).ok_or_else(|| {
        EngineError::InvalidInput("virtual stain dimensions overflow".to_string())
    })?;
    if n_pix > MAX_QPI_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "virtual stain exceeds {} pixel limit",
            MAX_QPI_PIXELS
        )));
    }

    for (pass_idx, pass) in passes.iter().enumerate() {
        if pass.len() != n_pix {
            return Err(EngineError::DimensionMismatch {
                expected: n_pix.to_string(),
                actual: format!("pass {}: {}", pass_idx, pass.len()),
            });
        }
        if let Some(bad_idx) = pass.iter().position(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "virtual stain pass {} contains non-finite value at pixel {}",
                pass_idx, bad_idx
            )));
        }
    }

    let kf = k as f64;
    let km1 = (k - 1) as f64;
    let cal_scale = config.calibration_scale;
    let cal_scale_sq = cal_scale * cal_scale;

    let mut mean_virtual_stain = vec![0.0_f64; n_pix];
    let mut epistemic_variance = vec![0.0_f64; n_pix];
    let mut epistemic_std = vec![0.0_f64; n_pix];
    let mut coefficient_of_variation = vec![0.0_f64; n_pix];
    let mut hallucination_risk_mask = vec![false; n_pix];
    let mut hallucination_risk_score = vec![0.0_f64; n_pix];
    let mut confidence_map = vec![1.0_f64; n_pix];

    let mut flagged_count = 0usize;
    let mut std_sum = NeumaierSum::new();
    let mut cv_sum = NeumaierSum::new();
    let mut max_std = 0.0_f64;

    for i in 0..n_pix {
        let mut s = NeumaierSum::new();
        for pass in passes {
            s.add(pass[i]);
        }
        let mu = s.total() / kf;

        let mut ss = NeumaierSum::new();
        for pass in passes {
            let d = pass[i] - mu;
            ss.add(d * d);
        }
        let raw_var = (ss.total() / km1).max(0.0);
        let cal_var = raw_var * cal_scale_sq;
        let cal_std = det_sqrt(cal_var);
        let cv = cal_std / (det_fabs(mu) + config.cv_epsilon);

        let flagged_by_cv = cal_std > config.min_std_threshold && cv > config.cv_threshold;
        let flagged_by_abs = config
            .abs_std_threshold
            .is_some_and(|abs_t| cal_std > abs_t);
        let flagged = flagged_by_cv || flagged_by_abs;
        if flagged {
            flagged_count += 1;
        }

        let risk = if cal_std <= 0.0 {
            0.0
        } else {
            let rel_term = if config.cv_threshold > 0.0 {
                let gate = cal_std / (cal_std + config.min_std_threshold.max(1e-12));
                (cv / config.cv_threshold) * gate
            } else {
                0.0
            };
            let abs_term = match config.abs_std_threshold {
                Some(t) if t > 0.0 => cal_std / t,
                _ => 0.0,
            };
            (1.0 - det_exp(-rel_term.max(abs_term))).clamp(0.0, 1.0)
        };

        mean_virtual_stain[i] = mu;
        epistemic_variance[i] = cal_var;
        epistemic_std[i] = cal_std;
        coefficient_of_variation[i] = cv;
        hallucination_risk_mask[i] = flagged;
        hallucination_risk_score[i] = risk;
        confidence_map[i] = 1.0 - risk;

        std_sum.add(cal_std);
        cv_sum.add(cv);
        if cal_std > max_std {
            max_std = cal_std;
        }
    }

    let nf = n_pix as f64;
    let flagged_fraction = (flagged_count as f64) / nf;
    let p95_epistemic_std = percentile_f64(&epistemic_std, 95.0).unwrap_or(0.0);
    let quality_verdict = if flagged_fraction < 0.02 {
        VirtualStainQualityVerdict::LowRisk
    } else if flagged_fraction < 0.10 {
        VirtualStainQualityVerdict::ModerateRisk
    } else {
        VirtualStainQualityVerdict::HighHallucinationRisk
    };

    let integrity = VirtualStainIntegrityMetadata {
        is_synthetic_prediction: true,
        is_measured_fluorescence: false,
        ruo_notice: VIRTUAL_STAIN_RUO_NOTICE.to_string(),
        integrity_disclaimer: VIRTUAL_STAIN_INTEGRITY_DISCLAIMER.to_string(),
        ensemble_passes: k,
        calibration_scale: cal_scale,
        flagged_pixel_count: flagged_count,
        flagged_fraction,
        mean_epistemic_std: std_sum.total() / nf,
        max_epistemic_std: max_std,
        p95_epistemic_std,
        mean_cv: cv_sum.total() / nf,
        quality_verdict,
    };

    Ok(VirtualStainUncertaintyReport {
        width,
        height,
        config: config.clone(),
        integrity,
        mean_virtual_stain,
        epistemic_variance,
        epistemic_std,
        coefficient_of_variation,
        hallucination_risk_mask,
        hallucination_risk_score,
        confidence_map,
    })
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_cos, det_hypot, deterministic_rng, next_normal_f64, PI};

    #[test]
    fn qpi_dry_mass_matches_analytical_integral_to_better_than_1e_minus_6() {
        let w = 64usize;
        let h = 64usize;
        let cfg = QpiDryMassConfig {
            lambda_nm: 532.0,
            alpha_ml_per_g: DEFAULT_PROTEIN_ALPHA_ML_PER_G, // 0.19 mL/g
            um_per_px: 0.25,                                // dA = 0.0625 um^2/px
            background_phase_rad: 0.0,
        };

        // Two segmented cells with known phase profiles so the discrete Riemann integral
        // M = (lambda / (2*pi*alpha)) * sum(phi * dA) is exact analytically.
        let mut phase = vec![0.0_f64; w * h];
        let mut labels = vec![0u32; w * h];

        // Cell 1: constant phase dome (20x20 px = 400 px -> 25.0 um^2) with phi = 1.25 rad
        let mut sum_phi_1 = 0.0_f64;
        for y in 6..26 {
            for x in 6..26 {
                let phi = 1.25;
                phase[y * w + x] = phi;
                labels[y * w + x] = 1;
                sum_phi_1 += phi;
            }
        }

        // Cell 2: smooth cosine-bell phase profile inside radius R=10 px
        let mut sum_phi_2 = 0.0_f64;
        let cx = 44.0_f64;
        let cy = 42.0_f64;
        let r_max = 10.0_f64;
        for y in 28..58 {
            for x in 30..60 {
                let r = det_hypot(x as f64 - cx, y as f64 - cy);
                if r <= r_max {
                    let phi = 0.9 * (0.5 * (1.0 + det_cos(PI * r / r_max)));
                    phase[y * w + x] = phi;
                    labels[y * w + x] = 2;
                    sum_phi_2 += phi;
                }
            }
        }

        let frame = QpiFrameInput {
            time_hr: 0.0,
            phase_rad: &phase,
            labels: &labels,
        };
        let rep = quantify_qpi_dry_mass(&[frame], w, h, &cfg).expect("quantify_qpi_dry_mass");
        assert_eq!(rep.ruo_notice, QPI_RUO_NOTICE);

        let d_area = cfg.um_per_px * cfg.um_per_px;
        let lambda_um = cfg.lambda_nm * 1e-3;
        let expected_m1 = (lambda_um / (2.0 * PI * cfg.alpha_ml_per_g)) * (sum_phi_1 * d_area);
        let expected_m2 = (lambda_um / (2.0 * PI * cfg.alpha_ml_per_g)) * (sum_phi_2 * d_area);

        let c1 = &rep.frames[0].cells[&1];
        let c2 = &rep.frames[0].cells[&2];

        let rel_err_1 = det_fabs(c1.total_dry_mass_pg - expected_m1) / expected_m1;
        let rel_err_2 = det_fabs(c2.total_dry_mass_pg - expected_m2) / expected_m2;
        assert!(
            rel_err_1 < 1e-12,
            "Cell 1 relative error {} >= 1e-6 (got {}, expected {})",
            rel_err_1,
            c1.total_dry_mass_pg,
            expected_m1
        );
        assert!(
            rel_err_2 < 1e-12,
            "Cell 2 relative error {} >= 1e-6 (got {}, expected {})",
            rel_err_2,
            c2.total_dry_mass_pg,
            expected_m2
        );

        // Verify OPD at a Cell 1 pixel: OPD_nm = (532 / 2pi) * 1.25
        let expected_opd_nm = (cfg.lambda_nm / (2.0 * PI)) * 1.25;
        let got_opd_nm = rep.frames[0].opd_nm[10 * w + 10];
        assert!(det_fabs(got_opd_nm - expected_opd_nm) / expected_opd_nm < 1e-12);
    }

    #[test]
    fn qpi_timelapse_recovers_exact_linear_and_exponential_dry_mass_growth_rates() {
        let w = 24usize;
        let h = 24usize;
        let cfg = QpiDryMassConfig {
            lambda_nm: 632.8,
            alpha_ml_per_g: 0.19,
            um_per_px: 0.5, // dA = 0.25 um^2/px
            background_phase_rad: 0.0,
        };
        let d_area = cfg.um_per_px * cfg.um_per_px;
        let factor = ((cfg.lambda_nm * 1e-3) / (TAU * cfg.alpha_ml_per_g)) * d_area;

        let times = [0.0_f64, 2.0, 4.0, 6.0, 8.0];
        let mut labels = vec![0u32; w * h];
        // Cell 1: 100 px linear grower (100 pg + 12.5 pg/hr * t)
        for y in 2..12 {
            for x in 2..12 {
                labels[y * w + x] = 1;
            }
        }
        // Cell 2: 100 px exponential grower (M(t) = 120 * 2^(t / 16), doubling time = 16 hr)
        for y in 12..22 {
            for x in 12..22 {
                labels[y * w + x] = 2;
            }
        }

        let mut phase_frames = Vec::new();
        for &t in &times {
            let mut phi = vec![0.0_f64; w * h];
            let target_m1 = 100.0 + 12.5 * t;
            let phi1 = target_m1 / (100.0 * factor);

            let k_true = LN_2 / 16.0;
            let target_m2 = 120.0 * det_exp(k_true * t);
            let phi2 = target_m2 / (100.0 * factor);

            for y in 2..12 {
                for x in 2..12 {
                    phi[y * w + x] = phi1;
                }
            }
            for y in 12..22 {
                for x in 12..22 {
                    phi[y * w + x] = phi2;
                }
            }
            phase_frames.push(phi);
        }

        let inputs: Vec<QpiFrameInput<'_>> = times
            .iter()
            .zip(phase_frames.iter())
            .map(|(&time_hr, phase)| QpiFrameInput {
                time_hr,
                phase_rad: phase,
                labels: &labels,
            })
            .collect();

        let rep = quantify_qpi_dry_mass(&inputs, w, h, &cfg).expect("timelapse qpi");
        let tr1 = &rep.cell_growth_tracks[&1];
        let tr2 = &rep.cell_growth_tracks[&2];

        let rate1 = tr1.linear_growth_rate_pg_per_hr.expect("rate1");
        assert!(det_fabs(rate1 - 12.5) < 1e-10, "rate1={}", rate1);
        assert!(tr1.linear_growth_r_squared.expect("r2") > 0.999_999);
        assert!(det_fabs(tr1.net_mass_change_pg - 100.0) < 1e-9);

        let td2 = tr2.mass_doubling_time_hr.expect("doubling time");
        assert!(det_fabs(td2 - 16.0) < 1e-10, "doubling_time={}", td2);
    }

    #[test]
    fn virtual_stain_uncertainty_isolates_perturbed_hallucination_patch_and_enforces_ruo() {
        let w = 48usize;
        let h = 48usize;
        let k = 8usize;
        let mut rng = deterministic_rng(2027);

        // Ground-truth clean virtual stain: bright nucleus (0.85) on dark background (0.02),
        // with small epistemic jitter everywhere EXCEPT a perturbed 8x8 hallucination patch
        // [30..38, 30..38] where ensemble passes strongly disagree (0.1 vs 0.95).
        let mut pass_vecs: Vec<Vec<f64>> = Vec::with_capacity(k);
        for pass_idx in 0..k {
            let mut img = vec![0.0_f64; w * h];
            for y in 0..h {
                for x in 0..w {
                    let in_nuc = det_hypot(x as f64 - 16.0, y as f64 - 16.0) <= 8.0;
                    let in_halluc = (30..38).contains(&x) && (30..38).contains(&y);
                    let base = if in_nuc { 0.85 } else { 0.02 };
                    let val = if in_halluc {
                        // Half the ensemble hallucinates a bright inclusion, half predicts dark
                        if pass_idx % 2 == 0 {
                            0.95 + 0.02 * next_normal_f64(&mut rng)
                        } else {
                            0.08 + 0.02 * next_normal_f64(&mut rng)
                        }
                    } else {
                        base + 0.008 * next_normal_f64(&mut rng)
                    };
                    img[y * w + x] = val.max(0.0);
                }
            }
            pass_vecs.push(img);
        }

        let pass_slices: Vec<&[f64]> = pass_vecs.iter().map(|v| v.as_slice()).collect();
        let cfg = VirtualStainUncertaintyConfig::default();
        let rep = aggregate_virtual_stain_uncertainty(&pass_slices, w, h, &cfg)
            .expect("aggregate_virtual_stain_uncertainty");

        // Mandatory RUO and synthetic-prediction integrity metadata must always be present
        assert!(rep.integrity.is_synthetic_prediction);
        assert!(!rep.integrity.is_measured_fluorescence);
        assert_eq!(rep.integrity.ruo_notice, VIRTUAL_STAIN_RUO_NOTICE);
        assert!(rep
            .integrity
            .integrity_disclaimer
            .contains("NOT MEASURED FLUORESCENCE"));
        assert_eq!(rep.integrity.ensemble_passes, k);

        // Every single pixel inside the 8x8 perturbed hallucination patch must be flagged,
        // and zero clean background/nucleus pixels outside it should be false positives.
        let mut tp = 0usize;
        let mut fp = 0usize;
        let mut fn_cnt = 0usize;
        for y in 0..h {
            for x in 0..w {
                let in_halluc = (30..38).contains(&x) && (30..38).contains(&y);
                let flagged = rep.hallucination_risk_mask[y * w + x];
                match (in_halluc, flagged) {
                    (true, true) => tp += 1,
                    (false, true) => fp += 1,
                    (true, false) => fn_cnt += 1,
                    (false, false) => {}
                }
            }
        }
        assert_eq!(tp, 64, "all 64 hallucination patch pixels must be flagged");
        assert_eq!(
            fp, 0,
            "expected 0 false positives on clean regions, got {}",
            fp
        );
        assert_eq!(
            fn_cnt, 0,
            "expected 0 false negatives in hallucination patch"
        );
        assert_eq!(rep.integrity.flagged_pixel_count, 64);

        // Confidence inside clean nucleus must vastly exceed confidence inside hallucination patch
        let conf_nuc = rep.confidence_map[16 * w + 16];
        let conf_halluc = rep.confidence_map[34 * w + 34];
        assert!(
            conf_nuc > 0.90 && conf_halluc < 0.20,
            "expected high nucleus confidence ({}) and low hallucination confidence ({})",
            conf_nuc,
            conf_halluc
        );
    }

    #[test]
    fn qpi_and_virtual_stain_reject_invalid_inputs() {
        let single_pass = vec![0.5_f64; 16];
        assert!(aggregate_virtual_stain_uncertainty(
            &[single_pass.as_slice()],
            4,
            4,
            &VirtualStainUncertaintyConfig::default()
        )
        .is_err());

        let bad_cfg = QpiDryMassConfig {
            alpha_ml_per_g: 0.0,
            ..QpiDryMassConfig::default()
        };
        let frame = QpiFrameInput {
            time_hr: 0.0,
            phase_rad: &[0.1; 16],
            labels: &[0; 16],
        };
        assert!(quantify_qpi_dry_mass(&[frame], 4, 4, &bad_cfg).is_err());
    }
}
