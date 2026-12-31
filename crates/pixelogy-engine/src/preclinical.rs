//! Preclinical 3D & In Vivo Quantitative Compute Engines (Wave V2-4 Track 4C).
//!
//! **Research Use Only — Not for Clinical Diagnosis (RUO).**
//! Every public report struct emitted by this module permanently carries [`RUO_NOTICE`].
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed deterministic engines compiling
//! identically on native desktop/HPC and `wasm32-unknown-unknown` (0-bit SHA-256 parity):
//!
//! 1. **IVIS Bioluminescence / Fluorescence Radiance & Photon Flux (`analyze_ivis_flux`)**
//!    - Converts raw CCD detector counts to calibrated surface radiance ($\text{p/s/cm}^2/\text{sr}$)
//!      from `exposure_s`, `binning`, `f_stop`, `fov_cm`, and optical/quantum `efficiency`, OR accepts
//!      pre-calibrated radiance maps directly.
//!    - Integrates arbitrary circular, elliptical, rectangular, and polygon ROIs returning
//!      **Total Flux (`p/s`)**, **Average Radiance (`p/s/cm2/sr`)**, **Max Radiance**,
//!      background-subtracted net flux, Signal-to-Background Ratio (SBR), per-group cohort summaries,
//!      and a `SigCurve`-ready cohort table.
//!
//! 2. **Micro-CT 3D Bone Morphometry (`analyze_micro_ct_bone`)**
//!    - Follows Bouxsein et al. (2010) *JBMR* guidelines and Hildebrand & Rüegsegger (1997)
//!      model-independent 3D local thickness on `(Z, Y, X)` volumes with arbitrary VOI masks.
//!    - Segments bone via Otsu/auto or explicit HU threshold and computes:
//!      **BV/TV (%)**, **BS/BV ($\text{mm}^{-1}$)** via exact anisotropic 13-direction Cauchy–Crofton
//!      surface area matching `objects3d.rs`, **Tb.Th ($\mu\text{m}$)** via maximal inscribed 3D
//!      sphere-fit over exact anisotropic 3D EDT, **Tb.Sp ($\mu\text{m}$)** via inverse-mask marrow
//!      3D EDT sphere-fit, **Tb.N ($\text{mm}^{-1}$)**, and **BMD / TMD ($\text{mg HA/cm}^3$)**
//!      via dual-/multi-phantom linear HU calibration.
//!
//! 3. **3D DICOM / NIfTI Tumor Volume Quantification (`analyze_3d_tumor_volume`)**
//!    - Calibrated **volume ($\text{mm}^3$)**, exact 13-direction Crofton **surface area ($\text{mm}^2$)**,
//!      Wadell **sphericity**, exact **RECIST 3D longest diameter ($\text{mm}$)** + axial RECIST 1.1
//!      longest diameter, intensity/HU distribution (`mean`, `median`, `std`, `min`, `max`, `p10`, `p90`),
//!      and **necrosis core fraction**.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::cellbio::{SigCurveColumn, SigCurveTable};
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_cbrt, det_fabs, det_floor, det_sqrt, mean_std_f64, median_f64, percentile_f64, NeumaierSum,
    PI,
};
use crate::microscopy::{auto_threshold, ThresholdMethod};
use crate::objects3d::{crofton_13_weights, euclidean_distance_transform_3d};
use crate::provenance::hash_bytes_sha256;
use crate::vesselness::symmetric_eigenvalues_3x3_descending;

/// Mandatory permanent Research Use Only (RUO) notice carried by every public report struct.
pub const RUO_NOTICE: &str = "Research Use Only — Not for Clinical Diagnosis (RUO)";

// ---------------------------------------------------------------------------
// Internal deterministic digest & geometry helpers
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

    #[inline]
    fn push_opt_f64(&mut self, v: Option<f64>) {
        match v {
            Some(x) => {
                self.push_u8(1);
                self.push_f64(x);
            }
            None => self.push_u8(0),
        }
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

fn validate_2d_dims(width: usize, height: usize, len: usize) -> EngineResult<usize> {
    let n = width
        .checked_mul(height)
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 2D dimensions {width}x{height}"))
        })?;
    if len != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({n})"),
            actual: len.to_string(),
        });
    }
    Ok(n)
}

fn validate_3d_dims(width: usize, height: usize, depth: usize, len: usize) -> EngineResult<usize> {
    let n = width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&v| v > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!("invalid 3D dimensions {width}x{height}x{depth}"))
        })?;
    if len != n {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n})"),
            actual: len.to_string(),
        });
    }
    Ok(n)
}

fn validate_positive_spacing(spacing: [f64; 3], label: &str) -> EngineResult<()> {
    for &d in &spacing {
        if !d.is_finite() || d <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "{label} must be finite and > 0 (got {spacing:?})"
            )));
        }
    }
    Ok(())
}

// 13 lattice directions matching `objects3d.rs` exactly.
const CROFTON_DIRS_13: [(isize, isize, isize); 13] = [
    (1, 0, 0),
    (0, 1, 0),
    (0, 0, 1),
    (1, 1, 0),
    (1, -1, 0),
    (1, 0, 1),
    (1, 0, -1),
    (0, 1, 1),
    (0, 1, -1),
    (1, 1, 1),
    (1, -1, 1),
    (1, 1, -1),
    (1, -1, -1),
];

/// Compute calibrated 13-direction anisotropic Cauchy–Crofton surface area for a binary mask
/// in units squared matching `voxel_size` (e.g., `um^2` when `voxel_size` is in `um`, or `mm^2`
/// when `voxel_size` is in `mm`).
///
/// - `mask`: foreground voxels inside the VOI whose surface area is being measured.
/// - `full_mask`: optional full-volume foreground classification used when `exclude_voi_boundary`
///   is `true` so a cropped VOI inside a larger scan neither adds artificial cut-face caps nor
///   drops diagonal boundary crossings into surrounding marrow. Out-of-bounds steps are clamped
///   to the volume border when `exclude_voi_boundary` is `true`, and treated as background when
///   `false` (matching `objects3d.rs` identically).
#[allow(clippy::too_many_arguments)]
fn crofton_surface_area_3d(
    mask: &[bool],
    full_mask: Option<&[bool]>,
    valid_mask: Option<&[bool]>,
    exclude_voi_boundary: bool,
    width: usize,
    height: usize,
    depth: usize,
    voxel_size: [f64; 3],
) -> EngineResult<f64> {
    let weights = crofton_13_weights(voxel_size)?;
    let [dx, dy, dz] = voxel_size;
    let voxel_vol = dx * dy * dz;
    let mut area_factor = [0.0_f64; 13];
    for (k, &(ax, ay, az)) in CROFTON_DIRS_13.iter().enumerate() {
        let ex = (ax as f64) * dx;
        let ey = (ay as f64) * dy;
        let ez = (az as f64) * dz;
        let ell = det_sqrt(ex * ex + ey * ey + ez * ez);
        area_factor[k] = 2.0 * weights[k] * voxel_vol / ell;
    }

    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;
    let nbr_mask = full_mask.unwrap_or(mask);
    let mut crossings = [0u64; 13];

    let check_step = |nx: isize, ny: isize, nz: isize| -> bool {
        if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
            if !exclude_voi_boundary {
                return true;
            }
            let cx = nx.clamp(0, wi - 1) as usize;
            let cy = ny.clamp(0, hi - 1) as usize;
            let cz = nz.clamp(0, di - 1) as usize;
            let nidx = cz * slice_stride + cy * width + cx;
            let is_valid = valid_mask.map(|v| v[nidx]).unwrap_or(true);
            is_valid && !nbr_mask[nidx]
        } else {
            let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
            if exclude_voi_boundary {
                let is_valid = valid_mask.map(|v| v[nidx]).unwrap_or(true);
                is_valid && !nbr_mask[nidx]
            } else {
                !mask[nidx]
            }
        }
    };

    for z in 0..depth {
        let zb = z * slice_stride;
        for y in 0..height {
            let yb = zb + y * width;
            for x in 0..width {
                let idx = yb + x;
                if !mask[idx] {
                    continue;
                }
                for (k, &(ox, oy, oz)) in CROFTON_DIRS_13.iter().enumerate() {
                    if check_step(x as isize + ox, y as isize + oy, z as isize + oz) {
                        crossings[k] += 1;
                    }
                    if check_step(x as isize - ox, y as isize - oy, z as isize - oz) {
                        crossings[k] += 1;
                    }
                }
            }
        }
    }

    let mut total_area = NeumaierSum::new();
    for k in 0..13 {
        total_area.add((crossings[k] as f64) * area_factor[k]);
    }
    Ok(total_area.total())
}

// ===========================================================================
// 1. IVIS Bioluminescence / Fluorescence Radiance & Photon Flux
// ===========================================================================

/// How CCD hardware binning scales pixel counts relative to the readout image dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BinningReadoutMode {
    /// Standard IVIS CCD on-chip charge summing: `B x B` native pixels are summed into each
    /// readout pixel whose physical area is already `(fov_cm / width) * (fov_h_cm / height)`.
    /// Radiance is strictly invariant to `binning`.
    #[default]
    Sum,
    /// Digital/CMOS averaging mode: readout pixel holds the average count per native pixel,
    /// so total counts per super-pixel scale by `binning^2`.
    Average,
}

/// Solid angle emission geometry relating surface radiance (`p/s/cm2/sr`) to total flux (`p/s`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum IvisEmissionGeometry {
    /// Living Image standard isotropic emission into full sphere (`4 * pi` sr).
    #[default]
    Isotropic4Pi,
    /// Planar diffuse Lambertian surface emitting into upper hemisphere (`pi` sr projected).
    LambertianHemispherePi,
}

impl IvisEmissionGeometry {
    #[inline]
    pub fn solid_angle_sr(self) -> f64 {
        match self {
            Self::Isotropic4Pi => 4.0 * PI,
            Self::LambertianHemispherePi => PI,
        }
    }
}

/// Input radiometric calibration mode for IVIS bioluminescence / fluorescence planes.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum IvisInputCalibration {
    /// Input pixel values are already calibrated surface radiance in `p/s/cm2/sr`.
    #[default]
    DirectRadiance,
    /// Input pixel values are raw CCD detector counts converted to radiance via:
    /// `L = (C - dark_offset) * binning_scale / (exposure_s * pixel_area_cm2 * omega_lens * efficiency)`,
    /// where `omega_lens = pi / (4 * f_stop^2)`.
    RawCounts {
        /// Integration / exposure time in seconds (`> 0`).
        exposure_s: f64,
        /// On-chip CCD binning factor (`1, 2, 4, 8, 16`, must be `>= 1`).
        #[serde(default = "default_binning")]
        binning: u32,
        /// Objective lens f-number (`f/stop`, e.g. `1.0`, `2.0`, `4.0`; must be `> 0`).
        #[serde(default = "default_f_stop")]
        f_stop: f64,
        /// Optical + quantum system efficiency in counts per collected photon (`> 0`, e.g. `0.25`).
        #[serde(default = "default_efficiency")]
        efficiency: f64,
        /// Detector dark / bias offset subtracted from raw counts before scaling (default `0.0`).
        #[serde(default)]
        dark_offset_counts: f64,
        /// How binning interacts with readout counts (default `Sum` for CCD hardware binning).
        #[serde(default)]
        binning_mode: BinningReadoutMode,
    },
}

fn default_binning() -> u32 {
    1
}
fn default_f_stop() -> f64 {
    1.0
}
fn default_efficiency() -> f64 {
    1.0
}

/// 2D ROI geometry in pixel coordinates for IVIS flux integration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "shape", rename_all = "snake_case")]
pub enum IvisRoiGeometry {
    Circle {
        cx: f64,
        cy: f64,
        radius_px: f64,
    },
    Ellipse {
        cx: f64,
        cy: f64,
        rx_px: f64,
        ry_px: f64,
    },
    Rect {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    },
    Polygon {
        vertices: Vec<[f64; 2]>,
    },
}

/// Single named ROI specification for `analyze_ivis_flux`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvisRoiSpec {
    pub id: String,
    #[serde(default)]
    pub label: String,
    /// Optional cohort / treatment arm name (e.g., `"Vehicle"`, `"Drug_10mg"`) for cohort
    /// aggregation and `SigCurve` grouped table output.
    #[serde(default)]
    pub group: Option<String>,
    /// Mark this ROI as a background reference region used to compute background radiance and SBR.
    #[serde(default)]
    pub is_background: bool,
    pub geometry: IvisRoiGeometry,
}

/// Configuration for IVIS bioluminescence / fluorescence flux quantification.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvisFluxParams {
    /// Horizontal physical field of view in cm (e.g. `12.5` cm on IVIS Spectrum; must be `> 0`).
    #[serde(default = "default_fov_cm")]
    pub fov_cm: f64,
    /// Optional vertical FOV in cm; when `None`, square pixels (`fov_cm * height / width`) are used.
    #[serde(default)]
    pub fov_height_cm: Option<f64>,
    /// Physical CCD sensor active width in cm used for optical magnification `M = sensor_width_cm / fov_cm`
    /// and étendue-conserving object-space solid angle `Omega_obj = M^2 * pi / (4 * f_stop^2)` in
    /// `RawCounts` mode (default `12.8` cm = 1:1 reference scale for 12.8 cm back-thinned macro reference).
    #[serde(default = "default_ivis_sensor_width_cm")]
    pub sensor_width_cm: f64,
    /// Direct radiance vs raw-count optical calibration settings.
    #[serde(default)]
    pub calibration: IvisInputCalibration,
    /// Solid-angle factor converting integrated radiance to total photon flux (`p/s`).
    #[serde(default)]
    pub emission_geometry: IvisEmissionGeometry,
    /// Optional explicit background radiance (`p/s/cm2/sr`) overriding background ROIs.
    #[serde(default)]
    pub manual_background_radiance: Option<f64>,
    /// Clamp calibrated pixel radiance at `>= 0.0` (default `false` preserves unbiased signed noise).
    #[serde(default)]
    pub clamp_negative_radiance: bool,
    /// List of ROIs to quantify.
    #[serde(default)]
    pub rois: Vec<IvisRoiSpec>,
}

fn default_fov_cm() -> f64 {
    12.5
}

fn default_ivis_sensor_width_cm() -> f64 {
    12.8
}

impl Default for IvisFluxParams {
    fn default() -> Self {
        Self {
            fov_cm: default_fov_cm(),
            fov_height_cm: None,
            sensor_width_cm: default_ivis_sensor_width_cm(),
            calibration: IvisInputCalibration::DirectRadiance,
            emission_geometry: IvisEmissionGeometry::Isotropic4Pi,
            manual_background_radiance: None,
            clamp_negative_radiance: false,
            rois: Vec::new(),
        }
    }
}

/// Quantitative radiometry metrics for a single IVIS ROI.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvisRoiMetrics {
    pub id: String,
    pub label: String,
    pub group: Option<String>,
    pub is_background: bool,
    pub pixel_count: u64,
    pub area_cm2: f64,
    /// Total photon flux (`photons / s`).
    pub total_flux_p_s: f64,
    /// Average surface radiance (`photons / s / cm^2 / sr`).
    pub average_radiance: f64,
    /// Peak pixel radiance (`photons / s / cm^2 / sr`).
    pub max_radiance: f64,
    pub min_radiance: f64,
    pub std_radiance: f64,
    /// Background-subtracted average radiance (`average_radiance - background_radiance`).
    pub net_average_radiance: f64,
    /// Background-subtracted net total photon flux (`photons / s`).
    pub net_total_flux_p_s: f64,
    /// Signal-to-background ratio (`average_radiance / background_radiance`, `0.0` if bg <= 0).
    pub sbr: f64,
    /// Contrast-to-noise ratio (`(average_radiance - bg) / bg_std`, `0.0` if bg_std <= 0).
    pub cnr: f64,
}

/// Per-cohort treatment arm summary for IVIS ROIs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvisCohortGroupSummary {
    pub group: String,
    pub roi_count: usize,
    pub mean_total_flux_p_s: f64,
    pub std_total_flux_p_s: f64,
    pub mean_net_flux_p_s: f64,
    pub std_net_flux_p_s: f64,
    pub median_net_flux_p_s: f64,
    pub mean_average_radiance: f64,
    pub std_average_radiance: f64,
}

/// Complete IVIS bioluminescence / fluorescence flux quantification report (**RUO**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IvisFluxReport {
    /// Permanent Research Use Only notice.
    pub ruo_notice: String,
    pub width: usize,
    pub height: usize,
    pub fov_cm: f64,
    pub fov_height_cm: f64,
    pub pixel_size_x_cm: f64,
    pub pixel_size_y_cm: f64,
    pub pixel_area_cm2: f64,
    pub solid_angle_sr: f64,
    /// Effective multiplicative factor converting `(raw - dark_offset)` to `p/s/cm2/sr` (`1.0` in
    /// `DirectRadiance` mode).
    pub counts_to_radiance_factor: f64,
    pub lens_solid_angle_sr: Option<f64>,
    pub background_radiance: f64,
    pub background_std_radiance: f64,
    pub background_pixel_count: u64,
    pub rois: Vec<IvisRoiMetrics>,
    pub cohort_groups: Vec<IvisCohortGroupSummary>,
    pub sigcurve_table: SigCurveTable,
    pub report_sha256: String,
}

#[inline]
fn point_in_polygon(px: f64, py: f64, vertices: &[[f64; 2]]) -> bool {
    let m = vertices.len();
    if m < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = m - 1;
    for i in 0..m {
        let [xi, yi] = vertices[i];
        let [xj, yj] = vertices[j];
        let crosses = (yi > py) != (yj > py);
        if crosses {
            let x_intersect = xj + ((py - yj) * (xi - xj)) / (yi - yj);
            if px < x_intersect {
                inside = !inside;
            }
        }
        j = i;
    }
    inside
}

fn roi_contains_pixel(geom: &IvisRoiGeometry, x: usize, y: usize) -> bool {
    let px = x as f64;
    let py = y as f64;
    match geom {
        IvisRoiGeometry::Circle { cx, cy, radius_px } => {
            if !cx.is_finite() || !cy.is_finite() || !radius_px.is_finite() || *radius_px < 0.0 {
                return false;
            }
            let dx = px - cx;
            let dy = py - cy;
            dx * dx + dy * dy <= radius_px * radius_px
        }
        IvisRoiGeometry::Ellipse {
            cx,
            cy,
            rx_px,
            ry_px,
        } => {
            if !cx.is_finite()
                || !cy.is_finite()
                || !rx_px.is_finite()
                || !ry_px.is_finite()
                || *rx_px <= 0.0
                || *ry_px <= 0.0
            {
                return false;
            }
            let dx = (px - cx) / rx_px;
            let dy = (py - cy) / ry_px;
            dx * dx + dy * dy <= 1.0
        }
        IvisRoiGeometry::Rect {
            x: rx,
            y: ry,
            width,
            height,
        } => {
            if !rx.is_finite()
                || !ry.is_finite()
                || !width.is_finite()
                || !height.is_finite()
                || *width <= 0.0
                || *height <= 0.0
            {
                return false;
            }
            px >= *rx && px < rx + width && py >= *ry && py < ry + height
        }
        IvisRoiGeometry::Polygon { vertices } => {
            if vertices.len() < 3
                || vertices
                    .iter()
                    .any(|&[vx, vy]| !vx.is_finite() || !vy.is_finite())
            {
                return false;
            }
            point_in_polygon(px, py, vertices)
        }
    }
}

fn hash_ivis_report(rep: &IvisFluxReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_str(&rep.ruo_notice);
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_f64(rep.fov_cm);
    h.push_f64(rep.fov_height_cm);
    h.push_f64(rep.pixel_area_cm2);
    h.push_f64(rep.solid_angle_sr);
    h.push_f64(rep.counts_to_radiance_factor);
    h.push_f64(rep.background_radiance);
    h.push_u64(rep.background_pixel_count);
    h.push_usize(rep.rois.len());
    for r in &rep.rois {
        h.push_str(&r.id);
        h.push_str(&r.label);
        h.push_bool(r.is_background);
        h.push_u64(r.pixel_count);
        h.push_f64(r.area_cm2);
        h.push_f64(r.total_flux_p_s);
        h.push_f64(r.average_radiance);
        h.push_f64(r.max_radiance);
        h.push_f64(r.net_total_flux_p_s);
        h.push_f64(r.sbr);
    }
    h.finish()
}

/// Quantify IVIS bioluminescence / fluorescence photon flux and radiance across circular,
/// elliptical, rectangular, or polygon ROIs with raw-counts calibration, background subtraction,
/// SBR, cohort summaries, and a `SigCurve`-ready table.
pub fn analyze_ivis_flux(
    image: &[f64],
    width: usize,
    height: usize,
    params: &IvisFluxParams,
) -> EngineResult<IvisFluxReport> {
    let n = validate_2d_dims(width, height, image.len())?;
    if !params.fov_cm.is_finite() || params.fov_cm <= 0.0 {
        return Err(EngineError::CalibrationError(format!(
            "fov_cm must be finite and > 0 (got {})",
            params.fov_cm
        )));
    }
    let fov_height_cm = match params.fov_height_cm {
        Some(fh) => {
            if !fh.is_finite() || fh <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "fov_height_cm must be finite and > 0 (got {fh})"
                )));
            }
            fh
        }
        None => params.fov_cm * ((height as f64) / (width as f64)),
    };

    let pixel_size_x_cm = params.fov_cm / (width as f64);
    let pixel_size_y_cm = fov_height_cm / (height as f64);
    let pixel_area_cm2 = pixel_size_x_cm * pixel_size_y_cm;
    let solid_angle_sr = params.emission_geometry.solid_angle_sr();

    let (counts_to_radiance_factor, dark_offset, lens_solid_angle_sr) = match &params.calibration {
        IvisInputCalibration::DirectRadiance => (1.0, 0.0, None),
        IvisInputCalibration::RawCounts {
            exposure_s,
            binning,
            f_stop,
            efficiency,
            dark_offset_counts,
            binning_mode,
        } => {
            if !exposure_s.is_finite() || *exposure_s <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "exposure_s must be finite and > 0 (got {exposure_s})"
                )));
            }
            if *binning == 0 {
                return Err(EngineError::CalibrationError("binning must be >= 1".into()));
            }
            if !f_stop.is_finite() || *f_stop <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "f_stop must be finite and > 0 (got {f_stop})"
                )));
            }
            if !efficiency.is_finite() || *efficiency <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "efficiency must be finite and > 0 (got {efficiency})"
                )));
            }
            if !dark_offset_counts.is_finite() {
                return Err(EngineError::CalibrationError(
                    "dark_offset_counts must be finite".into(),
                ));
            }
            if !params.sensor_width_cm.is_finite() || params.sensor_width_cm <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "sensor_width_cm must be finite and > 0 (got {})",
                    params.sensor_width_cm
                )));
            }
            // Optical étendue conservation: A_px_obj * Omega_obj == A_px_det * Omega_det.
            // With lateral magnification M = sensor_width_cm / fov_cm, the object-space collection
            // solid angle scales as M^2 * pi / (4 * f_stop^2), making surface radiance FOV-invariant
            // for uniform CCD counts while total integrated flux scales physically with FOV^2.
            let mag = params.sensor_width_cm / params.fov_cm;
            let omega_lens = (mag * mag) * (PI / (4.0 * f_stop * f_stop));
            let b_scale = match binning_mode {
                BinningReadoutMode::Sum => 1.0,
                BinningReadoutMode::Average => f64::from(*binning) * f64::from(*binning),
            };
            let denom = exposure_s * pixel_area_cm2 * omega_lens * efficiency;
            if !denom.is_finite() || denom <= 0.0 {
                return Err(EngineError::CalibrationError(
                    "IVIS radiometric calibration denominator collapsed".into(),
                ));
            }
            (b_scale / denom, *dark_offset_counts, Some(omega_lens))
        }
    };

    if let Some(bg) = params.manual_background_radiance {
        if !bg.is_finite() {
            return Err(EngineError::InvalidInput(
                "manual_background_radiance must be finite".into(),
            ));
        }
    }

    // Calibrate image plane to radiance (p/s/cm2/sr), preserving NaN flags so non-finite pixels
    // are safely excluded from ROI accumulation.
    let mut radiance_map = vec![f64::NAN; n];
    for (dst, &raw) in radiance_map.iter_mut().zip(image.iter()) {
        if raw.is_finite() {
            let mut val = (raw - dark_offset) * counts_to_radiance_factor;
            if params.clamp_negative_radiance && val < 0.0 {
                val = 0.0;
            }
            *dst = val;
        }
    }

    // Collect pixel values per ROI
    let mut roi_samples: Vec<Vec<f64>> = Vec::with_capacity(params.rois.len());
    let mut bg_all_samples: Vec<f64> = Vec::new();
    for spec in &params.rois {
        let mut samples = Vec::new();
        for y in 0..height {
            let row = y * width;
            for x in 0..width {
                if roi_contains_pixel(&spec.geometry, x, y) {
                    let v = radiance_map[row + x];
                    if v.is_finite() {
                        samples.push(v);
                        if spec.is_background {
                            bg_all_samples.push(v);
                        }
                    }
                }
            }
        }
        roi_samples.push(samples);
    }

    // Resolve background radiance and noise floor
    let (background_radiance, background_std_radiance, background_pixel_count) =
        if let Some(manual_bg) = params.manual_background_radiance {
            let bg_sd = mean_std_f64(&bg_all_samples)
                .map(|(_, sd)| sd)
                .unwrap_or(0.0);
            (manual_bg, bg_sd, bg_all_samples.len() as u64)
        } else if !bg_all_samples.is_empty() {
            let (bg_mean, bg_sd) = mean_std_f64(&bg_all_samples).unwrap_or((0.0, 0.0));
            (bg_mean, bg_sd, bg_all_samples.len() as u64)
        } else {
            (0.0, 0.0, 0)
        };

    // Compute per-ROI metrics
    let mut rois = Vec::with_capacity(params.rois.len());
    for (spec, samples) in params.rois.iter().zip(roi_samples.iter()) {
        let label = if spec.label.trim().is_empty() {
            spec.id.clone()
        } else {
            spec.label.clone()
        };
        let pixel_count = samples.len() as u64;
        let area_cm2 = (pixel_count as f64) * pixel_area_cm2;
        if pixel_count == 0 {
            rois.push(IvisRoiMetrics {
                id: spec.id.clone(),
                label,
                group: spec.group.clone(),
                is_background: spec.is_background,
                pixel_count: 0,
                area_cm2: 0.0,
                total_flux_p_s: 0.0,
                average_radiance: 0.0,
                max_radiance: 0.0,
                min_radiance: 0.0,
                std_radiance: 0.0,
                net_average_radiance: 0.0,
                net_total_flux_p_s: 0.0,
                sbr: 0.0,
                cnr: 0.0,
            });
            continue;
        }

        let mut sum_rad = NeumaierSum::new();
        let mut min_rad = f64::INFINITY;
        let mut max_rad = f64::NEG_INFINITY;
        for &v in samples {
            sum_rad.add(v);
            if v < min_rad {
                min_rad = v;
            }
            if v > max_rad {
                max_rad = v;
            }
        }
        let integrated_radiance_sum = sum_rad.total();
        let average_radiance = integrated_radiance_sum / (pixel_count as f64);
        let std_radiance = mean_std_f64(samples).map(|(_, sd)| sd).unwrap_or(0.0);
        let total_flux_p_s = integrated_radiance_sum * pixel_area_cm2 * solid_angle_sr;
        let net_average_radiance = average_radiance - background_radiance;
        let net_total_flux_p_s = net_average_radiance * area_cm2 * solid_angle_sr;
        let sbr = if background_radiance > 1e-18 {
            average_radiance / background_radiance
        } else {
            0.0
        };
        let cnr = if background_std_radiance > 1e-18 {
            net_average_radiance / background_std_radiance
        } else {
            0.0
        };

        rois.push(IvisRoiMetrics {
            id: spec.id.clone(),
            label,
            group: spec.group.clone(),
            is_background: spec.is_background,
            pixel_count,
            area_cm2,
            total_flux_p_s,
            average_radiance,
            max_radiance: max_rad,
            min_radiance: min_rad,
            std_radiance,
            net_average_radiance,
            net_total_flux_p_s,
            sbr,
            cnr,
        });
    }

    // Aggregate foreground ROIs by cohort group
    let mut group_order: Vec<String> = Vec::new();
    let mut grouped: BTreeMap<String, Vec<&IvisRoiMetrics>> = BTreeMap::new();
    for r in rois.iter().filter(|r| !r.is_background) {
        if let Some(ref g) = r.group {
            let key = g.trim();
            if !key.is_empty() {
                if !grouped.contains_key(key) {
                    group_order.push(key.to_string());
                }
                grouped.entry(key.to_string()).or_default().push(r);
            }
        }
    }

    let mut cohort_groups = Vec::with_capacity(group_order.len());
    for gname in &group_order {
        let members = &grouped[gname];
        let tot_vals: Vec<f64> = members.iter().map(|m| m.total_flux_p_s).collect();
        let net_vals: Vec<f64> = members.iter().map(|m| m.net_total_flux_p_s).collect();
        let rad_vals: Vec<f64> = members.iter().map(|m| m.average_radiance).collect();
        let (mean_tot, std_tot) = mean_std_f64(&tot_vals).unwrap_or((0.0, 0.0));
        let (mean_net, std_net) = mean_std_f64(&net_vals).unwrap_or((0.0, 0.0));
        let med_net = median_f64(&net_vals).unwrap_or(0.0);
        let (mean_rad, std_rad) = mean_std_f64(&rad_vals).unwrap_or((0.0, 0.0));
        cohort_groups.push(IvisCohortGroupSummary {
            group: gname.clone(),
            roi_count: members.len(),
            mean_total_flux_p_s: mean_tot,
            std_total_flux_p_s: std_tot,
            mean_net_flux_p_s: mean_net,
            std_net_flux_p_s: std_net,
            median_net_flux_p_s: med_net,
            mean_average_radiance: mean_rad,
            std_average_radiance: std_rad,
        });
    }

    // Build SigCurve-compatible cohort table (`sigcurve-handoff-v1` SigCurveTableSchema)
    let sigcurve_table = if !group_order.is_empty() {
        let max_rows = group_order
            .iter()
            .map(|g| grouped[g].len())
            .max()
            .unwrap_or(0);
        let row_titles = (0..max_rows)
            .map(|i| format!("Subject_{}", i + 1))
            .collect();
        let columns = group_order
            .iter()
            .enumerate()
            .map(|(gi, gname)| {
                let members = &grouped[gname];
                let mut vals = Vec::with_capacity(max_rows);
                for row in 0..max_rows {
                    vals.push(members.get(row).map(|m| m.net_total_flux_p_s));
                }
                SigCurveColumn {
                    id: format!("group_{gi}"),
                    name: gname.clone(),
                    values: vals,
                }
            })
            .collect();
        SigCurveTable {
            id: "ivis_cohort_net_flux".to_string(),
            title: "IVIS Cohort Net Total Photon Flux (RUO)".to_string(),
            y_title: "Net Total Flux".to_string(),
            y_units: Some("p/s".to_string()),
            kind: "column".to_string(),
            row_titles,
            columns,
        }
    } else {
        let fg: Vec<&IvisRoiMetrics> = rois.iter().filter(|r| !r.is_background).collect();
        let row_titles: Vec<String> = fg.iter().map(|r| r.label.clone()).collect();
        SigCurveTable {
            id: "ivis_roi_flux_summary".to_string(),
            title: "IVIS ROI Photon Flux & Radiance (RUO)".to_string(),
            y_title: "Photon Flux / Radiance".to_string(),
            y_units: Some("p/s".to_string()),
            kind: "column".to_string(),
            row_titles,
            columns: vec![
                SigCurveColumn {
                    id: "net_total_flux_p_s".to_string(),
                    name: "Net Total Flux (p/s)".to_string(),
                    values: fg.iter().map(|r| Some(r.net_total_flux_p_s)).collect(),
                },
                SigCurveColumn {
                    id: "total_flux_p_s".to_string(),
                    name: "Total Flux (p/s)".to_string(),
                    values: fg.iter().map(|r| Some(r.total_flux_p_s)).collect(),
                },
                SigCurveColumn {
                    id: "average_radiance".to_string(),
                    name: "Average Radiance (p/s/cm2/sr)".to_string(),
                    values: fg.iter().map(|r| Some(r.average_radiance)).collect(),
                },
                SigCurveColumn {
                    id: "max_radiance".to_string(),
                    name: "Max Radiance (p/s/cm2/sr)".to_string(),
                    values: fg.iter().map(|r| Some(r.max_radiance)).collect(),
                },
                SigCurveColumn {
                    id: "sbr".to_string(),
                    name: "SBR".to_string(),
                    values: fg.iter().map(|r| Some(r.sbr)).collect(),
                },
            ],
        }
    };

    let mut report = IvisFluxReport {
        ruo_notice: RUO_NOTICE.to_string(),
        width,
        height,
        fov_cm: params.fov_cm,
        fov_height_cm,
        pixel_size_x_cm,
        pixel_size_y_cm,
        pixel_area_cm2,
        solid_angle_sr,
        counts_to_radiance_factor,
        lens_solid_angle_sr,
        background_radiance,
        background_std_radiance,
        background_pixel_count,
        rois,
        cohort_groups,
        sigcurve_table,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_ivis_report(&report);
    Ok(report)
}

// ===========================================================================
// 2. Micro-CT 3D Bone Morphometry (Bouxsein 2010 & Hildebrand-Rüegsegger 1997)
// ===========================================================================

/// Reference hydroxyapatite (HA) calibration phantom point mapping CT HU -> `mg HA/cm3`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct BmdPhantomPoint {
    pub hu: f64,
    pub density_mg_ha_cm3: f64,
}

/// Configuration for Micro-CT 3D bone morphometry (`analyze_micro_ct_bone`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroCtBoneParams {
    /// Physical voxel size `[dx_um, dy_um, dz_um]` in µm (default `[10.0, 10.0, 10.0]`).
    #[serde(default = "default_micro_ct_voxel_um")]
    pub voxel_size_um: [f64; 3],
    /// Auto-threshold method applied inside VOI when `manual_hu_threshold` is `None` (default `Otsu`).
    #[serde(default = "default_otsu")]
    pub threshold_method: ThresholdMethod,
    /// Optional explicit HU bone threshold (`hu >= threshold` is segmented as bone).
    #[serde(default)]
    pub manual_hu_threshold: Option<f64>,
    /// Exclude artificial VOI box/cylinder boundary faces from Bone Surface (`BS`) calculation
    /// (default `true`, per Bouxsein et al. 2010 trabecular VOI convention).
    #[serde(default = "default_true")]
    pub exclude_voi_boundary_from_surface: bool,
    /// Dual- or multi-rod hydroxyapatite calibration phantom points (`>= 2` points enables
    /// linear HU -> `mg HA/cm3` BMD & TMD calibration; empty disables BMD calibration).
    #[serde(default)]
    pub bmd_phantom_points: Vec<BmdPhantomPoint>,
}

fn default_micro_ct_voxel_um() -> [f64; 3] {
    [10.0, 10.0, 10.0]
}
fn default_otsu() -> ThresholdMethod {
    ThresholdMethod::Otsu
}
fn default_true() -> bool {
    true
}

impl Default for MicroCtBoneParams {
    fn default() -> Self {
        Self {
            voxel_size_um: default_micro_ct_voxel_um(),
            threshold_method: ThresholdMethod::Otsu,
            manual_hu_threshold: None,
            exclude_voi_boundary_from_surface: true,
            bmd_phantom_points: Vec::new(),
        }
    }
}

/// Complete Micro-CT 3D bone morphometry report (**RUO**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroCtBoneReport {
    /// Permanent Research Use Only notice.
    pub ruo_notice: String,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub voxel_size_um: [f64; 3],
    pub threshold_used_hu: f64,
    pub tv_voxel_count: u64,
    pub bv_voxel_count: u64,
    pub marrow_voxel_count: u64,
    /// Total Volume of Interest (TV) in $\text{mm}^3$.
    pub tv_mm3: f64,
    /// Bone Volume (BV) in $\text{mm}^3$.
    pub bv_mm3: f64,
    /// Bone Volume Fraction (`BV/TV`) in percent (`0..=100`).
    pub bv_tv_pct: f64,
    /// Bone Surface (BS) in $\text{mm}^2$ via exact 13-direction anisotropic Cauchy–Crofton.
    pub bs_mm2: f64,
    /// Specific Bone Surface (`BS/BV`) in $\text{mm}^{-1}$.
    pub bs_bv_per_mm: f64,
    /// Bone Surface Density (`BS/TV`) in $\text{mm}^{-1}$.
    pub bs_tv_per_mm: f64,
    /// Model-independent 3D Trabecular Thickness (`Tb.Th`) mean in $\mu\text{m}$ (maximal inscribed sphere-fit).
    pub tb_th_um: f64,
    /// Standard deviation of local trabecular thickness (`Tb.Th.SD`) in $\mu\text{m}$.
    pub tb_th_sd_um: f64,
    /// Model-independent 3D Trabecular Separation (`Tb.Sp`) mean in $\mu\text{m}$ (inverse-mask sphere-fit).
    pub tb_sp_um: f64,
    /// Standard deviation of local trabecular separation (`Tb.Sp.SD`) in $\mu\text{m}$.
    pub tb_sp_sd_um: f64,
    /// Direct 3D Trabecular Number (`Tb.N = 1000 / (Tb.Th + Tb.Sp)`) in $\text{mm}^{-1}$.
    pub tb_n_per_mm: f64,
    /// Mean HU across entire VOI (TV).
    pub mean_hu_voi: f64,
    /// Mean HU across segmented bone voxels (BV).
    pub mean_hu_bone: f64,
    /// Volumetric Bone Mineral Density (`BMD`, over entire TV) in $\text{mg HA/cm}^3$ if calibrated.
    pub bmd_mg_ha_cm3: Option<f64>,
    /// Tissue Mineral Density (`TMD`, over segmented BV only) in $\text{mg HA/cm}^3$ if calibrated.
    pub tmd_mg_ha_cm3: Option<f64>,
    /// Linear HU -> BMD calibration slope (`(mg HA/cm3) / HU`).
    pub bmd_calibration_slope: Option<f64>,
    /// Linear HU -> BMD calibration intercept (`mg HA/cm3`).
    pub bmd_calibration_intercept: Option<f64>,
    /// Goodness of linear phantom calibration ($R^2$, `1.0` for exact 2-point dual phantom).
    pub bmd_calibration_r2: Option<f64>,
    pub report_sha256: String,
}

const NEIGHBORS_26: [(isize, isize, isize); 26] = [
    (-1, -1, -1),
    (0, -1, -1),
    (1, -1, -1),
    (-1, 0, -1),
    (0, 0, -1),
    (1, 0, -1),
    (-1, 1, -1),
    (0, 1, -1),
    (1, 1, -1),
    (-1, -1, 0),
    (0, -1, 0),
    (1, -1, 0),
    (-1, 0, 0),
    (1, 0, 0),
    (-1, 1, 0),
    (0, 1, 0),
    (1, 1, 0),
    (-1, -1, 1),
    (0, -1, 1),
    (1, -1, 1),
    (-1, 0, 1),
    (0, 0, 1),
    (1, 0, 1),
    (-1, 1, 1),
    (0, 1, 1),
    (1, 1, 1),
];

/// Hildebrand & Rüegsegger (1997) exact model-independent 3D local thickness via anisotropic 3D EDT,
/// exact triangle-inequality distance-ridge pruning, and descending maximal inscribed sphere-fit.
///
/// - `target_mask`: voxels whose local thickness is measured (`voi && bone` for Tb.Th;
///   `voi && !bone` for Tb.Sp).
/// - `edt_fg_mask`: mask passed to `euclidean_distance_transform_3d` where `false` voxels are
///   the exact zero-distance interface seeds (marrow-in-VOI for Tb.Th; bone-in-VOI for Tb.Sp),
///   preventing artificial thinning at the outer VOI cut boundary.
///
/// Returns `(mean_thickness_um, sd_thickness_um)`.
fn local_thickness_3d_sphere_fit(
    target_mask: &[bool],
    edt_fg_mask: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
) -> EngineResult<(f64, f64)> {
    let n = width * height * depth;
    let target_count = target_mask.iter().filter(|&&m| m).count();
    if target_count == 0 {
        return Ok((0.0, 0.0));
    }
    if !edt_fg_mask.iter().any(|&m| !m) {
        // Structure fills 100% of VOI with zero interface seeds
        return Ok((0.0, 0.0));
    }

    let edt = euclidean_distance_transform_3d(edt_fg_mask, width, height, depth, voxel_size_um)?;

    let [dx, dy, dz] = voxel_size_um;
    let slice_stride = width * height;
    let wi = width as isize;
    let hi = height as isize;
    let di = depth as isize;

    // Precompute exact physical Euclidean step distances for all 26 neighbors
    let mut step_dist = [0.0_f64; 26];
    for (k, &(ox, oy, oz)) in NEIGHBORS_26.iter().enumerate() {
        let sx = (ox as f64) * dx;
        let sy = (oy as f64) * dy;
        let sz = (oz as f64) * dz;
        step_dist[k] = det_sqrt(sx * sx + sy * sy + sz * sz);
    }

    // Compute bilateral symmetric peak drop along each axis so odd-width structures do NOT
    // suffer a +1 voxel bias (`2*(k+1) - 1 = 2k+1`), while open volume borders (where one side
    // has 0 drop) keep their mirror-symmetric thickness and curved cylinders/spheres preserve
    // sub-1% analytical accuracy.
    let mut r_phys_center = vec![0.0_f64; n];
    for z in 0..depth {
        let zb = z * slice_stride;
        for y in 0..height {
            let yb = zb + y * width;
            for x in 0..width {
                let idx = yb + x;
                if !target_mask[idx] {
                    continue;
                }
                let d0 = edt[idx];
                if d0 <= 0.0 {
                    continue;
                }
                let bilat_x = if x > 0 && x + 1 < width {
                    (d0 - edt[idx - 1]).min(d0 - edt[idx + 1]).max(0.0)
                } else {
                    0.0
                };
                let bilat_y = if y > 0 && y + 1 < height {
                    (d0 - edt[idx - width]).min(d0 - edt[idx + width]).max(0.0)
                } else {
                    0.0
                };
                let bilat_z = if z > 0 && z + 1 < depth {
                    (d0 - edt[idx - slice_stride])
                        .min(d0 - edt[idx + slice_stride])
                        .max(0.0)
                } else {
                    0.0
                };
                // Subtract 0.5 voxel along any axis where opposite boundaries sit at exact
                // integer lattice distance `d0 - d_axis` (removes the +1 voxel bias on odd-width
                // slabs/struts without introducing negative bias on curved cylinders/spheres).
                let mut odd_half_corr = 0.0_f64;
                if (bilat_x - dx).abs() <= 1e-6 * dx {
                    odd_half_corr = odd_half_corr.max(0.5 * dx);
                }
                if (bilat_y - dy).abs() <= 1e-6 * dy {
                    odd_half_corr = odd_half_corr.max(0.5 * dy);
                }
                if (bilat_z - dz).abs() <= 1e-6 * dz {
                    odd_half_corr = odd_half_corr.max(0.5 * dz);
                }
                r_phys_center[idx] = (d0 - odd_half_corr).max(0.5 * dx.min(dy).min(dz));
            }
        }
    }

    // Extract maximal inscribed spheres `(cx, cy, cz, r_phys, r_cover)` centered at BOTH:
    // (1) voxel centers (exact for odd-width slabs/rods: W=1,3,5,7 -> 2*r_phys = 1,3,5,7 voxels,
    //     stamped over the discrete open EDT ball `||q - c|| < r_cover = edt[idx]`), and
    // (2) half-voxel face plateau midpoints between twin equal-EDT ridge voxels facing opposite
    //     boundaries (exact for even-width slabs: W=2,4,6,8 -> 2*r_phys = 2,4,6,8 voxels).
    let mut spheres: Vec<(f64, f64, f64, f64, f64)> = Vec::new();
    let mut max_r = vec![0.0_f64; n];

    for z in 0..depth {
        let zb = z * slice_stride;
        for y in 0..height {
            let yb = zb + y * width;
            for x in 0..width {
                let idx = yb + x;
                if !target_mask[idx] {
                    continue;
                }
                let d0 = edt[idx];
                let r_p = r_phys_center[idx];
                max_r[idx] = r_p;
                if d0 <= 0.0 {
                    continue;
                }
                let mut dominated = false;
                for (k, &(ox, oy, oz)) in NEIGHBORS_26.iter().enumerate() {
                    let nx = x as isize + ox;
                    let ny = y as isize + oy;
                    let nz = z as isize + oz;
                    if nx < 0 || ny < 0 || nz < 0 || nx >= wi || ny >= hi || nz >= di {
                        continue;
                    }
                    let nidx = (nz as usize) * slice_stride + (ny as usize) * width + (nx as usize);
                    if target_mask[nidx] && edt[nidx] + 1e-11 >= d0 + step_dist[k] {
                        dominated = true;
                        break;
                    }
                }
                if !dominated {
                    spheres.push((x as f64, y as f64, z as f64, r_p, d0));
                }

                // Check face-adjacent twin plateau along +X, +Y, +Z for even-width ridges
                if x + 1 < width && target_mask[idx + 1] && (edt[idx + 1] - d0).abs() <= 1e-9 {
                    let left_lower = x == 0 || edt[idx - 1] < d0 - 1e-9;
                    let right_lower = x + 2 >= width || edt[idx + 2] < d0 - 1e-9;
                    if left_lower && right_lower {
                        spheres.push((x as f64 + 0.5, y as f64, z as f64, d0, d0 + 0.5 * dx));
                    }
                }
                if y + 1 < height
                    && target_mask[idx + width]
                    && (edt[idx + width] - d0).abs() <= 1e-9
                {
                    let left_lower = y == 0 || edt[idx - width] < d0 - 1e-9;
                    let right_lower = y + 2 >= height || edt[idx + 2 * width] < d0 - 1e-9;
                    if left_lower && right_lower {
                        spheres.push((x as f64, y as f64 + 0.5, z as f64, d0, d0 + 0.5 * dy));
                    }
                }
                if z + 1 < depth
                    && target_mask[idx + slice_stride]
                    && (edt[idx + slice_stride] - d0).abs() <= 1e-9
                {
                    let left_lower = z == 0 || edt[idx - slice_stride] < d0 - 1e-9;
                    let right_lower = z + 2 >= depth || edt[idx + 2 * slice_stride] < d0 - 1e-9;
                    if left_lower && right_lower {
                        spheres.push((x as f64, y as f64, z as f64 + 0.5, d0, d0 + 0.5 * dz));
                    }
                }
            }
        }
    }

    // Sort sphere centers descending by physical radius (canonical deterministic tie-break)
    spheres.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| a.2.total_cmp(&b.2))
            .then_with(|| a.1.total_cmp(&b.1))
            .then_with(|| a.0.total_cmp(&b.0))
    });

    // Stamp open maximal inscribed spheres B(c, r_cover) assigning physical radius `r_phys`
    let inv_dx = 1.0 / dx;
    let inv_dy = 1.0 / dy;
    let inv_dz = 1.0 / dz;
    for &(cx, cy, cz, r_phys, r_cover) in &spheres {
        let r2 = r_cover * r_cover;
        let r2_strict = r2 - 1e-11 * r2.max(1.0);

        let rx = (r_cover - 1e-12).max(0.0) * inv_dx;
        let ry = (r_cover - 1e-12).max(0.0) * inv_dy;
        let rz = (r_cover - 1e-12).max(0.0) * inv_dz;

        let z0 = (det_floor(cz - rz) as isize).max(0) as usize;
        let z1 = (det_floor(cz + rz) as isize).min(di - 1) as usize;
        let y0 = (det_floor(cy - ry) as isize).max(0) as usize;
        let y1 = (det_floor(cy + ry) as isize).min(hi - 1) as usize;
        let x0 = (det_floor(cx - rx) as isize).max(0) as usize;
        let x1 = (det_floor(cx + rx) as isize).min(wi - 1) as usize;

        for qz in z0..=z1 {
            let dz_p = ((qz as f64) - cz) * dz;
            let dz2 = dz_p * dz_p;
            if dz2 >= r2_strict {
                continue;
            }
            let zb = qz * slice_stride;
            for qy in y0..=y1 {
                let dy_p = ((qy as f64) - cy) * dy;
                let dyz2 = dz2 + dy_p * dy_p;
                if dyz2 >= r2_strict {
                    continue;
                }
                let yb = zb + qy * width;
                for qx in x0..=x1 {
                    let qidx = yb + qx;
                    if !target_mask[qidx] || max_r[qidx] >= r_phys {
                        continue;
                    }
                    let dx_p = ((qx as f64) - cx) * dx;
                    if dyz2 + dx_p * dx_p < r2_strict {
                        max_r[qidx] = r_phys;
                    }
                }
            }
        }
    }

    // Volume-weighted mean & sample SD of local thickness = 2 * max_r
    let mut sum_t = NeumaierSum::new();
    for i in 0..n {
        if target_mask[i] {
            sum_t.add(2.0 * max_r[i]);
        }
    }
    let mean_t = sum_t.total() / (target_count as f64);
    if target_count <= 1 {
        return Ok((mean_t, 0.0));
    }
    let mut sum_sq = NeumaierSum::new();
    for i in 0..n {
        if target_mask[i] {
            let d = 2.0 * max_r[i] - mean_t;
            sum_sq.add(d * d);
        }
    }
    let sd_t = det_sqrt((sum_sq.total() / ((target_count - 1) as f64)).max(0.0));
    Ok((mean_t, sd_t))
}

/// Fit linear HU -> BMD (`mg HA/cm3`) calibration from 2 or more HA calibration phantom points.
fn fit_bmd_phantom_linear(points: &[BmdPhantomPoint]) -> EngineResult<(f64, f64, f64)> {
    if points.len() < 2 {
        return Err(EngineError::CalibrationError(
            "BMD phantom calibration requires at least 2 distinct HU reference points".into(),
        ));
    }
    for p in points {
        if !p.hu.is_finite() || !p.density_mg_ha_cm3.is_finite() {
            return Err(EngineError::CalibrationError(
                "BMD phantom points must have finite HU and density values".into(),
            ));
        }
    }

    if points.len() == 2 {
        let d_hu = points[1].hu - points[0].hu;
        if det_fabs(d_hu) <= 1e-12 {
            return Err(EngineError::CalibrationError(
                "dual-phantom HU calibration points must have distinct HU values".into(),
            ));
        }
        let slope = (points[1].density_mg_ha_cm3 - points[0].density_mg_ha_cm3) / d_hu;
        let intercept = points[0].density_mg_ha_cm3 - slope * points[0].hu;
        return Ok((slope, intercept, 1.0));
    }

    let m = points.len() as f64;
    let mut sum_x = NeumaierSum::new();
    let mut sum_y = NeumaierSum::new();
    for p in points {
        sum_x.add(p.hu);
        sum_y.add(p.density_mg_ha_cm3);
    }
    let mean_x = sum_x.total() / m;
    let mean_y = sum_y.total() / m;

    let mut sxx = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    for p in points {
        let dx = p.hu - mean_x;
        let dy = p.density_mg_ha_cm3 - mean_y;
        sxx.add(dx * dx);
        sxy.add(dx * dy);
        syy.add(dy * dy);
    }
    let sxx_v = sxx.total();
    if sxx_v <= 1e-18 {
        return Err(EngineError::CalibrationError(
            "BMD phantom calibration points have zero HU variance".into(),
        ));
    }
    let slope = sxy.total() / sxx_v;
    let intercept = mean_y - slope * mean_x;
    let syy_v = syy.total();
    let r2 = if syy_v > 1e-18 {
        let mut rss = NeumaierSum::new();
        for p in points {
            let r = p.density_mg_ha_cm3 - (slope * p.hu + intercept);
            rss.add(r * r);
        }
        (1.0 - rss.total() / syy_v).clamp(0.0, 1.0)
    } else {
        1.0
    };
    Ok((slope, intercept, r2))
}

fn hash_micro_ct_report(rep: &MicroCtBoneReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_str(&rep.ruo_notice);
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_usize(rep.depth);
    for &d in &rep.voxel_size_um {
        h.push_f64(d);
    }
    h.push_f64(rep.threshold_used_hu);
    h.push_u64(rep.tv_voxel_count);
    h.push_u64(rep.bv_voxel_count);
    h.push_f64(rep.bv_tv_pct);
    h.push_f64(rep.bs_mm2);
    h.push_f64(rep.bs_bv_per_mm);
    h.push_f64(rep.tb_th_um);
    h.push_f64(rep.tb_sp_um);
    h.push_f64(rep.tb_n_per_mm);
    h.push_opt_f64(rep.bmd_mg_ha_cm3);
    h.push_opt_f64(rep.tmd_mg_ha_cm3);
    h.finish()
}

/// Run 3D Micro-CT bone morphometry on a `(Z, Y, X)` volume with optional VOI mask:
/// `BV/TV (%)`, `BS/BV (mm^-1)` (13-direction Crofton), `Tb.Th (um)` & `Tb.Sp (um)`
/// (Hildebrand–Rüegsegger 3D maximal inscribed sphere-fit), `Tb.N (mm^-1)`, and
/// dual-phantom linear `BMD / TMD (mg HA/cm3)` calibration.
pub fn analyze_micro_ct_bone(
    volume_hu: &[f64],
    voi_mask: Option<&[bool]>,
    width: usize,
    height: usize,
    depth: usize,
    params: &MicroCtBoneParams,
) -> EngineResult<MicroCtBoneReport> {
    let n = validate_3d_dims(width, height, depth, volume_hu.len())?;
    validate_positive_spacing(params.voxel_size_um, "voxel_size_um")?;

    if let Some(voi) = voi_mask {
        if voi.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: n.to_string(),
                actual: voi.len().to_string(),
            });
        }
    }
    if let Some(t) = params.manual_hu_threshold {
        if !t.is_finite() {
            return Err(EngineError::InvalidInput(
                "manual_hu_threshold must be finite".into(),
            ));
        }
    }

    let bmd_cal = if params.bmd_phantom_points.is_empty() {
        None
    } else {
        Some(fit_bmd_phantom_linear(&params.bmd_phantom_points)?)
    };

    // Resolve VOI voxels & collect finite HU values inside VOI
    let mut voi_resolved = vec![true; n];
    if let Some(voi) = voi_mask {
        voi_resolved.copy_from_slice(voi);
    }

    // Strictly exclude non-finite (NaN/Inf) voxels from TV, BV, and marrow tissue sums.
    let mut tv_voxel_count: u64 = 0;
    let mut voi_finite_vals: Vec<f64> = Vec::new();
    let mut sum_hu_voi = NeumaierSum::new();
    for i in 0..n {
        if voi_resolved[i] {
            let v = volume_hu[i];
            if v.is_finite() {
                tv_voxel_count += 1;
                voi_finite_vals.push(v);
                sum_hu_voi.add(v);
            }
        }
    }

    let [dx, dy, dz] = params.voxel_size_um;
    let vox_vol_mm3 = dx * dy * dz * 1e-9;
    let tv_mm3 = (tv_voxel_count as f64) * vox_vol_mm3;
    let mean_hu_voi = if !voi_finite_vals.is_empty() {
        sum_hu_voi.total() / (voi_finite_vals.len() as f64)
    } else {
        0.0
    };

    let (bmd_mg_ha_cm3, bmd_calibration_slope, bmd_calibration_intercept, bmd_calibration_r2) =
        match bmd_cal {
            Some((slope, intercept, r2)) => {
                let bmd = if !voi_finite_vals.is_empty() {
                    slope * mean_hu_voi + intercept
                } else {
                    0.0
                };
                (Some(bmd), Some(slope), Some(intercept), Some(r2))
            }
            None => (None, None, None, None),
        };

    // Empty VOI or all-NaN VOI returns safe zero report
    if tv_voxel_count == 0 || voi_finite_vals.is_empty() {
        let mut rep = MicroCtBoneReport {
            ruo_notice: RUO_NOTICE.to_string(),
            width,
            height,
            depth,
            voxel_size_um: params.voxel_size_um,
            threshold_used_hu: params.manual_hu_threshold.unwrap_or(0.0),
            tv_voxel_count,
            bv_voxel_count: 0,
            marrow_voxel_count: tv_voxel_count,
            tv_mm3,
            bv_mm3: 0.0,
            bv_tv_pct: 0.0,
            bs_mm2: 0.0,
            bs_bv_per_mm: 0.0,
            bs_tv_per_mm: 0.0,
            tb_th_um: 0.0,
            tb_th_sd_um: 0.0,
            tb_sp_um: 0.0,
            tb_sp_sd_um: 0.0,
            tb_n_per_mm: 0.0,
            mean_hu_voi,
            mean_hu_bone: 0.0,
            bmd_mg_ha_cm3,
            tmd_mg_ha_cm3: bmd_cal.map(|_| 0.0),
            bmd_calibration_slope,
            bmd_calibration_intercept,
            bmd_calibration_r2,
            report_sha256: String::new(),
        };
        rep.report_sha256 = hash_micro_ct_report(&rep);
        return Ok(rep);
    }

    // Threshold segmentation inside VOI
    let (threshold_used_hu, inclusive_threshold) = match params.manual_hu_threshold {
        Some(t) => (t, true),
        None => match auto_threshold(&voi_finite_vals, params.threshold_method) {
            Ok(t) => (t, false),
            Err(EngineError::EmptyData(_)) => {
                // Constant-intensity VOI -> safely return 0 bone
                let mut rep = MicroCtBoneReport {
                    ruo_notice: RUO_NOTICE.to_string(),
                    width,
                    height,
                    depth,
                    voxel_size_um: params.voxel_size_um,
                    threshold_used_hu: mean_hu_voi,
                    tv_voxel_count,
                    bv_voxel_count: 0,
                    marrow_voxel_count: tv_voxel_count,
                    tv_mm3,
                    bv_mm3: 0.0,
                    bv_tv_pct: 0.0,
                    bs_mm2: 0.0,
                    bs_bv_per_mm: 0.0,
                    bs_tv_per_mm: 0.0,
                    tb_th_um: 0.0,
                    tb_th_sd_um: 0.0,
                    tb_sp_um: 0.0,
                    tb_sp_sd_um: 0.0,
                    tb_n_per_mm: 0.0,
                    mean_hu_voi,
                    mean_hu_bone: 0.0,
                    bmd_mg_ha_cm3,
                    tmd_mg_ha_cm3: bmd_cal.map(|_| 0.0),
                    bmd_calibration_slope,
                    bmd_calibration_intercept,
                    bmd_calibration_r2,
                    report_sha256: String::new(),
                };
                rep.report_sha256 = hash_micro_ct_report(&rep);
                return Ok(rep);
            }
            Err(e) => return Err(e),
        },
    };

    let mut bone_in_voi = vec![false; n];
    let mut bone_full = vec![false; n];
    let mut finite_full = vec![false; n];
    let mut marrow_in_voi = vec![false; n];
    let mut bv_voxel_count: u64 = 0;
    let mut marrow_voxel_count: u64 = 0;
    let mut sum_hu_bone = NeumaierSum::new();

    for i in 0..n {
        let v = volume_hu[i];
        let is_fin = v.is_finite();
        finite_full[i] = is_fin;
        let is_bone = is_fin
            && if inclusive_threshold {
                v >= threshold_used_hu
            } else {
                v > threshold_used_hu
            };
        bone_full[i] = is_bone;
        if !voi_resolved[i] || !is_fin {
            continue;
        }
        if is_bone {
            bone_in_voi[i] = true;
            bv_voxel_count += 1;
            sum_hu_bone.add(v);
        } else {
            marrow_in_voi[i] = true;
            marrow_voxel_count += 1;
        }
    }

    let bv_mm3 = (bv_voxel_count as f64) * vox_vol_mm3;
    let bv_tv_pct = 100.0 * (bv_voxel_count as f64) / (tv_voxel_count as f64);
    let mean_hu_bone = if bv_voxel_count > 0 {
        sum_hu_bone.total() / (bv_voxel_count as f64)
    } else {
        0.0
    };
    let tmd_mg_ha_cm3 = bmd_cal.map(|(slope, intercept, _)| {
        if bv_voxel_count > 0 {
            slope * mean_hu_bone + intercept
        } else {
            0.0
        }
    });

    // Exact 13-direction anisotropic Crofton bone surface area
    let bs_um2 = if bv_voxel_count > 0 {
        crofton_surface_area_3d(
            &bone_in_voi,
            Some(&bone_full),
            Some(&finite_full),
            params.exclude_voi_boundary_from_surface,
            width,
            height,
            depth,
            params.voxel_size_um,
        )?
    } else {
        0.0
    };
    let bs_mm2 = bs_um2 * 1e-6;
    let bs_bv_per_mm = if bv_mm3 > 1e-18 { bs_mm2 / bv_mm3 } else { 0.0 };
    let bs_tv_per_mm = if tv_mm3 > 1e-18 { bs_mm2 / tv_mm3 } else { 0.0 };

    // Exact model-independent 3D maximal inscribed sphere-fit for Tb.Th & Tb.Sp
    // Interface seeds for Tb.Th are marrow-in-VOI (`!marrow_in_voi`);
    // Interface seeds for Tb.Sp are bone-in-VOI (`!bone_in_voi`).
    let edt_fg_bone: Vec<bool> = marrow_in_voi.iter().map(|&m| !m).collect();
    let edt_fg_marrow: Vec<bool> = bone_in_voi.iter().map(|&b| !b).collect();

    let (tb_th_um, tb_th_sd_um) = local_thickness_3d_sphere_fit(
        &bone_in_voi,
        &edt_fg_bone,
        width,
        height,
        depth,
        params.voxel_size_um,
    )?;
    let (tb_sp_um, tb_sp_sd_um) = local_thickness_3d_sphere_fit(
        &marrow_in_voi,
        &edt_fg_marrow,
        width,
        height,
        depth,
        params.voxel_size_um,
    )?;

    let tb_n_per_mm = if tb_th_um + tb_sp_um > 1e-12 && bv_voxel_count > 0 {
        1000.0 / (tb_th_um + tb_sp_um)
    } else {
        0.0
    };

    let mut report = MicroCtBoneReport {
        ruo_notice: RUO_NOTICE.to_string(),
        width,
        height,
        depth,
        voxel_size_um: params.voxel_size_um,
        threshold_used_hu,
        tv_voxel_count,
        bv_voxel_count,
        marrow_voxel_count,
        tv_mm3,
        bv_mm3,
        bv_tv_pct,
        bs_mm2,
        bs_bv_per_mm,
        bs_tv_per_mm,
        tb_th_um,
        tb_th_sd_um,
        tb_sp_um,
        tb_sp_sd_um,
        tb_n_per_mm,
        mean_hu_voi,
        mean_hu_bone,
        bmd_mg_ha_cm3,
        tmd_mg_ha_cm3,
        bmd_calibration_slope,
        bmd_calibration_intercept,
        bmd_calibration_r2,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_micro_ct_report(&report);
    Ok(report)
}

// ===========================================================================
// 3. 3D DICOM / NIfTI Tumor Volume & RECIST 3D Quantification
// ===========================================================================

/// Configuration for 3D tumor VOI quantification (`analyze_3d_tumor_volume`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TumorVolume3dParams {
    /// Physical voxel spacing `[dx_mm, dy_mm, dz_mm]` in mm (default `[1.0, 1.0, 1.0]`).
    #[serde(default = "default_tumor_voxel_mm")]
    pub voxel_size_mm: [f64; 3],
    /// Optional explicit necrosis intensity/HU cutoff: tumor voxels with `value < necrosis_threshold`
    /// are classified as necrotic core (e.g., `< 30.0 HU` on contrast-enhanced CT).
    #[serde(default)]
    pub necrosis_threshold: Option<f64>,
    /// Optional relative necrosis cutoff in `(0, 1)` used only when `necrosis_threshold` is `None`:
    /// voxels with `value < frac * p90_intensity` (when `p90 > 0`) are counted as necrotic.
    #[serde(default)]
    pub relative_necrosis_fraction: Option<f64>,
}

fn default_tumor_voxel_mm() -> [f64; 3] {
    [1.0, 1.0, 1.0]
}

impl Default for TumorVolume3dParams {
    fn default() -> Self {
        Self {
            voxel_size_mm: default_tumor_voxel_mm(),
            necrosis_threshold: None,
            relative_necrosis_fraction: None,
        }
    }
}

/// Complete 3D DICOM / NIfTI tumor VOI quantification report (**RUO**).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TumorVolume3dReport {
    /// Permanent Research Use Only notice.
    pub ruo_notice: String,
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub voxel_size_mm: [f64; 3],
    pub voxel_count: u64,
    /// Calibrated 3D tumor volume in $\text{mm}^3$.
    pub volume_mm3: f64,
    /// Calibrated 13-direction Crofton surface area in $\text{mm}^2$.
    pub surface_area_mm2: f64,
    /// Wadell sphericity $\Psi = \pi^{1/3} (6 V)^{2/3} / A$ (`1.0` for an ideal sphere).
    pub sphericity: f64,
    /// Volume-equivalent spherical diameter $(6 V / \pi)^{1/3}$ in mm.
    pub equiv_diameter_mm: f64,
    /// Exact 3D RECIST longest diameter (maximum pairwise Euclidean distance in mm across VOI).
    pub recist_3d_longest_diameter_mm: f64,
    /// Physical `[x_mm, y_mm, z_mm]` endpoints of the 3D longest diameter.
    pub recist_3d_endpoints_mm: [[f64; 3]; 2],
    /// Maximum in-plane axial (XY) 2D RECIST 1.1 longest diameter across Z slices in mm.
    pub recist_axial_longest_diameter_mm: f64,
    /// Z slice index where the maximum axial RECIST diameter occurs.
    pub recist_axial_slice_z: usize,
    /// Physical centroid `[x_mm, y_mm, z_mm]`.
    pub centroid_mm: [f64; 3],
    /// Voxel bounding box `[min_x, min_y, min_z, size_x, size_y, size_z]`.
    pub bbox_vox: [usize; 6],
    /// Inertia-equivalent ellipsoid principal diameters `[d1, d2, d3]` in mm (`d1 >= d2 >= d3`).
    pub principal_diameters_mm: [f64; 3],
    pub mean_intensity: f64,
    pub median_intensity: f64,
    pub std_intensity: f64,
    pub min_intensity: f64,
    pub max_intensity: f64,
    pub p10_intensity: f64,
    pub p90_intensity: f64,
    pub necrosis_threshold_used: Option<f64>,
    pub necrosis_voxel_count: u64,
    pub necrosis_volume_mm3: f64,
    /// Fraction of tumor volume classified as necrotic core (`0.0..=1.0`).
    pub necrosis_core_fraction: f64,
    pub report_sha256: String,
}

#[inline]
fn dist2_3d(a: [f64; 3], b: [f64; 3]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    dx * dx + dy * dy + dz * dz
}

/// Exact deterministic 3D diameter (maximum pairwise Euclidean distance) of a boundary point cloud
/// using spherical support-direction warm start + exact triangle-inequality radius pruning.
fn exact_diameter_3d(points: &[[f64; 3]], centroid: [f64; 3]) -> (f64, [[f64; 3]; 2]) {
    if points.is_empty() {
        return (0.0, [[0.0; 3]; 2]);
    }
    if points.len() == 1 {
        return (0.0, [points[0], points[0]]);
    }

    // 1. Radii from centroid
    let radii: Vec<(usize, f64)> = points
        .iter()
        .enumerate()
        .map(|(i, &p)| (i, det_sqrt(dist2_3d(p, centroid))))
        .collect();
    let r_max = radii.iter().map(|&(_, r)| r).fold(0.0_f64, f64::max);

    // 2. Deterministic support extreme points along the 13 Crofton directions + double sweep
    let mut extreme_indices: Vec<usize> = Vec::with_capacity(32);
    for &(ax, ay, az) in &CROFTON_DIRS_13 {
        let ux = ax as f64;
        let uy = ay as f64;
        let uz = az as f64;
        let mut min_i = 0usize;
        let mut max_i = 0usize;
        let mut min_dot = f64::INFINITY;
        let mut max_dot = f64::NEG_INFINITY;
        for (i, &p) in points.iter().enumerate() {
            let d = p[0] * ux + p[1] * uy + p[2] * uz;
            if d < min_dot {
                min_dot = d;
                min_i = i;
            }
            if d > max_dot {
                max_dot = d;
                max_i = i;
            }
        }
        extreme_indices.push(min_i);
        extreme_indices.push(max_i);
    }
    extreme_indices.sort_unstable();
    extreme_indices.dedup();

    let mut best_d2 = -1.0_f64;
    let mut best_pair = [points[0], points[0]];

    // Pairwise among extreme set + sweep from extremes against all points
    for &ei in &extreme_indices {
        let pe = points[ei];
        for &p in points {
            let d2 = dist2_3d(pe, p);
            if d2 > best_d2 {
                best_d2 = d2;
                best_pair = [pe, p];
            }
        }
    }

    // One more farthest-point sweep from both endpoints of current best pair
    for seed in [best_pair[0], best_pair[1]] {
        for &p in points {
            let d2 = dist2_3d(seed, p);
            if d2 > best_d2 {
                best_d2 = d2;
                best_pair = [seed, p];
            }
        }
    }

    // Refine using the midpoint circumsphere of best_pair (tight on asymmetric shapes like hemispheres)
    let mut mid = [
        0.5 * (best_pair[0][0] + best_pair[1][0]),
        0.5 * (best_pair[0][1] + best_pair[1][1]),
        0.5 * (best_pair[0][2] + best_pair[1][2]),
    ];
    let mut farthest_from_mid = 0usize;
    let mut farthest_mid_d2 = -1.0_f64;
    for (i, &p) in points.iter().enumerate() {
        let d2 = dist2_3d(p, mid);
        if d2 > farthest_mid_d2 {
            farthest_mid_d2 = d2;
            farthest_from_mid = i;
        }
    }
    let seed_mid = points[farthest_from_mid];
    let mut improved = false;
    for &p in points {
        let d2 = dist2_3d(seed_mid, p);
        if d2 > best_d2 {
            best_d2 = d2;
            best_pair = [seed_mid, p];
            improved = true;
        }
    }
    if improved {
        for seed in [best_pair[0], best_pair[1]] {
            for &p in points {
                let d2 = dist2_3d(seed, p);
                if d2 > best_d2 {
                    best_d2 = d2;
                    best_pair = [seed, p];
                }
            }
        }
        mid = [
            0.5 * (best_pair[0][0] + best_pair[1][0]),
            0.5 * (best_pair[0][1] + best_pair[1][1]),
            0.5 * (best_pair[0][2] + best_pair[1][2]),
        ];
    }

    let mut best_d = det_sqrt(best_d2.max(0.0));

    // 3. Exact dual-center triangle-inequality pruning (centroid AND best_pair midpoint):
    //    any point q with r_centroid(q) + r_max <= best_d OR r_mid(q) + r_mid_max <= best_d
    //    cannot belong to any pair strictly exceeding best_d.
    let mut r_mid_max = 0.0_f64;
    let mut mid_radii: Vec<(usize, f64, f64)> = Vec::with_capacity(radii.len());
    for &(i, rc) in &radii {
        let rm = det_sqrt(dist2_3d(points[i], mid));
        if rm > r_mid_max {
            r_mid_max = rm;
        }
        mid_radii.push((i, rm, rc));
    }

    let mut candidates: Vec<(usize, f64, f64)> = mid_radii
        .into_iter()
        .filter(|&(_, rm, rc)| rc + r_max > best_d && rm + r_mid_max > best_d)
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let m = candidates.len();
    for i in 0..m {
        let (idx_i, ri_mid, ri_c) = candidates[i];
        if i + 1 < m && ri_mid + candidates[i + 1].1 <= best_d {
            break;
        }
        let pi = points[idx_i];
        for &(idx_j, rj_mid, rj_c) in &candidates[i + 1..] {
            if ri_mid + rj_mid <= best_d {
                break;
            }
            if ri_c + rj_c <= best_d {
                continue;
            }
            let pj = points[idx_j];
            let d2 = dist2_3d(pi, pj);
            if d2 > best_d2 {
                best_d2 = d2;
                best_d = det_sqrt(d2);
                best_pair = [pi, pj];
            }
        }
    }

    (best_d, best_pair)
}

/// Exact 2D axial diameter of a single slice's boundary points via Andrew's monotone chain
/// convex hull + exact pairwise check on hull vertices.
fn exact_diameter_2d(points: &[[f64; 2]]) -> f64 {
    if points.len() < 2 {
        return 0.0;
    }
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| a[0] == b[0] && a[1] == b[1]);
    if pts.len() < 2 {
        return 0.0;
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

    let mut best_d2 = 0.0_f64;
    for i in 0..lower.len() {
        for j in (i + 1)..lower.len() {
            let dx = lower[i][0] - lower[j][0];
            let dy = lower[i][1] - lower[j][1];
            let d2 = dx * dx + dy * dy;
            if d2 > best_d2 {
                best_d2 = d2;
            }
        }
    }
    det_sqrt(best_d2)
}

fn hash_tumor_report(rep: &TumorVolume3dReport) -> String {
    let mut h = DigestBuilder::new();
    h.push_str(&rep.ruo_notice);
    h.push_usize(rep.width);
    h.push_usize(rep.height);
    h.push_usize(rep.depth);
    for &d in &rep.voxel_size_mm {
        h.push_f64(d);
    }
    h.push_u64(rep.voxel_count);
    h.push_f64(rep.volume_mm3);
    h.push_f64(rep.surface_area_mm2);
    h.push_f64(rep.sphericity);
    h.push_f64(rep.recist_3d_longest_diameter_mm);
    h.push_f64(rep.recist_axial_longest_diameter_mm);
    h.push_f64(rep.mean_intensity);
    h.push_f64(rep.median_intensity);
    h.push_f64(rep.max_intensity);
    h.push_f64(rep.necrosis_core_fraction);
    h.finish()
}

/// Quantify a 3D DICOM / NIfTI tumor VOI returning calibrated volume (`mm3`), 13-direction
/// Crofton surface area (`mm2`), sphericity, exact RECIST 3D & axial 2D longest diameters (`mm`),
/// intensity / HU statistics, and necrosis core fraction.
pub fn analyze_3d_tumor_volume(
    volume: &[f64],
    tumor_mask: &[bool],
    width: usize,
    height: usize,
    depth: usize,
    params: &TumorVolume3dParams,
) -> EngineResult<TumorVolume3dReport> {
    let n = validate_3d_dims(width, height, depth, volume.len())?;
    if tumor_mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: tumor_mask.len().to_string(),
        });
    }
    validate_positive_spacing(params.voxel_size_mm, "voxel_size_mm")?;
    if let Some(t) = params.necrosis_threshold {
        if !t.is_finite() {
            return Err(EngineError::InvalidInput(
                "necrosis_threshold must be finite".into(),
            ));
        }
    }
    if let Some(f) = params.relative_necrosis_fraction {
        if !f.is_finite() || f <= 0.0 || f >= 1.0 {
            return Err(EngineError::InvalidInput(format!(
                "relative_necrosis_fraction must be in (0, 1), got {f}"
            )));
        }
    }

    let [dx, dy, dz] = params.voxel_size_mm;
    let slice_stride = width * height;
    let voxel_vol_mm3 = dx * dy * dz;

    let mut voxel_count: u64 = 0;
    let mut sum_x = NeumaierSum::new();
    let mut sum_y = NeumaierSum::new();
    let mut sum_z = NeumaierSum::new();
    let mut min_x = usize::MAX;
    let mut min_y = usize::MAX;
    let mut min_z = usize::MAX;
    let mut max_x = 0usize;
    let mut max_y = 0usize;
    let mut max_z = 0usize;
    let mut finite_intensities: Vec<f64> = Vec::new();
    let mut boundary_pts_3d: Vec<[f64; 3]> = Vec::new();

    let mut recist_axial_longest_diameter_mm = 0.0_f64;
    let mut recist_axial_slice_z = 0usize;

    for z in 0..depth {
        let zb = z * slice_stride;
        let z_mm = (z as f64) * dz;
        let mut slice_boundary_2d: Vec<[f64; 2]> = Vec::new();
        for y in 0..height {
            let yb = zb + y * width;
            let y_mm = (y as f64) * dy;
            for x in 0..width {
                let idx = yb + x;
                if !tumor_mask[idx] {
                    continue;
                }
                let x_mm = (x as f64) * dx;
                voxel_count += 1;
                sum_x.add(x_mm);
                sum_y.add(y_mm);
                sum_z.add(z_mm);
                min_x = min_x.min(x);
                min_y = min_y.min(y);
                min_z = min_z.min(z);
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                max_z = max_z.max(z);

                let v = volume[idx];
                if v.is_finite() {
                    finite_intensities.push(v);
                }

                // 4-connected in-plane boundary check for axial RECIST
                let is_2d_boundary = x == 0
                    || x + 1 == width
                    || y == 0
                    || y + 1 == height
                    || !tumor_mask[idx - 1]
                    || !tumor_mask[idx + 1]
                    || !tumor_mask[idx - width]
                    || !tumor_mask[idx + width];
                if is_2d_boundary {
                    slice_boundary_2d.push([x_mm, y_mm]);
                }

                // 6-connected 3D boundary check for exact 3D RECIST diameter
                let is_3d_boundary = is_2d_boundary
                    || z == 0
                    || z + 1 == depth
                    || !tumor_mask[idx - slice_stride]
                    || !tumor_mask[idx + slice_stride];
                if is_3d_boundary {
                    boundary_pts_3d.push([x_mm, y_mm, z_mm]);
                }
            }
        }
        if !slice_boundary_2d.is_empty() {
            let mut slice_diam = exact_diameter_2d(&slice_boundary_2d);
            // A 1-voxel axial lesion has physical extent at least max(dx, dy), never 0 mm.
            let min_axial_vox = dx.max(dy);
            if slice_diam < min_axial_vox {
                slice_diam = min_axial_vox;
            }
            if slice_diam > recist_axial_longest_diameter_mm {
                recist_axial_longest_diameter_mm = slice_diam;
                recist_axial_slice_z = z;
            }
        }
    }

    if voxel_count == 0 {
        let mut rep = TumorVolume3dReport {
            ruo_notice: RUO_NOTICE.to_string(),
            width,
            height,
            depth,
            voxel_size_mm: params.voxel_size_mm,
            voxel_count: 0,
            volume_mm3: 0.0,
            surface_area_mm2: 0.0,
            sphericity: 0.0,
            equiv_diameter_mm: 0.0,
            recist_3d_longest_diameter_mm: 0.0,
            recist_3d_endpoints_mm: [[0.0; 3]; 2],
            recist_axial_longest_diameter_mm: 0.0,
            recist_axial_slice_z: 0,
            centroid_mm: [0.0; 3],
            bbox_vox: [0; 6],
            principal_diameters_mm: [0.0; 3],
            mean_intensity: 0.0,
            median_intensity: 0.0,
            std_intensity: 0.0,
            min_intensity: 0.0,
            max_intensity: 0.0,
            p10_intensity: 0.0,
            p90_intensity: 0.0,
            necrosis_threshold_used: params.necrosis_threshold,
            necrosis_voxel_count: 0,
            necrosis_volume_mm3: 0.0,
            necrosis_core_fraction: 0.0,
            report_sha256: String::new(),
        };
        rep.report_sha256 = hash_tumor_report(&rep);
        return Ok(rep);
    }

    let inv_n = 1.0 / (voxel_count as f64);
    let centroid_mm = [
        sum_x.total() * inv_n,
        sum_y.total() * inv_n,
        sum_z.total() * inv_n,
    ];
    let volume_mm3 = (voxel_count as f64) * voxel_vol_mm3;
    let surface_area_mm2 = crofton_surface_area_3d(
        tumor_mask,
        None,
        None,
        false,
        width,
        height,
        depth,
        params.voxel_size_mm,
    )?;
    let sphericity = if surface_area_mm2 > 1e-15 {
        (det_cbrt(PI * (6.0 * volume_mm3) * (6.0 * volume_mm3)) / surface_area_mm2).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let equiv_diameter_mm = det_cbrt((6.0 * volume_mm3) / PI);

    let (mut recist_3d_longest_diameter_mm, mut recist_3d_endpoints_mm) =
        exact_diameter_3d(&boundary_pts_3d, centroid_mm);
    // Ensure a 1-voxel (or sub-voxel-span) lesion reports its physical voxel extent (e.g. 1 mm), never 0 mm.
    let min_3d_vox = dx.max(dy).max(dz);
    if recist_3d_longest_diameter_mm < min_3d_vox {
        recist_3d_longest_diameter_mm = min_3d_vox;
        let p0 = boundary_pts_3d[0];
        if dx >= dy && dx >= dz {
            recist_3d_endpoints_mm = [
                [p0[0] - 0.5 * dx, p0[1], p0[2]],
                [p0[0] + 0.5 * dx, p0[1], p0[2]],
            ];
        } else if dy >= dx && dy >= dz {
            recist_3d_endpoints_mm = [
                [p0[0], p0[1] - 0.5 * dy, p0[2]],
                [p0[0], p0[1] + 0.5 * dy, p0[2]],
            ];
        } else {
            recist_3d_endpoints_mm = [
                [p0[0], p0[1], p0[2] - 0.5 * dz],
                [p0[0], p0[1], p0[2] + 0.5 * dz],
            ];
        }
    }

    // Centered 3D covariance for inertia-equivalent principal diameters
    let mut cxx = NeumaierSum::new();
    let mut cxy = NeumaierSum::new();
    let mut cxz = NeumaierSum::new();
    let mut cyy = NeumaierSum::new();
    let mut cyz = NeumaierSum::new();
    let mut czz = NeumaierSum::new();
    for z in min_z..=max_z {
        let zb = z * slice_stride;
        let rz = (z as f64) * dz - centroid_mm[2];
        for y in min_y..=max_y {
            let yb = zb + y * width;
            let ry = (y as f64) * dy - centroid_mm[1];
            for x in min_x..=max_x {
                if !tumor_mask[yb + x] {
                    continue;
                }
                let rx = (x as f64) * dx - centroid_mm[0];
                cxx.add(rx * rx);
                cxy.add(rx * ry);
                cxz.add(rx * rz);
                cyy.add(ry * ry);
                cyz.add(ry * rz);
                czz.add(rz * rz);
            }
        }
    }
    let ev = symmetric_eigenvalues_3x3_descending(
        cxx.total() * inv_n + (dx * dx) / 12.0,
        cxy.total() * inv_n,
        cxz.total() * inv_n,
        cyy.total() * inv_n + (dy * dy) / 12.0,
        cyz.total() * inv_n,
        czz.total() * inv_n + (dz * dz) / 12.0,
    );
    let principal_diameters_mm = [
        2.0 * det_sqrt((5.0 * ev[0]).max(0.0)),
        2.0 * det_sqrt((5.0 * ev[1]).max(0.0)),
        2.0 * det_sqrt((5.0 * ev[2]).max(0.0)),
    ];

    let (mean_intensity, std_intensity) = mean_std_f64(&finite_intensities).unwrap_or((0.0, 0.0));
    let median_intensity = median_f64(&finite_intensities).unwrap_or(0.0);
    let min_intensity = finite_intensities
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_intensity = finite_intensities
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let (min_intensity, max_intensity) = if finite_intensities.is_empty() {
        (0.0, 0.0)
    } else {
        (min_intensity, max_intensity)
    };
    let p10_intensity = percentile_f64(&finite_intensities, 10.0).unwrap_or(0.0);
    let p90_intensity = percentile_f64(&finite_intensities, 90.0).unwrap_or(0.0);

    let necrosis_threshold_used = match params.necrosis_threshold {
        Some(t) => Some(t),
        None => params
            .relative_necrosis_fraction
            .and_then(|frac| (p90_intensity > 0.0).then_some(frac * p90_intensity)),
    };

    let (necrosis_voxel_count, necrosis_volume_mm3, necrosis_core_fraction) =
        if let Some(nthresh) = necrosis_threshold_used {
            let n_nec = finite_intensities.iter().filter(|&&v| v < nthresh).count() as u64;
            let frac = if !finite_intensities.is_empty() {
                (n_nec as f64) / (finite_intensities.len() as f64)
            } else {
                0.0
            };
            (n_nec, (n_nec as f64) * voxel_vol_mm3, frac)
        } else {
            (0, 0.0, 0.0)
        };

    let mut report = TumorVolume3dReport {
        ruo_notice: RUO_NOTICE.to_string(),
        width,
        height,
        depth,
        voxel_size_mm: params.voxel_size_mm,
        voxel_count,
        volume_mm3,
        surface_area_mm2,
        sphericity,
        equiv_diameter_mm,
        recist_3d_longest_diameter_mm,
        recist_3d_endpoints_mm,
        recist_axial_longest_diameter_mm,
        recist_axial_slice_z,
        centroid_mm,
        bbox_vox: [
            min_x,
            min_y,
            min_z,
            max_x - min_x + 1,
            max_y - min_y + 1,
            max_z - min_z + 1,
        ],
        principal_diameters_mm,
        mean_intensity,
        median_intensity,
        std_intensity,
        min_intensity,
        max_intensity,
        p10_intensity,
        p90_intensity,
        necrosis_threshold_used,
        necrosis_voxel_count,
        necrosis_volume_mm3,
        necrosis_core_fraction,
        report_sha256: String::new(),
    };
    report.report_sha256 = hash_tumor_report(&report);
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_odd_width_trabecular_thickness_no_bias() {
        // 5-voxel thick bone slab (y in 8..13) on a 21x21x21 volume with 10 um isotropic voxels:
        // true physical thickness = 50.0 um (not 60.0 um with +1 voxel bias).
        let (w, h, d) = (21usize, 21usize, 21usize);
        let mut vol = vec![0.0_f64; w * h * d];
        for z in 0..d {
            for y in 8..13 {
                for x in 0..w {
                    vol[(z * h + y) * w + x] = 1000.0;
                }
            }
        }
        let params = MicroCtBoneParams {
            voxel_size_um: [10.0, 10.0, 10.0],
            manual_hu_threshold: Some(500.0),
            ..MicroCtBoneParams::default()
        };
        let rep = analyze_micro_ct_bone(&vol, None, w, h, d, &params).unwrap();
        assert!(
            (rep.tb_th_um - 50.0).abs() <= 1.5,
            "5-voxel slab at 10 um/vox must have Tb.Th ~50 um (no +1 voxel bias), got {}",
            rep.tb_th_um
        );
    }

    #[test]
    fn test_recist_single_voxel_1mm_lesion() {
        let (w, h, d) = (5usize, 5usize, 5usize);
        let vol = vec![100.0_f64; w * h * d];
        let mut mask = vec![false; w * h * d];
        mask[(2 * h + 2) * w + 2] = true; // single 1 mm voxel lesion
        let params = TumorVolume3dParams {
            voxel_size_mm: [1.0, 1.0, 1.0],
            ..TumorVolume3dParams::default()
        };
        let rep = analyze_3d_tumor_volume(&vol, &mask, w, h, d, &params).unwrap();
        assert!(
            (rep.recist_3d_longest_diameter_mm - 1.0).abs() < 1e-6,
            "single 1 mm voxel lesion must have 3D RECIST diameter 1.0 mm, got {}",
            rep.recist_3d_longest_diameter_mm
        );
        assert!(
            (rep.recist_axial_longest_diameter_mm - 1.0).abs() < 1e-6,
            "single 1 mm voxel lesion must have axial 2D RECIST diameter 1.0 mm, got {}",
            rep.recist_axial_longest_diameter_mm
        );
    }

    #[test]
    fn test_micro_ct_excludes_nan_voxels() {
        // 4x4x4 = 64 voxels: 16 bone (1000), 16 marrow (0), 32 NaN -> BV/TV must be 50%, TV=32
        let (w, h, d) = (4usize, 4usize, 4usize);
        let mut vol = vec![f64::NAN; w * h * d];
        for v in vol.iter_mut().take(16) {
            *v = 1000.0;
        }
        for v in vol.iter_mut().take(32).skip(16) {
            *v = 0.0;
        }
        let params = MicroCtBoneParams {
            voxel_size_um: [10.0, 10.0, 10.0],
            manual_hu_threshold: Some(500.0),
            ..MicroCtBoneParams::default()
        };
        let rep = analyze_micro_ct_bone(&vol, None, w, h, d, &params).unwrap();
        assert_eq!(rep.bv_voxel_count, 16);
        assert_eq!(rep.tv_voxel_count, 32);
        assert_eq!(rep.marrow_voxel_count, 16);
        assert!(
            (rep.bv_tv_pct - 50.0).abs() < 1e-6,
            "NaN voxels must be excluded from BV/TV (expected 50%), got {}",
            rep.bv_tv_pct
        );
    }
}
