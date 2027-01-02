//! Physics-first Microscope Calibration & Acquisition Health Passport.
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `libm`-backed, `BTreeMap`/`BTreeSet`-deterministic
//! calibration and QUAREP-LiMi pre-quantification quality-control module with 0-bit parity
//! between native desktop/HPC and `wasm32-unknown-unknown`.
//!
//! # Pillars
//! 1. **1-Click TetraSpeck 3D Bead Wizard** (`calibrate_from_beads_3d`):
//!    - Detects isolated sub-resolution beads in 3D multi-channel stacks, rejects border beads,
//!      overlapping doublets, and asymmetric debris.
//!    - Refines subpixel 3D centroids via background-subtracted marginal weighted log-Gaussian
//!      fitting, extracts an aligned **Empirical 3D PSF** (`EmpiricalPsf3D`) directly usable by
//!      `crate::deconv::richardson_lucy_3d`, and compares measured `fwhm_{x,y,z}_um` against
//!      theoretical Abbe/Rayleigh diffraction limits (`0.61 * lambda / NA` and
//!      `2 * n * lambda / NA^2`).
//!    - Fits a 3D polynomial (affine + quadratic radial distortion) **Chromatic Aberration Vector
//!      Field** (`ChromaticShiftModel`) mapping secondary channels back onto the reference
//!      channel, provides `apply_chromatic_correction_3d` (trilinear subpixel warp), and reports
//!      residual RMS alignment error in nanometers.
//! 2. **Camera Photon-Transfer Calibration** (`calibrate_camera_ptc`, `estimate_single_image_gain`,
//!    `convert_adu_to_photons`):
//!    - EMVA 1288 temporal-difference PTC regression from dark/flat frame series, plus single-image
//!      variance-preserving 2x2 Haar high-pass local mean-vs-variance Poisson-Gaussian regression.
//!    - Recovers sensor gain (`e-/ADU`), read noise (`e-`), dark offset (`ADU`), hot-pixel
//!      coordinates, and converts ADU images to calibrated photons with per-pixel shot + read
//!      noise uncertainty.
//! 3. **QUAREP-LiMi Microscope Health Passport & Pre-Quantification QC Gate**
//!    (`audit_acquisition_qc`, `build_microscope_health_passport`):
//!    - Automated out-of-focus / motion-blur & debris FOV detection (scale-invariant normalized
//!      variance, Tenengrad/Sobel focus score, Nyquist-noise-floored 2D FFT high-frequency radial
//!      energy ratio -> `FocusVerdict::Sharp | Soft | OutOfFocus`).
//!    - Nyquist Z-sampling ratio audit (`voxel_z / nyquist_z`), bit-depth saturation & effective
//!      bit-depth audit, quadrant illumination field flatness (`min/max` & CV), and multi-channel
//!      spectral bleedthrough check with actionable `RemediationAction` recommendations.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::deconv::{fft_2d, richardson_lucy_3d, DeconvParams, DeconvResult};
use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_cos, det_fabs, det_floor, det_ln, det_log2, det_round, det_sqrt, mad_sigma_f64,
    mean_std_f64, median_f64, percentile_f64, NeumaierSum, LN_2, TAU,
};

const FWHM_PER_SIGMA: f64 = 2.354_820_045_030_949_3;
const MAX_FFT_QC_DIM: usize = 512;

// ===========================================================================
// 1. TetraSpeck 3D Bead PSF & Chromatic Aberration Wizard
// ===========================================================================

/// Single channel input volume for 3D TetraSpeck bead calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadChannelInput {
    pub channel_id: String,
    /// Emission wavelength in nanometers (e.g., 515.0 for GFP/green beads).
    pub emission_wavelength_nm: f64,
    /// Flattened 3D intensity volume in Z-Y-X row-major order (`z * height * width + y * width + x`).
    pub volume: Vec<f64>,
}

/// Configuration for 3D bead detection, empirical PSF averaging, and chromatic aberration fitting.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadCalibrationConfig {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    /// Physical voxel pitch `[dx_um, dy_um, dz_um]` in micrometers.
    pub voxel_size_um: [f64; 3],
    /// Objective numerical aperture (NA).
    pub numerical_aperture: f64,
    /// Immersion / medium refractive index `n` (e.g., 1.518 oil, 1.333 water, 1.0 air).
    pub refractive_index: f64,
    /// Channel ID serving as the spatial reference frame for chromatic alignment.
    pub reference_channel: String,
    /// Odd PSF extraction box dimensions `[size_x, size_y, size_z]` in voxels.
    pub psf_box_size: [usize; 3],
    /// Minimum peak signal-to-noise ratio above robust background median.
    pub min_snr: f64,
    /// Minimum lateral separation in pixels between beads; closer pairs are rejected as doublets.
    pub min_bead_separation_px: f64,
    /// Optional explicit border exclusion margin `[mx, my, mz]`; defaults to PSF half-box + 1 in XY.
    pub border_margin_px: Option<[usize; 3]>,
    /// Maximum 3D Euclidean search radius in pixels for pairing reference and secondary beads.
    pub max_match_distance_px: f64,
    /// Maximum allowed XY second-moment aspect ratio (rejects fused doublets / elongated debris).
    pub max_ellipticity_ratio: f64,
    /// Nominal physical bead diameter in micrometers (informational; e.g., 0.1 um for TetraSpeck).
    pub bead_diameter_um: f64,
}

impl Default for BeadCalibrationConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            depth: 1,
            voxel_size_um: [0.065, 0.065, 0.200],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            reference_channel: "ref".to_string(),
            psf_box_size: [11, 11, 11],
            min_snr: 5.0,
            min_bead_separation_px: 8.0,
            border_margin_px: None,
            max_match_distance_px: 5.0,
            max_ellipticity_ratio: 2.2,
            bead_diameter_um: 0.1,
        }
    }
}

/// A single isolated sub-resolution bead accepted after border, doublet, and ellipticity filters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DetectedBead3D {
    pub peak_xyz: [usize; 3],
    pub centroid_xyz: [f64; 3],
    pub peak_intensity: f64,
    pub local_background: f64,
    pub snr: f64,
    pub sigma_px: [f64; 3],
    pub ellipticity_xy: f64,
}

/// Per-channel bead detection and filtering diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadDetectionSummary {
    pub channel_id: String,
    pub raw_candidates: usize,
    pub rejected_border: usize,
    pub rejected_doublet: usize,
    pub rejected_ellipticity: usize,
    pub accepted_beads: Vec<DetectedBead3D>,
}

/// Subpixel-aligned empirical 3D PSF extracted from isolated TetraSpeck beads.
///
/// The `kernel` is stored in Z-Y-X order, strictly non-negative, centered at
/// `(size_x / 2, size_y / 2, size_z / 2)`, and normalized to unit sum so it can be passed
/// directly to `crate::deconv::richardson_lucy_3d`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiricalPsf3D {
    pub channel_id: String,
    pub emission_wavelength_nm: f64,
    pub size_x: usize,
    pub size_y: usize,
    pub size_z: usize,
    pub voxel_size_um: [f64; 3],
    pub kernel: Vec<f64>,
    pub beads_used: usize,
    pub sigma_px: [f64; 3],
    pub fwhm_x_um: f64,
    pub fwhm_y_um: f64,
    pub fwhm_z_um: f64,
    /// Theoretical lateral Rayleigh/Abbe resolution limit `0.61 * lambda_um / NA`.
    pub theoretical_abbe_xy_um: f64,
    /// Theoretical axial diffraction limit `2.0 * n * lambda_um / NA^2`.
    pub theoretical_abbe_z_um: f64,
    /// Ratio of measured mean lateral FWHM to theoretical lateral diffraction limit (`~1.0` ideal).
    pub lateral_diffraction_ratio: f64,
    /// Ratio of measured axial FWHM to theoretical axial diffraction limit (`~1.0` ideal).
    pub axial_diffraction_ratio: f64,
}

impl EmpiricalPsf3D {
    /// Return `(kernel, psf_w, psf_h, psf_d)` ready for `crate::deconv::richardson_lucy_3d`.
    pub fn as_deconv_kernel(&self) -> (&[f64], usize, usize, usize) {
        (&self.kernel, self.size_x, self.size_y, self.size_z)
    }

    /// Run 3D Richardson-Lucy deconvolution on `volume` directly with this empirical PSF.
    pub fn deconvolve_volume(
        &self,
        volume: &[f64],
        width: usize,
        height: usize,
        depth: usize,
        params: &DeconvParams,
    ) -> EngineResult<DeconvResult> {
        richardson_lucy_3d(
            volume,
            width,
            height,
            depth,
            &self.kernel,
            self.size_x,
            self.size_y,
            self.size_z,
            params,
        )
    }
}

/// Complexity tier selected for the chromatic aberration vector field fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ChromaticModelOrder {
    Translation,
    Affine,
    AffineQuadraticRadial,
}

/// Matched reference/secondary bead pair used to fit and evaluate chromatic shift.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromaticMatchedPair {
    pub ref_xyz: [f64; 3],
    pub sec_xyz: [f64; 3],
    pub measured_shift_px: [f64; 3],
    pub residual_px: [f64; 3],
    pub residual_nm: f64,
}

/// 3D polynomial (affine + quadratic radial distortion) chromatic aberration vector field.
///
/// Maps reference-channel coordinates `(x, y, z)` to the apparent displacement
/// `(dx, dy, dz) = p_secondary - p_reference` in voxels, so pull-warping the secondary
/// channel at `(x + dx, y + dy, z + dz)` registers it back onto the reference channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChromaticShiftModel {
    pub reference_channel: String,
    pub target_channel: String,
    pub voxel_size_um: [f64; 3],
    pub center_px: [f64; 3],
    pub scale_px: [f64; 3],
    pub model_order: ChromaticModelOrder,
    /// Polynomial coefficients for `dx(u, v, w)` over basis `[1, u, v, w, r^2, u * r^2]`.
    pub coeff_x: [f64; 6],
    /// Polynomial coefficients for `dy(u, v, w)` over basis `[1, u, v, w, r^2, v * r^2]`.
    pub coeff_y: [f64; 6],
    /// Polynomial coefficients for `dz(u, v, w)` over basis `[1, u, v, w, r^2, w * r^2]`.
    pub coeff_z: [f64; 6],
    pub matched_beads: usize,
    pub mean_shift_px: [f64; 3],
    pub mean_shift_nm: [f64; 3],
    pub pre_correction_rms_px: f64,
    pub pre_correction_rms_nm: f64,
    pub residual_rms_px: f64,
    pub residual_rms_nm: f64,
    pub residual_axis_rms_nm: [f64; 3],
    pub max_residual_nm: f64,
    pub matched_pairs: Vec<ChromaticMatchedPair>,
}

impl ChromaticShiftModel {
    /// Evaluate the chromatic shift vector `(dx, dy, dz)` in voxels at reference position `(x, y, z)`.
    pub fn predict_shift_px(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        let u = (x - self.center_px[0]) / self.scale_px[0];
        let v = (y - self.center_px[1]) / self.scale_px[1];
        let w = (z - self.center_px[2]) / self.scale_px[2];
        let r2 = u * u + v * v;
        let bx = [1.0, u, v, w, r2, u * r2];
        let by = [1.0, u, v, w, r2, v * r2];
        let bz = [1.0, u, v, w, r2, w * r2];
        [
            dot6(&self.coeff_x, &bx),
            dot6(&self.coeff_y, &by),
            dot6(&self.coeff_z, &bz),
        ]
    }

    /// Evaluate the chromatic shift vector `(dx, dy, dz)` in nanometers at reference position `(x, y, z)`.
    pub fn predict_shift_nm(&self, x: f64, y: f64, z: f64) -> [f64; 3] {
        let s = self.predict_shift_px(x, y, z);
        [
            s[0] * self.voxel_size_um[0] * 1000.0,
            s[1] * self.voxel_size_um[1] * 1000.0,
            s[2] * self.voxel_size_um[2] * 1000.0,
        ]
    }
}

/// Full output of the 1-Click TetraSpeck 3D Bead Calibration Wizard.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeadCalibrationResult {
    pub reference_channel: String,
    pub detections: BTreeMap<String, BeadDetectionSummary>,
    pub empirical_psfs: BTreeMap<String, EmpiricalPsf3D>,
    pub chromatic_models: BTreeMap<String, ChromaticShiftModel>,
}

/// Compute theoretical lateral (`0.61 * lambda / NA`) and axial (`2 * n * lambda / NA^2`)
/// Abbe/Rayleigh diffraction limits in micrometers.
pub fn theoretical_diffraction_limits_um(
    emission_wavelength_nm: f64,
    numerical_aperture: f64,
    refractive_index: f64,
) -> EngineResult<(f64, f64)> {
    if !emission_wavelength_nm.is_finite() || emission_wavelength_nm <= 0.0 {
        return Err(EngineError::CalibrationError(
            "emission_wavelength_nm must be finite and > 0".into(),
        ));
    }
    if !numerical_aperture.is_finite() || numerical_aperture <= 0.0 {
        return Err(EngineError::CalibrationError(
            "numerical_aperture must be finite and > 0".into(),
        ));
    }
    if !refractive_index.is_finite() || refractive_index <= 0.0 {
        return Err(EngineError::CalibrationError(
            "refractive_index must be finite and > 0".into(),
        ));
    }
    let lambda_um = emission_wavelength_nm * 1e-3;
    let xy_um = 0.61 * lambda_um / numerical_aperture;
    let z_um = 2.0 * refractive_index * lambda_um / (numerical_aperture * numerical_aperture);
    Ok((xy_um, z_um))
}

/// Run the 1-Click TetraSpeck 3D Bead Wizard across a multi-channel 3D stack.
pub fn calibrate_from_beads_3d(
    channels: &[BeadChannelInput],
    config: &BeadCalibrationConfig,
) -> EngineResult<BeadCalibrationResult> {
    if channels.is_empty() {
        return Err(EngineError::EmptyData(
            "calibrate_from_beads_3d requires at least one channel".into(),
        ));
    }
    let n_vox = checked_volume_len(config.width, config.height, config.depth)?;
    validate_voxel_size(&config.voxel_size_um)?;
    if !config.numerical_aperture.is_finite() || config.numerical_aperture <= 0.0 {
        return Err(EngineError::CalibrationError(
            "numerical_aperture must be finite and > 0".into(),
        ));
    }
    if !config.refractive_index.is_finite() || config.refractive_index <= 0.0 {
        return Err(EngineError::CalibrationError(
            "refractive_index must be finite and > 0".into(),
        ));
    }
    if !config.min_snr.is_finite() || config.min_snr <= 0.0 {
        return Err(EngineError::InvalidInput(
            "min_snr must be finite and > 0".into(),
        ));
    }
    if !config.min_bead_separation_px.is_finite() || config.min_bead_separation_px < 0.0 {
        return Err(EngineError::InvalidInput(
            "min_bead_separation_px must be finite and >= 0".into(),
        ));
    }
    if !config.max_match_distance_px.is_finite() || config.max_match_distance_px <= 0.0 {
        return Err(EngineError::InvalidInput(
            "max_match_distance_px must be finite and > 0".into(),
        ));
    }
    if !config.max_ellipticity_ratio.is_finite() || config.max_ellipticity_ratio < 1.0 {
        return Err(EngineError::InvalidInput(
            "max_ellipticity_ratio must be finite and >= 1.0".into(),
        ));
    }
    let [bx, by, bz_raw] = config.psf_box_size;
    let bz = if config.depth == 1 { 1 } else { bz_raw };
    if bx < 3
        || by < 3
        || bx % 2 == 0
        || by % 2 == 0
        || (config.depth > 1 && (bz < 3 || bz % 2 == 0))
    {
        return Err(EngineError::InvalidInput(format!(
            "psf_box_size must be odd and >= 3 (got {bx}x{by}x{bz})"
        )));
    }
    if bx >= config.width || by >= config.height || (config.depth > 1 && bz > config.depth) {
        return Err(EngineError::InvalidInput(format!(
            "psf_box_size {bx}x{by}x{bz} exceeds volume {}x{}x{}",
            config.width, config.height, config.depth
        )));
    }

    let mut seen_ids = BTreeSet::new();
    let mut has_ref = false;
    for ch in channels {
        if ch.channel_id.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "channel_id must not be empty".into(),
            ));
        }
        if !seen_ids.insert(ch.channel_id.clone()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate channel_id '{}'",
                ch.channel_id
            )));
        }
        if ch.volume.len() != n_vox {
            return Err(EngineError::DimensionMismatch {
                expected: format!(
                    "{}x{}x{} ({n_vox})",
                    config.width, config.height, config.depth
                ),
                actual: ch.volume.len().to_string(),
            });
        }
        if !ch.emission_wavelength_nm.is_finite() || ch.emission_wavelength_nm <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "invalid emission_wavelength_nm for channel '{}'",
                ch.channel_id
            )));
        }
        if ch.channel_id == config.reference_channel {
            has_ref = true;
        }
    }
    if !has_ref {
        return Err(EngineError::CalibrationError(format!(
            "reference_channel '{}' not found in input channels",
            config.reference_channel
        )));
    }

    let mut detections = BTreeMap::new();
    let mut empirical_psfs = BTreeMap::new();

    for ch in channels {
        let det = detect_isolated_beads_3d(ch, config, [bx, by, bz])?;
        if det.accepted_beads.is_empty() {
            return Err(EngineError::CalibrationError(format!(
                "no isolated sub-resolution beads detected in channel '{}'",
                ch.channel_id
            )));
        }
        let psf = build_empirical_psf_3d(ch, &det.accepted_beads, config, [bx, by, bz])?;
        detections.insert(ch.channel_id.clone(), det);
        empirical_psfs.insert(ch.channel_id.clone(), psf);
    }

    let ref_beads = &detections
        .get(&config.reference_channel)
        .ok_or_else(|| {
            EngineError::CalibrationError("missing reference channel detections".into())
        })?
        .accepted_beads;

    let mut chromatic_models = BTreeMap::new();
    for ch in channels {
        if ch.channel_id == config.reference_channel {
            continue;
        }
        let sec_beads = &detections[&ch.channel_id].accepted_beads;
        let model = fit_chromatic_shift_model(
            &config.reference_channel,
            &ch.channel_id,
            ref_beads,
            sec_beads,
            config,
        )?;
        chromatic_models.insert(ch.channel_id.clone(), model);
    }

    Ok(BeadCalibrationResult {
        reference_channel: config.reference_channel.clone(),
        detections,
        empirical_psfs,
        chromatic_models,
    })
}

/// Apply a fitted `ChromaticShiftModel` to a secondary 3D volume using deterministic trilinear
/// subpixel pull-warping, registering it back onto the reference channel coordinate grid.
pub fn apply_chromatic_correction_3d(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    model: &ChromaticShiftModel,
) -> EngineResult<Vec<f64>> {
    let n_vox = checked_volume_len(width, height, depth)?;
    if volume.len() != n_vox {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height}x{depth} ({n_vox})"),
            actual: volume.len().to_string(),
        });
    }
    let slice_stride = width * height;
    let mut out = vec![0.0_f64; n_vox];
    for z in 0..depth {
        let zf = z as f64;
        let z_base = z * slice_stride;
        for y in 0..height {
            let yf = y as f64;
            let row = z_base + y * width;
            for x in 0..width {
                let xf = x as f64;
                let shift = model.predict_shift_px(xf, yf, zf);
                let sx = xf + shift[0];
                let sy = yf + shift[1];
                let sz = if depth > 1 { zf + shift[2] } else { 0.0 };
                out[row + x] = sample_trilinear_3d(volume, width, height, depth, sx, sy, sz);
            }
        }
    }
    Ok(out)
}

fn detect_isolated_beads_3d(
    channel: &BeadChannelInput,
    config: &BeadCalibrationConfig,
    psf_box: [usize; 3],
) -> EngineResult<BeadDetectionSummary> {
    let w = config.width;
    let h = config.height;
    let d = config.depth;
    let vol = &channel.volume;

    // Robust global background and noise floor (sampled deterministically for large volumes).
    let sample_step = (vol.len() / 65_536).max(1);
    let mut bg_samples = Vec::with_capacity(vol.len() / sample_step + 1);
    let mut max_val = f64::NEG_INFINITY;
    for (i, &v) in vol.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "non-finite voxel at index {i} in channel '{}'",
                channel.channel_id
            )));
        }
        if v > max_val {
            max_val = v;
        }
        if i % sample_step == 0 {
            bg_samples.push(v);
        }
    }
    let global_bg = median_f64(&bg_samples).unwrap_or(0.0);
    let global_sigma = mad_sigma_f64(&bg_samples).unwrap_or(0.0);
    let dynamic_span = (max_val - global_bg).max(0.0);
    if dynamic_span <= 1e-12 {
        return Ok(BeadDetectionSummary {
            channel_id: channel.channel_id.clone(),
            raw_candidates: 0,
            rejected_border: 0,
            rejected_doublet: 0,
            rejected_ellipticity: 0,
            accepted_beads: Vec::new(),
        });
    }
    let noise_floor = if global_sigma > 1e-12 {
        global_sigma
    } else {
        dynamic_span * 1e-3
    };
    let threshold = global_bg + (config.min_snr * noise_floor).max(0.02 * dynamic_span);

    // 26-connected (or 8-connected in 2D) local maximum detection.
    let slice_stride = w * h;
    let z_lo = if d > 1 { 1 } else { 0 };
    let z_hi = if d > 1 { d - 1 } else { 1 };
    let mut raw_peaks: Vec<(usize, usize, usize, f64)> = Vec::new();

    for z in z_lo..z_hi {
        let z0 = z.saturating_sub(1);
        let z1 = (z + 1).min(d - 1);
        for y in 1..h.saturating_sub(1) {
            let row_base = z * slice_stride + y * w;
            for x in 1..w.saturating_sub(1) {
                let v = vol[row_base + x];
                if v < threshold {
                    continue;
                }
                let mut is_max = true;
                'nbr: for nz in z0..=z1 {
                    let nz_base = nz * slice_stride;
                    for ny in (y - 1)..=(y + 1) {
                        let ny_base = nz_base + ny * w;
                        for nx in (x - 1)..=(x + 1) {
                            if nx == x && ny == y && nz == z {
                                continue;
                            }
                            let nv = vol[ny_base + nx];
                            // Strict tie-break in raster order prevents duplicate plateau peaks.
                            let earlier = (nz, ny, nx) < (z, y, x);
                            if nv > v || (earlier && nv == v) {
                                is_max = false;
                                break 'nbr;
                            }
                        }
                    }
                }
                if is_max {
                    raw_peaks.push((x, y, z, v));
                }
            }
        }
    }

    // Sort descending by intensity, deterministic tie-break by (z, y, x).
    raw_peaks.sort_by(|a, b| {
        b.3.total_cmp(&a.3)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.1.cmp(&b.1))
            .then_with(|| a.0.cmp(&b.0))
    });

    // Merge micro-jitter peaks belonging to the same single bead (within <= 2.0 voxels).
    let mut peaks: Vec<(usize, usize, usize, f64)> = Vec::new();
    for cand in raw_peaks {
        let dup = peaks.iter().any(|p| {
            let dx = cand.0 as f64 - p.0 as f64;
            let dy = cand.1 as f64 - p.1 as f64;
            let dz = cand.2 as f64 - p.2 as f64;
            dx * dx + dy * dy + dz * dz <= 4.0
        });
        if !dup {
            peaks.push(cand);
        }
    }
    let raw_candidates = peaks.len();

    // Doublet rejection: if two distinct peaks are closer than min_bead_separation_px in XY
    // (and overlapping in Z within the PSF box), reject BOTH beads to avoid contaminated PSFs.
    let sep_sq = config.min_bead_separation_px * config.min_bead_separation_px;
    let z_sep_limit = psf_box[2] as f64;
    let mut is_doublet = vec![false; peaks.len()];
    for i in 0..peaks.len() {
        for j in (i + 1)..peaks.len() {
            let dx = peaks[i].0 as f64 - peaks[j].0 as f64;
            let dy = peaks[i].1 as f64 - peaks[j].1 as f64;
            let dz = det_fabs(peaks[i].2 as f64 - peaks[j].2 as f64);
            if (dx * dx + dy * dy) < sep_sq && (d == 1 || dz < z_sep_limit) {
                is_doublet[i] = true;
                is_doublet[j] = true;
            }
        }
    }

    let default_margin = [
        psf_box[0] / 2 + 1,
        psf_box[1] / 2 + 1,
        if d > 1 { psf_box[2] / 2 } else { 0 },
    ];
    let margin = config.border_margin_px.unwrap_or(default_margin);
    let eff_mx = margin[0].max(psf_box[0] / 2);
    let eff_my = margin[1].max(psf_box[1] / 2);
    let eff_mz = if d > 1 {
        margin[2].max(psf_box[2] / 2)
    } else {
        0
    };

    let mut rejected_border = 0usize;
    let mut rejected_doublet = 0usize;
    let mut rejected_ellipticity = 0usize;
    let mut accepted_beads = Vec::new();

    for (idx, &(px, py, pz, peak_val)) in peaks.iter().enumerate() {
        if is_doublet[idx] {
            rejected_doublet += 1;
            continue;
        }
        let in_border = px < eff_mx
            || px + eff_mx >= w
            || py < eff_my
            || py + eff_my >= h
            || (d > 1 && (pz < eff_mz || pz + eff_mz >= d));
        if in_border {
            rejected_border += 1;
            continue;
        }

        let local_bg =
            estimate_local_shell_background(vol, w, h, d, [px, py, pz], psf_box, global_bg);
        let snr = (peak_val - local_bg) / noise_floor;
        if snr < config.min_snr {
            continue;
        }

        let (centroid_xyz, sigma_px) =
            refine_bead_subpixel_3d(vol, w, h, d, [px, py, pz], local_bg);

        let ellipticity_xy =
            compute_bead_ellipticity_xy(vol, w, h, px, py, pz, local_bg, (psf_box[0] / 2).min(4));
        if ellipticity_xy > config.max_ellipticity_ratio {
            rejected_ellipticity += 1;
            continue;
        }

        accepted_beads.push(DetectedBead3D {
            peak_xyz: [px, py, pz],
            centroid_xyz,
            peak_intensity: peak_val,
            local_background: local_bg,
            snr,
            sigma_px,
            ellipticity_xy,
        });
    }

    Ok(BeadDetectionSummary {
        channel_id: channel.channel_id.clone(),
        raw_candidates,
        rejected_border,
        rejected_doublet,
        rejected_ellipticity,
        accepted_beads,
    })
}

fn estimate_local_shell_background(
    vol: &[f64],
    w: usize,
    h: usize,
    d: usize,
    peak: [usize; 3],
    psf_box: [usize; 3],
    global_bg: f64,
) -> f64 {
    let rx = psf_box[0] / 2;
    let ry = psf_box[1] / 2;
    let rz = if d > 1 { psf_box[2] / 2 } else { 0 };
    let x0 = peak[0].saturating_sub(rx);
    let x1 = (peak[0] + rx).min(w - 1);
    let y0 = peak[1].saturating_sub(ry);
    let y1 = (peak[1] + ry).min(h - 1);
    let z0 = peak[2].saturating_sub(rz);
    let z1 = (peak[2] + rz).min(d - 1);

    let slice_stride = w * h;
    let mut shell = Vec::new();
    for z in z0..=z1 {
        let z_edge = d > 1 && (z == z0 || z == z1);
        for y in y0..=y1 {
            let y_edge = y == y0 || y == y1;
            let row = z * slice_stride + y * w;
            for x in x0..=x1 {
                let x_edge = x == x0 || x == x1;
                if x_edge || y_edge || z_edge {
                    shell.push(vol[row + x]);
                }
            }
        }
    }
    // 15th percentile of outer boundary shell resists bead Gaussian tails while tracking local offset.
    percentile_f64(&shell, 15.0).unwrap_or(global_bg)
}

/// Refine 3D subpixel bead centroid and Gaussian sigma via marginal 3x3-integrated profiles
/// and Guo (2011) `y^2`-weighted log-quadratic Gaussian fitting.
fn refine_bead_subpixel_3d(
    vol: &[f64],
    w: usize,
    h: usize,
    d: usize,
    peak: [usize; 3],
    local_bg: f64,
) -> ([f64; 3], [f64; 3]) {
    let [px, py, pz] = peak;
    let slice_stride = w * h;
    let r_axis: isize = 2;

    // X marginal profile (integrated over 3x3 in Y-Z around peak).
    let mut prof_x = Vec::with_capacity(5);
    for dx in -r_axis..=r_axis {
        let xi = px as isize + dx;
        if xi < 0 || xi >= w as isize {
            continue;
        }
        let mut sum = NeumaierSum::new();
        let z_lo = if d > 1 { pz.saturating_sub(1) } else { 0 };
        let z_hi = if d > 1 { (pz + 1).min(d - 1) } else { 0 };
        for z in z_lo..=z_hi {
            for y in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                let v = (vol[z * slice_stride + y * w + xi as usize] - local_bg).max(0.0);
                sum.add(v);
            }
        }
        prof_x.push((dx as f64, sum.total()));
    }
    let (delta_x, sigma_x) = fit_1d_gaussian_subpixel(&prof_x);

    // Y marginal profile (integrated over 3x3 in X-Z around peak).
    let mut prof_y = Vec::with_capacity(5);
    for dy in -r_axis..=r_axis {
        let yi = py as isize + dy;
        if yi < 0 || yi >= h as isize {
            continue;
        }
        let mut sum = NeumaierSum::new();
        let z_lo = if d > 1 { pz.saturating_sub(1) } else { 0 };
        let z_hi = if d > 1 { (pz + 1).min(d - 1) } else { 0 };
        for z in z_lo..=z_hi {
            let row = z * slice_stride + (yi as usize) * w;
            for x in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                let v = (vol[row + x] - local_bg).max(0.0);
                sum.add(v);
            }
        }
        prof_y.push((dy as f64, sum.total()));
    }
    let (delta_y, sigma_y) = fit_1d_gaussian_subpixel(&prof_y);

    // Z marginal profile (integrated over 3x3 in X-Y around peak).
    let (delta_z, sigma_z) = if d > 1 {
        let mut prof_z = Vec::with_capacity(5);
        for dz in -r_axis..=r_axis {
            let zi = pz as isize + dz;
            if zi < 0 || zi >= d as isize {
                continue;
            }
            let mut sum = NeumaierSum::new();
            let z_base = (zi as usize) * slice_stride;
            for y in py.saturating_sub(1)..=(py + 1).min(h - 1) {
                let row = z_base + y * w;
                for x in px.saturating_sub(1)..=(px + 1).min(w - 1) {
                    let v = (vol[row + x] - local_bg).max(0.0);
                    sum.add(v);
                }
            }
            prof_z.push((dz as f64, sum.total()));
        }
        fit_1d_gaussian_subpixel(&prof_z)
    } else {
        (0.0, 0.0)
    };

    (
        [
            px as f64 + delta_x,
            py as f64 + delta_y,
            pz as f64 + delta_z,
        ],
        [sigma_x, sigma_y, sigma_z],
    )
}

/// Fit 1D Gaussian `y(k) = A * exp(-(k - delta)^2 / (2 * sigma^2))` using `y^2`-weighted
/// log-quadratic least squares over points above 12% of peak, with 3-point parabolic fallback.
fn fit_1d_gaussian_subpixel(samples: &[(f64, f64)]) -> (f64, f64) {
    let mut y_max = 0.0_f64;
    for &(_, y) in samples {
        if y > y_max {
            y_max = y;
        }
    }
    if y_max <= 1e-12 {
        return (0.0, 1.0);
    }

    let min_y = y_max * 0.12;
    let mut a = [0.0_f64; 9];
    let mut b = [0.0_f64; 3];
    let mut count = 0usize;

    for &(k, y) in samples {
        if y <= min_y {
            continue;
        }
        let w = (y / y_max) * (y / y_max);
        let ly = det_ln(y);
        let basis = [1.0, k, k * k];
        for r in 0..3 {
            b[r] += w * basis[r] * ly;
            for c in 0..3 {
                a[r * 3 + c] += w * basis[r] * basis[c];
            }
        }
        count += 1;
    }

    if count >= 3 {
        if let Some(coeff) = solve_linear_system(&mut a, &mut b, 3) {
            let c1 = coeff[1];
            let c2 = coeff[2];
            if c2.is_finite() && c2 < -1e-9 && c1.is_finite() {
                let delta = (-c1 / (2.0 * c2)).clamp(-0.75, 0.75);
                let sigma = det_sqrt(-1.0 / (2.0 * c2)).clamp(0.25, 25.0);
                return (delta, sigma);
            }
        }
    }

    // Fallback: 3-point quadratic around k = 0.
    let mut ym = 0.0;
    let mut y0 = y_max;
    let mut yp = 0.0;
    for &(k, y) in samples {
        if (k + 1.0).abs() < 1e-9 {
            ym = y;
        } else if k.abs() < 1e-9 {
            y0 = y;
        } else if (k - 1.0).abs() < 1e-9 {
            yp = y;
        }
    }
    let denom = ym - 2.0 * y0 + yp;
    let delta = if det_fabs(denom) > 1e-12 {
        (0.5 * (ym - yp) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    (delta, 1.0)
}

#[allow(clippy::too_many_arguments)]
fn compute_bead_ellipticity_xy(
    vol: &[f64],
    w: usize,
    h: usize,
    px: usize,
    py: usize,
    pz: usize,
    local_bg: f64,
    radius: usize,
) -> f64 {
    let slice_base = pz * w * h;
    let x0 = px.saturating_sub(radius);
    let x1 = (px + radius).min(w - 1);
    let y0 = py.saturating_sub(radius);
    let y1 = (py + radius).min(h - 1);

    let mut w_sum = NeumaierSum::new();
    let mut mx = NeumaierSum::new();
    let mut my = NeumaierSum::new();
    for y in y0..=y1 {
        let row = slice_base + y * w;
        for x in x0..=x1 {
            let v = (vol[row + x] - local_bg).max(0.0);
            w_sum.add(v);
            mx.add(v * (x as f64));
            my.add(v * (y as f64));
        }
    }
    let total = w_sum.total();
    if total <= 1e-12 {
        return 1.0;
    }
    let cx = mx.total() / total;
    let cy = my.total() / total;

    let mut mxx = NeumaierSum::new();
    let mut myy = NeumaierSum::new();
    let mut mxy = NeumaierSum::new();
    for y in y0..=y1 {
        let dy = y as f64 - cy;
        let row = slice_base + y * w;
        for x in x0..=x1 {
            let dx = x as f64 - cx;
            let v = (vol[row + x] - local_bg).max(0.0);
            mxx.add(v * dx * dx);
            myy.add(v * dy * dy);
            mxy.add(v * dx * dy);
        }
    }
    let cxx = mxx.total() / total;
    let cyy = myy.total() / total;
    let cxy = mxy.total() / total;
    let trace = cxx + cyy;
    let disc = det_sqrt(((cxx - cyy) * (cxx - cyy) + 4.0 * cxy * cxy).max(0.0));
    let l_max = 0.5 * (trace + disc);
    let l_min = (0.5 * (trace - disc)).max(1e-6);
    det_sqrt((l_max / l_min).max(1.0))
}

fn build_empirical_psf_3d(
    channel: &BeadChannelInput,
    beads: &[DetectedBead3D],
    config: &BeadCalibrationConfig,
    psf_box: [usize; 3],
) -> EngineResult<EmpiricalPsf3D> {
    let [bx, by, bz] = psf_box;
    let total = bx * by * bz;
    let cx = (bx / 2) as f64;
    let cy = (by / 2) as f64;
    let cz = (bz / 2) as f64;

    let mut acc = vec![NeumaierSum::new(); total];
    let mut weight_sum = NeumaierSum::new();
    let mut used = 0usize;

    for bead in beads {
        let mut crop = vec![0.0_f64; total];
        let mut crop_sum = NeumaierSum::new();
        for z in 0..bz {
            let sz = if config.depth > 1 {
                bead.centroid_xyz[2] + (z as f64 - cz)
            } else {
                0.0
            };
            for y in 0..by {
                let sy = bead.centroid_xyz[1] + (y as f64 - cy);
                let row = z * bx * by + y * bx;
                for x in 0..bx {
                    let sx = bead.centroid_xyz[0] + (x as f64 - cx);
                    let raw = sample_tricubic_3d(
                        &channel.volume,
                        config.width,
                        config.height,
                        config.depth,
                        sx,
                        sy,
                        sz,
                    );
                    let val = (raw - bead.local_background).max(0.0);
                    crop[row + x] = val;
                    crop_sum.add(val);
                }
            }
        }
        let flux = crop_sum.total();
        if flux <= 1e-12 {
            continue;
        }
        // Weight normalized beads by SNR (capped to prevent a single outlier dominating).
        let w_bead = bead.snr.clamp(1.0, 50.0);
        let inv_flux = w_bead / flux;
        for (slot, &v) in acc.iter_mut().zip(crop.iter()) {
            slot.add(v * inv_flux);
        }
        weight_sum.add(w_bead);
        used += 1;
    }

    if used == 0 || weight_sum.total() <= 1e-12 {
        return Err(EngineError::CalibrationError(format!(
            "failed to extract non-zero empirical PSF for channel '{}'",
            channel.channel_id
        )));
    }

    let mut kernel = vec![0.0_f64; total];
    let mut k_sum = NeumaierSum::new();
    for (dst, src) in kernel.iter_mut().zip(acc.iter()) {
        let v = src.total().max(0.0);
        *dst = v;
        k_sum.add(v);
    }
    let norm = k_sum.total();
    if norm <= 1e-12 {
        return Err(EngineError::NumericalError(
            "empirical PSF integral collapsed to zero".into(),
        ));
    }
    let inv_norm = 1.0 / norm;
    for v in &mut kernel {
        *v *= inv_norm;
    }

    // Measure 1D profiles through the PSF center for FWHM & Gaussian sigma.
    let icx = bx / 2;
    let icy = by / 2;
    let icz = bz / 2;
    let slice_stride = bx * by;

    let prof_x: Vec<f64> = (0..bx)
        .map(|x| kernel[icz * slice_stride + icy * bx + x])
        .collect();
    let prof_y: Vec<f64> = (0..by)
        .map(|y| kernel[icz * slice_stride + y * bx + icx])
        .collect();
    let prof_z: Vec<f64> = (0..bz)
        .map(|z| kernel[z * slice_stride + icy * bx + icx])
        .collect();

    let fwhm_x_px = measure_profile_fwhm_px(&prof_x, icx);
    let fwhm_y_px = measure_profile_fwhm_px(&prof_y, icy);
    let fwhm_z_px = if bz > 1 {
        measure_profile_fwhm_px(&prof_z, icz)
    } else {
        0.0
    };

    let sigma_x = fwhm_x_px / FWHM_PER_SIGMA;
    let sigma_y = fwhm_y_px / FWHM_PER_SIGMA;
    let sigma_z = if bz > 1 {
        fwhm_z_px / FWHM_PER_SIGMA
    } else {
        0.0
    };

    let fwhm_x_um = fwhm_x_px * config.voxel_size_um[0];
    let fwhm_y_um = fwhm_y_px * config.voxel_size_um[1];
    let fwhm_z_um = fwhm_z_px * config.voxel_size_um[2];

    let (theoretical_abbe_xy_um, theoretical_abbe_z_um) = theoretical_diffraction_limits_um(
        channel.emission_wavelength_nm,
        config.numerical_aperture,
        config.refractive_index,
    )?;

    let lateral_diffraction_ratio = 0.5 * (fwhm_x_um + fwhm_y_um) / theoretical_abbe_xy_um;
    let axial_diffraction_ratio = if bz > 1 {
        fwhm_z_um / theoretical_abbe_z_um
    } else {
        0.0
    };

    Ok(EmpiricalPsf3D {
        channel_id: channel.channel_id.clone(),
        emission_wavelength_nm: channel.emission_wavelength_nm,
        size_x: bx,
        size_y: by,
        size_z: bz,
        voxel_size_um: config.voxel_size_um,
        kernel,
        beads_used: used,
        sigma_px: [sigma_x, sigma_y, sigma_z],
        fwhm_x_um,
        fwhm_y_um,
        fwhm_z_um,
        theoretical_abbe_xy_um,
        theoretical_abbe_z_um,
        lateral_diffraction_ratio,
        axial_diffraction_ratio,
    })
}

/// Nonparametric FWHM measurement on a centered 1D profile using `sqrt(ln(peak / I))`
/// interpolation (exact to machine precision for Gaussian PSFs and smooth for Airy/aberrated PSFs).
fn measure_profile_fwhm_px(profile: &[f64], center: usize) -> f64 {
    if profile.len() < 3 || center >= profile.len() {
        return 0.0;
    }
    let peak = profile[center];
    if peak <= 1e-15 {
        return 0.0;
    }
    let half = 0.5 * peak;
    let target_u = det_sqrt(LN_2);

    let interp_crossing = |idx_hi: usize, idx_lo: usize| -> f64 {
        let v_hi = profile[idx_hi];
        let v_lo = profile[idx_lo];
        if v_hi <= 0.0 {
            return idx_hi as f64;
        }
        let frac = if v_lo > 1e-15 && v_hi <= peak {
            let u_hi = det_sqrt(det_ln(peak / v_hi).max(0.0));
            let u_lo = det_sqrt(det_ln(peak / v_lo).max(0.0));
            if det_fabs(u_lo - u_hi) > 1e-12 {
                ((target_u - u_hi) / (u_lo - u_hi)).clamp(0.0, 1.0)
            } else {
                0.5
            }
        } else if det_fabs(v_hi - v_lo) > 1e-15 {
            ((v_hi - half) / (v_hi - v_lo)).clamp(0.0, 1.0)
        } else {
            0.5
        };
        (idx_hi as f64) + frac * ((idx_lo as f64) - (idx_hi as f64))
    };

    // Walk left from center.
    let mut left_pos = 0.0_f64;
    let mut found_left = false;
    let mut i = center;
    while i > 0 {
        if profile[i - 1] <= half {
            left_pos = interp_crossing(i, i - 1);
            found_left = true;
            break;
        }
        i -= 1;
    }

    // Walk right from center.
    let mut right_pos = (profile.len() - 1) as f64;
    let mut found_right = false;
    let mut j = center;
    while j + 1 < profile.len() {
        if profile[j + 1] <= half {
            right_pos = interp_crossing(j, j + 1);
            found_right = true;
            break;
        }
        j += 1;
    }

    if found_left && found_right {
        (right_pos - left_pos).max(0.0)
    } else if found_left {
        2.0 * ((center as f64) - left_pos).max(0.0)
    } else if found_right {
        2.0 * (right_pos - (center as f64)).max(0.0)
    } else {
        // Fallback: Gaussian fit across entire profile.
        let samples: Vec<(f64, f64)> = profile
            .iter()
            .enumerate()
            .map(|(idx, &v)| ((idx as f64) - (center as f64), v))
            .collect();
        let (_, sigma) = fit_1d_gaussian_subpixel(&samples);
        sigma * FWHM_PER_SIGMA
    }
}

fn fit_chromatic_shift_model(
    ref_channel: &str,
    target_channel: &str,
    ref_beads: &[DetectedBead3D],
    sec_beads: &[DetectedBead3D],
    config: &BeadCalibrationConfig,
) -> EngineResult<ChromaticShiftModel> {
    let max_d2 = config.max_match_distance_px * config.max_match_distance_px;

    // Pass 1: initial mutual nearest-neighbor pairing to estimate coarse bulk shift.
    let initial_pairs = match_bead_pairs(ref_beads, sec_beads, [0.0, 0.0, 0.0], max_d2);
    if initial_pairs.is_empty() {
        return Err(EngineError::CalibrationError(format!(
            "no matching beads found between '{}' and '{}' within {} px",
            ref_channel, target_channel, config.max_match_distance_px
        )));
    }
    let coarse_dx = median_f64(
        &initial_pairs
            .iter()
            .map(|&(ri, si)| sec_beads[si].centroid_xyz[0] - ref_beads[ri].centroid_xyz[0])
            .collect::<Vec<_>>(),
    )
    .unwrap_or(0.0);
    let coarse_dy = median_f64(
        &initial_pairs
            .iter()
            .map(|&(ri, si)| sec_beads[si].centroid_xyz[1] - ref_beads[ri].centroid_xyz[1])
            .collect::<Vec<_>>(),
    )
    .unwrap_or(0.0);
    let coarse_dz = median_f64(
        &initial_pairs
            .iter()
            .map(|&(ri, si)| sec_beads[si].centroid_xyz[2] - ref_beads[ri].centroid_xyz[2])
            .collect::<Vec<_>>(),
    )
    .unwrap_or(0.0);

    // Pass 2: refined pairing centered around the coarse shift.
    let mut pairs = match_bead_pairs(
        ref_beads,
        sec_beads,
        [coarse_dx, coarse_dy, coarse_dz],
        max_d2,
    );
    if pairs.is_empty() {
        pairs = initial_pairs;
    }

    let center_px = [
        (config.width.saturating_sub(1) as f64) * 0.5,
        (config.height.saturating_sub(1) as f64) * 0.5,
        (config.depth.saturating_sub(1) as f64) * 0.5,
    ];
    let scale_xy = ((config.width.max(config.height).max(2) - 1) as f64 * 0.5).max(1.0);
    let scale_z = ((config.depth.max(2) - 1) as f64 * 0.5).max(1.0);
    let scale_px = [scale_xy, scale_xy, scale_z];

    let fit_once =
        |pair_indices: &[(usize, usize)]| -> (ChromaticModelOrder, [f64; 6], [f64; 6], [f64; 6]) {
            let n = pair_indices.len();
            let mut us = Vec::with_capacity(n);
            let mut vs = Vec::with_capacity(n);
            let mut ws = Vec::with_capacity(n);
            let mut r2s = Vec::with_capacity(n);
            let mut dxs = Vec::with_capacity(n);
            let mut dys = Vec::with_capacity(n);
            let mut dzs = Vec::with_capacity(n);

            for &(ri, si) in pair_indices {
                let r = ref_beads[ri].centroid_xyz;
                let s = sec_beads[si].centroid_xyz;
                let u = (r[0] - center_px[0]) / scale_px[0];
                let v = (r[1] - center_px[1]) / scale_px[1];
                let w = (r[2] - center_px[2]) / scale_px[2];
                us.push(u);
                vs.push(v);
                ws.push(w);
                r2s.push(u * u + v * v);
                dxs.push(s[0] - r[0]);
                dys.push(s[1] - r[1]);
                dzs.push(s[2] - r[2]);
            }

            let u_spread = mean_std_f64(&us).map(|(_, sd)| sd).unwrap_or(0.0);
            let v_spread = mean_std_f64(&vs).map(|(_, sd)| sd).unwrap_or(0.0);
            let w_spread = mean_std_f64(&ws).map(|(_, sd)| sd).unwrap_or(0.0);
            let r2_spread = mean_std_f64(&r2s).map(|(_, sd)| sd).unwrap_or(0.0);

            let has_u = u_spread > 1e-3;
            let has_v = v_spread > 1e-3;
            let has_w = config.depth > 1 && w_spread > 1e-3;
            let has_r2 = r2_spread > 1e-3;

            let order = if n >= 8 && has_u && has_v && has_r2 {
                ChromaticModelOrder::AffineQuadraticRadial
            } else if n >= 5 && (has_u || has_v) {
                ChromaticModelOrder::Affine
            } else {
                ChromaticModelOrder::Translation
            };

            let active_x = match order {
                ChromaticModelOrder::Translation => [true, false, false, false, false, false],
                ChromaticModelOrder::Affine => [true, has_u, has_v, has_w, false, false],
                ChromaticModelOrder::AffineQuadraticRadial => {
                    [true, has_u, has_v, has_w, has_r2, has_u && has_r2]
                }
            };
            let active_y = match order {
                ChromaticModelOrder::Translation => [true, false, false, false, false, false],
                ChromaticModelOrder::Affine => [true, has_u, has_v, has_w, false, false],
                ChromaticModelOrder::AffineQuadraticRadial => {
                    [true, has_u, has_v, has_w, has_r2, has_v && has_r2]
                }
            };
            let active_z = match order {
                ChromaticModelOrder::Translation => [true, false, false, false, false, false],
                ChromaticModelOrder::Affine => [true, has_u, has_v, has_w, false, false],
                ChromaticModelOrder::AffineQuadraticRadial => {
                    [true, has_u, has_v, has_w, has_r2, has_w && has_r2]
                }
            };

            let mut design_x = Vec::with_capacity(n);
            let mut design_y = Vec::with_capacity(n);
            let mut design_z = Vec::with_capacity(n);
            for i in 0..n {
                let (u, v, w, r2) = (us[i], vs[i], ws[i], r2s[i]);
                design_x.push([1.0, u, v, w, r2, u * r2]);
                design_y.push([1.0, u, v, w, r2, v * r2]);
                design_z.push([1.0, u, v, w, r2, w * r2]);
            }

            let cx = solve_masked_poly6(&design_x, &dxs, &active_x);
            let cy = solve_masked_poly6(&design_y, &dys, &active_y);
            let cz = solve_masked_poly6(&design_z, &dzs, &active_z);
            (order, cx, cy, cz)
        };

    let (mut order, mut coeff_x, mut coeff_y, mut coeff_z) = fit_once(&pairs);

    // One robust outlier-pruning pass when sufficient beads exist.
    if pairs.len() >= 6 {
        let mut resid_mags = Vec::with_capacity(pairs.len());
        for &(ri, si) in &pairs {
            let r = ref_beads[ri].centroid_xyz;
            let s = sec_beads[si].centroid_xyz;
            let u = (r[0] - center_px[0]) / scale_px[0];
            let v = (r[1] - center_px[1]) / scale_px[1];
            let w = (r[2] - center_px[2]) / scale_px[2];
            let r2 = u * u + v * v;
            let px = dot6(&coeff_x, &[1.0, u, v, w, r2, u * r2]);
            let py = dot6(&coeff_y, &[1.0, u, v, w, r2, v * r2]);
            let pz = dot6(&coeff_z, &[1.0, u, v, w, r2, w * r2]);
            let ex = (s[0] - r[0]) - px;
            let ey = (s[1] - r[1]) - py;
            let ez = (s[2] - r[2]) - pz;
            resid_mags.push(det_sqrt(ex * ex + ey * ey + ez * ez));
        }
        let med_r = median_f64(&resid_mags).unwrap_or(0.0);
        let mad_r = mad_sigma_f64(&resid_mags).unwrap_or(0.0);
        let cutoff = (med_r + 4.0 * mad_r).max(1.5);
        let filtered: Vec<(usize, usize)> = pairs
            .iter()
            .zip(resid_mags.iter())
            .filter(|&(_, &rm)| rm <= cutoff)
            .map(|(&p, _)| p)
            .collect();
        if filtered.len() >= 3 && filtered.len() < pairs.len() {
            pairs = filtered;
            let refit = fit_once(&pairs);
            order = refit.0;
            coeff_x = refit.1;
            coeff_y = refit.2;
            coeff_z = refit.3;
        }
    }

    let mut model = ChromaticShiftModel {
        reference_channel: ref_channel.to_string(),
        target_channel: target_channel.to_string(),
        voxel_size_um: config.voxel_size_um,
        center_px,
        scale_px,
        model_order: order,
        coeff_x,
        coeff_y,
        coeff_z,
        matched_beads: pairs.len(),
        mean_shift_px: [0.0; 3],
        mean_shift_nm: [0.0; 3],
        pre_correction_rms_px: 0.0,
        pre_correction_rms_nm: 0.0,
        residual_rms_px: 0.0,
        residual_rms_nm: 0.0,
        residual_axis_rms_nm: [0.0; 3],
        max_residual_nm: 0.0,
        matched_pairs: Vec::with_capacity(pairs.len()),
    };

    let mut sum_s = [NeumaierSum::new(); 3];
    let mut pre_sq_px = NeumaierSum::new();
    let mut pre_sq_nm = NeumaierSum::new();
    let mut res_sq_px = NeumaierSum::new();
    let mut res_sq_nm = NeumaierSum::new();
    let mut res_axis_sq_nm = [NeumaierSum::new(); 3];
    let mut max_res_nm = 0.0_f64;

    let nm_scale = [
        config.voxel_size_um[0] * 1000.0,
        config.voxel_size_um[1] * 1000.0,
        config.voxel_size_um[2] * 1000.0,
    ];

    for &(ri, si) in &pairs {
        let r = ref_beads[ri].centroid_xyz;
        let s = sec_beads[si].centroid_xyz;
        let measured = [s[0] - r[0], s[1] - r[1], s[2] - r[2]];
        let pred = model.predict_shift_px(r[0], r[1], r[2]);
        let resid = [
            measured[0] - pred[0],
            measured[1] - pred[1],
            measured[2] - pred[2],
        ];
        for a in 0..3 {
            sum_s[a].add(measured[a]);
        }
        pre_sq_px
            .add(measured[0] * measured[0] + measured[1] * measured[1] + measured[2] * measured[2]);
        let pm0 = measured[0] * nm_scale[0];
        let pm1 = measured[1] * nm_scale[1];
        let pm2 = measured[2] * nm_scale[2];
        pre_sq_nm.add(pm0 * pm0 + pm1 * pm1 + pm2 * pm2);

        res_sq_px.add(resid[0] * resid[0] + resid[1] * resid[1] + resid[2] * resid[2]);
        let rn0 = resid[0] * nm_scale[0];
        let rn1 = resid[1] * nm_scale[1];
        let rn2 = resid[2] * nm_scale[2];
        let r_nm_sq = rn0 * rn0 + rn1 * rn1 + rn2 * rn2;
        res_sq_nm.add(r_nm_sq);
        res_axis_sq_nm[0].add(rn0 * rn0);
        res_axis_sq_nm[1].add(rn1 * rn1);
        res_axis_sq_nm[2].add(rn2 * rn2);
        let r_nm = det_sqrt(r_nm_sq);
        if r_nm > max_res_nm {
            max_res_nm = r_nm;
        }
        model.matched_pairs.push(ChromaticMatchedPair {
            ref_xyz: r,
            sec_xyz: s,
            measured_shift_px: measured,
            residual_px: resid,
            residual_nm: r_nm,
        });
    }

    let inv_n = 1.0 / (pairs.len() as f64);
    for a in 0..3 {
        model.mean_shift_px[a] = sum_s[a].total() * inv_n;
        model.mean_shift_nm[a] = model.mean_shift_px[a] * nm_scale[a];
        model.residual_axis_rms_nm[a] = det_sqrt(res_axis_sq_nm[a].total() * inv_n);
    }
    model.pre_correction_rms_px = det_sqrt(pre_sq_px.total() * inv_n);
    model.pre_correction_rms_nm = det_sqrt(pre_sq_nm.total() * inv_n);
    model.residual_rms_px = det_sqrt(res_sq_px.total() * inv_n);
    model.residual_rms_nm = det_sqrt(res_sq_nm.total() * inv_n);
    model.max_residual_nm = max_res_nm;

    Ok(model)
}

fn match_bead_pairs(
    ref_beads: &[DetectedBead3D],
    sec_beads: &[DetectedBead3D],
    coarse_shift: [f64; 3],
    max_d2: f64,
) -> Vec<(usize, usize)> {
    let mut best_for_ref: Vec<Option<(usize, f64)>> = vec![None; ref_beads.len()];
    let mut best_for_sec: Vec<Option<(usize, f64)>> = vec![None; sec_beads.len()];

    for (ri, rb) in ref_beads.iter().enumerate() {
        let tx = rb.centroid_xyz[0] + coarse_shift[0];
        let ty = rb.centroid_xyz[1] + coarse_shift[1];
        let tz = rb.centroid_xyz[2] + coarse_shift[2];
        for (si, sb) in sec_beads.iter().enumerate() {
            let dx = sb.centroid_xyz[0] - tx;
            let dy = sb.centroid_xyz[1] - ty;
            let dz = sb.centroid_xyz[2] - tz;
            let d2 = dx * dx + dy * dy + dz * dz;
            if d2 <= max_d2 {
                if best_for_ref[ri].is_none_or(|(_, bd)| d2 < bd) {
                    best_for_ref[ri] = Some((si, d2));
                }
                if best_for_sec[si].is_none_or(|(_, bd)| d2 < bd) {
                    best_for_sec[si] = Some((ri, d2));
                }
            }
        }
    }

    let mut pairs = Vec::new();
    for (ri, m) in best_for_ref.iter().enumerate() {
        if let Some((si, _)) = *m {
            if let Some((back_ri, _)) = best_for_sec[si] {
                if back_ri == ri {
                    pairs.push((ri, si));
                }
            }
        }
    }
    pairs
}

fn solve_masked_poly6(design: &[[f64; 6]], target: &[f64], active: &[bool; 6]) -> [f64; 6] {
    let mut active_idx = Vec::with_capacity(6);
    for (j, &is_act) in active.iter().enumerate() {
        if is_act {
            active_idx.push(j);
        }
    }
    let m = active_idx.len();
    if m == 0 || target.is_empty() {
        return [0.0; 6];
    }

    let mut ata = vec![0.0_f64; m * m];
    let mut atb = vec![0.0_f64; m];
    for r in 0..m {
        let jr = active_idx[r];
        let mut b_acc = NeumaierSum::new();
        for (row, &y) in design.iter().zip(target.iter()) {
            b_acc.add(row[jr] * y);
        }
        atb[r] = b_acc.total();
        for c in r..m {
            let jc = active_idx[c];
            let mut a_acc = NeumaierSum::new();
            for row in design {
                a_acc.add(row[jr] * row[jc]);
            }
            let val = a_acc.total();
            ata[r * m + c] = val;
            ata[c * m + r] = val;
        }
        // Zero ridge on intercept (index 0); tiny Tikhonov regularization on higher-order terms.
        if jr > 0 {
            ata[r * m + r] += 1e-10;
        }
    }

    let mut out = [0.0_f64; 6];
    if let Some(sol) = solve_linear_system(&mut ata, &mut atb, m) {
        for (k, &j) in active_idx.iter().enumerate() {
            out[j] = sol[k];
        }
    } else {
        // Fallback to pure mean translation.
        let mut acc = NeumaierSum::new();
        acc.add_slice(target);
        out[0] = acc.total() / (target.len() as f64);
    }
    out
}

// ===========================================================================
// 2. Camera Photon-Transfer Calibration (PTC & Single-Image Gain)
// ===========================================================================

/// Detected hot pixel from dark-frame or single-image spatial outlier analysis.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HotPixel {
    pub x: usize,
    pub y: usize,
    pub dark_mean_adu: f64,
    pub dark_std_adu: f64,
    pub z_score: f64,
}

/// One exposure level in a multi-frame Photon Transfer Curve (PTC).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtcPoint {
    pub label: String,
    pub mean_adu: f64,
    pub signal_adu: f64,
    pub temporal_variance_adu2: f64,
    pub frame_count: usize,
    pub saturated_fraction: f64,
    pub included_in_fit: bool,
}

/// Flat-field frame series captured at a single illumination/exposure level.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtcFlatExposure {
    pub label: String,
    pub frames: Vec<Vec<f64>>,
}

/// Configuration for multi-frame EMVA 1288 / Janesick PTC calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PtcCalibrationConfig {
    pub width: usize,
    pub height: usize,
    pub saturation_adu: f64,
    pub max_saturated_fraction: f64,
    pub hot_pixel_sigma: f64,
    pub quantum_efficiency: f64,
}

impl Default for PtcCalibrationConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            saturation_adu: 65535.0,
            max_saturated_fraction: 0.01,
            hot_pixel_sigma: 6.0,
            quantum_efficiency: 1.0,
        }
    }
}

/// Configuration for single-image Poisson-Gaussian local mean-vs-variance gain estimation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SingleImageGainConfig {
    pub width: usize,
    pub height: usize,
    pub tile_size: usize,
    pub known_dark_offset_adu: Option<f64>,
    pub saturation_adu: f64,
    pub hot_pixel_sigma: f64,
    pub quantum_efficiency: f64,
}

impl Default for SingleImageGainConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            tile_size: 16,
            known_dark_offset_adu: None,
            saturation_adu: 65535.0,
            hot_pixel_sigma: 6.0,
            quantum_efficiency: 1.0,
        }
    }
}

/// Source method used to derive `CameraCalibration`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CameraCalibrationMethod {
    MultiFramePtc,
    SingleImageRegression,
}

/// Calibrated camera sensor noise and conversion parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CameraCalibration {
    /// Conversion gain in electrons per ADU (`e-/ADU`).
    pub gain_e_per_adu: f64,
    /// Inverse conversion gain / sensitivity in `ADU/e-` (`1 / gain_e_per_adu`).
    pub sensitivity_adu_per_e: f64,
    /// Readout noise standard deviation in electrons (`e-`).
    pub read_noise_e: f64,
    /// Readout noise standard deviation in ADU.
    pub read_noise_adu: f64,
    /// Camera dark baseline offset in ADU.
    pub dark_offset_adu: f64,
    /// Sensor quantum efficiency in `(0, 1]` (`1.0` reports photoelectrons).
    pub quantum_efficiency: f64,
    /// Coefficient of determination `R^2` of the linear variance-vs-signal regression.
    pub linearity_r_squared: f64,
    /// Coordinates and statistics of detected hot pixels.
    pub hot_pixels: Vec<HotPixel>,
    /// Empirical PTC points (`dark` + flat exposure levels or intensity bins).
    pub ptc_curve: Vec<PtcPoint>,
    pub method: CameraCalibrationMethod,
}

/// Calibrated photon image with per-pixel shot + read noise 1-sigma uncertainty.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PhotonConversionResult {
    pub photons: Vec<f64>,
    pub uncertainty_photons: Vec<f64>,
    pub total_photons: f64,
    pub mean_photons: f64,
    pub mean_snr: f64,
    pub negative_pixel_count: usize,
}

/// Calibrate camera gain (`e-/ADU`), read noise (`e-`), dark offset (`ADU`), and hot pixels
/// from dark frames and one or more flat-field illumination series using EMVA 1288 temporal
/// variance (immune to spatial vignetting and PRNU fixed-pattern noise).
pub fn calibrate_camera_ptc(
    dark_frames: &[Vec<f64>],
    flat_series: &[PtcFlatExposure],
    config: &PtcCalibrationConfig,
) -> EngineResult<CameraCalibration> {
    let n_pix = checked_plane_len(config.width, config.height)?;
    validate_qe(config.quantum_efficiency)?;
    if !config.saturation_adu.is_finite() || config.saturation_adu <= 0.0 {
        return Err(EngineError::InvalidInput(
            "saturation_adu must be finite and > 0".into(),
        ));
    }
    if !config.hot_pixel_sigma.is_finite() || config.hot_pixel_sigma <= 0.0 {
        return Err(EngineError::InvalidInput(
            "hot_pixel_sigma must be finite and > 0".into(),
        ));
    }
    if flat_series.is_empty() {
        return Err(EngineError::EmptyData(
            "calibrate_camera_ptc requires at least one flat exposure series".into(),
        ));
    }
    for (idx, f) in dark_frames.iter().enumerate() {
        if f.len() != n_pix {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{}x{} ({n_pix})", config.width, config.height),
                actual: format!("dark_frame[{idx}] len={}", f.len()),
            });
        }
    }
    for exp in flat_series {
        if exp.frames.len() < 2 {
            return Err(EngineError::InvalidInput(format!(
                "flat exposure '{}' requires >= 2 frames for temporal variance",
                exp.label
            )));
        }
        for (idx, f) in exp.frames.iter().enumerate() {
            if f.len() != n_pix {
                return Err(EngineError::DimensionMismatch {
                    expected: format!("{}x{} ({n_pix})", config.width, config.height),
                    actual: format!("flat '{}'[{}] len={}", exp.label, idx, f.len()),
                });
            }
        }
    }

    let mut hot_mask = vec![false; n_pix];
    let mut hot_pixels = Vec::new();
    let mut dark_offset_adu = 0.0_f64;
    let mut dark_temporal_var: Option<f64> = None;
    let mut ptc_curve = Vec::with_capacity(flat_series.len() + 1);

    if !dark_frames.is_empty() {
        let (dark_mean, dark_var) = pixelwise_temporal_mean_var(dark_frames, n_pix)?;
        dark_offset_adu = median_f64(&dark_mean).unwrap_or(0.0);
        let spatial_sigma = mad_sigma_f64(&dark_mean).unwrap_or(0.0);
        let temporal_sigma = if dark_frames.len() >= 2 {
            det_sqrt(median_f64(&dark_var).unwrap_or(0.0).max(0.0))
        } else {
            0.0
        };
        let scale = spatial_sigma.max(temporal_sigma).max(1e-6);

        for idx in 0..n_pix {
            let z = (dark_mean[idx] - dark_offset_adu) / scale;
            if z > config.hot_pixel_sigma {
                hot_mask[idx] = true;
                hot_pixels.push(HotPixel {
                    x: idx % config.width,
                    y: idx / config.width,
                    dark_mean_adu: dark_mean[idx],
                    dark_std_adu: det_sqrt(dark_var[idx].max(0.0)),
                    z_score: z,
                });
            }
        }

        // Recompute dark offset & temporal variance excluding hot pixels.
        let mut mean_acc = NeumaierSum::new();
        let mut var_acc = NeumaierSum::new();
        let mut valid_cnt = 0usize;
        for idx in 0..n_pix {
            if !hot_mask[idx] {
                mean_acc.add(dark_mean[idx]);
                var_acc.add(dark_var[idx]);
                valid_cnt += 1;
            }
        }
        if valid_cnt > 0 {
            dark_offset_adu = mean_acc.total() / (valid_cnt as f64);
            if dark_frames.len() >= 2 {
                let d_var = var_acc.total() / (valid_cnt as f64);
                dark_temporal_var = Some(d_var);
                ptc_curve.push(PtcPoint {
                    label: "dark".to_string(),
                    mean_adu: dark_offset_adu,
                    signal_adu: 0.0,
                    temporal_variance_adu2: d_var,
                    frame_count: dark_frames.len(),
                    saturated_fraction: 0.0,
                    included_in_fit: true,
                });
            }
        }
    }

    let sat_thresh = config.saturation_adu - 0.5;
    for exp in flat_series {
        let (f_mean, f_var) = pixelwise_temporal_mean_var(&exp.frames, n_pix)?;
        let mut sat_count = 0usize;
        let mut mean_acc = NeumaierSum::new();
        let mut var_acc = NeumaierSum::new();
        let mut valid_cnt = 0usize;
        for idx in 0..n_pix {
            if hot_mask[idx] {
                continue;
            }
            let is_sat = exp.frames.iter().any(|fr| fr[idx] >= sat_thresh);
            if is_sat {
                sat_count += 1;
                continue;
            }
            mean_acc.add(f_mean[idx]);
            var_acc.add(f_var[idx]);
            valid_cnt += 1;
        }
        let non_hot = (n_pix - hot_pixels.len()).max(1);
        let sat_frac = (sat_count as f64) / (non_hot as f64);
        let mean_adu = if valid_cnt > 0 {
            mean_acc.total() / (valid_cnt as f64)
        } else {
            config.saturation_adu
        };
        let temp_var = if valid_cnt > 0 {
            var_acc.total() / (valid_cnt as f64)
        } else {
            0.0
        };
        let signal_adu = mean_adu - dark_offset_adu;
        let included =
            valid_cnt > 0 && sat_frac <= config.max_saturated_fraction && signal_adu > 0.0;
        ptc_curve.push(PtcPoint {
            label: exp.label.clone(),
            mean_adu,
            signal_adu,
            temporal_variance_adu2: temp_var,
            frame_count: exp.frames.len(),
            saturated_fraction: sat_frac,
            included_in_fit: included,
        });
    }

    // Fit Var_ADU = slope * signal_adu + intercept, where slope = 1 / gain_e_per_adu.
    let fit_points: Vec<&PtcPoint> = ptc_curve.iter().filter(|p| p.included_in_fit).collect();
    if fit_points.len() < 2 {
        return Err(EngineError::CalibrationError(
            "insufficient unsaturated PTC levels (need >= 2 points including dark)".into(),
        ));
    }

    let (slope, intercept, r_squared) = if let Some(d_var) = dark_temporal_var {
        // Anchor intercept at high-DOF dark frame temporal variance.
        let mut num = NeumaierSum::new();
        let mut den = NeumaierSum::new();
        for p in &fit_points {
            if p.signal_adu > 0.0 {
                num.add(p.signal_adu * (p.temporal_variance_adu2 - d_var));
                den.add(p.signal_adu * p.signal_adu);
            }
        }
        if den.total() <= 1e-12 {
            return Err(EngineError::CalibrationError(
                "PTC flat exposures have zero signal above dark offset".into(),
            ));
        }
        let m = num.total() / den.total();
        let r2 = compute_r_squared(
            &fit_points
                .iter()
                .map(|p| (p.signal_adu, p.temporal_variance_adu2))
                .collect::<Vec<_>>(),
            m,
            d_var,
        );
        (m, d_var, r2)
    } else {
        let pts: Vec<(f64, f64)> = fit_points
            .iter()
            .map(|p| (p.signal_adu, p.temporal_variance_adu2))
            .collect();
        ols_line(&pts)?
    };

    if !slope.is_finite() || slope <= 1e-12 {
        return Err(EngineError::CalibrationError(format!(
            "non-positive PTC slope ({slope}); cannot recover photon-transfer gain"
        )));
    }

    let gain_e_per_adu = 1.0 / slope;
    let read_noise_adu = det_sqrt(intercept.max(0.0));
    let read_noise_e = gain_e_per_adu * read_noise_adu;

    Ok(CameraCalibration {
        gain_e_per_adu,
        sensitivity_adu_per_e: slope,
        read_noise_e,
        read_noise_adu,
        dark_offset_adu,
        quantum_efficiency: config.quantum_efficiency,
        linearity_r_squared: r_squared,
        hot_pixels,
        ptc_curve,
        method: CameraCalibrationMethod::MultiFramePtc,
    })
}

/// Estimate camera gain (`e-/ADU`), read noise (`e-`), dark offset (`ADU`), and hot pixels from
/// a **single** 2D image using local mean vs. variance-preserving 2x2 diagonal Haar high-pass
/// Poisson-Gaussian regression with edge-tile rejection and Huber IRLS.
pub fn estimate_single_image_gain(
    image: &[f64],
    config: &SingleImageGainConfig,
) -> EngineResult<CameraCalibration> {
    let n_pix = checked_plane_len(config.width, config.height)?;
    if image.len() != n_pix {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{}x{} ({n_pix})", config.width, config.height),
            actual: image.len().to_string(),
        });
    }
    validate_qe(config.quantum_efficiency)?;
    if config.tile_size < 4 {
        return Err(EngineError::InvalidInput("tile_size must be >= 4".into()));
    }
    if config.width < config.tile_size * 2 || config.height < config.tile_size * 2 {
        return Err(EngineError::InvalidInput(
            "image dimensions must accommodate at least 2x2 tiles".into(),
        ));
    }
    for (i, &v) in image.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "non-finite pixel at index {i}"
            )));
        }
    }

    let w = config.width;
    let h = config.height;
    let sat_thresh = config.saturation_adu - 0.5;

    // 1. Detect isolated hot pixels via local 8-neighbor median residual.
    let mut residuals = Vec::with_capacity(n_pix);
    let mut nbr_buf = [0.0_f64; 8];
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            nbr_buf[0] = image[(y - 1) * w + (x - 1)];
            nbr_buf[1] = image[(y - 1) * w + x];
            nbr_buf[2] = image[(y - 1) * w + (x + 1)];
            nbr_buf[3] = image[y * w + (x - 1)];
            nbr_buf[4] = image[y * w + (x + 1)];
            nbr_buf[5] = image[(y + 1) * w + (x - 1)];
            nbr_buf[6] = image[(y + 1) * w + x];
            nbr_buf[7] = image[(y + 1) * w + (x + 1)];
            nbr_buf.sort_by(|a, b| a.total_cmp(b));
            let med = 0.5 * (nbr_buf[3] + nbr_buf[4]);
            residuals.push((idx, image[idx] - med, med));
        }
    }
    let res_vals: Vec<f64> = residuals.iter().map(|r| r.1).collect();
    let res_sigma = mad_sigma_f64(&res_vals).unwrap_or(0.0).max(1e-6);

    let mut hot_mask = vec![false; n_pix];
    let mut hot_pixels = Vec::new();
    for &(idx, diff, med) in &residuals {
        let z = diff / res_sigma;
        if z > config.hot_pixel_sigma && diff > 4.0 * res_sigma {
            hot_mask[idx] = true;
            hot_pixels.push(HotPixel {
                x: idx % w,
                y: idx / w,
                dark_mean_adu: image[idx],
                dark_std_adu: det_fabs(image[idx] - med),
                z_score: z,
            });
        }
    }

    // 2. Partition into tiles and compute local mean and variance-preserving 2x2 diagonal Haar
    //    high-pass variance (annihilates constant offsets and linear spatial illumination ramps).
    let ts = config.tile_size;
    let nx = w / ts;
    let ny = h / ts;
    let mut tile_stats: Vec<(f64, f64, f64)> = Vec::with_capacity(nx * ny);

    for ty in 0..ny {
        let y0 = ty * ts;
        let y1 = y0 + ts;
        for tx in 0..nx {
            let x0 = tx * ts;
            let x1 = x0 + ts;

            let mut mean_acc = NeumaierSum::new();
            let mut mean_cnt = 0usize;
            let mut sat_cnt = 0usize;
            for y in y0..y1 {
                let row = y * w;
                for x in x0..x1 {
                    let idx = row + x;
                    if hot_mask[idx] {
                        continue;
                    }
                    let v = image[idx];
                    if v >= sat_thresh {
                        sat_cnt += 1;
                        continue;
                    }
                    mean_acc.add(v);
                    mean_cnt += 1;
                }
            }
            if mean_cnt < (ts * ts) / 2 || sat_cnt > 0 {
                continue;
            }
            let tile_mean = mean_acc.total() / (mean_cnt as f64);

            // 2x2 diagonal Haar kernel H = 0.5 * [[+1, -1], [-1, +1]]: sum(H) = 0, sum(H^2) = 1.
            let mut sq_acc = NeumaierSum::new();
            let mut haar_abs = Vec::with_capacity((ts - 1) * (ts - 1));
            for y in y0..(y1 - 1) {
                let r0 = y * w;
                let r1 = (y + 1) * w;
                for x in x0..(x1 - 1) {
                    let i00 = r0 + x;
                    let i01 = r0 + x + 1;
                    let i10 = r1 + x;
                    let i11 = r1 + x + 1;
                    if hot_mask[i00] || hot_mask[i01] || hot_mask[i10] || hot_mask[i11] {
                        continue;
                    }
                    let h_val = 0.5 * (image[i00] - image[i01] - image[i10] + image[i11]);
                    sq_acc.add(h_val * h_val);
                    haar_abs.push(det_fabs(h_val));
                }
            }
            if haar_abs.len() < 9 {
                continue;
            }
            let var_mean = sq_acc.total() / (haar_abs.len() as f64);
            let med_abs = median_f64(&haar_abs).unwrap_or(0.0);
            let mad_sigma = 1.482_602_218_505_602 * med_abs;
            let var_mad = mad_sigma * mad_sigma;
            // Reject tiles corrupted by sharp step edges / high-curvature structures.
            if var_mad > 1e-12 && var_mean > 2.5 * var_mad {
                continue;
            }
            tile_stats.push((tile_mean, var_mean, var_mad));
        }
    }

    if tile_stats.len() < 4 {
        return Err(EngineError::CalibrationError(
            "insufficient smooth non-saturated tiles for single-image gain estimation".into(),
        ));
    }

    let dark_offset_adu = match config.known_dark_offset_adu {
        Some(off) => {
            if !off.is_finite() {
                return Err(EngineError::InvalidInput(
                    "known_dark_offset_adu must be finite".into(),
                ));
            }
            off
        }
        None => {
            let means: Vec<f64> = tile_stats.iter().map(|t| t.0).collect();
            percentile_f64(&means, 2.0).unwrap_or(0.0).max(0.0)
        }
    };

    // Fit Var = slope * (mean - dark_offset) + intercept using Huber IRLS.
    let pts: Vec<(f64, f64)> = tile_stats
        .iter()
        .map(|&(m, v, _)| (m - dark_offset_adu, v))
        .collect();
    let (slope, intercept, r_squared) = huber_irls_line(&pts)?;

    if !slope.is_finite() || slope <= 1e-12 {
        return Err(EngineError::CalibrationError(format!(
            "single-image regression produced non-positive slope ({slope}); image may lack intensity dynamic range"
        )));
    }

    let gain_e_per_adu = 1.0 / slope;
    let read_noise_adu = det_sqrt(intercept.max(0.0));
    let read_noise_e = gain_e_per_adu * read_noise_adu;

    // Bin tiles into up to 8 deterministic intensity quantiles for the diagnostic PTC curve.
    let mut sorted_tiles = tile_stats;
    sorted_tiles.sort_by(|a, b| a.0.total_cmp(&b.0));
    let n_bins = 8.min(sorted_tiles.len());
    let mut ptc_curve = Vec::with_capacity(n_bins);
    for b in 0..n_bins {
        let lo = (b * sorted_tiles.len()) / n_bins;
        let hi = ((b + 1) * sorted_tiles.len()) / n_bins;
        if hi <= lo {
            continue;
        }
        let mut m_acc = NeumaierSum::new();
        let mut v_acc = NeumaierSum::new();
        for &(m, v, _) in &sorted_tiles[lo..hi] {
            m_acc.add(m);
            v_acc.add(v);
        }
        let cnt = (hi - lo) as f64;
        let mean_adu = m_acc.total() / cnt;
        ptc_curve.push(PtcPoint {
            label: format!("bin_{}", b + 1),
            mean_adu,
            signal_adu: mean_adu - dark_offset_adu,
            temporal_variance_adu2: v_acc.total() / cnt,
            frame_count: 1,
            saturated_fraction: 0.0,
            included_in_fit: true,
        });
    }

    Ok(CameraCalibration {
        gain_e_per_adu,
        sensitivity_adu_per_e: slope,
        read_noise_e,
        read_noise_adu,
        dark_offset_adu,
        quantum_efficiency: config.quantum_efficiency,
        linearity_r_squared: r_squared,
        hot_pixels,
        ptc_curve,
        method: CameraCalibrationMethod::SingleImageRegression,
    })
}

/// Convert a raw ADU image or volume to calibrated photons using `CameraCalibration`,
/// propagating exact per-pixel Poisson shot noise + Gaussian read noise uncertainty.
pub fn convert_adu_to_photons(
    adu_image: &[f64],
    calibration: &CameraCalibration,
) -> EngineResult<PhotonConversionResult> {
    if adu_image.is_empty() {
        return Err(EngineError::EmptyData(
            "convert_adu_to_photons received empty image".into(),
        ));
    }
    if !calibration.gain_e_per_adu.is_finite() || calibration.gain_e_per_adu <= 0.0 {
        return Err(EngineError::CalibrationError(
            "gain_e_per_adu must be finite and > 0".into(),
        ));
    }
    if !calibration.read_noise_e.is_finite() || calibration.read_noise_e < 0.0 {
        return Err(EngineError::CalibrationError(
            "read_noise_e must be finite and >= 0".into(),
        ));
    }
    if !calibration.dark_offset_adu.is_finite() {
        return Err(EngineError::CalibrationError(
            "dark_offset_adu must be finite".into(),
        ));
    }
    validate_qe(calibration.quantum_efficiency)?;

    let g = calibration.gain_e_per_adu;
    let inv_qe = 1.0 / calibration.quantum_efficiency;
    let rn2 = calibration.read_noise_e * calibration.read_noise_e;
    let offset = calibration.dark_offset_adu;

    let mut photons = Vec::with_capacity(adu_image.len());
    let mut uncertainty_photons = Vec::with_capacity(adu_image.len());
    let mut total_acc = NeumaierSum::new();
    let mut snr_acc = NeumaierSum::new();
    let mut negative_pixel_count = 0usize;

    for (i, &adu) in adu_image.iter().enumerate() {
        if !adu.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "non-finite ADU value at index {i}"
            )));
        }
        let electrons = (adu - offset) * g;
        if electrons < 0.0 {
            negative_pixel_count += 1;
        }
        let ph = electrons * inv_qe;
        let sigma_e = det_sqrt(electrons.max(0.0) + rn2);
        let sigma_ph = sigma_e * inv_qe;
        photons.push(ph);
        uncertainty_photons.push(sigma_ph);
        total_acc.add(ph);
        if sigma_ph > 1e-12 {
            snr_acc.add(ph.max(0.0) / sigma_ph);
        }
    }

    let n = adu_image.len() as f64;
    let total_photons = total_acc.total();
    Ok(PhotonConversionResult {
        photons,
        uncertainty_photons,
        total_photons,
        mean_photons: total_photons / n,
        mean_snr: snr_acc.total() / n,
        negative_pixel_count,
    })
}

fn pixelwise_temporal_mean_var(
    frames: &[Vec<f64>],
    n_pix: usize,
) -> EngineResult<(Vec<f64>, Vec<f64>)> {
    let m = frames.len();
    if m == 0 {
        return Err(EngineError::EmptyData("empty frame stack".into()));
    }
    let mut means = vec![0.0_f64; n_pix];
    let mut vars = vec![0.0_f64; n_pix];
    let inv_m = 1.0 / (m as f64);

    for idx in 0..n_pix {
        let mut s = NeumaierSum::new();
        for f in frames {
            let v = f[idx];
            if !v.is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "non-finite pixel at index {idx}"
                )));
            }
            s.add(v);
        }
        let mu = s.total() * inv_m;
        means[idx] = mu;
        if m >= 2 {
            let mut sq = NeumaierSum::new();
            for f in frames {
                let d = f[idx] - mu;
                sq.add(d * d);
            }
            vars[idx] = sq.total() / ((m - 1) as f64);
        }
    }
    Ok((means, vars))
}

fn ols_line(pts: &[(f64, f64)]) -> EngineResult<(f64, f64, f64)> {
    if pts.len() < 2 {
        return Err(EngineError::CalibrationError(
            "linear regression requires >= 2 points".into(),
        ));
    }
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for &(x, y) in pts {
        sx.add(x);
        sy.add(y);
    }
    let n = pts.len() as f64;
    let mx = sx.total() / n;
    let my = sy.total() / n;

    let mut sxx = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    for &(x, y) in pts {
        let dx = x - mx;
        sxx.add(dx * dx);
        sxy.add(dx * (y - my));
    }
    let denom = sxx.total();
    if denom <= 1e-12 {
        return Err(EngineError::CalibrationError(
            "zero variance in predictor variable for linear regression".into(),
        ));
    }
    let slope = sxy.total() / denom;
    let intercept = my - slope * mx;
    let r2 = compute_r_squared(pts, slope, intercept);
    Ok((slope, intercept, r2))
}

fn huber_irls_line(pts: &[(f64, f64)]) -> EngineResult<(f64, f64, f64)> {
    let (mut slope, mut intercept, _) = ols_line(pts)?;
    let mut weights = vec![1.0_f64; pts.len()];

    for _iter in 0..8 {
        let mut resids = Vec::with_capacity(pts.len());
        for &(x, y) in pts {
            resids.push(y - (slope * x + intercept));
        }
        let scale = mad_sigma_f64(&resids).unwrap_or(0.0);
        if scale <= 1e-12 {
            break;
        }
        let k = 1.345 * scale;
        for (w, &r) in weights.iter_mut().zip(resids.iter()) {
            let ar = det_fabs(r);
            *w = if ar <= k { 1.0 } else { k / ar };
        }
        let mut w_sum = NeumaierSum::new();
        let mut wx = NeumaierSum::new();
        let mut wy = NeumaierSum::new();
        for (&(x, y), &w) in pts.iter().zip(weights.iter()) {
            w_sum.add(w);
            wx.add(w * x);
            wy.add(w * y);
        }
        let wt = w_sum.total();
        if wt <= 1e-12 {
            break;
        }
        let mx = wx.total() / wt;
        let my = wy.total() / wt;
        let mut sxx = NeumaierSum::new();
        let mut sxy = NeumaierSum::new();
        for (&(x, y), &w) in pts.iter().zip(weights.iter()) {
            let dx = x - mx;
            sxx.add(w * dx * dx);
            sxy.add(w * dx * (y - my));
        }
        if sxx.total() <= 1e-12 {
            break;
        }
        slope = sxy.total() / sxx.total();
        intercept = my - slope * mx;
    }

    let r2 = compute_r_squared(pts, slope, intercept);
    Ok((slope, intercept, r2))
}

fn compute_r_squared(pts: &[(f64, f64)], slope: f64, intercept: f64) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let mut sy = NeumaierSum::new();
    for &(_, y) in pts {
        sy.add(y);
    }
    let my = sy.total() / (pts.len() as f64);
    let mut ss_tot = NeumaierSum::new();
    let mut ss_res = NeumaierSum::new();
    for &(x, y) in pts {
        let dy = y - my;
        let r = y - (slope * x + intercept);
        ss_tot.add(dy * dy);
        ss_res.add(r * r);
    }
    let tot = ss_tot.total();
    if tot <= 1e-15 {
        1.0
    } else {
        (1.0 - ss_res.total() / tot).clamp(0.0, 1.0)
    }
}

// ===========================================================================
// 3. QUAREP-LiMi Microscope Health Passport & Pre-Quantification QC Gate
// ===========================================================================

/// Optical microscopy modality governing Nyquist sampling criteria.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MicroscopyModality {
    Widefield,
    Confocal,
    SpinningDisk,
    LightSheet,
}

/// Automated focus quality classification for an acquired FOV.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FocusVerdict {
    Sharp,
    Soft,
    OutOfFocus,
}

/// Severity classification for individual QC checks and remediations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub enum QcSeverity {
    Pass,
    Warning,
    Blocker,
}

/// Overall gate verdict controlling whether downstream quantification may proceed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QcGateVerdict {
    Approved,
    ApprovedWithWarnings,
    Blocked,
}

/// Functional category of an actionable QC remediation recommendation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum RemediationCategory {
    Focus,
    Sampling,
    DynamicRange,
    Illumination,
    Bleedthrough,
    ChromaticAlignment,
    OpticalResolution,
    CameraNoise,
}

/// Machine-readable, actionable remediation recommendation emitted by QC audits.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RemediationAction {
    pub category: RemediationCategory,
    pub severity: QcSeverity,
    pub code: String,
    pub summary: String,
    pub recommended_fix: String,
    pub measured_value: f64,
    pub threshold_value: f64,
}

/// Single channel input for pre-quantification acquisition QC audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcquisitionChannelInput {
    pub channel_id: String,
    pub emission_wavelength_nm: f64,
    /// Flattened 2D (`depth == 1`) or 3D (`depth > 1`) volume in Z-Y-X row-major order.
    pub volume: Vec<f64>,
}

/// Configuration & QUAREP-LiMi thresholds for `audit_acquisition_qc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcquisitionQcConfig {
    pub width: usize,
    pub height: usize,
    pub depth: usize,
    pub voxel_size_um: [f64; 3],
    pub numerical_aperture: f64,
    pub refractive_index: f64,
    pub modality: MicroscopyModality,
    pub bit_depth: u8,
    pub saturation_ceiling: Option<f64>,
    pub sharp_hf_energy_ratio: f64,
    pub oof_hf_energy_ratio: f64,
    pub sharp_tenengrad_norm: f64,
    pub oof_tenengrad_norm: f64,
    pub motion_blur_anisotropy_threshold: f64,
    pub debris_sigma_threshold: f64,
    pub debris_area_fraction_threshold: f64,
    pub nyquist_warn_ratio: f64,
    pub nyquist_blocker_ratio: f64,
    pub saturation_warn_fraction: f64,
    pub saturation_blocker_fraction: f64,
    pub min_effective_bit_depth: f64,
    pub illumination_warn_min_max: f64,
    pub illumination_blocker_min_max: f64,
    pub illumination_warn_cv: f64,
    pub illumination_blocker_cv: f64,
    pub bleedthrough_warn_r: f64,
    pub bleedthrough_warn_slope: f64,
    pub bleedthrough_blocker_r: f64,
    pub bleedthrough_blocker_slope: f64,
}

impl Default for AcquisitionQcConfig {
    fn default() -> Self {
        Self {
            width: 0,
            height: 0,
            depth: 1,
            voxel_size_um: [0.100, 0.100, 0.250],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            modality: MicroscopyModality::Widefield,
            bit_depth: 16,
            saturation_ceiling: None,
            sharp_hf_energy_ratio: 0.10,
            oof_hf_energy_ratio: 0.035,
            sharp_tenengrad_norm: 1.1,
            oof_tenengrad_norm: 0.45,
            motion_blur_anisotropy_threshold: 4.0,
            debris_sigma_threshold: 15.0,
            debris_area_fraction_threshold: 0.005,
            nyquist_warn_ratio: 1.05,
            nyquist_blocker_ratio: 1.50,
            saturation_warn_fraction: 0.001,
            saturation_blocker_fraction: 0.01,
            min_effective_bit_depth: 6.0,
            illumination_warn_min_max: 0.80,
            illumination_blocker_min_max: 0.60,
            illumination_warn_cv: 0.10,
            illumination_blocker_cv: 0.20,
            bleedthrough_warn_r: 0.85,
            bleedthrough_warn_slope: 0.15,
            bleedthrough_blocker_r: 0.95,
            bleedthrough_blocker_slope: 0.35,
        }
    }
}

/// Focus, motion-blur, and debris diagnostics for a FOV.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FocusAudit {
    pub verdict: FocusVerdict,
    pub severity: QcSeverity,
    pub best_focus_z: usize,
    /// Scale-invariant normalized variance `Var(I) / (Mean(I)^2 + eps)`.
    pub normalized_variance: f64,
    /// Mean squared Sobel gradient magnitude `mean(Gx^2 + Gy^2)`.
    pub tenengrad_raw: f64,
    /// Scale-invariant Tenengrad focus score `mean(Gx^2 + Gy^2) / (Var(I) + eps)`.
    pub tenengrad_normalized: f64,
    /// Nyquist-noise-floored 2D FFT high-frequency radial energy ratio.
    pub high_freq_energy_ratio: f64,
    /// Ratio of stronger to weaker orthogonal Sobel gradient energy (`>= 1.0`).
    pub motion_blur_anisotropy: f64,
    pub motion_blur_suspected: bool,
    pub debris_detected: bool,
    pub debris_fraction: f64,
}

/// Nyquist-Shannon lateral and axial sampling compliance audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NyquistAudit {
    pub voxel_xy_um: f64,
    pub voxel_z_um: f64,
    pub nyquist_xy_um: f64,
    pub nyquist_z_um: f64,
    pub xy_sampling_ratio: f64,
    pub z_sampling_ratio: f64,
    pub z_stack_evaluated: bool,
    pub severity: QcSeverity,
}

/// Bit-depth dynamic range and detector saturation audit.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SaturationAudit {
    pub nominal_bit_depth: u8,
    pub saturation_ceiling: f64,
    pub effective_bit_depth: f64,
    pub clipped_high_fraction: f64,
    pub clipped_low_fraction: f64,
    pub clipped_fraction: f64,
    pub dynamic_range_utilization: f64,
    pub severity: QcSeverity,
}

/// Quadrant illumination field flatness audit (QUAREP-LiMi WG1).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct IlluminationFlatnessAudit {
    /// Mean intensity of `[top_left, top_right, bottom_left, bottom_right]` quadrants.
    pub quadrant_means: [f64; 4],
    pub min_max_ratio: f64,
    pub quadrant_cv: f64,
    pub severity: QcSeverity,
}

/// Pairwise spectral bleedthrough / channel crosstalk diagnostic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpectralBleedthroughPair {
    pub source_channel: String,
    pub target_channel: String,
    pub pearson_r: f64,
    pub bleedthrough_slope: f64,
    pub high_intensity_overlap: f64,
    pub severity: QcSeverity,
}

/// Per-channel summary within an `AcquisitionQcReport`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelQcSummary {
    pub channel_id: String,
    pub emission_wavelength_nm: f64,
    pub focus: FocusAudit,
    pub nyquist: NyquistAudit,
    pub saturation: SaturationAudit,
    pub illumination: IlluminationFlatnessAudit,
}

/// Complete pre-quantification QC gate output returned by `audit_acquisition_qc`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AcquisitionQcReport {
    pub gate_verdict: QcGateVerdict,
    pub quantification_blocked: bool,
    pub focus: FocusAudit,
    pub nyquist: NyquistAudit,
    pub saturation: SaturationAudit,
    pub illumination: IlluminationFlatnessAudit,
    pub channels: BTreeMap<String, ChannelQcSummary>,
    pub bleedthrough: Vec<SpectralBleedthroughPair>,
    pub remediations: Vec<RemediationAction>,
}

/// Instrument metadata and calibration tolerance thresholds for assembling a health passport.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PassportMetadata {
    pub microscope_id: String,
    pub objective_label: String,
    pub modality: MicroscopyModality,
    pub numerical_aperture: f64,
    pub refractive_index: f64,
    pub voxel_size_um: [f64; 3],
    pub chromatic_warn_rms_nm: f64,
    pub chromatic_blocker_rms_nm: f64,
    pub psf_warn_diffraction_ratio: f64,
    pub psf_blocker_diffraction_ratio: f64,
}

impl Default for PassportMetadata {
    fn default() -> Self {
        Self {
            microscope_id: "microscope-01".to_string(),
            objective_label: "63x/1.40 Oil".to_string(),
            modality: MicroscopyModality::Widefield,
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            voxel_size_um: [0.065, 0.065, 0.200],
            chromatic_warn_rms_nm: 50.0,
            chromatic_blocker_rms_nm: 150.0,
            psf_warn_diffraction_ratio: 1.35,
            psf_blocker_diffraction_ratio: 1.80,
        }
    }
}

/// Unified QUAREP-LiMi Microscope Health Passport combining empirical 3D PSF, chromatic shift
/// calibration, camera PTC calibration, and pre-quantification acquisition QC gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MicroscopeHealthPassport {
    pub schema_version: String,
    pub microscope_id: String,
    pub objective_label: String,
    pub modality: MicroscopyModality,
    pub numerical_aperture: f64,
    pub refractive_index: f64,
    pub voxel_size_um: [f64; 3],
    pub empirical_psfs: BTreeMap<String, EmpiricalPsf3D>,
    pub chromatic_models: BTreeMap<String, ChromaticShiftModel>,
    pub camera_calibration: Option<CameraCalibration>,
    pub acquisition_qc: AcquisitionQcReport,
    pub overall_verdict: QcGateVerdict,
    pub quantification_blocked: bool,
    pub remediations: Vec<RemediationAction>,
    /// Deterministic BLAKE3 provenance digest of the passport telemetry.
    pub passport_digest_hex: String,
}

/// Audit a 2D or 3D single/multi-channel FOV and enforce the Pre-Quantification QC Blocker Gate.
pub fn audit_acquisition_qc(
    channels: &[AcquisitionChannelInput],
    config: &AcquisitionQcConfig,
) -> EngineResult<AcquisitionQcReport> {
    if channels.is_empty() {
        return Err(EngineError::EmptyData(
            "audit_acquisition_qc requires at least one channel".into(),
        ));
    }
    let n_vox = checked_volume_len(config.width, config.height, config.depth)?;
    if config.width < 4 || config.height < 4 {
        return Err(EngineError::InvalidInput(
            "audit_acquisition_qc requires width >= 4 and height >= 4".into(),
        ));
    }
    validate_voxel_size(&config.voxel_size_um)?;
    if !config.numerical_aperture.is_finite() || config.numerical_aperture <= 0.0 {
        return Err(EngineError::CalibrationError(
            "numerical_aperture must be finite and > 0".into(),
        ));
    }
    if !config.refractive_index.is_finite() || config.refractive_index <= 0.0 {
        return Err(EngineError::CalibrationError(
            "refractive_index must be finite and > 0".into(),
        ));
    }
    if config.bit_depth == 0 || config.bit_depth > 32 {
        return Err(EngineError::InvalidInput(format!(
            "bit_depth must be in 1..=32 (got {})",
            config.bit_depth
        )));
    }

    let sat_ceiling = match config.saturation_ceiling {
        Some(c) => {
            if !c.is_finite() || c <= 0.0 {
                return Err(EngineError::InvalidInput(
                    "saturation_ceiling must be finite and > 0".into(),
                ));
            }
            c
        }
        None => ((1u64 << (config.bit_depth as u32)) - 1) as f64,
    };

    let mut seen = BTreeSet::new();
    for ch in channels {
        if ch.channel_id.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "channel_id must not be empty".into(),
            ));
        }
        if !seen.insert(ch.channel_id.clone()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate channel_id '{}'",
                ch.channel_id
            )));
        }
        if ch.volume.len() != n_vox {
            return Err(EngineError::DimensionMismatch {
                expected: format!(
                    "{}x{}x{} ({n_vox})",
                    config.width, config.height, config.depth
                ),
                actual: ch.volume.len().to_string(),
            });
        }
        if !ch.emission_wavelength_nm.is_finite() || ch.emission_wavelength_nm <= 0.0 {
            return Err(EngineError::CalibrationError(format!(
                "invalid emission_wavelength_nm for channel '{}'",
                ch.channel_id
            )));
        }
        for (i, &v) in ch.volume.iter().enumerate() {
            if !v.is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "non-finite voxel at index {i} in channel '{}'",
                    ch.channel_id
                )));
            }
        }
    }

    let mut channel_summaries = BTreeMap::new();
    let mut remediations = Vec::new();
    let mut worst_focus: Option<FocusAudit> = None;
    let mut worst_nyquist: Option<NyquistAudit> = None;
    let mut worst_saturation: Option<SaturationAudit> = None;
    let mut worst_illum: Option<IlluminationFlatnessAudit> = None;

    // Sort channels deterministically by channel_id for canonical reporting order.
    let mut ordered_channels: Vec<&AcquisitionChannelInput> = channels.iter().collect();
    ordered_channels.sort_by(|a, b| a.channel_id.cmp(&b.channel_id));

    for ch in &ordered_channels {
        let focus = evaluate_focus_audit(&ch.volume, config)?;
        let nyquist = evaluate_nyquist_audit(ch.emission_wavelength_nm, config);
        let saturation = evaluate_saturation_audit(&ch.volume, sat_ceiling, config);
        let illumination = evaluate_illumination_flatness(&ch.volume, focus.best_focus_z, config);

        append_channel_remediations(
            &ch.channel_id,
            &focus,
            &nyquist,
            &saturation,
            &illumination,
            config,
            &mut remediations,
        );

        if worst_focus.as_ref().is_none_or(|w| {
            focus.severity > w.severity
                || (focus.severity == w.severity
                    && focus.high_freq_energy_ratio < w.high_freq_energy_ratio)
        }) {
            worst_focus = Some(focus.clone());
        }
        if worst_nyquist.as_ref().is_none_or(|w| {
            nyquist.severity > w.severity
                || (nyquist.severity == w.severity && nyquist.z_sampling_ratio > w.z_sampling_ratio)
        }) {
            worst_nyquist = Some(nyquist.clone());
        }
        if worst_saturation.as_ref().is_none_or(|w| {
            saturation.severity > w.severity
                || (saturation.severity == w.severity
                    && saturation.clipped_fraction > w.clipped_fraction)
        }) {
            worst_saturation = Some(saturation.clone());
        }
        if worst_illum.as_ref().is_none_or(|w| {
            illumination.severity > w.severity
                || (illumination.severity == w.severity
                    && illumination.min_max_ratio < w.min_max_ratio)
        }) {
            worst_illum = Some(illumination.clone());
        }

        channel_summaries.insert(
            ch.channel_id.clone(),
            ChannelQcSummary {
                channel_id: ch.channel_id.clone(),
                emission_wavelength_nm: ch.emission_wavelength_nm,
                focus,
                nyquist,
                saturation,
                illumination,
            },
        );
    }

    // Spectral bleedthrough check across all ordered channel pairs (shorter -> longer wavelength).
    let mut bleedthrough = Vec::new();
    let mut by_lambda = ordered_channels;
    by_lambda.sort_by(|a, b| {
        a.emission_wavelength_nm
            .total_cmp(&b.emission_wavelength_nm)
            .then_with(|| a.channel_id.cmp(&b.channel_id))
    });
    for i in 0..by_lambda.len() {
        for j in (i + 1)..by_lambda.len() {
            let pair = evaluate_spectral_bleedthrough(by_lambda[i], by_lambda[j], config);
            if pair.severity != QcSeverity::Pass {
                remediations.push(RemediationAction {
                    category: RemediationCategory::Bleedthrough,
                    severity: pair.severity,
                    code: "QC_SPECTRAL_BLEEDTHROUGH".to_string(),
                    summary: format!(
                        "High spectral coupling between '{}' and '{}' (r={:.3}, slope={:.3})",
                        pair.source_channel, pair.target_channel, pair.pearson_r, pair.bleedthrough_slope
                    ),
                    recommended_fix: "Acquire channels sequentially, narrow emission filter bandwidth, or apply single-stain spectral unmixing matrix before colocalization/intensity quantification.".to_string(),
                    measured_value: pair.bleedthrough_slope,
                    threshold_value: if pair.severity == QcSeverity::Blocker {
                        config.bleedthrough_blocker_slope
                    } else {
                        config.bleedthrough_warn_slope
                    },
                });
            }
            bleedthrough.push(pair);
        }
    }

    let has_blocker = remediations
        .iter()
        .any(|r| r.severity == QcSeverity::Blocker);
    let has_warning = remediations
        .iter()
        .any(|r| r.severity == QcSeverity::Warning);
    let gate_verdict = if has_blocker {
        QcGateVerdict::Blocked
    } else if has_warning {
        QcGateVerdict::ApprovedWithWarnings
    } else {
        QcGateVerdict::Approved
    };

    Ok(AcquisitionQcReport {
        gate_verdict,
        quantification_blocked: has_blocker,
        focus: worst_focus.expect("non-empty channels"),
        nyquist: worst_nyquist.expect("non-empty channels"),
        saturation: worst_saturation.expect("non-empty channels"),
        illumination: worst_illum.expect("non-empty channels"),
        channels: channel_summaries,
        bleedthrough,
        remediations,
    })
}

/// Assemble a complete QUAREP-LiMi `MicroscopeHealthPassport` combining bead PSF/chromatic
/// calibration, camera PTC calibration, and acquisition QC into a provenance-hashed record.
pub fn build_microscope_health_passport(
    metadata: &PassportMetadata,
    bead_calibration: Option<&BeadCalibrationResult>,
    camera_calibration: Option<&CameraCalibration>,
    acquisition_qc: AcquisitionQcReport,
) -> EngineResult<MicroscopeHealthPassport> {
    validate_voxel_size(&metadata.voxel_size_um)?;
    if !metadata.numerical_aperture.is_finite() || metadata.numerical_aperture <= 0.0 {
        return Err(EngineError::CalibrationError(
            "numerical_aperture must be finite and > 0".into(),
        ));
    }
    if !metadata.refractive_index.is_finite() || metadata.refractive_index <= 0.0 {
        return Err(EngineError::CalibrationError(
            "refractive_index must be finite and > 0".into(),
        ));
    }

    let mut remediations = acquisition_qc.remediations.clone();
    let mut empirical_psfs = BTreeMap::new();
    let mut chromatic_models = BTreeMap::new();

    if let Some(bc) = bead_calibration {
        empirical_psfs = bc.empirical_psfs.clone();
        chromatic_models = bc.chromatic_models.clone();

        for (ch_id, psf) in &empirical_psfs {
            if psf.lateral_diffraction_ratio > metadata.psf_blocker_diffraction_ratio {
                remediations.push(RemediationAction {
                    category: RemediationCategory::OpticalResolution,
                    severity: QcSeverity::Blocker,
                    code: "QC_PSF_SEVERELY_ABERRATED".to_string(),
                    summary: format!(
                        "Channel '{}' empirical lateral FWHM ({:.3} um) is {:.2}x theoretical Abbe limit ({:.3} um)",
                        ch_id,
                        0.5 * (psf.fwhm_x_um + psf.fwhm_y_um),
                        psf.lateral_diffraction_ratio,
                        psf.theoretical_abbe_xy_um
                    ),
                    recommended_fix: "Clean objective/coverslip, verify immersion oil refractive index and correction collar, and re-acquire TetraSpeck bead stack.".to_string(),
                    measured_value: psf.lateral_diffraction_ratio,
                    threshold_value: metadata.psf_blocker_diffraction_ratio,
                });
            } else if psf.lateral_diffraction_ratio > metadata.psf_warn_diffraction_ratio {
                remediations.push(RemediationAction {
                    category: RemediationCategory::OpticalResolution,
                    severity: QcSeverity::Warning,
                    code: "QC_PSF_BROADENED".to_string(),
                    summary: format!(
                        "Channel '{}' empirical lateral FWHM is {:.2}x theoretical Abbe limit",
                        ch_id, psf.lateral_diffraction_ratio
                    ),
                    recommended_fix: "Use the measured EmpiricalPsf3D for Richardson-Lucy deconvolution and inspect objective alignment.".to_string(),
                    measured_value: psf.lateral_diffraction_ratio,
                    threshold_value: metadata.psf_warn_diffraction_ratio,
                });
            }
        }

        for (ch_id, cm) in &chromatic_models {
            if cm.residual_rms_nm > metadata.chromatic_blocker_rms_nm {
                remediations.push(RemediationAction {
                    category: RemediationCategory::ChromaticAlignment,
                    severity: QcSeverity::Blocker,
                    code: "QC_CHROMATIC_RESIDUAL_HIGH".to_string(),
                    summary: format!(
                        "Channel '{}' chromatic residual RMS ({:.1} nm) exceeds blocker limit ({:.1} nm)",
                        ch_id, cm.residual_rms_nm, metadata.chromatic_blocker_rms_nm
                    ),
                    recommended_fix: "Inspect dichroic/filter turret seating, re-collect a denser 3D TetraSpeck bead field, and verify chromatic warp before colocalization.".to_string(),
                    measured_value: cm.residual_rms_nm,
                    threshold_value: metadata.chromatic_blocker_rms_nm,
                });
            } else if cm.residual_rms_nm > metadata.chromatic_warn_rms_nm {
                remediations.push(RemediationAction {
                    category: RemediationCategory::ChromaticAlignment,
                    severity: QcSeverity::Warning,
                    code: "QC_CHROMATIC_CORRECTION_REQUIRED".to_string(),
                    summary: format!(
                        "Channel '{}' chromatic residual RMS ({:.1} nm) exceeds {:.1} nm warning target",
                        ch_id, cm.residual_rms_nm, metadata.chromatic_warn_rms_nm
                    ),
                    recommended_fix: "Apply apply_chromatic_correction_3d before multi-channel colocalization or distance measurements.".to_string(),
                    measured_value: cm.residual_rms_nm,
                    threshold_value: metadata.chromatic_warn_rms_nm,
                });
            }
        }
    }

    if let Some(cam) = camera_calibration {
        if cam.linearity_r_squared < 0.90 {
            remediations.push(RemediationAction {
                category: RemediationCategory::CameraNoise,
                severity: QcSeverity::Warning,
                code: "QC_CAMERA_PTC_NONLINEAR".to_string(),
                summary: format!(
                    "Camera PTC linearity R^2={:.3} is below 0.90",
                    cam.linearity_r_squared
                ),
                recommended_fix: "Re-acquire dark and multi-exposure flat frames below full-well saturation to validate linear sensor response.".to_string(),
                measured_value: cam.linearity_r_squared,
                threshold_value: 0.90,
            });
        }
    }

    let has_blocker = remediations
        .iter()
        .any(|r| r.severity == QcSeverity::Blocker);
    let has_warning = remediations
        .iter()
        .any(|r| r.severity == QcSeverity::Warning);
    let overall_verdict = if has_blocker {
        QcGateVerdict::Blocked
    } else if has_warning {
        QcGateVerdict::ApprovedWithWarnings
    } else {
        QcGateVerdict::Approved
    };

    let mut passport = MicroscopeHealthPassport {
        schema_version: "quarep-limi-passport/1.0".to_string(),
        microscope_id: metadata.microscope_id.clone(),
        objective_label: metadata.objective_label.clone(),
        modality: metadata.modality,
        numerical_aperture: metadata.numerical_aperture,
        refractive_index: metadata.refractive_index,
        voxel_size_um: metadata.voxel_size_um,
        empirical_psfs,
        chromatic_models,
        camera_calibration: camera_calibration.cloned(),
        acquisition_qc,
        overall_verdict,
        quantification_blocked: has_blocker,
        remediations,
        passport_digest_hex: String::new(),
    };

    let canonical = serde_json::to_vec(&passport)
        .map_err(|e| EngineError::NumericalError(format!("passport serialization failed: {e}")))?;
    passport.passport_digest_hex = blake3::hash(&canonical).to_hex().to_string();
    Ok(passport)
}

fn evaluate_focus_audit(volume: &[f64], config: &AcquisitionQcConfig) -> EngineResult<FocusAudit> {
    let w = config.width;
    let h = config.height;
    let d = config.depth;
    let slice_stride = w * h;

    // Select sharpest Z-plane in a 3D stack via raw Tenengrad energy.
    let mut best_z = 0usize;
    let mut best_tenengrad = f64::NEG_INFINITY;
    for z in 0..d {
        let slice = &volume[z * slice_stride..(z + 1) * slice_stride];
        let (t_raw, _, _) = sobel_tenengrad(slice, w, h);
        if t_raw > best_tenengrad {
            best_tenengrad = t_raw;
            best_z = z;
        }
    }

    let plane = &volume[best_z * slice_stride..(best_z + 1) * slice_stride];
    let (mean, std) = mean_std_f64(plane).unwrap_or((0.0, 0.0));
    let variance = std * std;
    let normalized_variance = variance / (mean * mean + 1e-12);
    let (tenengrad_raw, gx2_mean, gy2_mean) = sobel_tenengrad(plane, w, h);
    let tenengrad_normalized = if variance > 1e-12 {
        tenengrad_raw / variance
    } else {
        0.0
    };

    let high_freq_energy_ratio = if variance > 1e-12 {
        compute_hf_radial_energy_ratio(plane, w, h)?
    } else {
        0.0
    };

    let g_max = gx2_mean.max(gy2_mean);
    let g_min = gx2_mean.min(gy2_mean);
    let motion_blur_anisotropy = if g_min > 1e-12 {
        g_max / g_min
    } else if g_max > 1e-12 {
        config.motion_blur_anisotropy_threshold + 1.0
    } else {
        1.0
    };

    // Debris detection: hyper-bright outlier pixels far exceeding both background noise
    // and the 98th-percentile biological foreground scale (prevents normal bright cells
    // on dark fluorescence backgrounds from being misclassified as debris).
    let med = median_f64(plane).unwrap_or(0.0);
    let mad_sig = mad_sigma_f64(plane).unwrap_or(0.0);
    let p98 = percentile_f64(plane, 98.0).unwrap_or(med);
    let fg_span = (p98 - med).max(0.0);
    let mut plane_max = med;
    for &v in plane {
        if v > plane_max {
            plane_max = v;
        }
    }
    let mut debris_count = 0usize;
    let mut debris_margin = (config.debris_sigma_threshold * mad_sig).max(5.0 * fg_span);
    if debris_margin <= 1e-9 && plane_max > med + 1.0 {
        debris_margin = 0.5 * (plane_max - med);
    }
    if debris_margin > 1e-9 {
        let debris_thresh = med + debris_margin;
        for &v in plane {
            if v > debris_thresh {
                debris_count += 1;
            }
        }
    }
    let debris_fraction = (debris_count as f64) / (plane.len() as f64);
    let debris_detected = debris_fraction > config.debris_area_fraction_threshold;

    let motion_blur_suspected =
        variance > 1e-12 && motion_blur_anisotropy > config.motion_blur_anisotropy_threshold;

    let mut verdict = if variance <= 1e-12
        || high_freq_energy_ratio < config.oof_hf_energy_ratio
        || tenengrad_normalized < config.oof_tenengrad_norm
    {
        FocusVerdict::OutOfFocus
    } else if high_freq_energy_ratio >= config.sharp_hf_energy_ratio
        && tenengrad_normalized >= config.sharp_tenengrad_norm
    {
        FocusVerdict::Sharp
    } else {
        FocusVerdict::Soft
    };

    if motion_blur_suspected && verdict == FocusVerdict::Sharp {
        verdict = FocusVerdict::Soft;
    }

    let severity = match verdict {
        FocusVerdict::OutOfFocus => QcSeverity::Blocker,
        FocusVerdict::Soft => QcSeverity::Warning,
        FocusVerdict::Sharp => {
            if debris_detected {
                QcSeverity::Warning
            } else {
                QcSeverity::Pass
            }
        }
    };

    Ok(FocusAudit {
        verdict,
        severity,
        best_focus_z: best_z,
        normalized_variance,
        tenengrad_raw,
        tenengrad_normalized,
        high_freq_energy_ratio,
        motion_blur_anisotropy,
        motion_blur_suspected,
        debris_detected,
        debris_fraction,
    })
}

fn sobel_tenengrad(plane: &[f64], w: usize, h: usize) -> (f64, f64, f64) {
    if w < 3 || h < 3 {
        return (0.0, 0.0, 0.0);
    }
    let mut gx2 = NeumaierSum::new();
    let mut gy2 = NeumaierSum::new();
    let mut count = 0usize;
    for y in 1..h - 1 {
        let r0 = (y - 1) * w;
        let r1 = y * w;
        let r2 = (y + 1) * w;
        for x in 1..w - 1 {
            let p00 = plane[r0 + x - 1];
            let p01 = plane[r0 + x];
            let p02 = plane[r0 + x + 1];
            let p10 = plane[r1 + x - 1];
            let p12 = plane[r1 + x + 1];
            let p20 = plane[r2 + x - 1];
            let p21 = plane[r2 + x];
            let p22 = plane[r2 + x + 1];

            let gx = -p00 + p02 - 2.0 * p10 + 2.0 * p12 - p20 + p22;
            let gy = -p00 - 2.0 * p01 - p02 + p20 + 2.0 * p21 + p22;
            gx2.add(gx * gx);
            gy2.add(gy * gy);
            count += 1;
        }
    }
    let inv = 1.0 / (count.max(1) as f64);
    let mx = gx2.total() * inv;
    let my = gy2.total() * inv;
    (mx + my, mx, my)
}

/// Compute Nyquist-noise-floored high-frequency radial energy ratio via deterministic 2D FFT.
fn compute_hf_radial_energy_ratio(plane: &[f64], w: usize, h: usize) -> EngineResult<f64> {
    let cw = w.min(MAX_FFT_QC_DIM);
    let ch = h.min(MAX_FFT_QC_DIM);
    let ox = (w - cw) / 2;
    let oy = (h - ch) / 2;

    let mut mean_acc = NeumaierSum::new();
    for y in 0..ch {
        let row = (oy + y) * w + ox;
        for x in 0..cw {
            mean_acc.add(plane[row + x]);
        }
    }
    let mean = mean_acc.total() / ((cw * ch) as f64);

    // Precompute 1D Hann windows to suppress border spectral leakage.
    let wx: Vec<f64> = (0..cw)
        .map(|x| {
            if cw > 1 {
                0.5 * (1.0 - det_cos(TAU * (x as f64) / ((cw - 1) as f64)))
            } else {
                1.0
            }
        })
        .collect();
    let wy: Vec<f64> = (0..ch)
        .map(|y| {
            if ch > 1 {
                0.5 * (1.0 - det_cos(TAU * (y as f64) / ((ch - 1) as f64)))
            } else {
                1.0
            }
        })
        .collect();

    let mut re = vec![0.0_f64; cw * ch];
    let mut im = vec![0.0_f64; cw * ch];
    for (y, &wy_y) in wy.iter().enumerate().take(ch) {
        let src_row = (oy + y) * w + ox;
        let dst_row = y * cw;
        for x in 0..cw {
            re[dst_row + x] = (plane[src_row + x] - mean) * wx[x] * wy_y;
        }
    }
    fft_2d(&mut re, &mut im, cw, ch, false)?;

    // Estimate white-noise floor density from outer corner frequencies f > 0.42 cycles/px.
    let mut noise_acc = NeumaierSum::new();
    let mut noise_cnt = 0usize;
    let mut low_bins = Vec::new();
    let mut high_bins = Vec::new();

    for ky in 0..ch {
        let fy = if ky <= ch / 2 {
            (ky as f64) / (ch as f64)
        } else {
            ((ky as isize - ch as isize) as f64) / (ch as f64)
        };
        let row = ky * cw;
        for kx in 0..cw {
            if kx == 0 && ky == 0 {
                continue;
            }
            let fx = if kx <= cw / 2 {
                (kx as f64) / (cw as f64)
            } else {
                ((kx as isize - cw as isize) as f64) / (cw as f64)
            };
            let fr = det_sqrt(fx * fx + fy * fy);
            let pwr = re[row + kx] * re[row + kx] + im[row + kx] * im[row + kx];
            if fr > 0.42 {
                noise_acc.add(pwr);
                noise_cnt += 1;
            } else if (0.12..=0.38).contains(&fr) {
                high_bins.push(pwr);
            } else if fr < 0.12 {
                low_bins.push(pwr);
            }
        }
    }

    let noise_floor = if noise_cnt > 0 {
        noise_acc.total() / (noise_cnt as f64)
    } else {
        0.0
    };

    let mut low_e = NeumaierSum::new();
    for p in low_bins {
        low_e.add((p - noise_floor).max(0.0));
    }
    let mut high_e = NeumaierSum::new();
    for p in high_bins {
        high_e.add((p - noise_floor).max(0.0));
    }

    let lo = low_e.total();
    let hi = high_e.total();
    if lo + hi <= 1e-15 {
        Ok(0.0)
    } else {
        Ok(hi / (lo + hi))
    }
}

fn evaluate_nyquist_audit(
    emission_wavelength_nm: f64,
    config: &AcquisitionQcConfig,
) -> NyquistAudit {
    let lambda_um = emission_wavelength_nm * 1e-3;
    let na = config.numerical_aperture;
    let n = config.refractive_index;
    let sin_alpha = (na / n).clamp(1e-6, 0.999);
    let alpha = libm::asin(sin_alpha);
    let one_minus_cos = (1.0 - det_cos(alpha)).max(1e-6);

    let (nyquist_xy_um, nyquist_z_um) = match config.modality {
        MicroscopyModality::Widefield | MicroscopyModality::LightSheet => (
            lambda_um / (4.0 * na),
            lambda_um / (2.0 * n * one_minus_cos),
        ),
        MicroscopyModality::Confocal | MicroscopyModality::SpinningDisk => (
            lambda_um / (8.0 * na),
            lambda_um / (4.0 * n * one_minus_cos),
        ),
    };

    let voxel_xy_um = 0.5 * (config.voxel_size_um[0] + config.voxel_size_um[1]);
    let voxel_z_um = config.voxel_size_um[2];
    let xy_sampling_ratio = voxel_xy_um / nyquist_xy_um;
    let z_sampling_ratio = voxel_z_um / nyquist_z_um;
    let z_stack_evaluated = config.depth > 1;

    let severity = if z_stack_evaluated {
        if z_sampling_ratio > config.nyquist_blocker_ratio {
            QcSeverity::Blocker
        } else if z_sampling_ratio > config.nyquist_warn_ratio {
            QcSeverity::Warning
        } else {
            QcSeverity::Pass
        }
    } else if xy_sampling_ratio > config.nyquist_blocker_ratio {
        QcSeverity::Warning
    } else {
        QcSeverity::Pass
    };

    NyquistAudit {
        voxel_xy_um,
        voxel_z_um,
        nyquist_xy_um,
        nyquist_z_um,
        xy_sampling_ratio,
        z_sampling_ratio,
        z_stack_evaluated,
        severity,
    }
}

fn evaluate_saturation_audit(
    volume: &[f64],
    sat_ceiling: f64,
    config: &AcquisitionQcConfig,
) -> SaturationAudit {
    let high_thresh = sat_ceiling - 0.5;
    let low_thresh = 0.5;
    let mut clipped_high = 0usize;
    let mut clipped_low = 0usize;
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut unique_codes = BTreeSet::new();

    // Subsample deterministically for unique-level counting on massive volumes.
    let step = (volume.len() / 262_144).max(1);
    for (i, &v) in volume.iter().enumerate() {
        if v >= high_thresh {
            clipped_high += 1;
        }
        if v <= low_thresh {
            clipped_low += 1;
        }
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
        if i % step == 0 {
            unique_codes.insert(det_round(v) as i64);
        }
    }

    let n = volume.len() as f64;
    let clipped_high_fraction = (clipped_high as f64) / n;
    let clipped_low_fraction = (clipped_low as f64) / n;
    let clipped_fraction = clipped_high_fraction + clipped_low_fraction;

    let span = (vmax - vmin).max(0.0);
    let bits_from_span = det_log2((span + 1.0).max(1.0));
    let bits_from_unique = det_log2((unique_codes.len() as f64).max(1.0));
    let effective_bit_depth = bits_from_span
        .min(bits_from_unique)
        .min(config.bit_depth as f64);
    let dynamic_range_utilization = (span / sat_ceiling).clamp(0.0, 1.0);

    let severity = if clipped_high_fraction > config.saturation_blocker_fraction {
        QcSeverity::Blocker
    } else if clipped_high_fraction > config.saturation_warn_fraction
        || (config.bit_depth >= 8 && effective_bit_depth < config.min_effective_bit_depth)
    {
        QcSeverity::Warning
    } else {
        QcSeverity::Pass
    };

    SaturationAudit {
        nominal_bit_depth: config.bit_depth,
        saturation_ceiling: sat_ceiling,
        effective_bit_depth,
        clipped_high_fraction,
        clipped_low_fraction,
        clipped_fraction,
        dynamic_range_utilization,
        severity,
    }
}

fn evaluate_illumination_flatness(
    volume: &[f64],
    z_slice: usize,
    config: &AcquisitionQcConfig,
) -> IlluminationFlatnessAudit {
    let w = config.width;
    let h = config.height;
    let plane = &volume[z_slice * w * h..(z_slice + 1) * w * h];
    let mid_x = w / 2;
    let mid_y = h / 2;

    let mut sums = [NeumaierSum::new(); 4];
    let mut cnts = [0usize; 4];
    for y in 0..h {
        let qy = if y < mid_y { 0 } else { 2 };
        let row = y * w;
        for x in 0..w {
            let q = qy + if x < mid_x { 0 } else { 1 };
            sums[q].add(plane[row + x]);
            cnts[q] += 1;
        }
    }
    let mut q_means = [0.0_f64; 4];
    for q in 0..4 {
        q_means[q] = sums[q].total() / (cnts[q].max(1) as f64);
    }

    let mut q_min = q_means[0];
    let mut q_max = q_means[0];
    for &m in &q_means[1..] {
        if m < q_min {
            q_min = m;
        }
        if m > q_max {
            q_max = m;
        }
    }
    let min_max_ratio = if q_max > 1e-12 {
        (q_min / q_max).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (mean_q, std_q) = mean_std_f64(&q_means).unwrap_or((0.0, 0.0));
    let quadrant_cv = if det_fabs(mean_q) > 1e-12 {
        std_q / det_fabs(mean_q)
    } else {
        0.0
    };

    let severity = if min_max_ratio < config.illumination_blocker_min_max
        || quadrant_cv > config.illumination_blocker_cv
    {
        QcSeverity::Blocker
    } else if min_max_ratio < config.illumination_warn_min_max
        || quadrant_cv > config.illumination_warn_cv
    {
        QcSeverity::Warning
    } else {
        QcSeverity::Pass
    };

    IlluminationFlatnessAudit {
        quadrant_means: q_means,
        min_max_ratio,
        quadrant_cv,
        severity,
    }
}

fn evaluate_spectral_bleedthrough(
    src: &AcquisitionChannelInput,
    dst: &AcquisitionChannelInput,
    config: &AcquisitionQcConfig,
) -> SpectralBleedthroughPair {
    let n = src.volume.len();
    let mut sx = NeumaierSum::new();
    let mut sy = NeumaierSum::new();
    for (&x, &y) in src.volume.iter().zip(dst.volume.iter()) {
        sx.add(x);
        sy.add(y);
    }
    let mx = sx.total() / (n as f64);
    let my = sy.total() / (n as f64);

    let mut sxx = NeumaierSum::new();
    let mut syy = NeumaierSum::new();
    let mut sxy = NeumaierSum::new();
    for (&x, &y) in src.volume.iter().zip(dst.volume.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx.add(dx * dx);
        syy.add(dy * dy);
        sxy.add(dx * dy);
    }
    let vx = sxx.total();
    let vy = syy.total();
    let cov = sxy.total();
    let pearson_r = if vx > 1e-12 && vy > 1e-12 {
        (cov / det_sqrt(vx * vy)).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let bleedthrough_slope = if vx > 1e-12 { (cov / vx).max(0.0) } else { 0.0 };

    // Fraction of top-decile donor pixels that are simultaneously above acceptor p90.
    let step = (n / 65_536).max(1);
    let src_sub: Vec<f64> = src.volume.iter().step_by(step).copied().collect();
    let dst_sub: Vec<f64> = dst.volume.iter().step_by(step).copied().collect();
    let p90_src = percentile_f64(&src_sub, 90.0).unwrap_or(mx);
    let p90_dst = percentile_f64(&dst_sub, 90.0).unwrap_or(my);
    let mut src_hi = 0usize;
    let mut both_hi = 0usize;
    for (&x, &y) in src.volume.iter().zip(dst.volume.iter()) {
        if x > p90_src {
            src_hi += 1;
            if y > p90_dst {
                both_hi += 1;
            }
        }
    }
    let high_intensity_overlap = if src_hi > 0 {
        (both_hi as f64) / (src_hi as f64)
    } else {
        0.0
    };

    let severity = if pearson_r >= config.bleedthrough_blocker_r
        && bleedthrough_slope >= config.bleedthrough_blocker_slope
    {
        QcSeverity::Blocker
    } else if pearson_r >= config.bleedthrough_warn_r
        && bleedthrough_slope >= config.bleedthrough_warn_slope
    {
        QcSeverity::Warning
    } else {
        QcSeverity::Pass
    };

    SpectralBleedthroughPair {
        source_channel: src.channel_id.clone(),
        target_channel: dst.channel_id.clone(),
        pearson_r,
        bleedthrough_slope,
        high_intensity_overlap,
        severity,
    }
}

fn append_channel_remediations(
    channel_id: &str,
    focus: &FocusAudit,
    nyquist: &NyquistAudit,
    saturation: &SaturationAudit,
    illumination: &IlluminationFlatnessAudit,
    config: &AcquisitionQcConfig,
    remediations: &mut Vec<RemediationAction>,
) {
    match focus.verdict {
        FocusVerdict::OutOfFocus => {
            remediations.push(RemediationAction {
                category: RemediationCategory::Focus,
                severity: QcSeverity::Blocker,
                code: "QC_OUT_OF_FOCUS".to_string(),
                summary: format!(
                    "Channel '{}' FOV is out of focus (HF energy ratio={:.4}, Tenengrad={:.3})",
                    channel_id, focus.high_freq_energy_ratio, focus.tenengrad_normalized
                ),
                recommended_fix: "Reject FOV from quantitative analysis, re-engage hardware autofocus/Z-drift compensation, and re-acquire.".to_string(),
                measured_value: focus.high_freq_energy_ratio,
                threshold_value: config.oof_hf_energy_ratio,
            });
        }
        FocusVerdict::Soft => {
            remediations.push(RemediationAction {
                category: RemediationCategory::Focus,
                severity: QcSeverity::Warning,
                code: "QC_SOFT_FOCUS".to_string(),
                summary: format!(
                    "Channel '{}' FOV exhibits soft focus (HF energy ratio={:.4}, Tenengrad={:.3})",
                    channel_id, focus.high_freq_energy_ratio, focus.tenengrad_normalized
                ),
                recommended_fix: "Verify focal plane selection or apply empirical-PSF deconvolution before fine morphological measurements.".to_string(),
                measured_value: focus.high_freq_energy_ratio,
                threshold_value: config.sharp_hf_energy_ratio,
            });
        }
        FocusVerdict::Sharp => {}
    }

    if focus.motion_blur_suspected {
        remediations.push(RemediationAction {
            category: RemediationCategory::Focus,
            severity: QcSeverity::Warning,
            code: "QC_MOTION_BLUR_ANISOTROPY".to_string(),
            summary: format!(
                "Channel '{}' shows directional gradient anisotropy ({:.2}x) consistent with stage/specimen motion blur",
                channel_id, focus.motion_blur_anisotropy
            ),
            recommended_fix: "Shorten exposure time, allow stage settle delay before frame trigger, and check vibration isolation.".to_string(),
            measured_value: focus.motion_blur_anisotropy,
            threshold_value: config.motion_blur_anisotropy_threshold,
        });
    }

    if focus.debris_detected {
        remediations.push(RemediationAction {
            category: RemediationCategory::Focus,
            severity: QcSeverity::Warning,
            code: "QC_DEBRIS_DETECTED".to_string(),
            summary: format!(
                "Channel '{}' contains {:.2}% hyper-bright outlier pixels indicative of fluorescent debris/precipitate",
                channel_id,
                focus.debris_fraction * 100.0
            ),
            recommended_fix: "Mask debris regions prior to intensity quantification or centrifuge/filter fluorophore stock.".to_string(),
            measured_value: focus.debris_fraction,
            threshold_value: config.debris_area_fraction_threshold,
        });
    }

    if nyquist.severity != QcSeverity::Pass {
        remediations.push(RemediationAction {
            category: RemediationCategory::Sampling,
            severity: nyquist.severity,
            code: "QC_NYQUIST_Z_UNDERSAMPLED".to_string(),
            summary: format!(
                "Channel '{}' axial step ({:.3} um) is {:.2}x Nyquist limit ({:.3} um)",
                channel_id, nyquist.voxel_z_um, nyquist.z_sampling_ratio, nyquist.nyquist_z_um
            ),
            recommended_fix: format!(
                "Reduce Z-step size to <= {:.3} um to satisfy Nyquist-Shannon axial sampling for 3D quantification/deconvolution.",
                nyquist.nyquist_z_um
            ),
            measured_value: nyquist.z_sampling_ratio,
            threshold_value: if nyquist.severity == QcSeverity::Blocker {
                config.nyquist_blocker_ratio
            } else {
                config.nyquist_warn_ratio
            },
        });
    }

    if saturation.clipped_high_fraction > config.saturation_warn_fraction {
        let sev = if saturation.clipped_high_fraction > config.saturation_blocker_fraction {
            QcSeverity::Blocker
        } else {
            QcSeverity::Warning
        };
        remediations.push(RemediationAction {
            category: RemediationCategory::DynamicRange,
            severity: sev,
            code: "QC_SATURATION_CLIPPING".to_string(),
            summary: format!(
                "Channel '{}' has {:.2}% pixels clipped at detector saturation ceiling",
                channel_id,
                saturation.clipped_high_fraction * 100.0
            ),
            recommended_fix: "Reduce excitation laser power, exposure time, or camera gain so peak signal stays below 85% of full well.".to_string(),
            measured_value: saturation.clipped_high_fraction,
            threshold_value: if sev == QcSeverity::Blocker {
                config.saturation_blocker_fraction
            } else {
                config.saturation_warn_fraction
            },
        });
    } else if config.bit_depth >= 8
        && saturation.effective_bit_depth < config.min_effective_bit_depth
    {
        remediations.push(RemediationAction {
            category: RemediationCategory::DynamicRange,
            severity: QcSeverity::Warning,
            code: "QC_LOW_EFFECTIVE_BIT_DEPTH".to_string(),
            summary: format!(
                "Channel '{}' utilizes only {:.2} effective bits out of {}-bit container",
                channel_id, saturation.effective_bit_depth, saturation.nominal_bit_depth
            ),
            recommended_fix: "Increase exposure time or excitation power and verify export pipeline does not quantize to 8-bit.".to_string(),
            measured_value: saturation.effective_bit_depth,
            threshold_value: config.min_effective_bit_depth,
        });
    }

    if illumination.severity != QcSeverity::Pass {
        remediations.push(RemediationAction {
            category: RemediationCategory::Illumination,
            severity: illumination.severity,
            code: "QC_ILLUMINATION_UNEVEN".to_string(),
            summary: format!(
                "Channel '{}' illumination flatness min/max={:.3}, quadrant CV={:.3}",
                channel_id, illumination.min_max_ratio, illumination.quadrant_cv
            ),
            recommended_fix: "Apply flat-field shading correction (reference slide or retrospective illumination correction) and realign Kohler illumination.".to_string(),
            measured_value: illumination.min_max_ratio,
            threshold_value: if illumination.severity == QcSeverity::Blocker {
                config.illumination_blocker_min_max
            } else {
                config.illumination_warn_min_max
            },
        });
    }
}

// ===========================================================================
// 4. Shared Internal Geometry, Interpolation & Linear Algebra Primitives
// ===========================================================================

fn checked_plane_len(width: usize, height: usize) -> EngineResult<usize> {
    width.checked_mul(height).filter(|&n| n > 0).ok_or_else(|| {
        EngineError::InvalidInput(format!("invalid plane dimensions {width}x{height}"))
    })
}

fn checked_volume_len(width: usize, height: usize, depth: usize) -> EngineResult<usize> {
    width
        .checked_mul(height)
        .and_then(|v| v.checked_mul(depth))
        .filter(|&n| n > 0)
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "invalid volume dimensions {width}x{height}x{depth}"
            ))
        })
}

fn validate_voxel_size(voxel_size_um: &[f64; 3]) -> EngineResult<()> {
    if voxel_size_um.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(EngineError::CalibrationError(
            "voxel_size_um entries must be finite and > 0".into(),
        ));
    }
    Ok(())
}

fn validate_qe(qe: f64) -> EngineResult<()> {
    if !qe.is_finite() || qe <= 0.0 || qe > 1.0 {
        return Err(EngineError::CalibrationError(
            "quantum_efficiency must be finite and in (0.0, 1.0]".into(),
        ));
    }
    Ok(())
}

#[inline]
fn dot6(a: &[f64; 6], b: &[f64; 6]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4] + a[5] * b[5]
}

/// Deterministic Gaussian elimination with partial pivoting for small dense systems (`n x n`).
fn solve_linear_system(a: &mut [f64], b: &mut [f64], n: usize) -> Option<Vec<f64>> {
    for col in 0..n {
        let mut piv_row = col;
        let mut piv_abs = det_fabs(a[col * n + col]);
        for row in (col + 1)..n {
            let v = det_fabs(a[row * n + col]);
            if v > piv_abs {
                piv_abs = v;
                piv_row = row;
            }
        }
        if !piv_abs.is_finite() || piv_abs < 1e-13 {
            return None;
        }
        if piv_row != col {
            for k in col..n {
                a.swap(col * n + k, piv_row * n + k);
            }
            b.swap(col, piv_row);
        }
        let diag = a[col * n + col];
        for row in (col + 1)..n {
            let factor = a[row * n + col] / diag;
            a[row * n + col] = 0.0;
            for k in (col + 1)..n {
                a[row * n + k] -= factor * a[col * n + k];
            }
            b[row] -= factor * b[col];
        }
    }

    let mut x = vec![0.0_f64; n];
    for i in (0..n).rev() {
        let mut sum = b[i];
        for j in (i + 1)..n {
            sum -= a[i * n + j] * x[j];
        }
        let val = sum / a[i * n + i];
        if !val.is_finite() {
            return None;
        }
        x[i] = val;
    }
    Some(x)
}

#[inline]
fn sample_trilinear_3d(
    vol: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let xc = x.clamp(0.0, (width - 1) as f64);
    let yc = y.clamp(0.0, (height - 1) as f64);
    let zc = z.clamp(0.0, (depth - 1) as f64);

    let x0 = det_floor(xc) as usize;
    let y0 = det_floor(yc) as usize;
    let z0 = det_floor(zc) as usize;
    let x1 = (x0 + 1).min(width - 1);
    let y1 = (y0 + 1).min(height - 1);
    let z1 = (z0 + 1).min(depth - 1);

    let fx = xc - (x0 as f64);
    let fy = yc - (y0 as f64);
    let fz = zc - (z0 as f64);
    let gx = 1.0 - fx;
    let gy = 1.0 - fy;
    let gz = 1.0 - fz;

    let slice = width * height;
    let b00 = z0 * slice + y0 * width;
    let b01 = z0 * slice + y1 * width;
    let b10 = z1 * slice + y0 * width;
    let b11 = z1 * slice + y1 * width;

    let c00 = vol[b00 + x0] * gx + vol[b00 + x1] * fx;
    let c01 = vol[b01 + x0] * gx + vol[b01 + x1] * fx;
    let c10 = vol[b10 + x0] * gx + vol[b10 + x1] * fx;
    let c11 = vol[b11 + x0] * gx + vol[b11 + x1] * fx;

    let c0 = c00 * gy + c01 * fy;
    let c1 = c10 * gy + c11 * fy;
    c0 * gz + c1 * fz
}

#[inline]
fn catmull_rom_weights(t: f64) -> [f64; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

fn sample_tricubic_3d(
    vol: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    x: f64,
    y: f64,
    z: f64,
) -> f64 {
    let xc = x.clamp(0.0, (width - 1) as f64);
    let yc = y.clamp(0.0, (height - 1) as f64);
    let zc = z.clamp(0.0, (depth - 1) as f64);

    let ix = det_floor(xc) as isize;
    let iy = det_floor(yc) as isize;
    let iz = det_floor(zc) as isize;

    let wx = catmull_rom_weights(xc - (ix as f64));
    let wy = catmull_rom_weights(yc - (iy as f64));
    let wz = if depth > 1 {
        catmull_rom_weights(zc - (iz as f64))
    } else {
        [0.0, 1.0, 0.0, 0.0]
    };

    let slice = width * height;
    let max_x = (width - 1) as isize;
    let max_y = (height - 1) as isize;
    let max_z = (depth - 1) as isize;

    let mut total = 0.0_f64;
    for (kz, &wz_k) in wz.iter().enumerate() {
        if wz_k == 0.0 {
            continue;
        }
        let zz = (iz + kz as isize - 1).clamp(0, max_z) as usize;
        let z_base = zz * slice;
        let mut y_acc = 0.0_f64;
        for (ky, &wy_k) in wy.iter().enumerate() {
            let yy = (iy + ky as isize - 1).clamp(0, max_y) as usize;
            let row = z_base + yy * width;
            let mut x_acc = 0.0_f64;
            for (kx, &wx_k) in wx.iter().enumerate() {
                let xx = (ix + kx as isize - 1).clamp(0, max_x) as usize;
                x_acc += wx_k * vol[row + xx];
            }
            y_acc += wy_k * x_acc;
        }
        total += wz_k * y_acc;
    }
    total
}

// ===========================================================================
// 5. Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deconv::{convolve_2d_fft, generate_gaussian_psf_2d, BoundaryMode};
    use crate::math::{det_ceil, det_exp, deterministic_rng, next_normal_f64, next_poisson_u64};

    #[allow(clippy::too_many_arguments)]
    fn synthesize_bead_volume_3d(
        w: usize,
        h: usize,
        d: usize,
        beads: &[(f64, f64, f64, f64)],
        sigma: [f64; 3],
        background: f64,
        noise_std: f64,
        seed: u64,
    ) -> Vec<f64> {
        let mut vol = vec![background; w * h * d];
        let inv_2sx2 = 1.0 / (2.0 * sigma[0] * sigma[0]);
        let inv_2sy2 = 1.0 / (2.0 * sigma[1] * sigma[1]);
        let inv_2sz2 = 1.0 / (2.0 * sigma[2] * sigma[2]);
        let slice = w * h;

        for &(bx, by, bz, amp) in beads {
            let z0 = det_floor(bz - 5.0 * sigma[2]).max(0.0) as usize;
            let z1 = det_ceil(bz + 5.0 * sigma[2]).min((d - 1) as f64) as usize;
            let y0 = det_floor(by - 5.0 * sigma[1]).max(0.0) as usize;
            let y1 = det_ceil(by + 5.0 * sigma[1]).min((h - 1) as f64) as usize;
            let x0 = det_floor(bx - 5.0 * sigma[0]).max(0.0) as usize;
            let x1 = det_ceil(bx + 5.0 * sigma[0]).min((w - 1) as f64) as usize;
            for z in z0..=z1 {
                let dz = z as f64 - bz;
                let ez = dz * dz * inv_2sz2;
                for y in y0..=y1 {
                    let dy = y as f64 - by;
                    let ey = dy * dy * inv_2sy2;
                    let row = z * slice + y * w;
                    for x in x0..=x1 {
                        let dx = x as f64 - bx;
                        let ex = dx * dx * inv_2sx2;
                        vol[row + x] += amp * det_exp(-(ex + ey + ez));
                    }
                }
            }
        }

        if noise_std > 0.0 {
            let mut rng = deterministic_rng(seed);
            for v in &mut vol {
                *v = (*v + noise_std * next_normal_f64(&mut rng)).max(0.0);
            }
        }
        vol
    }

    #[test]
    fn bead_wizard_recovers_psf_and_chromatic_shift_and_warps_accurately() {
        let (w, h, d) = (64, 64, 25);
        let true_sigma = [1.35, 1.40, 1.65];
        let true_shift = [1.4, -0.8, 0.5];

        // 12 well-separated isolated beads + 1 overlapping doublet + 1 border bead.
        let isolated_ref = vec![
            (14.23, 14.71, 8.30, 1200.0),
            (32.64, 13.35, 11.45, 1150.0),
            (49.18, 15.82, 14.12, 1250.0),
            (15.55, 31.19, 13.60, 1180.0),
            (31.82, 33.44, 9.75, 1300.0),
            (48.37, 30.63, 12.20, 1100.0),
            (13.90, 48.27, 10.85, 1220.0),
            (33.15, 49.68, 15.10, 1190.0),
            (49.42, 47.91, 9.40, 1280.0),
            (23.40, 22.85, 15.30, 1160.0),
            (41.10, 40.30, 11.90, 1210.0),
            (24.75, 41.20, 13.80, 1170.0),
        ];
        // Add an overlapping doublet (separated by 3.5 px) and a border bead at x=2.0.
        let mut ref_all = isolated_ref.clone();
        ref_all.push((40.0, 22.0, 12.0, 1200.0));
        ref_all.push((43.5, 22.0, 12.0, 1180.0));
        ref_all.push((2.0, 32.0, 12.0, 1200.0));

        let sec_all: Vec<(f64, f64, f64, f64)> = ref_all
            .iter()
            .map(|&(x, y, z, a)| (x + true_shift[0], y + true_shift[1], z + true_shift[2], a))
            .collect();

        let ref_vol = synthesize_bead_volume_3d(w, h, d, &ref_all, true_sigma, 100.0, 4.0, 42);
        let sec_vol = synthesize_bead_volume_3d(w, h, d, &sec_all, true_sigma, 100.0, 4.0, 99);

        let config = BeadCalibrationConfig {
            width: w,
            height: h,
            depth: d,
            voxel_size_um: [0.065, 0.065, 0.200],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            reference_channel: "gfp".to_string(),
            psf_box_size: [11, 11, 11],
            min_snr: 6.0,
            min_bead_separation_px: 7.5,
            border_margin_px: None,
            max_match_distance_px: 4.5,
            max_ellipticity_ratio: 2.0,
            bead_diameter_um: 0.1,
        };

        let channels = vec![
            BeadChannelInput {
                channel_id: "gfp".to_string(),
                emission_wavelength_nm: 515.0,
                volume: ref_vol.clone(),
            },
            BeadChannelInput {
                channel_id: "mcherry".to_string(),
                emission_wavelength_nm: 610.0,
                volume: sec_vol.clone(),
            },
        ];

        let res = calibrate_from_beads_3d(&channels, &config).expect("bead calibration succeeds");

        // Doublet (both beads) and border bead must be filtered out, leaving 12 isolated beads.
        let ref_det = &res.detections["gfp"];
        assert!(ref_det.rejected_doublet >= 2, "expected doublet rejection");
        assert!(
            ref_det.rejected_border >= 1,
            "expected border bead rejection"
        );
        assert_eq!(ref_det.accepted_beads.len(), 12);

        // Empirical 3D PSF recovers true sigma & FWHM and integrates cleanly into deconv::richardson_lucy_3d.
        let psf = &res.empirical_psfs["gfp"];
        assert_eq!(psf.beads_used, 12);
        let k_sum: f64 = psf.kernel.iter().sum();
        assert!((k_sum - 1.0).abs() < 1e-12);
        assert!((psf.sigma_px[0] - true_sigma[0]).abs() < 0.08);
        assert!((psf.sigma_px[1] - true_sigma[1]).abs() < 0.08);
        assert!((psf.sigma_px[2] - true_sigma[2]).abs() < 0.08);

        let expected_abbe_xy = 0.61 * 0.515 / 1.4;
        let expected_abbe_z = 2.0 * 1.518 * 0.515 / (1.4 * 1.4);
        assert!((psf.theoretical_abbe_xy_um - expected_abbe_xy).abs() < 1e-12);
        assert!((psf.theoretical_abbe_z_um - expected_abbe_z).abs() < 1e-12);

        // Verify direct compatibility with deconv.rs Richardson-Lucy 3D.
        let deconv_out = psf
            .deconvolve_volume(
                &ref_vol,
                w,
                h,
                d,
                &DeconvParams {
                    iterations: 3,
                    voxel_size_um: config.voxel_size_um,
                    ..DeconvParams::default()
                },
            )
            .expect("empirical PSF works directly in richardson_lucy_3d");
        assert!(deconv_out.sharpening_ratio > 1.0);

        // Chromatic shift (dx=1.4, dy=-0.8, dz=0.5) recovered within < 0.08 px.
        let cm = &res.chromatic_models["mcherry"];
        assert_eq!(cm.matched_beads, 12);
        assert!((cm.mean_shift_px[0] - true_shift[0]).abs() < 0.08);
        assert!((cm.mean_shift_px[1] - true_shift[1]).abs() < 0.08);
        assert!((cm.mean_shift_px[2] - true_shift[2]).abs() < 0.08);
        assert!(
            cm.residual_rms_px < 0.05,
            "fit residual rms_px={}",
            cm.residual_rms_px
        );

        // Apply trilinear subpixel warp and re-measure post-correction alignment RMS < 0.05 px!
        let corrected_sec =
            apply_chromatic_correction_3d(&sec_vol, w, h, d, cm).expect("warp succeeds");
        let post_channels = vec![
            BeadChannelInput {
                channel_id: "gfp".to_string(),
                emission_wavelength_nm: 515.0,
                volume: ref_vol,
            },
            BeadChannelInput {
                channel_id: "mcherry".to_string(),
                emission_wavelength_nm: 610.0,
                volume: corrected_sec,
            },
        ];
        let post = calibrate_from_beads_3d(&post_channels, &config).expect("post-warp re-check");
        let post_cm = &post.chromatic_models["mcherry"];
        assert!(
            post_cm.pre_correction_rms_px < 0.05,
            "post-warp alignment RMS must be < 0.05 px, got {}",
            post_cm.pre_correction_rms_px
        );
    }

    #[test]
    fn chromatic_model_recovers_affine_and_quadratic_radial_distortion() {
        let (w, h, d) = (72, 72, 23);
        let sigma = [1.3, 1.3, 1.5];
        let cx = (w - 1) as f64 * 0.5;
        let cy = (h - 1) as f64 * 0.5;
        let sxy = cx;

        // 15 well-separated beads distributed across 3D (staggered in XY across Z planes
        // so beads do not stack into axial doublets).
        let ref_beads = vec![
            (13.6, 13.3, 6.8, 1500.0),
            (35.2, 14.1, 11.4, 1500.0),
            (56.4, 13.8, 15.6, 1500.0),
            (14.3, 35.7, 15.2, 1500.0),
            (36.2, 35.4, 7.2, 1500.0),
            (57.1, 36.1, 11.8, 1500.0),
            (13.9, 56.8, 11.2, 1500.0),
            (35.8, 57.2, 15.4, 1500.0),
            (56.7, 56.5, 7.4, 1500.0),
            (24.5, 24.8, 13.3, 1500.0),
            (46.8, 25.2, 9.1, 1500.0),
            (25.1, 46.4, 8.9, 1500.0),
            (47.2, 46.9, 13.7, 1500.0),
            (24.8, 13.9, 10.6, 1500.0),
            (46.4, 57.0, 10.9, 1500.0),
        ];

        // True nonlinear chromatic field: translation + lateral magnification + radial barrel + axial tilt.
        let shift_fn = |x: f64, y: f64, _z: f64| -> (f64, f64, f64) {
            let u = (x - cx) / sxy;
            let v = (y - cy) / sxy;
            let r2 = u * u + v * v;
            let dx = 0.9 + 0.45 * u + 0.30 * u * r2;
            let dy = -0.6 + 0.45 * v + 0.30 * v * r2;
            let dz = 0.4 + 0.25 * r2;
            (dx, dy, dz)
        };

        let sec_beads: Vec<(f64, f64, f64, f64)> = ref_beads
            .iter()
            .map(|&(x, y, z, a)| {
                let (dx, dy, dz) = shift_fn(x, y, z);
                (x + dx, y + dy, z + dz, a)
            })
            .collect();

        let ref_vol = synthesize_bead_volume_3d(w, h, d, &ref_beads, sigma, 50.0, 2.0, 123);
        let sec_vol = synthesize_bead_volume_3d(w, h, d, &sec_beads, sigma, 50.0, 2.0, 456);

        let config = BeadCalibrationConfig {
            width: w,
            height: h,
            depth: d,
            voxel_size_um: [0.065, 0.065, 0.200],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            reference_channel: "ch0".to_string(),
            psf_box_size: [11, 11, 9],
            min_snr: 6.0,
            min_bead_separation_px: 8.0,
            border_margin_px: None,
            max_match_distance_px: 5.0,
            max_ellipticity_ratio: 2.0,
            bead_diameter_um: 0.1,
        };

        let res = calibrate_from_beads_3d(
            &[
                BeadChannelInput {
                    channel_id: "ch0".to_string(),
                    emission_wavelength_nm: 488.0,
                    volume: ref_vol.clone(),
                },
                BeadChannelInput {
                    channel_id: "ch1".to_string(),
                    emission_wavelength_nm: 647.0,
                    volume: sec_vol.clone(),
                },
            ],
            &config,
        )
        .expect("nonlinear chromatic calibration succeeds");

        let cm = &res.chromatic_models["ch1"];
        assert_eq!(cm.model_order, ChromaticModelOrder::AffineQuadraticRadial);
        assert!(
            cm.residual_rms_px < 0.04,
            "nonlinear fit residual={}",
            cm.residual_rms_px
        );
        assert!(cm.residual_rms_nm < cm.pre_correction_rms_nm * 0.08);

        // Apply trilinear warp and confirm nonlinear distortion is corrected to < 0.05 px RMS.
        let warped = apply_chromatic_correction_3d(&sec_vol, w, h, d, cm).expect("nonlinear warp");
        let post = calibrate_from_beads_3d(
            &[
                BeadChannelInput {
                    channel_id: "ch0".to_string(),
                    emission_wavelength_nm: 488.0,
                    volume: ref_vol,
                },
                BeadChannelInput {
                    channel_id: "ch1".to_string(),
                    emission_wavelength_nm: 647.0,
                    volume: warped,
                },
            ],
            &config,
        )
        .expect("post nonlinear warp calibration");
        assert!(
            post.chromatic_models["ch1"].pre_correction_rms_px < 0.05,
            "post-warp nonlinear RMS = {}",
            post.chromatic_models["ch1"].pre_correction_rms_px
        );
    }

    #[test]
    fn camera_ptc_and_single_image_recover_gain_within_5_percent() {
        let (w, h) = (96, 96);
        let n = w * h;
        let true_gain = 2.4_f64; // e-/ADU
        let true_read_noise_e = 5.2_f64;
        let true_offset = 100.0_f64;
        let mut rng = deterministic_rng(2027);

        let make_frame =
            |signal_e: f64, rng: &mut crate::math::ChaCha8Rng, hot_idx: usize| -> Vec<f64> {
                let mut frame = Vec::with_capacity(n);
                for i in 0..n {
                    // Add spatial vignetting to prove temporal PTC is immune to PRNU/vignetting.
                    let x = (i % w) as f64 / (w as f64) - 0.5;
                    let y = (i / w) as f64 / (h as f64) - 0.5;
                    let vig = 1.0 - 0.35 * (x * x + y * y);
                    let mu_e = (signal_e * vig).max(0.0);
                    let shot_e = if mu_e > 0.0 {
                        next_poisson_u64(rng, mu_e) as f64
                    } else {
                        0.0
                    };
                    let read_e = true_read_noise_e * next_normal_f64(rng);
                    let mut adu = true_offset + (shot_e + read_e) / true_gain;
                    if i == hot_idx {
                        adu += 450.0;
                    }
                    frame.push(adu);
                }
                frame
            };

        let hot_idx = 17 * w + 29;
        let dark_frames: Vec<Vec<f64>> =
            (0..6).map(|_| make_frame(0.0, &mut rng, hot_idx)).collect();
        let flat_series = vec![
            PtcFlatExposure {
                label: "low".to_string(),
                frames: (0..4)
                    .map(|_| make_frame(400.0, &mut rng, hot_idx))
                    .collect(),
            },
            PtcFlatExposure {
                label: "mid".to_string(),
                frames: (0..4)
                    .map(|_| make_frame(1600.0, &mut rng, hot_idx))
                    .collect(),
            },
            PtcFlatExposure {
                label: "high".to_string(),
                frames: (0..4)
                    .map(|_| make_frame(4800.0, &mut rng, hot_idx))
                    .collect(),
            },
        ];

        let ptc_cfg = PtcCalibrationConfig {
            width: w,
            height: h,
            saturation_adu: 65535.0,
            max_saturated_fraction: 0.01,
            hot_pixel_sigma: 6.0,
            quantum_efficiency: 0.85,
        };
        let cal = calibrate_camera_ptc(&dark_frames, &flat_series, &ptc_cfg)
            .expect("PTC calibration succeeds");

        let gain_err = (cal.gain_e_per_adu - true_gain).abs() / true_gain;
        assert!(
            gain_err < 0.05,
            "PTC gain error {:.2}% exceeds 5% (got {}, true {})",
            gain_err * 100.0,
            cal.gain_e_per_adu,
            true_gain
        );
        let rn_err = (cal.read_noise_e - true_read_noise_e).abs() / true_read_noise_e;
        assert!(
            rn_err < 0.08,
            "PTC read noise error {:.2}% (got {}, true {})",
            rn_err * 100.0,
            cal.read_noise_e,
            true_read_noise_e
        );
        assert!((cal.dark_offset_adu - true_offset).abs() < 0.5);
        assert!(cal.linearity_r_squared > 0.995);
        assert!(
            cal.hot_pixels.iter().any(|hp| hp.x == 29 && hp.y == 17),
            "expected hot pixel at (29, 17)"
        );

        // Verify ADU -> photon conversion & shot+read uncertainty propagation.
        let test_adu = vec![true_offset, true_offset + 1000.0 / true_gain];
        let conv = convert_adu_to_photons(&test_adu, &cal).expect("photon conversion succeeds");
        assert!(conv.photons[0].abs() < 5.0);
        let expected_ph = 1000.0 / 0.85;
        assert!((conv.photons[1] - expected_ph).abs() / expected_ph < 0.05);
        let expected_unc = det_sqrt(1000.0 + true_read_noise_e * true_read_noise_e) / 0.85;
        assert!((conv.uncertainty_photons[1] - expected_unc).abs() / expected_unc < 0.06);

        // Single-image Poisson-Gaussian gain recovery on a smooth illumination ramp with hot pixel.
        let (sw, sh) = (192, 192);
        let mut ramp = Vec::with_capacity(sw * sh);
        let mut rng2 = deterministic_rng(777);
        for y in 0..sh {
            for x in 0..sw {
                let frac = (x as f64) / ((sw - 1) as f64);
                let mu_e = 120.0 + 4800.0 * frac;
                let shot_e = next_poisson_u64(&mut rng2, mu_e) as f64;
                let read_e = true_read_noise_e * next_normal_f64(&mut rng2);
                let mut adu = true_offset + (shot_e + read_e) / true_gain;
                if x == 50 && y == 50 {
                    adu += 900.0;
                }
                ramp.push(adu);
            }
        }
        let single_cal = estimate_single_image_gain(
            &ramp,
            &SingleImageGainConfig {
                width: sw,
                height: sh,
                tile_size: 16,
                known_dark_offset_adu: Some(true_offset),
                saturation_adu: 65535.0,
                hot_pixel_sigma: 6.0,
                quantum_efficiency: 1.0,
            },
        )
        .expect("single-image gain estimation succeeds");

        let single_err = (single_cal.gain_e_per_adu - true_gain).abs() / true_gain;
        assert!(
            single_err < 0.05,
            "single-image gain error {:.2}% exceeds 5% (got {}, true {})",
            single_err * 100.0,
            single_cal.gain_e_per_adu,
            true_gain
        );
        assert!(single_cal
            .hot_pixels
            .iter()
            .any(|hp| hp.x == 50 && hp.y == 50));
    }

    #[test]
    fn qc_gate_cleanly_separates_sharp_vs_blurred_and_audits_nyquist_saturation_flatness_bleedthrough(
    ) {
        let (w, h) = (128, 128);
        let mut sharp = vec![200.0_f64; w * h];
        let mut rng = deterministic_rng(31415);

        // Build a crisp, quadrant-symmetric multi-puncta & cell-ring synthetic FOV.
        for &gy in &[16usize, 48, 80, 112] {
            for &gx in &[16usize, 48, 80, 112] {
                for y in (gy - 8)..=(gy + 8) {
                    for x in (gx - 8)..=(gx + 8) {
                        let dx = x as f64 - gx as f64;
                        let dy = y as f64 - gy as f64;
                        let r = det_sqrt(dx * dx + dy * dy);
                        // Crisp membrane ring + bright nuclear punctum.
                        let ring = 2200.0 * det_exp(-((r - 5.5) * (r - 5.5)) / (2.0 * 0.85 * 0.85));
                        let core = 3000.0 * det_exp(-(r * r) / (2.0 * 1.1 * 1.1));
                        sharp[y * w + x] += ring + core;
                    }
                }
            }
        }
        // Add mild realistic camera read noise.
        for v in &mut sharp {
            *v = (*v + 8.0 * next_normal_f64(&mut rng)).max(1.0);
        }

        // Defocus by convolving with sigma = 4.2 px Gaussian PSF + camera read noise.
        let blur_psf = generate_gaussian_psf_2d(27, 27, 4.2, 4.2).expect("blur psf");
        let mut blurred =
            convolve_2d_fft(&sharp, w, h, &blur_psf, 27, 27, BoundaryMode::Reflective)
                .expect("blur convolution");
        for v in &mut blurred {
            *v = (*v + 8.0 * next_normal_f64(&mut rng)).max(1.0);
        }

        let base_cfg = AcquisitionQcConfig {
            width: w,
            height: h,
            depth: 1,
            voxel_size_um: [0.065, 0.065, 0.200],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            modality: MicroscopyModality::Widefield,
            bit_depth: 16,
            ..AcquisitionQcConfig::default()
        };

        let sharp_qc = audit_acquisition_qc(
            &[AcquisitionChannelInput {
                channel_id: "dapi".to_string(),
                emission_wavelength_nm: 460.0,
                volume: sharp.clone(),
            }],
            &base_cfg,
        )
        .expect("sharp QC succeeds");
        assert_eq!(sharp_qc.focus.verdict, FocusVerdict::Sharp);
        assert_eq!(sharp_qc.gate_verdict, QcGateVerdict::Approved);
        assert!(!sharp_qc.quantification_blocked);

        let blur_qc = audit_acquisition_qc(
            &[AcquisitionChannelInput {
                channel_id: "dapi".to_string(),
                emission_wavelength_nm: 460.0,
                volume: blurred,
            }],
            &base_cfg,
        )
        .expect("blurred QC succeeds");
        assert_eq!(blur_qc.focus.verdict, FocusVerdict::OutOfFocus);
        assert_eq!(blur_qc.gate_verdict, QcGateVerdict::Blocked);
        assert!(blur_qc.quantification_blocked);
        assert!(blur_qc
            .remediations
            .iter()
            .any(|r| r.code == "QC_OUT_OF_FOCUS"));
        assert!(
            sharp_qc.focus.tenengrad_normalized > blur_qc.focus.tenengrad_normalized * 4.0,
            "expected large Tenengrad separation: sharp={} blur={}",
            sharp_qc.focus.tenengrad_normalized,
            blur_qc.focus.tenengrad_normalized
        );
        assert!(
            sharp_qc.focus.high_freq_energy_ratio > blur_qc.focus.high_freq_energy_ratio * 4.0,
            "expected large HF ratio separation: sharp={} blur={}",
            sharp_qc.focus.high_freq_energy_ratio,
            blur_qc.focus.high_freq_energy_ratio
        );

        // Audit Nyquist Z undersampling, saturation clipping, illumination tilt, and bleedthrough.
        let mut ch_donor = vec![0.0_f64; w * h * 3];
        let mut ch_acceptor = vec![0.0_f64; w * h * 3];
        for z in 0..3 {
            for y in 0..h {
                for x in 0..w {
                    let idx = z * w * h + y * w + x;
                    // Strong left-to-right illumination tilt (min/max < 0.6).
                    let illum = if x < w / 2 { 1.0 } else { 0.45 };
                    let base = sharp[y * w + x] * illum;
                    // Inject 2% saturated ceiling pixels.
                    let donor_val = if x < 4 { 65535.0 } else { base };
                    ch_donor[idx] = donor_val;
                    // Strong 45% linear spectral bleedthrough from donor into acceptor.
                    ch_acceptor[idx] = 80.0 + 0.45 * donor_val;
                }
            }
        }

        let bad_cfg = AcquisitionQcConfig {
            width: w,
            height: h,
            depth: 3,
            voxel_size_um: [0.065, 0.065, 0.800], // severely undersampled vs ~0.27 um Nyquist Z
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            modality: MicroscopyModality::Widefield,
            bit_depth: 16,
            ..AcquisitionQcConfig::default()
        };
        let multi_qc = audit_acquisition_qc(
            &[
                AcquisitionChannelInput {
                    channel_id: "gfp".to_string(),
                    emission_wavelength_nm: 515.0,
                    volume: ch_donor,
                },
                AcquisitionChannelInput {
                    channel_id: "yfp".to_string(),
                    emission_wavelength_nm: 540.0,
                    volume: ch_acceptor,
                },
            ],
            &bad_cfg,
        )
        .expect("multi-channel QC audit succeeds");

        assert!(multi_qc.quantification_blocked);
        assert!(multi_qc.nyquist.z_sampling_ratio > 2.0);
        assert!(multi_qc.saturation.clipped_high_fraction > 0.01);
        assert!(multi_qc.illumination.min_max_ratio < 0.6);
        assert_eq!(multi_qc.bleedthrough.len(), 1);
        assert!(multi_qc.bleedthrough[0].pearson_r > 0.99);
        assert!((multi_qc.bleedthrough[0].bleedthrough_slope - 0.45).abs() < 0.02);

        let codes: BTreeSet<&str> = multi_qc
            .remediations
            .iter()
            .map(|r| r.code.as_str())
            .collect();
        assert!(codes.contains("QC_NYQUIST_Z_UNDERSAMPLED"));
        assert!(codes.contains("QC_SATURATION_CLIPPING"));
        assert!(codes.contains("QC_ILLUMINATION_UNEVEN"));
        assert!(codes.contains("QC_SPECTRAL_BLEEDTHROUGH"));

        // Assemble unified QUAREP-LiMi MicroscopeHealthPassport and verify deterministic digest.
        let passport1 = build_microscope_health_passport(
            &PassportMetadata::default(),
            None,
            None,
            multi_qc.clone(),
        )
        .expect("passport builds");
        let passport2 =
            build_microscope_health_passport(&PassportMetadata::default(), None, None, multi_qc)
                .expect("passport builds deterministically");
        assert_eq!(passport1.passport_digest_hex, passport2.passport_digest_hex);
        assert_eq!(passport1.passport_digest_hex.len(), 64);
        assert_eq!(passport1.overall_verdict, QcGateVerdict::Blocked);
    }

    #[test]
    fn qc_detects_debris_motion_blur_and_passport_integrates_all_calibration_pillars() {
        let (w, h) = (128, 128);
        let mut sharp = vec![200.0_f64; w * h];
        for &gy in &[16usize, 48, 80, 112] {
            for &gx in &[16usize, 48, 80, 112] {
                for y in (gy - 8)..=(gy + 8) {
                    for x in (gx - 8)..=(gx + 8) {
                        let dx = x as f64 - gx as f64;
                        let dy = y as f64 - gy as f64;
                        let r = det_sqrt(dx * dx + dy * dy);
                        sharp[y * w + x] += 2500.0 * det_exp(-(r * r) / (2.0 * 1.2 * 1.2));
                    }
                }
            }
        }

        // Inject hyper-bright fluorescent debris blob covering ~0.8% of FOV.
        let mut with_debris = sharp.clone();
        for y in 58..70 {
            for x in 58..70 {
                with_debris[y * w + x] = 45000.0;
            }
        }

        let cfg = AcquisitionQcConfig {
            width: w,
            height: h,
            depth: 1,
            voxel_size_um: [0.065, 0.065, 0.200],
            numerical_aperture: 1.4,
            refractive_index: 1.518,
            modality: MicroscopyModality::Widefield,
            bit_depth: 16,
            ..AcquisitionQcConfig::default()
        };

        let debris_qc = audit_acquisition_qc(
            &[AcquisitionChannelInput {
                channel_id: "gfp".to_string(),
                emission_wavelength_nm: 515.0,
                volume: with_debris,
            }],
            &cfg,
        )
        .expect("debris QC succeeds");
        assert!(debris_qc.focus.debris_detected);
        assert!(debris_qc
            .remediations
            .iter()
            .any(|r| r.code == "QC_DEBRIS_DETECTED"));

        // Horizontal motion blur (1D blur along X, sharp along Y -> strong directional anisotropy).
        let motion_psf = generate_gaussian_psf_2d(25, 3, 5.0, 0.5).expect("motion psf");
        let motion = convolve_2d_fft(&sharp, w, h, &motion_psf, 25, 3, BoundaryMode::Reflective)
            .expect("motion blur conv");
        let motion_qc = audit_acquisition_qc(
            &[AcquisitionChannelInput {
                channel_id: "gfp".to_string(),
                emission_wavelength_nm: 515.0,
                volume: motion,
            }],
            &cfg,
        )
        .expect("motion QC succeeds");
        assert!(motion_qc.focus.motion_blur_anisotropy > 4.0);
        assert_ne!(motion_qc.focus.verdict, FocusVerdict::Sharp);
        assert!(motion_qc.focus.motion_blur_suspected);
        assert!(motion_qc
            .remediations
            .iter()
            .any(|r| r.code == "QC_MOTION_BLUR_ANISOTROPY"));

        // Verify input validation guards.
        assert!(calibrate_from_beads_3d(&[], &BeadCalibrationConfig::default()).is_err());
        assert!(audit_acquisition_qc(&[], &cfg).is_err());
        assert!(theoretical_diffraction_limits_um(-500.0, 1.4, 1.518).is_err());
    }
}
