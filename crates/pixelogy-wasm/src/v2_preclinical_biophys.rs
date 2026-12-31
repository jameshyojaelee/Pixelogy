//! Dedicated WASM exports for Wave V2-4 Track 4C (Preclinical 3D & Biophysics):
//! - IVIS Bioluminescence / Fluorescence Radiance & Photon Flux (`run_ivis_flux_json`, RUO)
//! - Micro-CT 3D Bone Morphometry (`run_micro_ct_bone_json`, RUO)
//! - 3D DICOM/NIfTI Tumor Volume & RECIST 3D (`run_3d_tumor_volume_json`, RUO)
//! - FLIM Phasor Plot Analysis (`run_flim_phasor_wasm`)
//! - FLIM TCSPC Single & Bi-Exponential Decay Fitting (`run_flim_decay_json`)
//! - SMLM Spatial-Grid 2D/3D DBSCAN (`run_smlm_dbscan_wasm`)
//! - SMLM Fourier Ring Correlation (`run_smlm_frc_json`)

use js_sys::{Float64Array, Uint32Array, Uint8Array};
use pixelogy_engine::biophysics::{
    analyze_flim_phasor, analyze_smlm_dbscan, compute_smlm_frc, fit_flim_decay, FlimDecayParams,
    FlimPhasorParams, FlimPhasorReport, SmlmClusterMetrics, SmlmDbscanParams, SmlmDbscanReport,
    SmlmFrcParams, SmlmLocalization,
};
use pixelogy_engine::preclinical::{
    analyze_3d_tumor_volume, analyze_ivis_flux, analyze_micro_ct_bone, IvisFluxParams,
    MicroCtBoneParams, TumorVolume3dParams,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn deep_merge_json(base: &mut serde_json::Value, overlay: serde_json::Value) {
    match (base, overlay) {
        (serde_json::Value::Object(base_map), serde_json::Value::Object(overlay_map)) => {
            for (k, v) in overlay_map {
                match base_map.get_mut(&k) {
                    Some(existing) => deep_merge_json(existing, v),
                    None => {
                        base_map.insert(k, v);
                    }
                }
            }
        }
        (slot, value) => {
            *slot = value;
        }
    }
}

fn parse_partial_params<T>(raw: Option<String>) -> Result<T, JsValue>
where
    T: Serialize + serde::de::DeserializeOwned + Default,
{
    let mut base = serde_json::to_value(T::default()).map_err(to_js_err)?;
    if let Some(text) = raw {
        if !text.trim().is_empty() {
            let overlay: serde_json::Value = serde_json::from_str(&text).map_err(to_js_err)?;
            deep_merge_json(&mut base, overlay);
        }
    }
    serde_json::from_value(base).map_err(to_js_err)
}

fn build_localizations(
    x_nm: &[f64],
    y_nm: &[f64],
    z_nm: Option<&[f64]>,
) -> Result<Vec<SmlmLocalization>, JsValue> {
    if x_nm.len() != y_nm.len() {
        return Err(JsValue::from_str(&format!(
            "x_nm length ({}) does not match y_nm length ({})",
            x_nm.len(),
            y_nm.len()
        )));
    }
    if let Some(z) = z_nm {
        if z.len() != x_nm.len() {
            return Err(JsValue::from_str(&format!(
                "z_nm length ({}) does not match x_nm length ({})",
                z.len(),
                x_nm.len()
            )));
        }
    }
    let mut locs = Vec::with_capacity(x_nm.len());
    for i in 0..x_nm.len() {
        locs.push(SmlmLocalization {
            x_nm: x_nm[i],
            y_nm: y_nm[i],
            z_nm: z_nm.map(|z| z[i]),
            precision_nm: None,
            photons: None,
        });
    }
    Ok(locs)
}

// ---------------------------------------------------------------------------
// 1. Preclinical 3D & In Vivo WASM Bindings (RUO)
// ---------------------------------------------------------------------------

/// Run IVIS bioluminescence/fluorescence radiance calibration and ROI photon flux integration.
/// Returns JSON-serialized `IvisFluxReport` permanently carrying `ruo_notice`.
#[wasm_bindgen]
pub fn run_ivis_flux_json(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: IvisFluxParams = parse_partial_params(params_json)?;
    let report = analyze_ivis_flux(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Micro-CT 3D bone morphometry (`BV/TV`, `BS/BV`, `Tb.Th`, `Tb.Sp`, `Tb.N`, `BMD/TMD`).
/// Returns JSON-serialized `MicroCtBoneReport` permanently carrying `ruo_notice`.
#[wasm_bindgen]
pub fn run_micro_ct_bone_json(
    volume_hu: &[f64],
    voi_mask: Option<Vec<u8>>,
    width: usize,
    height: usize,
    depth: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let params: MicroCtBoneParams = parse_partial_params(params_json)?;
    let voi_bool: Option<Vec<bool>> = voi_mask.map(|m| m.into_iter().map(|v| v != 0).collect());
    let report = analyze_micro_ct_bone(
        volume_hu,
        voi_bool.as_deref(),
        width,
        height,
        depth,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run 3D DICOM/NIfTI tumor VOI quantification (volume, Crofton surface area, sphericity,
/// RECIST 3D & axial diameters, intensity/HU stats, and necrosis core fraction).
/// Returns JSON-serialized `TumorVolume3dReport` permanently carrying `ruo_notice`.
#[wasm_bindgen]
pub fn run_3d_tumor_volume_json(
    volume: &[f64],
    tumor_mask: &[u8],
    width: usize,
    height: usize,
    depth: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let params: TumorVolume3dParams = parse_partial_params(params_json)?;
    let mask_bool: Vec<bool> = tumor_mask.iter().map(|&v| v != 0).collect();
    let report = analyze_3d_tumor_volume(volume, &mask_bool, width, height, depth, &params)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// 2. Biophysics — FLIM & SMLM WASM Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlimTwoComponentSummaryJson {
    tau1_ns: f64,
    tau2_ns: f64,
    component1_phasor: [f64; 2],
    component2_phasor: [f64; 2],
    mean_component1_fraction: f64,
    mean_component2_fraction: f64,
    mean_component1_molar_fraction: f64,
    mean_tie_line_distance: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct FlimPhasorReportJson {
    width: usize,
    height: usize,
    time_bins: usize,
    freq_mhz: f64,
    harmonic: u32,
    omega_rad_per_ns: f64,
    dt_ns: f64,
    irf_calibrated: bool,
    irf_phase_shift_rad: f64,
    irf_modulation_scale: f64,
    valid_pixel_count: usize,
    mean_g: f64,
    mean_s: f64,
    photon_weighted_g: f64,
    photon_weighted_s: f64,
    mean_tau_phi_ns: f64,
    mean_tau_m_ns: f64,
    median_tau_phi_ns: f64,
    median_tau_m_ns: f64,
    mean_semicircle_distance: f64,
    fraction_inside_semicircle: f64,
    fraction_on_semicircle: f64,
    two_component: Option<FlimTwoComponentSummaryJson>,
    report_sha256: String,
}

/// Zero-base64 handle to a per-pixel FLIM phasor analysis result.
#[wasm_bindgen]
pub struct WasmFlimPhasorResult {
    inner: FlimPhasorReport,
}

#[wasm_bindgen]
impl WasmFlimPhasorResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn g_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.g_map.as_slice())
    }

    pub fn s_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.s_map.as_slice())
    }

    pub fn tau_phi_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.tau_phi_map_ns.as_slice())
    }

    pub fn tau_m_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.tau_m_map_ns.as_slice())
    }

    pub fn semicircle_dist_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.semicircle_dist_map.as_slice())
    }

    pub fn intensity_map_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.intensity_map.as_slice())
    }

    pub fn valid_mask_u8(&self) -> Uint8Array {
        let bytes: Vec<u8> = self.inner.valid_mask.iter().map(|&b| u8::from(b)).collect();
        Uint8Array::from(bytes.as_slice())
    }

    pub fn component1_fraction_map_f64(&self) -> Option<Float64Array> {
        self.inner
            .two_component
            .as_ref()
            .map(|tc| Float64Array::from(tc.component1_fraction_map.as_slice()))
    }

    pub fn component1_molar_fraction_map_f64(&self) -> Option<Float64Array> {
        self.inner
            .two_component
            .as_ref()
            .map(|tc| Float64Array::from(tc.component1_molar_fraction_map.as_slice()))
    }

    pub fn tie_line_distance_map_f64(&self) -> Option<Float64Array> {
        self.inner
            .two_component
            .as_ref()
            .map(|tc| Float64Array::from(tc.tie_line_distance_map.as_slice()))
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let summary = FlimPhasorReportJson {
            width: self.inner.width,
            height: self.inner.height,
            time_bins: self.inner.time_bins,
            freq_mhz: self.inner.freq_mhz,
            harmonic: self.inner.harmonic,
            omega_rad_per_ns: self.inner.omega_rad_per_ns,
            dt_ns: self.inner.dt_ns,
            irf_calibrated: self.inner.irf_calibrated,
            irf_phase_shift_rad: self.inner.irf_phase_shift_rad,
            irf_modulation_scale: self.inner.irf_modulation_scale,
            valid_pixel_count: self.inner.valid_pixel_count,
            mean_g: self.inner.mean_g,
            mean_s: self.inner.mean_s,
            photon_weighted_g: self.inner.photon_weighted_g,
            photon_weighted_s: self.inner.photon_weighted_s,
            mean_tau_phi_ns: self.inner.mean_tau_phi_ns,
            mean_tau_m_ns: self.inner.mean_tau_m_ns,
            median_tau_phi_ns: self.inner.median_tau_phi_ns,
            median_tau_m_ns: self.inner.median_tau_m_ns,
            mean_semicircle_distance: self.inner.mean_semicircle_distance,
            fraction_inside_semicircle: self.inner.fraction_inside_semicircle,
            fraction_on_semicircle: self.inner.fraction_on_semicircle,
            two_component: self.inner.two_component.as_ref().map(|tc| {
                FlimTwoComponentSummaryJson {
                    tau1_ns: tc.tau1_ns,
                    tau2_ns: tc.tau2_ns,
                    component1_phasor: tc.component1_phasor,
                    component2_phasor: tc.component2_phasor,
                    mean_component1_fraction: tc.mean_component1_fraction,
                    mean_component2_fraction: tc.mean_component2_fraction,
                    mean_component1_molar_fraction: tc.mean_component1_molar_fraction,
                    mean_tie_line_distance: tc.mean_tie_line_distance,
                }
            }),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&summary).map_err(to_js_err)
    }
}

/// Run FLIM phasor plot analysis on a `(time_bins, height, width)` TCSPC stack.
#[wasm_bindgen]
pub fn run_flim_phasor_wasm(
    decay_stack: &[f64],
    time_bins: usize,
    width: usize,
    height: usize,
    reference_decay: Option<Vec<f64>>,
    params_json: Option<String>,
) -> Result<WasmFlimPhasorResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, time_bins.max(1), 1).map_err(to_js_err)?;
    let params: FlimPhasorParams = parse_partial_params(params_json)?;
    let inner = analyze_flim_phasor(
        decay_stack,
        time_bins,
        width,
        height,
        reference_decay.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    Ok(WasmFlimPhasorResult { inner })
}

/// Fit single-exponential and bi-exponential TCSPC fluorescence decay models with AICc selection.
#[wasm_bindgen]
pub fn run_flim_decay_json(
    time_ns: &[f64],
    counts: &[f64],
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: FlimDecayParams = parse_partial_params(params_json)?;
    let report = fit_flim_decay(time_ns, counts, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct SmlmDbscanReportJson {
    eps_nm: f64,
    min_pts: usize,
    use_3d: bool,
    total_localizations: usize,
    valid_localizations: usize,
    invalid_localizations: usize,
    clustered_localizations: usize,
    noise_localizations: usize,
    clustered_pct: f64,
    cluster_count: usize,
    mean_cluster_size: f64,
    median_cluster_size: f64,
    mean_radius_of_gyration_nm: f64,
    mean_convex_hull_area_nm2: f64,
    clusters: Vec<SmlmClusterMetrics>,
    report_sha256: String,
}

/// Zero-base64 handle to an SMLM spatial-grid DBSCAN clustering result.
#[wasm_bindgen]
pub struct WasmSmlmDbscanResult {
    inner: SmlmDbscanReport,
}

#[wasm_bindgen]
impl WasmSmlmDbscanResult {
    pub fn cluster_count(&self) -> usize {
        self.inner.cluster_count
    }

    pub fn cluster_labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.cluster_labels.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let summary = SmlmDbscanReportJson {
            eps_nm: self.inner.eps_nm,
            min_pts: self.inner.min_pts,
            use_3d: self.inner.use_3d,
            total_localizations: self.inner.total_localizations,
            valid_localizations: self.inner.valid_localizations,
            invalid_localizations: self.inner.invalid_localizations,
            clustered_localizations: self.inner.clustered_localizations,
            noise_localizations: self.inner.noise_localizations,
            clustered_pct: self.inner.clustered_pct,
            cluster_count: self.inner.cluster_count,
            mean_cluster_size: self.inner.mean_cluster_size,
            median_cluster_size: self.inner.median_cluster_size,
            mean_radius_of_gyration_nm: self.inner.mean_radius_of_gyration_nm,
            mean_convex_hull_area_nm2: self.inner.mean_convex_hull_area_nm2,
            clusters: self.inner.clusters.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&summary).map_err(to_js_err)
    }
}

/// Run deterministic 2D/3D spatial-grid DBSCAN clustering on SMLM `(x_nm, y_nm[, z_nm])` arrays.
#[wasm_bindgen]
pub fn run_smlm_dbscan_wasm(
    x_nm: &[f64],
    y_nm: &[f64],
    z_nm: Option<Vec<f64>>,
    params_json: Option<String>,
) -> Result<WasmSmlmDbscanResult, JsValue> {
    let params: SmlmDbscanParams = parse_partial_params(params_json)?;
    let locs = build_localizations(x_nm, y_nm, z_nm.as_deref())?;
    let inner = analyze_smlm_dbscan(&locs, &params).map_err(to_js_err)?;
    Ok(WasmSmlmDbscanResult { inner })
}

/// Run SMLM Fourier Ring Correlation (FRC) super-resolution resolution estimator.
#[wasm_bindgen]
pub fn run_smlm_frc_json(
    x_nm: &[f64],
    y_nm: &[f64],
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: SmlmFrcParams = parse_partial_params(params_json)?;
    let locs = build_localizations(x_nm, y_nm, None)?;
    let report = compute_smlm_frc(&locs, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}
