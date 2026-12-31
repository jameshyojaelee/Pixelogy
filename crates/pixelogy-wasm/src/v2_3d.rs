//! Dedicated WASM exports for Wave V2-2 Track 2A:
//! - Richardson–Lucy 2D & 3D Deconvolution (Gaussian & Gibson–Lanni PSF, TV regularization)
//! - 3D Object Segmentation & MorphoLibJ-Style 3D Metrics
//! - Multi-Scale 2D & 3D Frangi Vesselness / Tubeness

use js_sys::{Float32Array, Float64Array, Uint32Array};
use pixelogy_engine::deconv::{
    deconvolve_with_psf_spec, generate_gibson_lanni_psf_3d, richardson_lucy_3d,
    DeconvIterationMetric, DeconvParams, DeconvResult, GibsonLanniPsfParams, PsfSpec,
};
use pixelogy_engine::objects3d::{
    measure_objects_3d, segment_and_measure_3d, Object3dMetrics, Objects3dParams,
    Segmentation3dResult,
};
use pixelogy_engine::provenance::hash_bytes_sha256;
use pixelogy_engine::vesselness::{
    frangi_vesselness_2d, frangi_vesselness_3d, FrangiParams, VesselnessResult,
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

fn hash_f32_le(values: &[f32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

fn hash_f64_le(values: &[f64]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 8);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

fn hash_u32_le(values: &[u32]) -> String {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for &v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    hash_bytes_sha256(&bytes)
}

// ---------------------------------------------------------------------------
// 1. Richardson–Lucy 2D & 3D Deconvolution WASM Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DeconvReportJson {
    width: usize,
    height: usize,
    depth: usize,
    iterations_run: usize,
    flux_input: f64,
    flux_output: f64,
    flux_relative_error: f64,
    initial_peak: f64,
    final_peak: f64,
    sharpening_ratio: f64,
    history: Vec<DeconvIterationMetric>,
    restored_sha256: String,
}

/// Zero-base64 handle to a 2D or 3D Richardson–Lucy deconvolution result.
#[wasm_bindgen]
pub struct WasmDeconvResult {
    inner: DeconvResult,
}

#[wasm_bindgen]
impl WasmDeconvResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn depth(&self) -> usize {
        self.inner.depth
    }

    pub fn restored_f32(&self) -> Float32Array {
        let out: Vec<f32> = self.inner.restored.iter().map(|&v| v as f32).collect();
        Float32Array::from(out.as_slice())
    }

    pub fn restored_f64(&self) -> Float64Array {
        Float64Array::from(self.inner.restored.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let report = DeconvReportJson {
            width: self.inner.width,
            height: self.inner.height,
            depth: self.inner.depth,
            iterations_run: self.inner.iterations_run,
            flux_input: self.inner.flux_input,
            flux_output: self.inner.flux_output,
            flux_relative_error: self.inner.flux_relative_error,
            initial_peak: self.inner.initial_peak,
            final_peak: self.inner.final_peak,
            sharpening_ratio: self.inner.sharpening_ratio,
            history: self.inner.history.clone(),
            restored_sha256: hash_f64_le(&self.inner.restored),
        };
        serde_json::to_string(&report).map_err(to_js_err)
    }
}

/// Run 2D Richardson–Lucy deconvolution using a JSON `PsfSpec` (`gaussian2d`).
#[wasm_bindgen]
pub fn run_deconv_2d_wasm(
    image: &[f64],
    width: usize,
    height: usize,
    psf_spec_json: &str,
    params_json: Option<String>,
) -> Result<WasmDeconvResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let psf_spec: PsfSpec = serde_json::from_str(psf_spec_json).map_err(to_js_err)?;
    let params: DeconvParams = parse_partial_params(params_json)?;
    let inner =
        deconvolve_with_psf_spec(image, width, height, 1, &psf_spec, &params).map_err(to_js_err)?;
    Ok(WasmDeconvResult { inner })
}

/// Run 3D Richardson–Lucy deconvolution using a JSON `PsfSpec` (`gaussian3d` or `gibson_lanni3d`).
#[wasm_bindgen]
pub fn run_deconv_3d_wasm(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf_spec_json: &str,
    params_json: Option<String>,
) -> Result<WasmDeconvResult, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let psf_spec: PsfSpec = serde_json::from_str(psf_spec_json).map_err(to_js_err)?;
    let params: DeconvParams = parse_partial_params(params_json)?;
    let inner = deconvolve_with_psf_spec(volume, width, height, depth, &psf_spec, &params)
        .map_err(to_js_err)?;
    Ok(WasmDeconvResult { inner })
}

/// Run 2D/3D Richardson–Lucy deconvolution with a custom empirical PSF buffer.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_deconv_custom_psf_wasm(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    psf: &[f64],
    psf_w: usize,
    psf_h: usize,
    psf_d: usize,
    params_json: Option<String>,
) -> Result<WasmDeconvResult, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(psf_w, psf_h, psf_d.max(1), 1).map_err(to_js_err)?;
    let params: DeconvParams = parse_partial_params(params_json)?;
    let inner = richardson_lucy_3d(
        volume, width, height, depth, psf, psf_w, psf_h, psf_d, &params,
    )
    .map_err(to_js_err)?;
    Ok(WasmDeconvResult { inner })
}

/// Generate a normalized 3D Gibson–Lanni optical PSF as a `Float32Array`.
#[wasm_bindgen]
pub fn generate_gibson_lanni_psf_3d_f32(
    params_json: Option<String>,
) -> Result<Float32Array, JsValue> {
    let params: GibsonLanniPsfParams = parse_partial_params(params_json)?;
    crate::check_wasm_buffer_budget(params.size_x, params.size_y, params.size_z.max(1), 4)
        .map_err(to_js_err)?;
    let psf = generate_gibson_lanni_psf_3d(&params).map_err(to_js_err)?;
    let out: Vec<f32> = psf.into_iter().map(|v| v as f32).collect();
    Ok(Float32Array::from(out.as_slice()))
}

// ---------------------------------------------------------------------------
// 2. 3D Object Segmentation & MorphoLibJ-Style Metrics WASM Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Objects3dReportJson {
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
    threshold_used: f64,
    object_count: u32,
    objects: Vec<Object3dMetrics>,
    labels_sha256: String,
}

/// Zero-base64 handle to a 3D segmentation + MorphoLibJ metrics result.
#[wasm_bindgen]
pub struct WasmObjects3dResult {
    inner: Segmentation3dResult,
}

#[wasm_bindgen]
impl WasmObjects3dResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn depth(&self) -> usize {
        self.inner.depth
    }

    pub fn object_count(&self) -> u32 {
        self.inner.object_count
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.labels.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let report = Objects3dReportJson {
            width: self.inner.width,
            height: self.inner.height,
            depth: self.inner.depth,
            voxel_size_um: self.inner.voxel_size_um,
            threshold_used: self.inner.threshold_used,
            object_count: self.inner.object_count,
            objects: self.inner.objects.clone(),
            labels_sha256: hash_u32_le(&self.inner.labels),
        };
        serde_json::to_string(&report).map_err(to_js_err)
    }
}

/// Run end-to-end 3D thresholding, anisotropic EDT, H-maxima watershed, and MorphoLibJ metrics.
#[wasm_bindgen]
pub fn run_segment_objects_3d_wasm(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    params_json: Option<String>,
) -> Result<WasmObjects3dResult, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let params: Objects3dParams = parse_partial_params(params_json)?;
    let inner = segment_and_measure_3d(volume, width, height, depth, &params).map_err(to_js_err)?;
    Ok(WasmObjects3dResult { inner })
}

/// Compute MorphoLibJ 3D calibrated metrics JSON on an existing `Uint32Array` label volume.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_measure_objects_3d_json(
    labels: &[u32],
    intensity: Option<Vec<f64>>,
    width: usize,
    height: usize,
    depth: usize,
    dx_um: f64,
    dy_um: f64,
    dz_um: f64,
) -> Result<String, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let objects = measure_objects_3d(
        labels,
        intensity.as_deref(),
        width,
        height,
        depth,
        [dx_um, dy_um, dz_um],
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&objects).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// 3. Multi-Scale 2D & 3D Frangi Vesselness / Tubeness WASM Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct VesselnessReportJson {
    width: usize,
    height: usize,
    depth: usize,
    scales_evaluated: Vec<f64>,
    auto_c_per_scale: Vec<f64>,
    max_response: f64,
    mean_response: f64,
    vesselness_sha256: String,
    best_scale_sha256: String,
}

/// Zero-base64 handle to a 2D or 3D multi-scale Frangi vesselness volume and best-scale map.
#[wasm_bindgen]
pub struct WasmVesselnessResult {
    inner: VesselnessResult,
}

#[wasm_bindgen]
impl WasmVesselnessResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn depth(&self) -> usize {
        self.inner.depth
    }

    pub fn vesselness_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.vesselness.as_slice())
    }

    pub fn best_scale_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.best_scale.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let report = VesselnessReportJson {
            width: self.inner.width,
            height: self.inner.height,
            depth: self.inner.depth,
            scales_evaluated: self.inner.scales_evaluated.clone(),
            auto_c_per_scale: self.inner.auto_c_per_scale.clone(),
            max_response: self.inner.max_response,
            mean_response: self.inner.mean_response,
            vesselness_sha256: hash_f32_le(&self.inner.vesselness),
            best_scale_sha256: hash_f32_le(&self.inner.best_scale),
        };
        serde_json::to_string(&report).map_err(to_js_err)
    }
}

/// Run multi-scale 2D Frangi vesselness / tubeness filtering.
#[wasm_bindgen]
pub fn run_frangi_vesselness_2d_wasm(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmVesselnessResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: FrangiParams = parse_partial_params(params_json)?;
    let inner = frangi_vesselness_2d(image, width, height, &params).map_err(to_js_err)?;
    Ok(WasmVesselnessResult { inner })
}

/// Run multi-scale 3D Frangi vesselness / tubeness filtering.
#[wasm_bindgen]
pub fn run_frangi_vesselness_3d_wasm(
    volume: &[f64],
    width: usize,
    height: usize,
    depth: usize,
    params_json: Option<String>,
) -> Result<WasmVesselnessResult, JsValue> {
    let bps = if depth > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, depth.max(1), bps).map_err(to_js_err)?;
    let params: FrangiParams = parse_partial_params(params_json)?;
    let inner = frangi_vesselness_3d(volume, width, height, depth, &params).map_err(to_js_err)?;
    Ok(WasmVesselnessResult { inner })
}
