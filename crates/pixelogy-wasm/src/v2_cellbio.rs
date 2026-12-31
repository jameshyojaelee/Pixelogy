//! Dedicated WASM exports for Wave V2-3 Track 3C (Cell Biology & Cytogenetics):
//! - RNAscope / smFISH / DNA-FISH Dots-per-Cell (`run_fish_dots_json`)
//! - Comet Assay — Single-Cell DNA Damage (`run_comet_assay_wasm`)
//! - FRAP — Fluorescence Recovery After Photobleaching (`run_frap_traces_json`, `run_frap_stack_json`)

use js_sys::Uint32Array;
use pixelogy_engine::cellbio::{
    analyze_comet_assay, analyze_fish_dots, analyze_frap_stack, analyze_frap_traces,
    CometAssayParams, CometAssayReport, CometCohortSummary, CometMetrics, CometTailDirection,
    FishDotsParams, FrapParams,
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

// ---------------------------------------------------------------------------
// 1. RNAscope / smFISH / DNA-FISH Dots-per-Cell WASM Bindings
// ---------------------------------------------------------------------------

/// Run RNAscope / smFISH / dual-probe DNA-FISH puncta detection and per-cell scoring.
/// Returns JSON-serialized `FishDotsReport` (permanently carrying the RUO notice).
#[wasm_bindgen]
pub fn run_fish_dots_json(
    label_mask: &[u32],
    primary_probe: &[f32],
    secondary_probe: Option<Vec<f32>>,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = 2 + usize::from(secondary_probe.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: FishDotsParams = parse_partial_params(params_json)?;
    let report = analyze_fish_dots(
        label_mask,
        primary_probe,
        secondary_probe.as_deref(),
        width,
        height,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// 2. Comet Assay — Single-Cell DNA Damage WASM Bindings
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize, Deserialize)]
struct CometAssayReportJson {
    width: usize,
    height: usize,
    pixel_size_um: f64,
    requested_tail_direction: CometTailDirection,
    resolved_tail_direction: CometTailDirection,
    threshold_used: f64,
    global_background: f64,
    comet_count: usize,
    rejected_border_count: usize,
    rejected_debris_count: usize,
    comets: Vec<CometMetrics>,
    cohort_summary: Option<CometCohortSummary>,
    labels_sha256: String,
    report_sha256: String,
}

/// Zero-base64 handle to a Comet Assay segmentation + DNA damage analysis result.
#[wasm_bindgen]
pub struct WasmCometAssayResult {
    inner: CometAssayReport,
}

#[wasm_bindgen]
impl WasmCometAssayResult {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn comet_count(&self) -> usize {
        self.inner.comet_count
    }

    pub fn labels_u32(&self) -> Uint32Array {
        Uint32Array::from(self.inner.labels.as_slice())
    }

    pub fn report_json(&self) -> Result<String, JsValue> {
        let report = CometAssayReportJson {
            width: self.inner.width,
            height: self.inner.height,
            pixel_size_um: self.inner.pixel_size_um,
            requested_tail_direction: self.inner.requested_tail_direction,
            resolved_tail_direction: self.inner.resolved_tail_direction,
            threshold_used: self.inner.threshold_used,
            global_background: self.inner.global_background,
            comet_count: self.inner.comet_count,
            rejected_border_count: self.inner.rejected_border_count,
            rejected_debris_count: self.inner.rejected_debris_count,
            comets: self.inner.comets.clone(),
            cohort_summary: self.inner.cohort_summary.clone(),
            labels_sha256: self.inner.labels_sha256.clone(),
            report_sha256: self.inner.report_sha256.clone(),
        };
        serde_json::to_string(&report).map_err(to_js_err)
    }
}

/// Run single-cell Comet Assay detection, head/tail separation, and Olive Tail Moment analysis.
#[wasm_bindgen]
pub fn run_comet_assay_wasm(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<WasmCometAssayResult, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: CometAssayParams = parse_partial_params(params_json)?;
    let inner = analyze_comet_assay(image, width, height, &params).map_err(to_js_err)?;
    Ok(WasmCometAssayResult { inner })
}

// ---------------------------------------------------------------------------
// 3. FRAP — Fluorescence Recovery After Photobleaching WASM Bindings
// ---------------------------------------------------------------------------

/// Run FRAP Phair double normalization + single/bi-exponential fitting from pre-extracted traces.
#[wasm_bindgen]
pub fn run_frap_traces_json(
    time_s: &[f64],
    bleach: &[f64],
    reference: Option<Vec<f64>>,
    background: Option<Vec<f64>>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: FrapParams = parse_partial_params(params_json)?;
    let report = analyze_frap_traces(
        time_s,
        bleach,
        reference.as_deref(),
        background.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run FRAP recovery analysis directly from a raw `(T, H, W)` `Float32Array` stack + `Uint8Array` ROI masks.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_frap_stack_json(
    frames_f32: &[f32],
    frames: usize,
    width: usize,
    height: usize,
    time_s: &[f64],
    bleach_mask: &[u8],
    reference_mask: Option<Vec<u8>>,
    background_mask: Option<Vec<u8>>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let bps = if frames > 1 { 4 } else { 1 };
    crate::check_wasm_buffer_budget(width, height, frames.max(1), bps).map_err(to_js_err)?;
    let params: FrapParams = parse_partial_params(params_json)?;
    let bleach_b: Vec<bool> = bleach_mask.iter().map(|&v| v != 0).collect();
    let ref_b: Option<Vec<bool>> = reference_mask.map(|m| m.into_iter().map(|v| v != 0).collect());
    let bg_b: Option<Vec<bool>> = background_mask.map(|m| m.into_iter().map(|v| v != 0).collect());
    let report = analyze_frap_stack(
        frames_f32,
        frames,
        width,
        height,
        time_s,
        &bleach_b,
        ref_b.as_deref(),
        bg_b.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}
