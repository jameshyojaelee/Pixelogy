//! Dedicated `wasm-bindgen` exports for the deterministic Random Forest Pixel Classifier
//! (`pixelogy_engine::pixel_classifier`).
//!
//! All image planes, class label maps, and per-class probability maps cross the WASM boundary
//! as zero-base64 native JS TypedArrays (`Float64Array`, `Uint8Array`, `Float32Array`).

use js_sys::{Float32Array, Uint8Array};
use pixelogy_engine::pixel_classifier::{
    describe_features, predict_pixel_classifier, train_and_predict_from_mask,
    train_and_predict_from_samples, train_pixel_classifier_from_mask,
    train_pixel_classifier_from_samples, BrushSample, ClassifierDiagnostics, FeatureConfig,
    PixelClassifierParams, PredictionResult, TrainedPixelClassifier,
};
use pixelogy_engine::provenance::hash_bytes_sha256;
use serde::Serialize;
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

fn split_flat_channels(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
) -> Result<Vec<&[f64]>, JsValue> {
    if num_channels == 0 {
        return Err(JsValue::from_str("num_channels must be >= 1"));
    }
    crate::check_wasm_buffer_budget(width, height, num_channels, 1).map_err(to_js_err)?;
    let plane_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid 2D dimensions {width}x{height}")))?;
    let expected = plane_len
        .checked_mul(num_channels)
        .ok_or_else(|| JsValue::from_str("channel buffer size overflow"))?;
    if flat_channels.len() != expected {
        return Err(JsValue::from_str(&format!(
            "flat_channels length {} does not match {num_channels}x{width}x{height} ({expected})",
            flat_channels.len()
        )));
    }
    let mut out = Vec::with_capacity(num_channels);
    for c in 0..num_channels {
        let start = c * plane_len;
        out.push(&flat_channels[start..start + plane_len]);
    }
    Ok(out)
}

fn prediction_summary_json(pred: &PredictionResult) -> Result<String, JsValue> {
    let mut counts = vec![0usize; pred.class_ids.len()];
    for &cid in &pred.class_map {
        if let Some(pos) = pred.class_ids.iter().position(|&c| c == cid) {
            counts[pos] += 1;
        }
    }
    let summary = serde_json::json!({
        "width": pred.width,
        "height": pred.height,
        "class_ids": pred.class_ids,
        "class_pixel_counts": counts,
        "class_map_sha256": hash_bytes_sha256(&pred.class_map),
    });
    serde_json::to_string(&summary).map_err(to_js_err)
}

/// Zero-base64 WASM handle for a full-image pixel classification prediction.
#[wasm_bindgen]
pub struct WasmPixelClassifierPrediction {
    inner: PredictionResult,
}

#[wasm_bindgen]
impl WasmPixelClassifierPrediction {
    pub fn width(&self) -> usize {
        self.inner.width
    }

    pub fn height(&self) -> usize {
        self.inner.height
    }

    pub fn num_classes(&self) -> usize {
        self.inner.class_ids.len()
    }

    pub fn class_ids_u8(&self) -> Uint8Array {
        Uint8Array::from(self.inner.class_ids.as_slice())
    }

    pub fn class_map_u8(&self) -> Uint8Array {
        Uint8Array::from(self.inner.class_map.as_slice())
    }

    /// Planar flat probability buffer `[class_index * width * height + y * width + x]`.
    pub fn probabilities_f32(&self) -> Float32Array {
        Float32Array::from(self.inner.probabilities.as_slice())
    }

    /// Single-class `width * height` probability map for `class_index` (`0..num_classes`).
    pub fn class_probability_map_f32(&self, class_index: usize) -> Result<Float32Array, JsValue> {
        let plane = self
            .inner
            .class_probability_map(class_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!(
                    "class_index {class_index} out of bounds (num_classes={})",
                    self.inner.class_ids.len()
                ))
            })?;
        Ok(Float32Array::from(plane))
    }

    pub fn summary_json(&self) -> Result<String, JsValue> {
        prediction_summary_json(&self.inner)
    }
}

/// Zero-base64 WASM handle for a trained Random Forest pixel classifier + OOB diagnostics.
#[wasm_bindgen]
pub struct WasmTrainedPixelClassifier {
    model: TrainedPixelClassifier,
    diagnostics: ClassifierDiagnostics,
}

#[wasm_bindgen]
impl WasmTrainedPixelClassifier {
    pub fn diagnostics_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.diagnostics).map_err(to_js_err)
    }

    pub fn model_json(&self) -> Result<String, JsValue> {
        self.model.to_json().map_err(to_js_err)
    }

    pub fn predict(
        &self,
        flat_channels: &[f64],
        num_channels: usize,
        width: usize,
        height: usize,
    ) -> Result<WasmPixelClassifierPrediction, JsValue> {
        let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
        let pred =
            predict_pixel_classifier(&self.model, &channels, width, height).map_err(to_js_err)?;
        Ok(WasmPixelClassifierPrediction { inner: pred })
    }
}

/// Zero-base64 WASM handle for single-pass interactive train + full-image predict.
#[wasm_bindgen]
pub struct WasmPixelClassifierRun {
    model: TrainedPixelClassifier,
    diagnostics: ClassifierDiagnostics,
    prediction: PredictionResult,
}

#[wasm_bindgen]
impl WasmPixelClassifierRun {
    pub fn diagnostics_json(&self) -> Result<String, JsValue> {
        serde_json::to_string(&self.diagnostics).map_err(to_js_err)
    }

    pub fn model_json(&self) -> Result<String, JsValue> {
        self.model.to_json().map_err(to_js_err)
    }

    pub fn width(&self) -> usize {
        self.prediction.width
    }

    pub fn height(&self) -> usize {
        self.prediction.height
    }

    pub fn num_classes(&self) -> usize {
        self.prediction.class_ids.len()
    }

    pub fn class_ids_u8(&self) -> Uint8Array {
        Uint8Array::from(self.prediction.class_ids.as_slice())
    }

    pub fn class_map_u8(&self) -> Uint8Array {
        Uint8Array::from(self.prediction.class_map.as_slice())
    }

    pub fn probabilities_f32(&self) -> Float32Array {
        Float32Array::from(self.prediction.probabilities.as_slice())
    }

    pub fn class_probability_map_f32(&self, class_index: usize) -> Result<Float32Array, JsValue> {
        let plane = self
            .prediction
            .class_probability_map(class_index)
            .ok_or_else(|| {
                JsValue::from_str(&format!(
                    "class_index {class_index} out of bounds (num_classes={})",
                    self.prediction.class_ids.len()
                ))
            })?;
        Ok(Float32Array::from(plane))
    }

    pub fn summary_json(&self) -> Result<String, JsValue> {
        prediction_summary_json(&self.prediction)
    }
}

/// Train a Random Forest pixel classifier from a 2D brush mask (`0` = unlabeled, `1..=255` = class).
#[wasm_bindgen]
pub fn train_pixel_classifier_mask_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    brush_mask: &[u8],
    params_json: Option<String>,
) -> Result<WasmTrainedPixelClassifier, JsValue> {
    let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
    let params: PixelClassifierParams = parse_partial_params(params_json)?;
    let res = train_pixel_classifier_from_mask(&channels, width, height, brush_mask, &params)
        .map_err(to_js_err)?;
    Ok(WasmTrainedPixelClassifier {
        model: res.model,
        diagnostics: res.diagnostics,
    })
}

/// Train a Random Forest pixel classifier from explicit JSON `BrushSample[]` coordinates.
#[wasm_bindgen]
pub fn train_pixel_classifier_samples_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    samples_json: &str,
    params_json: Option<String>,
) -> Result<WasmTrainedPixelClassifier, JsValue> {
    let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
    let samples: Vec<BrushSample> = serde_json::from_str(samples_json).map_err(to_js_err)?;
    let params: PixelClassifierParams = parse_partial_params(params_json)?;
    let res = train_pixel_classifier_from_samples(&channels, width, height, &samples, &params)
        .map_err(to_js_err)?;
    Ok(WasmTrainedPixelClassifier {
        model: res.model,
        diagnostics: res.diagnostics,
    })
}

/// Single-pass interactive feature extraction + brush-mask training + full-image prediction.
#[wasm_bindgen]
pub fn train_and_predict_pixel_classifier_mask_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    brush_mask: &[u8],
    params_json: Option<String>,
) -> Result<WasmPixelClassifierRun, JsValue> {
    let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
    let params: PixelClassifierParams = parse_partial_params(params_json)?;
    let res = train_and_predict_from_mask(&channels, width, height, brush_mask, &params)
        .map_err(to_js_err)?;
    Ok(WasmPixelClassifierRun {
        model: res.model,
        diagnostics: res.diagnostics,
        prediction: res.prediction,
    })
}

/// Single-pass interactive feature extraction + explicit-sample training + full-image prediction.
#[wasm_bindgen]
pub fn train_and_predict_pixel_classifier_samples_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    samples_json: &str,
    params_json: Option<String>,
) -> Result<WasmPixelClassifierRun, JsValue> {
    let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
    let samples: Vec<BrushSample> = serde_json::from_str(samples_json).map_err(to_js_err)?;
    let params: PixelClassifierParams = parse_partial_params(params_json)?;
    let res = train_and_predict_from_samples(&channels, width, height, &samples, &params)
        .map_err(to_js_err)?;
    Ok(WasmPixelClassifierRun {
        model: res.model,
        diagnostics: res.diagnostics,
        prediction: res.prediction,
    })
}

/// Deserialize a persisted `TrainedPixelClassifier` JSON recipe and predict on a 1..C channel image.
#[wasm_bindgen]
pub fn predict_pixel_classifier_json_wasm(
    model_json: &str,
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
) -> Result<WasmPixelClassifierPrediction, JsValue> {
    let model = TrainedPixelClassifier::from_json(model_json).map_err(to_js_err)?;
    let channels = split_flat_channels(flat_channels, num_channels, width, height)?;
    let pred = predict_pixel_classifier(&model, &channels, width, height).map_err(to_js_err)?;
    Ok(WasmPixelClassifierPrediction { inner: pred })
}

/// Enumerate the multi-scale `FeatureDescriptor[]` metadata JSON for `num_channels` and optional
/// `FeatureConfig` JSON.
#[wasm_bindgen]
pub fn describe_pixel_classifier_features_json(
    num_channels: usize,
    feature_config_json: Option<String>,
) -> Result<String, JsValue> {
    let config: FeatureConfig = parse_partial_params(feature_config_json)?;
    let descriptors = describe_features(num_channels, &config).map_err(to_js_err)?;
    serde_json::to_string(&descriptors).map_err(to_js_err)
}
