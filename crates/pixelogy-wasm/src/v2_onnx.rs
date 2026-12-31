//! WebAssembly bindings for V2 ONNX license/SHA-256 verification, StarDist 2D & micro-SAM
//! post-processors, and overlap-tile instance stitching.

use pixelogy_engine::onnx::{
    decode_microsam_mask, decode_stardist_2d, plan_overlap_tiles, stitch_tile_instances,
    verify_model_manifest_and_bytes, MicroSamParams, OnnxModelManifest, StarDist2DParams,
    TileInstanceLabels,
};
use wasm_bindgen::prelude::*;

use crate::validate_onnx_manifest_str;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn parse_optional_json<T>(raw: Option<String>) -> Result<T, JsValue>
where
    T: serde::de::DeserializeOwned + Default,
{
    match raw {
        Some(text) if !text.trim().is_empty() => serde_json::from_str(&text).map_err(to_js_err),
        _ => Ok(T::default()),
    }
}

/// Validate an ONNX model manifest JSON against Pixelogy's strict permissive SPDX allowlist
/// and non-commercial/copyleft dataset firewall.
#[wasm_bindgen]
pub fn validate_onnx_model_manifest_json(manifest_json: &str) -> Result<String, JsValue> {
    validate_onnx_manifest_str(manifest_json).map_err(to_js_err)
}

/// Enforce mandatory SPDX allowlist + constant-time SHA-256 verification of ONNX model bytes.
#[wasm_bindgen]
pub fn verify_onnx_model_manifest_and_bytes_json(
    manifest_json: &str,
    model_bytes: &[u8],
) -> Result<String, JsValue> {
    let manifest: OnnxModelManifest = serde_json::from_str(manifest_json).map_err(to_js_err)?;
    let verified = verify_model_manifest_and_bytes(&manifest, model_bytes).map_err(to_js_err)?;
    serde_json::to_string(&verified).map_err(to_js_err)
}

/// Pure-Rust StarDist 2D post-processor: decodes `(H, W)` probabilities and `(N_rays, H, W)`
/// radial distances into non-overlapping star-convex polygon instances via polygon-IoU NMS.
#[wasm_bindgen]
pub fn decode_stardist_2d_json(
    prob: &[f32],
    dist: &[f32],
    height: usize,
    width: usize,
    n_rays: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, n_rays.saturating_add(1), 1)
        .map_err(to_js_err)?;
    let params: StarDist2DParams = parse_optional_json(params_json)?;
    let result =
        decode_stardist_2d(prob, dist, height, width, n_rays, &params).map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Pure-Rust micro-SAM post-processor: bilinear logit upsampling + point/box prompts +
/// thresholding + connected-component selection into clean binary/instance masks.
#[wasm_bindgen]
pub fn decode_microsam_mask_json(
    logits: &[f32],
    logit_height: usize,
    logit_width: usize,
    target_height: usize,
    target_width: usize,
    predicted_iou: Option<f32>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(logit_width, logit_height, 1, 1).map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(target_width, target_height, 1, 1).map_err(to_js_err)?;
    let params: MicroSamParams = parse_optional_json(params_json)?;
    let result = decode_microsam_mask(
        logits,
        logit_height,
        logit_width,
        target_height,
        target_width,
        predicted_iou,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Plan deterministic overlapping tiles with disjoint core regions for large-image inference.
#[wasm_bindgen]
pub fn plan_overlap_tiles_json(
    image_height: usize,
    image_width: usize,
    tile_size: usize,
    overlap: usize,
) -> Result<String, JsValue> {
    let tiles =
        plan_overlap_tiles(image_height, image_width, tile_size, overlap).map_err(to_js_err)?;
    serde_json::to_string(&tiles).map_err(to_js_err)
}

/// Stitch per-tile instance label maps across overlap zones via IoU matching.
#[wasm_bindgen]
pub fn stitch_tile_instances_json(
    image_height: usize,
    image_width: usize,
    tiles_json: &str,
    iou_match_thresh: f64,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(image_width, image_height, 1, 1).map_err(to_js_err)?;
    let tiles: Vec<TileInstanceLabels> = serde_json::from_str(tiles_json).map_err(to_js_err)?;
    let stitched = stitch_tile_instances(image_height, image_width, &tiles, iou_match_thresh)
        .map_err(to_js_err)?;
    serde_json::to_string(&stitched).map_err(to_js_err)
}
