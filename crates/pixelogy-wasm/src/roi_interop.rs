//! ImageJ/Fiji `.roi` and `RoiSet.zip` bindings. ROIs cross the boundary as `ImageJRoi` JSON.

use crate::to_js_err;
use pixelogy_codecs::{decode_roi, decode_roi_zip, encode_roi, encode_roi_zip, ImageJRoi};
use wasm_bindgen::prelude::*;

/// Decode one `.roi` file into `ImageJRoi` JSON.
#[wasm_bindgen]
pub fn decode_imagej_roi_wasm(bytes: &[u8]) -> Result<String, JsValue> {
    serde_json::to_string(&decode_roi(bytes).map_err(to_js_err)?).map_err(to_js_err)
}

/// Decode a `RoiSet.zip` archive into a JSON array of `ImageJRoi`.
#[wasm_bindgen]
pub fn decode_imagej_roi_zip_wasm(bytes: &[u8]) -> Result<String, JsValue> {
    serde_json::to_string(&decode_roi_zip(bytes).map_err(to_js_err)?).map_err(to_js_err)
}

/// Encode one `ImageJRoi` JSON object as `.roi` bytes. Missing fields use their defaults.
#[wasm_bindgen]
pub fn encode_imagej_roi_wasm(roi_json: &str) -> Result<Vec<u8>, JsValue> {
    let roi: ImageJRoi = serde_json::from_str(roi_json).map_err(to_js_err)?;
    encode_roi(&roi).map_err(to_js_err)
}

/// Encode a JSON array of `ImageJRoi` as `RoiSet.zip` bytes.
#[wasm_bindgen]
pub fn encode_imagej_roi_zip_wasm(rois_json: &str) -> Result<Vec<u8>, JsValue> {
    let rois: Vec<ImageJRoi> = serde_json::from_str(rois_json).map_err(to_js_err)?;
    encode_roi_zip(&rois).map_err(to_js_err)
}
