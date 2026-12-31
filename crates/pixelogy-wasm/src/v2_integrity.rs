//! Dedicated `wasm-bindgen` exports for the Local Proofig / ImageTwin-Style
//! Cross-Panel, Cross-Folder & Intra-Panel Manuscript Integrity Scanner and
//! Western Blot Splice-Seam Detector (`pixelogy_engine::manuscript_scanner`).
//!
//! All raw image planes cross the WASM boundary as zero-base64 native JS TypedArrays
//! (`Float64Array`).

use js_sys::Float64Array;
use pixelogy_engine::manuscript_scanner::{
    apply_dihedral_transform, detect_blot_splice_seams, scan_manuscript_panels, DihedralTransform,
    ManuscriptPanelInput, ManuscriptScanParams, SpliceSeamParams,
};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn default_true() -> bool {
    true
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

#[derive(Debug, Clone, Deserialize)]
struct WasmPanelMeta {
    panel_id: String,
    #[serde(default)]
    folder_group: Option<String>,
    #[serde(default)]
    inset_parent_id: Option<String>,
    #[serde(default = "default_true")]
    check_splice_seams: bool,
    width: usize,
    height: usize,
}

/// Zero-base64 WASM handle for an image transformed by one of the 8 dihedral symmetries.
#[wasm_bindgen]
pub struct WasmTransformedPanel {
    width: usize,
    height: usize,
    pixels: Vec<f64>,
}

#[wasm_bindgen]
impl WasmTransformedPanel {
    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn pixels_f64(&self) -> Float64Array {
        Float64Array::from(self.pixels.as_slice())
    }
}

/// Stateful zero-base64 manuscript scanner handle allowing incremental panel ingestion
/// across folders before running `scan_json`.
#[wasm_bindgen]
pub struct WasmManuscriptScanner {
    panels: Vec<ManuscriptPanelInput>,
}

impl Default for WasmManuscriptScanner {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl WasmManuscriptScanner {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self { panels: Vec::new() }
    }

    pub fn panel_count(&self) -> usize {
        self.panels.len()
    }

    pub fn clear(&mut self) {
        self.panels.clear();
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_panel(
        &mut self,
        panel_id: &str,
        pixels: &[f64],
        width: usize,
        height: usize,
        folder_group: Option<String>,
        inset_parent_id: Option<String>,
        check_splice_seams: Option<bool>,
    ) -> Result<(), JsValue> {
        crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
        let expected = width
            .checked_mul(height)
            .filter(|&n| n > 0)
            .ok_or_else(|| JsValue::from_str(&format!("invalid 2D dimensions {width}x{height}")))?;
        let existing_total: u64 = self.panels.iter().map(|p| p.pixels.len() as u64).sum();
        if existing_total.saturating_add(expected as u64) > crate::MAX_WASM_DECODED_BYTES {
            return Err(JsValue::from_str(
                "WASM_MEMORY_LIMIT_EXCEEDED: cumulative manuscript panels exceed WebAssembly safe memory budget. Scan in smaller batches or use pixelogy-hpc.",
            ));
        }
        if pixels.len() != expected {
            return Err(JsValue::from_str(&format!(
                "panel '{panel_id}' buffer length {} does not match {width}x{height} ({expected})",
                pixels.len()
            )));
        }
        self.panels.push(ManuscriptPanelInput {
            panel_id: panel_id.to_string(),
            folder_group,
            inset_parent_id,
            check_splice_seams: check_splice_seams.unwrap_or(true),
            width,
            height,
            pixels: pixels.to_vec(),
        });
        Ok(())
    }

    pub fn scan_json(&self, params_json: Option<String>) -> Result<String, JsValue> {
        let params: ManuscriptScanParams = parse_partial_params(params_json)?;
        let report = scan_manuscript_panels(&self.panels, &params).map_err(to_js_err)?;
        serde_json::to_string(&report).map_err(to_js_err)
    }
}

/// Run the full cross-panel, cross-folder, and intra-panel manuscript integrity scanner
/// over a packed zero-base64 `Float64Array` buffer + JSON panel metadata descriptors.
#[wasm_bindgen]
pub fn scan_manuscript_panels_wasm(
    flat_pixels: &[f64],
    panels_meta_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let metas: Vec<WasmPanelMeta> = serde_json::from_str(panels_meta_json).map_err(to_js_err)?;
    let params: ManuscriptScanParams = parse_partial_params(params_json)?;

    let mut total_expected = 0usize;
    let mut lengths = Vec::with_capacity(metas.len());
    for m in &metas {
        crate::check_wasm_buffer_budget(m.width, m.height, 1, 1).map_err(to_js_err)?;
        let len = m
            .width
            .checked_mul(m.height)
            .filter(|&n| n > 0)
            .ok_or_else(|| {
                JsValue::from_str(&format!(
                    "panel '{}' has invalid dimensions {}x{}",
                    m.panel_id, m.width, m.height
                ))
            })?;
        total_expected = total_expected
            .checked_add(len)
            .ok_or_else(|| JsValue::from_str("total pixel buffer size overflow"))?;
        if (total_expected as u64) > crate::MAX_WASM_DECODED_BYTES {
            return Err(JsValue::from_str(
                "WASM_MEMORY_LIMIT_EXCEEDED: cumulative manuscript panels exceed WebAssembly safe memory budget. Scan in smaller batches or use pixelogy-hpc.",
            ));
        }
        lengths.push(len);
    }

    if flat_pixels.len() != total_expected {
        return Err(JsValue::from_str(&format!(
            "flat_pixels length {} does not match total expected pixels ({total_expected})",
            flat_pixels.len()
        )));
    }

    let mut panels = Vec::with_capacity(metas.len());
    let mut offset = 0usize;
    for (meta, len) in metas.into_iter().zip(lengths) {
        panels.push(ManuscriptPanelInput {
            panel_id: meta.panel_id,
            folder_group: meta.folder_group,
            inset_parent_id: meta.inset_parent_id,
            check_splice_seams: meta.check_splice_seams,
            width: meta.width,
            height: meta.height,
            pixels: flat_pixels[offset..offset + len].to_vec(),
        });
        offset += len;
    }

    let report = scan_manuscript_panels(&panels, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run the 1D vertical & horizontal Western blot / gel splice-seam detector on a single panel.
#[wasm_bindgen]
pub fn detect_blot_splice_seams_wasm(
    pixels: &[f64],
    width: usize,
    height: usize,
    panel_id: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: SpliceSeamParams = parse_partial_params(params_json)?;
    let seams =
        detect_blot_splice_seams(pixels, width, height, panel_id, &params).map_err(to_js_err)?;
    serde_json::to_string(&seams).map_err(to_js_err)
}

/// Apply one of the 8 dihedral transforms (`identity`, `rot90`, `rot180`, `rot270`,
/// `flip_h`, `flip_v`, `flip_h_rot90`, `flip_v_rot90`) to a 2D panel.
#[wasm_bindgen]
pub fn apply_dihedral_transform_wasm(
    pixels: &[f64],
    width: usize,
    height: usize,
    transform_name: &str,
) -> Result<WasmTransformedPanel, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let transform: DihedralTransform =
        serde_json::from_str(&format!("\"{transform_name}\"")).map_err(to_js_err)?;
    let (out, dst_w, dst_h) =
        apply_dihedral_transform(pixels, width, height, transform).map_err(to_js_err)?;
    Ok(WasmTransformedPanel {
        width: dst_w,
        height: dst_h,
        pixels: out,
    })
}
