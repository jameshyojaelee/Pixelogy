//! Dedicated WASM exports for Wave V2-3 Track 3B Molecular Biology & Biochemistry Engines:
//! - EMSA / Gel-Shift Binding Assay (`analyze_emsa`, `fit_hill_binding_isotherm`)
//! - 2D-PAGE / DIGE Spot Matching (`analyze_2d_page_dige`)
//! - Cytokine / Proteome Array Profiler (`analyze_cytokine_array`)
//! - TLC Plate Quantifier (`analyze_tlc_plate`)

use pixelogy_engine::molbio::{
    analyze_2d_page_dige, analyze_cytokine_array, analyze_emsa, analyze_tlc_plate,
    fit_hill_binding_isotherm, CytokineArrayParams, DigeParams, EmsaParams, TlcParams,
};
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

/// Run EMSA / Gel-Shift Binding Assay (lane segmentation, bound/unbound integration, Hill Kd fit).
#[wasm_bindgen]
pub fn run_analyze_emsa_json(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: &str,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: EmsaParams = parse_partial_params(Some(params_json.to_string()))?;
    let report = analyze_emsa(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Fit a Hill / Langmuir binding isotherm directly on pre-extracted `(concentrations_nm, bound_fractions)`.
#[wasm_bindgen]
pub fn run_fit_hill_isotherm_json(
    concentrations_nm: &[f64],
    bound_fractions: &[f64],
    constrain_bounds: bool,
) -> Result<String, JsValue> {
    let fit = fit_hill_binding_isotherm(concentrations_nm, bound_fractions, constrain_bounds)
        .map_err(to_js_err)?;
    serde_json::to_string(&fit).map_err(to_js_err)
}

/// Run 2D-PAGE / DIGE spot detection, global translation/affine alignment, Hungarian matching,
/// and optional Cy2 internal-standard normalization.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_analyze_2d_page_dige_json(
    ref_gel: &[f64],
    test_gel: &[f64],
    width: usize,
    height: usize,
    cy2_ref: Option<Vec<f64>>,
    cy2_test: Option<Vec<f64>>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = 2 + usize::from(cy2_ref.is_some()) + usize::from(cy2_test.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: DigeParams = parse_partial_params(params_json)?;
    let report = analyze_2d_page_dige(
        ref_gel,
        test_gel,
        width,
        height,
        cy2_ref.as_deref(),
        cy2_test.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Cytokine / Proteome Array Profiler (tilted affine grid registration, annular background
/// subtraction, duplicate averaging with %CV, reference normalization, and optional control fold-change).
#[wasm_bindgen]
pub fn run_analyze_cytokine_array_json(
    membrane: &[f64],
    width: usize,
    height: usize,
    control_membrane: Option<Vec<f64>>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = 1 + usize::from(control_membrane.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let params: CytokineArrayParams = parse_partial_params(params_json)?;
    let report = analyze_cytokine_array(
        membrane,
        width,
        height,
        control_membrane.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run TLC Plate Quantifier (origin & solvent front detection, vertical lanes, Rf & % relative area).
#[wasm_bindgen]
pub fn run_analyze_tlc_plate_json(
    image: &[f64],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let params: TlcParams = parse_partial_params(params_json)?;
    let report = analyze_tlc_plate(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}
