//! Dedicated WASM exports for Wave V2-4 Track 4A (Microbiology & Plates + Pathology & Stereology RUO):
//! - Kirby–Bauer Disk Diffusion (`run_kirby_bauer_json`)
//! - Viral Plaque / FFU Assay (`run_viral_plaque_json`)
//! - Blue–White (X-Gal) & GFP Colony Screening (`run_colony_screening_xgal_json`, `run_colony_screening_gfp_json`)
//! - 96-Well / Single-Well ELISPOT & 2/3-Color FluoroSpot (`run_elispot_json`)
//! - Hemocytometer & Trypan Blue Viability (`run_hemocytometer_json`)
//! - Transwell Invasion with Pore Rejection (`run_transwell_invasion_json`)
//! - Organoid Radial Core–Shell Viability (`run_organoid_viability_json`)
//! - IHC Biomarker Scoring — Ki-67, HER2, ER/PR Allred, PD-L1 TPS & CPS (`run_ihc_scoring_json`, RUO)
//! - Brightfield Special Stains — Masson, Picrosirius, Oil Red O, Alizarin Red, SA-beta-gal (`run_brightfield_stain_json`, RUO)
//! - Unbiased Stereology — Cavalieri Volume & Gundersen CE (`run_stereology_cavalieri_counts_json`, `run_stereology_cavalieri_masks_json`, RUO)
//! - Unbiased Stereology — Optical Fractionator (`run_stereology_fractionator_json`, RUO)

use pixelogy_engine::microbio::{
    analyze_colony_screening_gfp, analyze_colony_screening_xgal, analyze_elispot,
    analyze_hemocytometer, analyze_kirby_bauer, analyze_organoid_viability,
    analyze_transwell_invasion, analyze_viral_plaque, ColonyScreeningParams, EliSpotParams,
    HemocytometerParams, KirbyBauerParams, OrganoidViabilityParams, TranswellInvasionParams,
    ViralPlaqueParams,
};
use pixelogy_engine::pathology::{
    analyze_brightfield_stain, analyze_ihc_scoring, analyze_stereology_cavalieri,
    analyze_stereology_cavalieri_masks, analyze_stereology_fractionator, BrightfieldStainParams,
    CavalieriParams, CavalieriSectionInput, FractionatorParams, FractionatorSectionInput,
    IhcScoringParams,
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

// ---------------------------------------------------------------------------
// Microbiology & Plates Suite WASM Exports
// ---------------------------------------------------------------------------

/// Run Kirby–Bauer disk diffusion radial profiling & halo diameter (mm) quantification.
#[wasm_bindgen]
pub fn run_kirby_bauer_json(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: KirbyBauerParams = parse_partial_params(params_json)?;
    let report = analyze_kirby_bauer(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run single-dish or multi-well viral plaque / FFU counting and serial-dilution PFU/mL calculation.
#[wasm_bindgen]
pub fn run_viral_plaque_json(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: ViralPlaqueParams = parse_partial_params(params_json)?;
    let report = analyze_viral_plaque(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run X-Gal Blue–White RGB chrominance colony screening on planar RGB channels.
#[wasm_bindgen]
pub fn run_colony_screening_xgal_json(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: ColonyScreeningParams = parse_partial_params(params_json)?;
    let report =
        analyze_colony_screening_xgal(r, g, b, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run dual-channel GFP+ / GFP- fluorescence colony screening.
#[wasm_bindgen]
pub fn run_colony_screening_gfp_json(
    total_channel: &[f32],
    gfp_channel: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: ColonyScreeningParams = parse_partial_params(params_json)?;
    let report = analyze_colony_screening_gfp(total_channel, gfp_channel, width, height, &params)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run single-well or 96-well brightfield ELISPOT or 2/3-color FluoroSpot on flat `(C, H, W)` planes.
#[wasm_bindgen]
pub fn run_elispot_json(
    channels_flat: &[f32],
    channel_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    if channel_count == 0 || channel_count > 3 {
        return Err(JsValue::from_str(
            "run_elispot_json requires channel_count in 1..=3",
        ));
    }
    let plane_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str(&format!("invalid dims {width}x{height}")))?;
    let expected = channel_count
        .checked_mul(plane_len)
        .ok_or_else(|| JsValue::from_str("channel buffer size overflow"))?;
    if channels_flat.len() != expected {
        return Err(JsValue::from_str(&format!(
            "channels_flat length {} does not match {}x{}x{} ({expected})",
            channels_flat.len(),
            channel_count,
            width,
            height
        )));
    }
    let params: EliSpotParams = parse_partial_params(params_json)?;
    let slices: Vec<&[f32]> = (0..channel_count)
        .map(|c| &channels_flat[c * plane_len..(c + 1) * plane_len])
        .collect();
    let report = analyze_elispot(&slices, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Improved Neubauer hemocytometer grid detection and Trypan-blue live/dead cell counting.
#[wasm_bindgen]
pub fn run_hemocytometer_json(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: HemocytometerParams = parse_partial_params(params_json)?;
    let report = analyze_hemocytometer(r, g, b, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run crystal-violet Transwell invasion cell counting with circular membrane-pore rejection.
#[wasm_bindgen]
pub fn run_transwell_invasion_json(
    image: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: TranswellInvasionParams = parse_partial_params(params_json)?;
    let report = analyze_transwell_invasion(image, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Calcein-AM (live rim) vs PI/EthD-1 (necrotic core) organoid core–shell radial viability.
#[wasm_bindgen]
pub fn run_organoid_viability_json(
    calcein: &[f32],
    pi: &[f32],
    organoid_mask: Option<Vec<u8>>,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: OrganoidViabilityParams = parse_partial_params(params_json)?;
    let report = analyze_organoid_viability(
        calcein,
        pi,
        organoid_mask.as_deref(),
        width,
        height,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

// ---------------------------------------------------------------------------
// Pathology & Design-Based Stereology Suite WASM Exports (RUO)
// ---------------------------------------------------------------------------

/// Run Beer–Lambert IHC biomarker scoring (Ki-67, HER2 0/1+/2+/3+, ER/PR Allred, PD-L1 TPS/CPS).
/// Permanently embeds the Research Use Only (RUO) notice.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn run_ihc_scoring_json(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    nuclei_labels: Option<Vec<u32>>,
    cell_class_mask: Option<Vec<u8>>,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 3, 1).map_err(to_js_err)?;
    let params: IhcScoringParams = parse_partial_params(params_json)?;
    let report = analyze_ihc_scoring(
        r,
        g,
        b,
        width,
        height,
        nuclei_labels.as_deref(),
        cell_class_mask.as_deref(),
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run calibrated Ruifrok–Johnston brightfield special-stain OD quantification (Masson's Trichrome,
/// Picrosirius Red, Oil Red O, Alizarin Red S, SA-beta-gal). Permanently embeds RUO notice.
#[wasm_bindgen]
pub fn run_brightfield_stain_json(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: BrightfieldStainParams = parse_partial_params(params_json)?;
    let report = analyze_brightfield_stain(r, g, b, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Cavalieri volume & Gundersen CE (m=0, m=1) estimation from JSON section point counts (RUO).
#[wasm_bindgen]
pub fn run_stereology_cavalieri_counts_json(
    sections_json: String,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let sections: Vec<CavalieriSectionInput> =
        serde_json::from_str(&sections_json).map_err(to_js_err)?;
    let params: CavalieriParams = parse_partial_params(params_json)?;
    let report = analyze_stereology_cavalieri(&sections, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Cavalieri volume & Gundersen CE (m=0, m=1) estimation from a flat `(S, H, W)` mask stack (RUO).
#[wasm_bindgen]
pub fn run_stereology_cavalieri_masks_json(
    masks_flat: &[u8],
    section_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let params: CavalieriParams = parse_partial_params(params_json)?;
    let report =
        analyze_stereology_cavalieri_masks(masks_flat, section_count, width, height, &params)
            .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run Optical Fractionator unbiased counting frame population & CE estimation (RUO).
#[wasm_bindgen]
pub fn run_stereology_fractionator_json(
    sections_json: String,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let sections: Vec<FractionatorSectionInput> =
        serde_json::from_str(&sections_json).map_err(to_js_err)?;
    let params: FractionatorParams = parse_partial_params(params_json)?;
    let report = analyze_stereology_fractionator(&sections, &params).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}
