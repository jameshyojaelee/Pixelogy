//! Dedicated `wasm-bindgen` exports for Whole-Slide Pathology AI, Spatial Margin Bands,
//! Tissue Patch Embeddings & Attention-MIL, Cell Phenotyping with Spatial-Gap / Slide Holdout,
//! Serial-Section Multi-Stain Registration, and Edge-Aware Smart Tissue Wand.

use js_sys::Float64Array;
use pixelogy_engine::embeddings::{
    cluster_patch_embeddings, compute_embedding_pca_rgb, extract_patch_embeddings,
    find_similar_tissue, predict_attention_mil, train_attention_mil, AttentionMilConfig,
    PatchEmbeddingGrid, SlideEmbeddingBag, TrainedAttentionMil,
};
use pixelogy_engine::phenotyper::{
    extract_cell_features_from_image, split_spatial_block_with_gap,
    train_and_validate_cell_phenotyper, CellFeatureSample, PhenotyperConfig,
};
use pixelogy_engine::registration::{
    register_serial_slides, transfer_polygons_checked, warp_plane_moving_to_fixed,
    RegistrationConfig, RegistrationTransform, TransferredPolygon,
};
use pixelogy_engine::spatial::{
    compute_tumor_margin_distance_bands, rasterize_polygon_mask, LabeledCellPoint,
};
use pixelogy_engine::wand::{run_smart_tissue_wand, SmartWandConfig};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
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
        .ok_or_else(|| JsValue::from_str("channel buffer overflow"))?;
    if flat_channels.len() != expected {
        return Err(JsValue::from_str(&format!(
            "flat_channels length {} != {num_channels}x{width}x{height} ({expected})",
            flat_channels.len()
        )));
    }
    let mut out = Vec::with_capacity(num_channels);
    for c in 0..num_channels {
        out.push(&flat_channels[c * plane_len..(c + 1) * plane_len]);
    }
    Ok(out)
}

fn parse_optional_json<T: serde::de::DeserializeOwned + Default>(
    raw: Option<String>,
) -> Result<T, JsValue> {
    match raw {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s).map_err(to_js_err),
        _ => Ok(T::default()),
    }
}

/// Rasterize a closed 2D polygon `[[x,y], ...]` into a `Uint8Array` (`0` or `1`).
#[wasm_bindgen]
pub fn rasterize_polygon_mask_wasm(
    polygon_json: &str,
    width: usize,
    height: usize,
) -> Result<Vec<u8>, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 1).map_err(to_js_err)?;
    let poly: Vec<(f64, f64)> = serde_json::from_str(polygon_json).map_err(to_js_err)?;
    let mask = rasterize_polygon_mask(&poly, width, height).map_err(to_js_err)?;
    Ok(mask.into_iter().map(u8::from).collect())
}

/// Compute signed tumor-margin distance bands (`cells/mm^2` when calibrated; `null` physical
/// units when uncalibrated) from a binary region mask and labeled cells.
#[wasm_bindgen]
pub fn compute_tumor_margin_bands_wasm(
    region_mask: &[u8],
    tissue_mask: Option<Vec<u8>>,
    width: usize,
    height: usize,
    um_per_px: Option<f64>,
    band_edges_json: &str,
    cells_json: &str,
) -> Result<String, JsValue> {
    let planes = 1 + usize::from(tissue_mask.is_some());
    crate::check_wasm_buffer_budget(width, height, planes, 1).map_err(to_js_err)?;
    let rmask: Vec<bool> = region_mask.iter().map(|&v| v != 0).collect();
    let tmask: Option<Vec<bool>> = tissue_mask.map(|m| m.into_iter().map(|v| v != 0).collect());
    let edges: Vec<f64> = serde_json::from_str(band_edges_json).map_err(to_js_err)?;
    let cells: Vec<LabeledCellPoint> = serde_json::from_str(cells_json).map_err(to_js_err)?;
    let report = compute_tumor_margin_distance_bands(
        &rmask,
        tmask.as_deref(),
        width,
        height,
        um_per_px,
        &edges,
        &cells,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Extract deterministic multi-scale tissue patch embeddings across `1..C` channels.
#[wasm_bindgen]
pub fn extract_patch_embeddings_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    patch_size: usize,
    is_brightfield: bool,
) -> Result<String, JsValue> {
    let planes = split_flat_channels(flat_channels, num_channels, width, height)?;
    let grid = extract_patch_embeddings(&planes, width, height, patch_size, is_brightfield, None)
        .map_err(to_js_err)?;
    serde_json::to_string(&grid).map_err(to_js_err)
}

/// 1-click "Find Similar Tissue" morphology search over a `PatchEmbeddingGrid`.
#[wasm_bindgen]
pub fn find_similar_tissue_wasm(
    grid_json: &str,
    positive_points_json: &str,
    negative_points_json: Option<String>,
    top_k: usize,
) -> Result<String, JsValue> {
    let grid: PatchEmbeddingGrid = serde_json::from_str(grid_json).map_err(to_js_err)?;
    grid.validate().map_err(to_js_err)?;
    let pos: Vec<(f64, f64)> = serde_json::from_str(positive_points_json).map_err(to_js_err)?;
    let neg: Vec<(f64, f64)> = match negative_points_json {
        Some(s) if !s.trim().is_empty() => serde_json::from_str(&s).map_err(to_js_err)?,
        _ => Vec::new(),
    };
    let res = find_similar_tissue(&grid, &pos, &neg, top_k).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Compute 3-channel PCA RGB visual embedding map across tissue patches.
#[wasm_bindgen]
pub fn compute_embedding_pca_rgb_wasm(grid_json: &str, seed: u32) -> Result<String, JsValue> {
    let grid: PatchEmbeddingGrid = serde_json::from_str(grid_json).map_err(to_js_err)?;
    grid.validate().map_err(to_js_err)?;
    let res = compute_embedding_pca_rgb(&grid, u64::from(seed)).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Cluster tissue patch embeddings using deterministic `k-means++`.
#[wasm_bindgen]
pub fn cluster_patch_embeddings_wasm(
    grid_json: &str,
    k: usize,
    seed: u32,
) -> Result<String, JsValue> {
    let grid: PatchEmbeddingGrid = serde_json::from_str(grid_json).map_err(to_js_err)?;
    grid.validate().map_err(to_js_err)?;
    let res = cluster_patch_embeddings(&grid, k, u64::from(seed)).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Train pure-Rust Slide-Level Attention-MIL from multi-slide patch embedding bags.
#[wasm_bindgen]
pub fn train_attention_mil_wasm(
    bags_json: &str,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let bags: Vec<SlideEmbeddingBag> = serde_json::from_str(bags_json).map_err(to_js_err)?;
    let cfg: AttentionMilConfig = parse_optional_json(config_json)?;
    let report = train_attention_mil(&bags, &cfg).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Run slide-level inference and patch attention attribution with a trained Attention-MIL model.
#[wasm_bindgen]
pub fn predict_attention_mil_wasm(
    model_json: &str,
    bag_json: &str,
    top_k_patches: usize,
) -> Result<String, JsValue> {
    let model: TrainedAttentionMil = serde_json::from_str(model_json).map_err(to_js_err)?;
    model.validate().map_err(to_js_err)?;
    let bag: SlideEmbeddingBag = serde_json::from_str(bag_json).map_err(to_js_err)?;
    let pred = predict_attention_mil(&model, &bag, top_k_patches).map_err(to_js_err)?;
    serde_json::to_string(&pred).map_err(to_js_err)
}

#[derive(Deserialize)]
struct CellSeedInput {
    cell_id: u32,
    x_px: f64,
    y_px: f64,
    label: Option<String>,
}

/// Extract per-cell core + ring microenvironment features from any `1..C` channel image.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn extract_cell_features_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    cells_json: &str,
    slide_id: &str,
    core_radius_px: f64,
    ring_radius_px: f64,
) -> Result<String, JsValue> {
    let planes = split_flat_channels(flat_channels, num_channels, width, height)?;
    let seeds: Vec<CellSeedInput> = serde_json::from_str(cells_json).map_err(to_js_err)?;
    let tuples: Vec<(u32, f64, f64, Option<String>)> = seeds
        .into_iter()
        .map(|s| (s.cell_id, s.x_px, s.y_px, s.label))
        .collect();
    let samples = extract_cell_features_from_image(
        &planes,
        width,
        height,
        &tuples,
        slide_id,
        core_radius_px,
        ring_radius_px,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&samples).map_err(to_js_err)
}

/// Train and validate a multi-class cell phenotyper (spatial-gap or leave-slide-out holdout).
#[wasm_bindgen]
pub fn train_validate_cell_phenotyper_wasm(
    samples_json: &str,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let samples: Vec<CellFeatureSample> = serde_json::from_str(samples_json).map_err(to_js_err)?;
    let cfg: PhenotyperConfig = parse_optional_json(config_json)?;
    let report = train_and_validate_cell_phenotyper(&samples, &cfg).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Serialize)]
struct SpatialSplitJson {
    train_indices: Vec<usize>,
    gap_excluded_indices: Vec<usize>,
    val_indices: Vec<usize>,
}

/// Compute contiguous spatial-gap holdout split indices for brush/pixel or cell samples.
#[wasm_bindgen]
pub fn split_spatial_holdout_wasm(
    points_json: &str,
    val_fraction: f64,
    gap_px: f64,
) -> Result<String, JsValue> {
    let pts: Vec<(f64, f64)> = serde_json::from_str(points_json).map_err(to_js_err)?;
    let (train_indices, gap_excluded_indices, val_indices) =
        split_spatial_block_with_gap(&pts, val_fraction, gap_px);
    serde_json::to_string(&SpatialSplitJson {
        train_indices,
        gap_excluded_indices,
        val_indices,
    })
    .map_err(to_js_err)
}

/// Register two multi-stain serial slides (H&E <-> IHC <-> Multiplex IF) in pure Rust.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn register_serial_slides_wasm(
    fixed_flat: &[f64],
    fixed_channels: usize,
    fixed_width: usize,
    fixed_height: usize,
    moving_flat: &[f64],
    moving_channels: usize,
    moving_width: usize,
    moving_height: usize,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let f_planes = split_flat_channels(fixed_flat, fixed_channels, fixed_width, fixed_height)?;
    let m_planes = split_flat_channels(moving_flat, moving_channels, moving_width, moving_height)?;
    let cfg: RegistrationConfig = parse_optional_json(config_json)?;
    let transform = register_serial_slides(
        &f_planes,
        fixed_width,
        fixed_height,
        &m_planes,
        moving_width,
        moving_height,
        &cfg,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&transform).map_err(to_js_err)
}

/// Warp a single moving channel plane into fixed reference coordinates.
#[wasm_bindgen]
pub fn warp_plane_to_fixed_wasm(
    moving_plane: &[f64],
    transform_json: &str,
) -> Result<Float64Array, JsValue> {
    let transform: RegistrationTransform =
        serde_json::from_str(transform_json).map_err(to_js_err)?;
    transform.validate().map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(transform.moving_width, transform.moving_height, 1, 1)
        .map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(transform.fixed_width, transform.fixed_height, 1, 1)
        .map_err(to_js_err)?;
    let warped = warp_plane_moving_to_fixed(moving_plane, &transform).map_err(to_js_err)?;
    Ok(Float64Array::from(warped.as_slice()))
}

/// Transfer polygons/annotations between aligned serial slides.
#[wasm_bindgen]
pub fn transfer_polygons_wasm(
    transform_json: &str,
    polygons_json: &str,
    fixed_to_moving: bool,
) -> Result<String, JsValue> {
    let transform: RegistrationTransform =
        serde_json::from_str(transform_json).map_err(to_js_err)?;
    transform.validate().map_err(to_js_err)?;
    let polys: Vec<TransferredPolygon> = serde_json::from_str(polygons_json).map_err(to_js_err)?;
    let moved =
        transfer_polygons_checked(&transform, &polys, fixed_to_moving, 1.0).map_err(to_js_err)?;
    serde_json::to_string(&moved).map_err(to_js_err)
}

/// Run the edge-aware smart tissue wand from 1+ seed coordinates across `1..C` channels.
#[wasm_bindgen]
pub fn run_smart_tissue_wand_wasm(
    flat_channels: &[f64],
    num_channels: usize,
    width: usize,
    height: usize,
    seeds_json: &str,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let planes = split_flat_channels(flat_channels, num_channels, width, height)?;
    let seeds: Vec<(f64, f64)> = serde_json::from_str(seeds_json).map_err(to_js_err)?;
    let cfg: SmartWandConfig = parse_optional_json(config_json)?;
    let res = run_smart_tissue_wand(&planes, width, height, &seeds, &cfg).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}
