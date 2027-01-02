//! `wasm-bindgen` exports for Wave Alpha / v0.4 pure-Rust scientific engines.
//!
//! 100% browser/WASM-safe (zero native filesystem or network dependencies, `#![forbid(unsafe_code)]`,
//! deterministic `ChaCha8Rng` + `libm`, and explicit WASM memory budget guards on raster inputs).

use pixelogy_codecs::zarr::ShardingIndexedConfig;
use pixelogy_engine::calibration::{
    audit_acquisition_qc, calibrate_from_beads_3d, AcquisitionChannelInput, AcquisitionQcConfig,
    BeadCalibrationConfig, BeadChannelInput,
};
use pixelogy_engine::clem::{
    compute_clem_loocv_uncertainty, fit_tps_2d, interpolate_masks_between_slices,
    warp_points_tps_2d, SpatialErrorMapSpec,
};
use pixelogy_engine::dag_runner::{
    export_nextflow_module, export_slurm_array_script, export_snakemake_rule, NextflowExportConfig,
    PipelineRecipeV1, SlurmExportConfig, SnakemakeExportConfig,
};
use pixelogy_engine::fewshot_adapt::{
    evaluate_instance_segmentation, extract_lightweight_multiscale_features, fit_fewshot_adapter,
    predict_fewshot_adapter, propose_prompts_by_example, DenseFeatureMap, ExemplarPrompt,
    FewShotFitConfig, FewShotPredictConfig, LightweightFeatureConfig, PromptByExampleConfig,
};
use pixelogy_engine::filament3d::{
    compute_sholl_3d, trace_filaments_3d, FilamentTraceParams, FilamentTree3D,
};
use pixelogy_engine::flows::{decode_gradient_flows_2d, GradientFlowParams};
use pixelogy_engine::lightsheet::{
    compute_volume_sharpness_metric, fuse_multiview_volumes_3d_with_params,
    register_multiview_beads_3d, BeadPoint3d, BeadRegistrationParams, FusionParams,
    FusionWeightMode, Transform3d, Volume3d,
};
use pixelogy_engine::qpi::{
    aggregate_virtual_stain_uncertainty, quantify_qpi_dry_mass, QpiDryMassConfig, QpiFrameInput,
    VirtualStainUncertaintyConfig, QPI_RUO_NOTICE, VIRTUAL_STAIN_RUO_NOTICE,
};
use pixelogy_engine::simulator::{
    audit_assay_sensitivity, baseline_threshold_evaluator, estimate_acquisition_profile,
    AssaySensitivitySpec,
};
use pixelogy_engine::spatial_reassign::{
    identify_spatial_niches, neighborhood_contact_enrichment, reassign_transcripts_baysor_style,
    BaysorReassignParams, CellMorphologyPrior, SpatialCell, TranscriptObservation,
};
use pixelogy_engine::stats::{
    build_superplot_summary, compare_conditions_hierarchical, HierarchicalObservation,
    SuperPlotOptions,
};
use pixelogy_engine::stitching::{
    estimate_basic_shading, stitch_mosaic_grid, BasicShadingParams, MosaicStitchParams,
};
use pixelogy_engine::study::{
    audit_selected_representative, blind_study, select_objective_representative_fovs,
    unblind_study, BlindingSampleInput, FovMetricRecord, StudyBlindingState,
};
use pixelogy_engine::surfaces3d::{
    export_mesh_gltf_json, export_mesh_obj, extract_label_surface_mesh_3d, extract_surface_mesh_3d,
};
use pixelogy_engine::tiled_executor::{HaloTileConfig, TileGridPlan};
use pixelogy_engine::tma::{
    dearray_tma_slide, join_tma_clinical_map, TmaClinicalRecord, TmaDearrayParams,
    TmaDearrayResult,
};
use pixelogy_engine::tracking::{
    apply_lineage_edit, link_lineage_4d, LineageEdit, LineageForest, LineageTrackingParams,
    TrackDetection3D, TrackastraEdgeScores,
};
use pixelogy_engine::uncertainty::{build_triage_queue, TriageConfig};
use serde::{Deserialize, Serialize};
use wasm_bindgen::prelude::*;

fn to_js_err(err: impl std::fmt::Display) -> JsValue {
    JsValue::from_str(&err.to_string())
}

fn parse_optional_default<T>(raw: Option<String>) -> Result<T, JsValue>
where
    T: serde::de::DeserializeOwned + Default,
{
    match raw {
        Some(text) if !text.trim().is_empty() => serde_json::from_str(&text).map_err(to_js_err),
        _ => Ok(T::default()),
    }
}

fn check_3d_budget(dim_x: usize, dim_y: usize, dim_z: usize, bps: usize) -> Result<usize, JsValue> {
    let xy = dim_x
        .checked_mul(dim_y)
        .ok_or_else(|| JsValue::from_str("3D XY dimensions overflow"))?;
    let total = xy
        .checked_mul(dim_z)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("3D dimensions must be positive"))?;
    let raw_bytes = (total as u64)
        .checked_mul(bps.max(1) as u64)
        .ok_or_else(|| JsValue::from_str("3D byte size overflow"))?;
    if (total as u64) > crate::MAX_WASM_ANALYSIS_PIXELS || raw_bytes > crate::MAX_WASM_DECODED_BYTES
    {
        return Err(JsValue::from_str(
            "WASM_MEMORY_LIMIT_EXCEEDED: 3D volume exceeds WebAssembly safe memory budget.",
        ));
    }
    Ok(total)
}

#[derive(Debug, Default, Deserialize)]
struct FewshotWasmConfig {
    #[serde(default)]
    feature_config: LightweightFeatureConfig,
    #[serde(default)]
    fit_config: FewShotFitConfig,
    #[serde(default)]
    predict_config: FewShotPredictConfig,
}

/// Extract multiscale features, fit a few-shot adapter, and predict probabilities/labels in WASM.
#[wasm_bindgen]
pub fn fit_and_predict_fewshot_wasm(
    pixels_chw: &[f32],
    channels: usize,
    height: usize,
    width: usize,
    labels: &[u32],
    config_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, channels.max(1), 4).map_err(to_js_err)?;
    let cfg: FewshotWasmConfig = parse_optional_default(config_json)?;
    let features = extract_lightweight_multiscale_features(
        channels,
        height,
        width,
        pixels_chw,
        &cfg.feature_config,
    )
    .map_err(to_js_err)?;
    let adapter =
        fit_fewshot_adapter(&features, labels, height, width, None, &cfg.fit_config)
            .map_err(to_js_err)?;
    let prediction =
        predict_fewshot_adapter(&adapter, &features, &cfg.predict_config).map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "adapter_artifact": adapter.artifact,
        "prediction": prediction,
    }))
    .map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct ProposePromptsWasmRequest {
    embedding: DenseFeatureMap,
    exemplar: ExemplarPrompt,
    config: PromptByExampleConfig,
}

/// Propose SAM 2.1 bounding boxes by example similarity in WASM.
#[wasm_bindgen]
pub fn propose_prompts_by_example_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: ProposePromptsWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let res =
        propose_prompts_by_example(&req.embedding, &req.exemplar, &req.config).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Evaluate instance segmentation predictions against ground truth at `iou_threshold`.
#[wasm_bindgen]
pub fn evaluate_instance_segmentation_wasm(
    pred_labels: &[u32],
    gt_labels: &[u32],
    iou_threshold: f64,
) -> Result<String, JsValue> {
    let res =
        evaluate_instance_segmentation(pred_labels, gt_labels, iou_threshold).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Build the hardest-30 uncertainty triage queue from primary labels, optional TTA views, and prob map.
#[wasm_bindgen]
pub fn build_triage_queue_wasm(
    primary_labels: &[u32],
    width: usize,
    height: usize,
    prob_map: Option<Vec<f32>>,
    tta_views_flat: Option<Vec<u32>>,
    tta_view_count: usize,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 4).map_err(to_js_err)?;
    let expected = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("invalid dimensions"))?;
    let cfg: TriageConfig = parse_optional_default(config_json)?;
    let mut slices: Vec<&[u32]> = Vec::new();
    let owned_tta = tta_views_flat.unwrap_or_default();
    if tta_view_count > 0 {
        let total_expected = expected
            .checked_mul(tta_view_count)
            .ok_or_else(|| JsValue::from_str("TTA views size overflow"))?;
        if owned_tta.len() != total_expected {
            return Err(JsValue::from_str(&format!(
                "tta_views_flat length {} does not match {tta_view_count} x {expected}",
                owned_tta.len()
            )));
        }
        for i in 0..tta_view_count {
            slices.push(&owned_tta[i * expected..(i + 1) * expected]);
        }
    }
    let res = build_triage_queue(
        primary_labels,
        &slices,
        prob_map.as_deref(),
        width,
        height,
        &cfg,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Compute a memory-bounded 2D/3D halo tile grid plan.
#[wasm_bindgen]
pub fn plan_tiled_grid_wasm(
    volume_z: usize,
    volume_y: usize,
    volume_x: usize,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let cfg: HaloTileConfig = parse_optional_default(config_json)?;
    let plan = TileGridPlan::plan([volume_z, volume_y, volume_x], cfg).map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "volume_shape_zyx": plan.volume_shape_zyx(),
        "grid_shape_zyx": plan.grid_shape_zyx(),
        "tile_count": plan.num_tiles(),
        "estimated_single_tile_bytes": plan.estimated_single_tile_bytes(),
        "tiles": plan.tiles(),
    }))
    .map_err(to_js_err)
}

/// Validate a `PipelineRecipeV1` JSON document and return its validation report + canonical SHA-256.
#[wasm_bindgen]
pub fn validate_dag_recipe_wasm(recipe_json: &str) -> Result<String, JsValue> {
    let recipe: PipelineRecipeV1 = serde_json::from_str(recipe_json).map_err(to_js_err)?;
    let validation = recipe.validate(None).map_err(to_js_err)?;
    let sha256 = recipe.compute_recipe_sha256().map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "recipe_name": recipe.name,
        "schema_version": recipe.schema_version,
        "recipe_sha256": sha256,
        "validation": validation,
    }))
    .map_err(to_js_err)
}

/// Export a Slurm (`"slurm"`), Nextflow (`"nextflow"`), or Snakemake (`"snakemake"`) script from a `PipelineRecipeV1` JSON.
#[wasm_bindgen]
pub fn export_dag_workflow_wasm(
    recipe_json: &str,
    target: &str,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    let recipe: PipelineRecipeV1 = serde_json::from_str(recipe_json).map_err(to_js_err)?;
    let script = match target.trim().to_ascii_lowercase().as_str() {
        "slurm" => {
            let cfg: SlurmExportConfig = parse_optional_default(config_json)?;
            export_slurm_array_script(&recipe, &cfg).map_err(to_js_err)?
        }
        "nextflow" => {
            let cfg: NextflowExportConfig = parse_optional_default(config_json)?;
            export_nextflow_module(&recipe, &cfg).map_err(to_js_err)?
        }
        "snakemake" => {
            let cfg: SnakemakeExportConfig = parse_optional_default(config_json)?;
            export_snakemake_rule(&recipe, &cfg).map_err(to_js_err)?
        }
        other => {
            return Err(JsValue::from_str(&format!(
                "unsupported workflow target '{other}' (expected slurm, nextflow, or snakemake)"
            )));
        }
    };
    serde_json::to_string(&serde_json::json!({
        "target": target,
        "recipe_sha256": recipe.compute_recipe_sha256().map_err(to_js_err)?,
        "script": script,
    }))
    .map_err(to_js_err)
}

/// Estimate a BaSiC flat-field/dark-field shading model from a packed tile stack (`Float64Array`).
#[wasm_bindgen]
pub fn estimate_basic_shading_wasm(
    flat_tiles: &[f64],
    tile_count: usize,
    width: usize,
    height: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, tile_count.max(1), 8).map_err(to_js_err)?;
    let tile_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("invalid tile dimensions"))?;
    let expected = tile_len
        .checked_mul(tile_count)
        .ok_or_else(|| JsValue::from_str("tile stack size overflow"))?;
    if flat_tiles.len() != expected {
        return Err(JsValue::from_str(&format!(
            "flat_tiles length {} does not match {tile_count} x {width}x{height} ({expected})",
            flat_tiles.len()
        )));
    }
    let slices: Vec<&[f64]> = (0..tile_count)
        .map(|i| &flat_tiles[i * tile_len..(i + 1) * tile_len])
        .collect();
    let params: BasicShadingParams = parse_optional_default(params_json)?;
    let model = estimate_basic_shading(&slices, width, height, &params).map_err(to_js_err)?;
    serde_json::to_string(&model).map_err(to_js_err)
}

/// Stitch a 2D tile grid mosaic from packed `Float64Array` tiles.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn stitch_mosaic_grid_wasm(
    flat_tiles: &[f64],
    tile_width: usize,
    tile_height: usize,
    grid_rows: usize,
    grid_cols: usize,
    overlap_frac: f64,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let tile_count = grid_rows
        .checked_mul(grid_cols)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("invalid mosaic grid dimensions"))?;
    crate::check_wasm_buffer_budget(tile_width, tile_height, tile_count, 8).map_err(to_js_err)?;
    let tile_len = tile_width
        .checked_mul(tile_height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("invalid tile dimensions"))?;
    let expected = tile_len
        .checked_mul(tile_count)
        .ok_or_else(|| JsValue::from_str("mosaic buffer overflow"))?;
    if flat_tiles.len() != expected {
        return Err(JsValue::from_str(&format!(
            "flat_tiles length {} does not match {tile_count} x {tile_width}x{tile_height}",
            flat_tiles.len()
        )));
    }
    let slices: Vec<&[f64]> = (0..tile_count)
        .map(|i| &flat_tiles[i * tile_len..(i + 1) * tile_len])
        .collect();
    let params: MosaicStitchParams = parse_optional_default(params_json)?;
    let mosaic = stitch_mosaic_grid(
        &slices,
        tile_width,
        tile_height,
        grid_rows,
        grid_cols,
        overlap_frac,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&mosaic).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct LightsheetRegisterWasmRequest {
    ref_beads: Vec<BeadPoint3d>,
    mov_beads: Vec<BeadPoint3d>,
    #[serde(default)]
    params: BeadRegistrationParams,
}

/// Register multi-view light-sheet 3D bead point clouds.
#[wasm_bindgen]
pub fn register_lightsheet_beads_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: LightsheetRegisterWasmRequest =
        serde_json::from_str(request_json).map_err(to_js_err)?;
    let res = register_multiview_beads_3d(&req.ref_beads, &req.mov_beads, &req.params)
        .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct LightsheetFuseWasmRequest {
    volumes: Vec<Volume3d>,
    transforms: Vec<Transform3d>,
    #[serde(default)]
    mode: FusionWeightMode,
    #[serde(default)]
    params: FusionParams,
}

/// Fuse multi-view 3D light-sheet volumes using uniform or content-aware weighting.
#[wasm_bindgen]
pub fn fuse_lightsheet_volumes_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: LightsheetFuseWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let fused =
        fuse_multiview_volumes_3d_with_params(&req.volumes, &req.transforms, req.mode, &req.params)
            .map_err(to_js_err)?;
    let sharpness = compute_volume_sharpness_metric(&fused.volume).map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "fused": fused,
        "fused_sharpness_metric": sharpness,
    }))
    .map_err(to_js_err)
}

/// Extract a 3D marching-cubes surface mesh from a scalar volume (`Float32Array`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn extract_surface_mesh_3d_wasm(
    field: &[f32],
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    voxel_x_um: f64,
    voxel_y_um: f64,
    voxel_z_um: f64,
    iso_value: f32,
    export_format: Option<String>,
) -> Result<String, JsValue> {
    let total = check_3d_budget(dim_x, dim_y, dim_z, 4)?;
    if field.len() != total {
        return Err(JsValue::from_str(&format!(
            "field length {} does not match {dim_x}x{dim_y}x{dim_z} ({total})",
            field.len()
        )));
    }
    let mesh = extract_surface_mesh_3d(
        field,
        [dim_x, dim_y, dim_z],
        [voxel_x_um, voxel_y_um, voxel_z_um],
        iso_value,
    )
    .map_err(to_js_err)?;
    let exported = match export_format
        .as_deref()
        .map(str::to_ascii_lowercase)
        .as_deref()
    {
        Some("obj") => Some(export_mesh_obj(&mesh)),
        Some("gltf") => Some(export_mesh_gltf_json(&mesh)),
        _ => None,
    };
    serde_json::to_string(&serde_json::json!({
        "mesh": mesh,
        "exported_text": exported,
    }))
    .map_err(to_js_err)
}

/// Extract a 3D marching-cubes surface mesh for a specific instance label ID (`Uint32Array`).
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn extract_label_surface_mesh_3d_wasm(
    labels: &[u32],
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    voxel_x_um: f64,
    voxel_y_um: f64,
    voxel_z_um: f64,
    label_id: u32,
    smooth_iterations: usize,
) -> Result<String, JsValue> {
    let total = check_3d_budget(dim_x, dim_y, dim_z, 4)?;
    if labels.len() != total {
        return Err(JsValue::from_str(&format!(
            "labels length {} does not match {dim_x}x{dim_y}x{dim_z} ({total})",
            labels.len()
        )));
    }
    let mesh = extract_label_surface_mesh_3d(
        labels,
        [dim_x, dim_y, dim_z],
        [voxel_x_um, voxel_y_um, voxel_z_um],
        label_id,
        smooth_iterations,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&mesh).map_err(to_js_err)
}

/// Trace 3D filaments/neurites from a scalar volume and soma seeds.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn trace_filaments_3d_wasm(
    volume: &[f32],
    dim_x: usize,
    dim_y: usize,
    dim_z: usize,
    voxel_x_um: f64,
    voxel_y_um: f64,
    voxel_z_um: f64,
    soma_seeds_json: &str,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let total = check_3d_budget(dim_x, dim_y, dim_z, 4)?;
    if volume.len() != total {
        return Err(JsValue::from_str(&format!(
            "volume length {} does not match {dim_x}x{dim_y}x{dim_z} ({total})",
            volume.len()
        )));
    }
    let seeds: Vec<[f64; 3]> = serde_json::from_str(soma_seeds_json).map_err(to_js_err)?;
    let params: FilamentTraceParams = parse_optional_default(params_json)?;
    let tree = trace_filaments_3d(
        volume,
        [dim_x, dim_y, dim_z],
        [voxel_x_um, voxel_y_um, voxel_z_um],
        &seeds,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&tree).map_err(to_js_err)
}

/// Compute 3D Sholl profile on a serialized `FilamentTree3D`.
#[wasm_bindgen]
pub fn compute_sholl_3d_wasm(tree_json: &str, radii_um: &[f64]) -> Result<String, JsValue> {
    let tree: FilamentTree3D = serde_json::from_str(tree_json).map_err(to_js_err)?;
    let report = compute_sholl_3d(&tree, radii_um).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct Lineage4dWasmRequest {
    frames: Vec<Vec<TrackDetection3D>>,
    #[serde(default)]
    params: LineageTrackingParams,
    #[serde(default)]
    edge_scores: Option<TrackastraEdgeScores>,
}

/// Link 4D detections into a mitotic lineage forest.
#[wasm_bindgen]
pub fn link_lineage_4d_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: Lineage4dWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let forest =
        link_lineage_4d(&req.frames, &req.params, req.edge_scores.as_ref()).map_err(to_js_err)?;
    serde_json::to_string(&forest).map_err(to_js_err)
}

/// Apply an audited human edit (`LineageEdit`) to a `LineageForest`.
#[wasm_bindgen]
pub fn apply_lineage_edit_wasm(forest_json: &str, edit_json: &str) -> Result<String, JsValue> {
    let forest: LineageForest = serde_json::from_str(forest_json).map_err(to_js_err)?;
    let edit: LineageEdit = serde_json::from_str(edit_json).map_err(to_js_err)?;
    let res = apply_lineage_edit(&forest, &edit).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct BaysorWasmRequest {
    transcripts: Vec<TranscriptObservation>,
    cells: Vec<CellMorphologyPrior>,
    #[serde(default)]
    params: BaysorReassignParams,
}

/// Reassign spatial transcripts via Baysor-style joint spatial + transcriptional EM.
#[wasm_bindgen]
pub fn reassign_transcripts_baysor_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: BaysorWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let res = reassign_transcripts_baysor_style(&req.transcripts, &req.cells, &req.params)
        .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct ContactEnrichmentWasmRequest {
    cells: Vec<SpatialCell>,
    radius_um: f64,
    #[serde(default = "default_perms")]
    n_permutations: usize,
    #[serde(default = "default_seed_u64")]
    seed: u64,
}

fn default_perms() -> usize {
    199
}
fn default_seed_u64() -> u64 {
    42
}

/// Compute permutation-tested neighborhood cell-type contact enrichment.
#[wasm_bindgen]
pub fn spatial_contact_enrichment_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: ContactEnrichmentWasmRequest =
        serde_json::from_str(request_json).map_err(to_js_err)?;
    let res = neighborhood_contact_enrichment(
        &req.cells,
        req.radius_um,
        req.n_permutations,
        req.seed,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct SpatialNichesWasmRequest {
    cells: Vec<SpatialCell>,
    radius_um: f64,
    k_niches: usize,
    #[serde(default = "default_max_iter")]
    max_iterations: usize,
    #[serde(default = "default_seed_u64")]
    seed: u64,
}

fn default_max_iter() -> usize {
    50
}

/// Identify cellular spatial niches via deterministic neighborhood clustering.
#[wasm_bindgen]
pub fn identify_spatial_niches_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: SpatialNichesWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let res = identify_spatial_niches(
        &req.cells,
        req.radius_um,
        req.k_niches,
        req.max_iterations,
        req.seed,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// De-array a TMA slide grayscale thumbnail (`Float64Array`) into indexed cores.
#[wasm_bindgen]
pub fn dearray_tma_slide_wasm(
    thumbnail_gray: &[f64],
    width: usize,
    height: usize,
    um_per_px: f64,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 8).map_err(to_js_err)?;
    let params: TmaDearrayParams = parse_optional_default(params_json)?;
    let res =
        dearray_tma_slide(thumbnail_gray, width, height, um_per_px, &params).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Join a `TmaDearrayResult` against clinical metadata records.
#[wasm_bindgen]
pub fn join_tma_clinical_map_wasm(
    dearray_json: &str,
    clinical_records_json: &str,
) -> Result<String, JsValue> {
    let dearray: TmaDearrayResult = serde_json::from_str(dearray_json).map_err(to_js_err)?;
    let records: Vec<TmaClinicalRecord> =
        serde_json::from_str(clinical_records_json).map_err(to_js_err)?;
    let res = join_tma_clinical_map(&dearray, &records).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct ClemFitWarp2dWasmRequest {
    src_points: Vec<[f64; 2]>,
    dst_points: Vec<[f64; 2]>,
    #[serde(default)]
    regularization: f64,
    #[serde(default)]
    query_points: Vec<[f64; 2]>,
}

/// Fit a 2D CLEM Thin-Plate Spline transform and optionally warp query coordinates.
#[wasm_bindgen]
pub fn fit_and_warp_clem_tps_2d_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: ClemFitWarp2dWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let tps = fit_tps_2d(&req.src_points, &req.dst_points, req.regularization).map_err(to_js_err)?;
    let warped = if req.query_points.is_empty() {
        Vec::new()
    } else {
        warp_points_tps_2d(&tps, &req.query_points).map_err(to_js_err)?
    };
    serde_json::to_string(&serde_json::json!({
        "tps": tps,
        "warped_points": warped,
    }))
    .map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct ClemLoocv2dWasmRequest {
    src_points: Vec<[f64; 2]>,
    dst_points: Vec<[f64; 2]>,
    #[serde(default)]
    regularization: f64,
    #[serde(default = "default_one")]
    um_per_unit: f64,
    #[serde(default)]
    query_points: Vec<[f64; 2]>,
    #[serde(default)]
    error_map_spec: Option<SpatialErrorMapSpec>,
}

fn default_one() -> f64 {
    1.0
}

/// Compute 2D CLEM leave-one-out cross-validation (LOOCV) registration uncertainty & error ellipses.
#[wasm_bindgen]
pub fn compute_clem_loocv_2d_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: ClemLoocv2dWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let report = compute_clem_loocv_uncertainty(
        &req.src_points,
        &req.dst_points,
        req.regularization,
        req.um_per_unit,
        &req.query_points,
        req.error_map_spec.as_ref(),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Interpolate 2D instance masks between two Z slices using exact signed distance fields.
#[wasm_bindgen]
pub fn interpolate_masks_between_slices_wasm(
    mask_a: &[u32],
    z_a: usize,
    mask_b: &[u32],
    z_b: usize,
    width: usize,
    height: usize,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 2, 4).map_err(to_js_err)?;
    let report = interpolate_masks_between_slices(mask_a, z_a, mask_b, z_b, width, height)
        .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct QpiFrameOwnedWasm {
    time_hr: f64,
    phase_rad: Vec<f64>,
    labels: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct QpiDryMassWasmRequest {
    width: usize,
    height: usize,
    config: QpiDryMassConfig,
    frames: Vec<QpiFrameOwnedWasm>,
}

/// Quantify single-cell QPI optical dry mass (pg) and growth trajectories (with RUO notice).
#[wasm_bindgen]
pub fn quantify_qpi_dry_mass_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: QpiDryMassWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(req.width, req.height, req.frames.len().max(1), 8)
        .map_err(to_js_err)?;
    let borrowed: Vec<QpiFrameInput<'_>> = req
        .frames
        .iter()
        .map(|f| QpiFrameInput {
            time_hr: f.time_hr,
            phase_rad: &f.phase_rad,
            labels: &f.labels,
        })
        .collect();
    let report = quantify_qpi_dry_mass(&borrowed, req.width, req.height, &req.config)
        .map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "report": report,
        "ruo_notice": QPI_RUO_NOTICE,
    }))
    .map_err(to_js_err)
}

/// Aggregate virtual-stain ensemble passes (`Float64Array`) into pixelwise uncertainty & verdict.
#[wasm_bindgen]
pub fn aggregate_virtual_stain_uncertainty_wasm(
    flat_passes: &[f64],
    pass_count: usize,
    width: usize,
    height: usize,
    config_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, pass_count.max(1), 8).map_err(to_js_err)?;
    let plane_len = width
        .checked_mul(height)
        .filter(|&n| n > 0)
        .ok_or_else(|| JsValue::from_str("invalid dimensions"))?;
    let expected = plane_len
        .checked_mul(pass_count)
        .ok_or_else(|| JsValue::from_str("virtual stain passes size overflow"))?;
    if flat_passes.len() != expected {
        return Err(JsValue::from_str(&format!(
            "flat_passes length {} does not match {pass_count} x {width}x{height}",
            flat_passes.len()
        )));
    }
    let slices: Vec<&[f64]> = (0..pass_count)
        .map(|i| &flat_passes[i * plane_len..(i + 1) * plane_len])
        .collect();
    let cfg: VirtualStainUncertaintyConfig = parse_optional_default(config_json)?;
    let report =
        aggregate_virtual_stain_uncertainty(&slices, width, height, &cfg).map_err(to_js_err)?;
    serde_json::to_string(&serde_json::json!({
        "report": report,
        "ruo_notice": VIRTUAL_STAIN_RUO_NOTICE,
    }))
    .map_err(to_js_err)
}

/// Build a hierarchical SuperPlot summary enforcing biological replication.
#[wasm_bindgen]
pub fn build_superplot_summary_wasm(
    observations_json: &str,
    options_json: Option<String>,
) -> Result<String, JsValue> {
    let obs: Vec<HierarchicalObservation> =
        serde_json::from_str(observations_json).map_err(to_js_err)?;
    let opts: SuperPlotOptions = parse_optional_default(options_json)?;
    let summary = build_superplot_summary(&obs, &opts).map_err(to_js_err)?;
    serde_json::to_string(&summary).map_err(to_js_err)
}

/// Compare two conditions hierarchically (SuperPlot + ReML LME + Welch + permutation + pseudoreplication guard).
#[wasm_bindgen]
pub fn compare_conditions_hierarchical_wasm(
    observations_json: &str,
    control_condition: &str,
    treatment_condition: &str,
    seed: u32,
) -> Result<String, JsValue> {
    let obs: Vec<HierarchicalObservation> =
        serde_json::from_str(observations_json).map_err(to_js_err)?;
    let report = compare_conditions_hierarchical(
        &obs,
        control_condition,
        treatment_condition,
        u64::from(seed),
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Estimate camera noise/acquisition profile from a 2D grayscale plane (`Float64Array`).
#[wasm_bindgen]
pub fn estimate_acquisition_profile_wasm(
    pixels: &[f64],
    width: usize,
    height: usize,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 1, 8).map_err(to_js_err)?;
    let profile = estimate_acquisition_profile(pixels, width, height).map_err(to_js_err)?;
    serde_json::to_string(&profile).map_err(to_js_err)
}

/// Run the physics-grounded MDE & assay sensitivity simulator sweep.
#[wasm_bindgen]
pub fn audit_assay_sensitivity_wasm(spec_json: &str) -> Result<String, JsValue> {
    let spec: AssaySensitivitySpec = serde_json::from_str(spec_json).map_err(to_js_err)?;
    let report =
        audit_assay_sensitivity(&spec, baseline_threshold_evaluator).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct CalibrationBeadsWasmRequest {
    channels: Vec<BeadChannelInput>,
    #[serde(default)]
    config: BeadCalibrationConfig,
}

/// Calibrate 3D empirical PSF and chromatic aberration polynomials from bead stacks.
#[wasm_bindgen]
pub fn calibrate_from_beads_3d_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: CalibrationBeadsWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let res = calibrate_from_beads_3d(&req.channels, &req.config).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Deserialize)]
struct AcquisitionQcWasmRequest {
    channels: Vec<AcquisitionChannelInput>,
    #[serde(default)]
    config: AcquisitionQcConfig,
}

/// Run microscope acquisition QC audit (focus, Nyquist, saturation, flatness, bleedthrough).
#[wasm_bindgen]
pub fn audit_acquisition_qc_wasm(request_json: &str) -> Result<String, JsValue> {
    let req: AcquisitionQcWasmRequest = serde_json::from_str(request_json).map_err(to_js_err)?;
    let report = audit_acquisition_qc(&req.channels, &req.config).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Cryptographically blind study sample labels (`blake3-xof-etm-chacha8-v1`).
#[wasm_bindgen]
pub fn blind_study_wasm(
    samples_json: &str,
    passphrase: &str,
    seed: u32,
) -> Result<String, JsValue> {
    let samples: Vec<BlindingSampleInput> =
        serde_json::from_str(samples_json).map_err(to_js_err)?;
    let state = blind_study(&samples, passphrase, u64::from(seed)).map_err(to_js_err)?;
    serde_json::to_string(&state).map_err(to_js_err)
}

/// Decrypt and verify a `StudyBlindingState` using the original blinding passphrase.
#[wasm_bindgen]
pub fn unblind_study_wasm(state_json: &str, passphrase: &str) -> Result<String, JsValue> {
    let state: StudyBlindingState = serde_json::from_str(state_json).map_err(to_js_err)?;
    let res = unblind_study(&state, passphrase).map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

/// Select objective median-closest representative FOVs per condition.
#[wasm_bindgen]
pub fn select_objective_representative_fovs_wasm(cohort_json: &str) -> Result<String, JsValue> {
    let cohort: Vec<FovMetricRecord> = serde_json::from_str(cohort_json).map_err(to_js_err)?;
    let report = select_objective_representative_fovs(&cohort).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Audit a selected representative FOV against its condition distribution (1.5 SD cherry-pick guard).
#[wasm_bindgen]
pub fn audit_selected_representative_wasm(
    selected_fov_id: &str,
    cohort_json: &str,
) -> Result<String, JsValue> {
    let cohort: Vec<FovMetricRecord> = serde_json::from_str(cohort_json).map_err(to_js_err)?;
    let report = audit_selected_representative(selected_fov_id, &cohort).map_err(to_js_err)?;
    serde_json::to_string(&report).map_err(to_js_err)
}

/// Decode 2D Cellpose/Omnipose gradient flows into instance labels.
#[wasm_bindgen]
pub fn decode_gradient_flows_2d_wasm(
    flow_y: &[f32],
    flow_x: &[f32],
    cellprob: &[f32],
    height: usize,
    width: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(width, height, 3, 4).map_err(to_js_err)?;
    let params: GradientFlowParams = parse_optional_default(params_json)?;
    let res = decode_gradient_flows_2d(flow_y, flow_x, cellprob, height, width, &params)
        .map_err(to_js_err)?;
    serde_json::to_string(&res).map_err(to_js_err)
}

#[derive(Debug, Serialize)]
struct ZarrShardingInspection {
    sharded: bool,
    shard_shape: Option<Vec<u64>>,
    inner_chunk_shape: Option<Vec<u64>>,
    chunks_per_shard: Option<Vec<u64>>,
    index_location: Option<String>,
    index_crc32c: Option<bool>,
    index_byte_len: Option<u64>,
    inner_bytes_codecs: Option<Vec<String>>,
}

/// Inspect Zarr v3 `zarr.json` metadata for `sharding_indexed` layout & shard index geometry (pure metadata, WASM-safe).
#[wasm_bindgen]
pub fn inspect_zarr_sharding_metadata_wasm(zarr_json_str: &str) -> Result<String, JsValue> {
    let zarr_json: serde_json::Value = serde_json::from_str(zarr_json_str).map_err(to_js_err)?;
    let cfg = ShardingIndexedConfig::from_zarr_v3_metadata(&zarr_json).map_err(to_js_err)?;
    let summary = match cfg {
        Some(c) => {
            let chunks_per_shard = c.chunks_per_shard().map_err(to_js_err)?;
            let index_byte_len = c.index_byte_len().map_err(to_js_err)?;
            ZarrShardingInspection {
                sharded: true,
                shard_shape: Some(c.shard_shape),
                inner_chunk_shape: Some(c.inner_chunk_shape),
                chunks_per_shard: Some(chunks_per_shard),
                index_location: Some(format!("{:?}", c.index_location)),
                index_crc32c: Some(c.index_crc32c),
                index_byte_len: Some(index_byte_len),
                inner_bytes_codecs: Some(c.inner_bytes_codecs),
            }
        }
        None => ZarrShardingInspection {
            sharded: false,
            shard_shape: None,
            inner_chunk_shape: None,
            chunks_per_shard: None,
            index_location: None,
            index_crc32c: None,
            index_byte_len: None,
            inner_bytes_codecs: None,
        },
    };
    serde_json::to_string(&summary).map_err(to_js_err)
}
