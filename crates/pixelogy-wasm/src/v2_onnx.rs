//! WebAssembly bindings for ONNX license/SHA-256 verification, 2D & 3D post-processors,
//! SAM2 prompt decoding, BioImage.IO `rdf.yaml` validation, and 2D/3D overlap-tile stitching.

use pixelogy_engine::onnx::{
    blend_image_to_image_tiles_3d, decode_microsam_mask, decode_nuclei_3d_boundary_offset,
    decode_sam2_prompt, decode_spotiflow_3d, decode_stardist_2d, parse_bioimageio_rdf_yaml,
    plan_overlap_tiles, plan_overlap_tiles_3d, segment_3d_25d_ortho_stitch, stitch_tile_instances,
    stitch_tile_instances_3d, verify_model_manifest_and_bytes, ImageToImageTile3d, MicroSamParams,
    Nuclei3dBoundaryOffsetParams, OnnxModelManifest, OrthoStitchParams, Sam2PromptParams,
    Spotiflow3dParams, StarDist2DParams, TileInstanceLabels, TileInstanceLabels3d,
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

fn check_wasm_3d_budget(
    depth: usize,
    height: usize,
    width: usize,
    channels: usize,
    bytes_per_sample: usize,
) -> Result<(), JsValue> {
    let slices = depth.checked_mul(channels.max(1)).ok_or_else(|| {
        to_js_err(format!(
            "WASM_MEMORY_LIMIT_EXCEEDED: 3D depth*channels ({depth}*{channels}) overflows usize"
        ))
    })?;
    crate::check_wasm_buffer_budget(width, height, slices, bytes_per_sample).map_err(to_js_err)
}

/// Plan deterministic overlapping 3D tiles with disjoint core regions for large-volume inference.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn plan_overlap_tiles_3d_json(
    depth: usize,
    height: usize,
    width: usize,
    tile_z: usize,
    tile_y: usize,
    tile_x: usize,
    overlap_z: usize,
    overlap_y: usize,
    overlap_x: usize,
) -> Result<String, JsValue> {
    check_wasm_3d_budget(depth, height, width, 1, 1)?;
    let tiles = plan_overlap_tiles_3d(
        depth,
        height,
        width,
        [tile_z, tile_y, tile_x],
        [overlap_z, overlap_y, overlap_x],
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&tiles).map_err(to_js_err)
}

/// Stitch overlapping per-tile 3D instance label volumes into a full-resolution 3D label map.
#[wasm_bindgen]
pub fn stitch_tile_instances_3d_json(
    depth: usize,
    height: usize,
    width: usize,
    tiles_json: &str,
    iou_match_thresh: f64,
) -> Result<String, JsValue> {
    check_wasm_3d_budget(depth, height, width, 1, 4)?;
    let tiles: Vec<TileInstanceLabels3d> = serde_json::from_str(tiles_json).map_err(to_js_err)?;
    let stitched = stitch_tile_instances_3d(depth, height, width, &tiles, iou_match_thresh)
        .map_err(to_js_err)?;
    serde_json::to_string(&stitched).map_err(to_js_err)
}

/// Blend overlapping float32 3D image-to-image tiles with separable 3D Hann window weights.
#[wasm_bindgen]
pub fn blend_image_to_image_tiles_3d_json(
    depth: usize,
    height: usize,
    width: usize,
    tiles_json: &str,
) -> Result<String, JsValue> {
    check_wasm_3d_budget(depth, height, width, 1, 4)?;
    let tiles: Vec<ImageToImageTile3d> = serde_json::from_str(tiles_json).map_err(to_js_err)?;
    let blended = blend_image_to_image_tiles_3d(&tiles, depth, height, width).map_err(to_js_err)?;
    serde_json::to_string(&blended).map_err(to_js_err)
}

/// Stitch per-slice 2D instance label maps across Z via optimal 1-to-1 assignment and optional
/// XZ/YZ ortho-plane probability support.
#[wasm_bindgen]
pub fn segment_3d_25d_ortho_stitch_json(
    xy_slice_labels: &[u32],
    xz_prob_opt: Option<Vec<f32>>,
    yz_prob_opt: Option<Vec<f32>>,
    depth: usize,
    height: usize,
    width: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    let ch = 1usize + usize::from(xz_prob_opt.is_some()) + usize::from(yz_prob_opt.is_some());
    check_wasm_3d_budget(depth, height, width, ch, 4)?;
    let params: OrthoStitchParams = parse_optional_json(params_json)?;
    let result = segment_3d_25d_ortho_stitch(
        xy_slice_labels,
        xz_prob_opt.as_deref(),
        yz_prob_opt.as_deref(),
        depth,
        height,
        width,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Decode dense 3D nuclei from `[1, 2|5, D, H, W]` boundary/offset ONNX outputs via anisotropic
/// 3D EDT prominence, offset-convergence voting, and deterministic 3D Meyer watershed.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn decode_nuclei_3d_boundary_offset_json(
    output_ncdhw: &[f32],
    channels: usize,
    depth: usize,
    height: usize,
    width: usize,
    voxel_dx_um: f64,
    voxel_dy_um: f64,
    voxel_dz_um: f64,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    check_wasm_3d_budget(depth, height, width, channels.max(1), 4)?;
    let params: Nuclei3dBoundaryOffsetParams = parse_optional_json(params_json)?;
    let result = decode_nuclei_3d_boundary_offset(
        output_ncdhw,
        channels,
        depth,
        height,
        width,
        [voxel_dx_um, voxel_dy_um, voxel_dz_um],
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Pure-Rust 3D Spotiflow post-processor: stereographic `(s0, s1, s2, s3)` sub-voxel refinement
/// and anisotropic 3D NMS deduplication.
#[wasm_bindgen]
pub fn decode_spotiflow_3d_json(
    prob: &[f32],
    flow: &[f32],
    depth: usize,
    height: usize,
    width: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    check_wasm_3d_budget(depth, height, width, 5, 4)?;
    let params: Spotiflow3dParams = parse_optional_json(params_json)?;
    let result =
        decode_spotiflow_3d(prob, flow, depth, height, width, &params).map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Interactive cached-embedding SAM2 prompt decoder: selects highest-IoU prompt-consistent mask,
/// bilinearly upsamples, cleans connected components, and extracts marching-contour polygons.
#[wasm_bindgen]
#[allow(clippy::too_many_arguments)]
pub fn decode_sam2_prompt_json(
    multi_mask_logits: &[f32],
    iou_preds: &[f32],
    n_masks: usize,
    logit_h: usize,
    logit_w: usize,
    target_h: usize,
    target_w: usize,
    params_json: Option<String>,
) -> Result<String, JsValue> {
    crate::check_wasm_buffer_budget(logit_w, logit_h, n_masks.max(1), 4).map_err(to_js_err)?;
    crate::check_wasm_buffer_budget(target_w, target_h, 1, 1).map_err(to_js_err)?;
    let params: Sam2PromptParams = parse_optional_json(params_json)?;
    let result = decode_sam2_prompt(
        multi_mask_logits,
        iou_preds,
        n_masks,
        logit_h,
        logit_w,
        target_h,
        target_w,
        &params,
    )
    .map_err(to_js_err)?;
    serde_json::to_string(&result).map_err(to_js_err)
}

/// Parse and validate a BioImage.IO `rdf.yaml` model descriptor through Pixelogy's provenance gate.
#[wasm_bindgen]
pub fn parse_bioimageio_rdf_yaml_json(
    yaml_str: &str,
    allow_research_only_noncommercial: bool,
) -> Result<String, JsValue> {
    let summary = parse_bioimageio_rdf_yaml(yaml_str, allow_research_only_noncommercial)
        .map_err(to_js_err)?;
    serde_json::to_string(&summary).map_err(to_js_err)
}
