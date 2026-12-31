/**
 * Dedicated TypeScript WASM bridge for `crates/pixelogy-wasm/src/v2_onnx.rs`:
 * - `validate_onnx_model_manifest_json`
 * - `verify_onnx_model_manifest_and_bytes_json`
 * - `decode_stardist_2d_json`
 * - `decode_microsam_mask_json`
 * - `plan_overlap_tiles_json`
 * - `stitch_tile_instances_json`
 * - `plan_overlap_tiles_3d_json`
 * - `stitch_tile_instances_3d_json`
 * - `blend_image_to_image_tiles_3d_json`
 * - `segment_3d_25d_ortho_stitch_json`
 * - `decode_nuclei_3d_boundary_offset_json`
 * - `decode_spotiflow_3d_json`
 * - `decode_sam2_prompt_json`
 * - `parse_bioimageio_rdf_yaml_json`
 *
 * Re-exports the 5 Tier A ONNX WASM wrappers from `wasm-bridge.ts` so callers
 * can import all pure-Rust ONNX WASM helpers from one module.
 */

import {
  initPixelogyWasm,
  type OnnxManifestInput,
  type OnnxManifestValidationReport,
  type OverlapTileSpecWasm,
} from './wasm-bridge.js';

export {
  blendImageToImageTilesWasm,
  decodeBoundaryWatershed2dWasm,
  decodeInstanSeg2dWasm,
  decodeSpotiflow2dWasm,
  validateOnnxManifestWasm,
  type BoundaryWatershed2DWasmInstance,
  type BoundaryWatershed2DWasmResult,
  type ImageToImageTileInput,
  type InstanSeg2DWasmInstance,
  type InstanSeg2DWasmResult,
  type OnnxManifestInput,
  type OnnxManifestValidationReport,
  type OverlapTileSpecWasm,
  type Spotiflow2DWasmResult,
  type Spotiflow2DWasmSpot,
} from './wasm-bridge.js';

export interface VerifiedOnnxModelDigestWasm {
  model_id: string;
  spdx_id: string;
  sha256: string;
  byte_len: number;
}

export interface StarDist2DWasmParams {
  prob_thresh?: number;
  nms_thresh?: number;
  min_area_px?: number;
  max_instances?: number;
  grid_y?: number;
  grid_x?: number;
}

export interface StarDist2DWasmInstance {
  id: number;
  prob: number;
  center_x: number;
  center_y: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  polygon: Array<[number, number]>;
}

export interface StarDist2DWasmResult {
  width: number;
  height: number;
  n_rays: number;
  labels: Uint32Array;
  instances: StarDist2DWasmInstance[];
  object_count: number;
}

export interface MicroSamPointPromptWasm {
  x: number;
  y: number;
  positive: boolean;
}

export interface MicroSamBoxPromptWasm {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface MicroSamWasmParams {
  mask_threshold?: number;
  positive_prompt_radius_px?: number;
  negative_suppression_radius_px?: number;
  clip_to_box?: boolean;
  min_area_px?: number;
  select_prompted_components?: boolean;
  points?: MicroSamPointPromptWasm[];
  box_prompt?: MicroSamBoxPromptWasm | null;
}

export interface MicroSamMaskWasmResult {
  width: number;
  height: number;
  mask: Uint8Array;
  labels: Uint32Array;
  object_count: number;
  area_px: number;
  centroid_x: number;
  centroid_y: number;
  bbox: [number, number, number, number] | null;
  iou_confidence: number;
}

export interface TileInstanceLabelsWasmInput {
  tile: OverlapTileSpecWasm;
  labels: Uint32Array | number[];
}

export interface StitchedTileInstancesWasmResult {
  height: number;
  width: number;
  labels: Uint32Array;
  object_count: number;
  merged_pair_count: number;
}

export interface OverlapTileSpec3dWasm {
  tile_index: number;
  tile_z: number;
  tile_y: number;
  tile_x: number;
  z0: number;
  y0: number;
  x0: number;
  depth: number;
  height: number;
  width: number;
  core_z0: number;
  core_y0: number;
  core_x0: number;
  core_z1: number;
  core_y1: number;
  core_x1: number;
}

export interface TileInstanceLabels3dWasmInput {
  tile: OverlapTileSpec3dWasm;
  labels: Uint32Array | number[];
}

export interface StitchedInstances3dWasmResult {
  depth: number;
  height: number;
  width: number;
  labels: Uint32Array;
  object_count: number;
  merged_pair_count: number;
}

export interface ImageToImageTile3dWasmInput {
  tile: OverlapTileSpec3dWasm;
  volume: Float32Array | number[];
}

export interface OrthoStitchWasmParams {
  iou_thresh?: number;
  containment_thresh?: number;
  min_z_slices?: number;
  min_voxel_count?: number;
  ortho_prob_weight?: number;
  ortho_prob_min_support?: number;
}

export interface OrthoStitchWasmResult {
  depth: number;
  height: number;
  width: number;
  labels: Uint32Array;
  object_count: number;
  stitched_links: number;
  rejected_short_z_objects: number;
}

export type Connectivity3dWasm = 'Six' | 'Eighteen' | 'TwentySix' | 'six' | 'eighteen' | 'twenty_six';

export interface Nuclei3dBoundaryOffsetWasmParams {
  fg_thresh?: number;
  boundary_thresh?: number;
  min_voxels?: number;
  max_instances?: number;
  seed_prominence?: number;
  offset_vote_weight?: number;
  min_seed_distance_um?: number;
  connectivity?: Connectivity3dWasm;
}

export interface Nuclei3dWasmInstance {
  id: number;
  voxel_count: number;
  volume_um3: number;
  centroid_zyx_vox: [number, number, number];
  centroid_zyx_um: [number, number, number];
  bbox_zyx: [number, number, number, number, number, number];
  mean_fg_prob: number;
}

export interface Nuclei3dWasmResult {
  depth: number;
  height: number;
  width: number;
  voxel_size_um: [number, number, number];
  labels: Uint32Array;
  instances: Nuclei3dWasmInstance[];
  object_count: number;
}

export interface Spotiflow3dWasmParams {
  prob_thresh?: number;
  min_distance_zyx?: [number, number, number];
  flow_sigma?: number;
  max_spots?: number;
}

export interface SpotiflowSpot3dWasm {
  z: number;
  y: number;
  x: number;
  probability: number;
}

export interface Spotiflow3dWasmResult {
  depth: number;
  height: number;
  width: number;
  spots: SpotiflowSpot3dWasm[];
  spot_count: number;
}

export interface Sam2PromptPointWasm {
  x: number;
  y: number;
  positive: boolean;
}

export interface Sam2PromptBoxWasm {
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface Sam2PromptWasmParams {
  mask_threshold?: number;
  min_area_px?: number;
  clip_to_box?: boolean;
  keep_prompted_or_largest_component?: boolean;
  contour_simplify_eps?: number;
  points?: Sam2PromptPointWasm[];
  box_prompt?: Sam2PromptBoxWasm | null;
}

export interface Sam2MaskWasmResult {
  width: number;
  height: number;
  selected_mask_index: number;
  selected_iou: number;
  mask: Uint8Array;
  area_px: number;
  centroid_x: number;
  centroid_y: number;
  bbox: [number, number, number, number] | null;
  contours: Array<Array<[number, number]>>;
}

export interface BioImageIoTensorSpecWasm {
  name: string;
  axes?: string;
  preprocessing?: string[];
}

export interface BioImageIoRdfSummaryWasm {
  id: string;
  name: string;
  license: string;
  inputs: BioImageIoTensorSpecWasm[];
  outputs: BioImageIoTensorSpecWasm[];
  onnx_source: string;
  onnx_sha256: string;
  preprocessing: string[];
  test_inputs: string[];
  test_outputs: string[];
  provenance_tier: string;
  manifest: OnnxManifestInput;
  validation: OnnxManifestValidationReport;
}

interface V2OnnxWasmModule {
  validate_onnx_model_manifest_json(manifest_json: string): string;
  verify_onnx_model_manifest_and_bytes_json(manifest_json: string, model_bytes: Uint8Array): string;
  decode_stardist_2d_json(
    prob: Float32Array,
    dist: Float32Array,
    height: number,
    width: number,
    n_rays: number,
    params_json?: string,
  ): string;
  decode_microsam_mask_json(
    logits: Float32Array,
    logit_height: number,
    logit_width: number,
    target_height: number,
    target_width: number,
    predicted_iou?: number,
    params_json?: string,
  ): string;
  plan_overlap_tiles_json(
    image_height: number,
    image_width: number,
    tile_size: number,
    overlap: number,
  ): string;
  stitch_tile_instances_json(
    image_height: number,
    image_width: number,
    tiles_json: string,
    iou_match_thresh: number,
  ): string;
  plan_overlap_tiles_3d_json(
    depth: number,
    height: number,
    width: number,
    tile_z: number,
    tile_y: number,
    tile_x: number,
    overlap_z: number,
    overlap_y: number,
    overlap_x: number,
  ): string;
  stitch_tile_instances_3d_json(
    depth: number,
    height: number,
    width: number,
    tiles_json: string,
    iou_match_thresh: number,
  ): string;
  blend_image_to_image_tiles_3d_json(
    depth: number,
    height: number,
    width: number,
    tiles_json: string,
  ): string;
  segment_3d_25d_ortho_stitch_json(
    xy_slice_labels: Uint32Array,
    xz_prob_opt: Float32Array | undefined,
    yz_prob_opt: Float32Array | undefined,
    depth: number,
    height: number,
    width: number,
    params_json?: string,
  ): string;
  decode_nuclei_3d_boundary_offset_json(
    output_ncdhw: Float32Array,
    channels: number,
    depth: number,
    height: number,
    width: number,
    voxel_dx_um: number,
    voxel_dy_um: number,
    voxel_dz_um: number,
    params_json?: string,
  ): string;
  decode_spotiflow_3d_json(
    prob: Float32Array,
    flow: Float32Array,
    depth: number,
    height: number,
    width: number,
    params_json?: string,
  ): string;
  decode_sam2_prompt_json(
    multi_mask_logits: Float32Array,
    iou_preds: Float32Array,
    n_masks: number,
    logit_h: number,
    logit_w: number,
    target_h: number,
    target_w: number,
    params_json?: string,
  ): string;
  parse_bioimageio_rdf_yaml_json(
    yaml_str: string,
    allow_research_only_noncommercial: boolean,
  ): string;
}

let cachedV2OnnxMod: V2OnnxWasmModule | null = null;

async function ensureV2OnnxWasm(): Promise<V2OnnxWasmModule> {
  await initPixelogyWasm();
  if (!cachedV2OnnxMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedV2OnnxMod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V2OnnxWasmModule;
  }
  return cachedV2OnnxMod;
}

function toFloat32Array(input: Float32Array | Float64Array | readonly number[]): Float32Array {
  if (input instanceof Float32Array) {
    return input;
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

function toUint32Array(input: Uint32Array | readonly number[]): Uint32Array {
  if (input instanceof Uint32Array) {
    return input;
  }
  return Uint32Array.from(input);
}

export async function validateOnnxModelManifestWasm(
  manifest: OnnxManifestInput | string,
): Promise<OnnxManifestValidationReport> {
  const mod = await ensureV2OnnxWasm();
  const payload = typeof manifest === 'string' ? manifest : JSON.stringify(manifest);
  return JSON.parse(mod.validate_onnx_model_manifest_json(payload)) as OnnxManifestValidationReport;
}

export async function verifyOnnxModelManifestAndBytesWasm(
  manifest: OnnxManifestInput | string,
  modelBytes: Uint8Array,
): Promise<VerifiedOnnxModelDigestWasm> {
  const mod = await ensureV2OnnxWasm();
  const payload = typeof manifest === 'string' ? manifest : JSON.stringify(manifest);
  return JSON.parse(
    mod.verify_onnx_model_manifest_and_bytes_json(payload, modelBytes),
  ) as VerifiedOnnxModelDigestWasm;
}

export async function decodeStarDist2dWasm(
  prob: Float32Array | Float64Array | number[],
  dist: Float32Array | Float64Array | number[],
  height: number,
  width: number,
  nRays: number,
  params?: StarDist2DWasmParams,
): Promise<StarDist2DWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const raw = JSON.parse(
    mod.decode_stardist_2d_json(
      toFloat32Array(prob),
      toFloat32Array(dist),
      height,
      width,
      nRays,
      params ? JSON.stringify(params) : undefined,
    ),
  ) as {
    width: number;
    height: number;
    n_rays: number;
    labels: number[];
    instances: StarDist2DWasmInstance[];
    object_count: number;
  };
  return {
    width: raw.width,
    height: raw.height,
    n_rays: raw.n_rays,
    labels: Uint32Array.from(raw.labels),
    instances: raw.instances,
    object_count: raw.object_count,
  };
}

export async function decodeMicroSamMaskWasm(
  logits: Float32Array | Float64Array | number[],
  logitHeight: number,
  logitWidth: number,
  targetHeight: number,
  targetWidth: number,
  options?: {
    predictedIou?: number;
    params?: MicroSamWasmParams;
  },
): Promise<MicroSamMaskWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const raw = JSON.parse(
    mod.decode_microsam_mask_json(
      toFloat32Array(logits),
      logitHeight,
      logitWidth,
      targetHeight,
      targetWidth,
      options?.predictedIou,
      options?.params ? JSON.stringify(options.params) : undefined,
    ),
  ) as {
    width: number;
    height: number;
    mask: number[];
    labels: number[];
    object_count: number;
    area_px: number;
    centroid_x: number;
    centroid_y: number;
    bbox: [number, number, number, number] | null;
    iou_confidence: number;
  };
  return {
    width: raw.width,
    height: raw.height,
    mask: Uint8Array.from(raw.mask),
    labels: Uint32Array.from(raw.labels),
    object_count: raw.object_count,
    area_px: raw.area_px,
    centroid_x: raw.centroid_x,
    centroid_y: raw.centroid_y,
    bbox: raw.bbox,
    iou_confidence: raw.iou_confidence,
  };
}

export async function planOverlapTilesWasm(
  imageHeight: number,
  imageWidth: number,
  tileSize: number,
  overlap: number,
): Promise<OverlapTileSpecWasm[]> {
  const mod = await ensureV2OnnxWasm();
  return JSON.parse(
    mod.plan_overlap_tiles_json(imageHeight, imageWidth, tileSize, overlap),
  ) as OverlapTileSpecWasm[];
}

export async function stitchTileInstancesWasm(
  imageHeight: number,
  imageWidth: number,
  tiles: TileInstanceLabelsWasmInput[],
  iouMatchThresh = 0.5,
): Promise<StitchedTileInstancesWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const serializable = tiles.map((entry) => ({
    tile: entry.tile,
    labels: entry.labels instanceof Uint32Array ? Array.from(entry.labels) : entry.labels,
  }));
  const raw = JSON.parse(
    mod.stitch_tile_instances_json(
      imageHeight,
      imageWidth,
      JSON.stringify(serializable),
      iouMatchThresh,
    ),
  ) as {
    height: number;
    width: number;
    labels: number[];
    object_count: number;
    merged_pair_count: number;
  };
  return {
    height: raw.height,
    width: raw.width,
    labels: Uint32Array.from(raw.labels),
    object_count: raw.object_count,
    merged_pair_count: raw.merged_pair_count,
  };
}

export async function planOverlapTiles3dWasm(
  depth: number,
  height: number,
  width: number,
  tileZyx: readonly [number, number, number],
  overlapZyx: readonly [number, number, number],
): Promise<OverlapTileSpec3dWasm[]> {
  const mod = await ensureV2OnnxWasm();
  return JSON.parse(
    mod.plan_overlap_tiles_3d_json(
      depth,
      height,
      width,
      tileZyx[0],
      tileZyx[1],
      tileZyx[2],
      overlapZyx[0],
      overlapZyx[1],
      overlapZyx[2],
    ),
  ) as OverlapTileSpec3dWasm[];
}

export async function stitchTileInstances3dWasm(
  depth: number,
  height: number,
  width: number,
  tiles: readonly TileInstanceLabels3dWasmInput[],
  iouMatchThresh = 0.5,
): Promise<StitchedInstances3dWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const serializable = tiles.map((entry) => ({
    tile: entry.tile,
    labels: entry.labels instanceof Uint32Array ? Array.from(entry.labels) : entry.labels,
  }));
  const raw = JSON.parse(
    mod.stitch_tile_instances_3d_json(
      depth,
      height,
      width,
      JSON.stringify(serializable),
      iouMatchThresh,
    ),
  ) as {
    depth: number;
    height: number;
    width: number;
    labels: number[];
    object_count: number;
    merged_pair_count: number;
  };
  return {
    depth: raw.depth,
    height: raw.height,
    width: raw.width,
    labels: Uint32Array.from(raw.labels),
    object_count: raw.object_count,
    merged_pair_count: raw.merged_pair_count,
  };
}

export async function blendImageToImageTiles3dWasm(
  depth: number,
  height: number,
  width: number,
  tiles: readonly ImageToImageTile3dWasmInput[],
): Promise<Float32Array> {
  const mod = await ensureV2OnnxWasm();
  const serializable = tiles.map((entry) => ({
    tile: entry.tile,
    volume: entry.volume instanceof Float32Array ? Array.from(entry.volume) : entry.volume,
  }));
  const raw = JSON.parse(
    mod.blend_image_to_image_tiles_3d_json(depth, height, width, JSON.stringify(serializable)),
  ) as number[];
  return Float32Array.from(raw);
}

export async function segment3d25dOrthoStitchWasm(
  xySliceLabels: Uint32Array | readonly number[],
  depth: number,
  height: number,
  width: number,
  options?: {
    xzProb?: Float32Array | Float64Array | readonly number[];
    yzProb?: Float32Array | Float64Array | readonly number[];
    params?: OrthoStitchWasmParams;
  },
): Promise<OrthoStitchWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const raw = JSON.parse(
    mod.segment_3d_25d_ortho_stitch_json(
      toUint32Array(xySliceLabels),
      options?.xzProb !== undefined ? toFloat32Array(options.xzProb) : undefined,
      options?.yzProb !== undefined ? toFloat32Array(options.yzProb) : undefined,
      depth,
      height,
      width,
      options?.params ? JSON.stringify(options.params) : undefined,
    ),
  ) as {
    depth: number;
    height: number;
    width: number;
    labels: number[];
    object_count: number;
    stitched_links: number;
    rejected_short_z_objects: number;
  };
  return {
    depth: raw.depth,
    height: raw.height,
    width: raw.width,
    labels: Uint32Array.from(raw.labels),
    object_count: raw.object_count,
    stitched_links: raw.stitched_links,
    rejected_short_z_objects: raw.rejected_short_z_objects,
  };
}

export async function decodeNuclei3dBoundaryOffsetWasm(
  outputNcdhw: Float32Array | Float64Array | readonly number[],
  channels: number,
  depth: number,
  height: number,
  width: number,
  voxelSizeUm: readonly [number, number, number] = [1, 1, 1],
  params?: Nuclei3dBoundaryOffsetWasmParams,
): Promise<Nuclei3dWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const raw = JSON.parse(
    mod.decode_nuclei_3d_boundary_offset_json(
      toFloat32Array(outputNcdhw),
      channels,
      depth,
      height,
      width,
      voxelSizeUm[0],
      voxelSizeUm[1],
      voxelSizeUm[2],
      params ? JSON.stringify(params) : undefined,
    ),
  ) as {
    depth: number;
    height: number;
    width: number;
    voxel_size_um: [number, number, number];
    labels: number[];
    instances: Nuclei3dWasmInstance[];
    object_count: number;
  };
  return {
    depth: raw.depth,
    height: raw.height,
    width: raw.width,
    voxel_size_um: raw.voxel_size_um,
    labels: Uint32Array.from(raw.labels),
    instances: raw.instances,
    object_count: raw.object_count,
  };
}

export async function decodeSpotiflow3dWasm(
  prob: Float32Array | Float64Array | readonly number[],
  flow: Float32Array | Float64Array | readonly number[],
  depth: number,
  height: number,
  width: number,
  params?: Spotiflow3dWasmParams,
): Promise<Spotiflow3dWasmResult> {
  const mod = await ensureV2OnnxWasm();
  return JSON.parse(
    mod.decode_spotiflow_3d_json(
      toFloat32Array(prob),
      toFloat32Array(flow),
      depth,
      height,
      width,
      params ? JSON.stringify(params) : undefined,
    ),
  ) as Spotiflow3dWasmResult;
}

export async function decodeSam2PromptWasm(
  multiMaskLogits: Float32Array | Float64Array | readonly number[],
  iouPreds: Float32Array | Float64Array | readonly number[],
  nMasks: number,
  logitHeight: number,
  logitWidth: number,
  targetHeight: number,
  targetWidth: number,
  params?: Sam2PromptWasmParams,
): Promise<Sam2MaskWasmResult> {
  const mod = await ensureV2OnnxWasm();
  const raw = JSON.parse(
    mod.decode_sam2_prompt_json(
      toFloat32Array(multiMaskLogits),
      toFloat32Array(iouPreds),
      nMasks,
      logitHeight,
      logitWidth,
      targetHeight,
      targetWidth,
      params ? JSON.stringify(params) : undefined,
    ),
  ) as {
    width: number;
    height: number;
    selected_mask_index: number;
    selected_iou: number;
    mask: number[];
    area_px: number;
    centroid_x: number;
    centroid_y: number;
    bbox: [number, number, number, number] | null;
    contours: Array<Array<[number, number]>>;
  };
  return {
    width: raw.width,
    height: raw.height,
    selected_mask_index: raw.selected_mask_index,
    selected_iou: raw.selected_iou,
    mask: Uint8Array.from(raw.mask),
    area_px: raw.area_px,
    centroid_x: raw.centroid_x,
    centroid_y: raw.centroid_y,
    bbox: raw.bbox,
    contours: raw.contours,
  };
}

export async function parseBioImageIoRdfYamlWasm(
  yamlStr: string,
  allowResearchOnlyNoncommercial = false,
): Promise<BioImageIoRdfSummaryWasm> {
  const mod = await ensureV2OnnxWasm();
  return JSON.parse(
    mod.parse_bioimageio_rdf_yaml_json(yamlStr, allowResearchOnlyNoncommercial),
  ) as BioImageIoRdfSummaryWasm;
}
