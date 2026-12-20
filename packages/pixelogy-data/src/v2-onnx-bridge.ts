/**
 * Dedicated TypeScript WASM bridge for `crates/pixelogy-wasm/src/v2_onnx.rs`:
 * - `validate_onnx_model_manifest_json`
 * - `verify_onnx_model_manifest_and_bytes_json`
 * - `decode_stardist_2d_json`
 * - `decode_microsam_mask_json`
 * - `plan_overlap_tiles_json`
 * - `stitch_tile_instances_json`
 *
 * Re-exports the 5 Tier A ONNX WASM wrappers from `wasm-bridge.ts` so callers
 * can import all 11 pure-Rust ONNX WASM helpers from one module.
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

function toFloat32Array(input: Float32Array | Float64Array | number[]): Float32Array {
  if (input instanceof Float32Array) {
    return input;
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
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
