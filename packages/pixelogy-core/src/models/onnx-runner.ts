/**
 * Unified local ONNX segmentation, spot detection, and image restoration runner for Pixelogy V2.
 *
 * Enforces mandatory permissive SPDX license validation (`validateModelLicense`) and
 * constant-time SHA-256 verification (`verifyModelBytesSha256`) BEFORE dispatching to either:
 *   1. Desktop Tauri IPC (`run_onnx_segmentation` -> native pure-Rust `tract-onnx` across all 5
 *      Tier A tasks + `microsam_mask` / `microsam`), or
 *   2. Optional zero-bloat browser `onnxruntime-web` WebGPU/WASM session adapter + WASM decoders.
 *
 * Every execution returns a deterministic `OnnxProvenanceRecord` linking model digest,
 * raw input tensor digest, and canonical parameter digest.
 */

import {
  constantTimeHexEqual,
  findCatalogModel,
  isSyntheticPlaceholderSha256,
  validateModelLicense,
  verifyModelBytesSha256,
  type ModelDecoderTask,
  type ModelRuntime,
  type ModelTask,
  type ModelTier,
  type OnnxModelEntry,
} from './catalog.js';
import { canonicalJson, sha256Hex } from '../utils/hash.js';

export type OnnxSegmentationTask =
  | 'stardist_2d'
  | 'instanseg_2d'
  | 'spotiflow_2d'
  | 'image_to_image_2d'
  | 'boundary_watershed_2d'
  | 'microsam_mask'
  | 'microsam'
  | 'nuclei_25d_ortho_stitch'
  | 'nuclei_3d_boundary_offset'
  | 'spotiflow_3d'
  | 'image_to_image_3d'
  | 'sam2_interactive_prompt'
  | 'gel_bands_2d'
  | 'scratch_wound_2d'
  | 'virtual_stain_2d'
  | 'trackastra_link';

export type OnnxVolume3dTask =
  | 'nuclei_25d_ortho_stitch'
  | 'nuclei_3d_boundary_offset'
  | 'spotiflow_3d'
  | 'image_to_image_3d';

const VALID_ONNX_TASKS: ReadonlySet<string> = new Set<OnnxSegmentationTask>([
  'stardist_2d',
  'instanseg_2d',
  'spotiflow_2d',
  'image_to_image_2d',
  'boundary_watershed_2d',
  'microsam_mask',
  'microsam',
  'nuclei_25d_ortho_stitch',
  'nuclei_3d_boundary_offset',
  'spotiflow_3d',
  'image_to_image_3d',
  'sam2_interactive_prompt',
  'gel_bands_2d',
  'scratch_wound_2d',
  'virtual_stain_2d',
  'trackastra_link',
]);

export type OnnxExecutionBackend = 'auto' | 'desktop' | 'browser';

export interface StarDist2DParams {
  readonly prob_thresh?: number;
  readonly nms_thresh?: number;
  readonly min_area_px?: number;
  readonly max_instances?: number;
  readonly grid_y?: number;
  readonly grid_x?: number;
}

export interface StarDist2DInstance {
  readonly id: number;
  readonly prob: number;
  readonly center_x: number;
  readonly center_y: number;
  readonly centroid_x: number;
  readonly centroid_y: number;
  readonly area_px: number;
  readonly polygon: readonly (readonly [number, number])[];
}

export interface StarDist2DResult {
  readonly width: number;
  readonly height: number;
  readonly n_rays: number;
  readonly labels: readonly number[];
  readonly instances: readonly StarDist2DInstance[];
  readonly object_count: number;
}

export interface InstanSeg2DParams {
  readonly seed_threshold?: number;
  readonly cluster_threshold?: number;
  readonly min_area_px?: number;
  readonly max_cluster_radius_px?: number;
  readonly min_sigma?: number;
  readonly max_instances?: number;
  readonly sigma_is_log?: boolean;
}

export interface InstanSeg2DInstance {
  readonly id: number;
  readonly seed_y: number;
  readonly seed_x: number;
  readonly seed_score: number;
  readonly sigma: number;
  readonly centroid_x: number;
  readonly centroid_y: number;
  readonly area_px: number;
}

export interface InstanSeg2DResult {
  readonly width: number;
  readonly height: number;
  readonly labels: readonly number[];
  readonly instances: readonly InstanSeg2DInstance[];
  readonly object_count: number;
  readonly cell_labels?: readonly number[];
  readonly cell_object_count?: number;
}

export interface Spotiflow2DParams {
  readonly prob_thresh?: number;
  readonly min_distance_px?: number;
  readonly flow_sigma?: number;
  readonly max_spots?: number;
}

export interface SpotiflowSpot {
  readonly y: number;
  readonly x: number;
  readonly probability: number;
}

export interface Spotiflow2DResult {
  readonly width: number;
  readonly height: number;
  readonly labels?: readonly number[];
  readonly spots: readonly SpotiflowSpot[];
  readonly spot_count: number;
}

export interface ImageToImage2DParams {
  readonly clip_min?: number;
  readonly clip_max?: number;
  readonly normalize_output?: boolean;
  readonly tile_size?: number;
  readonly tile_overlap?: number;
}

export interface ImageToImage2DResult {
  readonly width: number;
  readonly height: number;
  readonly restored_plane: readonly number[];
  readonly snr_delta_db?: number;
}

export interface BoundaryWatershed2DParams {
  readonly fg_thresh?: number;
  readonly boundary_thresh?: number;
  readonly min_area_px?: number;
  readonly max_instances?: number;
}

export interface BoundaryWatershed2DInstance {
  readonly id: number;
  readonly area_px: number;
  readonly centroid_x: number;
  readonly centroid_y: number;
  readonly bbox: readonly [number, number, number, number];
}

export interface BoundaryWatershed2DResult {
  readonly width: number;
  readonly height: number;
  readonly labels: readonly number[];
  readonly instances: readonly BoundaryWatershed2DInstance[];
  readonly object_count: number;
}

export interface MicroSamPointPrompt {
  readonly x: number;
  readonly y: number;
  readonly positive: boolean;
}

export interface MicroSamBoxPrompt {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export interface MicroSamParams {
  readonly mask_threshold?: number;
  readonly positive_prompt_radius_px?: number;
  readonly negative_suppression_radius_px?: number;
  readonly clip_to_box?: boolean;
  readonly min_area_px?: number;
  readonly select_prompted_components?: boolean;
  readonly points?: readonly MicroSamPointPrompt[];
  readonly box_prompt?: MicroSamBoxPrompt | null;
}

export interface MicroSamMaskResult {
  readonly width: number;
  readonly height: number;
  readonly mask: readonly number[];
  readonly labels: readonly number[];
  readonly object_count: number;
  readonly area_px: number;
  readonly centroid_x: number;
  readonly centroid_y: number;
  readonly bbox: readonly [number, number, number, number] | null;
  readonly iou_confidence: number;
}

export interface OrthoStitchParams {
  readonly iou_thresh?: number;
  readonly containment_thresh?: number;
  readonly min_z_slices?: number;
  readonly min_voxel_count?: number;
  readonly ortho_prob_weight?: number;
  readonly ortho_prob_min_support?: number;
}

export interface OrthoStitchResult {
  readonly depth: number;
  readonly height: number;
  readonly width: number;
  readonly labels: readonly number[];
  readonly object_count: number;
  readonly stitched_links: number;
  readonly rejected_short_z_objects: number;
}

export interface Nuclei3dBoundaryOffsetParams {
  readonly fg_thresh?: number;
  readonly boundary_thresh?: number;
  readonly min_voxels?: number;
  readonly max_instances?: number;
  readonly seed_prominence?: number;
  readonly offset_vote_weight?: number;
  readonly min_seed_distance_um?: number;
  readonly connectivity?: 'Six' | 'Eighteen' | 'TwentySix' | 'six' | 'eighteen' | 'twenty_six';
}

export interface Nuclei3dInstance {
  readonly id: number;
  readonly voxel_count: number;
  readonly volume_um3: number;
  readonly centroid_zyx_vox: readonly [number, number, number];
  readonly centroid_zyx_um: readonly [number, number, number];
  readonly bbox_zyx: readonly [number, number, number, number, number, number];
  readonly mean_fg_prob: number;
}

export interface Nuclei3dResult {
  readonly depth: number;
  readonly height: number;
  readonly width: number;
  readonly voxel_size_um: readonly [number, number, number];
  readonly labels: readonly number[];
  readonly instances: readonly Nuclei3dInstance[];
  readonly object_count: number;
}

export interface Spotiflow3dParams {
  readonly prob_thresh?: number;
  readonly min_distance_zyx?: readonly [number, number, number];
  readonly flow_sigma?: number;
  readonly max_spots?: number;
}

export interface SpotiflowSpot3d {
  readonly z: number;
  readonly y: number;
  readonly x: number;
  readonly probability: number;
}

export interface Spotiflow3dResult {
  readonly depth: number;
  readonly height: number;
  readonly width: number;
  readonly spots: readonly SpotiflowSpot3d[];
  readonly spot_count: number;
}

export interface Sam2PromptPoint {
  readonly x: number;
  readonly y: number;
  readonly positive: boolean;
}

export interface Sam2PromptBox {
  readonly x0: number;
  readonly y0: number;
  readonly x1: number;
  readonly y1: number;
}

export interface Sam2PromptParams {
  readonly mask_threshold?: number;
  readonly min_area_px?: number;
  readonly clip_to_box?: boolean;
  readonly keep_prompted_or_largest_component?: boolean;
  readonly contour_simplify_eps?: number;
  readonly points?: readonly Sam2PromptPoint[];
  readonly box_prompt?: Sam2PromptBox | null;
}

export interface Sam2MaskResult {
  readonly width: number;
  readonly height: number;
  readonly selected_mask_index: number;
  readonly selected_iou: number;
  readonly mask: readonly number[];
  readonly area_px: number;
  readonly centroid_x: number;
  readonly centroid_y: number;
  readonly bbox: readonly [number, number, number, number] | null;
  readonly contours: readonly (readonly (readonly [number, number])[])[];
}

export interface OnnxVolume3dRunInput {
  readonly modelId?: string;
  readonly manifest?: OnnxModelEntry;
  readonly modelBytes?: Uint8Array;
  readonly task: OnnxVolume3dTask;
  /** Input 3D volume in `[N, C, D, H, W]` layout. */
  readonly inputNcdhw: Float32Array;
  readonly shape: readonly [number, number, number, number, number];
  /** Physical voxel spacing `[dx_um, dy_um, dz_um]`. Defaults to `[1, 1, 1]`. */
  readonly voxelSizeUm?: readonly [number, number, number];
  readonly tileZyx?: readonly [number, number, number];
  readonly overlapZyx?: readonly [number, number, number];
  readonly tileIouMatchThresh?: number;
  readonly nuclei3dParams?: Nuclei3dBoundaryOffsetParams;
  readonly orthoStitchParams?: OrthoStitchParams;
  readonly spotiflow3dParams?: Spotiflow3dParams;
  readonly imageToImageParams?: ImageToImage2DParams;
}

export interface OnnxVolume3dRunResult {
  readonly task: OnnxVolume3dTask;
  readonly depth: number;
  readonly height: number;
  readonly width: number;
  readonly voxelSizeUm: readonly [number, number, number];
  readonly objectCount: number;
  readonly labels: Uint32Array;
  readonly spots3d?: readonly SpotiflowSpot3d[];
  readonly restoredVolume?: Float32Array;
  readonly nuclei3d?: Nuclei3dResult;
  readonly orthoStitch?: OrthoStitchResult;
  readonly spotiflow3d?: Spotiflow3dResult;
  readonly provenance: OnnxProvenanceRecord;
}

export interface Sam2EncodePlaneInput {
  readonly modelId?: string;
  readonly manifest?: OnnxModelEntry;
  readonly encoderModelBytes?: Uint8Array;
  readonly inputNchw: Float32Array;
  readonly shape: readonly [number, number, number, number];
}

export interface Sam2EncodedPlaneEmbedding {
  readonly embeddingId: string;
  readonly modelId: string;
  readonly imageHeight: number;
  readonly imageWidth: number;
  readonly imageEmbedding: Float32Array;
  readonly embeddingDims: readonly number[];
  readonly highResFeats?: readonly { readonly data: Float32Array; readonly dims: readonly number[] }[];
  readonly provenance: OnnxProvenanceRecord;
}

export interface Sam2PredictPromptInput {
  readonly modelId?: string;
  readonly manifest?: OnnxModelEntry;
  readonly decoderModelBytes?: Uint8Array;
  readonly encodedPlane: Sam2EncodedPlaneEmbedding;
  readonly points?: readonly Sam2PromptPoint[];
  readonly boxPrompt?: Sam2PromptBox | null;
  readonly targetHeight?: number;
  readonly targetWidth?: number;
  readonly params?: Sam2PromptParams;
}

export interface Sam2PromptPredictionResult {
  readonly width: number;
  readonly height: number;
  readonly selectedMaskIndex: number;
  readonly selectedIou: number;
  readonly mask: Uint8Array;
  readonly labels: Uint32Array;
  readonly areaPx: number;
  readonly centroidX: number;
  readonly centroidY: number;
  readonly bbox: readonly [number, number, number, number] | null;
  readonly contours: readonly (readonly (readonly [number, number])[])[];
  readonly provenance: OnnxProvenanceRecord;
}

export interface InstalledOnnxModelInfo {
  readonly id: string;
  readonly manifest: OnnxModelEntry;
  readonly onnx_path: string;
  readonly manifest_path: string;
  readonly byte_len: number;
  readonly license_valid: boolean;
  readonly provenance_kind?: string;
  readonly user_attested_manifest?: boolean;
}

export interface WebGpuAdapterSummary {
  readonly vendor?: string;
  readonly architecture?: string;
  readonly device?: string;
  readonly description?: string;
}

export interface WebGpuOrtProbeOptions {
  /** Optional already-loaded `onnxruntime-web` module (never statically imported by `@pixelogy/core`). */
  readonly ortModule?: OnnxRuntimeWebModuleLike;
  /** Optional pre-configured browser adapter flag. */
  readonly hasBrowserAdapter?: boolean;
  /** Optional custom navigator override for deterministic testing. */
  readonly navigatorOverride?: {
    readonly gpu?: {
      requestAdapter?: () => Promise<{
        readonly info?: WebGpuAdapterSummary;
      } | null>;
    };
  };
}

export interface WebGpuOrtProbeResult {
  readonly webgpuAvailable: boolean;
  readonly adapterInfo?: WebGpuAdapterSummary;
  readonly ortWebLoaded: boolean;
  readonly optInRequired: true;
  readonly recommendedExecutionProviders: readonly ('webgpu' | 'wasm')[];
  readonly reason: string;
}

export interface OnnxRuntimeStatus {
  readonly id: ModelRuntime | string;
  readonly name: string;
  readonly tier: ModelTier;
  readonly available: boolean;
  readonly active: boolean;
  readonly optIn: boolean;
  readonly accelerator: string;
  readonly details?: string;
  readonly sha256_verified?: boolean | null;
  readonly library_path?: string | null;
  readonly library_sha256?: string | null;
  readonly supported_tasks?: readonly string[];
}

export interface OnnxRuntimesReport {
  readonly source: 'desktop' | 'browser';
  readonly defaultTierARuntime: string;
  readonly runtimes: readonly OnnxRuntimeStatus[];
  readonly webgpuProbe?: WebGpuOrtProbeResult;
}

export interface OnnxProvenanceRecord {
  readonly modelId: string;
  readonly modelVersion: string;
  readonly spdxId: string;
  readonly modelSha256: string;
  readonly inputSha256: string;
  readonly paramsSha256: string;
  readonly backend: 'desktop-tract-onnx' | 'browser-onnxruntime-web';
  readonly executionProvider: string;
  readonly executedAtIso: string;
}

export type DesktopOnnxInvoker = (
  command: string,
  args?: Record<string, unknown>,
) => Promise<unknown>;

export interface BrowserOnnxTensor {
  readonly data: Float32Array | readonly number[];
  readonly dims: readonly number[];
}

export interface BrowserOnnxSession {
  readonly inputNames: readonly string[];
  readonly outputNames: readonly string[];
  run(feeds: Record<string, BrowserOnnxTensor>): Promise<Record<string, BrowserOnnxTensor>>;
  release?(): Promise<void> | void;
}

export interface BrowserOnnxRuntimeAdapter {
  createSession(
    modelBytes: Uint8Array,
    options: { readonly executionProviders: readonly ('webgpu' | 'wasm')[] },
  ): Promise<{ readonly session: BrowserOnnxSession; readonly executionProvider: string }>;
  createTensor?(data: Float32Array, dims: readonly number[]): BrowserOnnxTensor;
}

/** Minimal shape of an `onnxruntime-web` module for optional zero-bundle browser execution. */
export interface OnnxRuntimeWebModuleLike {
  readonly InferenceSession: {
    create(
      bytes: Uint8Array,
      options?: { executionProviders?: string[] },
    ): Promise<BrowserOnnxSession>;
  };
  readonly Tensor: new (
    type: 'float32',
    data: Float32Array,
    dims: readonly number[],
  ) => BrowserOnnxTensor;
}

/** Optional WASM post-processor bridge matching `pixelogy-wasm` `v2_onnx` and Tier A decoder exports. */
export interface WasmOnnxPostProcessor {
  decode_stardist_2d_json(
    prob: Float32Array,
    dist: Float32Array,
    height: number,
    width: number,
    nRays: number,
    paramsJson?: string,
  ): string;
  decode_microsam_mask_json(
    logits: Float32Array,
    logitHeight: number,
    logitWidth: number,
    targetHeight: number,
    targetWidth: number,
    predictedIou?: number,
    paramsJson?: string,
  ): string;
  decode_instanseg_2d_wasm?(
    seedMap: Float32Array,
    offsetY: Float32Array,
    offsetX: Float32Array,
    sigmaMap: Float32Array,
    height: number,
    width: number,
    paramsJson: string,
  ): string;
  decode_spotiflow_2d_wasm?(
    probMap: Float32Array,
    flowS0: Float32Array,
    flowS1: Float32Array,
    flowS2: Float32Array,
    height: number,
    width: number,
    probThresh: number,
    minDistancePx: number,
  ): string;
  blend_image_to_image_tiles_wasm?(
    tilesJson: string,
    fullHeight: number,
    fullWidth: number,
  ): Float32Array;
  decode_boundary_watershed_2d_wasm?(
    fgProb: Float32Array,
    boundaryProb: Float32Array,
    height: number,
    width: number,
    fgThresh: number,
    minAreaPx: number,
  ): string;
  verify_onnx_model_manifest_and_bytes_json?(
    manifestJson: string,
    modelBytes: Uint8Array,
  ): string;
  plan_overlap_tiles_3d_json?(
    depth: number,
    height: number,
    width: number,
    tileZ: number,
    tileY: number,
    tileX: number,
    overlapZ: number,
    overlapY: number,
    overlapX: number,
  ): string;
  stitch_tile_instances_3d_json?(
    depth: number,
    height: number,
    width: number,
    tilesJson: string,
    iouMatchThresh: number,
  ): string;
  blend_image_to_image_tiles_3d_json?(
    depth: number,
    height: number,
    width: number,
    tilesJson: string,
  ): string;
  segment_3d_25d_ortho_stitch_json?(
    xySliceLabels: Uint32Array,
    xzProbOpt: Float32Array | undefined,
    yzProbOpt: Float32Array | undefined,
    depth: number,
    height: number,
    width: number,
    paramsJson?: string,
  ): string;
  decode_nuclei_3d_boundary_offset_json?(
    outputNcdhw: Float32Array,
    channels: number,
    depth: number,
    height: number,
    width: number,
    voxelDxUm: number,
    voxelDyUm: number,
    voxelDzUm: number,
    paramsJson?: string,
  ): string;
  decode_spotiflow_3d_json?(
    prob: Float32Array,
    flow: Float32Array,
    depth: number,
    height: number,
    width: number,
    paramsJson?: string,
  ): string;
  decode_sam2_prompt_json?(
    multiMaskLogits: Float32Array,
    iouPreds: Float32Array,
    nMasks: number,
    logitH: number,
    logitW: number,
    targetH: number,
    targetW: number,
    paramsJson?: string,
  ): string;
}

export interface OnnxRunnerConfig {
  readonly backend?: OnnxExecutionBackend;
  readonly desktopInvoker?: DesktopOnnxInvoker;
  readonly browserRuntime?: BrowserOnnxRuntimeAdapter;
  readonly browserExecutionProviders?: readonly ('webgpu' | 'wasm')[];
  readonly wasmPostProcessor?: WasmOnnxPostProcessor;
  readonly now?: () => Date;
}

export interface OnnxSegmentationRunInput {
  readonly modelId?: string;
  readonly manifest?: OnnxModelEntry;
  /** Raw ONNX bytes (required for browser execution; verified against `expectedSha256`). */
  readonly modelBytes?: Uint8Array;
  readonly task: OnnxSegmentationTask;
  readonly inputNchw: Float32Array;
  readonly shape: readonly [number, number, number, number];
  readonly targetHeight?: number;
  readonly targetWidth?: number;
  readonly stardistParams?: StarDist2DParams;
  readonly microsamParams?: MicroSamParams;
  readonly instansegParams?: InstanSeg2DParams;
  readonly spotiflowParams?: Spotiflow2DParams;
  readonly imageToImageParams?: ImageToImage2DParams;
  readonly boundaryWatershedParams?: BoundaryWatershed2DParams;
}

export interface OnnxSegmentationRunResult {
  readonly task: OnnxSegmentationTask;
  readonly width: number;
  readonly height: number;
  readonly objectCount: number;
  readonly labels: Uint32Array;
  readonly stardist?: StarDist2DResult;
  readonly microsam?: MicroSamMaskResult;
  readonly instanseg?: InstanSeg2DResult;
  readonly spotiflow?: Spotiflow2DResult;
  readonly imageToImage?: ImageToImage2DResult;
  readonly boundaryWatershed?: BoundaryWatershed2DResult;
  readonly spots?: Array<{ y: number; x: number; probability: number }>;
  readonly restoredPlane?: Float32Array;
  readonly restoredSnrDeltaDb?: number;
  readonly provenance: OnnxProvenanceRecord;
}

/** Alias for `OnnxSegmentationRunResult` covering segmentation, spot detection, and restoration outputs. */
export type OnnxSegmentationOutput = OnnxSegmentationRunResult;

/** Thrown when an ONNX model fails Pixelogy's strict permissive SPDX / dataset firewall. */
export class OnnxLicenseViolationError extends Error {
  readonly modelId: string;
  readonly reasons: readonly string[];

  constructor(modelId: string, reasons: readonly string[]) {
    super(`ONNX model '${modelId}' blocked by license/provenance policy: ${reasons.join('; ')}`);
    this.name = 'OnnxLicenseViolationError';
    this.modelId = modelId;
    this.reasons = reasons;
  }
}

/** Thrown when ONNX model bytes fail constant-time SHA-256 verification. */
export class OnnxIntegrityError extends Error {
  readonly modelId: string;
  readonly expectedSha256: string;
  readonly actualSha256: string;

  constructor(modelId: string, expectedSha256: string, actualSha256: string) {
    super(
      `ONNX model '${modelId}' SHA-256 verification failed (expected ${expectedSha256}, got ${actualSha256})`,
    );
    this.name = 'OnnxIntegrityError';
    this.modelId = modelId;
    this.expectedSha256 = expectedSha256;
    this.actualSha256 = actualSha256;
  }
}

const SHA256_HEX_RE = /^[0-9a-f]{64}$/;

/**
 * Zero-bloat optional browser WebGPU ONNX probe.
 * Never statically imports `onnxruntime-web`, keeping `@pixelogy/core` free of ORT dependencies.
 */
export async function probeWebGpuOrtSupport(
  options: WebGpuOrtProbeOptions = {},
): Promise<WebGpuOrtProbeResult> {
  const globalRecord = globalThis as unknown as Record<string, unknown>;
  const nav =
    options.navigatorOverride ??
    (globalRecord['navigator'] as WebGpuOrtProbeOptions['navigatorOverride'] | undefined);
  const globalOrt = globalRecord['ort'] as Partial<OnnxRuntimeWebModuleLike> | undefined;
  const ortWebLoaded = Boolean(
    options.ortModule ||
      options.hasBrowserAdapter ||
      (globalOrt && typeof globalOrt.InferenceSession?.create === 'function'),
  );

  const gpu = nav?.gpu;
  if (!gpu || typeof gpu.requestAdapter !== 'function') {
    return {
      webgpuAvailable: false,
      ortWebLoaded,
      optInRequired: true,
      recommendedExecutionProviders: ['wasm'],
      reason:
        'WebGPU API (navigator.gpu) is unavailable in this environment; browser onnxruntime-web opt-in will use WASM fallback.',
    };
  }

  try {
    const adapter = await gpu.requestAdapter();
    if (!adapter) {
      return {
        webgpuAvailable: false,
        ortWebLoaded,
        optInRequired: true,
        recommendedExecutionProviders: ['wasm'],
        reason:
          'navigator.gpu.requestAdapter() returned null; browser onnxruntime-web opt-in will use WASM fallback.',
      };
    }

    const rawInfo = adapter.info;
    const adapterInfo: WebGpuAdapterSummary | undefined = rawInfo
      ? {
          ...(typeof rawInfo.vendor === 'string' ? { vendor: rawInfo.vendor } : {}),
          ...(typeof rawInfo.architecture === 'string'
            ? { architecture: rawInfo.architecture }
            : {}),
          ...(typeof rawInfo.device === 'string' ? { device: rawInfo.device } : {}),
          ...(typeof rawInfo.description === 'string' ? { description: rawInfo.description } : {}),
        }
      : undefined;

    return {
      webgpuAvailable: true,
      ...(adapterInfo ? { adapterInfo } : {}),
      ortWebLoaded,
      optInRequired: true,
      recommendedExecutionProviders: ['webgpu', 'wasm'],
      reason: ortWebLoaded
        ? 'WebGPU adapter available and opt-in onnxruntime-web runtime is ready.'
        : 'WebGPU adapter available; load opt-in onnxruntime-web and pass createOnnxRuntimeWebAdapter(ort) to enable Tier B browser execution.',
    };
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    return {
      webgpuAvailable: false,
      ortWebLoaded,
      optInRequired: true,
      recommendedExecutionProviders: ['wasm'],
      reason: `WebGPU adapter probe failed (${detail}); browser onnxruntime-web opt-in will use WASM fallback.`,
    };
  }
}

/**
 * Normalize a Desktop snake_case or camelCase ONNX manifest into canonical camelCase `OnnxModelEntry`.
 */
function normalizeDesktopManifest(raw: unknown): OnnxModelEntry {
  const m = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const rawSha = m['expectedSha256'] ?? m['expected_sha256'];
  const expectedSha256 = typeof rawSha === 'string' ? rawSha : null;
  const rawReqWeights = m['requiresUserWeights'] ?? m['requires_user_weights'];
  const rawSizeMb = m['sizeMb'] ?? m['size_mb'];
  const rawTasks = m['tasks'];
  const rawDatasets = m['trainingDatasets'] ?? m['training_datasets'];
  const rawTier = m['tier'];
  const rawRuntime = m['runtime'];
  const rawDecoderTask = m['decoderTask'] ?? m['decoder_task'];
  const rawExportRecipe = m['exportRecipe'] ?? m['export_recipe'];
  return {
    id: String(m['id'] ?? ''),
    name: String(m['name'] ?? ''),
    version: String(m['version'] ?? ''),
    license: String(m['license'] ?? ''),
    spdxId: String(m['spdxId'] ?? m['spdx_id'] ?? ''),
    commercialSafe: Boolean(m['commercialSafe'] ?? m['commercial_safe'] ?? false),
    expectedSha256,
    ...(rawReqWeights !== undefined ? { requiresUserWeights: Boolean(rawReqWeights) } : {}),
    sizeMb: typeof rawSizeMb === 'number' && Number.isFinite(rawSizeMb) ? rawSizeMb : 0,
    ...(rawTier === 'tier_a_tract' || rawTier === 'tier_b_gpu_ort' ? { tier: rawTier } : {}),
    ...(rawRuntime === 'tract_onnx_cpu' ||
    rawRuntime === 'webgpu_ort' ||
    rawRuntime === 'ort_dynamic_gpu'
      ? { runtime: rawRuntime as ModelRuntime }
      : {}),
    ...(typeof rawDecoderTask === 'string'
      ? { decoderTask: rawDecoderTask as ModelDecoderTask }
      : {}),
    ...(typeof rawExportRecipe === 'string' ? { exportRecipe: rawExportRecipe } : {}),
    tasks: Array.isArray(rawTasks) ? (rawTasks.map(String) as ModelTask[]) : [],
    trainingDatasets: Array.isArray(rawDatasets) ? rawDatasets.map(String) : [],
    citation: String(m['citation'] ?? ''),
    sourceUrl: String(m['sourceUrl'] ?? m['source_url'] ?? ''),
    ...(typeof m['notes'] === 'string' ? { notes: m['notes'] } : {}),
  };
}

function normalizeInstalledOnnxModelInfo(raw: unknown): InstalledOnnxModelInfo {
  const obj = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  return {
    id: String(obj['id'] ?? ''),
    manifest: normalizeDesktopManifest(obj['manifest']),
    onnx_path: String(obj['onnx_path'] ?? obj['onnxPath'] ?? ''),
    manifest_path: String(obj['manifest_path'] ?? obj['manifestPath'] ?? ''),
    byte_len: Number(obj['byte_len'] ?? obj['byteLen'] ?? 0),
    license_valid: Boolean(obj['license_valid'] ?? obj['licenseValid'] ?? false),
    ...(typeof obj['provenance_kind'] === 'string' ? { provenance_kind: obj['provenance_kind'] } : {}),
    ...(typeof obj['user_attested_manifest'] === 'boolean'
      ? { user_attested_manifest: obj['user_attested_manifest'] }
      : {}),
  };
}

function normalizeDesktopRuntimeStatus(raw: unknown): OnnxRuntimeStatus {
  const r = (raw && typeof raw === 'object' ? raw : {}) as Record<string, unknown>;
  const id = String(r['id'] ?? r['runtime_id'] ?? r['runtime'] ?? 'tract_onnx_cpu');
  const rawTier = r['tier'];
  const tier: ModelTier =
    rawTier === 'tier_b_gpu_ort' ||
    rawTier === 'tier_b_opt_in' ||
    id === 'webgpu_ort' ||
    id === 'ort_dynamic_gpu'
      ? 'tier_b_gpu_ort'
      : 'tier_a_tract';
  const available = Boolean(r['available'] ?? r['ready'] ?? false);
  const active = Boolean(r['active'] ?? r['enabled'] ?? (id === 'tract_onnx_cpu' && available));
  const rawProviders = r['execution_providers'];
  const joinedProviders =
    Array.isArray(rawProviders) && rawProviders.length > 0
      ? rawProviders.map(String).join(', ')
      : undefined;
  const accelerator = String(
    r['accelerator'] ?? r['provider'] ?? joinedProviders ?? (tier === 'tier_a_tract' ? 'cpu' : 'gpu'),
  );
  const rawDetails = r['details'] ?? r['notes'] ?? r['note'] ?? r['reason'];
  const rawShaVerified = r['sha256_verified'];
  const rawLibPath = r['library_path'];
  const rawLibSha = r['library_sha256'];
  const rawSupportedTasks = r['supported_tasks'];

  return {
    id,
    name: String(r['name'] ?? id),
    tier,
    available,
    active,
    optIn: Boolean(r['optIn'] ?? r['opt_in'] ?? tier === 'tier_b_gpu_ort'),
    accelerator,
    ...(typeof rawDetails === 'string' ? { details: rawDetails } : {}),
    ...(typeof rawShaVerified === 'boolean' || rawShaVerified === null
      ? { sha256_verified: rawShaVerified }
      : {}),
    ...(typeof rawLibPath === 'string' || rawLibPath === null ? { library_path: rawLibPath } : {}),
    ...(typeof rawLibSha === 'string' || rawLibSha === null ? { library_sha256: rawLibSha } : {}),
    ...(Array.isArray(rawSupportedTasks)
      ? { supported_tasks: rawSupportedTasks.map(String) }
      : {}),
  };
}

/**
 * Strictly enforce permissive SPDX licensing & non-commercial/copyleft dataset firewall.
 */
export function assertModelLicenseCleared(entry: OnnxModelEntry): void {
  const check = validateModelLicense(entry, { allowTemplateDigest: true });
  if (!check.valid) {
    throw new OnnxLicenseViolationError(entry.id, check.reasons);
  }
}

/**
 * Wrap an optionally loaded `onnxruntime-web` module into a `BrowserOnnxRuntimeAdapter`
 * that attempts WebGPU first and falls back cleanly to WASM.
 */
export function createOnnxRuntimeWebAdapter(
  ort: OnnxRuntimeWebModuleLike,
): BrowserOnnxRuntimeAdapter {
  return {
    async createSession(modelBytes, options) {
      const providers =
        options.executionProviders.length > 0 ? options.executionProviders : (['webgpu', 'wasm'] as const);
      let lastError: unknown;
      for (const ep of providers) {
        try {
          const session = await ort.InferenceSession.create(modelBytes, {
            executionProviders: [ep],
          });
          return { session, executionProvider: ep };
        } catch (err) {
          lastError = err;
        }
      }
      throw lastError instanceof Error
        ? lastError
        : new Error(`Failed to create onnxruntime-web session with providers [${providers.join(', ')}]`);
    },
    createTensor(data, dims) {
      return new ort.Tensor('float32', data, dims);
    },
  };
}

function detectTauriInvoker(): DesktopOnnxInvoker | undefined {
  const g = globalThis as unknown as {
    __TAURI__?: { core?: { invoke?: DesktopOnnxInvoker } };
    __TAURI_INTERNALS__?: { invoke?: DesktopOnnxInvoker };
  };
  const invoke = g.__TAURI__?.core?.invoke ?? g.__TAURI_INTERNALS__?.invoke;
  return typeof invoke === 'function' ? invoke : undefined;
}

function toFloat32Array(data: Float32Array | readonly number[]): Float32Array {
  return data instanceof Float32Array ? data : Float32Array.from(data);
}

function float32LittleEndianBytes(arr: Float32Array): Uint8Array {
  const out = new Uint8Array(arr.length * 4);
  const view = new DataView(out.buffer);
  for (let i = 0; i < arr.length; i += 1) {
    view.setFloat32(i * 4, arr[i]!, true);
  }
  return out;
}

interface DesktopSegmentationIpcResponse {
  readonly runtime: string;
  readonly task: OnnxSegmentationTask | string;
  readonly verified: {
    readonly model_id: string;
    readonly spdx_id: string;
    readonly sha256: string;
    readonly byte_len: number;
  };
  readonly width: number;
  readonly height: number;
  readonly object_count?: number;
  readonly objectCount?: number;
  readonly labels?: readonly number[];
  readonly stardist?: StarDist2DResult;
  readonly microsam?: MicroSamMaskResult;
  readonly instanseg?: InstanSeg2DResult;
  readonly spotiflow?: Spotiflow2DResult;
  readonly image_to_image?: ImageToImage2DResult;
  readonly imageToImage?: ImageToImage2DResult;
  readonly boundary_watershed?: BoundaryWatershed2DResult;
  readonly boundaryWatershed?: BoundaryWatershed2DResult;
  readonly spots?: readonly {
    readonly y: number;
    readonly x: number;
    readonly probability?: number;
    readonly prob?: number;
  }[];
  readonly restored_plane?: readonly number[] | Float32Array;
  readonly restoredPlane?: readonly number[] | Float32Array;
  readonly restored_snr_delta_db?: number;
  readonly restoredSnrDeltaDb?: number;
}

function extractTaskParamsForHash(input: OnnxSegmentationRunInput): unknown {
  switch (input.task) {
    case 'stardist_2d':
      return input.stardistParams ?? {};
    case 'instanseg_2d':
      return input.instansegParams ?? {};
    case 'spotiflow_2d':
      return input.spotiflowParams ?? {};
    case 'image_to_image_2d':
    case 'scratch_wound_2d':
    case 'virtual_stain_2d':
      return input.imageToImageParams ?? {};
    case 'boundary_watershed_2d':
    case 'gel_bands_2d':
      return input.boundaryWatershedParams ?? {};
    case 'microsam_mask':
    case 'microsam':
    case 'sam2_interactive_prompt':
      return input.microsamParams ?? {};
    case 'nuclei_25d_ortho_stitch':
    case 'nuclei_3d_boundary_offset':
    case 'spotiflow_3d':
    case 'image_to_image_3d':
    case 'trackastra_link':
      return {};
  }
}

function extractStarDistTensorsFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): { prob: Float32Array; dist: Float32Array; height: number; width: number; nRays: number } {
  if (outputs.length === 0) {
    throw new Error('StarDist 2D ONNX session produced 0 output tensors');
  }
  if (outputs.length === 1) {
    const out = outputs[0]!;
    if (out.dims.length === 4 && out.dims[0] === 1 && (out.dims[1] ?? 0) >= 4) {
      const nRays = out.dims[1]! - 1;
      const height = out.dims[2]!;
      const width = out.dims[3]!;
      const hw = height * width;
      const raw = toFloat32Array(out.data);
      return {
        prob: raw.subarray(0, hw),
        dist: raw.subarray(hw, hw * (1 + nRays)),
        height,
        width,
        nRays,
      };
    }
    throw new Error(`Unsupported single-output StarDist tensor dims [${out.dims.join(', ')}]`);
  }

  const probTensor = outputs[0]!;
  const distTensor = outputs[1]!;
  const pDims = probTensor.dims;
  let height: number;
  let width: number;
  if (pDims.length === 4 && pDims[0] === 1 && pDims[1] === 1) {
    height = pDims[2]!;
    width = pDims[3]!;
  } else if (pDims.length === 4 && pDims[0] === 1 && pDims[3] === 1) {
    height = pDims[1]!;
    width = pDims[2]!;
  } else if (pDims.length === 3 && pDims[0] === 1) {
    height = pDims[1]!;
    width = pDims[2]!;
  } else if (pDims.length === 2) {
    height = pDims[0]!;
    width = pDims[1]!;
  } else {
    throw new Error(`Unsupported StarDist prob tensor dims [${pDims.join(', ')}]`);
  }

  const dDims = distTensor.dims;
  const distRaw = toFloat32Array(distTensor.data);
  if (dDims.length === 4 && dDims[0] === 1 && dDims[2] === height && dDims[3] === width) {
    return {
      prob: toFloat32Array(probTensor.data),
      dist: distRaw,
      height,
      width,
      nRays: dDims[1]!,
    };
  }
  if (dDims.length === 4 && dDims[0] === 1 && dDims[1] === height && dDims[2] === width) {
    const nRays = dDims[3]!;
    const hw = height * width;
    const transposed = new Float32Array(nRays * hw);
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const spatial = y * width + x;
        const base = spatial * nRays;
        for (let r = 0; r < nRays; r += 1) {
          transposed[r * hw + spatial] = distRaw[base + r]!;
        }
      }
    }
    return {
      prob: toFloat32Array(probTensor.data),
      dist: transposed,
      height,
      width,
      nRays,
    };
  }
  throw new Error(`Unsupported StarDist dist tensor dims [${dDims.join(', ')}]`);
}

function extractMicroSamTensorFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): { logits: Float32Array; logitHeight: number; logitWidth: number; predictedIou?: number } {
  if (outputs.length === 0) {
    throw new Error('micro-SAM ONNX session produced 0 output tensors');
  }
  const maskOut = outputs[0]!;
  const iouData = outputs[1] ? toFloat32Array(outputs[1].data) : undefined;
  const dims = maskOut.dims;
  const raw = toFloat32Array(maskOut.data);

  if (dims.length === 4 && dims[0] === 1 && dims[1] === 1) {
    return {
      logits: raw,
      logitHeight: dims[2]!,
      logitWidth: dims[3]!,
      predictedIou: iouData?.[0],
    };
  }
  if (dims.length === 4 && dims[0] === 1 && (dims[1] ?? 0) >= 1) {
    const m = dims[1]!;
    const h = dims[2]!;
    const w = dims[3]!;
    let bestIdx = 0;
    if (iouData && iouData.length >= m) {
      let bestScore = -Infinity;
      for (let i = 0; i < m; i += 1) {
        if (iouData[i]! > bestScore) {
          bestScore = iouData[i]!;
          bestIdx = i;
        }
      }
    }
    const hw = h * w;
    return {
      logits: raw.subarray(bestIdx * hw, (bestIdx + 1) * hw),
      logitHeight: h,
      logitWidth: w,
      predictedIou: iouData?.[bestIdx],
    };
  }
  if (dims.length === 3 && dims[0] === 1) {
    return {
      logits: raw,
      logitHeight: dims[1]!,
      logitWidth: dims[2]!,
      predictedIou: iouData?.[0],
    };
  }
  if (dims.length === 2) {
    return {
      logits: raw,
      logitHeight: dims[0]!,
      logitWidth: dims[1]!,
      predictedIou: iouData?.[0],
    };
  }
  throw new Error(`Unsupported micro-SAM mask logit dims [${dims.join(', ')}]`);
}

function isTaskCompatibleWithDecoderTask(
  task: OnnxSegmentationTask,
  decoderTask: ModelDecoderTask | undefined,
): boolean {
  if (!decoderTask) return true;
  switch (decoderTask) {
    case 'stardist_2d':
      return task === 'stardist_2d' || task === 'nuclei_25d_ortho_stitch';
    case 'instanseg_2d':
      return task === 'instanseg_2d' || task === 'nuclei_25d_ortho_stitch';
    case 'spotiflow_2d':
      return task === 'spotiflow_2d';
    case 'image_to_image_2d':
      return (
        task === 'image_to_image_2d' ||
        task === 'scratch_wound_2d' ||
        task === 'virtual_stain_2d'
      );
    case 'boundary_watershed_2d':
      return (
        task === 'boundary_watershed_2d' ||
        task === 'gel_bands_2d' ||
        task === 'nuclei_25d_ortho_stitch'
      );
    case 'microsam_mask':
      return (
        task === 'microsam_mask' ||
        task === 'microsam' ||
        task === 'sam2_interactive_prompt'
      );
    case 'sam2_interactive_prompt':
      return (
        task === 'sam2_interactive_prompt' ||
        task === 'microsam_mask' ||
        task === 'microsam'
      );
    case 'gel_bands_2d':
      return task === 'gel_bands_2d' || task === 'boundary_watershed_2d';
    case 'scratch_wound_2d':
      return task === 'scratch_wound_2d' || task === 'image_to_image_2d';
    case 'virtual_stain_2d':
      return task === 'virtual_stain_2d' || task === 'image_to_image_2d';
    case 'nuclei_3d_boundary_offset':
      return task === 'nuclei_3d_boundary_offset';
    case 'nuclei_25d_ortho_stitch':
      return task === 'nuclei_25d_ortho_stitch';
    case 'spotiflow_3d':
      return task === 'spotiflow_3d';
    case 'image_to_image_3d':
      return task === 'image_to_image_3d';
    case 'volume_3d_ort':
      return (
        task === 'nuclei_3d_boundary_offset' ||
        task === 'nuclei_25d_ortho_stitch' ||
        task === 'spotiflow_3d' ||
        task === 'image_to_image_3d'
      );
    case 'trackastra_ort':
    case 'trackastra_link':
      return task === 'trackastra_link';
  }
}

function extractInstanSegTensorsFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): {
  seedMap: Float32Array;
  offsetY: Float32Array;
  offsetX: Float32Array;
  sigmaMap: Float32Array;
  height: number;
  width: number;
  cellHead?: {
    seedMap: Float32Array;
    offsetY: Float32Array;
    offsetX: Float32Array;
    sigmaMap: Float32Array;
  };
} {
  if (outputs.length === 0) {
    throw new Error('InstanSeg 2D ONNX session produced 0 output tensors');
  }
  if (outputs.length >= 4) {
    const t0 = outputs[0]!;
    const dims = t0.dims;
    const height = dims.length === 4 ? dims[2]! : dims.length === 3 ? dims[1]! : dims[0]!;
    const width = dims.length === 4 ? dims[3]! : dims.length === 3 ? dims[2]! : dims[1]!;
    return {
      seedMap: toFloat32Array(outputs[0]!.data),
      offsetY: toFloat32Array(outputs[1]!.data),
      offsetX: toFloat32Array(outputs[2]!.data),
      sigmaMap: toFloat32Array(outputs[3]!.data),
      height,
      width,
    };
  }
  const out = outputs[0]!;
  if (out.dims.length === 4 && out.dims[0] === 1 && (out.dims[1] === 4 || out.dims[1] === 8)) {
    const channels = out.dims[1]!;
    const height = out.dims[2]!;
    const width = out.dims[3]!;
    const hw = height * width;
    const raw = toFloat32Array(out.data);
    const cellHead =
      channels === 8
        ? {
            seedMap: raw.subarray(4 * hw, 5 * hw),
            offsetY: raw.subarray(5 * hw, 6 * hw),
            offsetX: raw.subarray(6 * hw, 7 * hw),
            sigmaMap: raw.subarray(7 * hw, 8 * hw),
          }
        : undefined;
    return {
      seedMap: raw.subarray(0, hw),
      offsetY: raw.subarray(hw, 2 * hw),
      offsetX: raw.subarray(2 * hw, 3 * hw),
      sigmaMap: raw.subarray(3 * hw, 4 * hw),
      height,
      width,
      ...(cellHead ? { cellHead } : {}),
    };
  }
  throw new Error(`Unsupported InstanSeg 2D output tensor dims [${out.dims.join(', ')}]`);
}

function extractSpotiflowTensorsFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): {
  probMap: Float32Array;
  flowS0: Float32Array;
  flowS1: Float32Array;
  flowS2: Float32Array;
  height: number;
  width: number;
} {
  if (outputs.length === 0) {
    throw new Error('Spotiflow 2D ONNX session produced 0 output tensors');
  }
  if (outputs.length >= 2) {
    const probTensor = outputs[0]!;
    const flowTensor = outputs[1]!;
    const pDims = probTensor.dims;
    const height = pDims.length === 4 ? pDims[2]! : pDims.length === 3 ? pDims[1]! : pDims[0]!;
    const width = pDims.length === 4 ? pDims[3]! : pDims.length === 3 ? pDims[2]! : pDims[1]!;
    const hw = height * width;
    const fRaw = toFloat32Array(flowTensor.data);
    if (fRaw.length < 3 * hw) {
      throw new Error(`Spotiflow flow tensor length (${fRaw.length}) smaller than 3*${hw}`);
    }
    return {
      probMap: toFloat32Array(probTensor.data).subarray(0, hw),
      flowS0: fRaw.subarray(0, hw),
      flowS1: fRaw.subarray(hw, 2 * hw),
      flowS2: fRaw.subarray(2 * hw, 3 * hw),
      height,
      width,
    };
  }
  const out = outputs[0]!;
  if (out.dims.length === 4 && out.dims[0] === 1 && out.dims[1] === 4) {
    const height = out.dims[2]!;
    const width = out.dims[3]!;
    const hw = height * width;
    const raw = toFloat32Array(out.data);
    return {
      probMap: raw.subarray(0, hw),
      flowS0: raw.subarray(hw, 2 * hw),
      flowS1: raw.subarray(2 * hw, 3 * hw),
      flowS2: raw.subarray(3 * hw, 4 * hw),
      height,
      width,
    };
  }
  throw new Error(`Unsupported Spotiflow 2D output tensor dims [${out.dims.join(', ')}]`);
}

function extractImageToImagePlaneFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): { plane: Float32Array; height: number; width: number } {
  if (outputs.length === 0) {
    throw new Error('Image-to-image 2D ONNX session produced 0 output tensors');
  }
  const out = outputs[0]!;
  const dims = out.dims;
  let height: number;
  let width: number;
  if (dims.length === 4 && dims[0] === 1 && dims[1] === 1) {
    height = dims[2]!;
    width = dims[3]!;
  } else if (dims.length === 3 && dims[0] === 1) {
    height = dims[1]!;
    width = dims[2]!;
  } else if (dims.length === 2) {
    height = dims[0]!;
    width = dims[1]!;
  } else {
    throw new Error(`Unsupported image-to-image 2D output tensor dims [${dims.join(', ')}]`);
  }
  const raw = toFloat32Array(out.data);
  return { plane: raw.subarray(0, height * width), height, width };
}

function extractBoundaryWatershedTensorsFromOutputs(
  outputs: readonly BrowserOnnxTensor[],
): { fgProb: Float32Array; boundaryProb: Float32Array; height: number; width: number } {
  if (outputs.length === 0) {
    throw new Error('Boundary-Watershed 2D ONNX session produced 0 output tensors');
  }
  if (outputs.length >= 2) {
    const fgTensor = outputs[0]!;
    const bdTensor = outputs[1]!;
    const dims = fgTensor.dims;
    const height = dims.length === 4 ? dims[2]! : dims.length === 3 ? dims[1]! : dims[0]!;
    const width = dims.length === 4 ? dims[3]! : dims.length === 3 ? dims[2]! : dims[1]!;
    const hw = height * width;
    return {
      fgProb: toFloat32Array(fgTensor.data).subarray(0, hw),
      boundaryProb: toFloat32Array(bdTensor.data).subarray(0, hw),
      height,
      width,
    };
  }
  const out = outputs[0]!;
  if (out.dims.length === 4 && out.dims[0] === 1 && (out.dims[1] === 2 || out.dims[1] === 3)) {
    const c = out.dims[1]!;
    const height = out.dims[2]!;
    const width = out.dims[3]!;
    const hw = height * width;
    const raw = toFloat32Array(out.data);
    if (c === 2) {
      return {
        fgProb: raw.subarray(0, hw),
        boundaryProb: raw.subarray(hw, 2 * hw),
        height,
        width,
      };
    }
    // 3-channel [background, foreground, boundary]
    return {
      fgProb: raw.subarray(hw, 2 * hw),
      boundaryProb: raw.subarray(2 * hw, 3 * hw),
      height,
      width,
    };
  }
  throw new Error(`Unsupported Boundary-Watershed 2D output tensor dims [${out.dims.join(', ')}]`);
}

/**
 * Unified local ONNX model runner with license firewall, SHA-256 verification,
 * desktop Tauri IPC / browser `onnxruntime-web` dispatch, runtime discovery, and provenance tracking.
 */
export class OnnxModelRunner {
  private readonly backend: OnnxExecutionBackend;
  private readonly desktopInvoker?: DesktopOnnxInvoker;
  private readonly browserRuntime?: BrowserOnnxRuntimeAdapter;
  private readonly browserExecutionProviders: readonly ('webgpu' | 'wasm')[];
  private readonly wasmPostProcessor?: WasmOnnxPostProcessor;
  private readonly now: () => Date;

  constructor(config: OnnxRunnerConfig = {}) {
    this.backend = config.backend ?? 'auto';
    this.desktopInvoker = config.desktopInvoker;
    this.browserRuntime = config.browserRuntime;
    this.browserExecutionProviders = config.browserExecutionProviders ?? ['webgpu', 'wasm'];
    this.wasmPostProcessor = config.wasmPostProcessor;
    this.now = config.now ?? (() => new Date());
  }

  private getDesktopInvoker(): DesktopOnnxInvoker {
    const invoker = this.desktopInvoker ?? detectTauriInvoker();
    if (!invoker) {
      throw new Error(
        'Desktop Tauri IPC invoker is unavailable; provide desktopInvoker or run inside Pixelogy Desktop',
      );
    }
    return invoker;
  }

  /**
   * List available ONNX runtimes via Desktop IPC (`list_onnx_runtimes`), or fall back
   * cleanly in browser/headless environments reporting WebGPU availability and `webgpu_ort` opt-in status.
   */
  async listRuntimes(probeOptions?: WebGpuOrtProbeOptions): Promise<OnnxRuntimesReport> {
    const resolvedInvoker = this.desktopInvoker ?? detectTauriInvoker();
    const useDesktop =
      this.backend === 'desktop' || (this.backend === 'auto' && Boolean(resolvedInvoker));

    if (useDesktop) {
      const invoke = this.getDesktopInvoker();
      const raw = await invoke('list_onnx_runtimes', {});
      const rawList = Array.isArray(raw)
        ? raw
        : raw && typeof raw === 'object' && Array.isArray((raw as Record<string, unknown>)['runtimes'])
          ? ((raw as Record<string, unknown>)['runtimes'] as unknown[])
          : [];
      const runtimes = rawList.map(normalizeDesktopRuntimeStatus);
      const rawObj = (raw && typeof raw === 'object' && !Array.isArray(raw)
        ? raw
        : {}) as Record<string, unknown>;
      const defaultTierARuntime =
        typeof rawObj['defaultTierARuntime'] === 'string'
          ? rawObj['defaultTierARuntime']
          : typeof rawObj['default_tier_a_runtime'] === 'string'
            ? rawObj['default_tier_a_runtime']
            : 'tract_onnx_cpu';
      return {
        source: 'desktop',
        defaultTierARuntime,
        runtimes,
      };
    }

    const webgpuProbe = await probeWebGpuOrtSupport({
      ...probeOptions,
      hasBrowserAdapter: probeOptions?.hasBrowserAdapter ?? Boolean(this.browserRuntime),
    });

    const runtimes: OnnxRuntimeStatus[] = [
      {
        id: 'tract_onnx_cpu',
        name: 'Built-in pure-Rust tract-onnx (CPU)',
        tier: 'tier_a_tract',
        available: false,
        active: false,
        optIn: false,
        accelerator: 'cpu-desktop-only',
        details: 'Available natively in Pixelogy Desktop and pixelogy-hpc.',
      },
      {
        id: 'webgpu_ort',
        name: 'Opt-in Browser ONNX Runtime Web (WebGPU/WASM)',
        tier: 'tier_b_gpu_ort',
        available: webgpuProbe.webgpuAvailable || webgpuProbe.ortWebLoaded,
        active: Boolean(this.browserRuntime),
        optIn: true,
        accelerator: webgpuProbe.webgpuAvailable ? 'webgpu' : 'wasm-fallback',
        details: webgpuProbe.reason,
      },
      {
        id: 'ort_dynamic_gpu',
        name: 'Opt-in Native Dynamic ONNX Runtime GPU',
        tier: 'tier_b_gpu_ort',
        available: false,
        active: false,
        optIn: true,
        accelerator: 'native-gpu-desktop-only',
        details: 'Desktop-only optional dynamic GPU backend (CUDA/CoreML/DirectML) with zero installer bloat.',
      },
    ];

    return {
      source: 'browser',
      defaultTierARuntime: 'tract_onnx_cpu',
      runtimes,
      webgpuProbe,
    };
  }

  /** List locally installed ONNX models in `~/.pixelogy/models/` (Desktop IPC). */
  async listInstalledModels(): Promise<InstalledOnnxModelInfo[]> {
    const invoke = this.getDesktopInvoker();
    const res = await invoke('list_installed_onnx_models', {});
    return Array.isArray(res) ? res.map(normalizeInstalledOnnxModelInfo) : [];
  }

  /**
   * Validate license policy and install a local ONNX model file into `~/.pixelogy/models/`
   * via Desktop IPC (where Rust enforces constant-time SHA-256 before atomic copy).
   */
  async installModelFromFile(
    sourcePath: string,
    manifest: OnnxModelEntry,
  ): Promise<InstalledOnnxModelInfo> {
    assertModelLicenseCleared(manifest);
    if (manifest.expectedSha256 === null) {
      throw new OnnxIntegrityError(manifest.id, '<missing-user-sha256>', '');
    }
    const normalizedPin = manifest.expectedSha256.trim().toLowerCase();
    if (!SHA256_HEX_RE.test(normalizedPin) || isSyntheticPlaceholderSha256(normalizedPin)) {
      throw new OnnxIntegrityError(manifest.id, normalizedPin, '');
    }
    const invoke = this.getDesktopInvoker();
    const res = await invoke('install_onnx_model_from_file', {
      sourcePath,
      source_path: sourcePath,
      manifest: {
        ...manifest,
        expectedSha256: normalizedPin,
      },
    });
    return normalizeInstalledOnnxModelInfo(res);
  }

  /** Remove an installed ONNX model from `~/.pixelogy/models/` (Desktop IPC). */
  async removeModel(modelId: string): Promise<boolean> {
    const invoke = this.getDesktopInvoker();
    const res = await invoke('remove_onnx_model', {
      modelId,
      model_id: modelId,
    });
    return Boolean(res);
  }

  /**
   * Execute license-cleared, SHA-256-verified ONNX inference across all 5 Tier A tasks
   * (`stardist_2d`, `instanseg_2d`, `spotiflow_2d`, `image_to_image_2d`, `boundary_watershed_2d`)
   * plus `microsam_mask` / `microsam` on either Desktop (`tract-onnx`) or Browser (`onnxruntime-web`).
   */
  async runSegmentation(input: OnnxSegmentationRunInput): Promise<OnnxSegmentationOutput> {
    const manifest =
      input.manifest ?? (input.modelId ? findCatalogModel(input.modelId) : undefined);
    if (!manifest) {
      throw new Error(
        `Unknown ONNX model '${input.modelId ?? '<unspecified>'}': supply a catalog modelId or explicit manifest`,
      );
    }

    // 1. Mandatory permissive SPDX & dataset firewall BEFORE any I/O or execution.
    assertModelLicenseCleared(manifest);

    // 1b. Validate backend & task compatibility against manifest tier/decoderTask BEFORE execution.
    const resolvedInvoker = this.desktopInvoker ?? detectTauriInvoker();
    const useDesktop =
      this.backend === 'desktop' ||
      (this.backend === 'auto' && Boolean(resolvedInvoker) && !input.modelBytes);

    const isTierBOrUnsupportedDesktopTemplate =
      manifest.tier === 'tier_b_gpu_ort' ||
      manifest.decoderTask === 'volume_3d_ort' ||
      manifest.decoderTask === 'trackastra_ort';

    if (useDesktop && isTierBOrUnsupportedDesktopTemplate) {
      throw new Error(
        `ONNX model '${manifest.id}' (tier=${manifest.tier ?? 'unknown'}, decoderTask=${manifest.decoderTask ?? 'unknown'}) cannot execute on desktop-tract-onnx CPU runtime. Tier B / 3D / Trackastra templates target browser onnxruntime-web today; native Desktop/HPC GPU execution is planned (Desktop currently stages and SHA-256-verifies optional libonnxruntime libraries).`,
      );
    }

    if (!isTaskCompatibleWithDecoderTask(input.task, manifest.decoderTask)) {
      const requestedIdNote =
        input.modelId && input.modelId !== manifest.id
          ? ` (resolved from legacy alias '${input.modelId}')`
          : '';
      throw new Error(
        `Incompatible ONNX task '${input.task}' for model '${manifest.id}'${requestedIdNote}: manifest declares decoderTask '${manifest.decoderTask}'. Use task '${manifest.decoderTask}' or select a matching model.`,
      );
    }

    // Validate NCHW shape matches input buffer length.
    const [n, c, h, w] = input.shape;
    const expectedLen = n * c * h * w;
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || input.inputNchw.length !== expectedLen) {
      throw new Error(
        `ONNX inputNchw length (${input.inputNchw.length}) does not match NCHW shape [${input.shape.join(', ')}]`,
      );
    }

    const inputSha256 = sha256Hex(float32LittleEndianBytes(input.inputNchw));
    const paramsObj = extractTaskParamsForHash(input);
    const paramsSha256 = sha256Hex(
      canonicalJson({ task: input.task, shape: input.shape, params: paramsObj }),
    );

    const pinnedSha256 =
      manifest.expectedSha256 !== null ? manifest.expectedSha256.trim().toLowerCase() : null;
    if (
      pinnedSha256 !== null &&
      (!SHA256_HEX_RE.test(pinnedSha256) || isSyntheticPlaceholderSha256(pinnedSha256))
    ) {
      throw new OnnxIntegrityError(manifest.id, pinnedSha256, '');
    }

    if (useDesktop) {
      const invoke = this.getDesktopInvoker();
      const raw = (await invoke('run_onnx_segmentation', {
        request: {
          model_id: manifest.id,
          task: input.task,
          input_nchw: Array.from(input.inputNchw),
          shape: [...input.shape],
          ...(pinnedSha256 !== null ? { expected_sha256: pinnedSha256 } : {}),
          target_height: input.targetHeight ?? null,
          target_width: input.targetWidth ?? null,
          stardist_params: input.stardistParams ?? null,
          microsam_params: input.microsamParams ?? null,
          ...(input.instansegParams ? { instanseg_params: input.instansegParams } : {}),
          ...(input.spotiflowParams ? { spotiflow_params: input.spotiflowParams } : {}),
          ...(input.imageToImageParams ? { image_to_image_params: input.imageToImageParams } : {}),
          ...(input.boundaryWatershedParams
            ? { boundary_watershed_params: input.boundaryWatershedParams }
            : {}),
        },
      })) as DesktopSegmentationIpcResponse;

      const verifiedSha256 = (raw.verified?.sha256 ?? '').trim().toLowerCase();
      if (!SHA256_HEX_RE.test(verifiedSha256) || isSyntheticPlaceholderSha256(verifiedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256 ?? '<valid-sha256>', verifiedSha256);
      }
      if (pinnedSha256 !== null && !constantTimeHexEqual(verifiedSha256, pinnedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256, verifiedSha256);
      }

      const resolvedTask: OnnxSegmentationTask = VALID_ONNX_TASKS.has(String(raw.task))
        ? (raw.task as OnnxSegmentationTask)
        : input.task;

      const rawSpots = raw.spots ?? raw.spotiflow?.spots;
      const spots = Array.isArray(rawSpots)
        ? rawSpots.map((s) => ({
            y: Number(s.y),
            x: Number(s.x),
            probability: Number(
              (s as { probability?: number; prob?: number }).probability ??
                (s as { prob?: number }).prob ??
                0,
            ),
          }))
        : undefined;

      const imageToImage = raw.imageToImage ?? raw.image_to_image;
      const boundaryWatershed = raw.boundaryWatershed ?? raw.boundary_watershed;
      const rawRestored =
        raw.restoredPlane ?? raw.restored_plane ?? imageToImage?.restored_plane;
      const restoredPlane =
        rawRestored !== undefined ? toFloat32Array(rawRestored) : undefined;
      const rawSnrDelta =
        raw.restoredSnrDeltaDb ?? raw.restored_snr_delta_db ?? imageToImage?.snr_delta_db;
      const restoredSnrDeltaDb =
        typeof rawSnrDelta === 'number' && Number.isFinite(rawSnrDelta) ? rawSnrDelta : undefined;

      const objectCount = Number(
        raw.object_count ?? raw.objectCount ?? (spots ? spots.length : 0),
      );

      return {
        task: resolvedTask,
        width: raw.width,
        height: raw.height,
        objectCount,
        labels: Uint32Array.from(raw.labels ?? []),
        ...(raw.stardist ? { stardist: raw.stardist } : {}),
        ...(raw.microsam ? { microsam: raw.microsam } : {}),
        ...(raw.instanseg ? { instanseg: raw.instanseg } : {}),
        ...(raw.spotiflow ? { spotiflow: raw.spotiflow } : {}),
        ...(imageToImage ? { imageToImage } : {}),
        ...(boundaryWatershed ? { boundaryWatershed } : {}),
        ...(spots !== undefined ? { spots } : {}),
        ...(restoredPlane !== undefined ? { restoredPlane } : {}),
        ...(restoredSnrDeltaDb !== undefined ? { restoredSnrDeltaDb } : {}),
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: raw.verified.spdx_id,
          modelSha256: verifiedSha256,
          inputSha256,
          paramsSha256,
          backend: 'desktop-tract-onnx',
          executionProvider: raw.runtime || 'tract-onnx',
          executedAtIso: this.now().toISOString(),
        },
      };
    }

    // Browser `onnxruntime-web` WebGPU/WASM session dispatch
    if (!this.browserRuntime) {
      throw new Error(
        'Browser ONNX execution requires a browserRuntime adapter (e.g. createOnnxRuntimeWebAdapter(ort))',
      );
    }
    if (!input.modelBytes || input.modelBytes.byteLength === 0) {
      throw new Error('Browser ONNX execution requires non-empty modelBytes for SHA-256 verification');
    }
    if (!this.wasmPostProcessor) {
      throw new Error(
        'Browser ONNX execution requires wasmPostProcessor (pixelogy-wasm v2_onnx exports)',
      );
    }
    if (pinnedSha256 === null) {
      throw new OnnxIntegrityError(manifest.id, '<missing-user-sha256>', '');
    }

    // 2. Mandatory constant-time SHA-256 verification BEFORE loading ONNX session.
    const hashCheck = await verifyModelBytesSha256(input.modelBytes, pinnedSha256);
    if (!hashCheck.valid) {
      throw new OnnxIntegrityError(manifest.id, hashCheck.expectedSha256, hashCheck.actualSha256);
    }

    if (this.wasmPostProcessor.verify_onnx_model_manifest_and_bytes_json) {
      this.wasmPostProcessor.verify_onnx_model_manifest_and_bytes_json(
        JSON.stringify(manifest),
        input.modelBytes,
      );
    }

    const { session, executionProvider } = await this.browserRuntime.createSession(
      input.modelBytes,
      { executionProviders: this.browserExecutionProviders },
    );

    try {
      const inputName = session.inputNames[0] ?? 'input';
      const inputTensor: BrowserOnnxTensor = this.browserRuntime.createTensor
        ? this.browserRuntime.createTensor(input.inputNchw, input.shape)
        : { data: input.inputNchw, dims: input.shape };

      const outputMap = await session.run({ [inputName]: inputTensor });
      const orderedOutputs: BrowserOnnxTensor[] =
        session.outputNames.length > 0
          ? session.outputNames.map((name) => {
              const t = outputMap[name];
              if (!t) {
                throw new Error(`ONNX session missing declared output tensor '${name}'`);
              }
              return t;
            })
          : Object.values(outputMap);

      const provenance: OnnxProvenanceRecord = {
        modelId: manifest.id,
        modelVersion: manifest.version,
        spdxId: manifest.spdxId,
        modelSha256: hashCheck.actualSha256,
        inputSha256,
        paramsSha256,
        backend: 'browser-onnxruntime-web',
        executionProvider,
        executedAtIso: this.now().toISOString(),
      };

      if (input.task === 'stardist_2d') {
        const { prob, dist, height, width, nRays } = extractStarDistTensorsFromOutputs(orderedOutputs);
        const decodedJson = this.wasmPostProcessor.decode_stardist_2d_json(
          prob,
          dist,
          height,
          width,
          nRays,
          input.stardistParams ? JSON.stringify(input.stardistParams) : undefined,
        );
        const stardist = JSON.parse(decodedJson) as StarDist2DResult;
        return {
          task: 'stardist_2d',
          width: stardist.width,
          height: stardist.height,
          objectCount: stardist.object_count,
          labels: Uint32Array.from(stardist.labels),
          stardist,
          provenance,
        };
      }

      if (input.task === 'microsam' || input.task === 'microsam_mask') {
        const { logits, logitHeight, logitWidth, predictedIou } =
          extractMicroSamTensorFromOutputs(orderedOutputs);
        const targetHeight = input.targetHeight ?? h;
        const targetWidth = input.targetWidth ?? w;
        const decodedJson = this.wasmPostProcessor.decode_microsam_mask_json(
          logits,
          logitHeight,
          logitWidth,
          targetHeight,
          targetWidth,
          predictedIou,
          input.microsamParams ? JSON.stringify(input.microsamParams) : undefined,
        );
        const microsam = JSON.parse(decodedJson) as MicroSamMaskResult;
        return {
          task: input.task,
          width: microsam.width,
          height: microsam.height,
          objectCount: microsam.object_count,
          labels: Uint32Array.from(microsam.labels),
          microsam,
          provenance,
        };
      }

      if (input.task === 'instanseg_2d') {
        if (typeof this.wasmPostProcessor.decode_instanseg_2d_wasm !== 'function') {
          throw new Error(
            'Browser InstanSeg 2D execution requires wasmPostProcessor.decode_instanseg_2d_wasm',
          );
        }
        const { seedMap, offsetY, offsetX, sigmaMap, height, width, cellHead } =
          extractInstanSegTensorsFromOutputs(orderedOutputs);
        const paramsJson = input.instansegParams ? JSON.stringify(input.instansegParams) : '';
        const decodedJson = this.wasmPostProcessor.decode_instanseg_2d_wasm(
          seedMap,
          offsetY,
          offsetX,
          sigmaMap,
          height,
          width,
          paramsJson,
        );
        const primary = JSON.parse(decodedJson) as InstanSeg2DResult;
        let instanseg: InstanSeg2DResult = primary;
        if (cellHead) {
          const cellJson = this.wasmPostProcessor.decode_instanseg_2d_wasm(
            cellHead.seedMap,
            cellHead.offsetY,
            cellHead.offsetX,
            cellHead.sigmaMap,
            height,
            width,
            paramsJson,
          );
          const cellRes = JSON.parse(cellJson) as InstanSeg2DResult;
          instanseg = {
            ...primary,
            cell_labels: cellRes.labels,
            cell_object_count: cellRes.object_count,
          };
        }
        return {
          task: 'instanseg_2d',
          width: instanseg.width,
          height: instanseg.height,
          objectCount: instanseg.object_count,
          labels: Uint32Array.from(instanseg.labels),
          instanseg,
          provenance,
        };
      }

      if (input.task === 'spotiflow_2d') {
        if (typeof this.wasmPostProcessor.decode_spotiflow_2d_wasm !== 'function') {
          throw new Error(
            'Browser Spotiflow 2D execution requires wasmPostProcessor.decode_spotiflow_2d_wasm',
          );
        }
        const { probMap, flowS0, flowS1, flowS2, height, width } =
          extractSpotiflowTensorsFromOutputs(orderedOutputs);
        const probThresh = input.spotiflowParams?.prob_thresh ?? 0.5;
        const minDist = input.spotiflowParams?.min_distance_px ?? 2;
        const decodedJson = this.wasmPostProcessor.decode_spotiflow_2d_wasm(
          probMap,
          flowS0,
          flowS1,
          flowS2,
          height,
          width,
          probThresh,
          minDist,
        );
        const spotiflow = JSON.parse(decodedJson) as Spotiflow2DResult;
        const maxSpots = input.spotiflowParams?.max_spots;
        const spots = (
          maxSpots !== undefined && maxSpots > 0
            ? spotiflow.spots.slice(0, maxSpots)
            : spotiflow.spots
        ).map((s) => ({
          y: Number(s.y),
          x: Number(s.x),
          probability: Number(s.probability),
        }));
        const boundedSpotiflow: Spotiflow2DResult = {
          ...spotiflow,
          spots,
          spot_count: spots.length,
        };
        return {
          task: 'spotiflow_2d',
          width: boundedSpotiflow.width,
          height: boundedSpotiflow.height,
          objectCount: boundedSpotiflow.spot_count,
          labels: Uint32Array.from(boundedSpotiflow.labels ?? []),
          spotiflow: boundedSpotiflow,
          spots,
          provenance,
        };
      }

      if (
        input.task === 'image_to_image_2d' ||
        input.task === 'scratch_wound_2d' ||
        input.task === 'virtual_stain_2d'
      ) {
        const { plane, height, width } = extractImageToImagePlaneFromOutputs(orderedOutputs);
        let restoredPlane: Float32Array;
        if (typeof this.wasmPostProcessor.blend_image_to_image_tiles_wasm === 'function') {
          const singleTile = [
            {
              tile: {
                tile_index: 0,
                row: 0,
                col: 0,
                y0: 0,
                x0: 0,
                height,
                width,
                core_y0: 0,
                core_x0: 0,
                core_y1: height,
                core_x1: width,
              },
              plane: Array.from(plane),
            },
          ];
          restoredPlane = this.wasmPostProcessor.blend_image_to_image_tiles_wasm(
            JSON.stringify(singleTile),
            height,
            width,
          );
        } else {
          restoredPlane = new Float32Array(plane);
        }
        const clipMin = input.imageToImageParams?.clip_min;
        const clipMax = input.imageToImageParams?.clip_max;
        if (clipMin !== undefined || clipMax !== undefined) {
          const out = new Float32Array(restoredPlane.length);
          for (let i = 0; i < restoredPlane.length; i += 1) {
            let v = restoredPlane[i]!;
            if (clipMin !== undefined && v < clipMin) v = clipMin;
            if (clipMax !== undefined && v > clipMax) v = clipMax;
            out[i] = v;
          }
          restoredPlane = out;
        }
        const imageToImage: ImageToImage2DResult = {
          width,
          height,
          restored_plane: Array.from(restoredPlane),
        };
        return {
          task: input.task,
          width,
          height,
          objectCount: 0,
          labels: new Uint32Array(0),
          imageToImage,
          restoredPlane,
          provenance,
        };
      }

      if (input.task === 'boundary_watershed_2d' || input.task === 'gel_bands_2d') {
        if (typeof this.wasmPostProcessor.decode_boundary_watershed_2d_wasm !== 'function') {
          throw new Error(
            'Browser Boundary-Watershed 2D execution requires wasmPostProcessor.decode_boundary_watershed_2d_wasm',
          );
        }
        const { fgProb, boundaryProb, height, width } =
          extractBoundaryWatershedTensorsFromOutputs(orderedOutputs);
        const fgThresh = input.boundaryWatershedParams?.fg_thresh ?? 0.5;
        const minAreaPx = input.boundaryWatershedParams?.min_area_px ?? 4;
        const decodedJson = this.wasmPostProcessor.decode_boundary_watershed_2d_wasm(
          fgProb,
          boundaryProb,
          height,
          width,
          fgThresh,
          minAreaPx,
        );
        const boundaryWatershed = JSON.parse(decodedJson) as BoundaryWatershed2DResult;
        return {
          task: input.task,
          width: boundaryWatershed.width,
          height: boundaryWatershed.height,
          objectCount: boundaryWatershed.object_count,
          labels: Uint32Array.from(boundaryWatershed.labels),
          boundaryWatershed,
          provenance,
        };
      }

      throw new Error(`Unsupported ONNX task '${String(input.task)}' in browser runner`);
    } finally {
      if (typeof session.release === 'function') {
        await session.release();
      }
    }
  }

  /**
   * Execute 3D volumetric ONNX inference (`nuclei_3d_boundary_offset`, `nuclei_25d_ortho_stitch`,
   * `spotiflow_3d`, or `image_to_image_3d`) via Desktop Tauri IPC (`run_onnx_volume_3d`) or
   * browser `onnxruntime-web` (WebGPU/WASM) + WASM 3D decoders.
   */
  async runVolume3d(input: OnnxVolume3dRunInput): Promise<OnnxVolume3dRunResult> {
    const manifest =
      input.manifest ?? (input.modelId ? findCatalogModel(input.modelId) : undefined);
    if (!manifest) {
      throw new Error(
        `Unknown ONNX model '${input.modelId ?? '<unspecified>'}': supply a catalog modelId or explicit manifest`,
      );
    }

    assertModelLicenseCleared(manifest);

    if (!isTaskCompatibleWithDecoderTask(input.task, manifest.decoderTask)) {
      throw new Error(
        `Incompatible 3D ONNX task '${input.task}' for model '${manifest.id}': manifest declares decoderTask '${manifest.decoderTask}'.`,
      );
    }

    const [n, c, d, h, w] = input.shape;
    const expectedLen = n * c * d * h * w;
    if (
      n <= 0 ||
      c <= 0 ||
      d <= 0 ||
      h <= 0 ||
      w <= 0 ||
      input.inputNcdhw.length !== expectedLen
    ) {
      throw new Error(
        `ONNX inputNcdhw length (${input.inputNcdhw.length}) does not match NCDHW shape [${input.shape.join(', ')}]`,
      );
    }

    const voxelSizeUm: readonly [number, number, number] = input.voxelSizeUm ?? [1, 1, 1];
    const inputSha256 = sha256Hex(float32LittleEndianBytes(input.inputNcdhw));
    const paramsSha256 = sha256Hex(
      canonicalJson({
        task: input.task,
        shape: input.shape,
        voxelSizeUm,
        nuclei3dParams: input.nuclei3dParams ?? {},
        orthoStitchParams: input.orthoStitchParams ?? {},
        spotiflow3dParams: input.spotiflow3dParams ?? {},
        imageToImageParams: input.imageToImageParams ?? {},
      }),
    );

    const pinnedSha256 =
      manifest.expectedSha256 !== null ? manifest.expectedSha256.trim().toLowerCase() : null;
    if (
      pinnedSha256 !== null &&
      (!SHA256_HEX_RE.test(pinnedSha256) || isSyntheticPlaceholderSha256(pinnedSha256))
    ) {
      throw new OnnxIntegrityError(manifest.id, pinnedSha256, '');
    }

    const resolvedInvoker = this.desktopInvoker ?? detectTauriInvoker();
    const useDesktop =
      this.backend === 'desktop' ||
      (this.backend === 'auto' && Boolean(resolvedInvoker) && !input.modelBytes);

    if (useDesktop) {
      const invoke = this.getDesktopInvoker();
      const raw = (await invoke('run_onnx_volume_3d', {
        request: {
          model_id: manifest.id,
          task: input.task,
          input_ncdhw: Array.from(input.inputNcdhw),
          shape: [...input.shape],
          voxel_size_um: [...voxelSizeUm],
          ...(pinnedSha256 !== null ? { expected_sha256: pinnedSha256 } : {}),
          ...(input.tileZyx ? { tile_zyx: [...input.tileZyx] } : {}),
          ...(input.overlapZyx ? { overlap_zyx: [...input.overlapZyx] } : {}),
          ...(input.nuclei3dParams ? { nuclei_3d_params: input.nuclei3dParams } : {}),
          ...(input.orthoStitchParams ? { ortho_stitch_params: input.orthoStitchParams } : {}),
          ...(input.spotiflow3dParams ? { spotiflow_3d_params: input.spotiflow3dParams } : {}),
          ...(input.imageToImageParams ? { image_to_image_params: input.imageToImageParams } : {}),
        },
      })) as Record<string, unknown>;

      const verified = (raw['verified'] ?? {}) as Record<string, unknown>;
      const verifiedSha256 = String(verified['sha256'] ?? '').trim().toLowerCase();
      if (!SHA256_HEX_RE.test(verifiedSha256) || isSyntheticPlaceholderSha256(verifiedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256 ?? '<valid-sha256>', verifiedSha256);
      }
      if (pinnedSha256 !== null && !constantTimeHexEqual(verifiedSha256, pinnedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256, verifiedSha256);
      }

      const rawLabels = (raw['labels'] ?? []) as readonly number[];
      const rawSpots = (raw['spots3d'] ?? raw['spots_3d'] ?? (raw['spotiflow3d'] as Spotiflow3dResult | undefined)?.spots) as
        | readonly SpotiflowSpot3d[]
        | undefined;
      const rawRestored = (raw['restoredVolume'] ?? raw['restored_volume']) as
        | Float32Array
        | readonly number[]
        | undefined;

      return {
        task: input.task,
        depth: Number(raw['depth'] ?? d),
        height: Number(raw['height'] ?? h),
        width: Number(raw['width'] ?? w),
        voxelSizeUm,
        objectCount: Number(raw['object_count'] ?? raw['objectCount'] ?? rawSpots?.length ?? 0),
        labels: Uint32Array.from(rawLabels),
        ...(rawSpots ? { spots3d: rawSpots } : {}),
        ...(rawRestored !== undefined ? { restoredVolume: toFloat32Array(rawRestored) } : {}),
        ...(raw['nuclei3d'] ? { nuclei3d: raw['nuclei3d'] as Nuclei3dResult } : {}),
        ...(raw['orthoStitch'] || raw['ortho_stitch']
          ? { orthoStitch: (raw['orthoStitch'] ?? raw['ortho_stitch']) as OrthoStitchResult }
          : {}),
        ...(raw['spotiflow3d'] || raw['spotiflow_3d']
          ? { spotiflow3d: (raw['spotiflow3d'] ?? raw['spotiflow_3d']) as Spotiflow3dResult }
          : {}),
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: String(verified['spdx_id'] ?? manifest.spdxId),
          modelSha256: verifiedSha256,
          inputSha256,
          paramsSha256,
          backend: 'desktop-tract-onnx',
          executionProvider: String(raw['runtime'] ?? 'ort-dynamic-gpu'),
          executedAtIso: this.now().toISOString(),
        },
      };
    }

    // Browser `onnxruntime-web` WebGPU/WASM 3D execution
    if (!this.browserRuntime) {
      throw new Error(
        'Browser 3D ONNX execution requires a browserRuntime adapter (e.g. createOnnxRuntimeWebAdapter(ort))',
      );
    }
    if (!input.modelBytes || input.modelBytes.byteLength === 0) {
      throw new Error('Browser 3D ONNX execution requires non-empty modelBytes for SHA-256 verification');
    }
    if (!this.wasmPostProcessor) {
      throw new Error('Browser 3D ONNX execution requires wasmPostProcessor (pixelogy-wasm v2_onnx exports)');
    }
    if (pinnedSha256 === null) {
      throw new OnnxIntegrityError(manifest.id, '<missing-user-sha256>', '');
    }

    const hashCheck = await verifyModelBytesSha256(input.modelBytes, pinnedSha256);
    if (!hashCheck.valid) {
      throw new OnnxIntegrityError(manifest.id, hashCheck.expectedSha256, hashCheck.actualSha256);
    }

    const { session, executionProvider } = await this.browserRuntime.createSession(
      input.modelBytes,
      { executionProviders: this.browserExecutionProviders },
    );

    const provenance: OnnxProvenanceRecord = {
      modelId: manifest.id,
      modelVersion: manifest.version,
      spdxId: manifest.spdxId,
      modelSha256: hashCheck.actualSha256,
      inputSha256,
      paramsSha256,
      backend: 'browser-onnxruntime-web',
      executionProvider,
      executedAtIso: this.now().toISOString(),
    };

    try {
      const inputName = session.inputNames[0] ?? 'input';
      const inputTensor: BrowserOnnxTensor = this.browserRuntime.createTensor
        ? this.browserRuntime.createTensor(input.inputNcdhw, input.shape)
        : { data: input.inputNcdhw, dims: input.shape };

      const outputMap = await session.run({ [inputName]: inputTensor });
      const orderedOutputs: BrowserOnnxTensor[] =
        session.outputNames.length > 0
          ? session.outputNames.map((name) => {
              const t = outputMap[name];
              if (!t) {
                throw new Error(`ONNX 3D session missing declared output tensor '${name}'`);
              }
              return t;
            })
          : Object.values(outputMap);

      if (orderedOutputs.length === 0) {
        throw new Error('ONNX 3D session produced 0 output tensors');
      }

      if (input.task === 'nuclei_3d_boundary_offset') {
        if (typeof this.wasmPostProcessor.decode_nuclei_3d_boundary_offset_json !== 'function') {
          throw new Error(
            'Browser nuclei_3d_boundary_offset requires wasmPostProcessor.decode_nuclei_3d_boundary_offset_json',
          );
        }
        const out = orderedOutputs[0]!;
        const outChannels = out.dims.length === 5 ? out.dims[1]! : 5;
        const outD = out.dims.length === 5 ? out.dims[2]! : d;
        const outH = out.dims.length === 5 ? out.dims[3]! : h;
        const outW = out.dims.length === 5 ? out.dims[4]! : w;
        const decodedJson = this.wasmPostProcessor.decode_nuclei_3d_boundary_offset_json(
          toFloat32Array(out.data),
          outChannels,
          outD,
          outH,
          outW,
          voxelSizeUm[0],
          voxelSizeUm[1],
          voxelSizeUm[2],
          input.nuclei3dParams ? JSON.stringify(input.nuclei3dParams) : undefined,
        );
        const nuclei3d = JSON.parse(decodedJson) as Nuclei3dResult;
        return {
          task: 'nuclei_3d_boundary_offset',
          depth: nuclei3d.depth,
          height: nuclei3d.height,
          width: nuclei3d.width,
          voxelSizeUm: nuclei3d.voxel_size_um,
          objectCount: nuclei3d.object_count,
          labels: Uint32Array.from(nuclei3d.labels),
          nuclei3d,
          provenance,
        };
      }

      if (input.task === 'spotiflow_3d') {
        if (typeof this.wasmPostProcessor.decode_spotiflow_3d_json !== 'function') {
          throw new Error('Browser spotiflow_3d requires wasmPostProcessor.decode_spotiflow_3d_json');
        }
        const dhw = d * h * w;
        let prob: Float32Array;
        let flow: Float32Array;
        if (orderedOutputs.length >= 2) {
          prob = toFloat32Array(orderedOutputs[0]!.data).subarray(0, dhw);
          flow = toFloat32Array(orderedOutputs[1]!.data).subarray(0, 4 * dhw);
        } else {
          const raw = toFloat32Array(orderedOutputs[0]!.data);
          prob = raw.subarray(0, dhw);
          flow = raw.subarray(dhw, 5 * dhw);
        }
        const decodedJson = this.wasmPostProcessor.decode_spotiflow_3d_json(
          prob,
          flow,
          d,
          h,
          w,
          input.spotiflow3dParams ? JSON.stringify(input.spotiflow3dParams) : undefined,
        );
        const spotiflow3d = JSON.parse(decodedJson) as Spotiflow3dResult;
        return {
          task: 'spotiflow_3d',
          depth: spotiflow3d.depth,
          height: spotiflow3d.height,
          width: spotiflow3d.width,
          voxelSizeUm,
          objectCount: spotiflow3d.spot_count,
          labels: new Uint32Array(0),
          spots3d: spotiflow3d.spots,
          spotiflow3d,
          provenance,
        };
      }

      if (input.task === 'nuclei_25d_ortho_stitch') {
        if (typeof this.wasmPostProcessor.segment_3d_25d_ortho_stitch_json !== 'function') {
          throw new Error(
            'Browser nuclei_25d_ortho_stitch requires wasmPostProcessor.segment_3d_25d_ortho_stitch_json',
          );
        }
        const rawXY = toFloat32Array(orderedOutputs[0]!.data);
        const xyLabels = new Uint32Array(d * h * w);
        for (let i = 0; i < xyLabels.length && i < rawXY.length; i += 1) {
          xyLabels[i] = Math.max(0, Math.round(rawXY[i]!));
        }
        const xzProb = orderedOutputs[1] ? toFloat32Array(orderedOutputs[1].data) : undefined;
        const yzProb = orderedOutputs[2] ? toFloat32Array(orderedOutputs[2].data) : undefined;
        const decodedJson = this.wasmPostProcessor.segment_3d_25d_ortho_stitch_json(
          xyLabels,
          xzProb,
          yzProb,
          d,
          h,
          w,
          input.orthoStitchParams ? JSON.stringify(input.orthoStitchParams) : undefined,
        );
        const orthoStitch = JSON.parse(decodedJson) as OrthoStitchResult;
        return {
          task: 'nuclei_25d_ortho_stitch',
          depth: orthoStitch.depth,
          height: orthoStitch.height,
          width: orthoStitch.width,
          voxelSizeUm,
          objectCount: orthoStitch.object_count,
          labels: Uint32Array.from(orthoStitch.labels),
          orthoStitch,
          provenance,
        };
      }

      // image_to_image_3d
      const rawOut = toFloat32Array(orderedOutputs[0]!.data);
      const restoredVolume = new Float32Array(rawOut.subarray(0, d * h * w));
      const clipMin = input.imageToImageParams?.clip_min;
      const clipMax = input.imageToImageParams?.clip_max;
      if (clipMin !== undefined || clipMax !== undefined) {
        for (let i = 0; i < restoredVolume.length; i += 1) {
          let v = restoredVolume[i]!;
          if (clipMin !== undefined && v < clipMin) v = clipMin;
          if (clipMax !== undefined && v > clipMax) v = clipMax;
          restoredVolume[i] = v;
        }
      }
      return {
        task: 'image_to_image_3d',
        depth: d,
        height: h,
        width: w,
        voxelSizeUm,
        objectCount: 0,
        labels: new Uint32Array(0),
        restoredVolume,
        provenance,
      };
    } finally {
      if (typeof session.release === 'function') {
        await session.release();
      }
    }
  }

  /**
   * Encode a 2D image plane once into a cached SAM 2 image embedding via Desktop Tauri IPC
   * (`encode_sam2_plane`) or browser `onnxruntime-web` (WebGPU/WASM).
   */
  async encodeSam2Plane(input: Sam2EncodePlaneInput): Promise<Sam2EncodedPlaneEmbedding> {
    const manifest =
      input.manifest ??
      findCatalogModel(input.modelId ?? 'meta-sam2-hvit-tiny-onnx');
    if (!manifest) {
      throw new Error(
        `Unknown SAM2 model '${input.modelId ?? 'meta-sam2-hvit-tiny-onnx'}': supply a catalog modelId or explicit manifest`,
      );
    }

    assertModelLicenseCleared(manifest);

    const [n, c, h, w] = input.shape;
    if (n <= 0 || c <= 0 || h <= 0 || w <= 0 || input.inputNchw.length !== n * c * h * w) {
      throw new Error(
        `SAM2 encoder inputNchw length (${input.inputNchw.length}) does not match NCHW shape [${input.shape.join(', ')}]`,
      );
    }

    const inputSha256 = sha256Hex(float32LittleEndianBytes(input.inputNchw));
    const paramsSha256 = sha256Hex(canonicalJson({ op: 'encode_sam2_plane', shape: input.shape }));
    const pinnedSha256 =
      manifest.expectedSha256 !== null ? manifest.expectedSha256.trim().toLowerCase() : null;

    const resolvedInvoker = this.desktopInvoker ?? detectTauriInvoker();
    const useDesktop =
      this.backend === 'desktop' ||
      (this.backend === 'auto' && Boolean(resolvedInvoker) && !input.encoderModelBytes);

    if (useDesktop) {
      const invoke = this.getDesktopInvoker();
      const raw = (await invoke('encode_sam2_plane', {
        request: {
          model_id: manifest.id,
          input_nchw: Array.from(input.inputNchw),
          shape: [...input.shape],
          ...(pinnedSha256 !== null ? { expected_sha256: pinnedSha256 } : {}),
        },
      })) as Record<string, unknown>;

      const verified = (raw['verified'] ?? {}) as Record<string, unknown>;
      const verifiedSha256 = String(verified['sha256'] ?? '').trim().toLowerCase();
      if (!SHA256_HEX_RE.test(verifiedSha256) || isSyntheticPlaceholderSha256(verifiedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256 ?? '<valid-sha256>', verifiedSha256);
      }
      if (pinnedSha256 !== null && !constantTimeHexEqual(verifiedSha256, pinnedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256, verifiedSha256);
      }

      const embeddingId = String(raw['embedding_id'] ?? raw['embeddingId'] ?? `sam2_${inputSha256.slice(0, 16)}`);
      const rawEmb = (raw['image_embedding'] ?? raw['imageEmbedding'] ?? []) as
        | Float32Array
        | readonly number[];
      const embeddingDims = (raw['embedding_dims'] ?? raw['embeddingDims'] ?? []) as readonly number[];

      return {
        embeddingId,
        modelId: manifest.id,
        imageHeight: Number(raw['image_height'] ?? raw['imageHeight'] ?? h),
        imageWidth: Number(raw['image_width'] ?? raw['imageWidth'] ?? w),
        imageEmbedding: toFloat32Array(rawEmb),
        embeddingDims,
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: String(verified['spdx_id'] ?? manifest.spdxId),
          modelSha256: verifiedSha256,
          inputSha256,
          paramsSha256,
          backend: 'desktop-tract-onnx',
          executionProvider: String(raw['runtime'] ?? 'ort-dynamic-gpu'),
          executedAtIso: this.now().toISOString(),
        },
      };
    }

    if (!this.browserRuntime) {
      throw new Error(
        'Browser SAM2 encoder execution requires a browserRuntime adapter (e.g. createOnnxRuntimeWebAdapter(ort))',
      );
    }
    if (!input.encoderModelBytes || input.encoderModelBytes.byteLength === 0) {
      throw new Error('Browser SAM2 encoder requires non-empty encoderModelBytes for SHA-256 verification');
    }
    if (pinnedSha256 === null) {
      throw new OnnxIntegrityError(manifest.id, '<missing-user-sha256>', '');
    }

    const hashCheck = await verifyModelBytesSha256(input.encoderModelBytes, pinnedSha256);
    if (!hashCheck.valid) {
      throw new OnnxIntegrityError(manifest.id, hashCheck.expectedSha256, hashCheck.actualSha256);
    }

    const { session, executionProvider } = await this.browserRuntime.createSession(
      input.encoderModelBytes,
      { executionProviders: this.browserExecutionProviders },
    );

    try {
      const inputName = session.inputNames[0] ?? 'image';
      const inputTensor: BrowserOnnxTensor = this.browserRuntime.createTensor
        ? this.browserRuntime.createTensor(input.inputNchw, input.shape)
        : { data: input.inputNchw, dims: input.shape };

      const outputMap = await session.run({ [inputName]: inputTensor });
      const orderedOutputs: BrowserOnnxTensor[] =
        session.outputNames.length > 0
          ? session.outputNames.map((name) => {
              const t = outputMap[name];
              if (!t) throw new Error(`SAM2 encoder missing declared output '${name}'`);
              return t;
            })
          : Object.values(outputMap);

      if (orderedOutputs.length === 0) {
        throw new Error('SAM2 encoder session produced 0 output tensors');
      }

      const mainEmb = orderedOutputs[0]!;
      const highResFeats = orderedOutputs.slice(1).map((t) => ({
        data: toFloat32Array(t.data),
        dims: [...t.dims],
      }));

      return {
        embeddingId: `sam2_${inputSha256.slice(0, 16)}`,
        modelId: manifest.id,
        imageHeight: h,
        imageWidth: w,
        imageEmbedding: toFloat32Array(mainEmb.data),
        embeddingDims: [...mainEmb.dims],
        ...(highResFeats.length > 0 ? { highResFeats } : {}),
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: manifest.spdxId,
          modelSha256: hashCheck.actualSha256,
          inputSha256,
          paramsSha256,
          backend: 'browser-onnxruntime-web',
          executionProvider,
          executedAtIso: this.now().toISOString(),
        },
      };
    } finally {
      if (typeof session.release === 'function') {
        await session.release();
      }
    }
  }

  /**
   * Predict an interactive SAM 2 segmentation mask and polygon contours from a cached
   * `Sam2EncodedPlaneEmbedding` plus positive/negative click points and/or box prompt.
   */
  async predictSam2Prompt(input: Sam2PredictPromptInput): Promise<Sam2PromptPredictionResult> {
    const manifest =
      input.manifest ??
      findCatalogModel(input.modelId ?? input.encodedPlane.modelId ?? 'meta-sam2-hvit-tiny-onnx');
    if (!manifest) {
      throw new Error(
        `Unknown SAM2 decoder model '${input.modelId ?? input.encodedPlane.modelId}': supply a catalog modelId or explicit manifest`,
      );
    }

    assertModelLicenseCleared(manifest);

    const targetHeight = input.targetHeight ?? input.encodedPlane.imageHeight;
    const targetWidth = input.targetWidth ?? input.encodedPlane.imageWidth;
    const points = input.points ?? input.params?.points ?? [];
    const boxPrompt = input.boxPrompt !== undefined ? input.boxPrompt : (input.params?.box_prompt ?? null);
    const mergedParams: Sam2PromptParams = {
      ...input.params,
      points,
      box_prompt: boxPrompt,
    };

    const paramsSha256 = sha256Hex(
      canonicalJson({
        op: 'predict_sam2_prompt',
        embeddingId: input.encodedPlane.embeddingId,
        targetHeight,
        targetWidth,
        params: mergedParams,
      }),
    );

    const pinnedSha256 =
      manifest.expectedSha256 !== null ? manifest.expectedSha256.trim().toLowerCase() : null;

    const resolvedInvoker = this.desktopInvoker ?? detectTauriInvoker();
    const useDesktop =
      this.backend === 'desktop' ||
      (this.backend === 'auto' && Boolean(resolvedInvoker) && !input.decoderModelBytes);

    if (useDesktop) {
      const invoke = this.getDesktopInvoker();
      const raw = (await invoke('predict_sam2_prompt', {
        request: {
          model_id: manifest.id,
          embedding_id: input.encodedPlane.embeddingId,
          target_height: targetHeight,
          target_width: targetWidth,
          points,
          box_prompt: boxPrompt,
          params: mergedParams,
          ...(pinnedSha256 !== null ? { expected_sha256: pinnedSha256 } : {}),
        },
      })) as Record<string, unknown>;

      const verified = (raw['verified'] ?? {}) as Record<string, unknown>;
      const verifiedSha256 = String(verified['sha256'] ?? input.encodedPlane.provenance.modelSha256)
        .trim()
        .toLowerCase();
      if (!SHA256_HEX_RE.test(verifiedSha256) || isSyntheticPlaceholderSha256(verifiedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256 ?? '<valid-sha256>', verifiedSha256);
      }
      if (pinnedSha256 !== null && !constantTimeHexEqual(verifiedSha256, pinnedSha256)) {
        throw new OnnxIntegrityError(manifest.id, pinnedSha256, verifiedSha256);
      }

      const maskArr = Uint8Array.from((raw['mask'] ?? []) as readonly number[]);
      const labelsArr = new Uint32Array(maskArr.length);
      for (let i = 0; i < maskArr.length; i += 1) {
        labelsArr[i] = maskArr[i]! > 0 ? 1 : 0;
      }

      return {
        width: Number(raw['width'] ?? targetWidth),
        height: Number(raw['height'] ?? targetHeight),
        selectedMaskIndex: Number(raw['selected_mask_index'] ?? raw['selectedMaskIndex'] ?? 0),
        selectedIou: Number(raw['selected_iou'] ?? raw['selectedIou'] ?? 0),
        mask: maskArr,
        labels: labelsArr,
        areaPx: Number(raw['area_px'] ?? raw['areaPx'] ?? 0),
        centroidX: Number(raw['centroid_x'] ?? raw['centroidX'] ?? 0),
        centroidY: Number(raw['centroid_y'] ?? raw['centroidY'] ?? 0),
        bbox: (raw['bbox'] as readonly [number, number, number, number] | null | undefined) ?? null,
        contours: (raw['contours'] as readonly (readonly (readonly [number, number])[])[] | undefined) ?? [],
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: String(verified['spdx_id'] ?? manifest.spdxId),
          modelSha256: verifiedSha256,
          inputSha256: input.encodedPlane.provenance.inputSha256,
          paramsSha256,
          backend: 'desktop-tract-onnx',
          executionProvider: String(raw['runtime'] ?? 'ort-dynamic-gpu'),
          executedAtIso: this.now().toISOString(),
        },
      };
    }

    if (!this.browserRuntime) {
      throw new Error(
        'Browser SAM2 prompt prediction requires a browserRuntime adapter (e.g. createOnnxRuntimeWebAdapter(ort))',
      );
    }
    if (!input.decoderModelBytes || input.decoderModelBytes.byteLength === 0) {
      throw new Error('Browser SAM2 decoder requires non-empty decoderModelBytes for SHA-256 verification');
    }
    if (!this.wasmPostProcessor || typeof this.wasmPostProcessor.decode_sam2_prompt_json !== 'function') {
      throw new Error(
        'Browser SAM2 prompt prediction requires wasmPostProcessor.decode_sam2_prompt_json',
      );
    }
    if (pinnedSha256 === null) {
      throw new OnnxIntegrityError(manifest.id, '<missing-user-sha256>', '');
    }

    const hashCheck = await verifyModelBytesSha256(input.decoderModelBytes, pinnedSha256);
    if (!hashCheck.valid) {
      throw new OnnxIntegrityError(manifest.id, hashCheck.expectedSha256, hashCheck.actualSha256);
    }

    const { session, executionProvider } = await this.browserRuntime.createSession(
      input.decoderModelBytes,
      { executionProviders: this.browserExecutionProviders },
    );

    try {
      // Pack click points + optional box corners as standard SAM2 [1, P, 2] coords & [1, P] labels
      const coordsList: number[] = [];
      const labelsList: number[] = [];
      for (const pt of points) {
        coordsList.push(pt.x, pt.y);
        labelsList.push(pt.positive ? 1 : 0);
      }
      if (boxPrompt) {
        coordsList.push(boxPrompt.x0, boxPrompt.y0, boxPrompt.x1, boxPrompt.y1);
        labelsList.push(2, 3);
      }
      if (labelsList.length === 0) {
        coordsList.push(targetWidth * 0.5, targetHeight * 0.5);
        labelsList.push(1);
      }

      const makeTensor = (data: Float32Array, dims: readonly number[]): BrowserOnnxTensor =>
        this.browserRuntime!.createTensor ? this.browserRuntime!.createTensor(data, dims) : { data, dims };

      const feeds: Record<string, BrowserOnnxTensor> = {};
      const embName = session.inputNames[0] ?? 'image_embed';
      feeds[embName] = makeTensor(input.encodedPlane.imageEmbedding, input.encodedPlane.embeddingDims);
      const coordName = session.inputNames[1] ?? 'point_coords';
      feeds[coordName] = makeTensor(Float32Array.from(coordsList), [1, labelsList.length, 2]);
      const labelName = session.inputNames[2] ?? 'point_labels';
      feeds[labelName] = makeTensor(Float32Array.from(labelsList), [1, labelsList.length]);

      const outputMap = await session.run(feeds);
      const orderedOutputs: BrowserOnnxTensor[] =
        session.outputNames.length > 0
          ? session.outputNames.map((name) => {
              const t = outputMap[name];
              if (!t) throw new Error(`SAM2 decoder missing declared output '${name}'`);
              return t;
            })
          : Object.values(outputMap);

      if (orderedOutputs.length === 0) {
        throw new Error('SAM2 decoder session produced 0 output tensors');
      }

      const maskTensor = orderedOutputs[0]!;
      const dims = maskTensor.dims;
      const nMasks = dims.length === 4 ? dims[1]! : dims.length === 3 ? dims[0]! : 1;
      const logitH = dims.length === 4 ? dims[2]! : dims.length === 3 ? dims[1]! : dims[0]!;
      const logitW = dims.length === 4 ? dims[3]! : dims.length === 3 ? dims[2]! : dims[1]!;
      const iouPreds = orderedOutputs[1]
        ? toFloat32Array(orderedOutputs[1].data).subarray(0, nMasks)
        : new Float32Array(nMasks).fill(1.0);

      const decodedJson = this.wasmPostProcessor.decode_sam2_prompt_json(
        toFloat32Array(maskTensor.data),
        iouPreds,
        nMasks,
        logitH,
        logitW,
        targetHeight,
        targetWidth,
        JSON.stringify(mergedParams),
      );
      const decoded = JSON.parse(decodedJson) as Sam2MaskResult;
      const maskArr = Uint8Array.from(decoded.mask);
      const labelsArr = new Uint32Array(maskArr.length);
      for (let i = 0; i < maskArr.length; i += 1) {
        labelsArr[i] = maskArr[i]! > 0 ? 1 : 0;
      }

      return {
        width: decoded.width,
        height: decoded.height,
        selectedMaskIndex: decoded.selected_mask_index,
        selectedIou: decoded.selected_iou,
        mask: maskArr,
        labels: labelsArr,
        areaPx: decoded.area_px,
        centroidX: decoded.centroid_x,
        centroidY: decoded.centroid_y,
        bbox: decoded.bbox,
        contours: decoded.contours,
        provenance: {
          modelId: manifest.id,
          modelVersion: manifest.version,
          spdxId: manifest.spdxId,
          modelSha256: hashCheck.actualSha256,
          inputSha256: input.encodedPlane.provenance.inputSha256,
          paramsSha256,
          backend: 'browser-onnxruntime-web',
          executionProvider,
          executedAtIso: this.now().toISOString(),
        },
      };
    } finally {
      if (typeof session.release === 'function') {
        await session.release();
      }
    }
  }
}

/** Convenience helper to execute one-shot ONNX segmentation with full firewall & provenance. */
export async function runOnnxSegmentation(
  input: OnnxSegmentationRunInput,
  config: OnnxRunnerConfig = {},
): Promise<OnnxSegmentationOutput> {
  const runner = new OnnxModelRunner(config);
  return runner.runSegmentation(input);
}

/** Convenience helper to execute 3D volumetric ONNX inference with full firewall & provenance. */
export async function runVolume3d(
  input: OnnxVolume3dRunInput,
  config: OnnxRunnerConfig = {},
): Promise<OnnxVolume3dRunResult> {
  const runner = new OnnxModelRunner(config);
  return runner.runVolume3d(input);
}

/** Convenience helper to encode a 2D image plane into a SAM 2 embedding. */
export async function encodeSam2Plane(
  input: Sam2EncodePlaneInput,
  config: OnnxRunnerConfig = {},
): Promise<Sam2EncodedPlaneEmbedding> {
  const runner = new OnnxModelRunner(config);
  return runner.encodeSam2Plane(input);
}

/** Convenience helper to decode an interactive SAM 2 prompt from a cached plane embedding. */
export async function predictSam2Prompt(
  input: Sam2PredictPromptInput,
  config: OnnxRunnerConfig = {},
): Promise<Sam2PromptPredictionResult> {
  const runner = new OnnxModelRunner(config);
  return runner.predictSam2Prompt(input);
}
