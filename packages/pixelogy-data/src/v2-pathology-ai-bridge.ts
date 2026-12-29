/**
 * TypeScript WASM bridge for Whole-Slide Pathology AI, Tumor-Margin Distance Bands,
 * Tissue Patch Embeddings & Attention-MIL, Cell Phenotyping with Spatial-Gap / Slide Holdout,
 * Multi-Stain Serial-Section Registration, and Edge-Aware Smart Tissue Wand.
 */

import { getPixelogyWasmModule, type TypedPixelArray } from './wasm-bridge.js';

export type PlaneInput = Float64Array | TypedPixelArray | number[];

function flattenChannels(planes: PlaneInput[], width: number, height: number): Float64Array {
  const n = width * height;
  const flat = new Float64Array(planes.length * n);
  for (let c = 0; c < planes.length; c++) {
    const src = planes[c]!;
    const offset = c * n;
    for (let i = 0; i < n; i++) {
      flat[offset + i] = Number(src[i] ?? 0);
    }
  }
  return flat;
}

export interface LabeledCellPoint {
  x_px: number;
  y_px: number;
  phenotype: string;
}

export interface PhenotypeBandStat {
  phenotype: string;
  cell_count: number;
  cells_per_mm2: number | null;
  fraction_of_band_cells: number;
}

export interface DistanceBandRow {
  band_index: number;
  label: string;
  min_distance: number;
  max_distance: number;
  units: string;
  compartment: string;
  area_px: number;
  area_um2: number | null;
  area_mm2: number | null;
  total_cells: number;
  cells_per_mm2: number | null;
  per_phenotype: PhenotypeBandStat[];
}

export interface PhenotypeMarginSummary {
  phenotype: string;
  total_cells: number;
  inside_count: number;
  outside_count: number;
  infiltration_ratio: number;
  mean_signed_distance: number;
  median_signed_distance: number;
}

export interface TumorMarginBandsReport {
  width: number;
  height: number;
  um_per_px: number | null;
  calibration_status: 'calibrated' | 'refused' | string;
  distance_units: 'um' | 'px' | string;
  region_area_px: number;
  region_area_mm2: number | null;
  tissue_area_px: number;
  tissue_area_mm2: number | null;
  bands: DistanceBandRow[];
  phenotype_summaries: PhenotypeMarginSummary[];
  ruo_notice: string;
}

export interface PatchEmbeddingRecord {
  patch_index: number;
  grid_x: number;
  grid_y: number;
  x_px: number;
  y_px: number;
  width_px: number;
  height_px: number;
  is_tissue: boolean;
  embedding: number[];
}

export interface PatchEmbeddingGrid {
  image_width: number;
  image_height: number;
  channels: number;
  patch_size: number;
  grid_cols: number;
  grid_rows: number;
  embedding_dim: number;
  tissue_patch_count: number;
  modality: string;
  patches: PatchEmbeddingRecord[];
}

export interface PatchSimilarityMatch {
  patch_index: number;
  grid_x: number;
  grid_y: number;
  x_px: number;
  y_px: number;
  similarity: number;
}

export interface SimilarTissueResult {
  grid_cols: number;
  grid_rows: number;
  patch_size: number;
  query_patch_indices: number[];
  negative_patch_indices: number[];
  heatmap: number[];
  cosine_scores: number[];
  top_matches: PatchSimilarityMatch[];
  mean_tissue_similarity: number;
  high_similarity_fraction: number;
}

export interface EmbeddingPcaMap {
  grid_cols: number;
  grid_rows: number;
  patch_size: number;
  rgb_bytes: number[];
  explained_variance_ratio: [number, number, number];
}

export interface TissueClusterResult {
  grid_cols: number;
  grid_rows: number;
  patch_size: number;
  k: number;
  labels: number[];
  summaries: Array<{ cluster_id: number; patch_count: number; fraction_of_tissue: number }>;
  mean_intra_cosine: number;
}

export interface SlideEmbeddingBag {
  slide_id: string;
  label: number;
  patch_embeddings: number[][];
}

export interface MilTrainingReport {
  model: Record<string, unknown>;
  num_slides: number;
  num_classes: number;
  train_accuracy: number;
  cv_accuracy: number | null;
  cv_balanced_accuracy: number | null;
  cv_confusion_matrix: number[][];
  final_loss: number;
  ruo_notice: string;
}

export interface MilSlidePrediction {
  slide_id: string;
  predicted_class: number;
  probabilities: number[];
  patch_attention: number[];
  top_patch_indices: number[];
}

export interface CellFeatureSample {
  cell_id: number;
  slide_id: string;
  x_px: number;
  y_px: number;
  label: string | null;
  features: number[];
}

export interface HoldoutValidationReport {
  strategy: string;
  train_count: number;
  gap_excluded_count: number;
  val_count: number;
  accuracy: number;
  balanced_accuracy: number;
  macro_f1: number;
  classes: string[];
  confusion_matrix: number[][];
  per_class: Array<{
    class_name: string;
    support: number;
    precision: number;
    recall: number;
    f1: number;
  }>;
  validated: boolean;
  warning: string | null;
}

export interface CellPhenotyperReport {
  model: Record<string, unknown>;
  validation: HoldoutValidationReport;
  predictions: Array<{
    cell_id: number;
    slide_id: string;
    x_px: number;
    y_px: number;
    predicted_class: string;
    confidence: number;
    probabilities: number[];
  }>;
  class_counts: Record<string, number>;
  ruo_notice: string;
}

export interface RegistrationTransform {
  fixed_width: number;
  fixed_height: number;
  moving_width: number;
  moving_height: number;
  rotation_deg: number;
  tx_px: number;
  ty_px: number;
  grid_cols: number;
  grid_rows: number;
  residual_dx: number[];
  residual_dy: number[];
  ncc_before: number;
  ncc_after_rigid: number;
  ncc_after_nonrigid: number;
  min_jacobian_det: number;
  mean_residual_shift_px: number;
}

export interface TransferredPolygon {
  name: string;
  vertices: Array<[number, number]>;
}

export interface SmartWandResult {
  width: number;
  height: number;
  area_px: number;
  bbox_x: number;
  bbox_y: number;
  bbox_w: number;
  bbox_h: number;
  polygon: Array<[number, number]>;
  mask_rle: number[];
}

export async function rasterizePolygonMaskWasm(
  polygon: Array<[number, number]>,
  width: number,
  height: number,
): Promise<Uint8Array> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    rasterize_polygon_mask_wasm: (p: string, w: number, h: number) => Uint8Array;
  };
  return mod.rasterize_polygon_mask_wasm(JSON.stringify(polygon), width, height);
}

export async function computeTumorMarginBandsWasm(
  regionMask: Uint8Array,
  width: number,
  height: number,
  umPerPx: number | null,
  bandEdges: number[],
  cells: LabeledCellPoint[],
  tissueMask?: Uint8Array | null,
): Promise<TumorMarginBandsReport> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    compute_tumor_margin_bands_wasm: (
      rm: Uint8Array,
      tm: Uint8Array | undefined,
      w: number,
      h: number,
      um: number | undefined,
      edges: string,
      cells: string,
    ) => string;
  };
  const json = mod.compute_tumor_margin_bands_wasm(
    regionMask,
    tissueMask ?? undefined,
    width,
    height,
    umPerPx ?? undefined,
    JSON.stringify(bandEdges),
    JSON.stringify(cells),
  );
  return JSON.parse(json) as TumorMarginBandsReport;
}

export async function extractPatchEmbeddingsWasm(
  planes: PlaneInput[],
  width: number,
  height: number,
  patchSize = 16,
  isBrightfield = true,
): Promise<PatchEmbeddingGrid> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    extract_patch_embeddings_wasm: (
      flat: Float64Array,
      c: number,
      w: number,
      h: number,
      ps: number,
      bf: boolean,
    ) => string;
  };
  const flat = flattenChannels(planes, width, height);
  return JSON.parse(
    mod.extract_patch_embeddings_wasm(flat, planes.length, width, height, patchSize, isBrightfield),
  ) as PatchEmbeddingGrid;
}

export async function findSimilarTissueWasm(
  grid: PatchEmbeddingGrid,
  positivePointsPx: Array<[number, number]>,
  negativePointsPx: Array<[number, number]> = [],
  topK = 24,
): Promise<SimilarTissueResult> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    find_similar_tissue_wasm: (g: string, p: string, n?: string, k?: number) => string;
  };
  return JSON.parse(
    mod.find_similar_tissue_wasm(
      JSON.stringify(grid),
      JSON.stringify(positivePointsPx),
      negativePointsPx.length ? JSON.stringify(negativePointsPx) : undefined,
      topK,
    ),
  ) as SimilarTissueResult;
}

export async function computeEmbeddingPcaRgbWasm(
  grid: PatchEmbeddingGrid,
  seed = 42,
): Promise<EmbeddingPcaMap> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    compute_embedding_pca_rgb_wasm: (g: string, seed: number) => string;
  };
  return JSON.parse(
    mod.compute_embedding_pca_rgb_wasm(JSON.stringify(grid), seed),
  ) as EmbeddingPcaMap;
}

export async function clusterPatchEmbeddingsWasm(
  grid: PatchEmbeddingGrid,
  k = 4,
  seed = 42,
): Promise<TissueClusterResult> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    cluster_patch_embeddings_wasm: (g: string, k: number, seed: number) => string;
  };
  return JSON.parse(
    mod.cluster_patch_embeddings_wasm(JSON.stringify(grid), k, seed),
  ) as TissueClusterResult;
}

export async function trainAttentionMilWasm(
  bags: SlideEmbeddingBag[],
  config?: { hidden_dim?: number; epochs?: number; learning_rate?: number; l2_reg?: number; seed?: number },
): Promise<MilTrainingReport> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    train_attention_mil_wasm: (b: string, cfg?: string) => string;
  };
  return JSON.parse(
    mod.train_attention_mil_wasm(JSON.stringify(bags), config ? JSON.stringify(config) : undefined),
  ) as MilTrainingReport;
}

export async function predictAttentionMilWasm(
  model: Record<string, unknown>,
  bag: SlideEmbeddingBag,
  topKPatches = 10,
): Promise<MilSlidePrediction> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    predict_attention_mil_wasm: (m: string, b: string, k: number) => string;
  };
  return JSON.parse(
    mod.predict_attention_mil_wasm(JSON.stringify(model), JSON.stringify(bag), topKPatches),
  ) as MilSlidePrediction;
}

export async function extractCellFeaturesWasm(
  planes: PlaneInput[],
  width: number,
  height: number,
  cells: Array<{ cell_id: number; x_px: number; y_px: number; label?: string | null }>,
  slideId = 'slide_1',
  coreRadiusPx = 4.0,
  ringRadiusPx = 9.0,
): Promise<CellFeatureSample[]> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    extract_cell_features_wasm: (
      flat: Float64Array,
      c: number,
      w: number,
      h: number,
      cells: string,
      sid: string,
      rc: number,
      rr: number,
    ) => string;
  };
  const flat = flattenChannels(planes, width, height);
  return JSON.parse(
    mod.extract_cell_features_wasm(
      flat,
      planes.length,
      width,
      height,
      JSON.stringify(cells),
      slideId,
      coreRadiusPx,
      ringRadiusPx,
    ),
  ) as CellFeatureSample[];
}

export async function trainValidateCellPhenotyperWasm(
  samples: CellFeatureSample[],
  config?: {
    epochs?: number;
    learning_rate?: number;
    l2_reg?: number;
    seed?: number;
    holdout?: { mode: 'spatial_block_gap'; val_fraction: number; gap_px: number } | { mode: 'leave_slide_out' };
  },
): Promise<CellPhenotyperReport> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    train_validate_cell_phenotyper_wasm: (s: string, cfg?: string) => string;
  };
  return JSON.parse(
    mod.train_validate_cell_phenotyper_wasm(
      JSON.stringify(samples),
      config ? JSON.stringify(config) : undefined,
    ),
  ) as CellPhenotyperReport;
}

export async function registerSerialSlidesWasm(
  fixedPlanes: PlaneInput[],
  fixedWidth: number,
  fixedHeight: number,
  movingPlanes: PlaneInput[],
  movingWidth: number,
  movingHeight: number,
  config?: {
    max_rotation_deg?: number;
    rotation_step_deg?: number;
    enable_nonrigid?: boolean;
    grid_divisions?: number;
    max_local_shift_px?: number;
  },
): Promise<RegistrationTransform> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    register_serial_slides_wasm: (
      ff: Float64Array,
      fc: number,
      fw: number,
      fh: number,
      mf: Float64Array,
      mc: number,
      mw: number,
      mh: number,
      cfg?: string,
    ) => string;
  };
  const ff = flattenChannels(fixedPlanes, fixedWidth, fixedHeight);
  const mf = flattenChannels(movingPlanes, movingWidth, movingHeight);
  return JSON.parse(
    mod.register_serial_slides_wasm(
      ff,
      fixedPlanes.length,
      fixedWidth,
      fixedHeight,
      mf,
      movingPlanes.length,
      movingWidth,
      movingHeight,
      config ? JSON.stringify(config) : undefined,
    ),
  ) as RegistrationTransform;
}

export async function warpPlaneToFixedWasm(
  movingPlane: PlaneInput,
  transform: RegistrationTransform,
): Promise<Float64Array> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    warp_plane_to_fixed_wasm: (p: Float64Array, t: string) => Float64Array;
  };
  const f64 = movingPlane instanceof Float64Array ? movingPlane : Float64Array.from(movingPlane);
  return mod.warp_plane_to_fixed_wasm(f64, JSON.stringify(transform));
}

export async function transferPolygonsWasm(
  transform: RegistrationTransform,
  polygons: TransferredPolygon[],
  fixedToMoving = true,
): Promise<TransferredPolygon[]> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    transfer_polygons_wasm: (t: string, p: string, f2m: boolean) => string;
  };
  return JSON.parse(
    mod.transfer_polygons_wasm(JSON.stringify(transform), JSON.stringify(polygons), fixedToMoving),
  ) as TransferredPolygon[];
}

export async function runSmartTissueWandWasm(
  planes: PlaneInput[],
  width: number,
  height: number,
  seedsPx: Array<[number, number]>,
  config?: {
    tolerance?: number;
    edge_weight?: number;
    sample_radius_px?: number;
    fill_holes?: boolean;
    simplify_epsilon_px?: number;
    max_pixels?: number;
  },
): Promise<SmartWandResult> {
  const mod = (await getPixelogyWasmModule()) as unknown as {
    run_smart_tissue_wand_wasm: (
      flat: Float64Array,
      c: number,
      w: number,
      h: number,
      seeds: string,
      cfg?: string,
    ) => string;
  };
  const flat = flattenChannels(planes, width, height);
  return JSON.parse(
    mod.run_smart_tissue_wand_wasm(
      flat,
      planes.length,
      width,
      height,
      JSON.stringify(seedsPx),
      config ? JSON.stringify(config) : undefined,
    ),
  ) as SmartWandResult;
}
