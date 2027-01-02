/**
 * Typed TypeScript WASM bridge + Tauri IPC helpers for Wave Alpha / v0.4 engines:
 * - Few-shot adaptation & prompt-by-example (`fewshot_adapt`)
 * - Hardest-30 uncertainty triage (`uncertainty`)
 * - Halo-padded tiled grid planner (`tiled_executor`)
 * - Quant-vs-Display DAG validation & Slurm/Nextflow/Snakemake export (`dag_runner`)
 * - BaSiC flat-field shading & mosaic stitching (`stitching`)
 * - Multi-view light-sheet 3D bead registration & fusion (`lightsheet`)
 * - 3D marching-cubes surface extraction & export (`surfaces3d`)
 * - 3D filament tracing & Sholl analysis (`filament3d`)
 * - 4D lineage tracking & audited edits (`tracking`)
 * - Baysor transcript reassignment & spatial niche/contact enrichment (`spatial_reassign`)
 * - TMA core de-arraying & clinical join (`tma`)
 * - CLEM 2D TPS warp, LOOCV registration uncertainty & SDF mask interpolation (`clem`)
 * - QPI optical dry-mass & virtual-stain ensemble uncertainty (`qpi`)
 * - SuperPlots hierarchical summaries & random-intercept LME (`stats`)
 * - Physics MDE simulator & acquisition profiler (`simulator`)
 * - 3D bead PSF/chromatic calibration & microscope acquisition QC (`calibration`)
 * - Cryptographic study blinding & objective representative FOV picker (`study`)
 * - Cellpose/Omnipose 2D gradient flow decoding (`flows`)
 * - OME-Zarr v3 `sharding_indexed` metadata inspection & native region reading (`zarr`)
 */

import { initPixelogyWasm } from './wasm-bridge.js';

export type WorkflowExportTarget = 'slurm' | 'nextflow' | 'snakemake';

export interface FewshotWasmResult {
  adapter_artifact: Record<string, unknown>;
  prediction: {
    height: number;
    width: number;
    fg_prob: number[];
    boundary_prob: number[];
    labels: number[];
    [key: string]: unknown;
  };
}

export interface TriageQueueResult {
  total_instances: number;
  mean_cohort_uncertainty: number;
  items: Array<{
    label_id: number;
    composite_uncertainty?: number;
    suggested_action?: string;
    [key: string]: unknown;
  }>;
  [key: string]: unknown;
}

export interface TiledGridPlanResult {
  volume_shape_zyx: [number, number, number];
  grid_shape_zyx: [number, number, number];
  tile_count: number;
  estimated_single_tile_bytes: number;
  tiles: Array<Record<string, unknown>>;
}

export interface DagValidationResult {
  recipe_name: string;
  schema_version: string;
  recipe_sha256: string;
  validation: {
    valid: boolean;
    [key: string]: unknown;
  };
}

export interface DagWorkflowExportResult {
  target: string;
  recipe_sha256: string;
  script: string;
}

export interface SurfaceMesh3DResult {
  mesh: {
    vertices: number[][];
    indices: number[][];
    surface_area_um2?: number;
    volume_um3?: number;
    watertight?: boolean;
    [key: string]: unknown;
  };
  exported_text?: string | null;
}

export interface ClemFitWarp2dResult {
  tps: Record<string, unknown>;
  warped_points: Array<[number, number]>;
}

export interface ClemLoocv2dResult {
  loocv_rmse_um: number;
  loocv_rmse_nm?: number;
  loocv_median_nm?: number;
  loocv_max_nm?: number;
  per_landmark?: Array<Record<string, unknown>>;
  query_predictions?: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

export interface QpiDryMassWrappedResult {
  report: Record<string, unknown>;
  ruo_notice: string;
}

export interface VirtualStainWrappedResult {
  report: Record<string, unknown>;
  ruo_notice: string;
}

export interface HierarchicalObservationInput {
  condition: string;
  biological_replicate_id: string;
  technical_replicate_id?: string | null;
  fov_id?: string | null;
  object_id?: string | null;
  value: number;
}

export interface BlindingSampleInput {
  sample_key: string;
  original_filename: string;
  condition_label: string;
  biological_replicate_id: string;
  well_id?: string | null;
  extra_metadata?: Record<string, string>;
}

export interface FovMetricRecordInput {
  fov_id: string;
  condition: string;
  biological_replicate_id: string;
  primary_metric_value: number;
}

export interface ZarrShardingInspectionResult {
  sharded: boolean;
  shard_shape: number[] | null;
  inner_chunk_shape: number[] | null;
  chunks_per_shard: number[] | null;
  index_location: string | null;
  index_crc32c: boolean | null;
  index_byte_len: number | null;
  inner_bytes_codecs: string[] | null;
}

export interface V4OmeZarrRegionRequest {
  storePath: string;
  level: number;
  t: number;
  c: number;
  z0: number;
  z1: number;
  y0: number;
  y1: number;
  x0: number;
  x1: number;
}

export interface V4OmeZarrRegionSummary {
  format: string;
  level: number;
  t: number;
  c: number;
  size_z: number;
  size_y: number;
  size_x: number;
  source_pixel_type: string;
  effective_bit_depth: number;
  pixel_count: number;
  calibration: Record<string, unknown>;
}

interface V4WasmModule {
  fit_and_predict_fewshot_wasm(
    pixels_chw: Float32Array,
    channels: number,
    height: number,
    width: number,
    labels: Uint32Array,
    config_json?: string,
  ): string;
  propose_prompts_by_example_wasm(request_json: string): string;
  evaluate_instance_segmentation_wasm(
    pred_labels: Uint32Array,
    gt_labels: Uint32Array,
    iou_threshold: number,
  ): string;
  build_triage_queue_wasm(
    primary_labels: Uint32Array,
    width: number,
    height: number,
    prob_map?: Float32Array,
    tta_views_flat?: Uint32Array,
    tta_view_count?: number,
    config_json?: string,
  ): string;
  plan_tiled_grid_wasm(
    volume_z: number,
    volume_y: number,
    volume_x: number,
    config_json?: string,
  ): string;
  validate_dag_recipe_wasm(recipe_json: string): string;
  export_dag_workflow_wasm(
    recipe_json: string,
    target: string,
    config_json?: string,
  ): string;
  estimate_basic_shading_wasm(
    flat_tiles: Float64Array,
    tile_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  stitch_mosaic_grid_wasm(
    flat_tiles: Float64Array,
    tile_width: number,
    tile_height: number,
    grid_rows: number,
    grid_cols: number,
    overlap_frac: number,
    params_json?: string,
  ): string;
  register_lightsheet_beads_wasm(request_json: string): string;
  fuse_lightsheet_volumes_wasm(request_json: string): string;
  extract_surface_mesh_3d_wasm(
    field: Float32Array,
    dim_x: number,
    dim_y: number,
    dim_z: number,
    voxel_x_um: number,
    voxel_y_um: number,
    voxel_z_um: number,
    iso_value: number,
    export_format?: string,
  ): string;
  extract_label_surface_mesh_3d_wasm(
    labels: Uint32Array,
    dim_x: number,
    dim_y: number,
    dim_z: number,
    voxel_x_um: number,
    voxel_y_um: number,
    voxel_z_um: number,
    label_id: number,
    smooth_iterations: number,
  ): string;
  trace_filaments_3d_wasm(
    volume: Float32Array,
    dim_x: number,
    dim_y: number,
    dim_z: number,
    voxel_x_um: number,
    voxel_y_um: number,
    voxel_z_um: number,
    soma_seeds_json: string,
    params_json?: string,
  ): string;
  compute_sholl_3d_wasm(tree_json: string, radii_um: Float64Array): string;
  link_lineage_4d_wasm(request_json: string): string;
  apply_lineage_edit_wasm(forest_json: string, edit_json: string): string;
  reassign_transcripts_baysor_wasm(request_json: string): string;
  spatial_contact_enrichment_wasm(request_json: string): string;
  identify_spatial_niches_wasm(request_json: string): string;
  dearray_tma_slide_wasm(
    thumbnail_gray: Float64Array,
    width: number,
    height: number,
    um_per_px: number,
    params_json?: string,
  ): string;
  join_tma_clinical_map_wasm(dearray_json: string, clinical_records_json: string): string;
  fit_and_warp_clem_tps_2d_wasm(request_json: string): string;
  compute_clem_loocv_2d_wasm(request_json: string): string;
  interpolate_masks_between_slices_wasm(
    mask_a: Uint32Array,
    z_a: number,
    mask_b: Uint32Array,
    z_b: number,
    width: number,
    height: number,
  ): string;
  quantify_qpi_dry_mass_wasm(request_json: string): string;
  aggregate_virtual_stain_uncertainty_wasm(
    flat_passes: Float64Array,
    pass_count: number,
    width: number,
    height: number,
    config_json?: string,
  ): string;
  build_superplot_summary_wasm(observations_json: string, options_json?: string): string;
  compare_conditions_hierarchical_wasm(
    observations_json: string,
    control_condition: string,
    treatment_condition: string,
    seed: number,
  ): string;
  estimate_acquisition_profile_wasm(
    pixels: Float64Array,
    width: number,
    height: number,
  ): string;
  audit_assay_sensitivity_wasm(spec_json: string): string;
  calibrate_from_beads_3d_wasm(request_json: string): string;
  audit_acquisition_qc_wasm(request_json: string): string;
  blind_study_wasm(samples_json: string, passphrase: string, seed: number): string;
  unblind_study_wasm(state_json: string, passphrase: string): string;
  select_objective_representative_fovs_wasm(cohort_json: string): string;
  audit_selected_representative_wasm(selected_fov_id: string, cohort_json: string): string;
  decode_gradient_flows_2d_wasm(
    flow_y: Float32Array,
    flow_x: Float32Array,
    cellprob: Float32Array,
    height: number,
    width: number,
    params_json?: string,
  ): string;
  inspect_zarr_sharding_metadata_wasm(zarr_json_str: string): string;
}

let cachedV4Mod: V4WasmModule | null = null;

async function ensureV4Wasm(): Promise<V4WasmModule> {
  await initPixelogyWasm();
  if (!cachedV4Mod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedV4Mod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V4WasmModule;
  }
  return cachedV4Mod;
}

function toF32(input: Float32Array | number[]): Float32Array {
  return input instanceof Float32Array ? input : Float32Array.from(input);
}

function toF64(input: Float64Array | number[]): Float64Array {
  return input instanceof Float64Array ? input : Float64Array.from(input);
}

function toU32(input: Uint32Array | number[]): Uint32Array {
  return input instanceof Uint32Array ? input : Uint32Array.from(input);
}

function optJson(obj?: Record<string, unknown>): string | undefined {
  return obj === undefined ? undefined : JSON.stringify(obj);
}

// ---------------------------------------------------------------------------
// WASM Wrappers
// ---------------------------------------------------------------------------

export async function fitAndPredictFewshotWasm(
  pixelsChw: Float32Array | number[],
  channels: number,
  height: number,
  width: number,
  labels: Uint32Array | number[],
  config?: Record<string, unknown>,
): Promise<FewshotWasmResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.fit_and_predict_fewshot_wasm(
      toF32(pixelsChw),
      channels,
      height,
      width,
      toU32(labels),
      optJson(config),
    ),
  ) as FewshotWasmResult;
}

export async function proposePromptsByExampleWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.propose_prompts_by_example_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function evaluateInstanceSegmentationWasm(
  predLabels: Uint32Array | number[],
  gtLabels: Uint32Array | number[],
  iouThreshold = 0.5,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.evaluate_instance_segmentation_wasm(toU32(predLabels), toU32(gtLabels), iouThreshold),
  ) as Record<string, unknown>;
}

export async function buildTriageQueueWasm(
  primaryLabels: Uint32Array | number[],
  width: number,
  height: number,
  options?: {
    probMap?: Float32Array | number[];
    ttaViews?: Array<Uint32Array | number[]>;
    config?: Record<string, unknown>;
  },
): Promise<TriageQueueResult> {
  const mod = await ensureV4Wasm();
  const ttaViews = options?.ttaViews ?? [];
  let ttaFlat: Uint32Array | undefined;
  if (ttaViews.length > 0) {
    const planeLen = width * height;
    ttaFlat = new Uint32Array(planeLen * ttaViews.length);
    for (let i = 0; i < ttaViews.length; i += 1) {
      ttaFlat.set(toU32(ttaViews[i]!), i * planeLen);
    }
  }
  return JSON.parse(
    mod.build_triage_queue_wasm(
      toU32(primaryLabels),
      width,
      height,
      options?.probMap ? toF32(options.probMap) : undefined,
      ttaFlat,
      ttaViews.length,
      optJson(options?.config),
    ),
  ) as TriageQueueResult;
}

export async function planTiledGridWasm(
  volumeZ: number,
  volumeY: number,
  volumeX: number,
  config?: Record<string, unknown>,
): Promise<TiledGridPlanResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.plan_tiled_grid_wasm(volumeZ, volumeY, volumeX, optJson(config)),
  ) as TiledGridPlanResult;
}

export async function validateDagRecipeWasm(
  recipe: Record<string, unknown> | string,
): Promise<DagValidationResult> {
  const mod = await ensureV4Wasm();
  const raw = typeof recipe === 'string' ? recipe : JSON.stringify(recipe);
  return JSON.parse(mod.validate_dag_recipe_wasm(raw)) as DagValidationResult;
}

export async function exportDagWorkflowWasm(
  recipe: Record<string, unknown> | string,
  target: WorkflowExportTarget,
  config?: Record<string, unknown>,
): Promise<DagWorkflowExportResult> {
  const mod = await ensureV4Wasm();
  const raw = typeof recipe === 'string' ? recipe : JSON.stringify(recipe);
  return JSON.parse(
    mod.export_dag_workflow_wasm(raw, target, optJson(config)),
  ) as DagWorkflowExportResult;
}

export async function estimateBasicShadingWasm(
  tiles: Array<Float64Array | number[]>,
  width: number,
  height: number,
  params?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  const tileLen = width * height;
  const flat = new Float64Array(tileLen * tiles.length);
  for (let i = 0; i < tiles.length; i += 1) {
    flat.set(toF64(tiles[i]!), i * tileLen);
  }
  return JSON.parse(
    mod.estimate_basic_shading_wasm(flat, tiles.length, width, height, optJson(params)),
  ) as Record<string, unknown>;
}

export async function stitchMosaicGridWasm(
  tiles: Array<Float64Array | number[]>,
  tileWidth: number,
  tileHeight: number,
  gridRows: number,
  gridCols: number,
  overlapFrac: number,
  params?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  const tileLen = tileWidth * tileHeight;
  const flat = new Float64Array(tileLen * tiles.length);
  for (let i = 0; i < tiles.length; i += 1) {
    flat.set(toF64(tiles[i]!), i * tileLen);
  }
  return JSON.parse(
    mod.stitch_mosaic_grid_wasm(
      flat,
      tileWidth,
      tileHeight,
      gridRows,
      gridCols,
      overlapFrac,
      optJson(params),
    ),
  ) as Record<string, unknown>;
}

export async function registerLightsheetBeadsWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.register_lightsheet_beads_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function fuseLightsheetVolumesWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.fuse_lightsheet_volumes_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function extractSurfaceMesh3dWasm(
  field: Float32Array | number[],
  dims: [number, number, number],
  voxelUm: [number, number, number],
  isoValue: number,
  exportFormat?: 'obj' | 'gltf',
): Promise<SurfaceMesh3DResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.extract_surface_mesh_3d_wasm(
      toF32(field),
      dims[0],
      dims[1],
      dims[2],
      voxelUm[0],
      voxelUm[1],
      voxelUm[2],
      isoValue,
      exportFormat,
    ),
  ) as SurfaceMesh3DResult;
}

export async function extractLabelSurfaceMesh3dWasm(
  labels: Uint32Array | number[],
  dims: [number, number, number],
  voxelUm: [number, number, number],
  labelId: number,
  smoothIterations = 0,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.extract_label_surface_mesh_3d_wasm(
      toU32(labels),
      dims[0],
      dims[1],
      dims[2],
      voxelUm[0],
      voxelUm[1],
      voxelUm[2],
      labelId,
      smoothIterations,
    ),
  ) as Record<string, unknown>;
}

export async function traceFilaments3dWasm(
  volume: Float32Array | number[],
  dims: [number, number, number],
  voxelUm: [number, number, number],
  somaSeeds: Array<[number, number, number]>,
  params?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.trace_filaments_3d_wasm(
      toF32(volume),
      dims[0],
      dims[1],
      dims[2],
      voxelUm[0],
      voxelUm[1],
      voxelUm[2],
      JSON.stringify(somaSeeds),
      optJson(params),
    ),
  ) as Record<string, unknown>;
}

export async function computeSholl3dWasm(
  tree: Record<string, unknown>,
  radiiUm: Float64Array | number[],
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.compute_sholl_3d_wasm(JSON.stringify(tree), toF64(radiiUm))) as Record<
    string,
    unknown
  >;
}

export async function linkLineage4dWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.link_lineage_4d_wasm(JSON.stringify(request))) as Record<string, unknown>;
}

export async function applyLineageEditWasm(
  forest: Record<string, unknown>,
  edit: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.apply_lineage_edit_wasm(JSON.stringify(forest), JSON.stringify(edit)),
  ) as Record<string, unknown>;
}

export async function reassignTranscriptsBaysorWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.reassign_transcripts_baysor_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function spatialContactEnrichmentWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.spatial_contact_enrichment_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function identifySpatialNichesWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.identify_spatial_niches_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function dearrayTmaSlideWasm(
  thumbnailGray: Float64Array | number[],
  width: number,
  height: number,
  umPerPx: number,
  params?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.dearray_tma_slide_wasm(toF64(thumbnailGray), width, height, umPerPx, optJson(params)),
  ) as Record<string, unknown>;
}

export async function joinTmaClinicalMapWasm(
  dearray: Record<string, unknown>,
  clinicalRecords: Array<Record<string, unknown>>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.join_tma_clinical_map_wasm(JSON.stringify(dearray), JSON.stringify(clinicalRecords)),
  ) as Record<string, unknown>;
}

export async function fitAndWarpClemTps2dWasm(
  request: {
    src_points: Array<[number, number]>;
    dst_points: Array<[number, number]>;
    regularization?: number;
    query_points?: Array<[number, number]>;
  },
): Promise<ClemFitWarp2dResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.fit_and_warp_clem_tps_2d_wasm(JSON.stringify(request))) as ClemFitWarp2dResult;
}

export async function computeClemLoocv2dWasm(
  request: {
    src_points: Array<[number, number]>;
    dst_points: Array<[number, number]>;
    regularization?: number;
    um_per_unit?: number;
    query_points?: Array<[number, number]>;
    error_map_spec?: Record<string, unknown>;
  },
): Promise<ClemLoocv2dResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.compute_clem_loocv_2d_wasm(JSON.stringify(request))) as ClemLoocv2dResult;
}

export async function interpolateMasksBetweenSlicesWasm(
  maskA: Uint32Array | number[],
  zA: number,
  maskB: Uint32Array | number[],
  zB: number,
  width: number,
  height: number,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.interpolate_masks_between_slices_wasm(toU32(maskA), zA, toU32(maskB), zB, width, height),
  ) as Record<string, unknown>;
}

export async function quantifyQpiDryMassWasm(
  request: Record<string, unknown>,
): Promise<QpiDryMassWrappedResult> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.quantify_qpi_dry_mass_wasm(JSON.stringify(request))) as QpiDryMassWrappedResult;
}

export async function aggregateVirtualStainUncertaintyWasm(
  passes: Array<Float64Array | number[]>,
  width: number,
  height: number,
  config?: Record<string, unknown>,
): Promise<VirtualStainWrappedResult> {
  const mod = await ensureV4Wasm();
  const planeLen = width * height;
  const flat = new Float64Array(planeLen * passes.length);
  for (let i = 0; i < passes.length; i += 1) {
    flat.set(toF64(passes[i]!), i * planeLen);
  }
  return JSON.parse(
    mod.aggregate_virtual_stain_uncertainty_wasm(
      flat,
      passes.length,
      width,
      height,
      optJson(config),
    ),
  ) as VirtualStainWrappedResult;
}

export async function buildSuperplotSummaryWasm(
  observations: HierarchicalObservationInput[],
  options?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.build_superplot_summary_wasm(JSON.stringify(observations), optJson(options)),
  ) as Record<string, unknown>;
}

export async function compareConditionsHierarchicalWasm(
  observations: HierarchicalObservationInput[],
  controlCondition: string,
  treatmentCondition: string,
  seed = 42,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.compare_conditions_hierarchical_wasm(
      JSON.stringify(observations),
      controlCondition,
      treatmentCondition,
      seed >>> 0,
    ),
  ) as Record<string, unknown>;
}

export async function estimateAcquisitionProfileWasm(
  pixels: Float64Array | number[],
  width: number,
  height: number,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.estimate_acquisition_profile_wasm(toF64(pixels), width, height),
  ) as Record<string, unknown>;
}

export async function auditAssaySensitivityWasm(
  spec: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.audit_assay_sensitivity_wasm(JSON.stringify(spec))) as Record<
    string,
    unknown
  >;
}

export async function calibrateFromBeads3dWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.calibrate_from_beads_3d_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function auditAcquisitionQcWasm(
  request: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.audit_acquisition_qc_wasm(JSON.stringify(request))) as Record<
    string,
    unknown
  >;
}

export async function blindStudyWasm(
  samples: BlindingSampleInput[],
  passphrase: string,
  seed = 42,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.blind_study_wasm(JSON.stringify(samples), passphrase, seed >>> 0),
  ) as Record<string, unknown>;
}

export async function unblindStudyWasm(
  state: Record<string, unknown>,
  passphrase: string,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(mod.unblind_study_wasm(JSON.stringify(state), passphrase)) as Record<
    string,
    unknown
  >;
}

export async function selectObjectiveRepresentativeFovsWasm(
  cohort: FovMetricRecordInput[],
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.select_objective_representative_fovs_wasm(JSON.stringify(cohort)),
  ) as Record<string, unknown>;
}

export async function auditSelectedRepresentativeWasm(
  selectedFovId: string,
  cohort: FovMetricRecordInput[],
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.audit_selected_representative_wasm(selectedFovId, JSON.stringify(cohort)),
  ) as Record<string, unknown>;
}

export async function decodeGradientFlows2dWasm(
  flowY: Float32Array | number[],
  flowX: Float32Array | number[],
  cellprob: Float32Array | number[],
  height: number,
  width: number,
  params?: Record<string, unknown>,
): Promise<Record<string, unknown>> {
  const mod = await ensureV4Wasm();
  return JSON.parse(
    mod.decode_gradient_flows_2d_wasm(
      toF32(flowY),
      toF32(flowX),
      toF32(cellprob),
      height,
      width,
      optJson(params),
    ),
  ) as Record<string, unknown>;
}

export async function inspectZarrShardingMetadataWasm(
  zarrJson: Record<string, unknown> | string,
): Promise<ZarrShardingInspectionResult> {
  const mod = await ensureV4Wasm();
  const raw = typeof zarrJson === 'string' ? zarrJson : JSON.stringify(zarrJson);
  return JSON.parse(mod.inspect_zarr_sharding_metadata_wasm(raw)) as ZarrShardingInspectionResult;
}

// ---------------------------------------------------------------------------
// Tauri v2 Desktop IPC Bridge Helpers (matching apps/desktop/src-tauri/src/lib.rs)
// ---------------------------------------------------------------------------

export const TAURI_V4_COMMANDS = [
  'v4_fit_predict_fewshot',
  'v4_build_triage_queue',
  'v4_plan_tiled_grid',
  'v4_validate_dag_recipe',
  'v4_export_dag_workflow',
  'v4_estimate_basic_shading',
  'v4_stitch_mosaic_grid',
  'v4_register_lightsheet_beads',
  'v4_fuse_lightsheet_volumes',
  'v4_extract_surface_mesh_3d',
  'v4_trace_filaments_3d',
  'v4_link_lineage_4d',
  'v4_reassign_transcripts_baysor',
  'v4_dearray_tma_slide',
  'v4_compute_clem_loocv_2d',
  'v4_quantify_qpi_dry_mass',
  'v4_compare_conditions_hierarchical',
  'v4_audit_assay_sensitivity',
  'v4_audit_acquisition_qc',
  'v4_blind_study',
  'v4_unblind_study',
  'v4_select_representative_fovs',
  'v4_decode_gradient_flows_2d',
  'v4_inspect_zarr_sharding',
  'v4_read_ome_zarr_region',
] as const;

export type TauriV4CommandName = (typeof TAURI_V4_COMMANDS)[number];

export type TauriInvokeFn = <T = unknown>(
  cmd: string,
  args?: Record<string, unknown>,
) => Promise<T>;

function resolveTauriInvoke(customInvoke?: TauriInvokeFn): TauriInvokeFn | null {
  if (customInvoke) {
    return customInvoke;
  }
  const g = globalThis as unknown as {
    __TAURI_INTERNALS__?: { invoke?: TauriInvokeFn };
    __TAURI__?: { core?: { invoke?: TauriInvokeFn } };
  };
  return g.__TAURI_INTERNALS__?.invoke ?? g.__TAURI__?.core?.invoke ?? null;
}

/** Returns true when running inside the Tauri v2 desktop runtime (or when a custom invoker is present). */
export function isTauriV4RuntimeAvailable(customInvoke?: TauriInvokeFn): boolean {
  return resolveTauriInvoke(customInvoke) !== null;
}

/** Invoke any registered Pixelogy v0.4 Tauri IPC command with structured payload typing. */
export async function invokeTauriV4Command<T = Record<string, unknown>>(
  command: TauriV4CommandName,
  args: Record<string, unknown>,
  customInvoke?: TauriInvokeFn,
): Promise<T> {
  const invoke = resolveTauriInvoke(customInvoke);
  if (!invoke) {
    throw new Error(
      `Tauri v2 runtime unavailable for IPC command '${command}'. Use the WASM wrapper or run inside Pixelogy Desktop.`,
    );
  }
  return invoke<T>(command, args);
}

/** High-level typed Tauri IPC client for all Pixelogy v0.4 Wave Alpha desktop commands. */
export function createTauriV4Client(customInvoke?: TauriInvokeFn) {
  return {
    fitPredictFewshot: (payloadJson: string) =>
      invokeTauriV4Command<FewshotWasmResult>(
        'v4_fit_predict_fewshot',
        { payloadJson },
        customInvoke,
      ),
    buildTriageQueue: (payloadJson: string) =>
      invokeTauriV4Command<TriageQueueResult>(
        'v4_build_triage_queue',
        { payloadJson },
        customInvoke,
      ),
    planTiledGrid: (volumeShapeZyx: [number, number, number], configJson?: string) =>
      invokeTauriV4Command<TiledGridPlanResult>(
        'v4_plan_tiled_grid',
        { volumeShapeZyx, configJson: configJson ?? null },
        customInvoke,
      ),
    validateDagRecipe: (recipeJson: string) =>
      invokeTauriV4Command<DagValidationResult>(
        'v4_validate_dag_recipe',
        { recipeJson },
        customInvoke,
      ),
    exportDagWorkflow: (
      recipeJson: string,
      target: WorkflowExportTarget,
      configJson?: string,
    ) =>
      invokeTauriV4Command<DagWorkflowExportResult>(
        'v4_export_dag_workflow',
        { recipeJson, target, configJson: configJson ?? null },
        customInvoke,
      ),
    estimateBasicShading: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_estimate_basic_shading',
        { payloadJson },
        customInvoke,
      ),
    stitchMosaicGrid: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_stitch_mosaic_grid',
        { payloadJson },
        customInvoke,
      ),
    registerLightsheetBeads: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_register_lightsheet_beads',
        { payloadJson },
        customInvoke,
      ),
    fuseLightsheetVolumes: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_fuse_lightsheet_volumes',
        { payloadJson },
        customInvoke,
      ),
    extractSurfaceMesh3d: (payloadJson: string) =>
      invokeTauriV4Command<SurfaceMesh3DResult>(
        'v4_extract_surface_mesh_3d',
        { payloadJson },
        customInvoke,
      ),
    traceFilaments3d: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_trace_filaments_3d',
        { payloadJson },
        customInvoke,
      ),
    linkLineage4d: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_link_lineage_4d',
        { payloadJson },
        customInvoke,
      ),
    reassignTranscriptsBaysor: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_reassign_transcripts_baysor',
        { payloadJson },
        customInvoke,
      ),
    dearrayTmaSlide: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_dearray_tma_slide',
        { payloadJson },
        customInvoke,
      ),
    computeClemLoocv2d: (payloadJson: string) =>
      invokeTauriV4Command<ClemLoocv2dResult>(
        'v4_compute_clem_loocv_2d',
        { payloadJson },
        customInvoke,
      ),
    quantifyQpiDryMass: (payloadJson: string) =>
      invokeTauriV4Command<QpiDryMassWrappedResult>(
        'v4_quantify_qpi_dry_mass',
        { payloadJson },
        customInvoke,
      ),
    compareConditionsHierarchical: (
      observationsJson: string,
      controlCondition: string,
      treatmentCondition: string,
      seed = 42,
    ) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_compare_conditions_hierarchical',
        { observationsJson, controlCondition, treatmentCondition, seed },
        customInvoke,
      ),
    auditAssaySensitivity: (specJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_audit_assay_sensitivity',
        { specJson },
        customInvoke,
      ),
    auditAcquisitionQc: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_audit_acquisition_qc',
        { payloadJson },
        customInvoke,
      ),
    blindStudy: (samplesJson: string, passphrase: string, seed = 42) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_blind_study',
        { samplesJson, passphrase, seed },
        customInvoke,
      ),
    unblindStudy: (stateJson: string, passphrase: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_unblind_study',
        { stateJson, passphrase },
        customInvoke,
      ),
    selectRepresentativeFovs: (cohortJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_select_representative_fovs',
        { cohortJson },
        customInvoke,
      ),
    decodeGradientFlows2d: (payloadJson: string) =>
      invokeTauriV4Command<Record<string, unknown>>(
        'v4_decode_gradient_flows_2d',
        { payloadJson },
        customInvoke,
      ),
    inspectZarrSharding: (zarrJson: string) =>
      invokeTauriV4Command<ZarrShardingInspectionResult>(
        'v4_inspect_zarr_sharding',
        { zarrJson },
        customInvoke,
      ),
    readOmeZarrRegion: (request: V4OmeZarrRegionRequest) =>
      invokeTauriV4Command<V4OmeZarrRegionSummary>(
        'v4_read_ome_zarr_region',
        { request },
        customInvoke,
      ),
  };
}
