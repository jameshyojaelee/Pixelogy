/**
 * Dedicated TypeScript WASM bridge for Wave V2-3 Track 3B Molecular Biology & Biochemistry Engines:
 * - EMSA / Gel-Shift Binding Assay (`runAnalyzeEmsaWasm`, `runFitHillIsothermWasm`)
 * - 2D-PAGE / DIGE Spot Matching (`runAnalyze2dPageDigeWasm`)
 * - Cytokine / Proteome Array Profiler (`runAnalyzeCytokineArrayWasm`)
 * - TLC Plate Quantifier (`runAnalyzeTlcPlateWasm`)
 */

import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

export type MolbioPolarityMode = 'auto' | 'dark_on_light' | 'light_on_dark';

export interface AffineTransform2D {
  a00: number;
  a01: number;
  tx: number;
  a10: number;
  a11: number;
  ty: number;
}

// ---------------------------------------------------------------------------
// 1. EMSA / Gel-Shift Binding Assay
// ---------------------------------------------------------------------------

export type EmsaBackgroundMode =
  | 'local_margin_rolling'
  | 'rolling_baseline'
  | 'lane_margin_median'
  | 'none';

export interface EmsaParams {
  concentrations_nm: number[];
  lane_bounds?: [number, number][] | null;
  lane_width_px?: number | null;
  bound_y_range?: [number, number] | null;
  unbound_y_range?: [number, number] | null;
  polarity?: MolbioPolarityMode;
  background_mode?: EmsaBackgroundMode;
  rolling_radius_px?: number;
  margin_px?: number;
  constrain_bounds?: boolean;
}

export interface HillFitResult {
  kd: number;
  hill_n: number;
  b_min: number;
  b_max: number;
  r_squared: number;
  rmse: number;
  constrained_bounds: boolean;
  converged: boolean;
  iterations: number;
  residuals: number[];
}

export interface EmsaLaneResult {
  lane_index: number;
  x_start: number;
  x_end: number;
  concentration_nm: number;
  bound_y: number;
  unbound_y: number;
  bound_signal: number;
  unbound_signal: number;
  total_signal: number;
  bound_fraction: number;
  fitted_fraction: number;
  residual: number;
  background_per_row: number;
}

export interface EmsaResult {
  width: number;
  height: number;
  light_background: boolean;
  bound_y_center: number;
  unbound_y_center: number;
  bound_y_range: [number, number];
  unbound_y_range: [number, number];
  lanes: EmsaLaneResult[];
  fit: HillFitResult;
  sigcurve_dose_nm: number[];
  sigcurve_response: number[];
  sigcurve_curve_x_nm: number[];
  sigcurve_curve_y: number[];
  result_sha256: string;
}

// ---------------------------------------------------------------------------
// 2. 2D-PAGE / DIGE Spot Matching
// ---------------------------------------------------------------------------

export type DigeAlignmentMode = 'auto_affine' | 'translation_only' | 'none';

export interface DigeParams {
  polarity?: MolbioPolarityMode;
  sigma_min?: number;
  sigma_max?: number;
  num_scales?: number;
  min_snr?: number;
  nms_radius_px?: number;
  max_match_dist_px?: number;
  alignment_mode?: DigeAlignmentMode;
  fold_change_threshold?: number;
}

export interface DigeSpot {
  spot_index: number;
  xy: [number, number];
  sigma_x: number;
  sigma_y: number;
  amplitude: number;
  volume: number;
  cy2_vol: number | null;
  snr: number;
}

export interface DigeMatchedSpot {
  spot_id: number;
  ref_xy: [number, number];
  test_xy: [number, number];
  ref_vol: number;
  test_vol: number;
  cy2_ref_vol: number | null;
  cy2_test_vol: number | null;
  norm_ref_vol: number;
  norm_test_vol: number;
  fold_change: number;
  log2_fc: number;
  match_dist_px: number;
}

export interface DigeAlignmentReport {
  transform: AffineTransform2D;
  translation_dx: number;
  translation_dy: number;
  rotation_deg: number;
  rms_residual_px: number;
}

export interface DigeSummaryStats {
  ref_spot_count: number;
  test_spot_count: number;
  matched_count: number;
  unmatched_ref_count: number;
  unmatched_test_count: number;
  match_rate: number;
  median_match_dist_px: number;
  median_log2_fc: number;
  upregulated_count: number;
  downregulated_count: number;
  cy2_normalized: boolean;
}

export interface DigeResult {
  width: number;
  height: number;
  light_background: boolean;
  alignment: DigeAlignmentReport;
  matched_spots: DigeMatchedSpot[];
  unmatched_ref_spots: DigeSpot[];
  unmatched_test_spots: DigeSpot[];
  summary: DigeSummaryStats;
  result_sha256: string;
}

// ---------------------------------------------------------------------------
// 3. Cytokine / Proteome Array Profiler
// ---------------------------------------------------------------------------

export type DuplicateAxis = 'horizontal' | 'vertical' | 'none';

export interface CytokineGridCorners {
  top_left: [number, number];
  top_right: [number, number];
  bottom_left: [number, number];
  bottom_right?: [number, number] | null;
}

export interface CytokineArrayParams {
  rows: number;
  cols: number;
  spot_radius_px: number;
  bg_ring_inner_pad_px?: number;
  bg_ring_outer_pad_px?: number;
  duplicate_axis?: DuplicateAxis;
  corners?: CytokineGridCorners | null;
  control_corners?: CytokineGridCorners | null;
  positive_ref_spots?: [number, number][];
  negative_ref_spots?: [number, number][];
  analyte_labels?: Record<string, string>;
  polarity?: MolbioPolarityMode;
}

export interface CytokineSpotResult {
  row: number;
  col: number;
  center_x: number;
  center_y: number;
  effective_area_px: number;
  raw_integrated_signal: number;
  bg_ring_median: number;
  net_signal: number;
  is_positive_ref: boolean;
  is_negative_ref: boolean;
}

export interface CytokineAnalyteResult {
  analyte_id: string;
  label: string;
  spot_coords: [number, number][];
  spot_net_signals: number[];
  mean_net_signal: number;
  std_net_signal: number;
  cv_pct: number;
  normalized_signal: number;
  control_mean_net_signal: number | null;
  control_normalized_signal: number | null;
  fold_change: number | null;
  log2_fold_change: number | null;
  is_reference: boolean;
}

export interface CytokineRankingEntry {
  rank: number;
  analyte_id: string;
  label: string;
  fold_change: number;
  log2_fold_change: number;
  normalized_signal: number;
  control_normalized_signal: number;
  cv_pct: number;
}

export interface CytokineArrayResult {
  width: number;
  height: number;
  rows: number;
  cols: number;
  light_background: boolean;
  grid_transform: AffineTransform2D;
  estimated_tilt_deg: number;
  grid_auto_detected: boolean;
  positive_ref_mean: number;
  negative_ref_mean: number;
  control_positive_ref_mean: number | null;
  control_negative_ref_mean: number | null;
  spots: CytokineSpotResult[];
  analytes: CytokineAnalyteResult[];
  rankings: CytokineRankingEntry[];
  median_duplicate_cv_pct: number;
  result_sha256: string;
}

// ---------------------------------------------------------------------------
// 4. TLC Plate Quantifier
// ---------------------------------------------------------------------------

export interface TlcParams {
  y_origin?: number | null;
  y_front?: number | null;
  lane_bounds?: [number, number][] | null;
  expected_lanes?: number | null;
  lane_width_px?: number | null;
  polarity?: MolbioPolarityMode;
  baseline_radius_px?: number;
  min_snr?: number;
  smooth_sigma_px?: number;
  min_spot_area_pct?: number;
  min_rf?: number;
  max_rf?: number;
}

export interface TlcSpot {
  spot_index: number;
  y_px: number;
  rf: number;
  peak_intensity: number;
  integrated_area: number;
  relative_area_pct: number;
  fwhm_px: number;
  snr: number;
  y_start: number;
  y_end: number;
}

export interface TlcLaneResult {
  lane_index: number;
  x_start: number;
  x_end: number;
  total_area: number;
  spot_count: number;
  spots: TlcSpot[];
  profile: number[];
  baseline: number[];
}

export interface TlcResult {
  width: number;
  height: number;
  y_origin: number;
  y_front: number;
  origin_auto_detected: boolean;
  front_auto_detected: boolean;
  migration_span_px: number;
  light_background: boolean;
  lanes: TlcLaneResult[];
  total_spots: number;
  result_sha256: string;
}

// ---------------------------------------------------------------------------
// WASM Exports Interface & Loaders
// ---------------------------------------------------------------------------

export type MolbioPlaneInput = Float64Array | TypedPixelArray | number[];

interface V2MolbioWasmModule {
  run_analyze_emsa_json(
    image: Float64Array,
    width: number,
    height: number,
    params_json: string,
  ): string;
  run_fit_hill_isotherm_json(
    concentrations_nm: Float64Array,
    bound_fractions: Float64Array,
    constrain_bounds: boolean,
  ): string;
  run_analyze_2d_page_dige_json(
    ref_gel: Float64Array,
    test_gel: Float64Array,
    width: number,
    height: number,
    cy2_ref: Float64Array | undefined,
    cy2_test: Float64Array | undefined,
    params_json?: string,
  ): string;
  run_analyze_cytokine_array_json(
    membrane: Float64Array,
    width: number,
    height: number,
    control_membrane: Float64Array | undefined,
    params_json?: string,
  ): string;
  run_analyze_tlc_plate_json(
    image: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
}

let cachedMolbioMod: V2MolbioWasmModule | null = null;

async function ensureMolbioWasm(): Promise<V2MolbioWasmModule> {
  await initPixelogyWasm();
  if (!cachedMolbioMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedMolbioMod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V2MolbioWasmModule;
  }
  return cachedMolbioMod;
}

function toFloat64Array(input: MolbioPlaneInput): Float64Array {
  if (input instanceof Float64Array) {
    return input;
  }
  const out = new Float64Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

export async function runAnalyzeEmsaWasm(
  image: MolbioPlaneInput,
  width: number,
  height: number,
  params: EmsaParams,
): Promise<EmsaResult> {
  const mod = await ensureMolbioWasm();
  const raw = mod.run_analyze_emsa_json(
    toFloat64Array(image),
    width,
    height,
    JSON.stringify(params),
  );
  return JSON.parse(raw) as EmsaResult;
}

export async function runFitHillIsothermWasm(
  concentrationsNm: Float64Array | number[],
  boundFractions: Float64Array | number[],
  constrainBounds = true,
): Promise<HillFitResult> {
  const mod = await ensureMolbioWasm();
  const raw = mod.run_fit_hill_isotherm_json(
    toFloat64Array(concentrationsNm),
    toFloat64Array(boundFractions),
    constrainBounds,
  );
  return JSON.parse(raw) as HillFitResult;
}

export async function runAnalyze2dPageDigeWasm(
  refGel: MolbioPlaneInput,
  testGel: MolbioPlaneInput,
  width: number,
  height: number,
  options?: {
    cy2Ref?: MolbioPlaneInput;
    cy2Test?: MolbioPlaneInput;
    params?: DigeParams;
  },
): Promise<DigeResult> {
  const mod = await ensureMolbioWasm();
  const raw = mod.run_analyze_2d_page_dige_json(
    toFloat64Array(refGel),
    toFloat64Array(testGel),
    width,
    height,
    options?.cy2Ref ? toFloat64Array(options.cy2Ref) : undefined,
    options?.cy2Test ? toFloat64Array(options.cy2Test) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as DigeResult;
}

export async function runAnalyzeCytokineArrayWasm(
  membrane: MolbioPlaneInput,
  width: number,
  height: number,
  params: CytokineArrayParams,
  controlMembrane?: MolbioPlaneInput,
): Promise<CytokineArrayResult> {
  const mod = await ensureMolbioWasm();
  const raw = mod.run_analyze_cytokine_array_json(
    toFloat64Array(membrane),
    width,
    height,
    controlMembrane ? toFloat64Array(controlMembrane) : undefined,
    JSON.stringify(params),
  );
  return JSON.parse(raw) as CytokineArrayResult;
}

export async function runAnalyzeTlcPlateWasm(
  image: MolbioPlaneInput,
  width: number,
  height: number,
  params?: TlcParams,
): Promise<TlcResult> {
  const mod = await ensureMolbioWasm();
  const raw = mod.run_analyze_tlc_plate_json(
    toFloat64Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as TlcResult;
}
