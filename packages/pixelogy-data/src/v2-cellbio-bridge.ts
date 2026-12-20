/**
 * Dedicated TypeScript WASM bridge for Wave V2-3 Track 3C Cell Biology & Cytogenetics engines:
 * - RNAscope / smFISH / DNA-FISH Dots-per-Cell (HER2/CEP17 & Break-Apart, RUO)
 * - Comet Assay — Single-Cell DNA Damage (% Tail DNA, Tail Length, Olive Tail Moment)
 * - FRAP — Fluorescence Recovery After Photobleaching (Phair double normalization + LM single/bi-exp)
 */

import type { SigCurveTable } from './schemas/bridges.js';
import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

// ---------------------------------------------------------------------------
// 1. RNAscope / smFISH / DNA-FISH Types
// ---------------------------------------------------------------------------

export interface FishDotsParams {
  pixel_size_um?: number;
  sigma_min_px?: number;
  sigma_max_px?: number;
  num_scales?: number;
  min_snr?: number;
  min_intensity?: number;
  nms_radius_px?: number;
  break_apart_threshold_um?: number;
  amplification_ratio_threshold?: number;
  amplification_copy_threshold?: number;
  polysomy_secondary_threshold?: number;
}

export interface FishPunctum {
  x: number;
  y: number;
  x_um: number;
  y_um: number;
  sigma_px: number;
  amplitude: number;
  background: number;
  snr: number;
  r_squared: number;
  cell_id: number;
}

export interface CellFishResult {
  cell_id: number;
  area_px: number;
  area_um2: number;
  centroid_x: number;
  centroid_y: number;
  primary_dot_count: number;
  secondary_dot_count: number | null;
  rnascope_bin: number;
  dual_probe_ratio: number | null;
  pair_distances_um: number[];
  mean_pair_distance_um: number | null;
  max_pair_distance_um: number | null;
  split_pair_count: number;
  is_rearranged: boolean;
}

export interface DualProbeFishSummary {
  ruo_notice: string;
  total_primary_dots: number;
  total_secondary_dots: number;
  mean_primary_per_cell: number;
  mean_secondary_per_cell: number;
  her2_cep17_total_ratio: number | null;
  her2_cep17_per_cell_mean_ratio: number | null;
  amplification_flag: boolean;
  polysomy_flag: boolean;
  research_classification: string;
  break_apart_threshold_um: number;
  mean_pair_distance_um: number | null;
  median_pair_distance_um: number | null;
  rearranged_cell_count: number;
  evaluable_break_apart_cells: number;
  rearranged_cell_pct: number;
}

export interface FishDotsReport {
  ruo_notice: string;
  width: number;
  height: number;
  pixel_size_um: number;
  cell_count: number;
  total_primary_dots_in_cells: number;
  unassigned_primary_dots: number;
  total_secondary_dots_in_cells: number | null;
  unassigned_secondary_dots: number | null;
  mean_dots_per_cell: number;
  median_dots_per_cell: number;
  rnascope_bin_counts: [number, number, number, number, number];
  rnascope_bin_percentages: [number, number, number, number, number];
  rnascope_h_score: number;
  dual_probe: DualProbeFishSummary | null;
  cells: CellFishResult[];
  primary_puncta: FishPunctum[];
  secondary_puncta: FishPunctum[] | null;
  report_sha256: string;
}

// ---------------------------------------------------------------------------
// 2. Comet Assay Types
// ---------------------------------------------------------------------------

export type CometTailDirection = 'right' | 'left' | 'auto';

export interface CometAssayParams {
  pixel_size_um?: number;
  tail_direction?: CometTailDirection;
  manual_threshold?: number | null;
  threshold_sigma?: number;
  min_signal_fraction?: number;
  min_comet_area_px?: number;
  max_comet_area_px?: number;
  min_peak_snr?: number;
  exclude_border_comets?: boolean;
  border_margin_px?: number;
}

export interface CometMetrics {
  comet_id: number;
  bbox: [number, number, number, number];
  area_px: number;
  local_background: number;
  head_center_xy: [number, number];
  tail_center_xy: [number, number];
  head_radius_px: number;
  total_dna: number;
  head_dna: number;
  tail_dna: number;
  head_dna_pct: number;
  tail_dna_pct: number;
  tail_length_px: number;
  tail_length_um: number;
  tail_moment: number;
  olive_tail_moment: number;
  skewness_x: number;
}

export interface CohortMetricSummary {
  mean: number;
  std_dev: number;
  median: number;
  q25: number;
  q75: number;
  iqr: number;
  min: number;
  max: number;
}

export interface CometCohortSummary {
  tail_dna_pct: CohortMetricSummary;
  head_dna_pct: CohortMetricSummary;
  tail_length_um: CohortMetricSummary;
  tail_moment: CohortMetricSummary;
  olive_tail_moment: CohortMetricSummary;
}

export interface CometAssayReport {
  width: number;
  height: number;
  pixel_size_um: number;
  requested_tail_direction: CometTailDirection;
  resolved_tail_direction: CometTailDirection;
  threshold_used: number;
  global_background: number;
  comet_count: number;
  rejected_border_count: number;
  rejected_debris_count: number;
  comets: CometMetrics[];
  cohort_summary: CometCohortSummary | null;
  labels_sha256: string;
  report_sha256: string;
}

export interface CometAssayWasmResult {
  report: CometAssayReport;
  labels: Uint32Array;
}

// ---------------------------------------------------------------------------
// 3. FRAP Types
// ---------------------------------------------------------------------------

export type FrapModelKind = 'single_exponential' | 'bi_exponential';

export interface FrapParams {
  bleach_frame_idx?: number;
  full_scale_normalize?: boolean;
  max_iterations?: number;
  convergence_tol?: number;
}

export interface SingleExpFit {
  i_post: number;
  amplitude: number;
  k_per_s: number;
  mobile_fraction: number;
  immobile_fraction: number;
  t_half_s: number;
  r_squared: number;
  rmse: number;
  rss: number;
  aicc: number;
  fitted_post_bleach: number[];
  iterations: number;
}

export interface BiExpFit {
  i_post: number;
  a1: number;
  k1_per_s: number;
  a2: number;
  k2_per_s: number;
  fast_fraction: number;
  slow_fraction: number;
  mobile_fraction: number;
  immobile_fraction: number;
  t_half_s: number;
  t_half_fast_s: number;
  t_half_slow_s: number;
  r_squared: number;
  rmse: number;
  rss: number;
  aicc: number;
  fitted_post_bleach: number[];
  iterations: number;
}

export interface FrapReport {
  frame_count: number;
  bleach_frame_idx: number;
  bleach_time_s: number;
  full_scale_normalized_mode: boolean;
  used_reference_correction: boolean;
  used_background_subtraction: boolean;
  pre_bleach_mean_bleach: number;
  pre_bleach_mean_reference: number | null;
  bleach_depth_fraction: number;
  time_s: number[];
  post_bleach_time_s: number[];
  raw_bleach: number[];
  raw_reference: number[] | null;
  raw_background: number[] | null;
  double_normalized: number[];
  full_scale_normalized: number[];
  single_exp: SingleExpFit;
  bi_exp: BiExpFit;
  preferred_model: FrapModelKind;
  delta_aicc: number;
  mobile_fraction: number;
  immobile_fraction: number;
  t_half_s: number;
  fitted_curve: (number | null)[];
  sigcurve_table: SigCurveTable;
  report_sha256: string;
}

// ---------------------------------------------------------------------------
// Internal WASM Module Binding
// ---------------------------------------------------------------------------

interface WasmCometAssayHandle {
  width(): number;
  height(): number;
  comet_count(): number;
  labels_u32(): Uint32Array;
  report_json(): string;
  free(): void;
}

interface V2CellbioWasmModule {
  run_fish_dots_json(
    label_mask: Uint32Array,
    primary_probe: Float32Array,
    secondary_probe: Float32Array | undefined,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_comet_assay_wasm(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmCometAssayHandle;
  run_frap_traces_json(
    time_s: Float64Array,
    bleach: Float64Array,
    reference: Float64Array | undefined,
    background: Float64Array | undefined,
    params_json?: string,
  ): string;
  run_frap_stack_json(
    frames_f32: Float32Array,
    frames: number,
    width: number,
    height: number,
    time_s: Float64Array,
    bleach_mask: Uint8Array,
    reference_mask: Uint8Array | undefined,
    background_mask: Uint8Array | undefined,
    params_json?: string,
  ): string;
}

let cachedCellbioMod: V2CellbioWasmModule | null = null;

async function ensureV2CellbioWasm(): Promise<V2CellbioWasmModule> {
  await initPixelogyWasm();
  if (!cachedCellbioMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedCellbioMod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V2CellbioWasmModule;
  }
  return cachedCellbioMod;
}

function toFloat32Array(input: Float32Array | Float64Array | TypedPixelArray | number[]): Float32Array {
  if (input instanceof Float32Array) {
    return input;
  }
  const out = new Float32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

function toFloat64Array(input: Float64Array | TypedPixelArray | number[]): Float64Array {
  if (input instanceof Float64Array) {
    return input;
  }
  const out = new Float64Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

function toUint32Array(input: Uint32Array | number[]): Uint32Array {
  if (input instanceof Uint32Array) {
    return input;
  }
  const out = new Uint32Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i]!;
  }
  return out;
}

function toMaskUint8Array(input: Uint8Array | boolean[] | number[]): Uint8Array {
  if (input instanceof Uint8Array) {
    return input;
  }
  const out = new Uint8Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i] ? 1 : 0;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Public TypeScript Bridge Functions
// ---------------------------------------------------------------------------

export async function runFishDotsWasm(
  labelMask: Uint32Array | number[],
  primaryProbe: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  options?: {
    secondaryProbe?: Float32Array | Float64Array | TypedPixelArray | number[];
    params?: FishDotsParams;
  },
): Promise<FishDotsReport> {
  const mod = await ensureV2CellbioWasm();
  const raw = mod.run_fish_dots_json(
    toUint32Array(labelMask),
    toFloat32Array(primaryProbe),
    options?.secondaryProbe ? toFloat32Array(options.secondaryProbe) : undefined,
    width,
    height,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as FishDotsReport;
}

export async function runCometAssayWasm(
  image: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: CometAssayParams,
): Promise<CometAssayWasmResult> {
  const mod = await ensureV2CellbioWasm();
  const handle = mod.run_comet_assay_wasm(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as CometAssayReport;
    return {
      report,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runFrapTracesWasm(
  timeS: Float64Array | number[],
  bleach: Float64Array | number[],
  options?: {
    reference?: Float64Array | number[];
    background?: Float64Array | number[];
    params?: FrapParams;
  },
): Promise<FrapReport> {
  const mod = await ensureV2CellbioWasm();
  const raw = mod.run_frap_traces_json(
    toFloat64Array(timeS),
    toFloat64Array(bleach),
    options?.reference ? toFloat64Array(options.reference) : undefined,
    options?.background ? toFloat64Array(options.background) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as FrapReport;
}

export async function runFrapStackWasm(
  framesF32: Float32Array | Float64Array | TypedPixelArray | number[],
  frames: number,
  width: number,
  height: number,
  timeS: Float64Array | number[],
  bleachMask: Uint8Array | boolean[] | number[],
  options?: {
    referenceMask?: Uint8Array | boolean[] | number[];
    backgroundMask?: Uint8Array | boolean[] | number[];
    params?: FrapParams;
  },
): Promise<FrapReport> {
  const mod = await ensureV2CellbioWasm();
  const raw = mod.run_frap_stack_json(
    toFloat32Array(framesF32),
    frames,
    width,
    height,
    toFloat64Array(timeS),
    toMaskUint8Array(bleachMask),
    options?.referenceMask ? toMaskUint8Array(options.referenceMask) : undefined,
    options?.backgroundMask ? toMaskUint8Array(options.backgroundMask) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as FrapReport;
}
