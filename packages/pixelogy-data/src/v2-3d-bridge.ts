/**
 * Dedicated TypeScript WASM bridge for Wave V2-2 Track 2A 3D compute engines:
 * - Richardson–Lucy 2D & 3D Deconvolution (Gaussian & Gibson–Lanni PSF, TV regularization)
 * - 3D Object Segmentation & MorphoLibJ-Style 3D Metrics
 * - Multi-Scale 2D & 3D Frangi Vesselness / Tubeness
 */

import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

export type BoundaryMode = 'reflective' | 'reflective_taper' | 'zero_pad' | 'periodic';

export interface GibsonLanniPsfParams {
  size_x?: number;
  size_y?: number;
  size_z?: number;
  na?: number;
  wavelength_nm?: number;
  ni?: number;
  ni0?: number;
  ns?: number;
  ng?: number;
  ng0?: number;
  tg_um?: number;
  tg0_um?: number;
  ti0_um?: number;
  particle_depth_um?: number;
  dx_um?: number;
  dy_um?: number;
  dz_um?: number;
  num_pupil_samples?: number;
}

export type PsfSpec =
  | {
      kind: 'gaussian2d';
      size_x: number;
      size_y: number;
      sigma_x: number;
      sigma_y: number;
    }
  | {
      kind: 'gaussian3d';
      size_x: number;
      size_y: number;
      size_z: number;
      sigma_x: number;
      sigma_y: number;
      sigma_z: number;
    }
  | ({ kind: 'gibson_lanni3d' } & GibsonLanniPsfParams);

export interface DeconvParams {
  iterations?: number;
  tv_lambda?: number;
  tv_eps?: number;
  epsilon?: number;
  boundary?: BoundaryMode;
  voxel_size_um?: [number, number, number];
  stop_rel_tol?: number;
}

export interface DeconvIterationMetric {
  iteration: number;
  relative_change: number;
  residual_l2: number;
  peak_intensity: number;
  flux_ratio: number;
}

export interface DeconvReport {
  width: number;
  height: number;
  depth: number;
  iterations_run: number;
  flux_input: number;
  flux_output: number;
  flux_relative_error: number;
  initial_peak: number;
  final_peak: number;
  sharpening_ratio: number;
  history: DeconvIterationMetric[];
  restored_sha256: string;
}

export interface DeconvWasmResult {
  report: DeconvReport;
  restoredF32: Float32Array;
  restoredF64: Float64Array;
}

export type Connectivity3d = 'six' | 'twenty_six';
export type ThresholdMethod3d = 'otsu' | 'yen' | 'triangle' | 'li';

export interface Objects3dParams {
  voxel_size_um?: [number, number, number];
  threshold_method?: ThresholdMethod3d;
  manual_threshold?: number | null;
  use_watershed?: boolean;
  h_maxima_h_um?: number;
  edt_smooth_sigma_vox?: number;
  connectivity?: Connectivity3d;
  min_voxel_count?: number;
  fallback_unseeded_components?: boolean;
}

export interface Object3dMetrics {
  label_id: number;
  voxel_count: number;
  volume_um3: number;
  surface_area_um2: number;
  sphericity: number;
  equiv_diameter_um: number;
  centroid_um: [number, number, number];
  bbox: [number, number, number, number, number, number];
  principal_radii_um: [number, number, number];
  elongation: number;
  flatness: number;
  mean_intensity: number;
  max_intensity: number;
  min_intensity: number;
  integrated_intensity: number;
}

export interface Objects3dReport {
  width: number;
  height: number;
  depth: number;
  voxel_size_um: [number, number, number];
  threshold_used: number;
  object_count: number;
  objects: Object3dMetrics[];
  labels_sha256: string;
}

export interface Objects3dWasmResult {
  report: Objects3dReport;
  labels: Uint32Array;
}

export type VesselPolarity = 'bright_tubes' | 'dark_tubes';

export interface FrangiParams {
  sigmas?: number[];
  alpha?: number;
  beta?: number;
  gamma?: number | null;
  polarity?: VesselPolarity;
  voxel_size_um?: [number, number, number];
}

export interface VesselnessReport {
  width: number;
  height: number;
  depth: number;
  scales_evaluated: number[];
  auto_c_per_scale: number[];
  max_response: number;
  mean_response: number;
  vesselness_sha256: string;
  best_scale_sha256: string;
}

export interface VesselnessWasmResult {
  report: VesselnessReport;
  vesselness: Float32Array;
  bestScale: Float32Array;
}

interface WasmDeconvHandle {
  width(): number;
  height(): number;
  depth(): number;
  restored_f32(): Float32Array;
  restored_f64(): Float64Array;
  report_json(): string;
  free(): void;
}

interface WasmObjects3dHandle {
  width(): number;
  height(): number;
  depth(): number;
  object_count(): number;
  labels_u32(): Uint32Array;
  report_json(): string;
  free(): void;
}

interface WasmVesselnessHandle {
  width(): number;
  height(): number;
  depth(): number;
  vesselness_f32(): Float32Array;
  best_scale_f32(): Float32Array;
  report_json(): string;
  free(): void;
}

interface V2_3dWasmModule {
  run_deconv_2d_wasm(
    image: Float64Array,
    width: number,
    height: number,
    psf_spec_json: string,
    params_json?: string,
  ): WasmDeconvHandle;
  run_deconv_3d_wasm(
    volume: Float64Array,
    width: number,
    height: number,
    depth: number,
    psf_spec_json: string,
    params_json?: string,
  ): WasmDeconvHandle;
  run_deconv_custom_psf_wasm(
    volume: Float64Array,
    width: number,
    height: number,
    depth: number,
    psf: Float64Array,
    psf_w: number,
    psf_h: number,
    psf_d: number,
    params_json?: string,
  ): WasmDeconvHandle;
  generate_gibson_lanni_psf_3d_f32(params_json?: string): Float32Array;
  run_segment_objects_3d_wasm(
    volume: Float64Array,
    width: number,
    height: number,
    depth: number,
    params_json?: string,
  ): WasmObjects3dHandle;
  run_measure_objects_3d_json(
    labels: Uint32Array,
    intensity: Float64Array | undefined,
    width: number,
    height: number,
    depth: number,
    dx_um: number,
    dy_um: number,
    dz_um: number,
  ): string;
  run_frangi_vesselness_2d_wasm(
    image: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmVesselnessHandle;
  run_frangi_vesselness_3d_wasm(
    volume: Float64Array,
    width: number,
    height: number,
    depth: number,
    params_json?: string,
  ): WasmVesselnessHandle;
}

let cachedV2Mod: V2_3dWasmModule | null = null;

async function ensureV2_3dWasm(): Promise<V2_3dWasmModule> {
  await initPixelogyWasm();
  if (!cachedV2Mod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedV2Mod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V2_3dWasmModule;
  }
  return cachedV2Mod;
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

function extractDeconvHandle(handle: WasmDeconvHandle): DeconvWasmResult {
  try {
    const report = JSON.parse(handle.report_json()) as DeconvReport;
    return {
      report,
      restoredF32: handle.restored_f32(),
      restoredF64: handle.restored_f64(),
    };
  } finally {
    handle.free();
  }
}

export async function runDeconv2dWasm(
  image: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  psfSpec: PsfSpec,
  params?: DeconvParams,
): Promise<DeconvWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_deconv_2d_wasm(
    toFloat64Array(image),
    width,
    height,
    JSON.stringify(psfSpec),
    params ? JSON.stringify(params) : undefined,
  );
  return extractDeconvHandle(handle);
}

export async function runDeconv3dWasm(
  volume: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  depth: number,
  psfSpec: PsfSpec,
  params?: DeconvParams,
): Promise<DeconvWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_deconv_3d_wasm(
    toFloat64Array(volume),
    width,
    height,
    depth,
    JSON.stringify(psfSpec),
    params ? JSON.stringify(params) : undefined,
  );
  return extractDeconvHandle(handle);
}

export async function runDeconvCustomPsfWasm(
  volume: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  depth: number,
  psf: Float64Array | TypedPixelArray | number[],
  psfW: number,
  psfH: number,
  psfD: number,
  params?: DeconvParams,
): Promise<DeconvWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_deconv_custom_psf_wasm(
    toFloat64Array(volume),
    width,
    height,
    depth,
    toFloat64Array(psf),
    psfW,
    psfH,
    psfD,
    params ? JSON.stringify(params) : undefined,
  );
  return extractDeconvHandle(handle);
}

export async function generateGibsonLanniPsf3dWasm(
  params?: GibsonLanniPsfParams,
): Promise<Float32Array> {
  const mod = await ensureV2_3dWasm();
  return mod.generate_gibson_lanni_psf_3d_f32(params ? JSON.stringify(params) : undefined);
}

export async function runSegmentObjects3dWasm(
  volume: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  depth: number,
  params?: Objects3dParams,
): Promise<Objects3dWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_segment_objects_3d_wasm(
    toFloat64Array(volume),
    width,
    height,
    depth,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as Objects3dReport;
    return {
      report,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runMeasureObjects3dWasm(
  labels: Uint32Array | number[],
  width: number,
  height: number,
  depth: number,
  voxelSizeUm: [number, number, number] = [1.0, 1.0, 1.0],
  intensity?: Float64Array | TypedPixelArray | number[],
): Promise<Object3dMetrics[]> {
  const mod = await ensureV2_3dWasm();
  const raw = mod.run_measure_objects_3d_json(
    toUint32Array(labels),
    intensity ? toFloat64Array(intensity) : undefined,
    width,
    height,
    depth,
    voxelSizeUm[0],
    voxelSizeUm[1],
    voxelSizeUm[2],
  );
  return JSON.parse(raw) as Object3dMetrics[];
}

export async function runFrangiVesselness2dWasm(
  image: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: FrangiParams,
): Promise<VesselnessWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_frangi_vesselness_2d_wasm(
    toFloat64Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as VesselnessReport;
    return {
      report,
      vesselness: handle.vesselness_f32(),
      bestScale: handle.best_scale_f32(),
    };
  } finally {
    handle.free();
  }
}

export async function runFrangiVesselness3dWasm(
  volume: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  depth: number,
  params?: FrangiParams,
): Promise<VesselnessWasmResult> {
  const mod = await ensureV2_3dWasm();
  const handle = mod.run_frangi_vesselness_3d_wasm(
    toFloat64Array(volume),
    width,
    height,
    depth,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as VesselnessReport;
    return {
      report,
      vesselness: handle.vesselness_f32(),
      bestScale: handle.best_scale_f32(),
    };
  } finally {
    handle.free();
  }
}
