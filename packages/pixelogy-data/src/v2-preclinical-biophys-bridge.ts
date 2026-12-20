/**
 * Dedicated TypeScript WASM bridge for Wave V2-4 Track 4C engines:
 * - Preclinical 3D & In Vivo Suite (RUO):
 *   - IVIS Bioluminescence / Fluorescence Radiance & Photon Flux (`runIvisFluxWasm`)
 *   - Micro-CT 3D Bone Morphometry (`runMicroCtBoneWasm`)
 *   - 3D DICOM/NIfTI Tumor Volume & RECIST 3D (`runTumorVolume3dWasm`)
 * - Biophysics — FLIM & SMLM Suite:
 *   - FLIM Phasor Plot Analysis & 2-Component Tie-Line Unmixing (`runFlimPhasorWasm`)
 *   - FLIM TCSPC Single & Bi-Exponential Decay Fitting (`runFlimDecayWasm`)
 *   - SMLM Spatial-Grid 2D/3D DBSCAN Clustering (`runSmlmDbscanWasm`)
 *   - SMLM Fourier Ring Correlation Resolution (`runSmlmFrcWasm`)
 */

import type { SigCurveTable } from './schemas/bridges.js';
import type { ThresholdMethod3d } from './v2-3d-bridge.js';
import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

// ---------------------------------------------------------------------------
// 1. Preclinical 3D & In Vivo Types (All Reports Carry Mandatory RUO Notice)
// ---------------------------------------------------------------------------

export type BinningReadoutMode = 'sum' | 'average';
export type IvisEmissionGeometry = 'isotropic4_pi' | 'lambertian_hemisphere_pi';

export type IvisInputCalibration =
  | { mode: 'direct_radiance' }
  | {
      mode: 'raw_counts';
      exposure_s: number;
      binning?: number;
      f_stop?: number;
      efficiency?: number;
      dark_offset_counts?: number;
      binning_mode?: BinningReadoutMode;
    };

export type IvisRoiGeometry =
  | { shape: 'circle'; cx: number; cy: number; radius_px: number }
  | { shape: 'ellipse'; cx: number; cy: number; rx_px: number; ry_px: number }
  | { shape: 'rect'; x: number; y: number; width: number; height: number }
  | { shape: 'polygon'; vertices: [number, number][] };

export interface IvisRoiSpec {
  id: string;
  label?: string;
  group?: string | null;
  is_background?: boolean;
  geometry: IvisRoiGeometry;
}

export interface IvisFluxParams {
  fov_cm?: number;
  fov_height_cm?: number | null;
  calibration?: IvisInputCalibration;
  emission_geometry?: IvisEmissionGeometry;
  manual_background_radiance?: number | null;
  clamp_negative_radiance?: boolean;
  rois: IvisRoiSpec[];
}

export interface IvisRoiMetrics {
  id: string;
  label: string;
  group: string | null;
  is_background: boolean;
  pixel_count: number;
  area_cm2: number;
  total_flux_p_s: number;
  average_radiance: number;
  max_radiance: number;
  min_radiance: number;
  std_radiance: number;
  net_average_radiance: number;
  net_total_flux_p_s: number;
  sbr: number;
  cnr: number;
}

export interface IvisCohortGroupSummary {
  group: string;
  roi_count: number;
  mean_total_flux_p_s: number;
  std_total_flux_p_s: number;
  mean_net_flux_p_s: number;
  std_net_flux_p_s: number;
  median_net_flux_p_s: number;
  mean_average_radiance: number;
  std_average_radiance: number;
}

export interface IvisFluxReport {
  ruo_notice: string;
  width: number;
  height: number;
  fov_cm: number;
  fov_height_cm: number;
  pixel_size_x_cm: number;
  pixel_size_y_cm: number;
  pixel_area_cm2: number;
  solid_angle_sr: number;
  counts_to_radiance_factor: number;
  lens_solid_angle_sr: number | null;
  background_radiance: number;
  background_std_radiance: number;
  background_pixel_count: number;
  rois: IvisRoiMetrics[];
  cohort_groups: IvisCohortGroupSummary[];
  sigcurve_table: SigCurveTable;
  report_sha256: string;
}

export interface BmdPhantomPoint {
  hu: number;
  density_mg_ha_cm3: number;
}

export interface MicroCtBoneParams {
  voxel_size_um?: [number, number, number];
  threshold_method?: ThresholdMethod3d;
  manual_hu_threshold?: number | null;
  exclude_voi_boundary_from_surface?: boolean;
  bmd_phantom_points?: BmdPhantomPoint[];
}

export interface MicroCtBoneReport {
  ruo_notice: string;
  width: number;
  height: number;
  depth: number;
  voxel_size_um: [number, number, number];
  threshold_used_hu: number;
  tv_voxel_count: number;
  bv_voxel_count: number;
  marrow_voxel_count: number;
  tv_mm3: number;
  bv_mm3: number;
  bv_tv_pct: number;
  bs_mm2: number;
  bs_bv_per_mm: number;
  bs_tv_per_mm: number;
  tb_th_um: number;
  tb_th_sd_um: number;
  tb_sp_um: number;
  tb_sp_sd_um: number;
  tb_n_per_mm: number;
  mean_hu_voi: number;
  mean_hu_bone: number;
  bmd_mg_ha_cm3: number | null;
  tmd_mg_ha_cm3: number | null;
  bmd_calibration_slope: number | null;
  bmd_calibration_intercept: number | null;
  bmd_calibration_r2: number | null;
  report_sha256: string;
}

export interface TumorVolume3dParams {
  voxel_size_mm?: [number, number, number];
  necrosis_threshold?: number | null;
  relative_necrosis_fraction?: number | null;
}

export interface TumorVolume3dReport {
  ruo_notice: string;
  width: number;
  height: number;
  depth: number;
  voxel_size_mm: [number, number, number];
  voxel_count: number;
  volume_mm3: number;
  surface_area_mm2: number;
  sphericity: number;
  equiv_diameter_mm: number;
  recist_3d_longest_diameter_mm: number;
  recist_3d_endpoints_mm: [[number, number, number], [number, number, number]];
  recist_axial_longest_diameter_mm: number;
  recist_axial_slice_z: number;
  centroid_mm: [number, number, number];
  bbox_vox: [number, number, number, number, number, number];
  principal_diameters_mm: [number, number, number];
  mean_intensity: number;
  median_intensity: number;
  std_intensity: number;
  min_intensity: number;
  max_intensity: number;
  p10_intensity: number;
  p90_intensity: number;
  necrosis_threshold_used: number | null;
  necrosis_voxel_count: number;
  necrosis_volume_mm3: number;
  necrosis_core_fraction: number;
  report_sha256: string;
}

// ---------------------------------------------------------------------------
// 2. Biophysics — FLIM & SMLM Types
// ---------------------------------------------------------------------------

export interface FlimPhasorParams {
  freq_mhz?: number;
  harmonic?: number;
  dt_ns?: number | null;
  reference_tau_ns?: number;
  background_per_bin?: number;
  min_photons?: number;
  semicircle_tolerance?: number;
  two_component_tau_ns?: [number, number] | null;
}

export interface FlimTwoComponentSummary {
  tau1_ns: number;
  tau2_ns: number;
  component1_phasor: [number, number];
  component2_phasor: [number, number];
  mean_component1_fraction: number;
  mean_component2_fraction: number;
  mean_component1_molar_fraction: number;
  mean_tie_line_distance: number;
}

export interface FlimPhasorSummaryReport {
  width: number;
  height: number;
  time_bins: number;
  freq_mhz: number;
  harmonic: number;
  omega_rad_per_ns: number;
  dt_ns: number;
  irf_calibrated: boolean;
  irf_phase_shift_rad: number;
  irf_modulation_scale: number;
  valid_pixel_count: number;
  mean_g: number;
  mean_s: number;
  photon_weighted_g: number;
  photon_weighted_s: number;
  mean_tau_phi_ns: number;
  mean_tau_m_ns: number;
  median_tau_phi_ns: number;
  median_tau_m_ns: number;
  mean_semicircle_distance: number;
  fraction_inside_semicircle: number;
  fraction_on_semicircle: number;
  two_component: FlimTwoComponentSummary | null;
  report_sha256: string;
}

export interface FlimPhasorWasmResult {
  report: FlimPhasorSummaryReport;
  gMap: Float64Array;
  sMap: Float64Array;
  tauPhiMapNs: Float64Array;
  tauMMapNs: Float64Array;
  semicircleDistMap: Float64Array;
  intensityMap: Float64Array;
  validMask: Uint8Array;
  component1FractionMap: Float64Array | null;
  component1MolarFractionMap: Float64Array | null;
  tieLineDistanceMap: Float64Array | null;
}

export type FlimDecayWeighting = 'poisson' | 'uniform';
export type FlimDecayModelKind = 'single_exponential' | 'bi_exponential';

export interface FlimDecayParams {
  weighting?: FlimDecayWeighting;
  fit_start_idx?: number | null;
  auto_trim_to_peak?: boolean;
  non_negative_background?: boolean;
  max_iterations?: number;
  convergence_tol?: number;
}

export interface FlimSingleExpFit {
  amplitude: number;
  tau_ns: number;
  background: number;
  reduced_chi2: number;
  r_squared: number;
  wrss: number;
  aicc: number;
  fitted: number[];
  iterations: number;
}

export interface FlimBiExpFit {
  a1: number;
  tau1_ns: number;
  a2: number;
  tau2_ns: number;
  background: number;
  alpha1: number;
  alpha2: number;
  intensity_fraction1: number;
  intensity_fraction2: number;
  tau_amp_ns: number;
  tau_int_ns: number;
  reduced_chi2: number;
  r_squared: number;
  wrss: number;
  aicc: number;
  fitted: number[];
  iterations: number;
}

export interface FlimDecayReport {
  sample_count: number;
  fit_start_idx: number;
  t0_ns: number;
  weighting: FlimDecayWeighting;
  single_exp: FlimSingleExpFit;
  bi_exp: FlimBiExpFit;
  preferred_model: FlimDecayModelKind;
  delta_aicc: number;
  tau_amp_ns: number;
  tau_int_ns: number;
  reduced_chi2: number;
  r_squared: number;
  report_sha256: string;
}

export interface SmlmDbscanParams {
  eps_nm?: number;
  min_pts?: number;
  use_3d?: boolean;
}

export interface SmlmClusterMetrics {
  cluster_id: number;
  localization_count: number;
  centroid_nm: [number, number, number];
  radius_of_gyration_nm: number;
  convex_hull_area_nm2: number;
  convex_hull_perimeter_nm: number;
  density_per_nm2: number;
  density_per_um2: number;
  equivalent_diameter_nm: number;
}

export interface SmlmDbscanSummaryReport {
  eps_nm: number;
  min_pts: number;
  use_3d: boolean;
  total_localizations: number;
  valid_localizations: number;
  invalid_localizations: number;
  clustered_localizations: number;
  noise_localizations: number;
  clustered_pct: number;
  cluster_count: number;
  mean_cluster_size: number;
  median_cluster_size: number;
  mean_radius_of_gyration_nm: number;
  mean_convex_hull_area_nm2: number;
  clusters: SmlmClusterMetrics[];
  report_sha256: string;
}

export interface SmlmDbscanWasmResult {
  report: SmlmDbscanSummaryReport;
  clusterLabels: Uint32Array;
}

export interface SmlmFrcParams {
  pixel_size_nm?: number;
  grid_size?: number | null;
  max_grid_size?: number;
  threshold?: number;
  seed?: number;
  num_splits?: number;
  smooth_curve?: boolean;
  tukey_taper_fraction?: number;
}

export interface FrcCurvePoint {
  ring_index: number;
  spatial_freq_per_nm: number;
  scale_nm: number;
  frc: number;
  frc_smoothed: number;
  bin_count: number;
}

export interface SmlmFrcReport {
  valid_localizations: number;
  invalid_localizations: number;
  half_a_count: number;
  half_b_count: number;
  num_splits: number;
  seed: number;
  grid_size: number;
  pixel_size_nm: number;
  fov_nm: number;
  threshold: number;
  resolution_nm: number;
  cutoff_frequency_per_nm: number;
  nyquist_resolution_nm: number;
  nyquist_limited: boolean;
  threshold_crossed: boolean;
  curve: FrcCurvePoint[];
  report_sha256: string;
}

// ---------------------------------------------------------------------------
// Internal WASM Module Bindings
// ---------------------------------------------------------------------------

interface WasmFlimPhasorHandle {
  width(): number;
  height(): number;
  g_map_f64(): Float64Array;
  s_map_f64(): Float64Array;
  tau_phi_map_f64(): Float64Array;
  tau_m_map_f64(): Float64Array;
  semicircle_dist_map_f64(): Float64Array;
  intensity_map_f64(): Float64Array;
  valid_mask_u8(): Uint8Array;
  component1_fraction_map_f64(): Float64Array | undefined;
  component1_molar_fraction_map_f64(): Float64Array | undefined;
  tie_line_distance_map_f64(): Float64Array | undefined;
  report_json(): string;
  free(): void;
}

interface WasmSmlmDbscanHandle {
  cluster_count(): number;
  cluster_labels_u32(): Uint32Array;
  report_json(): string;
  free(): void;
}

interface V2PreclinBiophysWasmModule {
  run_ivis_flux_json(
    image: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_micro_ct_bone_json(
    volume_hu: Float64Array,
    voi_mask: Uint8Array | undefined,
    width: number,
    height: number,
    depth: number,
    params_json?: string,
  ): string;
  run_3d_tumor_volume_json(
    volume: Float64Array,
    tumor_mask: Uint8Array,
    width: number,
    height: number,
    depth: number,
    params_json?: string,
  ): string;
  run_flim_phasor_wasm(
    decay_stack: Float64Array,
    time_bins: number,
    width: number,
    height: number,
    reference_decay: Float64Array | undefined,
    params_json?: string,
  ): WasmFlimPhasorHandle;
  run_flim_decay_json(
    time_ns: Float64Array,
    counts: Float64Array,
    params_json?: string,
  ): string;
  run_smlm_dbscan_wasm(
    x_nm: Float64Array,
    y_nm: Float64Array,
    z_nm: Float64Array | undefined,
    params_json?: string,
  ): WasmSmlmDbscanHandle;
  run_smlm_frc_json(
    x_nm: Float64Array,
    y_nm: Float64Array,
    params_json?: string,
  ): string;
}

let cachedMod: V2PreclinBiophysWasmModule | null = null;

async function ensureV2PreclinBiophysWasm(): Promise<V2PreclinBiophysWasmModule> {
  await initPixelogyWasm();
  if (!cachedMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedMod = (await import(/* @vite-ignore */ wasmJsPath)) as unknown as V2PreclinBiophysWasmModule;
  }
  return cachedMod;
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

export async function runIvisFluxWasm(
  image: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params: IvisFluxParams,
): Promise<IvisFluxReport> {
  const mod = await ensureV2PreclinBiophysWasm();
  const raw = mod.run_ivis_flux_json(
    toFloat64Array(image),
    width,
    height,
    JSON.stringify(params),
  );
  return JSON.parse(raw) as IvisFluxReport;
}

export async function runMicroCtBoneWasm(
  volumeHu: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  depth: number,
  options?: {
    voiMask?: Uint8Array | boolean[] | number[];
    params?: MicroCtBoneParams;
  },
): Promise<MicroCtBoneReport> {
  const mod = await ensureV2PreclinBiophysWasm();
  const raw = mod.run_micro_ct_bone_json(
    toFloat64Array(volumeHu),
    options?.voiMask ? toMaskUint8Array(options.voiMask) : undefined,
    width,
    height,
    depth,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as MicroCtBoneReport;
}

export async function runTumorVolume3dWasm(
  volume: Float64Array | TypedPixelArray | number[],
  tumorMask: Uint8Array | boolean[] | number[],
  width: number,
  height: number,
  depth: number,
  params?: TumorVolume3dParams,
): Promise<TumorVolume3dReport> {
  const mod = await ensureV2PreclinBiophysWasm();
  const raw = mod.run_3d_tumor_volume_json(
    toFloat64Array(volume),
    toMaskUint8Array(tumorMask),
    width,
    height,
    depth,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as TumorVolume3dReport;
}

export async function runFlimPhasorWasm(
  decayStack: Float64Array | TypedPixelArray | number[],
  timeBins: number,
  width: number,
  height: number,
  options?: {
    referenceDecay?: Float64Array | number[];
    params?: FlimPhasorParams;
  },
): Promise<FlimPhasorWasmResult> {
  const mod = await ensureV2PreclinBiophysWasm();
  const handle = mod.run_flim_phasor_wasm(
    toFloat64Array(decayStack),
    timeBins,
    width,
    height,
    options?.referenceDecay ? toFloat64Array(options.referenceDecay) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as FlimPhasorSummaryReport;
    return {
      report,
      gMap: handle.g_map_f64(),
      sMap: handle.s_map_f64(),
      tauPhiMapNs: handle.tau_phi_map_f64(),
      tauMMapNs: handle.tau_m_map_f64(),
      semicircleDistMap: handle.semicircle_dist_map_f64(),
      intensityMap: handle.intensity_map_f64(),
      validMask: handle.valid_mask_u8(),
      component1FractionMap: handle.component1_fraction_map_f64() ?? null,
      component1MolarFractionMap: handle.component1_molar_fraction_map_f64() ?? null,
      tieLineDistanceMap: handle.tie_line_distance_map_f64() ?? null,
    };
  } finally {
    handle.free();
  }
}

export async function runFlimDecayWasm(
  timeNs: Float64Array | number[],
  counts: Float64Array | number[],
  params?: FlimDecayParams,
): Promise<FlimDecayReport> {
  const mod = await ensureV2PreclinBiophysWasm();
  const raw = mod.run_flim_decay_json(
    toFloat64Array(timeNs),
    toFloat64Array(counts),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as FlimDecayReport;
}

export async function runSmlmDbscanWasm(
  xNm: Float64Array | number[],
  yNm: Float64Array | number[],
  options?: {
    zNm?: Float64Array | number[];
    params?: SmlmDbscanParams;
  },
): Promise<SmlmDbscanWasmResult> {
  const mod = await ensureV2PreclinBiophysWasm();
  const handle = mod.run_smlm_dbscan_wasm(
    toFloat64Array(xNm),
    toFloat64Array(yNm),
    options?.zNm ? toFloat64Array(options.zNm) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as SmlmDbscanSummaryReport;
    return {
      report,
      clusterLabels: handle.cluster_labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runSmlmFrcWasm(
  xNm: Float64Array | number[],
  yNm: Float64Array | number[],
  params?: SmlmFrcParams,
): Promise<SmlmFrcReport> {
  const mod = await ensureV2PreclinBiophysWasm();
  const raw = mod.run_smlm_frc_json(
    toFloat64Array(xNm),
    toFloat64Array(yNm),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as SmlmFrcReport;
}
