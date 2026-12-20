/**
 * Dedicated TypeScript WASM bridge for Wave V2-4 Track 4B:
 * - TEM/SEM Electron Microscopy Suite (Mitochondria & ER–Mito Contacts, Myelin g-Ratio,
 *   Vesicles & Nanoparticles, 2D FFT Crystallographic Lattice d-Spacing)
 * - Physiology, Behavior, Neuro, Miniscope, Plant & Microfluidics Suite
 *   (Cardiomyocyte/Cilia Beat Kinetics, Overhead Arena Behavior, WHO/CASA Motility,
 *    Dendritic Spines, Miniscope CNMF-Lite, Plant Root/Leaf Morphology,
 *    Microfluidic Droplets & Encapsulation, Sessile-Drop Contact Angle)
 */

import { initPixelogyWasm, type TypedPixelArray } from './wasm-bridge.js';

// ---------------------------------------------------------------------------
// 1. EM Suite Types
// ---------------------------------------------------------------------------

export interface EmMitoParams {
  nm_per_px?: number;
  er_contact_threshold_nm?: number;
  min_area_px?: number;
}

export interface EmMitoObject {
  mito_id: number;
  centroid_xy: [number, number];
  bbox: [number, number, number, number];
  area_px: number;
  area_nm2: number;
  perimeter_px: number;
  perimeter_nm: number;
  length_px: number;
  length_nm: number;
  width_px: number;
  width_nm: number;
  aspect_ratio: number;
  circularity: number;
  form_factor: number;
  orientation_deg: number;
  er_distance_px: number | null;
  er_distance_nm: number | null;
  er_contact_pct: number | null;
  er_contact_length_nm: number | null;
  in_er_contact: boolean | null;
}

export interface EmMitoReport {
  width: number;
  height: number;
  nm_per_px: number;
  er_contact_threshold_nm: number;
  has_er_mask: boolean;
  mitochondria_count: number;
  mean_area_nm2: number;
  mean_length_nm: number;
  mean_width_nm: number;
  mean_aspect_ratio: number;
  mean_circularity: number;
  mean_form_factor: number;
  mito_in_er_contact_count: number;
  mito_in_er_contact_pct: number;
  mean_er_distance_nm: number | null;
  mean_er_contact_pct: number | null;
  mitochondria: EmMitoObject[];
  report_sha256: string;
}

export interface MyelinGRatioParams {
  nm_per_px?: number;
  min_axon_area_px?: number;
  include_unmyelinated?: boolean;
}

export interface MyelinFiberMetrics {
  fiber_id: number;
  centroid_xy: [number, number];
  axon_area_px: number;
  myelin_area_px: number;
  fiber_area_px: number;
  axon_diameter_nm: number;
  axon_diameter_um: number;
  fiber_diameter_nm: number;
  fiber_diameter_um: number;
  myelin_thickness_nm: number;
  g_ratio: number;
}

export interface MyelinGRatioReport {
  width: number;
  height: number;
  nm_per_px: number;
  fiber_count: number;
  unmyelinated_axon_count: number;
  mean_g_ratio: number;
  std_g_ratio: number;
  median_g_ratio: number;
  mean_axon_diameter_um: number;
  std_axon_diameter_um: number;
  mean_myelin_thickness_nm: number;
  std_myelin_thickness_nm: number;
  gratio_vs_diameter_slope: number | null;
  gratio_vs_diameter_intercept: number | null;
  gratio_vs_diameter_r2: number | null;
  fibers: MyelinFiberMetrics[];
  report_sha256: string;
}

export interface VesicleNanoparticleParams {
  nm_per_px?: number;
  dark_particles?: boolean;
  manual_threshold?: number | null;
  gaussian_smooth_sigma?: number;
  fill_holes?: boolean;
  watershed_split?: boolean;
  h_maxima_px?: number;
  edt_smooth_sigma?: number;
  min_area_px?: number;
  max_area_px?: number | null;
  min_circularity?: number;
  exclude_border?: boolean;
}

export interface VesicleParticle {
  particle_id: number;
  centroid_xy: [number, number];
  area_px: number;
  area_nm2: number;
  equivalent_diameter_px: number;
  equivalent_diameter_nm: number;
  circularity: number;
  nearest_neighbor_nm: number | null;
}

export interface VesicleNanoparticleReport {
  width: number;
  height: number;
  nm_per_px: number;
  threshold_used: number;
  particle_count: number;
  d10_nm: number;
  d50_nm: number;
  d90_nm: number;
  span: number;
  mean_diameter_nm: number;
  std_diameter_nm: number;
  cv_pct: number;
  pdi: number;
  mean_nnd_nm: number | null;
  std_nnd_nm: number | null;
  median_nnd_nm: number | null;
  particles: VesicleParticle[];
  labels_sha256: string;
  report_sha256: string;
}

export interface VesicleNanoparticleWasmResult {
  report: VesicleNanoparticleReport;
  labels: Uint32Array;
}

export interface FftDSpacingParams {
  nm_per_px?: number;
  apply_hann_window?: boolean;
  min_d_spacing_nm?: number | null;
  max_d_spacing_nm?: number | null;
  max_peaks?: number;
  min_peak_snr?: number;
  radial_bins?: number | null;
}

export interface FftRadialProfileBin {
  spatial_freq_inv_nm: number;
  d_spacing_nm: number | null;
  mean_power: number;
  max_power: number;
  pixel_count: number;
}

export interface LatticePeak {
  spatial_freq_inv_nm: number;
  d_spacing_nm: number;
  d_spacing_angstrom: number;
  radial_power: number;
  snr: number;
  orientation_deg: number;
}

export interface FftDSpacingReport {
  width: number;
  height: number;
  nm_per_px: number;
  nyquist_inv_nm: number;
  primary_d_spacing_nm: number | null;
  primary_d_spacing_angstrom: number | null;
  peaks: LatticePeak[];
  radial_profile: FftRadialProfileBin[];
  report_sha256: string;
}

export interface FftDSpacingWasmResult {
  report: FftDSpacingReport;
  powerSpectrumLog: Float32Array;
}

// ---------------------------------------------------------------------------
// 2. Physiology, Behavior, Neuro, Miniscope, Plant & Microfluidics Types
// ---------------------------------------------------------------------------

export type BeatWaveformMode = 'auto' | 'frame_diff' | 'optical_flow';

export interface BeatKineticsParams {
  fps?: number;
  pixel_size_um?: number | null;
  waveform_mode?: BeatWaveformMode;
  block_size_px?: number;
  max_shift_px?: number;
  min_prominence_fraction?: number;
  min_beat_interval_s?: number;
  reference_frame_idx?: number | null;
}

export interface BeatEvent {
  beat_index: number;
  peak_frame: number;
  peak_time_s: number;
  onset_time_s: number;
  t90_time_s: number;
  amplitude: number;
  time_to_peak_s: number;
  relaxation_time_90_s: number;
  peak_contraction_velocity: number;
  peak_relaxation_velocity: number;
}

export interface BeatKineticsReport {
  frame_count: number;
  width: number;
  height: number;
  fps: number;
  reference_frame_idx: number;
  active_waveform_mode: BeatWaveformMode;
  beat_count: number;
  bpm: number;
  frequency_hz: number;
  fft_frequency_hz: number;
  mean_ibi_s: number;
  std_ibi_s: number;
  arrhythmia_index_cv_pct: number;
  mean_amplitude: number;
  mean_time_to_peak_s: number;
  mean_relaxation_time_90_s: number;
  mean_peak_contraction_velocity: number;
  mean_peak_relaxation_velocity: number;
  beats: BeatEvent[];
  time_s: number[];
  waveform: number[];
  frame_diff_waveform: number[];
  optical_flow_waveform: number[];
  report_sha256: string;
}

export interface ArenaZone {
  name: string;
  polygon_px: [number, number][];
}

export interface ArenaBehaviorParams {
  fps?: number;
  px_per_cm?: number;
  dark_animal?: boolean;
  manual_threshold?: number | null;
  min_animal_area_px?: number;
  max_jump_px?: number | null;
  freezing_speed_threshold_cm_s?: number;
  freezing_min_duration_s?: number;
  heatmap_sigma_px?: number;
}

export interface ArenaFramePoint {
  frame: number;
  time_s: number;
  x_px: number;
  y_px: number;
  speed_cm_s: number;
  detected: boolean;
  is_freezing: boolean;
}

export interface ArenaZoneStats {
  name: string;
  dwell_frames: number;
  dwell_time_s: number;
  dwell_pct: number;
  entries: number;
  distance_in_zone_cm: number;
  latency_to_first_entry_s: number | null;
}

export interface ArenaBehaviorReport {
  frame_count: number;
  width: number;
  height: number;
  fps: number;
  px_per_cm: number;
  duration_s: number;
  detected_frames: number;
  total_distance_px: number;
  total_distance_cm: number;
  mean_speed_cm_s: number;
  max_speed_cm_s: number;
  freezing_frames: number;
  freezing_time_s: number;
  freezing_pct: number;
  trajectory: ArenaFramePoint[];
  zone_stats: ArenaZoneStats[];
  report_sha256: string;
}

export interface ArenaBehaviorWasmResult {
  report: ArenaBehaviorReport;
  occupancyHeatmap: Float32Array;
}

export interface CasaTrackPointInput {
  frame: number;
  x_px: number;
  y_px: number;
}

export interface CasaTrackInput {
  track_id: number;
  points: CasaTrackPointInput[];
}

export interface CasaParams {
  fps?: number;
  pixel_size_um?: number;
  vap_smooth_window?: number;
  min_track_points?: number;
  motile_vcl_min_um_s?: number;
  progressive_vsl_min_um_s?: number;
  progressive_str_min?: number;
}

export interface CasaStackParams {
  casa?: CasaParams;
  dark_objects?: boolean;
  manual_threshold?: number | null;
  min_object_area_px?: number;
  max_link_dist_px?: number;
  max_gap_frames?: number;
}

export type CasaMotilityClass = 'immotile' | 'non_progressive' | 'progressive';

export interface CasaTrackMetrics {
  track_id: number;
  point_count: number;
  duration_s: number;
  vcl_um_s: number;
  vsl_um_s: number;
  vap_um_s: number;
  lin: number;
  str_ratio: number;
  wob: number;
  alh_um: number;
  bcf_hz: number;
  motility_class: CasaMotilityClass;
}

export interface CasaReport {
  track_count: number;
  motile_count: number;
  progressive_count: number;
  non_progressive_count: number;
  immotile_count: number;
  pct_motile: number;
  pct_progressive: number;
  mean_vcl_um_s: number;
  mean_vsl_um_s: number;
  mean_vap_um_s: number;
  mean_lin: number;
  mean_str_ratio: number;
  mean_wob: number;
  mean_alh_um: number;
  mean_bcf_hz: number;
  tracks: CasaTrackMetrics[];
  report_sha256: string;
}

export type DendriticSpineType = 'mushroom' | 'stubby' | 'thin' | 'filopodia';

export interface DendriticSpineParams {
  pixel_size_um?: number;
  shaft_radius_px?: number | null;
  filopodia_min_length_um?: number;
  filopodia_max_head_neck_ratio?: number;
  mushroom_min_head_width_um?: number;
  mushroom_min_head_neck_ratio?: number;
  stubby_max_head_neck_ratio?: number;
  stubby_max_length_to_width_ratio?: number;
  min_spine_area_px?: number;
  min_spine_length_um?: number;
}

export interface DendriticSpineMetrics {
  spine_id: number;
  spine_type: DendriticSpineType;
  base_xy: [number, number];
  tip_xy: [number, number];
  area_px: number;
  total_length_um: number;
  neck_length_um: number;
  neck_width_um: number;
  head_width_um: number;
  head_neck_ratio: number;
}

export interface DendriticSpineReport {
  width: number;
  height: number;
  pixel_size_um: number;
  dendrite_length_um: number;
  estimated_shaft_radius_px: number;
  spine_count: number;
  density_per_10um: number;
  mushroom_count: number;
  stubby_count: number;
  thin_count: number;
  filopodia_count: number;
  mushroom_density_per_10um: number;
  stubby_density_per_10um: number;
  thin_density_per_10um: number;
  filopodia_density_per_10um: number;
  spines: DendriticSpineMetrics[];
  report_sha256: string;
}

export interface MiniscopeCnmfParams {
  max_components?: number;
  min_corr?: number;
  min_pnr?: number;
  neuron_radius_px?: number;
  max_iters?: number;
  merge_corr_threshold?: number;
  spatial_sparsity?: number;
  baseline_percentile?: number;
}

export interface FootprintPixel {
  x: number;
  y: number;
  weight: number;
}

export interface MiniscopeComponent {
  component_id: number;
  seed_xy: [number, number];
  centroid_xy: [number, number];
  area_px: number;
  peak_df_f0: number;
  snr: number;
  footprint: FootprintPixel[];
  raw_trace: number[];
  df_f0: number[];
}

export interface MiniscopeCnmfReport {
  frame_count: number;
  width: number;
  height: number;
  component_count: number;
  iterations_run: number;
  explained_variance_ratio: number;
  components: MiniscopeComponent[];
  background_temporal: number[];
  report_sha256: string;
}

export interface MiniscopeCnmfWasmResult {
  report: MiniscopeCnmfReport;
  corrImage: Float32Array;
  pnrImage: Float32Array;
  backgroundSpatial: Float32Array;
}

export type LeafBackgroundMode = 'auto' | 'white' | 'black';

export interface PlantMorphologyParams {
  pixel_size_mm?: number;
  dark_roots?: boolean;
  root_manual_threshold?: number | null;
  diameter_class_edges_mm?: number[];
  leaf_background_mode?: LeafBackgroundMode;
  healthy_hue_min_deg?: number;
  healthy_hue_max_deg?: number;
  healthy_min_saturation?: number;
  healthy_min_value?: number;
  bg_white_min_value?: number;
  bg_white_max_saturation?: number;
  bg_black_max_value?: number;
}

export interface RootDiameterClass {
  min_mm: number;
  max_mm: number | null;
  length_mm: number;
  length_pct: number;
  surface_area_mm2: number;
  volume_mm3: number;
}

export interface PlantRootReport {
  width: number;
  height: number;
  pixel_size_mm: number;
  threshold_used: number;
  total_length_px: number;
  total_length_mm: number;
  projected_area_mm2: number;
  surface_area_mm2: number;
  volume_mm3: number;
  mean_diameter_mm: number;
  tip_count: number;
  branch_count: number;
  diameter_classes: RootDiameterClass[];
}

export interface PlantLeafReport {
  width: number;
  height: number;
  pixel_size_mm: number;
  resolved_background_mode: LeafBackgroundMode;
  leaf_area_px: number;
  leaf_area_cm2: number;
  healthy_area_px: number;
  healthy_area_cm2: number;
  healthy_pct: number;
  diseased_area_px: number;
  diseased_area_cm2: number;
  diseased_pct: number;
  chlorotic_pct: number;
  necrotic_pct: number;
}

export interface PlantMorphologyReport {
  root: PlantRootReport | null;
  leaf: PlantLeafReport | null;
  report_sha256: string;
}

export interface PlantMorphologyWasmResult {
  report: PlantMorphologyReport;
  leafClassMask: Uint8Array | null;
}

export interface MicrofluidicDropletParams {
  pixel_size_um?: number;
  dark_droplets?: boolean;
  manual_threshold?: number | null;
  fill_holes?: boolean;
  watershed_split?: boolean;
  h_maxima_px?: number;
  min_droplet_area_px?: number;
  min_circularity?: number;
  exclude_border?: boolean;
  cell_manual_threshold?: number | null;
  cell_snr_threshold?: number;
  cell_min_area_px?: number;
  cell_watershed_split?: boolean;
  cell_h_maxima_px?: number;
}

export interface DropletMetrics {
  droplet_id: number;
  centroid_xy: [number, number];
  area_px: number;
  area_um2: number;
  equivalent_diameter_um: number;
  volume_pl: number;
  circularity: number;
  cell_count: number | null;
}

export interface EncapsulationSummary {
  total_encapsulated_cells: number;
  unassigned_cells: number;
  empty_droplets: number;
  single_cell_droplets: number;
  multi_cell_droplets: number;
  empty_pct: number;
  single_cell_pct: number;
  multi_cell_pct: number;
  mean_cells_per_droplet: number;
  histogram: number[];
}

export interface MicrofluidicDropletReport {
  width: number;
  height: number;
  pixel_size_um: number;
  threshold_used: number;
  droplet_count: number;
  mean_diameter_um: number;
  std_diameter_um: number;
  median_diameter_um: number;
  diameter_cv_pct: number;
  d10_um: number;
  d50_um: number;
  d90_um: number;
  mean_volume_pl: number;
  encapsulation: EncapsulationSummary | null;
  droplets: DropletMetrics[];
  labels_sha256: string;
  report_sha256: string;
}

export interface MicrofluidicDropletWasmResult {
  report: MicrofluidicDropletReport;
  labels: Uint32Array;
}

export interface ContactAngleParams {
  dark_drop?: boolean;
  manual_threshold?: number | null;
  manual_baseline_y?: number | null;
  substrate_row_coverage?: number;
}

export interface ContactAngleReport {
  width: number;
  height: number;
  threshold_used: number;
  baseline_y_px: number;
  substrate_detected: boolean;
  left_contact_angle_deg: number;
  right_contact_angle_deg: number;
  mean_contact_angle_deg: number;
  circle_center_xy: [number, number];
  circle_radius_px: number;
  contact_left_x_px: number;
  contact_right_x_px: number;
  contact_width_px: number;
  drop_height_px: number;
  drop_volume_px3: number;
  contour_point_count: number;
  fit_rmse_px: number;
  report_sha256: string;
}

// ---------------------------------------------------------------------------
// Internal WASM Module Bindings
// ---------------------------------------------------------------------------

interface WasmVesicleHandle {
  labels_u32(): Uint32Array;
  report_json(): string;
  free(): void;
}

interface WasmFftHandle {
  power_spectrum_log_f32(): Float32Array;
  report_json(): string;
  free(): void;
}

interface WasmArenaHandle {
  occupancy_heatmap_f32(): Float32Array;
  report_json(): string;
  free(): void;
}

interface WasmMiniscopeHandle {
  corr_image_f32(): Float32Array;
  pnr_image_f32(): Float32Array;
  background_spatial_f32(): Float32Array;
  report_json(): string;
  free(): void;
}

interface WasmPlantHandle {
  leaf_class_mask_u8(): Uint8Array | undefined;
  report_json(): string;
  free(): void;
}

interface WasmDropletHandle {
  labels_u32(): Uint32Array;
  report_json(): string;
  free(): void;
}

interface V2EmPhysioWasmModule {
  run_em_mitochondria_json(
    mito_mask: Uint32Array,
    er_mask: Uint8Array | undefined,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_myelin_gratio_json(
    axon_mask: Uint32Array,
    myelin_mask: Uint32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_vesicles_nanoparticles_wasm(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmVesicleHandle;
  run_fft_d_spacing_wasm(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmFftHandle;
  run_beat_kinetics_json(
    frames: Float32Array,
    frame_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_arena_behavior_wasm(
    frames: Float32Array,
    frame_count: number,
    width: number,
    height: number,
    zones_json?: string,
    params_json?: string,
  ): WasmArenaHandle;
  run_casa_motility_json(tracks_json: string, params_json?: string): string;
  run_casa_motility_stack_json(
    frames: Float32Array,
    frame_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_dendritic_spines_json(
    dendrite_mask: Uint8Array,
    shaft_mask: Uint8Array | undefined,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_miniscope_cnmf_wasm(
    frames: Float32Array,
    frame_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): WasmMiniscopeHandle;
  run_plant_morphology_wasm(
    root_image: Float32Array | undefined,
    root_width: number,
    root_height: number,
    leaf_rgb: Uint8Array | undefined,
    leaf_width: number,
    leaf_height: number,
    params_json?: string,
  ): WasmPlantHandle;
  run_microfluidic_droplets_wasm(
    droplet_image: Float32Array,
    cell_channel: Float32Array | undefined,
    width: number,
    height: number,
    params_json?: string,
  ): WasmDropletHandle;
  run_contact_angle_json(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
}

let cachedEmPhysioMod: V2EmPhysioWasmModule | null = null;

async function ensureV2EmPhysioWasm(): Promise<V2EmPhysioWasmModule> {
  await initPixelogyWasm();
  if (!cachedEmPhysioMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedEmPhysioMod = (await import(
      /* @vite-ignore */ wasmJsPath
    )) as unknown as V2EmPhysioWasmModule;
  }
  return cachedEmPhysioMod;
}

function toFloat32Array(
  input: Float32Array | Float64Array | TypedPixelArray | number[],
): Float32Array {
  if (input instanceof Float32Array) {
    return input;
  }
  const out = new Float32Array(input.length);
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

function toUint8Array(input: Uint8Array | boolean[] | number[]): Uint8Array {
  if (input instanceof Uint8Array) {
    return input;
  }
  const out = new Uint8Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = typeof input[i] === 'boolean' ? (input[i] ? 1 : 0) : (input[i] as number);
  }
  return out;
}

type BinaryMaskInput =
  | Uint8Array
  | Uint16Array
  | Uint32Array
  | Int32Array
  | boolean[]
  | number[];

function toBinaryMaskUint8Array(input: BinaryMaskInput): Uint8Array {
  const out = new Uint8Array(input.length);
  for (let i = 0; i < input.length; i += 1) {
    out[i] = input[i] ? 1 : 0;
  }
  return out;
}

// ---------------------------------------------------------------------------
// Public TypeScript Bridge Functions
// ---------------------------------------------------------------------------

export async function runEmMitochondriaWasm(
  mitoMask: Uint32Array | number[],
  width: number,
  height: number,
  options?: {
    erMask?: BinaryMaskInput;
    params?: EmMitoParams;
  },
): Promise<EmMitoReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_em_mitochondria_json(
    toUint32Array(mitoMask),
    options?.erMask ? toBinaryMaskUint8Array(options.erMask) : undefined,
    width,
    height,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as EmMitoReport;
}

export async function runMyelinGRatioWasm(
  axonMask: Uint32Array | number[],
  myelinMask: Uint32Array | number[],
  width: number,
  height: number,
  params?: MyelinGRatioParams,
): Promise<MyelinGRatioReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_myelin_gratio_json(
    toUint32Array(axonMask),
    toUint32Array(myelinMask),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as MyelinGRatioReport;
}

export async function runVesiclesNanoparticlesWasm(
  image: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: VesicleNanoparticleParams,
): Promise<VesicleNanoparticleWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_vesicles_nanoparticles_wasm(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as VesicleNanoparticleReport,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runFftDSpacingWasm(
  image: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: FftDSpacingParams,
): Promise<FftDSpacingWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_fft_d_spacing_wasm(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as FftDSpacingReport,
      powerSpectrumLog: handle.power_spectrum_log_f32(),
    };
  } finally {
    handle.free();
  }
}

export async function runBeatKineticsWasm(
  frames: Float32Array | Float64Array | TypedPixelArray | number[],
  frameCount: number,
  width: number,
  height: number,
  params?: BeatKineticsParams,
): Promise<BeatKineticsReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_beat_kinetics_json(
    toFloat32Array(frames),
    frameCount,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as BeatKineticsReport;
}

export async function runArenaBehaviorWasm(
  frames: Float32Array | Float64Array | TypedPixelArray | number[],
  frameCount: number,
  width: number,
  height: number,
  options?: {
    zones?: ArenaZone[];
    params?: ArenaBehaviorParams;
  },
): Promise<ArenaBehaviorWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_arena_behavior_wasm(
    toFloat32Array(frames),
    frameCount,
    width,
    height,
    options?.zones ? JSON.stringify(options.zones) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as ArenaBehaviorReport,
      occupancyHeatmap: handle.occupancy_heatmap_f32(),
    };
  } finally {
    handle.free();
  }
}

export async function runCasaMotilityWasm(
  tracks: CasaTrackInput[],
  params?: CasaParams,
): Promise<CasaReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_casa_motility_json(
    JSON.stringify(tracks),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as CasaReport;
}

export async function runCasaMotilityStackWasm(
  frames: Float32Array | Float64Array | TypedPixelArray | number[],
  frameCount: number,
  width: number,
  height: number,
  params?: CasaStackParams,
): Promise<CasaReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_casa_motility_stack_json(
    toFloat32Array(frames),
    frameCount,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as CasaReport;
}

export async function runDendriticSpinesWasm(
  dendriteMask: BinaryMaskInput,
  width: number,
  height: number,
  options?: {
    shaftMask?: BinaryMaskInput;
    params?: DendriticSpineParams;
  },
): Promise<DendriticSpineReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_dendritic_spines_json(
    toBinaryMaskUint8Array(dendriteMask),
    options?.shaftMask ? toBinaryMaskUint8Array(options.shaftMask) : undefined,
    width,
    height,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as DendriticSpineReport;
}

export async function runMiniscopeCnmfWasm(
  frames: Float32Array | Float64Array | TypedPixelArray | number[],
  frameCount: number,
  width: number,
  height: number,
  params?: MiniscopeCnmfParams,
): Promise<MiniscopeCnmfWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_miniscope_cnmf_wasm(
    toFloat32Array(frames),
    frameCount,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as MiniscopeCnmfReport,
      corrImage: handle.corr_image_f32(),
      pnrImage: handle.pnr_image_f32(),
      backgroundSpatial: handle.background_spatial_f32(),
    };
  } finally {
    handle.free();
  }
}

export async function runPlantMorphologyWasm(options: {
  rootImage?: Float32Array | Float64Array | TypedPixelArray | number[];
  rootWidth?: number;
  rootHeight?: number;
  leafRgb?: Uint8Array | number[];
  leafWidth?: number;
  leafHeight?: number;
  params?: PlantMorphologyParams;
}): Promise<PlantMorphologyWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_plant_morphology_wasm(
    options.rootImage ? toFloat32Array(options.rootImage) : undefined,
    options.rootWidth ?? 0,
    options.rootHeight ?? 0,
    options.leafRgb ? toUint8Array(options.leafRgb) : undefined,
    options.leafWidth ?? 0,
    options.leafHeight ?? 0,
    options.params ? JSON.stringify(options.params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as PlantMorphologyReport,
      leafClassMask: handle.leaf_class_mask_u8() ?? null,
    };
  } finally {
    handle.free();
  }
}

export async function runMicrofluidicDropletsWasm(
  dropletImage: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  options?: {
    cellChannel?: Float32Array | Float64Array | TypedPixelArray | number[];
    params?: MicrofluidicDropletParams;
  },
): Promise<MicrofluidicDropletWasmResult> {
  const mod = await ensureV2EmPhysioWasm();
  const handle = mod.run_microfluidic_droplets_wasm(
    toFloat32Array(dropletImage),
    options?.cellChannel ? toFloat32Array(options.cellChannel) : undefined,
    width,
    height,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  try {
    return {
      report: JSON.parse(handle.report_json()) as MicrofluidicDropletReport,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runContactAngleWasm(
  image: Float32Array | Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: ContactAngleParams,
): Promise<ContactAngleReport> {
  const mod = await ensureV2EmPhysioWasm();
  const raw = mod.run_contact_angle_json(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as ContactAngleReport;
}
