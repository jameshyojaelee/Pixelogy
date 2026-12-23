/**
 * Dedicated TypeScript WASM bridge for Wave V2-4 Track 4A:
 * - Microbiology & Plates Suite (`microbio.rs`):
 *   Kirby–Bauer Disk Diffusion, Viral Plaque / FFU, Blue–White (X-Gal) & GFP Colony Screening,
 *   96-Well / Single-Well ELISPOT & 2/3-Color FluoroSpot, Improved Neubauer Hemocytometer &
 *   Trypan Blue Viability, Transwell Invasion (Pore Rejection), Organoid Core–Shell Viability.
 * - Pathology & Stereology Suite (`pathology.rs`, permanently carrying RUO notice):
 *   Quantitative IHC Scoring (Ki-67, HER2 0/1+/2+/3+, ER/PR Allred, PD-L1 TPS & CPS),
 *   Brightfield Special Stains (Masson's Trichrome, Picrosirius Red, Oil Red O, Alizarin Red,
 *   SA-beta-gal), Unbiased Stereology (Cavalieri Volume + Gundersen CE, Optical Fractionator).
 */

import { initPixelogyWasm, type StainPreset, type TypedPixelArray } from './wasm-bridge.js';

// ===========================================================================
// Microbiology & Plates Suite Types
// ===========================================================================

export type HaloContrastMode = 'auto' | 'dark_halo_on_bright_lawn' | 'bright_halo_on_dark_lawn';
export type SusceptibilityCategory = 'S' | 'I' | 'R' | 'uncategorized';

export interface KirbyBauerBreakpoints {
  resistant_max_mm: number;
  susceptible_min_mm: number;
}

export interface KirbyBauerDiskSpec {
  disk_id: string;
  antibiotic_name?: string | null;
  center_x: number;
  center_y: number;
  disk_diameter_mm?: number | null;
  breakpoints?: KirbyBauerBreakpoints | null;
}

export interface KirbyBauerParams {
  pixel_size_mm?: number;
  disk_diameter_mm?: number;
  max_halo_radius_mm?: number;
  radial_step_px?: number;
  halo_mode?: HaloContrastMode;
  min_contrast_snr?: number;
  disks?: KirbyBauerDiskSpec[];
  default_breakpoints?: KirbyBauerBreakpoints | null;
}

export interface KirbyBauerRadialProfileBin {
  radius_px: number;
  radius_mm: number;
  mean_intensity: number;
  median_intensity: number;
  std_intensity: number;
  sample_count: number;
}

export interface KirbyBauerDiskResult {
  disk_id: string;
  antibiotic_name: string | null;
  center_x: number;
  center_y: number;
  disk_diameter_px: number;
  disk_diameter_mm: number;
  halo_radius_px: number;
  halo_diameter_px: number;
  halo_diameter_mm: number;
  zone_width_mm: number;
  zone_intensity: number;
  lawn_intensity: number;
  contrast_snr: number;
  has_clearing_zone: boolean;
  category: SusceptibilityCategory;
  radial_profile: KirbyBauerRadialProfileBin[];
}

export interface KirbyBauerReport {
  width: number;
  height: number;
  pixel_size_mm: number;
  disk_count: number;
  disks: KirbyBauerDiskResult[];
  report_sha256: string;
}

export type ViralAssayMode = 'plaque_pfu' | 'focus_ffu';

export interface ViralPlaqueWellSpec {
  well_id: string;
  center_x: number;
  center_y: number;
  radius_px: number;
  dilution_fraction?: number;
  inoculum_volume_ml?: number;
  replicate_group?: string;
}

export interface ViralPlaqueParams {
  assay_mode?: ViralAssayMode;
  bright_plaques_on_dark_bg?: boolean;
  rim_exclusion_fraction?: number;
  min_plaque_area_px?: number;
  max_plaque_area_px?: number;
  min_circularity?: number;
  h_maxima_h?: number;
  manual_threshold?: number | null;
  countable_min?: number;
  countable_max?: number;
  pixel_size_mm?: number;
  wells?: ViralPlaqueWellSpec[];
  single_dish_dilution_fraction?: number;
  single_dish_inoculum_volume_ml?: number;
}

export interface PlaqueObject {
  plaque_id: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_mm2: number;
  equivalent_diameter_mm: number;
  circularity: number;
}

export interface ViralPlaqueWellResult {
  well_id: string;
  replicate_group: string;
  dilution_fraction: number;
  inoculum_volume_ml: number;
  effective_well_area_px: number;
  plaque_count: number;
  in_countable_range: boolean;
  pfu_per_ml: number;
  ffu_per_ml: number;
  mean_plaque_diameter_mm: number;
  pct_lysed_area: number;
  plaques: PlaqueObject[];
}

export interface ViralReplicateSummary {
  replicate_group: string;
  countable_well_count: number;
  total_plaques_counted: number;
  mean_titer_per_ml: number;
  sd_titer_per_ml: number;
  cv_pct: number;
  pooled_titer_per_ml: number;
}

export interface ViralPlaqueReport {
  width: number;
  height: number;
  assay_mode: ViralAssayMode;
  well_count: number;
  wells: ViralPlaqueWellResult[];
  replicate_summaries: ViralReplicateSummary[];
  overall_mean_pfu_per_ml: number;
  overall_sd_pfu_per_ml: number;
  overall_mean_ffu_per_ml: number;
  overall_sd_ffu_per_ml: number;
  overall_pooled_titer_per_ml: number;
  report_sha256: string;
}

export type ColonyScreeningMode = 'xgal_blue_white' | 'dual_channel_gfp';
export type ColonyClass = 'blue' | 'white' | 'gfp_positive' | 'gfp_negative';

export interface ColonyScreeningParams {
  min_colony_area_px?: number;
  max_colony_area_px?: number;
  h_maxima_h?: number;
  plate_roi?: [number, number, number] | null;
  rim_exclusion_fraction?: number;
  blue_chrominance_threshold?: number;
  manual_detection_threshold?: number | null;
  bright_colonies_in_total_channel?: boolean;
  min_gfp_snr?: number;
  manual_gfp_threshold?: number | null;
}

export interface ScreenedColonyRecord {
  colony_id: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  equivalent_diameter_px: number;
  circularity: number;
  classification: ColonyClass;
  is_positive: boolean;
  mean_rgb: [number, number, number] | null;
  blue_chrominance: number | null;
  gfp_mean_above_bg: number | null;
  gfp_snr: number | null;
}

export interface ColonyScreeningReport {
  mode: ColonyScreeningMode;
  width: number;
  height: number;
  total_colonies: number;
  positive_count: number;
  negative_count: number;
  positive_pct: number;
  negative_pct: number;
  blue_count: number | null;
  white_count: number | null;
  gfp_positive_count: number | null;
  gfp_negative_count: number | null;
  colonies: ScreenedColonyRecord[];
  report_sha256: string;
}

export type EliSpotMode = 'brightfield_elispot' | 'fluorospot';

export interface EliSpotWellSpec {
  well_id: string;
  center_x: number;
  center_y: number;
  radius_px: number;
  cells_seeded: number;
}

export interface EliSpotGridSpec {
  rows: number;
  cols: number;
  origin_x: number;
  origin_y: number;
  pitch_x: number;
  pitch_y: number;
  well_radius_px: number;
  cells_seeded_per_well: number;
}

export interface EliSpotParams {
  mode?: EliSpotMode;
  pixel_size_um?: number;
  rim_exclusion_fraction?: number;
  min_spot_area_px?: number;
  max_spot_area_px?: number;
  min_snr?: number;
  h_maxima_h?: number;
  background_sigma_px?: number;
  manual_threshold?: number | null;
  colocalization_radius_px?: number;
  default_cells_seeded?: number;
  channel_names?: string[];
  grid?: EliSpotGridSpec | null;
  wells?: EliSpotWellSpec[];
}

export interface SpotAreaDistribution {
  count: number;
  min_um2: number;
  median_um2: number;
  mean_um2: number;
  sd_um2: number;
  p90_um2: number;
  max_um2: number;
  total_area_um2: number;
}

export interface EliSpotRecord {
  spot_id: number;
  channel_index: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_um2: number;
  peak_signal: number;
  integrated_signal: number;
}

export interface FluoroSpotCoexpression {
  ch0_only: number;
  ch1_only: number;
  ch2_only: number;
  ch0_ch1_only: number;
  ch0_ch2_only: number;
  ch1_ch2_only: number;
  triple_positive: number;
  ch0_ch1_total: number;
  ch0_ch2_total: number;
  ch1_ch2_total: number;
  total_unique_events: number;
  dual_positive_sfu_per_million: number;
  triple_positive_sfu_per_million: number;
}

export interface EliSpotChannelResult {
  channel_index: number;
  channel_name: string;
  spot_count: number;
  sfu_per_million: number;
  area_distribution: SpotAreaDistribution;
  spots: EliSpotRecord[];
}

export interface EliSpotWellResult {
  well_id: string;
  cells_seeded: number;
  channels: EliSpotChannelResult[];
  coexpression: FluoroSpotCoexpression | null;
}

export interface EliSpotReport {
  width: number;
  height: number;
  pixel_size_um: number;
  mode: EliSpotMode;
  channel_count: number;
  channel_names: string[];
  well_count: number;
  wells: EliSpotWellResult[];
  total_spots_per_channel: number[];
  mean_sfu_per_million_per_channel: number[];
  total_dual_positive_ch0_ch1: number;
  total_triple_positive: number;
  report_sha256: string;
}

export interface NeubauerSquareBounds {
  square_id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
}

export interface HemocytometerParams {
  dilution_factor?: number;
  chamber_depth_mm?: number;
  square_side_mm?: number;
  min_cell_area_px?: number;
  max_cell_area_px?: number;
  min_circularity?: number;
  live_min_snr?: number;
  dead_min_snr?: number;
  min_trypan_blue_index?: number;
  h_maxima_h?: number;
  squares?: NeubauerSquareBounds[];
}

export type HemocytometerCellClass = 'live' | 'dead';

export interface HemocytometerCell {
  cell_id: number;
  square_id: string;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  classification: HemocytometerCellClass;
  luminance_delta: number;
  blue_index: number;
}

export interface HemocytometerSquareResult {
  square_id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  live_count: number;
  dead_count: number;
  total_count: number;
  viability_pct: number;
}

export interface HemocytometerReport {
  width: number;
  height: number;
  grid_auto_detected: boolean;
  dilution_factor: number;
  chamber_depth_mm: number;
  square_side_mm: number;
  volume_per_square_ml: number;
  square_count: number;
  total_live_count: number;
  total_dead_count: number;
  total_cell_count: number;
  live_cells_per_ml: number;
  dead_cells_per_ml: number;
  total_cells_per_ml: number;
  viability_pct: number;
  squares: HemocytometerSquareResult[];
  cells: HemocytometerCell[];
  report_sha256: string;
}

export interface TranswellInvasionParams {
  pixel_size_um?: number;
  pore_diameter_um?: number;
  pore_diameter_tolerance?: number;
  min_pore_diameter_um?: number;
  min_pore_circularity?: number;
  min_cell_diameter_um?: number;
  max_cell_diameter_um?: number;
  h_maxima_h?: number;
  manual_threshold_od?: number | null;
  field_area_mm2?: number | null;
}

export type TranswellObjectClass = 'invading_cell' | 'membrane_pore' | 'debris';

export interface TranswellObject {
  object_id: number;
  classification: TranswellObjectClass;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_um2: number;
  equivalent_diameter_um: number;
  circularity: number;
  mean_od: number;
  max_od: number;
}

export interface TranswellInvasionReport {
  width: number;
  height: number;
  pixel_size_um: number;
  field_area_mm2: number;
  invading_cell_count: number;
  rejected_pore_count: number;
  rejected_debris_count: number;
  invading_cells_per_mm2: number;
  invading_area_pct: number;
  mean_cell_area_um2: number;
  mean_cell_od: number;
  cells: TranswellObject[];
  rejected_pores: TranswellObject[];
  report_sha256: string;
}

export interface OrganoidViabilityParams {
  pixel_size_um?: number;
  num_radial_bins?: number;
  core_boundary_fraction?: number;
  min_organoid_area_px?: number;
  min_pi_snr?: number;
}

export interface OrganoidRadialBin {
  r_norm_center: number;
  radius_um: number;
  pixel_count: number;
  mean_calcein: number;
  mean_pi: number;
  normalized_calcein: number;
  normalized_pi: number;
  viability_fraction: number;
}

export interface OrganoidViabilityReport {
  width: number;
  height: number;
  pixel_size_um: number;
  detected: boolean;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_um2: number;
  perimeter_um: number;
  diameter_um: number;
  equivalent_radius_px: number;
  circularity: number;
  calcein_background: number;
  pi_background: number;
  mean_calcein_core: number;
  mean_calcein_shell: number;
  mean_pi_core: number;
  mean_pi_shell: number;
  core_shell_ratio: number;
  calcein_shell_to_core_ratio: number;
  necrotic_core_radius_fraction: number;
  necrotic_core_area_fraction: number;
  necrotic_core_diameter_um: number;
  overall_viability_pct: number;
  radial_profile: OrganoidRadialBin[];
  report_sha256: string;
}

// ===========================================================================
// Pathology & Design-Based Stereology Suite Types (RUO)
// ===========================================================================

export type IhcAssayMode = 'ki67' | 'her2' | 'er_pr_allred' | 'pdl1';
export type Her2Score = '0' | '1+' | '2+' | '3+';
export type IhcCellClass = 'tumor' | 'immune';

export interface IhcScoringParams {
  mode?: IhcAssayMode;
  stain_preset?: StainPreset;
  white_point_rgb?: [number, number, number] | null;
  tau_tissue_od?: number;
  tier_1_od?: number;
  tier_2_od?: number;
  tier_3_od?: number;
  membrane_weak_od?: number;
  membrane_moderate_od?: number;
  membrane_strong_od?: number;
  min_nucleus_area_px?: number;
  nuclei_h_maxima_h?: number;
  membrane_ring_px?: number;
  membrane_sectors?: number;
  membrane_complete_fraction?: number;
  membrane_incomplete_fraction?: number;
  her2_positive_cutoff_pct?: number;
  pdl1_immune_max_area_px?: number;
  um_per_px?: number | null;
}

export interface IhcCellRecord {
  cell_id: number;
  cell_class: IhcCellClass;
  centroid_x: number;
  centroid_y: number;
  nuclear_area_px: number;
  membrane_area_px: number;
  nuclear_dab_od: number;
  membrane_dab_od: number;
  membrane_completeness: number;
  tier: number;
  is_positive: boolean;
}

export interface Her2Summary {
  ruo_notice: string;
  score: Her2Score;
  score_label: string;
  tier_counts: [number, number, number, number];
  pct_3plus_complete_intense: number;
  pct_2plus_or_higher_complete: number;
  pct_1plus_or_higher: number;
  mean_membrane_completeness_pct: number;
  mean_membrane_od: number;
}

export interface AllredSummary {
  ruo_notice: string;
  proportion_score: number;
  intensity_score: number;
  total_score: number;
  positive_nuclear_pct: number;
  positive_research_flag: boolean;
}

export interface PdL1Summary {
  ruo_notice: string;
  total_tumor_cells: number;
  positive_tumor_cells: number;
  total_immune_cells: number;
  positive_immune_cells: number;
  tps_pct: number;
  cps: number;
  cps_uncapped: number;
}

export interface IhcScoringReport {
  ruo_notice: string;
  mode: IhcAssayMode;
  width: number;
  height: number;
  white_point_rgb: [number, number, number];
  condition_number: number;
  reconstruction_rmse: number;
  tissue_area_px: number;
  tissue_fraction: number;
  total_cells: number;
  tumor_cell_count: number;
  immune_cell_count: number;
  positive_cell_count: number;
  positive_cell_pct: number;
  tier_counts: [number, number, number, number];
  h_score: number;
  ki67_positive_pct: number | null;
  her2: Her2Summary | null;
  allred: AllredSummary | null;
  pdl1: PdL1Summary | null;
  um_per_px: number | null;
  calibration_source: string;
  tissue_area_mm2: number | null;
  cells_per_mm2: number | null;
  positive_cells_per_mm2: number | null;
  cells: IhcCellRecord[];
  report_sha256: string;
}

export type BrightfieldStainPreset =
  | 'massons_trichrome'
  | 'picrosirius_red'
  | 'oil_red_o'
  | 'alizarin_red'
  | 'sa_beta_gal';

export type StainAreaDenominator = 'tissue' | 'total_image';

export interface BrightfieldStainParams {
  preset?: BrightfieldStainPreset;
  area_denominator?: StainAreaDenominator;
  pixel_size_um?: number;
  white_point_rgb?: [number, number, number] | null;
  tau_tissue_od?: number;
  target_od_threshold?: number;
  min_object_area_px?: number;
  h_maxima_h?: number;
}

export interface StainObjectRecord {
  object_id: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
  area_um2: number;
  equivalent_diameter_um: number;
  mean_target_od: number;
  integrated_od: number;
}

export interface BrightfieldStainReport {
  ruo_notice: string;
  preset: BrightfieldStainPreset;
  area_denominator: StainAreaDenominator;
  stain_names: [string, string, string];
  stain_matrix: [[number, number, number], [number, number, number], [number, number, number]];
  condition_number: number;
  reconstruction_rmse: number;
  width: number;
  height: number;
  pixel_size_um: number;
  white_point_rgb: [number, number, number];
  tissue_area_px: number;
  tissue_fraction: number;
  positive_area_px: number;
  positive_area_um2: number;
  positive_area_pct: number;
  positive_pct_of_tissue: number;
  positive_pct_of_image: number;
  mean_target_od_positive: number;
  mean_target_od_tissue: number;
  mean_counterstain_od_tissue: number;
  integrated_od: number;
  integrated_od_per_mm2: number;
  positive_object_count: number;
  total_object_count: number;
  positive_object_pct: number;
  mean_object_area_um2: number;
  objects: StainObjectRecord[];
  report_sha256: string;
}

export type GundersenSmoothness = 'm0' | 'm1';

export interface CavalieriSectionInput {
  section_index: number;
  point_count: number;
}

export interface CavalieriParams {
  section_spacing_um?: number;
  area_per_point_um2?: number;
  shape_factor?: number;
  smoothness?: GundersenSmoothness;
  pixel_size_um?: number;
  grid_spacing_px?: number;
  rng_seed?: number;
}

export interface CavalieriSectionResult {
  section_index: number;
  point_count: number;
  estimated_area_um2: number;
}

export interface CavalieriStereologyReport {
  ruo_notice: string;
  section_count: number;
  nonzero_section_count: number;
  total_points: number;
  section_spacing_um: number;
  area_per_point_um2: number;
  shape_factor: number;
  grid_origin_offset_px: [number, number] | null;
  estimated_volume_um3: number;
  estimated_volume_mm3: number;
  sum_a: number;
  sum_b: number;
  sum_c: number;
  noise_variance: number;
  var_surs_m0: number;
  var_total_m0: number;
  ce_m0: number;
  var_surs_m1: number;
  var_total_m1: number;
  ce_m1: number;
  selected_smoothness: GundersenSmoothness;
  selected_ce: number;
  sections: CavalieriSectionResult[];
  report_sha256: string;
}

export interface GundersenCountingFrame {
  frame_id: string;
  x0: number;
  y0: number;
  x1: number;
  y1: number;
  z_min?: number | null;
  z_max?: number | null;
}

export interface StereologyObject {
  x: number;
  y: number;
  radius?: number;
  z?: number | null;
}

export interface FractionatorSectionInput {
  section_index: number;
  frames: GundersenCountingFrame[];
  objects: StereologyObject[];
}

export interface FractionatorParams {
  ssf?: number;
  asf?: number;
  hsf?: number;
  smoothness?: GundersenSmoothness;
}

export interface FractionatorSectionResult {
  section_index: number;
  frame_count: number;
  counted_q: number;
  excluded_by_forbidden_line: number;
  excluded_by_z_disector: number;
  outside_frame: number;
}

export interface FractionatorStereologyReport {
  ruo_notice: string;
  section_count: number;
  frame_count: number;
  ssf: number;
  asf: number;
  hsf: number;
  combined_sampling_fraction: number;
  total_counted_q: number;
  excluded_by_forbidden_line: number;
  excluded_by_z_disector: number;
  outside_frame_count: number;
  estimated_total_n: number;
  ce_schmitz_hof: number;
  noise_variance_s2: number;
  var_surs_m0: number;
  ce_gundersen_m0: number;
  var_surs_m1: number;
  ce_gundersen_m1: number;
  selected_smoothness: GundersenSmoothness;
  selected_ce: number;
  sections: FractionatorSectionResult[];
  report_sha256: string;
}

// ===========================================================================
// Internal WASM Module Binding
// ===========================================================================

interface V2MicroPathWasmModule {
  run_kirby_bauer_json(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_viral_plaque_json(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_colony_screening_xgal_json(
    r: Float32Array,
    g: Float32Array,
    b: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_colony_screening_gfp_json(
    total_channel: Float32Array,
    gfp_channel: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_elispot_json(
    channels_flat: Float32Array,
    channel_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_hemocytometer_json(
    r: Float32Array,
    g: Float32Array,
    b: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_transwell_invasion_json(
    image: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_organoid_viability_json(
    calcein: Float32Array,
    pi: Float32Array,
    organoid_mask: Uint8Array | undefined,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_ihc_scoring_json(
    r: Float32Array,
    g: Float32Array,
    b: Float32Array,
    width: number,
    height: number,
    nuclei_labels: Uint32Array | undefined,
    cell_class_mask: Uint8Array | undefined,
    params_json?: string,
  ): string;
  run_brightfield_stain_json(
    r: Float32Array,
    g: Float32Array,
    b: Float32Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_stereology_cavalieri_counts_json(sections_json: string, params_json?: string): string;
  run_stereology_cavalieri_masks_json(
    masks_flat: Uint8Array,
    section_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_stereology_fractionator_json(sections_json: string, params_json?: string): string;
}

let cachedMicroPathMod: V2MicroPathWasmModule | null = null;

async function ensureV2MicroPathWasm(): Promise<V2MicroPathWasmModule> {
  await initPixelogyWasm();
  if (!cachedMicroPathMod) {
    const wasmJsPath = '../wasm/pixelogy_wasm.js';
    cachedMicroPathMod = (await import(
      /* @vite-ignore */ wasmJsPath
    )) as unknown as V2MicroPathWasmModule;
  }
  return cachedMicroPathMod;
}

type FloatInput = Float32Array | Float64Array | TypedPixelArray | number[];

function toFloat32Array(input: FloatInput): Float32Array {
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
    out[i] = Number(input[i]);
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

// ===========================================================================
// Public TypeScript WASM Bridge Functions
// ===========================================================================

export async function runKirbyBauerWasm(
  image: FloatInput,
  width: number,
  height: number,
  params?: KirbyBauerParams,
): Promise<KirbyBauerReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_kirby_bauer_json(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as KirbyBauerReport;
}

export async function runViralPlaqueWasm(
  image: FloatInput,
  width: number,
  height: number,
  params?: ViralPlaqueParams,
): Promise<ViralPlaqueReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_viral_plaque_json(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as ViralPlaqueReport;
}

export async function runColonyScreeningXGalWasm(
  r: FloatInput,
  g: FloatInput,
  b: FloatInput,
  width: number,
  height: number,
  params?: ColonyScreeningParams,
): Promise<ColonyScreeningReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_colony_screening_xgal_json(
    toFloat32Array(r),
    toFloat32Array(g),
    toFloat32Array(b),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as ColonyScreeningReport;
}

export async function runColonyScreeningGfpWasm(
  totalChannel: FloatInput,
  gfpChannel: FloatInput,
  width: number,
  height: number,
  params?: ColonyScreeningParams,
): Promise<ColonyScreeningReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_colony_screening_gfp_json(
    toFloat32Array(totalChannel),
    toFloat32Array(gfpChannel),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as ColonyScreeningReport;
}

export async function runEliSpotWasm(
  channels: FloatInput[],
  width: number,
  height: number,
  params?: EliSpotParams,
): Promise<EliSpotReport> {
  const mod = await ensureV2MicroPathWasm();
  if (!Number.isSafeInteger(width) || !Number.isSafeInteger(height) || width <= 0 || height <= 0) {
    throw new RangeError(`Invalid runEliSpotWasm dimensions: ${width}x${height}`);
  }
  const planeLen = width * height;
  const flat = new Float32Array(channels.length * planeLen);
  for (let c = 0; c < channels.length; c += 1) {
    const ch = toFloat32Array(channels[c]!);
    if (ch.length !== planeLen) {
      throw new RangeError(
        `runEliSpotWasm channel[${c}] length ${ch.length} does not match ${width}x${height} (${planeLen})`,
      );
    }
    flat.set(ch, c * planeLen);
  }
  const raw = mod.run_elispot_json(
    flat,
    channels.length,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as EliSpotReport;
}

export async function runHemocytometerWasm(
  r: FloatInput,
  g: FloatInput,
  b: FloatInput,
  width: number,
  height: number,
  params?: HemocytometerParams,
): Promise<HemocytometerReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_hemocytometer_json(
    toFloat32Array(r),
    toFloat32Array(g),
    toFloat32Array(b),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as HemocytometerReport;
}

export async function runTranswellInvasionWasm(
  image: FloatInput,
  width: number,
  height: number,
  params?: TranswellInvasionParams,
): Promise<TranswellInvasionReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_transwell_invasion_json(
    toFloat32Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as TranswellInvasionReport;
}

export async function runOrganoidViabilityWasm(
  calcein: FloatInput,
  pi: FloatInput,
  width: number,
  height: number,
  options?: {
    organoidMask?: BinaryMaskInput;
    params?: OrganoidViabilityParams;
  },
): Promise<OrganoidViabilityReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_organoid_viability_json(
    toFloat32Array(calcein),
    toFloat32Array(pi),
    options?.organoidMask ? toBinaryMaskUint8Array(options.organoidMask) : undefined,
    width,
    height,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as OrganoidViabilityReport;
}

export async function runIhcScoringWasm(
  r: FloatInput,
  g: FloatInput,
  b: FloatInput,
  width: number,
  height: number,
  options?: {
    nucleiLabels?: Uint32Array | number[];
    cellClassMask?: Uint8Array | number[];
    params?: IhcScoringParams;
  },
): Promise<IhcScoringReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_ihc_scoring_json(
    toFloat32Array(r),
    toFloat32Array(g),
    toFloat32Array(b),
    width,
    height,
    options?.nucleiLabels ? toUint32Array(options.nucleiLabels) : undefined,
    options?.cellClassMask ? toUint8Array(options.cellClassMask) : undefined,
    options?.params ? JSON.stringify(options.params) : undefined,
  );
  return JSON.parse(raw) as IhcScoringReport;
}

export async function runBrightfieldStainWasm(
  r: FloatInput,
  g: FloatInput,
  b: FloatInput,
  width: number,
  height: number,
  params?: BrightfieldStainParams,
): Promise<BrightfieldStainReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_brightfield_stain_json(
    toFloat32Array(r),
    toFloat32Array(g),
    toFloat32Array(b),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as BrightfieldStainReport;
}

export async function runStereologyCavalieriCountsWasm(
  sections: CavalieriSectionInput[],
  params?: CavalieriParams,
): Promise<CavalieriStereologyReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_stereology_cavalieri_counts_json(
    JSON.stringify(sections),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as CavalieriStereologyReport;
}

export async function runStereologyCavalieriMasksWasm(
  masksFlat: BinaryMaskInput,
  sectionCount: number,
  width: number,
  height: number,
  params?: CavalieriParams,
): Promise<CavalieriStereologyReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_stereology_cavalieri_masks_json(
    toBinaryMaskUint8Array(masksFlat),
    sectionCount,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as CavalieriStereologyReport;
}

export async function runStereologyFractionatorWasm(
  sections: FractionatorSectionInput[],
  params?: FractionatorParams,
): Promise<FractionatorStereologyReport> {
  const mod = await ensureV2MicroPathWasm();
  const raw = mod.run_stereology_fractionator_json(
    JSON.stringify(sections),
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as FractionatorStereologyReport;
}
