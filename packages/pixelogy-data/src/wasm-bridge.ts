/**
 * Dual-environment (Browser Web Studio + Node/Vitest) async bridge over `pixelogy-wasm`.
 *
 * All image planes and segmentation masks cross the WASM boundary as zero-base64 native
 * TypedArrays (`Uint8Array`, `Uint16Array`, `Int16Array`, `Float32Array`, `Uint32Array`).
 */

export type TypedPixelArray = Uint8Array | Uint16Array | Int16Array | Float32Array;

export type FixtureId =
  | 'western_blot_dilution_v1'
  | 'dna_gel_digest_v1'
  | 'confocal_4ch_3d_v1'
  | 'multiplex_12plex_roi_v1'
  | 'assays_colony_wound_v1';

export type DetectedFormat =
  | 'tiff'
  | 'big_tiff'
  | 'ome_tiff'
  | 'ome_zarr_v04'
  | 'ome_zarr_v05'
  | 'image_j_tiff'
  | 'image_j_roi'
  | 'image_j_roi_zip'
  | 'cytiva_gel'
  | 'licor_tiff'
  | 'licor_zip'
  | 'akoya_qp_tiff'
  | 'aperio_svs'
  | 'hamamatsu_ndpi'
  | 'mirax_mrxs'
  | 'zeiss_czi'
  | 'zeiss_lsm'
  | 'png'
  | 'jpeg'
  | 'gif'
  | 'bmp'
  | 'dicom'
  | 'nifti'
  | 'avi'
  | 'bio_rad_scn'
  | 'leica_scn'
  | 'nikon_nd2'
  | 'leica_lif'
  | 'olympus_vsi'
  | 'olympus_oib'
  | 'olympus_oir'
  | 'unknown'
  | string;

export type SourcePixelType = 'u8' | 'u12' | 'u16' | 'i16' | 'f16' | 'f32' | 'f64' | string;

export type ImageJRoiType =
  | 'Polygon'
  | 'Rect'
  | 'Oval'
  | 'Line'
  | 'FreeLine'
  | 'PolyLine'
  | 'NoRoi'
  | 'Freehand'
  | 'Traced'
  | 'Angle'
  | 'Point';

/** One ImageJ/Fiji ROI. Coordinates are absolute source pixels. */
export interface ImageJRoi {
  name: string;
  roi_type: ImageJRoiType;
  version: number;
  top: number;
  left: number;
  bottom: number;
  right: number;
  /** Vertices, points, or the two ends of a `Line`. */
  coordinates: [number, number][];
  /** Exact `[x, y, width, height]` of a `Rect` or `Oval`, when it differs from the integer box. */
  bounds_f32: [number, number, number, number] | null;
  subpixel_resolution: boolean;
  draw_offset: boolean;
  stroke_width: number;
  /** `0xAARRGGBB`, or 0 when unset. */
  stroke_color: number;
  fill_color: number;
  subtype: number;
  options: number;
  /** One-based stack positions. 0 means unset. */
  position: number;
  c_position: number;
  z_position: number;
  t_position: number;
  /** `java.awt.geom.PathIterator` segments of a composite selection. */
  shape_roi_path: number[] | null;
}

export interface SniffResult {
  format: DetectedFormat;
  tier: string;
  description: string;
  requires_external_bridge: boolean;
  bridge_recommendation: string | null;
}

export interface PhysicalCalibration {
  size_x: number | null;
  size_y: number | null;
  size_z: number | null;
  unit: string;
  time_increment_s: number | null;
  source: string;
}

export interface ChannelMeta {
  index: number;
  id: string;
  name: string;
  color_hex: string | null;
  excitation_nm: number | null;
  emission_nm: number | null;
  fluorophore: string | null;
  exposure_ms: number | null;
  display_min: number | null;
  display_max: number | null;
}

export interface PyramidLevelMeta {
  level: number;
  width: number;
  height: number;
  tile_width: number | null;
  tile_height: number | null;
  ifd_index: number | null;
}

export interface DecodedImageSummary {
  format: string;
  name: string;
  size_x: number;
  size_y: number;
  size_z: number;
  size_c: number;
  size_t: number;
  dimension_order: string;
  source_pixel_type: string;
  effective_bit_depth: number;
  buffer_dtype: 'uint8' | 'uint16' | 'int16' | 'float32' | string;
  plane_count: number;
  calibration: PhysicalCalibration;
  channels: ChannelMeta[];
  pyramid_levels: PyramidLevelMeta[];
  linearization_applied: string | null;
  metadata: Record<string, string>;
  embedded_roi_count: number;
}

export interface PlaneMeta {
  index: number;
  c: number;
  z: number;
  t: number;
  width: number;
  height: number;
  samples_per_pixel: number;
  source_pixel_type: SourcePixelType;
  effective_bit_depth: number;
  dtype: 'uint8' | 'uint16' | 'int16' | 'float32';
  len: number;
  label: string | null;
}

export interface PlaneProvenance {
  c: number;
  z: number;
  t: number;
  width: number;
  height: number;
  dtype: string;
  byte_len: number;
  sha256: string;
  blake3: string;
}

export interface RawProvenance {
  sha256: string;
  blake3: string;
  byte_len: number;
  dtype: string;
  plane_hashes: PlaneProvenance[];
}

export interface BytesProvenance {
  sha256: string;
  blake3: string;
  byte_len: number;
}

export interface DecodedPlane {
  meta: PlaneMeta;
  pixels: TypedPixelArray;
  leBytes?: Uint8Array;
}

export interface DecodedImageResult {
  summary: DecodedImageSummary;
  provenance: RawProvenance;
  planes: DecodedPlane[];
  pngDisplayAlpha?: Uint8Array;
}

export interface FixtureDescriptor {
  id: FixtureId | string;
  title: string;
  description: string;
  recommended_mode: string;
  seed: number;
  dimensions_summary: string;
}

export interface GeneratedFixtureResult {
  descriptor: FixtureDescriptor;
  summary: DecodedImageSummary;
  provenance: RawProvenance;
  groundTruth: Record<string, unknown>;
  planes: DecodedPlane[];
  companions: DecodedImageResult[];
}

export interface HistogramResult {
  bins: number[];
  bin_edges: number[];
  min: number;
  max: number;
  count: number;
  nan_count: number;
  mean: number;
  std_dev: number;
  median: number;
  mad: number;
  p01: number;
  p05: number;
  p95: number;
  p99: number;
  p99_9: number;
}

export interface AutoContrastBounds {
  min: number;
  max: number;
  low_percentile: number;
  high_percentile: number;
  clipped_low_count: number;
  clipped_high_count: number;
}

export interface SaturationReport {
  declared_bit_depth: number;
  inferred_effective_bit_depth: number;
  detector_ceiling: number;
  detector_floor: number;
  total_pixels: number;
  zero_pixel_count: number;
  near_saturated_count: number;
  saturated_pixel_count: number;
  saturated_fraction: number;
  max_value: number;
  max_contiguous_plateau: number;
  flat_top_plateau_detected: boolean;
  severity: 'none' | 'near_saturated' | 'saturated' | string;
}

export interface BlotDensitometryReport {
  width: number;
  height: number;
  background_radius_px: number;
  lane_count: number;
  lanes: Array<{
    lane: {
      lane_index: number;
      initial_center_x: number;
      lane_width_px: number;
      spine_x: number[];
      profile: number[];
      mean_profile: number[];
    };
    peaks: Array<{
      center_y: number;
      amplitude: number;
      sigma: number;
      fwhm: number;
      area: number;
      snr: number;
      cluster_y_start: number;
      cluster_y_end: number;
      cluster_r_squared: number;
      cluster_rmse: number;
      cluster_bic: number;
    }>;
    total_integrated_area: number;
  }>;
}

export interface BlotNormalizationReport {
  mode: string;
  lanes: Array<{
    lane_index: number;
    sample_id: string;
    condition: string;
    target_signal: number;
    normalizer_signal: number;
    lane_normalization_factor: number;
    normalized_signal: number;
    relative_fold_change: number;
  }>;
  normalizer_cv: number;
  hkp_cv_warning: boolean;
  hkp_anova_f: number | null;
  hkp_group_variation_warning: boolean;
  notes: string[];
}

export interface Reviewer2AuditReport {
  auditor_version: string;
  journal_profile: string;
  passed: boolean;
  error_count: number;
  warning_count: number;
  info_count: number;
  findings: Array<{
    rule_id: string;
    code: string;
    severity: string;
    panel_ids: string[];
    message: string;
    remediation: string;
  }>;
  duplication_matches: Array<{
    panel_a: string;
    panel_b: string;
    transform: string;
    ncc: number;
    phash_hamming: number;
  }>;
}

export interface ColocalizationResult {
  roi_pixel_count: number;
  pearson_r: number;
  manders_m1_unthresholded: number;
  manders_m2_unthresholded: number;
  manders_tm1: number;
  manders_tm2: number;
  manders_tm1_strict: number;
  manders_tm2_strict: number;
  costes_status: string;
  costes_thresholds_valid?: boolean;
  costes_slope_a: number;
  costes_intercept_b: number;
  costes_threshold_a: number;
  costes_threshold_b: number;
  costes_psf_block_size_px: number;
  costes_p_value: number;
  costes_z_score: number;
  costes_null_mean_r: number;
  costes_null_std_r: number;
  li_icq: number;
  unmasked_background_warning: boolean;
}

export interface SegmentationResult {
  width: number;
  height: number;
  objectCount: number;
  nucleiLabels: Uint32Array;
  wholeCellLabels?: Uint32Array;
  cytoplasmRingLabels?: Uint32Array;
  labelsSha256: string;
}

export interface Punctum {
  x: number;
  y: number;
  sigma: number;
  radius_px: number;
  amplitude: number;
  background: number;
  integrated_flux: number;
  snr: number;
  r_squared: number;
}

export interface NcTranslocationCell {
  cell_id: number;
  nuc_area_px: number;
  cyto_area_px: number;
  nuc_median: number;
  cyto_median: number;
  nuc_trimmed_mean: number;
  cyto_trimmed_mean: number;
  nc_ratio: number | null;
  log2_nc_ratio: number | null;
  nci: number | null;
}

export interface CompartmentStats {
  pixel_count: number;
  mean: number;
  median: number;
  trimmed_mean_10: number;
  integrated: number;
  std_dev: number;
  p10: number;
  p90: number;
}

export interface CellChannelIntensities {
  whole_cell: CompartmentStats;
  nucleus: CompartmentStats;
  cytoplasm: CompartmentStats;
  membrane: CompartmentStats;
}

export interface CellRecord {
  cell_id: number;
  experiment_id: string;
  biological_replicate_id: string;
  technical_replicate_id: string;
  centroid_x_px: number;
  centroid_y_px: number;
  centroid_x_um: number;
  centroid_y_um: number;
  area_px: number;
  area_um2: number;
  perimeter_px: number;
  perimeter_um: number;
  equiv_diameter_um: number;
  major_axis_um: number;
  minor_axis_um: number;
  eccentricity: number;
  orientation_rad: number;
  solidity: number;
  circularity: number;
  nucleus_area_um2: number;
  nc_area_ratio: number;
  intensities: Record<string, CellChannelIntensities>;
}

export interface SpatialPoint {
  id: number;
  x_um: number;
  y_um: number;
  phenotype?: string;
}

export interface NndSummary {
  source_count: number;
  target_count: number;
  distances_um: number[];
  mean_nnd_um: number;
  median_nnd_um: number;
  p25_nnd_um: number;
  p75_nnd_um: number;
}

export interface SpatialRipleyResult {
  tissue_area_um2: number;
  count_a: number;
  count_b: number;
  is_cross_type: boolean;
  curve: Array<{
    radius_um: number;
    k_value: number;
    l_centered: number;
    envelope_low_l: number | null;
    envelope_high_l: number | null;
  }>;
  auc_l_centered: number;
}

export interface ColonyPlateReport {
  control_plating_efficiency: number;
  wells: Array<{
    well_id: string;
    dose: number;
    seeded_cells: number;
    well_area_px: number;
    colony_count: number;
    mean_colony_area_px: number;
    mean_colony_area_mm2: number;
    total_colony_area_px: number;
    total_colony_area_mm2: number;
    pct_area_covered: number;
    plating_efficiency: number | null;
    surviving_fraction: number | null;
  }>;
}

export interface SpheroidResult {
  area_px: number;
  area_um2: number;
  centroid_x_px: number;
  centroid_y_px: number;
  equiv_diameter_um: number;
  major_axis_um: number;
  minor_axis_um: number;
  spherical_volume_um3: number;
  prolate_volume_um3: number;
  circularity: number;
  solidity: number;
  roughness_index: number;
  necrotic_core_area_ratio: number;
  necrotic_core_intensity_ratio: number | null;
  is_brightfield_proxy: boolean;
}

export interface ScratchWoundSeriesReport {
  calibrated_texture_threshold: number;
  initial_wound_area_px: number;
  final_pct_closure: number;
  front_velocity_px_per_h: number;
  front_velocity_um_per_h: number;
  area_closure_rate_um2_per_h: number;
  linear_fit_r_squared: number;
  is_horizontal?: boolean;
  wound_length_px?: number;
  timepoints: Array<{
    frame_index: number;
    time_hours: number;
    wound_area_px: number;
    wound_area_um2: number;
    mean_width_px: number;
    mean_width_um: number;
    width_std_px: number;
    pct_closure: number;
  }>;
}

export type StainPreset =
  | { preset: 'he' }
  | { preset: 'hdab' }
  | { preset: 'haec' }
  | { preset: 'fast_red_fast_blue_dab' }
  | { preset: 'custom'; matrix: [[number, number, number], [number, number, number], [number, number, number]] };

export interface HistologyParams {
  preset?: StainPreset;
  white_point_rgb?: [number, number, number] | null;
  tau_tissue_od?: number;
  tier_1_od?: number;
  tier_2_od?: number;
  tier_3_od?: number;
  segment_nuclei?: boolean;
  min_nucleus_area_px?: number;
  nuclei_h_maxima_h?: number;
  cytoplasm_ring_px?: number;
  um_per_px?: number | null;
}

export interface HistologyReport {
  preset: StainPreset;
  width: number;
  height: number;
  white_point_rgb: [number, number, number];
  stain_names: [string, string, string];
  stain_matrix: [[number, number, number], [number, number, number], [number, number, number]];
  condition_number: number;
  reconstruction_rmse: number;
  tissue_area_px: number;
  tissue_fraction: number;
  positive_area_px: number;
  positive_area_pct: number;
  pixel_tier_counts: [number, number, number, number];
  pixel_h_score: number;
  nuclei_count: number;
  nuclear_tier_counts: [number, number, number, number];
  nuclear_positive_pct: number;
  nuclear_h_score: number;
  allred_proportion_score: number;
  allred_intensity_score: number;
  allred_score: number;
  mean_stain1_od_tissue: number;
  mean_stain2_od_tissue: number;
  um_per_px: number | null;
  calibration_source: string;
  tissue_area_mm2: number | null;
  positive_area_mm2: number | null;
  nuclei_per_mm2: number | null;
}

export interface HistologyAnalysisResult {
  report: HistologyReport;
  stain1Od: Float32Array;
  stain2Od: Float32Array;
  stain3Od: Float32Array;
  tissueMask: Uint8Array;
  nucleiLabels: Uint32Array;
  tierMask: Uint8Array;
}

export interface Cytofluorogram2D {
  bins: number;
  min_a: number;
  max_a: number;
  min_b: number;
  max_b: number;
  total_pixels: number;
  max_bin_count: number;
  counts: number[];
  log_density: number[];
  costes_threshold_a: number | null;
  costes_threshold_b: number | null;
  costes_slope_a: number | null;
  costes_intercept_b: number | null;
  [key: string]: unknown;
}

export interface BlotPolarityReport {
  light_background: boolean;
  border_median: number;
  image_median: number;
  p01: number;
  p99: number;
  [key: string]: unknown;
}

export type SpectralUnmixResult = Float32Array[] & {
  channels: Float32Array[];
  condition_number: number;
  conditioning_warning: string | null;
};

export interface ColonyAssayWithMaskResult {
  width: number;
  height: number;
  report: ColonyPlateReport;
  labels: Uint32Array;
}

export interface SpheroidAssayWithMaskResult {
  width: number;
  height: number;
  report: SpheroidResult;
  labels: Uint32Array;
}

export interface ScratchWoundWithMasksResult {
  width: number;
  height: number;
  report: ScratchWoundSeriesReport;
  frameMasks: Uint8Array[];
}

export interface DriftCorrect2DResult {
  dx: number;
  dy: number;
  peakResponse: number;
  upsampleFactor: number;
}

export interface LinearStandardCurve {
  slope: number;
  intercept: number;
  r_squared: number;
  rmse: number;
  residuals: number[];
  pct_residuals: number[];
}

export type StainMatrix3x3 = [
  [number, number, number],
  [number, number, number],
  [number, number, number],
];

export interface MagicWandResult {
  width: number;
  height: number;
  mask: Uint8Array;
  areaPx: number;
  bbox: [number, number, number, number];
  contour: Array<[number, number]>;
}

export interface TrackedDetection {
  x_px: number;
  y_px: number;
  intensity?: number;
  area_px?: number;
}

export interface TrackingParams {
  max_link_dist_px?: number;
  max_gap_frames?: number;
  dt_hours?: number;
  pixel_size_um?: number;
  min_track_length?: number;
}

export interface TrackPoint {
  t: number;
  x_px: number;
  y_px: number;
  x_um: number;
  y_um: number;
}

export interface TrackSummary {
  track_id: number;
  points: TrackPoint[];
  total_distance_um: number;
  net_displacement_um: number;
  mean_speed_um_per_h: number;
  straightness: number;
  rose_points: Array<[number, number]>;
}

export interface MsdPoint {
  lag_frames: number;
  lag_hours: number;
  mean_msd_um2: number;
  n_pairs: number;
}

export interface TrackReport {
  frame_count: number;
  track_count: number;
  tracks: TrackSummary[];
  msd_curve: MsdPoint[];
  median_speed_um_per_h: number;
  median_straightness: number;
  median_net_displacement_um: number;
  median_total_distance_um: number;
}

export interface SkeletonParams {
  manual_threshold?: number | null;
  light_background?: boolean;
  pixel_size_um?: number;
  seed_x?: number | null;
  seed_y?: number | null;
  sholl_step_px?: number;
  sholl_max_radius_px?: number | null;
  max_thin_iters?: number;
}

export interface ShollBin {
  radius_px: number;
  radius_um: number;
  intersections: number;
}

export interface SkeletonAnalysisResult {
  width: number;
  height: number;
  threshold_used: number;
  skeletonMask: Uint8Array;
  skeleton_pixel_count: number;
  total_length_px: number;
  total_length_um: number;
  branch_points: Array<[number, number]>;
  endpoints: Array<[number, number]>;
  enclosed_loops_count: number;
  seed_x_px: number;
  seed_y_px: number;
  sholl_profile: ShollBin[];
  critical_radius_um: number;
  max_intersections: number;
}

export interface RoiTraceInput {
  roi_id: string;
  values: number[];
}

export interface KineticsParams {
  baseline_frames?: number;
  use_p10_baseline?: boolean;
  min_prominence_sd?: number;
  min_distance_frames?: number;
  dt_seconds?: number | null;
  f0_floor?: number;
}

export interface RoiKineticsResult {
  roi_id: string;
  f0: number;
  baseline_sd: number;
  df_f0: number[];
  peak_frames: number[];
  peak_amplitudes: number[];
  spike_count: number;
  mean_fwhm_frames: number;
  frequency_hz: number | null;
  auc: number;
}

export interface KineticsReport {
  frame_count: number;
  dt_seconds: number | null;
  rois: RoiKineticsResult[];
  mean_peak_df_f0: number;
  mean_frequency_hz: number | null;
}

export type WellRole = 'positive_control' | 'negative_control' | 'sample';

export interface HcsWellInput {
  well_id: string;
  row: number;
  col: number;
  role: WellRole;
  value: number;
}

export interface HcsWellScored extends HcsWellInput {
  pct_activity: number;
  z_score_vs_neg: number;
}

export type HcsQcVerdict = 'excellent' | 'marginal' | 'poor';

export interface HcsPlateReport {
  well_count: number;
  positive_count: number;
  negative_count: number;
  sample_count: number;
  mean_pos: number;
  sd_pos: number;
  mean_neg: number;
  sd_neg: number;
  z_prime: number;
  ssmd: number;
  signal_to_background: number;
  verdict: HcsQcVerdict;
  wells: HcsWellScored[];
}

export interface OnnxManifestInput {
  id: string;
  name: string;
  version: string;
  license: string;
  spdx_id?: string;
  spdxId?: string;
  commercial_safe?: boolean;
  commercialSafe?: boolean;
  expected_sha256?: string;
  expectedSha256?: string;
  size_mb?: number;
  sizeMb?: number;
  tasks?: string[];
  training_datasets?: string[];
  trainingDatasets?: string[];
  citation?: string;
  source_url?: string;
  sourceUrl?: string;
  notes?: string | null;
}

export interface OnnxManifestValidationReport {
  valid: boolean;
  reasons: string[];
}

export interface InstanSeg2DWasmParams {
  seed_threshold?: number;
  cluster_threshold?: number;
  min_area_px?: number;
  max_cluster_radius_px?: number;
  min_sigma?: number;
  max_instances?: number;
  sigma_is_log?: boolean;
}

export interface InstanSeg2DWasmInstance {
  id: number;
  seed_y: number;
  seed_x: number;
  seed_score: number;
  sigma: number;
  centroid_x: number;
  centroid_y: number;
  area_px: number;
}

export interface InstanSeg2DWasmResult {
  width: number;
  height: number;
  labels: Uint32Array;
  instances: InstanSeg2DWasmInstance[];
  object_count: number;
  cell_labels?: Uint32Array;
  cell_object_count?: number;
}

export interface Spotiflow2DWasmSpot {
  y: number;
  x: number;
  probability: number;
}

export interface Spotiflow2DWasmResult {
  width: number;
  height: number;
  labels: Uint32Array;
  spots: Spotiflow2DWasmSpot[];
  spot_count: number;
}

export interface OverlapTileSpecWasm {
  tile_index: number;
  row: number;
  col: number;
  y0: number;
  x0: number;
  height: number;
  width: number;
  core_y0: number;
  core_x0: number;
  core_y1: number;
  core_x1: number;
}

export interface ImageToImageTileInput {
  tile: OverlapTileSpecWasm;
  plane: Float32Array | number[];
}

export interface BoundaryWatershed2DWasmInstance {
  id: number;
  area_px: number;
  centroid_x: number;
  centroid_y: number;
  bbox: [number, number, number, number];
}

export interface BoundaryWatershed2DWasmResult {
  width: number;
  height: number;
  labels: Uint32Array;
  instances: BoundaryWatershed2DWasmInstance[];
  object_count: number;
}

export type CellCyclePhase = 'sub_g1' | 'g1' | 's' | 'g2_m' | 'polyploid';

export interface CellCycleReport {
  total_nuclei: number;
  g1_peak_intensity: number;
  g2m_peak_intensity: number;
  g2_g1_ratio: number;
  hist_edges: number[];
  hist_counts: number[];
  sub_g1_count: number;
  g1_count: number;
  s_count: number;
  g2_m_count: number;
  polyploid_count: number;
  sub_g1_pct: number;
  g1_pct: number;
  s_pct: number;
  g2_m_pct: number;
  polyploid_pct: number;
  phases: CellCyclePhase[];
  median_area_px: number;
  micronucleus_candidates: number[];
  micronucleus_count: number;
}

export interface FixtureParityDigest {
  descriptor: FixtureDescriptor;
  provenance: RawProvenance;
  companion_provenances: RawProvenance[];
  plane0_histogram: HistogramResult;
  plane0_auto_contrast: AutoContrastBounds;
  plane0_saturation: SaturationReport;
  quant_probe: Record<string, unknown>;
}

export type AssayWasmRequest =
  | {
      kind: 'colony';
      image: Float64Array | number[];
      width: number;
      height: number;
      wells: Array<{
        well_id: string;
        center_x: number;
        center_y: number;
        radius_px: number;
        dose: number;
        seeded_cells: number;
        is_control: boolean;
      }>;
      params?: Record<string, unknown>;
    }
  | {
      kind: 'spheroid';
      brightfield: Float64Array | number[];
      width: number;
      height: number;
      pixelSizeUm: number;
    }
  | {
      kind: 'scratch_wound';
      frames: Array<Float64Array | Uint8Array | Uint16Array | number[]>;
      width: number;
      height: number;
      params?: Record<string, unknown>;
    };

export type AssayWasmResult = ColonyPlateReport | SpheroidResult | ScratchWoundSeriesReport;

// Minimal structural typing for wasm-pack `--target web` output so `@pixelogy/data`
// compiles cleanly even before/after `wasm-pack build`.
interface WasmDecodedImageHandle {
  summary_json(): string;
  provenance_json(): string;
  plane_count(): number;
  plane_meta_json(index: number): string;
  plane_pixels(index: number): unknown;
  plane_le_bytes(index: number): Uint8Array;
  png_display_alpha(): Uint8Array;
  free(): void;
}

interface WasmGeneratedFixtureHandle {
  descriptor_json(): string;
  summary_json(): string;
  provenance_json(): string;
  ground_truth_json(): string;
  plane_count(): number;
  plane_meta_json(index: number): string;
  plane_pixels(index: number): unknown;
  plane_le_bytes(index: number): Uint8Array;
  companion_count(): number;
  companion_summary_json(companion_index: number): string;
  companion_provenance_json(companion_index: number): string;
  companion_plane_count(companion_index: number): number;
  companion_plane_meta_json(companion_index: number, plane_index: number): string;
  companion_plane_pixels(companion_index: number, plane_index: number): unknown;
  companion_plane_le_bytes(companion_index: number, plane_index: number): Uint8Array;
  free(): void;
}

interface WasmSegmentationHandle {
  width(): number;
  height(): number;
  object_count(): number;
  nuclei_labels_u32(): Uint32Array;
  whole_cell_labels_u32(): Uint32Array | undefined;
  cytoplasm_ring_labels_u32(): Uint32Array | undefined;
  summary_json(): string;
  free(): void;
}

interface WasmHistologyHandle {
  report_json(): string;
  stain1_od_f32(): Float32Array;
  stain2_od_f32(): Float32Array;
  stain3_od_f32(): Float32Array;
  tissue_mask_u8(): Uint8Array;
  nuclei_labels_u32(): Uint32Array;
  tier_mask_u8(): Uint8Array;
  free(): void;
}

interface WasmColonyAssayHandle {
  width(): number;
  height(): number;
  report_json(): string;
  labels_u32(): Uint32Array;
  free(): void;
}

interface WasmSpheroidAssayHandle {
  width(): number;
  height(): number;
  report_json(): string;
  labels_u32(): Uint32Array;
  free(): void;
}

interface WasmScratchWoundHandle {
  width(): number;
  height(): number;
  frame_count(): number;
  report_json(): string;
  frame_mask_u8(frame_index: number): Uint8Array;
  free(): void;
}

interface WasmSpectralUnmixHandle {
  width(): number;
  height(): number;
  channel_count(): number;
  condition_number(): number;
  conditioning_warning(): string | undefined;
  channel_f32(index: number): Float32Array;
  free(): void;
}

interface WasmMagicWandHandle {
  mask_u8(): Uint8Array;
  meta_json(): string;
  free(): void;
}

interface WasmSkeletonHandle {
  skeleton_mask_u8(): Uint8Array;
  report_json(): string;
  free(): void;
}

interface PixelogyWasmModule {
  default: (moduleOrPath?: unknown) => Promise<unknown>;
  sniff_format_json(bytes: Uint8Array, filename_hint?: string): string;
  decode_imagej_roi_wasm(bytes: Uint8Array): string;
  decode_imagej_roi_zip_wasm(bytes: Uint8Array): string;
  encode_imagej_roi_wasm(roi_json: string): Uint8Array;
  encode_imagej_roi_zip_wasm(rois_json: string): Uint8Array;
  decode_bytes_wasm(bytes: Uint8Array, filename_hint?: string): WasmDecodedImageHandle;
  decode_bytes_for_display_wasm(bytes: Uint8Array, filename_hint?: string): WasmDecodedImageHandle;
  list_fixtures_json(): string;
  generate_fixture_wasm(id: string): WasmGeneratedFixtureHandle;
  compute_bytes_provenance_json(bytes: Uint8Array): string;
  compute_histogram_u8_json(pixels: Uint8Array, num_bins?: number): string;
  compute_histogram_u16_json(pixels: Uint16Array, num_bins: number): string;
  compute_histogram_f32_json(pixels: Float32Array, num_bins: number): string;
  detect_saturation_u8_json(pixels: Uint8Array, width: number, height: number): string;
  detect_saturation_u16_json(
    pixels: Uint16Array,
    width: number,
    height: number,
    declared_bit_depth: number,
  ): string;
  detect_saturation_i16_json(
    pixels: Int16Array,
    width: number,
    height: number,
    declared_bit_depth: number,
  ): string;
  detect_saturation_f32_json(
    pixels: Float32Array,
    width: number,
    height: number,
    declared_bit_depth: number,
  ): string;
  run_blot_densitometry_json(
    pixels_f64: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  detect_blot_polarity_json(pixels_f64: Float64Array, width: number, height: number): string;
  run_blot_normalization_json(lanes_json: string, mode_json?: string): string;
  run_reviewer2_audit_json(input_json: string): string;
  generate_methods_boilerplate_wasm(input_json: string): string;
  run_colocalization_json(
    channel_a: Float64Array,
    channel_b: Float64Array,
    width: number,
    height: number,
    params_json?: string,
    roi_mask?: Uint8Array,
  ): string;
  run_cytofluorogram_2d(
    channel_a: Float64Array,
    channel_b: Float64Array,
    width: number,
    height: number,
    bins: number,
    roi_mask?: Uint8Array,
    costes_overlay_json?: string,
  ): string;
  run_histology_deconvolution(
    r: Float64Array,
    g: Float64Array,
    b: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmHistologyHandle;
  run_histology_deconvolution_interleaved(
    rgb: Float64Array,
    samples_per_pixel: number,
    width: number,
    height: number,
    params_json?: string,
  ): WasmHistologyHandle;
  run_detect_puncta_json(
    image: Float64Array,
    width: number,
    height: number,
    params_json?: string,
    use_dog?: boolean,
  ): string;
  run_nc_translocation_json(
    signal: Float64Array,
    nuc_labels: Uint32Array,
    cyto_labels: Uint32Array,
    local_bg: number,
  ): string;
  run_segmentation_wasm(
    image: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmSegmentationHandle;
  run_extract_cell_table_json(
    nuc_labels: Uint32Array,
    whole_cell_labels: Uint32Array | undefined,
    width: number,
    height: number,
    pixel_size_um: number,
    channel_names_json: string,
    flat_channels_f64: Float64Array,
    experiment_id?: string,
    biological_replicate_id?: string,
    technical_replicate_id?: string,
  ): string;
  run_cross_nnd_json(sources_json: string, targets_json: string): string;
  run_spatial_ripley_json(
    points_a_json: string,
    points_b_json: string | undefined,
    tissue_mask: Uint8Array,
    mask_width: number,
    mask_height: number,
    pixel_size_um: number,
    radii_um: Float64Array,
    n_permutations: number,
    seed: bigint,
    all_points_json?: string,
  ): string;
  run_colony_assay_with_mask(
    image: Float64Array,
    width: number,
    height: number,
    wells_json?: string,
    params_json?: string,
  ): WasmColonyAssayHandle;
  run_spheroid_assay_with_mask(
    brightfield: Float64Array,
    live_fluo: Float64Array | undefined,
    dead_fluo: Float64Array | undefined,
    width: number,
    height: number,
    pixel_size_um: number,
  ): WasmSpheroidAssayHandle;
  run_scratch_wound_with_masks(
    flat_frames: Float64Array,
    frame_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): WasmScratchWoundHandle;
  run_colony_assay_json(
    image: Float64Array,
    width: number,
    height: number,
    wells_json: string,
    params_json?: string,
  ): string;
  run_spheroid_assay_json(
    brightfield: Float64Array,
    width: number,
    height: number,
    pixel_size_um: number,
  ): string;
  run_scratch_wound_assay_json(
    flat_frames: Float64Array,
    frame_count: number,
    width: number,
    height: number,
    params_json?: string,
  ): string;
  run_drift_correct_2d_json(
    ref_plane: Float64Array,
    moving_plane: Float64Array,
    width: number,
    height: number,
    upsample_factor?: number,
    apply_hann_window?: boolean,
  ): string;
  run_flat_field_correct_f32(
    plane: Float64Array,
    dark: Float64Array | undefined,
    flat: Float64Array,
    width: number,
    height: number,
    eps?: number,
  ): Float32Array;
  run_spectral_unmix_wasm(
    flat_planes: Float64Array,
    channel_count: number,
    mixing_matrix: Float64Array,
    num_fluorophores: number,
    width: number,
    height: number,
  ): WasmSpectralUnmixHandle;
  run_standard_curve_json(xs: Float64Array, ys: Float64Array): string;
  run_estimate_stain_vectors_json(
    stain1_rgb: Float64Array,
    stain2_rgb: Float64Array,
    white_point_rgb?: Float64Array,
  ): string;
  run_magic_wand_wasm(
    plane: Float64Array,
    width: number,
    height: number,
    seed_x: number,
    seed_y: number,
    tolerance: number,
  ): WasmMagicWandHandle;
  run_track_objects_json(frames_json: string, params_json?: string): string;
  run_skeleton_sholl_wasm(
    plane: Float64Array,
    width: number,
    height: number,
    params_json?: string,
  ): WasmSkeletonHandle;
  run_kinetics_df_f0_json(roi_traces_json: string, params_json?: string): string;
  run_ratiometric_plane_f32(
    numerator: Float64Array,
    denominator: Float64Array,
    denom_floor: number,
  ): Float32Array;
  run_cell_cycle_dna_json(integrated_dapi: Float64Array, areas_px: Float64Array): string;
  run_hcs_plate_qc_json(wells_json: string): string;
  compute_fixture_parity_digest_json(id: string): string;
  validate_onnx_manifest_wasm(manifest_json: string): string;
  decode_instanseg_2d_wasm(
    seed_map: Float32Array,
    offset_y: Float32Array,
    offset_x: Float32Array,
    sigma_map: Float32Array,
    height: number,
    width: number,
    params_json: string,
  ): string;
  decode_spotiflow_2d_wasm(
    prob_map: Float32Array,
    flow_s0: Float32Array,
    flow_s1: Float32Array,
    flow_s2: Float32Array,
    height: number,
    width: number,
    prob_thresh: number,
    min_distance_px: number,
  ): string;
  blend_image_to_image_tiles_wasm(
    tiles_json: string,
    full_height: number,
    full_width: number,
  ): Float32Array;
  decode_boundary_watershed_2d_wasm(
    fg_prob: Float32Array,
    boundary_prob: Float32Array,
    height: number,
    width: number,
    fg_thresh: number,
    min_area_px: number,
  ): string;
}

let wasmModulePromise: Promise<PixelogyWasmModule> | null = null;

function isNodeRuntime(): boolean {
  return (
    typeof process !== 'undefined' &&
    typeof process.versions === 'object' &&
    Boolean(process.versions?.node)
  );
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

/**
 * Lazily initialize the `pixelogy-wasm` WebAssembly module (idempotent singleton).
 * Works identically in Browser Web Studio (`fetch` via `import.meta.url`) and Node/Vitest
 * (`fs.readFile` on `../wasm/pixelogy_wasm_bg.wasm`).
 */
export async function initPixelogyWasm(
  wasmModuleOrUrl?: URL | string | ArrayBuffer | ArrayBufferView | WebAssembly.Module,
): Promise<void> {
  await ensureWasm(wasmModuleOrUrl);
}

/** Return the initialized raw `pixelogy-wasm` module namespace for sibling bridges. */
export async function getPixelogyWasmModule(): Promise<Record<string, unknown>> {
  return (await ensureWasm()) as unknown as Record<string, unknown>;
}

async function loadFileUrlBytesInNode(url: URL): Promise<Uint8Array> {
  const fsSpec = 'node:' + 'fs/promises';
  const urlSpec = 'node:' + 'url';
  const fsMod = (await import(/* @vite-ignore */ fsSpec)) as {
    readFile(path: string): Promise<Uint8Array>;
  };
  const urlMod = (await import(/* @vite-ignore */ urlSpec)) as {
    fileURLToPath(url: URL): string;
  };
  return fsMod.readFile(urlMod.fileURLToPath(url));
}

async function ensureWasm(
  wasmModuleOrUrl?: URL | string | ArrayBuffer | ArrayBufferView | WebAssembly.Module,
): Promise<PixelogyWasmModule> {
  if (!wasmModulePromise) {
    wasmModulePromise = (async () => {
      const wasmJsPath = '../wasm/pixelogy_wasm.js';
      const mod = (await import(/* @vite-ignore */ wasmJsPath)) as PixelogyWasmModule;

      if (wasmModuleOrUrl !== undefined) {
        if (
          isNodeRuntime() &&
          (wasmModuleOrUrl instanceof URL || typeof wasmModuleOrUrl === 'string')
        ) {
          const parsedUrl =
            wasmModuleOrUrl instanceof URL
              ? wasmModuleOrUrl
              : wasmModuleOrUrl.startsWith('file:')
                ? new URL(wasmModuleOrUrl)
                : null;
          if (parsedUrl && parsedUrl.protocol === 'file:') {
            const bytes = await loadFileUrlBytesInNode(parsedUrl);
            await mod.default({ module_or_path: bytes });
            return mod;
          }
        }
        await mod.default({ module_or_path: wasmModuleOrUrl });
        return mod;
      }

      const wasmUrl = new URL('../wasm/pixelogy_wasm_bg.wasm', import.meta.url);
      if (isNodeRuntime() && wasmUrl.protocol === 'file:') {
        const bytes = await loadFileUrlBytesInNode(wasmUrl);
        await mod.default({ module_or_path: bytes });
      } else {
        await mod.default({ module_or_path: wasmUrl });
      }
      return mod;
    })().catch((err) => {
      wasmModulePromise = null;
      throw err;
    });
  }
  return wasmModulePromise;
}

export async function sniffFormatWasm(
  bytes: Uint8Array,
  filenameHint?: string,
): Promise<SniffResult> {
  const mod = await ensureWasm();
  return JSON.parse(mod.sniff_format_json(bytes, filenameHint)) as SniffResult;
}

/** Decode one ImageJ/Fiji `.roi` file. */
export async function decodeImageJRoiWasm(bytes: Uint8Array): Promise<ImageJRoi> {
  const mod = await ensureWasm();
  return JSON.parse(mod.decode_imagej_roi_wasm(bytes)) as ImageJRoi;
}

/** Decode every `.roi` entry of an ImageJ/Fiji `RoiSet.zip`. */
export async function decodeImageJRoiZipWasm(bytes: Uint8Array): Promise<ImageJRoi[]> {
  const mod = await ensureWasm();
  return JSON.parse(mod.decode_imagej_roi_zip_wasm(bytes)) as ImageJRoi[];
}

/** Encode one ROI as `.roi` bytes. Omitted fields use the ImageJ defaults. */
export async function encodeImageJRoiWasm(roi: Partial<ImageJRoi>): Promise<Uint8Array> {
  const mod = await ensureWasm();
  return mod.encode_imagej_roi_wasm(JSON.stringify(roi));
}

/** Encode ROIs as an ImageJ/Fiji `RoiSet.zip`. Repeated names get unique entry names. */
export async function encodeImageJRoiZipWasm(rois: Partial<ImageJRoi>[]): Promise<Uint8Array> {
  const mod = await ensureWasm();
  return mod.encode_imagej_roi_zip_wasm(JSON.stringify(rois));
}

export async function decodeBytesWasm(
  bytes: Uint8Array,
  filenameHint?: string,
  options?: { includeLeBytes?: boolean; includePngDisplayAlpha?: boolean },
): Promise<DecodedImageResult> {
  const mod = await ensureWasm();
  const handle = options?.includePngDisplayAlpha
    ? mod.decode_bytes_for_display_wasm(bytes, filenameHint)
    : mod.decode_bytes_wasm(bytes, filenameHint);
  try {
    const summary = JSON.parse(handle.summary_json()) as DecodedImageSummary;
    const provenance = JSON.parse(handle.provenance_json()) as RawProvenance;
    const count = handle.plane_count();
    const planes: DecodedPlane[] = [];
    for (let i = 0; i < count; i += 1) {
      const meta = JSON.parse(handle.plane_meta_json(i)) as PlaneMeta;
      const pixels = handle.plane_pixels(i) as TypedPixelArray;
      const plane: DecodedPlane = { meta, pixels };
      if (options?.includeLeBytes) {
        plane.leBytes = handle.plane_le_bytes(i);
      }
      planes.push(plane);
    }
    const pngDisplayAlpha = options?.includePngDisplayAlpha ? handle.png_display_alpha() : undefined;
    return pngDisplayAlpha?.length
      ? { summary, provenance, planes, pngDisplayAlpha }
      : { summary, provenance, planes };
  } finally {
    handle.free();
  }
}

export async function listFixturesWasm(): Promise<FixtureDescriptor[]> {
  const mod = await ensureWasm();
  return JSON.parse(mod.list_fixtures_json()) as FixtureDescriptor[];
}

export async function generateFixtureWasm(
  id: FixtureId | string,
  options?: { includeLeBytes?: boolean; includeCompanions?: boolean },
): Promise<GeneratedFixtureResult> {
  const mod = await ensureWasm();
  const handle = mod.generate_fixture_wasm(id);
  const includeCompanions = options?.includeCompanions ?? true;
  const includeLeBytes = options?.includeLeBytes ?? false;
  try {
    const descriptor = JSON.parse(handle.descriptor_json()) as FixtureDescriptor;
    const summary = JSON.parse(handle.summary_json()) as DecodedImageSummary;
    const provenance = JSON.parse(handle.provenance_json()) as RawProvenance;
    const groundTruth = JSON.parse(handle.ground_truth_json()) as Record<string, unknown>;

    const count = handle.plane_count();
    const planes: DecodedPlane[] = [];
    for (let i = 0; i < count; i += 1) {
      const meta = JSON.parse(handle.plane_meta_json(i)) as PlaneMeta;
      const pixels = handle.plane_pixels(i) as TypedPixelArray;
      const plane: DecodedPlane = { meta, pixels };
      if (includeLeBytes) {
        plane.leBytes = handle.plane_le_bytes(i);
      }
      planes.push(plane);
    }

    const companions: DecodedImageResult[] = [];
    if (includeCompanions) {
      const compCount = handle.companion_count();
      for (let c = 0; c < compCount; c += 1) {
        const compSummary = JSON.parse(handle.companion_summary_json(c)) as DecodedImageSummary;
        const compProv = JSON.parse(handle.companion_provenance_json(c)) as RawProvenance;
        const compPlaneCount = handle.companion_plane_count(c);
        const compPlanes: DecodedPlane[] = [];
        for (let p = 0; p < compPlaneCount; p += 1) {
          const meta = JSON.parse(handle.companion_plane_meta_json(c, p)) as PlaneMeta;
          const pixels = handle.companion_plane_pixels(c, p) as TypedPixelArray;
          const plane: DecodedPlane = { meta, pixels };
          if (includeLeBytes) {
            plane.leBytes = handle.companion_plane_le_bytes(c, p);
          }
          compPlanes.push(plane);
        }
        companions.push({ summary: compSummary, provenance: compProv, planes: compPlanes });
      }
    }

    return { descriptor, summary, provenance, groundTruth, planes, companions };
  } finally {
    handle.free();
  }
}

export async function computeBytesProvenanceWasm(bytes: Uint8Array): Promise<BytesProvenance> {
  const mod = await ensureWasm();
  return JSON.parse(mod.compute_bytes_provenance_json(bytes)) as BytesProvenance;
}

export async function computeHistogramWasm(
  pixels: TypedPixelArray,
  numBins = 256,
): Promise<HistogramResult> {
  const mod = await ensureWasm();
  if (pixels instanceof Uint8Array) {
    return JSON.parse(mod.compute_histogram_u8_json(pixels, numBins)) as HistogramResult;
  }
  if (pixels instanceof Uint16Array) {
    return JSON.parse(mod.compute_histogram_u16_json(pixels, numBins)) as HistogramResult;
  }
  if (pixels instanceof Float32Array) {
    return JSON.parse(mod.compute_histogram_f32_json(pixels, numBins)) as HistogramResult;
  }
  const asF32 = new Float32Array(pixels.length);
  for (let i = 0; i < pixels.length; i += 1) {
    asF32[i] = pixels[i]!;
  }
  return JSON.parse(mod.compute_histogram_f32_json(asF32, numBins)) as HistogramResult;
}

export async function detectSaturationWasm(
  pixels: TypedPixelArray,
  width: number,
  height: number,
  declaredBitDepth?: number,
): Promise<SaturationReport> {
  const mod = await ensureWasm();
  if (pixels instanceof Uint8Array) {
    return JSON.parse(mod.detect_saturation_u8_json(pixels, width, height)) as SaturationReport;
  }
  if (pixels instanceof Uint16Array) {
    return JSON.parse(
      mod.detect_saturation_u16_json(pixels, width, height, declaredBitDepth ?? 16),
    ) as SaturationReport;
  }
  if (pixels instanceof Int16Array) {
    return JSON.parse(
      mod.detect_saturation_i16_json(pixels, width, height, declaredBitDepth ?? 16),
    ) as SaturationReport;
  }
  return JSON.parse(
    mod.detect_saturation_f32_json(pixels, width, height, declaredBitDepth ?? 32),
  ) as SaturationReport;
}

export async function runBlotDensitometryWasm(
  pixels: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: Record<string, unknown>,
): Promise<BlotDensitometryReport> {
  const mod = await ensureWasm();
  const f64 = toFloat64Array(pixels);
  const raw = mod.run_blot_densitometry_json(
    f64,
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  return JSON.parse(raw) as BlotDensitometryReport;
}

export async function detectBlotPolarityWasm(
  pixels: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
): Promise<BlotPolarityReport> {
  const mod = await ensureWasm();
  const raw = mod.detect_blot_polarity_json(toFloat64Array(pixels), width, height);
  return JSON.parse(raw) as BlotPolarityReport;
}

export async function runBlotNormalizationWasm(
  lanes: Array<{
    lane_index: number;
    sample_id: string;
    condition: string;
    is_control: boolean;
    target_signal: number;
    normalizer_signal: number;
  }>,
  mode: 'total_protein_max' | 'total_protein_median' | 'housekeeping_protein' = 'total_protein_max',
): Promise<BlotNormalizationReport> {
  const mod = await ensureWasm();
  const raw = mod.run_blot_normalization_json(JSON.stringify(lanes), JSON.stringify(mode));
  return JSON.parse(raw) as BlotNormalizationReport;
}

export async function runReviewer2AuditWasm(
  input: Record<string, unknown>,
): Promise<Reviewer2AuditReport> {
  const mod = await ensureWasm();
  return JSON.parse(mod.run_reviewer2_audit_json(JSON.stringify(input))) as Reviewer2AuditReport;
}

export async function generateMethodsBoilerplateWasm(
  input: Record<string, unknown>,
): Promise<string> {
  const mod = await ensureWasm();
  return mod.generate_methods_boilerplate_wasm(JSON.stringify(input));
}

export async function runColocalizationWasm(
  channelA: Float64Array | TypedPixelArray | number[],
  channelB: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: Record<string, unknown>,
  roiMask?: Uint8Array,
): Promise<ColocalizationResult> {
  const mod = await ensureWasm();
  const raw = mod.run_colocalization_json(
    toFloat64Array(channelA),
    toFloat64Array(channelB),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
    roiMask,
  );
  return JSON.parse(raw) as ColocalizationResult;
}

export async function runCytofluorogram2dWasm(params: {
  channelA: Float64Array | TypedPixelArray | number[];
  channelB: Float64Array | TypedPixelArray | number[];
  width: number;
  height: number;
  bins?: number;
  roiMask?: Uint8Array;
  costesOverlay?: ColocalizationResult;
}): Promise<Cytofluorogram2D> {
  const mod = await ensureWasm();
  const raw = mod.run_cytofluorogram_2d(
    toFloat64Array(params.channelA),
    toFloat64Array(params.channelB),
    params.width,
    params.height,
    params.bins ?? 64,
    params.roiMask,
    params.costesOverlay ? JSON.stringify(params.costesOverlay) : undefined,
  );
  return JSON.parse(raw) as Cytofluorogram2D;
}

export async function runHistologyDeconvolutionWasm(
  input:
    | {
        r: Float64Array | TypedPixelArray | number[];
        g: Float64Array | TypedPixelArray | number[];
        b: Float64Array | TypedPixelArray | number[];
        width: number;
        height: number;
        params?: HistologyParams;
      }
    | {
        interleavedRgb: Float64Array | TypedPixelArray | number[];
        samplesPerPixel?: number;
        width: number;
        height: number;
        params?: HistologyParams;
      },
): Promise<HistologyAnalysisResult> {
  const mod = await ensureWasm();
  const paramsJson = input.params ? JSON.stringify(input.params) : undefined;
  const handle =
    'interleavedRgb' in input
      ? mod.run_histology_deconvolution_interleaved(
          toFloat64Array(input.interleavedRgb),
          input.samplesPerPixel ?? 3,
          input.width,
          input.height,
          paramsJson,
        )
      : mod.run_histology_deconvolution(
          toFloat64Array(input.r),
          toFloat64Array(input.g),
          toFloat64Array(input.b),
          input.width,
          input.height,
          paramsJson,
        );
  try {
    return {
      report: JSON.parse(handle.report_json()) as HistologyReport,
      stain1Od: handle.stain1_od_f32(),
      stain2Od: handle.stain2_od_f32(),
      stain3Od: handle.stain3_od_f32(),
      tissueMask: handle.tissue_mask_u8(),
      nucleiLabels: handle.nuclei_labels_u32(),
      tierMask: handle.tier_mask_u8(),
    };
  } finally {
    handle.free();
  }
}

export async function runDetectPunctaWasm(
  image: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: Record<string, unknown>,
  useDog = false,
): Promise<Punctum[]> {
  const mod = await ensureWasm();
  const raw = mod.run_detect_puncta_json(
    toFloat64Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
    useDog,
  );
  return JSON.parse(raw) as Punctum[];
}

export async function runNcTranslocationWasm(
  signal: Float64Array | TypedPixelArray | number[],
  nucLabels: Uint32Array,
  cytoLabels: Uint32Array,
  localBg = 0,
): Promise<NcTranslocationCell[]> {
  const mod = await ensureWasm();
  const raw = mod.run_nc_translocation_json(
    toFloat64Array(signal),
    nucLabels,
    cytoLabels,
    localBg,
  );
  return JSON.parse(raw) as NcTranslocationCell[];
}

export async function runSegmentationWasm(
  image: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: Record<string, unknown>,
): Promise<SegmentationResult> {
  const mod = await ensureWasm();
  const handle = mod.run_segmentation_wasm(
    toFloat64Array(image),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const summary = JSON.parse(handle.summary_json()) as { labels_sha256: string };
    return {
      width: handle.width(),
      height: handle.height(),
      objectCount: handle.object_count(),
      nucleiLabels: handle.nuclei_labels_u32(),
      wholeCellLabels: handle.whole_cell_labels_u32(),
      cytoplasmRingLabels: handle.cytoplasm_ring_labels_u32(),
      labelsSha256: summary.labels_sha256,
    };
  } finally {
    handle.free();
  }
}

export async function runExtractCellTableWasm(params: {
  nucLabels: Uint32Array;
  wholeCellLabels?: Uint32Array;
  width: number;
  height: number;
  pixelSizeUm: number;
  channels: Array<{ name: string; data: Float64Array | TypedPixelArray | number[] }>;
  experimentId?: string;
  biologicalReplicateId?: string;
  technicalReplicateId?: string;
}): Promise<CellRecord[]> {
  const mod = await ensureWasm();
  if (
    !Number.isSafeInteger(params.width) ||
    !Number.isSafeInteger(params.height) ||
    params.width <= 0 ||
    params.height <= 0
  ) {
    throw new RangeError(`Invalid extractCellTable dimensions: ${params.width}x${params.height}`);
  }
  const n = params.width * params.height;
  if (!Number.isSafeInteger(n) || n <= 0) {
    throw new RangeError(`Invalid extractCellTable pixel count for ${params.width}x${params.height}`);
  }
  const flat = new Float64Array(params.channels.length * n);
  const names: string[] = [];
  for (let c = 0; c < params.channels.length; c += 1) {
    const ch = params.channels[c]!;
    if (ch.data.length !== n) {
      throw new RangeError(
        `extractCellTable channel "${ch.name}" length ${ch.data.length} does not match ${params.width}x${params.height} (${n})`,
      );
    }
    names.push(ch.name);
    const offset = c * n;
    for (let i = 0; i < n; i += 1) {
      flat[offset + i] = ch.data[i]!;
    }
  }
  const raw = mod.run_extract_cell_table_json(
    params.nucLabels,
    params.wholeCellLabels,
    params.width,
    params.height,
    params.pixelSizeUm,
    JSON.stringify(names),
    flat,
    params.experimentId,
    params.biologicalReplicateId,
    params.technicalReplicateId,
  );
  return JSON.parse(raw) as CellRecord[];
}

export async function runCrossNndWasm(
  sources: SpatialPoint[],
  targets: SpatialPoint[],
): Promise<NndSummary> {
  const mod = await ensureWasm();
  const norm = (pts: SpatialPoint[]) =>
    pts.map((p) => ({ id: p.id, x_um: p.x_um, y_um: p.y_um, phenotype: p.phenotype ?? '' }));
  const raw = mod.run_cross_nnd_json(JSON.stringify(norm(sources)), JSON.stringify(norm(targets)));
  return JSON.parse(raw) as NndSummary;
}

export async function runSpatialMetricsWasm(params: {
  pointsA: Array<[number, number]>;
  pointsB?: Array<[number, number]>;
  allPoints?: Array<[number, number]>;
  tissueMask: Uint8Array;
  maskWidth: number;
  maskHeight: number;
  pixelSizeUm: number;
  radiiUm: Float64Array | number[];
  nPermutations?: number;
  seed?: number;
}): Promise<SpatialRipleyResult> {
  const mod = await ensureWasm();
  const seed = params.seed ?? 42;
  if (!Number.isSafeInteger(seed) || seed < 0) {
    throw new RangeError(`Invalid runSpatialMetricsWasm seed (${String(seed)}): expected a non-negative safe integer`);
  }
  const raw = mod.run_spatial_ripley_json(
    JSON.stringify(params.pointsA),
    params.pointsB ? JSON.stringify(params.pointsB) : undefined,
    params.tissueMask,
    params.maskWidth,
    params.maskHeight,
    params.pixelSizeUm,
    toFloat64Array(params.radiiUm),
    params.nPermutations ?? 0,
    BigInt(seed),
    params.allPoints ? JSON.stringify(params.allPoints) : undefined,
  );
  return JSON.parse(raw) as SpatialRipleyResult;
}

export async function runColonyAssayWithMaskWasm(params: {
  image: Float64Array | TypedPixelArray | number[];
  width: number;
  height: number;
  wells?: Array<{
    well_id: string;
    center_x: number;
    center_y: number;
    radius_px: number;
    dose: number;
    seeded_cells: number;
    is_control: boolean;
  }>;
  options?: Record<string, unknown>;
}): Promise<ColonyAssayWithMaskResult> {
  const mod = await ensureWasm();
  const handle = mod.run_colony_assay_with_mask(
    toFloat64Array(params.image),
    params.width,
    params.height,
    params.wells ? JSON.stringify(params.wells) : undefined,
    params.options ? JSON.stringify(params.options) : undefined,
  );
  try {
    return {
      width: handle.width(),
      height: handle.height(),
      report: JSON.parse(handle.report_json()) as ColonyPlateReport,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runSpheroidAssayWithMaskWasm(params: {
  brightfield: Float64Array | TypedPixelArray | number[];
  liveFluo?: Float64Array | TypedPixelArray | number[];
  deadFluo?: Float64Array | TypedPixelArray | number[];
  width: number;
  height: number;
  pixelSizeUm: number;
}): Promise<SpheroidAssayWithMaskResult> {
  const mod = await ensureWasm();
  const handle = mod.run_spheroid_assay_with_mask(
    toFloat64Array(params.brightfield),
    params.liveFluo ? toFloat64Array(params.liveFluo) : undefined,
    params.deadFluo ? toFloat64Array(params.deadFluo) : undefined,
    params.width,
    params.height,
    params.pixelSizeUm,
  );
  try {
    return {
      width: handle.width(),
      height: handle.height(),
      report: JSON.parse(handle.report_json()) as SpheroidResult,
      labels: handle.labels_u32(),
    };
  } finally {
    handle.free();
  }
}

export async function runScratchWoundWithMasksWasm(params: {
  frames: Array<Float64Array | TypedPixelArray | number[]>;
  width: number;
  height: number;
  options?: Record<string, unknown>;
}): Promise<ScratchWoundWithMasksResult> {
  const mod = await ensureWasm();
  if (
    !Number.isSafeInteger(params.width) ||
    !Number.isSafeInteger(params.height) ||
    params.width <= 0 ||
    params.height <= 0
  ) {
    throw new RangeError(`Invalid scratch_wound dimensions: ${params.width}x${params.height}`);
  }
  const frameLen = params.width * params.height;
  const flat = new Float64Array(params.frames.length * frameLen);
  for (let t = 0; t < params.frames.length; t += 1) {
    const frame = params.frames[t]!;
    if (frame.length !== frameLen) {
      throw new RangeError(
        `scratch_wound frame[${t}] length ${frame.length} does not match ${params.width}x${params.height} (${frameLen})`,
      );
    }
    const offset = t * frameLen;
    for (let i = 0; i < frameLen; i += 1) {
      flat[offset + i] = frame[i]!;
    }
  }
  const handle = mod.run_scratch_wound_with_masks(
    flat,
    params.frames.length,
    params.width,
    params.height,
    params.options ? JSON.stringify(params.options) : undefined,
  );
  try {
    const report = JSON.parse(handle.report_json()) as ScratchWoundSeriesReport;
    const count = handle.frame_count();
    const frameMasks: Uint8Array[] = [];
    for (let t = 0; t < count; t += 1) {
      frameMasks.push(handle.frame_mask_u8(t));
    }
    return {
      width: handle.width(),
      height: handle.height(),
      report,
      frameMasks,
    };
  } finally {
    handle.free();
  }
}

export async function runAssayWasm(request: AssayWasmRequest): Promise<AssayWasmResult> {
  const mod = await ensureWasm();
  if (request.kind === 'colony') {
    const raw = mod.run_colony_assay_json(
      toFloat64Array(request.image),
      request.width,
      request.height,
      JSON.stringify(request.wells),
      request.params ? JSON.stringify(request.params) : undefined,
    );
    return JSON.parse(raw) as ColonyPlateReport;
  }
  if (request.kind === 'spheroid') {
    const raw = mod.run_spheroid_assay_json(
      toFloat64Array(request.brightfield),
      request.width,
      request.height,
      request.pixelSizeUm,
    );
    return JSON.parse(raw) as SpheroidResult;
  }
  if (!Number.isSafeInteger(request.width) || !Number.isSafeInteger(request.height) || request.width <= 0 || request.height <= 0) {
    throw new RangeError(`Invalid scratch_wound dimensions: ${request.width}x${request.height}`);
  }
  const frameLen = request.width * request.height;
  const flat = new Float64Array(request.frames.length * frameLen);
  for (let t = 0; t < request.frames.length; t += 1) {
    const frame = request.frames[t]!;
    if (frame.length !== frameLen) {
      throw new RangeError(
        `scratch_wound frame[${t}] length ${frame.length} does not match ${request.width}x${request.height} (${frameLen})`,
      );
    }
    const offset = t * frameLen;
    for (let i = 0; i < frameLen; i += 1) {
      flat[offset + i] = frame[i]!;
    }
  }
  const raw = mod.run_scratch_wound_assay_json(
    flat,
    request.frames.length,
    request.width,
    request.height,
    request.params ? JSON.stringify(request.params) : undefined,
  );
  return JSON.parse(raw) as ScratchWoundSeriesReport;
}

export async function computeFixtureParityDigestWasm(
  id: FixtureId | string,
): Promise<FixtureParityDigest> {
  const mod = await ensureWasm();
  return JSON.parse(mod.compute_fixture_parity_digest_json(id)) as FixtureParityDigest;
}

export async function runDriftCorrect2dWasm(
  refPlane: Float64Array | TypedPixelArray | number[],
  movingPlane: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  upsampleFactor = 10,
  applyHannWindow = true,
): Promise<DriftCorrect2DResult> {
  const mod = await ensureWasm();
  const raw = JSON.parse(
    mod.run_drift_correct_2d_json(
      toFloat64Array(refPlane),
      toFloat64Array(movingPlane),
      width,
      height,
      upsampleFactor,
      applyHannWindow,
    ),
  ) as {
    shift_x: number;
    shift_y: number;
    peak_correlation: number;
    upsample_factor: number;
  };
  return {
    dx: raw.shift_x,
    dy: raw.shift_y,
    peakResponse: raw.peak_correlation,
    upsampleFactor: raw.upsample_factor,
  };
}

export async function runFlatFieldCorrectWasm(
  plane: Float64Array | TypedPixelArray | number[],
  dark: Float64Array | TypedPixelArray | number[] | null | undefined,
  flat: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  eps = 1e-6,
): Promise<Float32Array> {
  const mod = await ensureWasm();
  return mod.run_flat_field_correct_f32(
    toFloat64Array(plane),
    dark ? toFloat64Array(dark) : undefined,
    toFloat64Array(flat),
    width,
    height,
    eps,
  );
}

export async function runSpectralUnmixWasm(
  planes: Array<Float64Array | TypedPixelArray | number[]>,
  mixingMatrix: Float64Array | number[] | number[][],
  width: number,
  height: number,
  numFluorophores?: number,
): Promise<SpectralUnmixResult> {
  const mod = await ensureWasm();
  const m = planes.length;
  if (m === 0) {
    throw new RangeError('runSpectralUnmixWasm requires at least 1 observed channel plane');
  }
  if (
    !Number.isSafeInteger(width) ||
    !Number.isSafeInteger(height) ||
    width <= 0 ||
    height <= 0
  ) {
    throw new RangeError(`Invalid runSpectralUnmixWasm dimensions: ${width}x${height}`);
  }
  const n = width * height;
  if (!Number.isSafeInteger(n) || n <= 0) {
    throw new RangeError(`Invalid runSpectralUnmixWasm pixel count for ${width}x${height}`);
  }
  const flatPlanes = new Float64Array(m * n);
  for (let c = 0; c < m; c += 1) {
    const p = planes[c]!;
    if (p.length !== n) {
      throw new RangeError(
        `spectral unmix plane[${c}] length ${p.length} does not match ${width}x${height} (${n})`,
      );
    }
    const off = c * n;
    for (let i = 0; i < n; i += 1) {
      flatPlanes[off + i] = p[i]!;
    }
  }
  let flatMat: Float64Array;
  let k: number;
  if (Array.isArray(mixingMatrix) && Array.isArray(mixingMatrix[0])) {
    const rows = mixingMatrix as number[][];
    if (rows.length !== m) {
      throw new RangeError(
        `spectral unmix mixingMatrix row count (${rows.length}) does not match channel plane count (${m})`,
      );
    }
    const rowWidth = rows[0]!.length;
    k = numFluorophores ?? rowWidth;
    if (!Number.isSafeInteger(k) || k <= 0) {
      throw new RangeError(`Invalid spectral unmix fluorophore count: ${k}`);
    }
    flatMat = new Float64Array(rows.length * k);
    for (let r = 0; r < rows.length; r += 1) {
      const row = rows[r];
      if (!Array.isArray(row) || row.length !== k) {
        throw new RangeError(
          `spectral unmix mixingMatrix must be rectangular (${m}x${k}); row ${r} has length ${Array.isArray(row) ? row.length : 0}`,
        );
      }
      for (let j = 0; j < k; j += 1) {
        flatMat[r * k + j] = row[j]!;
      }
    }
  } else {
    flatMat = toFloat64Array(mixingMatrix as Float64Array | number[]);
    k = numFluorophores ?? Math.floor(flatMat.length / m);
    if (!Number.isSafeInteger(k) || k <= 0 || flatMat.length !== m * k) {
      throw new RangeError(
        `spectral unmix flat mixingMatrix length (${flatMat.length}) must equal ${m}x${k} (${m * k})`,
      );
    }
  }
  const handle = mod.run_spectral_unmix_wasm(flatPlanes, m, flatMat, k, width, height);
  try {
    const channels: Float32Array[] = [];
    const cnt = handle.channel_count();
    for (let i = 0; i < cnt; i += 1) {
      channels.push(handle.channel_f32(i));
    }
    const conditionNumber = handle.condition_number();
    const conditioningWarning = handle.conditioning_warning() ?? null;
    const result = Object.assign(channels, {
      channels: [...channels],
      condition_number: conditionNumber,
      conditioning_warning: conditioningWarning,
    }) as SpectralUnmixResult;
    return result;
  } finally {
    handle.free();
  }
}

export async function runStandardCurveWasm(
  xs: Float64Array | number[],
  ys: Float64Array | number[],
): Promise<LinearStandardCurve> {
  const mod = await ensureWasm();
  return JSON.parse(
    mod.run_standard_curve_json(toFloat64Array(xs), toFloat64Array(ys)),
  ) as LinearStandardCurve;
}

export async function runEstimateStainVectorsWasm(
  stain1Rgb: [number, number, number],
  stain2Rgb: [number, number, number],
  whitePointRgb?: [number, number, number],
): Promise<StainMatrix3x3> {
  const mod = await ensureWasm();
  return JSON.parse(
    mod.run_estimate_stain_vectors_json(
      toFloat64Array(stain1Rgb),
      toFloat64Array(stain2Rgb),
      whitePointRgb ? toFloat64Array(whitePointRgb) : undefined,
    ),
  ) as StainMatrix3x3;
}

export async function runMagicWandWasm(
  plane: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  seedX: number,
  seedY: number,
  tolerance: number,
): Promise<MagicWandResult> {
  const mod = await ensureWasm();
  const handle = mod.run_magic_wand_wasm(
    toFloat64Array(plane),
    width,
    height,
    seedX,
    seedY,
    tolerance,
  );
  try {
    const meta = JSON.parse(handle.meta_json()) as {
      width: number;
      height: number;
      area_px: number;
      bbox: [number, number, number, number];
      contour: Array<[number, number]>;
    };
    return {
      width: meta.width,
      height: meta.height,
      mask: handle.mask_u8(),
      areaPx: meta.area_px,
      bbox: meta.bbox,
      contour: meta.contour,
    };
  } finally {
    handle.free();
  }
}

export async function runTrackObjectsWasm(
  frames: TrackedDetection[][],
  params?: TrackingParams,
): Promise<TrackReport> {
  const mod = await ensureWasm();
  return JSON.parse(
    mod.run_track_objects_json(
      JSON.stringify(frames),
      params ? JSON.stringify(params) : undefined,
    ),
  ) as TrackReport;
}

export async function runSkeletonShollWasm(
  plane: Float64Array | TypedPixelArray | number[],
  width: number,
  height: number,
  params?: SkeletonParams,
): Promise<SkeletonAnalysisResult> {
  const mod = await ensureWasm();
  const handle = mod.run_skeleton_sholl_wasm(
    toFloat64Array(plane),
    width,
    height,
    params ? JSON.stringify(params) : undefined,
  );
  try {
    const rep = JSON.parse(handle.report_json()) as Omit<SkeletonAnalysisResult, 'skeletonMask'>;
    return {
      ...rep,
      skeletonMask: handle.skeleton_mask_u8(),
    };
  } finally {
    handle.free();
  }
}

export async function runKineticsDfF0Wasm(
  roiTraces: RoiTraceInput[],
  params?: KineticsParams,
): Promise<KineticsReport> {
  const mod = await ensureWasm();
  return JSON.parse(
    mod.run_kinetics_df_f0_json(
      JSON.stringify(roiTraces),
      params ? JSON.stringify(params) : undefined,
    ),
  ) as KineticsReport;
}

export async function runRatiometricPlaneWasm(
  numerator: Float64Array | TypedPixelArray | number[],
  denominator: Float64Array | TypedPixelArray | number[],
  denomFloor = 1e-3,
): Promise<Float32Array> {
  const mod = await ensureWasm();
  return mod.run_ratiometric_plane_f32(
    toFloat64Array(numerator),
    toFloat64Array(denominator),
    denomFloor,
  );
}

export async function runCellCycleDnaWasm(
  integratedDapi: Float64Array | number[],
  areasPx: Float64Array | number[],
): Promise<CellCycleReport> {
  const mod = await ensureWasm();
  return JSON.parse(
    mod.run_cell_cycle_dna_json(toFloat64Array(integratedDapi), toFloat64Array(areasPx)),
  ) as CellCycleReport;
}

export async function runHcsPlateQcWasm(wells: HcsWellInput[]): Promise<HcsPlateReport> {
  const mod = await ensureWasm();
  return JSON.parse(mod.run_hcs_plate_qc_json(JSON.stringify(wells))) as HcsPlateReport;
}

export async function validateOnnxManifestWasm(
  manifest: OnnxManifestInput | string,
): Promise<OnnxManifestValidationReport> {
  const mod = await ensureWasm();
  const payload = typeof manifest === 'string' ? manifest : JSON.stringify(manifest);
  return JSON.parse(mod.validate_onnx_manifest_wasm(payload)) as OnnxManifestValidationReport;
}

export async function decodeInstanSeg2dWasm(
  seedMap: Float32Array | number[],
  offsetY: Float32Array | number[],
  offsetX: Float32Array | number[],
  sigmaMap: Float32Array | number[],
  height: number,
  width: number,
  params?: InstanSeg2DWasmParams,
): Promise<InstanSeg2DWasmResult> {
  const mod = await ensureWasm();
  const raw = JSON.parse(
    mod.decode_instanseg_2d_wasm(
      toFloat32Array(seedMap),
      toFloat32Array(offsetY),
      toFloat32Array(offsetX),
      toFloat32Array(sigmaMap),
      height,
      width,
      params ? JSON.stringify(params) : '',
    ),
  ) as {
    width: number;
    height: number;
    labels: number[];
    instances: InstanSeg2DWasmInstance[];
    object_count: number;
    cell_labels?: number[];
    cell_object_count?: number;
  };
  return {
    width: raw.width,
    height: raw.height,
    labels: Uint32Array.from(raw.labels),
    instances: raw.instances,
    object_count: raw.object_count,
    ...(raw.cell_labels ? { cell_labels: Uint32Array.from(raw.cell_labels) } : {}),
    ...(raw.cell_object_count !== undefined ? { cell_object_count: raw.cell_object_count } : {}),
  };
}

export async function decodeSpotiflow2dWasm(
  probMap: Float32Array | number[],
  flowS0: Float32Array | number[],
  flowS1: Float32Array | number[],
  flowS2: Float32Array | number[],
  height: number,
  width: number,
  probThresh = 0.5,
  minDistancePx = 2,
): Promise<Spotiflow2DWasmResult> {
  const mod = await ensureWasm();
  const raw = JSON.parse(
    mod.decode_spotiflow_2d_wasm(
      toFloat32Array(probMap),
      toFloat32Array(flowS0),
      toFloat32Array(flowS1),
      toFloat32Array(flowS2),
      height,
      width,
      probThresh,
      minDistancePx,
    ),
  ) as {
    width: number;
    height: number;
    labels: number[];
    spots: Spotiflow2DWasmSpot[];
    spot_count: number;
  };
  return {
    width: raw.width,
    height: raw.height,
    labels: Uint32Array.from(raw.labels),
    spots: raw.spots,
    spot_count: raw.spot_count,
  };
}

export async function blendImageToImageTilesWasm(
  tiles: ImageToImageTileInput[],
  fullHeight: number,
  fullWidth: number,
): Promise<Float32Array> {
  const mod = await ensureWasm();
  const serializable = tiles.map((entry) => ({
    tile: entry.tile,
    plane: entry.plane instanceof Float32Array ? Array.from(entry.plane) : entry.plane,
  }));
  return mod.blend_image_to_image_tiles_wasm(
    JSON.stringify(serializable),
    fullHeight,
    fullWidth,
  );
}

export async function decodeBoundaryWatershed2dWasm(
  fgProb: Float32Array | number[],
  boundaryProb: Float32Array | number[],
  height: number,
  width: number,
  fgThresh = 0.5,
  minAreaPx = 4,
): Promise<BoundaryWatershed2DWasmResult> {
  const mod = await ensureWasm();
  const raw = JSON.parse(
    mod.decode_boundary_watershed_2d_wasm(
      toFloat32Array(fgProb),
      toFloat32Array(boundaryProb),
      height,
      width,
      fgThresh,
      minAreaPx,
    ),
  ) as {
    width: number;
    height: number;
    labels: number[];
    instances: BoundaryWatershed2DWasmInstance[];
    object_count: number;
  };
  return {
    width: raw.width,
    height: raw.height,
    labels: Uint32Array.from(raw.labels),
    instances: raw.instances,
    object_count: raw.object_count,
  };
}
