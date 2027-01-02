//! Deterministic Wave Alpha / v0.4 headless HPC commands for `pixelogy-hpc`.
//!
//! Wires every newly merged v0.4 pure-Rust engine into `pixelogy-hpc v4 <subcommand>` with
//! structured `--json` output, deterministic execution, and permanent RUO preservation where
//! applicable (e.g., QPI & Virtual Staining).

use crate::exit_codes::{CliError, EXIT_OK};
use crate::quantify::{load_input_image, plane_to_grayscale_f64};
use clap::{Subcommand, ValueEnum};
use pixelogy_codecs::zarr::{
    read_ome_zarr_region_path, OmeZarrRegionRequest, ShardIndex, ShardingIndexedConfig,
};
use pixelogy_engine::calibration::{
    audit_acquisition_qc, build_microscope_health_passport, calibrate_from_beads_3d,
    estimate_single_image_gain, AcquisitionChannelInput, AcquisitionQcConfig, BeadCalibrationConfig,
    BeadChannelInput, PassportMetadata, SingleImageGainConfig,
};
use pixelogy_engine::clem::{
    compute_clem_loocv_uncertainty, compute_clem_loocv_uncertainty_3d, fit_tps_2d, fit_tps_3d,
    interpolate_masks_between_slices, warp_points_tps_2d, SpatialErrorMapSpec, TpsTransform2d,
};
use pixelogy_engine::dag_runner::{
    export_nextflow_module, export_slurm_array_script, export_snakemake_rule, NextflowExportConfig,
    PipelineRecipeV1, QuantDagExecutor, QuantPlane, RawQuantInputs, SlurmExportConfig,
    SnakemakeExportConfig,
};
use pixelogy_engine::fewshot_adapt::{
    evaluate_instance_segmentation, extract_lightweight_multiscale_features, fit_fewshot_adapter,
    predict_fewshot_adapter, propose_prompts_by_example, DenseFeatureMap, ExemplarPrompt,
    FewShotFitConfig, FewShotPredictConfig, LightweightFeatureConfig, PromptByExampleConfig,
};
use pixelogy_engine::filament3d::{
    classify_dendritic_spines_3d_with_params, compute_sholl_3d, trace_filaments_3d,
    FilamentTraceParams, FilamentTree3D, SpineCandidate3D, SpineClassificationParams,
};
use pixelogy_engine::flows::{
    decode_gradient_flows_2d, decode_gradient_flows_3d, GradientFlowParams,
};
use pixelogy_engine::lightsheet::{
    compute_volume_sharpness_metric, fuse_multiview_volumes_3d_with_params,
    register_multiview_beads_3d, BeadPoint3d, BeadRegistrationParams, FusionParams,
    FusionWeightMode, Transform3d, Volume3d,
};
use pixelogy_engine::qpi::{
    aggregate_virtual_stain_uncertainty, quantify_qpi_dry_mass, QpiDryMassConfig, QpiFrameInput,
    VirtualStainUncertaintyConfig, QPI_RUO_NOTICE, VIRTUAL_STAIN_RUO_NOTICE,
};
use pixelogy_engine::simulator::{
    audit_assay_sensitivity, baseline_threshold_evaluator, estimate_acquisition_profile,
    synthesize_physical_phantom, AssaySensitivitySpec, PhantomSimulationSpec,
};
use pixelogy_engine::spatial_reassign::{
    getis_ord_gi_star, identify_spatial_niches, ligand_receptor_spatial_coexpression,
    neighborhood_contact_enrichment, reassign_transcripts_baysor_style,
    spatial_autocorrelation_morans_i, BaysorReassignParams, CellMorphologyPrior,
    LigandReceptorPair, SpatialCell, TranscriptObservation,
};
use pixelogy_engine::stats::{
    build_superplot_summary, compare_conditions_hierarchical, fit_random_intercept_lme,
    HierarchicalObservation, LmeEstimationMethod, SuperPlotOptions,
};
use pixelogy_engine::stitching::{
    apply_basic_shading, estimate_basic_shading, stitch_mosaic_grid, BasicShadingParams,
    MosaicStitchParams,
};
use pixelogy_engine::study::{
    audit_selected_representative, blind_study, select_objective_representative_fovs,
    unblind_study, validate_blinding_state, BlindingSampleInput, FovMetricRecord,
    StudyBlindingState,
};
use pixelogy_engine::surfaces3d::{
    classify_spots_relative_to_surfaces, compute_surface_to_surface_distances, export_mesh_gltf_json,
    export_mesh_obj, extract_label_surface_mesh_3d, extract_surface_mesh_3d,
};
use pixelogy_engine::tiled_executor::{HaloTileConfig, HaloTiledExecutor, SliceTileSource, TileGridPlan, VecTileSink};
use pixelogy_engine::tma::{
    dearray_tma_slide, join_tma_clinical_map, TmaClinicalRecord, TmaDearrayParams,
    TmaDearrayResult,
};
use pixelogy_engine::tracking::{
    apply_lineage_edit, detect_calcium_peaks, estimate_and_correct_drift_3d_with_params,
    link_lineage_4d, DriftCorrectionParams, FluorescenceTrace, LineageEdit, LineageForest,
    LineageTrackingParams, TrackDetection3D, TrackastraEdgeScores,
};
use pixelogy_engine::uncertainty::{build_triage_queue, TriageConfig};
use pixelogy_export::reviewer_sandbox::{
    build_reviewer_sandbox_bundle, extract_embedded_sandbox_payload_json, verify_sandbox_manifest,
    CellMeasurementRow, LabelMaskInput, ProvenanceLedgerMetadata, RawChannelPixels,
    RawChannelPlane, ReviewerLutId, ReviewerSandboxInput,
};
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Structured output envelope for every `pixelogy-hpc v4 <subcommand>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V4CommandOutput {
    pub engine: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub action: Option<String>,
    pub result: serde_json::Value,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ruo_notice: Option<String>,
}

/// Top-level `pixelogy-hpc v4` subcommands for Wave Alpha engines.
#[derive(Debug, Subcommand)]
pub enum V4Command {
    /// Few-shot neural adapter training, inference, prompt-by-example, and instance evaluation.
    Fewshot {
        #[command(subcommand)]
        action: FewshotAction,
    },
    /// Hardest-30 uncertainty triage queue (TTA disagreement + boundary entropy + morphology).
    Triage {
        /// JSON input file or inline JSON matching `TriageCliInput`.
        input: String,
    },
    /// Deterministic Quant-vs-Display DAG recipe validation, execution, and HPC export.
    Dag {
        #[command(subcommand)]
        action: DagAction,
    },
    /// Halo-padded teravoxel tile grid planning and stitched instance execution.
    Tiled {
        #[command(subcommand)]
        action: TiledAction,
    },
    /// BaSiC flat-field shading estimation/correction and multi-tile mosaic stitching.
    Stitch {
        #[command(subcommand)]
        action: StitchAction,
    },
    /// Multi-view light-sheet 3D bead registration and content-aware volume fusion.
    Lightsheet {
        #[command(subcommand)]
        action: LightsheetAction,
    },
    /// 3D marching-cubes surface extraction, OBJ/glTF export, distances, and spot classification.
    Surfaces3d {
        #[command(subcommand)]
        action: Surfaces3dAction,
    },
    /// 3D neurite/filament tracing, 3D Sholl analysis, and dendritic spine classification.
    Filament3d {
        #[command(subcommand)]
        action: Filament3dAction,
    },
    /// 4D lineage tracking, 3D drift correction, audited lineage edits, and calcium peak detection.
    Track4d {
        #[command(subcommand)]
        action: Track4dAction,
    },
    /// Baysor-style transcript reassignment and spatial neighborhood/niche/LR statistics.
    Baysor {
        #[command(subcommand)]
        action: BaysorAction,
    },
    /// TMA core grid de-arraying and clinical metadata joining.
    Tma {
        #[command(subcommand)]
        action: TmaAction,
    },
    /// CLEM 2D/3D Thin-Plate Spline warp, LOOCV registration uncertainty, and SDF mask interpolation.
    Clem {
        #[command(subcommand)]
        action: ClemAction,
    },
    /// Quantitative Phase Imaging (QPI) dry-mass growth and virtual-stain ensemble uncertainty.
    Qpi {
        #[command(subcommand)]
        action: QpiAction,
    },
    /// SuperPlots hierarchical summaries, random-intercept LME, and pseudoreplication guards.
    Superplots {
        #[command(subcommand)]
        action: SuperplotsAction,
    },
    /// Physics-grounded MDE simulator, acquisition profiler, and assay sensitivity sweep.
    Mde {
        #[command(subcommand)]
        action: MdeAction,
    },
    /// 3D bead PSF/chromatic calibration, camera gain, acquisition QC, and health passport.
    Calibration {
        #[command(subcommand)]
        action: CalibrationAction,
    },
    /// Cryptographic study blinding (`blake3-xof-etm-chacha8-v1`), unblinding, and validation.
    Blinding {
        #[command(subcommand)]
        action: BlindingAction,
    },
    /// Objective median representative FOV picker and cherry-picking outlier audit.
    RepPicker {
        #[command(subcommand)]
        action: RepPickerAction,
    },
    /// Zero-install self-contained HTML Reviewer Sandbox bundle export & manifest verification.
    ReviewerSandbox {
        #[command(subcommand)]
        action: ReviewerSandboxAction,
    },
    /// OME-Zarr v3 `sharding_indexed` metadata/index inspection and native region reading.
    ZarrShard {
        #[command(subcommand)]
        action: ZarrShardAction,
    },
    /// Cellpose/Omnipose 2D & 3D gradient flow decoding.
    Flows {
        #[command(subcommand)]
        action: FlowsAction,
    },
    /// Verified Figure Protocol (`pixelogy-verify`) cryptographic receipt & artifact verification.
    VerifyFigure {
        #[command(subcommand)]
        action: VerifyFigureAction,
    },
}

#[derive(Debug, Subcommand)]
pub enum FewshotAction {
    /// Extract lightweight multiscale features, fit a few-shot adapter, and predict probabilities/labels.
    FitPredict {
        /// JSON input file or inline JSON (`FewshotFitPredictInput`).
        input: String,
    },
    /// Propose SAM 2.1 bounding boxes by example similarity on a dense feature map.
    ProposePrompts {
        /// JSON input file or inline JSON (`FewshotProposePromptsInput`).
        input: String,
    },
    /// Evaluate predicted instance segmentation against ground truth at an IoU threshold.
    Evaluate {
        /// JSON input file or inline JSON (`FewshotEvaluateInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum DagAction {
    /// Validate a `PipelineRecipeV1` JSON file (strict Display != Quant isolation) and print canonical SHA-256.
    Validate {
        /// Path to `PipelineRecipeV1` JSON file or inline JSON.
        recipe: String,
    },
    /// Execute a `PipelineRecipeV1` DAG on linear `f64` input planes.
    Run {
        /// Path to `DagRunInput` JSON file or inline JSON.
        input: String,
    },
    /// Export a Slurm array batch script from a `PipelineRecipeV1` recipe.
    ExportSlurm {
        /// Path to `PipelineRecipeV1` JSON file or inline JSON.
        recipe: String,
        /// Optional `SlurmExportConfig` JSON file or inline JSON.
        #[arg(long)]
        config: Option<String>,
        /// Optional output path to write the script.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export a Nextflow DSL2 module from a `PipelineRecipeV1` recipe.
    ExportNextflow {
        /// Path to `PipelineRecipeV1` JSON file or inline JSON.
        recipe: String,
        /// Optional `NextflowExportConfig` JSON file or inline JSON.
        #[arg(long)]
        config: Option<String>,
        /// Optional output path to write the module.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Export a Snakemake rule from a `PipelineRecipeV1` recipe.
    ExportSnakemake {
        /// Path to `PipelineRecipeV1` JSON file or inline JSON.
        recipe: String,
        /// Optional `SnakemakeExportConfig` JSON file or inline JSON.
        #[arg(long)]
        config: Option<String>,
        /// Optional output path to write the rule.
        #[arg(long)]
        out: Option<PathBuf>,
    },
}

#[derive(Debug, Subcommand)]
pub enum TiledAction {
    /// Compute a memory-bounded 2D/3D halo tile grid plan.
    Plan {
        /// Volume shape `Z,Y,X` (e.g. `1,2048,2048`).
        #[arg(long)]
        shape: String,
        /// Optional `HaloTileConfig` JSON file or inline JSON.
        #[arg(long)]
        config: Option<String>,
        /// Optional bytes per voxel override.
        #[arg(long)]
        bytes_per_voxel: Option<usize>,
    },
    /// Execute deterministic halo-padded instance thresholding and seam stitching on a JSON volume.
    StitchLabels {
        /// JSON input file or inline JSON (`TiledStitchInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum StitchAction {
    /// Estimate a BaSiC flat-field and dark-field shading model from a stack of tiles.
    BasicShading {
        /// JSON input file or inline JSON (`BasicShadingInput`).
        input: String,
    },
    /// Stitch a 2D mosaic tile grid with phase-correlation refinement and blending.
    Mosaic {
        /// JSON input file or inline JSON (`MosaicStitchInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum LightsheetAction {
    /// Register two 3D bead point clouds via geometric descriptor matching + RANSAC + Kabsch/Affine.
    RegisterBeads {
        /// JSON input file or inline JSON (`LightsheetRegisterInput`).
        input: String,
    },
    /// Fuse multi-view 3D volumes using uniform or content-aware gradient/entropy weighting.
    Fuse {
        /// JSON input file or inline JSON (`LightsheetFuseInput`).
        input: String,
    },
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum MeshExportFormat {
    Json,
    Obj,
    Gltf,
}

#[derive(Debug, Subcommand)]
pub enum Surfaces3dAction {
    /// Extract a 3D marching-cubes surface mesh from a scalar field or instance label volume.
    Extract {
        /// JSON input file or inline JSON (`SurfaceExtractInput`).
        input: String,
        /// Optional mesh export format (`json`, `obj`, `gltf`).
        #[arg(long, value_enum, default_value_t = MeshExportFormat::Json)]
        format: MeshExportFormat,
        /// Optional path to write OBJ/glTF text artifact.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Compute exact surface-to-surface distances between two 3D label volumes.
    Distances {
        /// JSON input file or inline JSON (`SurfaceDistancesInput`).
        input: String,
    },
    /// Classify 3D spots as inside, contact, or outside relative to 3D surface labels.
    SpotRelations {
        /// JSON input file or inline JSON (`SpotRelationsInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum Filament3dAction {
    /// Trace 3D neurite/filament trees from a scalar volume and soma seeds.
    Trace {
        /// JSON input file or inline JSON (`FilamentTraceInput`).
        input: String,
    },
    /// Compute 3D Sholl intersection profile from a traced `FilamentTree3D`.
    Sholl {
        /// JSON input file or inline JSON (`FilamentShollInput`).
        input: String,
    },
    /// Classify 3D dendritic spines (mushroom/stubby/thin/filopodia) against a dendrite tree.
    Spines {
        /// JSON input file or inline JSON (`FilamentSpinesInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum Track4dAction {
    /// Link 4D objects across timepoints into a mitotic lineage forest.
    Lineage {
        /// JSON input file or inline JSON (`LineageTrackInput`).
        input: String,
    },
    /// Estimate and correct global 3D sample drift across frames.
    DriftCorrect {
        /// JSON input file or inline JSON (`DriftCorrectInput`).
        input: String,
    },
    /// Apply an audited human lineage edit (`LineageEdit`) to a `LineageForest`.
    ApplyEdit {
        /// JSON input file or inline JSON (`LineageEditInput`).
        input: String,
    },
    /// Detect calcium/fluorescence spikes from a single track trace.
    CalciumPeaks {
        /// JSON input file or inline JSON (`CalciumPeaksInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum BaysorAction {
    /// Reassign spatial transcripts using Baysor-style joint spatial + transcriptional EM.
    Reassign {
        /// JSON input file or inline JSON (`BaysorReassignInput`).
        input: String,
    },
    /// Compute permutation-tested cell-type neighborhood contact enrichment.
    ContactEnrichment {
        /// JSON input file or inline JSON (`ContactEnrichmentInput`).
        input: String,
    },
    /// Compute Moran's I spatial autocorrelation for a gene.
    MoransI {
        /// JSON input file or inline JSON (`SpatialGeneQueryInput`).
        input: String,
    },
    /// Compute Getis-Ord Gi* spatial hotspot scores for a gene.
    GiStar {
        /// JSON input file or inline JSON (`SpatialGeneQueryInput`).
        input: String,
    },
    /// Identify cellular spatial niches via deterministic neighborhood clustering.
    Niches {
        /// JSON input file or inline JSON (`SpatialNichesInput`).
        input: String,
    },
    /// Compute permutation-tested ligand-receptor spatial co-expression.
    LigandReceptor {
        /// JSON input file or inline JSON (`LigandReceptorInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum TmaAction {
    /// De-array a TMA slide thumbnail (image path/fixture ID or JSON payload) into indexed cores.
    Dearray {
        /// Image path, built-in fixture ID, or JSON input (`TmaDearrayInput`).
        input: String,
        /// Optional `TmaDearrayParams` JSON string or file (when `input` is an image).
        #[arg(long)]
        params: Option<String>,
        /// Lateral pixel pitch in micrometers per pixel (default `10.0` for image thumbnails).
        #[arg(long)]
        um_per_px: Option<f64>,
    },
    /// Join a TMA de-array result against clinical metadata records.
    JoinClinical {
        /// JSON input file or inline JSON (`TmaJoinClinicalInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum ClemAction {
    /// Fit a 2D Thin-Plate Spline (TPS) transform from source and target landmarks.
    FitTps2d {
        /// JSON input file or inline JSON (`ClemLandmarks2dInput`).
        input: String,
    },
    /// Warp 2D query coordinates with a fitted `TpsTransform2d`.
    WarpPoints2d {
        /// JSON input file or inline JSON (`ClemWarpPoints2dInput`).
        input: String,
    },
    /// Compute 2D CLEM leave-one-out cross-validation (LOOCV) registration uncertainty & error ellipses.
    Loocv2d {
        /// JSON input file or inline JSON (`ClemLoocv2dInput`).
        input: String,
    },
    /// Fit a 3D Thin-Plate Spline (TPS) transform from 3D landmarks.
    FitTps3d {
        /// JSON input file or inline JSON (`ClemLandmarks3dInput`).
        input: String,
    },
    /// Compute 3D CLEM LOOCV registration uncertainty & error ellipsoids.
    Loocv3d {
        /// JSON input file or inline JSON (`ClemLoocv3dInput`).
        input: String,
    },
    /// Interpolate intermediate 2D instance masks between two Z slices via exact SDFs.
    InterpolateMasks {
        /// JSON input file or inline JSON (`ClemInterpolateMasksInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum QpiAction {
    /// Quantify single-cell optical dry mass (pg) and growth rates from QPI phase frames.
    DryMass {
        /// JSON input file or inline JSON (`QpiDryMassInput`).
        input: String,
    },
    /// Aggregate virtual-stain ensemble passes into pixelwise uncertainty & quality verdict.
    VirtualStainUncertainty {
        /// JSON input file or inline JSON (`VirtualStainInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum SuperplotsAction {
    /// Build a hierarchical SuperPlot summary (biological vs technical replicate aggregation).
    Summary {
        /// JSON input file or inline JSON (`SuperplotSummaryInput`).
        input: String,
    },
    /// Fit a pure-Rust random-intercept Linear Mixed-Effects (LME) model.
    Lme {
        /// JSON input file or inline JSON (`SuperplotLmeInput`).
        input: String,
    },
    /// Run a complete hierarchical comparison (SuperPlot + LME + Welch + permutation + pseudoreplication guard).
    Compare {
        /// JSON input file or inline JSON (`SuperplotCompareInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum MdeAction {
    /// Estimate camera noise/acquisition profile from a 2D image or JSON pixel buffer.
    EstimateProfile {
        /// Image path, built-in fixture ID, or JSON input (`MdeProfileInput`).
        input: String,
    },
    /// Synthesize a physics-grounded microscopy phantom (PSF + Poisson shot + read noise).
    SynthesizePhantom {
        /// JSON input file or inline JSON (`MdePhantomInput`).
        input: String,
    },
    /// Run an analytical + Monte Carlo assay sensitivity & Minimum Detectable Effect (MDE) sweep.
    AuditSensitivity {
        /// JSON input file or inline JSON (`AssaySensitivitySpec`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum CalibrationAction {
    /// Calibrate 3D empirical PSF and chromatic aberration polynomials from fluorescent bead stacks.
    Beads {
        /// JSON input file or inline JSON (`CalibrationBeadsInput`).
        input: String,
    },
    /// Estimate camera conversion gain from a single image.
    CameraGain {
        /// JSON input file or inline JSON (`CalibrationCameraGainInput`).
        input: String,
    },
    /// Audit acquisition QC (focus, Nyquist sampling, saturation, illumination flatness, bleedthrough).
    AcquisitionQc {
        /// JSON input file or inline JSON (`CalibrationQcInput`).
        input: String,
    },
    /// Build a complete Microscope Health Passport combining QC and optional bead/camera calibration.
    Passport {
        /// JSON input file or inline JSON (`CalibrationPassportInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum BlindingAction {
    /// Cryptographically blind study sample labels with `blake3-xof-etm-chacha8-v1`.
    Blind {
        /// JSON input file or inline JSON (`BlindingBlindInput`).
        input: String,
    },
    /// Decrypt and audit-verify a blinded study state using the blinding passphrase.
    Unblind {
        /// JSON input file or inline JSON (`BlindingUnblindInput`).
        input: String,
    },
    /// Validate integrity digests of a `StudyBlindingState` without unblinding.
    Validate {
        /// Path to `StudyBlindingState` JSON file or inline JSON.
        state: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum RepPickerAction {
    /// Select objective median-closest representative FOVs per condition with anti-cherry-pick stats.
    Select {
        /// JSON input file or inline JSON (`RepPickerSelectInput`).
        input: String,
    },
    /// Audit whether a chosen FOV is an outlier (>1.5 SD from condition median).
    Audit {
        /// JSON input file or inline JSON (`RepPickerAuditInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum ReviewerSandboxAction {
    /// Build a zero-install self-contained HTML Reviewer Sandbox bundle and optionally write to disk.
    Export {
        /// JSON input file or inline JSON (`ReviewerSandboxCliInput`).
        input: String,
        /// Optional output directory where `index.html`, `sandbox_manifest.json`, and sidecars are written.
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Extract and inspect the embedded JSON payload from a generated sandbox `index.html`.
    Verify {
        /// Path to generated reviewer sandbox `index.html`.
        html: PathBuf,
    },
}

#[derive(Debug, Subcommand)]
pub enum ZarrShardAction {
    /// Inspect Zarr v3 `sharding_indexed` codec metadata (from a `zarr.json` file, store dir, or inline JSON) and optionally parse a shard index binary.
    Inspect {
        /// Path to `zarr.json`, OME-Zarr store directory, or inline `zarr.json` JSON text.
        metadata: String,
        /// Optional path to a raw shard index binary file to parse and verify CRC32C.
        #[arg(long)]
        shard_index: Option<PathBuf>,
    },
    /// Read a native bounded `(level, t, c, z, y, x)` region from a local OME-Zarr store.
    ReadRegion {
        /// Path to local OME-Zarr v0.4/v0.5 directory store.
        store: PathBuf,
        #[arg(long, default_value_t = 0)]
        level: usize,
        #[arg(long, default_value_t = 0)]
        t: usize,
        #[arg(long, default_value_t = 0)]
        c: usize,
        #[arg(long, default_value_t = 0)]
        z0: usize,
        #[arg(long, default_value_t = 1)]
        z1: usize,
        #[arg(long)]
        y0: usize,
        #[arg(long)]
        y1: usize,
        #[arg(long)]
        x0: usize,
        #[arg(long)]
        x1: usize,
    },
}

#[derive(Debug, Subcommand)]
pub enum FlowsAction {
    /// Decode 2D Cellpose/Omnipose gradient flows into instance masks.
    #[command(name = "decode-2d")]
    Decode2d {
        /// JSON input file or inline JSON (`FlowsDecode2dInput`).
        input: String,
    },
    /// Decode 3D Cellpose/Omnipose gradient flows into 3D instance masks.
    #[command(name = "decode-3d")]
    Decode3d {
        /// JSON input file or inline JSON (`FlowsDecode3dInput`).
        input: String,
    },
}

#[derive(Debug, Subcommand)]
pub enum VerifyFigureAction {
    /// Inspect a PNG, SVG, PDF, or JSON Verified Figure Protocol artifact, extract any embedded
    /// `pixelogy.verified.v1` receipt, and report SHA-256/BLAKE3 digests.
    Inspect {
        /// Path to PNG, SVG, PDF, or standalone JSON receipt file.
        path: PathBuf,
    },
    /// Report detected artifact format and cryptographic byte digests (SHA-256 + BLAKE3).
    Info {
        /// Path to figure artifact file.
        path: PathBuf,
    },
}

// ---------------------------------------------------------------------------
// Input DTOs for structured JSON subcommands
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct FewshotFitPredictInput {
    channels: usize,
    height: usize,
    width: usize,
    pixels_chw: Vec<f32>,
    labels: Vec<u32>,
    #[serde(default)]
    edited_roi_mask: Option<Vec<u8>>,
    #[serde(default)]
    feature_config: LightweightFeatureConfig,
    #[serde(default)]
    fit_config: FewShotFitConfig,
    #[serde(default)]
    predict_config: FewShotPredictConfig,
}

#[derive(Debug, Deserialize)]
struct FewshotProposePromptsInput {
    embedding: DenseFeatureMap,
    exemplar: ExemplarPrompt,
    config: PromptByExampleConfig,
}

#[derive(Debug, Deserialize)]
struct FewshotEvaluateInput {
    pred_labels: Vec<u32>,
    gt_labels: Vec<u32>,
    #[serde(default = "default_iou_threshold")]
    iou_threshold: f64,
}

fn default_iou_threshold() -> f64 {
    0.5
}

#[derive(Debug, Deserialize)]
struct TriageCliInput {
    width: usize,
    height: usize,
    primary_labels: Vec<u32>,
    #[serde(default)]
    tta_views: Vec<Vec<u32>>,
    #[serde(default)]
    prob_map: Option<Vec<f32>>,
    #[serde(default)]
    config: TriageConfig,
}

#[derive(Debug, Deserialize)]
struct DagPlaneInput {
    asset_id: String,
    #[serde(default)]
    channel: usize,
    width: usize,
    height: usize,
    pixels: Vec<f64>,
    #[serde(default)]
    pixel_size_um: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct DagRunInput {
    recipe: PipelineRecipeV1,
    planes: Vec<DagPlaneInput>,
}

#[derive(Debug, Deserialize)]
struct TiledStitchInput {
    volume_shape_zyx: [usize; 3],
    volume: Vec<f64>,
    #[serde(default)]
    threshold: f64,
    #[serde(default)]
    config: HaloTileConfig,
}

#[derive(Debug, Deserialize)]
struct BasicShadingInput {
    width: usize,
    height: usize,
    tiles: Vec<Vec<f64>>,
    #[serde(default)]
    params: BasicShadingParams,
    #[serde(default)]
    apply_to_first_tile: bool,
}

#[derive(Debug, Deserialize)]
struct MosaicStitchInput {
    tile_width: usize,
    tile_height: usize,
    grid_rows: usize,
    grid_cols: usize,
    overlap_frac: f64,
    tiles: Vec<Vec<f64>>,
    #[serde(default)]
    params: MosaicStitchParams,
}

#[derive(Debug, Deserialize)]
struct LightsheetRegisterInput {
    ref_beads: Vec<BeadPoint3d>,
    mov_beads: Vec<BeadPoint3d>,
    #[serde(default)]
    params: BeadRegistrationParams,
}

#[derive(Debug, Deserialize)]
struct LightsheetFuseInput {
    volumes: Vec<Volume3d>,
    transforms: Vec<Transform3d>,
    #[serde(default)]
    mode: FusionWeightMode,
    #[serde(default)]
    params: FusionParams,
}

#[derive(Debug, Deserialize)]
struct SurfaceExtractInput {
    dims: [usize; 3],
    voxel_um: [f64; 3],
    #[serde(default)]
    field: Option<Vec<f32>>,
    #[serde(default)]
    iso_value: Option<f32>,
    #[serde(default)]
    labels: Option<Vec<u32>>,
    #[serde(default)]
    label_id: Option<u32>,
    #[serde(default)]
    smooth_iterations: usize,
}

#[derive(Debug, Deserialize)]
struct SurfaceDistancesInput {
    dims: [usize; 3],
    voxel_um: [f64; 3],
    labels_a: Vec<u32>,
    labels_b: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct SpotRelationsInput {
    dims: [usize; 3],
    voxel_um: [f64; 3],
    spots_um: Vec<[f64; 3]>,
    surface_labels: Vec<u32>,
    contact_threshold_um: f64,
}

#[derive(Debug, Deserialize)]
struct FilamentTraceInput {
    dims: [usize; 3],
    voxel_um: [f64; 3],
    volume: Vec<f32>,
    soma_seeds: Vec<[f64; 3]>,
    #[serde(default)]
    params: FilamentTraceParams,
}

#[derive(Debug, Deserialize)]
struct FilamentShollInput {
    tree: FilamentTree3D,
    radii_um: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct FilamentSpinesInput {
    spine_candidates: Vec<SpineCandidate3D>,
    dendrite_tree: FilamentTree3D,
    #[serde(default)]
    params: SpineClassificationParams,
}

#[derive(Debug, Deserialize)]
struct LineageTrackInput {
    frames: Vec<Vec<TrackDetection3D>>,
    #[serde(default)]
    params: LineageTrackingParams,
    #[serde(default)]
    edge_scores: Option<TrackastraEdgeScores>,
}

#[derive(Debug, Deserialize)]
struct DriftCorrectInput {
    frames: Vec<Vec<TrackDetection3D>>,
    #[serde(default)]
    params: DriftCorrectionParams,
}

#[derive(Debug, Deserialize)]
struct LineageEditInput {
    forest: LineageForest,
    edit: LineageEdit,
}

#[derive(Debug, Deserialize)]
struct CalciumPeaksInput {
    trace: FluorescenceTrace,
    #[serde(default = "default_prominence_z")]
    prominence_z: f64,
    #[serde(default = "default_min_distance")]
    min_distance_frames: usize,
}

fn default_prominence_z() -> f64 {
    2.5
}
fn default_min_distance() -> usize {
    2
}

#[derive(Debug, Deserialize)]
struct BaysorReassignInput {
    transcripts: Vec<TranscriptObservation>,
    cells: Vec<CellMorphologyPrior>,
    #[serde(default)]
    params: BaysorReassignParams,
}

#[derive(Debug, Deserialize)]
struct ContactEnrichmentInput {
    cells: Vec<SpatialCell>,
    radius_um: f64,
    #[serde(default = "default_permutations")]
    n_permutations: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_permutations() -> usize {
    199
}
fn default_seed() -> u64 {
    42
}

#[derive(Debug, Deserialize)]
struct SpatialGeneQueryInput {
    cells: Vec<SpatialCell>,
    gene: String,
    radius_um: f64,
    #[serde(default = "default_permutations")]
    n_permutations: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct SpatialNichesInput {
    cells: Vec<SpatialCell>,
    radius_um: f64,
    k_niches: usize,
    #[serde(default = "default_max_iter")]
    max_iterations: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

fn default_max_iter() -> usize {
    50
}

#[derive(Debug, Deserialize)]
struct LigandReceptorInput {
    cells: Vec<SpatialCell>,
    lr_pairs: Vec<LigandReceptorPair>,
    radius_um: f64,
    #[serde(default = "default_permutations")]
    n_permutations: usize,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct TmaDearrayInput {
    width: usize,
    height: usize,
    um_per_px: f64,
    thumbnail_gray: Vec<f64>,
    #[serde(default)]
    params: TmaDearrayParams,
}

#[derive(Debug, Deserialize)]
struct TmaJoinClinicalInput {
    dearray: TmaDearrayResult,
    clinical_records: Vec<TmaClinicalRecord>,
}

#[derive(Debug, Deserialize)]
struct ClemLandmarks2dInput {
    src_points: Vec<[f64; 2]>,
    dst_points: Vec<[f64; 2]>,
    #[serde(default)]
    regularization: f64,
}

#[derive(Debug, Deserialize)]
struct ClemWarpPoints2dInput {
    tps: TpsTransform2d,
    points: Vec<[f64; 2]>,
}

#[derive(Debug, Deserialize)]
struct ClemLoocv2dInput {
    src_points: Vec<[f64; 2]>,
    dst_points: Vec<[f64; 2]>,
    #[serde(default)]
    regularization: f64,
    #[serde(default = "default_one")]
    um_per_unit: f64,
    #[serde(default)]
    query_points: Vec<[f64; 2]>,
    #[serde(default)]
    error_map_spec: Option<SpatialErrorMapSpec>,
}

fn default_one() -> f64 {
    1.0
}

#[derive(Debug, Deserialize)]
struct ClemLandmarks3dInput {
    src_points: Vec<[f64; 3]>,
    dst_points: Vec<[f64; 3]>,
    #[serde(default)]
    regularization: f64,
}

#[derive(Debug, Deserialize)]
struct ClemLoocv3dInput {
    src_points: Vec<[f64; 3]>,
    dst_points: Vec<[f64; 3]>,
    #[serde(default)]
    regularization: f64,
    #[serde(default = "default_one")]
    um_per_unit: f64,
    #[serde(default)]
    query_points: Vec<[f64; 3]>,
}

#[derive(Debug, Deserialize)]
struct ClemInterpolateMasksInput {
    mask_a: Vec<u32>,
    z_a: usize,
    mask_b: Vec<u32>,
    z_b: usize,
    width: usize,
    height: usize,
}

#[derive(Debug, Deserialize)]
struct QpiFrameOwned {
    time_hr: f64,
    phase_rad: Vec<f64>,
    labels: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct QpiDryMassInput {
    width: usize,
    height: usize,
    config: QpiDryMassConfig,
    frames: Vec<QpiFrameOwned>,
}

#[derive(Debug, Deserialize)]
struct VirtualStainInput {
    width: usize,
    height: usize,
    passes: Vec<Vec<f64>>,
    #[serde(default)]
    config: VirtualStainUncertaintyConfig,
}

#[derive(Debug, Deserialize)]
struct SuperplotSummaryInput {
    observations: Vec<HierarchicalObservation>,
    #[serde(default)]
    options: SuperPlotOptions,
}

#[derive(Debug, Deserialize)]
struct SuperplotLmeInput {
    observations: Vec<HierarchicalObservation>,
    control_condition: String,
    treatment_condition: String,
    #[serde(default = "default_lme_method")]
    method: LmeEstimationMethod,
}

fn default_lme_method() -> LmeEstimationMethod {
    LmeEstimationMethod::Reml
}

#[derive(Debug, Deserialize)]
struct SuperplotCompareInput {
    observations: Vec<HierarchicalObservation>,
    control_condition: String,
    treatment_condition: String,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct MdeProfileInput {
    width: usize,
    height: usize,
    pixels: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct MdePhantomInput {
    spec: PhantomSimulationSpec,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct CalibrationBeadsInput {
    channels: Vec<BeadChannelInput>,
    #[serde(default)]
    config: BeadCalibrationConfig,
}

#[derive(Debug, Deserialize)]
struct CalibrationCameraGainInput {
    image: Vec<f64>,
    #[serde(default)]
    config: SingleImageGainConfig,
}

#[derive(Debug, Deserialize)]
struct CalibrationQcInput {
    channels: Vec<AcquisitionChannelInput>,
    #[serde(default)]
    config: AcquisitionQcConfig,
}

#[derive(Debug, Deserialize)]
struct CalibrationPassportInput {
    #[serde(default)]
    metadata: PassportMetadata,
    #[serde(default)]
    bead_channels: Option<Vec<BeadChannelInput>>,
    #[serde(default)]
    bead_config: BeadCalibrationConfig,
    #[serde(default)]
    gain_image: Option<Vec<f64>>,
    #[serde(default)]
    gain_config: SingleImageGainConfig,
    qc_channels: Vec<AcquisitionChannelInput>,
    #[serde(default)]
    qc_config: AcquisitionQcConfig,
}

#[derive(Debug, Deserialize)]
struct BlindingBlindInput {
    samples: Vec<BlindingSampleInput>,
    passphrase: String,
    #[serde(default = "default_seed")]
    seed: u64,
}

#[derive(Debug, Deserialize)]
struct BlindingUnblindInput {
    state: StudyBlindingState,
    passphrase: String,
}

#[derive(Debug, Deserialize)]
struct RepPickerSelectInput {
    cohort: Vec<FovMetricRecord>,
}

#[derive(Debug, Deserialize)]
struct RepPickerAuditInput {
    selected_fov_id: String,
    cohort: Vec<FovMetricRecord>,
}

#[derive(Debug, Deserialize)]
struct SandboxChannelCliInput {
    name: String,
    width: u32,
    height: u32,
    #[serde(default)]
    pixels_u8: Option<Vec<u8>>,
    #[serde(default)]
    pixels_u16: Option<Vec<u16>>,
    #[serde(default)]
    default_lut: Option<String>,
    #[serde(default = "default_one")]
    um_per_px: f64,
    #[serde(default)]
    display_min: Option<f64>,
    #[serde(default)]
    display_max: Option<f64>,
    #[serde(default)]
    detector_ceiling: Option<u16>,
    #[serde(default = "default_true")]
    visible_by_default: bool,
    #[serde(default)]
    is_brightfield: bool,
    #[serde(default)]
    wavelength_nm: Option<f64>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
struct SandboxLabelMaskCliInput {
    width: u32,
    height: u32,
    labels: Vec<u32>,
    #[serde(default)]
    measurements: Vec<CellMeasurementRow>,
}

#[derive(Debug, Deserialize)]
struct ReviewerSandboxCliInput {
    figure_title: String,
    #[serde(default)]
    figure_id: Option<String>,
    raw_channels: Vec<SandboxChannelCliInput>,
    #[serde(default)]
    label_mask_u32: Option<SandboxLabelMaskCliInput>,
    #[serde(default)]
    superplot_csv: Option<String>,
    provenance: ProvenanceLedgerMetadata,
    #[serde(default)]
    include_binary_sidecars: bool,
}

#[derive(Debug, Deserialize)]
struct FlowsDecode2dInput {
    height: usize,
    width: usize,
    flow_y: Vec<f32>,
    flow_x: Vec<f32>,
    cellprob: Vec<f32>,
    #[serde(default)]
    params: GradientFlowParams,
}

#[derive(Debug, Deserialize)]
struct FlowsDecode3dInput {
    depth: usize,
    height: usize,
    width: usize,
    flow_z: Vec<f32>,
    flow_y: Vec<f32>,
    flow_x: Vec<f32>,
    cellprob: Vec<f32>,
    #[serde(default)]
    params: GradientFlowParams,
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_json_arg<T: DeserializeOwned>(raw_or_path: &str) -> Result<T, CliError> {
    let trimmed = raw_or_path.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        return serde_json::from_str(trimmed).map_err(CliError::from);
    }
    let path = Path::new(trimmed);
    let text = fs::read_to_string(path).map_err(|e| {
        CliError::FormatOrIo(format!("failed to read JSON input '{}': {e}", path.display()))
    })?;
    serde_json::from_str(&text).map_err(CliError::from)
}

fn load_optional_json_default<T: DeserializeOwned + Default>(
    raw_or_path: Option<&str>,
) -> Result<T, CliError> {
    match raw_or_path {
        Some(s) if !s.trim().is_empty() => load_json_arg(s),
        _ => Ok(T::default()),
    }
}

fn parse_shape_zyx(spec: &str) -> Result<[usize; 3], CliError> {
    let parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    if parts.len() != 3 {
        return Err(CliError::UsageOrSchema(format!(
            "--shape must have 3 comma-separated integers Z,Y,X (got '{spec}')"
        )));
    }
    let mut out = [0usize; 3];
    for (i, p) in parts.iter().enumerate() {
        out[i] = p.parse::<usize>().map_err(|e| {
            CliError::UsageOrSchema(format!("invalid integer '{p}' in --shape '{spec}': {e}"))
        })?;
    }
    Ok(out)
}

fn parse_reviewer_lut(name: Option<&str>) -> ReviewerLutId {
    match name.unwrap_or("gray").to_ascii_lowercase().as_str() {
        "blue" | "okabe_blue" | "okabe-blue" => ReviewerLutId::OkabeItoBlue,
        "sky" | "sky_blue" | "okabe_sky_blue" | "cyan" => ReviewerLutId::OkabeItoSkyBlue,
        "green" | "bluish_green" | "okabe_bluish_green" => ReviewerLutId::OkabeItoBluishGreen,
        "orange" | "okabe_orange" => ReviewerLutId::OkabeItoOrange,
        "vermillion" | "red" | "okabe_vermillion" => ReviewerLutId::OkabeItoVermillion,
        "magenta" | "purple" | "reddish_purple" | "okabe_reddish_purple" => {
            ReviewerLutId::OkabeItoReddishPurple
        }
        "yellow" | "okabe_yellow" => ReviewerLutId::OkabeItoYellow,
        _ => ReviewerLutId::Grayscale,
    }
}

fn format_v4_human(out: &V4CommandOutput) -> String {
    let sub = out
        .action
        .as_deref()
        .map(|s| format!("/{s}"))
        .unwrap_or_default();
    let ruo = out
        .ruo_notice
        .as_deref()
        .map(|r| format!(" | {r}"))
        .unwrap_or_default();
    let summary = match out.engine.as_str() {
        "fewshot" => format!("status=ok keys={}", json_key_count(&out.result)),
        "triage" => format!(
            "total_instances={} selected={} mean_uncertainty={:.4}",
            out.result["total_instances"].as_u64().unwrap_or(0),
            out.result["items"].as_array().map(Vec::len).unwrap_or(0),
            out.result["mean_cohort_uncertainty"].as_f64().unwrap_or(0.0)
        ),
        "dag" => format!(
            "valid={} recipe_sha256={}",
            out.result["validation"]["valid"]
                .as_bool()
                .or_else(|| out.result["valid"].as_bool())
                .unwrap_or(true),
            out.result["recipe_sha256"].as_str().unwrap_or("n/a")
        ),
        "tiled" => format!(
            "tiles={} grid={}",
            out.result["tile_count"]
                .as_u64()
                .or_else(|| out.result["tiles_processed"].as_u64())
                .unwrap_or(0),
            out.result["grid_shape_zyx"]
        ),
        "superplots" => format!(
            "pseudoreplication_safe={}",
            out.result["pseudoreplication_guard"]["is_valid"]
                .as_bool()
                .or_else(|| out.result["superplot"]["pseudoreplication_guard"]["is_valid"]
                    .as_bool())
                .unwrap_or(true)
        ),
        "verify-figure" => format!(
            "status={} format={}",
            out.result["status"].as_str().unwrap_or("unknown"),
            out.result["detected_format"].as_str().unwrap_or("unknown")
        ),
        _ => format!("ok (fields={})", json_key_count(&out.result)),
    };
    format!("Pixelogy V4 {}{}: {}{}", out.engine, sub, summary, ruo)
}

fn json_key_count(val: &serde_json::Value) -> usize {
    val.as_object().map(|m| m.len()).unwrap_or(1)
}

const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];
const PNG_RECEIPT_KEYWORD: &[u8] = b"pixelogy.verified.v1";
const SVG_RECEIPT_OPEN: &str = "<metadata id=\"pixelogy-verified-v1\">";
const PDF_RECEIPT_MARKER: &str = "%%PIXELOGY_VERIFIED_V1:";

fn detect_figure_format(bytes: &[u8], hint: Option<&str>) -> &'static str {
    if bytes.starts_with(&PNG_SIG) {
        return "png";
    }
    if bytes.starts_with(b"%PDF-") {
        return "pdf";
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim_start_matches('\u{FEFF}').trim_start();
        if trimmed.starts_with('{') {
            return "json_receipt";
        }
        if trimmed.starts_with('<') && trimmed.contains("<svg") {
            return "svg";
        }
    }
    if let Some(h) = hint {
        let lower = h.trim().to_ascii_lowercase();
        if lower.ends_with(".png") {
            return "png";
        }
        if lower.ends_with(".svg") {
            return "svg";
        }
        if lower.ends_with(".pdf") {
            return "pdf";
        }
        if lower.ends_with(".json") {
            return "json_receipt";
        }
    }
    "unknown"
}

fn extract_png_itxt_receipt_json(bytes: &[u8]) -> Option<String> {
    if !bytes.starts_with(&PNG_SIG) {
        return None;
    }
    let mut pos = 8usize;
    while pos + 12 <= bytes.len() {
        let len = u32::from_be_bytes([bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]])
            as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(len)?;
        if data_end + 4 > bytes.len() {
            break;
        }
        if chunk_type == b"iTXt" {
            let data = &bytes[data_start..data_end];
            if let Some(nul1) = data.iter().position(|&b| b == 0) {
                if &data[..nul1] == PNG_RECEIPT_KEYWORD && nul1 + 3 <= data.len() {
                    let comp_flag = data[nul1 + 1];
                    let rest = &data[nul1 + 3..];
                    // Skip language tag (NUL-terminated) and translated keyword (NUL-terminated).
                    if let Some(nul2) = rest.iter().position(|&b| b == 0) {
                        let after_lang = &rest[nul2 + 1..];
                        if let Some(nul3) = after_lang.iter().position(|&b| b == 0) {
                            let text_bytes = &after_lang[nul3 + 1..];
                            if comp_flag == 0 {
                                if let Ok(s) = std::str::from_utf8(text_bytes) {
                                    return Some(s.to_string());
                                }
                            }
                        }
                    }
                }
            }
        }
        pos = data_end + 4;
    }
    None
}

fn inspect_verified_figure_bytes(bytes: &[u8], hint: Option<&str>) -> serde_json::Value {
    let format = detect_figure_format(bytes, hint);
    let sha256 = hash_bytes_sha256(bytes);
    let blake3 = hash_bytes_blake3(bytes);

    let extracted_raw: Option<String> = match format {
        "png" => extract_png_itxt_receipt_json(bytes),
        "svg" => std::str::from_utf8(bytes).ok().and_then(|s| {
            let start = s.find(SVG_RECEIPT_OPEN)? + SVG_RECEIPT_OPEN.len();
            let end = s[start..].find("</metadata>")? + start;
            Some(s[start..end].trim().to_string())
        }),
        "pdf" => std::str::from_utf8(bytes).ok().and_then(|s| {
            s.lines()
                .find_map(|line| line.strip_prefix(PDF_RECEIPT_MARKER).map(|r| r.trim().to_string()))
        }),
        "json_receipt" => std::str::from_utf8(bytes).ok().map(|s| s.trim().to_string()),
        _ => None,
    };

    let (status, receipt_json) = match extracted_raw {
        Some(raw) => match serde_json::from_str::<serde_json::Value>(&raw) {
            Ok(v) => {
                let has_schema = v
                    .get("schema_version")
                    .and_then(|s| s.as_str())
                    .map(|s| s == "pixelogy-verified-figure-v1")
                    .unwrap_or(false);
                if has_schema {
                    ("receipt_present", Some(v))
                } else {
                    ("missing_receipt", None)
                }
            }
            Err(_) => ("malformed_receipt", None),
        },
        None => ("missing_receipt", None),
    };

    serde_json::json!({
        "status": status,
        "detected_format": format,
        "byte_len": bytes.len(),
        "sha256": sha256,
        "blake3": blake3,
        "receipt": receipt_json,
        "signature_verification_note": "Structural receipt & digest inspection complete; run standalone `pixelogy-verify` crate for full Ed25519 signature verification.",
    })
}

// ---------------------------------------------------------------------------
// Dispatcher
// ---------------------------------------------------------------------------

pub fn run_v4_command(cmd: V4Command, json_mode: bool) -> Result<(String, i32), CliError> {
    let out = execute_v4_command(cmd)?;
    let text = if json_mode {
        serde_json::to_string_pretty(&out)?
    } else {
        format_v4_human(&out)
    };
    Ok((text, EXIT_OK))
}

pub fn execute_v4_command(cmd: V4Command) -> Result<V4CommandOutput, CliError> {
    match cmd {
        V4Command::Fewshot { action } => match action {
            FewshotAction::FitPredict { input } => {
                let req: FewshotFitPredictInput = load_json_arg(&input)?;
                let features = extract_lightweight_multiscale_features(
                    req.channels,
                    req.height,
                    req.width,
                    &req.pixels_chw,
                    &req.feature_config,
                )?;
                let adapter = fit_fewshot_adapter(
                    &features,
                    &req.labels,
                    req.height,
                    req.width,
                    req.edited_roi_mask.as_deref(),
                    &req.fit_config,
                )?;
                let prediction = predict_fewshot_adapter(&adapter, &features, &req.predict_config)?;
                Ok(V4CommandOutput {
                    engine: "fewshot".to_string(),
                    action: Some("fit-predict".to_string()),
                    result: serde_json::json!({
                        "adapter_artifact": adapter.artifact,
                        "prediction": prediction,
                    }),
                    ruo_notice: None,
                })
            }
            FewshotAction::ProposePrompts { input } => {
                let req: FewshotProposePromptsInput = load_json_arg(&input)?;
                let res = propose_prompts_by_example(&req.embedding, &req.exemplar, &req.config)?;
                Ok(V4CommandOutput {
                    engine: "fewshot".to_string(),
                    action: Some("propose-prompts".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            FewshotAction::Evaluate { input } => {
                let req: FewshotEvaluateInput = load_json_arg(&input)?;
                let res = evaluate_instance_segmentation(
                    &req.pred_labels,
                    &req.gt_labels,
                    req.iou_threshold,
                )?;
                Ok(V4CommandOutput {
                    engine: "fewshot".to_string(),
                    action: Some("evaluate".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Triage { input } => {
            let req: TriageCliInput = load_json_arg(&input)?;
            let view_slices: Vec<&[u32]> = req.tta_views.iter().map(Vec::as_slice).collect();
            let res = build_triage_queue(
                &req.primary_labels,
                &view_slices,
                req.prob_map.as_deref(),
                req.width,
                req.height,
                &req.config,
            )?;
            Ok(V4CommandOutput {
                engine: "triage".to_string(),
                action: Some("queue".to_string()),
                result: serde_json::to_value(&res)?,
                ruo_notice: None,
            })
        }
        V4Command::Dag { action } => match action {
            DagAction::Validate { recipe } => {
                let parsed: PipelineRecipeV1 = load_json_arg(&recipe)?;
                let validation = parsed.validate(None)?;
                let sha = parsed.compute_recipe_sha256()?;
                Ok(V4CommandOutput {
                    engine: "dag".to_string(),
                    action: Some("validate".to_string()),
                    result: serde_json::json!({
                        "recipe_name": parsed.name,
                        "schema_version": parsed.schema_version,
                        "recipe_sha256": sha,
                        "validation": validation,
                    }),
                    ruo_notice: None,
                })
            }
            DagAction::Run { input } => {
                let req: DagRunInput = load_json_arg(&input)?;
                let mut raw_inputs = RawQuantInputs::new();
                for p in req.planes {
                    let plane = QuantPlane::new(p.width, p.height, p.pixels, p.pixel_size_um)?;
                    raw_inputs.insert(
                        pixelogy_engine::dag::RawAssetId(p.asset_id),
                        p.channel,
                        plane,
                    );
                }
                let mut exec = QuantDagExecutor::new();
                let res = exec.execute(&req.recipe, &raw_inputs)?;
                Ok(V4CommandOutput {
                    engine: "dag".to_string(),
                    action: Some("run".to_string()),
                    result: serde_json::json!({
                        "manifest": res.manifest,
                        "output_node_ids": res.outputs.keys().cloned().collect::<Vec<_>>(),
                        "cache_entries": exec.cache_len(),
                    }),
                    ruo_notice: None,
                })
            }
            DagAction::ExportSlurm {
                recipe,
                config,
                out,
            } => {
                let parsed: PipelineRecipeV1 = load_json_arg(&recipe)?;
                let cfg: SlurmExportConfig = load_optional_json_default(config.as_deref())?;
                let script = export_slurm_array_script(&parsed, &cfg)?;
                if let Some(path) = &out {
                    fs::write(path, &script)?;
                }
                Ok(V4CommandOutput {
                    engine: "dag".to_string(),
                    action: Some("export-slurm".to_string()),
                    result: serde_json::json!({
                        "recipe_sha256": parsed.compute_recipe_sha256()?,
                        "output_path": out.as_ref().map(|p| p.to_string_lossy().to_string()),
                        "script": script,
                    }),
                    ruo_notice: None,
                })
            }
            DagAction::ExportNextflow {
                recipe,
                config,
                out,
            } => {
                let parsed: PipelineRecipeV1 = load_json_arg(&recipe)?;
                let cfg: NextflowExportConfig = load_optional_json_default(config.as_deref())?;
                let script = export_nextflow_module(&parsed, &cfg)?;
                if let Some(path) = &out {
                    fs::write(path, &script)?;
                }
                Ok(V4CommandOutput {
                    engine: "dag".to_string(),
                    action: Some("export-nextflow".to_string()),
                    result: serde_json::json!({
                        "recipe_sha256": parsed.compute_recipe_sha256()?,
                        "output_path": out.as_ref().map(|p| p.to_string_lossy().to_string()),
                        "script": script,
                    }),
                    ruo_notice: None,
                })
            }
            DagAction::ExportSnakemake {
                recipe,
                config,
                out,
            } => {
                let parsed: PipelineRecipeV1 = load_json_arg(&recipe)?;
                let cfg: SnakemakeExportConfig = load_optional_json_default(config.as_deref())?;
                let script = export_snakemake_rule(&parsed, &cfg)?;
                if let Some(path) = &out {
                    fs::write(path, &script)?;
                }
                Ok(V4CommandOutput {
                    engine: "dag".to_string(),
                    action: Some("export-snakemake".to_string()),
                    result: serde_json::json!({
                        "recipe_sha256": parsed.compute_recipe_sha256()?,
                        "output_path": out.as_ref().map(|p| p.to_string_lossy().to_string()),
                        "script": script,
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::Tiled { action } => match action {
            TiledAction::Plan {
                shape,
                config,
                bytes_per_voxel,
            } => {
                let dims = parse_shape_zyx(&shape)?;
                let cfg: HaloTileConfig = load_optional_json_default(config.as_deref())?;
                let plan = match bytes_per_voxel {
                    Some(bpv) => TileGridPlan::plan_with_bytes_per_voxel(dims, cfg, bpv)?,
                    None => TileGridPlan::plan(dims, cfg)?,
                };
                Ok(V4CommandOutput {
                    engine: "tiled".to_string(),
                    action: Some("plan".to_string()),
                    result: serde_json::json!({
                        "volume_shape_zyx": plan.volume_shape_zyx(),
                        "grid_shape_zyx": plan.grid_shape_zyx(),
                        "tile_count": plan.num_tiles(),
                        "estimated_single_tile_bytes": plan.estimated_single_tile_bytes(),
                        "tiles": plan.tiles(),
                    }),
                    ruo_notice: None,
                })
            }
            TiledAction::StitchLabels { input } => {
                let req: TiledStitchInput = load_json_arg(&input)?;
                let exec = HaloTiledExecutor::new(req.volume_shape_zyx, req.config)?;
                let source = SliceTileSource::new(&req.volume, req.volume_shape_zyx)?;
                let mut sink = VecTileSink::<u32>::new(req.volume_shape_zyx)?;
                let thr = req.threshold;
                let report = exec.execute_instance_segmentation(
                    &source,
                    &mut sink,
                    |_spec, tile_vals| {
                        Ok(tile_vals
                            .iter()
                            .map(|&v| if v > thr { 1u32 } else { 0u32 })
                            .collect())
                    },
                )?;
                Ok(V4CommandOutput {
                    engine: "tiled".to_string(),
                    action: Some("stitch-labels".to_string()),
                    result: serde_json::json!({
                        "report": report,
                        "output_voxels": sink.as_slice().len(),
                        "nonzero_voxels": sink.as_slice().iter().filter(|&&v| v > 0).count(),
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::Stitch { action } => match action {
            StitchAction::BasicShading { input } => {
                let req: BasicShadingInput = load_json_arg(&input)?;
                let refs: Vec<&[f64]> = req.tiles.iter().map(Vec::as_slice).collect();
                let model = estimate_basic_shading(&refs, req.width, req.height, &req.params)?;
                let corrected_first = if req.apply_to_first_tile && !req.tiles.is_empty() {
                    Some(apply_basic_shading(&req.tiles[0], &model, true)?)
                } else {
                    None
                };
                Ok(V4CommandOutput {
                    engine: "stitch".to_string(),
                    action: Some("basic-shading".to_string()),
                    result: serde_json::json!({
                        "model": model,
                        "corrected_first_tile": corrected_first,
                    }),
                    ruo_notice: None,
                })
            }
            StitchAction::Mosaic { input } => {
                let req: MosaicStitchInput = load_json_arg(&input)?;
                let refs: Vec<&[f64]> = req.tiles.iter().map(Vec::as_slice).collect();
                let mosaic = stitch_mosaic_grid(
                    &refs,
                    req.tile_width,
                    req.tile_height,
                    req.grid_rows,
                    req.grid_cols,
                    req.overlap_frac,
                    &req.params,
                )?;
                Ok(V4CommandOutput {
                    engine: "stitch".to_string(),
                    action: Some("mosaic".to_string()),
                    result: serde_json::to_value(&mosaic)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Lightsheet { action } => match action {
            LightsheetAction::RegisterBeads { input } => {
                let req: LightsheetRegisterInput = load_json_arg(&input)?;
                let res =
                    register_multiview_beads_3d(&req.ref_beads, &req.mov_beads, &req.params)?;
                Ok(V4CommandOutput {
                    engine: "lightsheet".to_string(),
                    action: Some("register-beads".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            LightsheetAction::Fuse { input } => {
                let req: LightsheetFuseInput = load_json_arg(&input)?;
                let fused = fuse_multiview_volumes_3d_with_params(
                    &req.volumes,
                    &req.transforms,
                    req.mode,
                    &req.params,
                )?;
                let sharpness = compute_volume_sharpness_metric(&fused.volume)?;
                Ok(V4CommandOutput {
                    engine: "lightsheet".to_string(),
                    action: Some("fuse".to_string()),
                    result: serde_json::json!({
                        "fused": fused,
                        "fused_sharpness_metric": sharpness,
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::Surfaces3d { action } => match action {
            Surfaces3dAction::Extract { input, format, out } => {
                let req: SurfaceExtractInput = load_json_arg(&input)?;
                let mesh = if let Some(labels) = &req.labels {
                    let lid = req.label_id.unwrap_or(1);
                    extract_label_surface_mesh_3d(
                        labels,
                        req.dims,
                        req.voxel_um,
                        lid,
                        req.smooth_iterations,
                    )?
                } else if let Some(field) = &req.field {
                    let iso = req.iso_value.unwrap_or(0.5);
                    extract_surface_mesh_3d(field, req.dims, req.voxel_um, iso)?
                } else {
                    return Err(CliError::UsageOrSchema(
                        "Surfaces3d extract requires either `field` or `labels` in JSON input"
                            .to_string(),
                    ));
                };
                let exported_text = match format {
                    MeshExportFormat::Json => None,
                    MeshExportFormat::Obj => Some(export_mesh_obj(&mesh)),
                    MeshExportFormat::Gltf => Some(export_mesh_gltf_json(&mesh)),
                };
                if let (Some(path), Some(text)) = (&out, &exported_text) {
                    fs::write(path, text)?;
                }
                Ok(V4CommandOutput {
                    engine: "surfaces3d".to_string(),
                    action: Some("extract".to_string()),
                    result: serde_json::json!({
                        "mesh": mesh,
                        "exported_format": format!("{format:?}").to_ascii_lowercase(),
                        "exported_text_len": exported_text.as_ref().map(String::len),
                        "output_path": out.as_ref().map(|p| p.to_string_lossy().to_string()),
                    }),
                    ruo_notice: None,
                })
            }
            Surfaces3dAction::Distances { input } => {
                let req: SurfaceDistancesInput = load_json_arg(&input)?;
                let dists = compute_surface_to_surface_distances(
                    &req.labels_a,
                    &req.labels_b,
                    req.dims,
                    req.voxel_um,
                )?;
                Ok(V4CommandOutput {
                    engine: "surfaces3d".to_string(),
                    action: Some("distances".to_string()),
                    result: serde_json::to_value(&dists)?,
                    ruo_notice: None,
                })
            }
            Surfaces3dAction::SpotRelations { input } => {
                let req: SpotRelationsInput = load_json_arg(&input)?;
                let rels = classify_spots_relative_to_surfaces(
                    &req.spots_um,
                    &req.surface_labels,
                    req.dims,
                    req.voxel_um,
                    req.contact_threshold_um,
                )?;
                Ok(V4CommandOutput {
                    engine: "surfaces3d".to_string(),
                    action: Some("spot-relations".to_string()),
                    result: serde_json::to_value(&rels)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Filament3d { action } => match action {
            Filament3dAction::Trace { input } => {
                let req: FilamentTraceInput = load_json_arg(&input)?;
                let tree = trace_filaments_3d(
                    &req.volume,
                    req.dims,
                    req.voxel_um,
                    &req.soma_seeds,
                    &req.params,
                )?;
                Ok(V4CommandOutput {
                    engine: "filament3d".to_string(),
                    action: Some("trace".to_string()),
                    result: serde_json::to_value(&tree)?,
                    ruo_notice: None,
                })
            }
            Filament3dAction::Sholl { input } => {
                let req: FilamentShollInput = load_json_arg(&input)?;
                let report = compute_sholl_3d(&req.tree, &req.radii_um)?;
                Ok(V4CommandOutput {
                    engine: "filament3d".to_string(),
                    action: Some("sholl".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
            Filament3dAction::Spines { input } => {
                let req: FilamentSpinesInput = load_json_arg(&input)?;
                let report = classify_dendritic_spines_3d_with_params(
                    &req.spine_candidates,
                    &req.dendrite_tree,
                    &req.params,
                )?;
                Ok(V4CommandOutput {
                    engine: "filament3d".to_string(),
                    action: Some("spines".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Track4d { action } => match action {
            Track4dAction::Lineage { input } => {
                let req: LineageTrackInput = load_json_arg(&input)?;
                let forest =
                    link_lineage_4d(&req.frames, &req.params, req.edge_scores.as_ref())?;
                Ok(V4CommandOutput {
                    engine: "track4d".to_string(),
                    action: Some("lineage".to_string()),
                    result: serde_json::to_value(&forest)?,
                    ruo_notice: None,
                })
            }
            Track4dAction::DriftCorrect { input } => {
                let req: DriftCorrectInput = load_json_arg(&input)?;
                let res = estimate_and_correct_drift_3d_with_params(&req.frames, &req.params)?;
                Ok(V4CommandOutput {
                    engine: "track4d".to_string(),
                    action: Some("drift-correct".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            Track4dAction::ApplyEdit { input } => {
                let req: LineageEditInput = load_json_arg(&input)?;
                let res = apply_lineage_edit(&req.forest, &req.edit)?;
                Ok(V4CommandOutput {
                    engine: "track4d".to_string(),
                    action: Some("apply-edit".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            Track4dAction::CalciumPeaks { input } => {
                let req: CalciumPeaksInput = load_json_arg(&input)?;
                let peaks =
                    detect_calcium_peaks(&req.trace, req.prominence_z, req.min_distance_frames);
                Ok(V4CommandOutput {
                    engine: "track4d".to_string(),
                    action: Some("calcium-peaks".to_string()),
                    result: serde_json::to_value(&peaks)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Baysor { action } => match action {
            BaysorAction::Reassign { input } => {
                let req: BaysorReassignInput = load_json_arg(&input)?;
                let res =
                    reassign_transcripts_baysor_style(&req.transcripts, &req.cells, &req.params)?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("reassign".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BaysorAction::ContactEnrichment { input } => {
                let req: ContactEnrichmentInput = load_json_arg(&input)?;
                let res = neighborhood_contact_enrichment(
                    &req.cells,
                    req.radius_um,
                    req.n_permutations,
                    req.seed,
                )?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("contact-enrichment".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BaysorAction::MoransI { input } => {
                let req: SpatialGeneQueryInput = load_json_arg(&input)?;
                let res = spatial_autocorrelation_morans_i(
                    &req.cells,
                    &req.gene,
                    req.radius_um,
                    req.n_permutations,
                    req.seed,
                )?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("morans-i".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BaysorAction::GiStar { input } => {
                let req: SpatialGeneQueryInput = load_json_arg(&input)?;
                let res = getis_ord_gi_star(&req.cells, &req.gene, req.radius_um)?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("gi-star".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BaysorAction::Niches { input } => {
                let req: SpatialNichesInput = load_json_arg(&input)?;
                let res = identify_spatial_niches(
                    &req.cells,
                    req.radius_um,
                    req.k_niches,
                    req.max_iterations,
                    req.seed,
                )?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("niches".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BaysorAction::LigandReceptor { input } => {
                let req: LigandReceptorInput = load_json_arg(&input)?;
                let res = ligand_receptor_spatial_coexpression(
                    &req.cells,
                    &req.lr_pairs,
                    req.radius_um,
                    req.n_permutations,
                    req.seed,
                )?;
                Ok(V4CommandOutput {
                    engine: "baysor".to_string(),
                    action: Some("ligand-receptor".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Tma { action } => match action {
            TmaAction::Dearray {
                input,
                params,
                um_per_px,
            } => {
                let trimmed = input.trim();
                let res = if trimmed.starts_with('{') || trimmed.ends_with(".json") {
                    let req: TmaDearrayInput = load_json_arg(trimmed)?;
                    dearray_tma_slide(
                        &req.thumbnail_gray,
                        req.width,
                        req.height,
                        req.um_per_px,
                        &req.params,
                    )?
                } else {
                    let (img, _, _, _) = load_input_image(trimmed)?;
                    let plane = img.planes.first().ok_or_else(|| {
                        CliError::FormatOrIo("input image has no planes".to_string())
                    })?;
                    let gray = plane_to_grayscale_f64(
                        &plane.pixels,
                        plane.width as usize,
                        plane.height as usize,
                        plane.samples_per_pixel,
                    );
                    let pitch = um_per_px
                        .or(img.calibration.size_x)
                        .unwrap_or(10.0);
                    let cfg: TmaDearrayParams = load_optional_json_default(params.as_deref())?;
                    dearray_tma_slide(
                        &gray,
                        plane.width as usize,
                        plane.height as usize,
                        pitch,
                        &cfg,
                    )?
                };
                Ok(V4CommandOutput {
                    engine: "tma".to_string(),
                    action: Some("dearray".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            TmaAction::JoinClinical { input } => {
                let req: TmaJoinClinicalInput = load_json_arg(&input)?;
                let res = join_tma_clinical_map(&req.dearray, &req.clinical_records)?;
                Ok(V4CommandOutput {
                    engine: "tma".to_string(),
                    action: Some("join-clinical".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Clem { action } => match action {
            ClemAction::FitTps2d { input } => {
                let req: ClemLandmarks2dInput = load_json_arg(&input)?;
                let tps = fit_tps_2d(&req.src_points, &req.dst_points, req.regularization)?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("fit-tps2d".to_string()),
                    result: serde_json::to_value(&tps)?,
                    ruo_notice: None,
                })
            }
            ClemAction::WarpPoints2d { input } => {
                let req: ClemWarpPoints2dInput = load_json_arg(&input)?;
                let warped = warp_points_tps_2d(&req.tps, &req.points)?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("warp-points2d".to_string()),
                    result: serde_json::json!({ "warped_points": warped }),
                    ruo_notice: None,
                })
            }
            ClemAction::Loocv2d { input } => {
                let req: ClemLoocv2dInput = load_json_arg(&input)?;
                let report = compute_clem_loocv_uncertainty(
                    &req.src_points,
                    &req.dst_points,
                    req.regularization,
                    req.um_per_unit,
                    &req.query_points,
                    req.error_map_spec.as_ref(),
                )?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("loocv2d".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
            ClemAction::FitTps3d { input } => {
                let req: ClemLandmarks3dInput = load_json_arg(&input)?;
                let tps = fit_tps_3d(&req.src_points, &req.dst_points, req.regularization)?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("fit-tps3d".to_string()),
                    result: serde_json::to_value(&tps)?,
                    ruo_notice: None,
                })
            }
            ClemAction::Loocv3d { input } => {
                let req: ClemLoocv3dInput = load_json_arg(&input)?;
                let report = compute_clem_loocv_uncertainty_3d(
                    &req.src_points,
                    &req.dst_points,
                    req.regularization,
                    req.um_per_unit,
                    &req.query_points,
                )?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("loocv3d".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
            ClemAction::InterpolateMasks { input } => {
                let req: ClemInterpolateMasksInput = load_json_arg(&input)?;
                let report = interpolate_masks_between_slices(
                    &req.mask_a,
                    req.z_a,
                    &req.mask_b,
                    req.z_b,
                    req.width,
                    req.height,
                )?;
                Ok(V4CommandOutput {
                    engine: "clem".to_string(),
                    action: Some("interpolate-masks".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Qpi { action } => match action {
            QpiAction::DryMass { input } => {
                let req: QpiDryMassInput = load_json_arg(&input)?;
                let borrowed: Vec<QpiFrameInput<'_>> = req
                    .frames
                    .iter()
                    .map(|f| QpiFrameInput {
                        time_hr: f.time_hr,
                        phase_rad: &f.phase_rad,
                        labels: &f.labels,
                    })
                    .collect();
                let report =
                    quantify_qpi_dry_mass(&borrowed, req.width, req.height, &req.config)?;
                Ok(V4CommandOutput {
                    engine: "qpi".to_string(),
                    action: Some("dry-mass".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: Some(QPI_RUO_NOTICE.to_string()),
                })
            }
            QpiAction::VirtualStainUncertainty { input } => {
                let req: VirtualStainInput = load_json_arg(&input)?;
                let refs: Vec<&[f64]> = req.passes.iter().map(Vec::as_slice).collect();
                let report = aggregate_virtual_stain_uncertainty(
                    &refs,
                    req.width,
                    req.height,
                    &req.config,
                )?;
                Ok(V4CommandOutput {
                    engine: "qpi".to_string(),
                    action: Some("virtual-stain-uncertainty".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: Some(VIRTUAL_STAIN_RUO_NOTICE.to_string()),
                })
            }
        },
        V4Command::Superplots { action } => match action {
            SuperplotsAction::Summary { input } => {
                let req: SuperplotSummaryInput = load_json_arg(&input)?;
                let summary = build_superplot_summary(&req.observations, &req.options)?;
                Ok(V4CommandOutput {
                    engine: "superplots".to_string(),
                    action: Some("summary".to_string()),
                    result: serde_json::to_value(&summary)?,
                    ruo_notice: None,
                })
            }
            SuperplotsAction::Lme { input } => {
                let req: SuperplotLmeInput = load_json_arg(&input)?;
                let res = fit_random_intercept_lme(
                    &req.observations,
                    &req.control_condition,
                    &req.treatment_condition,
                    req.method,
                )?;
                Ok(V4CommandOutput {
                    engine: "superplots".to_string(),
                    action: Some("lme".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            SuperplotsAction::Compare { input } => {
                let req: SuperplotCompareInput = load_json_arg(&input)?;
                let report = compare_conditions_hierarchical(
                    &req.observations,
                    &req.control_condition,
                    &req.treatment_condition,
                    req.seed,
                )?;
                Ok(V4CommandOutput {
                    engine: "superplots".to_string(),
                    action: Some("compare".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Mde { action } => match action {
            MdeAction::EstimateProfile { input } => {
                let trimmed = input.trim();
                let profile = if trimmed.starts_with('{') || trimmed.ends_with(".json") {
                    let req: MdeProfileInput = load_json_arg(trimmed)?;
                    estimate_acquisition_profile(&req.pixels, req.width, req.height)?
                } else {
                    let (img, _, _, _) = load_input_image(trimmed)?;
                    let plane = img.planes.first().ok_or_else(|| {
                        CliError::FormatOrIo("input image has no planes".to_string())
                    })?;
                    let gray = plane_to_grayscale_f64(
                        &plane.pixels,
                        plane.width as usize,
                        plane.height as usize,
                        plane.samples_per_pixel,
                    );
                    estimate_acquisition_profile(
                        &gray,
                        plane.width as usize,
                        plane.height as usize,
                    )?
                };
                Ok(V4CommandOutput {
                    engine: "mde".to_string(),
                    action: Some("estimate-profile".to_string()),
                    result: serde_json::to_value(&profile)?,
                    ruo_notice: None,
                })
            }
            MdeAction::SynthesizePhantom { input } => {
                let req: MdePhantomInput = load_json_arg(&input)?;
                let phantom = synthesize_physical_phantom(&req.spec, req.seed)?;
                Ok(V4CommandOutput {
                    engine: "mde".to_string(),
                    action: Some("synthesize-phantom".to_string()),
                    result: serde_json::to_value(&phantom)?,
                    ruo_notice: None,
                })
            }
            MdeAction::AuditSensitivity { input } => {
                let spec: AssaySensitivitySpec = load_json_arg(&input)?;
                let report = audit_assay_sensitivity(&spec, baseline_threshold_evaluator)?;
                Ok(V4CommandOutput {
                    engine: "mde".to_string(),
                    action: Some("audit-sensitivity".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Calibration { action } => match action {
            CalibrationAction::Beads { input } => {
                let req: CalibrationBeadsInput = load_json_arg(&input)?;
                let res = calibrate_from_beads_3d(&req.channels, &req.config)?;
                Ok(V4CommandOutput {
                    engine: "calibration".to_string(),
                    action: Some("beads".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            CalibrationAction::CameraGain { input } => {
                let req: CalibrationCameraGainInput = load_json_arg(&input)?;
                let res = estimate_single_image_gain(&req.image, &req.config)?;
                Ok(V4CommandOutput {
                    engine: "calibration".to_string(),
                    action: Some("camera-gain".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            CalibrationAction::AcquisitionQc { input } => {
                let req: CalibrationQcInput = load_json_arg(&input)?;
                let report = audit_acquisition_qc(&req.channels, &req.config)?;
                Ok(V4CommandOutput {
                    engine: "calibration".to_string(),
                    action: Some("acquisition-qc".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
            CalibrationAction::Passport { input } => {
                let req: CalibrationPassportInput = load_json_arg(&input)?;
                let bead_cal = match &req.bead_channels {
                    Some(ch) => Some(calibrate_from_beads_3d(ch, &req.bead_config)?),
                    None => None,
                };
                let cam_cal = match &req.gain_image {
                    Some(img) => Some(estimate_single_image_gain(img, &req.gain_config)?),
                    None => None,
                };
                let qc = audit_acquisition_qc(&req.qc_channels, &req.qc_config)?;
                let passport = build_microscope_health_passport(
                    &req.metadata,
                    bead_cal.as_ref(),
                    cam_cal.as_ref(),
                    qc,
                )?;
                Ok(V4CommandOutput {
                    engine: "calibration".to_string(),
                    action: Some("passport".to_string()),
                    result: serde_json::to_value(&passport)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::Blinding { action } => match action {
            BlindingAction::Blind { input } => {
                let req: BlindingBlindInput = load_json_arg(&input)?;
                let state = blind_study(&req.samples, &req.passphrase, req.seed)?;
                Ok(V4CommandOutput {
                    engine: "blinding".to_string(),
                    action: Some("blind".to_string()),
                    result: serde_json::to_value(&state)?,
                    ruo_notice: None,
                })
            }
            BlindingAction::Unblind { input } => {
                let req: BlindingUnblindInput = load_json_arg(&input)?;
                let res = unblind_study(&req.state, &req.passphrase)?;
                Ok(V4CommandOutput {
                    engine: "blinding".to_string(),
                    action: Some("unblind".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            BlindingAction::Validate { state } => {
                let parsed: StudyBlindingState = load_json_arg(&state)?;
                validate_blinding_state(&parsed)?;
                Ok(V4CommandOutput {
                    engine: "blinding".to_string(),
                    action: Some("validate".to_string()),
                    result: serde_json::json!({
                        "valid": true,
                        "scheme": parsed.scheme,
                        "sample_count": parsed.sample_count,
                        "blinding_manifest_sha256": parsed.blinding_manifest_sha256,
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::RepPicker { action } => match action {
            RepPickerAction::Select { input } => {
                let req: RepPickerSelectInput = load_json_arg(&input)?;
                let report = select_objective_representative_fovs(&req.cohort)?;
                Ok(V4CommandOutput {
                    engine: "rep-picker".to_string(),
                    action: Some("select".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
            RepPickerAction::Audit { input } => {
                let req: RepPickerAuditInput = load_json_arg(&input)?;
                let report = audit_selected_representative(&req.selected_fov_id, &req.cohort)?;
                Ok(V4CommandOutput {
                    engine: "rep-picker".to_string(),
                    action: Some("audit".to_string()),
                    result: serde_json::to_value(&report)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::ReviewerSandbox { action } => match action {
            ReviewerSandboxAction::Export { input, out_dir } => {
                let req: ReviewerSandboxCliInput = load_json_arg(&input)?;
                let mut raw_channels = Vec::with_capacity(req.raw_channels.len());
                for ch in req.raw_channels {
                    let pixels = if let Some(u16s) = ch.pixels_u16 {
                        RawChannelPixels::U16(u16s)
                    } else if let Some(u8s) = ch.pixels_u8 {
                        RawChannelPixels::U8(u8s)
                    } else {
                        return Err(CliError::UsageOrSchema(format!(
                            "reviewer-sandbox channel '{}' requires either `pixels_u8` or `pixels_u16`",
                            ch.name
                        )));
                    };
                    raw_channels.push(RawChannelPlane {
                        name: ch.name,
                        width: ch.width,
                        height: ch.height,
                        pixels,
                        default_lut: parse_reviewer_lut(ch.default_lut.as_deref()),
                        um_per_px: ch.um_per_px,
                        display_min: ch.display_min,
                        display_max: ch.display_max,
                        detector_ceiling: ch.detector_ceiling,
                        visible_by_default: ch.visible_by_default,
                        is_brightfield: ch.is_brightfield,
                        wavelength_nm: ch.wavelength_nm,
                    });
                }
                let label_mask_u32 = req.label_mask_u32.map(|m| LabelMaskInput {
                    width: m.width,
                    height: m.height,
                    labels: m.labels,
                    measurements: m.measurements,
                });
                let bundle = build_reviewer_sandbox_bundle(&ReviewerSandboxInput {
                    figure_title: req.figure_title,
                    figure_id: req.figure_id,
                    raw_channels,
                    label_mask_u32,
                    uncropped_blot_plane: None,
                    superplot_csv: req.superplot_csv,
                    provenance: req.provenance,
                    include_binary_sidecars: req.include_binary_sidecars,
                })
                .map_err(|e| CliError::FormatOrIo(e.to_string()))?;
                verify_sandbox_manifest(&bundle)
                    .map_err(|e| CliError::FormatOrIo(e.to_string()))?;
                let mut written_files = Vec::new();
                if let Some(dir) = &out_dir {
                    fs::create_dir_all(dir)?;
                    let html_path = dir.join("index.html");
                    fs::write(&html_path, &bundle.index_html)?;
                    written_files.push(html_path.to_string_lossy().to_string());
                    let manifest_path = dir.join("sandbox_manifest.json");
                    fs::write(&manifest_path, &bundle.manifest_json)?;
                    written_files.push(manifest_path.to_string_lossy().to_string());
                    for sc in &bundle.sidecar_artifacts {
                        let sc_path = dir.join(&sc.filename);
                        fs::write(&sc_path, &sc.bytes)?;
                        written_files.push(sc_path.to_string_lossy().to_string());
                    }
                }
                Ok(V4CommandOutput {
                    engine: "reviewer-sandbox".to_string(),
                    action: Some("export".to_string()),
                    result: serde_json::json!({
                        "manifest": bundle.manifest,
                        "index_html_bytes": bundle.index_html.len(),
                        "sidecar_count": bundle.sidecar_artifacts.len(),
                        "written_files": written_files,
                    }),
                    ruo_notice: None,
                })
            }
            ReviewerSandboxAction::Verify { html } => {
                let text = fs::read_to_string(&html)?;
                let payload_json = extract_embedded_sandbox_payload_json(&text)
                    .map_err(|e| CliError::FormatOrIo(e.to_string()))?;
                let payload: serde_json::Value = serde_json::from_str(&payload_json)?;
                Ok(V4CommandOutput {
                    engine: "reviewer-sandbox".to_string(),
                    action: Some("verify".to_string()),
                    result: serde_json::json!({
                        "html_path": html.to_string_lossy(),
                        "payload_bytes": payload_json.len(),
                        "schema_version": payload.get("schemaVersion"),
                        "figure_title": payload.get("figureTitle"),
                        "channel_count": payload.get("channels").and_then(|v| v.as_array()).map(Vec::len).unwrap_or(0),
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::ZarrShard { action } => match action {
            ZarrShardAction::Inspect {
                metadata,
                shard_index,
            } => {
                let trimmed = metadata.trim();
                let zarr_json: serde_json::Value = if trimmed.starts_with('{') {
                    serde_json::from_str(trimmed)?
                } else {
                    let p = Path::new(trimmed);
                    let target = if p.is_dir() {
                        p.join("zarr.json")
                    } else {
                        p.to_path_buf()
                    };
                    serde_json::from_str(&fs::read_to_string(target)?)?
                };
                let sharding = ShardingIndexedConfig::from_zarr_v3_metadata(&zarr_json)?;
                let sharding_summary = match &sharding {
                    Some(cfg) => {
                        let chunks_per_shard = cfg.chunks_per_shard()?;
                        let index_byte_len = cfg.index_byte_len()?;
                        let parsed_index = match &shard_index {
                            Some(idx_path) => {
                                let bytes = fs::read(idx_path)?;
                                let idx =
                                    ShardIndex::parse(&bytes, &chunks_per_shard, cfg.index_crc32c)?;
                                let present_count = idx
                                    .entries
                                    .iter()
                                    .filter(|e| !e.is_empty())
                                    .count();
                                Some(serde_json::json!({
                                    "total_entries": idx.entries.len(),
                                    "present_chunks": present_count,
                                    "missing_chunks": idx.entries.len().saturating_sub(present_count),
                                }))
                            }
                            None => None,
                        };
                        serde_json::json!({
                            "sharded": true,
                            "shard_shape": cfg.shard_shape,
                            "inner_chunk_shape": cfg.inner_chunk_shape,
                            "chunks_per_shard": chunks_per_shard,
                            "index_location": format!("{:?}", cfg.index_location),
                            "index_crc32c": cfg.index_crc32c,
                            "index_byte_len": index_byte_len,
                            "inner_bytes_codecs": cfg.inner_bytes_codecs,
                            "parsed_shard_index": parsed_index,
                        })
                    }
                    None => serde_json::json!({
                        "sharded": false,
                    }),
                };
                Ok(V4CommandOutput {
                    engine: "zarr-shard".to_string(),
                    action: Some("inspect".to_string()),
                    result: sharding_summary,
                    ruo_notice: None,
                })
            }
            ZarrShardAction::ReadRegion {
                store,
                level,
                t,
                c,
                z0,
                z1,
                y0,
                y1,
                x0,
                x1,
            } => {
                let req = OmeZarrRegionRequest {
                    level,
                    t,
                    c,
                    z: z0..z1,
                    y: y0..y1,
                    x: x0..x1,
                };
                let region = read_ome_zarr_region_path(&store, &req)?;
                Ok(V4CommandOutput {
                    engine: "zarr-shard".to_string(),
                    action: Some("read-region".to_string()),
                    result: serde_json::json!({
                        "format": format!("{:?}", region.format),
                        "level": region.level,
                        "t": region.t,
                        "c": region.c,
                        "size_z": region.size_z,
                        "size_y": region.size_y,
                        "size_x": region.size_x,
                        "source_pixel_type": format!("{:?}", region.source_pixel_type),
                        "effective_bit_depth": region.effective_bit_depth,
                        "pixel_count": region.pixels.len(),
                        "calibration": region.calibration,
                    }),
                    ruo_notice: None,
                })
            }
        },
        V4Command::Flows { action } => match action {
            FlowsAction::Decode2d { input } => {
                let req: FlowsDecode2dInput = load_json_arg(&input)?;
                let res = decode_gradient_flows_2d(
                    &req.flow_y,
                    &req.flow_x,
                    &req.cellprob,
                    req.height,
                    req.width,
                    &req.params,
                )?;
                Ok(V4CommandOutput {
                    engine: "flows".to_string(),
                    action: Some("decode-2d".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
            FlowsAction::Decode3d { input } => {
                let req: FlowsDecode3dInput = load_json_arg(&input)?;
                let res = decode_gradient_flows_3d(
                    &req.flow_z,
                    &req.flow_y,
                    &req.flow_x,
                    &req.cellprob,
                    req.depth,
                    req.height,
                    req.width,
                    &req.params,
                )?;
                Ok(V4CommandOutput {
                    engine: "flows".to_string(),
                    action: Some("decode-3d".to_string()),
                    result: serde_json::to_value(&res)?,
                    ruo_notice: None,
                })
            }
        },
        V4Command::VerifyFigure { action } => match action {
            VerifyFigureAction::Inspect { path } => {
                let bytes = fs::read(&path)?;
                let hint = path.file_name().and_then(|s| s.to_str());
                let inspection = inspect_verified_figure_bytes(&bytes, hint);
                Ok(V4CommandOutput {
                    engine: "verify-figure".to_string(),
                    action: Some("inspect".to_string()),
                    result: inspection,
                    ruo_notice: None,
                })
            }
            VerifyFigureAction::Info { path } => {
                let bytes = fs::read(&path)?;
                let hint = path.file_name().and_then(|s| s.to_str());
                let format = detect_figure_format(&bytes, hint);
                let sha256 = hash_bytes_sha256(&bytes);
                let blake3 = hash_bytes_blake3(&bytes);
                Ok(V4CommandOutput {
                    engine: "verify-figure".to_string(),
                    action: Some("info".to_string()),
                    result: serde_json::json!({
                        "path": path.to_string_lossy(),
                        "byte_len": bytes.len(),
                        "detected_format": format,
                        "sha256": sha256,
                        "blake3": blake3,
                    }),
                    ruo_notice: None,
                })
            }
        },
    }
}

#[cfg(test)]
mod tests {
    use crate::{execute_cli, HpcCli};
    use clap::Parser;
    use pixelogy_engine::dag::{
        DisplayDag, QuantDag, QuantInputRef, QuantNode, QuantNodeId, QuantOp, RawAssetId,
    };
    use pixelogy_engine::dag_runner::PipelineRecipeV1;
    use std::path::PathBuf;

    fn run_json(args: &[&str]) -> serde_json::Value {
        let mut full = vec!["pixelogy-hpc", "--json"];
        full.extend_from_slice(args);
        let cli = HpcCli::try_parse_from(full).expect("CLI args must parse");
        let (stdout, code) = execute_cli(cli).expect("CLI command must succeed");
        assert_eq!(code, 0);
        serde_json::from_str(&stdout).expect("stdout must be valid JSON")
    }

    #[test]
    fn cli_v4_blinding_and_rep_picker_roundtrip() {
        let blind_in = serde_json::json!({
            "samples": [
                {"sample_key": "S1", "original_filename": "ctrl_r1.tif", "condition_label": "Control", "biological_replicate_id": "R1"},
                {"sample_key": "S2", "original_filename": "drug_r2.tif", "condition_label": "Treated", "biological_replicate_id": "R2"},
                {"sample_key": "S3", "original_filename": "ctrl_r3.tif", "condition_label": "Control", "biological_replicate_id": "R3"}
            ],
            "passphrase": "test-blinding-secret",
            "seed": 123
        })
        .to_string();
        let blinded = run_json(&["v4", "blinding", "blind", &blind_in]);
        assert_eq!(blinded["engine"], "blinding");
        assert_eq!(blinded["result"]["blinded_samples"].as_array().unwrap().len(), 3);

        let state_str = serde_json::to_string(&blinded["result"]).unwrap();
        let validated = run_json(&["v4", "blinding", "validate", &state_str]);
        assert_eq!(validated["result"]["valid"], true);

        let unblind_in = serde_json::json!({
            "state": blinded["result"],
            "passphrase": "test-blinding-secret"
        })
        .to_string();
        let unblinded = run_json(&["v4", "blinding", "unblind", &unblind_in]);
        assert_eq!(unblinded["result"]["mappings"].as_array().unwrap().len(), 3);

        let rep_in = serde_json::json!({
            "cohort": [
                {"fov_id": "f1", "condition": "Ctrl", "biological_replicate_id": "R1", "primary_metric_value": 10.0},
                {"fov_id": "f2", "condition": "Ctrl", "biological_replicate_id": "R2", "primary_metric_value": 12.0},
                {"fov_id": "f3", "condition": "Ctrl", "biological_replicate_id": "R3", "primary_metric_value": 14.0},
                {"fov_id": "f4", "condition": "Ctrl", "biological_replicate_id": "R4", "primary_metric_value": 30.0}
            ]
        })
        .to_string();
        let rep = run_json(&["v4", "rep-picker", "select", &rep_in]);
        assert_eq!(rep["engine"], "rep-picker");
        assert_eq!(rep["result"]["conditions"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn cli_v4_superplots_and_clem_and_triage_and_tiled() {
        let mut obs = Vec::new();
        for (cond, base) in [("Ctrl", 10.0), ("Drug", 25.0)] {
            for r in 1..=3 {
                for cell in 0..4 {
                    obs.push(serde_json::json!({
                        "condition": cond,
                        "biological_replicate_id": format!("{cond}_R{r}"),
                        "technical_replicate_id": format!("FOV_{cell}"),
                        "value": base + (r as f64) * 0.5 + (cell as f64) * 0.1
                    }));
                }
            }
        }
        let sp_in = serde_json::json!({
            "observations": obs,
            "control_condition": "Ctrl",
            "treatment_condition": "Drug",
            "seed": 7
        })
        .to_string();
        let sp = run_json(&["v4", "superplots", "compare", &sp_in]);
        assert_eq!(sp["engine"], "superplots");
        assert!(sp["result"]["lme_reml"]["fixed_effect"].as_f64().unwrap() > 10.0);

        let clem_in = serde_json::json!({
            "src_points": [[0.0,0.0],[10.0,0.0],[0.0,10.0],[10.0,10.0],[5.0,5.0]],
            "dst_points": [[1.0,2.0],[11.0,2.0],[1.0,12.0],[11.0,12.0],[6.0,7.0]],
            "regularization": 1e-6,
            "um_per_unit": 0.1,
            "query_points": [[3.0, 4.0]]
        })
        .to_string();
        let clem = run_json(&["v4", "clem", "loocv2d", &clem_in]);
        assert_eq!(clem["engine"], "clem");
        assert!(clem["result"]["loocv_rmse_um"].as_f64().unwrap() < 1e-3);

        // Triage queue on a 16x16 mask with 2 objects
        let mut mask = vec![0u32; 16 * 16];
        for y in 2..6 {
            for x in 2..6 {
                mask[y * 16 + x] = 1;
            }
        }
        for y in 9..14 {
            for x in 9..14 {
                mask[y * 16 + x] = 2;
            }
        }
        let triage_in = serde_json::json!({
            "width": 16,
            "height": 16,
            "primary_labels": mask,
            "tta_views": [mask]
        })
        .to_string();
        let triage = run_json(&["v4", "triage", &triage_in]);
        assert_eq!(triage["engine"], "triage");
        assert_eq!(triage["result"]["total_instances"], 2);

        // Tiled grid plan
        let tiled = run_json(&["v4", "tiled", "plan", "--shape", "1,1024,1024"]);
        assert_eq!(tiled["engine"], "tiled");
        assert_eq!(tiled["result"]["tile_count"], 4);
    }

    #[test]
    fn cli_v4_dag_validate_and_zarr_shard_and_sandbox_and_verify() {
        let qdag = QuantDag {
            nodes: vec![QuantNode {
                id: QuantNodeId("q_bg".to_string()),
                op: QuantOp::BackgroundRollingBall,
                inputs: vec![QuantInputRef::RawAsset {
                    asset_id: RawAssetId("asset_0".to_string()),
                    channel: 0,
                }],
                params: serde_json::json!({ "radius_px": 15 }),
            }],
        };
        let ddag = DisplayDag {
            display_groups: Vec::new(),
            nodes: Vec::new(),
        };
        let recipe = PipelineRecipeV1::new("test_recipe", qdag, ddag).unwrap();
        let recipe_str = serde_json::to_string(&recipe).unwrap();
        let dag_val = run_json(&["v4", "dag", "validate", &recipe_str]);
        assert_eq!(dag_val["engine"], "dag");
        assert_eq!(dag_val["result"]["validation"]["valid"], true);

        let slurm = run_json(&["v4", "dag", "export-slurm", &recipe_str]);
        assert!(slurm["result"]["script"].as_str().unwrap().contains("#!/usr/bin/env bash"));

        let zarr_meta = serde_json::json!({
            "zarr_format": 3,
            "node_type": "array",
            "shape": [16, 16],
            "data_type": "uint16",
            "chunk_grid": {"name": "regular", "configuration": {"chunk_shape": [16, 16]}},
            "codecs": [{
                "name": "sharding_indexed",
                "configuration": {
                    "chunk_shape": [4, 4],
                    "codecs": [{"name": "bytes", "configuration": {"endian": "little"}}],
                    "index_codecs": [
                        {"name": "bytes", "configuration": {"endian": "little"}},
                        {"name": "crc32c"}
                    ],
                    "index_location": "end"
                }
            }]
        })
        .to_string();
        let shard = run_json(&["v4", "zarr-shard", "inspect", &zarr_meta]);
        assert_eq!(shard["result"]["sharded"], true);
        assert_eq!(shard["result"]["chunks_per_shard"], serde_json::json!([4, 4]));

        // Reviewer sandbox export + verify
        let tmp = std::env::temp_dir().join(format!("pixelogy_cli_v4_sandbox_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        let sandbox_in = serde_json::json!({
            "figure_title": "CLI Sandbox Test",
            "raw_channels": [{
                "name": "DAPI",
                "width": 4,
                "height": 4,
                "pixels_u16": vec![100u16; 16],
                "default_lut": "blue",
                "um_per_px": 0.325
            }],
            "provenance": {
                "rawSha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                "quantDagSha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb",
                "blindedVerified": true,
                "manuscriptScannerVerdict": "PASS",
                "blindingProtocol": "blake3-xof-etm-chacha8-v1",
                "auditNotes": []
            }
        })
        .to_string();
        let out_dir_str = tmp.to_string_lossy().to_string();
        let sb = run_json(&[
            "v4",
            "reviewer-sandbox",
            "export",
            &sandbox_in,
            "--out-dir",
            &out_dir_str,
        ]);
        assert_eq!(sb["engine"], "reviewer-sandbox");
        let html_path = tmp.join("index.html");
        assert!(html_path.exists());
        let html_str = html_path.to_string_lossy().to_string();
        let sb_v = run_json(&["v4", "reviewer-sandbox", "verify", &html_str]);
        assert_eq!(sb_v["result"]["channel_count"], 1);

        // Verify-figure info + inspect on a temp JSON file
        let dummy_json: PathBuf = tmp.join("receipt.json");
        std::fs::write(&dummy_json, "{}").unwrap();
        let dummy_str = dummy_json.to_string_lossy().to_string();
        let vf = run_json(&["v4", "verify-figure", "inspect", &dummy_str]);
        assert_eq!(vf["engine"], "verify-figure");
        assert_eq!(vf["result"]["status"], "missing_receipt");
        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn cli_v4_qpi_baysor_surfaces_and_flows() {
        // QPI dry mass
        let mut labels = vec![0u32; 8 * 8];
        let mut phase = vec![0.0f64; 8 * 8];
        for y in 2..6 {
            for x in 2..6 {
                labels[y * 8 + x] = 1;
                phase[y * 8 + x] = 0.5;
            }
        }
        let qpi_in = serde_json::json!({
            "width": 8,
            "height": 8,
            "config": {
                "lambda_nm": 532.0,
                "alpha_ml_per_g": 0.19,
                "um_per_px": 0.5,
                "background_phase_rad": 0.0
            },
            "frames": [{"time_hr": 0.0, "phase_rad": phase, "labels": labels}]
        })
        .to_string();
        let qpi = run_json(&["v4", "qpi", "dry-mass", &qpi_in]);
        assert_eq!(qpi["engine"], "qpi");
        assert!(qpi["ruo_notice"].as_str().unwrap().contains("Research Use Only"));

        // Baysor reassign
        let baysor_in = serde_json::json!({
            "transcripts": [
                {"x_um": 1.0, "y_um": 1.0, "gene_id": 1, "prior_cell_id": 1, "prior_confidence": 0.9},
                {"x_um": 1.2, "y_um": 1.1, "gene_id": 1, "prior_cell_id": 1, "prior_confidence": 0.9},
                {"x_um": 10.0, "y_um": 10.0, "gene_id": 2, "prior_cell_id": 2, "prior_confidence": 0.9}
            ],
            "cells": [
                {"cell_id": 1, "centroid_x_um": 1.0, "centroid_y_um": 1.0, "radius_um": 3.0},
                {"cell_id": 2, "centroid_x_um": 10.0, "centroid_y_um": 10.0, "radius_um": 3.0}
            ]
        })
        .to_string();
        let baysor = run_json(&["v4", "baysor", "reassign", &baysor_in]);
        assert_eq!(baysor["engine"], "baysor");
        assert_eq!(baysor["result"]["assignments"].as_array().unwrap().len(), 3);

        // 3D surface extraction on a 6x6x6 sphere
        let mut field = vec![0.0f32; 6 * 6 * 6];
        for z in 1..5 {
            for y in 1..5 {
                for x in 1..5 {
                    field[(z * 6 + y) * 6 + x] = 1.0;
                }
            }
        }
        let surf_in = serde_json::json!({
            "dims": [6, 6, 6],
            "voxel_um": [1.0, 1.0, 1.0],
            "field": field,
            "iso_value": 0.5
        })
        .to_string();
        let surf = run_json(&["v4", "surfaces3d", "extract", &surf_in, "--format", "obj"]);
        assert_eq!(surf["engine"], "surfaces3d");
        assert!(surf["result"]["exported_text_len"].as_u64().unwrap() > 10);

        // 2D gradient flows decode
        let n = 16 * 16;
        let flow_y = vec![0.0f32; n];
        let flow_x = vec![0.0f32; n];
        let mut cellprob = vec![-2.0f32; n];
        for y in 5..11 {
            for x in 5..11 {
                cellprob[y * 16 + x] = 4.0;
            }
        }
        let flows_in = serde_json::json!({
            "height": 16,
            "width": 16,
            "flow_y": flow_y,
            "flow_x": flow_x,
            "cellprob": cellprob
        })
        .to_string();
        let flows = run_json(&["v4", "flows", "decode-2d", &flows_in]);
        assert_eq!(flows["engine"], "flows");
    }
}
