//! Deterministic Wave V2-1..V2-4 headless HPC commands for `pixelogy-hpc`:
//! - `scan-manuscript`: local cross-panel, cross-folder, intra-panel & blot-splice
//!   integrity scanner (exit code `4` on detections unless `--allow-flagged` is passed).
//! - `v2 <assay>`: all 18 pure-Rust V2 engines (`deconv`, `objects3d`, `vesselness`,
//!   `classify-pixels`, `emsa`, `dige`, `cytokine-array`, `tlc`, `fish`, `comet`, `frap`,
//!   `microbio`, `pathology`, `em`, `physio`, `preclinical`, `biophysics`, `onnx-run`)
//!   with permanent RUO notices preserved on DNA-FISH, Pathology, and Preclinical outputs.

use crate::exit_codes::{CliError, EXIT_INTEGRITY_BLOCKER, EXIT_OK};
use crate::quantify::{
    check_wsi_downsample_guard, extract_channel_planes_at,
    load_input_image as load_raw_input_image, nullify_uncalibrated_physical_fields,
    plane_to_grayscale_f64, validate_um_per_px,
};
use clap::{Subcommand, ValueEnum};
use pixelogy_codecs::encode_tiff_f32;
use pixelogy_codecs::tiff_io::{encode_tiff_pages, TiffWritePage, COMPRESSION_NONE};
use pixelogy_codecs::types::{DecodedImage, ImagePlane, PixelBuffer};
use pixelogy_engine::biophysics::{
    analyze_flim_phasor, analyze_smlm_dbscan, compute_smlm_frc, fit_flim_decay, FlimDecayParams,
    FlimPhasorParams, SmlmDbscanParams, SmlmFrcParams, SmlmLocalization,
};
use pixelogy_engine::cellbio::{
    analyze_comet_assay, analyze_fish_dots, analyze_frap_stack, analyze_frap_traces,
    CometAssayParams, FishDotsParams, FrapParams, RUO_NOTICE as CELLBIO_RUO_NOTICE,
};
use pixelogy_engine::deconv::{deconvolve_with_psf_spec, DeconvParams, PsfSpec};
use pixelogy_engine::em::{
    analyze_em_mitochondria, analyze_fft_d_spacing, analyze_myelin_gratio,
    analyze_vesicles_nanoparticles, EmMitoParams, FftDSpacingParams, MyelinGRatioParams,
    VesicleNanoparticleParams,
};
use pixelogy_engine::embeddings::{
    cluster_patch_embeddings, compute_embedding_pca_rgb, extract_patch_embeddings,
    find_similar_tissue,
};
use pixelogy_engine::fixtures::list_fixtures;
use pixelogy_engine::manuscript_scanner::{
    scan_manuscript_panels, ManuscriptPanelInput, ManuscriptScanParams, ManuscriptScanReport,
};
use pixelogy_engine::math::pixel_buffer_to_f64;
use pixelogy_engine::microbio::{
    analyze_colony_screening_gfp, analyze_colony_screening_xgal, analyze_elispot,
    analyze_hemocytometer, analyze_kirby_bauer, analyze_organoid_viability,
    analyze_transwell_invasion, analyze_viral_plaque, ColonyScreeningParams, EliSpotParams,
    HemocytometerParams, KirbyBauerParams, OrganoidViabilityParams, TranswellInvasionParams,
    ViralPlaqueParams,
};
use pixelogy_engine::microscopy::{segment_nuclei_watershed, NucleiWatershedParams};
use pixelogy_engine::molbio::{
    analyze_2d_page_dige, analyze_cytokine_array, analyze_emsa, analyze_tlc_plate,
    CytokineArrayParams, DigeParams, EmsaParams, TlcParams,
};
use pixelogy_engine::objects3d::{hash_u32_labels_sha256, segment_and_measure_3d, Objects3dParams};
use pixelogy_engine::onnx::{
    constant_time_eq, run_boundary_watershed_2d_onnx, run_image_to_image_2d_onnx,
    run_instanseg_2d_onnx, run_microsam_onnx, run_onnx_f32_nchw, run_onnx_segmentation_from_bytes,
    run_spotiflow_2d_onnx, run_stardist_2d_onnx, validate_model_manifest,
    verify_model_manifest_and_bytes, BoundaryWatershed2DParams, InstanSeg2DParams, MicroSamParams,
    OnnxModelManifest, OnnxSegmentationParams, OnnxSegmentationTask, Spotiflow2DParams,
    StarDist2DParams,
};
use pixelogy_engine::pathology::{
    analyze_brightfield_stain, analyze_ihc_scoring, analyze_stereology_cavalieri,
    analyze_stereology_cavalieri_masks, analyze_stereology_fractionator, BrightfieldStainParams,
    CavalieriParams, CavalieriSectionInput, FractionatorParams, FractionatorSectionInput,
    IhcScoringParams, RUO_NOTICE as PATHOLOGY_RUO_NOTICE,
};
use pixelogy_engine::physiology::{
    analyze_arena_behavior, analyze_beat_kinetics, analyze_casa_motility,
    analyze_casa_motility_from_stack, analyze_contact_angle, analyze_dendritic_spines,
    analyze_microfluidic_droplets, analyze_plant_morphology, extract_miniscope_footprints,
    ArenaBehaviorParams, ArenaZone, BeatKineticsParams, CasaParams, CasaStackParams,
    CasaTrackInput, ContactAngleParams, DendriticSpineParams, MicrofluidicDropletParams,
    MiniscopeCnmfParams, PlantMorphologyParams,
};
use pixelogy_engine::pixel_classifier::{
    predict_pixel_classifier, train_and_predict_from_mask, train_and_predict_from_samples,
    BrushSample, PixelClassifierParams, TrainedPixelClassifier,
};
use pixelogy_engine::preclinical::{
    analyze_3d_tumor_volume, analyze_ivis_flux, analyze_micro_ct_bone, IvisFluxParams,
    MicroCtBoneParams, TumorVolume3dParams, RUO_NOTICE as PRECLINICAL_RUO_NOTICE,
};
use pixelogy_engine::provenance::{hash_bytes_sha256, RawProvenance};
use pixelogy_engine::registration::{register_serial_slides, RegistrationConfig};
use pixelogy_engine::spatial::{
    compute_tumor_margin_distance_bands, rasterize_polygon_mask, LabeledCellPoint,
};
use pixelogy_engine::vesselness::{frangi_vesselness_2d, frangi_vesselness_3d, FrangiParams};
use pixelogy_engine::wand::{run_smart_tissue_wand, SmartWandConfig};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanFileError {
    pub path: String,
    pub error: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScanManuscriptOutput {
    pub inputs: Vec<String>,
    pub panel_count: usize,
    pub allow_flagged: bool,
    pub integrity_blocked: bool,
    pub integrity_blocked_overridden: bool,
    pub exit_code: i32,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_errors: Vec<ScanFileError>,
    pub report: ManuscriptScanReport,
}

/// Global CLI runtime options forwarded into V2 assays (e.g. unified `--um-per-px`).
#[derive(Debug, Clone, Default)]
pub struct V2RuntimeOptions {
    pub um_per_px: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct V2CommandOutput {
    pub assay: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sub_assay: Option<String>,
    pub inputs: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub provenance: Option<RawProvenance>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ruo_notice: Option<String>,
    pub result: serde_json::Value,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum MicrobioAssayKind {
    KirbyBauer,
    ViralPlaque,
    ColonyXgal,
    ColonyGfp,
    Elispot,
    Hemocytometer,
    Transwell,
    Organoid,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PathologyAssayKind {
    Ihc,
    Stain,
    Cavalieri,
    Fractionator,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum EmAssayKind {
    Mitochondria,
    Myelin,
    Vesicles,
    FftDspacing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PhysioAssayKind {
    Beat,
    Arena,
    Casa,
    Spines,
    Miniscope,
    Plant,
    Droplets,
    ContactAngle,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PreclinicalAssayKind {
    Ivis,
    MicroCt,
    #[value(name = "tumor3d", alias = "tumor-3d")]
    Tumor3d,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum BiophysicsAssayKind {
    FlimPhasor,
    FlimDecay,
    SmlmDbscan,
    SmlmFrc,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OnnxRunMode {
    Raw,
    #[value(name = "stardist2d", alias = "stardist_2d", alias = "stardist-2d")]
    Stardist2d,
    #[value(name = "microsam", alias = "microsam_mask", alias = "micro_sam_mask")]
    Microsam,
    #[value(name = "instanseg2d", alias = "instanseg_2d", alias = "instanseg-2d")]
    InstanSeg2d,
    #[value(name = "spotiflow2d", alias = "spotiflow_2d", alias = "spotiflow-2d")]
    Spotiflow2d,
    #[value(
        name = "image-to-image-2d",
        alias = "image_to_image_2d",
        alias = "image-to-image2d",
        alias = "careamics_2d",
        alias = "careamics-2d",
        alias = "careamics2d"
    )]
    ImageToImage2d,
    #[value(
        name = "boundary-watershed-2d",
        alias = "boundary_watershed_2d",
        alias = "boundary-watershed2d",
        alias = "panseg_2d",
        alias = "panseg-2d",
        alias = "panseg2d"
    )]
    BoundaryWatershed2d,
}

#[derive(Debug, Subcommand)]
pub enum ModelsAction {
    /// List available Tier A built-in and Tier B opt-in ONNX runtimes in ~/.pixelogy/runtimes.
    ListRuntimes {
        /// Override runtimes directory (defaults to ~/.pixelogy/runtimes).
        #[arg(long)]
        runtimes_dir: Option<PathBuf>,
    },
    /// Validate an OnnxModelManifest JSON against Pixelogy's permissive SPDX & provenance firewall.
    Validate {
        /// Path to manifest JSON file or inline JSON string.
        #[arg(long)]
        manifest: String,
    },
    /// Execute a verified local ONNX model for any Tier A 2D task via pure-Rust tract-onnx.
    Run {
        /// Path to local `.onnx` binary.
        #[arg(long)]
        model: PathBuf,
        /// Path to manifest JSON file or inline JSON string.
        #[arg(long)]
        manifest: String,
        /// Task: stardist_2d, microsam, instanseg_2d, spotiflow_2d, image_to_image_2d, boundary_watershed_2d.
        #[arg(long)]
        task: String,
        /// Optional input image path or synthetic fixture ID.
        #[arg(long)]
        input: Option<String>,
        /// Optional explicit JSON tensor (`{ "shape": [N,C,H,W], "data": [...] }`).
        #[arg(long)]
        tensor: Option<String>,
        /// Optional task-specific parameters JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
        /// Optional target height (micro-SAM upsampling).
        #[arg(long)]
        target_height: Option<usize>,
        /// Optional target width (micro-SAM upsampling).
        #[arg(long)]
        target_width: Option<usize>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CliRuntimeDescriptor {
    pub id: String,
    pub name: String,
    pub tier: String,
    pub license: String,
    pub available: bool,
    pub execution_providers: Vec<String>,
    pub supported_tasks: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub library_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256_verified: Option<bool>,
    pub notes: String,
}

#[derive(Debug, Subcommand)]
pub enum V2AssayCommand {
    /// Richardson–Lucy 2D/3D deconvolution (Gaussian or Gibson–Lanni PSF, TV regularization).
    Deconv {
        /// Path to image/stack or built-in fixture ID.
        input: String,
        /// Lateral Gaussian PSF sigma in px (when `--psf` JSON is omitted).
        #[arg(long, default_value_t = 1.5)]
        psf_sigma: f64,
        /// Axial Gaussian PSF sigma in Z slices for 3D volumes.
        #[arg(long, default_value_t = 1.2)]
        psf_sigma_z: f64,
        /// Richardson–Lucy iteration count (overrides default when `--params` omits iterations).
        #[arg(long)]
        iterations: Option<usize>,
        /// Optional TV regularization weight (e.g. 0.002).
        #[arg(long)]
        tv_lambda: Option<f64>,
        /// Optional `PsfSpec` JSON string or `.json` file path.
        #[arg(long)]
        psf: Option<String>,
        /// Optional explicit 3D voxel size in micrometers as `dx,dy,dz` (e.g. `0.25,0.25,1.0`).
        #[arg(long)]
        voxel_size_um: Option<String>,
        /// Optional `DeconvParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
        /// Optional output TIFF path for the 2D/3D restored float32 plane/stack.
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// 3D object segmentation & MorphoLibJ 3D morphometry (volume, Crofton surface area, sphericity).
    Objects3d {
        /// Path to 3D stack/image or built-in fixture ID.
        input: String,
        /// Optional explicit 3D voxel size in micrometers as `dx,dy,dz` (e.g. `0.5,0.5,2.0`).
        #[arg(long)]
        voxel_size_um: Option<String>,
        /// Optional `Objects3dParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Multi-scale 2D/3D Frangi vesselness / tubeness filter.
    Vesselness {
        /// Path to image/stack or built-in fixture ID.
        input: String,
        /// Run 3D Frangi when input has multiple Z slices.
        #[arg(long)]
        use_3d: bool,
        /// Optional explicit 3D voxel size in micrometers as `dx,dy,dz`.
        #[arg(long)]
        voxel_size_um: Option<String>,
        /// Optional `FrangiParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Interactive Brush-to-Train Random Forest pixel classifier (train+predict or model predict).
    ClassifyPixels {
        /// Path to image or built-in fixture ID.
        input: String,
        /// Optional 2D brush mask image path or flat JSON array (`0`=unlabeled, `1..=255`=class).
        #[arg(long)]
        brush_mask: Option<String>,
        /// Optional sparse `BrushSample[]` JSON string or `.json` file path.
        #[arg(long)]
        samples: Option<String>,
        /// Optional pre-trained `TrainedPixelClassifier` JSON path for inference-only mode.
        #[arg(long)]
        model: Option<String>,
        /// Optional output path to serialize the trained model JSON.
        #[arg(long)]
        save_model: Option<PathBuf>,
        /// Optional `PixelClassifierParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// EMSA / Gel-Shift binding assay (bound/unbound fraction per lane + Hill Kd isotherm fit).
    Emsa {
        /// Path to EMSA gel image or built-in fixture ID.
        input: String,
        /// Comma-separated ligand concentrations in nM (e.g. `0,1,3,10,30,100`).
        #[arg(long)]
        concentrations: Option<String>,
        /// Optional `EmsaParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// 2D-PAGE / DIGE cross-gel spot detection, affine alignment, Hungarian matching & fold-change.
    Dige {
        /// Reference gel image path or fixture ID.
        #[arg(long)]
        ref_gel: String,
        /// Test gel image path or fixture ID.
        #[arg(long)]
        test_gel: String,
        /// Optional Cy2 internal standard image for reference gel.
        #[arg(long)]
        cy2_ref: Option<String>,
        /// Optional Cy2 internal standard image for test gel.
        #[arg(long)]
        cy2_test: Option<String>,
        /// Optional `DigeParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Cytokine / Proteome array profiler (tilted-grid registration, duplicate CV%, ref normalization).
    CytokineArray {
        /// Primary array membrane image path or fixture ID.
        input: String,
        /// Optional control array membrane image path or fixture ID.
        #[arg(long)]
        control: Option<String>,
        /// Grid row count (required unless supplied inside `--params`).
        #[arg(long)]
        rows: Option<usize>,
        /// Grid column count (required unless supplied inside `--params`).
        #[arg(long)]
        cols: Option<usize>,
        /// Spot radius in pixels (required unless supplied inside `--params`).
        #[arg(long)]
        spot_radius: Option<f64>,
        /// Optional `CytokineArrayParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// TLC plate quantifier (origin/front detection, Rf calculation & integrated spot area %).
    Tlc {
        /// Path to TLC plate image or built-in fixture ID.
        input: String,
        /// Optional `TlcParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// RNAscope / smFISH / DNA-FISH dots-per-cell (HER2/CEP17 & break-apart — permanent RUO notice).
    Fish {
        /// Primary probe image or multi-channel stack / fixture ID.
        input: String,
        /// Optional nuclei label mask TIFF or JSON `u32[]` (auto-segments when omitted).
        #[arg(long)]
        mask: Option<String>,
        /// Optional secondary probe image path (e.g. CEP17 / 3' break-apart probe).
        #[arg(long)]
        secondary: Option<String>,
        /// Optional `FishDotsParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Single-cell Comet assay (% Tail DNA, Tail Length, Olive Tail Moment).
    Comet {
        /// Path to Comet assay fluorescence image or fixture ID.
        input: String,
        /// Optional `CometAssayParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// FRAP recovery analysis (Phair double normalization + Levenberg–Marquardt Mf & t1/2 fit).
    Frap {
        /// Optional time-series image stack path (for stack mode).
        #[arg(long)]
        input: Option<String>,
        /// Optional trace JSON string or file (`{ time_s, bleach, reference?, background? }`).
        #[arg(long)]
        traces: Option<String>,
        /// Optional bleach ROI binary mask file/JSON (for stack mode).
        #[arg(long)]
        bleach_mask: Option<String>,
        /// Optional reference ROI binary mask file/JSON (for stack mode).
        #[arg(long)]
        ref_mask: Option<String>,
        /// Optional background ROI binary mask file/JSON (for stack mode).
        #[arg(long)]
        bg_mask: Option<String>,
        /// Optional `FrapParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Microbiology & plates suite (Kirby–Bauer, plaque/FFU, X-Gal/GFP, ELISPOT, hemocytometer, transwell, organoid).
    Microbio {
        /// Specific microbiology assay.
        #[arg(long, value_enum)]
        assay: MicrobioAssayKind,
        /// Input image path or built-in fixture ID.
        input: String,
        /// Optional secondary channel image (e.g. GFP channel or PI dead channel).
        #[arg(long)]
        secondary: Option<String>,
        /// Optional ROI/organoid mask path or JSON.
        #[arg(long)]
        mask: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Histology, quantitative IHC & design-based stereology (permanent RUO notice).
    Pathology {
        /// Specific pathology / stereology assay.
        #[arg(long, value_enum)]
        assay: PathologyAssayKind,
        /// Optional RGB histology image or mask stack path / fixture ID.
        #[arg(long)]
        input: Option<String>,
        /// Optional stereology sections JSON string or `.json` file path (for Cavalieri/Fractionator).
        #[arg(long)]
        sections: Option<String>,
        /// Optional nuclei labels mask file/JSON (for IHC mode).
        #[arg(long)]
        mask: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Electron microscopy (TEM/SEM) suite: mitochondria/ER-mito, myelin g-ratio, vesicles/NP, FFT d-spacing.
    Em {
        /// Specific EM assay.
        #[arg(long, value_enum)]
        assay: EmAssayKind,
        /// Primary image or label mask path / fixture ID.
        input: String,
        /// Optional secondary mask (ER mask for mitochondria; myelin mask for g-ratio).
        #[arg(long)]
        secondary: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Physiology, behavior, neuro, miniscope, plant & microfluidics suite.
    Physio {
        /// Specific physiology / bioengineering assay.
        #[arg(long, value_enum)]
        assay: PhysioAssayKind,
        /// Optional image / stack / mask path or fixture ID.
        #[arg(long)]
        input: Option<String>,
        /// Optional secondary image / mask (shaft mask, cell channel, leaf RGB).
        #[arg(long)]
        secondary: Option<String>,
        /// Optional tracks JSON string or `.json` file path (for CASA tracks mode).
        #[arg(long)]
        tracks: Option<String>,
        /// Optional arena polygon zones JSON string or `.json` file path (for arena mode).
        #[arg(long)]
        zones: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Preclinical 3D & in vivo suite: IVIS photon flux, Micro-CT bone morphometry, 3D tumor volume (permanent RUO notice).
    Preclinical {
        /// Specific preclinical assay.
        #[arg(long, value_enum)]
        assay: PreclinicalAssayKind,
        /// Input image / 3D volume path or fixture ID.
        input: String,
        /// Optional binary VOI or 3D tumor mask image/JSON.
        #[arg(long)]
        mask: Option<String>,
        /// Optional explicit 3D voxel size in micrometers as `dx,dy,dz`.
        #[arg(long)]
        voxel_size_um: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Biophysics suite: FLIM phasor, FLIM TCSPC decay fitting, SMLM DBSCAN & SMLM FRC resolution.
    Biophysics {
        /// Specific biophysics assay.
        #[arg(long, value_enum)]
        assay: BiophysicsAssayKind,
        /// Optional input stack image (for FLIM phasor stack mode).
        #[arg(long)]
        input: Option<String>,
        /// Optional structured JSON string or file (FLIM decay `{ time_ns, counts }`, FLIM phasor stack, or SMLM localizations).
        #[arg(long)]
        data: Option<String>,
        /// Optional assay params JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
    },
    /// Run a license-cleared, SHA-256-verified local ONNX model via pure-Rust `tract-onnx`.
    OnnxRun {
        /// Path to local `.onnx` model binary.
        #[arg(long)]
        model: PathBuf,
        /// Path or inline JSON for `OnnxModelManifest` (SPDX + expected SHA-256 required).
        #[arg(long)]
        manifest: String,
        /// Optional image path / fixture ID converted to `[1, C, H, W]` float32 NCHW tensor.
        #[arg(long)]
        input: Option<String>,
        /// Optional explicit JSON tensor (`{ shape: [N,C,H,W], data: [...] }`).
        #[arg(long)]
        tensor: Option<String>,
        /// Execution/post-processing mode (`raw`, `stardist2d`, `microsam`, `instanseg2d`, `spotiflow2d`, `image-to-image-2d`, `boundary-watershed-2d`).
        #[arg(long, value_enum, default_value_t = OnnxRunMode::Raw)]
        mode: OnnxRunMode,
        /// Optional post-processor params JSON (`StarDist2DParams`, `MicroSamParams`, `InstanSeg2DParams`, `Spotiflow2DParams`, `BoundaryWatershed2DParams`).
        #[arg(long)]
        params: Option<String>,
        /// Optional target height (micro-SAM upsampling).
        #[arg(long)]
        target_height: Option<usize>,
        /// Optional target width (micro-SAM upsampling).
        #[arg(long)]
        target_width: Option<usize>,
    },
    /// Extract multi-scale tissue patch embeddings & run 1-click morphology search ("Find Similar Tissue").
    SimilarTissue {
        /// Input image path or fixture ID.
        input: String,
        /// JSON array of positive example coordinates `[[x, y], ...]`.
        #[arg(long)]
        positive: String,
        /// Optional JSON array of negative example coordinates `[[x, y], ...]`.
        #[arg(long)]
        negative: Option<String>,
        /// Patch size in pixels (default 16).
        #[arg(long, default_value_t = 16)]
        patch_size: usize,
        /// Number of k-means tissue clusters (default 3).
        #[arg(long, default_value_t = 3)]
        clusters: usize,
        /// Treat 3-channel input as brightfield H&E/IHC (default true).
        #[arg(long, default_value_t = true)]
        brightfield: bool,
    },
    /// Compute signed tumor-margin distance bands (`cells/mm^2` when calibrated; null physical units when uncalibrated).
    TumorMarginBands {
        /// Input image path or fixture ID.
        input: String,
        /// JSON polygon vertices `[[x, y], ...]` defining the compartment border.
        #[arg(long)]
        polygon: String,
        /// JSON array of strictly increasing band edges (um if calibrated, px if uncalibrated).
        #[arg(long)]
        edges: String,
        /// JSON array of labeled cells `[{ "x_px": ..., "y_px": ..., "phenotype": "..." }]`.
        #[arg(long)]
        cells: String,
    },
    /// Register a moving serial section onto a fixed reference slide (H&E <-> IHC <-> Multiplex IF).
    RegisterSlides {
        /// Reference (fixed) slide image path or fixture ID.
        #[arg(long)]
        fixed: String,
        /// Moving serial slide image path or fixture ID.
        #[arg(long)]
        moving: String,
        /// Maximum rotation search angle in degrees (default 15).
        #[arg(long, default_value_t = 15.0)]
        max_rotation_deg: f64,
        /// Disable local non-rigid warp refinement (rigid only).
        #[arg(long, default_value_t = false)]
        rigid_only: bool,
    },
    /// Run the edge-aware smart tissue wand from 1+ seed coordinates `[[x, y], ...]`.
    SmartWand {
        /// Input image path or fixture ID.
        input: String,
        /// JSON array of seed points `[[x, y], ...]`.
        #[arg(long)]
        seeds: String,
        /// Local tolerance multiplier (default 2.4).
        #[arg(long, default_value_t = 2.4)]
        tolerance: f64,
        /// Sobel edge barrier weight (default 0.65).
        #[arg(long, default_value_t = 0.65)]
        edge_weight: f64,
    },
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn read_text_arg(raw: &str) -> Result<String, CliError> {
    let trimmed = raw.trim();
    if let Some(file_ref) = trimmed.strip_prefix('@') {
        return fs::read_to_string(file_ref).map_err(|e| {
            CliError::FormatOrIo(format!(
                "FILE_NOT_FOUND: Failed to read JSON file '{file_ref}': {e}"
            ))
        });
    }
    let candidate = Path::new(trimmed);
    if candidate.is_file() {
        return fs::read_to_string(candidate).map_err(|e| {
            CliError::FormatOrIo(format!("Failed to read JSON file '{trimmed}': {e}"))
        });
    }
    let looks_like_file_path = !trimmed.starts_with('{')
        && !trimmed.starts_with('[')
        && !trimmed.starts_with('"')
        && (trimmed.to_ascii_lowercase().ends_with(".json")
            || trimmed.contains('/')
            || trimmed.contains('\\')
            || candidate.exists());
    if looks_like_file_path {
        return Err(CliError::FormatOrIo(format!(
            "FILE_NOT_FOUND: JSON parameter file '{trimmed}' does not exist or is not a regular file"
        )));
    }
    Ok(trimmed.to_string())
}

fn parse_json_arg<T: DeserializeOwned>(raw: Option<&str>) -> Result<Option<T>, CliError> {
    match raw {
        None => Ok(None),
        Some(s) => {
            let txt = read_text_arg(s)?;
            let parsed = serde_json::from_str::<T>(&txt)?;
            Ok(Some(parsed))
        }
    }
}

fn parse_json_arg_or_default<T: DeserializeOwned + Default>(
    raw: Option<&str>,
) -> Result<T, CliError> {
    Ok(parse_json_arg(raw)?.unwrap_or_default())
}

fn parse_json_value_arg(raw: Option<&str>) -> Result<Option<serde_json::Value>, CliError> {
    parse_json_arg::<serde_json::Value>(raw)
}

fn json_has_any_key(val: Option<&serde_json::Value>, keys: &[&str]) -> bool {
    let Some(obj) = val.and_then(|v| v.as_object()) else {
        return false;
    };
    keys.iter()
        .any(|k| obj.get(*k).is_some_and(|v| !v.is_null()))
}

fn parse_voxel_size_um_arg(raw: Option<&str>) -> Result<Option<[f64; 3]>, CliError> {
    let Some(s) = raw else {
        return Ok(None);
    };
    let vals = parse_csv_f64(s)?;
    if vals.len() != 3 {
        return Err(CliError::UsageOrSchema(format!(
            "--voxel-size-um requires exactly 3 comma-separated positive numbers dx,dy,dz (got {} value(s))",
            vals.len()
        )));
    }
    validate_voxel_triple([vals[0], vals[1], vals[2]], "--voxel-size-um").map(Some)
}

fn validate_voxel_triple(v: [f64; 3], label: &str) -> Result<[f64; 3], CliError> {
    for &x in &v {
        if !x.is_finite() || x <= 0.0 {
            return Err(CliError::UsageOrSchema(format!(
                "{label} entries must all be finite and > 0.0 (got {v:?})"
            )));
        }
    }
    Ok(v)
}

fn extract_voxel_triple_from_json(
    val: Option<&serde_json::Value>,
    key: &str,
    scale_to_um: f64,
) -> Result<Option<[f64; 3]>, CliError> {
    let Some(arr) = val.and_then(|v| v.get(key)).and_then(|v| v.as_array()) else {
        return Ok(None);
    };
    if arr.len() != 3 {
        return Err(CliError::UsageOrSchema(format!(
            "--params '{key}' must be a 3-element array [dx, dy, dz]"
        )));
    }
    let mut out = [0.0_f64; 3];
    for (i, item) in arr.iter().enumerate() {
        let Some(f) = item.as_f64() else {
            return Err(CliError::UsageOrSchema(format!(
                "--params '{key}[{i}]' must be a finite positive number"
            )));
        };
        out[i] = f * scale_to_um;
    }
    validate_voxel_triple(out, key).map(Some)
}

#[derive(Debug, Clone)]
struct Resolved3dCalibration {
    calibrated: bool,
    voxel_um: Option<[f64; 3]>,
    calibration_source: String,
    xy_um_per_px: Option<[f64; 2]>,
    refusal_reason: Option<&'static str>,
}

/// Resolve 3D physical voxel calibration `[dx_um, dy_um, dz_um]` with strict honesty:
/// NEVER fabricates `dz = dx` when axial Z spacing (`size_z`) is absent.
/// Certifies `calibrated = true` ONLY when BOTH lateral XY and axial Z spacing are genuinely
/// provided (via `--voxel-size-um`, `--params`, or embedded metadata with non-null `size_z`).
fn resolve_3d_voxel_um(
    cli_voxel_um: Option<[f64; 3]>,
    cli_um_per_px: Option<f64>,
    params_val: Option<&serde_json::Value>,
    params_key: &str,
    params_scale_to_um: f64,
    cal: &pixelogy_codecs::types::PhysicalCalibration,
) -> Result<Resolved3dCalibration, CliError> {
    if let Some(v) = cli_voxel_um {
        return Ok(Resolved3dCalibration {
            calibrated: true,
            voxel_um: Some(v),
            calibration_source: "cli_voxel_size_um".to_string(),
            xy_um_per_px: Some([v[0], v[1]]),
            refusal_reason: None,
        });
    }
    if let Some(v) = extract_voxel_triple_from_json(params_val, params_key, params_scale_to_um)? {
        return Ok(Resolved3dCalibration {
            calibrated: true,
            voxel_um: Some(v),
            calibration_source: "params".to_string(),
            xy_um_per_px: Some([v[0], v[1]]),
            refusal_reason: None,
        });
    }
    let embedded = valid_physical_calibration_um(cal);
    match embedded {
        Some((emb_dx, emb_dy_opt, Some(emb_dz))) => {
            let (dx, dy, src) = match cli_um_per_px {
                Some(u) => (u, u, "cli_um_per_px+embedded_z".to_string()),
                None => {
                    let src = if cal.source.trim().is_empty() {
                        "embedded_metadata".to_string()
                    } else {
                        cal.source.clone()
                    };
                    (emb_dx, emb_dy_opt.unwrap_or(emb_dx), src)
                }
            };
            Ok(Resolved3dCalibration {
                calibrated: true,
                voxel_um: Some([dx, dy, emb_dz]),
                calibration_source: src,
                xy_um_per_px: Some([dx, dy]),
                refusal_reason: None,
            })
        }
        Some((emb_dx, emb_dy_opt, None)) => {
            let xy = match cli_um_per_px {
                Some(u) => [u, u],
                None => [emb_dx, emb_dy_opt.unwrap_or(emb_dx)],
            };
            Ok(Resolved3dCalibration {
                calibrated: false,
                voxel_um: None,
                calibration_source: "uncalibrated_missing_z".to_string(),
                xy_um_per_px: Some(xy),
                refusal_reason: Some("missing_z_spacing"),
            })
        }
        None => {
            if let Some(u) = cli_um_per_px {
                Ok(Resolved3dCalibration {
                    calibrated: false,
                    voxel_um: None,
                    calibration_source: "uncalibrated_missing_z".to_string(),
                    xy_um_per_px: Some([u, u]),
                    refusal_reason: Some("missing_z_spacing"),
                })
            } else {
                Ok(Resolved3dCalibration {
                    calibrated: false,
                    voxel_um: None,
                    calibration_source: "uncalibrated".to_string(),
                    xy_um_per_px: None,
                    refusal_reason: Some("uncalibrated_image"),
                })
            }
        }
    }
}

/// Resolve lateral 2D pixel calibration in `um/px`:
/// CLI `--um-per-px` > explicit `--params` key (returns `None` so `--params` stands) > embedded image calibration.
fn resolve_2d_um_override(
    cli_um_per_px: Option<f64>,
    params_val: Option<&serde_json::Value>,
    params_keys: &[&str],
    cal: &pixelogy_codecs::types::PhysicalCalibration,
) -> Option<f64> {
    if let Some(u) = cli_um_per_px {
        return Some(u);
    }
    if json_has_any_key(params_val, params_keys) {
        return None;
    }
    valid_physical_calibration_um(cal).map(|(dx, _, _)| dx)
}

fn f64_slice_sha256(vals: &[f64]) -> String {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    hash_bytes_sha256(&bytes)
}

fn f32_slice_sha256(vals: &[f32]) -> String {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    hash_bytes_sha256(&bytes)
}

fn u32_slice_sha256(vals: &[u32]) -> String {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    hash_bytes_sha256(&bytes)
}

fn extract_plane0_f64(img: &DecodedImage) -> Result<(usize, usize, Vec<f64>), CliError> {
    let p0 = img
        .planes
        .first()
        .ok_or_else(|| CliError::FormatOrIo("Decoded image has zero planes".to_string()))?;
    let w = p0.width as usize;
    let h = p0.height as usize;
    let gray = plane_to_grayscale_f64(&p0.pixels, w, h, p0.samples_per_pixel);
    Ok((w, h, gray))
}

fn extract_plane0_f32(img: &DecodedImage) -> Result<(usize, usize, Vec<f32>), CliError> {
    let (w, h, g) = extract_plane0_f64(img)?;
    Ok((w, h, g.into_iter().map(|v| v as f32).collect()))
}

fn extract_z_volume_f64_direct(
    img: &DecodedImage,
    channel: usize,
    t: usize,
) -> Result<(usize, usize, usize, Vec<f64>), CliError> {
    let mut slices: Vec<&ImagePlane> = img
        .planes
        .iter()
        .filter(|p| p.c == channel && p.t == t)
        .collect();
    if slices.is_empty() {
        slices = img.planes.iter().filter(|p| p.t == 0).collect();
    }
    if slices.is_empty() {
        return Err(CliError::FormatOrIo(
            "Decoded image has zero planes for 3D volume extraction".to_string(),
        ));
    }
    slices.sort_by_key(|p| p.z);
    let w = slices[0].width as usize;
    let h = slices[0].height as usize;
    let d = slices.len();
    let total = w
        .checked_mul(h)
        .and_then(|xy| xy.checked_mul(d))
        .ok_or_else(|| {
            CliError::FormatOrIo(format!(
                "3D volume dimensions {w}x{h}x{d} overflow addressable buffer size"
            ))
        })?;
    let mut vol = Vec::with_capacity(total);
    for pl in slices {
        if pl.width as usize != w || pl.height as usize != h {
            return Err(CliError::UsageOrSchema(format!(
                "Mismatched slice dimensions in 3D stack: expected {w}x{h}, got {}x{}",
                pl.width, pl.height
            )));
        }
        if pl.samples_per_pixel <= 1 {
            match &pl.pixels {
                PixelBuffer::U8(v) => vol.extend(v.iter().map(|&x| f64::from(x))),
                PixelBuffer::U16(v) => vol.extend(v.iter().map(|&x| f64::from(x))),
                PixelBuffer::I16(v) => vol.extend(v.iter().map(|&x| f64::from(x))),
                PixelBuffer::F32(v) => vol.extend(v.iter().map(|&x| f64::from(x))),
            }
        } else {
            vol.extend(plane_to_grayscale_f64(
                &pl.pixels,
                w,
                h,
                pl.samples_per_pixel,
            ));
        }
    }
    Ok((w, h, d, vol))
}

fn extract_z_volume_f64(
    img: &DecodedImage,
    channel: usize,
    t: usize,
) -> Result<(usize, usize, usize, Vec<f64>), CliError> {
    let mut slices: Vec<&ImagePlane> = img
        .planes
        .iter()
        .filter(|p| p.c == channel && p.t == t)
        .collect();
    if slices.is_empty() {
        slices = img.planes.iter().filter(|p| p.t == 0).collect();
    }
    if slices.is_empty() {
        return Err(CliError::FormatOrIo(
            "Decoded image has zero planes for 3D volume extraction".to_string(),
        ));
    }
    slices.sort_by_key(|p| p.z);
    let w = slices[0].width as usize;
    let h = slices[0].height as usize;
    let d = slices.len();
    let total = w
        .checked_mul(h)
        .and_then(|xy| xy.checked_mul(d))
        .ok_or_else(|| {
            CliError::FormatOrIo(format!(
                "3D volume dimensions {w}x{h}x{d} overflow addressable buffer size"
            ))
        })?;
    let mut vol = Vec::with_capacity(total);
    for pl in slices {
        if pl.width as usize != w || pl.height as usize != h {
            return Err(CliError::UsageOrSchema(format!(
                "Mismatched slice dimensions in 3D stack: expected {w}x{h}, got {}x{}",
                pl.width, pl.height
            )));
        }
        vol.extend(plane_to_grayscale_f64(
            &pl.pixels,
            w,
            h,
            pl.samples_per_pixel,
        ));
    }
    Ok((w, h, d, vol))
}

fn extract_t_stack_f32(
    img: &DecodedImage,
    channel: usize,
    z: usize,
) -> Result<(usize, usize, usize, Vec<f32>), CliError> {
    let mut frames: Vec<&ImagePlane> = img
        .planes
        .iter()
        .filter(|p| p.c == channel && p.z == z)
        .collect();
    if frames.len() <= 1 && img.size_z > 1 && img.size_t <= 1 {
        // Fallback: multi-page TIFF stacks may store frames along Z when OME metadata is absent.
        frames = img.planes.iter().filter(|p| p.c == channel).collect();
        frames.sort_by_key(|p| (p.t, p.z));
    } else {
        frames.sort_by_key(|p| p.t);
    }
    if frames.is_empty() {
        return Err(CliError::FormatOrIo(
            "Decoded image has zero frames".to_string(),
        ));
    }
    let w = frames[0].width as usize;
    let h = frames[0].height as usize;
    let n = frames.len();
    let total = w
        .checked_mul(h)
        .and_then(|xy| xy.checked_mul(n))
        .ok_or_else(|| {
            CliError::FormatOrIo(format!(
                "Time-series stack dimensions {n}x{w}x{h} overflow addressable buffer size"
            ))
        })?;
    let mut out = Vec::with_capacity(total);
    for pl in frames {
        if pl.width as usize != w || pl.height as usize != h {
            return Err(CliError::UsageOrSchema(format!(
                "Mismatched frame dimensions: expected {w}x{h}, got {}x{}",
                pl.width, pl.height
            )));
        }
        for v in plane_to_grayscale_f64(&pl.pixels, w, h, pl.samples_per_pixel) {
            out.push(v as f32);
        }
    }
    Ok((n, w, h, out))
}

struct RgbF32Planes {
    width: usize,
    height: usize,
    r: Vec<f32>,
    g: Vec<f32>,
    b: Vec<f32>,
}

fn extract_rgb_f32(img: &DecodedImage) -> Result<RgbF32Planes, CliError> {
    let p0 = img
        .planes
        .first()
        .ok_or_else(|| CliError::FormatOrIo("Decoded image has zero planes".to_string()))?;
    let w = p0.width as usize;
    let h = p0.height as usize;
    if p0.samples_per_pixel >= 3 {
        let spp = usize::from(p0.samples_per_pixel);
        let flat = pixel_buffer_to_f64(&p0.pixels);
        let mut r = Vec::with_capacity(w * h);
        let mut g = Vec::with_capacity(w * h);
        let mut b = Vec::with_capacity(w * h);
        for px in flat.chunks_exact(spp) {
            r.push(px[0] as f32);
            g.push(px[1] as f32);
            b.push(px[2] as f32);
        }
        return Ok(RgbF32Planes {
            width: w,
            height: h,
            r,
            g,
            b,
        });
    }
    let chs = extract_channel_planes_at(img, 0, 0);
    if chs.len() < 3 {
        return Err(CliError::UsageOrSchema(format!(
            "RGB assay requires a 3-channel RGB image (found {} channel(s))",
            chs.len()
        )));
    }
    let (_, wr, hr, ref rv) = chs[0];
    let (_, wg, hg, ref gv) = chs[1];
    let (_, wb, hb, ref bv) = chs[2];
    if wr != wg || wg != wb || hr != hg || hg != hb {
        return Err(CliError::UsageOrSchema(
            "RGB channels have mismatched dimensions".to_string(),
        ));
    }
    Ok(RgbF32Planes {
        width: wr,
        height: hr,
        r: rv.iter().map(|&v| v as f32).collect(),
        g: gv.iter().map(|&v| v as f32).collect(),
        b: bv.iter().map(|&v| v as f32).collect(),
    })
}

fn load_input_image(
    input: &str,
) -> Result<
    (
        DecodedImage,
        Vec<DecodedImage>,
        RawProvenance,
        Option<serde_json::Value>,
    ),
    CliError,
> {
    let loaded = load_raw_input_image(input)?;
    check_wsi_downsample_guard(&loaded.0, "V2 quantitative analysis")?;
    Ok(loaded)
}

fn extract_integer_mask_u32_from_image(
    img: &DecodedImage,
    expected_len: usize,
) -> Result<Vec<u32>, CliError> {
    let p0 = img
        .planes
        .first()
        .ok_or_else(|| CliError::FormatOrIo("Mask image has zero planes".to_string()))?;
    let w = p0.width as usize;
    let h = p0.height as usize;
    let actual_len = w.checked_mul(h).ok_or_else(|| {
        CliError::FormatOrIo(format!("Mask dimensions {w}x{h} overflow buffer size"))
    })?;
    if actual_len != expected_len {
        return Err(CliError::UsageOrSchema(format!(
            "Label mask dimensions {w}x{h} ({actual_len}) do not match expected {expected_len}"
        )));
    }
    let spp = usize::from(p0.samples_per_pixel).max(1);
    if spp == 1 {
        // Check planar 3-channel RGB color images (e.g. non-grayscale overlay saved as planar RGB)
        if img.size_c >= 3 && img.size_z == 1 && img.size_t == 1 && img.planes.len() >= 3 {
            let chs = extract_channel_planes_at(img, 0, 0);
            if chs.len() >= 3 {
                let (_, _, _, ref r) = chs[0];
                let (_, _, _, ref g) = chs[1];
                let (_, _, _, ref b) = chs[2];
                let is_gray = r.len() == g.len()
                    && g.len() == b.len()
                    && r.iter()
                        .zip(g.iter())
                        .zip(b.iter())
                        .all(|((&rv, &gv), &bv)| (rv - gv).abs() < 1e-6 && (gv - bv).abs() < 1e-6);
                if !is_gray {
                    return Err(CliError::UsageOrSchema(
                        "RGB_MASK_REFUSED: '--mask' received a multi-channel color RGB image (such as a visual *_overlay.png) rather than an integer label mask. Passing a color overlay corrupts instance label IDs. Pass '<prefix>_labels.u32' from 'quantify --mask-out-prefix', a single-channel integer TIFF/PNG label mask, or a JSON u32[] mask instead."
                            .to_string(),
                    ));
                }
            }
        }
        return Ok(match &p0.pixels {
            PixelBuffer::U8(v) => v.iter().map(|&x| u32::from(x)).collect(),
            PixelBuffer::U16(v) => v.iter().map(|&x| u32::from(x)).collect(),
            PixelBuffer::I16(v) => v
                .iter()
                .map(|&x| if x > 0 { x as u32 } else { 0 })
                .collect(),
            PixelBuffer::F32(v) => v
                .iter()
                .map(|&x| {
                    if x.is_finite() && x > 0.0 {
                        x.round() as u32
                    } else {
                        0
                    }
                })
                .collect(),
        });
    }
    if spp == 2 {
        // Grayscale + Alpha: take channel 0 integer value directly, ignoring alpha
        let flat = pixel_buffer_to_f64(&p0.pixels);
        return Ok(flat
            .chunks_exact(2)
            .map(|px| {
                if px[0].is_finite() && px[0] > 0.0 {
                    px[0].round() as u32
                } else {
                    0
                }
            })
            .collect());
    }
    // Multi-sample RGB / RGBA: accept ONLY exact grayscale-encoded masks (R == G == B) and
    // refuse colored RGB visual overlays (e.g., *_overlay.png) that would scramble label IDs!
    let flat = pixel_buffer_to_f64(&p0.pixels);
    let mut out = Vec::with_capacity(actual_len);
    for px in flat.chunks_exact(spp) {
        let r = px[0];
        let g = px[1];
        let b = px[2];
        if (r - g).abs() > 1e-6 || (g - b).abs() > 1e-6 {
            return Err(CliError::UsageOrSchema(
                "RGB_MASK_REFUSED: '--mask' received a color RGB image (such as a visual *_overlay.png) rather than an integer label mask. Passing a color overlay corrupts instance label IDs via luminance collapse. Pass '<prefix>_labels.u32' from 'quantify --mask-out-prefix', a single-channel integer TIFF/PNG label mask, or a JSON u32[] mask instead."
                    .to_string(),
            ));
        }
        out.push(if r.is_finite() && r > 0.0 {
            r.round() as u32
        } else {
            0
        });
    }
    Ok(out)
}

fn load_u8_mask(raw: &str, expected_len: usize) -> Result<Vec<u8>, CliError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') || trimmed.starts_with('@') || trimmed.ends_with(".json") {
        let txt = read_text_arg(trimmed)?;
        let arr: Vec<u8> = serde_json::from_str(&txt)?;
        if arr.len() != expected_len {
            return Err(CliError::UsageOrSchema(format!(
                "Mask length {} does not match expected {expected_len}",
                arr.len()
            )));
        }
        return Ok(arr);
    }
    let (img, _, _, _) = load_input_image(trimmed)?;
    let ids = extract_integer_mask_u32_from_image(&img, expected_len)?;
    Ok(ids.into_iter().map(|v| v.min(255) as u8).collect())
}

fn load_u32_mask(raw: &str, expected_len: usize) -> Result<Vec<u32>, CliError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') || trimmed.starts_with('@') || trimmed.ends_with(".json") {
        let txt = read_text_arg(trimmed)?;
        let arr: Vec<u32> = serde_json::from_str(&txt)?;
        if arr.len() != expected_len {
            return Err(CliError::UsageOrSchema(format!(
                "Label mask length {} does not match expected {expected_len}",
                arr.len()
            )));
        }
        return Ok(arr);
    }
    let path = Path::new(trimmed);
    if trimmed.to_ascii_lowercase().ends_with(".u32") {
        if !path.is_file() {
            return Err(CliError::FormatOrIo(format!(
                "FILE_NOT_FOUND: Raw uint32 label mask '{trimmed}' does not exist"
            )));
        }
        let bytes = fs::read(path).map_err(|e| {
            CliError::FormatOrIo(format!(
                "Failed to read uint32 label mask '{}': {e}",
                path.display()
            ))
        })?;
        let expected_bytes = expected_len.checked_mul(4).ok_or_else(|| {
            CliError::FormatOrIo("Expected label mask byte size overflow".to_string())
        })?;
        if bytes.len() != expected_bytes {
            return Err(CliError::UsageOrSchema(format!(
                "Raw uint32 label mask '{}' has {} bytes ({} u32 entries), expected {} bytes ({expected_len} pixels)",
                path.display(),
                bytes.len(),
                bytes.len() / 4,
                expected_bytes
            )));
        }
        return Ok(bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect());
    }
    let (img, _, _, _) = load_input_image(trimmed)?;
    extract_integer_mask_u32_from_image(&img, expected_len)
}

fn load_bool_mask_3d(raw: &str, expected_len: usize) -> Result<Vec<bool>, CliError> {
    let trimmed = raw.trim();
    if trimmed.starts_with('[') || trimmed.starts_with('@') || trimmed.ends_with(".json") {
        let txt = read_text_arg(trimmed)?;
        let vals: Vec<serde_json::Value> = serde_json::from_str(&txt)?;
        if vals.len() != expected_len {
            return Err(CliError::UsageOrSchema(format!(
                "3D mask length {} does not match expected {expected_len}",
                vals.len()
            )));
        }
        return Ok(vals
            .into_iter()
            .map(|v| match v {
                serde_json::Value::Bool(b) => b,
                serde_json::Value::Number(n) => n.as_f64().unwrap_or(0.0) > 0.0,
                _ => false,
            })
            .collect());
    }
    let (img, _, _, _) = load_input_image(trimmed)?;
    let (_, _, _, vol) = extract_z_volume_f64(&img, 0, 0)?;
    if vol.len() != expected_len {
        return Err(CliError::UsageOrSchema(format!(
            "3D mask voxel count {} does not match expected {expected_len}",
            vol.len()
        )));
    }
    Ok(vol.into_iter().map(|v| v > 0.0).collect())
}

fn is_candidate_image_file(path: &Path) -> bool {
    let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
        return false;
    };
    if name.starts_with('.') {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    for ext in [
        ".tif", ".tiff", ".btf", ".tf8", ".tf2", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".czi",
        ".nd2", ".lif", ".scn", ".lsm", ".oir", ".vsi", ".oib", ".gel", ".qptiff", ".svs", ".ndpi",
        ".mrxs", ".dcm", ".dicom", ".nii", ".nii.gz", ".avi",
    ] {
        if lower.ends_with(ext) {
            return true;
        }
    }
    false
}

const MAX_SCAN_DIR_DEPTH: usize = 64;

fn collect_directory_images(
    dir: &Path,
    out: &mut Vec<PathBuf>,
    file_errors: &mut Vec<ScanFileError>,
) -> Result<(), CliError> {
    let mut visited_dirs: HashSet<PathBuf> = HashSet::new();
    if let Ok(canon) = fs::canonicalize(dir) {
        visited_dirs.insert(canon);
    }
    collect_directory_images_bounded(dir, out, file_errors, &mut visited_dirs, 0)
}

fn collect_directory_images_bounded(
    dir: &Path,
    out: &mut Vec<PathBuf>,
    file_errors: &mut Vec<ScanFileError>,
    visited_dirs: &mut HashSet<PathBuf>,
    depth: usize,
) -> Result<(), CliError> {
    if depth > MAX_SCAN_DIR_DEPTH {
        return Err(CliError::FormatOrIo(format!(
            "Directory nesting exceeded maximum depth ({MAX_SCAN_DIR_DEPTH}) at '{}'",
            dir.display()
        )));
    }
    let mut entries: Vec<PathBuf> = fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|de| de.path()))
        .collect();
    entries.sort();

    for entry in entries {
        let name = entry
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        if name.starts_with('.') {
            continue;
        }
        // Follow symlinks via `fs::metadata` so Nextflow/Snakemake staged input files work cleanly,
        // while preventing directory symlink loops via canonicalized `visited_dirs`.
        let target_meta = match fs::metadata(&entry) {
            Ok(m) => m,
            Err(e) => {
                if is_candidate_image_file(&entry) {
                    file_errors.push(ScanFileError {
                        path: entry.to_string_lossy().to_string(),
                        error: format!("Unreadable/broken image entry: {e}"),
                    });
                }
                continue;
            }
        };
        if target_meta.is_dir() {
            // Treat `.zarr` directories (including symlinked Nextflow stores) as single image stores
            if name.to_ascii_lowercase().ends_with(".zarr") {
                out.push(entry);
            } else {
                let Ok(canon) = fs::canonicalize(&entry) else {
                    continue;
                };
                if visited_dirs.insert(canon) {
                    collect_directory_images_bounded(
                        &entry,
                        out,
                        file_errors,
                        visited_dirs,
                        depth + 1,
                    )?;
                }
            }
        } else if target_meta.is_file() && is_candidate_image_file(&entry) {
            out.push(entry);
        }
    }
    Ok(())
}

/// Lexically absolutize and clean `.` / `..` components without dereferencing symlinks
/// (preserving Nextflow/Snakemake staged folder hierarchy for common-ancestor derivation).
fn lexical_absolute_path(path: &Path) -> PathBuf {
    let joined = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let mut normalized = PathBuf::new();
    for comp in joined.components() {
        match comp {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn common_directory_ancestor(file_paths: &[PathBuf]) -> Option<PathBuf> {
    let parents: Vec<PathBuf> = file_paths
        .iter()
        .filter_map(|p| p.parent().map(Path::to_path_buf))
        .collect();
    if parents.is_empty() {
        return None;
    }
    let mut common_comps: Vec<Component<'_>> = parents[0].components().collect();
    for parent in &parents[1..] {
        let comps: Vec<Component<'_>> = parent.components().collect();
        let mut match_len = 0;
        while match_len < common_comps.len()
            && match_len < comps.len()
            && common_comps[match_len] == comps[match_len]
        {
            match_len += 1;
        }
        common_comps.truncate(match_len);
    }
    let mut ancestor = PathBuf::new();
    for comp in common_comps {
        ancestor.push(comp.as_os_str());
    }
    if ancestor.as_os_str().is_empty() {
        return None;
    }
    // If any file resides directly in `ancestor`, step up one directory so every panel
    // retains its immediate folder name in `folder_group` / `panel_id`.
    if parents.iter().any(|p| p == &ancestor) {
        if let Some(up) = ancestor.parent() {
            if !up.as_os_str().is_empty() {
                ancestor = up.to_path_buf();
            }
        }
    }
    Some(ancestor)
}

// ---------------------------------------------------------------------------
// 1. `scan-manuscript`
// ---------------------------------------------------------------------------

pub struct ScanManuscriptArgs {
    pub inputs: Vec<String>,
    pub allow_flagged: bool,
    pub params: Option<String>,
    pub min_ncc: Option<f64>,
    pub no_splice: bool,
    pub no_intra_panel: bool,
}

pub fn run_scan_manuscript_command(
    args: ScanManuscriptArgs,
) -> Result<(ScanManuscriptOutput, i32), CliError> {
    if args.inputs.is_empty() {
        return Err(CliError::UsageOrSchema(
            "scan-manuscript requires at least one image file, directory, or fixture ID"
                .to_string(),
        ));
    }

    let mut scan_params: ManuscriptScanParams = parse_json_arg_or_default(args.params.as_deref())?;
    if let Some(min_ncc) = args.min_ncc {
        scan_params.min_ncc = min_ncc;
    }
    if args.no_splice {
        scan_params.detect_splice_seams = false;
    }
    if args.no_intra_panel {
        scan_params.detect_intra_panel = false;
    }

    let known_fixtures: Vec<String> = list_fixtures().into_iter().map(|f| f.id).collect();
    let mut panels: Vec<ManuscriptPanelInput> = Vec::new();
    let mut resolved_inputs: Vec<String> = Vec::new();
    let mut file_errors: Vec<ScanFileError> = Vec::new();

    struct DiscoveredFile {
        display_path: String,
        raw_path: PathBuf,
        norm_path: PathBuf,
        from_directory: bool,
    }
    let mut discovered_files: Vec<DiscoveredFile> = Vec::new();

    for raw in &args.inputs {
        let fixture_candidate = raw.strip_prefix("fixture:").unwrap_or(raw);
        if known_fixtures.iter().any(|id| id == fixture_candidate) {
            let (img, _, _, _) = load_raw_input_image(raw)?;
            let (w, h, gray) = extract_plane0_f64(&img)?;
            let mut panel = ManuscriptPanelInput::new(fixture_candidate.to_string(), w, h, gray);
            panel.folder_group = Some("fixtures".to_string());
            panels.push(panel);
            resolved_inputs.push(raw.clone());
            continue;
        }

        let path = Path::new(raw);
        if !path.exists() {
            return Err(CliError::FormatOrIo(format!(
                "Manuscript scan input path '{raw}' does not exist"
            )));
        }

        if path.is_dir() && !raw.to_ascii_lowercase().ends_with(".zarr") {
            let mut files = Vec::new();
            collect_directory_images(path, &mut files, &mut file_errors)?;
            for file_path in files {
                let norm_path = lexical_absolute_path(&file_path);
                let display_path = file_path.to_string_lossy().to_string();
                discovered_files.push(DiscoveredFile {
                    display_path,
                    raw_path: file_path,
                    norm_path,
                    from_directory: true,
                });
            }
        } else {
            let norm_path = lexical_absolute_path(path);
            discovered_files.push(DiscoveredFile {
                display_path: raw.clone(),
                raw_path: path.to_path_buf(),
                norm_path,
                from_directory: false,
            });
        }
    }

    let norm_paths: Vec<PathBuf> = discovered_files
        .iter()
        .map(|d| d.norm_path.clone())
        .collect();
    let ancestor = common_directory_ancestor(&norm_paths);
    let mut used_panel_ids: HashSet<String> = panels.iter().map(|p| p.panel_id.clone()).collect();

    for item in discovered_files {
        let decoded = pixelogy_codecs::decode_path(&item.raw_path)
            .map_err(CliError::from)
            .and_then(|img| extract_plane0_f64(&img));
        let (w, h, gray) = match decoded {
            Ok(v) => v,
            Err(e) if item.from_directory => {
                // Resilient directory scanning: record per-file decode errors without aborting the folder.
                file_errors.push(ScanFileError {
                    path: item.display_path,
                    error: e.to_string(),
                });
                continue;
            }
            Err(e) => return Err(e),
        };

        let rel_path = ancestor
            .as_ref()
            .and_then(|anc| item.norm_path.strip_prefix(anc).ok())
            .unwrap_or(&item.norm_path);
        let rel_str = rel_path.to_string_lossy().replace('\\', "/");
        let folder_group = rel_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(|p| p.to_string_lossy().replace('\\', "/"));

        let mut panel_id = rel_str;
        if !used_panel_ids.insert(panel_id.clone()) {
            let mut suffix = 2usize;
            while !used_panel_ids.insert(format!("{panel_id}#{suffix}")) {
                suffix += 1;
            }
            panel_id = format!("{panel_id}#{suffix}");
        }

        let mut panel = ManuscriptPanelInput::new(panel_id, w, h, gray);
        panel.folder_group = folder_group;
        panels.push(panel);
        resolved_inputs.push(item.display_path);
    }

    if panels.is_empty() {
        let detail = if file_errors.is_empty() {
            String::new()
        } else {
            format!(" ({} file(s) failed to decode)", file_errors.len())
        };
        return Err(CliError::FormatOrIo(format!(
            "No supported image panels found in the supplied manuscript scan inputs{detail}"
        )));
    }

    let report = scan_manuscript_panels(&panels, &scan_params)?;
    let blocked = !report.summary.clean
        || report.summary.total_matches > 0
        || report.summary.total_splice_seams > 0;
    let exit_code = if blocked && !args.allow_flagged {
        EXIT_INTEGRITY_BLOCKER
    } else {
        EXIT_OK
    };

    let output = ScanManuscriptOutput {
        inputs: resolved_inputs,
        panel_count: panels.len(),
        allow_flagged: args.allow_flagged,
        integrity_blocked: blocked,
        integrity_blocked_overridden: blocked && args.allow_flagged,
        exit_code,
        file_errors,
        report,
    };
    Ok((output, exit_code))
}

// ---------------------------------------------------------------------------
// 2. `v2 <assay>`
// ---------------------------------------------------------------------------

#[derive(Debug, Deserialize)]
struct FrapTracesInput {
    time_s: Vec<f64>,
    bleach: Vec<f64>,
    #[serde(default)]
    reference: Option<Vec<f64>>,
    #[serde(default)]
    background: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct FlimDecayInput {
    time_ns: Vec<f64>,
    counts: Vec<f64>,
}

#[derive(Debug, Deserialize)]
struct FlimPhasorDataInput {
    decay_stack: Vec<f64>,
    time_bins: usize,
    width: usize,
    height: usize,
    #[serde(default)]
    reference_decay: Option<Vec<f64>>,
}

#[derive(Debug, Deserialize)]
struct OnnxTensorInput {
    shape: [usize; 4],
    data: Vec<f32>,
}

pub fn run_v2_command(cmd: V2AssayCommand) -> Result<V2CommandOutput, CliError> {
    run_v2_command_with_options(cmd, &V2RuntimeOptions::default())
}

pub fn run_v2_command_with_options(
    cmd: V2AssayCommand,
    runtime: &V2RuntimeOptions,
) -> Result<V2CommandOutput, CliError> {
    let cli_um_per_px = match runtime.um_per_px {
        Some(um) => Some(validate_um_per_px(um)?),
        None => None,
    };

    match cmd {
        V2AssayCommand::Deconv {
            input,
            psf_sigma,
            psf_sigma_z,
            iterations,
            tv_lambda,
            psf,
            voxel_size_um,
            params,
            out,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let cli_vox = parse_voxel_size_um_arg(voxel_size_um.as_deref())?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let (w, h, d, vol) = extract_z_volume_f64(&img, 0, 0)?;
            let mut deconv_params: DeconvParams = parse_json_arg_or_default(params.as_deref())?;
            if let Some(iters) = iterations {
                deconv_params.iterations = iters;
            }
            if let Some(lam) = tv_lambda {
                deconv_params.tv_lambda = lam;
            }
            let (is_calibrated, eff_vox_json, cal_source) = if d > 1 {
                let resolved = resolve_3d_voxel_um(
                    cli_vox,
                    cli_um_per_px,
                    params_val.as_ref(),
                    "voxel_size_um",
                    1.0,
                    &img.calibration,
                )?;
                if let Some(v) = resolved.voxel_um {
                    deconv_params.voxel_size_um = v;
                }
                (
                    resolved.calibrated,
                    resolved
                        .voxel_um
                        .map(|v| serde_json::json!(v))
                        .unwrap_or(serde_json::Value::Null),
                    resolved.calibration_source,
                )
            } else if let Some(v) = cli_vox {
                deconv_params.voxel_size_um = v;
                (true, serde_json::json!(v), "cli_voxel_size_um".to_string())
            } else if let Some(v) =
                extract_voxel_triple_from_json(params_val.as_ref(), "voxel_size_um", 1.0)?
            {
                deconv_params.voxel_size_um = v;
                (true, serde_json::json!(v), "params".to_string())
            } else if let Some(u) = cli_um_per_px {
                deconv_params.voxel_size_um = [u, u, 1.0];
                (
                    true,
                    serde_json::json!([u, u, 1.0]),
                    "cli_override".to_string(),
                )
            } else if let Some((dx, dy_opt, _)) = valid_physical_calibration_um(&img.calibration) {
                let dy = dy_opt.unwrap_or(dx);
                deconv_params.voxel_size_um = [dx, dy, 1.0];
                let src = if img.calibration.source.trim().is_empty() {
                    "embedded_metadata".to_string()
                } else {
                    img.calibration.source.clone()
                };
                (true, serde_json::json!([dx, dy, 1.0]), src)
            } else {
                (false, serde_json::Value::Null, "uncalibrated".to_string())
            };
            let psf_spec: PsfSpec = match parse_json_arg::<PsfSpec>(psf.as_deref())? {
                Some(spec) => spec,
                None => {
                    let ks = ((psf_sigma * 6.0).ceil() as usize | 1).clamp(5, 31);
                    if d > 1 {
                        let kz = ((psf_sigma_z * 6.0).ceil() as usize | 1).clamp(3, d | 1);
                        PsfSpec::Gaussian3d {
                            size_x: ks,
                            size_y: ks,
                            size_z: kz,
                            sigma_x: psf_sigma,
                            sigma_y: psf_sigma,
                            sigma_z: psf_sigma_z,
                        }
                    } else {
                        PsfSpec::Gaussian2d {
                            size_x: ks,
                            size_y: ks,
                            sigma_x: psf_sigma,
                            sigma_y: psf_sigma,
                        }
                    }
                }
            };
            let res = deconvolve_with_psf_spec(&vol, w, h, d, &psf_spec, &deconv_params)?;
            let restored_sha256 = f64_slice_sha256(&res.restored);
            let mut written_out = None;
            let mut written_pages = 0usize;
            if let Some(out_path) = out {
                if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                let plane_len = w.saturating_mul(h);
                let tiff_bytes = if d <= 1 {
                    let plane_f32: Vec<f32> = res
                        .restored
                        .iter()
                        .take(plane_len)
                        .map(|&v| v as f32)
                        .collect();
                    written_pages = 1;
                    encode_tiff_f32(w as u32, h as u32, 1, &plane_f32, Some("pixelogy_deconv"))?
                } else {
                    let mut pages = Vec::with_capacity(d);
                    for z in 0..d {
                        let start = z.saturating_mul(plane_len);
                        let end = start.saturating_add(plane_len).min(res.restored.len());
                        let mut raw = Vec::with_capacity(plane_len.saturating_mul(4));
                        for &v in &res.restored[start..end] {
                            raw.extend_from_slice(&(v as f32).to_le_bytes());
                        }
                        pages.push(TiffWritePage {
                            width: w as u32,
                            height: h as u32,
                            bits_per_sample: 32,
                            samples_per_pixel: 1,
                            sample_format: 3, // IEEE float
                            photometric: 1,   // MinIsBlack
                            compression: COMPRESSION_NONE,
                            predictor: 1,
                            description: Some(format!("pixelogy_deconv z={z}/{d}")),
                            raw_strip_data: raw,
                            tile_size: None,
                            tiles: None,
                            extra_tags: BTreeMap::new(),
                            sub_ifds: Vec::new(),
                        });
                    }
                    let bigtiff = (d as u64)
                        .saturating_mul(plane_len as u64)
                        .saturating_mul(4)
                        > 3_500_000_000;
                    written_pages = pages.len();
                    encode_tiff_pages(&pages, bigtiff)?
                };
                fs::write(&out_path, tiff_bytes)?;
                written_out = Some(out_path.to_string_lossy().to_string());
            }
            Ok(V2CommandOutput {
                assay: "deconv".to_string(),
                sub_assay: Some(if d > 1 { "3d" } else { "2d" }.to_string()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::json!({
                    "width": res.width,
                    "height": res.height,
                    "depth": res.depth,
                    "calibrated": is_calibrated,
                    "voxel_size_um": eff_vox_json,
                    "calibration_source": cal_source,
                    "iterations_run": res.iterations_run,
                    "flux_input": res.flux_input,
                    "flux_output": res.flux_output,
                    "output_pages": written_pages,
                    "flux_relative_error": res.flux_relative_error,
                    "initial_peak": res.initial_peak,
                    "final_peak": res.final_peak,
                    "sharpening_ratio": res.sharpening_ratio,
                    "history": res.history,
                    "restored_sha256": restored_sha256,
                    "written_tiff_path": written_out,
                }),
            })
        }

        V2AssayCommand::Objects3d {
            input,
            voxel_size_um,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let cli_vox = parse_voxel_size_um_arg(voxel_size_um.as_deref())?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let resolved = resolve_3d_voxel_um(
                cli_vox,
                cli_um_per_px,
                params_val.as_ref(),
                "voxel_size_um",
                1.0,
                &img.calibration,
            )?;
            let (w, h, d, vol) = extract_z_volume_f64_direct(&img, 0, 0)?;
            drop(img);
            let mut p: Objects3dParams = parse_json_arg_or_default(params.as_deref())?;
            if let Some(vox) = resolved.voxel_um {
                p.voxel_size_um = vox;
            } else if let Some([dx_um, _]) = resolved.xy_um_per_px {
                if dx_um.is_finite() && dx_um > 0.0 && (d as f64) * dx_um >= 3.0 * p.h_maxima_h_um {
                    // Preserve physical lateral scale for internal H-maxima / EDT / min-volume
                    // defaults on deep 3D stacks lacking embedded Z spacing, while still keeping
                    // `resolved.calibrated = false` and nullifying all physical output fields.
                    p.voxel_size_um = [dx_um, dx_um, dx_um];
                } else {
                    p.voxel_size_um = [1.0, 1.0, 1.0];
                }
            } else {
                // Keep pure isotropic voxel units when 3D calibration (or Z spacing) is missing;
                // never fabricate dz = dx.
                p.voxel_size_um = [1.0, 1.0, 1.0];
            }
            let res = segment_and_measure_3d(&vol, w, h, d, &p)?;
            drop(vol);
            let labels_sha256 = hash_u32_labels_sha256(&res.labels);
            let mut objects_json = serde_json::to_value(&res.objects)?;
            if !resolved.calibrated {
                nullify_uncalibrated_physical_fields(&mut objects_json);
            }
            let physical_metrics = if resolved.calibrated {
                serde_json::json!({
                    "status": "measured",
                    "voxel_size_um": res.voxel_size_um,
                    "calibration_source": resolved.calibration_source,
                })
            } else {
                serde_json::json!({
                    "status": "refused",
                    "reason": resolved.refusal_reason.unwrap_or("uncalibrated_image"),
                    "xy_um_per_px": resolved.xy_um_per_px,
                    "z_spacing_um": null,
                })
            };
            Ok(V2CommandOutput {
                assay: "objects3d".to_string(),
                sub_assay: None,
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::json!({
                    "width": res.width,
                    "height": res.height,
                    "depth": res.depth,
                    "calibrated": resolved.calibrated,
                    "calibration_source": resolved.calibration_source,
                    "voxel_size_um": if resolved.calibrated { serde_json::to_value(res.voxel_size_um)? } else { serde_json::Value::Null },
                    "physical_metrics": physical_metrics,
                    "threshold_used": res.threshold_used,
                    "object_count": res.object_count,
                    "objects": objects_json,
                    "labels_sha256": labels_sha256,
                }),
            })
        }

        V2AssayCommand::Vesselness {
            input,
            use_3d,
            voxel_size_um,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let cli_vox = parse_voxel_size_um_arg(voxel_size_um.as_deref())?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let mut p: FrangiParams = parse_json_arg_or_default(params.as_deref())?;
            let run_3d = use_3d && img.size_z > 1;
            let (is_calibrated, eff_vox_json, cal_source) = if run_3d {
                let resolved = resolve_3d_voxel_um(
                    cli_vox,
                    cli_um_per_px,
                    params_val.as_ref(),
                    "voxel_size_um",
                    1.0,
                    &img.calibration,
                )?;
                if let Some(v) = resolved.voxel_um {
                    p.voxel_size_um = v;
                }
                (
                    resolved.calibrated,
                    resolved
                        .voxel_um
                        .map(|v| serde_json::json!(v))
                        .unwrap_or(serde_json::Value::Null),
                    resolved.calibration_source,
                )
            } else if let Some(v) = cli_vox {
                p.voxel_size_um = v;
                (true, serde_json::json!(v), "cli_voxel_size_um".to_string())
            } else if let Some(v) =
                extract_voxel_triple_from_json(params_val.as_ref(), "voxel_size_um", 1.0)?
            {
                p.voxel_size_um = v;
                (true, serde_json::json!(v), "params".to_string())
            } else if let Some(u) = cli_um_per_px {
                p.voxel_size_um = [u, u, 1.0];
                (
                    true,
                    serde_json::json!([u, u, 1.0]),
                    "cli_override".to_string(),
                )
            } else if let Some((dx, dy_opt, _)) = valid_physical_calibration_um(&img.calibration) {
                let dy = dy_opt.unwrap_or(dx);
                p.voxel_size_um = [dx, dy, 1.0];
                let src = if img.calibration.source.trim().is_empty() {
                    "embedded_metadata".to_string()
                } else {
                    img.calibration.source.clone()
                };
                (true, serde_json::json!([dx, dy, 1.0]), src)
            } else {
                (false, serde_json::Value::Null, "uncalibrated".to_string())
            };
            let (res, dim_label) = if run_3d {
                let (w, h, d, vol) = extract_z_volume_f64(&img, 0, 0)?;
                (frangi_vesselness_3d(&vol, w, h, d, &p)?, "3d")
            } else {
                let (w, h, gray) = extract_plane0_f64(&img)?;
                (frangi_vesselness_2d(&gray, w, h, &p)?, "2d")
            };
            Ok(V2CommandOutput {
                assay: "vesselness".to_string(),
                sub_assay: Some(dim_label.to_string()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::json!({
                    "width": res.width,
                    "height": res.height,
                    "depth": res.depth,
                    "calibrated": is_calibrated,
                    "voxel_size_um": eff_vox_json,
                    "calibration_source": cal_source,
                    "scales_evaluated": res.scales_evaluated,
                    "auto_c_per_scale": res.auto_c_per_scale,
                    "max_response": res.max_response,
                    "mean_response": res.mean_response,
                    "vesselness_sha256": f32_slice_sha256(&res.vesselness),
                    "best_scale_sha256": f32_slice_sha256(&res.best_scale),
                }),
            })
        }

        V2AssayCommand::ClassifyPixels {
            input,
            brush_mask,
            samples,
            model,
            save_model,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let extracted = extract_channel_planes_at(&img, 0, 0);
            let (w, h, channels_owned): (usize, usize, Vec<Vec<f64>>) = if extracted.is_empty() {
                let (w0, h0, g0) = extract_plane0_f64(&img)?;
                (w0, h0, vec![g0])
            } else {
                let (_, w0, h0, _) = extracted[0];
                let chs = extracted
                    .into_iter()
                    .filter(|(_, cw, ch, _)| *cw == w0 && *ch == h0)
                    .map(|(_, _, _, d)| d)
                    .collect();
                (w0, h0, chs)
            };
            let ch_refs: Vec<&[f64]> = channels_owned.iter().map(Vec::as_slice).collect();

            if let Some(model_arg) = model {
                let trained: TrainedPixelClassifier = parse_json_arg(Some(&model_arg))?
                    .ok_or_else(|| {
                        CliError::UsageOrSchema("Missing classifier model".to_string())
                    })?;
                let pred = predict_pixel_classifier(&trained, &ch_refs, w, h)?;
                let mut counts: BTreeMap<u8, usize> = BTreeMap::new();
                for &cid in &pred.class_map {
                    *counts.entry(cid).or_insert(0) += 1;
                }
                let class_counts: Vec<usize> = pred
                    .class_ids
                    .iter()
                    .map(|cid| counts.get(cid).copied().unwrap_or(0))
                    .collect();
                return Ok(V2CommandOutput {
                    assay: "classify-pixels".to_string(),
                    sub_assay: Some("predict".to_string()),
                    inputs: vec![input],
                    provenance: Some(prov),
                    ruo_notice: None,
                    result: serde_json::json!({
                        "width": pred.width,
                        "height": pred.height,
                        "class_ids": pred.class_ids,
                        "class_pixel_counts": class_counts,
                        "class_map_sha256": hash_bytes_sha256(&pred.class_map),
                    }),
                });
            }

            let clf_params: PixelClassifierParams = parse_json_arg_or_default(params.as_deref())?;
            let run = if let Some(mask_arg) = brush_mask {
                let mask = load_u8_mask(&mask_arg, w * h)?;
                train_and_predict_from_mask(&ch_refs, w, h, &mask, &clf_params)?
            } else if let Some(samples_arg) = samples {
                let sample_list: Vec<BrushSample> = parse_json_arg(Some(&samples_arg))?
                    .ok_or_else(|| {
                        CliError::UsageOrSchema("Failed to parse --samples JSON".to_string())
                    })?;
                train_and_predict_from_samples(&ch_refs, w, h, &sample_list, &clf_params)?
            } else {
                return Err(CliError::UsageOrSchema(
                    "classify-pixels requires --brush-mask, --samples, or --model".to_string(),
                ));
            };

            let mut saved_model_path = None;
            if let Some(save_path) = save_model {
                if let Some(parent) = save_path.parent().filter(|p| !p.as_os_str().is_empty()) {
                    fs::create_dir_all(parent)?;
                }
                fs::write(&save_path, serde_json::to_vec_pretty(&run.model)?)?;
                saved_model_path = Some(save_path.to_string_lossy().to_string());
            }

            let mut counts: BTreeMap<u8, usize> = BTreeMap::new();
            for &cid in &run.prediction.class_map {
                *counts.entry(cid).or_insert(0) += 1;
            }
            let class_counts: Vec<usize> = run
                .prediction
                .class_ids
                .iter()
                .map(|cid| counts.get(cid).copied().unwrap_or(0))
                .collect();

            Ok(V2CommandOutput {
                assay: "classify-pixels".to_string(),
                sub_assay: Some("train-and-predict".to_string()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::json!({
                    "diagnostics": run.diagnostics,
                    "prediction_summary": {
                        "width": run.prediction.width,
                        "height": run.prediction.height,
                        "class_ids": run.prediction.class_ids,
                        "class_pixel_counts": class_counts,
                        "class_map_sha256": hash_bytes_sha256(&run.prediction.class_map),
                    },
                    "saved_model_path": saved_model_path,
                }),
            })
        }

        V2AssayCommand::Emsa {
            input,
            concentrations,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let (w, h, gray) = extract_plane0_f64(&img)?;
            let emsa_params: EmsaParams = match parse_json_arg::<EmsaParams>(params.as_deref())? {
                Some(mut p) => {
                    if let Some(csv) = concentrations {
                        p.concentrations_nm = parse_csv_f64(&csv)?;
                    }
                    p
                }
                None => {
                    let concs = match concentrations {
                        Some(csv) => parse_csv_f64(&csv)?,
                        None => {
                            return Err(CliError::UsageOrSchema(
                                "emsa requires --concentrations <csv> or --params <json>"
                                    .to_string(),
                            ));
                        }
                    };
                    serde_json::from_value(serde_json::json!({
                        "concentrations_nm": concs,
                    }))?
                }
            };
            let report = analyze_emsa(&gray, w, h, &emsa_params)?;
            Ok(V2CommandOutput {
                assay: "emsa".to_string(),
                sub_assay: None,
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::to_value(report)?,
            })
        }

        V2AssayCommand::Dige {
            ref_gel,
            test_gel,
            cy2_ref,
            cy2_test,
            params,
        } => {
            let (ref_img, _, prov, _) = load_input_image(&ref_gel)?;
            let (test_img, _, _, _) = load_input_image(&test_gel)?;
            let (wr, hr, ref_gray) = extract_plane0_f64(&ref_img)?;
            let (wt, ht, test_gray) = extract_plane0_f64(&test_img)?;
            if wr != wt || hr != ht {
                return Err(CliError::UsageOrSchema(format!(
                    "DIGE gels must share dimensions: ref={wr}x{hr} vs test={wt}x{ht}"
                )));
            }
            let cy2_ref_buf = match cy2_ref {
                Some(ref path) => {
                    let (im, _, _, _) = load_input_image(path)?;
                    Some(extract_plane0_f64(&im)?.2)
                }
                None => None,
            };
            let cy2_test_buf = match cy2_test {
                Some(ref path) => {
                    let (im, _, _, _) = load_input_image(path)?;
                    Some(extract_plane0_f64(&im)?.2)
                }
                None => None,
            };
            let p: DigeParams = parse_json_arg_or_default(params.as_deref())?;
            let report = analyze_2d_page_dige(
                &ref_gray,
                &test_gray,
                wr,
                hr,
                cy2_ref_buf.as_deref(),
                cy2_test_buf.as_deref(),
                &p,
            )?;
            Ok(V2CommandOutput {
                assay: "dige".to_string(),
                sub_assay: None,
                inputs: vec![ref_gel, test_gel],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::to_value(report)?,
            })
        }

        V2AssayCommand::CytokineArray {
            input,
            control,
            rows,
            cols,
            spot_radius,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let (w, h, gray) = extract_plane0_f64(&img)?;
            let ctrl_buf = match control {
                Some(ref cpath) => {
                    let (cim, _, _, _) = load_input_image(cpath)?;
                    Some(extract_plane0_f64(&cim)?.2)
                }
                None => None,
            };
            let array_params: CytokineArrayParams =
                match parse_json_arg::<CytokineArrayParams>(params.as_deref())? {
                    Some(mut p) => {
                        if let Some(r) = rows {
                            p.rows = r;
                        }
                        if let Some(c) = cols {
                            p.cols = c;
                        }
                        if let Some(rad) = spot_radius {
                            p.spot_radius_px = rad;
                        }
                        p
                    }
                    None => {
                        let r = rows.ok_or_else(|| {
                            CliError::UsageOrSchema(
                                "cytokine-array requires --rows or --params JSON".to_string(),
                            )
                        })?;
                        let c = cols.ok_or_else(|| {
                            CliError::UsageOrSchema(
                                "cytokine-array requires --cols or --params JSON".to_string(),
                            )
                        })?;
                        let rad = spot_radius.unwrap_or(5.0);
                        serde_json::from_value(serde_json::json!({
                            "rows": r,
                            "cols": c,
                            "spot_radius_px": rad,
                        }))?
                    }
                };
            let report = analyze_cytokine_array(&gray, w, h, ctrl_buf.as_deref(), &array_params)?;
            let mut inputs = vec![input];
            if let Some(cpath) = control {
                inputs.push(cpath);
            }
            Ok(V2CommandOutput {
                assay: "cytokine-array".to_string(),
                sub_assay: None,
                inputs,
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::to_value(report)?,
            })
        }

        V2AssayCommand::Tlc { input, params } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let (w, h, gray) = extract_plane0_f64(&img)?;
            let p: TlcParams = parse_json_arg_or_default(params.as_deref())?;
            let report = analyze_tlc_plate(&gray, w, h, &p)?;
            Ok(V2CommandOutput {
                assay: "tlc".to_string(),
                sub_assay: None,
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::to_value(report)?,
            })
        }

        V2AssayCommand::Fish {
            input,
            mask,
            secondary,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let chs = extract_channel_planes_at(&img, 0, 0);
            let (w, h, primary_f32, auto_seg_src, auto_secondary_f32) = if chs.len() >= 2 {
                let (_, w0, h0, ref c0) = chs[0];
                let (_, w1, h1, ref c1) = chs[1];
                if w1 != w0 || h1 != h0 {
                    return Err(CliError::UsageOrSchema(format!(
                        "FISH channel 1 dimensions {w1}x{h1} do not match channel 0 {w0}x{h0}"
                    )));
                }
                let sec = if let Some((_, w2, h2, ref d)) = chs.get(2) {
                    if *w2 != w0 || *h2 != h0 {
                        return Err(CliError::UsageOrSchema(format!(
                            "FISH channel 2 dimensions {w2}x{h2} do not match channel 0 {w0}x{h0}"
                        )));
                    }
                    Some(d.iter().map(|&v| v as f32).collect::<Vec<f32>>())
                } else {
                    None
                };
                (
                    w0,
                    h0,
                    c1.iter().map(|&v| v as f32).collect::<Vec<f32>>(),
                    c0.clone(),
                    sec,
                )
            } else {
                let (w0, h0, g0) = extract_plane0_f64(&img)?;
                let pf32: Vec<f32> = g0.iter().map(|&v| v as f32).collect();
                (w0, h0, pf32, g0, None)
            };

            let label_mask = match mask {
                Some(ref m) => load_u32_mask(m, w * h)?,
                None => {
                    let (labels, _) = segment_nuclei_watershed(
                        &auto_seg_src,
                        w,
                        h,
                        &NucleiWatershedParams::default(),
                    )?;
                    labels
                }
            };

            let secondary_buf = match secondary {
                Some(ref sec_path) => {
                    let (sim, _, _, _) = load_input_image(sec_path)?;
                    let (sw, sh, s_f32) = extract_plane0_f32(&sim)?;
                    if sw != w || sh != h {
                        return Err(CliError::UsageOrSchema(format!(
                            "FISH secondary probe dimensions {sw}x{sh} do not match primary {w}x{h}"
                        )));
                    }
                    Some(s_f32)
                }
                None => auto_secondary_f32,
            };

            let params_val = parse_json_value_arg(params.as_deref())?;
            let mut p: FishDotsParams = parse_json_arg_or_default(params.as_deref())?;
            let um_override = resolve_2d_um_override(
                cli_um_per_px,
                params_val.as_ref(),
                &["pixel_size_um"],
                &img.calibration,
            );
            if let Some(um) = um_override {
                p.pixel_size_um = um;
            }
            let calibrated =
                um_override.is_some() || json_has_any_key(params_val.as_ref(), &["pixel_size_um"]);
            let report = analyze_fish_dots(
                &label_mask,
                &primary_f32,
                secondary_buf.as_deref(),
                w,
                h,
                &p,
            )?;
            let mut v = serde_json::to_value(report)?;
            if !calibrated {
                nullify_uncalibrated_physical_fields(&mut v);
            }
            if let Some(obj) = v.as_object_mut() {
                obj.insert(
                    "calibrated".to_string(),
                    serde_json::Value::Bool(calibrated),
                );
            }
            let mut inputs = vec![input];
            if let Some(sec_path) = secondary {
                inputs.push(sec_path);
            }
            Ok(V2CommandOutput {
                assay: "fish".to_string(),
                sub_assay: Some(
                    if secondary_buf.is_some() {
                        "dual-probe-dna-fish"
                    } else {
                        "rnascope-smfish"
                    }
                    .to_string(),
                ),
                inputs,
                provenance: Some(prov),
                ruo_notice: Some(CELLBIO_RUO_NOTICE.to_string()),
                result: v,
            })
        }

        V2AssayCommand::Comet { input, params } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let (w, h, gray_f32) = extract_plane0_f32(&img)?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let mut p: CometAssayParams = parse_json_arg_or_default(params.as_deref())?;
            if let Some(um) = resolve_2d_um_override(
                cli_um_per_px,
                params_val.as_ref(),
                &["pixel_size_um"],
                &img.calibration,
            ) {
                p.pixel_size_um = um;
            }
            let report = analyze_comet_assay(&gray_f32, w, h, &p)?;
            let mut val = serde_json::to_value(&report)?;
            if let Some(obj) = val.as_object_mut() {
                obj.remove("labels");
            }
            Ok(V2CommandOutput {
                assay: "comet".to_string(),
                sub_assay: None,
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: None,
                result: val,
            })
        }

        V2AssayCommand::Frap {
            input,
            traces,
            bleach_mask,
            ref_mask,
            bg_mask,
            params,
        } => {
            let p: FrapParams = parse_json_arg_or_default(params.as_deref())?;
            if let Some(traces_arg) = traces {
                let td: FrapTracesInput = parse_json_arg(Some(&traces_arg))?.ok_or_else(|| {
                    CliError::UsageOrSchema("Invalid --traces JSON payload".to_string())
                })?;
                let report = analyze_frap_traces(
                    &td.time_s,
                    &td.bleach,
                    td.reference.as_deref(),
                    td.background.as_deref(),
                    &p,
                )?;
                return Ok(V2CommandOutput {
                    assay: "frap".to_string(),
                    sub_assay: Some("traces".to_string()),
                    inputs: vec![traces_arg],
                    provenance: None,
                    ruo_notice: None,
                    result: serde_json::to_value(report)?,
                });
            }

            let in_path = input.ok_or_else(|| {
                CliError::UsageOrSchema(
                    "frap requires either --traces <json> or --input <stack> + --bleach-mask"
                        .to_string(),
                )
            })?;
            let (img, _, prov, _) = load_input_image(&in_path)?;
            let (n_frames, w, h, stack_f32) = extract_t_stack_f32(&img, 0, 0)?;
            let bm_arg = bleach_mask.ok_or_else(|| {
                CliError::UsageOrSchema("frap stack mode requires --bleach-mask".to_string())
            })?;
            let bm_u8 = load_u8_mask(&bm_arg, w * h)?;
            let bm_bool: Vec<bool> = bm_u8.into_iter().map(|v| v > 0).collect();
            let rm_bool = match ref_mask {
                Some(ref r) => Some(
                    load_u8_mask(r, w * h)?
                        .into_iter()
                        .map(|v| v > 0)
                        .collect::<Vec<bool>>(),
                ),
                None => None,
            };
            let bg_bool = match bg_mask {
                Some(ref b) => Some(
                    load_u8_mask(b, w * h)?
                        .into_iter()
                        .map(|v| v > 0)
                        .collect::<Vec<bool>>(),
                ),
                None => None,
            };
            let dt = img.calibration.time_increment_s.unwrap_or(1.0);
            let time_s: Vec<f64> = (0..n_frames).map(|i| i as f64 * dt).collect();
            let report = analyze_frap_stack(
                &stack_f32,
                n_frames,
                w,
                h,
                &time_s,
                &bm_bool,
                rm_bool.as_deref(),
                bg_bool.as_deref(),
                &p,
            )?;
            Ok(V2CommandOutput {
                assay: "frap".to_string(),
                sub_assay: Some("stack".to_string()),
                inputs: vec![in_path],
                provenance: Some(prov),
                ruo_notice: None,
                result: serde_json::to_value(report)?,
            })
        }

        V2AssayCommand::Microbio {
            assay,
            input,
            secondary,
            mask,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let mut inputs = vec![input];
            let (sub_name, val) = match assay {
                MicrobioAssayKind::KirbyBauer => {
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let mut p: KirbyBauerParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_mm"],
                        &img.calibration,
                    ) {
                        p.pixel_size_mm = um / 1000.0;
                    }
                    (
                        "kirby-bauer",
                        serde_json::to_value(analyze_kirby_bauer(&gray_f32, w, h, &p)?)?,
                    )
                }
                MicrobioAssayKind::ViralPlaque => {
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let mut p: ViralPlaqueParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_mm"],
                        &img.calibration,
                    ) {
                        p.pixel_size_mm = um / 1000.0;
                    }
                    (
                        "viral-plaque",
                        serde_json::to_value(analyze_viral_plaque(&gray_f32, w, h, &p)?)?,
                    )
                }
                MicrobioAssayKind::ColonyXgal => {
                    let rgb = extract_rgb_f32(&img)?;
                    let p: ColonyScreeningParams = parse_json_arg_or_default(params.as_deref())?;
                    (
                        "colony-xgal",
                        serde_json::to_value(analyze_colony_screening_xgal(
                            &rgb.r, &rgb.g, &rgb.b, rgb.width, rgb.height, &p,
                        )?)?,
                    )
                }
                MicrobioAssayKind::ColonyGfp => {
                    let (w, h, total_f32, gfp_f32) = if let Some(sec_path) = secondary {
                        inputs.push(sec_path.clone());
                        let (w0, h0, t0) = extract_plane0_f32(&img)?;
                        let (sim, _, _, _) = load_input_image(&sec_path)?;
                        let (sw, sh, g0) = extract_plane0_f32(&sim)?;
                        if sw != w0 || sh != h0 {
                            return Err(CliError::UsageOrSchema(
                                "GFP channel dimensions do not match total channel".to_string(),
                            ));
                        }
                        (w0, h0, t0, g0)
                    } else {
                        let chs = extract_channel_planes_at(&img, 0, 0);
                        if chs.len() < 2 {
                            return Err(CliError::UsageOrSchema(
                                "colony-gfp requires a 2-channel image or --secondary <gfp_image>"
                                    .to_string(),
                            ));
                        }
                        let (_, w0, h0, ref c0) = chs[0];
                        let (_, w1, h1, ref c1) = chs[1];
                        if w1 != w0 || h1 != h0 {
                            return Err(CliError::UsageOrSchema(format!(
                                "GFP channel dimensions {w1}x{h1} do not match total channel {w0}x{h0}"
                            )));
                        }
                        (
                            w0,
                            h0,
                            c0.iter().map(|&v| v as f32).collect(),
                            c1.iter().map(|&v| v as f32).collect(),
                        )
                    };
                    let p: ColonyScreeningParams = parse_json_arg_or_default(params.as_deref())?;
                    (
                        "colony-gfp",
                        serde_json::to_value(analyze_colony_screening_gfp(
                            &total_f32, &gfp_f32, w, h, &p,
                        )?)?,
                    )
                }
                MicrobioAssayKind::Elispot => {
                    let chs = extract_channel_planes_at(&img, 0, 0);
                    let (w, h, planes_f32): (usize, usize, Vec<Vec<f32>>) = if chs.is_empty() {
                        let (w0, h0, g0) = extract_plane0_f32(&img)?;
                        (w0, h0, vec![g0])
                    } else {
                        let (_, w0, h0, _) = chs[0];
                        let vecs = chs
                            .into_iter()
                            .filter(|(_, cw, ch, _)| *cw == w0 && *ch == h0)
                            .map(|(_, _, _, d)| d.into_iter().map(|v| v as f32).collect())
                            .collect();
                        (w0, h0, vecs)
                    };
                    let refs: Vec<&[f32]> = planes_f32.iter().map(Vec::as_slice).collect();
                    let mut p: EliSpotParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = um;
                    }
                    (
                        "elispot",
                        serde_json::to_value(analyze_elispot(&refs, w, h, &p)?)?,
                    )
                }
                MicrobioAssayKind::Hemocytometer => {
                    let rgb = extract_rgb_f32(&img)?;
                    let p: HemocytometerParams = parse_json_arg_or_default(params.as_deref())?;
                    (
                        "hemocytometer",
                        serde_json::to_value(analyze_hemocytometer(
                            &rgb.r, &rgb.g, &rgb.b, rgb.width, rgb.height, &p,
                        )?)?,
                    )
                }
                MicrobioAssayKind::Transwell => {
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let mut p: TranswellInvasionParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = um;
                    }
                    (
                        "transwell",
                        serde_json::to_value(analyze_transwell_invasion(&gray_f32, w, h, &p)?)?,
                    )
                }
                MicrobioAssayKind::Organoid => {
                    let (w, h, calcein, pi) = if let Some(sec_path) = secondary {
                        inputs.push(sec_path.clone());
                        let (w0, h0, c0) = extract_plane0_f32(&img)?;
                        let (sim, _, _, _) = load_input_image(&sec_path)?;
                        let (sw, sh, p0) = extract_plane0_f32(&sim)?;
                        if sw != w0 || sh != h0 {
                            return Err(CliError::UsageOrSchema(
                                "Organoid PI channel dimensions do not match Calcein channel"
                                    .to_string(),
                            ));
                        }
                        (w0, h0, c0, p0)
                    } else {
                        let chs = extract_channel_planes_at(&img, 0, 0);
                        if chs.len() < 2 {
                            return Err(CliError::UsageOrSchema(
                                "organoid requires a 2-channel image or --secondary <pi_image>"
                                    .to_string(),
                            ));
                        }
                        let (_, w0, h0, ref c0) = chs[0];
                        let (_, w1, h1, ref c1) = chs[1];
                        if w1 != w0 || h1 != h0 {
                            return Err(CliError::UsageOrSchema(format!(
                                "Organoid PI channel dimensions {w1}x{h1} do not match Calcein channel {w0}x{h0}"
                            )));
                        }
                        (
                            w0,
                            h0,
                            c0.iter().map(|&v| v as f32).collect(),
                            c1.iter().map(|&v| v as f32).collect(),
                        )
                    };
                    let mask_buf = match mask {
                        Some(ref m) => Some(load_u8_mask(m, w * h)?),
                        None => None,
                    };
                    let mut p: OrganoidViabilityParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = um;
                    }
                    (
                        "organoid",
                        serde_json::to_value(analyze_organoid_viability(
                            &calcein,
                            &pi,
                            mask_buf.as_deref(),
                            w,
                            h,
                            &p,
                        )?)?,
                    )
                }
            };

            Ok(V2CommandOutput {
                assay: "microbio".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs,
                provenance: Some(prov),
                ruo_notice: None,
                result: val,
            })
        }

        V2AssayCommand::Pathology {
            assay,
            input,
            sections,
            mask,
            params,
        } => {
            let params_val = parse_json_value_arg(params.as_deref())?;
            let (sub_name, inputs, prov, val) = match assay {
                PathologyAssayKind::Ihc => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "pathology --assay ihc requires --input".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let rgb = extract_rgb_f32(&img)?;
                    let nuclei_mask = match mask {
                        Some(ref m) => Some(load_u32_mask(m, rgb.width * rgb.height)?),
                        None => None,
                    };
                    let mut p: IhcScoringParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["um_per_px", "pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.um_per_px = Some(um);
                    }
                    let calibrated = p.um_per_px.is_some();
                    let rep = analyze_ihc_scoring(
                        &rgb.r,
                        &rgb.g,
                        &rgb.b,
                        rgb.width,
                        rgb.height,
                        nuclei_mask.as_deref(),
                        None,
                        &p,
                    )?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "calibrated".to_string(),
                            serde_json::Value::Bool(calibrated),
                        );
                    }
                    ("ihc", vec![in_path], Some(prov), v)
                }
                PathologyAssayKind::Stain => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "pathology --assay stain requires --input".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let rgb = extract_rgb_f32(&img)?;
                    let mut p: BrightfieldStainParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um", "um_per_px"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = Some(um);
                    }
                    let calibrated = p.pixel_size_um.is_some();
                    let rep = analyze_brightfield_stain(
                        &rgb.r, &rgb.g, &rgb.b, rgb.width, rgb.height, &p,
                    )?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "calibrated".to_string(),
                            serde_json::Value::Bool(calibrated),
                        );
                    }
                    ("stain", vec![in_path], Some(prov), v)
                }
                PathologyAssayKind::Cavalieri => {
                    let mut p: CavalieriParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(sec_arg) = sections {
                        if let Some(um) = cli_um_per_px {
                            p.pixel_size_um = Some(um);
                        }
                        let secs: Vec<CavalieriSectionInput> = parse_json_arg(Some(&sec_arg))?
                            .ok_or_else(|| {
                                CliError::UsageOrSchema("Invalid --sections JSON".to_string())
                            })?;
                        let rep = analyze_stereology_cavalieri(&secs, &p)?;
                        ("cavalieri", vec![sec_arg], None, serde_json::to_value(rep)?)
                    } else if let Some(in_path) = input {
                        let (img, _, prov, _) = load_input_image(&in_path)?;
                        if let Some(um) = resolve_2d_um_override(
                            cli_um_per_px,
                            params_val.as_ref(),
                            &["pixel_size_um", "um_per_px"],
                            &img.calibration,
                        ) {
                            p.pixel_size_um = Some(um);
                        }
                        // Propagate genuine embedded Z-spacing when present; NEVER fabricate dz = dx.
                        if p.section_spacing_um.is_none() {
                            if let Some((_, _, Some(dz))) =
                                valid_physical_calibration_um(&img.calibration)
                            {
                                p.section_spacing_um = Some(dz);
                            }
                        }
                        let (w, h, d, vol) = extract_z_volume_f64(&img, 0, 0)?;
                        let masks: Vec<u8> = vol.into_iter().map(|v| u8::from(v > 0.0)).collect();
                        let rep = analyze_stereology_cavalieri_masks(&masks, d, w, h, &p)?;
                        (
                            "cavalieri",
                            vec![in_path],
                            Some(prov),
                            serde_json::to_value(rep)?,
                        )
                    } else {
                        return Err(CliError::UsageOrSchema(
                            "pathology --assay cavalieri requires --sections <json> or --input <mask_stack>"
                                .to_string(),
                        ));
                    }
                }
                PathologyAssayKind::Fractionator => {
                    let sec_arg = sections.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "pathology --assay fractionator requires --sections <json>".to_string(),
                        )
                    })?;
                    let secs: Vec<FractionatorSectionInput> = parse_json_arg(Some(&sec_arg))?
                        .ok_or_else(|| {
                            CliError::UsageOrSchema("Invalid --sections JSON".to_string())
                        })?;
                    let p: FractionatorParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = analyze_stereology_fractionator(&secs, &p)?;
                    (
                        "fractionator",
                        vec![sec_arg],
                        None,
                        serde_json::to_value(rep)?,
                    )
                }
            };

            Ok(V2CommandOutput {
                assay: "pathology".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs,
                provenance: prov,
                ruo_notice: Some(PATHOLOGY_RUO_NOTICE.to_string()),
                result: val,
            })
        }

        V2AssayCommand::Em {
            assay,
            input,
            secondary,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let em_nm_override = resolve_2d_um_override(
                cli_um_per_px,
                params_val.as_ref(),
                &["nm_per_px"],
                &img.calibration,
            )
            .map(|um| um * 1000.0);
            let em_calibrated =
                em_nm_override.is_some() || json_has_any_key(params_val.as_ref(), &["nm_per_px"]);
            let mut inputs = vec![input];
            let (sub_name, val) = match assay {
                EmAssayKind::Mitochondria => {
                    let (w, h, gray) = extract_plane0_f64(&img)?;
                    let mito_mask: Vec<u32> = gray
                        .into_iter()
                        .map(|v| v.round().max(0.0) as u32)
                        .collect();
                    let er_mask = match secondary {
                        Some(ref s) => {
                            inputs.push(s.clone());
                            Some(load_u8_mask(s, w * h)?)
                        }
                        None => None,
                    };
                    let mut p: EmMitoParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(nm) = em_nm_override {
                        p.nm_per_px = nm;
                    }
                    let rep = analyze_em_mitochondria(&mito_mask, er_mask.as_deref(), w, h, &p)?;
                    ("mitochondria", serde_json::to_value(rep)?)
                }
                EmAssayKind::Myelin => {
                    let (w, h, gray) = extract_plane0_f64(&img)?;
                    let axon_mask: Vec<u32> = gray
                        .into_iter()
                        .map(|v| v.round().max(0.0) as u32)
                        .collect();
                    let sec_path = secondary.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "em --assay myelin requires --secondary <myelin_mask>".to_string(),
                        )
                    })?;
                    inputs.push(sec_path.clone());
                    let myelin_mask = load_u32_mask(&sec_path, w * h)?;
                    let mut p: MyelinGRatioParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(nm) = em_nm_override {
                        p.nm_per_px = nm;
                    }
                    let rep = analyze_myelin_gratio(&axon_mask, &myelin_mask, w, h, &p)?;
                    ("myelin", serde_json::to_value(rep)?)
                }
                EmAssayKind::Vesicles => {
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let mut p: VesicleNanoparticleParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(nm) = em_nm_override {
                        p.nm_per_px = nm;
                    }
                    let rep = analyze_vesicles_nanoparticles(&gray_f32, w, h, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if !em_calibrated {
                        nullify_uncalibrated_physical_fields(&mut v);
                    }
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("labels");
                        obj.insert(
                            "calibrated".to_string(),
                            serde_json::Value::Bool(em_calibrated),
                        );
                    }
                    ("vesicles", v)
                }
                EmAssayKind::FftDspacing => {
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let mut p: FftDSpacingParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(nm) = em_nm_override {
                        p.nm_per_px = nm;
                    }
                    let rep = analyze_fft_d_spacing(&gray_f32, w, h, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("power_spectrum_log");
                    }
                    ("fft-dspacing", v)
                }
            };

            Ok(V2CommandOutput {
                assay: "em".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs,
                provenance: Some(prov),
                ruo_notice: None,
                result: val,
            })
        }

        V2AssayCommand::Physio {
            assay,
            input,
            secondary,
            tracks,
            zones,
            params,
        } => {
            let params_val = parse_json_value_arg(params.as_deref())?;
            let (sub_name, inputs, prov, val) = match assay {
                PhysioAssayKind::Beat => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema("physio --assay beat requires --input".to_string())
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (n, w, h, frames) = extract_t_stack_f32(&img, 0, 0)?;
                    let mut p: BeatKineticsParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = Some(um);
                    }
                    let rep = analyze_beat_kinetics(&frames, n, w, h, &p)?;
                    (
                        "beat",
                        vec![in_path],
                        Some(prov),
                        serde_json::to_value(rep)?,
                    )
                }
                PhysioAssayKind::Arena => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema("physio --assay arena requires --input".to_string())
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (n, w, h, frames) = extract_t_stack_f32(&img, 0, 0)?;
                    let zone_list: Vec<ArenaZone> =
                        parse_json_arg(zones.as_deref())?.unwrap_or_default();
                    let mut p: ArenaBehaviorParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["px_per_cm"],
                        &img.calibration,
                    ) {
                        p.px_per_cm = 10_000.0 / um;
                    }
                    let rep = analyze_arena_behavior(&frames, n, w, h, &zone_list, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("occupancy_heatmap");
                    }
                    ("arena", vec![in_path], Some(prov), v)
                }
                PhysioAssayKind::Casa => {
                    if let Some(tracks_arg) = tracks {
                        let tr: Vec<CasaTrackInput> = parse_json_arg(Some(&tracks_arg))?
                            .ok_or_else(|| {
                                CliError::UsageOrSchema("Invalid --tracks JSON".to_string())
                            })?;
                        let mut p: CasaParams = parse_json_arg_or_default(params.as_deref())?;
                        if let Some(um) = cli_um_per_px {
                            p.pixel_size_um = um;
                        }
                        let rep = analyze_casa_motility(&tr, &p)?;
                        ("casa", vec![tracks_arg], None, serde_json::to_value(rep)?)
                    } else if let Some(in_path) = input {
                        let (img, _, prov, _) = load_input_image(&in_path)?;
                        let (n, w, h, frames) = extract_t_stack_f32(&img, 0, 0)?;
                        let mut p: CasaStackParams = parse_json_arg_or_default(params.as_deref())?;
                        let casa_params_explicit = params_val
                            .as_ref()
                            .and_then(|v| v.get("casa"))
                            .and_then(|c| c.get("pixel_size_um"))
                            .is_some_and(|v| !v.is_null());
                        if let Some(um) = cli_um_per_px {
                            p.casa.pixel_size_um = um;
                        } else if !casa_params_explicit {
                            if let Some((dx, _, _)) =
                                valid_physical_calibration_um(&img.calibration)
                            {
                                p.casa.pixel_size_um = dx;
                            }
                        }
                        let rep = analyze_casa_motility_from_stack(&frames, n, w, h, &p)?;
                        (
                            "casa",
                            vec![in_path],
                            Some(prov),
                            serde_json::to_value(rep)?,
                        )
                    } else {
                        return Err(CliError::UsageOrSchema(
                            "physio --assay casa requires --tracks <json> or --input <stack>"
                                .to_string(),
                        ));
                    }
                }
                PhysioAssayKind::Spines => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "physio --assay spines requires --input <dendrite_mask>".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (w, h, gray) = extract_plane0_f64(&img)?;
                    let dend_mask: Vec<u8> = gray.into_iter().map(|v| u8::from(v > 0.0)).collect();
                    let shaft_mask = match secondary {
                        Some(ref s) => Some(load_u8_mask(s, w * h)?),
                        None => None,
                    };
                    let mut p: DendriticSpineParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = um;
                    }
                    let rep =
                        analyze_dendritic_spines(&dend_mask, shaft_mask.as_deref(), w, h, &p)?;
                    (
                        "spines",
                        vec![in_path],
                        Some(prov),
                        serde_json::to_value(rep)?,
                    )
                }
                PhysioAssayKind::Miniscope => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "physio --assay miniscope requires --input <stack>".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (n, w, h, frames) = extract_t_stack_f32(&img, 0, 0)?;
                    let p: MiniscopeCnmfParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = extract_miniscope_footprints(&frames, n, w, h, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("corr_image");
                        obj.remove("pnr_image");
                        obj.remove("background_spatial");
                    }
                    ("miniscope", vec![in_path], Some(prov), v)
                }
                PhysioAssayKind::Plant => {
                    let mut ins = Vec::new();
                    let mut prov_opt = None;
                    let mut plant_cal: Option<pixelogy_codecs::types::PhysicalCalibration> = None;
                    let (root_buf, rw, rh) = match input {
                        Some(ref rpath) => {
                            ins.push(rpath.clone());
                            let (im, _, pr, _) = load_input_image(rpath)?;
                            prov_opt = Some(pr);
                            plant_cal = Some(im.calibration.clone());
                            let (w, h, g) = extract_plane0_f32(&im)?;
                            (Some(g), w, h)
                        }
                        None => (None, 0, 0),
                    };
                    let (leaf_buf, lw, lh) = match secondary {
                        Some(ref lpath) => {
                            ins.push(lpath.clone());
                            let (im, _, pr, _) = load_input_image(lpath)?;
                            if prov_opt.is_none() {
                                prov_opt = Some(pr);
                            }
                            if plant_cal.is_none() {
                                plant_cal = Some(im.calibration.clone());
                            }
                            let rgb_planes = extract_rgb_f32(&im)?;
                            let w = rgb_planes.width;
                            let h = rgb_planes.height;
                            // Properly scale 16-bit (0..65535 / 12-bit 0..4095) and float32 [0..1]
                            // leaf RGB buffers into [0..255] u8 so HSV disease segmentation is accurate.
                            let mut min_v = f64::INFINITY;
                            let mut max_v = f64::NEG_INFINITY;
                            for &v in rgb_planes
                                .r
                                .iter()
                                .chain(rgb_planes.g.iter())
                                .chain(rgb_planes.b.iter())
                            {
                                let fv = f64::from(v);
                                if fv.is_finite() {
                                    min_v = min_v.min(fv);
                                    max_v = max_v.max(fv);
                                }
                            }
                            if !min_v.is_finite() || !max_v.is_finite() {
                                min_v = 0.0;
                                max_v = 255.0;
                            }
                            let p0_info = im
                                .planes
                                .first()
                                .map(|p| (&p.pixels, p.effective_bit_depth));
                            let (offset, scale) = match p0_info {
                                Some((PixelBuffer::U8(_), _)) => (0.0, 1.0),
                                Some((PixelBuffer::F32(_), _)) => {
                                    if min_v >= 0.0 && max_v <= 1.05 {
                                        (0.0, 255.0)
                                    } else if min_v < 0.0 && max_v > min_v {
                                        (min_v, 255.0 / (max_v - min_v))
                                    } else if max_v > 255.5 {
                                        (0.0, 255.0 / max_v)
                                    } else {
                                        (0.0, 1.0)
                                    }
                                }
                                Some((PixelBuffer::U16(_) | PixelBuffer::I16(_), eff_bits)) => {
                                    if max_v <= 255.0 && min_v >= 0.0 {
                                        (0.0, 1.0)
                                    } else {
                                        let denom = match eff_bits {
                                            9..=12 if max_v <= 4095.0 => 4095.0,
                                            13..=14 if max_v <= 16383.0 => 16383.0,
                                            _ => 65535.0_f64.max(max_v),
                                        };
                                        (0.0, 255.0 / denom)
                                    }
                                }
                                None => (0.0, 1.0),
                            };
                            let mut rgb = Vec::with_capacity(w * h * 3);
                            for i in 0..(w * h) {
                                rgb.push(
                                    ((f64::from(rgb_planes.r[i]) - offset) * scale)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8,
                                );
                                rgb.push(
                                    ((f64::from(rgb_planes.g[i]) - offset) * scale)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8,
                                );
                                rgb.push(
                                    ((f64::from(rgb_planes.b[i]) - offset) * scale)
                                        .round()
                                        .clamp(0.0, 255.0)
                                        as u8,
                                );
                            }
                            (Some(rgb), w, h)
                        }
                        None => (None, 0, 0),
                    };
                    if root_buf.is_none() && leaf_buf.is_none() {
                        return Err(CliError::UsageOrSchema(
                            "physio --assay plant requires --input <root_image> and/or --secondary <leaf_rgb>"
                                .to_string(),
                        ));
                    }
                    let mut p: PlantMorphologyParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(cal) = plant_cal.as_ref() {
                        if let Some(um) = resolve_2d_um_override(
                            cli_um_per_px,
                            params_val.as_ref(),
                            &["pixel_size_mm"],
                            cal,
                        ) {
                            p.pixel_size_mm = um / 1000.0;
                        }
                    } else if let Some(um) = cli_um_per_px {
                        p.pixel_size_mm = um / 1000.0;
                    }
                    let rep = analyze_plant_morphology(
                        root_buf.as_deref(),
                        rw,
                        rh,
                        leaf_buf.as_deref(),
                        lw,
                        lh,
                        &p,
                    )?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(leaf_obj) = v.get_mut("leaf").and_then(|x| x.as_object_mut()) {
                        leaf_obj.remove("class_mask");
                    }
                    ("plant", ins, prov_opt, v)
                }
                PhysioAssayKind::Droplets => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "physio --assay droplets requires --input".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (w, h, drop_f32) = extract_plane0_f32(&img)?;
                    let cell_f32 = match secondary {
                        Some(ref s) => {
                            let (sim, _, _, _) = load_input_image(s)?;
                            Some(extract_plane0_f32(&sim)?.2)
                        }
                        None => None,
                    };
                    let mut p: MicrofluidicDropletParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    if let Some(um) = resolve_2d_um_override(
                        cli_um_per_px,
                        params_val.as_ref(),
                        &["pixel_size_um"],
                        &img.calibration,
                    ) {
                        p.pixel_size_um = um;
                    }
                    let rep =
                        analyze_microfluidic_droplets(&drop_f32, cell_f32.as_deref(), w, h, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("labels");
                    }
                    ("droplets", vec![in_path], Some(prov), v)
                }
                PhysioAssayKind::ContactAngle => {
                    let in_path = input.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "physio --assay contact-angle requires --input".to_string(),
                        )
                    })?;
                    let (img, _, prov, _) = load_input_image(&in_path)?;
                    let (w, h, gray_f32) = extract_plane0_f32(&img)?;
                    let p: ContactAngleParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = analyze_contact_angle(&gray_f32, w, h, &p)?;
                    (
                        "contact-angle",
                        vec![in_path],
                        Some(prov),
                        serde_json::to_value(rep)?,
                    )
                }
            };

            Ok(V2CommandOutput {
                assay: "physio".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs,
                provenance: prov,
                ruo_notice: None,
                result: val,
            })
        }

        V2AssayCommand::Preclinical {
            assay,
            input,
            mask,
            voxel_size_um,
            params,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let cli_vox = parse_voxel_size_um_arg(voxel_size_um.as_deref())?;
            let params_val = parse_json_value_arg(params.as_deref())?;
            let (sub_name, val) = match assay {
                PreclinicalAssayKind::Ivis => {
                    let (w, h, gray) = extract_plane0_f64(&img)?;
                    let mut p: IvisFluxParams = parse_json_arg(params.as_deref())?.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "preclinical --assay ivis requires --params <IvisFluxParams JSON with rois>"
                                .to_string(),
                        )
                    })?;
                    if let Some(um) = cli_um_per_px {
                        if !json_has_any_key(params_val.as_ref(), &["fov_cm"]) {
                            p.fov_cm = (w as f64) * um / 10_000.0;
                        }
                    }
                    let rep = analyze_ivis_flux(&gray, w, h, &p)?;
                    ("ivis", serde_json::to_value(rep)?)
                }
                PreclinicalAssayKind::MicroCt => {
                    let resolved = resolve_3d_voxel_um(
                        cli_vox,
                        cli_um_per_px,
                        params_val.as_ref(),
                        "voxel_size_um",
                        1.0,
                        &img.calibration,
                    )?;
                    let (w, h, d, vol) = extract_z_volume_f64(&img, 0, 0)?;
                    let voi_mask = match mask {
                        Some(ref m) => Some(load_bool_mask_3d(m, w * h * d)?),
                        None => None,
                    };
                    let mut p: MicroCtBoneParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(v) = resolved.voxel_um {
                        p.voxel_size_um = v;
                    }
                    let rep = analyze_micro_ct_bone(&vol, voi_mask.as_deref(), w, h, d, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if !resolved.calibrated {
                        nullify_uncalibrated_physical_fields(&mut v);
                    }
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "calibrated".to_string(),
                            serde_json::Value::Bool(resolved.calibrated),
                        );
                        obj.insert(
                            "calibration_source".to_string(),
                            serde_json::Value::String(resolved.calibration_source),
                        );
                        if !resolved.calibrated {
                            obj.insert("voxel_size_um".to_string(), serde_json::Value::Null);
                            obj.insert(
                                "physical_metrics".to_string(),
                                serde_json::json!({
                                    "status": "refused",
                                    "reason": resolved.refusal_reason.unwrap_or("uncalibrated_image"),
                                    "xy_um_per_px": resolved.xy_um_per_px,
                                    "z_spacing_um": null,
                                }),
                            );
                        }
                    }
                    ("micro-ct", v)
                }
                PreclinicalAssayKind::Tumor3d => {
                    let resolved = resolve_3d_voxel_um(
                        cli_vox,
                        cli_um_per_px,
                        params_val.as_ref(),
                        "voxel_size_mm",
                        1000.0,
                        &img.calibration,
                    )?;
                    let (w, h, d, vol) = extract_z_volume_f64(&img, 0, 0)?;
                    let mask_arg = mask.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "preclinical --assay tumor3d requires --mask <3d_tumor_mask>"
                                .to_string(),
                        )
                    })?;
                    let tumor_mask = load_bool_mask_3d(&mask_arg, w * h * d)?;
                    let mut p: TumorVolume3dParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some([dx, dy, dz]) = resolved.voxel_um {
                        p.voxel_size_mm = [dx / 1000.0, dy / 1000.0, dz / 1000.0];
                    }
                    let rep = analyze_3d_tumor_volume(&vol, &tumor_mask, w, h, d, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.insert(
                            "calibrated".to_string(),
                            serde_json::Value::Bool(resolved.calibrated),
                        );
                        obj.insert(
                            "calibration_source".to_string(),
                            serde_json::Value::String(resolved.calibration_source),
                        );
                        if !resolved.calibrated {
                            obj.insert(
                                "physical_metrics".to_string(),
                                serde_json::json!({
                                    "status": "refused",
                                    "reason": resolved.refusal_reason.unwrap_or("uncalibrated_image"),
                                    "xy_um_per_px": resolved.xy_um_per_px,
                                    "z_spacing_um": null,
                                }),
                            );
                        }
                    }
                    ("tumor-3d", v)
                }
            };

            Ok(V2CommandOutput {
                assay: "preclinical".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: Some(PRECLINICAL_RUO_NOTICE.to_string()),
                result: val,
            })
        }

        V2AssayCommand::Biophysics {
            assay,
            input,
            data,
            params,
        } => {
            let (sub_name, inputs, prov, val) = match assay {
                BiophysicsAssayKind::FlimPhasor => {
                    let p: FlimPhasorParams = parse_json_arg_or_default(params.as_deref())?;
                    if let Some(data_arg) = data {
                        let d: FlimPhasorDataInput =
                            parse_json_arg(Some(&data_arg))?.ok_or_else(|| {
                                CliError::UsageOrSchema(
                                    "Invalid FLIM phasor --data JSON".to_string(),
                                )
                            })?;
                        let rep = analyze_flim_phasor(
                            &d.decay_stack,
                            d.time_bins,
                            d.width,
                            d.height,
                            d.reference_decay.as_deref(),
                            &p,
                        )?;
                        let v = strip_flim_phasor_maps(&rep)?;
                        ("flim-phasor", vec![data_arg], None, v)
                    } else if let Some(in_path) = input {
                        let (img, _, prov, _) = load_input_image(&in_path)?;
                        let (tb, w, h, stack_f32) = extract_t_stack_f32(&img, 0, 0)?;
                        let stack_f64: Vec<f64> = stack_f32.into_iter().map(f64::from).collect();
                        let rep = analyze_flim_phasor(&stack_f64, tb, w, h, None, &p)?;
                        let v = strip_flim_phasor_maps(&rep)?;
                        ("flim-phasor", vec![in_path], Some(prov), v)
                    } else {
                        return Err(CliError::UsageOrSchema(
                            "biophysics --assay flim-phasor requires --data <json> or --input <stack>"
                                .to_string(),
                        ));
                    }
                }
                BiophysicsAssayKind::FlimDecay => {
                    let data_arg = data.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "biophysics --assay flim-decay requires --data <{time_ns, counts}>"
                                .to_string(),
                        )
                    })?;
                    let d: FlimDecayInput = parse_json_arg(Some(&data_arg))?.ok_or_else(|| {
                        CliError::UsageOrSchema("Invalid FLIM decay --data JSON".to_string())
                    })?;
                    let p: FlimDecayParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = fit_flim_decay(&d.time_ns, &d.counts, &p)?;
                    (
                        "flim-decay",
                        vec![data_arg],
                        None,
                        serde_json::to_value(rep)?,
                    )
                }
                BiophysicsAssayKind::SmlmDbscan => {
                    let data_arg = data.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "biophysics --assay smlm-dbscan requires --data <SmlmLocalization[]>"
                                .to_string(),
                        )
                    })?;
                    let locs: Vec<SmlmLocalization> =
                        parse_json_arg(Some(&data_arg))?.ok_or_else(|| {
                            CliError::UsageOrSchema("Invalid SMLM localizations JSON".to_string())
                        })?;
                    let p: SmlmDbscanParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = analyze_smlm_dbscan(&locs, &p)?;
                    let mut v = serde_json::to_value(rep)?;
                    if let Some(obj) = v.as_object_mut() {
                        obj.remove("cluster_labels");
                    }
                    ("smlm-dbscan", vec![data_arg], None, v)
                }
                BiophysicsAssayKind::SmlmFrc => {
                    let data_arg = data.ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "biophysics --assay smlm-frc requires --data <SmlmLocalization[]>"
                                .to_string(),
                        )
                    })?;
                    let locs: Vec<SmlmLocalization> =
                        parse_json_arg(Some(&data_arg))?.ok_or_else(|| {
                            CliError::UsageOrSchema("Invalid SMLM localizations JSON".to_string())
                        })?;
                    let p: SmlmFrcParams = parse_json_arg_or_default(params.as_deref())?;
                    let rep = compute_smlm_frc(&locs, &p)?;
                    ("smlm-frc", vec![data_arg], None, serde_json::to_value(rep)?)
                }
            };

            Ok(V2CommandOutput {
                assay: "biophysics".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs,
                provenance: prov,
                ruo_notice: None,
                result: val,
            })
        }

        V2AssayCommand::OnnxRun {
            model,
            manifest,
            input,
            tensor,
            mode,
            params,
            target_height,
            target_width,
        } => {
            let model_bytes = fs::read(&model).map_err(|e| {
                CliError::FormatOrIo(format!(
                    "Failed to read ONNX model '{}': {e}",
                    model.display()
                ))
            })?;
            let manifest_obj: OnnxModelManifest =
                parse_json_arg(Some(&manifest))?.ok_or_else(|| {
                    CliError::UsageOrSchema("Invalid ONNX --manifest JSON".to_string())
                })?;

            // Explicit mandatory SPDX + constant-time SHA-256 verification before inference.
            // License or hash tampering triggers EXIT_INTEGRITY_BLOCKER (4).
            verify_model_manifest_and_bytes(&manifest_obj, &model_bytes)
                .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

            let loaded = load_onnx_tensor_or_image(input, tensor)?;
            let shape = loaded.shape;
            let input_nchw = loaded.data;
            let prov_opt = loaded.provenance;
            let input_label = loaded.label;

            let (sub_name, val) = match mode {
                OnnxRunMode::Raw => {
                    let exec = run_onnx_f32_nchw(&model_bytes, &manifest_obj, &input_nchw, shape)?;
                    let output_summaries: Vec<serde_json::Value> = exec
                        .outputs
                        .iter()
                        .map(|o| {
                            let (min, max) = if o.data.is_empty() {
                                (0.0f32, 0.0f32)
                            } else {
                                (
                                    o.data.iter().copied().fold(f32::INFINITY, f32::min),
                                    o.data.iter().copied().fold(f32::NEG_INFINITY, f32::max),
                                )
                            };
                            let mean = if o.data.is_empty() {
                                0.0
                            } else {
                                o.data.iter().map(|&v| f64::from(v)).sum::<f64>()
                                    / (o.data.len() as f64)
                            };
                            serde_json::json!({
                                "name": o.name,
                                "shape": o.shape,
                                "len": o.data.len(),
                                "min": min,
                                "max": max,
                                "mean": mean,
                                "sha256": f32_slice_sha256(&o.data),
                            })
                        })
                        .collect();
                    (
                        "raw",
                        serde_json::json!({
                            "verified": exec.verified,
                            "input_shape": exec.input_shape,
                            "outputs": output_summaries,
                        }),
                    )
                }
                OnnxRunMode::Stardist2d => {
                    let p: StarDist2DParams = parse_json_arg_or_default(params.as_deref())?;
                    let res =
                        run_stardist_2d_onnx(&model_bytes, &manifest_obj, &input_nchw, shape, &p)?;
                    let labels_sha256 = u32_slice_sha256(&res.segmentation.labels);
                    (
                        "stardist2d",
                        serde_json::json!({
                            "verified": res.verified,
                            "width": res.segmentation.width,
                            "height": res.segmentation.height,
                            "object_count": res.segmentation.object_count,
                            "n_rays": res.segmentation.n_rays,
                            "instances": res.segmentation.instances,
                            "labels_sha256": labels_sha256,
                        }),
                    )
                }
                OnnxRunMode::Microsam => {
                    let p: MicroSamParams = parse_json_arg_or_default(params.as_deref())?;
                    let res = run_microsam_onnx(
                        &model_bytes,
                        &manifest_obj,
                        &input_nchw,
                        shape,
                        target_height.unwrap_or(shape[2]),
                        target_width.unwrap_or(shape[3]),
                        &p,
                    )?;
                    let mask_sha256 = hash_bytes_sha256(&res.segmentation.mask);
                    (
                        "microsam",
                        serde_json::json!({
                            "verified": res.verified,
                            "width": res.segmentation.width,
                            "height": res.segmentation.height,
                            "object_count": res.segmentation.object_count,
                            "area_px": res.segmentation.area_px,
                            "centroid_x": res.segmentation.centroid_x,
                            "centroid_y": res.segmentation.centroid_y,
                            "bbox": res.segmentation.bbox,
                            "iou_confidence": res.segmentation.iou_confidence,
                            "mask_sha256": mask_sha256,
                        }),
                    )
                }
                OnnxRunMode::InstanSeg2d => {
                    let p: InstanSeg2DParams = parse_json_arg_or_default(params.as_deref())?;
                    let res =
                        run_instanseg_2d_onnx(&model_bytes, &manifest_obj, &input_nchw, shape, &p)?;
                    let labels_sha256 = u32_slice_sha256(&res.segmentation.labels);
                    (
                        "instanseg2d",
                        serde_json::json!({
                            "task": "instanseg_2d",
                            "verified": res.verified,
                            "width": res.segmentation.width,
                            "height": res.segmentation.height,
                            "object_count": res.segmentation.object_count,
                            "cell_object_count": res.segmentation.cell_object_count,
                            "instances": res.segmentation.instances,
                            "labels_sha256": labels_sha256,
                        }),
                    )
                }
                OnnxRunMode::Spotiflow2d => {
                    let p: Spotiflow2DParams = parse_json_arg_or_default(params.as_deref())?;
                    let res =
                        run_spotiflow_2d_onnx(&model_bytes, &manifest_obj, &input_nchw, shape, &p)?;
                    let labels_sha256 = u32_slice_sha256(&res.detection.labels);
                    (
                        "spotiflow2d",
                        serde_json::json!({
                            "task": "spotiflow_2d",
                            "verified": res.verified,
                            "width": res.detection.width,
                            "height": res.detection.height,
                            "object_count": res.detection.spot_count,
                            "spot_count": res.detection.spot_count,
                            "spots": res.detection.spots,
                            "labels_sha256": labels_sha256,
                        }),
                    )
                }
                OnnxRunMode::ImageToImage2d => {
                    validate_image_to_image_params(params.as_deref())?;
                    let res = run_image_to_image_2d_onnx(
                        &model_bytes,
                        &manifest_obj,
                        &input_nchw,
                        shape,
                    )?;
                    let restored_sha256 = f32_slice_sha256(&res.restored_plane);
                    (
                        "image-to-image-2d",
                        serde_json::json!({
                            "task": "image_to_image_2d",
                            "verified": res.verified,
                            "width": res.width,
                            "height": res.height,
                            "object_count": 0,
                            "restored_plane": res.restored_plane,
                            "restored_snr_delta_db": res.restored_snr_delta_db,
                            "restored_sha256": restored_sha256,
                        }),
                    )
                }
                OnnxRunMode::BoundaryWatershed2d => {
                    let p: BoundaryWatershed2DParams =
                        parse_json_arg_or_default(params.as_deref())?;
                    let res = run_boundary_watershed_2d_onnx(
                        &model_bytes,
                        &manifest_obj,
                        &input_nchw,
                        shape,
                        &p,
                    )?;
                    let labels_sha256 = u32_slice_sha256(&res.segmentation.labels);
                    (
                        "boundary-watershed-2d",
                        serde_json::json!({
                            "task": "boundary_watershed_2d",
                            "verified": res.verified,
                            "width": res.segmentation.width,
                            "height": res.segmentation.height,
                            "object_count": res.segmentation.object_count,
                            "instances": res.segmentation.instances,
                            "labels_sha256": labels_sha256,
                        }),
                    )
                }
            };

            Ok(V2CommandOutput {
                assay: "onnx-run".to_string(),
                sub_assay: Some(sub_name.to_string()),
                inputs: vec![model.to_string_lossy().to_string(), input_label],
                provenance: prov_opt,
                ruo_notice: None,
                result: val,
            })
        }
        V2AssayCommand::SimilarTissue {
            input,
            positive,
            negative,
            patch_size,
            clusters,
            brightfield,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let chs = extract_channel_planes_at(&img, 0, 0);
            let (w, h, owned): (usize, usize, Vec<Vec<f64>>) = if chs.is_empty() {
                let (w0, h0, g0) = extract_plane0_f32(&img)?;
                (w0, h0, vec![g0.into_iter().map(f64::from).collect()])
            } else {
                let (_, w0, h0, _) = chs[0];
                let list = chs
                    .into_iter()
                    .filter(|(_, cw, ch, _)| *cw == w0 && *ch == h0)
                    .map(|(_, _, _, d)| d)
                    .collect();
                (w0, h0, list)
            };
            let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
            let grid = extract_patch_embeddings(&refs, w, h, patch_size, brightfield, None)?;
            let pos: Vec<(f64, f64)> = parse_json_arg(Some(&positive))?
                .ok_or_else(|| CliError::UsageOrSchema("Invalid --positive JSON".to_string()))?;
            let neg: Vec<(f64, f64)> = parse_json_arg(negative.as_deref())?.unwrap_or_default();
            let sim = find_similar_tissue(&grid, &pos, &neg, 24)?;
            let pca = compute_embedding_pca_rgb(&grid, 42)?;
            let cl = if grid.tissue_patch_count >= clusters.max(2) {
                Some(cluster_patch_embeddings(&grid, clusters.max(2), 42)?)
            } else {
                None
            };
            Ok(V2CommandOutput {
                assay: "similar-tissue".to_string(),
                sub_assay: Some(grid.modality.clone()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: Some(PATHOLOGY_RUO_NOTICE.to_string()),
                result: serde_json::json!({
                    "grid_cols": grid.grid_cols,
                    "grid_rows": grid.grid_rows,
                    "patch_size": grid.patch_size,
                    "tissue_patch_count": grid.tissue_patch_count,
                    "mean_tissue_similarity": sim.mean_tissue_similarity,
                    "high_similarity_fraction": sim.high_similarity_fraction,
                    "top_matches": sim.top_matches,
                    "pca_explained_variance_ratio": pca.explained_variance_ratio,
                    "clusters": cl.map(|c| serde_json::json!({
                        "k": c.k,
                        "mean_intra_cosine": c.mean_intra_cosine,
                        "summaries": c.summaries,
                    })),
                }),
            })
        }
        V2AssayCommand::TumorMarginBands {
            input,
            polygon,
            edges,
            cells,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let poly: Vec<(f64, f64)> = parse_json_arg(Some(&polygon))?
                .ok_or_else(|| CliError::UsageOrSchema("Invalid --polygon JSON".to_string()))?;
            let edge_vals: Vec<f64> = parse_json_arg(Some(&edges))?
                .ok_or_else(|| CliError::UsageOrSchema("Invalid --edges JSON".to_string()))?;
            let cell_pts: Vec<LabeledCellPoint> = parse_json_arg(Some(&cells))?
                .ok_or_else(|| CliError::UsageOrSchema("Invalid --cells JSON".to_string()))?;
            let w = img.size_x as usize;
            let h = img.size_y as usize;
            let mask = rasterize_polygon_mask(&poly, w, h)?;
            let um = cli_um_per_px
                .or_else(|| valid_physical_calibration_um(&img.calibration).map(|(dx, _, _)| dx));
            let report =
                compute_tumor_margin_distance_bands(&mask, None, w, h, um, &edge_vals, &cell_pts)?;
            Ok(V2CommandOutput {
                assay: "tumor-margin-bands".to_string(),
                sub_assay: Some(report.calibration_status.clone()),
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: Some(PATHOLOGY_RUO_NOTICE.to_string()),
                result: serde_json::to_value(report)?,
            })
        }
        V2AssayCommand::RegisterSlides {
            fixed,
            moving,
            max_rotation_deg,
            rigid_only,
        } => {
            let (fimg, _, fprov, _) = load_input_image(&fixed)?;
            let (mimg, _, _, _) = load_input_image(&moving)?;
            let (fw, fh, fg) = extract_plane0_f32(&fimg)?;
            let (mw, mh, mg) = extract_plane0_f32(&mimg)?;
            let f64_f: Vec<f64> = fg.into_iter().map(f64::from).collect();
            let f64_m: Vec<f64> = mg.into_iter().map(f64::from).collect();
            let cfg = RegistrationConfig {
                max_rotation_deg,
                enable_nonrigid: !rigid_only,
                ..RegistrationConfig::default()
            };
            let tr = register_serial_slides(&[&f64_f], fw, fh, &[&f64_m], mw, mh, &cfg)?;
            let mut res_val = serde_json::to_value(tr)?;
            if let Some(obj) = res_val.as_object_mut() {
                obj.insert(
                    "ruo_notice".to_string(),
                    serde_json::Value::String(PATHOLOGY_RUO_NOTICE.to_string()),
                );
            }
            Ok(V2CommandOutput {
                assay: "register-slides".to_string(),
                sub_assay: Some(
                    if rigid_only {
                        "rigid"
                    } else {
                        "rigid_plus_nonrigid"
                    }
                    .to_string(),
                ),
                inputs: vec![fixed, moving],
                provenance: Some(fprov),
                ruo_notice: Some(PATHOLOGY_RUO_NOTICE.to_string()),
                result: res_val,
            })
        }
        V2AssayCommand::SmartWand {
            input,
            seeds,
            tolerance,
            edge_weight,
        } => {
            let (img, _, prov, _) = load_input_image(&input)?;
            let chs = extract_channel_planes_at(&img, 0, 0);
            let (w, h, owned): (usize, usize, Vec<Vec<f64>>) = if chs.is_empty() {
                let (w0, h0, g0) = extract_plane0_f32(&img)?;
                (w0, h0, vec![g0.into_iter().map(f64::from).collect()])
            } else {
                let (_, w0, h0, _) = chs[0];
                let list = chs
                    .into_iter()
                    .filter(|(_, cw, ch, _)| *cw == w0 && *ch == h0)
                    .map(|(_, _, _, d)| d)
                    .collect();
                (w0, h0, list)
            };
            let refs: Vec<&[f64]> = owned.iter().map(Vec::as_slice).collect();
            let seed_pts: Vec<(f64, f64)> = parse_json_arg(Some(&seeds))?
                .ok_or_else(|| CliError::UsageOrSchema("Invalid --seeds JSON".to_string()))?;
            let cfg = SmartWandConfig {
                tolerance,
                edge_weight,
                ..SmartWandConfig::default()
            };
            let res = run_smart_tissue_wand(&refs, w, h, &seed_pts, &cfg)?;
            let mut res_val = serde_json::to_value(res)?;
            if let Some(obj) = res_val.as_object_mut() {
                obj.insert(
                    "ruo_notice".to_string(),
                    serde_json::Value::String(PATHOLOGY_RUO_NOTICE.to_string()),
                );
            }
            Ok(V2CommandOutput {
                assay: "smart-wand".to_string(),
                sub_assay: None,
                inputs: vec![input],
                provenance: Some(prov),
                ruo_notice: Some(PATHOLOGY_RUO_NOTICE.to_string()),
                result: res_val,
            })
        }
    }
}

/// Return physically calibrated voxel spacing `(dx, dy, dz)` in micrometers ONLY when the
/// decoded image carries a recognized physical length unit (not unitless `"px"` / `""`)
/// and is not a unitless TIFF `ResolutionUnit=1` (`source == "tiff_resolution_none"`).
fn valid_physical_calibration_um(
    cal: &pixelogy_codecs::types::PhysicalCalibration,
) -> Option<(f64, Option<f64>, Option<f64>)> {
    let unit = cal.unit.trim().to_ascii_lowercase();
    if unit.is_empty()
        || matches!(
            unit.as_str(),
            "px" | "pixel" | "pixels" | "none" | "unknown"
        )
    {
        return None;
    }
    let src = cal.source.trim();
    if src.eq_ignore_ascii_case("tiff_resolution_none") || src.eq_ignore_ascii_case("uncalibrated")
    {
        return None;
    }
    let scale_to_um = match unit.as_str() {
        "um" | "\u{00b5}m" | "\u{03bc}m" | "micrometer" | "micrometers" | "micron" | "microns" => {
            1.0
        }
        "nm" | "nanometer" | "nanometers" => 1e-3,
        "mm" | "millimeter" | "millimeters" => 1e3,
        "cm" | "centimeter" | "centimeters" => 1e4,
        "m" | "meter" | "meters" => 1e6,
        "in" | "inch" | "inches" => 25_400.0,
        _ => return None,
    };
    let dx = cal
        .size_x
        .filter(|&v| v.is_finite() && v > 0.0)
        .map(|v| v * scale_to_um)?;
    let dy = cal
        .size_y
        .filter(|&v| v.is_finite() && v > 0.0)
        .map(|v| v * scale_to_um);
    let dz = cal
        .size_z
        .filter(|&v| v.is_finite() && v > 0.0)
        .map(|v| v * scale_to_um);
    Some((dx, dy, dz))
}

struct LoadedOnnxInput {
    shape: [usize; 4],
    data: Vec<f32>,
    provenance: Option<RawProvenance>,
    label: String,
}

fn load_onnx_tensor_or_image(
    input: Option<String>,
    tensor: Option<String>,
) -> Result<LoadedOnnxInput, CliError> {
    if let Some(t_arg) = tensor {
        let t: OnnxTensorInput = parse_json_arg(Some(&t_arg))?
            .ok_or_else(|| CliError::UsageOrSchema("Invalid ONNX --tensor JSON".to_string()))?;
        return Ok(LoadedOnnxInput {
            shape: t.shape,
            data: t.data,
            provenance: None,
            label: t_arg,
        });
    }
    if let Some(in_path) = input {
        let (img, _, prov, _) = load_input_image(&in_path)?;
        let chs = extract_channel_planes_at(&img, 0, 0);
        let (c, h, w, data): (usize, usize, usize, Vec<f32>) = if chs.is_empty() {
            let (w0, h0, g0) = extract_plane0_f32(&img)?;
            (1, h0, w0, g0)
        } else {
            let (_, w0, h0, _) = chs[0];
            let matching: Vec<&[f64]> = chs
                .iter()
                .filter(|(_, cw, ch, _)| *cw == w0 && *ch == h0)
                .map(|(_, _, _, d)| d.as_slice())
                .collect();
            let total = matching
                .len()
                .checked_mul(h0)
                .and_then(|ch| ch.checked_mul(w0))
                .ok_or_else(|| {
                    CliError::FormatOrIo(format!(
                        "ONNX tensor dimensions {}x{h0}x{w0} overflow addressable buffer size",
                        matching.len()
                    ))
                })?;
            let mut nchw = Vec::with_capacity(total);
            for slice in &matching {
                for &v in *slice {
                    nchw.push(v as f32);
                }
            }
            (matching.len(), h0, w0, nchw)
        };
        return Ok(LoadedOnnxInput {
            shape: [1, c, h, w],
            data,
            provenance: Some(prov),
            label: in_path,
        });
    }
    Err(CliError::UsageOrSchema(
        "ONNX execution requires either --input <image> or --tensor <json>".to_string(),
    ))
}

fn validate_image_to_image_params(params_raw: Option<&str>) -> Result<(), CliError> {
    if let Some(raw) = params_raw {
        let txt = read_text_arg(raw)?;
        let val: serde_json::Value = serde_json::from_str(&txt)?;
        if !val.is_object() {
            return Err(CliError::UsageOrSchema(
                "image_to_image_2d --params must be a valid JSON object".to_string(),
            ));
        }
    }
    Ok(())
}

fn parse_models_task_name(raw: &str) -> Result<OnnxSegmentationTask, CliError> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "stardist_2d" | "stardist2d" => Ok(OnnxSegmentationTask::StarDist2d),
        "microsam" | "microsam_mask" | "micro_sam_mask" => Ok(OnnxSegmentationTask::MicroSamMask),
        "instanseg_2d" | "instanseg2d" => Ok(OnnxSegmentationTask::InstanSeg2d),
        "spotiflow_2d" | "spotiflow2d" => Ok(OnnxSegmentationTask::Spotiflow2d),
        "image_to_image_2d" | "careamics_2d" | "careamics2d" => {
            Ok(OnnxSegmentationTask::ImageToImage2d)
        }
        "boundary_watershed_2d" | "panseg_2d" | "panseg2d" => {
            Ok(OnnxSegmentationTask::BoundaryWatershed2d)
        }
        other => Err(CliError::UsageOrSchema(format!(
            "Unsupported ONNX task '{other}'. Expected one of: stardist_2d, microsam, instanseg_2d, spotiflow_2d, image_to_image_2d, boundary_watershed_2d"
        ))),
    }
}

fn default_runtimes_dir() -> PathBuf {
    if let Ok(home) = std::env::var("HOME") {
        return PathBuf::from(home).join(".pixelogy").join("runtimes");
    }
    if let Ok(profile) = std::env::var("USERPROFILE") {
        return PathBuf::from(profile).join(".pixelogy").join("runtimes");
    }
    PathBuf::from(".pixelogy").join("runtimes")
}

fn platform_ort_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "macos")]
    {
        &["libonnxruntime.dylib"]
    }
    #[cfg(target_os = "linux")]
    {
        &["libonnxruntime.so"]
    }
    #[cfg(target_os = "windows")]
    {
        &["onnxruntime.dll", "libonnxruntime.dll"]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        &[
            "libonnxruntime.so",
            "libonnxruntime.dylib",
            "onnxruntime.dll",
        ]
    }
}

fn platform_ort_providers() -> Vec<String> {
    #[cfg(target_os = "macos")]
    {
        vec!["CoreML".to_string(), "CPU".to_string()]
    }
    #[cfg(target_os = "windows")]
    {
        vec![
            "DirectML".to_string(),
            "CUDA".to_string(),
            "CPU".to_string(),
        ]
    }
    #[cfg(target_os = "linux")]
    {
        vec!["CUDA".to_string(), "CPU".to_string()]
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        vec!["CPU".to_string()]
    }
}

pub fn inspect_cli_runtimes(runtimes_dir: &Path) -> Vec<CliRuntimeDescriptor> {
    let tier_a_tasks = vec![
        "stardist_2d".to_string(),
        "microsam".to_string(),
        "instanseg_2d".to_string(),
        "spotiflow_2d".to_string(),
        "image_to_image_2d".to_string(),
        "boundary_watershed_2d".to_string(),
    ];
    let tract = CliRuntimeDescriptor {
        id: "tract_onnx_cpu".to_string(),
        name: "tract-onnx (Built-in Pure-Rust CPU)".to_string(),
        tier: "tier_a_builtin".to_string(),
        license: "Apache-2.0 / MIT".to_string(),
        available: true,
        execution_providers: vec!["CPU".to_string()],
        supported_tasks: tier_a_tasks.clone(),
        library_path: None,
        library_sha256: None,
        sha256_verified: None,
        notes: "Built-in pure-Rust ONNX runtime supporting all Tier A 2D CNN tasks.".to_string(),
    };

    let mut tier_b_tasks = tier_a_tasks;
    tier_b_tasks.push("sam2_hvit_t".to_string());
    tier_b_tasks.push("cellseg3d_wnet3d".to_string());

    let mut lib_path = None;
    let mut lib_sha = None;
    let mut verified = None;
    let mut available = false;
    let mut notes = format!(
        "Opt-in external ONNX Runtime not found in {}.",
        runtimes_dir.display()
    );

    if runtimes_dir.is_dir() {
        for &cand in platform_ort_candidates() {
            let p = runtimes_dir.join(cand);
            if !p.is_file() {
                continue;
            }
            if let Ok(bytes) = fs::read(&p) {
                let actual_sha = hash_bytes_sha256(&bytes);
                lib_path = Some(p.to_string_lossy().to_string());
                lib_sha = Some(actual_sha.clone());
                let sidecar = [
                    runtimes_dir.join(format!("{cand}.sha256")),
                    runtimes_dir.join("onnxruntime.sha256"),
                ]
                .into_iter()
                .find_map(|s| fs::read_to_string(s).ok())
                .and_then(|txt| {
                    txt.split_whitespace()
                        .next()
                        .map(|tok| tok.trim().to_ascii_lowercase())
                })
                .filter(|h| h.len() == 64 && h.bytes().all(|b| b.is_ascii_hexdigit()));

                match sidecar {
                    Some(expected)
                        if constant_time_eq(actual_sha.as_bytes(), expected.as_bytes()) =>
                    {
                        verified = Some(true);
                        available = true;
                        notes = format!("Verified external ONNX Runtime ({cand}) available.");
                    }
                    Some(_) => {
                        verified = Some(false);
                        available = false;
                        notes =
                            format!("Blocked external ONNX Runtime ({cand}): SHA-256 mismatch.");
                    }
                    None => {
                        verified = Some(false);
                        available = false;
                        notes = format!(
                            "Detected external ONNX Runtime ({cand}) without .sha256 sidecar."
                        );
                    }
                }
                break;
            }
        }
    }

    let ort = CliRuntimeDescriptor {
        id: "ort_dynamic_gpu".to_string(),
        name: "ONNX Runtime (Opt-in External GPU/CPU)".to_string(),
        tier: "tier_b_opt_in".to_string(),
        license: "MIT".to_string(),
        available,
        execution_providers: platform_ort_providers(),
        supported_tasks: tier_b_tasks,
        library_path: lib_path,
        library_sha256: lib_sha,
        sha256_verified: verified,
        notes,
    };

    vec![tract, ort]
}

fn build_models_task_params(
    task: OnnxSegmentationTask,
    params_raw: Option<&str>,
    target_height: Option<usize>,
    target_width: Option<usize>,
) -> Result<OnnxSegmentationParams, CliError> {
    let mut bundle = OnnxSegmentationParams {
        target_height,
        target_width,
        ..OnnxSegmentationParams::default()
    };
    let Some(raw) = params_raw else {
        return Ok(bundle);
    };
    let txt = read_text_arg(raw)?;
    match task {
        OnnxSegmentationTask::StarDist2d => {
            bundle.stardist = Some(serde_json::from_str::<StarDist2DParams>(&txt)?);
        }
        OnnxSegmentationTask::MicroSamMask => {
            bundle.microsam = Some(serde_json::from_str::<MicroSamParams>(&txt)?);
        }
        OnnxSegmentationTask::InstanSeg2d => {
            bundle.instanseg = Some(serde_json::from_str::<InstanSeg2DParams>(&txt)?);
        }
        OnnxSegmentationTask::Spotiflow2d => {
            bundle.spotiflow = Some(serde_json::from_str::<Spotiflow2DParams>(&txt)?);
        }
        OnnxSegmentationTask::BoundaryWatershed2d => {
            bundle.boundary_watershed =
                Some(serde_json::from_str::<BoundaryWatershed2DParams>(&txt)?);
        }
        OnnxSegmentationTask::ImageToImage2d => {
            let val: serde_json::Value = serde_json::from_str(&txt)?;
            if !val.is_object() {
                return Err(CliError::UsageOrSchema(
                    "image_to_image_2d --params must be a valid JSON object".to_string(),
                ));
            }
        }
        OnnxSegmentationTask::Nuclei25dOrthoStitch
        | OnnxSegmentationTask::Nuclei3dBoundaryOffset
        | OnnxSegmentationTask::Spotiflow3d
        | OnnxSegmentationTask::ImageToImage3d
        | OnnxSegmentationTask::Sam2InteractivePrompt
        | OnnxSegmentationTask::GelBands2d
        | OnnxSegmentationTask::ScratchWound2d
        | OnnxSegmentationTask::VirtualStain2d
        | OnnxSegmentationTask::TrackastraLink => {
            return Err(CliError::UsageOrSchema(format!(
                "ONNX task '{task:?}' is not supported by the 2D `models run` parameter bundle; use its dedicated 3D/interactive/specialist pipeline"
            )));
        }
    }
    Ok(bundle)
}

pub fn run_models_command(
    action: ModelsAction,
    json_mode: bool,
) -> Result<(String, i32), CliError> {
    match action {
        ModelsAction::ListRuntimes { runtimes_dir } => {
            let dir = runtimes_dir.unwrap_or_else(default_runtimes_dir);
            let runtimes = inspect_cli_runtimes(&dir);
            let text = if json_mode {
                serde_json::to_string_pretty(&runtimes)?
            } else {
                runtimes
                    .iter()
                    .map(|r| {
                        format!(
                            "{:<18} available={:<5} providers={:?} tasks={}",
                            r.id,
                            r.available,
                            r.execution_providers,
                            r.supported_tasks.len()
                        )
                    })
                    .collect::<Vec<_>>()
                    .join("\n")
            };
            Ok((text, EXIT_OK))
        }
        ModelsAction::Validate { manifest } => {
            let txt = read_text_arg(&manifest)?;
            let m: OnnxModelManifest = serde_json::from_str(&txt)?;
            let report = validate_model_manifest(&m);
            let code = if report.valid {
                EXIT_OK
            } else {
                EXIT_INTEGRITY_BLOCKER
            };
            let text = if json_mode {
                serde_json::to_string_pretty(&report)?
            } else if report.valid {
                format!("Manifest '{}' PASSED SPDX & provenance firewall.", m.id)
            } else {
                format!(
                    "Manifest '{}' BLOCKED by SPDX & provenance firewall: {}",
                    m.id,
                    report.reasons.join("; ")
                )
            };
            Ok((text, code))
        }
        ModelsAction::Run {
            model,
            manifest,
            task,
            input,
            tensor,
            params,
            target_height,
            target_width,
        } => {
            let parsed_task = parse_models_task_name(&task)?;
            let model_bytes = fs::read(&model).map_err(|e| {
                CliError::FormatOrIo(format!(
                    "Failed to read ONNX model '{}': {e}",
                    model.display()
                ))
            })?;
            let manifest_txt = read_text_arg(&manifest)?;
            let manifest_obj: OnnxModelManifest = serde_json::from_str(&manifest_txt)?;

            verify_model_manifest_and_bytes(&manifest_obj, &model_bytes)
                .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

            let loaded = load_onnx_tensor_or_image(input, tensor)?;
            let bundle = build_models_task_params(
                parsed_task,
                params.as_deref(),
                target_height,
                target_width,
            )?;
            let result = run_onnx_segmentation_from_bytes(
                &model_bytes,
                &manifest_obj,
                parsed_task,
                &loaded.data,
                loaded.shape,
                &bundle,
            )?;

            let text = if json_mode {
                serde_json::to_string_pretty(&result)?
            } else {
                format!(
                    "ONNX task={:?} model={} ({}x{}): objects={} spots={} restored={}",
                    result.task,
                    result.verified.model_id,
                    result.width,
                    result.height,
                    result.object_count,
                    result.spots.len(),
                    result.restored_plane.is_some()
                )
            };
            Ok((text, EXIT_OK))
        }
    }
}

fn strip_flim_phasor_maps(
    rep: &pixelogy_engine::biophysics::FlimPhasorReport,
) -> Result<serde_json::Value, CliError> {
    let mut v = serde_json::to_value(rep)?;
    if let Some(obj) = v.as_object_mut() {
        for key in [
            "g_map",
            "s_map",
            "tau_phi_map_ns",
            "tau_m_map_ns",
            "semicircle_dist_map",
            "intensity_map",
            "valid_mask",
        ] {
            obj.remove(key);
        }
        if let Some(two) = obj.get_mut("two_component").and_then(|x| x.as_object_mut()) {
            for key in [
                "component1_fraction_map",
                "component1_molar_fraction_map",
                "tie_line_distance_map",
            ] {
                two.remove(key);
            }
        }
    }
    Ok(v)
}

fn parse_csv_f64(csv: &str) -> Result<Vec<f64>, CliError> {
    let mut out = Vec::new();
    for tok in csv.split(',') {
        let trimmed = tok.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: f64 = trimmed.parse().map_err(|e| {
            CliError::UsageOrSchema(format!("Invalid numeric value '{trimmed}': {e}"))
        })?;
        if !val.is_finite() {
            return Err(CliError::UsageOrSchema(format!(
                "Non-finite numeric value '{trimmed}'"
            )));
        }
        out.push(val);
    }
    if out.is_empty() {
        return Err(CliError::UsageOrSchema(
            "Expected at least one comma-separated numeric value".to_string(),
        ));
    }
    Ok(out)
}
