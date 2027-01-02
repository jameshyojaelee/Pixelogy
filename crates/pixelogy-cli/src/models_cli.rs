//! ONNX model registry, secure HTTPS pull/verify/remove, ONNX Runtime staging,
//! BioImage.IO RDF/ZIP importer, ORT+tract execution router for all 15 ONNX tasks,
//! and neural assay inference helpers for `pixelogy-hpc`.

use crate::exit_codes::{CliError, EXIT_INTEGRITY_BLOCKER, EXIT_OK};
use clap::{Subcommand, ValueEnum};
use flate2::read::GzDecoder;
use pixelogy_engine::onnx::{
    blend_image_to_image_tiles, blend_image_to_image_tiles_3d, constant_time_eq,
    crop_onnx_outputs_2d, decode_boundary_watershed_2d, decode_boundary_watershed_2d_with_interior,
    decode_instanseg_2d, decode_microsam_mask, decode_nuclei_3d_boundary_offset,
    decode_sam2_prompt, decode_spotiflow_2d_with_params, decode_spotiflow_3d, decode_stardist_2d,
    estimate_snr_delta_db, is_safe_model_id, maybe_normalize_nchw_input, normalize_nchw_percentile,
    parse_bioimageio_rdf_yaml, plan_overlap_tiles, plan_overlap_tiles_3d, reflect_pad_nchw_2d,
    run_onnx_f32_ncdhw, run_onnx_f32_nchw, segment_3d_25d_ortho_stitch, stitch_tile_instances,
    stitch_tile_instances_3d, validate_bioimageio_relative_onnx_source, validate_model_manifest,
    verify_model_manifest_and_bytes, BioImageIoRdfSummary, BoundaryWatershed2DParams,
    CompiledTractNchwPlan, ImageToImageTile, ImageToImageTile3d, InstanSeg2DParams, MicroSamParams,
    Nuclei3dBoundaryOffsetParams, OnnxModelManifest, OnnxSegmentationParams, OnnxSegmentationTask,
    OnnxTensorOutput, OrthoStitchParams, Sam2PromptParams, Spotiflow2DParams, Spotiflow3dParams,
    StarDist2DParams, TileInstanceLabels, TileInstanceLabels3d, VerifiedModelDigest,
    MAX_ONNX_3D_VOXELS, MAX_ONNX_BATCH_CHANNELS,
};
use pixelogy_engine::provenance::{bytes_to_hex, hash_bytes_sha256};
use pixelogy_ort::{
    default_runtimes_dir as ort_default_runtimes_dir, pinned_ort_release_registry,
    platform_ort_dylib_candidates, probe_ort_runtime, resolve_pinned_ort_release_for_host,
    verify_ort_runtime_in_dir, NamedInputTensor, OrtExecutionProviderPreference, OrtRuntimeReport,
    OrtSessionPool, PinnedOrtReleaseSpec,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{self, File, OpenOptions};
use std::io::{Cursor, Read, Write};
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};

/// Maximum single ONNX model binary size (1 GiB).
pub const MAX_CLI_MODEL_BYTES: u64 = 1024 * 1024 * 1024;
/// Maximum ONNX Runtime archive/library download size (2 GiB).
pub const MAX_CLI_RUNTIME_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Maximum BioImage.IO RDF YAML file size (1 MiB).
pub const MAX_BIOIMAGEIO_YAML_BYTES: u64 = 1024 * 1024;
const MAX_DOWNLOAD_REDIRECT_HOPS: usize = 5;
const MAX_REDIRECT_HEADER_BYTES: u64 = 64 * 1024;
/// Default official Pixelogy models mirror on Hugging Face.
pub const PIXELOGY_MODELS_HF_BASE: &str = "https://huggingface.co/jameshyojaelee/pixelogy-models";
/// Immutable Hugging Face commit SHA pinning all 16 verified v1 model packs.
pub const PIXELOGY_MODELS_HF_COMMIT_SHA: &str = "9a3455f9e03124e1d53ecef528d6839fa35ae121";
/// Default Microsoft ONNX Runtime release version for `install-runtime`.
pub const DEFAULT_ORT_VERSION: &str = "1.20.1";

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

const ALLOWED_MODEL_URL_PREFIXES: &[&str] = &[
    "https://huggingface.co/",
    "https://cdn-lfs.hf.co/",
    "https://cdn-lfs-us-1.hf.co/",
    "https://cas-bridge.xethub.hf.co/",
    "https://github.com/jameshyojaelee/Pixelogy/releases/download/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
];

const ALLOWED_RUNTIME_URL_PREFIXES: &[&str] = &[
    "https://github.com/microsoft/onnxruntime/releases/download/",
    "https://objects.githubusercontent.com/",
    "https://release-assets.githubusercontent.com/",
    "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/",
    "https://huggingface.co/jameshyojaelee/pixelogy-models/",
    "https://cdn-lfs.hf.co/",
    "https://cdn-lfs-us-1.hf.co/",
    "https://cas-bridge.xethub.hf.co/",
];

/// Execution backend selector for ONNX inference.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum OnnxBackendChoice {
    /// Use verified `pixelogy-ort` when installed; fall back cleanly to built-in `tract-onnx`.
    #[default]
    Auto,
    /// Require verified `pixelogy-ort` (CoreML / DirectML / CUDA / CPU).
    Ort,
    /// Use built-in pure-Rust `tract-onnx` CPU runtime.
    Tract,
}

/// Classical vs neural analysis engine selector for quantification & V2 assays.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum AnalysisEngine {
    #[default]
    Classical,
    Neural,
    #[value(name = "neural-25d", alias = "neural_25d")]
    Neural25d,
    #[value(name = "neural-3d", alias = "neural_3d")]
    Neural3d,
    Auto,
}

/// Curated first-party MIT and verified permissive community model catalog entry.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CuratedModelEntry {
    pub id: String,
    pub name: String,
    pub version: String,
    pub first_party: bool,
    pub license: String,
    pub spdx_id: String,
    pub commercial_safe: bool,
    pub task: String,
    pub tier: String,
    pub size_mb: f64,
    pub download_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decoder_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_before_url: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview_after_url: Option<String>,
    #[serde(default)]
    pub requires_user_weights: bool,
    pub source_url: String,
    pub expected_sha256: Option<String>,
    pub training_datasets: Vec<String>,
    pub citation: String,
    pub notes: String,
}

/// Catalog listing entry augmented with local installation state in `~/.pixelogy/models/`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelListItem {
    #[serde(flatten)]
    pub entry: CuratedModelEntry,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_verified: Option<bool>,
}

/// Verification report emitted by `pixelogy-hpc models verify <id>`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelVerifyReport {
    pub model_id: String,
    pub valid: bool,
    pub onnx_path: String,
    pub manifest_path: String,
    pub byte_len: u64,
    pub sha256: String,
    pub spdx_id: String,
    pub reasons: Vec<String>,
}

/// Resolve default per-user `~/.pixelogy/models` directory.
pub fn default_models_dir() -> PathBuf {
    #[cfg(unix)]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.trim().is_empty() {
                return PathBuf::from(home).join(".pixelogy").join("models");
            }
        }
    }
    #[cfg(windows)]
    {
        if let Ok(profile) = std::env::var("USERPROFILE") {
            if !profile.trim().is_empty() {
                return PathBuf::from(profile).join(".pixelogy").join("models");
            }
        }
    }
    PathBuf::from(".pixelogy").join("models")
}

/// Check whether air-gapped offline mode is active via CLI flag or environment variable.
pub fn is_airgapped_active(flag: bool) -> bool {
    if flag {
        return true;
    }
    for var in [
        "PIXELOGY_AIRGAPPED",
        "PIXELOGY_PRIVACY_TIER",
        "PIXELOGY_PRIVACY_MODE",
    ] {
        if let Ok(val) = std::env::var(var) {
            let norm = val.trim().to_ascii_lowercase().replace('-', "_");
            if matches!(
                norm.as_str(),
                "1" | "true" | "yes" | "airgapped" | "airgapped_local_only" | "strict_offline"
            ) {
                return true;
            }
        }
    }
    false
}

/// Return curated first-party MIT and verified permissive community models.
pub fn curated_model_catalog() -> Vec<CuratedModelEntry> {
    let hf = PIXELOGY_MODELS_HF_BASE;
    let base = format!("{hf}/resolve/{PIXELOGY_MODELS_HF_COMMIT_SHA}/v1");
    vec![
        // --- Track A: 8 First-Party MIT Native Models (commit-pinned + SHA-256) ---
        CuratedModelEntry {
            id: "pixelogy-nuclei-2d-fluo".to_string(),
            name: "Pixelogy Nuclei 2D Fluorescence (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "instanseg_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 6.72,
            download_url: format!("{base}/pixelogy-nuclei-2d-fluo/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-nuclei-2d-fluo/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-nuclei-2d-fluo/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-nuclei-2d-fluo/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "238eb70f1886c97074d97d907d0d2ba61bb674333f6b103ccfebef3a9c2e5db0".to_string(),
            ),
            training_datasets: vec![
                "Broad BBBC038 fluorescence train split (CC0-1.0)".to_string(),
                "Broad BBBC039 train wells (CC0-1.0)".to_string(),
                "Broad BBBC020 train split (CC0-1.0)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 2D fluorescence nuclei segmentation model for DAPI/Hoechst stacks."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-nuclei-2d-brightfield".to_string(),
            name: "Pixelogy Nuclei 2D Brightfield H&E/IHC (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "instanseg_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 6.73,
            download_url: format!("{base}/pixelogy-nuclei-2d-brightfield/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-nuclei-2d-brightfield/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!(
                "{base}/pixelogy-nuclei-2d-brightfield/preview_before.png"
            )),
            preview_after_url: Some(format!(
                "{base}/pixelogy-nuclei-2d-brightfield/preview_after.png"
            )),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "a7c104399e42c896e1e428ac3fb0edcfde9246f469bce281739eab889f8e9dc5".to_string(),
            ),
            training_datasets: vec![
                "Broad BBBC038 brightfield H&E train split (CC0-1.0)".to_string(),
                "DeepLIIF paired brightfield IHC train split (CC-BY-4.0)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 2D brightfield RGB nuclei segmentation model for H&E and IHC scoring (RUO)."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-nuclei-3d".to_string(),
            name: "Pixelogy Nuclei 3D Anisotropic ResUNet (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "nuclei_3d_boundary_offset".to_string(),
            tier: "tier_b_gpu_ort".to_string(),
            size_mb: 8.76,
            download_url: format!("{base}/pixelogy-nuclei-3d/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-nuclei-3d/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-nuclei-3d/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-nuclei-3d/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "1044227ec945a357570d8ce6e83176fd4fdd29351a57cb6f19f598a21cc294a7".to_string(),
            ),
            training_datasets: vec![
                "Broad BBBC024 3D synthetic nuclei train split (CC0-1.0)".to_string(),
                "Physics-based anisotropic 3D nuclear cluster generator (MIT)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 3D anisotropic boundary+offset nuclear instance segmentation model."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-cells-2d-dual".to_string(),
            name: "Pixelogy Dual-Head Cells & Nuclei 2D (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "instanseg_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 6.73,
            download_url: format!("{base}/pixelogy-cells-2d-dual/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-cells-2d-dual/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-cells-2d-dual/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-cells-2d-dual/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "0e1852833d579b59917b3209db48dceb8e4954bb23e3948e08c842d6061d86af".to_string(),
            ),
            training_datasets: vec![
                "Broad BBBC020 paired cells and nuclei train split (CC0-1.0)".to_string(),
                "Physics-based paired cytoplasm and nuclei generator (MIT)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT dual-head MobileUNetV2 joint nuclei and whole-cell segmentation model."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-scratch-2d".to_string(),
            name: "Pixelogy Scratch Wound 2D Mask (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "scratch_wound_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 4.23,
            download_url: format!("{base}/pixelogy-scratch-2d/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-scratch-2d/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-scratch-2d/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-scratch-2d/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "80c222e03b79f13652345b6255dfd2dff57c967ebc5c9416674958b08a8fce47".to_string(),
            ),
            training_datasets: vec![
                "ScratchSeg phase-contrast wound assay train split (CC-BY-4.0)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 2D scratch-wound gap segmentation model.".to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-virtual-dapi-2d".to_string(),
            name: "Pixelogy Virtual DAPI Stain Predictor 2D (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "virtual_stain_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 4.23,
            download_url: format!("{base}/pixelogy-virtual-dapi-2d/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-virtual-dapi-2d/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!(
                "{base}/pixelogy-virtual-dapi-2d/preview_before.png"
            )),
            preview_after_url: Some(format!("{base}/pixelogy-virtual-dapi-2d/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "9fe8a4b705b3f4b2b6bb10299c2b402617812f1a24f4a2c0dbedfba5ab3cb4c9".to_string(),
            ),
            training_datasets: vec![
                "DeepLIIF paired brightfield IHC to DAPI train split (CC-BY-4.0)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT virtual DAPI nuclear fluorescence prediction from brightfield/phase."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-gel-bands-2d".to_string(),
            name: "Pixelogy Gel & Western Blot Bands 2D (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "gel_bands_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 4.23,
            download_url: format!("{base}/pixelogy-gel-bands-2d/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-gel-bands-2d/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-gel-bands-2d/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-gel-bands-2d/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "73b9ad2ac8ad6dd60d449ffc558c53b84eb0dafe62fb151e9ca3b7f56c7ed4c7".to_string(),
            ),
            training_datasets: vec![
                "Physics-based synthetic Western blot and agarose gel generator (MIT)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 2D electrophoresis gel and Western blot band detector."
                .to_string(),
        },
        CuratedModelEntry {
            id: "pixelogy-denoise-2d".to_string(),
            name: "Pixelogy Self-Supervised 2D Fluorescence Denoiser (MIT)".to_string(),
            version: "0.3.0".to_string(),
            first_party: true,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "image_to_image_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 5.44,
            download_url: format!("{base}/pixelogy-denoise-2d/model.onnx"),
            manifest_url: Some(format!("{base}/pixelogy-denoise-2d/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: Some(format!("{base}/pixelogy-denoise-2d/preview_before.png")),
            preview_after_url: Some(format!("{base}/pixelogy-denoise-2d/preview_after.png")),
            requires_user_weights: false,
            source_url: hf.to_string(),
            expected_sha256: Some(
                "832a0ed46a49460340454e01e5a727d86248e7591069bc7925e3c04476ed7fc5".to_string(),
            ),
            training_datasets: vec![
                "Self-supervised Poisson-Gaussian fluorescence corpus (CC0-1.0)".to_string(),
                "Broad BBBC039 low-SNR fluorescence train split (CC0-1.0)".to_string(),
            ],
            citation: "Pixelogy Project, First-Party Permissive Bio-Imaging Model Suite (MIT)."
                .to_string(),
            notes: "First-party MIT 2D image-to-image fluorescence denoising model (5.44 MB FP32 / 2.76 MB FP16)."
                .to_string(),
        },
        // --- Track B: 8 Verified Permissive Upstream Models (commit-pinned + SHA-256) ---
        CuratedModelEntry {
            id: "meta-sam2-hvit-tiny-onnx".to_string(),
            name: "Meta SAM 2.1 Hiera-Tiny Interactive (Apache-2.0 Encoder + Decoder)".to_string(),
            version: "2.1.0".to_string(),
            first_party: false,
            license: "Apache License 2.0".to_string(),
            spdx_id: "Apache-2.0".to_string(),
            commercial_safe: true,
            task: "sam2_interactive_prompt".to_string(),
            tier: "tier_b_gpu_ort".to_string(),
            size_mb: 120.09,
            download_url: format!("{base}/meta-sam2-hvit-tiny-onnx/sam2.1_hiera_tiny_encoder.onnx"),
            manifest_url: Some(format!("{base}/meta-sam2-hvit-tiny-onnx/manifest.json")),
            decoder_url: Some(format!(
                "{base}/meta-sam2-hvit-tiny-onnx/sam2.1_hiera_tiny_decoder.onnx"
            )),
            decoder_sha256: Some(
                "e7fad40f7db6fa3173c70ae551ddee65a61015fbb50bc7ba0f697337a771b1dd".to_string(),
            ),
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/facebookresearch/sam2".to_string(),
            expected_sha256: Some(
                "9f5072564f5c3568d429b940595f2bf49d7b5aa6ddf00bc0208f29c43da77309".to_string(),
            ),
            training_datasets: vec!["Meta SA-1B (Apache-2.0 weights)".to_string()],
            citation: "Ravi et al., SAM 2, ICLR 2025.".to_string(),
            notes: "Verified permissive Apache-2.0 interactive prompt segmentation model (encoder 104.32 MB + decoder 15.78 MB)."
                .to_string(),
        },
        CuratedModelEntry {
            id: "spotiflow-2d-synth-complex-onnx".to_string(),
            name: "Spotiflow 2D Synthetic Complex Puncta (BSD-3-Clause)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "BSD 3-Clause License".to_string(),
            spdx_id: "BSD-3-Clause".to_string(),
            commercial_safe: true,
            task: "spotiflow_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 36.15,
            download_url: format!("{base}/spotiflow-2d-synth-complex-onnx/model.onnx"),
            manifest_url: Some(format!("{base}/spotiflow-2d-synth-complex-onnx/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/weigertlab/spotiflow".to_string(),
            expected_sha256: Some(
                "0d30c0824d4a59e238377d2e167e66821b92aa2241b24205722418424e0c0ac0".to_string(),
            ),
            training_datasets: vec!["Synthetic multi-SNR PSF spots (BSD-3-Clause)".to_string()],
            citation: "Dominguez Mantes et al., Spotiflow, Nature Methods (2025).".to_string(),
            notes: "Verified permissive BSD-3-Clause subpixel 2D puncta detector.".to_string(),
        },
        CuratedModelEntry {
            id: "spotiflow-2d-hybiss-onnx".to_string(),
            name: "Spotiflow 2D HybISS Spatial Transcriptomics Spots (BSD-3-Clause)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "BSD 3-Clause License".to_string(),
            spdx_id: "BSD-3-Clause".to_string(),
            commercial_safe: true,
            task: "spotiflow_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 36.15,
            download_url: format!("{base}/spotiflow-2d-hybiss-onnx/model.onnx"),
            manifest_url: Some(format!("{base}/spotiflow-2d-hybiss-onnx/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/weigertlab/spotiflow".to_string(),
            expected_sha256: Some(
                "6a7f5dfe2e8a9027ed5ea9c4925d3d46e5e2bdb91f6b115791173caf989414ac".to_string(),
            ),
            training_datasets: vec!["Spotiflow Zenodo 14914082 HybISS (BSD-3-Clause)".to_string()],
            citation: "Dominguez Mantes et al., Spotiflow, Nature Methods (2025).".to_string(),
            notes: "Verified permissive BSD-3-Clause subpixel 2D HybISS spot detector.".to_string(),
        },
        CuratedModelEntry {
            id: "spotiflow-3d-synth-onnx".to_string(),
            name: "Spotiflow 3D Volumetric Puncta (BSD-3-Clause)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "BSD 3-Clause License".to_string(),
            spdx_id: "BSD-3-Clause".to_string(),
            commercial_safe: true,
            task: "spotiflow_3d".to_string(),
            tier: "tier_b_gpu_ort".to_string(),
            size_mb: 108.49,
            download_url: format!("{base}/spotiflow-3d-synth-onnx/model.onnx"),
            manifest_url: Some(format!("{base}/spotiflow-3d-synth-onnx/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/weigertlab/spotiflow".to_string(),
            expected_sha256: Some(
                "040b09c0fe852229d5576d2457adfa1d03041a98c5e526ef8db9222c77c6e91e".to_string(),
            ),
            training_datasets: vec!["Synthetic 3D PSF spots (BSD-3-Clause)".to_string()],
            citation: "Dominguez Mantes et al., Spotiflow, Nature Methods (2025).".to_string(),
            notes: "Verified permissive BSD-3-Clause sub-voxel 3D puncta detector.".to_string(),
        },
        CuratedModelEntry {
            id: "stardist-2d-versatile-fluo-onnx".to_string(),
            name: "StarDist 2D Versatile Fluorescence (BSD-3-Clause)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "BSD 3-Clause License".to_string(),
            spdx_id: "BSD-3-Clause".to_string(),
            commercial_safe: true,
            task: "stardist_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 5.45,
            download_url: format!("{base}/stardist-2d-versatile-fluo-onnx/model.onnx"),
            manifest_url: Some(format!("{base}/stardist-2d-versatile-fluo-onnx/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/stardist/stardist".to_string(),
            expected_sha256: Some(
                "14e5a15548a283c8f297a9ad00f626549ab16ffc3ca66e913a7fd9f32802f1f7".to_string(),
            ),
            training_datasets: vec!["DSB 2018 fluorescence subset (CC0)".to_string()],
            citation: "Schmidt et al., Cell Detection with Star-convex Polygons, MICCAI 2018."
                .to_string(),
            notes: "Verified permissive BSD-3-Clause 2D fluorescence nuclei model.".to_string(),
        },
        CuratedModelEntry {
            id: "instanseg-2d-brightfield-nuclei-onnx".to_string(),
            name: "InstanSeg 2D Brightfield Nuclei (Apache-2.0)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "Apache License 2.0".to_string(),
            spdx_id: "Apache-2.0".to_string(),
            commercial_safe: true,
            task: "instanseg_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 14.58,
            download_url: format!("{base}/instanseg-2d-brightfield-nuclei-onnx/model.onnx"),
            manifest_url: Some(format!(
                "{base}/instanseg-2d-brightfield-nuclei-onnx/manifest.json"
            )),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/instanseg/instanseg".to_string(),
            expected_sha256: Some(
                "9bddb8e891d3ee83f127c2e3fc5b998fd75aee3cd3ee7aa1a6477c4e21c9ea97".to_string(),
            ),
            training_datasets: vec![
                "TNBC 2018 (CC-BY-4.0)".to_string(),
                "NuInsSeg (CC-BY-4.0)".to_string(),
            ],
            citation: "Goldsborough et al., InstanSeg, arXiv:2408.15954 (2024).".to_string(),
            notes: "Verified permissive Apache-2.0 brightfield nuclei instance segmentation model."
                .to_string(),
        },
        CuratedModelEntry {
            id: "instanseg-2d-single-channel-nuclei-onnx".to_string(),
            name: "InstanSeg 2D Fluorescence Nuclei (Apache-2.0)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "Apache License 2.0".to_string(),
            spdx_id: "Apache-2.0".to_string(),
            commercial_safe: true,
            task: "instanseg_2d".to_string(),
            tier: "tier_a_tract".to_string(),
            size_mb: 14.58,
            download_url: format!("{base}/instanseg-2d-single-channel-nuclei-onnx/model.onnx"),
            manifest_url: Some(format!(
                "{base}/instanseg-2d-single-channel-nuclei-onnx/manifest.json"
            )),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/instanseg/instanseg".to_string(),
            expected_sha256: Some(
                "dd973876fee103dda0735e8958f76d585909e1d874eb2401acef8c4491e0ea73".to_string(),
            ),
            training_datasets: vec![
                "CPDMI 2023 (CC-BY-4.0)".to_string(),
                "DSB 2018 (CC0)".to_string(),
                "BSST265 (CC0)".to_string(),
            ],
            citation: "Goldsborough et al., InstanSeg, arXiv:2408.15954 (2024).".to_string(),
            notes: "Verified permissive Apache-2.0 fluorescence nuclei instance segmentation model."
                .to_string(),
        },
        CuratedModelEntry {
            id: "cellseg3d-wnet3d-onnx".to_string(),
            name: "CellSeg3D WNet3D Lightsheet/Confocal (MIT)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "MIT License".to_string(),
            spdx_id: "MIT".to_string(),
            commercial_safe: true,
            task: "volume_3d_ort".to_string(),
            tier: "tier_b_gpu_ort".to_string(),
            size_mb: 391.71,
            download_url: format!("{base}/cellseg3d-wnet3d-onnx/model.onnx"),
            manifest_url: Some(format!("{base}/cellseg3d-wnet3d-onnx/manifest.json")),
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: false,
            source_url: "https://github.com/AdaptiveMotorControlLab/CellSeg3D".to_string(),
            expected_sha256: Some(
                "5e1d0a108b68f4ee3cfe670598d95b8b91965c37347ef9b45d6b7185e32acdd5".to_string(),
            ),
            training_datasets: vec![
                "mesoSPIM Whole-Brain Zenodo 11095111 (CC-BY-4.0)".to_string(),
            ],
            citation: "Achard et al., CellSeg3D, eLife 2025.".to_string(),
            notes: "Verified permissive MIT 3D lightsheet/confocal WNet3D cell segmentation model."
                .to_string(),
        },
        // --- Unhosted BYO-ONNX Templates (user-supplied weights + SHA-256) ---
        CuratedModelEntry {
            id: "trackastra-byo-clean-onnx".to_string(),
            name: "Trackastra Cell Tracking Transformer (BYO-ONNX Template)".to_string(),
            version: "1.0.0".to_string(),
            first_party: false,
            license: "BSD 3-Clause License".to_string(),
            spdx_id: "BSD-3-Clause".to_string(),
            commercial_safe: true,
            task: "trackastra_link".to_string(),
            tier: "tier_b_gpu_ort".to_string(),
            size_mb: 40.0,
            download_url: String::new(),
            manifest_url: None,
            decoder_url: None,
            decoder_sha256: None,
            preview_before_url: None,
            preview_after_url: None,
            requires_user_weights: true,
            source_url: "https://github.com/weigertlab/trackastra".to_string(),
            expected_sha256: None,
            training_datasets: vec!["Synthetic or CC-BY-4.0 cell tracks".to_string()],
            citation: "Gallusser & Weigert, Trackastra, ECCV 2024.".to_string(),
            notes: "BYO-ONNX template: supply your own BSD-3-Clause Trackastra ONNX weights and pinned SHA-256."
                .to_string(),
        },
    ]
}

// ---------------------------------------------------------------------------
// Security Helpers: SSRF Guard, HTTPS Validation, Atomic Owner-Only Files
// ---------------------------------------------------------------------------

pub fn is_disallowed_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => is_disallowed_ipv4(v4),
        IpAddr::V6(v6) => is_disallowed_ipv6(v6),
    }
}

fn is_disallowed_ipv4(v4: Ipv4Addr) -> bool {
    let o = v4.octets();
    v4.is_loopback()
        || v4.is_private()
        || v4.is_link_local()
        || v4.is_unspecified()
        || v4.is_broadcast()
        || v4.is_multicast()
        || v4.is_documentation()
        || (o[0] == 100 && (o[1] & 0b1100_0000) == 64)
        || o[0] == 0
        || o[0] >= 240
}

fn is_disallowed_ipv6(v6: Ipv6Addr) -> bool {
    if let Some(mapped) = v6.to_ipv4_mapped() {
        return is_disallowed_ipv4(mapped);
    }
    let segs = v6.segments();
    v6.is_loopback()
        || v6.is_unspecified()
        || v6.is_multicast()
        || (segs[0] & 0xfe00) == 0xfc00
        || (segs[0] & 0xffc0) == 0xfe80
        || (segs[0] == 0x2001 && segs[1] == 0x0db8)
}

fn is_safe_dns_subdomain_prefix(prefix: &str) -> bool {
    !prefix.is_empty()
        && prefix.split('.').all(|label| {
            !label.is_empty()
                && label
                    .bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        })
}

fn is_allowed_hf_cdn_host(host: &str) -> bool {
    if host == "cdn-lfs.hf.co" || host == "cas-bridge.xethub.hf.co" {
        return true;
    }
    if let Some(mid) = host
        .strip_prefix("cdn-lfs-")
        .and_then(|s| s.strip_suffix(".hf.co"))
    {
        return !mid.is_empty()
            && mid
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-');
    }
    if let Some(sub) = host.strip_suffix(".cdn.hf.co") {
        return is_safe_dns_subdomain_prefix(sub);
    }
    if let Some(sub) = host.strip_suffix(".xethub.hf.co") {
        return is_safe_dns_subdomain_prefix(sub);
    }
    false
}

pub fn validate_https_download_url(
    raw_url: &str,
    allowed_prefixes: &[&str],
) -> Result<String, CliError> {
    let trimmed = raw_url.trim();
    if trimmed.is_empty()
        || trimmed.len() > 4096
        || trimmed
            .bytes()
            .any(|b| b <= 0x20 || b == 0x7f || b == b'\\')
    {
        return Err(CliError::UsageOrSchema(
            "Download URL must be a valid HTTPS URL with no spaces or control characters"
                .to_string(),
        ));
    }
    if !trimmed.starts_with("https://") {
        return Err(CliError::UsageOrSchema(
            "Refusing non-HTTPS download URL (only https:// is permitted)".to_string(),
        ));
    }
    if trimmed.contains('@') {
        return Err(CliError::UsageOrSchema(
            "Download URL must not embed userinfo credentials".to_string(),
        ));
    }
    let after = trimmed.strip_prefix("https://").unwrap_or_default();
    let authority = after.split(['/', '?', '#']).next().unwrap_or_default();
    if authority.is_empty() {
        return Err(CliError::UsageOrSchema(
            "Download URL missing host".to_string(),
        ));
    }
    let host_only = if let Some((host, port_str)) = authority.rsplit_once(':') {
        let port = port_str
            .parse::<u16>()
            .map_err(|_| CliError::UsageOrSchema("Download URL has invalid port".to_string()))?;
        if port != 443 {
            return Err(CliError::UsageOrSchema(
                "Download URL must use standard HTTPS port 443".to_string(),
            ));
        }
        host
    } else {
        authority
    };
    let allows_hf_cdn = allowed_prefixes.iter().any(|p| p.contains(".hf.co/"));
    let prefix_ok = allowed_prefixes.iter().any(|p| trimmed.starts_with(p))
        || (allows_hf_cdn
            && is_allowed_hf_cdn_host(host_only)
            && after.len() > authority.len()
            && after.as_bytes()[authority.len()] == b'/');
    if !prefix_ok {
        return Err(CliError::UsageOrSchema(format!(
            "Download URL host is not in the verified HTTPS allowlist: '{trimmed}'"
        )));
    }
    Ok(trimmed.to_string())
}

pub fn parse_http_status_and_location(raw_headers: &str) -> Option<(u16, Option<String>)> {
    let mut status: Option<u16> = None;
    let mut location: Option<String> = None;
    for line in raw_headers.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("HTTP/") {
            let code = trimmed
                .split_whitespace()
                .nth(1)
                .and_then(|s| s.parse::<u16>().ok());
            if code.is_some() {
                status = code;
                location = None;
            }
            continue;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("location") {
                let loc = val.trim();
                if !loc.is_empty() {
                    location = Some(loc.to_string());
                }
            }
        }
    }
    status.map(|s| (s, location))
}

pub fn resolve_redirect_hop_url(
    current_url: &str,
    location: &str,
    allowed_prefixes: &[&str],
) -> Result<String, CliError> {
    let loc = location.trim();
    if loc.is_empty() || loc.bytes().any(|b| b <= 0x20 || b == 0x7f || b == b'\\') {
        return Err(CliError::UsageOrSchema(
            "Redirect Location header is empty or contains invalid characters".to_string(),
        ));
    }
    let candidate = if loc.starts_with('/') && !loc.starts_with("//") {
        let after = current_url
            .strip_prefix("https://")
            .ok_or_else(|| CliError::UsageOrSchema("Current URL is not HTTPS".to_string()))?;
        let authority = after.split(['/', '?', '#']).next().unwrap_or_default();
        if authority.is_empty() {
            return Err(CliError::UsageOrSchema(
                "Current URL missing authority for relative redirect".to_string(),
            ));
        }
        format!("https://{authority}{loc}")
    } else {
        loc.to_string()
    };
    validate_https_download_url(&candidate, allowed_prefixes)
}

pub fn resolve_and_guard_public_https_host(url: &str) -> Result<(), CliError> {
    let after = url
        .strip_prefix("https://")
        .ok_or_else(|| CliError::UsageOrSchema("URL must start with https://".to_string()))?;
    let authority = after.split(['/', '?', '#']).next().unwrap_or_default();
    let (host, port) = if let Some((h, p)) = authority.rsplit_once(':') {
        let parsed = p
            .parse::<u16>()
            .map_err(|_| CliError::UsageOrSchema("Invalid port in HTTPS URL".to_string()))?;
        (h, parsed)
    } else {
        (authority, 443)
    };
    let addrs: Vec<_> = (host, port)
        .to_socket_addrs()
        .map_err(|e| CliError::FormatOrIo(format!("Failed to resolve host '{host}': {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(CliError::FormatOrIo(format!(
            "Host '{host}' resolved to no IP addresses"
        )));
    }
    for addr in addrs {
        if is_disallowed_ip(addr.ip()) {
            return Err(CliError::IntegrityBlocker(format!(
                "SSRF_GUARD_BLOCKED: Refusing connection to non-public IP {} for host '{host}'",
                addr.ip()
            )));
        }
    }
    Ok(())
}

fn ensure_owner_dir(dir: &Path) -> Result<(), CliError> {
    if let Ok(meta) = fs::symlink_metadata(dir) {
        if meta.file_type().is_symlink() || !meta.is_dir() {
            return Err(CliError::IntegrityBlocker(format!(
                "Refusing symlink or non-directory path '{}'",
                dir.display()
            )));
        }
    } else {
        fs::create_dir_all(dir)?;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::set_permissions(dir, fs::Permissions::from_mode(0o700))?;
    }
    Ok(())
}

fn write_atomic_private(target: &Path, bytes: &[u8]) -> Result<(), CliError> {
    let parent = target
        .parent()
        .ok_or_else(|| CliError::UsageOrSchema("Target path missing parent".to_string()))?;
    ensure_owner_dir(parent)?;
    if let Ok(meta) = fs::symlink_metadata(target) {
        if meta.file_type().is_symlink() {
            return Err(CliError::IntegrityBlocker(format!(
                "Refusing to overwrite symlink '{}'",
                target.display()
            )));
        }
    }
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let fname = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("artifact");
    let tmp = parent.join(format!(".{fname}.tmp.{}.{seq}", std::process::id()));
    let mut opts = OpenOptions::new();
    opts.write(true).create_new(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    let write_res = (|| -> std::io::Result<()> {
        let mut f = opts.open(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(CliError::FormatOrIo(format!(
            "Failed writing atomic temp file '{}': {err}",
            tmp.display()
        )));
    }
    if let Err(err) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(CliError::FormatOrIo(format!(
            "Failed atomic rename '{}' -> '{}': {err}",
            tmp.display(),
            target.display()
        )));
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(target, fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

fn open_regular_file_nofollow(path: &Path) -> std::io::Result<File> {
    let mut opts = OpenOptions::new();
    opts.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        #[cfg(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd"
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x0100 | 0x0004;
        #[cfg(all(
            target_os = "linux",
            not(any(target_arch = "arm", target_arch = "aarch64"))
        ))]
        const NOFOLLOW_NONBLOCK: i32 = 0x20000 | 0x0800;
        #[cfg(all(target_os = "linux", any(target_arch = "arm", target_arch = "aarch64")))]
        const NOFOLLOW_NONBLOCK: i32 = 0x10000 | 0x0800;
        #[cfg(not(any(
            target_os = "macos",
            target_os = "ios",
            target_os = "freebsd",
            target_os = "dragonfly",
            target_os = "openbsd",
            target_os = "netbsd",
            target_os = "linux"
        )))]
        const NOFOLLOW_NONBLOCK: i32 = 0;
        opts.custom_flags(NOFOLLOW_NONBLOCK);
    }
    opts.open(path)
}

fn read_regular_file_bounded(
    path: &Path,
    max_bytes: u64,
    label: &str,
) -> Result<Vec<u8>, CliError> {
    let meta = fs::symlink_metadata(path).map_err(|e| {
        CliError::FormatOrIo(format!("{label} '{}' not accessible: {e}", path.display()))
    })?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Err(CliError::IntegrityBlocker(format!(
            "Refusing symlink or non-regular {label} '{}'",
            path.display()
        )));
    }
    if meta.len() > max_bytes {
        return Err(CliError::UsageOrSchema(format!(
            "{label} '{}' ({} bytes) exceeds maximum limit {max_bytes}",
            path.display(),
            meta.len()
        )));
    }
    let f = open_regular_file_nofollow(path).map_err(|e| {
        CliError::FormatOrIo(format!(
            "{label} '{}' failed to open safely: {e}",
            path.display()
        ))
    })?;
    let fmeta = f.metadata().map_err(|e| {
        CliError::FormatOrIo(format!("{label} '{}' fstat failed: {e}", path.display()))
    })?;
    if !fmeta.is_file() {
        return Err(CliError::IntegrityBlocker(format!(
            "Refusing non-regular {label} '{}'",
            path.display()
        )));
    }
    if fmeta.len() > max_bytes {
        return Err(CliError::UsageOrSchema(format!(
            "{label} '{}' ({} bytes) exceeds maximum limit {max_bytes}",
            path.display(),
            fmeta.len()
        )));
    }
    let mut out = Vec::with_capacity(fmeta.len().min(64 * 1024 * 1024) as usize);
    f.take(max_bytes.saturating_add(1)).read_to_end(&mut out)?;
    if out.len() as u64 > max_bytes {
        return Err(CliError::UsageOrSchema(format!(
            "{label} '{}' exceeded maximum size during read",
            path.display()
        )));
    }
    Ok(out)
}

fn download_https_to_temp_file(
    url: &str,
    dest_dir: &Path,
    tag: &str,
    max_bytes: u64,
    allowed_prefixes: &[&str],
) -> Result<(PathBuf, String, u64), CliError> {
    let mut current_url = validate_https_download_url(url, allowed_prefixes)?;
    ensure_owner_dir(dest_dir)?;

    for hop in 0..=MAX_DOWNLOAD_REDIRECT_HOPS {
        current_url = validate_https_download_url(&current_url, allowed_prefixes)?;
        resolve_and_guard_public_https_host(&current_url)?;

        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();
        let tmp_path = dest_dir.join(format!(".dl-{tag}-{pid}.{seq}.tmp"));
        let hdr_path = dest_dir.join(format!(".dl-{tag}-{pid}.{seq}.hdr"));

        // Pre-create owner-only header file so curl writes into 0600 storage.
        {
            let mut hdr_opts = OpenOptions::new();
            hdr_opts.write(true).create_new(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                hdr_opts.mode(0o600);
            }
            hdr_opts.open(&hdr_path).map_err(|e| {
                CliError::FormatOrIo(format!("Failed creating temp header file: {e}"))
            })?;
        }

        let mut cmd = Command::new("curl");
        cmd.args([
            "-sS",
            "--proto",
            "=https",
            "--tlsv1.2",
            "--proto-redir",
            "=https",
            "--max-redirs",
            "0",
            "--max-time",
            "300",
            "--max-filesize",
            &max_bytes.to_string(),
            "-D",
        ])
        .arg(&hdr_path)
        .arg(&current_url)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                let _ = fs::remove_file(&hdr_path);
                return Err(CliError::FormatOrIo(format!(
                    "Failed to spawn curl for HTTPS download: {e}"
                )));
            }
        };

        let stderr_handle = child.stderr.take().map(|err_pipe| {
            std::thread::spawn(move || {
                let mut buf = Vec::new();
                let _ = err_pipe.take(8192).read_to_end(&mut buf);
                String::from_utf8_lossy(&buf).trim().to_string()
            })
        });

        let mut opts = OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        let mut out_file = opts.open(&tmp_path).map_err(|e| {
            let _ = child.kill();
            let _ = child.wait();
            let _ = fs::remove_file(&hdr_path);
            CliError::FormatOrIo(format!("Failed creating temp download file: {e}"))
        })?;

        let mut hasher = Sha256::new();
        let mut total: u64 = 0;
        let stream_res: Result<(), CliError> = (|| {
            let mut stdout_pipe = child
                .stdout
                .take()
                .ok_or_else(|| CliError::FormatOrIo("Missing curl stdout pipe".to_string()))?;
            let mut buf = [0u8; 65_536];
            loop {
                let n = stdout_pipe.read(&mut buf)?;
                if n == 0 {
                    break;
                }
                total = total.saturating_add(n as u64);
                if total > max_bytes {
                    return Err(CliError::UsageOrSchema(format!(
                        "Downloaded payload exceeded maximum cap of {max_bytes} bytes"
                    )));
                }
                hasher.update(&buf[..n]);
                out_file.write_all(&buf[..n])?;
            }
            out_file.sync_all()?;
            Ok(())
        })();

        if let Err(err) = stream_res {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            let _ = fs::remove_file(&tmp_path);
            let _ = fs::remove_file(&hdr_path);
            return Err(err);
        }

        let status = child.wait()?;
        let stderr_msg = stderr_handle
            .and_then(|h| h.join().ok())
            .unwrap_or_default();
        let header_bytes =
            read_regular_file_bounded(&hdr_path, MAX_REDIRECT_HEADER_BYTES, "HTTP headers")
                .unwrap_or_default();
        let _ = fs::remove_file(&hdr_path);
        let header_text = String::from_utf8_lossy(&header_bytes);
        let parsed_http = parse_http_status_and_location(&header_text);

        if let Some((code @ (301 | 302 | 303 | 307 | 308), location)) = parsed_http {
            // Discard any 3xx redirect body before proceeding to the next validated hop.
            let _ = fs::remove_file(&tmp_path);
            if hop >= MAX_DOWNLOAD_REDIRECT_HOPS {
                return Err(CliError::UsageOrSchema(format!(
                    "HTTPS download exceeded maximum redirect limit ({MAX_DOWNLOAD_REDIRECT_HOPS} hops)"
                )));
            }
            let next_loc = location.ok_or_else(|| {
                CliError::FormatOrIo(format!(
                    "HTTPS download received HTTP {code} redirect without Location header"
                ))
            })?;
            current_url = resolve_redirect_hop_url(&current_url, &next_loc, allowed_prefixes)?;
            resolve_and_guard_public_https_host(&current_url)?;
            continue;
        }

        if !status.success() {
            let _ = fs::remove_file(&tmp_path);
            return Err(CliError::FormatOrIo(format!(
                "HTTPS download failed for '{current_url}': {stderr_msg}"
            )));
        }

        match parsed_http {
            Some((code, _)) if (200..300).contains(&code) => {}
            Some((code, _)) => {
                let _ = fs::remove_file(&tmp_path);
                return Err(CliError::FormatOrIo(format!(
                    "HTTPS download failed for '{current_url}' with HTTP status {code}"
                )));
            }
            None => {
                let _ = fs::remove_file(&tmp_path);
                return Err(CliError::FormatOrIo(format!(
                    "HTTPS download failed for '{current_url}': missing HTTP status headers"
                )));
            }
        }

        let sha256 = bytes_to_hex(hasher.finalize().as_slice());
        return Ok((tmp_path, sha256, total));
    }

    Err(CliError::UsageOrSchema(format!(
        "HTTPS download exceeded maximum redirect limit ({MAX_DOWNLOAD_REDIRECT_HOPS} hops)"
    )))
}

fn validate_sha256_hex_non_placeholder(raw: &str, label: &str) -> Result<String, CliError> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.len() != 64 || !lower.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err(CliError::UsageOrSchema(format!(
            "{label} must be a 64-character hexadecimal SHA-256 digest"
        )));
    }
    if lower.bytes().all(|b| b == b'0') || lower.bytes().all(|b| b == b'f') {
        return Err(CliError::IntegrityBlocker(format!(
            "{label} matches a rejected placeholder SHA-256 digest"
        )));
    }
    Ok(lower)
}

// ---------------------------------------------------------------------------
// `models list`, `pull`, `verify`, `remove`, `install-runtime`, `import-bioimageio`
// ---------------------------------------------------------------------------

pub fn list_catalog_and_installed_models(models_dir: &Path) -> Vec<ModelListItem> {
    let mut items = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for entry in curated_model_catalog() {
        let onnx_path = models_dir.join(format!("{}.onnx", entry.id));
        let manifest_path = models_dir.join(format!("{}.manifest.json", entry.id));
        let meta = fs::symlink_metadata(&onnx_path).ok();
        let installed = meta
            .as_ref()
            .is_some_and(|m| !m.file_type().is_symlink() && m.is_file());
        let installed_bytes = if installed {
            meta.map(|m| m.len())
        } else {
            None
        };
        let manifest_verified = if installed && manifest_path.is_file() {
            fs::read_to_string(&manifest_path)
                .ok()
                .and_then(|s| serde_json::from_str::<OnnxModelManifest>(&s).ok())
                .map(|m| validate_model_manifest(&m).valid)
        } else {
            None
        };
        seen.insert(entry.id.clone());
        items.push(ModelListItem {
            installed,
            installed_path: installed.then(|| onnx_path.to_string_lossy().to_string()),
            installed_bytes,
            manifest_verified,
            entry,
        });
    }

    // Also include any locally installed custom/BYO models in `models_dir`.
    if let Ok(read_dir) = fs::read_dir(models_dir) {
        let mut extras = Vec::new();
        for de in read_dir.flatten() {
            let p = de.path();
            let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
                continue;
            };
            let Some(id) = fname.strip_suffix(".manifest.json") else {
                continue;
            };
            if seen.contains(id) || !is_safe_model_id(id) {
                continue;
            }
            let onnx_path = models_dir.join(format!("{id}.onnx"));
            let Ok(ometa) = fs::symlink_metadata(&onnx_path) else {
                continue;
            };
            if ometa.file_type().is_symlink() || !ometa.is_file() {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&p) else {
                continue;
            };
            let Ok(m) = serde_json::from_str::<OnnxModelManifest>(&raw) else {
                continue;
            };
            let valid = validate_model_manifest(&m).valid;
            extras.push(ModelListItem {
                entry: CuratedModelEntry {
                    id: m.id.clone(),
                    name: m.name.clone(),
                    version: m.version.clone(),
                    first_party: false,
                    license: m.license.clone(),
                    spdx_id: m.spdx_id.clone(),
                    commercial_safe: m.commercial_safe,
                    task: m
                        .tasks
                        .first()
                        .cloned()
                        .unwrap_or_else(|| "custom".to_string()),
                    tier: "local_byo".to_string(),
                    size_mb: m.size_mb,
                    download_url: m.source_url.clone(),
                    manifest_url: None,
                    decoder_url: None,
                    decoder_sha256: None,
                    preview_before_url: None,
                    preview_after_url: None,
                    requires_user_weights: false,
                    source_url: m.source_url.clone(),
                    expected_sha256: m.expected_sha256.clone(),
                    training_datasets: m.training_datasets.clone(),
                    citation: m.citation.clone(),
                    notes: m.notes.clone().unwrap_or_default(),
                },
                installed: true,
                installed_path: Some(onnx_path.to_string_lossy().to_string()),
                installed_bytes: Some(ometa.len()),
                manifest_verified: Some(valid),
            });
        }
        extras.sort_by(|a, b| a.entry.id.cmp(&b.entry.id));
        items.extend(extras);
    }

    items
}

pub fn pull_model_cli(
    id: &str,
    url_override: Option<&str>,
    sha256_override: Option<&str>,
    manifest_override: Option<&OnnxModelManifest>,
    models_dir: &Path,
    airgapped: bool,
) -> Result<serde_json::Value, CliError> {
    if is_airgapped_active(airgapped) {
        return Err(CliError::IntegrityBlocker(
            "AIRGAPPED_MODE_BLOCKED: Refusing remote model pull in --airgapped mode. Stage a verified local .onnx + .manifest.json instead."
                .to_string(),
        ));
    }
    if !is_safe_model_id(id) {
        return Err(CliError::UsageOrSchema(format!(
            "Unsafe model ID '{id}': must match [A-Za-z0-9._-] without path traversal"
        )));
    }

    let catalog = curated_model_catalog();
    let catalog_entry = catalog.into_iter().find(|e| e.id == id);

    let download_url = match url_override {
        Some(u) => u.to_string(),
        None => catalog_entry
            .as_ref()
            .filter(|e| !e.download_url.is_empty())
            .map(|e| e.download_url.clone())
            .ok_or_else(|| {
                CliError::UsageOrSchema(format!(
                    "Model '{id}' requires an explicit --url (unhosted BYO-ONNX template or unknown ID). Run `pixelogy-hpc models list` to view curated hosted models."
                ))
            })?,
    };

    let expected_sha = sha256_override
        .map(str::to_string)
        .or_else(|| manifest_override.and_then(|m| m.expected_sha256.clone()))
        .or_else(|| catalog_entry.as_ref().and_then(|e| e.expected_sha256.clone()))
        .ok_or_else(|| {
            CliError::UsageOrSchema(format!(
                "Model '{id}' pull requires a pinned 64-character --sha256 digest (mandatory SHA-256 verification before atomic install)"
            ))
        })?;
    let expected_sha = validate_sha256_hex_non_placeholder(&expected_sha, "--sha256")?;

    let mut manifest = if let Some(m) = manifest_override {
        m.clone()
    } else if let Some(e) = &catalog_entry {
        OnnxModelManifest {
            id: e.id.clone(),
            name: e.name.clone(),
            version: e.version.clone(),
            license: e.license.clone(),
            spdx_id: e.spdx_id.clone(),
            commercial_safe: e.commercial_safe,
            expected_sha256: Some(expected_sha.clone()),
            size_mb: e.size_mb,
            tasks: vec![e.task.clone()],
            training_datasets: e.training_datasets.clone(),
            citation: e.citation.clone(),
            source_url: e.source_url.clone(),
            notes: Some(e.notes.clone()),
        }
    } else {
        return Err(CliError::UsageOrSchema(format!(
            "Custom model '{id}' requires --manifest <json> for SPDX & provenance verification"
        )));
    };
    manifest.id = id.to_string();
    manifest.expected_sha256 = Some(expected_sha.clone());

    let pre_validation = validate_model_manifest(&manifest);
    if !pre_validation.valid {
        return Err(CliError::IntegrityBlocker(format!(
            "Model '{id}' manifest blocked by SPDX/provenance firewall before download: {}",
            pre_validation.reasons.join("; ")
        )));
    }

    let (tmp_path, actual_sha, byte_len) = download_https_to_temp_file(
        &download_url,
        models_dir,
        id,
        MAX_CLI_MODEL_BYTES,
        ALLOWED_MODEL_URL_PREFIXES,
    )?;

    if !constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::IntegrityBlocker(format!(
            "SHA-256 verification failed for '{id}': expected {expected_sha}, got {actual_sha}"
        )));
    }

    let model_bytes = read_regular_file_bounded(&tmp_path, MAX_CLI_MODEL_BYTES, "Downloaded ONNX")?;
    if let Err(err) = verify_model_manifest_and_bytes(&manifest, &model_bytes) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::IntegrityBlocker(err.to_string()));
    }

    manifest.size_mb = ((byte_len as f64) / (1024.0 * 1024.0)).max(0.001);
    let onnx_dest = models_dir.join(format!("{id}.onnx"));
    let manifest_dest = models_dir.join(format!("{id}.manifest.json"));
    if let Ok(meta) = fs::symlink_metadata(&onnx_dest) {
        if meta.file_type().is_symlink() {
            let _ = fs::remove_file(&tmp_path);
            return Err(CliError::IntegrityBlocker(format!(
                "Refusing to overwrite symlink '{}'",
                onnx_dest.display()
            )));
        }
    }
    fs::rename(&tmp_path, &onnx_dest)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&onnx_dest, fs::Permissions::from_mode(0o600));
    }
    let manifest_bytes = serde_json::to_vec_pretty(&manifest)?;
    write_atomic_private(&manifest_dest, &manifest_bytes)?;

    Ok(serde_json::json!({
        "model_id": id,
        "installed": true,
        "onnx_path": onnx_dest.to_string_lossy(),
        "manifest_path": manifest_dest.to_string_lossy(),
        "byte_len": byte_len,
        "sha256": actual_sha,
        "spdx_id": manifest.spdx_id,
        "source_url": download_url,
    }))
}

pub fn verify_installed_model_cli(
    id: &str,
    models_dir: &Path,
) -> Result<(ModelVerifyReport, i32), CliError> {
    if !is_safe_model_id(id) {
        return Err(CliError::UsageOrSchema(format!(
            "Unsafe model ID '{id}': must match [A-Za-z0-9._-] without path traversal"
        )));
    }
    let onnx_path = models_dir.join(format!("{id}.onnx"));
    let manifest_path = models_dir.join(format!("{id}.manifest.json"));

    let manifest_bytes = read_regular_file_bounded(&manifest_path, 1024 * 1024, "ONNX manifest")?;
    let manifest: OnnxModelManifest = serde_json::from_slice(&manifest_bytes)?;
    let model_bytes = read_regular_file_bounded(&onnx_path, MAX_CLI_MODEL_BYTES, "ONNX model")?;
    let actual_sha = hash_bytes_sha256(&model_bytes);

    let mut reasons = Vec::new();
    if manifest.id != id {
        reasons.push(format!(
            "Manifest ID '{}' does not match requested model ID '{id}'",
            manifest.id
        ));
    }
    let spdx_report = validate_model_manifest(&manifest);
    reasons.extend(spdx_report.reasons);

    match manifest.expected_sha256.as_deref() {
        Some(exp) => {
            let exp_norm = exp.trim().to_ascii_lowercase();
            if !constant_time_eq(actual_sha.as_bytes(), exp_norm.as_bytes()) {
                reasons.push(format!(
                    "SHA-256 mismatch: expected {exp_norm}, got {actual_sha}"
                ));
            }
        }
        None => reasons.push("Manifest is missing pinned expected_sha256 digest".to_string()),
    }

    let valid = reasons.is_empty();
    let report = ModelVerifyReport {
        model_id: id.to_string(),
        valid,
        onnx_path: onnx_path.to_string_lossy().to_string(),
        manifest_path: manifest_path.to_string_lossy().to_string(),
        byte_len: model_bytes.len() as u64,
        sha256: actual_sha,
        spdx_id: manifest.spdx_id,
        reasons,
    };
    let code = if valid {
        EXIT_OK
    } else {
        EXIT_INTEGRITY_BLOCKER
    };
    Ok((report, code))
}

pub fn remove_installed_model_cli(
    id: &str,
    models_dir: &Path,
) -> Result<serde_json::Value, CliError> {
    if !is_safe_model_id(id) {
        return Err(CliError::UsageOrSchema(format!(
            "Unsafe model ID '{id}': must match [A-Za-z0-9._-] without path traversal"
        )));
    }
    let onnx_path = models_dir.join(format!("{id}.onnx"));
    let manifest_path = models_dir.join(format!("{id}.manifest.json"));
    let mut removed_files = Vec::new();
    for p in [&onnx_path, &manifest_path] {
        if let Ok(meta) = fs::symlink_metadata(p) {
            if meta.file_type().is_symlink() {
                return Err(CliError::IntegrityBlocker(format!(
                    "Refusing to remove symlink '{}'",
                    p.display()
                )));
            }
            fs::remove_file(p)?;
            removed_files.push(p.to_string_lossy().to_string());
        }
    }
    Ok(serde_json::json!({
        "model_id": id,
        "removed": !removed_files.is_empty(),
        "removed_files": removed_files,
    }))
}

pub fn default_ort_release_url(version: &str) -> String {
    let ver = version.trim().trim_start_matches('v');
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    let artifact = format!("onnxruntime-osx-arm64-{ver}.tgz");
    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
    let artifact = format!("onnxruntime-osx-x86_64-{ver}.tgz");
    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    let artifact = format!("onnxruntime-linux-x64-{ver}.tgz");
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    let artifact = format!("onnxruntime-linux-aarch64-{ver}.tgz");
    #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
    let artifact = format!("onnxruntime-win-x64-{ver}.zip");
    #[cfg(all(target_os = "windows", target_arch = "aarch64"))]
    let artifact = format!("onnxruntime-win-arm64-{ver}.zip");
    #[cfg(not(any(
        all(target_os = "macos", target_arch = "aarch64"),
        all(target_os = "macos", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "x86_64"),
        all(target_os = "linux", target_arch = "aarch64"),
        all(target_os = "windows", target_arch = "x86_64"),
        all(target_os = "windows", target_arch = "aarch64"),
    )))]
    let artifact = format!("onnxruntime-linux-x64-{ver}.tgz");

    format!("https://github.com/microsoft/onnxruntime/releases/download/v{ver}/{artifact}")
}

pub fn install_ort_runtime_cli(
    url_override: Option<&str>,
    expected_sha256: Option<&str>,
    version: &str,
    runtimes_dir: &Path,
    airgapped: bool,
) -> Result<serde_json::Value, CliError> {
    if is_airgapped_active(airgapped) {
        return Err(CliError::IntegrityBlocker(
            "AIRGAPPED_MODE_BLOCKED: Refusing remote ONNX Runtime download in --airgapped mode."
                .to_string(),
        ));
    }
    let expected_raw = expected_sha256.ok_or_else(|| {
        CliError::UsageOrSchema(
            "install-runtime requires a pinned 64-character --sha256 digest of the official ONNX Runtime library/archive"
                .to_string(),
        )
    })?;
    let expected_sha = validate_sha256_hex_non_placeholder(expected_raw, "--sha256")?;
    let url = url_override
        .map(str::to_string)
        .unwrap_or_else(|| default_ort_release_url(version));

    let (tmp_path, actual_sha, byte_len) = download_https_to_temp_file(
        &url,
        runtimes_dir,
        "ort-runtime",
        MAX_CLI_RUNTIME_BYTES,
        ALLOWED_RUNTIME_URL_PREFIXES,
    )?;

    if !constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::IntegrityBlocker(format!(
            "ONNX Runtime SHA-256 verification failed: expected {expected_sha}, got {actual_sha}"
        )));
    }

    let dylib_name = platform_ort_dylib_candidates()[0];
    let lower_url = url.to_ascii_lowercase();
    let raw_bytes = read_regular_file_bounded(&tmp_path, MAX_CLI_RUNTIME_BYTES, "ORT runtime")?;
    let _ = fs::remove_file(&tmp_path);
    let is_zip = lower_url.ends_with(".zip")
        || lower_url.ends_with(".nupkg")
        || (raw_bytes.len() >= 4
            && raw_bytes[0] == b'P'
            && raw_bytes[1] == b'K'
            && raw_bytes[2] == 0x03
            && raw_bytes[3] == 0x04);
    let is_tgz = lower_url.ends_with(".tgz")
        || lower_url.ends_with(".tar.gz")
        || (raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b);
    let dylib_bytes = if is_zip {
        extract_dylib_from_zip(&raw_bytes, dylib_name)?
    } else if is_tgz {
        extract_dylib_from_tgz(&raw_bytes, MAX_CLI_MODEL_BYTES)?
    } else {
        raw_bytes
    };

    let dylib_sha = hash_bytes_sha256(&dylib_bytes);
    let dylib_dest = runtimes_dir.join(dylib_name);
    let sidecar_dest = runtimes_dir.join(format!("{dylib_name}.sha256"));
    write_atomic_private(&dylib_dest, &dylib_bytes)?;
    write_atomic_private(
        &sidecar_dest,
        format!("{dylib_sha}  {dylib_name}\n").as_bytes(),
    )?;

    let verified = verify_ort_runtime_in_dir(runtimes_dir)
        .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

    Ok(serde_json::json!({
        "installed": true,
        "source_url": url,
        "download_bytes": byte_len,
        "dylib_path": verified.dylib_path.to_string_lossy(),
        "sidecar_path": verified.sidecar_path.to_string_lossy(),
        "sha256": verified.sha256,
        "byte_len": verified.byte_len,
    }))
}

fn extract_dylib_from_zip(zip_bytes: &[u8], target_dylib_name: &str) -> Result<Vec<u8>, CliError> {
    extract_dylib_from_zip_with_hint(zip_bytes, target_dylib_name, None)
}

fn extract_dylib_from_zip_with_hint(
    zip_bytes: &[u8],
    target_dylib_name: &str,
    member_path_hint: Option<&str>,
) -> Result<Vec<u8>, CliError> {
    let mut archive = zip::ZipArchive::new(Cursor::new(zip_bytes))
        .map_err(|e| CliError::FormatOrIo(format!("Invalid ZIP archive: {e}")))?;
    let target_member = member_path_hint.map(|h| h.trim_start_matches('/').replace('\\', "/"));
    for i in 0..archive.len() {
        let mut entry = archive
            .by_index(i)
            .map_err(|e| CliError::FormatOrIo(format!("Failed reading ZIP entry {i}: {e}")))?;
        let Some(enclosed) = entry.enclosed_name() else {
            continue;
        };
        let normalized = enclosed.to_string_lossy().replace('\\', "/");
        let fname = enclosed.file_name().and_then(|s| s.to_str()).unwrap_or("");
        let matched = match target_member.as_deref() {
            Some(expected_path) => normalized == expected_path,
            None => fname == target_dylib_name,
        };
        if matched {
            if entry.size() > MAX_CLI_RUNTIME_BYTES {
                return Err(CliError::UsageOrSchema(
                    "Extracted ONNX Runtime library exceeds size limit".to_string(),
                ));
            }
            let mut buf = Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
            entry
                .by_ref()
                .take(MAX_CLI_RUNTIME_BYTES.saturating_add(1))
                .read_to_end(&mut buf)?;
            if buf.len() as u64 > MAX_CLI_RUNTIME_BYTES {
                return Err(CliError::UsageOrSchema(
                    "Extracted ONNX Runtime library exceeded size limit".to_string(),
                ));
            }
            return Ok(buf);
        }
    }
    Err(CliError::FormatOrIo(match target_member {
        Some(expected_path) => format!("ZIP archive did not contain '{expected_path}'"),
        None => format!("ZIP archive did not contain '{target_dylib_name}'"),
    }))
}

// ---------------------------------------------------------------------------
// `runtime status`, `runtime verify`, `runtime install --provider ... --dry-run`
// ---------------------------------------------------------------------------

/// Execution provider choice exposed to `runtime status` and `runtime install`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum RuntimeProviderChoice {
    #[default]
    Auto,
    Cpu,
    #[value(name = "coreml", alias = "core-ml")]
    CoreMl,
    #[value(name = "directml", alias = "direct-ml", alias = "dml")]
    DirectMl,
    Cuda,
    #[value(name = "tensorrt", alias = "tensor-rt", alias = "trt")]
    TensorRt,
}

impl RuntimeProviderChoice {
    pub fn to_ort_preference(self, device_id: i32) -> OrtExecutionProviderPreference {
        match self {
            Self::Auto => OrtExecutionProviderPreference::Auto,
            Self::Cpu => OrtExecutionProviderPreference::Cpu,
            Self::CoreMl => OrtExecutionProviderPreference::CoreMl,
            Self::DirectMl => OrtExecutionProviderPreference::DirectMl,
            Self::Cuda => OrtExecutionProviderPreference::Cuda { device_id },
            Self::TensorRt => OrtExecutionProviderPreference::TensorRt { device_id },
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
            Self::CoreMl => "coreml",
            Self::DirectMl => "directml",
            Self::Cuda => "cuda",
            Self::TensorRt => "tensorrt",
        }
    }
}

/// Subcommands for `runtime` (`status`, `verify`, `install`).
#[derive(Debug, Clone, Subcommand)]
pub enum RuntimeAction {
    /// Inspect verified ONNX Runtime status, active/available execution providers, and FP16 capability.
    Status {
        /// Execution provider preference (`auto`, `cpu`, `coreml`, `directml`, `cuda`, `tensorrt`).
        #[arg(long, value_enum, default_value_t = RuntimeProviderChoice::Auto)]
        provider: RuntimeProviderChoice,
        /// GPU device ordinal for CUDA / TensorRT providers.
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        /// Override runtimes directory (defaults to ~/.pixelogy/runtimes).
        #[arg(long)]
        runtimes_dir: Option<PathBuf>,
    },
    /// Verify `O_NOFOLLOW` non-symlink integrity, owner-only permissions, and constant-time SHA-256 sidecar.
    Verify {
        /// Override runtimes directory (defaults to ~/.pixelogy/runtimes).
        #[arg(long)]
        runtimes_dir: Option<PathBuf>,
        /// Optional expected 64-character SHA-256 digest to cross-check against the verified dylib.
        #[arg(long)]
        expected_sha256: Option<String>,
    },
    /// Resolve or install a pinned, SHA-256-verified ONNX Runtime binary for the selected provider.
    Install {
        /// Target execution provider (`auto`, `cpu`, `coreml`, `directml`, `cuda`, `tensorrt`).
        #[arg(long, value_enum, default_value_t = RuntimeProviderChoice::Auto)]
        provider: RuntimeProviderChoice,
        /// Preview the pinned release URL, SHA-256, and destination paths without network I/O or disk writes.
        #[arg(long)]
        dry_run: bool,
        /// GPU device ordinal for CUDA / TensorRT providers.
        #[arg(long, default_value_t = 0)]
        device_id: i32,
        /// Optional explicit HTTPS download URL override (must pass HTTPS allowlist + SSRF guard).
        #[arg(long)]
        url: Option<String>,
        /// Optional explicit 64-character SHA-256 digest override (defaults to pinned manifest digest).
        #[arg(long)]
        sha256: Option<String>,
        /// Official ONNX Runtime release version (default 1.20.1).
        #[arg(long, default_value = DEFAULT_ORT_VERSION)]
        version: String,
        /// Override runtimes directory (defaults to ~/.pixelogy/runtimes).
        #[arg(long)]
        runtimes_dir: Option<PathBuf>,
    },
}

/// Structured output for `runtime status`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeStatusCliReport {
    pub runtimes_dir: String,
    pub installed: bool,
    pub verified: bool,
    pub airgapped: bool,
    pub requested_provider: String,
    pub fallback_to_tract: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    pub report: OrtRuntimeReport,
    pub pinned_registry_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_release: Option<PinnedOrtReleaseSpec>,
    pub message: String,
}

/// Structured output for `runtime verify`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeVerifyCliReport {
    pub runtimes_dir: String,
    pub valid: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_code: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dylib_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sidecar_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub byte_len: Option<u64>,
    pub owner_only_verified: bool,
    pub symlink_free_verified: bool,
    pub constant_time_sha256_verified: bool,
    pub reasons: Vec<String>,
}

/// Structured output for `runtime install` (both live and `--dry-run`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeInstallCliReport {
    pub dry_run: bool,
    pub installed: bool,
    pub airgapped: bool,
    pub provider: String,
    pub runtimes_dir: String,
    pub source_url: String,
    pub expected_sha256: String,
    pub destination_dylib_path: String,
    pub destination_sidecar_path: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pinned_spec: Option<PinnedOrtReleaseSpec>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub download_bytes: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_dylib_sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_dylib_bytes: Option<u64>,
    pub message: String,
}

/// Inspect verified dynamic ONNX Runtime status and active/fallback provider diagnostics.
pub fn runtime_status_cli(
    runtimes_dir: &Path,
    provider: RuntimeProviderChoice,
    device_id: i32,
    airgapped: bool,
) -> RuntimeStatusCliReport {
    let airgap_active = is_airgapped_active(airgapped);
    let pref = provider.to_ort_preference(device_id);
    let probe = probe_ort_runtime(Some(runtimes_dir));
    let pool = OrtSessionPool::with_runtimes_dir_and_provider(
        runtimes_dir.to_path_buf(),
        pref,
        2,
        4,
    );
    let report = pool.runtime_report();
    let registry = pinned_ort_release_registry();
    let recommended_release = if airgap_active {
        None
    } else {
        resolve_pinned_ort_release_for_host(pref, false).ok()
    };

    RuntimeStatusCliReport {
        runtimes_dir: runtimes_dir.to_string_lossy().to_string(),
        installed: probe.available,
        verified: probe.verified,
        airgapped: airgap_active,
        requested_provider: provider.as_str().to_string(),
        fallback_to_tract: probe.fallback_to_tract,
        error_code: probe.error_code,
        report,
        pinned_registry_count: registry.len(),
        recommended_release,
        message: probe.message,
    }
}

/// Verify on-disk ONNX Runtime binary and `.sha256` sidecar (`O_NOFOLLOW`, owner-only permissions,
/// constant-time SHA-256 verification, and optional explicit digest cross-check).
pub fn runtime_verify_cli(
    runtimes_dir: &Path,
    expected_sha256: Option<&str>,
) -> Result<(RuntimeVerifyCliReport, i32), CliError> {
    let expected_norm = match expected_sha256 {
        Some(raw) => Some(validate_sha256_hex_non_placeholder(
            raw,
            "--expected-sha256",
        )?),
        None => None,
    };

    match verify_ort_runtime_in_dir(runtimes_dir) {
        Ok(verified) => {
            let mut reasons = Vec::new();
            let mut owner_only_verified = true;

            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                for (label, path) in [
                    ("ONNX Runtime library", &verified.dylib_path),
                    ("SHA-256 sidecar", &verified.sidecar_path),
                ] {
                    match fs::symlink_metadata(path) {
                        Ok(meta) => {
                            let mode = meta.mode() & 0o7777;
                            if (mode & 0o022) != 0 {
                                owner_only_verified = false;
                                reasons.push(format!(
                                    "{label} '{}' has unsafe group/world-writable mode {:o}",
                                    path.display(),
                                    mode
                                ));
                            }
                        }
                        Err(e) => {
                            owner_only_verified = false;
                            reasons.push(format!(
                                "Failed to re-verify permissions on {label} '{}': {e}",
                                path.display()
                            ));
                        }
                    }
                }
            }

            let mut digest_ok = true;
            if let Some(exp) = expected_norm.as_deref() {
                if !constant_time_eq(verified.sha256.as_bytes(), exp.as_bytes()) {
                    digest_ok = false;
                    reasons.push(format!(
                        "Expected SHA-256 mismatch: expected {exp}, got {}",
                        verified.sha256
                    ));
                }
            }

            let valid = owner_only_verified && digest_ok && reasons.is_empty();
            let code = if valid {
                EXIT_OK
            } else {
                EXIT_INTEGRITY_BLOCKER
            };
            let report = RuntimeVerifyCliReport {
                runtimes_dir: runtimes_dir.to_string_lossy().to_string(),
                valid,
                error_code: if valid {
                    None
                } else {
                    Some("ORT_INTEGRITY_MISMATCH".to_string())
                },
                dylib_path: Some(verified.dylib_path.to_string_lossy().to_string()),
                sidecar_path: Some(verified.sidecar_path.to_string_lossy().to_string()),
                sha256: Some(verified.sha256),
                byte_len: Some(verified.byte_len),
                owner_only_verified,
                symlink_free_verified: true,
                constant_time_sha256_verified: digest_ok,
                reasons,
            };
            Ok((report, code))
        }
        Err(err) => {
            let report = RuntimeVerifyCliReport {
                runtimes_dir: runtimes_dir.to_string_lossy().to_string(),
                valid: false,
                error_code: Some(err.code().to_string()),
                dylib_path: None,
                sidecar_path: None,
                sha256: None,
                byte_len: None,
                owner_only_verified: false,
                symlink_free_verified: false,
                constant_time_sha256_verified: false,
                reasons: vec![err.to_string()],
            };
            Ok((report, EXIT_INTEGRITY_BLOCKER))
        }
    }
}

/// Resolve or install a pinned, SHA-256-verified ONNX Runtime binary for the requested provider.
/// Enforces hard `--airgapped` refusal, HTTPS allowlist + SSRF guard, constant-time SHA-256
/// verification, bounded archive extraction, and `0600` owner-only atomic writes.
#[allow(clippy::too_many_arguments)]
pub fn runtime_install_cli(
    provider: RuntimeProviderChoice,
    device_id: i32,
    dry_run: bool,
    url_override: Option<&str>,
    sha256_override: Option<&str>,
    version: &str,
    runtimes_dir: &Path,
    airgapped: bool,
) -> Result<RuntimeInstallCliReport, CliError> {
    if is_airgapped_active(airgapped) {
        return Err(CliError::IntegrityBlocker(
            "AIRGAPPED_MODE_BLOCKED: Refusing ONNX Runtime remote install/resolution in --airgapped mode. Stage a verified local libonnxruntime + .sha256 sidecar instead."
                .to_string(),
        ));
    }

    let pref = provider.to_ort_preference(device_id);
    let pinned_spec = if url_override.is_none() && version.trim().trim_start_matches('v') == DEFAULT_ORT_VERSION {
        Some(
            resolve_pinned_ort_release_for_host(pref, false)
                .map_err(|e| CliError::UsageOrSchema(e.to_string()))?,
        )
    } else {
        None
    };

    let raw_url = match (url_override, pinned_spec.as_ref()) {
        (Some(u), _) => u.to_string(),
        (None, Some(spec)) => spec.archive_url.clone(),
        (None, None) => default_ort_release_url(version),
    };
    let validated_url = validate_https_download_url(&raw_url, ALLOWED_RUNTIME_URL_PREFIXES)?;

    let expected_raw = sha256_override
        .map(str::to_string)
        .or_else(|| pinned_spec.as_ref().map(|s| s.archive_sha256.clone()))
        .ok_or_else(|| {
            CliError::UsageOrSchema(
                "runtime install requires a pinned 64-character --sha256 digest when overriding the pinned release manifest"
                    .to_string(),
            )
        })?;
    let expected_sha = validate_sha256_hex_non_placeholder(&expected_raw, "--sha256")?;

    let dylib_name = pinned_spec
        .as_ref()
        .map(|s| s.dylib_filename.as_str())
        .unwrap_or_else(|| platform_ort_dylib_candidates()[0]);
    let dylib_dest = runtimes_dir.join(dylib_name);
    let sidecar_dest = runtimes_dir.join(format!("{dylib_name}.sha256"));

    if dry_run {
        return Ok(RuntimeInstallCliReport {
            dry_run: true,
            installed: false,
            airgapped: false,
            provider: provider.as_str().to_string(),
            runtimes_dir: runtimes_dir.to_string_lossy().to_string(),
            source_url: validated_url,
            expected_sha256: expected_sha,
            destination_dylib_path: dylib_dest.to_string_lossy().to_string(),
            destination_sidecar_path: sidecar_dest.to_string_lossy().to_string(),
            pinned_spec,
            download_bytes: None,
            verified_dylib_sha256: None,
            verified_dylib_bytes: None,
            message: format!(
                "Dry-run: verified pinned ONNX Runtime plan ready for provider '{}' (no network or disk writes performed)",
                provider.as_str()
            ),
        });
    }

    let (tmp_path, actual_sha, byte_len) = download_https_to_temp_file(
        &validated_url,
        runtimes_dir,
        "ort-runtime",
        MAX_CLI_RUNTIME_BYTES,
        ALLOWED_RUNTIME_URL_PREFIXES,
    )?;

    if !constant_time_eq(actual_sha.as_bytes(), expected_sha.as_bytes()) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CliError::IntegrityBlocker(format!(
            "ONNX Runtime archive SHA-256 verification failed: expected {expected_sha}, got {actual_sha}"
        )));
    }

    let raw_bytes = read_regular_file_bounded(&tmp_path, MAX_CLI_RUNTIME_BYTES, "ORT runtime")?;
    let _ = fs::remove_file(&tmp_path);
    let lower_url = validated_url.to_ascii_lowercase();
    let is_zip = lower_url.ends_with(".zip")
        || lower_url.ends_with(".nupkg")
        || (raw_bytes.len() >= 4
            && raw_bytes[0] == b'P'
            && raw_bytes[1] == b'K'
            && raw_bytes[2] == 0x03
            && raw_bytes[3] == 0x04);
    let is_tgz = lower_url.ends_with(".tgz")
        || lower_url.ends_with(".tar.gz")
        || (raw_bytes.len() >= 2 && raw_bytes[0] == 0x1f && raw_bytes[1] == 0x8b);
    let member_hint = pinned_spec
        .as_ref()
        .and_then(|s| s.archive_member_path.as_deref());
    let dylib_bytes = if is_zip {
        extract_dylib_from_zip_with_hint(&raw_bytes, dylib_name, member_hint)?
    } else if is_tgz {
        extract_dylib_from_tgz(&raw_bytes, MAX_CLI_MODEL_BYTES)?
    } else {
        raw_bytes
    };

    let dylib_sha = hash_bytes_sha256(&dylib_bytes);
    write_atomic_private(&dylib_dest, &dylib_bytes)?;
    write_atomic_private(
        &sidecar_dest,
        format!("{dylib_sha}  {dylib_name}\n").as_bytes(),
    )?;

    let verified = verify_ort_runtime_in_dir(runtimes_dir)
        .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

    Ok(RuntimeInstallCliReport {
        dry_run: false,
        installed: true,
        airgapped: false,
        provider: provider.as_str().to_string(),
        runtimes_dir: runtimes_dir.to_string_lossy().to_string(),
        source_url: validated_url,
        expected_sha256: expected_sha,
        destination_dylib_path: verified.dylib_path.to_string_lossy().to_string(),
        destination_sidecar_path: verified.sidecar_path.to_string_lossy().to_string(),
        pinned_spec,
        download_bytes: Some(byte_len),
        verified_dylib_sha256: Some(verified.sha256.clone()),
        verified_dylib_bytes: Some(verified.byte_len),
        message: format!(
            "Installed and verified ONNX Runtime for provider '{}' -> {}",
            provider.as_str(),
            verified.dylib_path.display()
        ),
    })
}

/// Dispatch `runtime status`, `runtime verify`, or `runtime install` respecting `--json` and `--airgapped`.
pub fn run_runtime_command(
    action: RuntimeAction,
    json_mode: bool,
    airgapped: bool,
) -> Result<(String, i32), CliError> {
    match action {
        RuntimeAction::Status {
            provider,
            device_id,
            runtimes_dir,
        } => {
            let dir = runtimes_dir.unwrap_or_else(ort_default_runtimes_dir);
            let status = runtime_status_cli(&dir, provider, device_id, airgapped);
            let text = if json_mode {
                serde_json::to_string_pretty(&status)?
            } else {
                let fallback_note = status
                    .report
                    .fallback_reason
                    .as_deref()
                    .map(|r| format!(" fallback={r}"))
                    .unwrap_or_default();
                format!(
                    "runtime status: installed={} verified={} active_provider={} fp16_capable={} airgapped={} available={:?}{}",
                    status.installed,
                    status.verified,
                    status.report.active_provider,
                    status.report.fp16_capable,
                    status.airgapped,
                    status.report.available_providers,
                    fallback_note
                )
            };
            Ok((text, EXIT_OK))
        }
        RuntimeAction::Verify {
            runtimes_dir,
            expected_sha256,
        } => {
            let dir = runtimes_dir.unwrap_or_else(ort_default_runtimes_dir);
            let (report, code) = runtime_verify_cli(&dir, expected_sha256.as_deref())?;
            let text = if json_mode {
                serde_json::to_string_pretty(&report)?
            } else if report.valid {
                format!(
                    "ONNX Runtime VERIFIED: {} (sha256={}, bytes={}, owner_only={}, symlink_free={})",
                    report.dylib_path.as_deref().unwrap_or(""),
                    report.sha256.as_deref().unwrap_or(""),
                    report.byte_len.unwrap_or(0),
                    report.owner_only_verified,
                    report.symlink_free_verified
                )
            } else {
                format!(
                    "ONNX Runtime VERIFY FAILED ({}): {}",
                    report.error_code.as_deref().unwrap_or("ORT_VERIFY_FAILED"),
                    report.reasons.join("; ")
                )
            };
            Ok((text, code))
        }
        RuntimeAction::Install {
            provider,
            dry_run,
            device_id,
            url,
            sha256,
            version,
            runtimes_dir,
        } => {
            let dir = runtimes_dir.unwrap_or_else(ort_default_runtimes_dir);
            let report = runtime_install_cli(
                provider,
                device_id,
                dry_run,
                url.as_deref(),
                sha256.as_deref(),
                &version,
                &dir,
                airgapped,
            )?;
            let text = if json_mode {
                serde_json::to_string_pretty(&report)?
            } else if report.dry_run {
                format!(
                    "DRY-RUN runtime install (provider={}): url={} expected_sha256={} -> {}",
                    report.provider,
                    report.source_url,
                    report.expected_sha256,
                    report.destination_dylib_path
                )
            } else {
                format!(
                    "Installed verified ONNX Runtime (provider={}): {} (sha256={})",
                    report.provider,
                    report.destination_dylib_path,
                    report.verified_dylib_sha256.as_deref().unwrap_or("")
                )
            };
            Ok((text, EXIT_OK))
        }
    }
}

fn parse_tar_octal_or_base256(field: &[u8]) -> Result<u64, CliError> {
    if field.is_empty() {
        return Ok(0);
    }
    if (field[0] & 0x80) != 0 {
        let mut val: u64 = u64::from(field[0] & 0x7f);
        for &b in &field[1..] {
            val = val
                .checked_shl(8)
                .ok_or_else(|| CliError::UsageOrSchema("TAR entry size overflow".to_string()))?
                | u64::from(b);
        }
        return Ok(val);
    }
    let s = std::str::from_utf8(field)
        .map_err(|_| CliError::FormatOrIo("Invalid UTF-8 in TAR octal field".to_string()))?;
    let trimmed = s.trim_matches(|c: char| c == '\0' || c.is_ascii_whitespace());
    if trimmed.is_empty() {
        return Ok(0);
    }
    u64::from_str_radix(trimmed, 8)
        .map_err(|_| CliError::FormatOrIo(format!("Invalid TAR octal number '{trimmed}'")))
}

fn tar_header_checksum_valid(hdr: &[u8; 512]) -> bool {
    let Ok(expected) = parse_tar_octal_or_base256(&hdr[148..156]) else {
        return false;
    };
    let mut sum: u64 = 0;
    for (i, &b) in hdr.iter().enumerate() {
        if (148..156).contains(&i) {
            sum += u64::from(b' ');
        } else {
            sum += u64::from(b);
        }
    }
    sum == expected
}

fn tar_cstr(field: &[u8]) -> String {
    let end = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    String::from_utf8_lossy(&field[..end]).to_string()
}

fn is_ort_shared_library_basename(basename: &str) -> bool {
    basename == "libonnxruntime.dylib"
        || (basename.starts_with("libonnxruntime.") && basename.ends_with(".dylib"))
        || basename == "libonnxruntime.so"
        || basename.starts_with("libonnxruntime.so.")
        || basename == "onnxruntime.dll"
}

fn is_safe_tar_entry_path(entry_path: &str) -> bool {
    if entry_path.is_empty()
        || entry_path.starts_with('/')
        || entry_path.contains('\\')
        || entry_path.bytes().any(|b| b < 0x20 || b == 0x7f)
    {
        return false;
    }
    !entry_path.split('/').any(|seg| seg == "..")
}

/// Clean-room `#![forbid(unsafe_code)]` bounded POSIX/USTAR `.tgz` / `.tar.gz` extractor
/// that locates and extracts the single regular `libonnxruntime.{dylib,so}*` shared library
/// entry while skipping/refusing symlinks, hardlinks, path traversal, and entries > `max_bytes`.
pub fn extract_dylib_from_tgz(tgz_bytes: &[u8], max_bytes: u64) -> Result<Vec<u8>, CliError> {
    let max_stream_bytes = max_bytes.saturating_mul(2).max(64 * 1024 * 1024);
    let mut dec = GzDecoder::new(Cursor::new(tgz_bytes)).take(max_stream_bytes.saturating_add(1));
    let mut hdr = [0u8; 512];
    let mut next_long_name: Option<String> = None;
    let mut saw_symlink_match = false;
    let mut zero_blocks = 0usize;

    loop {
        let mut read_so_far = 0usize;
        while read_so_far < 512 {
            let n = dec.read(&mut hdr[read_so_far..])?;
            if n == 0 {
                break;
            }
            read_so_far += n;
        }
        if read_so_far == 0 {
            break;
        }
        if read_so_far < 512 {
            return Err(CliError::FormatOrIo(
                "Truncated TAR header inside ONNX Runtime .tgz archive".to_string(),
            ));
        }
        if hdr.iter().all(|&b| b == 0) {
            zero_blocks += 1;
            if zero_blocks >= 2 {
                break;
            }
            continue;
        }
        zero_blocks = 0;

        if !tar_header_checksum_valid(&hdr) {
            return Err(CliError::FormatOrIo(
                "Invalid POSIX/USTAR TAR header checksum in ONNX Runtime .tgz archive".to_string(),
            ));
        }

        let size = parse_tar_octal_or_base256(&hdr[124..136])?;
        if size > max_bytes {
            return Err(CliError::UsageOrSchema(format!(
                "TAR entry size ({size} bytes) exceeds maximum limit {max_bytes}"
            )));
        }
        let padded_size = size
            .checked_add(511)
            .map(|v| (v / 512) * 512)
            .ok_or_else(|| CliError::UsageOrSchema("TAR entry padded size overflow".to_string()))?;

        let typeflag = hdr[156];
        let name_part = tar_cstr(&hdr[0..100]);
        let prefix_part = tar_cstr(&hdr[345..500]);
        let raw_path = if let Some(long_name) = next_long_name.take() {
            long_name
        } else if !prefix_part.is_empty() {
            format!("{prefix_part}/{name_part}")
        } else {
            name_part
        };

        // Handle GNU LongName ('L') and PAX extended header ('x') cleanly
        if typeflag == b'L' {
            if size > 16 * 1024 {
                return Err(CliError::UsageOrSchema(
                    "TAR GNU LongName entry exceeds 16 KiB limit".to_string(),
                ));
            }
            let mut name_buf = vec![0u8; size as usize];
            dec.read_exact(&mut name_buf)?;
            let pad = padded_size - size;
            if pad > 0 {
                std::io::copy(&mut dec.by_ref().take(pad), &mut std::io::sink())?;
            }
            let end = name_buf
                .iter()
                .position(|&b| b == 0)
                .unwrap_or(name_buf.len());
            next_long_name = Some(String::from_utf8_lossy(&name_buf[..end]).to_string());
            continue;
        }
        if typeflag == b'x' || typeflag == b'g' {
            if size > 64 * 1024 {
                return Err(CliError::UsageOrSchema(
                    "TAR PAX extended header exceeds 64 KiB limit".to_string(),
                ));
            }
            let mut pax_buf = vec![0u8; size as usize];
            dec.read_exact(&mut pax_buf)?;
            let pad = padded_size - size;
            if pad > 0 {
                std::io::copy(&mut dec.by_ref().take(pad), &mut std::io::sink())?;
            }
            if typeflag == b'x' {
                if let Ok(pax_text) = std::str::from_utf8(&pax_buf) {
                    for line in pax_text.lines() {
                        if let Some((_, rest)) = line.split_once(' ') {
                            if let Some(path_val) = rest.strip_prefix("path=") {
                                next_long_name = Some(path_val.to_string());
                            }
                        }
                    }
                }
            }
            continue;
        }

        let basename = raw_path.rsplit('/').next().unwrap_or("");
        let matches_name = is_ort_shared_library_basename(basename);

        if matches_name {
            if !is_safe_tar_entry_path(&raw_path) {
                return Err(CliError::IntegrityBlocker(format!(
                    "Refusing unsafe TAR entry path '{raw_path}' in ONNX Runtime .tgz archive"
                )));
            }
            // Refuse symlinks (b'2') and hardlinks (b'1'); skip symlink aliases (such as
            // `libonnxruntime.dylib -> libonnxruntime.1.20.1.dylib`) so the actual regular file
            // entry is extracted, and fail if only links were present.
            if typeflag == b'1' || typeflag == b'2' {
                saw_symlink_match = true;
                if padded_size > 0 {
                    std::io::copy(&mut dec.by_ref().take(padded_size), &mut std::io::sink())?;
                }
                continue;
            }
            if typeflag == b'0' || typeflag == b'\0' {
                let mut out = Vec::with_capacity((size as usize).min(64 * 1024 * 1024));
                dec.by_ref().take(size).read_to_end(&mut out)?;
                if out.len() as u64 != size || out.len() as u64 > max_bytes {
                    return Err(CliError::FormatOrIo(
                        "Truncated or oversized ONNX Runtime shared library in .tgz archive"
                            .to_string(),
                    ));
                }
                return Ok(out);
            }
        }

        if padded_size > 0 {
            let skipped = std::io::copy(&mut dec.by_ref().take(padded_size), &mut std::io::sink())?;
            if skipped != padded_size {
                return Err(CliError::FormatOrIo(
                    "Truncated TAR entry payload in ONNX Runtime .tgz archive".to_string(),
                ));
            }
        }
    }

    if saw_symlink_match {
        return Err(CliError::IntegrityBlocker(
            "Refusing symlink/hardlink-only ONNX Runtime entry inside .tgz archive".to_string(),
        ));
    }
    Err(CliError::FormatOrIo(
        "ONNX Runtime .tgz archive did not contain a regular libonnxruntime.{dylib,so}* library"
            .to_string(),
    ))
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BioImageIoImportOutput {
    pub summary: BioImageIoRdfSummary,
    pub installed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_onnx_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub installed_manifest_path: Option<String>,
}

fn assert_no_symlink_ancestors_under(base: &Path, rel: &Path) -> Result<(), CliError> {
    let base_meta = fs::symlink_metadata(base).map_err(|e| {
        CliError::FormatOrIo(format!(
            "Base directory '{}' not accessible: {e}",
            base.display()
        ))
    })?;
    if base_meta.file_type().is_symlink() || !base_meta.is_dir() {
        return Err(CliError::IntegrityBlocker(format!(
            "Refusing symlink or non-directory BioImage.IO parent '{}'",
            base.display()
        )));
    }
    let mut cur = base.to_path_buf();
    for comp in rel.components() {
        match comp {
            std::path::Component::Normal(seg) => {
                cur.push(seg);
                if let Ok(meta) = fs::symlink_metadata(&cur) {
                    if meta.file_type().is_symlink() {
                        return Err(CliError::IntegrityBlocker(format!(
                            "Refusing symlink component '{}' while resolving local BioImage.IO ONNX",
                            cur.display()
                        )));
                    }
                }
            }
            _ => {
                return Err(CliError::IntegrityBlocker(format!(
                    "Refusing non-relative BioImage.IO ONNX path '{}'",
                    rel.display()
                )));
            }
        }
    }
    Ok(())
}

fn zip_entry_matches_bioimageio_source(enclosed: &Path, target_rel: &str) -> bool {
    let target_path = Path::new(target_rel);
    if enclosed == target_path {
        return true;
    }
    // Support single top-level wrapper directory in BioImage.IO ZIP packages (e.g. `model_pkg/weights.onnx`)
    let mut comps = enclosed.components();
    comps.next().is_some() && comps.as_path() == target_path
}

pub fn import_bioimageio_package_cli(
    rdf_or_zip: &Path,
    allow_research_only: bool,
    install_into_models_dir: Option<&Path>,
) -> Result<BioImageIoImportOutput, CliError> {
    let lower = rdf_or_zip
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    let (yaml_str, summary, embedded_onnx_bytes): (String, BioImageIoRdfSummary, Option<Vec<u8>>) =
        if lower.ends_with(".zip") {
            let zip_bytes =
                read_regular_file_bounded(rdf_or_zip, MAX_CLI_MODEL_BYTES, "BioImage.IO ZIP")?;
            let mut archive = zip::ZipArchive::new(Cursor::new(&zip_bytes))
                .map_err(|e| CliError::FormatOrIo(format!("Invalid BioImage.IO ZIP: {e}")))?;

            // Pass 1: inspect entry names for path traversal and read ONLY `rdf.yaml` (<= 1 MiB).
            let mut yaml_found: Option<String> = None;
            for i in 0..archive.len() {
                let mut entry = archive.by_index(i).map_err(|e| {
                    CliError::FormatOrIo(format!("ZIP read error at entry {i}: {e}"))
                })?;
                let Some(enclosed) = entry.enclosed_name() else {
                    return Err(CliError::IntegrityBlocker(
                        "Refusing unsafe path traversal entry inside BioImage.IO ZIP".to_string(),
                    ));
                };
                let fname = enclosed
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if yaml_found.is_none()
                    && (fname == "rdf.yaml" || fname == "rdf.yml" || fname == "bioimageio.yaml")
                {
                    if entry.size() > MAX_BIOIMAGEIO_YAML_BYTES {
                        return Err(CliError::UsageOrSchema(
                            "BioImage.IO rdf.yaml exceeds 1 MiB limit".to_string(),
                        ));
                    }
                    let mut raw = Vec::new();
                    entry
                        .by_ref()
                        .take(MAX_BIOIMAGEIO_YAML_BYTES.saturating_add(1))
                        .read_to_end(&mut raw)?;
                    if raw.len() as u64 > MAX_BIOIMAGEIO_YAML_BYTES {
                        return Err(CliError::UsageOrSchema(
                            "BioImage.IO rdf.yaml exceeds 1 MiB limit".to_string(),
                        ));
                    }
                    yaml_found = Some(String::from_utf8(raw).map_err(|e| {
                        CliError::UsageOrSchema(format!(
                            "BioImage.IO rdf.yaml is not valid UTF-8: {e}"
                        ))
                    })?);
                }
            }
            let yaml = yaml_found.ok_or_else(|| {
                CliError::UsageOrSchema(
                    "BioImage.IO ZIP archive does not contain rdf.yaml".to_string(),
                )
            })?;
            let summary = parse_bioimageio_rdf_yaml(&yaml, allow_research_only)
                .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

            // Pass 2: extract ONLY the single ONNX entry named by validated `summary.onnx_source`.
            let mut matched_onnx: Option<Vec<u8>> = None;
            if install_into_models_dir.is_some() && !summary.onnx_source.starts_with("https://") {
                validate_bioimageio_relative_onnx_source(&summary.onnx_source)
                    .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;
                for i in 0..archive.len() {
                    let mut entry = archive.by_index(i).map_err(|e| {
                        CliError::FormatOrIo(format!("ZIP read error at entry {i}: {e}"))
                    })?;
                    let Some(enclosed) = entry.enclosed_name() else {
                        continue;
                    };
                    if zip_entry_matches_bioimageio_source(&enclosed, &summary.onnx_source) {
                        if entry.size() > MAX_CLI_MODEL_BYTES {
                            return Err(CliError::UsageOrSchema(
                                "ONNX file inside BioImage.IO ZIP exceeds 1 GiB limit".to_string(),
                            ));
                        }
                        let mut raw =
                            Vec::with_capacity(entry.size().min(64 * 1024 * 1024) as usize);
                        entry
                            .by_ref()
                            .take(MAX_CLI_MODEL_BYTES.saturating_add(1))
                            .read_to_end(&mut raw)?;
                        if raw.len() as u64 > MAX_CLI_MODEL_BYTES {
                            return Err(CliError::UsageOrSchema(
                                "ONNX file inside BioImage.IO ZIP exceeded 1 GiB limit during read"
                                    .to_string(),
                            ));
                        }
                        matched_onnx = Some(raw);
                        break;
                    }
                }
            }
            (yaml, summary, matched_onnx)
        } else {
            let raw = read_regular_file_bounded(
                rdf_or_zip,
                MAX_BIOIMAGEIO_YAML_BYTES,
                "BioImage.IO rdf.yaml",
            )?;
            let yaml = String::from_utf8(raw).map_err(|e| {
                CliError::UsageOrSchema(format!("BioImage.IO rdf.yaml is not valid UTF-8: {e}"))
            })?;
            let summary = parse_bioimageio_rdf_yaml(&yaml, allow_research_only)
                .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;
            (yaml, summary, None)
        };
    let _ = yaml_str;

    let mut installed = false;
    let mut installed_onnx_path = None;
    let mut installed_manifest_path = None;

    if let Some(models_dir) = install_into_models_dir {
        let candidate_bytes = if let Some(b) = embedded_onnx_bytes {
            Some(b)
        } else if !summary.onnx_source.starts_with("https://") {
            validate_bioimageio_relative_onnx_source(&summary.onnx_source)
                .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;
            if let Some(parent) = rdf_or_zip.parent() {
                let rel = Path::new(&summary.onnx_source);
                assert_no_symlink_ancestors_under(parent, rel)?;
                let candidate = parent.join(rel);
                match fs::symlink_metadata(&candidate) {
                    Ok(meta) => {
                        if meta.file_type().is_symlink() || !meta.is_file() {
                            return Err(CliError::IntegrityBlocker(format!(
                                "Refusing symlink or non-regular local BioImage.IO ONNX '{}'",
                                candidate.display()
                            )));
                        }
                        let canon_parent = fs::canonicalize(parent)?;
                        let canon_target = fs::canonicalize(&candidate)?;
                        if !canon_target.starts_with(&canon_parent) || canon_target == canon_parent
                        {
                            return Err(CliError::IntegrityBlocker(format!(
                                "Refusing BioImage.IO ONNX path escaping package directory: '{}'",
                                candidate.display()
                            )));
                        }
                        Some(read_regular_file_bounded(
                            &canon_target,
                            MAX_CLI_MODEL_BYTES,
                            "Local BioImage.IO ONNX",
                        )?)
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
                    Err(e) => return Err(CliError::FormatOrIo(e.to_string())),
                }
            } else {
                None
            }
        } else {
            None
        };

        if let Some(onnx_bytes) = candidate_bytes {
            let actual_sha = hash_bytes_sha256(&onnx_bytes);
            if !constant_time_eq(actual_sha.as_bytes(), summary.onnx_sha256.as_bytes()) {
                return Err(CliError::IntegrityBlocker(format!(
                    "BioImage.IO ONNX SHA-256 mismatch: expected {}, got {actual_sha}",
                    summary.onnx_sha256
                )));
            }
            let onnx_dest = models_dir.join(format!("{}.onnx", summary.id));
            let manifest_dest = models_dir.join(format!("{}.manifest.json", summary.id));
            write_atomic_private(&onnx_dest, &onnx_bytes)?;
            write_atomic_private(
                &manifest_dest,
                &serde_json::to_vec_pretty(&summary.manifest)?,
            )?;
            installed = true;
            installed_onnx_path = Some(onnx_dest.to_string_lossy().to_string());
            installed_manifest_path = Some(manifest_dest.to_string_lossy().to_string());
        }
    }

    Ok(BioImageIoImportOutput {
        summary,
        installed,
        installed_onnx_path,
        installed_manifest_path,
    })
}

// ---------------------------------------------------------------------------
// Unified ORT + tract-onnx Execution Engine for ALL 15 ONNX Tasks
// ---------------------------------------------------------------------------

/// Parse any of the 15 `OnnxSegmentationTask` names (accepting hyphenated or snake_case aliases).
pub fn parse_all_onnx_task_name(raw: &str) -> Result<OnnxSegmentationTask, CliError> {
    let norm = raw.trim().to_ascii_lowercase().replace('-', "_");
    match norm.as_str() {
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
        "nuclei_25d_ortho_stitch" | "nuclei25d_ortho_stitch" | "nuclei_25d" => {
            Ok(OnnxSegmentationTask::Nuclei25dOrthoStitch)
        }
        "nuclei_3d_boundary_offset" | "nuclei3d_boundary_offset" | "nuclei_3d" => {
            Ok(OnnxSegmentationTask::Nuclei3dBoundaryOffset)
        }
        "spotiflow_3d" | "spotiflow3d" => Ok(OnnxSegmentationTask::Spotiflow3d),
        "image_to_image_3d" | "careamics_3d" | "careamics3d" => {
            Ok(OnnxSegmentationTask::ImageToImage3d)
        }
        "sam2_interactive_prompt" | "sam2" => Ok(OnnxSegmentationTask::Sam2InteractivePrompt),
        "gel_bands_2d" | "gel_bands" => Ok(OnnxSegmentationTask::GelBands2d),
        "scratch_wound_2d" | "scratch_wound" => Ok(OnnxSegmentationTask::ScratchWound2d),
        "virtual_stain_2d" | "virtual_stain" => Ok(OnnxSegmentationTask::VirtualStain2d),
        "trackastra_link" | "trackastra" => Ok(OnnxSegmentationTask::TrackastraLink),
        other => Err(CliError::UsageOrSchema(format!(
            "Unsupported ONNX task '{other}'. Expected one of: stardist_2d, microsam, instanseg_2d, spotiflow_2d, image_to_image_2d, boundary_watershed_2d, nuclei_25d_ortho_stitch, nuclei_3d_boundary_offset, spotiflow_3d, image_to_image_3d, sam2_interactive_prompt, gel_bands_2d, scratch_wound_2d, virtual_stain_2d, trackastra_link"
        ))),
    }
}

/// Execute a verified ONNX model on a 4D `[N, C, H, W]` tensor using `--backend auto|ort|tract`.
/// Returns `(backend_used, verified_digest, outputs)`.
pub fn execute_onnx_nchw_with_backend(
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    input_nchw: &[f32],
    shape: [usize; 4],
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(String, VerifiedModelDigest, Vec<OnnxTensorOutput>), CliError> {
    let verified = verify_model_manifest_and_bytes(manifest, model_bytes)
        .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

    let rt_dir = runtimes_dir
        .map(PathBuf::from)
        .unwrap_or_else(ort_default_runtimes_dir);

    if matches!(backend, OnnxBackendChoice::Auto | OnnxBackendChoice::Ort) {
        let status = probe_ort_runtime(Some(&rt_dir));
        if status.available && status.verified {
            let pool = OrtSessionPool::with_runtimes_dir(rt_dir.clone(), 2, 4);
            let tensor = NamedInputTensor::new("input", shape.to_vec(), input_nchw.to_vec())?;
            match pool.run_tensors_ort(model_bytes, manifest, &[tensor]) {
                Ok(outputs) => return Ok(("ort".to_string(), verified, outputs)),
                Err(err)
                    if backend == OnnxBackendChoice::Auto && err.should_fallback_to_tract() => {}
                Err(err) if backend == OnnxBackendChoice::Ort => {
                    return Err(CliError::FormatOrIo(err.to_string()));
                }
                Err(_) if backend == OnnxBackendChoice::Auto => {
                    // Fall back cleanly to pure-Rust tract-onnx when input name or dynamic runtime fails in auto mode.
                }
                Err(err) => return Err(CliError::FormatOrIo(err.to_string())),
            }
        } else if backend == OnnxBackendChoice::Ort {
            return Err(CliError::FormatOrIo(format!(
                "Explicit --backend ort requested, but verified ONNX Runtime is unavailable: {}",
                status.message
            )));
        }
    }

    let report = run_onnx_f32_nchw(model_bytes, manifest, input_nchw, shape)?;
    Ok(("tract-onnx".to_string(), report.verified, report.outputs))
}

/// Check whether ONNX execution will attempt verified `pixelogy-ort` rather than going directly
/// to built-in pure-Rust `tract-onnx`.
fn resolve_use_ort_backend(backend: OnnxBackendChoice, runtimes_dir: Option<&Path>) -> bool {
    if !matches!(backend, OnnxBackendChoice::Auto | OnnxBackendChoice::Ort) {
        return false;
    }
    let rt_dir = runtimes_dir
        .map(PathBuf::from)
        .unwrap_or_else(ort_default_runtimes_dir);
    let status = probe_ort_runtime(Some(&rt_dir));
    status.available && status.verified
}

/// Compile a single-shape `CompiledTractNchwPlan` for a fixed 16-aligned tile shape
/// `[1, c, ceil16(max_th), ceil16(max_tw)]` ONCE before looping over tiles/Z-slices,
/// falling back cleanly to exact `[1, c, max_th, max_tw]` for fixed-shape models.
fn compile_tract_tile_plan(
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    c: usize,
    max_th: usize,
    max_tw: usize,
) -> Result<CompiledTractNchwPlan, CliError> {
    let plan_h = if max_th % 16 == 0 {
        max_th
    } else {
        max_th.div_ceil(16) * 16
    };
    let plan_w = if max_tw % 16 == 0 {
        max_tw
    } else {
        max_tw.div_ceil(16) * 16
    };
    match CompiledTractNchwPlan::compile(model_bytes, manifest, [1, c, plan_h, plan_w]) {
        Ok(plan) => Ok(plan),
        Err(first_err) if (plan_h, plan_w) != (max_th, max_tw) => {
            CompiledTractNchwPlan::compile(model_bytes, manifest, [1, c, max_th, max_tw])
                .map_err(|_| CliError::from(first_err))
        }
        Err(err) => Err(CliError::from(err)),
    }
}

/// Execute a verified 2D U-Net/CNN ONNX model on a 4D `[N, C, H, W]` tensor with automatic
/// reflect/edge padding to multiples of 16 when `(H, W)` is not 16-aligned, cropping spatial
/// output tensors back to `(H, W)` after execution. Falls back to exact-shape execution for
/// fixed-shape graphs that reject padded dimensions.
pub fn execute_onnx_nchw_with_backend_auto_pad16(
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    input_nchw: &[f32],
    shape: [usize; 4],
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(String, VerifiedModelDigest, Vec<OnnxTensorOutput>), CliError> {
    let [n, c, h, w] = shape;
    if h == 0 || w == 0 || (h % 16 == 0 && w % 16 == 0) {
        return execute_onnx_nchw_with_backend(
            model_bytes,
            manifest,
            input_nchw,
            shape,
            backend,
            runtimes_dir,
        );
    }
    let pad_h = h.div_ceil(16) * 16;
    let pad_w = w.div_ceil(16) * 16;
    let padded = reflect_pad_nchw_2d(input_nchw, shape, pad_h, pad_w)?;
    match execute_onnx_nchw_with_backend(
        model_bytes,
        manifest,
        &padded,
        [n, c, pad_h, pad_w],
        backend,
        runtimes_dir,
    ) {
        Ok((used_backend, verified, outs)) => {
            let cropped = crop_onnx_outputs_2d(outs, h, w, pad_h, pad_w, false);
            Ok((used_backend, verified, cropped))
        }
        Err(CliError::IntegrityBlocker(msg)) => Err(CliError::IntegrityBlocker(msg)),
        Err(_) => execute_onnx_nchw_with_backend(
            model_bytes,
            manifest,
            input_nchw,
            shape,
            backend,
            runtimes_dir,
        ),
    }
}

/// Execute a verified ONNX model on a 5D `[N, C, D, H, W]` tensor using `--backend auto|ort|tract`.
pub fn execute_onnx_ncdhw_with_backend(
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    input_ncdhw: &[f32],
    shape: [usize; 5],
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(String, VerifiedModelDigest, Vec<OnnxTensorOutput>), CliError> {
    let verified = verify_model_manifest_and_bytes(manifest, model_bytes)
        .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

    let rt_dir = runtimes_dir
        .map(PathBuf::from)
        .unwrap_or_else(ort_default_runtimes_dir);

    if matches!(backend, OnnxBackendChoice::Auto | OnnxBackendChoice::Ort) {
        let status = probe_ort_runtime(Some(&rt_dir));
        if status.available && status.verified {
            let pool = OrtSessionPool::with_runtimes_dir(rt_dir.clone(), 2, 4);
            let tensor = NamedInputTensor::new("input", shape.to_vec(), input_ncdhw.to_vec())?;
            match pool.run_tensors_ort(model_bytes, manifest, &[tensor]) {
                Ok(outputs) => return Ok(("ort".to_string(), verified, outputs)),
                Err(err) if backend == OnnxBackendChoice::Ort => {
                    return Err(CliError::FormatOrIo(err.to_string()));
                }
                Err(_) if backend == OnnxBackendChoice::Auto => {}
                Err(err) => return Err(CliError::FormatOrIo(err.to_string())),
            }
        } else if backend == OnnxBackendChoice::Ort {
            return Err(CliError::FormatOrIo(format!(
                "Explicit --backend ort requested, but verified ONNX Runtime is unavailable: {}",
                status.message
            )));
        }
    }

    let report = run_onnx_f32_ncdhw(model_bytes, manifest, input_ncdhw, shape)?;
    Ok(("tract-onnx".to_string(), report.verified, report.outputs))
}

fn u32_sha(vals: &[u32]) -> String {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    hash_bytes_sha256(&bytes)
}

fn f32_sha(vals: &[f32]) -> String {
    let bytes: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    hash_bytes_sha256(&bytes)
}

fn sigmoid_f32(v: f32) -> f32 {
    if (0.0..=1.0).contains(&v) {
        v
    } else {
        1.0 / (1.0 + (-v.clamp(-40.0, 40.0)).exp())
    }
}

/// Extract a 2D foreground probability plane `[H, W]` from an ONNX output tensor.
fn extract_2d_prob_plane(out: &OnnxTensorOutput, h: usize, w: usize) -> Vec<f32> {
    let hw = h * w;
    if out.data.len() == hw {
        return out.data.iter().map(|&v| sigmoid_f32(v)).collect();
    }
    // Multi-channel [1, C, H, W]: channel 0 is foreground/probability
    let slice = if out.data.len() >= hw {
        &out.data[..hw]
    } else {
        out.data.as_slice()
    };
    let mut plane = vec![0.0f32; hw];
    for (i, &v) in slice.iter().enumerate() {
        plane[i] = sigmoid_f32(v);
    }
    plane
}

/// Decode a binary 2D foreground/boundary output tensor into instance labels via `decode_boundary_watershed_2d_with_interior`.
fn decode_2d_nuclei_from_outputs(
    outputs: &[OnnxTensorOutput],
    h: usize,
    w: usize,
    params: &BoundaryWatershed2DParams,
) -> Result<(Vec<u32>, u32), CliError> {
    let out0 = outputs.first().ok_or_else(|| {
        CliError::FormatOrIo("ONNX nuclei model returned zero output tensors".to_string())
    })?;
    let hw = h * w;
    // First-party Pixelogy 2D nuclei/cell models and upstream InstanSeg models emit a single
    // 4-channel `[1, 4, H, W]` (or 8-channel dual-head `[1, 8, H, W]`) tensor encoding
    // `[seed_prob, offset_y, offset_x, sigma]` -> decode via pure-Rust `decode_instanseg_2d`.
    if outputs.len() == 1
        && out0.shape.len() == 4
        && (out0.shape[1] == 4 || out0.shape[1] == 8)
        && out0.data.len() >= 4 * hw
    {
        let inst_params = InstanSeg2DParams {
            min_area_px: params.min_area_px,
            ..InstanSeg2DParams::default()
        };
        let res = decode_instanseg_2d(
            &out0.data[0..hw],
            &out0.data[hw..2 * hw],
            &out0.data[2 * hw..3 * hw],
            &out0.data[3 * hw..4 * hw],
            h,
            w,
            &inst_params,
        )?;
        return Ok((res.labels, res.object_count));
    }
    if outputs.len() >= 3
        && outputs[0].data.len() >= hw
        && outputs[1].data.len() >= hw
        && outputs[2].data.len() >= hw
    {
        let fg: Vec<f32> = outputs[0].data[..hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let interior: Vec<f32> = outputs[1].data[..hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let bd: Vec<f32> = outputs[2].data[..hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let res = decode_boundary_watershed_2d_with_interior(&fg, &interior, &bd, h, w, params)?;
        return Ok((res.labels, res.object_count));
    }
    if outputs.len() >= 2 && outputs[0].data.len() >= hw && outputs[1].data.len() >= hw {
        let fg: Vec<f32> = outputs[0].data[..hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let bd: Vec<f32> = outputs[1].data[..hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let res = decode_boundary_watershed_2d_with_interior(&fg, &fg, &bd, h, w, params)?;
        return Ok((res.labels, res.object_count));
    }
    if out0.data.len() >= 3 * hw {
        let fg: Vec<f32> = out0.data[..hw].iter().map(|&v| sigmoid_f32(v)).collect();
        let interior: Vec<f32> = out0.data[hw..2 * hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let bd: Vec<f32> = out0.data[2 * hw..3 * hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let res = decode_boundary_watershed_2d_with_interior(&fg, &interior, &bd, h, w, params)?;
        return Ok((res.labels, res.object_count));
    }
    if out0.data.len() >= 2 * hw {
        let fg: Vec<f32> = out0.data[..hw].iter().map(|&v| sigmoid_f32(v)).collect();
        let bd: Vec<f32> = out0.data[hw..2 * hw]
            .iter()
            .map(|&v| sigmoid_f32(v))
            .collect();
        let res = decode_boundary_watershed_2d_with_interior(&fg, &fg, &bd, h, w, params)?;
        return Ok((res.labels, res.object_count));
    }
    // Single-channel foreground probability map -> derive boundary potential as (1 - fg)
    let fg = extract_2d_prob_plane(out0, h, w);
    let bd: Vec<f32> = fg.iter().map(|&p| (1.0 - p).clamp(0.0, 1.0)).collect();
    let res = decode_boundary_watershed_2d_with_interior(&fg, &fg, &bd, h, w, params)?;
    Ok((res.labels, res.object_count))
}

/// Unified runner for all 15 `OnnxSegmentationTask` variants in `models run` and `v2 onnx-run`.
#[allow(clippy::too_many_arguments)]
pub fn run_all_onnx_task_cli(
    model_bytes: &[u8],
    manifest: &OnnxModelManifest,
    task: OnnxSegmentationTask,
    input_data: &[f32],
    input_shape: &[usize],
    params_raw: Option<&str>,
    target_height: Option<usize>,
    target_width: Option<usize>,
    voxel_size_um: [f64; 3],
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<serde_json::Value, CliError> {
    let parse_opt = |raw: Option<&str>| -> Result<Option<serde_json::Value>, CliError> {
        match raw {
            None => Ok(None),
            Some(s) => {
                let txt = if Path::new(s.trim()).is_file() {
                    fs::read_to_string(s.trim())?
                } else {
                    s.to_string()
                };
                Ok(Some(serde_json::from_str(&txt)?))
            }
        }
    };
    let params_val = parse_opt(params_raw)?;

    match task {
        OnnxSegmentationTask::StarDist2d
        | OnnxSegmentationTask::MicroSamMask
        | OnnxSegmentationTask::InstanSeg2d
        | OnnxSegmentationTask::Spotiflow2d
        | OnnxSegmentationTask::ImageToImage2d
        | OnnxSegmentationTask::BoundaryWatershed2d => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "Task {:?} expects 4D NCHW shape [N,C,H,W], got {:?}",
                    task, input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let prepared = match task {
                OnnxSegmentationTask::Spotiflow2d | OnnxSegmentationTask::StarDist2d => {
                    maybe_normalize_nchw_input(input_data, shape4, 1.0, 99.8, 3)?
                }
                OnnxSegmentationTask::InstanSeg2d => maybe_normalize_nchw_input(
                    input_data,
                    shape4,
                    0.1,
                    99.9,
                    MAX_ONNX_BATCH_CHANNELS,
                )?,
                OnnxSegmentationTask::BoundaryWatershed2d => {
                    maybe_normalize_nchw_input(input_data, shape4, 0.1, 99.9, 3)?
                }
                _ => std::borrow::Cow::Borrowed(input_data),
            };
            let (used_backend, verified, outputs) = match task {
                OnnxSegmentationTask::MicroSamMask => execute_onnx_nchw_with_backend(
                    model_bytes,
                    manifest,
                    &prepared,
                    shape4,
                    backend,
                    runtimes_dir,
                )?,
                _ => execute_onnx_nchw_with_backend_auto_pad16(
                    model_bytes,
                    manifest,
                    &prepared,
                    shape4,
                    backend,
                    runtimes_dir,
                )?,
            };
            let h = shape4[2];
            let w = shape4[3];
            match task {
                OnnxSegmentationTask::StarDist2d => {
                    let p: StarDist2DParams = params_val
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default();
                    let prob_out = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo("StarDist model produced no outputs".to_string())
                    })?;
                    let dist_out = outputs.get(1).ok_or_else(|| {
                        CliError::FormatOrIo(
                            "StarDist model requires 2 outputs (prob, dist)".to_string(),
                        )
                    })?;
                    let n_rays = if dist_out.shape.len() == 4 {
                        dist_out.shape[1]
                    } else {
                        dist_out.data.len() / (h * w).max(1)
                    };
                    let seg = decode_stardist_2d(&prob_out.data, &dist_out.data, h, w, n_rays, &p)?;
                    let sha = u32_sha(&seg.labels);
                    Ok(serde_json::json!({
                        "task": "stardist_2d",
                        "backend": used_backend,
                        "verified": verified,
                        "width": seg.width,
                        "height": seg.height,
                        "object_count": seg.object_count,
                        "instances": seg.instances,
                        "labels_sha256": sha,
                    }))
                }
                OnnxSegmentationTask::MicroSamMask => {
                    let p: MicroSamParams = params_val
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default();
                    let out0 = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo("micro-SAM model produced no outputs".to_string())
                    })?;
                    let (lh, lw) = if out0.shape.len() >= 2 {
                        (
                            out0.shape[out0.shape.len() - 2],
                            out0.shape[out0.shape.len() - 1],
                        )
                    } else {
                        (h, w)
                    };
                    let th = target_height.unwrap_or(h);
                    let tw = target_width.unwrap_or(w);
                    let seg = decode_microsam_mask(&out0.data, lh, lw, th, tw, None, &p)?;
                    let sha = hash_bytes_sha256(&seg.mask);
                    Ok(serde_json::json!({
                        "task": "microsam",
                        "backend": used_backend,
                        "verified": verified,
                        "width": seg.width,
                        "height": seg.height,
                        "object_count": seg.object_count,
                        "area_px": seg.area_px,
                        "centroid_x": seg.centroid_x,
                        "centroid_y": seg.centroid_y,
                        "bbox": seg.bbox,
                        "iou_confidence": seg.iou_confidence,
                        "mask_sha256": sha,
                    }))
                }
                OnnxSegmentationTask::InstanSeg2d => {
                    let p: InstanSeg2DParams = params_val
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default();
                    let out0 = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo("InstanSeg model produced no outputs".to_string())
                    })?;
                    let (oh, ow) = if out0.shape.len() == 4 {
                        (out0.shape[2], out0.shape[3])
                    } else {
                        (h, w)
                    };
                    let ohw = oh * ow;
                    if out0.data.len() < 4 * ohw {
                        return Err(CliError::FormatOrIo(format!(
                            "InstanSeg 2D output requires at least 4 channels ({} values), got {}",
                            4 * ohw,
                            out0.data.len()
                        )));
                    }
                    let seed = &out0.data[0..ohw];
                    let off_y = &out0.data[ohw..2 * ohw];
                    let off_x = &out0.data[2 * ohw..3 * ohw];
                    let sigma = &out0.data[3 * ohw..4 * ohw];
                    let seg = decode_instanseg_2d(seed, off_y, off_x, sigma, oh, ow, &p)?;
                    let sha = u32_sha(&seg.labels);
                    Ok(serde_json::json!({
                        "task": "instanseg_2d",
                        "backend": used_backend,
                        "verified": verified,
                        "width": seg.width,
                        "height": seg.height,
                        "object_count": seg.object_count,
                        "cell_object_count": seg.cell_object_count,
                        "instances": seg.instances,
                        "labels_sha256": sha,
                    }))
                }
                OnnxSegmentationTask::Spotiflow2d => {
                    let p: Spotiflow2DParams = params_val
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default();
                    let out0 = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo("Spotiflow 2D model produced no outputs".to_string())
                    })?;
                    let hw = h * w;
                    let (prob, flow) = if outputs.len() >= 2 {
                        (outputs[0].data.as_slice(), outputs[1].data.as_slice())
                    } else if out0.data.len() >= 4 * hw {
                        (&out0.data[..hw], &out0.data[hw..4 * hw])
                    } else {
                        return Err(CliError::FormatOrIo(
                            "Spotiflow 2D output must provide probability and 3-channel stereographic flow".to_string(),
                        ));
                    };
                    if flow.len() < 3 * hw {
                        return Err(CliError::FormatOrIo(format!(
                            "Spotiflow 2D flow tensor must have 3xHxW ({}) entries, got {}",
                            3 * hw,
                            flow.len()
                        )));
                    }
                    let det = decode_spotiflow_2d_with_params(
                        prob,
                        &flow[0..hw],
                        &flow[hw..2 * hw],
                        &flow[2 * hw..3 * hw],
                        h,
                        w,
                        &p,
                    )?;
                    let sha = u32_sha(&det.labels);
                    Ok(serde_json::json!({
                        "task": "spotiflow_2d",
                        "backend": used_backend,
                        "verified": verified,
                        "width": det.width,
                        "height": det.height,
                        "object_count": det.spot_count,
                        "spot_count": det.spot_count,
                        "spots": det.spots,
                        "labels_sha256": sha,
                    }))
                }
                OnnxSegmentationTask::ImageToImage2d => {
                    let out0 = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo("ImageToImage2d model produced no outputs".to_string())
                    })?;
                    let hw = h * w;
                    let restored: Vec<f32> = out0.data.iter().take(hw).copied().collect();
                    let snr_delta = estimate_snr_delta_db(
                        &input_data[..hw.min(input_data.len())],
                        &restored,
                        h,
                        w,
                    );
                    let sha = f32_sha(&restored);
                    Ok(serde_json::json!({
                        "task": "image_to_image_2d",
                        "backend": used_backend,
                        "verified": verified,
                        "width": w,
                        "height": h,
                        "object_count": 0,
                        "restored_snr_delta_db": snr_delta,
                        "restored_sha256": sha,
                    }))
                }
                OnnxSegmentationTask::BoundaryWatershed2d => {
                    let p: BoundaryWatershed2DParams = params_val
                        .map(serde_json::from_value)
                        .transpose()?
                        .unwrap_or_default();
                    let out0 = outputs.first().ok_or_else(|| {
                        CliError::FormatOrIo(
                            "BoundaryWatershed2d model produced no outputs".to_string(),
                        )
                    })?;
                    let hw = h * w;
                    let seg = if outputs.len() >= 3
                        && outputs[0].data.len() >= hw
                        && outputs[1].data.len() >= hw
                        && outputs[2].data.len() >= hw
                    {
                        decode_boundary_watershed_2d_with_interior(
                            &outputs[0].data[..hw],
                            &outputs[1].data[..hw],
                            &outputs[2].data[..hw],
                            h,
                            w,
                            &p,
                        )?
                    } else if outputs.len() >= 2
                        && outputs[0].data.len() >= hw
                        && outputs[1].data.len() >= hw
                    {
                        decode_boundary_watershed_2d(
                            &outputs[0].data[..hw],
                            &outputs[1].data[..hw],
                            h,
                            w,
                            p.fg_thresh,
                            p.min_area_px,
                        )?
                    } else if out0.data.len() >= 3 * hw {
                        decode_boundary_watershed_2d_with_interior(
                            &out0.data[..hw],
                            &out0.data[hw..2 * hw],
                            &out0.data[2 * hw..3 * hw],
                            h,
                            w,
                            &p,
                        )?
                    } else if out0.data.len() >= 2 * hw {
                        decode_boundary_watershed_2d(
                            &out0.data[..hw],
                            &out0.data[hw..2 * hw],
                            h,
                            w,
                            p.fg_thresh,
                            p.min_area_px,
                        )?
                    } else {
                        let fg = extract_2d_prob_plane(out0, h, w);
                        let bd: Vec<f32> = fg.iter().map(|&v| (1.0 - v).clamp(0.0, 1.0)).collect();
                        decode_boundary_watershed_2d(&fg, &bd, h, w, p.fg_thresh, p.min_area_px)?
                    };
                    let sha = u32_sha(&seg.labels);
                    Ok(serde_json::json!({
                        "task": "boundary_watershed_2d",
                        "backend": used_backend,
                        "verified": verified,
                        "width": seg.width,
                        "height": seg.height,
                        "object_count": seg.object_count,
                        "instances": seg.instances,
                        "labels_sha256": sha,
                    }))
                }
                _ => unreachable!(),
            }
        }

        // ---- 9 NEW v0.3.0 ONNX TASKS ----
        OnnxSegmentationTask::Nuclei25dOrthoStitch => {
            let (c, d, h, w) = match input_shape {
                [_, c, d, h, w] => (*c, *d, *h, *w),
                [_, c, h, w] => (*c, 1usize, *h, *w),
                other => {
                    return Err(CliError::UsageOrSchema(format!(
                        "nuclei_25d_ortho_stitch expects 4D [1,C,H,W] or 5D [1,C,D,H,W], got {other:?}"
                    )));
                }
            };
            let bw_params = BoundaryWatershed2DParams::default();
            let stitch_params: OrthoStitchParams = params_val
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let hw = h * w;
            let mut xy_labels = Vec::with_capacity(d * hw);
            let mut used_backend = "tract-onnx".to_string();
            let mut verified_out: Option<VerifiedModelDigest> = None;
            let tract_plan = if !resolve_use_ort_backend(backend, runtimes_dir) {
                let plan = compile_tract_tile_plan(model_bytes, manifest, c, h, w)?;
                verified_out = Some(plan.verified().clone());
                Some(plan)
            } else {
                None
            };

            for z in 0..d {
                let mut slice_nchw = Vec::with_capacity(c * hw);
                for ch in 0..c {
                    let offset = (ch * d + z) * hw;
                    slice_nchw.extend_from_slice(&input_data[offset..offset + hw]);
                }
                let outs = if let Some(ref plan) = tract_plan {
                    plan.run_padded_and_crop(&slice_nchw, [1, c, h, w])?.outputs
                } else {
                    let (b, v, o) = execute_onnx_nchw_with_backend_auto_pad16(
                        model_bytes,
                        manifest,
                        &slice_nchw,
                        [1, c, h, w],
                        backend,
                        runtimes_dir,
                    )?;
                    used_backend = b;
                    verified_out = Some(v);
                    o
                };
                let (labels, _) = decode_2d_nuclei_from_outputs(&outs, h, w, &bw_params)?;
                xy_labels.extend_from_slice(&labels);
            }
            let stitched =
                segment_3d_25d_ortho_stitch(&xy_labels, None, None, d, h, w, &stitch_params)?;
            let sha = u32_sha(&stitched.labels);
            Ok(serde_json::json!({
                "task": "nuclei_25d_ortho_stitch",
                "backend": used_backend,
                "verified": verified_out,
                "depth": stitched.depth,
                "height": stitched.height,
                "width": stitched.width,
                "object_count": stitched.object_count,
                "labels_sha256": sha,
            }))
        }

        OnnxSegmentationTask::Nuclei3dBoundaryOffset => {
            if input_shape.len() != 5 {
                return Err(CliError::UsageOrSchema(format!(
                    "nuclei_3d_boundary_offset expects 5D [N,C,D,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape5 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
                input_shape[4],
            ];
            let p: Nuclei3dBoundaryOffsetParams = params_val
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let (used_backend, verified, outputs) = execute_onnx_ncdhw_with_backend(
                model_bytes,
                manifest,
                input_data,
                shape5,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("nuclei_3d_boundary_offset produced zero outputs".to_string())
            })?;
            let (d, h, w) = (shape5[2], shape5[3], shape5[4]);
            let dhw = d * h * w;
            let (buf, channels) = if out0.data.len() == 5 * dhw {
                (out0.data.clone(), 5usize)
            } else if out0.data.len() == 2 * dhw {
                (out0.data.clone(), 2usize)
            } else if out0.data.len() == dhw {
                // Single-channel probability output -> synthesize [fg, 1-fg] 2-channel layout
                let mut two = Vec::with_capacity(2 * dhw);
                for &v in &out0.data {
                    two.push(sigmoid_f32(v));
                }
                for &v in &out0.data {
                    two.push((1.0 - sigmoid_f32(v)).clamp(0.0, 1.0));
                }
                (two, 2usize)
            } else {
                return Err(CliError::FormatOrIo(format!(
                    "Unexpected nuclei_3d_boundary_offset output length {} for {d}x{h}x{w}",
                    out0.data.len()
                )));
            };
            let decoded =
                decode_nuclei_3d_boundary_offset(&buf, channels, d, h, w, voxel_size_um, &p)?;
            let sha = u32_sha(&decoded.labels);
            Ok(serde_json::json!({
                "task": "nuclei_3d_boundary_offset",
                "backend": used_backend,
                "verified": verified,
                "depth": decoded.depth,
                "height": decoded.height,
                "width": decoded.width,
                "voxel_size_um": decoded.voxel_size_um,
                "object_count": decoded.object_count,
                "instances": decoded.instances,
                "labels_sha256": sha,
            }))
        }

        OnnxSegmentationTask::Spotiflow3d => {
            if input_shape.len() != 5 {
                return Err(CliError::UsageOrSchema(format!(
                    "spotiflow_3d expects 5D [N,C,D,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape5 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
                input_shape[4],
            ];
            let p: Spotiflow3dParams = params_val
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let (used_backend, verified, outputs) = execute_onnx_ncdhw_with_backend(
                model_bytes,
                manifest,
                input_data,
                shape5,
                backend,
                runtimes_dir,
            )?;
            let (d, h, w) = (shape5[2], shape5[3], shape5[4]);
            let dhw = d * h * w;
            let (prob, flow): (Vec<f32>, Vec<f32>) = if outputs.len() >= 2
                && outputs[0].data.len() == dhw
                && outputs[1].data.len() == 4 * dhw
            {
                (outputs[0].data.clone(), outputs[1].data.clone())
            } else if let Some(out0) = outputs.first() {
                if out0.data.len() == 5 * dhw {
                    (out0.data[..dhw].to_vec(), out0.data[dhw..5 * dhw].to_vec())
                } else if out0.data.len() == dhw {
                    // Single-channel probability output -> identity unit north-pole flow (1, 0, 0, 0)
                    let mut fl = vec![0.0f32; 4 * dhw];
                    for v in &mut fl[..dhw] {
                        *v = 1.0;
                    }
                    (out0.data.iter().map(|&v| sigmoid_f32(v)).collect(), fl)
                } else {
                    return Err(CliError::FormatOrIo(format!(
                        "Unexpected spotiflow_3d output length {} for {d}x{h}x{w}",
                        out0.data.len()
                    )));
                }
            } else {
                return Err(CliError::FormatOrIo(
                    "spotiflow_3d produced zero outputs".to_string(),
                ));
            };
            let det = decode_spotiflow_3d(&prob, &flow, d, h, w, &p)?;
            Ok(serde_json::json!({
                "task": "spotiflow_3d",
                "backend": used_backend,
                "verified": verified,
                "depth": det.depth,
                "height": det.height,
                "width": det.width,
                "object_count": det.spot_count,
                "spot_count": det.spot_count,
                "spots": det.spots,
            }))
        }

        OnnxSegmentationTask::ImageToImage3d => {
            if input_shape.len() != 5 {
                return Err(CliError::UsageOrSchema(format!(
                    "image_to_image_3d expects 5D [N,C,D,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape5 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
                input_shape[4],
            ];
            let (used_backend, verified, outputs) = execute_onnx_ncdhw_with_backend(
                model_bytes,
                manifest,
                input_data,
                shape5,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("image_to_image_3d produced zero outputs".to_string())
            })?;
            let (d, h, w) = (shape5[2], shape5[3], shape5[4]);
            let dhw = d * h * w;
            let restored: Vec<f32> = out0.data.iter().take(dhw).copied().collect();
            let mid = d / 2;
            let hw = h * w;
            let snr_delta =
                if (mid + 1) * hw <= restored.len() && (mid + 1) * hw <= input_data.len() {
                    estimate_snr_delta_db(
                        &input_data[mid * hw..(mid + 1) * hw],
                        &restored[mid * hw..(mid + 1) * hw],
                        h,
                        w,
                    )
                } else {
                    0.0
                };
            let sha = f32_sha(&restored);
            Ok(serde_json::json!({
                "task": "image_to_image_3d",
                "backend": used_backend,
                "verified": verified,
                "depth": d,
                "height": h,
                "width": w,
                "object_count": 0,
                "restored_snr_delta_db": snr_delta,
                "restored_sha256": sha,
            }))
        }

        OnnxSegmentationTask::Sam2InteractivePrompt => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "sam2_interactive_prompt expects 4D [N,C,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let p: Sam2PromptParams = params_val
                .map(serde_json::from_value)
                .transpose()?
                .unwrap_or_default();
            let (used_backend, verified, outputs) = execute_onnx_nchw_with_backend(
                model_bytes,
                manifest,
                input_data,
                shape4,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("sam2_interactive_prompt produced zero outputs".to_string())
            })?;
            let (n_masks, lh, lw) = if out0.shape.len() == 4 {
                (out0.shape[1], out0.shape[2], out0.shape[3])
            } else if out0.shape.len() == 3 {
                (out0.shape[0], out0.shape[1], out0.shape[2])
            } else {
                (1usize, shape4[2], shape4[3])
            };
            let iou_preds = outputs
                .get(1)
                .filter(|t| t.data.len() == n_masks)
                .map(|t| t.data.clone())
                .unwrap_or_else(|| vec![0.95f32; n_masks]);
            let th = target_height.unwrap_or(shape4[2]);
            let tw = target_width.unwrap_or(shape4[3]);
            let decoded = decode_sam2_prompt(&out0.data, &iou_preds, n_masks, lh, lw, th, tw, &p)?;
            let mask_sha = hash_bytes_sha256(&decoded.mask);
            Ok(serde_json::json!({
                "task": "sam2_interactive_prompt",
                "backend": used_backend,
                "verified": verified,
                "width": decoded.width,
                "height": decoded.height,
                "object_count": if decoded.area_px > 0 { 1 } else { 0 },
                "selected_mask_index": decoded.selected_mask_index,
                "selected_iou": decoded.selected_iou,
                "area_px": decoded.area_px,
                "centroid_x": decoded.centroid_x,
                "centroid_y": decoded.centroid_y,
                "bbox": decoded.bbox,
                "contour_count": decoded.contours.len(),
                "contours": decoded.contours,
                "mask_sha256": mask_sha,
            }))
        }

        OnnxSegmentationTask::GelBands2d => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "gel_bands_2d expects 4D [N,C,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let thresh = params_val
                .as_ref()
                .and_then(|v| v.get("prob_thresh").and_then(|x| x.as_f64()))
                .unwrap_or(0.5) as f32;
            let (used_backend, verified, outputs) = execute_onnx_nchw_with_backend_auto_pad16(
                model_bytes,
                manifest,
                input_data,
                shape4,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("gel_bands_2d produced zero outputs".to_string())
            })?;
            let (h, w) = (shape4[2], shape4[3]);
            let prob = extract_2d_prob_plane(out0, h, w);
            let mask: Vec<u8> = prob.iter().map(|&p| u8::from(p >= thresh)).collect();
            let band_px = mask.iter().filter(|&&b| b > 0).count();
            let bw_params = BoundaryWatershed2DParams::default();
            let (labels, count) = decode_2d_nuclei_from_outputs(&outputs, h, w, &bw_params)?;
            Ok(serde_json::json!({
                "task": "gel_bands_2d",
                "backend": used_backend,
                "verified": verified,
                "width": w,
                "height": h,
                "object_count": count,
                "band_pixel_count": band_px,
                "band_area_fraction": (band_px as f64) / ((w * h).max(1) as f64),
                "mask_sha256": hash_bytes_sha256(&mask),
                "labels_sha256": u32_sha(&labels),
            }))
        }

        OnnxSegmentationTask::ScratchWound2d => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "scratch_wound_2d expects 4D [N,C,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let thresh = params_val
                .as_ref()
                .and_then(|v| v.get("prob_thresh").and_then(|x| x.as_f64()))
                .unwrap_or(0.5) as f32;
            let (used_backend, verified, outputs) = execute_onnx_nchw_with_backend_auto_pad16(
                model_bytes,
                manifest,
                input_data,
                shape4,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("scratch_wound_2d produced zero outputs".to_string())
            })?;
            let (h, w) = (shape4[2], shape4[3]);
            let prob = extract_2d_prob_plane(out0, h, w);
            let mask: Vec<u8> = prob.iter().map(|&p| u8::from(p >= thresh)).collect();
            let wound_px = mask.iter().filter(|&&b| b > 0).count();
            let open_pct = 100.0 * (wound_px as f64) / ((w * h).max(1) as f64);
            Ok(serde_json::json!({
                "task": "scratch_wound_2d",
                "backend": used_backend,
                "verified": verified,
                "width": w,
                "height": h,
                "object_count": usize::from(wound_px > 0),
                "wound_area_px": wound_px,
                "open_area_pct": open_pct,
                "mask_sha256": hash_bytes_sha256(&mask),
            }))
        }

        OnnxSegmentationTask::VirtualStain2d => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "virtual_stain_2d expects 4D [N,C,H,W], got {:?}",
                    input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let (used_backend, verified, outputs) = execute_onnx_nchw_with_backend_auto_pad16(
                model_bytes,
                manifest,
                input_data,
                shape4,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("virtual_stain_2d produced zero outputs".to_string())
            })?;
            let (h, w) = (shape4[2], shape4[3]);
            let hw = h * w;
            let predicted: Vec<f32> = out0.data.iter().take(hw).copied().collect();
            let mean_val = if predicted.is_empty() {
                0.0
            } else {
                predicted.iter().map(|&v| f64::from(v)).sum::<f64>() / (predicted.len() as f64)
            };
            Ok(serde_json::json!({
                "task": "virtual_stain_2d",
                "backend": used_backend,
                "verified": verified,
                "width": w,
                "height": h,
                "object_count": 0,
                "predicted_mean_intensity": mean_val,
                "predicted_sha256": f32_sha(&predicted),
            }))
        }

        OnnxSegmentationTask::TrackastraLink => {
            if input_shape.len() != 4 {
                return Err(CliError::UsageOrSchema(format!(
                    "trackastra_link expects 4D [N,C,H,W] association feature tensor, got {:?}",
                    input_shape
                )));
            }
            let shape4 = [
                input_shape[0],
                input_shape[1],
                input_shape[2],
                input_shape[3],
            ];
            let link_thresh = params_val
                .as_ref()
                .and_then(|v| v.get("link_thresh").and_then(|x| x.as_f64()))
                .unwrap_or(0.5) as f32;
            let (used_backend, verified, outputs) = execute_onnx_nchw_with_backend(
                model_bytes,
                manifest,
                input_data,
                shape4,
                backend,
                runtimes_dir,
            )?;
            let out0 = outputs.first().ok_or_else(|| {
                CliError::FormatOrIo("trackastra_link produced zero outputs".to_string())
            })?;
            let rows = if out0.shape.len() >= 2 {
                out0.shape[out0.shape.len() - 2]
            } else {
                shape4[2]
            };
            let cols = if out0.shape.len() >= 2 {
                out0.shape[out0.shape.len() - 1]
            } else {
                shape4[3]
            };
            let mut links = Vec::new();
            for r in 0..rows {
                let mut best_c = None;
                let mut best_score = link_thresh;
                for c in 0..cols {
                    let idx = r * cols + c;
                    if let Some(&raw) = out0.data.get(idx) {
                        let score = sigmoid_f32(raw);
                        if score >= best_score {
                            best_score = score;
                            best_c = Some(c);
                        }
                    }
                }
                if let Some(c) = best_c {
                    links.push(serde_json::json!({
                        "source_index": r,
                        "target_index": c,
                        "score": best_score,
                    }));
                }
            }
            Ok(serde_json::json!({
                "task": "trackastra_link",
                "backend": used_backend,
                "verified": verified,
                "rows": rows,
                "cols": cols,
                "object_count": links.len(),
                "link_count": links.len(),
                "links": links,
                "scores_sha256": f32_sha(&out0.data),
            }))
        }
    }
}

// ---------------------------------------------------------------------------
// High-Level Neural Model Resolution & Tiled Inference Helpers for Assays
// ---------------------------------------------------------------------------

pub struct LoadedVerifiedModel {
    pub model_id: String,
    pub model_bytes: Vec<u8>,
    pub manifest: OnnxModelManifest,
    pub verified: VerifiedModelDigest,
}

/// Resolve a model specification (`--model <id_or_path>` or default catalog ID) from
/// `~/.pixelogy/models/` (or an explicit `.onnx` path with sibling `.manifest.json`).
pub fn resolve_and_verify_model_for_assay(
    model_arg: Option<&str>,
    default_model_id: &str,
    models_dir: Option<&Path>,
) -> Result<LoadedVerifiedModel, CliError> {
    let dir = models_dir
        .map(PathBuf::from)
        .unwrap_or_else(default_models_dir);
    let spec = model_arg.unwrap_or(default_model_id).trim();
    if spec.is_empty() {
        return Err(CliError::UsageOrSchema(
            "Model specification cannot be empty".to_string(),
        ));
    }

    let (onnx_path, manifest_path) = if spec.ends_with(".onnx") || Path::new(spec).is_file() {
        let p = PathBuf::from(spec);
        let stem = p
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| CliError::UsageOrSchema("Invalid .onnx file path".to_string()))?;
        let parent = p.parent().unwrap_or_else(|| Path::new("."));
        let m1 = parent.join(format!("{stem}.manifest.json"));
        let m2 = p.with_extension("manifest.json");
        let mp = if m1.is_file() { m1 } else { m2 };
        (p, mp)
    } else {
        if !is_safe_model_id(spec) {
            return Err(CliError::UsageOrSchema(format!("Unsafe model ID '{spec}'")));
        }
        (
            dir.join(format!("{spec}.onnx")),
            dir.join(format!("{spec}.manifest.json")),
        )
    };

    if !onnx_path.is_file() || !manifest_path.is_file() {
        return Err(CliError::FormatOrIo(format!(
            "MODEL_NOT_INSTALLED: Required neural model '{}' not found (expected '{}' and '{}'). Pull or install it first via `pixelogy-hpc models pull {}`.",
            spec,
            onnx_path.display(),
            manifest_path.display(),
            spec
        )));
    }

    let model_bytes = read_regular_file_bounded(&onnx_path, MAX_CLI_MODEL_BYTES, "ONNX model")?;
    let manifest_bytes = read_regular_file_bounded(&manifest_path, 1024 * 1024, "ONNX manifest")?;
    let manifest: OnnxModelManifest = serde_json::from_slice(&manifest_bytes)?;
    let verified = verify_model_manifest_and_bytes(&manifest, &model_bytes)
        .map_err(|e| CliError::IntegrityBlocker(e.to_string()))?;

    Ok(LoadedVerifiedModel {
        model_id: manifest.id.clone(),
        model_bytes,
        manifest,
        verified,
    })
}

/// Check if a model is installed locally (used by `--engine auto`).
pub fn is_model_installed_locally(
    model_arg: Option<&str>,
    default_model_id: &str,
    models_dir: Option<&Path>,
) -> bool {
    resolve_and_verify_model_for_assay(model_arg, default_model_id, models_dir).is_ok()
}

pub struct NeuralNuclei2dOutput {
    pub labels: Vec<u32>,
    pub object_count: u32,
    pub backend: String,
    pub verified: VerifiedModelDigest,
    pub tile_count: usize,
}

/// Internal tiled 2D neural nuclei segmentation sharing an optional pre-compiled
/// `CompiledTractNchwPlan` across Z-slices to eliminate redundant hashing & graph compilation.
#[allow(clippy::too_many_arguments)]
fn run_neural_nuclei_2d_tiled_with_plan(
    channels_f32: &[Vec<f32>],
    width: usize,
    height: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
    min_area_px: Option<usize>,
    cached_plan: Option<&CompiledTractNchwPlan>,
) -> Result<NeuralNuclei2dOutput, CliError> {
    let c = channels_f32.len();
    if c == 0 {
        return Err(CliError::UsageOrSchema(
            "Neural 2D segmentation requires >= 1 channel".to_string(),
        ));
    }
    let hw = width * height;
    let mut bw_params = BoundaryWatershed2DParams::default();
    if let Some(ma) = min_area_px {
        bw_params.min_area_px = ma;
    }

    // Use overlap tiling on large planes (> 512x512); single tile for smaller planes.
    let tile_size = 512usize.min(width.max(height).max(1));
    let overlap = if width > 512 || height > 512 { 32 } else { 0 };
    let specs = plan_overlap_tiles(height, width, tile_size, overlap)?;

    let local_plan = if cached_plan.is_none() && !resolve_use_ort_backend(backend, runtimes_dir) {
        let max_th = specs
            .iter()
            .map(|s| s.height)
            .max()
            .unwrap_or(height)
            .max(1);
        let max_tw = specs.iter().map(|s| s.width).max().unwrap_or(width).max(1);
        Some(compile_tract_tile_plan(
            &model.model_bytes,
            &model.manifest,
            c,
            max_th,
            max_tw,
        )?)
    } else {
        None
    };
    let active_plan = cached_plan.or(local_plan.as_ref());

    let run_one_tile =
        |spec: &pixelogy_engine::onnx::OverlapTileSpec| -> Result<(String, TileInstanceLabels), CliError> {
        let th = spec.height;
        let tw = spec.width;
        let mut nchw = Vec::with_capacity(c * th * tw);
        for ch_plane in channels_f32 {
            for y in 0..th {
                let src_row = (spec.y0 + y) * width + spec.x0;
                nchw.extend_from_slice(&ch_plane[src_row..src_row + tw]);
            }
        }
        let norm_nchw = normalize_nchw_percentile(&nchw, [1, c, th, tw], 0.1, 99.9).unwrap_or(nchw);
        let (tile_backend, outs) = if let Some(plan) = active_plan {
            (
                "tract-onnx".to_string(),
                plan.run_padded_and_crop(&norm_nchw, [1, c, th, tw])?
                    .outputs,
            )
        } else {
            let (b, _v, o) = execute_onnx_nchw_with_backend_auto_pad16(
                &model.model_bytes,
                &model.manifest,
                &norm_nchw,
                [1, c, th, tw],
                backend,
                runtimes_dir,
            )?;
            (b, o)
        };
        let (tile_labels, _) = decode_2d_nuclei_from_outputs(&outs, th, tw, &bw_params)?;
        Ok((
            tile_backend,
            TileInstanceLabels {
                tile: spec.clone(),
                labels: tile_labels,
            },
        ))
    };

    let tile_pairs: Vec<(String, TileInstanceLabels)> =
        if cached_plan.is_none() && active_plan.is_some() && specs.len() > 1 {
            specs
                .par_iter()
                .map(run_one_tile)
                .collect::<Result<Vec<_>, _>>()?
        } else {
            specs
                .iter()
                .map(run_one_tile)
                .collect::<Result<Vec<_>, _>>()?
        };
    let mut used_backend = "tract-onnx".to_string();
    let mut tile_outputs = Vec::with_capacity(tile_pairs.len());
    for (b, t) in tile_pairs {
        used_backend = b;
        tile_outputs.push(t);
    }

    let stitched = if tile_outputs.len() == 1
        && tile_outputs[0].tile.height == height
        && tile_outputs[0].tile.width == width
    {
        let labels = tile_outputs.remove(0).labels;
        let max_id = labels.iter().copied().max().unwrap_or(0);
        (labels, max_id)
    } else {
        let res = stitch_tile_instances(height, width, &tile_outputs, 0.25)?;
        (res.labels, res.object_count)
    };

    let _ = hw;
    Ok(NeuralNuclei2dOutput {
        labels: stitched.0,
        object_count: stitched.1,
        backend: used_backend,
        verified: model.verified.clone(),
        tile_count: specs.len(),
    })
}

/// Tiled 2D neural nuclei segmentation for fluorescence (`C=1`) or brightfield RGB (`C=3`) planes.
#[allow(clippy::too_many_arguments)]
pub fn run_neural_nuclei_2d_tiled(
    channels_f32: &[Vec<f32>],
    width: usize,
    height: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
    min_area_px: Option<usize>,
) -> Result<NeuralNuclei2dOutput, CliError> {
    run_neural_nuclei_2d_tiled_with_plan(
        channels_f32,
        width,
        height,
        model,
        backend,
        runtimes_dir,
        min_area_px,
        None,
    )
}

/// 2.5D ortho-stitched 3D neural nuclei segmentation: compiles ONE `CompiledTractNchwPlan` for the
/// fixed padded tile shape before looping over Z-slices and tiles, then stitches across Z with
/// `segment_3d_25d_ortho_stitch`.
#[allow(clippy::too_many_arguments)]
pub fn run_neural_nuclei_25d_volume(
    vol_f32: &[f32],
    width: usize,
    height: usize,
    depth: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
    stitch_params: &OrthoStitchParams,
) -> Result<(Vec<u32>, u32, String), CliError> {
    let hw = width * height;
    let total_voxels = depth.checked_mul(hw).ok_or_else(|| {
        CliError::UsageOrSchema("2.5D stitch volume dimensions overflow".to_string())
    })?;
    if total_voxels > MAX_ONNX_3D_VOXELS {
        return Err(CliError::UsageOrSchema(format!(
            "2.5D stitch volume {depth}x{height}x{width} ({total_voxels} voxels) exceeds maximum {MAX_ONNX_3D_VOXELS}"
        )));
    }
    let mut xy_labels = Vec::with_capacity(total_voxels);
    let mut used_backend = "tract-onnx".to_string();

    let shared_plan = if !resolve_use_ort_backend(backend, runtimes_dir) {
        let tile_size = 512usize.min(width.max(height).max(1));
        let overlap = if width > 512 || height > 512 { 32 } else { 0 };
        let specs = plan_overlap_tiles(height, width, tile_size, overlap)?;
        let max_th = specs
            .iter()
            .map(|s| s.height)
            .max()
            .unwrap_or(height)
            .max(1);
        let max_tw = specs.iter().map(|s| s.width).max().unwrap_or(width).max(1);
        Some(compile_tract_tile_plan(
            &model.model_bytes,
            &model.manifest,
            1,
            max_th,
            max_tw,
        )?)
    } else {
        None
    };

    let slice_results: Vec<(String, Vec<u32>)> = if let Some(ref plan) = shared_plan {
        (0..depth)
            .into_par_iter()
            .map(|z| {
                let slice = vol_f32[z * hw..(z + 1) * hw].to_vec();
                let res = run_neural_nuclei_2d_tiled_with_plan(
                    &[slice],
                    width,
                    height,
                    model,
                    backend,
                    runtimes_dir,
                    None,
                    Some(plan),
                )?;
                Ok((res.backend, res.labels))
            })
            .collect::<Result<Vec<_>, CliError>>()?
    } else {
        let mut out = Vec::with_capacity(depth);
        for z in 0..depth {
            let slice = vol_f32[z * hw..(z + 1) * hw].to_vec();
            let res = run_neural_nuclei_2d_tiled_with_plan(
                &[slice],
                width,
                height,
                model,
                backend,
                runtimes_dir,
                None,
                None,
            )?;
            out.push((res.backend, res.labels));
        }
        out
    };
    for (b, lbls) in slice_results {
        used_backend = b;
        xy_labels.extend_from_slice(&lbls);
    }
    let stitched =
        segment_3d_25d_ortho_stitch(&xy_labels, None, None, depth, height, width, stitch_params)?;
    Ok((stitched.labels, stitched.object_count, used_backend))
}

/// 3D tiled neural nuclei segmentation via `plan_overlap_tiles_3d` + `decode_nuclei_3d_boundary_offset`
/// + `stitch_tile_instances_3d`.
#[allow(clippy::too_many_arguments)]
pub fn run_neural_nuclei_3d_volume(
    vol_f32: &[f32],
    width: usize,
    height: usize,
    depth: usize,
    voxel_size_um: [f64; 3],
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
    params: &Nuclei3dBoundaryOffsetParams,
) -> Result<(Vec<u32>, u32, String), CliError> {
    let tile_d = 64usize.min(depth.max(1));
    let tile_xy = 128usize.min(width.max(height).max(1));
    let ov_d = if depth > tile_d { 8 } else { 0 };
    let ov_xy = if width > tile_xy || height > tile_xy {
        16
    } else {
        0
    };
    let specs = plan_overlap_tiles_3d(
        depth,
        height,
        width,
        [tile_d, tile_xy, tile_xy],
        [ov_d, ov_xy, ov_xy],
    )?;

    let mut tiles = Vec::with_capacity(specs.len());
    let mut used_backend = "tract-onnx".to_string();

    for spec in &specs {
        let (td, th, tw) = (spec.depth, spec.height, spec.width);
        let mut patch = Vec::with_capacity(td * th * tw);
        for z in 0..td {
            let gz = spec.z0 + z;
            for y in 0..th {
                let gy = spec.y0 + y;
                let row = (gz * height + gy) * width + spec.x0;
                patch.extend_from_slice(&vol_f32[row..row + tw]);
            }
        }
        let (b, _v, outs) = execute_onnx_ncdhw_with_backend(
            &model.model_bytes,
            &model.manifest,
            &patch,
            [1, 1, td, th, tw],
            backend,
            runtimes_dir,
        )?;
        used_backend = b;
        let out0 = outs.first().ok_or_else(|| {
            CliError::FormatOrIo("3D nuclei model returned zero outputs".to_string())
        })?;
        let dhw = td * th * tw;
        let (buf, channels) = if out0.data.len() == 5 * dhw {
            (out0.data.clone(), 5usize)
        } else if out0.data.len() == 2 * dhw {
            (out0.data.clone(), 2usize)
        } else if out0.data.len() == dhw {
            let mut two = Vec::with_capacity(2 * dhw);
            for &v in &out0.data {
                two.push(sigmoid_f32(v));
            }
            for &v in &out0.data {
                two.push((1.0 - sigmoid_f32(v)).clamp(0.0, 1.0));
            }
            (two, 2usize)
        } else {
            return Err(CliError::FormatOrIo(format!(
                "Unexpected 3D nuclei output tensor length {} for {td}x{th}x{tw}",
                out0.data.len()
            )));
        };
        let dec =
            decode_nuclei_3d_boundary_offset(&buf, channels, td, th, tw, voxel_size_um, params)?;
        tiles.push(TileInstanceLabels3d {
            tile: spec.clone(),
            labels: dec.labels,
        });
    }

    if tiles.len() == 1
        && tiles[0].tile.depth == depth
        && tiles[0].tile.height == height
        && tiles[0].tile.width == width
    {
        let labels = tiles.remove(0).labels;
        let count = labels.iter().copied().max().unwrap_or(0);
        return Ok((labels, count, used_backend));
    }

    let stitched = stitch_tile_instances_3d(depth, height, width, &tiles, 0.25)?;
    Ok((stitched.labels, stitched.object_count, used_backend))
}

/// Neural 2D scratch-wound mask inference for a single frame (`0` = cell sheet, `1` = open scratch).
pub fn run_neural_scratch_frame_2d(
    frame_f32: &[f32],
    width: usize,
    height: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
    prob_thresh: f32,
) -> Result<(Vec<u8>, String), CliError> {
    let norm = normalize_nchw_percentile(frame_f32, [1, 1, height, width], 0.1, 99.9)
        .unwrap_or_else(|_| frame_f32.to_vec());
    let (used_backend, _v, outs) = execute_onnx_nchw_with_backend_auto_pad16(
        &model.model_bytes,
        &model.manifest,
        &norm,
        [1, 1, height, width],
        backend,
        runtimes_dir,
    )?;
    let out0 = outs.first().ok_or_else(|| {
        CliError::FormatOrIo("Scratch wound model produced zero outputs".to_string())
    })?;
    let prob = extract_2d_prob_plane(out0, height, width);
    let mask = prob
        .into_iter()
        .map(|p| u8::from(p >= prob_thresh))
        .collect();
    Ok((mask, used_backend))
}

/// Neural 2D gel/Western blot band probability map inference.
pub fn run_neural_gel_bands_2d(
    plane_f32: &[f32],
    width: usize,
    height: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(Vec<f32>, String), CliError> {
    let norm = normalize_nchw_percentile(plane_f32, [1, 1, height, width], 0.1, 99.9)
        .unwrap_or_else(|_| plane_f32.to_vec());
    let (used_backend, _v, outs) = execute_onnx_nchw_with_backend_auto_pad16(
        &model.model_bytes,
        &model.manifest,
        &norm,
        [1, 1, height, width],
        backend,
        runtimes_dir,
    )?;
    let out0 = outs
        .first()
        .ok_or_else(|| CliError::FormatOrIo("Gel bands model produced zero outputs".to_string()))?;
    Ok((extract_2d_prob_plane(out0, height, width), used_backend))
}

/// Tiled 2D neural restoration (`image_to_image_2d` or `virtual_stain_2d`) with Hann blending,
/// automatic `[0, 1]` percentile scaling/unscaling for raw 8-bit/16-bit/float32 fluorescence
/// intensities, and cached single-shape `CompiledTractNchwPlan` execution.
pub fn run_neural_restore_2d_tiled(
    plane_f32: &[f32],
    width: usize,
    height: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(Vec<f32>, f64, String), CliError> {
    // Normalize raw non-negative intensities (> 1.0) into [0, 1] using whole-plane (0.1, 99.9)
    // percentiles so tiled denoiser seams match consistently, then rescale back to physical units.
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in plane_f32 {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if v > max_v {
                max_v = v;
            }
        }
    }
    let (scaled_plane, rescale_params): (std::borrow::Cow<'_, [f32]>, Option<(f32, f32)>) =
        if min_v.is_finite() && max_v.is_finite() && min_v >= 0.0 && max_v > 1.0 {
            let mut finite: Vec<f32> = plane_f32
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect();
            finite.sort_by(f32::total_cmp);
            let n = finite.len();
            let q = |pct: f64| -> f32 {
                if n <= 1 {
                    return finite.first().copied().unwrap_or(0.0);
                }
                let pos = (pct / 100.0) * ((n - 1) as f64);
                let lo_i = pos.floor() as usize;
                let hi_i = (lo_i + 1).min(n - 1);
                let frac = (pos - (lo_i as f64)) as f32;
                finite[lo_i] + frac * (finite[hi_i] - finite[lo_i])
            };
            let mut lo = q(0.1);
            let mut hi = q(99.9);
            if hi - lo <= 1e-6 {
                lo = min_v;
                hi = max_v;
            }
            let span = (hi - lo).max(1e-6);
            let norm: Vec<f32> = plane_f32
                .iter()
                .map(|&v| {
                    if v.is_finite() {
                        ((v - lo) / span).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect();
            (std::borrow::Cow::Owned(norm), Some((lo, span)))
        } else {
            (std::borrow::Cow::Borrowed(plane_f32), None)
        };

    let tile_size = 512usize.min(width.max(height).max(1));
    let overlap = if width > 512 || height > 512 { 32 } else { 0 };
    let specs = plan_overlap_tiles(height, width, tile_size, overlap)?;

    let tract_plan = if !resolve_use_ort_backend(backend, runtimes_dir) {
        let max_th = specs
            .iter()
            .map(|s| s.height)
            .max()
            .unwrap_or(height)
            .max(1);
        let max_tw = specs.iter().map(|s| s.width).max().unwrap_or(width).max(1);
        Some(compile_tract_tile_plan(
            &model.model_bytes,
            &model.manifest,
            1,
            max_th,
            max_tw,
        )?)
    } else {
        None
    };

    let run_restore_tile =
        |spec: &pixelogy_engine::onnx::OverlapTileSpec| -> Result<(String, ImageToImageTile), CliError> {
        let (th, tw) = (spec.height, spec.width);
        let mut patch = Vec::with_capacity(th * tw);
        for y in 0..th {
            let row = (spec.y0 + y) * width + spec.x0;
            patch.extend_from_slice(&scaled_plane[row..row + tw]);
        }
        let (tile_backend, outs) = if let Some(ref plan) = tract_plan {
            (
                "tract-onnx".to_string(),
                plan.run_padded_and_crop(&patch, [1, 1, th, tw])?.outputs,
            )
        } else {
            let (b, _v, o) = execute_onnx_nchw_with_backend_auto_pad16(
                &model.model_bytes,
                &model.manifest,
                &patch,
                [1, 1, th, tw],
                backend,
                runtimes_dir,
            )?;
            (b, o)
        };
        let out0 = outs.first().ok_or_else(|| {
            CliError::FormatOrIo("Restoration 2D model returned zero outputs".to_string())
        })?;
        Ok((
            tile_backend,
            ImageToImageTile {
                tile: spec.clone(),
                plane: out0.data.iter().take(th * tw).copied().collect(),
            },
        ))
    };

    let restore_pairs: Vec<(String, ImageToImageTile)> = if tract_plan.is_some() && specs.len() > 1
    {
        specs
            .par_iter()
            .map(run_restore_tile)
            .collect::<Result<Vec<_>, _>>()?
    } else {
        specs
            .iter()
            .map(run_restore_tile)
            .collect::<Result<Vec<_>, _>>()?
    };
    let mut used_backend = "tract-onnx".to_string();
    let mut tiles = Vec::with_capacity(restore_pairs.len());
    for (b, t) in restore_pairs {
        used_backend = b;
        tiles.push(t);
    }

    let mut restored =
        if tiles.len() == 1 && tiles[0].tile.height == height && tiles[0].tile.width == width {
            tiles.remove(0).plane
        } else {
            blend_image_to_image_tiles(&tiles, height, width)?
        };
    if let Some((lo, span)) = rescale_params {
        for v in &mut restored {
            *v = (*v) * span + lo;
        }
    }
    let snr_delta = estimate_snr_delta_db(plane_f32, &restored, height, width);
    Ok((restored, snr_delta, used_backend))
}

/// Tiled 3D neural volume restoration (`image_to_image_3d`) with 3D Hann blending.
pub fn run_neural_restore_3d_tiled(
    vol_f32: &[f32],
    width: usize,
    height: usize,
    depth: usize,
    model: &LoadedVerifiedModel,
    backend: OnnxBackendChoice,
    runtimes_dir: Option<&Path>,
) -> Result<(Vec<f32>, f64, String), CliError> {
    let tile_d = 64usize.min(depth.max(1));
    let tile_xy = 128usize.min(width.max(height).max(1));
    let ov_d = if depth > tile_d { 8 } else { 0 };
    let ov_xy = if width > tile_xy || height > tile_xy {
        16
    } else {
        0
    };
    let specs = plan_overlap_tiles_3d(
        depth,
        height,
        width,
        [tile_d, tile_xy, tile_xy],
        [ov_d, ov_xy, ov_xy],
    )?;
    let mut tiles = Vec::with_capacity(specs.len());
    let mut used_backend = "tract-onnx".to_string();

    for spec in &specs {
        let (td, th, tw) = (spec.depth, spec.height, spec.width);
        let mut patch = Vec::with_capacity(td * th * tw);
        for z in 0..td {
            let gz = spec.z0 + z;
            for y in 0..th {
                let gy = spec.y0 + y;
                let row = (gz * height + gy) * width + spec.x0;
                patch.extend_from_slice(&vol_f32[row..row + tw]);
            }
        }
        let (b, _v, outs) = execute_onnx_ncdhw_with_backend(
            &model.model_bytes,
            &model.manifest,
            &patch,
            [1, 1, td, th, tw],
            backend,
            runtimes_dir,
        )?;
        used_backend = b;
        let out0 = outs.first().ok_or_else(|| {
            CliError::FormatOrIo("Restoration 3D model returned zero outputs".to_string())
        })?;
        tiles.push(ImageToImageTile3d {
            tile: spec.clone(),
            volume: out0.data.iter().take(td * th * tw).copied().collect(),
        });
    }

    let restored = if tiles.len() == 1
        && tiles[0].tile.depth == depth
        && tiles[0].tile.height == height
        && tiles[0].tile.width == width
    {
        tiles.remove(0).volume
    } else {
        blend_image_to_image_tiles_3d(&tiles, depth, height, width)?
    };
    let mid = depth / 2;
    let hw = width * height;
    let snr_delta = estimate_snr_delta_db(
        &vol_f32[mid * hw..(mid + 1) * hw],
        &restored[mid * hw..(mid + 1) * hw],
        height,
        width,
    );
    Ok((restored, snr_delta, used_backend))
}

/// Build an `OnnxSegmentationParams` bundle helper (kept for compatibility with `run_onnx_segmentation_from_bytes`).
pub fn empty_onnx_segmentation_params() -> OnnxSegmentationParams {
    OnnxSegmentationParams::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::write::GzEncoder;
    use flate2::Compression;

    fn build_in_memory_tgz(entries: &[(&str, u8, &[u8])]) -> Vec<u8> {
        let mut tar = Vec::new();
        for &(name, typeflag, payload) in entries {
            let mut hdr = [0u8; 512];
            let name_bytes = name.as_bytes();
            assert!(name_bytes.len() <= 100);
            hdr[..name_bytes.len()].copy_from_slice(name_bytes);
            hdr[100..108].copy_from_slice(b"0000644\0");
            hdr[108..116].copy_from_slice(b"0000000\0");
            hdr[116..124].copy_from_slice(b"0000000\0");
            let size_oct = format!("{:011o}\0", payload.len());
            hdr[124..136].copy_from_slice(size_oct.as_bytes());
            hdr[136..148].copy_from_slice(b"00000000000\0");
            hdr[148..156].copy_from_slice(b"        ");
            hdr[156] = typeflag;
            hdr[257..263].copy_from_slice(b"ustar\0");
            hdr[263..265].copy_from_slice(b"00");
            let chksum: u32 = hdr.iter().map(|&b| u32::from(b)).sum();
            let chk_oct = format!("{chksum:06o}\0 ");
            hdr[148..156].copy_from_slice(chk_oct.as_bytes());
            tar.extend_from_slice(&hdr);
            tar.extend_from_slice(payload);
            let rem = payload.len() % 512;
            if rem != 0 {
                tar.resize(tar.len() + (512 - rem), 0);
            }
        }
        tar.resize(tar.len() + 1024, 0);

        let mut enc = GzEncoder::new(Vec::new(), Compression::default());
        enc.write_all(&tar).unwrap();
        enc.finish().unwrap()
    }

    #[test]
    fn cli_redirect_allowlist_ssrf_guard_and_header_parser() {
        let headers = "HTTP/2 302\r\ncontent-type: text/plain\r\nlocation: https://cas-bridge.xethub.hf.co/xet-bridge-us/abc/model.onnx\r\n\r\n";
        let parsed = parse_http_status_and_location(headers).unwrap();
        assert_eq!(parsed.0, 302);
        let loc = parsed.1.unwrap();

        // Allowlisted HF CDN and GitHub Releases redirect hosts pass
        assert!(resolve_redirect_hop_url(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            &loc,
            ALLOWED_MODEL_URL_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_hop_url(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://cdn-lfs-eu-1.hf.co/repos/abc/model.onnx",
            ALLOWED_MODEL_URL_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_hop_url(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://us.aws.cdn.hf.co/xet-bridge-us/abc/model.onnx",
            ALLOWED_MODEL_URL_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_hop_url(
            "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "/api/resolve-cache/models/abc",
            ALLOWED_MODEL_URL_PREFIXES,
        )
        .is_ok());
        assert!(resolve_redirect_hop_url(
            "https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/ort.tgz",
            "https://objects.githubusercontent.com/github-production-release-asset/ort.tgz",
            ALLOWED_RUNTIME_URL_PREFIXES,
        )
        .is_ok());

        // Untrusted redirect targets, http:// downgrades, and loopback/private IPs are blocked
        for bad_loc in [
            "https://evil.example.com/model.onnx",
            "http://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
            "https://127.0.0.1/model.onnx",
            "https://huggingface.co@127.0.0.1/model.onnx",
            "https://169.254.169.254/latest/meta-data/",
            "//evil.example.com/model.onnx",
        ] {
            assert!(
                resolve_redirect_hop_url(
                    "https://huggingface.co/jameshyojaelee/pixelogy-models/resolve/main/m.onnx",
                    bad_loc,
                    ALLOWED_MODEL_URL_PREFIXES,
                )
                .is_err(),
                "must reject redirect hop {bad_loc:?}"
            );
        }

        // Direct SSRF guard blocks loopback and private IPs
        assert!(resolve_and_guard_public_https_host("https://127.0.0.1/test").is_err());
        assert!(resolve_and_guard_public_https_host("https://localhost/test").is_err());
        assert!(resolve_and_guard_public_https_host("https://10.0.0.1/test").is_err());
    }

    #[test]
    fn cli_tgz_ort_extraction_extracts_regular_dylib_and_rejects_symlinks() {
        let expected_dylib = b"\xCF\xFA\xED\xFEpixelogy-ort-test-macos-arm64-1.20.1-dylib-bytes";
        let expected_sha = hash_bytes_sha256(expected_dylib);

        let tgz = build_in_memory_tgz(&[
            ("onnxruntime-osx-arm64/LICENSE", b'0', b"MIT License"),
            ("onnxruntime-osx-arm64/lib/libonnxruntime.dylib", b'2', b""),
            (
                "onnxruntime-osx-arm64/lib/libonnxruntime.1.20.1.dylib",
                b'0',
                expected_dylib,
            ),
        ]);
        let extracted = extract_dylib_from_tgz(&tgz, MAX_CLI_MODEL_BYTES).unwrap();
        assert_eq!(extracted, expected_dylib);
        assert_eq!(hash_bytes_sha256(&extracted), expected_sha);

        // Symlink-only and traversal-path `.tgz` archives are rejected
        let sym_only =
            build_in_memory_tgz(&[("onnxruntime-osx-arm64/lib/libonnxruntime.dylib", b'2', b"")]);
        assert!(extract_dylib_from_tgz(&sym_only, MAX_CLI_MODEL_BYTES).is_err());

        let trav_tgz =
            build_in_memory_tgz(&[("../evil/libonnxruntime.1.20.1.dylib", b'0', expected_dylib)]);
        assert!(extract_dylib_from_tgz(&trav_tgz, MAX_CLI_MODEL_BYTES).is_err());
    }

    #[test]
    fn cli_bioimageio_rejects_absolute_and_parent_traversal_and_two_pass_zip() {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base =
            std::env::temp_dir().join(format!("pixelogy_cli_bio_sec_{}_{seq}", std::process::id()));
        let models_dir = base.join("models");
        fs::create_dir_all(&models_dir).unwrap();

        let dummy_sha = hash_bytes_sha256(b"payload");
        for bad_src in ["/etc/passwd", "../secret.onnx"] {
            let rdf_path = base.join("rdf.yaml");
            fs::write(
                &rdf_path,
                format!(
                    "id: bad-bio\nname: Bad Bio\nlicense: MIT\ninputs:\n  - name: input\n    axes: bcyx\noutputs:\n  - name: output\n    axes: bcyx\nweights:\n  onnx:\n    source: \"{bad_src}\"\n    sha256: {dummy_sha}\n"
                ),
            )
            .unwrap();
            assert!(
                import_bioimageio_package_cli(&rdf_path, false, Some(&models_dir)).is_err(),
                "CLI BioImage.IO importer must reject {bad_src}"
            );
        }

        // Two-pass ZIP extracts ONLY the single target onnx_source declared in rdf.yaml
        let target_bytes = b"exact-target-onnx-weights-payload";
        let target_sha = hash_bytes_sha256(target_bytes);
        let zip_path = base.join("multi_onnx.zip");
        {
            let f = File::create(&zip_path).unwrap();
            let mut zw = zip::ZipWriter::new(f);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("decoy_a.onnx", opts).unwrap();
            zw.write_all(b"decoy-a-not-selected").unwrap();
            zw.start_file("rdf.yaml", opts).unwrap();
            zw.write_all(
                format!(
                    "id: two-pass-ok\nname: Two Pass OK\nlicense: MIT\ninputs:\n  - name: input\n    axes: bcyx\noutputs:\n  - name: output\n    axes: bcyx\nweights:\n  onnx:\n    source: weights/target.onnx\n    sha256: {target_sha}\n"
                )
                .as_bytes(),
            )
            .unwrap();
            zw.start_file("weights/target.onnx", opts).unwrap();
            zw.write_all(target_bytes).unwrap();
            zw.start_file("decoy_b.onnx", opts).unwrap();
            zw.write_all(b"decoy-b-not-selected").unwrap();
            zw.finish().unwrap();
        }
        let out = import_bioimageio_package_cli(&zip_path, false, Some(&models_dir)).unwrap();
        assert!(out.installed);
        assert_eq!(
            fs::read(models_dir.join("two-pass-ok.onnx")).unwrap(),
            target_bytes
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn cli_runtime_status_verify_and_install_dry_run_respect_airgapped_and_json() {
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let base = std::env::temp_dir().join(format!(
            "pixelogy_cli_runtime_handlers_{}_{seq}",
            std::process::id()
        ));
        let rt_dir = base.join("runtimes");
        ensure_owner_dir(&rt_dir).unwrap();

        // 1. `runtime status --json` on an empty directory reports graceful fallback.
        let (status_json, status_code) = run_runtime_command(
            RuntimeAction::Status {
                provider: RuntimeProviderChoice::Auto,
                device_id: 0,
                runtimes_dir: Some(rt_dir.clone()),
            },
            true,
            false,
        )
        .unwrap();
        assert_eq!(status_code, EXIT_OK);
        let status_val: serde_json::Value = serde_json::from_str(&status_json).unwrap();
        assert_eq!(status_val["installed"], false);
        assert_eq!(status_val["verified"], false);
        assert_eq!(status_val["fallback_to_tract"], true);
        assert_eq!(
            status_val["report"]["active_provider"],
            "CPUExecutionProvider"
        );
        assert!(status_val["pinned_registry_count"].as_u64().unwrap() >= 4);

        // 2. `runtime verify --json` fails cleanly with EXIT_INTEGRITY_BLOCKER when missing.
        let (verify_missing_json, verify_missing_code) = run_runtime_command(
            RuntimeAction::Verify {
                runtimes_dir: Some(rt_dir.clone()),
                expected_sha256: None,
            },
            true,
            false,
        )
        .unwrap();
        assert_eq!(verify_missing_code, EXIT_INTEGRITY_BLOCKER);
        let vm_val: serde_json::Value = serde_json::from_str(&verify_missing_json).unwrap();
        assert_eq!(vm_val["valid"], false);
        assert_eq!(vm_val["error_code"], "ORT_RUNTIME_NOT_INSTALLED");

        // 3. `runtime install --provider cpu --dry-run --json` resolves pinned spec without writing files.
        let (dry_json, dry_code) = run_runtime_command(
            RuntimeAction::Install {
                provider: RuntimeProviderChoice::Cpu,
                dry_run: true,
                device_id: 0,
                url: None,
                sha256: None,
                version: DEFAULT_ORT_VERSION.to_string(),
                runtimes_dir: Some(rt_dir.clone()),
            },
            true,
            false,
        )
        .unwrap();
        assert_eq!(dry_code, EXIT_OK);
        let dry_val: serde_json::Value = serde_json::from_str(&dry_json).unwrap();
        assert_eq!(dry_val["dry_run"], true);
        assert_eq!(dry_val["installed"], false);
        assert_eq!(dry_val["provider"], "cpu");
        assert!(dry_val["source_url"]
            .as_str()
            .unwrap()
            .starts_with("https://"));
        assert_eq!(dry_val["expected_sha256"].as_str().unwrap().len(), 64);
        assert_eq!(fs::read_dir(&rt_dir).unwrap().count(), 0);

        // 4. `runtime install --dry-run` is hard-blocked in `--airgapped` mode.
        let airgap_err = run_runtime_command(
            RuntimeAction::Install {
                provider: RuntimeProviderChoice::Auto,
                dry_run: true,
                device_id: 0,
                url: None,
                sha256: None,
                version: DEFAULT_ORT_VERSION.to_string(),
                runtimes_dir: Some(rt_dir.clone()),
            },
            true,
            true,
        )
        .unwrap_err();
        assert!(matches!(airgap_err, CliError::IntegrityBlocker(_)));
        assert!(airgap_err.to_string().contains("AIRGAPPED_MODE_BLOCKED"));

        // 5. Stage a verified 0600 dylib + .sha256 sidecar -> `runtime verify` passes and
        //    `runtime status` reports verified=true + dylib_sha256.
        let dylib_name = platform_ort_dylib_candidates()[0];
        let payload = b"verified-local-onnxruntime-payload-for-cli-tests";
        let digest = hash_bytes_sha256(payload);
        write_atomic_private(&rt_dir.join(dylib_name), payload).unwrap();
        write_atomic_private(
            &rt_dir.join(format!("{dylib_name}.sha256")),
            format!("{digest}  {dylib_name}\n").as_bytes(),
        )
        .unwrap();

        let (verify_ok_json, verify_ok_code) = run_runtime_command(
            RuntimeAction::Verify {
                runtimes_dir: Some(rt_dir.clone()),
                expected_sha256: Some(digest.clone()),
            },
            true,
            false,
        )
        .unwrap();
        assert_eq!(verify_ok_code, EXIT_OK);
        let vok: serde_json::Value = serde_json::from_str(&verify_ok_json).unwrap();
        assert_eq!(vok["valid"], true);
        assert_eq!(vok["owner_only_verified"], true);
        assert_eq!(vok["symlink_free_verified"], true);
        assert_eq!(vok["constant_time_sha256_verified"], true);
        assert_eq!(vok["sha256"], digest);

        // Wrong expected SHA-256 triggers integrity blocker.
        let (_bad_json, bad_code) = run_runtime_command(
            RuntimeAction::Verify {
                runtimes_dir: Some(rt_dir.clone()),
                expected_sha256: Some("b".repeat(64)),
            },
            false,
            false,
        )
        .unwrap();
        assert_eq!(bad_code, EXIT_INTEGRITY_BLOCKER);

        // Status in airgapped mode still works offline and hides remote recommendations.
        let (airgap_status_text, airgap_status_code) = run_runtime_command(
            RuntimeAction::Status {
                provider: RuntimeProviderChoice::Cpu,
                device_id: 0,
                runtimes_dir: Some(rt_dir.clone()),
            },
            false,
            true,
        )
        .unwrap();
        assert_eq!(airgap_status_code, EXIT_OK);
        assert!(airgap_status_text.contains("installed=true"));
        assert!(airgap_status_text.contains("verified=true"));
        assert!(airgap_status_text.contains("airgapped=true"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn cli_nupkg_zip_member_hint_selects_exact_win_x64_dll() {
        let mut cursor = Cursor::new(Vec::new());
        {
            let mut zw = zip::ZipWriter::new(&mut cursor);
            let opts = zip::write::SimpleFileOptions::default();
            zw.start_file("runtimes/win-arm64/native/onnxruntime.dll", opts)
                .unwrap();
            zw.write_all(b"arm64-wrong-arch-dll").unwrap();
            zw.start_file("runtimes/win-x64/native/onnxruntime.dll", opts)
                .unwrap();
            zw.write_all(b"win-x64-directml-exact-dll").unwrap();
            zw.finish().unwrap();
        }
        let zip_bytes = cursor.into_inner();
        let extracted = extract_dylib_from_zip_with_hint(
            &zip_bytes,
            "onnxruntime.dll",
            Some("runtimes/win-x64/native/onnxruntime.dll"),
        )
        .unwrap();
        assert_eq!(extracted, b"win-x64-directml-exact-dll");

        // NuGet DirectML pinned URL passes the runtime HTTPS allowlist.
        assert!(validate_https_download_url(
            "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.directml/1.20.1/microsoft.ml.onnxruntime.directml.1.20.1.nupkg",
            ALLOWED_RUNTIME_URL_PREFIXES,
        )
        .is_ok());
    }
}
