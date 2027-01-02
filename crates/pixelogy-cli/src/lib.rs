#![forbid(unsafe_code)]

pub mod batch;
pub mod exit_codes;
pub mod export;
pub mod models_cli;
pub mod quantify;
pub mod slurm;
pub mod study_cli;
pub mod v2_commands;
pub mod v4_commands;

use crate::batch::{run_batch_cohort_with_options, BatchRunOptions};
use crate::exit_codes::{CliError, EXIT_OK};
use crate::export::{run_export_figure, FigureExportFormat};
use crate::models_cli::{AnalysisEngine, OnnxBackendChoice};
use crate::quantify::{
    run_audit_command, run_quantification_with_options, validate_um_per_px, QuantMode,
    QuantifyOptions, QuantifyOutput, SegmentPolarity, StainOption,
};
use crate::slurm::{build_bounded_rayon_pool, detect_process_slurm_resources};
use crate::study_cli::{run_study_command, StudyAction};
use crate::v2_commands::{
    run_models_command_with_airgapped, run_scan_manuscript_command, run_v2_command_with_options,
    ModelsAction, ScanManuscriptArgs, ScanManuscriptOutput, V2AssayCommand, V2CommandOutput,
    V2RuntimeOptions,
};
use crate::v4_commands::{run_v4_command, V4Command};
use clap::{Parser, Subcommand};
use pixelogy_codecs::types::PixelBuffer;
use pixelogy_codecs::{encode_tiff_f32, encode_tiff_u16, encode_tiff_u8};
use pixelogy_engine::fixtures::{generate_fixture, list_fixtures};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "pixelogy-hpc",
    version,
    about = "Zero-GUI deterministic Linux/HPC bio-imaging CLI (Slurm / Nextflow / Snakemake)"
)]
pub struct HpcCli {
    /// Emit structured JSON output on stdout.
    #[arg(long, global = true)]
    pub json: bool,

    /// Cap Rayon worker threads (overrides SLURM_CPUS_PER_TASK).
    #[arg(long, global = true)]
    pub threads: Option<usize>,

    /// Explicit memory ceiling in MB (overrides 0.80 x SLURM_MEM_PER_NODE).
    #[arg(long, global = true)]
    pub max_memory_mb: Option<u64>,

    /// Explicit lateral physical pixel size in micrometers per pixel (finite, > 0.0).
    #[arg(long, global = true, allow_hyphen_values = true)]
    pub um_per_px: Option<f64>,

    /// Strictly block all outbound network requests (offline / air-gapped HPC mode).
    #[arg(long, global = true)]
    pub airgapped: bool,

    #[command(subcommand)]
    pub command: HpcCommand,
}

#[derive(Debug, Subcommand)]
pub enum HpcCommand {
    /// Magic-byte format sniffing for any local bio-imaging file or OME-Zarr store.
    Sniff {
        /// Path to image file or OME-Zarr directory store.
        path: PathBuf,
    },
    /// Inspect or materialize the 5 deterministic synthetic starter fixtures.
    Fixtures {
        #[command(subcommand)]
        action: FixtureAction,
    },
    /// Run deterministic pure-Rust quantification on a file or synthetic fixture ID.
    Quantify {
        /// Path to local image/OME-Zarr or built-in fixture ID (e.g. western_blot_dilution_v1).
        input: String,
        /// Scientific quantification mode.
        #[arg(long, value_enum)]
        mode: QuantMode,
        /// Explicit brightfield histology stain preset (`he`, `hdab`, `haec`, `fast_red_fast_blue_dab`).
        #[arg(long, value_enum)]
        stain: Option<StainOption>,
        /// Optional validated Pixelogy recipe JSON file controlling lane/segmentation/stain parameters.
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Optional output file prefix to write `<prefix>_labels.u32` and Okabe-Ito `<prefix>_overlay.png`.
        #[arg(long)]
        mask_out_prefix: Option<PathBuf>,
        /// Allow 2D luminance-inverted segmentation on brightfield RGB images in `--mode segment`/`--mode spatial`.
        #[arg(long)]
        allow_brightfield_segment: bool,
        /// Explicit object polarity override for `--mode segment`/`--mode spatial` (`auto`, `light-on-dark`, `dark-on-light`).
        #[arg(long, value_enum)]
        polarity: Option<SegmentPolarity>,
        /// Analysis engine (`classical`, `neural`, `neural-25d`, `neural-3d`, `auto`).
        #[arg(long, value_enum, default_value_t = AnalysisEngine::Classical)]
        engine: AnalysisEngine,
        /// Optional neural model ID (in ~/.pixelogy/models/) or explicit `.onnx` path.
        #[arg(long)]
        model: Option<String>,
        /// Optional override for local ONNX models directory (defaults to ~/.pixelogy/models).
        #[arg(long)]
        models_dir: Option<PathBuf>,
        /// Optional ONNX runtime backend (`auto`, `ort`, `tract`).
        #[arg(long, value_enum, default_value_t = OnnxBackendChoice::Auto)]
        backend: OnnxBackendChoice,
    },
    /// Run the 11-rule Reviewer #2 Scientific Integrity Auditor (exit code 4 on ERROR).
    Audit {
        /// Path to IntegrityAuditInput JSON, local image, or synthetic fixture ID.
        input: String,
        /// Permit exit code 0 even when ERROR integrity flags are detected.
        #[arg(long)]
        allow_flagged: bool,
    },
    /// Run a parallel Rayon Slurm-sharded cohort batch manifest.
    Batch {
        /// Path to JSON cohort manifest.
        #[arg(long)]
        manifest: PathBuf,
        /// 0-based shard index (defaults to SLURM_ARRAY_TASK_ID or 0).
        #[arg(long)]
        shard_index: Option<usize>,
        /// Total shard count (defaults to SLURM_ARRAY_TASK_COUNT or 1).
        #[arg(long)]
        shard_count: Option<usize>,
        /// Directory where per-item JSON results and cohort manifest are written.
        #[arg(long)]
        out: PathBuf,
        /// Explicit brightfield histology stain preset (`he`, `hdab`, `haec`, `fast_red_fast_blue_dab`).
        #[arg(long, value_enum)]
        stain: Option<StainOption>,
        /// Optional validated Pixelogy recipe JSON file applied across cohort items.
        #[arg(long)]
        recipe: Option<PathBuf>,
        /// Permit exit code 0 even when audited items trigger integrity ERRORs.
        #[arg(long)]
        allow_flagged: bool,
    },
    /// Export a FigureSceneIR JSON document to SVG, zero-JPEG PDF, or PLOS-PACE LZW TIFF.
    ExportFigure {
        /// Path to FigureSceneIR JSON file.
        scene: PathBuf,
        /// Target publication format.
        #[arg(long, value_enum)]
        format: FigureExportFormat,
        /// Output file path.
        #[arg(long)]
        out: PathBuf,
        /// Skip strict journal DPI/dimension preflight enforcement (default: enforced).
        #[arg(long)]
        no_preflight: bool,
    },
    /// Local cross-panel, cross-folder & blot-splice manuscript integrity scanner (exit code 4 on detections).
    ScanManuscript {
        /// One or more image files, folders of images, or built-in fixture IDs.
        #[arg(required = true)]
        files: Vec<String>,
        /// Permit exit code 0 even when duplicates or blot-splice seams are detected.
        #[arg(long)]
        allow_flagged: bool,
        /// Optional `ManuscriptScanParams` JSON string or `.json` file path.
        #[arg(long)]
        params: Option<String>,
        /// Override minimum normalized cross-correlation (NCC) threshold.
        #[arg(long)]
        min_ncc: Option<f64>,
        /// Disable 1D vertical/horizontal blot-splice seam detection.
        #[arg(long)]
        no_splice: bool,
        /// Disable intra-panel clone detection.
        #[arg(long)]
        no_intra_panel: bool,
    },
    /// Inspect ONNX runtimes, pull/verify/remove models, import BioImage.IO packages, or run any ONNX task.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Inspect, query, verify, and export portable `.pixelogy-study` workspace bundles.
    Study {
        #[command(subcommand)]
        action: StudyAction,
    },
    /// Execute any pure-Rust or neural-accelerated scientific engine in headless/HPC mode.
    V2 {
        #[command(subcommand)]
        assay: V2AssayCommand,
    },
    /// Execute Wave Alpha / v0.4 scientific engines (few-shot, triage, DAG, tiled, stitching,
    /// light-sheet, 3D surfaces/filaments, 4D lineage, Baysor, TMA, CLEM, QPI, SuperPlots, MDE,
    /// calibration, blinding, rep-picker, reviewer-sandbox, zarr-shard, flows, verify-figure).
    V4 {
        #[command(subcommand)]
        action: V4Command,
    },
}

#[derive(Debug, Subcommand)]
pub enum FixtureAction {
    /// List all 5 deterministic synthetic starter fixtures.
    List,
    /// Generate a synthetic fixture to disk (raw TIFF planes + provenance + ground truth).
    Generate {
        /// Fixture ID (e.g. western_blot_dilution_v1).
        id: String,
        /// Output directory.
        #[arg(long)]
        out: PathBuf,
    },
}

/// Resolve effective Rayon thread cap from explicit `--threads` or `SLURM_CPUS_PER_TASK`.
pub fn resolve_global_thread_cap(cli_threads: Option<usize>) -> Result<Option<usize>, CliError> {
    if let Some(0) = cli_threads {
        return Err(CliError::UsageOrSchema(
            "--threads must be >= 1".to_string(),
        ));
    }
    if cli_threads.is_some() {
        return Ok(cli_threads);
    }
    if let Ok(raw) = std::env::var("SLURM_CPUS_PER_TASK") {
        if let Ok(n) = raw.trim().parse::<usize>() {
            if n > 0 {
                return Ok(Some(n));
            }
        }
    }
    Ok(None)
}

fn format_quantify_human(output: &QuantifyOutput) -> String {
    let cal_str = match output.um_per_px {
        Some(um) => format!("{um:.4} um/px ({})", output.calibration_source),
        None => "uncalibrated".to_string(),
    };
    let headline = match output.mode {
        QuantMode::Blot => format!(
            "lanes={}",
            output.metrics["lane_count"].as_u64().unwrap_or(0)
        ),
        QuantMode::Coloc => format!(
            "pearson_r={:.4}",
            output.metrics["pearson_r"].as_f64().unwrap_or(f64::NAN)
        ),
        QuantMode::Segment | QuantMode::Spatial => format!(
            "nuclei={}",
            output.metrics["nuclei_count"].as_u64().unwrap_or(0)
        ),
        QuantMode::Histology => format!(
            "nuclei={} pos_area={:.2}% h_score={:.1}",
            output.metrics["nuclei_count"].as_u64().unwrap_or(0),
            output.metrics["positive_area_pct"].as_f64().unwrap_or(0.0),
            output.metrics["pixel_h_score"].as_f64().unwrap_or(0.0),
        ),
        QuantMode::Colony => format!(
            "wells={}",
            output.metrics["wells"]
                .as_array()
                .map(Vec::len)
                .unwrap_or(0)
        ),
        QuantMode::Spheroid => format!(
            "area_px={}",
            output.metrics["area_px"].as_u64().unwrap_or(0)
        ),
        QuantMode::Wound => format!(
            "timepoints={}",
            output.metrics["timepoints"]
                .as_array()
                .map(Vec::len)
                .unwrap_or(0)
        ),
    };
    let mut lines = vec![format!(
        "Quantified '{}' [mode={:?}]: {}x{} ({}) cal=[{}] {} sha256={} saturated_px={}",
        output.input,
        output.mode,
        output.summary.size_x,
        output.summary.size_y,
        output.summary.buffer_dtype,
        cal_str,
        headline,
        &output.provenance.sha256[..16],
        output.plane0_saturation.saturated_pixel_count
    )];
    for w in &output.warnings {
        lines.push(format!("  WARNING: {w}"));
    }
    if let Some(ruo) = &output.ruo_notice {
        lines.push(format!("  RUO: {ruo}"));
    }
    lines.join("\n")
}

fn format_scan_manuscript_human(out: &ScanManuscriptOutput, code: i32) -> String {
    let mut lines = vec![format!(
        "Manuscript Integrity Scan ({} panel(s)): clean={} matches={} (cross_folder={}, intra_panel={}) splice_seams={} skipped_errors={} (exit={})",
        out.panel_count,
        out.report.summary.clean,
        out.report.summary.total_matches,
        out.report.summary.cross_folder_matches,
        out.report.summary.intra_panel_matches,
        out.report.summary.total_splice_seams,
        out.file_errors.len(),
        code
    )];
    for m in out.report.matches.iter().take(10) {
        let scope = if m.is_cross_folder {
            "cross-folder"
        } else if m.source_panel_id == m.target_panel_id {
            "intra-panel"
        } else {
            "same-folder"
        };
        lines.push(format!(
            "  MATCH [{scope}] {} <-> {} (transform={:?}, ncc={:.3}, severity={:?})",
            m.source_panel_id, m.target_panel_id, m.transform, m.ncc, m.severity
        ));
    }
    if out.report.matches.len() > 10 {
        lines.push(format!(
            "  ... {} additional match(es) omitted (use --json for full list)",
            out.report.matches.len() - 10
        ));
    }
    for s in out.report.splice_seams.iter().take(10) {
        lines.push(format!(
            "  SPLICE {} orientation={:?} coord={} z={:.2} severity={:?}",
            s.panel_id, s.orientation, s.coordinate, s.z_score, s.severity
        ));
    }
    for err in out.file_errors.iter().take(10) {
        lines.push(format!("  SKIPPED_ERROR {}: {}", err.path, err.error));
    }
    if out.integrity_blocked && !out.allow_flagged {
        lines.push(
            "  Action: inspect flagged panels with --json for bounding boxes, or pass --allow-flagged to override exit code 4."
                .to_string(),
        );
    }
    lines.join("\n")
}

fn format_v2_human(out: &V2CommandOutput) -> String {
    let sub = out
        .sub_assay
        .as_deref()
        .map(|s| format!("/{s}"))
        .unwrap_or_default();
    let r = &out.result;
    let detail = match out.assay.as_str() {
        "deconv" => {
            let mut s = format!(
                "{}x{}x{} iters={} sharpening={:.3}x flux_err={:.2e}",
                r["width"].as_u64().unwrap_or(0),
                r["height"].as_u64().unwrap_or(0),
                r["depth"].as_u64().unwrap_or(0),
                r["iterations_run"].as_u64().unwrap_or(0),
                r["sharpening_ratio"].as_f64().unwrap_or(0.0),
                r["flux_relative_error"].as_f64().unwrap_or(0.0),
            );
            if let Some(p) = r["written_tiff_path"].as_str() {
                s.push_str(&format!(" out={p}"));
            }
            s
        }
        "objects3d" => {
            let cal_txt = if r["calibrated"].as_bool() == Some(true) {
                format!("calibrated voxel_um={}", r["voxel_size_um"])
            } else {
                let reason = r["physical_metrics"]["reason"]
                    .as_str()
                    .unwrap_or("uncalibrated");
                format!("uncalibrated ({reason})")
            };
            format!(
                "{}x{}x{} objects={} threshold={:.2} {}",
                r["width"].as_u64().unwrap_or(0),
                r["height"].as_u64().unwrap_or(0),
                r["depth"].as_u64().unwrap_or(0),
                r["object_count"].as_u64().unwrap_or(0),
                r["threshold_used"].as_f64().unwrap_or(0.0),
                cal_txt,
            )
        }
        "vesselness" => format!(
            "{}x{}x{} max_response={:.4} mean_response={:.4}",
            r["width"].as_u64().unwrap_or(0),
            r["height"].as_u64().unwrap_or(0),
            r["depth"].as_u64().unwrap_or(0),
            r["max_response"].as_f64().unwrap_or(0.0),
            r["mean_response"].as_f64().unwrap_or(0.0),
        ),
        "classify-pixels" => {
            if let Some(oob) = r["diagnostics"]["oob_accuracy"].as_f64() {
                let counts = &r["prediction_summary"]["class_pixel_counts"];
                format!("oob_accuracy={oob:.4} class_counts={counts}")
            } else {
                format!("class_counts={}", r["class_pixel_counts"])
            }
        }
        "emsa" => {
            let lanes = r["lanes"].as_array().map(Vec::len).unwrap_or(0);
            let kd = r["fit"]["kd"]
                .as_f64()
                .map(|v| format!("{v:.3} nM"))
                .unwrap_or_else(|| "n/a".to_string());
            format!("lanes={lanes} Kd={kd}")
        }
        "dige" => format!(
            "matched_spots={}",
            r["matched_spots"].as_array().map(Vec::len).unwrap_or(0)
        ),
        "cytokine-array" => format!("spots={}", r["spots"].as_array().map(Vec::len).unwrap_or(0)),
        "tlc" => format!(
            "lanes={} spots={}",
            r["lanes"].as_array().map(Vec::len).unwrap_or(0),
            r["total_spots"].as_u64().unwrap_or(0)
        ),
        "fish" => format!(
            "cells={} primary_dots_in_cells={}",
            r["cell_count"].as_u64().unwrap_or(0),
            r["total_primary_dots_in_cells"].as_u64().unwrap_or(0)
        ),
        "comet" => format!(
            "comets={} mean_tail_dna_pct={:.2}",
            r["comet_count"].as_u64().unwrap_or(0),
            r["mean_percent_tail_dna"].as_f64().unwrap_or(0.0)
        ),
        "frap" => format!(
            "mobile_fraction={:.3} t_half_s={:.3} r2={:.4}",
            r["mobile_fraction"].as_f64().unwrap_or(0.0),
            r["t_half_s"].as_f64().unwrap_or(0.0),
            r["r_squared"].as_f64().unwrap_or(0.0)
        ),
        "pathology" => match out.sub_assay.as_deref() {
            Some("ihc") => format!(
                "cells={} pos_pct={:.2}% h_score={:.1}",
                r["total_cells"].as_u64().unwrap_or(0),
                r["ki67_positive_pct"]
                    .as_f64()
                    .or_else(|| r["positive_pct"].as_f64())
                    .unwrap_or(0.0),
                r["h_score"].as_f64().unwrap_or(0.0)
            ),
            Some("stain") => format!(
                "positive_area_pct={:.2}% objects={}",
                r["positive_area_pct"].as_f64().unwrap_or(0.0),
                r["total_object_count"].as_u64().unwrap_or(0)
            ),
            Some("cavalieri") => format!(
                "estimated_volume_um3={:.2}",
                r["estimated_volume_um3"].as_f64().unwrap_or(0.0)
            ),
            Some("fractionator") => format!(
                "estimated_total_count={:.1}",
                r["estimated_total_count"].as_f64().unwrap_or(0.0)
            ),
            _ => "completed".to_string(),
        },
        "preclinical" => match out.sub_assay.as_deref() {
            Some("ivis") => format!("rois={}", r["rois"].as_array().map(Vec::len).unwrap_or(0)),
            Some("micro-ct") => format!(
                "bv_tv_pct={:.2}% tb_th_um={:.2} calibrated={}",
                r["bv_tv_pct"].as_f64().unwrap_or(0.0),
                r["tb_th_um"].as_f64().unwrap_or(0.0),
                r["calibrated"].as_bool().unwrap_or(false)
            ),
            Some("tumor-3d") => format!(
                "volume_mm3={:.2} recist_mm={:.2} calibrated={}",
                r["volume_mm3"].as_f64().unwrap_or(0.0),
                r["recist_3d_longest_diameter_mm"].as_f64().unwrap_or(0.0),
                r["calibrated"].as_bool().unwrap_or(false)
            ),
            _ => "completed".to_string(),
        },
        "register-slides" => format!(
            "ncc_after_rigid={:.4} rotation_deg={:.2}",
            r["ncc_after_rigid"].as_f64().unwrap_or(0.0),
            r["rotation_deg"].as_f64().unwrap_or(0.0)
        ),
        "smart-wand" => format!("area_px={}", r["area_px"].as_u64().unwrap_or(0)),
        "similar-tissue" => format!(
            "tissue_patches={} mean_sim={:.3} high_sim_frac={:.3}",
            r["tissue_patch_count"].as_u64().unwrap_or(0),
            r["mean_tissue_similarity"].as_f64().unwrap_or(0.0),
            r["high_similarity_fraction"].as_f64().unwrap_or(0.0)
        ),
        "tumor-margin-bands" => format!(
            "bands={} status={}",
            r["bands"].as_array().map(Vec::len).unwrap_or(0),
            r["calibration_status"].as_str().unwrap_or("unknown")
        ),
        "microbio" => match out.sub_assay.as_deref() {
            Some("kirby-bauer") => format!("disks={}", r["disk_count"].as_u64().unwrap_or(0)),
            Some("viral-plaque") => format!(
                "wells={} mean_pfu_ml={:.2e}",
                r["well_count"].as_u64().unwrap_or(0),
                r["overall_mean_pfu_per_ml"].as_f64().unwrap_or(0.0)
            ),
            Some("colony-xgal" | "colony-gfp") => format!(
                "colonies={} pos={:.1}%",
                r["total_colonies"].as_u64().unwrap_or(0),
                r["positive_pct"].as_f64().unwrap_or(0.0)
            ),
            Some("elispot") => format!(
                "wells={} spots_per_ch={}",
                r["well_count"].as_u64().unwrap_or(0),
                r["total_spots_per_channel"]
            ),
            Some("hemocytometer") => format!(
                "cells={} viability={:.1}%",
                r["total_cell_count"].as_u64().unwrap_or(0),
                r["viability_pct"].as_f64().unwrap_or(0.0)
            ),
            Some("transwell") => format!(
                "invading_cells={} per_mm2={:.1}",
                r["invading_cell_count"].as_u64().unwrap_or(0),
                r["invading_cells_per_mm2"].as_f64().unwrap_or(0.0)
            ),
            Some("organoid") => format!(
                "detected={} area_px={}",
                r["detected"].as_bool().unwrap_or(false),
                r["area_px"].as_u64().unwrap_or(0)
            ),
            _ => format!("inputs={}", out.inputs.len()),
        },
        "em" => match out.sub_assay.as_deref() {
            Some("mitochondria") => format!(
                "mitochondria={} er_contact={:.1}%",
                r["mitochondria_count"].as_u64().unwrap_or(0),
                r["mito_in_er_contact_pct"].as_f64().unwrap_or(0.0)
            ),
            Some("myelin") => format!(
                "fibers={} mean_g_ratio={:.3}",
                r["fiber_count"].as_u64().unwrap_or(0),
                r["mean_g_ratio"].as_f64().unwrap_or(0.0)
            ),
            Some("vesicles") => format!(
                "particles={} mean_diam_nm={:.2}",
                r["particle_count"].as_u64().unwrap_or(0),
                r["mean_diameter_nm"].as_f64().unwrap_or(0.0)
            ),
            Some("fft-dspacing") => {
                format!("peaks={}", r["peaks"].as_array().map(Vec::len).unwrap_or(0))
            }
            _ => format!("inputs={}", out.inputs.len()),
        },
        "physio" => match out.sub_assay.as_deref() {
            Some("beat") => format!(
                "beats={} bpm={:.1}",
                r["beat_count"].as_u64().unwrap_or(0),
                r["bpm"].as_f64().unwrap_or(0.0)
            ),
            Some("arena") => format!(
                "distance_cm={:.2} freezing={:.1}%",
                r["total_distance_cm"].as_f64().unwrap_or(0.0),
                r["freezing_pct"].as_f64().unwrap_or(0.0)
            ),
            Some("casa") => format!(
                "tracks={} motile={:.1}% progressive={:.1}%",
                r["track_count"].as_u64().unwrap_or(0),
                r["pct_motile"].as_f64().unwrap_or(0.0),
                r["pct_progressive"].as_f64().unwrap_or(0.0)
            ),
            Some("spines") => format!(
                "spines={} density_per_10um={:.2}",
                r["spine_count"].as_u64().unwrap_or(0),
                r["density_per_10um"].as_f64().unwrap_or(0.0)
            ),
            Some("miniscope") => format!(
                "components={} explained_var={:.3}",
                r["component_count"].as_u64().unwrap_or(0),
                r["explained_variance_ratio"].as_f64().unwrap_or(0.0)
            ),
            Some("plant") => {
                let leaf = r["leaf"]["healthy_pct"]
                    .as_f64()
                    .map(|p| format!("leaf_healthy={p:.1}%"))
                    .unwrap_or_default();
                let root = r["root"]["total_length_mm"]
                    .as_f64()
                    .map(|l| format!("root_len_mm={l:.2}"))
                    .unwrap_or_default();
                format!("{root} {leaf}").trim().to_string()
            }
            Some("droplets") => format!(
                "droplets={} mean_diam_um={:.2}",
                r["droplet_count"].as_u64().unwrap_or(0),
                r["mean_diameter_um"].as_f64().unwrap_or(0.0)
            ),
            Some("contact-angle") => format!(
                "mean_angle_deg={:.2}",
                r["mean_contact_angle_deg"].as_f64().unwrap_or(0.0)
            ),
            _ => format!("inputs={}", out.inputs.len()),
        },
        "biophysics" => match out.sub_assay.as_deref() {
            Some("flim-phasor") => format!(
                "valid_px={} mean_g={:.4} mean_s={:.4}",
                r["valid_pixel_count"].as_u64().unwrap_or(0),
                r["mean_g"].as_f64().unwrap_or(0.0),
                r["mean_s"].as_f64().unwrap_or(0.0)
            ),
            Some("flim-decay") => format!(
                "tau_amp_ns={:.3} tau_int_ns={:.3} r2={:.4}",
                r["tau_amp_ns"].as_f64().unwrap_or(0.0),
                r["tau_int_ns"].as_f64().unwrap_or(0.0),
                r["r_squared"].as_f64().unwrap_or(0.0)
            ),
            Some("smlm-dbscan") => format!(
                "clusters={} clustered={:.1}%",
                r["cluster_count"].as_u64().unwrap_or(0),
                r["clustered_pct"].as_f64().unwrap_or(0.0)
            ),
            Some("smlm-frc") => format!(
                "resolution_nm={:.2}",
                r["resolution_nm"].as_f64().unwrap_or(0.0)
            ),
            _ => format!("inputs={}", out.inputs.len()),
        },
        "onnx-run" => format!(
            "model={} objects={}",
            r["verified"]["model_id"].as_str().unwrap_or("unknown"),
            r["object_count"].as_u64().unwrap_or(0)
        ),
        "restore" => format!(
            "model={} {}x{}x{} snr_delta_db={:.2}",
            r["model_id"].as_str().unwrap_or("unknown"),
            r["width"].as_u64().unwrap_or(0),
            r["height"].as_u64().unwrap_or(0),
            r["depth"].as_u64().unwrap_or(1),
            r["restored_snr_delta_db"].as_f64().unwrap_or(0.0)
        ),
        "spatial-omics" => match out.sub_assay.as_deref() {
            Some("inspect") => format!(
                "modality={} n_obs={} n_vars={} spots={}",
                r["modality"].as_str().unwrap_or("unknown"),
                r["n_obs"].as_u64().unwrap_or(0),
                r["n_vars"].as_u64().unwrap_or(0),
                r["spot_count"].as_u64().unwrap_or(0)
            ),
            Some("query-gene") => format!(
                "gene={} layer={} mean={:.3} nonzero={}",
                r["gene_name"].as_str().unwrap_or("unknown"),
                r["layer_name"].as_str().unwrap_or("unknown"),
                r["mean"].as_f64().unwrap_or(0.0),
                r["nonzero_count"].as_u64().unwrap_or(0)
            ),
            _ => format!("inputs={}", out.inputs.len()),
        },
        "blot" => format!(
            "engine={} lanes={}",
            r["engine"].as_str().unwrap_or("classical"),
            r["lane_count"].as_u64().unwrap_or(0)
        ),
        "assays" => format!(
            "engine={} assay={}",
            r["engine"].as_str().unwrap_or("classical"),
            out.sub_assay.as_deref().unwrap_or("unknown")
        ),
        _ => format!("inputs={}", out.inputs.len()),
    };
    let ruo_suffix = out
        .ruo_notice
        .as_deref()
        .map(|n| format!(" | {n}"))
        .unwrap_or_default();
    format!(
        "Pixelogy V2 {}{} ({} input(s)): {}{}",
        out.assay,
        sub,
        out.inputs.len(),
        detail,
        ruo_suffix
    )
}

/// RAII guard restoring `pixelogy_engine::deconv`'s thread cap after `execute_cli` returns.
struct DeconvThreadCapGuard(Option<usize>);

impl Drop for DeconvThreadCapGuard {
    fn drop(&mut self) {
        pixelogy_engine::deconv::set_deconv_max_threads(self.0);
    }
}

/// Execute parsed CLI command, returning `(stdout_text, exit_code)` without terminating the process.
pub fn execute_cli(cli: HpcCli) -> Result<(String, i32), CliError> {
    let thread_cap = resolve_global_thread_cap(cli.threads)?;
    let _deconv_guard = if let Some(threads) = thread_cap {
        let prev = pixelogy_engine::deconv::get_deconv_max_threads();
        pixelogy_engine::deconv::set_deconv_max_threads(Some(threads));
        Some(DeconvThreadCapGuard(prev))
    } else {
        None
    };
    if let Some(0) = cli.max_memory_mb {
        return Err(CliError::UsageOrSchema(
            "--max-memory-mb must be >= 1".to_string(),
        ));
    }
    let um_per_px = match cli.um_per_px {
        Some(um) => Some(validate_um_per_px(um)?),
        None => None,
    };
    let airgapped = cli.airgapped;

    // `Batch` manages its own memory-aware bounded Rayon pool; wrap all other commands
    // in a bounded Rayon pool when `--threads` or `SLURM_CPUS_PER_TASK` is active.
    if let HpcCommand::Batch {
        manifest,
        shard_index,
        shard_count,
        out,
        stain,
        recipe,
        allow_flagged,
    } = cli.command
    {
        let resources = detect_process_slurm_resources(
            cli.threads,
            cli.max_memory_mb,
            shard_index,
            shard_count,
        )?;
        let batch_opts = BatchRunOptions {
            stain,
            recipe_path: recipe,
            allow_flagged,
            um_per_px,
        };
        let (summary, code) =
            run_batch_cohort_with_options(&manifest, &out, &resources, &batch_opts)?;
        let text = if cli.json {
            serde_json::to_string_pretty(&summary)?
        } else {
            format!(
                "Batch cohort '{}' shard {}/{} (cpus={}): ok={} flagged={} failed={} (exit={})",
                summary.cohort_id,
                summary.slurm.shard_index,
                summary.slurm.shard_count,
                summary.slurm.cpus_allocated,
                summary.succeeded,
                summary.flagged_integrity,
                summary.failed_io,
                code
            )
        };
        return Ok((text, code));
    }

    let run_inner = move || -> Result<(String, i32), CliError> {
        match cli.command {
            HpcCommand::Sniff { path } => {
                let result = pixelogy_codecs::sniff_path(&path)?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&result)?
                } else {
                    format!(
                        "{}: {:?} ({}) — {}\n",
                        path.display(),
                        result.format,
                        result.tier,
                        result.description
                    )
                };
                Ok((text, EXIT_OK))
            }
            HpcCommand::Fixtures { action } => match action {
                FixtureAction::List => {
                    let fixtures = list_fixtures();
                    let text = if cli.json {
                        serde_json::to_string_pretty(&fixtures)?
                    } else {
                        fixtures
                            .iter()
                            .map(|f| format!("{:<28} {} ({})", f.id, f.title, f.dimensions_summary))
                            .collect::<Vec<_>>()
                            .join("\n")
                    };
                    Ok((text, EXIT_OK))
                }
                FixtureAction::Generate { id, out } => {
                    let fx = generate_fixture(&id)?;
                    fs::create_dir_all(&out)?;

                    let mut written_files = Vec::new();
                    for (idx, plane) in fx.image.planes.iter().enumerate() {
                        let tif_bytes = match &plane.pixels {
                            PixelBuffer::U8(v) => encode_tiff_u8(
                                plane.width,
                                plane.height,
                                plane.samples_per_pixel,
                                v,
                                plane.label.as_deref(),
                            )?,
                            PixelBuffer::U16(v) => encode_tiff_u16(
                                plane.width,
                                plane.height,
                                plane.samples_per_pixel,
                                v,
                                plane.label.as_deref(),
                            )?,
                            PixelBuffer::F32(v) => encode_tiff_f32(
                                plane.width,
                                plane.height,
                                plane.samples_per_pixel,
                                v,
                                plane.label.as_deref(),
                            )?,
                            PixelBuffer::I16(v) => {
                                let f32s: Vec<f32> = v.iter().map(|&x| f32::from(x)).collect();
                                encode_tiff_f32(
                                    plane.width,
                                    plane.height,
                                    plane.samples_per_pixel,
                                    &f32s,
                                    plane.label.as_deref(),
                                )?
                            }
                        };
                        let plane_path = out.join(format!(
                            "{id}_plane_{idx:03}_c{}_z{}_t{}.tif",
                            plane.c, plane.z, plane.t
                        ));
                        fs::write(&plane_path, &tif_bytes)?;
                        written_files.push(plane_path.to_string_lossy().to_string());
                    }

                    let prov_path = out.join("provenance.json");
                    fs::write(&prov_path, serde_json::to_vec_pretty(&fx.provenance)?)?;
                    let gt_path = out.join("ground_truth.json");
                    fs::write(&gt_path, serde_json::to_vec_pretty(&fx.ground_truth)?)?;

                    let payload = serde_json::json!({
                        "descriptor": fx.descriptor,
                        "summary": fx.image.summary(),
                        "provenance": fx.provenance,
                        "output_dir": out.to_string_lossy(),
                        "written_tiff_files": written_files,
                        "provenance_file": prov_path.to_string_lossy(),
                        "ground_truth_file": gt_path.to_string_lossy(),
                    });

                    let text = if cli.json {
                        serde_json::to_string_pretty(&payload)?
                    } else {
                        format!(
                            "Generated fixture '{}' ({} planes) into {}",
                            fx.descriptor.id,
                            written_files.len(),
                            out.display()
                        )
                    };
                    Ok((text, EXIT_OK))
                }
            },
            HpcCommand::Quantify {
                input,
                mode,
                stain,
                recipe,
                mask_out_prefix,
                allow_brightfield_segment,
                polarity,
                engine,
                model,
                models_dir,
                backend,
            } => {
                if let Some(limit_mb) = cli.max_memory_mb {
                    let limit_bytes = limit_mb.saturating_mul(1024 * 1024);
                    let est_bytes = crate::batch::estimate_item_bytes_for_mode(&input, mode);
                    if est_bytes > limit_bytes {
                        return Err(CliError::FormatOrIo(format!(
                            "Estimated working set ({} MiB) for {:?} exceeds configured --max-memory-mb limit ({} MiB)",
                            est_bytes.div_ceil(1024 * 1024),
                            mode,
                            limit_mb
                        )));
                    }
                }
                let opts = QuantifyOptions {
                    stain,
                    recipe_path: recipe,
                    mask_output_prefix: mask_out_prefix,
                    um_per_px,
                    allow_brightfield_segment,
                    polarity,
                    engine,
                    model,
                    models_dir,
                    backend,
                    airgapped,
                    ..QuantifyOptions::default()
                };
                let output = run_quantification_with_options(&input, mode, &opts)?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&output)?
                } else {
                    format_quantify_human(&output)
                };
                Ok((text, EXIT_OK))
            }
            HpcCommand::Audit {
                input,
                allow_flagged,
            } => {
                let (output, code) = run_audit_command(&input, allow_flagged)?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&output)?
                } else {
                    format!(
                        "Reviewer #2 Audit '{}': passed={} errors={} warnings={} info={} (exit={})",
                        output.input,
                        output.report.passed,
                        output.report.error_count,
                        output.report.warning_count,
                        output.report.info_count,
                        code
                    )
                };
                Ok((text, code))
            }
            HpcCommand::Batch { .. } => unreachable!("handled before bounded non-batch pool"),
            HpcCommand::ExportFigure {
                scene,
                format,
                out,
                no_preflight,
            } => {
                let res = run_export_figure(&scene, format, &out, !no_preflight)?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&res)?
                } else {
                    format!(
                        "Exported {:?} figure ({} bytes, sha256={}) -> {}",
                        res.format,
                        res.byte_len,
                        &res.sha256[..16],
                        res.output_path
                    )
                };
                Ok((text, EXIT_OK))
            }
            HpcCommand::ScanManuscript {
                files,
                allow_flagged,
                params,
                min_ncc,
                no_splice,
                no_intra_panel,
            } => {
                let (out, code) = run_scan_manuscript_command(ScanManuscriptArgs {
                    inputs: files,
                    allow_flagged,
                    params,
                    min_ncc,
                    no_splice,
                    no_intra_panel,
                })?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&out)?
                } else {
                    format_scan_manuscript_human(&out, code)
                };
                Ok((text, code))
            }
            HpcCommand::Models { action } => {
                run_models_command_with_airgapped(action, cli.json, airgapped)
            }
            HpcCommand::Study { action } => run_study_command(action, cli.json),
            HpcCommand::V2 { assay } => {
                let out = run_v2_command_with_options(
                    assay,
                    &V2RuntimeOptions {
                        um_per_px,
                        airgapped,
                    },
                )?;
                let text = if cli.json {
                    serde_json::to_string_pretty(&out)?
                } else {
                    format_v2_human(&out)
                };
                Ok((text, EXIT_OK))
            }
            HpcCommand::V4 { action } => run_v4_command(action, cli.json),
        }
    };

    if let Some(threads) = thread_cap {
        let pool = build_bounded_rayon_pool(threads)?;
        pool.install(run_inner)
    } else {
        run_inner()
    }
}
