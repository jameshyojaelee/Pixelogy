#![forbid(unsafe_code)]

pub mod batch;
pub mod exit_codes;
pub mod export;
pub mod quantify;
pub mod slurm;
pub mod v2_commands;

use crate::batch::{run_batch_cohort_with_options, BatchRunOptions};
use crate::exit_codes::{CliError, EXIT_OK};
use crate::export::{run_export_figure, FigureExportFormat};
use crate::quantify::{
    run_audit_command, run_quantification_with_options, QuantMode, QuantifyOptions, StainOption,
};
use crate::slurm::detect_process_slurm_resources;
use crate::v2_commands::{
    run_models_command, run_scan_manuscript_command, run_v2_command, ModelsAction,
    ScanManuscriptArgs, V2AssayCommand,
};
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
    /// Inspect ONNX runtimes, validate model manifests, or run any Tier A ONNX task.
    Models {
        #[command(subcommand)]
        action: ModelsAction,
    },
    /// Execute any Wave V2-1..V2-4 pure-Rust scientific engine cleanly in headless/HPC mode.
    V2 {
        #[command(subcommand)]
        assay: V2AssayCommand,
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

/// Execute parsed CLI command, returning `(stdout_text, exit_code)` without terminating the process.
pub fn execute_cli(cli: HpcCli) -> Result<(String, i32), CliError> {
    if let Some(0) = cli.threads {
        return Err(CliError::UsageOrSchema(
            "--threads must be >= 1".to_string(),
        ));
    }
    if let Some(0) = cli.max_memory_mb {
        return Err(CliError::UsageOrSchema(
            "--max-memory-mb must be >= 1".to_string(),
        ));
    }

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
        } => {
            let opts = QuantifyOptions {
                stain,
                recipe_path: recipe,
                mask_output_prefix: mask_out_prefix,
                ..QuantifyOptions::default()
            };
            let output = run_quantification_with_options(&input, mode, &opts)?;
            let text = if cli.json {
                serde_json::to_string_pretty(&output)?
            } else {
                format!(
                    "Quantified '{}' [mode={:?}]: {}x{} ({}) sha256={} saturated_px={}",
                    output.input,
                    output.mode,
                    output.summary.size_x,
                    output.summary.size_y,
                    output.summary.buffer_dtype,
                    &output.provenance.sha256[..16],
                    output.plane0_saturation.saturated_pixel_count
                )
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
        HpcCommand::Batch {
            manifest,
            shard_index,
            shard_count,
            out,
            stain,
            recipe,
            allow_flagged,
        } => {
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
            Ok((text, code))
        }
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
                format!(
                    "Manuscript Integrity Scan ({} panel(s)): clean={} matches={} splice_seams={} (exit={})",
                    out.panel_count,
                    out.report.summary.clean,
                    out.report.summary.total_matches,
                    out.report.summary.total_splice_seams,
                    code
                )
            };
            Ok((text, code))
        }
        HpcCommand::Models { action } => run_models_command(action, cli.json),
        HpcCommand::V2 { assay } => {
            let out = run_v2_command(assay)?;
            let text = if cli.json {
                serde_json::to_string_pretty(&out)?
            } else {
                let ruo_suffix = out
                    .ruo_notice
                    .as_deref()
                    .map(|n| format!(" | {n}"))
                    .unwrap_or_default();
                let sub = out
                    .sub_assay
                    .as_deref()
                    .map(|s| format!("/{s}"))
                    .unwrap_or_default();
                format!(
                    "Pixelogy V2 {}{} completed on {} input(s){}",
                    out.assay,
                    sub,
                    out.inputs.len(),
                    ruo_suffix
                )
            };
            Ok((text, EXIT_OK))
        }
    }
}
