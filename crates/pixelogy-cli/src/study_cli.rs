//! `.pixelogy-study` CLI subcommands (`inspect`, `query`, `verify`, `export`)
//! and `v2 spatial-omics` CLI subcommands (`inspect`, `query-gene`).

use crate::exit_codes::{CliError, EXIT_INTEGRITY_BLOCKER, EXIT_OK};
use clap::{Subcommand, ValueEnum};
use pixelogy_codecs::spatial_omics::{
    is_10x_feature_h5, is_spatialdata_zarr_dir, is_visium_cytassist_dir, load_10x_h5_bytes,
    load_h5ad_path, load_spatialdata_zarr_path, load_visium_cytassist_path, query_gene_expression,
    SpatialOmicsDataset,
};
use pixelogy_engine::study::{
    encode_csv, load_study, query_study_table, summarize_study, verify_study_integrity, StudyGate,
    StudyTableQuery,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};

/// Export format for `pixelogy-hpc study export`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StudyExportFormat {
    #[default]
    Json,
    Csv,
}

/// Subcommands under `pixelogy-hpc study`.
#[derive(Debug, Subcommand)]
pub enum StudyAction {
    /// Inspect a `.pixelogy-study` workspace bundle and summarize its manifest.
    Inspect {
        /// Path to the `.pixelogy-study` directory.
        dir: PathBuf,
    },
    /// Query a CSV measurement table inside a `.pixelogy-study` bundle (verifying SHA-256 first).
    Query {
        /// Path to the `.pixelogy-study` directory.
        dir: PathBuf,
        /// Target table ID inside `tables/`.
        #[arg(long)]
        table: String,
        /// Optional comma-separated list of columns to project.
        #[arg(long)]
        columns: Option<String>,
        /// Optional column name to sort by.
        #[arg(long)]
        sort_by: Option<String>,
        /// Sort descending when `--sort-by` is set.
        #[arg(long)]
        desc: bool,
        /// Pagination row offset (default 0).
        #[arg(long, default_value_t = 0)]
        offset: usize,
        /// Optional maximum rows to return.
        #[arg(long)]
        limit: Option<usize>,
        /// Also apply enabled active gates stored in `study.json` for this table.
        #[arg(long)]
        apply_active_gates: bool,
        /// Optional inline JSON array or `.json` file of explicit `StudyGate` filters.
        #[arg(long)]
        gates: Option<String>,
    },
    /// Perform full SHA-256 + BLAKE3 + symlink + provenance DAG verification (exit 4 on failure).
    Verify {
        /// Path to the `.pixelogy-study` directory.
        dir: PathBuf,
    },
    /// Verify and export study metadata (JSON) or a queried measurement table (CSV/JSON).
    Export {
        /// Path to the `.pixelogy-study` directory.
        dir: PathBuf,
        /// Output file path.
        #[arg(long)]
        out: PathBuf,
        /// Optional table ID to export (required when `--format csv`).
        #[arg(long)]
        table: Option<String>,
        /// Output format (`json` or `csv`).
        #[arg(long, value_enum, default_value_t = StudyExportFormat::Json)]
        format: StudyExportFormat,
        /// Apply manifest active gates when exporting a table.
        #[arg(long)]
        apply_active_gates: bool,
    },
}

/// Subcommands under `pixelogy-hpc v2 spatial-omics`.
#[derive(Debug, Subcommand)]
pub enum SpatialOmicsAction {
    /// Inspect a Visium CytAssist folder, AnnData `.h5ad`, SpatialData `.zarr`, or 10x `.h5` dataset.
    Inspect {
        /// Path to spatial omics file or directory.
        path: PathBuf,
    },
    /// Query expression values for a gene across spots/cells (honoring raw vs normalized layers).
    QueryGene {
        /// Path to spatial omics file or directory.
        path: PathBuf,
        /// Gene symbol or feature ID to query.
        #[arg(long)]
        gene: String,
        /// Optional layer selector (`raw`, `raw_counts`, `X`, or named layer under `layers/`).
        #[arg(long)]
        layer: Option<String>,
    },
}

pub fn run_study_command(action: StudyAction, json_mode: bool) -> Result<(String, i32), CliError> {
    match action {
        StudyAction::Inspect { dir } => {
            let manifest = load_study(&dir)?;
            let summary = summarize_study(&manifest);
            let payload = serde_json::json!({
                "study_dir": dir.to_string_lossy(),
                "summary": summary,
                "tables": manifest.tables,
                "masks": manifest.masks,
                "exports": manifest.exports,
                "ruo_flags": manifest.ruo_flags,
            });
            let text = if json_mode {
                serde_json::to_string_pretty(&payload)?
            } else {
                format!(
                    "Study '{}' ({}) schema={}: sources={} masks={} tables={} rows={} exports={} dag_nodes={} root={}",
                    manifest.study_id,
                    manifest.title,
                    manifest.schema_version,
                    manifest.sources.len(),
                    manifest.masks.len(),
                    manifest.tables.len(),
                    summary.total_table_rows,
                    manifest.exports.len(),
                    manifest.provenance_dag.len(),
                    &manifest.provenance_root_sha256[..manifest.provenance_root_sha256.len().min(16)]
                )
            };
            Ok((text, EXIT_OK))
        }
        StudyAction::Query {
            dir,
            table,
            columns,
            sort_by,
            desc,
            offset,
            limit,
            apply_active_gates,
            gates,
        } => {
            let parsed_gates: Vec<StudyGate> = match gates {
                None => Vec::new(),
                Some(raw) => {
                    let txt = if Path::new(raw.trim()).is_file() {
                        fs::read_to_string(raw.trim())?
                    } else {
                        raw
                    };
                    serde_json::from_str(&txt)?
                }
            };
            let select_columns = columns.map(|csv| {
                csv.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
            });
            let query = StudyTableQuery {
                gates: parsed_gates,
                apply_manifest_active_gates: apply_active_gates,
                select_columns,
                sort_by: sort_by.map(|col| (col, desc)),
                offset,
                limit,
            };
            let res = query_study_table(&dir, &table, &query)?;
            let text = if json_mode {
                serde_json::to_string_pretty(&res)?
            } else {
                format!(
                    "Study table '{}' query: matched={}/{} returned={} cols={:?}",
                    table,
                    res.matched_rows,
                    res.total_rows,
                    res.rows.len(),
                    res.columns
                )
            };
            Ok((text, EXIT_OK))
        }
        StudyAction::Verify { dir } => {
            let report = verify_study_integrity(&dir)?;
            let code = if report.valid {
                EXIT_OK
            } else {
                EXIT_INTEGRITY_BLOCKER
            };
            let text = if json_mode {
                serde_json::to_string_pretty(&report)?
            } else if report.valid {
                format!(
                    "Study '{}' VERIFIED: masks={} tables={} exports={} dag_nodes={} provenance_root_verified={}",
                    report.study_id,
                    report.checked_masks,
                    report.checked_tables,
                    report.checked_exports,
                    report.checked_dag_nodes,
                    report.provenance_root_verified
                )
            } else {
                format!(
                    "Study '{}' FAILED integrity verification ({} error(s)): {}",
                    report.study_id,
                    report.errors.len(),
                    report.errors.join("; ")
                )
            };
            Ok((text, code))
        }
        StudyAction::Export {
            dir,
            out,
            table,
            format,
            apply_active_gates,
        } => {
            let integrity = verify_study_integrity(&dir)?;
            if !integrity.valid {
                return Err(CliError::IntegrityBlocker(format!(
                    "Refusing to export study '{}' with failed integrity check: {}",
                    integrity.study_id,
                    integrity.errors.join("; ")
                )));
            }
            if let Some(parent) = out.parent().filter(|p| !p.as_os_str().is_empty()) {
                fs::create_dir_all(parent)?;
            }

            let exported_bytes = match format {
                StudyExportFormat::Csv => {
                    let table_id = table.as_deref().ok_or_else(|| {
                        CliError::UsageOrSchema(
                            "study export --format csv requires --table <table_id>".to_string(),
                        )
                    })?;
                    let q = StudyTableQuery {
                        apply_manifest_active_gates: apply_active_gates,
                        ..StudyTableQuery::default()
                    };
                    let res = query_study_table(&dir, table_id, &q)?;
                    encode_csv(&res.columns, &res.rows)?.into_bytes()
                }
                StudyExportFormat::Json => {
                    if let Some(table_id) = table.as_deref() {
                        let q = StudyTableQuery {
                            apply_manifest_active_gates: apply_active_gates,
                            ..StudyTableQuery::default()
                        };
                        let res = query_study_table(&dir, table_id, &q)?;
                        serde_json::to_vec_pretty(&res)?
                    } else {
                        let manifest = load_study(&dir)?;
                        let summary = summarize_study(&manifest);
                        serde_json::to_vec_pretty(&serde_json::json!({
                            "summary": summary,
                            "integrity": integrity,
                            "manifest": manifest,
                        }))?
                    }
                }
            };

            fs::write(&out, &exported_bytes)?;
            let payload = serde_json::json!({
                "study_id": integrity.study_id,
                "format": format,
                "table": table,
                "output_path": out.to_string_lossy(),
                "byte_len": exported_bytes.len(),
                "verified": true,
            });
            let text = if json_mode {
                serde_json::to_string_pretty(&payload)?
            } else {
                format!(
                    "Exported verified study '{}' ({} bytes) -> {}",
                    integrity.study_id,
                    exported_bytes.len(),
                    out.display()
                )
            };
            Ok((text, EXIT_OK))
        }
    }
}

/// Auto-detect and load a spatial omics dataset (Visium CytAssist dir, SpatialData `.zarr` dir,
/// AnnData `.h5ad`, or 10x `.h5` feature-barcode matrix).
pub fn load_spatial_omics_any(path: &Path) -> Result<SpatialOmicsDataset, CliError> {
    if !path.exists() {
        return Err(CliError::FormatOrIo(format!(
            "Spatial omics path '{}' does not exist",
            path.display()
        )));
    }
    if is_visium_cytassist_dir(path) {
        return Ok(load_visium_cytassist_path(path)?);
    }
    if is_spatialdata_zarr_dir(path) {
        return Ok(load_spatialdata_zarr_path(path)?);
    }
    if path.is_file() {
        let lower = path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if lower.ends_with(".h5ad") {
            return Ok(load_h5ad_path(path)?);
        }
        let bytes = fs::read(path)?;
        if is_10x_feature_h5(&bytes) {
            let name = path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("dataset.h5");
            return Ok(load_10x_h5_bytes(&bytes, name)?);
        }
        return Ok(load_h5ad_path(path)?);
    }
    Err(CliError::FormatOrIo(format!(
        "Unrecognized spatial omics format at '{}' (expected Visium CytAssist dir, .h5ad, SpatialData .zarr, or 10x .h5)",
        path.display()
    )))
}

pub fn summarize_spatial_omics_dataset(dataset: &SpatialOmicsDataset) -> serde_json::Value {
    let layer_names: Vec<String> = dataset.layers.keys().cloned().collect();
    let obs_column_names: Vec<String> = dataset.obs_columns.keys().cloned().collect();
    let sample_genes: Vec<String> = dataset.var_names.iter().take(20).cloned().collect();
    serde_json::json!({
        "name": dataset.name,
        "modality": dataset.modality,
        "n_obs": dataset.n_obs,
        "n_vars": dataset.n_vars,
        "spot_count": dataset.spots.len(),
        "polygon_count": dataset.polygons.len(),
        "has_primary_matrix": dataset.primary_matrix.is_some(),
        "primary_matrix_is_raw_counts": dataset.primary_matrix.as_ref().map(|m| m.is_raw_counts),
        "has_raw_counts": dataset.raw_counts.is_some(),
        "layer_names": layer_names,
        "obs_columns": obs_column_names,
        "scale_factors": dataset.scale_factors,
        "sample_genes": sample_genes,
        "metadata": dataset.metadata,
    })
}

pub fn run_spatial_omics_action(
    action: SpatialOmicsAction,
) -> Result<(String, Vec<String>, serde_json::Value), CliError> {
    match action {
        SpatialOmicsAction::Inspect { path } => {
            let ds = load_spatial_omics_any(&path)?;
            let summary = summarize_spatial_omics_dataset(&ds);
            Ok((
                "inspect".to_string(),
                vec![path.to_string_lossy().to_string()],
                summary,
            ))
        }
        SpatialOmicsAction::QueryGene { path, gene, layer } => {
            let ds = load_spatial_omics_any(&path)?;
            let vec_res = query_gene_expression(&ds, &gene, layer.as_deref())?;
            Ok((
                "query-gene".to_string(),
                vec![path.to_string_lossy().to_string()],
                serde_json::to_value(vec_res)?,
            ))
        }
    }
}
