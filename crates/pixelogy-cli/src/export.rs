//! Publication figure export command wiring `pixelogy-hpc export-figure` directly into `pixelogy-export`.

use crate::exit_codes::CliError;
use clap::ValueEnum;
use pixelogy_engine::provenance::hash_bytes_sha256;
use pixelogy_export::{
    export_lzw_tiff, export_pdf, export_svg, parse_figure_scene_json, ExportAssets, ExportError,
    ExportOptions,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

fn map_export_error(err: ExportError) -> CliError {
    match err {
        ExportError::PreflightError(msg) => CliError::IntegrityBlocker(msg),
        ExportError::InvalidScene(msg) => CliError::UsageOrSchema(msg),
        other => CliError::FormatOrIo(other.to_string()),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FigureExportFormat {
    Svg,
    Pdf,
    Tiff,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExportFigureOutput {
    pub scene_path: String,
    pub format: FigureExportFormat,
    pub output_path: String,
    pub byte_len: usize,
    pub sha256: String,
}

/// Export a millimeter/point `FigureSceneIR` JSON document to editable publication SVG,
/// zero-JPEG `/FlateDecode` PDF (`krilla`), or PLOS-PACE 300/600 DPI flattened LZW TIFF.
pub fn run_export_figure(
    scene_path: &Path,
    format: FigureExportFormat,
    out_path: &Path,
    enforce_preflight: bool,
) -> Result<ExportFigureOutput, CliError> {
    let raw_json = fs::read_to_string(scene_path)?;
    let scene = parse_figure_scene_json(&raw_json).map_err(map_export_error)?;
    let assets = ExportAssets::new();
    let options = ExportOptions {
        enforce_journal_preflight: enforce_preflight,
        ..ExportOptions::default()
    };

    let bytes = match format {
        FigureExportFormat::Svg => export_svg(&scene, &assets, &options)
            .map(String::into_bytes)
            .map_err(map_export_error)?,
        FigureExportFormat::Pdf => {
            export_pdf(&scene, &assets, &options).map_err(map_export_error)?
        }
        FigureExportFormat::Tiff => {
            export_lzw_tiff(&scene, &assets, &options).map_err(map_export_error)?
        }
    };

    if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(out_path, &bytes)?;

    Ok(ExportFigureOutput {
        scene_path: scene_path.to_string_lossy().to_string(),
        format,
        output_path: out_path.to_string_lossy().to_string(),
        byte_len: bytes.len(),
        sha256: hash_bytes_sha256(&bytes),
    })
}
