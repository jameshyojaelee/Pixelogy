//! 1-Click Journal-Compliant Publication Package Assembler.
//!
//! Emits synchronized Main Figure artifacts (editable SVG, zero-JPEG FlateDecode PDF,
//! PLOS-PACE flattened LZW TIFF), Supplementary Uncropped Source Data PDF (with automatic
//! bold `"X"` excluded-lane markers for PLOS `S1_raw_images.pdf`), deterministic Methods
//! boilerplate prose, and a SHA-256 cryptographic provenance manifest.

use std::collections::BTreeMap;

use pixelogy_engine::integrity::{
    generate_methods_boilerplate, JournalProfile, MethodsBoilerplateInput, PanelModality,
};
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
use serde::{Deserialize, Serialize};

use crate::error::{ExportError, ExportResult};
use crate::pdf::{export_multipage_pdf, export_pdf};
use crate::scene::{
    format_panel_label, journal_preset_spec, ExportAssets, ExportOptions, FigureAnnotation,
    FigurePanel, FigurePanelKind, FigureSceneIR, InterpolationMode, JournalPresetId, RectMm,
    SourceCropPx,
};
use crate::svg::export_svg;
use crate::tiff_pace::export_lzw_tiff;

/// Descriptor for generating a Supplementary Uncropped Raw Membrane sheet inside a package.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RawMembraneSheetInput {
    pub asset_id: String,
    pub raw_sha256: String,
    pub width_px: u32,
    pub height_px: u32,
    pub target_name: String,
    pub main_panel_label: String,
    pub crop_box_px: SourceCropPx,
    /// All 1-based lane numbers with their X center pixel positions on the full uncropped scan.
    pub all_lanes: Vec<(usize, String, f64)>,
    /// 1-based lane numbers included in the main cropped figure panel.
    pub included_lanes: Vec<usize>,
    pub cut_prior_to_hybridization: bool,
    pub display_min: f64,
    pub display_max: f64,
    pub saturated_pixels: u64,
}

/// Input bundle for 1-click publication package assembly.
#[derive(Debug, Clone)]
pub struct PublicationPackageInput {
    pub main_scene: FigureSceneIR,
    /// Optional pre-built Source Data sheets (`FigureSceneIR`).
    pub source_data_sheets: Vec<FigureSceneIR>,
    /// Optional raw membrane descriptors auto-compiled into uncropped Source Data sheets
    /// (with Okabe-Ito crop rectangles and automatic bold `"X"` excluded-lane markers for PLOS).
    pub raw_membranes: Vec<RawMembraneSheetInput>,
    /// Map of `raw_asset_id -> sha256_hex` sealed into the exported provenance manifest.
    pub raw_provenance_hashes: BTreeMap<String, String>,
    /// Optional structured input for the deterministic Nature/Cell/QUAREP-LiMi Methods generator.
    pub methods_input: Option<MethodsBoilerplateInput>,
}

/// Cryptographic digest entry inside `figure_provenance.manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ArtifactDigest {
    pub filename: String,
    pub byte_len: usize,
    pub sha256: String,
    pub blake3: String,
}

/// Complete tamper-evident publication provenance manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct PublicationManifest {
    pub schema_version: String,
    pub software_version: String,
    pub figure_id: String,
    pub journal_preset: JournalPresetId,
    pub plos_excluded_lane_x_enforced: bool,
    pub raw_asset_sha256: BTreeMap<String, String>,
    pub artifacts: Vec<ArtifactDigest>,
}

/// All synchronized artifacts produced by `assemble_publication_package`.
#[derive(Debug, Clone)]
pub struct PublicationPackageOutput {
    pub journal_preset: JournalPresetId,
    pub main_svg: String,
    pub main_pdf: Vec<u8>,
    pub main_tiff_lzw: Vec<u8>,
    pub source_data_sheets: Vec<FigureSceneIR>,
    pub source_data_svgs: Vec<String>,
    pub source_data_pdf: Option<Vec<u8>>,
    pub source_data_filename: String,
    pub methods_boilerplate: String,
    pub manifest: PublicationManifest,
    pub manifest_json: String,
}

const OKABE_ITO_HEX: &[&str] = &[
    "#E69F00", "#56B4E9", "#009E73", "#F0E442", "#0072B2", "#D55E00", "#CC79A7",
];

fn map_journal_profile(preset: JournalPresetId) -> JournalProfile {
    match preset {
        JournalPresetId::Nature => JournalProfile::NaturePortfolio,
        JournalPresetId::Cell => JournalProfile::CellPress,
        JournalPresetId::Science => JournalProfile::ScienceAaas,
        JournalPresetId::Jbc => JournalProfile::JbcAsbmb,
        JournalPresetId::Embo => JournalProfile::EmboPress,
        JournalPresetId::Elife => JournalProfile::ELife,
        JournalPresetId::Plos => JournalProfile::Plos,
    }
}

/// Build an uncropped Source Data `FigureSceneIR` sheet from a `RawMembraneSheetInput`,
/// including Okabe-Ito crop rectangle and automatic bold `"X"` above every excluded lane
/// whenever `preset == JournalPresetId::Plos` (or `force_plos_x == true`).
pub fn build_uncropped_source_sheet(
    figure_id: &str,
    sheet_idx: usize,
    preset: JournalPresetId,
    membrane: &RawMembraneSheetInput,
    force_plos_x: bool,
) -> ExportResult<FigureSceneIR> {
    if membrane.width_px == 0 || membrane.height_px == 0 {
        return Err(ExportError::InvalidScene(format!(
            "Raw membrane '{}' must have non-zero width_px and height_px (got {}x{})",
            membrane.asset_id, membrane.width_px, membrane.height_px
        )));
    }
    let spec = journal_preset_spec(preset);
    let emit_x = spec.requires_excluded_lane_x || force_plos_x;
    let sheet_w = spec.double_col_mm.min(180.0);
    let sheet_h = spec.max_height_mm.min(200.0);
    let margin = 12.0;
    let img_top = if membrane.cut_prior_to_hybridization && emit_x {
        34.0
    } else if membrane.cut_prior_to_hybridization || emit_x {
        30.0
    } else {
        26.0
    };
    let max_w = sheet_w - 2.0 * margin;
    let max_h = sheet_h - img_top - 34.0;
    let scale =
        (max_w / (membrane.width_px.max(1) as f64)).min(max_h / (membrane.height_px.max(1) as f64));
    let img_w = (membrane.width_px as f64) * scale;
    let img_h = (membrane.height_px as f64) * scale;
    let img_x = 0.5 * (sheet_w - img_w);

    let font = spec.primary_font.to_string();
    let body_pt = spec.min_font_pt.max(8.0);
    let mut annotations = vec![
        FigureAnnotation::Text {
            id: format!("sd_hdr_{sheet_idx}"),
            x_mm: margin,
            y_mm: 9.0,
            text: format!(
                "Source Data ({}) — Uncropped Raw Membrane: {}",
                spec.display_name, membrane.asset_id
            ),
            font_family: font.clone(),
            font_pt: body_pt.max(9.0),
            bold: true,
            color_hex: "#000000".into(),
            layer_group: "source_data_header".into(),
        },
        FigureAnnotation::Text {
            id: format!("sd_meta_{sheet_idx}"),
            x_mm: margin,
            y_mm: 14.0,
            text: format!(
                "Main Panel {} ({}) | Raw SHA-256: {} | Linear [{:.0}, {:.0}] | Sat: {} px",
                membrane.main_panel_label,
                membrane.target_name,
                membrane.raw_sha256.chars().take(16).collect::<String>(),
                membrane.display_min,
                membrane.display_max,
                membrane.saturated_pixels
            ),
            font_family: font.clone(),
            font_pt: body_pt,
            bold: false,
            color_hex: "#000000".into(),
            layer_group: "source_data_header".into(),
        },
    ];

    if membrane.cut_prior_to_hybridization {
        annotations.push(FigureAnnotation::Text {
            id: format!("sd_cut_{sheet_idx}"),
            x_mm: margin,
            y_mm: 18.5,
            text: "Membrane physically cut horizontally prior to primary antibody hybridization; all strips shown in full.".into(),
            font_family: font.clone(),
            font_pt: body_pt,
            bold: false,
            color_hex: "#D55E00".into(),
            layer_group: "source_data_header".into(),
        });
    }

    // Lane labels + automatic bold "X" above every excluded lane for PLOS S1_raw_images.pdf
    for (lane_num, sample_lbl, x_center_px) in &membrane.all_lanes {
        let lx = img_x + x_center_px * scale;
        annotations.push(FigureAnnotation::Text {
            id: format!("sd_lane_{sheet_idx}_{lane_num}"),
            x_mm: lx,
            y_mm: img_top - 2.0,
            text: format!("L{lane_num}:{sample_lbl}"),
            font_family: font.clone(),
            font_pt: body_pt,
            bold: false,
            color_hex: "#000000".into(),
            layer_group: "source_data_lanes".into(),
        });
        if emit_x && !membrane.included_lanes.contains(lane_num) {
            annotations.push(FigureAnnotation::ExcludedLaneX {
                id: format!("sd_excl_x_{sheet_idx}_{lane_num}"),
                x_mm: lx,
                y_mm: img_top - 6.5,
                lane_index: *lane_num,
                font_pt: 11.0,
                color_hex: "#000000".into(),
                layer_group: "source_data_markers".into(),
            });
        }
    }

    // Linked Okabe-Ito dashed crop rectangle showing exact main figure strip location
    let crop_color = OKABE_ITO_HEX[sheet_idx % OKABE_ITO_HEX.len()].to_string();
    let crop_rect = RectMm {
        x_mm: img_x + membrane.crop_box_px.x * scale,
        y_mm: img_top + membrane.crop_box_px.y * scale,
        width_mm: (membrane.crop_box_px.width * scale).max(1.0),
        height_mm: (membrane.crop_box_px.height * scale).max(1.0),
    };
    annotations.push(FigureAnnotation::Rect {
        id: format!("sd_crop_box_{sheet_idx}"),
        bounds_mm: crop_rect,
        stroke_pt: 1.0,
        stroke_hex: crop_color.clone(),
        fill_hex: None,
        dashed: true,
        layer_group: "source_data_crops".into(),
    });
    annotations.push(FigureAnnotation::Text {
        id: format!("sd_crop_lbl_{sheet_idx}"),
        x_mm: crop_rect.x_mm,
        y_mm: crop_rect.y_mm + crop_rect.height_mm + 3.2,
        text: format!(
            "Panel {} — {}",
            membrane.main_panel_label, membrane.target_name
        ),
        font_family: font,
        font_pt: body_pt,
        bold: true,
        color_hex: crop_color,
        layer_group: "source_data_crops".into(),
    });

    Ok(FigureSceneIR {
        schema_version: "figure-scene-ir-v1".into(),
        figure_id: format!("{figure_id}_source_sheet_{}", sheet_idx + 1),
        title: format!("Uncropped Source Data — {}", membrane.asset_id),
        journal_preset: preset,
        width_mm: sheet_w,
        height_mm: sheet_h,
        target_dpi: spec.min_dpi,
        background_color_hex: "#FFFFFF".into(),
        color_profile: "sRGB_IEC61966_2_1".into(),
        editable_text: true,
        lossless_only: true,
        panels: vec![FigurePanel {
            panel_id: format!("raw_membrane_{}", membrane.asset_id),
            label: format_panel_label(sheet_idx, preset),
            kind: FigurePanelKind::WesternBlot,
            bounds_mm: RectMm {
                x_mm: img_x,
                y_mm: img_top,
                width_mm: img_w,
                height_mm: img_h,
            },
            source_asset_id: Some(membrane.asset_id.clone()),
            display_group_id: None,
            source_crop_px: Some(SourceCropPx {
                x: 0.0,
                y: 0.0,
                width: membrane.width_px as f64,
                height: membrane.height_px as f64,
            }),
            channel_indices: vec![0],
            z_index: 0,
            t_index: 0,
            interpolation: InterpolationMode::Nearest,
            effective_dpi: spec.min_dpi as f64,
            inset_parent_id: None,
            scale_bar: None,
            splice_markers: Vec::new(),
            kda_ticks: Vec::new(),
            layer_group: "uncropped_raw".into(),
        }],
        annotations,
        legend_draft: None,
    })
}

/// Assemble a complete 1-click journal publication package (Main SVG + Zero-JPEG PDF +
/// Flattened LZW TIFF + Supplementary Uncropped Source Data PDF + SHA-256 Manifest +
/// Deterministic Methods Boilerplate).
pub fn assemble_publication_package(
    input: &PublicationPackageInput,
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<PublicationPackageOutput> {
    let preset = input.main_scene.journal_preset;
    let spec = journal_preset_spec(preset);

    let main_svg = export_svg(&input.main_scene, assets, options)?;
    let main_pdf = export_pdf(&input.main_scene, assets, options)?;
    let main_tiff_lzw = export_lzw_tiff(&input.main_scene, assets, options)?;

    let mut sheets = input.source_data_sheets.clone();
    for mem in &input.raw_membranes {
        let next_idx = sheets.len();
        sheets.push(build_uncropped_source_sheet(
            &input.main_scene.figure_id,
            next_idx,
            preset,
            mem,
            false,
        )?);
    }

    let mut source_data_svgs = Vec::with_capacity(sheets.len());
    for sheet in &sheets {
        source_data_svgs.push(export_svg(sheet, assets, options)?);
    }

    let source_data_pdf = if !sheets.is_empty() {
        Some(export_multipage_pdf(&sheets, assets, options)?)
    } else {
        None
    };

    let source_data_filename = match preset {
        JournalPresetId::Plos => "S1_raw_images.pdf".into(),
        _ => format!("SourceData_{}.pdf", input.main_scene.figure_id),
    };

    let methods_boilerplate = if let Some(mi) = &input.methods_input {
        generate_methods_boilerplate(mi)
    } else {
        let first_sha = input
            .raw_provenance_hashes
            .values()
            .next()
            .map(|s| s.chars().take(16).collect::<String>())
            .unwrap_or_else(|| "unlinked".into());
        let inferred_modality = if !input.raw_membranes.is_empty()
            || input
                .main_scene
                .panels
                .iter()
                .any(|p| p.kind == FigurePanelKind::WesternBlot)
        {
            PanelModality::WesternBlot
        } else if input
            .main_scene
            .panels
            .iter()
            .any(|p| p.kind == FigurePanelKind::DnaGel)
        {
            PanelModality::DnaGel
        } else if input.main_scene.panels.iter().any(|p| {
            matches!(
                p.kind,
                FigurePanelKind::Micrograph
                    | FigurePanelKind::SplitChannelGrid
                    | FigurePanelKind::InsetZoom
            )
        }) {
            PanelModality::FluorescenceMicroscopy
        } else {
            PanelModality::Assay
        };
        let normalization_summary = if inferred_modality == PanelModality::WesternBlot {
            Some("Total Protein Normalization (TPN) default".into())
        } else {
            None
        };
        generate_methods_boilerplate(&MethodsBoilerplateInput {
            journal_profile: map_journal_profile(preset),
            modality: inferred_modality,
            software_version: env!("CARGO_PKG_VERSION").into(),
            instrument_name: "Calibrated 16-bit Bio-Imager".into(),
            bit_depth: 16,
            pixel_size_um: None,
            raw_sha256_short: first_sha,
            quant_summary: "Non-destructive linear physical-intensity quantification in Pixelogy"
                .into(),
            normalization_summary,
            display_summary: "Uniform global linear windowing (gamma = 1.0)".into(),
            splice_disclosure: input.main_scene.legend_draft.clone(),
            saturated_pixels_in_quant_rois: input
                .raw_membranes
                .iter()
                .map(|m| m.saturated_pixels)
                .sum(),
            cvd_verified: false,
        })
    };

    let mut artifacts = vec![
        ArtifactDigest {
            filename: format!("{}.svg", input.main_scene.figure_id),
            byte_len: main_svg.len(),
            sha256: hash_bytes_sha256(main_svg.as_bytes()),
            blake3: hash_bytes_blake3(main_svg.as_bytes()),
        },
        ArtifactDigest {
            filename: format!("{}.pdf", input.main_scene.figure_id),
            byte_len: main_pdf.len(),
            sha256: hash_bytes_sha256(&main_pdf),
            blake3: hash_bytes_blake3(&main_pdf),
        },
        ArtifactDigest {
            filename: format!("{}_LZW.tif", input.main_scene.figure_id),
            byte_len: main_tiff_lzw.len(),
            sha256: hash_bytes_sha256(&main_tiff_lzw),
            blake3: hash_bytes_blake3(&main_tiff_lzw),
        },
    ];
    if let Some(sd_pdf) = &source_data_pdf {
        artifacts.push(ArtifactDigest {
            filename: source_data_filename.clone(),
            byte_len: sd_pdf.len(),
            sha256: hash_bytes_sha256(sd_pdf),
            blake3: hash_bytes_blake3(sd_pdf),
        });
    }

    let manifest = PublicationManifest {
        schema_version: "pixelogy-provenance-manifest-v1".into(),
        software_version: env!("CARGO_PKG_VERSION").into(),
        figure_id: input.main_scene.figure_id.clone(),
        journal_preset: preset,
        plos_excluded_lane_x_enforced: spec.requires_excluded_lane_x,
        raw_asset_sha256: input.raw_provenance_hashes.clone(),
        artifacts,
    };
    let manifest_json = serde_json::to_string_pretty(&manifest).unwrap_or_else(|_| "{}".into());

    Ok(PublicationPackageOutput {
        journal_preset: preset,
        main_svg,
        main_pdf,
        main_tiff_lzw,
        source_data_sheets: sheets,
        source_data_svgs,
        source_data_pdf,
        source_data_filename,
        methods_boilerplate,
        manifest,
        manifest_json,
    })
}
