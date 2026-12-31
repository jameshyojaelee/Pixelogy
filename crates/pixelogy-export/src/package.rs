//! 1-Click Journal-Compliant Publication Package Assembler.
//!
//! Emits synchronized Main Figure artifacts (editable SVG, zero-JPEG FlateDecode PDF,
//! PLOS-PACE flattened LZW TIFF), Supplementary Uncropped Source Data PDF (with automatic
//! bold `"X"` excluded-lane markers for PLOS `S1_raw_images.pdf`), deterministic Methods
//! boilerplate prose, and a SHA-256 cryptographic provenance manifest.

use std::collections::{BTreeMap, BTreeSet};

use pixelogy_engine::integrity::{generate_methods_boilerplate, MethodsBoilerplateInput};
use pixelogy_engine::provenance::{hash_bytes_blake3, hash_bytes_sha256};
use serde::{Deserialize, Serialize};

use crate::error::{ExportError, ExportResult};
use crate::pdf::{export_multipage_pdf, export_pdf};
use crate::scene::{
    format_panel_label, journal_preset_spec, validate_scene, ExportAssets, ExportOptions,
    FigureAnnotation, FigurePanel, FigurePanelKind, FigureSceneIR, InterpolationMode,
    JournalPresetId, RectMm, SourceCropPx,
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

/// Validate an archive path stem/filename strictly against Zip-Slip (`..`), absolute paths,
/// directory separators (`/`, `\`), Windows drive designators (`:`), leading/trailing dots
/// or whitespace, and NUL/control bytes.
fn validate_archive_entry_name(label: &str, name: &str) -> ExportResult<()> {
    if name.is_empty() || name != name.trim() {
        return Err(ExportError::InvalidScene(format!(
            "{label} '{name}' must be non-empty without leading or trailing whitespace"
        )));
    }
    if name == "."
        || name == ".."
        || name.starts_with('.')
        || name.ends_with('.')
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
        || name.chars().any(|c| c == '\0' || c.is_control())
    {
        return Err(ExportError::InvalidScene(format!(
            "unsafe archive path in {label} '{name}' (path traversal, directory separators, drive prefixes, and control characters are forbidden)"
        )));
    }
    Ok(())
}

/// Loop-deduplicate a candidate flat archive filename against `seen_lower` (case-insensitively
/// preventing collisions on macOS/Windows/Linux ZIP extraction while preserving original casing)
/// and verify every emitted filename passes `validate_archive_entry_name`.
fn allocate_unique_archive_filename(
    candidate: &str,
    seen_lower: &mut BTreeSet<String>,
) -> ExportResult<String> {
    validate_archive_entry_name("artifact filename", candidate)?;
    if seen_lower.insert(candidate.to_ascii_lowercase()) {
        return Ok(candidate.to_string());
    }
    let (stem, ext) = match candidate.rfind('.') {
        Some(idx) if idx > 0 => (&candidate[..idx], &candidate[idx..]),
        _ => (candidate, ""),
    };
    let mut suffix = 2usize;
    loop {
        let disambiguated = format!("{stem}_{suffix}{ext}");
        validate_archive_entry_name("artifact filename", &disambiguated)?;
        if seen_lower.insert(disambiguated.to_ascii_lowercase()) {
            return Ok(disambiguated);
        }
        suffix = suffix.checked_add(1).ok_or_else(|| {
            ExportError::InvalidScene("exhausted filename deduplication counter".into())
        })?;
    }
}

/// Ensure every publication panel that references a raster asset (or any non-plot image panel)
/// resolves to a non-empty, bounds-validated raster buffer instead of silently rendering a placeholder box.
fn validate_package_assets(
    scene: &FigureSceneIR,
    scene_label: &str,
    assets: &ExportAssets,
) -> ExportResult<()> {
    for panel in &scene.panels {
        if let Some(asset_id) = &panel.source_asset_id {
            if asset_id.trim().is_empty() {
                return Err(ExportError::PreflightError(format!(
                    "{scene_label} panel '{}' declares an empty sourceAssetId",
                    panel.panel_id
                )));
            }
        }
        let requires_raster =
            panel.source_asset_id.is_some() || !matches!(panel.kind, FigurePanelKind::QuantPlot);
        if !requires_raster {
            continue;
        }
        let Some(raw) = assets.rasters.get(&panel.panel_id).or_else(|| {
            panel
                .source_asset_id
                .as_deref()
                .and_then(|id| assets.rasters.get(id))
        }) else {
            let asset_desc = panel.source_asset_id.as_deref().unwrap_or(&panel.panel_id);
            return Err(ExportError::PreflightError(format!(
                "{scene_label} panel '{}' references missing publication asset '{}' (placeholder rendering is refused)",
                panel.panel_id, asset_desc
            )));
        };
        let (w, h) = raw.dimensions();
        if w == 0 || h == 0 {
            return Err(ExportError::PreflightError(format!(
                "{scene_label} panel '{}' resolved to an empty {w}x{h} raster",
                panel.panel_id
            )));
        }
        // Validate exact sample count and in-bounds sourceCropPx
        let _ = assets.resolve_for_panel_checked(panel)?;
    }
    Ok(())
}

fn validate_strict_asset_id_and_sha256(
    source_desc: &str,
    asset_id: &str,
    sha256_hex: &str,
) -> ExportResult<(String, String)> {
    if asset_id.is_empty()
        || asset_id != asset_id.trim()
        || asset_id
            .chars()
            .any(|c| c.is_whitespace() || c.is_control())
    {
        return Err(ExportError::PreflightError(format!(
            "{source_desc} asset ID '{asset_id}' must be non-empty without whitespace or control characters"
        )));
    }
    if sha256_hex.is_empty()
        || sha256_hex != sha256_hex.trim()
        || sha256_hex.len() != 64
        || !sha256_hex.bytes().all(|b| b.is_ascii_hexdigit())
    {
        return Err(ExportError::PreflightError(format!(
            "{source_desc} SHA-256 for asset '{asset_id}' must be an exact 64-character hexadecimal digest without whitespace (got '{sha256_hex}')"
        )));
    }
    Ok((asset_id.to_string(), sha256_hex.to_ascii_lowercase()))
}

/// Reconcile `raw_provenance_hashes` and `raw_membranes[*].raw_sha256` into a single consistent
/// manifest hash map, rejecting whitespace-padded keys, non-hex/non-64-char digests, or
/// conflicting digests for the same asset.
fn reconcile_source_hashes(
    input: &PublicationPackageInput,
) -> ExportResult<BTreeMap<String, String>> {
    let mut reconciled: BTreeMap<String, String> = BTreeMap::new();
    for (asset_id, hash) in &input.raw_provenance_hashes {
        let (clean_id, clean_sha) =
            validate_strict_asset_id_and_sha256("raw_provenance_hashes", asset_id, hash)?;
        if let Some(existing) = reconciled.get(&clean_id) {
            if existing != &clean_sha {
                return Err(ExportError::PreflightError(format!(
                    "conflicting raw SHA-256 hash for asset '{clean_id}': '{existing}' vs '{clean_sha}'"
                )));
            }
        } else {
            reconciled.insert(clean_id, clean_sha);
        }
    }
    for mem in &input.raw_membranes {
        let (clean_id, clean_sha) =
            validate_strict_asset_id_and_sha256("raw membrane", &mem.asset_id, &mem.raw_sha256)?;
        if let Some(existing) = reconciled.get(&clean_id) {
            if existing != &clean_sha {
                return Err(ExportError::PreflightError(format!(
                    "conflicting raw SHA-256 hash for asset '{clean_id}': manifest has '{existing}', raw membrane declares '{clean_sha}'"
                )));
            }
        } else {
            reconciled.insert(clean_id, clean_sha);
        }
    }
    Ok(reconciled)
}

/// Emit an honest minimal Methods provenance summary derived strictly from verified package inputs
/// when structured `methods_input` is omitted (`None`).
fn build_minimal_methods_provenance(
    input: &PublicationPackageInput,
    sheets: &[FigureSceneIR],
    reconciled_hashes: &BTreeMap<String, String>,
    preset: JournalPresetId,
) -> String {
    let spec = journal_preset_spec(preset);
    let mut sentences = vec![
        format!(
            "Figure '{}' was assembled with Pixelogy v{} using the {} preset ({} main panel(s), {} source data sheet(s)).",
            input.main_scene.figure_id,
            env!("CARGO_PKG_VERSION"),
            spec.display_name,
            input.main_scene.panels.len(),
            sheets.len()
        ),
        "Structured acquisition and analysis metadata (instrument, sensor bit depth, physical calibration, quantitative analysis, normalization, display transform, and color-vision-deficiency verification) was not supplied (methodsInput = None).".to_string(),
    ];
    if reconciled_hashes.is_empty() {
        sentences.push("No raw source asset SHA-256 hashes were supplied.".to_string());
    } else {
        let entries: Vec<String> = reconciled_hashes
            .iter()
            .map(|(id, sha)| {
                let prefix: String = sha.chars().take(16).collect();
                format!("{id}={prefix}")
            })
            .collect();
        sentences.push(format!(
            "Recorded raw asset SHA-256 prefixes: {}.",
            entries.join(", ")
        ));
    }
    if !input.raw_membranes.is_empty() {
        let total_sat: u64 = input.raw_membranes.iter().map(|m| m.saturated_pixels).sum();
        sentences.push(format!(
            "Attached {} uncropped raw membrane sheet(s) (reported saturated pixels in supplied membrane descriptors: {}).",
            input.raw_membranes.len(),
            total_sat
        ));
    }
    if let Some(note) = input
        .main_scene
        .legend_draft
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        sentences.push(format!(
            "Supplied figure note: {}.",
            note.trim_end_matches('.')
        ));
    }
    format!(
        "### Methods Provenance ({} - Unspecified Metadata)\n\n{}",
        spec.display_name,
        sentences.join(" ")
    )
}

fn digest_artifact(filename: String, bytes: &[u8]) -> ArtifactDigest {
    ArtifactDigest {
        filename,
        byte_len: bytes.len(),
        sha256: hash_bytes_sha256(bytes),
        blake3: hash_bytes_blake3(bytes),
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
    if membrane.asset_id.trim().is_empty()
        || membrane
            .asset_id
            .chars()
            .any(|c| c == '\0' || c.is_control())
    {
        return Err(ExportError::InvalidScene(
            "Raw membrane asset_id must be non-empty without control characters".into(),
        ));
    }
    if membrane.width_px == 0 || membrane.height_px == 0 {
        return Err(ExportError::InvalidScene(format!(
            "Raw membrane '{}' must have non-zero width_px and height_px (got {}x{})",
            membrane.asset_id, membrane.width_px, membrane.height_px
        )));
    }
    if !membrane.display_min.is_finite() || !membrane.display_max.is_finite() {
        return Err(ExportError::InvalidScene(format!(
            "Raw membrane '{}' has non-finite display_min/display_max ([{}, {}])",
            membrane.asset_id, membrane.display_min, membrane.display_max
        )));
    }
    let wf = f64::from(membrane.width_px);
    let hf = f64::from(membrane.height_px);
    let cb = membrane.crop_box_px;
    if !cb.x.is_finite()
        || !cb.y.is_finite()
        || !cb.width.is_finite()
        || !cb.height.is_finite()
        || cb.x < 0.0
        || cb.y < 0.0
        || cb.width <= 0.0
        || cb.height <= 0.0
        || cb.x >= wf
        || cb.y >= hf
        || cb.x + cb.width > wf + 0.5
        || cb.y + cb.height > hf + 0.5
    {
        return Err(ExportError::InvalidScene(format!(
            "Raw membrane '{}' has invalid or out-of-bounds crop_box_px (x={}, y={}, width={}, height={} vs {}x{})",
            membrane.asset_id, cb.x, cb.y, cb.width, cb.height, membrane.width_px, membrane.height_px
        )));
    }

    let mut seen_lanes = BTreeSet::new();
    for (lane_num, _, x_center_px) in &membrane.all_lanes {
        if !x_center_px.is_finite() || *x_center_px < 0.0 || *x_center_px > wf {
            return Err(ExportError::InvalidScene(format!(
                "Raw membrane '{}' lane {} has non-finite or out-of-bounds x_center_px ({} vs width {})",
                membrane.asset_id, lane_num, x_center_px, membrane.width_px
            )));
        }
        if !seen_lanes.insert(*lane_num) {
            return Err(ExportError::InvalidScene(format!(
                "Raw membrane '{}' contains duplicate lane number {} in all_lanes (would emit duplicate XML IDs)",
                membrane.asset_id, lane_num
            )));
        }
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
    let scale = (max_w / wf.max(1.0)).min(max_h / hf.max(1.0));
    let img_w = wf * scale;
    let img_h = hf * scale;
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
                font_pt: 11.0_f64.max(spec.min_font_pt),
                color_hex: "#000000".into(),
                layer_group: "source_data_markers".into(),
            });
        }
    }

    // Linked Okabe-Ito dashed crop rectangle showing exact main figure strip location
    let crop_color = OKABE_ITO_HEX[sheet_idx % OKABE_ITO_HEX.len()].to_string();
    let crop_rect = RectMm {
        x_mm: img_x + cb.x * scale,
        y_mm: img_top + cb.y * scale,
        width_mm: (cb.width * scale).max(1.0),
        height_mm: (cb.height * scale).max(1.0),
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

    let safe_panel_suffix: String = membrane
        .asset_id
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let mut panel_id = format!("raw_membrane_{safe_panel_suffix}");
    if annotations.iter().any(|ann| match ann {
        FigureAnnotation::Text { id, .. }
        | FigureAnnotation::Line { id, .. }
        | FigureAnnotation::Rect { id, .. }
        | FigureAnnotation::ExcludedLaneX { id, .. } => id == &panel_id,
    }) {
        panel_id = format!("raw_membrane_{sheet_idx}_{safe_panel_suffix}");
    }

    let sheet = FigureSceneIR {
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
            panel_id,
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
                width: wf,
                height: hf,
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
        inset_callouts: Vec::new(),
        legend_draft: None,
    };
    validate_scene(&sheet)?;
    Ok(sheet)
}

/// Assemble a complete 1-click journal publication package (Main SVG + Zero-JPEG PDF +
/// Flattened LZW TIFF + Supplementary Uncropped Source Data PDF + SHA-256 Manifest +
/// Deterministic Methods Boilerplate).
pub fn assemble_publication_package(
    input: &PublicationPackageInput,
    assets: &ExportAssets,
    options: &ExportOptions,
) -> ExportResult<PublicationPackageOutput> {
    validate_archive_entry_name("main_scene.figureId", &input.main_scene.figure_id)?;
    for (idx, sheet) in input.source_data_sheets.iter().enumerate() {
        if !sheet.figure_id.trim().is_empty() {
            validate_archive_entry_name(
                &format!("source_data_sheets[{idx}].figureId"),
                &sheet.figure_id,
            )?;
        }
    }

    let preset = input.main_scene.journal_preset;
    let spec = journal_preset_spec(preset);

    let reconciled_hashes = reconcile_source_hashes(input)?;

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

    validate_package_assets(&input.main_scene, "main figure", assets)?;
    for (idx, sheet) in sheets.iter().enumerate() {
        validate_package_assets(sheet, &format!("source data sheet {}", idx + 1), assets)?;
    }

    let main_svg = export_svg(&input.main_scene, assets, options)?;
    let main_pdf = export_pdf(&input.main_scene, assets, options)?;
    let main_tiff_lzw = export_lzw_tiff(&input.main_scene, assets, options)?;

    let mut source_data_svgs = Vec::with_capacity(sheets.len());
    for sheet in &sheets {
        source_data_svgs.push(export_svg(sheet, assets, options)?);
    }

    let source_data_pdf = if !sheets.is_empty() {
        Some(export_multipage_pdf(&sheets, assets, options)?)
    } else {
        None
    };

    let desired_source_data_filename = match preset {
        JournalPresetId::Plos => "S1_raw_images.pdf".into(),
        _ => format!("SourceData_{}.pdf", input.main_scene.figure_id),
    };

    let methods_boilerplate = if let Some(mi) = &input.methods_input {
        generate_methods_boilerplate(mi)
    } else {
        build_minimal_methods_provenance(input, &sheets, &reconciled_hashes, preset)
    };

    let mut seen_lower = BTreeSet::new();
    seen_lower.insert("figure_provenance.manifest.json".to_string());

    let main_svg_name = allocate_unique_archive_filename(
        &format!("{}.svg", input.main_scene.figure_id),
        &mut seen_lower,
    )?;
    let main_pdf_name = allocate_unique_archive_filename(
        &format!("{}.pdf", input.main_scene.figure_id),
        &mut seen_lower,
    )?;
    let main_tif_name = allocate_unique_archive_filename(
        &format!("{}_LZW.tif", input.main_scene.figure_id),
        &mut seen_lower,
    )?;

    let mut artifacts = vec![
        digest_artifact(main_svg_name, main_svg.as_bytes()),
        digest_artifact(main_pdf_name, &main_pdf),
        digest_artifact(main_tif_name, &main_tiff_lzw),
    ];

    for (idx, (sheet, sd_svg)) in sheets.iter().zip(&source_data_svgs).enumerate() {
        let base_name = if sheet.figure_id.trim().is_empty() {
            format!(
                "{}_source_sheet_{}.svg",
                input.main_scene.figure_id,
                idx + 1
            )
        } else {
            format!("{}.svg", sheet.figure_id)
        };
        let filename = allocate_unique_archive_filename(&base_name, &mut seen_lower)?;
        artifacts.push(digest_artifact(filename, sd_svg.as_bytes()));
    }

    let source_data_filename = if let Some(sd_pdf) = &source_data_pdf {
        let unique_sd_pdf =
            allocate_unique_archive_filename(&desired_source_data_filename, &mut seen_lower)?;
        artifacts.push(digest_artifact(unique_sd_pdf.clone(), sd_pdf));
        unique_sd_pdf
    } else {
        validate_archive_entry_name("source_data_filename", &desired_source_data_filename)?;
        desired_source_data_filename
    };

    let methods_filename = allocate_unique_archive_filename(
        &format!("{}_methods.md", input.main_scene.figure_id),
        &mut seen_lower,
    )?;
    artifacts.push(digest_artifact(
        methods_filename,
        methods_boilerplate.as_bytes(),
    ));

    let manifest = PublicationManifest {
        schema_version: "pixelogy-provenance-manifest-v1".into(),
        software_version: env!("CARGO_PKG_VERSION").into(),
        figure_id: input.main_scene.figure_id.clone(),
        journal_preset: preset,
        plos_excluded_lane_x_enforced: spec.requires_excluded_lane_x,
        raw_asset_sha256: reconciled_hashes,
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
