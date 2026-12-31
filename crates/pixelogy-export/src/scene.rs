//! Publication Figure Scene Intermediate Representation (`FigureSceneIR`) matching
//! `@pixelogy/data`'s `packages/pixelogy-data/src/schemas/figure.ts` 1:1 in physical
//! millimeters and typographic points, plus lossless panel raster attachment buffers.

use std::collections::{BTreeMap, BTreeSet};

use pixelogy_codecs::types::{ImagePlane, PixelBuffer};
use pixelogy_engine::histogram::map_linear_lut;
use resvg::usvg;
use serde::{Deserialize, Serialize};

use crate::error::{ExportError, ExportResult};

/// Bundled subset of DejaVu Sans Book v2.37 (Bitstream Vera + Public Domain; see `assets/LICENSE.txt`).
pub(crate) const BUNDLED_REGULAR_FONT_TTF: &[u8] =
    include_bytes!("../assets/DejaVuSans-Subset.ttf");

/// Bundled subset of DejaVu Sans Bold v2.37 (Bitstream Vera + Public Domain; see `assets/LICENSE.txt`).
pub(crate) const BUNDLED_BOLD_FONT_TTF: &[u8] =
    include_bytes!("../assets/DejaVuSans-Bold-Subset.ttf");

/// Canonical family name of the bundled fallback TrueType font.
pub(crate) const BUNDLED_FALLBACK_FONT_FAMILY: &str = "DejaVu Sans";

/// Exact conversion factor from physical millimeters to PostScript/PDF points (`72 / 25.4`).
pub const MM_TO_PT: f64 = 72.0 / 25.4;

/// Convert physical millimeters to PostScript/PDF points.
#[inline]
pub fn mm_to_pt(mm: f64) -> f64 {
    mm * MM_TO_PT
}

/// Convert PostScript/PDF points to physical millimeters.
#[inline]
pub fn pt_to_mm(pt: f64) -> f64 {
    pt / MM_TO_PT
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum JournalPresetId {
    Nature,
    Cell,
    Science,
    Jbc,
    Embo,
    Elife,
    Plos,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PanelLabelCase {
    LowercaseBold,
    UppercaseBold,
}

/// Static technical policy summary for each of the 7 supported journal families.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JournalPresetSpec {
    pub id: JournalPresetId,
    pub display_name: &'static str,
    pub single_col_mm: f64,
    pub double_col_mm: f64,
    pub max_height_mm: f64,
    pub min_font_pt: f64,
    pub max_font_pt: f64,
    pub panel_label_case: PanelLabelCase,
    pub panel_label_pt: f64,
    pub min_dpi: u32,
    pub max_dpi: Option<u32>,
    pub requires_editable_vector_text: bool,
    pub requires_flat_lzw_tiff_no_alpha: bool,
    pub requires_excluded_lane_x: bool,
    pub primary_font: &'static str,
}

/// Look up verified 2024–2026 technical publication parameters for a journal preset.
pub fn journal_preset_spec(id: JournalPresetId) -> JournalPresetSpec {
    match id {
        JournalPresetId::Nature => JournalPresetSpec {
            id,
            display_name: "Nature Portfolio",
            single_col_mm: 89.0,
            double_col_mm: 183.0,
            max_height_mm: 170.0,
            min_font_pt: 5.0,
            max_font_pt: 7.0,
            panel_label_case: PanelLabelCase::LowercaseBold,
            panel_label_pt: 8.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Helvetica",
        },
        JournalPresetId::Cell => JournalPresetSpec {
            id,
            display_name: "Cell Press",
            single_col_mm: 85.0,
            double_col_mm: 174.0,
            max_height_mm: 234.0,
            min_font_pt: 6.0,
            max_font_pt: 8.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 12.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Arial",
        },
        JournalPresetId::Science => JournalPresetSpec {
            id,
            display_name: "Science (AAAS)",
            single_col_mm: 57.0,
            double_col_mm: 184.0,
            max_height_mm: 220.0,
            min_font_pt: 6.0,
            max_font_pt: 8.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 10.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Helvetica",
        },
        JournalPresetId::Jbc => JournalPresetSpec {
            id,
            display_name: "JBC (ASBMB)",
            single_col_mm: 85.0,
            double_col_mm: 174.0,
            max_height_mm: 225.0,
            min_font_pt: 6.0,
            max_font_pt: 12.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 10.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: false,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Arial",
        },
        JournalPresetId::Embo => JournalPresetSpec {
            id,
            display_name: "EMBO Press",
            single_col_mm: 90.0,
            double_col_mm: 180.0,
            max_height_mm: 220.0,
            min_font_pt: 6.0,
            max_font_pt: 8.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 10.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Arial",
        },
        JournalPresetId::Elife => JournalPresetSpec {
            id,
            display_name: "eLife",
            single_col_mm: 90.0,
            double_col_mm: 180.0,
            max_height_mm: 200.0,
            min_font_pt: 6.0,
            max_font_pt: 10.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 10.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: false,
            requires_excluded_lane_x: false,
            primary_font: "Arial",
        },
        JournalPresetId::Plos => JournalPresetSpec {
            id,
            display_name: "PLOS (ONE / Biology)",
            single_col_mm: 66.8,
            double_col_mm: 190.5,
            max_height_mm: 222.3,
            min_font_pt: 8.0,
            max_font_pt: 12.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 12.0,
            min_dpi: 300,
            max_dpi: Some(600),
            requires_editable_vector_text: true,
            requires_flat_lzw_tiff_no_alpha: true,
            requires_excluded_lane_x: true,
            primary_font: "Arial",
        },
    }
}

/// Format panel index (`0 -> a/A`, `1 -> b/B`, ...) according to the target journal preset.
pub fn format_panel_label(index: usize, preset: JournalPresetId) -> String {
    let spec = journal_preset_spec(preset);
    let mut n = index as isize;
    let mut chars = Vec::new();
    while n >= 0 {
        let ch = (b'a' + (n % 26) as u8) as char;
        chars.push(ch);
        n = n / 26 - 1;
    }
    chars.reverse();
    let s: String = chars.into_iter().collect();
    match spec.panel_label_case {
        PanelLabelCase::LowercaseBold => s,
        PanelLabelCase::UppercaseBold => s.to_ascii_uppercase(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleBarUnit {
    Nm,
    Um,
    Mm,
}

impl ScaleBarUnit {
    pub fn display_suffix(&self) -> &'static str {
        match self {
            Self::Nm => "nm",
            Self::Um => "\u{00B5}m",
            Self::Mm => "mm",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScaleBarPosition {
    #[default]
    BottomRight,
    BottomLeft,
    TopRight,
    TopLeft,
    ExternalBelow,
}

fn default_bar_height_mm() -> f64 {
    0.8
}
fn default_white_hex() -> String {
    "#FFFFFF".into()
}
fn default_black_hex() -> String {
    "#000000".into()
}
fn default_orange_hex() -> String {
    "#E69F00".into()
}
fn default_true() -> bool {
    true
}
fn default_font_pt() -> f64 {
    7.0
}
fn default_excluded_x_pt() -> f64 {
    10.0
}
fn default_stroke_pt() -> f64 {
    0.75
}
fn default_font_family() -> String {
    "Arial".into()
}
fn default_channels() -> Vec<usize> {
    vec![0]
}
fn default_dpi_f64() -> f64 {
    300.0
}
fn default_dpi_u32() -> u32 {
    300
}
fn default_panels_layer() -> String {
    "panels".into()
}
fn default_annotations_layer() -> String {
    "annotations".into()
}
fn default_source_markers_layer() -> String {
    "source_data_markers".into()
}
fn default_color_profile() -> String {
    "sRGB_IEC61966_2_1".into()
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ScaleBarSpec {
    pub physical_length: f64,
    pub unit: ScaleBarUnit,
    /// Optional calibrated physical pixel spacing in micrometers/pixel (`um/px`).
    /// When supplied, bar width is computed from exact `physical_length / fov_length * panel.width_mm`.
    #[serde(default)]
    pub physical_size_um_per_px: Option<f64>,
    #[serde(default = "default_bar_height_mm")]
    pub bar_height_mm: f64,
    #[serde(default)]
    pub position: ScaleBarPosition,
    #[serde(default = "default_white_hex")]
    pub color_hex: String,
    #[serde(default)]
    pub pill_background_hex: Option<String>,
    #[serde(default = "default_true")]
    pub show_label: bool,
    #[serde(default = "default_font_pt")]
    pub font_pt: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpliceMarkerStyle {
    #[default]
    WhiteGap2pt,
    BlackLine1pt,
    DashedBlack1pt,
    DoubleBorderCrossGel,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SpliceMarkerSpec {
    pub after_lane_index: usize,
    pub x_offset_mm: f64,
    #[serde(default)]
    pub style: SpliceMarkerStyle,
    #[serde(default)]
    pub cross_gel: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RectMm {
    pub x_mm: f64,
    pub y_mm: f64,
    pub width_mm: f64,
    pub height_mm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SourceCropPx {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum KdaUnit {
    #[serde(rename = "kDa")]
    KDa,
    #[serde(rename = "bp")]
    Bp,
}

impl KdaUnit {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::KDa => "kDa",
            Self::Bp => "bp",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct KdaTickSpec {
    pub value: f64,
    pub unit: KdaUnit,
    pub y_offset_mm: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FigurePanelKind {
    Micrograph,
    WesternBlot,
    DnaGel,
    SplitChannelGrid,
    InsetZoom,
    QuantPlot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InterpolationMode {
    #[default]
    Nearest,
    Bilinear,
    Lanczos3,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FigurePanel {
    pub panel_id: String,
    pub label: String,
    pub kind: FigurePanelKind,
    pub bounds_mm: RectMm,
    #[serde(default)]
    pub source_asset_id: Option<String>,
    #[serde(default)]
    pub display_group_id: Option<String>,
    #[serde(default)]
    pub source_crop_px: Option<SourceCropPx>,
    #[serde(default = "default_channels")]
    pub channel_indices: Vec<usize>,
    #[serde(default)]
    pub z_index: usize,
    #[serde(default)]
    pub t_index: usize,
    #[serde(default)]
    pub interpolation: InterpolationMode,
    #[serde(default = "default_dpi_f64")]
    pub effective_dpi: f64,
    #[serde(default)]
    pub inset_parent_id: Option<String>,
    #[serde(default)]
    pub scale_bar: Option<ScaleBarSpec>,
    #[serde(default)]
    pub splice_markers: Vec<SpliceMarkerSpec>,
    #[serde(default)]
    pub kda_ticks: Vec<KdaTickSpec>,
    #[serde(default = "default_panels_layer")]
    pub layer_group: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum FigureAnnotation {
    #[serde(rename_all = "camelCase")]
    Text {
        id: String,
        x_mm: f64,
        y_mm: f64,
        text: String,
        #[serde(default = "default_font_family")]
        font_family: String,
        #[serde(default = "default_font_pt")]
        font_pt: f64,
        #[serde(default)]
        bold: bool,
        #[serde(default = "default_black_hex")]
        color_hex: String,
        #[serde(default = "default_annotations_layer")]
        layer_group: String,
    },
    #[serde(rename_all = "camelCase")]
    Line {
        id: String,
        x1_mm: f64,
        y1_mm: f64,
        x2_mm: f64,
        y2_mm: f64,
        #[serde(default = "default_stroke_pt")]
        stroke_pt: f64,
        #[serde(default = "default_black_hex")]
        color_hex: String,
        #[serde(default)]
        dashed: bool,
        #[serde(default)]
        arrow_head: bool,
        #[serde(default = "default_annotations_layer")]
        layer_group: String,
    },
    #[serde(rename_all = "camelCase")]
    Rect {
        id: String,
        bounds_mm: RectMm,
        #[serde(default = "default_stroke_pt")]
        stroke_pt: f64,
        #[serde(default = "default_orange_hex")]
        stroke_hex: String,
        #[serde(default)]
        fill_hex: Option<String>,
        #[serde(default)]
        dashed: bool,
        #[serde(default = "default_annotations_layer")]
        layer_group: String,
    },
    #[serde(rename_all = "camelCase")]
    ExcludedLaneX {
        id: String,
        x_mm: f64,
        y_mm: f64,
        lane_index: usize,
        #[serde(default = "default_excluded_x_pt")]
        font_pt: f64,
        #[serde(default = "default_black_hex")]
        color_hex: String,
        #[serde(default = "default_source_markers_layer")]
        layer_group: String,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct InsetCalloutSpec {
    pub parent_panel_id: String,
    pub inset_panel_id: String,
    pub crop_rect_px: SourceCropPx,
    #[serde(default = "default_orange_hex")]
    pub border_color_hex: String,
    #[serde(default = "default_stroke_pt")]
    pub stroke_width_pt: f64,
    #[serde(default = "default_true")]
    pub connector_lines: bool,
    #[serde(default)]
    pub label: Option<String>,
}

/// Resolved physical millimeter geometry for a validated zoom-inset callout.
#[derive(Debug, Clone, PartialEq)]
pub struct InsetCalloutLayout {
    pub parent_panel_id: String,
    pub inset_panel_id: String,
    pub roi_bounds_mm: RectMm,
    pub inset_bounds_mm: RectMm,
    pub border_color_hex: String,
    pub stroke_width_pt: f64,
    pub connector_lines: Option<[(f64, f64, f64, f64); 2]>,
    pub label: Option<String>,
    pub zoom_ratio_x: f64,
    pub zoom_ratio_y: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct FigureSceneIR {
    pub schema_version: String,
    pub figure_id: String,
    pub title: String,
    pub journal_preset: JournalPresetId,
    pub width_mm: f64,
    pub height_mm: f64,
    #[serde(default = "default_dpi_u32")]
    pub target_dpi: u32,
    #[serde(default = "default_white_hex")]
    pub background_color_hex: String,
    #[serde(default = "default_color_profile")]
    pub color_profile: String,
    #[serde(default = "default_true")]
    pub editable_text: bool,
    #[serde(default = "default_true")]
    pub lossless_only: bool,
    pub panels: Vec<FigurePanel>,
    #[serde(default)]
    pub annotations: Vec<FigureAnnotation>,
    #[serde(default)]
    pub inset_callouts: Vec<InsetCalloutSpec>,
    #[serde(default)]
    pub legend_draft: Option<String>,
}

/// Parse a `FigureSceneIR` JSON document (matching `@pixelogy/data`'s `FigureSceneIRSchema`)
/// and verify structural invariants (`width_mm > 0`, `height_mm > 0`, `lossless_only`).
pub fn parse_figure_scene_json(json: &str) -> ExportResult<FigureSceneIR> {
    let scene: FigureSceneIR =
        serde_json::from_str(json).map_err(|e| ExportError::InvalidScene(e.to_string()))?;
    validate_scene(&scene)?;
    Ok(scene)
}

/// Validate physical geometry and integrity invariants of a `FigureSceneIR`.
pub fn validate_scene(scene: &FigureSceneIR) -> ExportResult<()> {
    if scene.schema_version != "figure-scene-ir-v1" {
        return Err(ExportError::InvalidScene(format!(
            "unsupported schemaVersion '{}' (expected 'figure-scene-ir-v1')",
            scene.schema_version
        )));
    }
    if !scene.width_mm.is_finite()
        || scene.width_mm <= 0.0
        || !scene.height_mm.is_finite()
        || scene.height_mm <= 0.0
    {
        return Err(ExportError::InvalidScene(
            "figure widthMm and heightMm must be positive finite numbers".into(),
        ));
    }
    if !scene.lossless_only {
        return Err(ExportError::PreflightError(
            "lossy figure serialization is forbidden; losslessOnly must be true".into(),
        ));
    }
    let mut seen_panel_ids = BTreeSet::new();
    let mut seen_annotation_ids = BTreeSet::new();
    let mut seen_xml_ids = BTreeSet::new();

    for p in &scene.panels {
        if p.panel_id.trim().is_empty() {
            return Err(ExportError::InvalidScene(
                "panelId must not be empty".into(),
            ));
        }
        if !seen_panel_ids.insert(p.panel_id.as_str()) {
            return Err(ExportError::InvalidScene(format!(
                "duplicate panelId '{}' in figure scene",
                p.panel_id
            )));
        }
        seen_xml_ids.insert(format!("panel-{}", p.panel_id));
        if !p.splice_markers.is_empty() {
            seen_xml_ids.insert(format!("splice-markers-{}", p.panel_id));
        }
        if !p.kda_ticks.is_empty() {
            seen_xml_ids.insert(format!("mw-ticks-{}", p.panel_id));
        }
        if p.scale_bar.is_some() {
            seen_xml_ids.insert(format!("scale-bar-{}", p.panel_id));
        }
        if !p.bounds_mm.x_mm.is_finite()
            || !p.bounds_mm.y_mm.is_finite()
            || !p.bounds_mm.width_mm.is_finite()
            || !p.bounds_mm.height_mm.is_finite()
            || p.bounds_mm.width_mm <= 0.0
            || p.bounds_mm.height_mm <= 0.0
        {
            return Err(ExportError::InvalidScene(format!(
                "panel '{}' has non-finite or non-positive bounds",
                p.panel_id
            )));
        }
        if !p.effective_dpi.is_finite() || p.effective_dpi <= 0.0 {
            return Err(ExportError::InvalidScene(format!(
                "panel '{}' has non-finite or non-positive effectiveDpi",
                p.panel_id
            )));
        }
        if let Some(c) = &p.source_crop_px {
            if !c.x.is_finite()
                || !c.y.is_finite()
                || !c.width.is_finite()
                || !c.height.is_finite()
                || c.x < 0.0
                || c.y < 0.0
                || c.width <= 0.0
                || c.height <= 0.0
            {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has non-finite, negative, or non-positive sourceCropPx",
                    p.panel_id
                )));
            }
        }
        if let Some(sb) = &p.scale_bar {
            if !sb.physical_length.is_finite()
                || sb.physical_length <= 0.0
                || !sb.bar_height_mm.is_finite()
                || sb.bar_height_mm <= 0.0
                || !sb.font_pt.is_finite()
                || sb.font_pt <= 0.0
                || sb
                    .physical_size_um_per_px
                    .is_some_and(|v| !v.is_finite() || v <= 0.0)
            {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has invalid scaleBar geometry",
                    p.panel_id
                )));
            }
        }
        for sm in &p.splice_markers {
            if !sm.x_offset_mm.is_finite() || sm.x_offset_mm < 0.0 {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has invalid spliceMarker geometry",
                    p.panel_id
                )));
            }
        }
        for tick in &p.kda_ticks {
            if !tick.value.is_finite() || tick.value <= 0.0 || !tick.y_offset_mm.is_finite() {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has non-finite or non-positive kdaTick geometry",
                    p.panel_id
                )));
            }
        }
    }
    for ann in &scene.annotations {
        let (ann_id, has_arrow) = match ann {
            FigureAnnotation::Text { id, .. }
            | FigureAnnotation::Rect { id, .. }
            | FigureAnnotation::ExcludedLaneX { id, .. } => (id.as_str(), false),
            FigureAnnotation::Line { id, arrow_head, .. } => (id.as_str(), *arrow_head),
        };
        if ann_id.trim().is_empty() {
            return Err(ExportError::InvalidScene(
                "annotation id must not be empty".into(),
            ));
        }
        if !seen_annotation_ids.insert(ann_id)
            || seen_panel_ids.contains(ann_id)
            || !seen_xml_ids.insert(ann_id.to_string())
        {
            return Err(ExportError::InvalidScene(format!(
                "duplicate annotation or XML element id '{ann_id}'"
            )));
        }
        if has_arrow && !seen_xml_ids.insert(format!("{ann_id}-arrow")) {
            return Err(ExportError::InvalidScene(format!(
                "duplicate arrow XML element id '{ann_id}-arrow'"
            )));
        }
        match ann {
            FigureAnnotation::Text {
                id,
                x_mm,
                y_mm,
                font_pt,
                ..
            } => {
                if !x_mm.is_finite() || !y_mm.is_finite() || !font_pt.is_finite() || *font_pt <= 0.0
                {
                    return Err(ExportError::InvalidScene(format!(
                        "text annotation '{id}' has invalid geometry or fontPt"
                    )));
                }
            }
            FigureAnnotation::Line {
                id,
                x1_mm,
                y1_mm,
                x2_mm,
                y2_mm,
                stroke_pt,
                ..
            } => {
                if !x1_mm.is_finite()
                    || !y1_mm.is_finite()
                    || !x2_mm.is_finite()
                    || !y2_mm.is_finite()
                    || !stroke_pt.is_finite()
                    || *stroke_pt <= 0.0
                {
                    return Err(ExportError::InvalidScene(format!(
                        "line annotation '{id}' has invalid geometry or strokePt"
                    )));
                }
            }
            FigureAnnotation::Rect {
                id,
                bounds_mm,
                stroke_pt,
                ..
            } => {
                if !bounds_mm.x_mm.is_finite()
                    || !bounds_mm.y_mm.is_finite()
                    || !bounds_mm.width_mm.is_finite()
                    || !bounds_mm.height_mm.is_finite()
                    || bounds_mm.width_mm <= 0.0
                    || bounds_mm.height_mm <= 0.0
                    || !stroke_pt.is_finite()
                    || *stroke_pt <= 0.0
                {
                    return Err(ExportError::InvalidScene(format!(
                        "rect annotation '{id}' has invalid bounds or strokePt"
                    )));
                }
            }
            FigureAnnotation::ExcludedLaneX {
                id,
                x_mm,
                y_mm,
                font_pt,
                ..
            } => {
                if !x_mm.is_finite() || !y_mm.is_finite() || !font_pt.is_finite() || *font_pt <= 0.0
                {
                    return Err(ExportError::InvalidScene(format!(
                        "excludedLaneX annotation '{id}' has invalid geometry or fontPt"
                    )));
                }
            }
        }
    }

    let panel_map: BTreeMap<&str, &FigurePanel> = scene
        .panels
        .iter()
        .map(|p| (p.panel_id.as_str(), p))
        .collect();
    for callout in &scene.inset_callouts {
        if callout.parent_panel_id.trim().is_empty() || callout.inset_panel_id.trim().is_empty() {
            return Err(ExportError::InvalidScene(
                "insetCallout parentPanelId and insetPanelId must not be empty".into(),
            ));
        }
        if callout.parent_panel_id == callout.inset_panel_id {
            return Err(ExportError::InvalidScene(format!(
                "insetCallout cannot link panel '{}' to itself",
                callout.parent_panel_id
            )));
        }
        let parent = panel_map
            .get(callout.parent_panel_id.as_str())
            .ok_or_else(|| {
                ExportError::InvalidScene(format!(
                    "insetCallout references unknown parentPanelId '{}'",
                    callout.parent_panel_id
                ))
            })?;
        let inset = panel_map
            .get(callout.inset_panel_id.as_str())
            .ok_or_else(|| {
                ExportError::InvalidScene(format!(
                    "insetCallout references unknown insetPanelId '{}'",
                    callout.inset_panel_id
                ))
            })?;
        let xml_id = format!(
            "inset-callout-{}-{}",
            callout.parent_panel_id, callout.inset_panel_id
        );
        if !seen_xml_ids.insert(xml_id.clone()) {
            return Err(ExportError::InvalidScene(format!(
                "duplicate insetCallout XML id '{xml_id}'"
            )));
        }
        if !callout.stroke_width_pt.is_finite() || callout.stroke_width_pt <= 0.0 {
            return Err(ExportError::InvalidScene(format!(
                "insetCallout '{}->{}' has invalid strokeWidthPt {}",
                callout.parent_panel_id, callout.inset_panel_id, callout.stroke_width_pt
            )));
        }
        let c = callout.crop_rect_px;
        if !c.x.is_finite()
            || !c.y.is_finite()
            || !c.width.is_finite()
            || !c.height.is_finite()
            || c.x < 0.0
            || c.y < 0.0
            || c.width <= 0.0
            || c.height <= 0.0
        {
            return Err(ExportError::InvalidScene(format!(
                "insetCallout '{}->{}' has non-finite, negative, or non-positive cropRectPx",
                callout.parent_panel_id, callout.inset_panel_id
            )));
        }
        if let Some(pc) = parent.source_crop_px {
            if c.x + 1e-6 < pc.x
                || c.y + 1e-6 < pc.y
                || c.x + c.width > pc.x + pc.width + 1e-6
                || c.y + c.height > pc.y + pc.height + 1e-6
            {
                return Err(ExportError::InvalidScene(format!(
                    "insetCallout '{}->{}' cropRectPx ({}, {}, {}, {}) exceeds parent sourceCropPx ({}, {}, {}, {})",
                    callout.parent_panel_id,
                    callout.inset_panel_id,
                    c.x,
                    c.y,
                    c.width,
                    c.height,
                    pc.x,
                    pc.y,
                    pc.width,
                    pc.height
                )));
            }
        }
        if let Some(ic) = inset.source_crop_px {
            if (ic.x - c.x).abs() > 0.5
                || (ic.y - c.y).abs() > 0.5
                || (ic.width - c.width).abs() > 0.5
                || (ic.height - c.height).abs() > 0.5
            {
                return Err(ExportError::InvalidScene(format!(
                    "insetCallout '{}->{}' cropRectPx does not match inset panel sourceCropPx",
                    callout.parent_panel_id, callout.inset_panel_id
                )));
            }
        }
    }
    Ok(())
}

/// Enforce journal technical preflight requirements (physical dimensions, minimum font size,
/// editable vector text policy, target and panel raster DPI, and blot splice legend disclosure)
/// whenever `options.enforce_journal_preflight` is enabled.
pub(crate) fn validate_journal_preflight(
    scene: &FigureSceneIR,
    options: &ExportOptions,
    is_raster_tiff: bool,
) -> ExportResult<()> {
    if !options.enforce_journal_preflight {
        return Ok(());
    }
    let spec = journal_preset_spec(scene.journal_preset);

    // 1. Physical figure artboard bounds
    if scene.width_mm > spec.double_col_mm + 0.5 {
        return Err(ExportError::PreflightError(format!(
            "{} maximum double-column width is {:.1} mm (got {:.2} mm)",
            spec.display_name, spec.double_col_mm, scene.width_mm
        )));
    }
    if scene.height_mm > spec.max_height_mm + 0.5 {
        return Err(ExportError::PreflightError(format!(
            "{} maximum figure height is {:.1} mm (got {:.2} mm)",
            spec.display_name, spec.max_height_mm, scene.height_mm
        )));
    }

    // 2. Editable vector text policy
    if spec.requires_editable_vector_text && !scene.editable_text {
        return Err(ExportError::PreflightError(format!(
            "{} requires editable vector text (editableText must be true)",
            spec.display_name
        )));
    }

    // 3. Target and panel raster DPI
    let dpi = options.dpi_override.unwrap_or(scene.target_dpi);
    if dpi < spec.min_dpi {
        return Err(ExportError::PreflightError(format!(
            "{} requires >= {} DPI (got {})",
            spec.display_name, spec.min_dpi, dpi
        )));
    }
    if let Some(max_d) = spec.max_dpi {
        if dpi > max_d {
            return Err(ExportError::PreflightError(format!(
                "{} requires <= {} DPI (got {})",
                spec.display_name, max_d, dpi
            )));
        }
    }
    if is_raster_tiff && scene.journal_preset == JournalPresetId::Plos && options.bit_depth_16 {
        return Err(ExportError::PreflightError(
            "PLOS PACE main figures require 8-bit RGB flattened LZW TIFF".into(),
        ));
    }
    for panel in &scene.panels {
        if !matches!(panel.kind, FigurePanelKind::QuantPlot)
            && panel.effective_dpi + 1e-6 < (spec.min_dpi as f64)
        {
            return Err(ExportError::PreflightError(format!(
                "{} requires panel '{}' effectiveDpi >= {} (got {:.1})",
                spec.display_name, panel.panel_id, spec.min_dpi, panel.effective_dpi
            )));
        }
    }

    // 4. Typography minimum point size
    for panel in &scene.panels {
        if let Some(sb) = &panel.scale_bar {
            if sb.show_label && sb.font_pt + 1e-6 < spec.min_font_pt {
                return Err(ExportError::PreflightError(format!(
                    "{} requires scale-bar font size >= {:.1} pt on panel '{}' (got {:.2} pt)",
                    spec.display_name, spec.min_font_pt, panel.panel_id, sb.font_pt
                )));
            }
        }
    }
    for ann in &scene.annotations {
        match ann {
            FigureAnnotation::Text {
                id, font_pt, text, ..
            } => {
                if !text.trim().is_empty() && *font_pt + 1e-6 < spec.min_font_pt {
                    return Err(ExportError::PreflightError(format!(
                        "{} requires annotation '{}' font size >= {:.1} pt (got {:.2} pt)",
                        spec.display_name, id, spec.min_font_pt, font_pt
                    )));
                }
            }
            FigureAnnotation::ExcludedLaneX { id, font_pt, .. } => {
                if *font_pt + 1e-6 < spec.min_font_pt {
                    return Err(ExportError::PreflightError(format!(
                        "{} requires excluded-lane marker '{}' font size >= {:.1} pt (got {:.2} pt)",
                        spec.display_name, id, spec.min_font_pt, font_pt
                    )));
                }
            }
            FigureAnnotation::Line { .. } | FigureAnnotation::Rect { .. } => {}
        }
    }

    // 5. Blot / gel splice disclosure in figure legend
    let has_splices = scene.panels.iter().any(|p| !p.splice_markers.is_empty());
    let has_legend_disclosure = scene
        .legend_draft
        .as_deref()
        .map(str::trim)
        .is_some_and(|s| !s.is_empty());
    if has_splices && !has_legend_disclosure {
        return Err(ExportError::PreflightError(format!(
            "{} preflight requires non-empty legendDraft disclosure whenever panels contain spliceMarkers",
            spec.display_name
        )));
    }

    Ok(())
}

/// Parse `#RRGGBB` or `#RRGGBBAA` hex color string into `[r, g, b, a]` bytes.
pub fn parse_hex_rgba(hex: &str) -> [u8; 4] {
    let s = hex.trim().trim_start_matches('#');
    if !s.is_ascii() {
        return [0, 0, 0, 255];
    }
    if s.len() == 6 {
        let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(0);
        let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(0);
        let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(0);
        [r, g, b, 255]
    } else if s.len() == 8 {
        let r = u8::from_str_radix(&s[0..2], 16).unwrap_or(0);
        let g = u8::from_str_radix(&s[2..4], 16).unwrap_or(0);
        let b = u8::from_str_radix(&s[4..6], 16).unwrap_or(0);
        let a = u8::from_str_radix(&s[6..8], 16).unwrap_or(255);
        [r, g, b, a]
    } else {
        [0, 0, 0, 255]
    }
}

// ---------------------------------------------------------------------------
// Lossless Panel Raster Buffers & Export Options
// ---------------------------------------------------------------------------

/// Lossless raster pixel buffer attached to a figure panel (`panelId` or `sourceAssetId`).
#[derive(Debug, Clone, PartialEq)]
pub enum PanelRasterBuffer {
    Rgb8 {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    Rgb16 {
        width: u32,
        height: u32,
        data: Vec<u16>,
    },
    Gray8 {
        width: u32,
        height: u32,
        data: Vec<u8>,
    },
    Gray16 {
        width: u32,
        height: u32,
        data: Vec<u16>,
    },
}

impl PanelRasterBuffer {
    pub fn dimensions(&self) -> (u32, u32) {
        match self {
            Self::Rgb8 { width, height, .. }
            | Self::Rgb16 { width, height, .. }
            | Self::Gray8 { width, height, .. }
            | Self::Gray16 { width, height, .. } => (*width, *height),
        }
    }

    #[inline]
    fn channels(&self) -> usize {
        match self {
            Self::Rgb8 { .. } | Self::Rgb16 { .. } => 3,
            Self::Gray8 { .. } | Self::Gray16 { .. } => 1,
        }
    }

    #[inline]
    fn sample_len(&self) -> usize {
        match self {
            Self::Rgb8 { data, .. } | Self::Gray8 { data, .. } => data.len(),
            Self::Rgb16 { data, .. } | Self::Gray16 { data, .. } => data.len(),
        }
    }

    /// Validate that `width > 0`, `height > 0`, `width * height * channels` does not overflow
    /// `usize`, and the backing `data` slice matches the exact expected sample count.
    pub fn validate(&self) -> ExportResult<()> {
        let (w, h) = self.dimensions();
        if w == 0 || h == 0 {
            return Err(ExportError::InvalidScene(format!(
                "raster buffer has zero dimension ({w}x{h})"
            )));
        }
        let ch = self.channels();
        let expected = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(ch))
            .ok_or_else(|| {
                ExportError::InvalidScene(format!(
                    "raster buffer dimensions {w}x{h}x{ch} overflow usize"
                ))
            })?;
        let actual = self.sample_len();
        if actual != expected {
            return Err(ExportError::InvalidScene(format!(
                "malformed raster buffer length for {w}x{h} ({ch} ch): expected {expected} samples, got {actual}"
            )));
        }
        Ok(())
    }

    /// Strictly validated conversion from a decoded `ImagePlane` into a lossless 8-bit or 16-bit
    /// RGB `PanelRasterBuffer`. Rejects zero/overflowing dimensions, truncated pixel buffers,
    /// non-finite `display_min`/`display_max`/`tint_rgb`, and `NaN`/`Inf` in `PixelBuffer::F32`.
    pub fn try_from_decoded_plane(
        plane: &ImagePlane,
        display_min: f64,
        display_max: f64,
        invert: bool,
        tint_rgb: [f64; 3],
        high_bit_depth_16: bool,
    ) -> ExportResult<Self> {
        let w = plane.width;
        let h = plane.height;
        if w == 0 || h == 0 {
            return Err(ExportError::InvalidScene(format!(
                "cannot build PanelRasterBuffer from {w}x{h} plane"
            )));
        }
        if !display_min.is_finite()
            || !display_max.is_finite()
            || !(display_max - display_min).is_finite()
        {
            return Err(ExportError::InvalidScene(format!(
                "non-finite display bounds [{display_min}, {display_max}]"
            )));
        }
        if !tint_rgb.iter().all(|c| c.is_finite()) {
            return Err(ExportError::InvalidScene(
                "non-finite tint_rgb component".into(),
            ));
        }
        let spp = (plane.samples_per_pixel.max(1)) as usize;
        let pixel_count = (w as usize).checked_mul(h as usize).ok_or_else(|| {
            ExportError::InvalidScene(format!("plane dimensions {w}x{h} overflow usize"))
        })?;
        let required_in = pixel_count.checked_mul(spp).ok_or_else(|| {
            ExportError::InvalidScene(format!("plane sample count {w}x{h}x{spp} overflows usize"))
        })?;
        let _required_out = pixel_count.checked_mul(3).ok_or_else(|| {
            ExportError::InvalidScene(format!("RGB output count {w}x{h}x3 overflows usize"))
        })?;
        let actual_in = match &plane.pixels {
            PixelBuffer::U8(v) => v.len(),
            PixelBuffer::U16(v) => v.len(),
            PixelBuffer::I16(v) => v.len(),
            PixelBuffer::F32(v) => {
                if v.iter().take(required_in).any(|x| !x.is_finite()) {
                    return Err(ExportError::InvalidScene(
                        "F32 ImagePlane contains NaN or Inf sample values".into(),
                    ));
                }
                v.len()
            }
        };
        if actual_in < required_in {
            return Err(ExportError::InvalidScene(format!(
                "truncated ImagePlane buffer: expected at least {required_in} samples for {w}x{h}x{spp}, got {actual_in}"
            )));
        }
        Ok(Self::from_decoded_plane(
            plane,
            display_min,
            display_max,
            invert,
            tint_rgb,
            high_bit_depth_16,
        ))
    }

    /// Map a raw `ImagePlane` linearly into an 8-bit or 16-bit lossless RGB panel buffer
    /// using `[display_min, display_max]`, optional invert (for Western blots), and `[r, g, b]` tint.
    /// Properly handles single-channel grayscale (`samples_per_pixel == 1`), Gray+Alpha (`2`),
    /// and interleaved RGB/RGBA (`>= 3`) planes without inflating pixel count, while guarding
    /// `checked_mul` overflow, `NaN`/`Inf` inputs, and truncated plane buffers.
    pub fn from_decoded_plane(
        plane: &ImagePlane,
        display_min: f64,
        display_max: f64,
        invert: bool,
        tint_rgb: [f64; 3],
        high_bit_depth_16: bool,
    ) -> Self {
        let w = plane.width;
        let h = plane.height;
        let spp = plane.samples_per_pixel.max(1) as usize;
        let Some(pixel_count) = (w as usize).checked_mul(h as usize) else {
            return if high_bit_depth_16 {
                Self::Rgb16 {
                    width: 0,
                    height: 0,
                    data: Vec::new(),
                }
            } else {
                Self::Rgb8 {
                    width: 0,
                    height: 0,
                    data: Vec::new(),
                }
            };
        };
        let Some(out_cap) = pixel_count.checked_mul(3) else {
            return if high_bit_depth_16 {
                Self::Rgb16 {
                    width: 0,
                    height: 0,
                    data: Vec::new(),
                }
            } else {
                Self::Rgb8 {
                    width: 0,
                    height: 0,
                    data: Vec::new(),
                }
            };
        };

        let bounds_valid = display_min.is_finite()
            && display_max.is_finite()
            && (display_max - display_min).is_finite();
        let clean_tint = |c: f64| -> f64 {
            if c.is_finite() {
                c.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };
        let tr = clean_tint(tint_rgb[0]);
        let tg = clean_tint(tint_rgb[1]);
        let tb = clean_tint(tint_rgb[2]);
        let map_sample = |v: f64| -> f64 {
            if !bounds_valid || !v.is_finite() {
                return 0.0;
            }
            let t = map_linear_lut(v, display_min, display_max, 1.0, invert);
            if t.is_finite() {
                t.clamp(0.0, 1.0)
            } else {
                0.0
            }
        };

        let vals: Vec<f64> = match &plane.pixels {
            PixelBuffer::U8(v) => v
                .iter()
                .take(pixel_count.saturating_mul(spp))
                .map(|&x| x as f64)
                .collect(),
            PixelBuffer::U16(v) => v
                .iter()
                .take(pixel_count.saturating_mul(spp))
                .map(|&x| x as f64)
                .collect(),
            PixelBuffer::I16(v) => v
                .iter()
                .take(pixel_count.saturating_mul(spp))
                .map(|&x| x as f64)
                .collect(),
            PixelBuffer::F32(v) => v
                .iter()
                .take(pixel_count.saturating_mul(spp))
                .map(|&x| if x.is_finite() { x as f64 } else { f64::NAN })
                .collect(),
        };

        if high_bit_depth_16 {
            let mut out = Vec::with_capacity(out_cap);
            if spp >= 3 {
                for px in vals.chunks_exact(spp).take(pixel_count) {
                    let r = map_sample(px[0]);
                    let g = map_sample(px[1]);
                    let b = map_sample(px[2]);
                    out.push(((r * tr) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((g * tg) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((b * tb) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                }
            } else if spp == 2 {
                for px in vals.chunks_exact(2).take(pixel_count) {
                    let t = map_sample(px[0]);
                    out.push(((t * tr) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((t * tg) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((t * tb) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                }
            } else {
                for &v in vals.iter().take(pixel_count) {
                    let t = map_sample(v);
                    out.push(((t * tr) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((t * tg) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                    out.push(((t * tb) * 65535.0).round().clamp(0.0, 65535.0) as u16);
                }
            }
            if out.len() < out_cap {
                out.resize(out_cap, 0u16);
            }
            Self::Rgb16 {
                width: w,
                height: h,
                data: out,
            }
        } else {
            let mut out = Vec::with_capacity(out_cap);
            if spp >= 3 {
                for px in vals.chunks_exact(spp).take(pixel_count) {
                    let r = map_sample(px[0]);
                    let g = map_sample(px[1]);
                    let b = map_sample(px[2]);
                    out.push(((r * tr) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((g * tg) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((b * tb) * 255.0).round().clamp(0.0, 255.0) as u8);
                }
            } else if spp == 2 {
                for px in vals.chunks_exact(2).take(pixel_count) {
                    let t = map_sample(px[0]);
                    out.push(((t * tr) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((t * tg) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((t * tb) * 255.0).round().clamp(0.0, 255.0) as u8);
                }
            } else {
                for &v in vals.iter().take(pixel_count) {
                    let t = map_sample(v);
                    out.push(((t * tr) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((t * tg) * 255.0).round().clamp(0.0, 255.0) as u8);
                    out.push(((t * tb) * 255.0).round().clamp(0.0, 255.0) as u8);
                }
            }
            if out.len() < out_cap {
                out.resize(out_cap, 0u8);
            }
            Self::Rgb8 {
                width: w,
                height: h,
                data: out,
            }
        }
    }

    /// Validated sub-region crop that rejects malformed backing buffers and out-of-bounds
    /// `SourceCropPx` coordinates rather than silently smearing a 1-pixel edge.
    pub(crate) fn crop_checked(&self, rect: SourceCropPx, panel_id: &str) -> ExportResult<Self> {
        self.validate()?;
        let (w, h) = self.dimensions();
        let wf = f64::from(w);
        let hf = f64::from(h);
        if !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.width.is_finite()
            || !rect.height.is_finite()
            || rect.x < -1e-6
            || rect.y < -1e-6
            || rect.width <= 0.0
            || rect.height <= 0.0
            || rect.x >= wf
            || rect.y >= hf
            || rect.x + rect.width > wf + 0.5
            || rect.y + rect.height > hf + 0.5
        {
            return Err(ExportError::InvalidScene(format!(
                "panel '{}' sourceCropPx (x={}, y={}, width={}, height={}) is out of bounds for {}x{} source raster",
                panel_id, rect.x, rect.y, rect.width, rect.height, w, h
            )));
        }
        let x0_f = rect.x.max(0.0).floor();
        let y0_f = rect.y.max(0.0).floor();
        if x0_f >= wf || y0_f >= hf {
            return Err(ExportError::InvalidScene(format!(
                "panel '{}' sourceCropPx origin ({}, {}) falls outside {}x{} source raster",
                panel_id, rect.x, rect.y, w, h
            )));
        }
        let x0 = x0_f as u32;
        let y0 = y0_f as u32;
        let cw_f = rect.width.round().max(1.0);
        let ch_f = rect.height.round().max(1.0);
        if cw_f > f64::from(w - x0) || ch_f > f64::from(h - y0) {
            return Err(ExportError::InvalidScene(format!(
                "panel '{}' rounded sourceCropPx ({x0}+{}, {y0}+{}) exceeds {}x{} source raster",
                panel_id, cw_f, ch_f, w, h
            )));
        }
        Ok(self.crop(rect))
    }

    /// Crop a sub-region `[x, y, width, height]` cleanly (clamped to image bounds).
    pub fn crop(&self, rect: SourceCropPx) -> Self {
        if self.validate().is_err() {
            return self.clone();
        }
        let (w, h) = self.dimensions();
        if w == 0
            || h == 0
            || !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.width.is_finite()
            || !rect.height.is_finite()
            || rect.x < 0.0
            || rect.y < 0.0
            || rect.width <= 0.0
            || rect.height <= 0.0
        {
            return self.clone();
        }
        let x0 = (rect.x.floor().max(0.0) as u32).min(w - 1);
        let y0 = (rect.y.floor().max(0.0) as u32).min(h - 1);
        let cw = (rect.width.round().max(1.0) as u32).min(w - x0);
        let ch = (rect.height.round().max(1.0) as u32).min(h - y0);
        if x0 == 0 && y0 == 0 && cw == w && ch == h {
            return self.clone();
        }
        let w_u = w as usize;
        let x0_u = x0 as usize;
        let y0_u = y0 as usize;
        let cw_u = cw as usize;
        let ch_u = ch as usize;
        match self {
            Self::Rgb8 { data, .. } => {
                let Some(cap) = cw_u.checked_mul(ch_u).and_then(|v| v.checked_mul(3)) else {
                    return self.clone();
                };
                let Some(row_len) = cw_u.checked_mul(3) else {
                    return self.clone();
                };
                let mut out = Vec::with_capacity(cap);
                for y in y0_u..(y0_u + ch_u) {
                    let Some(start) = y
                        .checked_mul(w_u)
                        .and_then(|r| r.checked_add(x0_u))
                        .and_then(|p| p.checked_mul(3))
                    else {
                        return self.clone();
                    };
                    let Some(end) = start.checked_add(row_len) else {
                        return self.clone();
                    };
                    if end > data.len() {
                        return self.clone();
                    }
                    out.extend_from_slice(&data[start..end]);
                }
                Self::Rgb8 {
                    width: cw,
                    height: ch,
                    data: out,
                }
            }
            Self::Rgb16 { data, .. } => {
                let Some(cap) = cw_u.checked_mul(ch_u).and_then(|v| v.checked_mul(3)) else {
                    return self.clone();
                };
                let Some(row_len) = cw_u.checked_mul(3) else {
                    return self.clone();
                };
                let mut out = Vec::with_capacity(cap);
                for y in y0_u..(y0_u + ch_u) {
                    let Some(start) = y
                        .checked_mul(w_u)
                        .and_then(|r| r.checked_add(x0_u))
                        .and_then(|p| p.checked_mul(3))
                    else {
                        return self.clone();
                    };
                    let Some(end) = start.checked_add(row_len) else {
                        return self.clone();
                    };
                    if end > data.len() {
                        return self.clone();
                    }
                    out.extend_from_slice(&data[start..end]);
                }
                Self::Rgb16 {
                    width: cw,
                    height: ch,
                    data: out,
                }
            }
            Self::Gray8 { data, .. } => {
                let Some(cap) = cw_u.checked_mul(ch_u) else {
                    return self.clone();
                };
                let mut out = Vec::with_capacity(cap);
                for y in y0_u..(y0_u + ch_u) {
                    let Some(start) = y.checked_mul(w_u).and_then(|r| r.checked_add(x0_u)) else {
                        return self.clone();
                    };
                    let Some(end) = start.checked_add(cw_u) else {
                        return self.clone();
                    };
                    if end > data.len() {
                        return self.clone();
                    }
                    out.extend_from_slice(&data[start..end]);
                }
                Self::Gray8 {
                    width: cw,
                    height: ch,
                    data: out,
                }
            }
            Self::Gray16 { data, .. } => {
                let Some(cap) = cw_u.checked_mul(ch_u) else {
                    return self.clone();
                };
                let mut out = Vec::with_capacity(cap);
                for y in y0_u..(y0_u + ch_u) {
                    let Some(start) = y.checked_mul(w_u).and_then(|r| r.checked_add(x0_u)) else {
                        return self.clone();
                    };
                    let Some(end) = start.checked_add(cw_u) else {
                        return self.clone();
                    };
                    if end > data.len() {
                        return self.clone();
                    }
                    out.extend_from_slice(&data[start..end]);
                }
                Self::Gray16 {
                    width: cw,
                    height: ch,
                    data: out,
                }
            }
        }
    }

    /// Encode this buffer as a strictly lossless PNG byte stream (8-bit or 16-bit big-endian PNG).
    pub fn to_lossless_png(&self) -> ExportResult<Vec<u8>> {
        let (w, h) = self.dimensions();
        if w == 0 || h == 0 {
            return Err(ExportError::PngError(
                "cannot encode 0x0 raster buffer".into(),
            ));
        }
        self.validate()
            .map_err(|e| ExportError::PngError(e.to_string()))?;
        let mut buf = Vec::new();
        let mut enc = png::Encoder::new(&mut buf, w, h);
        match self {
            Self::Rgb8 { data, .. } => {
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Eight);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
                writer
                    .write_image_data(data)
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
            }
            Self::Gray8 { data, .. } => {
                enc.set_color(png::ColorType::Grayscale);
                enc.set_depth(png::BitDepth::Eight);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
                writer
                    .write_image_data(data)
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
            }
            Self::Rgb16 { data, .. } => {
                enc.set_color(png::ColorType::Rgb);
                enc.set_depth(png::BitDepth::Sixteen);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
                let byte_cap = data
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| ExportError::PngError("16-bit PNG byte size overflow".into()))?;
                let mut be = Vec::with_capacity(byte_cap);
                for &v in data {
                    be.extend_from_slice(&v.to_be_bytes());
                }
                writer
                    .write_image_data(&be)
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
            }
            Self::Gray16 { data, .. } => {
                enc.set_color(png::ColorType::Grayscale);
                enc.set_depth(png::BitDepth::Sixteen);
                let mut writer = enc
                    .write_header()
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
                let byte_cap = data
                    .len()
                    .checked_mul(2)
                    .ok_or_else(|| ExportError::PngError("16-bit PNG byte size overflow".into()))?;
                let mut be = Vec::with_capacity(byte_cap);
                for &v in data {
                    be.extend_from_slice(&v.to_be_bytes());
                }
                writer
                    .write_image_data(&be)
                    .map_err(|e| ExportError::PngError(e.to_string()))?;
            }
        }
        Ok(buf)
    }

    /// Validated conversion to flat opaque 16-bit RGB (`width * height * 3` `u16`).
    pub(crate) fn to_rgb16_checked(&self) -> ExportResult<(u32, u32, Vec<u16>)> {
        self.validate()?;
        let (w, h) = self.dimensions();
        let rgb_len = (w as usize)
            .checked_mul(h as usize)
            .and_then(|px| px.checked_mul(3))
            .ok_or_else(|| {
                ExportError::InvalidScene(format!("16-bit RGB size {w}x{h}x3 overflows usize"))
            })?;
        match self {
            Self::Rgb16 { data, .. } => Ok((w, h, data.clone())),
            Self::Rgb8 { data, .. } => {
                let out = data.iter().map(|&b| (b as u16) * 257).collect();
                Ok((w, h, out))
            }
            Self::Gray8 { data, .. } => {
                let mut out = Vec::with_capacity(rgb_len);
                for &b in data {
                    let v = (b as u16) * 257;
                    out.push(v);
                    out.push(v);
                    out.push(v);
                }
                Ok((w, h, out))
            }
            Self::Gray16 { data, .. } => {
                let mut out = Vec::with_capacity(rgb_len);
                for &v in data {
                    out.push(v);
                    out.push(v);
                    out.push(v);
                }
                Ok((w, h, out))
            }
        }
    }

    /// Convert any buffer to flat opaque 16-bit RGB (`width * height * 3` `u16`).
    /// Returns `(0, 0, Vec::new())` if the buffer fails `validate()`.
    pub fn to_rgb16(&self) -> (u32, u32, Vec<u16>) {
        self.to_rgb16_checked().unwrap_or((0, 0, Vec::new()))
    }
}

/// Collection of raster image buffers referenced by `panelId` or `sourceAssetId`.
#[derive(Debug, Clone, Default)]
pub struct ExportAssets {
    pub rasters: BTreeMap<String, PanelRasterBuffer>,
}

impl ExportAssets {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: impl Into<String>, buffer: PanelRasterBuffer) {
        self.rasters.insert(key.into(), buffer);
    }

    /// Resolve the raster for a panel (checking `panel_id` first, then `source_asset_id`),
    /// automatically applying `source_crop_px` if specified.
    pub fn resolve_for_panel(&self, panel: &FigurePanel) -> Option<PanelRasterBuffer> {
        let raw = self.rasters.get(&panel.panel_id).or_else(|| {
            panel
                .source_asset_id
                .as_deref()
                .and_then(|id| self.rasters.get(id))
        })?;
        Some(match panel.source_crop_px {
            Some(crop) => raw.crop(crop),
            None => raw.clone(),
        })
    }

    /// Resolve and strictly validate the raster for a panel, rejecting truncated/malformed
    /// `PanelRasterBuffer` slices and out-of-bounds `sourceCropPx` regions with `ExportError`.
    pub(crate) fn resolve_for_panel_checked(
        &self,
        panel: &FigurePanel,
    ) -> ExportResult<Option<PanelRasterBuffer>> {
        let Some(raw) = self.rasters.get(&panel.panel_id).or_else(|| {
            panel
                .source_asset_id
                .as_deref()
                .and_then(|id| self.rasters.get(id))
        }) else {
            return Ok(None);
        };
        raw.validate()?;
        match panel.source_crop_px {
            Some(crop) => raw.crop_checked(crop, &panel.panel_id).map(Some),
            None => Ok(Some(raw.clone())),
        }
    }
}

/// Configuration knobs for SVG, PDF, and PLOS-PACE LZW TIFF publication export.
#[derive(Debug, Clone, Default)]
pub struct ExportOptions {
    /// Optional TrueType/OpenType regular font bytes (falls back to bundled permissive DejaVu Sans subset).
    pub regular_font_bytes: Option<Vec<u8>>,
    /// Optional TrueType/OpenType bold font bytes (falls back to bundled permissive DejaVu Sans Bold subset).
    pub bold_font_bytes: Option<Vec<u8>>,
    /// Optional DPI override (otherwise `scene.target_dpi` is used).
    pub dpi_override: Option<u32>,
    /// Export 16-bit RGB LZW TIFF (default `false` = 8-bit RGB LZW TIFF for PLOS PACE compatibility).
    pub bit_depth_16: bool,
    /// Enforce strict journal DPI/dimension preflight checks before export.
    pub enforce_journal_preflight: bool,
}

/// Format a strictly positive physical metric number (scale bar length or molecular-weight tick)
/// without ever underflowing to `"0"`/`""` or saturating `as i64` on huge magnitudes.
pub(crate) fn format_positive_metric_number(val: f64) -> String {
    if !val.is_finite() || val <= 0.0 {
        return "0".into();
    }
    const MAX_EXACT_INT: f64 = 1_000_000_000_000.0; // 10^12 (well inside 2^53 and i64::MAX)
    if (1.0..=MAX_EXACT_INT).contains(&val) && (val - val.round()).abs() < 1e-6 {
        return format!("{}", val.round() as i64);
    }
    if (1e-3..MAX_EXACT_INT).contains(&val) {
        let s = format!("{val:.4}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if !trimmed.is_empty() && trimmed != "0" && trimmed != "-0" {
            return trimmed.to_string();
        }
    }
    // Clean scientific notation (`< 1e-3` or `>= 1e12`) so non-zero bars NEVER print "0" or saturate i64
    let mut exp = val.log10().floor() as i32;
    let mut mant = val / 10_f64.powi(exp);
    if mant >= 9.999_95 {
        mant = 1.0;
        exp += 1;
    }
    let mant_s = if (mant - mant.round()).abs() < 1e-5 {
        format!("{}", mant.round() as i64)
    } else {
        let s = format!("{mant:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    };
    format!("{mant_s}e{exp}")
}

/// Format a calibrated `kDa` / `bp` tick label without `as i64` overflow saturation.
pub(crate) fn format_kda_tick_label(tick: &KdaTickSpec) -> String {
    format!(
        "{} {}",
        format_positive_metric_number(tick.value),
        tick.unit.as_str()
    )
}

/// Calibrated vector scale-bar layout and verified display label returned by `compute_scale_bar_layout`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct ScaleBarLayout {
    pub bar_x_mm: f64,
    pub bar_y_mm: f64,
    pub bar_w_mm: f64,
    pub bar_h_mm: f64,
    pub label_x_mm: f64,
    pub label_y_mm: f64,
    pub display_length: f64,
    pub display_unit: ScaleBarUnit,
}

impl ScaleBarLayout {
    pub(crate) fn format_label(&self) -> String {
        format!(
            "{} {}",
            format_positive_metric_number(self.display_length),
            self.display_unit.display_suffix()
        )
    }
}

fn normalize_um_to_display_unit(length_um: f64) -> (f64, ScaleBarUnit) {
    if length_um < 1.0 {
        (length_um * 1e3, ScaleBarUnit::Nm)
    } else if length_um >= 1000.0 {
        (length_um * 1e-3, ScaleBarUnit::Mm)
    } else {
        (length_um, ScaleBarUnit::Um)
    }
}

/// Compute strictly calibrated scale-bar geometry inside a panel rectangle.
///
/// Guarantees:
/// - **Refuses (`PreflightError`)** whenever `sb.physical_size_um_per_px` or FOV pixel dimensions
///   (resolved raster dimensions, or `source_crop_px` for a vector-only layout) are absent.
/// - **Refuses (`PreflightError`)** whenever the panel stretches the source pixel aspect ratio
///   anisotropically (`> 5%` X vs Y magnification mismatch), which would falsify a scalar scale bar.
/// - **Never emits `"0 mm"` / `"0 nm"`** on non-zero-width bars and **never silently clamps `bar_w`
///   independently of `display_length`**.
pub(crate) fn compute_scale_bar_layout(
    panel: &FigurePanel,
    sb: &ScaleBarSpec,
    raster_dims_px: Option<(u32, u32)>,
) -> ExportResult<ScaleBarLayout> {
    let b = panel.bounds_mm;
    let bar_um = match sb.unit {
        ScaleBarUnit::Nm => sb.physical_length * 1e-3,
        ScaleBarUnit::Um => sb.physical_length,
        ScaleBarUnit::Mm => sb.physical_length * 1e3,
    };
    // The exported crop may have been rounded to whole pixels.
    let fov_dims_px = raster_dims_px
        .map(|(w, h)| (f64::from(w), f64::from(h)))
        .or_else(|| panel.source_crop_px.map(|crop| (crop.width, crop.height)))
        .filter(|&(w, h)| w.is_finite() && h.is_finite() && w > 0.0 && h > 0.0);

    let um_per_px = sb
        .physical_size_um_per_px
        .filter(|&v| v.is_finite() && v > 0.0)
        .ok_or_else(|| {
            ExportError::PreflightError(format!(
                "Panel '{}' specifies a scale bar without verified physicalSizeUmPerPx calibration (uncalibrated scale bar fabrication is refused)",
                panel.panel_id
            ))
        })?;
    let (w_px, h_px) = fov_dims_px.ok_or_else(|| {
        ExportError::PreflightError(format!(
            "Panel '{}' specifies a scale bar without verified FOV pixel dimensions (sourceCropPx or attached raster required; uncalibrated scale bar fabrication is refused)",
            panel.panel_id
        ))
    })?;
    if !bar_um.is_finite() || bar_um <= 0.0 {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' has non-positive or non-finite scale bar physical length",
            panel.panel_id
        )));
    }

    // Guard against anisotropic aspect stretching (> 5% X/Y scale distortion falsifies a 1D scale bar)
    let ar_mm = b.width_mm / b.height_mm;
    let ar_px = w_px / h_px;
    if !ar_mm.is_finite() || !ar_px.is_finite() || ar_mm <= 0.0 || ar_px <= 0.0 {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' has non-finite aspect ratio",
            panel.panel_id
        )));
    }
    let stretch_ratio = (ar_mm / ar_px).max(ar_px / ar_mm);
    if stretch_ratio > 1.05 {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' stretches source aspect ratio ({w_px:.1}x{h_px:.1} px) anisotropically into {:.2}x{:.2} mm ({:.1}% X/Y scale mismatch > 5.0%); scalar scale bar is refused",
            panel.panel_id,
            b.width_mm,
            b.height_mm,
            (stretch_ratio - 1.0) * 100.0
        )));
    }

    let fov_um = w_px * um_per_px;
    if !fov_um.is_finite() || fov_um <= 0.0 {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' has invalid physical FOV ({fov_um} um)",
            panel.panel_id
        )));
    }

    let max_w = b.width_mm * 0.90;
    let min_w = 0.5_f64;
    if !max_w.is_finite() || max_w < min_w {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' width ({:.3} mm) is too narrow to render a calibrated scale bar (>= {:.1} mm)",
            panel.panel_id, b.width_mm, min_w
        )));
    }

    let raw_w = b.width_mm * (bar_um / fov_um);
    let (bar_w, display_length, display_unit) = if raw_w >= min_w && raw_w <= max_w {
        // Normalize sub-0.01 or huge >=1e6 lengths into natural scientific sub-units (e.g. 0.0002 mm -> 200 nm)
        let (disp_len, disp_unit) = if !(0.01..1_000_000.0).contains(&sb.physical_length) {
            normalize_um_to_display_unit(bar_um)
        } else {
            (sb.physical_length, sb.unit)
        };
        (raw_w, disp_len, disp_unit)
    } else {
        // Auto-select a clean 1 / 2 / 5 × 10^k calibrated length whose exact width fits in [min_w, max_w]
        let min_um = fov_um * (min_w / b.width_mm);
        let max_um = fov_um * (max_w / b.width_mm);
        let target_um = bar_um.clamp(min_um, max_um);
        let min_exp = (min_um.log10().floor() as i32) - 1;
        let max_exp = (max_um.log10().ceil() as i32) + 1;

        let mut best: Option<(f64, i32, f64, f64)> = None; // (log_diff, exp, mult, cand_w_mm)
        for exp in min_exp..=max_exp {
            let base = 10_f64.powi(exp);
            for mult in [1.0_f64, 2.0_f64, 5.0_f64] {
                let cand_um = mult * base;
                if !cand_um.is_finite() || cand_um <= 0.0 {
                    continue;
                }
                let cand_w = b.width_mm * (cand_um / fov_um);
                if cand_w < min_w || cand_w > max_w {
                    continue;
                }
                let diff = (cand_um / target_um).log10().abs();
                if best.is_none_or(|(b_diff, _, _, _)| diff < b_diff) {
                    best = Some((diff, exp, mult, cand_w));
                }
            }
        }
        let (_, chosen_exp, chosen_mult, chosen_w) = best.ok_or_else(|| {
            ExportError::PreflightError(format!(
                "Panel '{}' FOV ({fov_um:.4} um across {:.2} mm) has no representable calibrated 1/2/5 scale bar in [{min_w:.2}, {max_w:.2}] mm",
                panel.panel_id, b.width_mm
            ))
        })?;
        let (disp_len, disp_unit) = if chosen_exp < 0 {
            (chosen_mult * 10_f64.powi(chosen_exp + 3), ScaleBarUnit::Nm)
        } else if chosen_exp >= 3 {
            (chosen_mult * 10_f64.powi(chosen_exp - 3), ScaleBarUnit::Mm)
        } else {
            (chosen_mult * 10_f64.powi(chosen_exp), ScaleBarUnit::Um)
        };
        (chosen_w, disp_len, disp_unit)
    };

    let max_h = (b.height_mm * 0.35).clamp(0.05, 3.0);
    let min_h = 0.3_f64.min(max_h);
    let bar_h = if sb.bar_height_mm.is_finite() {
        sb.bar_height_mm.clamp(min_h, max_h)
    } else {
        0.8_f64.clamp(min_h, max_h)
    };
    let pad = 2.0_f64.min(b.width_mm * 0.08).min(b.height_mm * 0.1);
    let (bx, by) = match sb.position {
        ScaleBarPosition::BottomRight => (
            b.x_mm + b.width_mm - pad - bar_w,
            b.y_mm + b.height_mm - pad - bar_h,
        ),
        ScaleBarPosition::BottomLeft => (b.x_mm + pad, b.y_mm + b.height_mm - pad - bar_h),
        ScaleBarPosition::TopRight => (b.x_mm + b.width_mm - pad - bar_w, b.y_mm + pad + 3.0),
        ScaleBarPosition::TopLeft => (b.x_mm + pad, b.y_mm + pad + 3.0),
        ScaleBarPosition::ExternalBelow => {
            (b.x_mm + b.width_mm - bar_w, b.y_mm + b.height_mm + 1.2)
        }
    };
    let font_pt = if sb.font_pt.is_finite() && sb.font_pt > 0.0 {
        sb.font_pt
    } else {
        7.0
    };
    let label_x = bx + bar_w * 0.5;
    let label_y = match sb.position {
        ScaleBarPosition::ExternalBelow => by + bar_h + pt_to_mm(font_pt) + 0.6,
        _ => by - 0.8,
    };
    Ok(ScaleBarLayout {
        bar_x_mm: bx,
        bar_y_mm: by,
        bar_w_mm: bar_w,
        bar_h_mm: bar_h,
        label_x_mm: label_x,
        label_y_mm: label_y,
        display_length,
        display_unit,
    })
}

/// Maximum allowable metrology drift (mm) between an inset panel's rendered scale bar and the
/// exact physical magnification implied by its parent panel and `crop_rect_px`.
pub const MAX_INSET_METROLOGY_ERROR_MM: f64 = 0.02;

fn scale_length_to_um(length: f64, unit: ScaleBarUnit) -> f64 {
    match unit {
        ScaleBarUnit::Nm => length * 1e-3,
        ScaleBarUnit::Um => length,
        ScaleBarUnit::Mm => length * 1e3,
    }
}

fn compute_inset_connector_segments(roi: RectMm, inset: RectMm) -> [(f64, f64, f64, f64); 2] {
    let roi_r = roi.x_mm + roi.width_mm;
    let roi_b = roi.y_mm + roi.height_mm;
    let ins_r = inset.x_mm + inset.width_mm;
    let ins_b = inset.y_mm + inset.height_mm;

    if inset.x_mm >= roi_r {
        // Inset is to the right of the parent ROI box
        [
            (roi_r, roi.y_mm, inset.x_mm, inset.y_mm),
            (roi_r, roi_b, inset.x_mm, ins_b),
        ]
    } else if ins_r <= roi.x_mm {
        // Inset is to the left of the parent ROI box
        [
            (roi.x_mm, roi.y_mm, ins_r, inset.y_mm),
            (roi.x_mm, roi_b, ins_r, ins_b),
        ]
    } else if inset.y_mm >= roi_b {
        // Inset is below the parent ROI box
        [
            (roi.x_mm, roi_b, inset.x_mm, inset.y_mm),
            (roi_r, roi_b, ins_r, inset.y_mm),
        ]
    } else if ins_b <= roi.y_mm {
        // Inset is above the parent ROI box
        [
            (roi.x_mm, roi.y_mm, inset.x_mm, ins_b),
            (roi_r, roi.y_mm, ins_r, ins_b),
        ]
    } else {
        // Fallback when panels overlap or are diagonally adjacent: choose facing edges by dominant axis
        let dx = (inset.x_mm + inset.width_mm * 0.5) - (roi.x_mm + roi.width_mm * 0.5);
        let dy = (inset.y_mm + inset.height_mm * 0.5) - (roi.y_mm + roi.height_mm * 0.5);
        if dx.abs() >= dy.abs() {
            if dx >= 0.0 {
                [
                    (roi_r, roi.y_mm, inset.x_mm, inset.y_mm),
                    (roi_r, roi_b, inset.x_mm, ins_b),
                ]
            } else {
                [
                    (roi.x_mm, roi.y_mm, ins_r, inset.y_mm),
                    (roi.x_mm, roi_b, ins_r, ins_b),
                ]
            }
        } else if dy >= 0.0 {
            [
                (roi.x_mm, roi_b, inset.x_mm, inset.y_mm),
                (roi_r, roi_b, ins_r, inset.y_mm),
            ]
        } else {
            [
                (roi.x_mm, roi.y_mm, inset.x_mm, ins_b),
                (roi_r, roi.y_mm, ins_r, ins_b),
            ]
        }
    }
}

/// Validate all `scene.inset_callouts` against parent source raster dimensions and exact zoom-ratio
/// scale-bar metrology (`<= 0.02 mm`), returning resolved physical millimeter geometry for SVG, PDF,
/// and TIFF exporters.
pub fn resolve_inset_callouts(
    scene: &FigureSceneIR,
    assets: &ExportAssets,
) -> ExportResult<Vec<InsetCalloutLayout>> {
    if scene.inset_callouts.is_empty() {
        return Ok(Vec::new());
    }
    let panel_map: BTreeMap<&str, &FigurePanel> = scene
        .panels
        .iter()
        .map(|p| (p.panel_id.as_str(), p))
        .collect();

    let mut out = Vec::with_capacity(scene.inset_callouts.len());
    for callout in &scene.inset_callouts {
        let parent = panel_map
            .get(callout.parent_panel_id.as_str())
            .ok_or_else(|| {
                ExportError::InvalidScene(format!(
                    "insetCallout references unknown parentPanelId '{}'",
                    callout.parent_panel_id
                ))
            })?;
        let inset = panel_map
            .get(callout.inset_panel_id.as_str())
            .ok_or_else(|| {
                ExportError::InvalidScene(format!(
                    "insetCallout references unknown insetPanelId '{}'",
                    callout.inset_panel_id
                ))
            })?;

        let raw_parent_raster = assets.rasters.get(&parent.panel_id).or_else(|| {
            parent
                .source_asset_id
                .as_deref()
                .and_then(|id| assets.rasters.get(id))
        });

        let (origin_x, origin_y, fov_w, fov_h, parent_raster_dims) = if let Some(raw) =
            raw_parent_raster
        {
            raw.validate()?;
            let (rw, rh) = raw.dimensions();
            let rwf = f64::from(rw);
            let rhf = f64::from(rh);
            if let Some(pc) = parent.source_crop_px {
                if pc.x < -1e-6
                    || pc.y < -1e-6
                    || pc.x + pc.width > rwf + 1e-6
                    || pc.y + pc.height > rhf + 1e-6
                {
                    return Err(ExportError::InvalidScene(format!(
                        "parent panel '{}' sourceCropPx exceeds {}x{} source raster",
                        parent.panel_id, rw, rh
                    )));
                }
                let cropped = assets.resolve_for_panel_checked(parent)?;
                (
                    pc.x,
                    pc.y,
                    pc.width,
                    pc.height,
                    cropped.as_ref().map(|r| r.dimensions()),
                )
            } else {
                (0.0, 0.0, rwf, rhf, Some((rw, rh)))
            }
        } else if let Some(pc) = parent.source_crop_px {
            (pc.x, pc.y, pc.width, pc.height, None)
        } else {
            return Err(ExportError::InvalidScene(format!(
                    "insetCallout '{}->{}' requires parent source raster or parent sourceCropPx to verify crop bounds",
                    callout.parent_panel_id, callout.inset_panel_id
                )));
        };

        let crop = callout.crop_rect_px;
        if crop.x + 1e-6 < origin_x
            || crop.y + 1e-6 < origin_y
            || crop.x + crop.width > origin_x + fov_w + 1e-6
            || crop.y + crop.height > origin_y + fov_h + 1e-6
        {
            return Err(ExportError::InvalidScene(format!(
                "insetCallout '{}->{}' cropRectPx ({}, {}, {}, {}) falls outside parent source bounds ({origin_x}, {origin_y}, {fov_w}, {fov_h})",
                callout.parent_panel_id,
                callout.inset_panel_id,
                crop.x,
                crop.y,
                crop.width,
                crop.height
            )));
        }

        let pb = parent.bounds_mm;
        let ib = inset.bounds_mm;
        let roi_bounds_mm = RectMm {
            x_mm: pb.x_mm + ((crop.x - origin_x) / fov_w) * pb.width_mm,
            y_mm: pb.y_mm + ((crop.y - origin_y) / fov_h) * pb.height_mm,
            width_mm: (crop.width / fov_w) * pb.width_mm,
            height_mm: (crop.height / fov_h) * pb.height_mm,
        };

        let zoom_ratio_x = (ib.width_mm / crop.width) / (pb.width_mm / fov_w);
        let zoom_ratio_y = (ib.height_mm / crop.height) / (pb.height_mm / fov_h);

        // Verify inset scale-bar calibration reflects the exact inset zoom ratio (<= 0.02 mm metrology)
        if let Some(inset_sb) = &inset.scale_bar {
            let inset_raster = assets.resolve_for_panel_checked(inset)?;
            let inset_dims = inset_raster.as_ref().map(|r| r.dimensions());
            let inset_sb_layout = compute_scale_bar_layout(inset, inset_sb, inset_dims)?;
            let inset_um_per_px = inset_sb.physical_size_um_per_px.ok_or_else(|| {
                ExportError::PreflightError(format!(
                    "inset panel '{}' scale bar lacks physicalSizeUmPerPx calibration",
                    inset.panel_id
                ))
            })?;
            let inset_disp_um =
                scale_length_to_um(inset_sb_layout.display_length, inset_sb_layout.display_unit);
            let expected_inset_w_mm =
                ib.width_mm * (inset_disp_um / (crop.width * inset_um_per_px));
            let err_crop_mm = (inset_sb_layout.bar_w_mm - expected_inset_w_mm).abs();
            if err_crop_mm > MAX_INSET_METROLOGY_ERROR_MM {
                return Err(ExportError::PreflightError(format!(
                    "inset panel '{}' scale bar width ({:.4} mm) disagrees with cropRectPx zoom metrology ({:.4} mm, error {:.4} mm > {:.2} mm)",
                    inset.panel_id,
                    inset_sb_layout.bar_w_mm,
                    expected_inset_w_mm,
                    err_crop_mm,
                    MAX_INSET_METROLOGY_ERROR_MM
                )));
            }

            if let Some(parent_sb) = &parent.scale_bar {
                let parent_sb_layout =
                    compute_scale_bar_layout(parent, parent_sb, parent_raster_dims)?;
                let parent_um_per_px = parent_sb.physical_size_um_per_px.ok_or_else(|| {
                    ExportError::PreflightError(format!(
                        "parent panel '{}' scale bar lacks physicalSizeUmPerPx calibration",
                        parent.panel_id
                    ))
                })?;
                let pitch_rel_err =
                    (inset_um_per_px - parent_um_per_px).abs() / parent_um_per_px.max(1e-12);
                if pitch_rel_err > 1e-4 {
                    return Err(ExportError::PreflightError(format!(
                        "inset panel '{}' physicalSizeUmPerPx ({inset_um_per_px}) does not match parent panel '{}' ({parent_um_per_px})",
                        inset.panel_id, parent.panel_id
                    )));
                }
                let parent_disp_um = scale_length_to_um(
                    parent_sb_layout.display_length,
                    parent_sb_layout.display_unit,
                );
                let expected_from_zoom_mm =
                    parent_sb_layout.bar_w_mm * (inset_disp_um / parent_disp_um) * zoom_ratio_x;
                let zoom_err_mm = (inset_sb_layout.bar_w_mm - expected_from_zoom_mm).abs();
                if zoom_err_mm > MAX_INSET_METROLOGY_ERROR_MM {
                    return Err(ExportError::PreflightError(format!(
                        "inset panel '{}' scale bar width ({:.4} mm) violates exact parent zoom ratio {:.4}x (expected {:.4} mm, error {:.4} mm > {:.2} mm)",
                        inset.panel_id,
                        inset_sb_layout.bar_w_mm,
                        zoom_ratio_x,
                        expected_from_zoom_mm,
                        zoom_err_mm,
                        MAX_INSET_METROLOGY_ERROR_MM
                    )));
                }
            }
        }

        let connector_lines = if callout.connector_lines {
            Some(compute_inset_connector_segments(roi_bounds_mm, ib))
        } else {
            None
        };

        out.push(InsetCalloutLayout {
            parent_panel_id: callout.parent_panel_id.clone(),
            inset_panel_id: callout.inset_panel_id.clone(),
            roi_bounds_mm,
            inset_bounds_mm: ib,
            border_color_hex: callout.border_color_hex.clone(),
            stroke_width_pt: callout.stroke_width_pt,
            connector_lines,
            label: callout.label.clone(),
            zoom_ratio_x,
            zoom_ratio_y,
        });
    }

    Ok(out)
}

/// Return deterministic bundled permissive TrueType fallback font bytes (`DejaVu Sans` Regular/Bold)
/// identically across Linux, macOS, Windows, and `wasm32-unknown-unknown`.
pub(crate) fn load_default_system_font(bold: bool) -> Option<Vec<u8>> {
    if bold {
        Some(BUNDLED_BOLD_FONT_TTF.to_vec())
    } else {
        Some(BUNDLED_REGULAR_FONT_TTF.to_vec())
    }
}

/// Extract the primary family name from a TrueType/OpenType font binary via `usvg::fontdb`.
pub(crate) fn extract_font_family_name(font_bytes: &[u8]) -> Option<String> {
    if font_bytes.is_empty() {
        return None;
    }
    let mut db = usvg::fontdb::Database::new();
    db.load_font_data(font_bytes.to_vec());
    let family = db
        .faces()
        .next()
        .and_then(|face| face.families.first().map(|(name, _)| name.clone()))
        .filter(|name| !name.trim().is_empty());
    family
}

/// Extract an explicit custom font family name from `ExportOptions`, if caller provided custom font bytes.
pub(crate) fn custom_font_family_from_options(options: &ExportOptions) -> Option<String> {
    options
        .regular_font_bytes
        .as_deref()
        .and_then(extract_font_family_name)
        .or_else(|| {
            options
                .bold_font_bytes
                .as_deref()
                .and_then(extract_font_family_name)
        })
}

#[cfg(test)]
mod inset_callout_tests {
    use super::*;
    use crate::pdf::export_pdf;
    use crate::svg::export_svg;
    use crate::tiff_pace::{export_tiff_archival_16bit, export_tiff_pace_8bit};

    fn make_zoom_inset_scene(inset_bar_um_per_px: f64) -> (FigureSceneIR, ExportAssets) {
        let w = 200u32;
        let h = 200u32;
        let mut pixels = vec![20u8; (w * h * 3) as usize];
        for y in 40..90 {
            for x in 50..100 {
                let idx = ((y * w + x) * 3) as usize;
                pixels[idx] = 40;
                pixels[idx + 1] = 180;
                pixels[idx + 2] = 220;
            }
        }
        let mut assets = ExportAssets::new();
        assets.insert(
            "raw_micro",
            PanelRasterBuffer::Rgb8 {
                width: w,
                height: h,
                data: pixels,
            },
        );

        let crop = SourceCropPx {
            x: 50.0,
            y: 40.0,
            width: 50.0,
            height: 50.0,
        };
        // Parent: 200x200 px in 30x30 mm (0.15 mm/px), 0.5 um/px -> 100 um FOV, 20 um bar = 6.0 mm
        // Inset: 50x50 px in 30x30 mm (0.60 mm/px -> exact 4.0x zoom), 0.5 um/px -> 25 um FOV, 5 um bar = 6.0 mm
        let scene = FigureSceneIR {
            schema_version: "figure-scene-ir-v1".into(),
            figure_id: "fig_zoom_inset".into(),
            title: "Zoom-Inset Callout Verification".into(),
            journal_preset: JournalPresetId::Plos,
            width_mm: 80.0,
            height_mm: 45.0,
            target_dpi: 300,
            background_color_hex: "#FFFFFF".into(),
            color_profile: "sRGB_IEC61966_2_1".into(),
            editable_text: true,
            lossless_only: true,
            panels: vec![
                FigurePanel {
                    panel_id: "p_overview".into(),
                    label: "A".into(),
                    kind: FigurePanelKind::Micrograph,
                    bounds_mm: RectMm {
                        x_mm: 6.0,
                        y_mm: 7.0,
                        width_mm: 30.0,
                        height_mm: 30.0,
                    },
                    source_asset_id: Some("raw_micro".into()),
                    display_group_id: None,
                    source_crop_px: None,
                    channel_indices: vec![0],
                    z_index: 0,
                    t_index: 0,
                    interpolation: InterpolationMode::Nearest,
                    effective_dpi: 300.0,
                    inset_parent_id: None,
                    scale_bar: Some(ScaleBarSpec {
                        physical_length: 20.0,
                        unit: ScaleBarUnit::Um,
                        physical_size_um_per_px: Some(0.5),
                        bar_height_mm: 0.8,
                        position: ScaleBarPosition::BottomRight,
                        color_hex: "#FFFFFF".into(),
                        pill_background_hex: None,
                        show_label: true,
                        font_pt: 8.0,
                    }),
                    splice_markers: Vec::new(),
                    kda_ticks: Vec::new(),
                    layer_group: "panels".into(),
                },
                FigurePanel {
                    panel_id: "p_zoom".into(),
                    label: "B".into(),
                    kind: FigurePanelKind::InsetZoom,
                    bounds_mm: RectMm {
                        x_mm: 44.0,
                        y_mm: 7.0,
                        width_mm: 30.0,
                        height_mm: 30.0,
                    },
                    source_asset_id: Some("raw_micro".into()),
                    display_group_id: None,
                    source_crop_px: Some(crop),
                    channel_indices: vec![0],
                    z_index: 0,
                    t_index: 0,
                    interpolation: InterpolationMode::Nearest,
                    effective_dpi: 300.0,
                    inset_parent_id: Some("p_overview".into()),
                    scale_bar: Some(ScaleBarSpec {
                        physical_length: 5.0,
                        unit: ScaleBarUnit::Um,
                        physical_size_um_per_px: Some(inset_bar_um_per_px),
                        bar_height_mm: 0.8,
                        position: ScaleBarPosition::BottomRight,
                        color_hex: "#FFFFFF".into(),
                        pill_background_hex: None,
                        show_label: true,
                        font_pt: 8.0,
                    }),
                    splice_markers: Vec::new(),
                    kda_ticks: Vec::new(),
                    layer_group: "panels".into(),
                },
            ],
            annotations: Vec::new(),
            inset_callouts: vec![InsetCalloutSpec {
                parent_panel_id: "p_overview".into(),
                inset_panel_id: "p_zoom".into(),
                crop_rect_px: crop,
                border_color_hex: "#E69F00".into(),
                stroke_width_pt: 1.0,
                connector_lines: true,
                label: Some("ROI 1 (4x)".into()),
            }],
            legend_draft: None,
        };
        (scene, assets)
    }

    #[test]
    fn zoom_inset_callout_renders_across_svg_pdf_and_pace_tiff_with_exact_metrology() {
        let (scene, assets) = make_zoom_inset_scene(0.5);
        validate_scene(&scene).unwrap();
        let layouts = resolve_inset_callouts(&scene, &assets).unwrap();
        assert_eq!(layouts.len(), 1);
        let l = &layouts[0];
        assert!((l.zoom_ratio_x - 4.0).abs() < 1e-9);
        assert!((l.zoom_ratio_y - 4.0).abs() < 1e-9);
        // ROI: x=50/200*30 + 6 = 13.5, y=40/200*30 + 7 = 13.0, w=7.5, h=7.5
        assert!((l.roi_bounds_mm.x_mm - 13.5).abs() < 1e-9);
        assert!((l.roi_bounds_mm.y_mm - 13.0).abs() < 1e-9);
        assert!((l.roi_bounds_mm.width_mm - 7.5).abs() < 1e-9);
        assert!((l.roi_bounds_mm.height_mm - 7.5).abs() < 1e-9);
        let lines = l.connector_lines.expect("connector lines present");
        assert!((lines[0].0 - 21.0).abs() < 1e-9 && (lines[0].2 - 44.0).abs() < 1e-9);
        assert!((lines[1].0 - 21.0).abs() < 1e-9 && (lines[1].3 - 37.0).abs() < 1e-9);

        let opts = ExportOptions {
            enforce_journal_preflight: true,
            ..ExportOptions::default()
        };
        // 1. SVG
        let svg = export_svg(&scene, &assets, &opts).unwrap();
        assert!(svg.contains(r#"id="inset-callouts""#));
        assert!(svg.contains(r#"id="inset-callout-p_overview-p_zoom""#));
        assert!(svg.contains(r#"data-inset-role="parent-roi""#));
        assert!(svg.contains(r#"data-inset-role="connector-0""#));
        assert!(svg.contains(r#"data-inset-role="connector-1""#));
        assert!(svg.contains("ROI 1 (4x)"));
        assert!(svg.contains(r##"stroke="#E69F00""##));

        // 2. Zero-JPEG PDF
        let pdf = export_pdf(&scene, &assets, &opts).unwrap();
        assert!(pdf.starts_with(b"%PDF-"));
        assert!(
            !pdf.windows(b"/DCTDecode".len()).any(|w| w == b"/DCTDecode"),
            "PDF must contain zero JPEG /DCTDecode streams"
        );

        // 3. 300-DPI PLOS-PACE 8-bit LZW TIFF (verify orange ROI/connector pixels were rasterized)
        let tiff8 = export_tiff_pace_8bit(&scene, &assets, 300).unwrap();
        let mut dec = tiff::decoder::Decoder::new(std::io::Cursor::new(&tiff8)).unwrap();
        let tiff::decoder::DecodingResult::U8(rgb) = dec.read_image().unwrap() else {
            panic!("expected 8-bit RGB TIFF");
        };
        let orange_px = rgb
            .chunks_exact(3)
            .filter(|px| px[0] > 200 && px[1] > 120 && px[1] < 190 && px[2] < 40)
            .count();
        assert!(
            orange_px > 200,
            "expected rasterized orange inset ROI & connector pixels in 300-DPI TIFF, got {orange_px}"
        );

        // 4. 16-bit archival LZW TIFF also renders callouts cleanly
        let tiff16 = export_tiff_archival_16bit(&scene, &assets, 300).unwrap();
        assert!(!tiff16.is_empty());
    }

    #[test]
    fn zoom_inset_callout_rejects_out_of_bounds_crop_and_scale_bar_metrology_mismatch() {
        // Out-of-bounds crop (> 200 px parent width)
        let (mut bad_bounds, assets) = make_zoom_inset_scene(0.5);
        bad_bounds.inset_callouts[0].crop_rect_px.x = 170.0;
        bad_bounds.panels[1].source_crop_px = Some(bad_bounds.inset_callouts[0].crop_rect_px);
        assert!(resolve_inset_callouts(&bad_bounds, &assets).is_err());

        // Mismatched physical scale-bar calibration on inset vs parent
        let (bad_pitch, assets2) = make_zoom_inset_scene(0.65);
        assert!(resolve_inset_callouts(&bad_pitch, &assets2).is_err());

        // Mismatched inset raster size vs crop_rect_px causing > 0.02 mm metrology drift
        let (mut bad_zoom_bar, mut assets3) = make_zoom_inset_scene(0.5);
        bad_zoom_bar.panels[1].source_crop_px = None;
        assets3.insert(
            "p_zoom",
            PanelRasterBuffer::Rgb8 {
                width: 100,
                height: 100,
                data: vec![128u8; 100 * 100 * 3],
            },
        );
        assert!(resolve_inset_callouts(&bad_zoom_bar, &assets3).is_err());
    }

    #[test]
    fn zoom_inset_callout_json_backward_compatible_default() {
        let (mut scene, _) = make_zoom_inset_scene(0.5);
        scene.inset_callouts.clear();
        let mut val = serde_json::to_value(&scene).unwrap();
        val.as_object_mut().unwrap().remove("insetCallouts");
        let parsed = parse_figure_scene_json(&val.to_string()).unwrap();
        assert!(parsed.inset_callouts.is_empty());
    }
}
