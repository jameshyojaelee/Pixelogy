//! Publication Figure Scene Intermediate Representation (`FigureSceneIR`) matching
//! `@pixelogy/data`'s `packages/pixelogy-data/src/schemas/figure.ts` 1:1 in physical
//! millimeters and typographic points, plus lossless panel raster attachment buffers.

use std::collections::BTreeMap;

use pixelogy_codecs::types::{ImagePlane, PixelBuffer};
use pixelogy_engine::histogram::map_linear_lut;
use serde::{Deserialize, Serialize};

use crate::error::{ExportError, ExportResult};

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
            single_col_mm: 55.0,
            double_col_mm: 184.0,
            max_height_mm: 220.0,
            min_font_pt: 6.0,
            max_font_pt: 8.0,
            panel_label_case: PanelLabelCase::UppercaseBold,
            panel_label_pt: 10.0,
            min_dpi: 300,
            max_dpi: None,
            requires_editable_vector_text: false,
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
    for p in &scene.panels {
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
                || c.width <= 0.0
                || c.height <= 0.0
            {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has non-finite or non-positive sourceCropPx",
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
            if !sm.x_offset_mm.is_finite() {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has invalid spliceMarker geometry",
                    p.panel_id
                )));
            }
        }
        for tick in &p.kda_ticks {
            if !tick.value.is_finite() || !tick.y_offset_mm.is_finite() {
                return Err(ExportError::InvalidScene(format!(
                    "panel '{}' has non-finite kdaTick geometry",
                    p.panel_id
                )));
            }
        }
    }
    for ann in &scene.annotations {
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

    /// Map a raw `ImagePlane` linearly into an 8-bit or 16-bit lossless RGB panel buffer
    /// using `[display_min, display_max]`, optional invert (for Western blots), and `[r, g, b]` tint.
    /// Properly handles single-channel grayscale (`samples_per_pixel == 1`), Gray+Alpha (`2`),
    /// and interleaved RGB/RGBA (`>= 3`) planes without inflating pixel count.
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
        let vals: Vec<f64> = match &plane.pixels {
            PixelBuffer::U8(v) => v.iter().map(|&x| x as f64).collect(),
            PixelBuffer::U16(v) => v.iter().map(|&x| x as f64).collect(),
            PixelBuffer::I16(v) => v.iter().map(|&x| x as f64).collect(),
            PixelBuffer::F32(v) => v.iter().map(|&x| x as f64).collect(),
        };
        let tr = tint_rgb[0].clamp(0.0, 1.0);
        let tg = tint_rgb[1].clamp(0.0, 1.0);
        let tb = tint_rgb[2].clamp(0.0, 1.0);

        let pixel_count = (w as usize).saturating_mul(h as usize);
        if high_bit_depth_16 {
            let mut out = Vec::with_capacity(pixel_count * 3);
            if spp >= 3 {
                for px in vals.chunks_exact(spp).take(pixel_count) {
                    let r = map_linear_lut(px[0], display_min, display_max, 1.0, invert);
                    let g = map_linear_lut(px[1], display_min, display_max, 1.0, invert);
                    let b = map_linear_lut(px[2], display_min, display_max, 1.0, invert);
                    out.push(((r * tr) * 65535.0).round() as u16);
                    out.push(((g * tg) * 65535.0).round() as u16);
                    out.push(((b * tb) * 65535.0).round() as u16);
                }
            } else if spp == 2 {
                for px in vals.chunks_exact(2).take(pixel_count) {
                    let t = map_linear_lut(px[0], display_min, display_max, 1.0, invert);
                    out.push(((t * tr) * 65535.0).round() as u16);
                    out.push(((t * tg) * 65535.0).round() as u16);
                    out.push(((t * tb) * 65535.0).round() as u16);
                }
            } else {
                for &v in vals.iter().take(pixel_count) {
                    let t = map_linear_lut(v, display_min, display_max, 1.0, invert);
                    out.push(((t * tr) * 65535.0).round() as u16);
                    out.push(((t * tg) * 65535.0).round() as u16);
                    out.push(((t * tb) * 65535.0).round() as u16);
                }
            }
            Self::Rgb16 {
                width: w,
                height: h,
                data: out,
            }
        } else {
            let mut out = Vec::with_capacity(pixel_count * 3);
            if spp >= 3 {
                for px in vals.chunks_exact(spp).take(pixel_count) {
                    let r = map_linear_lut(px[0], display_min, display_max, 1.0, invert);
                    let g = map_linear_lut(px[1], display_min, display_max, 1.0, invert);
                    let b = map_linear_lut(px[2], display_min, display_max, 1.0, invert);
                    out.push(((r * tr) * 255.0).round() as u8);
                    out.push(((g * tg) * 255.0).round() as u8);
                    out.push(((b * tb) * 255.0).round() as u8);
                }
            } else if spp == 2 {
                for px in vals.chunks_exact(2).take(pixel_count) {
                    let t = map_linear_lut(px[0], display_min, display_max, 1.0, invert);
                    out.push(((t * tr) * 255.0).round() as u8);
                    out.push(((t * tg) * 255.0).round() as u8);
                    out.push(((t * tb) * 255.0).round() as u8);
                }
            } else {
                for &v in vals.iter().take(pixel_count) {
                    let t = map_linear_lut(v, display_min, display_max, 1.0, invert);
                    out.push(((t * tr) * 255.0).round() as u8);
                    out.push(((t * tg) * 255.0).round() as u8);
                    out.push(((t * tb) * 255.0).round() as u8);
                }
            }
            Self::Rgb8 {
                width: w,
                height: h,
                data: out,
            }
        }
    }

    /// Crop a sub-region `[x, y, width, height]` cleanly (clamped to image bounds).
    pub fn crop(&self, rect: SourceCropPx) -> Self {
        let (w, h) = self.dimensions();
        if w == 0
            || h == 0
            || !rect.x.is_finite()
            || !rect.y.is_finite()
            || !rect.width.is_finite()
            || !rect.height.is_finite()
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
                let mut be = Vec::with_capacity(data.len() * 2);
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
                let mut be = Vec::with_capacity(data.len() * 2);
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

    /// Convert any buffer to flat opaque 16-bit RGB (`width * height * 3` `u16`).
    pub fn to_rgb16(&self) -> (u32, u32, Vec<u16>) {
        let (w, h) = self.dimensions();
        match self {
            Self::Rgb16 { data, .. } => (w, h, data.clone()),
            Self::Rgb8 { data, .. } => {
                let out = data.iter().map(|&b| (b as u16) * 257).collect();
                (w, h, out)
            }
            Self::Gray8 { data, .. } => {
                let mut out = Vec::with_capacity(data.len() * 3);
                for &b in data {
                    let v = (b as u16) * 257;
                    out.push(v);
                    out.push(v);
                    out.push(v);
                }
                (w, h, out)
            }
            Self::Gray16 { data, .. } => {
                let mut out = Vec::with_capacity(data.len() * 3);
                for &v in data {
                    out.push(v);
                    out.push(v);
                    out.push(v);
                }
                (w, h, out)
            }
        }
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
}

/// Configuration knobs for SVG, PDF, and PLOS-PACE LZW TIFF publication export.
#[derive(Debug, Clone, Default)]
pub struct ExportOptions {
    /// Optional TrueType/OpenType regular font bytes (falls back to system Arial/Helvetica/Liberation Sans on native).
    pub regular_font_bytes: Option<Vec<u8>>,
    /// Optional TrueType/OpenType bold font bytes.
    pub bold_font_bytes: Option<Vec<u8>>,
    /// Optional DPI override (otherwise `scene.target_dpi` is used).
    pub dpi_override: Option<u32>,
    /// Export 16-bit RGB LZW TIFF (default `false` = 8-bit RGB LZW TIFF for PLOS PACE compatibility).
    pub bit_depth_16: bool,
    /// Enforce strict journal DPI/dimension preflight checks before export.
    pub enforce_journal_preflight: bool,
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
        let len = self.display_length;
        if (len - len.round()).abs() < 1e-6 {
            format!(
                "{} {}",
                len.round() as i64,
                self.display_unit.display_suffix()
            )
        } else {
            let trimmed = format!("{:.3}", len);
            let trimmed = trimmed.trim_end_matches('0').trim_end_matches('.');
            format!("{} {}", trimmed, self.display_unit.display_suffix())
        }
    }
}

/// Compute strictly calibrated scale-bar geometry inside a panel rectangle.
///
/// Guarantees:
/// - **Refuses (`PreflightError`)** whenever `sb.physical_size_um_per_px` or FOV pixel width
///   (resolved raster width, or `source_crop_px.width` for a vector-only layout) is absent.
/// - **Never silently clamps `bar_w` independently of `display_length`**: if the requested physical
///   length falls outside printable bounds `[0.5 mm, 0.90 * panel_width_mm]`, selects a clean
///   `1 / 2 / 5 × 10^k` calibrated length whose exact 1:1 physical width fits in bounds and
///   returns the updated `(bar_w_mm, display_length, display_unit)` tuple (or errors if none fits).
pub(crate) fn compute_scale_bar_layout(
    panel: &FigurePanel,
    sb: &ScaleBarSpec,
    raster_width_px: Option<u32>,
) -> ExportResult<ScaleBarLayout> {
    let b = panel.bounds_mm;
    let bar_um = match sb.unit {
        ScaleBarUnit::Nm => sb.physical_length * 1e-3,
        ScaleBarUnit::Um => sb.physical_length,
        ScaleBarUnit::Mm => sb.physical_length * 1e3,
    };
    // The exported crop may have been rounded to whole pixels or clipped at the image edge.
    let fov_width_px = raster_width_px
        .map(f64::from)
        .or_else(|| panel.source_crop_px.map(|crop| crop.width))
        .filter(|&w| w.is_finite() && w > 0.0);

    let um_per_px = sb
        .physical_size_um_per_px
        .filter(|&v| v.is_finite() && v > 0.0)
        .ok_or_else(|| {
            ExportError::PreflightError(format!(
                "Panel '{}' specifies a scale bar without verified physicalSizeUmPerPx calibration (uncalibrated scale bar fabrication is refused)",
                panel.panel_id
            ))
        })?;
    let w_px = fov_width_px.ok_or_else(|| {
        ExportError::PreflightError(format!(
            "Panel '{}' specifies a scale bar without verified FOV pixel width (sourceCropPx or attached raster required; uncalibrated scale bar fabrication is refused)",
            panel.panel_id
        ))
    })?;
    if !bar_um.is_finite() || bar_um <= 0.0 {
        return Err(ExportError::PreflightError(format!(
            "Panel '{}' has non-positive or non-finite scale bar physical length",
            panel.panel_id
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
        (raw_w, sb.physical_length, sb.unit)
    } else {
        // Auto-select a clean 1 / 2 / 5 × 10^k calibrated length whose exact width fits in [min_w, max_w]
        let min_um = fov_um * (min_w / b.width_mm);
        let max_um = fov_um * (max_w / b.width_mm);
        let target_um = bar_um.clamp(min_um, max_um);
        let min_exp = (min_um.log10().floor() as i32) - 1;
        let max_exp = (max_um.log10().ceil() as i32) + 1;

        let mut best: Option<(f64, f64, f64)> = None; // (log_diff, cand_um, cand_w_mm)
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
                if best.is_none_or(|(b_diff, _, _)| diff < b_diff) {
                    best = Some((diff, cand_um, cand_w));
                }
            }
        }
        let (_, chosen_um, chosen_w) = best.ok_or_else(|| {
            ExportError::PreflightError(format!(
                "Panel '{}' FOV ({fov_um:.4} um across {:.2} mm) has no representable calibrated 1/2/5 scale bar in [{min_w:.2}, {max_w:.2}] mm",
                panel.panel_id, b.width_mm
            ))
        })?;
        let (disp_len, disp_unit) = if chosen_um < 1.0 {
            ((chosen_um * 1e3 * 1e6).round() / 1e6, ScaleBarUnit::Nm)
        } else if chosen_um >= 1000.0 {
            ((chosen_um * 1e-3 * 1e6).round() / 1e6, ScaleBarUnit::Mm)
        } else {
            ((chosen_um * 1e6).round() / 1e6, ScaleBarUnit::Um)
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

/// Probe standard OS system fonts (Arial / Helvetica / Liberation Sans / DejaVu Sans) on native targets.
#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn load_default_system_font(bold: bool) -> Option<Vec<u8>> {
    let candidates: &[&str] = if bold {
        &[
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Bold.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "C:\\Windows\\Fonts\\arialbd.ttf",
            "/System/Library/Fonts/Supplemental/Arial.ttf",
        ]
    } else {
        &[
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "C:\\Windows\\Fonts\\arial.ttf",
        ]
    };
    for path in candidates {
        if let Ok(bytes) = std::fs::read(path) {
            if !bytes.is_empty() {
                return Some(bytes);
            }
        }
    }
    None
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn load_default_system_font(_bold: bool) -> Option<Vec<u8>> {
    None
}
