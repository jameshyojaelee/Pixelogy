//! `pixelogy-export`: Pure-Rust, zero-GPL, `#![forbid(unsafe_code)]` Publication Figure
//! Serialization Engine for Pixelogy (Milestone M1.5).
//!
//! Consumes `@pixelogy/data`'s physical millimeter/point `FigureSceneIR` JSON schema and emits:
//! - Editable-text, Illustrator/Inkscape-ready SVG 1.1 (`export_svg`)
//! - Zero-JPEG, strictly lossless `/FlateDecode` editable-text PDF via `krilla` (`export_pdf`, `export_multipage_pdf`)
//! - PLOS-PACE compliant 300/600 DPI flattened no-alpha 8/16-bit LZW TIFF (`Predictor=2`, DPI tags,
//!   embedded CC0 sRGB ICC profile tag `34675`) via `resvg` + `tiny-skia` + `tiff` (`export_lzw_tiff`)
//! - 1-click Journal Publication Package + PLOS `"X"` Supplementary Uncropped Source Data (`assemble_publication_package`)

#![forbid(unsafe_code)]

pub mod error;
pub mod package;
pub mod pdf;
pub mod reviewer_sandbox;
pub mod scene;
pub mod svg;
pub mod tiff_pace;
pub(crate) mod vector_font;

pub use error::{ExportError, ExportResult};
pub use package::{
    assemble_publication_package, build_uncropped_source_sheet, ArtifactDigest,
    PublicationManifest, PublicationPackageInput, PublicationPackageOutput, RawMembraneSheetInput,
};
pub use pdf::{export_multipage_pdf, export_pdf};
pub use reviewer_sandbox::{
    build_reviewer_sandbox_bundle, decode_embedded_label_mask, decode_embedded_raw_channel,
    escape_html, escape_json_for_script_tag, extract_embedded_sandbox_payload_json,
    verify_sandbox_manifest, BlotLaneAnnotation, CellMeasurementRow, ChannelManifestEntry,
    ChannelPixelStats, LabelMaskInput, ProvenanceLedgerMetadata, RawChannelPixels, RawChannelPlane,
    ReviewerLutId, ReviewerSandboxInput, ReviewerSandboxOutput, SandboxManifest,
    SandboxSidecarArtifact, UncroppedBlotPlane, REVIEWER_SANDBOX_SCHEMA_VERSION,
};
pub use scene::{
    format_panel_label, journal_preset_spec, mm_to_pt, parse_figure_scene_json, parse_hex_rgba,
    pt_to_mm, resolve_inset_callouts, validate_scene, ExportAssets, ExportOptions,
    FigureAnnotation, FigurePanel, FigurePanelKind, FigureSceneIR, InsetCalloutLayout,
    InsetCalloutSpec, InterpolationMode, JournalPresetId, JournalPresetSpec, KdaTickSpec, KdaUnit,
    PanelLabelCase, PanelRasterBuffer, RectMm, ScaleBarPosition, ScaleBarSpec, ScaleBarUnit,
    SourceCropPx, SpliceMarkerSpec, SpliceMarkerStyle, MAX_INSET_METROLOGY_ERROR_MM, MM_TO_PT,
};
pub use svg::export_svg;
pub use tiff_pace::{
    build_srgb_icc_profile, export_lzw_tiff, export_tiff_archival_16bit, export_tiff_pace_8bit,
};
