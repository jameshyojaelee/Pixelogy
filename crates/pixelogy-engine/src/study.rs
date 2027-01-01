//! Portable, schema-versioned `.pixelogy-study` workspace bundle (`pixelogy-study-v1`).
//!
//! Layout on disk:
//! ```text
//! <name>.pixelogy-study/
//!   study.json             # Canonical metadata, immutable read-only source refs, display states,
//!                          # ROI sets, active gates, plot layouts, human-proofreading edits,
//!                          # RUO flags, and SHA-256 provenance DAG
//!   masks/<mask_id>.tif    # Lossless 8-bit or 16-bit label masks encoded via pixelogy-codecs
//!   tables/<table_id>.csv  # UTF-8 RFC-4180 tabular quantitative measurements
//!   exports/<name>         # Versioned publication exports tracked by SHA-256 + BLAKE3 digests
//! ```
//!
//! Security & integrity guarantees:
//! - Strict `#![forbid(unsafe_code)]`, compiling cleanly on both native and `wasm32-unknown-unknown`.
//! - Safe atomic writes (`temp -> fsync -> rename`) on native targets.
//! - Path-traversal sanitization (`..`, `/`, `\`, control chars, leading dots) and symlink refusal.
//! - End-to-end cryptographic verification (`SHA-256` + `BLAKE3`) across manifests, masks, tables,
//!   exports, and the study provenance DAG.

use std::collections::{BTreeMap, BTreeSet};

use pixelogy_codecs::{encode_tiff_u16, encode_tiff_u8};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{EngineError, EngineResult};
use crate::provenance::{bytes_to_hex, hash_bytes_blake3, hash_bytes_sha256};

/// Current canonical schema version for `.pixelogy-study` bundles.
pub const STUDY_SCHEMA_VERSION: &str = "pixelogy-study-v1";

/// Maximum size for any single file inside a `.pixelogy-study` bundle (512 MiB).
pub const MAX_STUDY_FILE_BYTES: u64 = 512 * 1024 * 1024;

/// Default Research Use Only disclaimer carried in study manifests.
pub const DEFAULT_RUO_DISCLAIMER: &str =
    "Research Use Only (RUO). Not validated or cleared for clinical diagnostic use.";

// ---------------------------------------------------------------------------
// 1. Path & Identifier Sanitization
// ---------------------------------------------------------------------------

/// Validate and sanitize a single bundle component name (study ID, mask ID, table ID, or export filename).
///
/// Refuses empty strings, `.`, `..`, any `..` substring, path separators (`/` or `\`), drive colons,
/// NUL/control characters, leading dots, and characters outside `[A-Za-z0-9._-]`.
pub fn sanitize_study_component(name: &str) -> EngineResult<String> {
    if name.is_empty() {
        return Err(EngineError::InvalidInput(
            "study path component must not be empty".into(),
        ));
    }
    if name.len() > 128 {
        return Err(EngineError::InvalidInput(format!(
            "study path component '{}' exceeds 128-character limit",
            name
        )));
    }
    if name == "."
        || name == ".."
        || name.starts_with('.')
        || name.contains("..")
        || name.contains('/')
        || name.contains('\\')
        || name.contains(':')
    {
        return Err(EngineError::InvalidInput(format!(
            "unsafe study path component '{}' rejected (path traversal or hidden name)",
            name
        )));
    }
    if !name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.')
    {
        return Err(EngineError::InvalidInput(format!(
            "study path component '{}' contains forbidden characters (allowed: [A-Za-z0-9._-])",
            name
        )));
    }
    Ok(name.to_string())
}

/// Validate a relative path inside a `.pixelogy-study` bundle (must be `<expected_subdir>/<safe_file>`).
pub fn validate_bundle_relative_path(rel: &str, expected_subdir: &str) -> EngineResult<String> {
    if rel.starts_with('/') || rel.starts_with('\\') || rel.contains('\\') || rel.contains("..") {
        return Err(EngineError::InvalidInput(format!(
            "bundle relative path '{}' failed traversal check",
            rel
        )));
    }
    let prefix = format!("{expected_subdir}/");
    let Some(file_name) = rel.strip_prefix(&prefix) else {
        return Err(EngineError::InvalidInput(format!(
            "bundle relative path '{}' must reside directly under '{expected_subdir}/'",
            rel
        )));
    };
    let clean = sanitize_study_component(file_name)?;
    Ok(format!("{expected_subdir}/{clean}"))
}

// ---------------------------------------------------------------------------
// 2. Schema Data Structures (`pixelogy-study-v1`)
// ---------------------------------------------------------------------------

/// Physical spatial calibration associated with an immutable study source.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StudyCalibration {
    #[serde(default)]
    pub um_per_px: Option<f64>,
    #[serde(default)]
    pub voxel_size_um: Option<[f64; 3]>,
    #[serde(default)]
    pub calibrated: bool,
}

/// Immutable, read-only reference to a raw microscopy/gel/slide acquisition file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudySourceRef {
    pub source_id: String,
    pub path: String,
    pub format: String,
    pub sha256: String,
    pub blake3: String,
    pub byte_len: u64,
    /// `[width, height, depth_z, frames_t, channels_c]`.
    pub dimensions_xyztc: [usize; 5],
    #[serde(default)]
    pub calibration: StudyCalibration,
    /// Must always be `true`; raw source files are strictly read-only.
    #[serde(default = "default_true")]
    pub read_only: bool,
}

fn default_true() -> bool {
    true
}

fn default_gamma() -> f64 {
    1.0
}

fn default_ruo_disclaimer() -> String {
    DEFAULT_RUO_DISCLAIMER.to_string()
}

/// Non-destructive per-channel display LUT / brightness & contrast state.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelDisplayState {
    pub source_id: String,
    pub channel_index: usize,
    pub channel_name: String,
    pub lut_name: String,
    pub min_val: f64,
    pub max_val: f64,
    #[serde(default = "default_gamma")]
    pub gamma: f64,
    #[serde(default)]
    pub invert: bool,
    #[serde(default = "default_true")]
    pub visible: bool,
    pub color_hex: String,
}

/// Supported geometric primitives for study ROIs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyRoiKind {
    Rect,
    Polygon,
    Ellipse,
    Point,
    MaskInstance,
}

/// Single region of interest anchored to a source image coordinate frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyRoi {
    pub roi_id: String,
    pub label: String,
    pub kind: StudyRoiKind,
    #[serde(default)]
    pub z_slice: Option<usize>,
    #[serde(default)]
    pub t_frame: Option<usize>,
    #[serde(default)]
    pub coordinates: Vec<[f64; 2]>,
    #[serde(default)]
    pub instance_id: Option<u32>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Named collection of ROIs attached to a source image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyRoiSet {
    pub set_id: String,
    pub name: String,
    pub source_id: String,
    #[serde(default)]
    pub rois: Vec<StudyRoi>,
}

/// Comparison operator for tabular cytometry / object gating.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GateOp {
    Gt,
    Gte,
    Lt,
    Lte,
    Between,
    Eq,
    Ne,
}

/// Declarative gate predicate applied to a quantitative study table.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyGate {
    pub gate_id: String,
    pub name: String,
    pub table_id: String,
    pub column: String,
    pub op: GateOp,
    #[serde(default)]
    pub min_value: Option<f64>,
    #[serde(default)]
    pub max_value: Option<f64>,
    #[serde(default)]
    pub match_text: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

/// Declarative quantitative plot type stored in a study workspace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyPlotKind {
    Scatter,
    Histogram,
    Violin,
    BoxPlot,
    Line,
    Bar,
    Heatmap,
}

/// Persisted interactive plot layout bound to a study table and optional active gates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyPlotLayout {
    pub plot_id: String,
    pub title: String,
    pub kind: StudyPlotKind,
    pub table_id: String,
    pub x_column: String,
    #[serde(default)]
    pub y_column: Option<String>,
    #[serde(default)]
    pub group_column: Option<String>,
    #[serde(default)]
    pub gate_ids: Vec<String>,
}

/// Human-in-the-loop proofreading edit operation on a segmentation mask instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HumanEditAction {
    Split,
    Merge,
    Delete,
    Add,
    Relabel,
    BoundaryRefine,
}

/// Immutable audit log entry for human proofreading of segmentation instances.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HumanEditRecord {
    pub edit_id: String,
    pub timestamp_utc: String,
    pub mask_id: String,
    pub instance_id: u32,
    pub action: HumanEditAction,
    pub reviewer: String,
    #[serde(default)]
    pub note: String,
    pub before_sha256: String,
    pub after_sha256: String,
}

/// Research Use Only (RUO) & quantitative/display firewall compliance flags.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuoComplianceFlags {
    #[serde(default = "default_true")]
    pub research_use_only: bool,
    #[serde(default = "default_true")]
    pub not_for_clinical_diagnosis: bool,
    #[serde(default = "default_ruo_disclaimer")]
    pub disclaimer: String,
    #[serde(default = "default_true")]
    pub display_quant_firewall_verified: bool,
}

impl Default for RuoComplianceFlags {
    fn default() -> Self {
        Self {
            research_use_only: true,
            not_for_clinical_diagnosis: true,
            disclaimer: default_ruo_disclaimer(),
            display_quant_firewall_verified: true,
        }
    }
}

/// Single node inside the study's cryptographic SHA-256 provenance DAG.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyProvenanceNode {
    pub node_id: String,
    pub kind: String,
    #[serde(default)]
    pub parent_ids: Vec<String>,
    #[serde(default)]
    pub params_json: String,
    pub output_sha256: String,
    pub node_sha256: String,
}

/// Bit depth of a persisted segmentation mask TIFF under `masks/<mask_id>.tif`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StudyMaskDtype {
    U8,
    U16,
}

/// Manifest entry for a lossless TIFF mask inside `masks/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyMaskEntry {
    pub mask_id: String,
    pub source_id: String,
    pub relative_path: String,
    pub width: u32,
    pub height: u32,
    pub dtype: StudyMaskDtype,
    pub instance_count: usize,
    pub sha256: String,
    pub blake3: String,
}

/// Manifest entry for a UTF-8 CSV measurement table inside `tables/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyTableEntry {
    pub table_id: String,
    pub name: String,
    pub relative_path: String,
    pub columns: Vec<String>,
    pub row_count: usize,
    pub sha256: String,
    pub blake3: String,
}

/// Manifest entry for an exported figure or report inside `exports/`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyExportEntry {
    pub name: String,
    pub relative_path: String,
    pub media_type: String,
    pub byte_len: u64,
    pub sha256: String,
    pub blake3: String,
}

/// Root manifest stored in `study.json` for a `.pixelogy-study` workspace bundle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StudyManifest {
    pub schema_version: String,
    pub study_id: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    pub created_utc: String,
    pub updated_utc: String,
    pub software_version: String,
    #[serde(default)]
    pub sources: Vec<StudySourceRef>,
    #[serde(default)]
    pub display_states: Vec<ChannelDisplayState>,
    #[serde(default)]
    pub roi_sets: Vec<StudyRoiSet>,
    #[serde(default)]
    pub active_gates: Vec<StudyGate>,
    #[serde(default)]
    pub plot_layouts: Vec<StudyPlotLayout>,
    #[serde(default)]
    pub human_edited_instances: Vec<HumanEditRecord>,
    #[serde(default)]
    pub ruo_flags: RuoComplianceFlags,
    #[serde(default)]
    pub masks: Vec<StudyMaskEntry>,
    #[serde(default)]
    pub tables: Vec<StudyTableEntry>,
    #[serde(default)]
    pub exports: Vec<StudyExportEntry>,
    #[serde(default)]
    pub provenance_dag: Vec<StudyProvenanceNode>,
    #[serde(default)]
    pub provenance_root_sha256: String,
}

impl StudyManifest {
    /// Construct a fresh `pixelogy-study-v1` manifest with RUO defaults.
    pub fn new(
        study_id: impl Into<String>,
        title: impl Into<String>,
        created_utc: impl Into<String>,
    ) -> EngineResult<Self> {
        let clean_id = sanitize_study_component(&study_id.into())?;
        let created = created_utc.into();
        Ok(Self {
            schema_version: STUDY_SCHEMA_VERSION.to_string(),
            study_id: clean_id,
            title: title.into(),
            description: String::new(),
            created_utc: created.clone(),
            updated_utc: created,
            software_version: env!("CARGO_PKG_VERSION").to_string(),
            sources: Vec::new(),
            display_states: Vec::new(),
            roi_sets: Vec::new(),
            active_gates: Vec::new(),
            plot_layouts: Vec::new(),
            human_edited_instances: Vec::new(),
            ruo_flags: RuoComplianceFlags::default(),
            masks: Vec::new(),
            tables: Vec::new(),
            exports: Vec::new(),
            provenance_dag: Vec::new(),
            provenance_root_sha256: String::new(),
        })
    }
}

/// In-memory mask payload for writing to `masks/<mask_id>.tif`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StudyMaskPixels {
    U8 {
        width: u32,
        height: u32,
        pixels: Vec<u8>,
    },
    U16 {
        width: u32,
        height: u32,
        pixels: Vec<u16>,
    },
}

/// Complete mask artifact passed to `save_study_atomic`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudyMaskPayload {
    pub mask_id: String,
    pub source_id: String,
    pub pixels: StudyMaskPixels,
}

/// Complete CSV table payload passed to `save_study_atomic`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudyTablePayload {
    pub table_id: String,
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
}

/// Complete export artifact payload passed to `save_study_atomic`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StudyExportPayload {
    pub name: String,
    pub media_type: String,
    pub bytes: Vec<u8>,
}

/// In-memory study bundle ready to be persisted atomically into a `.pixelogy-study` directory.
#[derive(Debug, Clone, PartialEq)]
pub struct StudyBundle {
    pub manifest: StudyManifest,
    pub masks: Vec<StudyMaskPayload>,
    pub tables: Vec<StudyTablePayload>,
    pub exports: Vec<StudyExportPayload>,
}

// ---------------------------------------------------------------------------
// 3. Deterministic Cryptographic Provenance DAG Hashing
// ---------------------------------------------------------------------------

fn update_len_prefixed_str(hasher: &mut Sha256, s: &str) {
    hasher.update((s.len() as u64).to_le_bytes());
    hasher.update(s.as_bytes());
}

/// Compute the canonical SHA-256 digest of a single `StudyProvenanceNode`.
pub fn compute_provenance_node_sha256(
    node_id: &str,
    kind: &str,
    parent_ids: &[String],
    params_json: &str,
    output_sha256: &str,
) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, "pixelogy-study-node-v1");
    update_len_prefixed_str(&mut hasher, node_id);
    update_len_prefixed_str(&mut hasher, kind);
    hasher.update((parent_ids.len() as u64).to_le_bytes());
    for pid in parent_ids {
        update_len_prefixed_str(&mut hasher, pid);
    }
    update_len_prefixed_str(&mut hasher, params_json);
    update_len_prefixed_str(&mut hasher, output_sha256);
    bytes_to_hex(hasher.finalize().as_slice())
}

/// Build a signed `StudyProvenanceNode` with its canonical `node_sha256`.
pub fn make_provenance_node(
    node_id: impl Into<String>,
    kind: impl Into<String>,
    parent_ids: Vec<String>,
    params_json: impl Into<String>,
    output_sha256: impl Into<String>,
) -> StudyProvenanceNode {
    let node_id = node_id.into();
    let kind = kind.into();
    let params_json = params_json.into();
    let output_sha256 = output_sha256.into();
    let node_sha256 =
        compute_provenance_node_sha256(&node_id, &kind, &parent_ids, &params_json, &output_sha256);
    StudyProvenanceNode {
        node_id,
        kind,
        parent_ids,
        params_json,
        output_sha256,
        node_sha256,
    }
}

/// Compute the deterministic SHA-256 provenance root sealing sources, masks, tables, exports,
/// human-proofreading edits, and the provenance DAG.
pub fn compute_study_provenance_root(manifest: &StudyManifest) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, STUDY_SCHEMA_VERSION);
    update_len_prefixed_str(&mut hasher, &manifest.study_id);

    let mut sources: Vec<(&str, &str, &str)> = manifest
        .sources
        .iter()
        .map(|s| (s.source_id.as_str(), s.sha256.as_str(), s.blake3.as_str()))
        .collect();
    sources.sort_unstable();
    hasher.update((sources.len() as u64).to_le_bytes());
    for (id, sha, b3) in sources {
        update_len_prefixed_str(&mut hasher, id);
        update_len_prefixed_str(&mut hasher, sha);
        update_len_prefixed_str(&mut hasher, b3);
    }

    let mut masks: Vec<(&str, &str, &str)> = manifest
        .masks
        .iter()
        .map(|m| (m.mask_id.as_str(), m.sha256.as_str(), m.blake3.as_str()))
        .collect();
    masks.sort_unstable();
    hasher.update((masks.len() as u64).to_le_bytes());
    for (id, sha, b3) in masks {
        update_len_prefixed_str(&mut hasher, id);
        update_len_prefixed_str(&mut hasher, sha);
        update_len_prefixed_str(&mut hasher, b3);
    }

    let mut tables: Vec<(&str, &str, &str)> = manifest
        .tables
        .iter()
        .map(|t| (t.table_id.as_str(), t.sha256.as_str(), t.blake3.as_str()))
        .collect();
    tables.sort_unstable();
    hasher.update((tables.len() as u64).to_le_bytes());
    for (id, sha, b3) in tables {
        update_len_prefixed_str(&mut hasher, id);
        update_len_prefixed_str(&mut hasher, sha);
        update_len_prefixed_str(&mut hasher, b3);
    }

    let mut exports: Vec<(&str, &str, &str)> = manifest
        .exports
        .iter()
        .map(|e| (e.name.as_str(), e.sha256.as_str(), e.blake3.as_str()))
        .collect();
    exports.sort_unstable();
    hasher.update((exports.len() as u64).to_le_bytes());
    for (name, sha, b3) in exports {
        update_len_prefixed_str(&mut hasher, name);
        update_len_prefixed_str(&mut hasher, sha);
        update_len_prefixed_str(&mut hasher, b3);
    }

    hasher.update((manifest.human_edited_instances.len() as u64).to_le_bytes());
    for ed in &manifest.human_edited_instances {
        update_len_prefixed_str(&mut hasher, &ed.edit_id);
        update_len_prefixed_str(&mut hasher, &ed.mask_id);
        hasher.update(ed.instance_id.to_le_bytes());
        update_len_prefixed_str(&mut hasher, &ed.before_sha256);
        update_len_prefixed_str(&mut hasher, &ed.after_sha256);
    }

    let mut dag_nodes: Vec<(&str, &str)> = manifest
        .provenance_dag
        .iter()
        .map(|n| (n.node_id.as_str(), n.node_sha256.as_str()))
        .collect();
    dag_nodes.sort_unstable();
    hasher.update((dag_nodes.len() as u64).to_le_bytes());
    for (nid, nsha) in dag_nodes {
        update_len_prefixed_str(&mut hasher, nid);
        update_len_prefixed_str(&mut hasher, nsha);
    }

    bytes_to_hex(hasher.finalize().as_slice())
}

// ---------------------------------------------------------------------------
// 4. Summary & Tabular Query Engine (Native & WASM)
// ---------------------------------------------------------------------------

/// High-level summary of a `.pixelogy-study` manifest.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudySummary {
    pub schema_version: String,
    pub study_id: String,
    pub title: String,
    pub source_count: usize,
    pub calibrated_source_count: usize,
    pub display_state_count: usize,
    pub roi_set_count: usize,
    pub total_roi_count: usize,
    pub active_gate_count: usize,
    pub plot_layout_count: usize,
    pub mask_count: usize,
    pub total_mask_instances: usize,
    pub table_count: usize,
    pub total_table_rows: usize,
    pub export_count: usize,
    pub human_edit_count: usize,
    pub provenance_node_count: usize,
    pub research_use_only: bool,
    pub provenance_root_sha256: String,
}

/// Produce a compact summary report from a `StudyManifest`.
pub fn summarize_study(manifest: &StudyManifest) -> StudySummary {
    let calibrated_source_count = manifest
        .sources
        .iter()
        .filter(|s| s.calibration.calibrated)
        .count();
    let total_roi_count = manifest.roi_sets.iter().map(|rs| rs.rois.len()).sum();
    let active_gate_count = manifest.active_gates.iter().filter(|g| g.enabled).count();
    let total_mask_instances = manifest.masks.iter().map(|m| m.instance_count).sum();
    let total_table_rows = manifest.tables.iter().map(|t| t.row_count).sum();
    StudySummary {
        schema_version: manifest.schema_version.clone(),
        study_id: manifest.study_id.clone(),
        title: manifest.title.clone(),
        source_count: manifest.sources.len(),
        calibrated_source_count,
        display_state_count: manifest.display_states.len(),
        roi_set_count: manifest.roi_sets.len(),
        total_roi_count,
        active_gate_count,
        plot_layout_count: manifest.plot_layouts.len(),
        mask_count: manifest.masks.len(),
        total_mask_instances,
        table_count: manifest.tables.len(),
        total_table_rows,
        export_count: manifest.exports.len(),
        human_edit_count: manifest.human_edited_instances.len(),
        provenance_node_count: manifest.provenance_dag.len(),
        research_use_only: manifest.ruo_flags.research_use_only,
        provenance_root_sha256: manifest.provenance_root_sha256.clone(),
    }
}

/// Query specification for filtering, projecting, sorting, and paginating a study CSV table.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StudyTableQuery {
    /// Additional explicit gate predicates to apply (all enabled gates are AND-combined).
    #[serde(default)]
    pub gates: Vec<StudyGate>,
    /// If `true`, also apply enabled gates from `study.json` whose `table_id` matches.
    #[serde(default)]
    pub apply_manifest_active_gates: bool,
    /// Optional ordered list of columns to return (`None` returns all columns).
    #[serde(default)]
    pub select_columns: Option<Vec<String>>,
    /// Optional `(column_name, descending)` sort specification.
    #[serde(default)]
    pub sort_by: Option<(String, bool)>,
    #[serde(default)]
    pub offset: usize,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Result returned by `query_study_table` / `query_study_table_csv`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyTableQueryResult {
    pub columns: Vec<String>,
    pub total_rows: usize,
    pub matched_rows: usize,
    pub rows: Vec<Vec<String>>,
}

/// Format columns and rows as strict RFC-4180 UTF-8 CSV with `\n` line endings.
pub fn encode_csv(columns: &[String], rows: &[Vec<String>]) -> EngineResult<String> {
    if columns.is_empty() {
        return Err(EngineError::InvalidInput(
            "CSV table must have at least one column".into(),
        ));
    }
    let mut out = String::new();
    write_csv_row(&mut out, columns);
    for (idx, row) in rows.iter().enumerate() {
        if row.len() != columns.len() {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{} columns in CSV row {idx}", columns.len()),
                actual: row.len().to_string(),
            });
        }
        write_csv_row(&mut out, row);
    }
    Ok(out)
}

fn write_csv_row(out: &mut String, fields: &[String]) {
    for (i, field) in fields.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let needs_quote = field.contains(',')
            || field.contains('"')
            || field.contains('\n')
            || field.contains('\r');
        if needs_quote {
            out.push('"');
            for ch in field.chars() {
                if ch == '"' {
                    out.push('"');
                }
                out.push(ch);
            }
            out.push('"');
        } else {
            out.push_str(field);
        }
    }
    out.push('\n');
}

/// Parse an RFC-4180 UTF-8 CSV string into `(columns, rows)`.
pub fn parse_csv(csv_text: &str) -> EngineResult<(Vec<String>, Vec<Vec<String>>)> {
    let mut all_rows: Vec<Vec<String>> = Vec::new();
    let mut cur_row: Vec<String> = Vec::new();
    let mut cur_field = String::new();
    let mut in_quotes = false;
    let mut chars = csv_text.chars().peekable();

    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    cur_field.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur_field.push(ch);
            }
        } else {
            match ch {
                '"' if cur_field.is_empty() => {
                    in_quotes = true;
                }
                ',' => {
                    cur_row.push(std::mem::take(&mut cur_field));
                }
                '\r' => {
                    if chars.peek() == Some(&'\n') {
                        chars.next();
                    }
                    cur_row.push(std::mem::take(&mut cur_field));
                    if !(cur_row.len() == 1 && cur_row[0].is_empty() && all_rows.is_empty()) {
                        all_rows.push(std::mem::take(&mut cur_row));
                    } else {
                        cur_row.clear();
                    }
                }
                '\n' => {
                    cur_row.push(std::mem::take(&mut cur_field));
                    all_rows.push(std::mem::take(&mut cur_row));
                }
                _ => cur_field.push(ch),
            }
        }
    }
    if in_quotes {
        return Err(EngineError::InvalidInput(
            "unterminated quoted field in CSV table".into(),
        ));
    }
    if !cur_field.is_empty() || !cur_row.is_empty() {
        cur_row.push(cur_field);
        all_rows.push(cur_row);
    }
    if all_rows.is_empty() {
        return Err(EngineError::EmptyData("CSV table is empty".into()));
    }
    let columns = all_rows.remove(0);
    if columns.is_empty() {
        return Err(EngineError::InvalidInput("CSV header row is empty".into()));
    }
    for (idx, row) in all_rows.iter().enumerate() {
        if row.len() != columns.len() {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{} columns at CSV row {idx}", columns.len()),
                actual: row.len().to_string(),
            });
        }
    }
    Ok((columns, all_rows))
}

fn evaluate_gate_on_cell(cell: &str, gate: &StudyGate) -> bool {
    if let Some(ref expected_text) = gate.match_text {
        return match gate.op {
            GateOp::Eq => cell == expected_text,
            GateOp::Ne => cell != expected_text,
            _ => false,
        };
    }
    let Ok(val) = cell.trim().parse::<f64>() else {
        return false;
    };
    if !val.is_finite() {
        return false;
    }
    match gate.op {
        GateOp::Gt => gate.min_value.is_some_and(|lo| val > lo),
        GateOp::Gte => gate.min_value.is_some_and(|lo| val >= lo),
        GateOp::Lt => gate.max_value.is_some_and(|hi| val < hi),
        GateOp::Lte => gate.max_value.is_some_and(|hi| val <= hi),
        GateOp::Between => {
            gate.min_value.is_some_and(|lo| val >= lo) && gate.max_value.is_some_and(|hi| val <= hi)
        }
        GateOp::Eq => gate
            .min_value
            .is_some_and(|target| (val - target).abs() <= 1e-12),
        GateOp::Ne => gate
            .min_value
            .is_some_and(|target| (val - target).abs() > 1e-12),
    }
}

/// Filter, sort, project, and paginate an in-memory CSV table string using `StudyTableQuery`.
pub fn query_study_table_csv(
    csv_text: &str,
    query: &StudyTableQuery,
) -> EngineResult<StudyTableQueryResult> {
    let (columns, rows) = parse_csv(csv_text)?;
    let total_rows = rows.len();
    let col_map: BTreeMap<&str, usize> = columns
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i))
        .collect();

    let mut gate_cols: Vec<(usize, &StudyGate)> = Vec::new();
    for g in &query.gates {
        if !g.enabled {
            continue;
        }
        let &col_idx = col_map.get(g.column.as_str()).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "gate '{}' references unknown column '{}'",
                g.gate_id, g.column
            ))
        })?;
        gate_cols.push((col_idx, g));
    }

    let mut filtered: Vec<Vec<String>> = rows
        .into_iter()
        .filter(|row| {
            gate_cols
                .iter()
                .all(|&(idx, gate)| evaluate_gate_on_cell(&row[idx], gate))
        })
        .collect();
    let matched_rows = filtered.len();

    if let Some((ref sort_col, desc)) = query.sort_by {
        let &sort_idx = col_map.get(sort_col.as_str()).ok_or_else(|| {
            EngineError::InvalidInput(format!("sort column '{}' not found in table", sort_col))
        })?;
        filtered.sort_by(|a, b| {
            let sa = a[sort_idx].trim();
            let sb = b[sort_idx].trim();
            let ord = match (sa.parse::<f64>(), sb.parse::<f64>()) {
                (Ok(fa), Ok(fb)) if fa.is_finite() && fb.is_finite() => fa.total_cmp(&fb),
                _ => sa.cmp(sb),
            };
            if desc {
                ord.reverse()
            } else {
                ord
            }
        });
    }

    let selected_indices: Vec<usize> = match &query.select_columns {
        Some(req_cols) => {
            let mut idxs = Vec::with_capacity(req_cols.len());
            for name in req_cols {
                let &idx = col_map.get(name.as_str()).ok_or_else(|| {
                    EngineError::InvalidInput(format!("selected column '{}' not found", name))
                })?;
                idxs.push(idx);
            }
            idxs
        }
        None => (0..columns.len()).collect(),
    };
    let out_columns: Vec<String> = selected_indices
        .iter()
        .map(|&i| columns[i].clone())
        .collect();

    let start = query.offset.min(filtered.len());
    let slice = &filtered[start..];
    let take_n = query.limit.unwrap_or(slice.len()).min(slice.len());
    let out_rows: Vec<Vec<String>> = slice[..take_n]
        .iter()
        .map(|row| selected_indices.iter().map(|&i| row[i].clone()).collect())
        .collect();

    Ok(StudyTableQueryResult {
        columns: out_columns,
        total_rows,
        matched_rows,
        rows: out_rows,
    })
}

/// Validate structural and cryptographic invariants of a `StudyManifest` (without filesystem access).
pub fn validate_study_manifest(manifest: &StudyManifest) -> EngineResult<()> {
    if manifest.schema_version != STUDY_SCHEMA_VERSION {
        return Err(EngineError::InvalidInput(format!(
            "unsupported study schema_version '{}' (expected '{STUDY_SCHEMA_VERSION}')",
            manifest.schema_version
        )));
    }
    sanitize_study_component(&manifest.study_id)?;

    let mut source_ids = BTreeSet::new();
    for src in &manifest.sources {
        sanitize_study_component(&src.source_id)?;
        if !source_ids.insert(src.source_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate source_id '{}'",
                src.source_id
            )));
        }
        if !src.read_only {
            return Err(EngineError::ForbiddenOperation(format!(
                "source '{}' must remain immutable and read_only = true",
                src.source_id
            )));
        }
        if let Some(um) = src.calibration.um_per_px {
            if !um.is_finite() || um <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "source '{}' has invalid um_per_px {}",
                    src.source_id, um
                )));
            }
        }
        if let Some(vox) = src.calibration.voxel_size_um {
            if vox.iter().any(|&v| !v.is_finite() || v <= 0.0) {
                return Err(EngineError::CalibrationError(format!(
                    "source '{}' has invalid voxel_size_um {:?}",
                    src.source_id, vox
                )));
            }
        }
    }

    let mut mask_ids = BTreeSet::new();
    for m in &manifest.masks {
        sanitize_study_component(&m.mask_id)?;
        if !mask_ids.insert(m.mask_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate mask_id '{}'",
                m.mask_id
            )));
        }
        validate_bundle_relative_path(&m.relative_path, "masks")?;
    }

    let mut table_ids = BTreeSet::new();
    for t in &manifest.tables {
        sanitize_study_component(&t.table_id)?;
        if !table_ids.insert(t.table_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate table_id '{}'",
                t.table_id
            )));
        }
        validate_bundle_relative_path(&t.relative_path, "tables")?;
    }

    let mut export_names = BTreeSet::new();
    for e in &manifest.exports {
        sanitize_study_component(&e.name)?;
        if !export_names.insert(e.name.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate export name '{}'",
                e.name
            )));
        }
        validate_bundle_relative_path(&e.relative_path, "exports")?;
    }

    // Validate provenance DAG node hashes and parent links
    let mut node_ids = BTreeSet::new();
    for node in &manifest.provenance_dag {
        if node.node_id.trim().is_empty() || !node_ids.insert(node.node_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "invalid or duplicate provenance DAG node_id '{}'",
                node.node_id
            )));
        }
        let expected_sha = compute_provenance_node_sha256(
            &node.node_id,
            &node.kind,
            &node.parent_ids,
            &node.params_json,
            &node.output_sha256,
        );
        if node.node_sha256 != expected_sha {
            return Err(EngineError::InvalidInput(format!(
                "provenance DAG node '{}' hash mismatch (expected {}, got {})",
                node.node_id, expected_sha, node.node_sha256
            )));
        }
    }
    for node in &manifest.provenance_dag {
        for pid in &node.parent_ids {
            if !node_ids.contains(pid.as_str()) && !source_ids.contains(pid.as_str()) {
                return Err(EngineError::InvalidInput(format!(
                    "provenance DAG node '{}' references missing parent '{}'",
                    node.node_id, pid
                )));
            }
        }
    }
    Ok(())
}

/// Encode a `StudyMaskPayload` into lossless TIFF bytes via `pixelogy-codecs` and count unique non-zero instances.
pub fn encode_study_mask_tiff(
    payload: &StudyMaskPayload,
) -> EngineResult<(Vec<u8>, StudyMaskEntry)> {
    let clean_id = sanitize_study_component(&payload.mask_id)?;
    let clean_source = sanitize_study_component(&payload.source_id)?;
    let rel_path = format!("masks/{clean_id}.tif");
    let (bytes, width, height, dtype, instance_count) = match &payload.pixels {
        StudyMaskPixels::U8 {
            width,
            height,
            pixels,
        } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .filter(|&n| n > 0)
                .ok_or_else(|| EngineError::InvalidInput("invalid u8 mask dimensions".into()))?;
            if pixels.len() != expected {
                return Err(EngineError::DimensionMismatch {
                    expected: expected.to_string(),
                    actual: pixels.len().to_string(),
                });
            }
            let mut seen = [false; 256];
            for &v in pixels {
                if v > 0 {
                    seen[v as usize] = true;
                }
            }
            let count = seen.iter().filter(|&&b| b).count();
            let desc = format!("Pixelogy Study Mask | id={clean_id} | dtype=u8");
            let tiff = encode_tiff_u8(*width, *height, 1, pixels, Some(&desc)).map_err(|e| {
                EngineError::InvalidInput(format!("mask u8 TIFF encode error: {e}"))
            })?;
            (tiff, *width, *height, StudyMaskDtype::U8, count)
        }
        StudyMaskPixels::U16 {
            width,
            height,
            pixels,
        } => {
            let expected = (*width as usize)
                .checked_mul(*height as usize)
                .filter(|&n| n > 0)
                .ok_or_else(|| EngineError::InvalidInput("invalid u16 mask dimensions".into()))?;
            if pixels.len() != expected {
                return Err(EngineError::DimensionMismatch {
                    expected: expected.to_string(),
                    actual: pixels.len().to_string(),
                });
            }
            let mut unique = BTreeSet::new();
            for &v in pixels {
                if v > 0 {
                    unique.insert(v);
                }
            }
            let desc = format!("Pixelogy Study Mask | id={clean_id} | dtype=u16");
            let tiff = encode_tiff_u16(*width, *height, 1, pixels, Some(&desc)).map_err(|e| {
                EngineError::InvalidInput(format!("mask u16 TIFF encode error: {e}"))
            })?;
            (tiff, *width, *height, StudyMaskDtype::U16, unique.len())
        }
    };

    let sha256 = hash_bytes_sha256(&bytes);
    let blake3 = hash_bytes_blake3(&bytes);
    let entry = StudyMaskEntry {
        mask_id: clean_id,
        source_id: clean_source,
        relative_path: rel_path,
        width,
        height,
        dtype,
        instance_count,
        sha256,
        blake3,
    };
    Ok((bytes, entry))
}

// ---------------------------------------------------------------------------
// 5. Native Atomic Filesystem I/O, Symlink Refusal & End-to-End Integrity Audit
// ---------------------------------------------------------------------------

/// Detailed report produced by `verify_study_integrity`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyIntegrityReport {
    pub valid: bool,
    pub schema_version: String,
    pub study_id: String,
    pub checked_masks: usize,
    pub checked_tables: usize,
    pub checked_exports: usize,
    pub checked_dag_nodes: usize,
    pub provenance_root_verified: bool,
    pub errors: Vec<String>,
}

#[cfg(not(target_arch = "wasm32"))]
mod fs_io {
    use std::fs::{self, File, OpenOptions};
    use std::io::{Read, Write};
    use std::path::Path;
    use std::sync::atomic::{AtomicU64, Ordering};

    use pixelogy_codecs::decode_bytes;

    use super::*;

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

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

    fn refuse_symlink(path: &Path) -> EngineResult<()> {
        match fs::symlink_metadata(path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(EngineError::ForbiddenOperation(format!(
                        "symlink refused inside .pixelogy-study bundle: {}",
                        path.display()
                    )));
                }
                Ok(())
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(e) => Err(EngineError::InvalidInput(format!(
                "failed to inspect metadata for '{}': {e}",
                path.display()
            ))),
        }
    }

    fn read_regular_file_no_symlink(path: &Path) -> EngineResult<Vec<u8>> {
        let meta = fs::symlink_metadata(path).map_err(|e| {
            EngineError::InvalidInput(format!("cannot inspect '{}': {e}", path.display()))
        })?;
        if meta.file_type().is_symlink() {
            return Err(EngineError::ForbiddenOperation(format!(
                "symlink refused inside .pixelogy-study bundle: {}",
                path.display()
            )));
        }
        if !meta.file_type().is_file() {
            return Err(EngineError::InvalidInput(format!(
                "expected regular file inside .pixelogy-study bundle: {}",
                path.display()
            )));
        }
        if meta.len() > MAX_STUDY_FILE_BYTES {
            return Err(EngineError::InvalidInput(format!(
                "study file '{}' ({} bytes) exceeds maximum limit {} bytes",
                path.display(),
                meta.len(),
                MAX_STUDY_FILE_BYTES
            )));
        }
        let file = open_regular_file_nofollow(path).map_err(|e| {
            EngineError::ForbiddenOperation(format!(
                "failed to safely open '{}' (symlink or special file refused): {e}",
                path.display()
            ))
        })?;
        let fmeta = file.metadata().map_err(|e| {
            EngineError::InvalidInput(format!("fstat failed for '{}': {e}", path.display()))
        })?;
        if !fmeta.is_file() {
            return Err(EngineError::ForbiddenOperation(format!(
                "non-regular file refused inside .pixelogy-study bundle: {}",
                path.display()
            )));
        }
        if fmeta.len() > MAX_STUDY_FILE_BYTES {
            return Err(EngineError::InvalidInput(format!(
                "study file '{}' ({} bytes) exceeds maximum limit {} bytes",
                path.display(),
                fmeta.len(),
                MAX_STUDY_FILE_BYTES
            )));
        }
        let mut buf = Vec::with_capacity(fmeta.len().min(64 * 1024 * 1024) as usize);
        file.take(MAX_STUDY_FILE_BYTES.saturating_add(1))
            .read_to_end(&mut buf)
            .map_err(|e| {
                EngineError::InvalidInput(format!("failed to read '{}': {e}", path.display()))
            })?;
        if buf.len() as u64 > MAX_STUDY_FILE_BYTES {
            return Err(EngineError::InvalidInput(format!(
                "study file '{}' exceeded maximum limit {} bytes during read",
                path.display(),
                MAX_STUDY_FILE_BYTES
            )));
        }
        Ok(buf)
    }

    fn ensure_dir_no_symlink(dir: &Path) -> EngineResult<()> {
        refuse_symlink(dir)?;
        if !dir.exists() {
            fs::create_dir_all(dir).map_err(|e| {
                EngineError::InvalidInput(format!(
                    "failed to create directory '{}': {e}",
                    dir.display()
                ))
            })?;
        }
        let meta = fs::symlink_metadata(dir).map_err(|e| {
            EngineError::InvalidInput(format!("failed to stat directory '{}': {e}", dir.display()))
        })?;
        if meta.file_type().is_symlink() || !meta.file_type().is_dir() {
            return Err(EngineError::ForbiddenOperation(format!(
                "study bundle path '{}' must be a real directory (not a symlink or file)",
                dir.display()
            )));
        }
        Ok(())
    }

    /// Atomic write: create sibling temp file (`create_new`), write all bytes, `sync_all`,
    /// `rename` over target, and best-effort fsync parent directory on Unix.
    fn write_file_atomic(target: &Path, bytes: &[u8]) -> EngineResult<()> {
        let parent = target.parent().ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "target path '{}' has no parent directory",
                target.display()
            ))
        })?;
        ensure_dir_no_symlink(parent)?;
        refuse_symlink(target)?;

        let file_name = target
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| EngineError::InvalidInput("invalid target filename".into()))?;
        let pid = std::process::id();
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_path = parent.join(format!(".{file_name}.tmp.{pid}.{seq}"));

        let write_res = (|| -> std::io::Result<()> {
            let mut file = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&tmp_path)?;
            file.write_all(bytes)?;
            file.sync_all()?;
            Ok(())
        })();

        if let Err(e) = write_res {
            let _ = fs::remove_file(&tmp_path);
            return Err(EngineError::InvalidInput(format!(
                "atomic temp write failed for '{}': {e}",
                target.display()
            )));
        }

        if let Err(e) = fs::rename(&tmp_path, target) {
            let _ = fs::remove_file(&tmp_path);
            return Err(EngineError::InvalidInput(format!(
                "atomic rename failed for '{}': {e}",
                target.display()
            )));
        }

        #[cfg(unix)]
        if let Ok(dir_handle) = File::open(parent) {
            let _ = dir_handle.sync_all();
        }
        Ok(())
    }

    /// Persist a complete `.pixelogy-study` bundle atomically (`temp -> fsync -> rename`),
    /// computing and sealing all mask/table/export SHA-256 & BLAKE3 digests and the provenance DAG root.
    pub fn save_study_atomic(dir: &Path, bundle: &StudyBundle) -> EngineResult<StudyManifest> {
        let mut manifest = bundle.manifest.clone();
        manifest.schema_version = STUDY_SCHEMA_VERSION.to_string();
        sanitize_study_component(&manifest.study_id)?;

        // Check root & subdirectories before writing anything
        ensure_dir_no_symlink(dir)?;
        let masks_dir = dir.join("masks");
        let tables_dir = dir.join("tables");
        let exports_dir = dir.join("exports");
        ensure_dir_no_symlink(&masks_dir)?;
        ensure_dir_no_symlink(&tables_dir)?;
        ensure_dir_no_symlink(&exports_dir)?;

        // 1. Encode & atomically write masks
        manifest.masks.clear();
        let mut mask_writes: Vec<(std::path::PathBuf, Vec<u8>)> = Vec::new();
        for mask in &bundle.masks {
            let (tiff_bytes, entry) = encode_study_mask_tiff(mask)?;
            let rel = validate_bundle_relative_path(&entry.relative_path, "masks")?;
            let target = dir.join(&rel);
            refuse_symlink(&target)?;
            mask_writes.push((target, tiff_bytes));
            manifest.masks.push(entry);
        }

        // 2. Encode & atomically write tables
        manifest.tables.clear();
        let mut table_writes: Vec<(std::path::PathBuf, Vec<u8>)> = Vec::new();
        for table in &bundle.tables {
            let clean_id = sanitize_study_component(&table.table_id)?;
            let csv_str = encode_csv(&table.columns, &table.rows)?;
            let csv_bytes = csv_str.into_bytes();
            let sha256 = hash_bytes_sha256(&csv_bytes);
            let blake3 = hash_bytes_blake3(&csv_bytes);
            let rel = format!("tables/{clean_id}.csv");
            let target = dir.join(&rel);
            refuse_symlink(&target)?;
            table_writes.push((target, csv_bytes));
            manifest.tables.push(StudyTableEntry {
                table_id: clean_id,
                name: table.name.clone(),
                relative_path: rel,
                columns: table.columns.clone(),
                row_count: table.rows.len(),
                sha256,
                blake3,
            });
        }

        // 3. Validate & prepare export artifacts
        manifest.exports.clear();
        let mut export_writes: Vec<(std::path::PathBuf, Vec<u8>)> = Vec::new();
        for exp in &bundle.exports {
            let clean_name = sanitize_study_component(&exp.name)?;
            let rel = format!("exports/{clean_name}");
            let target = dir.join(&rel);
            refuse_symlink(&target)?;
            let sha256 = hash_bytes_sha256(&exp.bytes);
            let blake3 = hash_bytes_blake3(&exp.bytes);
            export_writes.push((target, exp.bytes.clone()));
            manifest.exports.push(StudyExportEntry {
                name: clean_name,
                relative_path: rel,
                media_type: exp.media_type.clone(),
                byte_len: exp.bytes.len() as u64,
                sha256,
                blake3,
            });
        }

        // 4. Seal provenance root and validate complete manifest BEFORE committing to disk
        manifest.provenance_root_sha256 = compute_study_provenance_root(&manifest);
        validate_study_manifest(&manifest)?;

        let manifest_json = serde_json::to_vec_pretty(&manifest).map_err(|e| {
            EngineError::InvalidInput(format!("failed to serialize study.json: {e}"))
        })?;

        // 5. Commit payload files atomically, then study.json last
        for (path, bytes) in mask_writes {
            write_file_atomic(&path, &bytes)?;
        }
        for (path, bytes) in table_writes {
            write_file_atomic(&path, &bytes)?;
        }
        for (path, bytes) in export_writes {
            write_file_atomic(&path, &bytes)?;
        }
        write_file_atomic(&dir.join("study.json"), &manifest_json)?;

        Ok(manifest)
    }

    /// Load and validate `study.json` from a `.pixelogy-study` workspace directory (refusing symlinks).
    pub fn load_study(dir: &Path) -> EngineResult<StudyManifest> {
        let dir_meta = fs::symlink_metadata(dir).map_err(|e| {
            EngineError::InvalidInput(format!("cannot access study dir '{}': {e}", dir.display()))
        })?;
        if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
            return Err(EngineError::ForbiddenOperation(format!(
                "study bundle path '{}' must be a regular directory (symlinks refused)",
                dir.display()
            )));
        }
        let manifest_bytes = read_regular_file_no_symlink(&dir.join("study.json"))?;
        let manifest: StudyManifest = serde_json::from_slice(&manifest_bytes).map_err(|e| {
            EngineError::InvalidInput(format!("invalid study.json in '{}': {e}", dir.display()))
        })?;
        validate_study_manifest(&manifest)?;
        Ok(manifest)
    }

    /// Perform a full cryptographic, structural, and symlink-safety verification of a `.pixelogy-study` bundle.
    pub fn verify_study_integrity(dir: &Path) -> EngineResult<StudyIntegrityReport> {
        let manifest = load_study(dir)?;
        let mut errors = Vec::new();
        let mut symlinked_subdirs = BTreeSet::new();

        for sub in ["masks", "tables", "exports"] {
            let sub_path = dir.join(sub);
            if let Err(e) = refuse_symlink(&sub_path) {
                symlinked_subdirs.insert(sub);
                errors.push(e.to_string());
            }
        }

        // Verify provenance root
        let expected_root = compute_study_provenance_root(&manifest);
        let provenance_root_verified = manifest.provenance_root_sha256 == expected_root;
        if !provenance_root_verified {
            errors.push(format!(
                "provenance_root_sha256 mismatch (expected {expected_root}, found {})",
                manifest.provenance_root_sha256
            ));
        }

        // Verify masks (skip completely if `masks/` itself is a symlink)
        let mut checked_masks = 0usize;
        if !symlinked_subdirs.contains("masks") {
            for m in &manifest.masks {
                checked_masks += 1;
                let rel = match validate_bundle_relative_path(&m.relative_path, "masks") {
                    Ok(r) => r,
                    Err(e) => {
                        errors.push(e.to_string());
                        continue;
                    }
                };
                let path = dir.join(&rel);
                let bytes = match read_regular_file_no_symlink(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        errors.push(format!("mask '{}': {e}", m.mask_id));
                        continue;
                    }
                };
                let sha = hash_bytes_sha256(&bytes);
                let b3 = hash_bytes_blake3(&bytes);
                if sha != m.sha256 {
                    errors.push(format!(
                        "mask '{}' sha256 mismatch (expected {}, got {sha})",
                        m.mask_id, m.sha256
                    ));
                }
                if b3 != m.blake3 {
                    errors.push(format!(
                        "mask '{}' blake3 mismatch (expected {}, got {b3})",
                        m.mask_id, m.blake3
                    ));
                }
                match decode_bytes(&bytes, Some(&rel)) {
                    Ok(decoded) => {
                        if let Some(plane) = decoded.planes.first() {
                            if plane.width != m.width || plane.height != m.height {
                                errors.push(format!(
                                    "mask '{}' decoded dimensions {}x{} != manifest {}x{}",
                                    m.mask_id, plane.width, plane.height, m.width, m.height
                                ));
                            }
                        } else {
                            errors.push(format!(
                                "mask '{}' TIFF decoded with zero planes",
                                m.mask_id
                            ));
                        }
                    }
                    Err(e) => {
                        errors.push(format!("mask '{}' TIFF decode failed: {e}", m.mask_id));
                    }
                }
            }
        }

        // Verify tables (skip completely if `tables/` itself is a symlink)
        let mut checked_tables = 0usize;
        if !symlinked_subdirs.contains("tables") {
            for t in &manifest.tables {
                checked_tables += 1;
                let rel = match validate_bundle_relative_path(&t.relative_path, "tables") {
                    Ok(r) => r,
                    Err(e) => {
                        errors.push(e.to_string());
                        continue;
                    }
                };
                let path = dir.join(&rel);
                let bytes = match read_regular_file_no_symlink(&path) {
                    Ok(b) => b,
                    Err(e) => {
                        errors.push(format!("table '{}': {e}", t.table_id));
                        continue;
                    }
                };
                let sha = hash_bytes_sha256(&bytes);
                let b3 = hash_bytes_blake3(&bytes);
                if sha != t.sha256 {
                    errors.push(format!(
                        "table '{}' sha256 mismatch (expected {}, got {sha})",
                        t.table_id, t.sha256
                    ));
                }
                if b3 != t.blake3 {
                    errors.push(format!(
                        "table '{}' blake3 mismatch (expected {}, got {b3})",
                        t.table_id, t.blake3
                    ));
                }
                match std::str::from_utf8(&bytes)
                    .ok()
                    .and_then(|s| parse_csv(s).ok())
                {
                    Some((cols, rows)) => {
                        if cols != t.columns {
                            errors.push(format!("table '{}' column header mismatch", t.table_id));
                        }
                        if rows.len() != t.row_count {
                            errors.push(format!(
                                "table '{}' row_count mismatch (expected {}, got {})",
                                t.table_id,
                                t.row_count,
                                rows.len()
                            ));
                        }
                    }
                    None => {
                        errors.push(format!(
                            "table '{}' is not valid UTF-8 RFC-4180 CSV",
                            t.table_id
                        ));
                    }
                }
            }
        }

        // Verify exports (skip completely if `exports/` itself is a symlink)
        let mut checked_exports = 0usize;
        if !symlinked_subdirs.contains("exports") {
            for e in &manifest.exports {
                checked_exports += 1;
                let rel = match validate_bundle_relative_path(&e.relative_path, "exports") {
                    Ok(r) => r,
                    Err(err) => {
                        errors.push(err.to_string());
                        continue;
                    }
                };
                let path = dir.join(&rel);
                let bytes = match read_regular_file_no_symlink(&path) {
                    Ok(b) => b,
                    Err(err) => {
                        errors.push(format!("export '{}': {err}", e.name));
                        continue;
                    }
                };
                if (bytes.len() as u64) != e.byte_len {
                    errors.push(format!(
                        "export '{}' byte_len mismatch (expected {}, got {})",
                        e.name,
                        e.byte_len,
                        bytes.len()
                    ));
                }
                let sha = hash_bytes_sha256(&bytes);
                let b3 = hash_bytes_blake3(&bytes);
                if sha != e.sha256 {
                    errors.push(format!(
                        "export '{}' sha256 mismatch (expected {}, got {sha})",
                        e.name, e.sha256
                    ));
                }
                if b3 != e.blake3 {
                    errors.push(format!(
                        "export '{}' blake3 mismatch (expected {}, got {b3})",
                        e.name, e.blake3
                    ));
                }
            }
        }

        Ok(StudyIntegrityReport {
            valid: errors.is_empty(),
            schema_version: manifest.schema_version,
            study_id: manifest.study_id,
            checked_masks,
            checked_tables,
            checked_exports,
            checked_dag_nodes: manifest.provenance_dag.len(),
            provenance_root_verified,
            errors,
        })
    }

    /// Query a CSV measurement table stored inside a `.pixelogy-study` directory after verifying
    /// path safety, symlink refusal, and exact SHA-256 integrity.
    pub fn query_study_table(
        dir: &Path,
        table_id: &str,
        query: &StudyTableQuery,
    ) -> EngineResult<StudyTableQueryResult> {
        let clean_id = sanitize_study_component(table_id)?;
        let manifest = load_study(dir)?;
        let entry = manifest
            .tables
            .iter()
            .find(|t| t.table_id == clean_id)
            .ok_or_else(|| {
                EngineError::InvalidInput(format!("table '{}' not found in study", clean_id))
            })?;
        let rel = validate_bundle_relative_path(&entry.relative_path, "tables")?;
        refuse_symlink(&dir.join("tables"))?;
        let bytes = read_regular_file_no_symlink(&dir.join(&rel))?;
        let sha = hash_bytes_sha256(&bytes);
        if sha != entry.sha256 {
            return Err(EngineError::InvalidInput(format!(
                "table '{}' failed SHA-256 integrity check before query",
                clean_id
            )));
        }
        let csv_text = std::str::from_utf8(&bytes).map_err(|e| {
            EngineError::InvalidInput(format!("table '{}' is not valid UTF-8: {e}", clean_id))
        })?;

        let mut merged_query = query.clone();
        if query.apply_manifest_active_gates {
            let mut combined: Vec<StudyGate> = manifest
                .active_gates
                .iter()
                .filter(|g| g.enabled && g.table_id == clean_id)
                .cloned()
                .collect();
            combined.extend(query.gates.iter().cloned());
            merged_query.gates = combined;
        }
        query_study_table_csv(csv_text, &merged_query)
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub use fs_io::{load_study, query_study_table, save_study_atomic, verify_study_integrity};
