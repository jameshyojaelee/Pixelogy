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
use rand_chacha::rand_core::SeedableRng;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_fabs, det_sqrt, deterministic_shuffle, mad_sigma_f64, mean_std_f64, median_f64, ChaCha8Rng,
    NeumaierSum,
};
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blinding_state: Option<StudyBlindingState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub annotation_log: Option<AnnotationOpLog>,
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
            blinding_state: None,
            annotation_log: None,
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

    // Backwards-compatible v1 extension sealing: omitted when None so existing v1 roots are
    // 0-bit identical, and cryptographically bound whenever blinding or CRDT logs are attached.
    if let Some(ref blinding) = manifest.blinding_state {
        update_len_prefixed_str(&mut hasher, "pixelogy-study-blinding-root-v1");
        update_len_prefixed_str(&mut hasher, &blinding.blinding_manifest_sha256);
    }
    if let Some(ref log) = manifest.annotation_log {
        update_len_prefixed_str(&mut hasher, "pixelogy-study-annotation-log-root-v1");
        update_len_prefixed_str(&mut hasher, &log.log_root_sha256);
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
    if let Some(ref blinding) = manifest.blinding_state {
        validate_blinding_state(blinding)?;
    }
    if let Some(ref log) = manifest.annotation_log {
        validate_annotation_log(log)?;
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

// ---------------------------------------------------------------------------
// 6. Cryptographic Study Blinding (BLAKE3 Keyed Stream + MAC + ChaCha8 Opaque IDs)
// ---------------------------------------------------------------------------

/// Cryptographic scheme tag for authenticated study blinding.
pub const BLINDING_SCHEME_V1: &str = "blake3-xof-etm-chacha8-v1";

/// Key-stretching rounds applied to `(passphrase_or_key, salt, seed)` via BLAKE3 keyed hashing.
const BLINDING_KDF_ROUNDS: u32 = 1024;

/// Unblinded sample identity metadata before cryptographic blinding.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindingSampleInput {
    /// Unique study sample/source identifier (validated by `sanitize_study_component`).
    pub sample_key: String,
    /// Original raw filename or acquisition path to scrub during blinded analysis.
    pub original_filename: String,
    /// Experimental condition / treatment label to scrub.
    pub condition_label: String,
    /// Biological replicate identifier (e.g., donor / mouse / batch).
    pub biological_replicate_id: String,
    /// Optional plate well identifier (e.g., `B04`) to scrub.
    #[serde(default)]
    pub well_id: Option<String>,
    /// Optional additional identifying metadata key-value pairs to scrub.
    #[serde(default)]
    pub extra_metadata: BTreeMap<String, String>,
}

/// Public blinded sample descriptor exposed during blinded analysis (contains zero identifying text).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindedSampleEntry {
    /// Deterministic salted opaque identifier (`Sample_01..Sample_N`).
    pub opaque_id: String,
    /// Keyed salted SHA-256 commitment to the scrubbed sample record.
    pub record_commitment_sha256: String,
}

/// Restored mapping between an opaque blinded ID and the original unblinded sample metadata.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnblindedSampleMapping {
    pub opaque_id: String,
    pub sample_key: String,
    pub original_filename: String,
    pub condition_label: String,
    pub biological_replicate_id: String,
    #[serde(default)]
    pub well_id: Option<String>,
    #[serde(default)]
    pub extra_metadata: BTreeMap<String, String>,
    pub record_commitment_sha256: String,
}

/// Authenticated encrypted study blinding state persisted inside `.pixelogy-study`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StudyBlindingState {
    pub scheme: String,
    pub seed: u64,
    pub sample_count: usize,
    pub salt_hex: String,
    pub blinded_samples: Vec<BlindedSampleEntry>,
    pub ciphertext_hex: String,
    pub mac_tag_hex: String,
    pub blinding_manifest_sha256: String,
}

/// Cryptographic audit receipt returned when a blinded study is successfully verified & unblinded.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BlindingAuditReceipt {
    pub blinded_verified: bool,
    pub sample_count: usize,
    pub unblinded_at_hash: String,
    pub methods_statement: String,
}

/// Complete output of `unblind_study`: deterministic restored mappings plus signed audit receipt.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UnblindedStudyResult {
    pub mappings: Vec<UnblindedSampleMapping>,
    pub receipt: BlindingAuditReceipt,
}

struct BlindingSubkeys {
    enc_key: [u8; 32],
    mac_key: [u8; 32],
    perm_seed: [u8; 32],
    commit_key: [u8; 32],
}

fn hex_to_bytes(hex: &str) -> EngineResult<Vec<u8>> {
    if hex.len() % 2 != 0 {
        return Err(EngineError::InvalidInput(
            "hex string must have even length".into(),
        ));
    }
    let bytes = hex.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let hi = decode_hex_nibble(pair[0])?;
        let lo = decode_hex_nibble(pair[1])?;
        out.push((hi << 4) | lo);
    }
    Ok(out)
}

fn decode_hex_nibble(b: u8) -> EngineResult<u8> {
    match b {
        b'0'..=b'9' => Ok(b - b'0'),
        b'a'..=b'f' => Ok(b - b'a' + 10),
        b'A'..=b'F' => Ok(b - b'A' + 10),
        _ => Err(EngineError::InvalidInput(format!(
            "invalid hexadecimal byte 0x{b:02x}"
        ))),
    }
}

fn constant_time_eq_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn update_b3_len_prefixed(hasher: &mut blake3::Hasher, bytes: &[u8]) {
    hasher.update(&(bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn derive_blinding_salt(
    sorted_samples: &[BlindingSampleInput],
    passphrase_or_key: &str,
    seed: u64,
) -> [u8; 32] {
    let mut h = blake3::Hasher::new_derive_key("pixelogy-study-blinding-salt-v1");
    h.update(&seed.to_le_bytes());
    update_b3_len_prefixed(&mut h, passphrase_or_key.as_bytes());
    h.update(&(sorted_samples.len() as u64).to_le_bytes());
    for s in sorted_samples {
        update_b3_len_prefixed(&mut h, s.sample_key.as_bytes());
        update_b3_len_prefixed(&mut h, s.original_filename.as_bytes());
        update_b3_len_prefixed(&mut h, s.condition_label.as_bytes());
        update_b3_len_prefixed(&mut h, s.biological_replicate_id.as_bytes());
        match &s.well_id {
            Some(w) => {
                h.update(&[1u8]);
                update_b3_len_prefixed(&mut h, w.as_bytes());
            }
            None => {
                h.update(&[0u8]);
            }
        }
        h.update(&(s.extra_metadata.len() as u64).to_le_bytes());
        for (k, v) in &s.extra_metadata {
            update_b3_len_prefixed(&mut h, k.as_bytes());
            update_b3_len_prefixed(&mut h, v.as_bytes());
        }
    }
    *h.finalize().as_bytes()
}

fn derive_blinding_subkeys(
    passphrase_or_key: &str,
    salt: &[u8; 32],
    seed: u64,
) -> BlindingSubkeys {
    let mut ikm = Vec::with_capacity(passphrase_or_key.len() + 48);
    ikm.extend_from_slice(&(passphrase_or_key.len() as u64).to_le_bytes());
    ikm.extend_from_slice(passphrase_or_key.as_bytes());
    ikm.extend_from_slice(salt);
    ikm.extend_from_slice(&seed.to_le_bytes());

    let mut stretched = blake3::derive_key("pixelogy-study-blinding-master-v1", &ikm);
    for round in 0..BLINDING_KDF_ROUNDS {
        let mut h = blake3::Hasher::new_keyed(&stretched);
        h.update(salt);
        h.update(&round.to_le_bytes());
        stretched = *h.finalize().as_bytes();
    }

    BlindingSubkeys {
        enc_key: blake3::derive_key("pixelogy-study-blinding-enc-key-v1", &stretched),
        mac_key: blake3::derive_key("pixelogy-study-blinding-mac-key-v1", &stretched),
        perm_seed: blake3::derive_key("pixelogy-study-blinding-perm-seed-v1", &stretched),
        commit_key: blake3::derive_key("pixelogy-study-blinding-commit-key-v1", &stretched),
    }
}

fn compute_sample_record_commitment(
    commit_key: &[u8; 32],
    opaque_id: &str,
    sample: &BlindingSampleInput,
) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, "pixelogy-study-blinding-record-commit-v1");
    hasher.update(commit_key);
    update_len_prefixed_str(&mut hasher, opaque_id);
    update_len_prefixed_str(&mut hasher, &sample.sample_key);
    update_len_prefixed_str(&mut hasher, &sample.original_filename);
    update_len_prefixed_str(&mut hasher, &sample.condition_label);
    update_len_prefixed_str(&mut hasher, &sample.biological_replicate_id);
    match &sample.well_id {
        Some(w) => {
            hasher.update([1u8]);
            update_len_prefixed_str(&mut hasher, w);
        }
        None => {
            hasher.update([0u8]);
        }
    }
    hasher.update((sample.extra_metadata.len() as u64).to_le_bytes());
    for (k, v) in &sample.extra_metadata {
        update_len_prefixed_str(&mut hasher, k);
        update_len_prefixed_str(&mut hasher, v);
    }
    bytes_to_hex(hasher.finalize().as_slice())
}

fn compute_blinding_mac_tag(
    mac_key: &[u8; 32],
    scheme: &str,
    seed: u64,
    salt: &[u8; 32],
    blinded_samples: &[BlindedSampleEntry],
    ciphertext: &[u8],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new_keyed(mac_key);
    update_b3_len_prefixed(&mut h, b"pixelogy-study-blinding-mac-v1");
    update_b3_len_prefixed(&mut h, scheme.as_bytes());
    h.update(&seed.to_le_bytes());
    h.update(salt);
    h.update(&(blinded_samples.len() as u64).to_le_bytes());
    for entry in blinded_samples {
        update_b3_len_prefixed(&mut h, entry.opaque_id.as_bytes());
        update_b3_len_prefixed(&mut h, entry.record_commitment_sha256.as_bytes());
    }
    update_b3_len_prefixed(&mut h, ciphertext);
    *h.finalize().as_bytes()
}

fn xor_blake3_keystream(enc_key: &[u8; 32], salt: &[u8; 32], seed: u64, data: &[u8]) -> Vec<u8> {
    let mut xof = blake3::Hasher::new_keyed(enc_key);
    xof.update(b"pixelogy-study-blinding-xof-stream-v1");
    xof.update(salt);
    xof.update(&seed.to_le_bytes());
    let mut out = vec![0u8; data.len()];
    xof.finalize_xof().fill(&mut out);
    for (o, &d) in out.iter_mut().zip(data.iter()) {
        *o ^= d;
    }
    out
}

/// Compute the public canonical SHA-256 digest sealing a `StudyBlindingState` manifest.
pub fn compute_blinding_manifest_sha256(state: &StudyBlindingState) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, "pixelogy-study-blinding-manifest-v1");
    update_len_prefixed_str(&mut hasher, &state.scheme);
    hasher.update(state.seed.to_le_bytes());
    hasher.update((state.sample_count as u64).to_le_bytes());
    update_len_prefixed_str(&mut hasher, &state.salt_hex);
    hasher.update((state.blinded_samples.len() as u64).to_le_bytes());
    for entry in &state.blinded_samples {
        update_len_prefixed_str(&mut hasher, &entry.opaque_id);
        update_len_prefixed_str(&mut hasher, &entry.record_commitment_sha256);
    }
    update_len_prefixed_str(&mut hasher, &state.ciphertext_hex);
    update_len_prefixed_str(&mut hasher, &state.mac_tag_hex);
    bytes_to_hex(hasher.finalize().as_slice())
}

/// Validate public structural and hash invariants of a `StudyBlindingState` without needing the key.
pub fn validate_blinding_state(state: &StudyBlindingState) -> EngineResult<()> {
    if state.scheme != BLINDING_SCHEME_V1 {
        return Err(EngineError::InvalidInput(format!(
            "unsupported blinding scheme '{}' (expected '{BLINDING_SCHEME_V1}')",
            state.scheme
        )));
    }
    if state.sample_count == 0 || state.blinded_samples.len() != state.sample_count {
        return Err(EngineError::InvalidInput(format!(
            "blinding sample_count ({}) does not match blinded_samples len ({})",
            state.sample_count,
            state.blinded_samples.len()
        )));
    }
    let salt = hex_to_bytes(&state.salt_hex)?;
    if salt.len() != 32 {
        return Err(EngineError::InvalidInput(format!(
            "blinding salt must be 32 bytes (got {})",
            salt.len()
        )));
    }
    let mac = hex_to_bytes(&state.mac_tag_hex)?;
    if mac.len() != 32 {
        return Err(EngineError::InvalidInput(format!(
            "blinding MAC tag must be 32 bytes (got {})",
            mac.len()
        )));
    }
    let ct = hex_to_bytes(&state.ciphertext_hex)?;
    if ct.is_empty() {
        return Err(EngineError::InvalidInput(
            "blinding ciphertext must not be empty".into(),
        ));
    }
    let mut seen_opaque = BTreeSet::new();
    for entry in &state.blinded_samples {
        sanitize_study_component(&entry.opaque_id)?;
        if !seen_opaque.insert(entry.opaque_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate blinded opaque_id '{}'",
                entry.opaque_id
            )));
        }
    }
    let expected_manifest_sha = compute_blinding_manifest_sha256(state);
    if state.blinding_manifest_sha256 != expected_manifest_sha {
        return Err(EngineError::ForbiddenOperation(format!(
            "blinding_manifest_sha256 mismatch: blinded manifest was tampered (expected {expected_manifest_sha}, got {})",
            state.blinding_manifest_sha256
        )));
    }
    Ok(())
}

/// Cryptographically blind study samples by assigning deterministic salted opaque IDs
/// (`Sample_01..Sample_N` via `ChaCha8Rng`), scrubbing filenames/condition labels/well IDs into a
/// BLAKE3-XOF authenticated encrypted payload with MAC tag, and sealing `blinding_manifest_sha256`.
pub fn blind_study(
    samples: &[BlindingSampleInput],
    passphrase_or_key: &str,
    seed: u64,
) -> EngineResult<StudyBlindingState> {
    if samples.is_empty() {
        return Err(EngineError::EmptyData(
            "cannot blind an empty sample cohort".into(),
        ));
    }
    if passphrase_or_key.trim().is_empty() {
        return Err(EngineError::InvalidInput(
            "blinding passphrase_or_key must not be empty".into(),
        ));
    }

    let mut seen_keys = BTreeSet::new();
    let mut sorted_samples = Vec::with_capacity(samples.len());
    for s in samples {
        let clean_key = sanitize_study_component(&s.sample_key)?;
        if !seen_keys.insert(clean_key.clone()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate sample_key '{}' in blinding input",
                s.sample_key
            )));
        }
        let mut cloned = s.clone();
        cloned.sample_key = clean_key;
        sorted_samples.push(cloned);
    }
    sorted_samples.sort_by(|a, b| a.sample_key.cmp(&b.sample_key));

    let salt = derive_blinding_salt(&sorted_samples, passphrase_or_key, seed);
    let keys = derive_blinding_subkeys(passphrase_or_key, &salt, seed);

    let mut perm_indices: Vec<usize> = (0..sorted_samples.len()).collect();
    let mut rng = ChaCha8Rng::from_seed(keys.perm_seed);
    deterministic_shuffle(&mut rng, &mut perm_indices);

    let n = sorted_samples.len();
    let pad_width = n.to_string().len().max(2);
    let mut blinded_samples = Vec::with_capacity(n);
    let mut mappings = Vec::with_capacity(n);

    for (blinded_pos, &orig_idx) in perm_indices.iter().enumerate() {
        let sample = &sorted_samples[orig_idx];
        let opaque_id = format!("Sample_{:0width$}", blinded_pos + 1, width = pad_width);
        let commitment = compute_sample_record_commitment(&keys.commit_key, &opaque_id, sample);
        blinded_samples.push(BlindedSampleEntry {
            opaque_id: opaque_id.clone(),
            record_commitment_sha256: commitment.clone(),
        });
        mappings.push(UnblindedSampleMapping {
            opaque_id,
            sample_key: sample.sample_key.clone(),
            original_filename: sample.original_filename.clone(),
            condition_label: sample.condition_label.clone(),
            biological_replicate_id: sample.biological_replicate_id.clone(),
            well_id: sample.well_id.clone(),
            extra_metadata: sample.extra_metadata.clone(),
            record_commitment_sha256: commitment,
        });
    }

    let plaintext = serde_json::to_vec(&mappings).map_err(|e| {
        EngineError::InvalidInput(format!("failed to serialize blinding payload: {e}"))
    })?;
    let ciphertext = xor_blake3_keystream(&keys.enc_key, &salt, seed, &plaintext);
    let mac_tag = compute_blinding_mac_tag(
        &keys.mac_key,
        BLINDING_SCHEME_V1,
        seed,
        &salt,
        &blinded_samples,
        &ciphertext,
    );

    let mut state = StudyBlindingState {
        scheme: BLINDING_SCHEME_V1.to_string(),
        seed,
        sample_count: n,
        salt_hex: bytes_to_hex(&salt),
        blinded_samples,
        ciphertext_hex: bytes_to_hex(&ciphertext),
        mac_tag_hex: bytes_to_hex(&mac_tag),
        blinding_manifest_sha256: String::new(),
    };
    state.blinding_manifest_sha256 = compute_blinding_manifest_sha256(&state);
    Ok(state)
}

/// Authenticate and unblind a `StudyBlindingState`, rejecting wrong keys or tampered payloads,
/// restoring deterministic sample/condition/replicate mappings, and emitting a `BlindingAuditReceipt`.
pub fn unblind_study(
    blinded_state: &StudyBlindingState,
    passphrase_or_key: &str,
) -> EngineResult<UnblindedStudyResult> {
    if passphrase_or_key.trim().is_empty() {
        return Err(EngineError::InvalidInput(
            "unblinding passphrase_or_key must not be empty".into(),
        ));
    }
    validate_blinding_state(blinded_state)?;

    let salt_vec = hex_to_bytes(&blinded_state.salt_hex)?;
    let mut salt = [0u8; 32];
    salt.copy_from_slice(&salt_vec);

    let stored_mac = hex_to_bytes(&blinded_state.mac_tag_hex)?;
    let ciphertext = hex_to_bytes(&blinded_state.ciphertext_hex)?;

    let keys = derive_blinding_subkeys(passphrase_or_key, &salt, blinded_state.seed);
    let expected_mac = compute_blinding_mac_tag(
        &keys.mac_key,
        &blinded_state.scheme,
        blinded_state.seed,
        &salt,
        &blinded_state.blinded_samples,
        &ciphertext,
    );
    if !constant_time_eq_bytes(&stored_mac, &expected_mac) {
        return Err(EngineError::ForbiddenOperation(
            "blinding MAC authentication failed: invalid passphrase/key or tampered blinded state"
                .into(),
        ));
    }

    let plaintext = xor_blake3_keystream(&keys.enc_key, &salt, blinded_state.seed, &ciphertext);
    let mappings: Vec<UnblindedSampleMapping> =
        serde_json::from_slice(&plaintext).map_err(|e| {
            EngineError::ForbiddenOperation(format!(
                "blinding payload failed canonical JSON verification after MAC check: {e}"
            ))
        })?;

    if mappings.len() != blinded_state.blinded_samples.len() {
        return Err(EngineError::ForbiddenOperation(
            "unblinded mapping count does not match blinded manifest".into(),
        ));
    }
    for (entry, mapping) in blinded_state.blinded_samples.iter().zip(mappings.iter()) {
        if entry.opaque_id != mapping.opaque_id
            || entry.record_commitment_sha256 != mapping.record_commitment_sha256
        {
            return Err(EngineError::ForbiddenOperation(format!(
                "record commitment mismatch for opaque_id '{}'",
                entry.opaque_id
            )));
        }
        let sample_input = BlindingSampleInput {
            sample_key: mapping.sample_key.clone(),
            original_filename: mapping.original_filename.clone(),
            condition_label: mapping.condition_label.clone(),
            biological_replicate_id: mapping.biological_replicate_id.clone(),
            well_id: mapping.well_id.clone(),
            extra_metadata: mapping.extra_metadata.clone(),
        };
        let recomputed_commit =
            compute_sample_record_commitment(&keys.commit_key, &mapping.opaque_id, &sample_input);
        if recomputed_commit != mapping.record_commitment_sha256 {
            return Err(EngineError::ForbiddenOperation(format!(
                "recomputed salted commitment mismatch for '{}'",
                mapping.opaque_id
            )));
        }
    }

    let mut receipt_hasher = Sha256::new();
    update_len_prefixed_str(&mut receipt_hasher, "pixelogy-study-unblind-receipt-v1");
    update_len_prefixed_str(&mut receipt_hasher, &blinded_state.blinding_manifest_sha256);
    receipt_hasher.update((mappings.len() as u64).to_le_bytes());
    for m in &mappings {
        update_len_prefixed_str(&mut receipt_hasher, &m.opaque_id);
        update_len_prefixed_str(&mut receipt_hasher, &m.sample_key);
        update_len_prefixed_str(&mut receipt_hasher, &m.condition_label);
        update_len_prefixed_str(&mut receipt_hasher, &m.biological_replicate_id);
        update_len_prefixed_str(&mut receipt_hasher, &m.record_commitment_sha256);
    }
    let unblinded_at_hash = bytes_to_hex(receipt_hasher.finalize().as_slice());

    let n = mappings.len();
    let pad_width = n.to_string().len().max(2);
    let last_opaque = format!("Sample_{:0width$}", n, width = pad_width);
    let methods_statement = format!(
        "Study samples (n = {n}) were cryptographically blinded prior to image analysis via deterministic ChaCha8 opaque ID permutation (Sample_{:0width$}..{last_opaque}) and BLAKE3-keyed authenticated encryption ({BLINDING_SCHEME_V1}; manifest SHA-256: {}). Upon unblinding, zero-tamper manifest integrity, BLAKE3 MAC authentication, and per-sample salted commitments were verified (audit receipt SHA-256: {unblinded_at_hash}).",
        1,
        blinded_state.blinding_manifest_sha256,
        width = pad_width
    );

    Ok(UnblindedStudyResult {
        mappings,
        receipt: BlindingAuditReceipt {
            blinded_verified: true,
            sample_count: n,
            unblinded_at_hash,
            methods_statement,
        },
    })
}

// ---------------------------------------------------------------------------
// 7. Objective "Representative Image" Picker & Cherry-Pick Auditor
// ---------------------------------------------------------------------------

/// Robust MAD-SD outlier threshold above which a manually chosen representative FOV triggers a
/// cherry-picking disclosure warning (`> 1.5 SD`).
pub const CHERRY_PICK_OUTLIER_THRESHOLD_SD: f64 = 1.5;

/// Small scale floor preventing division by zero when `mad_sigma == 0.0`.
pub const REPRESENTATIVE_SCALE_EPS: f64 = 1e-12;

/// Quantitative metric record for a single field of view (FOV) within a study cohort.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FovMetricRecord {
    pub fov_id: String,
    pub condition: String,
    pub biological_replicate_id: String,
    pub primary_metric_value: f64,
}

/// Per-biological-replicate robust & classical summary statistics within a condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReplicateMetricSummary {
    pub condition: String,
    pub biological_replicate_id: String,
    pub fov_count: usize,
    pub median: f64,
    pub mad_sigma: f64,
    pub mean: f64,
    pub std_dev: f64,
}

/// Single FOV ranked by proximity to its condition median (`|val - median| / max(mad_sigma, eps)`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedFovRecord {
    /// 1-based proximity rank within the condition (`1` = exact closest to median).
    pub rank: usize,
    pub fov_id: String,
    pub condition: String,
    pub biological_replicate_id: String,
    pub primary_metric_value: f64,
    pub abs_deviation_from_condition_median: f64,
    pub robust_z_score: f64,
    pub replicate_median: f64,
    pub replicate_mad_sigma: f64,
    pub replicate_robust_z_score: f64,
    pub percentile_rank: f64,
    pub is_outlier: bool,
}

/// Objective representative selection & distribution summary for one experimental condition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConditionRepresentativeSummary {
    pub condition: String,
    pub fov_count: usize,
    pub replicate_count: usize,
    pub condition_median: f64,
    pub condition_mad_sigma: f64,
    pub condition_mean: f64,
    pub condition_std: f64,
    pub replicate_medians_median: f64,
    pub replicates: Vec<ReplicateMetricSummary>,
    pub ranked_fovs: Vec<RankedFovRecord>,
    pub selected_representative: RankedFovRecord,
}

/// Cohort-wide objective representative FOV selection report across all conditions.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ObjectiveRepresentativeReport {
    pub total_fovs: usize,
    pub condition_count: usize,
    pub outlier_threshold_sd: f64,
    pub conditions: Vec<ConditionRepresentativeSummary>,
}

/// Audit report evaluating whether a user-chosen representative FOV is objectively representative
/// or a `> 1.5 SD` cherry-picked outlier.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RepresentativeAuditReport {
    pub selected_fov_id: String,
    pub condition: String,
    pub biological_replicate_id: String,
    pub selected_value: f64,
    pub condition_median: f64,
    pub condition_mad_sigma: f64,
    pub robust_z_score: f64,
    pub classical_z_score: Option<f64>,
    pub selected_rank: usize,
    pub total_condition_fovs: usize,
    pub recommended_fov_id: String,
    pub recommended_value: f64,
    pub outlier_threshold_sd: f64,
    pub cherry_pick_warning: bool,
    pub warning_message: Option<String>,
}

fn empirical_midrank_percentile(values: &[f64], target: f64) -> f64 {
    if values.len() <= 1 {
        return 50.0;
    }
    let below = values.iter().filter(|&&v| v < target).count();
    let equal = values.iter().filter(|&&v| v == target).count();
    let mid_pos = (below as f64) + 0.5 * (equal.saturating_sub(1) as f64);
    (100.0 * mid_pos / ((values.len() - 1) as f64)).clamp(0.0, 100.0)
}

/// Compute per-replicate and per-condition median & `mad_sigma_f64`, rank every FOV by
/// `|val - median| / max(mad_sigma, eps)`, and select the exact closest-to-median objective
/// representative FOV for each experimental condition.
pub fn select_objective_representative_fovs(
    cohort: &[FovMetricRecord],
) -> EngineResult<ObjectiveRepresentativeReport> {
    if cohort.is_empty() {
        return Err(EngineError::EmptyData(
            "cannot select representative FOVs from an empty cohort".into(),
        ));
    }

    let mut seen_fovs = BTreeSet::new();
    let mut by_condition: BTreeMap<&str, Vec<&FovMetricRecord>> = BTreeMap::new();
    for rec in cohort {
        if rec.fov_id.trim().is_empty() {
            return Err(EngineError::InvalidInput("fov_id must not be empty".into()));
        }
        if rec.condition.trim().is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "condition for fov '{}' must not be empty",
                rec.fov_id
            )));
        }
        if rec.biological_replicate_id.trim().is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "biological_replicate_id for fov '{}' must not be empty",
                rec.fov_id
            )));
        }
        if !rec.primary_metric_value.is_finite() {
            return Err(EngineError::NumericalError(format!(
                "non-finite primary_metric_value for fov '{}'",
                rec.fov_id
            )));
        }
        if !seen_fovs.insert(rec.fov_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate fov_id '{}' in cohort",
                rec.fov_id
            )));
        }
        by_condition
            .entry(rec.condition.as_str())
            .or_default()
            .push(rec);
    }

    let mut condition_summaries = Vec::with_capacity(by_condition.len());
    for (condition, recs) in by_condition {
        let cond_vals: Vec<f64> = recs.iter().map(|r| r.primary_metric_value).collect();
        let condition_median = median_f64(&cond_vals)
            .ok_or_else(|| EngineError::NumericalError("failed to compute condition median".into()))?;
        let condition_mad_sigma = mad_sigma_f64(&cond_vals).unwrap_or(0.0);
        let (condition_mean, condition_std) = mean_std_f64(&cond_vals).unwrap_or((condition_median, 0.0));
        let cond_scale = condition_mad_sigma.max(REPRESENTATIVE_SCALE_EPS);

        // Per-biological-replicate summaries
        let mut by_rep: BTreeMap<&str, Vec<&FovMetricRecord>> = BTreeMap::new();
        for &r in &recs {
            by_rep
                .entry(r.biological_replicate_id.as_str())
                .or_default()
                .push(r);
        }

        let mut rep_stats_map: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
        let mut replicates = Vec::with_capacity(by_rep.len());
        let mut rep_medians = Vec::with_capacity(by_rep.len());
        for (rep_id, rep_recs) in by_rep {
            let rvals: Vec<f64> = rep_recs.iter().map(|r| r.primary_metric_value).collect();
            let rep_median = median_f64(&rvals).unwrap_or(condition_median);
            let rep_mad_sigma = mad_sigma_f64(&rvals).unwrap_or(0.0);
            let (rep_mean, rep_std) = mean_std_f64(&rvals).unwrap_or((rep_median, 0.0));
            rep_stats_map.insert(rep_id, (rep_median, rep_mad_sigma));
            rep_medians.push(rep_median);
            replicates.push(ReplicateMetricSummary {
                condition: condition.to_string(),
                biological_replicate_id: rep_id.to_string(),
                fov_count: rep_recs.len(),
                median: rep_median,
                mad_sigma: rep_mad_sigma,
                mean: rep_mean,
                std_dev: rep_std,
            });
        }
        let replicate_medians_median = median_f64(&rep_medians).unwrap_or(condition_median);

        let mut ranked_fovs: Vec<RankedFovRecord> = recs
            .iter()
            .map(|r| {
                let abs_dev = det_fabs(r.primary_metric_value - condition_median);
                let robust_z = abs_dev / cond_scale;
                let (rep_med, rep_mad) = rep_stats_map[r.biological_replicate_id.as_str()];
                let rep_z =
                    det_fabs(r.primary_metric_value - rep_med) / rep_mad.max(REPRESENTATIVE_SCALE_EPS);
                let pct = empirical_midrank_percentile(&cond_vals, r.primary_metric_value);
                RankedFovRecord {
                    rank: 0,
                    fov_id: r.fov_id.clone(),
                    condition: r.condition.clone(),
                    biological_replicate_id: r.biological_replicate_id.clone(),
                    primary_metric_value: r.primary_metric_value,
                    abs_deviation_from_condition_median: abs_dev,
                    robust_z_score: robust_z,
                    replicate_median: rep_med,
                    replicate_mad_sigma: rep_mad,
                    replicate_robust_z_score: rep_z,
                    percentile_rank: pct,
                    is_outlier: robust_z > CHERRY_PICK_OUTLIER_THRESHOLD_SD,
                }
            })
            .collect();

        // Deterministic total order: closest robust z to condition median, then exact abs
        // deviation, then proximity to own biological replicate median, then fov_id.
        ranked_fovs.sort_by(|a, b| {
            a.robust_z_score
                .total_cmp(&b.robust_z_score)
                .then_with(|| {
                    a.abs_deviation_from_condition_median
                        .total_cmp(&b.abs_deviation_from_condition_median)
                })
                .then_with(|| {
                    a.replicate_robust_z_score
                        .total_cmp(&b.replicate_robust_z_score)
                })
                .then_with(|| a.fov_id.cmp(&b.fov_id))
        });
        for (idx, item) in ranked_fovs.iter_mut().enumerate() {
            item.rank = idx + 1;
        }
        let selected_representative = ranked_fovs[0].clone();

        condition_summaries.push(ConditionRepresentativeSummary {
            condition: condition.to_string(),
            fov_count: recs.len(),
            replicate_count: replicates.len(),
            condition_median,
            condition_mad_sigma,
            condition_mean,
            condition_std,
            replicate_medians_median,
            replicates,
            ranked_fovs,
            selected_representative,
        });
    }

    Ok(ObjectiveRepresentativeReport {
        total_fovs: cohort.len(),
        condition_count: condition_summaries.len(),
        outlier_threshold_sd: CHERRY_PICK_OUTLIER_THRESHOLD_SD,
        conditions: condition_summaries,
    })
}

/// Audit a manually chosen representative FOV against its condition distribution and emit
/// `cherry_pick_warning = true` whenever the FOV is a `> 1.5 SD` robust outlier.
pub fn audit_selected_representative(
    selected_fov_id: &str,
    cohort: &[FovMetricRecord],
) -> EngineResult<RepresentativeAuditReport> {
    let report = select_objective_representative_fovs(cohort)?;
    for cond in &report.conditions {
        if let Some(found) = cond
            .ranked_fovs
            .iter()
            .find(|r| r.fov_id == selected_fov_id)
        {
            let classical_z_score = if cond.condition_std > REPRESENTATIVE_SCALE_EPS {
                Some(det_fabs(found.primary_metric_value - cond.condition_mean) / cond.condition_std)
            } else {
                None
            };
            let cherry_pick_warning = found.robust_z_score > CHERRY_PICK_OUTLIER_THRESHOLD_SD;
            let warning_message = if cherry_pick_warning {
                Some(format!(
                    "Cherry-pick warning: selected FOV '{}' (value {:.4}) deviates by {:.2} MAD-SD (> {:.1} SD threshold) from the '{}' condition median ({:.4}, MAD-SD {:.4}; rank {}/{}). Consider objective median-closest FOV '{}' (value {:.4}).",
                    found.fov_id,
                    found.primary_metric_value,
                    found.robust_z_score,
                    CHERRY_PICK_OUTLIER_THRESHOLD_SD,
                    cond.condition,
                    cond.condition_median,
                    cond.condition_mad_sigma,
                    found.rank,
                    cond.fov_count,
                    cond.selected_representative.fov_id,
                    cond.selected_representative.primary_metric_value,
                ))
            } else {
                None
            };
            return Ok(RepresentativeAuditReport {
                selected_fov_id: found.fov_id.clone(),
                condition: cond.condition.clone(),
                biological_replicate_id: found.biological_replicate_id.clone(),
                selected_value: found.primary_metric_value,
                condition_median: cond.condition_median,
                condition_mad_sigma: cond.condition_mad_sigma,
                robust_z_score: found.robust_z_score,
                classical_z_score,
                selected_rank: found.rank,
                total_condition_fovs: cond.fov_count,
                recommended_fov_id: cond.selected_representative.fov_id.clone(),
                recommended_value: cond.selected_representative.primary_metric_value,
                outlier_threshold_sd: CHERRY_PICK_OUTLIER_THRESHOLD_SD,
                cherry_pick_warning,
                warning_message,
            });
        }
    }
    Err(EngineError::InvalidInput(format!(
        "selected_fov_id '{}' not found in cohort",
        selected_fov_id
    )))
}

// ---------------------------------------------------------------------------
// 8. CRDT Append-Only Collaborative Annotations & Inter-Rater Reliability QC
// ---------------------------------------------------------------------------

/// Genesis `prev_hash` for root operations in a CRDT annotation log.
pub const ANNOTATION_GENESIS_HASH: &str =
    "0000000000000000000000000000000000000000000000000000000000000000";

/// Supported collaborative annotation operation variants in an append-only CRDT log.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AnnotationOpKind {
    AddRoi,
    UpdateRoi,
    DeleteRoi,
    ScoreClass,
    SplitMask,
    MergeMask,
}

impl AnnotationOpKind {
    fn canonical_tag(self) -> &'static str {
        match self {
            Self::AddRoi => "add_roi",
            Self::UpdateRoi => "update_roi",
            Self::DeleteRoi => "delete_roi",
            Self::ScoreClass => "score_class",
            Self::SplitMask => "split_mask",
            Self::MergeMask => "merge_mask",
        }
    }
}

/// Immutable, hash-chained CRDT annotation operation with Lamport logical timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationOp {
    pub op_id: String,
    pub lamport_ts: u64,
    pub author_id: String,
    pub target_source_id: String,
    pub kind: AnnotationOpKind,
    /// Canonical JSON payload describing the ROI geometry, class score, or mask edit.
    pub payload: String,
    /// `ANNOTATION_GENESIS_HASH` for root ops, or the `op_hash` of a causal ancestor op.
    pub prev_hash: String,
    /// Canonical SHA-256 hash over all fields of this operation including `prev_hash`.
    pub op_hash: String,
}

/// Append-only, hash-chained CRDT annotation log ordered canonically by `(lamport_ts, author_id, op_id)`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AnnotationOpLog {
    pub study_id: String,
    #[serde(default)]
    pub ops: Vec<AnnotationOp>,
    pub log_root_sha256: String,
}

/// Compute the deterministic SHA-256 hash of a single `AnnotationOp`.
pub fn compute_annotation_op_hash(
    op_id: &str,
    lamport_ts: u64,
    author_id: &str,
    target_source_id: &str,
    kind: AnnotationOpKind,
    payload: &str,
    prev_hash: &str,
) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, "pixelogy-study-annotation-op-v1");
    update_len_prefixed_str(&mut hasher, op_id);
    hasher.update(lamport_ts.to_le_bytes());
    update_len_prefixed_str(&mut hasher, author_id);
    update_len_prefixed_str(&mut hasher, target_source_id);
    update_len_prefixed_str(&mut hasher, kind.canonical_tag());
    update_len_prefixed_str(&mut hasher, payload);
    update_len_prefixed_str(&mut hasher, prev_hash);
    bytes_to_hex(hasher.finalize().as_slice())
}

/// Construct and sign a validated `AnnotationOp` with its canonical `op_hash`.
pub fn make_annotation_op(
    op_id: impl Into<String>,
    lamport_ts: u64,
    author_id: impl Into<String>,
    target_source_id: impl Into<String>,
    kind: AnnotationOpKind,
    payload: impl Into<String>,
    prev_hash: impl Into<String>,
) -> EngineResult<AnnotationOp> {
    if lamport_ts == 0 {
        return Err(EngineError::InvalidInput(
            "annotation op lamport_ts must be >= 1".into(),
        ));
    }
    let op_id = sanitize_study_component(&op_id.into())?;
    let author_id = sanitize_study_component(&author_id.into())?;
    let target_source_id = sanitize_study_component(&target_source_id.into())?;
    let payload = payload.into();
    let prev_hash = prev_hash.into();
    let prev_bytes = hex_to_bytes(&prev_hash)?;
    if prev_bytes.len() != 32 {
        return Err(EngineError::InvalidInput(format!(
            "annotation op '{}' prev_hash must be a 64-hex SHA-256 digest",
            op_id
        )));
    }
    let op_hash = compute_annotation_op_hash(
        &op_id,
        lamport_ts,
        &author_id,
        &target_source_id,
        kind,
        &payload,
        &prev_hash,
    );
    Ok(AnnotationOp {
        op_id,
        lamport_ts,
        author_id,
        target_source_id,
        kind,
        payload,
        prev_hash,
        op_hash,
    })
}

/// Compute the deterministic SHA-256 root digest of a canonically ordered `AnnotationOpLog`.
pub fn compute_annotation_log_root(study_id: &str, ops: &[AnnotationOp]) -> String {
    let mut hasher = Sha256::new();
    update_len_prefixed_str(&mut hasher, "pixelogy-study-annotation-log-v1");
    update_len_prefixed_str(&mut hasher, study_id);
    hasher.update((ops.len() as u64).to_le_bytes());
    for op in ops {
        update_len_prefixed_str(&mut hasher, &op.op_id);
        hasher.update(op.lamport_ts.to_le_bytes());
        update_len_prefixed_str(&mut hasher, &op.author_id);
        update_len_prefixed_str(&mut hasher, &op.op_hash);
    }
    bytes_to_hex(hasher.finalize().as_slice())
}

fn annotation_op_sort_key(op: &AnnotationOp) -> (u64, &str, &str) {
    (op.lamport_ts, op.author_id.as_str(), op.op_id.as_str())
}

impl AnnotationOpLog {
    /// Create a fresh, empty `AnnotationOpLog` for a study.
    pub fn new(study_id: impl Into<String>) -> EngineResult<Self> {
        let clean_id = sanitize_study_component(&study_id.into())?;
        let root = compute_annotation_log_root(&clean_id, &[]);
        Ok(Self {
            study_id: clean_id,
            ops: Vec::new(),
            log_root_sha256: root,
        })
    }

    /// Maximum Lamport timestamp currently observed in this log (`0` if empty).
    pub fn max_lamport_ts(&self) -> u64 {
        self.ops.iter().map(|o| o.lamport_ts).max().unwrap_or(0)
    }

    /// Current head `op_hash` (or `ANNOTATION_GENESIS_HASH` if empty).
    pub fn head_hash(&self) -> &str {
        self.ops
            .last()
            .map(|o| o.op_hash.as_str())
            .unwrap_or(ANNOTATION_GENESIS_HASH)
    }

    /// Append a new causal annotation operation onto this log, advancing the Lamport clock
    /// (`max_lamport_ts + 1`), chaining `prev_hash` to the current head, and updating `log_root_sha256`.
    pub fn append_op(
        &mut self,
        op_id: impl Into<String>,
        author_id: impl Into<String>,
        target_source_id: impl Into<String>,
        kind: AnnotationOpKind,
        payload: impl Into<String>,
    ) -> EngineResult<AnnotationOp> {
        let op_id_str = op_id.into();
        if self.ops.iter().any(|o| o.op_id == op_id_str) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate annotation op_id '{}' in log",
                op_id_str
            )));
        }
        let next_ts = self.max_lamport_ts().checked_add(1).ok_or_else(|| {
            EngineError::NumericalError("annotation log lamport_ts overflow".into())
        })?;
        let prev_hash = self.head_hash().to_string();
        let op = make_annotation_op(
            op_id_str,
            next_ts,
            author_id,
            target_source_id,
            kind,
            payload,
            prev_hash,
        )?;
        self.ops.push(op.clone());
        self.ops
            .sort_by(|a, b| annotation_op_sort_key(a).cmp(&annotation_op_sort_key(b)));
        self.log_root_sha256 = compute_annotation_log_root(&self.study_id, &self.ops);
        Ok(op)
    }
}

/// Validate every cryptographic hash, causal `prev_hash` chain link, Lamport monotonicity,
/// canonical ordering `(lamport_ts, author_id, op_id)`, and `log_root_sha256` of an `AnnotationOpLog`.
pub fn validate_annotation_log(log: &AnnotationOpLog) -> EngineResult<()> {
    sanitize_study_component(&log.study_id)?;

    let mut seen_op_ids = BTreeSet::new();
    let mut seen_hashes_to_ts: BTreeMap<&str, u64> = BTreeMap::new();

    for (idx, op) in log.ops.iter().enumerate() {
        if op.lamport_ts == 0 {
            return Err(EngineError::InvalidInput(format!(
                "annotation op '{}' has invalid lamport_ts = 0",
                op.op_id
            )));
        }
        sanitize_study_component(&op.op_id)?;
        sanitize_study_component(&op.author_id)?;
        sanitize_study_component(&op.target_source_id)?;

        if !seen_op_ids.insert(op.op_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate annotation op_id '{}' in log",
                op.op_id
            )));
        }

        if idx > 0 {
            let prev = &log.ops[idx - 1];
            if annotation_op_sort_key(prev) >= annotation_op_sort_key(op) {
                return Err(EngineError::InvalidInput(format!(
                    "annotation log is not strictly ordered by (lamport_ts, author_id, op_id) at op '{}'",
                    op.op_id
                )));
            }
        }

        let expected_hash = compute_annotation_op_hash(
            &op.op_id,
            op.lamport_ts,
            &op.author_id,
            &op.target_source_id,
            op.kind,
            &op.payload,
            &op.prev_hash,
        );
        if op.op_hash != expected_hash {
            return Err(EngineError::ForbiddenOperation(format!(
                "annotation op '{}' hash mismatch (tampered payload or header: expected {expected_hash}, got {})",
                op.op_id, op.op_hash
            )));
        }

        if op.prev_hash != ANNOTATION_GENESIS_HASH {
            match seen_hashes_to_ts.get(op.prev_hash.as_str()) {
                Some(&parent_ts) if parent_ts < op.lamport_ts => {}
                Some(&parent_ts) => {
                    return Err(EngineError::ForbiddenOperation(format!(
                        "annotation op '{}' violates Lamport causal order: parent ts {} >= op ts {}",
                        op.op_id, parent_ts, op.lamport_ts
                    )));
                }
                None => {
                    return Err(EngineError::ForbiddenOperation(format!(
                        "annotation op '{}' has broken prev_hash link '{}' (ancestor missing or not causally preceding)",
                        op.op_id, op.prev_hash
                    )));
                }
            }
        }

        seen_hashes_to_ts.insert(op.op_hash.as_str(), op.lamport_ts);
    }

    let expected_root = compute_annotation_log_root(&log.study_id, &log.ops);
    if log.log_root_sha256 != expected_root {
        return Err(EngineError::ForbiddenOperation(format!(
            "annotation log_root_sha256 mismatch (expected {expected_root}, got {})",
            log.log_root_sha256
        )));
    }
    Ok(())
}

/// Deterministic, commutative, associative, idempotent CRDT merge of two hash-chained
/// `AnnotationOpLog`s ordered by `(lamport_ts, author_id, op_id)`.
///
/// Validates both input logs' hash chains before merging, rejects equivocating operations
/// (identical `op_id` with differing `op_hash`), deduplicates identical operations, and validates
/// the merged causal hash-chain.
pub fn merge_annotation_logs(
    log_a: &AnnotationOpLog,
    log_b: &AnnotationOpLog,
) -> EngineResult<AnnotationOpLog> {
    if log_a.study_id != log_b.study_id {
        return Err(EngineError::InvalidInput(format!(
            "cannot merge annotation logs from different studies ('{}' vs '{}')",
            log_a.study_id, log_b.study_id
        )));
    }
    validate_annotation_log(log_a)?;
    validate_annotation_log(log_b)?;

    let mut by_id: BTreeMap<&str, &AnnotationOp> = BTreeMap::new();
    for op in log_a.ops.iter().chain(log_b.ops.iter()) {
        if let Some(existing) = by_id.get(op.op_id.as_str()) {
            if existing.op_hash != op.op_hash || *existing != op {
                return Err(EngineError::ForbiddenOperation(format!(
                    "equivocation detected during CRDT merge: conflicting ops with op_id '{}'",
                    op.op_id
                )));
            }
        } else {
            by_id.insert(op.op_id.as_str(), op);
        }
    }

    let mut merged_ops: Vec<AnnotationOp> = by_id.into_values().cloned().collect();
    merged_ops.sort_by(|a, b| annotation_op_sort_key(a).cmp(&annotation_op_sort_key(b)));
    let log_root_sha256 = compute_annotation_log_root(&log_a.study_id, &merged_ops);
    let merged = AnnotationOpLog {
        study_id: log_a.study_id.clone(),
        ops: merged_ops,
        log_root_sha256,
    };
    validate_annotation_log(&merged)?;
    Ok(merged)
}

// ---------------------------------------------------------------------------
// 8b. Inter-Rater Reliability Metrics (Cohen's κ, Fleiss' κ, Mask Dice/IoU, Bland-Altman)
// ---------------------------------------------------------------------------

/// Exact 2-rater Cohen's kappa (both unweighted and quadratic-weighted).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohenKappaResult {
    pub n_items: usize,
    pub num_categories: usize,
    pub p_observed: f64,
    pub p_expected: f64,
    pub unweighted_kappa: f64,
    pub quadratic_weighted_kappa: f64,
    pub observed_weighted_disagreement: f64,
    pub expected_weighted_disagreement: f64,
}

/// Exact multi-rater Fleiss' kappa (`M >= 2` raters).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FleissKappaResult {
    pub n_subjects: usize,
    pub n_raters: usize,
    pub num_categories: usize,
    pub p_bar: f64,
    pub p_bar_expected: f64,
    pub fleiss_kappa: f64,
}

/// Single rater's segmentation mask (`> 0` denotes foreground).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RaterMaskRecord {
    pub rater_id: String,
    pub mask: Vec<u32>,
}

/// Pairwise foreground mask overlap metrics between two raters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairwiseMaskAgreement {
    pub rater_a: String,
    pub rater_b: String,
    pub intersection_pixels: u64,
    pub union_pixels: u64,
    pub area_a_pixels: u64,
    pub area_b_pixels: u64,
    pub dice: f64,
    pub iou: f64,
}

/// Summary of all pairwise rater mask Dice & IoU overlaps.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaskAgreementSummary {
    pub rater_count: usize,
    pub pair_count: usize,
    pub mean_dice: f64,
    pub mean_iou: f64,
    pub pairs: Vec<PairwiseMaskAgreement>,
}

/// Exact Bland-Altman continuous inter-rater agreement analysis (`bias ± 1.96 * SD`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BlandAltmanResult {
    pub n: usize,
    pub bias: f64,
    pub sd_diff: f64,
    pub loa_lower: f64,
    pub loa_upper: f64,
    pub within_loa_fraction: f64,
    pub mean_values: Vec<f64>,
    pub differences: Vec<f64>,
}

/// Unified input payload for `compute_inter_rater_agreement`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct InterRaterAgreementInput {
    /// Optional 2-rater ordinal/categorical labels `(rater_a, rater_b)` for Cohen's kappa.
    #[serde(default)]
    pub cohen_pair: Option<(Vec<usize>, Vec<usize>)>,
    /// Optional fixed category count `K` for quadratic-weighted Cohen's kappa (labels in `0..K`).
    #[serde(default)]
    pub cohen_num_categories: Option<usize>,
    /// Optional `M >= 2` raters × `N` subjects categorical assignments for Fleiss' kappa.
    #[serde(default)]
    pub fleiss_ratings: Option<Vec<Vec<usize>>>,
    /// Optional `M >= 2` rater foreground masks for pairwise Dice & IoU.
    #[serde(default)]
    pub rater_masks: Vec<RaterMaskRecord>,
    /// Optional paired continuous measurements `(rater_a, rater_b)` for Bland-Altman analysis.
    #[serde(default)]
    pub bland_altman_pair: Option<(Vec<f64>, Vec<f64>)>,
}

/// Comprehensive inter-rater QC report returned by `compute_inter_rater_agreement`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InterRaterAgreementReport {
    pub cohen_kappa: Option<CohenKappaResult>,
    pub fleiss_kappa: Option<FleissKappaResult>,
    pub mask_agreement: Option<MaskAgreementSummary>,
    pub bland_altman: Option<BlandAltmanResult>,
}

/// Compute exact 2-rater Cohen's kappa (both unweighted and quadratic-weighted).
pub fn compute_cohen_kappa(
    rater_a: &[usize],
    rater_b: &[usize],
    num_categories: Option<usize>,
) -> EngineResult<CohenKappaResult> {
    if rater_a.is_empty() {
        return Err(EngineError::EmptyData(
            "Cohen's kappa requires at least one rated item".into(),
        ));
    }
    if rater_a.len() != rater_b.len() {
        return Err(EngineError::DimensionMismatch {
            expected: rater_a.len().to_string(),
            actual: rater_b.len().to_string(),
        });
    }
    let n = rater_a.len();
    let min_label = rater_a
        .iter()
        .chain(rater_b.iter())
        .copied()
        .min()
        .unwrap_or(0);
    let max_label = rater_a
        .iter()
        .chain(rater_b.iter())
        .copied()
        .max()
        .unwrap_or(0);

    let (offset, k) = match num_categories {
        Some(k) => {
            if k == 0 {
                return Err(EngineError::InvalidInput(
                    "num_categories must be >= 1".into(),
                ));
            }
            if max_label >= k {
                return Err(EngineError::InvalidInput(format!(
                    "rating label {} out of range for num_categories = {}",
                    max_label, k
                )));
            }
            (0usize, k)
        }
        None => {
            let span = max_label - min_label;
            let k = span.checked_add(1).ok_or_else(|| {
                EngineError::InvalidInput("category span overflow in Cohen's kappa".into())
            })?;
            (min_label, k)
        }
    };

    if k > 4096 {
        return Err(EngineError::InvalidInput(format!(
            "Cohen's kappa category count {} exceeds safe limit 4096",
            k
        )));
    }

    let mut conf = vec![0u64; k * k];
    let mut row_totals = vec![0u64; k];
    let mut col_totals = vec![0u64; k];

    for (&a, &b) in rater_a.iter().zip(rater_b.iter()) {
        let i = a - offset;
        let j = b - offset;
        conf[i * k + j] += 1;
        row_totals[i] += 1;
        col_totals[j] += 1;
    }

    let n_f = n as f64;
    let n_sq = n_f * n_f;

    let mut diag_sum = 0u64;
    let mut pe_num = NeumaierSum::new();
    for i in 0..k {
        diag_sum += conf[i * k + i];
        pe_num.add((row_totals[i] as f64) * (col_totals[i] as f64));
    }
    let p_observed = (diag_sum as f64) / n_f;
    let p_expected = pe_num.total() / n_sq;

    let unweighted_kappa = if det_fabs(1.0 - p_expected) <= 1e-15 {
        if det_fabs(p_observed - 1.0) <= 1e-15 {
            1.0
        } else {
            0.0
        }
    } else {
        (p_observed - p_expected) / (1.0 - p_expected)
    };

    let (observed_weighted_disagreement, expected_weighted_disagreement, quadratic_weighted_kappa) =
        if k <= 1 {
            (0.0, 0.0, 1.0)
        } else {
            let denom = ((k - 1) as f64) * ((k - 1) as f64);
            let mut obs_w = NeumaierSum::new();
            let mut exp_w = NeumaierSum::new();
            for i in 0..k {
                for j in 0..k {
                    if i == j {
                        continue;
                    }
                    let diff = (i as f64) - (j as f64);
                    let w = (diff * diff) / denom;
                    obs_w.add(w * (conf[i * k + j] as f64));
                    exp_w.add(w * (row_totals[i] as f64) * (col_totals[j] as f64));
                }
            }
            let d_o = obs_w.total() / n_f;
            let d_e = exp_w.total() / n_sq;
            let qwk = if d_e <= 1e-15 {
                if d_o <= 1e-15 {
                    1.0
                } else {
                    0.0
                }
            } else {
                1.0 - (d_o / d_e)
            };
            (d_o, d_e, qwk)
        };

    Ok(CohenKappaResult {
        n_items: n,
        num_categories: k,
        p_observed,
        p_expected,
        unweighted_kappa,
        quadratic_weighted_kappa,
        observed_weighted_disagreement,
        expected_weighted_disagreement,
    })
}

/// Compute exact Fleiss' kappa from an `N × K` matrix of per-subject category rater counts
/// (every row must sum to the same rater count `M >= 2`).
pub fn compute_fleiss_kappa_from_counts(
    subject_category_counts: &[Vec<usize>],
) -> EngineResult<FleissKappaResult> {
    if subject_category_counts.is_empty() {
        return Err(EngineError::EmptyData(
            "Fleiss' kappa requires at least one subject".into(),
        ));
    }
    let n_subjects = subject_category_counts.len();
    let num_categories = subject_category_counts[0].len();
    if num_categories == 0 {
        return Err(EngineError::EmptyData(
            "Fleiss' kappa requires at least one category".into(),
        ));
    }

    let n_raters: usize = subject_category_counts[0].iter().sum();
    if n_raters < 2 {
        return Err(EngineError::InvalidInput(format!(
            "Fleiss' kappa requires at least 2 raters per subject (got {n_raters})"
        )));
    }

    let mut col_totals = vec![0u64; num_categories];
    let mut p_i_sum = NeumaierSum::new();
    let m_f = n_raters as f64;
    let pair_denom = m_f * (m_f - 1.0);

    for (subj_idx, row) in subject_category_counts.iter().enumerate() {
        if row.len() != num_categories {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{num_categories} categories at subject {subj_idx}"),
                actual: row.len().to_string(),
            });
        }
        let row_sum: usize = row.iter().sum();
        if row_sum != n_raters {
            return Err(EngineError::InvalidInput(format!(
                "Fleiss' kappa subject {subj_idx} has {row_sum} ratings (expected {n_raters})"
            )));
        }
        let mut sq_minus_n = 0u64;
        for (cat_idx, &count) in row.iter().enumerate() {
            let c = count as u64;
            col_totals[cat_idx] += c;
            sq_minus_n += c * c.saturating_sub(1);
        }
        p_i_sum.add((sq_minus_n as f64) / pair_denom);
    }

    let p_bar = p_i_sum.total() / (n_subjects as f64);
    let total_ratings = (n_subjects as f64) * m_f;
    let mut p_e_sum = NeumaierSum::new();
    for &ct in &col_totals {
        let pj = (ct as f64) / total_ratings;
        p_e_sum.add(pj * pj);
    }
    let p_bar_expected = p_e_sum.total();

    let fleiss_kappa = if det_fabs(1.0 - p_bar_expected) <= 1e-15 {
        if det_fabs(p_bar - 1.0) <= 1e-15 {
            1.0
        } else {
            0.0
        }
    } else {
        (p_bar - p_bar_expected) / (1.0 - p_bar_expected)
    };

    Ok(FleissKappaResult {
        n_subjects,
        n_raters,
        num_categories,
        p_bar,
        p_bar_expected,
        fleiss_kappa,
    })
}

/// Compute exact Fleiss' kappa from `M >= 2` raters' categorical assignments across `N` subjects
/// (`rater_assignments[rater_idx][subject_idx]`).
pub fn compute_fleiss_kappa(rater_assignments: &[Vec<usize>]) -> EngineResult<FleissKappaResult> {
    if rater_assignments.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "Fleiss' kappa requires at least 2 raters (got {})",
            rater_assignments.len()
        )));
    }
    let n_subjects = rater_assignments[0].len();
    if n_subjects == 0 {
        return Err(EngineError::EmptyData(
            "Fleiss' kappa requires at least one rated subject".into(),
        ));
    }
    let mut unique_cats = BTreeSet::new();
    for (r_idx, ratings) in rater_assignments.iter().enumerate() {
        if ratings.len() != n_subjects {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{n_subjects} subjects for rater {r_idx}"),
                actual: ratings.len().to_string(),
            });
        }
        for &c in ratings {
            unique_cats.insert(c);
        }
    }
    let cat_to_idx: BTreeMap<usize, usize> = unique_cats
        .into_iter()
        .enumerate()
        .map(|(i, c)| (c, i))
        .collect();
    let num_categories = cat_to_idx.len();

    let mut counts = vec![vec![0usize; num_categories]; n_subjects];
    for ratings in rater_assignments {
        for (subj_idx, &cat) in ratings.iter().enumerate() {
            let c_idx = cat_to_idx[&cat];
            counts[subj_idx][c_idx] += 1;
        }
    }
    compute_fleiss_kappa_from_counts(&counts)
}

/// Compute exact pairwise foreground mask Dice and IoU across `M >= 2` raters (`mask[p] > 0` is foreground).
pub fn compute_pairwise_mask_agreement(
    rater_masks: &[RaterMaskRecord],
) -> EngineResult<MaskAgreementSummary> {
    if rater_masks.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "pairwise mask agreement requires at least 2 raters (got {})",
            rater_masks.len()
        )));
    }
    let expected_len = rater_masks[0].mask.len();
    if expected_len == 0 {
        return Err(EngineError::EmptyData(
            "rater masks must not be empty".into(),
        ));
    }
    let mut seen_raters = BTreeSet::new();
    let mut sorted: Vec<&RaterMaskRecord> = Vec::with_capacity(rater_masks.len());
    for rec in rater_masks {
        if rec.rater_id.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "rater_id must not be empty".into(),
            ));
        }
        if !seen_raters.insert(rec.rater_id.as_str()) {
            return Err(EngineError::InvalidInput(format!(
                "duplicate rater_id '{}' in rater_masks",
                rec.rater_id
            )));
        }
        if rec.mask.len() != expected_len {
            return Err(EngineError::DimensionMismatch {
                expected: expected_len.to_string(),
                actual: rec.mask.len().to_string(),
            });
        }
        sorted.push(rec);
    }
    sorted.sort_by(|a, b| a.rater_id.cmp(&b.rater_id));

    let mut pairs = Vec::new();
    let mut dice_sum = NeumaierSum::new();
    let mut iou_sum = NeumaierSum::new();

    for i in 0..sorted.len() {
        for j in (i + 1)..sorted.len() {
            let a = sorted[i];
            let b = sorted[j];
            let mut inter = 0u64;
            let mut area_a = 0u64;
            let mut area_b = 0u64;
            for (&pa, &pb) in a.mask.iter().zip(b.mask.iter()) {
                let fa = pa > 0;
                let fb = pb > 0;
                if fa {
                    area_a += 1;
                }
                if fb {
                    area_b += 1;
                }
                if fa && fb {
                    inter += 1;
                }
            }
            let union = area_a + area_b - inter;
            let (dice, iou) = if area_a == 0 && area_b == 0 {
                (1.0, 1.0)
            } else {
                (
                    (2.0 * (inter as f64)) / ((area_a + area_b) as f64),
                    (inter as f64) / (union as f64),
                )
            };
            dice_sum.add(dice);
            iou_sum.add(iou);
            pairs.push(PairwiseMaskAgreement {
                rater_a: a.rater_id.clone(),
                rater_b: b.rater_id.clone(),
                intersection_pixels: inter,
                union_pixels: union,
                area_a_pixels: area_a,
                area_b_pixels: area_b,
                dice,
                iou,
            });
        }
    }

    let pair_count = pairs.len();
    Ok(MaskAgreementSummary {
        rater_count: sorted.len(),
        pair_count,
        mean_dice: dice_sum.total() / (pair_count as f64),
        mean_iou: iou_sum.total() / (pair_count as f64),
        pairs,
    })
}

/// Compute exact Bland-Altman continuous inter-rater agreement: mean bias (`a - b`),
/// sample SD of differences (`ddof = 1`), and 95% limits of agreement (`bias ± 1.96 * SD`).
pub fn compute_bland_altman(rater_a: &[f64], rater_b: &[f64]) -> EngineResult<BlandAltmanResult> {
    if rater_a.len() != rater_b.len() {
        return Err(EngineError::DimensionMismatch {
            expected: rater_a.len().to_string(),
            actual: rater_b.len().to_string(),
        });
    }
    if rater_a.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "Bland-Altman analysis requires at least 2 paired observations (got {})",
            rater_a.len()
        )));
    }
    let mut mean_values = Vec::with_capacity(rater_a.len());
    let mut differences = Vec::with_capacity(rater_a.len());
    for (idx, (&a, &b)) in rater_a.iter().zip(rater_b.iter()).enumerate() {
        if !a.is_finite() || !b.is_finite() {
            return Err(EngineError::NumericalError(format!(
                "non-finite value in Bland-Altman pair at index {idx}"
            )));
        }
        mean_values.push(0.5 * (a + b));
        differences.push(a - b);
    }

    // Two-pass Neumaier mean & sample SD (ddof = 1) using deterministic libm::sqrt
    let n = differences.len();
    let mut sum_d = NeumaierSum::new();
    sum_d.add_slice(&differences);
    let bias = sum_d.total() / (n as f64);

    let mut sq = NeumaierSum::new();
    for &d in &differences {
        let delta = d - bias;
        sq.add(delta * delta);
    }
    let sd_diff = det_sqrt((sq.total() / ((n - 1) as f64)).max(0.0));
    let loa_lower = bias - 1.96 * sd_diff;
    let loa_upper = bias + 1.96 * sd_diff;

    let within = differences
        .iter()
        .filter(|&&d| d >= loa_lower - 1e-12 && d <= loa_upper + 1e-12)
        .count();
    let within_loa_fraction = (within as f64) / (n as f64);

    Ok(BlandAltmanResult {
        n,
        bias,
        sd_diff,
        loa_lower,
        loa_upper,
        within_loa_fraction,
        mean_values,
        differences,
    })
}

/// Compute comprehensive inter-rater reliability across categorical ratings (Cohen's κ & Fleiss' κ),
/// segmentation masks (pairwise Dice & IoU), and continuous measurements (Bland-Altman bias ± 1.96 SD).
pub fn compute_inter_rater_agreement(
    input: &InterRaterAgreementInput,
) -> EngineResult<InterRaterAgreementReport> {
    if input.cohen_pair.is_none()
        && input.fleiss_ratings.is_none()
        && input.rater_masks.is_empty()
        && input.bland_altman_pair.is_none()
    {
        return Err(EngineError::EmptyData(
            "InterRaterAgreementInput must contain at least one agreement dataset".into(),
        ));
    }

    let cohen_kappa = match &input.cohen_pair {
        Some((a, b)) => Some(compute_cohen_kappa(a, b, input.cohen_num_categories)?),
        None => None,
    };
    let fleiss_kappa = match &input.fleiss_ratings {
        Some(ratings) => Some(compute_fleiss_kappa(ratings)?),
        None => None,
    };
    let mask_agreement = if input.rater_masks.is_empty() {
        None
    } else {
        Some(compute_pairwise_mask_agreement(&input.rater_masks)?)
    };
    let bland_altman = match &input.bland_altman_pair {
        Some((a, b)) => Some(compute_bland_altman(a, b)?),
        None => None,
    };

    Ok(InterRaterAgreementReport {
        cohen_kappa,
        fleiss_kappa,
        mask_agreement,
        bland_altman,
    })
}

// ---------------------------------------------------------------------------
// 9. Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn demo_blinding_samples() -> Vec<BlindingSampleInput> {
        let mut extra = BTreeMap::new();
        extra.insert("dose_uM".into(), "10.0".into());
        vec![
            BlindingSampleInput {
                sample_key: "src_ctrl_r1".into(),
                original_filename: "20260601_Vehicle_Ctrl_Mouse1_WellA01.ome.tif".into(),
                condition_label: "vehicle_control".into(),
                biological_replicate_id: "mouse_01".into(),
                well_id: Some("A01".into()),
                extra_metadata: BTreeMap::new(),
            },
            BlindingSampleInput {
                sample_key: "src_ctrl_r2".into(),
                original_filename: "20260601_Vehicle_Ctrl_Mouse2_WellA02.ome.tif".into(),
                condition_label: "vehicle_control".into(),
                biological_replicate_id: "mouse_02".into(),
                well_id: Some("A02".into()),
                extra_metadata: BTreeMap::new(),
            },
            BlindingSampleInput {
                sample_key: "src_drug_r1".into(),
                original_filename: "20260601_Rapamycin_10uM_Mouse3_WellB07.ome.tif".into(),
                condition_label: "rapamycin_treated".into(),
                biological_replicate_id: "mouse_03".into(),
                well_id: Some("B07".into()),
                extra_metadata: extra.clone(),
            },
            BlindingSampleInput {
                sample_key: "src_drug_r2".into(),
                original_filename: "20260601_Rapamycin_10uM_Mouse4_WellB08.ome.tif".into(),
                condition_label: "rapamycin_treated".into(),
                biological_replicate_id: "mouse_04".into(),
                well_id: Some("B08".into()),
                extra_metadata: extra,
            },
        ]
    }

    #[test]
    fn blinding_roundtrip_determinism_scrubbing_and_receipt() {
        let samples = demo_blinding_samples();
        let pass = "correct-horse-battery-staple-microscopy";
        let b1 = blind_study(&samples, pass, 20260601).unwrap();
        let b2 = blind_study(&samples, pass, 20260601).unwrap();
        assert_eq!(b1, b2, "blinding must be bit-for-bit deterministic");
        assert_eq!(b1.sample_count, 4);
        assert_eq!(
            b1.blinded_samples
                .iter()
                .map(|s| s.opaque_id.as_str())
                .collect::<Vec<_>>(),
            vec!["Sample_01", "Sample_02", "Sample_03", "Sample_04"]
        );

        // Input order invariance (canonical sort before deterministic permutation)
        let mut reversed = samples.clone();
        reversed.reverse();
        let b_rev = blind_study(&reversed, pass, 20260601).unwrap();
        assert_eq!(b1, b_rev);

        // Zero leakage of scrubbed identifying strings into serialized blinded state
        let serialized = serde_json::to_string(&b1).unwrap();
        for forbidden in [
            "Rapamycin",
            "rapamycin_treated",
            "vehicle_control",
            "mouse_01",
            "mouse_03",
            "WellB07",
            "B07",
            "A01",
            "src_drug_r1",
        ] {
            assert!(
                !serialized.contains(forbidden),
                "scrubbed identifier '{forbidden}' leaked into StudyBlindingState JSON"
            );
        }

        // Unblind and verify restored mappings + audit receipt
        let unblinded = unblind_study(&b1, pass).unwrap();
        assert!(unblinded.receipt.blinded_verified);
        assert_eq!(unblinded.receipt.sample_count, 4);
        assert_eq!(unblinded.receipt.unblinded_at_hash.len(), 64);
        assert!(unblinded
            .receipt
            .methods_statement
            .contains(&b1.blinding_manifest_sha256));
        assert!(unblinded
            .receipt
            .methods_statement
            .contains(&unblinded.receipt.unblinded_at_hash));

        // Verify all 4 original samples restored identically
        let mut restored_by_key: BTreeMap<String, &UnblindedSampleMapping> = BTreeMap::new();
        for m in &unblinded.mappings {
            restored_by_key.insert(m.sample_key.clone(), m);
        }
        assert_eq!(restored_by_key.len(), 4);
        for orig in &samples {
            let m = restored_by_key[&orig.sample_key];
            assert_eq!(m.original_filename, orig.original_filename);
            assert_eq!(m.condition_label, orig.condition_label);
            assert_eq!(m.biological_replicate_id, orig.biological_replicate_id);
            assert_eq!(m.well_id, orig.well_id);
            assert_eq!(m.extra_metadata, orig.extra_metadata);
        }
    }

    #[test]
    fn blinding_rejects_wrong_passphrase_and_any_tampering() {
        let samples = demo_blinding_samples();
        let pass = "secret-study-key-v1";
        let blinded = blind_study(&samples, pass, 42).unwrap();

        // Wrong passphrase must be rejected
        let err = unblind_study(&blinded, "wrong-study-key-v1").unwrap_err();
        assert!(
            matches!(err, EngineError::ForbiddenOperation(_)),
            "expected ForbiddenOperation on wrong passphrase, got {err:?}"
        );

        // Tamper 1: flip a single hex nibble in ciphertext (even if manifest hash is recomputed!)
        let mut ct_tampered = blinded.clone();
        let mut ct_bytes = hex_to_bytes(&ct_tampered.ciphertext_hex).unwrap();
        ct_bytes[0] ^= 0x01;
        ct_tampered.ciphertext_hex = bytes_to_hex(&ct_bytes);
        // Without recomputing manifest hash -> rejected by manifest hash check
        assert!(unblind_study(&ct_tampered, pass).is_err());
        // Even if attacker recomputes public manifest hash -> rejected by MAC authentication
        ct_tampered.blinding_manifest_sha256 = compute_blinding_manifest_sha256(&ct_tampered);
        assert!(matches!(
            unblind_study(&ct_tampered, pass),
            Err(EngineError::ForbiddenOperation(_))
        ));

        // Tamper 2: swap two public blinded sample commitments & recompute manifest hash
        let mut swap_tampered = blinded.clone();
        swap_tampered.blinded_samples.swap(0, 1);
        swap_tampered.blinding_manifest_sha256 = compute_blinding_manifest_sha256(&swap_tampered);
        assert!(matches!(
            unblind_study(&swap_tampered, pass),
            Err(EngineError::ForbiddenOperation(_))
        ));

        // Tamper 3: alter MAC tag
        let mut mac_tampered = blinded.clone();
        let mut mac_bytes = hex_to_bytes(&mac_tampered.mac_tag_hex).unwrap();
        mac_bytes[31] ^= 0x80;
        mac_tampered.mac_tag_hex = bytes_to_hex(&mac_bytes);
        mac_tampered.blinding_manifest_sha256 = compute_blinding_manifest_sha256(&mac_tampered);
        assert!(matches!(
            unblind_study(&mac_tampered, pass),
            Err(EngineError::ForbiddenOperation(_))
        ));

        // Tamper 4: alter seed
        let mut seed_tampered = blinded.clone();
        seed_tampered.seed += 1;
        seed_tampered.blinding_manifest_sha256 = compute_blinding_manifest_sha256(&seed_tampered);
        assert!(matches!(
            unblind_study(&seed_tampered, pass),
            Err(EngineError::ForbiddenOperation(_))
        ));

        // Reject unsafe sample_key path traversal
        let mut bad_samples = samples.clone();
        bad_samples[0].sample_key = "../escape".into();
        assert!(blind_study(&bad_samples, pass, 42).is_err());
    }

    #[test]
    fn objective_representative_picker_and_cherry_pick_audit() {
        // Control: values [10.0, 10.2, 10.5, 10.8, 11.0, 11.2, 15.0]
        // Median = 10.8, deviations = [0.8, 0.6, 0.3, 0.0, 0.2, 0.4, 4.2]
        // Sorted deviations = [0.0, 0.2, 0.3, 0.4, 0.6, 0.8, 4.2] -> MAD = 0.4
        // MAD-sigma = 1.4826 * 0.4 = 0.59304
        // For fov_c4 (10.8): robust_z = 0.0 (exact median!)
        // For fov_c7 (15.0): robust_z = 4.2 / 0.59304 = 7.082 > 1.5 -> cherry_pick_warning = true!
        let cohort = vec![
            FovMetricRecord {
                fov_id: "fov_c1".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_1".into(),
                primary_metric_value: 10.0,
            },
            FovMetricRecord {
                fov_id: "fov_c2".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_1".into(),
                primary_metric_value: 10.2,
            },
            FovMetricRecord {
                fov_id: "fov_c3".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_1".into(),
                primary_metric_value: 10.5,
            },
            FovMetricRecord {
                fov_id: "fov_c4".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_2".into(),
                primary_metric_value: 10.8,
            },
            FovMetricRecord {
                fov_id: "fov_c5".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_2".into(),
                primary_metric_value: 11.0,
            },
            FovMetricRecord {
                fov_id: "fov_c6".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_2".into(),
                primary_metric_value: 11.2,
            },
            FovMetricRecord {
                fov_id: "fov_c7".into(),
                condition: "control".into(),
                biological_replicate_id: "donor_2".into(),
                primary_metric_value: 15.0,
            },
            // Treated: [20.0, 22.0, 25.0, 26.0, 40.0] -> median = 25.0, MAD = 3.0, mad_sigma = 4.4478
            FovMetricRecord {
                fov_id: "fov_t1".into(),
                condition: "treated".into(),
                biological_replicate_id: "donor_3".into(),
                primary_metric_value: 20.0,
            },
            FovMetricRecord {
                fov_id: "fov_t2".into(),
                condition: "treated".into(),
                biological_replicate_id: "donor_3".into(),
                primary_metric_value: 22.0,
            },
            FovMetricRecord {
                fov_id: "fov_t3".into(),
                condition: "treated".into(),
                biological_replicate_id: "donor_4".into(),
                primary_metric_value: 25.0,
            },
            FovMetricRecord {
                fov_id: "fov_t4".into(),
                condition: "treated".into(),
                biological_replicate_id: "donor_4".into(),
                primary_metric_value: 26.0,
            },
            FovMetricRecord {
                fov_id: "fov_t5".into(),
                condition: "treated".into(),
                biological_replicate_id: "donor_4".into(),
                primary_metric_value: 40.0,
            },
        ];

        let report = select_objective_representative_fovs(&cohort).unwrap();
        assert_eq!(report.total_fovs, 12);
        assert_eq!(report.condition_count, 2);

        let ctrl = &report.conditions[0];
        assert_eq!(ctrl.condition, "control");
        assert_eq!(ctrl.replicate_count, 2);
        assert!((ctrl.condition_median - 10.8).abs() < 1e-12);
        assert!((ctrl.condition_mad_sigma - 0.59304).abs() < 1e-12);
        assert_eq!(ctrl.selected_representative.fov_id, "fov_c4");
        assert_eq!(ctrl.selected_representative.rank, 1);
        assert!(ctrl.selected_representative.robust_z_score < 1e-12);
        assert!(!ctrl.selected_representative.is_outlier);

        let treated = &report.conditions[1];
        assert_eq!(treated.condition, "treated");
        assert_eq!(treated.selected_representative.fov_id, "fov_t3");
        assert!((treated.condition_median - 25.0).abs() < 1e-12);
        assert!((treated.condition_mad_sigma - (1.4826 * 3.0)).abs() < 1e-12);

        // Audit objective median FOV -> no cherry-pick warning
        let ok_audit = audit_selected_representative("fov_c4", &cohort).unwrap();
        assert!(!ok_audit.cherry_pick_warning);
        assert!(ok_audit.warning_message.is_none());
        assert_eq!(ok_audit.selected_rank, 1);
        assert_eq!(ok_audit.recommended_fov_id, "fov_c4");

        // Audit extreme outlier FOV -> triggers cherry_pick_warning (> 1.5 SD)
        let warn_audit = audit_selected_representative("fov_c7", &cohort).unwrap();
        assert!(warn_audit.cherry_pick_warning);
        assert!(warn_audit.robust_z_score > 7.0);
        assert_eq!(warn_audit.selected_rank, 7);
        assert_eq!(warn_audit.recommended_fov_id, "fov_c4");
        assert!(warn_audit
            .warning_message
            .as_deref()
            .unwrap()
            .contains("Cherry-pick warning"));

        // Audit outlier in treated group: (40 - 25) / (1.4826 * 3) = 3.372 > 1.5
        let warn_treated = audit_selected_representative("fov_t5", &cohort).unwrap();
        assert!(warn_treated.cherry_pick_warning);
        assert_eq!(warn_treated.recommended_fov_id, "fov_t3");

        // Unknown FOV ID rejected
        assert!(audit_selected_representative("missing_fov", &cohort).is_err());
    }

    #[test]
    fn crdt_annotation_log_merge_commutativity_associativity_idempotence_and_tamper() {
        // Branch A (Alice)
        let mut log_a = AnnotationOpLog::new("mito_study_01").unwrap();
        log_a
            .append_op(
                "op_a1",
                "alice",
                "src_01",
                AnnotationOpKind::AddRoi,
                r#"{"roi_id":"r1","x":10,"y":20}"#,
            )
            .unwrap();
        log_a
            .append_op(
                "op_a2",
                "alice",
                "src_01",
                AnnotationOpKind::ScoreClass,
                r#"{"roi_id":"r1","class":2}"#,
            )
            .unwrap();

        // Branch B (Bob, concurrent offline edits)
        let mut log_b = AnnotationOpLog::new("mito_study_01").unwrap();
        log_b
            .append_op(
                "op_b1",
                "bob",
                "src_01",
                AnnotationOpKind::SplitMask,
                r#"{"instance_id":7,"cut":[[1,1],[9,9]]}"#,
            )
            .unwrap();
        log_b
            .append_op(
                "op_b2",
                "bob",
                "src_01",
                AnnotationOpKind::UpdateRoi,
                r#"{"roi_id":"r2","radius":14.5}"#,
            )
            .unwrap();

        // Branch C (Carol, concurrent offline edit + delete/merge)
        let mut log_c = AnnotationOpLog::new("mito_study_01").unwrap();
        log_c
            .append_op(
                "op_c1",
                "carol",
                "src_01",
                AnnotationOpKind::MergeMask,
                r#"{"instances":[3,4]}"#,
            )
            .unwrap();
        log_c
            .append_op(
                "op_c2",
                "carol",
                "src_01",
                AnnotationOpKind::DeleteRoi,
                r#"{"roi_id":"r_artifact"}"#,
            )
            .unwrap();

        // Commutativity: merge(A, B) == merge(B, A)
        let ab = merge_annotation_logs(&log_a, &log_b).unwrap();
        let ba = merge_annotation_logs(&log_b, &log_a).unwrap();
        assert_eq!(ab, ba);
        assert_eq!(ab.ops.len(), 4);
        assert_eq!(
            ab.ops
                .iter()
                .map(|o| (o.lamport_ts, o.author_id.as_str(), o.op_id.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (1, "alice", "op_a1"),
                (1, "bob", "op_b1"),
                (2, "alice", "op_a2"),
                (2, "bob", "op_b2"),
            ]
        );

        // Idempotence: merge(A, A) == A and merge(AB, AB) == AB
        assert_eq!(merge_annotation_logs(&log_a, &log_a).unwrap(), log_a);
        assert_eq!(merge_annotation_logs(&ab, &ab).unwrap(), ab);

        // Associativity: merge(merge(A, B), C) == merge(A, merge(B, C))
        let ab_c = merge_annotation_logs(&ab, &log_c).unwrap();
        let bc = merge_annotation_logs(&log_b, &log_c).unwrap();
        let a_bc = merge_annotation_logs(&log_a, &bc).unwrap();
        assert_eq!(ab_c, a_bc);
        assert_eq!(ab_c.ops.len(), 6);

        // Continuing to append after merge stays causally valid & commutative with older branch
        let mut ab_plus = ab.clone();
        ab_plus
            .append_op(
                "op_a3",
                "alice",
                "src_01",
                AnnotationOpKind::ScoreClass,
                r#"{"roi_id":"r2","class":3}"#,
            )
            .unwrap();
        let m1 = merge_annotation_logs(&ab_plus, &log_c).unwrap();
        let m2 = merge_annotation_logs(&log_c, &ab_plus).unwrap();
        assert_eq!(m1, m2);
        assert_eq!(m1.ops.len(), 7);

        // Tamper detection 1: mutate payload -> rejected
        let mut tampered_payload = log_a.clone();
        tampered_payload.ops[0].payload = r#"{"roi_id":"r1","x":999,"y":20}"#.into();
        assert!(matches!(
            validate_annotation_log(&tampered_payload),
            Err(EngineError::ForbiddenOperation(_))
        ));
        assert!(merge_annotation_logs(&tampered_payload, &log_b).is_err());

        // Tamper detection 2: break prev_hash chain & recompute op_hash/root -> rejected
        let mut broken_chain = log_a.clone();
        let forged_op = make_annotation_op(
            "op_a2",
            2,
            "alice",
            "src_01",
            AnnotationOpKind::ScoreClass,
            r#"{"roi_id":"r1","class":2}"#,
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        )
        .unwrap();
        broken_chain.ops[1] = forged_op;
        broken_chain.log_root_sha256 =
            compute_annotation_log_root(&broken_chain.study_id, &broken_chain.ops);
        assert!(matches!(
            validate_annotation_log(&broken_chain),
            Err(EngineError::ForbiddenOperation(_))
        ));

        // Tamper detection 3: equivocation (same op_id, different content) -> rejected on merge
        let mut equiv = AnnotationOpLog::new("mito_study_01").unwrap();
        equiv
            .append_op(
                "op_a1",
                "alice",
                "src_01",
                AnnotationOpKind::AddRoi,
                r#"{"roi_id":"r1","x":777,"y":20}"#,
            )
            .unwrap();
        assert!(matches!(
            merge_annotation_logs(&log_a, &equiv),
            Err(EngineError::ForbiddenOperation(_))
        ));
    }

    #[test]
    fn inter_rater_agreement_exact_analytical_cohen_fleiss_mask_bland_altman() {
        // 1. Exact analytical Cohen's kappa (3-class ordinal confusion matrix):
        //    Rater A \ Rater B | 0 | 1 | 2 | row_sum
        //    0                 | 5 | 2 | 0 | 7
        //    1                 | 1 | 6 | 1 | 8
        //    2                 | 0 | 1 | 4 | 5
        //    col_sum           | 6 | 9 | 5 | N = 20
        //
        // Unweighted:
        //   P_o = (5 + 6 + 4) / 20 = 15/20 = 0.75
        //   P_e = (7*6 + 8*9 + 5*5) / 400 = (42 + 72 + 25) / 400 = 139 / 400 = 0.3475
        //   kappa = (0.75 - 0.3475) / (1 - 0.3475) = 0.4025 / 0.6525 = 161 / 261 = 0.6168582375478927
        //
        // Quadratic-weighted (k = 3, denom = 4):
        //   w(0,1)=w(1,0)=w(1,2)=w(2,1)=0.25, w(0,2)=w(2,0)=1.0
        //   D_o = (0.25 * (2 + 1 + 1 + 1) + 1.0 * (0 + 0)) / 20 = 1.25 / 20 = 0.0625
        //   D_e = (0.25*(7*9 + 8*6 + 8*5 + 5*9) + 1.0*(7*5 + 5*6)) / 400
        //       = (0.25*(63 + 48 + 40 + 45) + 65) / 400
        //       = (0.25*196 + 65) / 400 = (49 + 65) / 400 = 114 / 400 = 0.285
        //   QWK = 1 - 0.0625 / 0.285 = 1 - 25/114 = 89/114 = 0.7807017543859649
        let mut rater_a = Vec::new();
        let mut rater_b = Vec::new();
        let cells = [
            (0usize, 0usize, 5usize),
            (0, 1, 2),
            (1, 0, 1),
            (1, 1, 6),
            (1, 2, 1),
            (2, 1, 1),
            (2, 2, 4),
        ];
        for (a, b, count) in cells {
            for _ in 0..count {
                rater_a.push(a);
                rater_b.push(b);
            }
        }

        // Binary identity check: for k = 2, unweighted kappa == quadratic-weighted kappa
        let bin_res = compute_cohen_kappa(&[0, 0, 1, 1, 0, 1], &[0, 1, 1, 1, 0, 0], None).unwrap();
        assert!(
            (bin_res.unweighted_kappa - bin_res.quadratic_weighted_kappa).abs() < 1e-12,
            "for binary classes, unweighted and QWK must match exactly"
        );

        // 2. Exact analytical Fleiss' kappa (classic Fleiss 1971 benchmark: N=10, M=14, K=5)
        //    Exact theoretical values:
        //      P_bar   = 0.378021978021978
        //      P_bar_e = 0.2127551020408163
        //      kappa_F = 0.20993070442195522
        let fleiss_1971_counts = vec![
            vec![0, 0, 0, 0, 14],
            vec![0, 2, 6, 4, 2],
            vec![0, 0, 3, 5, 6],
            vec![0, 3, 9, 2, 0],
            vec![2, 2, 8, 1, 1],
            vec![7, 7, 0, 0, 0],
            vec![3, 2, 6, 3, 0],
            vec![2, 5, 3, 2, 2],
            vec![6, 5, 2, 1, 0],
            vec![0, 2, 2, 3, 7],
        ];
        let fk_1971 = compute_fleiss_kappa_from_counts(&fleiss_1971_counts).unwrap();
        assert_eq!(fk_1971.n_subjects, 10);
        assert_eq!(fk_1971.n_raters, 14);
        assert_eq!(fk_1971.num_categories, 5);
        assert!((fk_1971.p_bar - 0.378_021_978_021_978).abs() < 1e-12);
        assert!((fk_1971.p_bar_expected - 0.212_755_102_040_816_3).abs() < 1e-12);
        assert!((fk_1971.fleiss_kappa - 0.209_930_704_421_955_22).abs() < 1e-12);

        // Also test per-rater assignment form with 3 raters x 4 subjects:
        // Subject 0: [0,0,0] -> P_0 = 1.0
        // Subject 1: [1,1,1] -> P_1 = 1.0
        // Subject 2: [0,1,0] -> P_2 = (2*1 + 1*0) / 6 = 1/3
        // Subject 3: [1,1,0] -> P_3 = (1*0 + 2*1) / 6 = 1/3
        // Total ratings = 12: cat 0 has 6 (p0 = 0.5), cat 1 has 6 (p1 = 0.5) -> P_e = 0.5
        // P_bar = (1 + 1 + 1/3 + 1/3) / 4 = 2/3
        // kappa = (2/3 - 1/2) / (1 - 1/2) = (1/6) / (1/2) = 1/3
        let fleiss_3raters = vec![
            vec![0, 1, 0, 1],
            vec![0, 1, 1, 1],
            vec![0, 1, 0, 0],
        ];

        // 3. Pairwise mask Dice & IoU across 3 raters
        //    Mask A: 4 foreground pixels [1, 1, 1, 1, 0, 0]
        //    Mask B: 4 foreground pixels [0, 1, 2, 2, 3, 0] -> inter(A,B)=3, union=5 -> Dice=6/8=0.75, IoU=3/5=0.6
        //    Mask C: 2 foreground pixels [0, 0, 1, 1, 0, 0] -> inter(A,C)=2, union=4 -> Dice=4/6=2/3, IoU=2/4=0.5
        //                                                   -> inter(B,C)=2, union=4 -> Dice=4/6=2/3, IoU=2/4=0.5
        let masks = vec![
            RaterMaskRecord {
                rater_id: "rater_a".into(),
                mask: vec![1, 1, 1, 1, 0, 0],
            },
            RaterMaskRecord {
                rater_id: "rater_b".into(),
                mask: vec![0, 1, 2, 2, 3, 0],
            },
            RaterMaskRecord {
                rater_id: "rater_c".into(),
                mask: vec![0, 0, 1, 1, 0, 0],
            },
        ];

        // 4. Exact analytical Bland-Altman:
        //    a = [10.0, 12.0, 14.0, 16.0, 18.0]
        //    b = [ 9.0, 10.0, 11.0, 12.0, 13.0]
        //    diff = a - b = [1.0, 2.0, 3.0, 4.0, 5.0]
        //    bias = 3.0
        //    var_diff (ddof=1) = (4 + 1 + 0 + 1 + 4) / 4 = 10 / 4 = 2.5 -> sd_diff = sqrt(2.5)
        //    loa_lower = 3.0 - 1.96 * sqrt(2.5)
        //    loa_upper = 3.0 + 1.96 * sqrt(2.5)
        let ba_a = vec![10.0, 12.0, 14.0, 16.0, 18.0];
        let ba_b = vec![9.0, 10.0, 11.0, 12.0, 13.0];

        let report = compute_inter_rater_agreement(&InterRaterAgreementInput {
            cohen_pair: Some((rater_a, rater_b)),
            cohen_num_categories: Some(3),
            fleiss_ratings: Some(fleiss_3raters),
            rater_masks: masks,
            bland_altman_pair: Some((ba_a, ba_b)),
        })
        .unwrap();

        let ck = report.cohen_kappa.unwrap();
        assert_eq!(ck.n_items, 20);
        assert_eq!(ck.num_categories, 3);
        assert!((ck.p_observed - 0.75).abs() < 1e-12);
        assert!((ck.p_expected - 0.3475).abs() < 1e-12);
        assert!((ck.unweighted_kappa - (161.0 / 261.0)).abs() < 1e-12);
        assert!((ck.observed_weighted_disagreement - 0.0625).abs() < 1e-12);
        assert!((ck.expected_weighted_disagreement - 0.285).abs() < 1e-12);
        assert!((ck.quadratic_weighted_kappa - (89.0 / 114.0)).abs() < 1e-12);

        let fk = report.fleiss_kappa.unwrap();
        assert_eq!(fk.n_subjects, 4);
        assert_eq!(fk.n_raters, 3);
        assert!((fk.p_bar - (2.0 / 3.0)).abs() < 1e-12);
        assert!((fk.p_bar_expected - 0.5).abs() < 1e-12);
        assert!((fk.fleiss_kappa - (1.0 / 3.0)).abs() < 1e-12);

        let ma = report.mask_agreement.unwrap();
        assert_eq!(ma.rater_count, 3);
        assert_eq!(ma.pair_count, 3);
        assert!((ma.pairs[0].dice - 0.75).abs() < 1e-12);
        assert!((ma.pairs[0].iou - 0.6).abs() < 1e-12);
        assert!((ma.pairs[1].dice - (2.0 / 3.0)).abs() < 1e-12);
        assert!((ma.pairs[1].iou - 0.5).abs() < 1e-12);
        assert!((ma.mean_dice - ((0.75 + 2.0 / 3.0 + 2.0 / 3.0) / 3.0)).abs() < 1e-12);
        assert!((ma.mean_iou - ((0.6 + 0.5 + 0.5) / 3.0)).abs() < 1e-12);

        let ba = report.bland_altman.unwrap();
        let expected_sd = det_sqrt(2.5);
        assert_eq!(ba.n, 5);
        assert!((ba.bias - 3.0).abs() < 1e-12);
        assert!((ba.sd_diff - expected_sd).abs() < 1e-12);
        assert!((ba.loa_lower - (3.0 - 1.96 * expected_sd)).abs() < 1e-12);
        assert!((ba.loa_upper - (3.0 + 1.96 * expected_sd)).abs() < 1e-12);
        assert!((ba.within_loa_fraction - 1.0).abs() < 1e-12);
    }

    #[test]
    fn study_manifest_v1_backwards_compatibility_with_blinding_and_crdt() {
        // Legacy pixelogy-study-v1 JSON without blinding_state or annotation_log deserializes cleanly
        let mut legacy = StudyManifest::new(
            "legacy_study_01",
            "Legacy Study",
            "2026-01-01T00:00:00Z",
        )
        .unwrap();
        legacy.provenance_root_sha256 = compute_study_provenance_root(&legacy);
        let json = serde_json::to_string(&legacy).unwrap();
        assert!(!json.contains("blinding_state"));
        assert!(!json.contains("annotation_log"));

        let parsed: StudyManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(parsed, legacy);
        validate_study_manifest(&parsed).unwrap();

        // Attaching valid blinding_state + annotation_log validates cleanly and seals into root
        let mut upgraded = parsed.clone();
        upgraded.blinding_state = Some(
            blind_study(&demo_blinding_samples(), "manifest-key", 99).unwrap(),
        );
        let mut log = AnnotationOpLog::new("legacy_study_01").unwrap();
        log.append_op(
            "op_1",
            "analyst_1",
            "src_01",
            AnnotationOpKind::AddRoi,
            r#"{"roi":"a"}"#,
        )
        .unwrap();
        upgraded.annotation_log = Some(log);
        let new_root = compute_study_provenance_root(&upgraded);
        assert_ne!(new_root, legacy.provenance_root_sha256);
        upgraded.provenance_root_sha256 = new_root;
        validate_study_manifest(&upgraded).unwrap();

        // Tampering with embedded blinding_state fails validate_study_manifest
        let mut bad = upgraded.clone();
        bad.blinding_state.as_mut().unwrap().seed += 1;
        assert!(validate_study_manifest(&bad).is_err());
    }
}
