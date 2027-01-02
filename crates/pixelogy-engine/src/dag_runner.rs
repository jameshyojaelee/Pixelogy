//! Executable deterministic `QuantDag` pipeline runner, intermediate node cache,
//! parameter-sweep engine, and 1-click Slurm / Nextflow (`nf-core`) / Snakemake
//! HPC workflow exporters.
//!
//! Scientific & determinism guarantees:
//! - 100% pure Rust, zero `unsafe`, zero new dependencies (`libm`, `BTreeMap`, `sha2`, `blake3`),
//!   compiling identically on native desktop/HPC and `wasm32-unknown-unknown` with 0-bit parity.
//! - Strictly enforces `crate::dag::validate_pipeline` (`Display != Quantification` firewall,
//!   cycle rejection, and prohibited pixel-retouching op rejection) BEFORE every execution,
//!   parameter sweep, deserialization, or HPC workflow export.
//! - All quantitative node inputs and outputs flow in linear calibrated `f64` intensity space
//!   wrapped in phantom-typed `QuantTensorRef<QuantPlane>`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use pixelogy_codecs::types::PixelBuffer;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::assays::{
    quantify_clonogenic_plate_with_mask, quantify_scratch_wound_series_with_masks,
    quantify_spheroid_with_mask, ColonyAssayParams, ScratchWoundParams, WellSpec,
};
use crate::blot::{
    deconvolve_lane_peaks, local_lane_border_median, quantify_dot_blot, rolling_ball_background,
    sliding_paraboloid_background, track_curved_lanes, valley_to_valley_baseline, BorderMode,
    DotBlotGridSpec, LaneTrackingParams, PeakDeconvParams, PolarityMode,
};
use crate::dag::{
    is_forbidden_retouch_op, validate_pipeline, DisplayDag, DisplayInputRef, PipelineEdge,
    PipelineValidationReport, QuantDag, QuantInputRef, QuantNode, QuantNodeId, QuantOp,
    QuantTensorRef, RawAssetId,
};
use crate::error::{EngineError, EngineResult};
use crate::math::{det_round, mean_std_f64, median_f64, neumaier_sum_f64, pixel_buffer_to_f64};
use crate::microscopy::{
    auto_threshold, compute_colocalization, detect_puncta_dog_in_roi, detect_puncta_log_in_roi,
    flat_field_correct, phase_cross_correlation_2d, segment_nuclei_watershed, spectral_unmix_nnls,
    voronoi_cytoplasmic_rings, ColocalizationParams, NucleiWatershedParams, PunctaDetectParams,
    ThresholdMethod,
};
use crate::provenance::bytes_to_hex;
use crate::spatial::{compute_ripley_k_l, extract_cell_table};

/// Canonical schema identifier for `PipelineRecipeV1`.
pub const PIPELINE_SCHEMA_VERSION_V1: &str = "pixelogy-pipeline-v1";

/// Default upper bound on Cartesian parameter-sweep combinations to protect against OOM.
pub const DEFAULT_MAX_SWEEP_COMBINATIONS: usize = 10_000;

// ---------------------------------------------------------------------------
// Canonical JSON, YAML & Cryptographic Hashing Primitives
// ---------------------------------------------------------------------------

#[inline]
fn canonical_f64_bits(v: f64) -> u64 {
    if v == 0.0 {
        0.0_f64.to_bits()
    } else if v.is_nan() {
        f64::NAN.to_bits()
    } else {
        v.to_bits()
    }
}

fn update_both_bytes(sha: &mut Sha256, b3: &mut blake3::Hasher, bytes: &[u8]) {
    sha.update(bytes);
    b3.update(bytes);
}

fn update_both_len_prefixed(sha: &mut Sha256, b3: &mut blake3::Hasher, bytes: &[u8]) {
    let len_le = (bytes.len() as u64).to_le_bytes();
    update_both_bytes(sha, b3, &len_le);
    update_both_bytes(sha, b3, bytes);
}

fn update_both_opt_f64(sha: &mut Sha256, b3: &mut blake3::Hasher, val: Option<f64>) {
    match val {
        None => update_both_bytes(sha, b3, &[0u8]),
        Some(v) => {
            update_both_bytes(sha, b3, &[1u8]);
            update_both_bytes(sha, b3, &canonical_f64_bits(v).to_le_bytes());
        }
    }
}

fn write_canonical_json_into(out: &mut String, value: &serde_json::Value) -> EngineResult<()> {
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(EngineError::NumericalError(
                        "canonical JSON cannot encode non-finite float".into(),
                    ));
                }
                let canon = if f == 0.0 { 0.0 } else { f };
                let s = serde_json::to_string(&canon).map_err(|e| {
                    EngineError::NumericalError(format!("failed to encode canonical float: {e}"))
                })?;
                out.push_str(&s);
            } else {
                out.push_str(&n.to_string());
            }
        }
        serde_json::Value::String(s) => {
            let encoded = serde_json::to_string(s).map_err(|e| {
                EngineError::InvalidInput(format!("failed to JSON-encode string: {e}"))
            })?;
            out.push_str(&encoded);
        }
        serde_json::Value::Array(items) => {
            out.push('[');
            for (idx, item) in items.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                write_canonical_json_into(out, item)?;
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            // Explicitly sort through BTreeMap so key order is independent of serde_json features.
            let sorted: BTreeMap<&str, &serde_json::Value> =
                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
            out.push('{');
            for (idx, (k, v)) in sorted.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let enc_k = serde_json::to_string(k).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to JSON-encode key: {e}"))
                })?;
                out.push_str(&enc_k);
                out.push(':');
                write_canonical_json_into(out, v)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Produce deterministic compact canonical JSON (sorted object keys, `-0.0` canonicalized to `0.0`).
pub fn to_canonical_json_string(value: &serde_json::Value) -> EngineResult<String> {
    let mut out = String::new();
    write_canonical_json_into(&mut out, value)?;
    Ok(out)
}

fn sha256_canonical_json(domain: &[u8], value: &serde_json::Value) -> EngineResult<String> {
    let json = to_canonical_json_string(value)?;
    let mut h = Sha256::new();
    h.update(domain);
    h.update((json.len() as u64).to_le_bytes());
    h.update(json.as_bytes());
    Ok(bytes_to_hex(h.finalize().as_slice()))
}

fn yaml_needs_quotes(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    let lower = s.to_ascii_lowercase();
    if matches!(
        lower.as_str(),
        "null" | "~" | "true" | "false" | "yes" | "no" | "on" | "off" | ".nan" | ".inf" | "-.inf"
    ) {
        return true;
    }
    if s.parse::<i64>().is_ok() || s.parse::<f64>().is_ok() {
        return true;
    }
    if s.starts_with(char::is_whitespace) || s.ends_with(char::is_whitespace) {
        return true;
    }
    if let Some(first) = s.chars().next() {
        if matches!(
            first,
            '-' | '?'
                | ':'
                | ','
                | '['
                | ']'
                | '{'
                | '}'
                | '#'
                | '&'
                | '*'
                | '!'
                | '|'
                | '>'
                | '\''
                | '"'
                | '%'
                | '@'
                | '`'
        ) {
            return true;
        }
    }
    s.chars().any(|c| {
        c.is_control()
            || matches!(
                c,
                ':' | '#' | '[' | ']' | '{' | '}' | ',' | '"' | '\'' | '\\' | '\n' | '\r' | '\t'
            )
    })
}

fn format_yaml_scalar_str(s: &str) -> EngineResult<String> {
    if yaml_needs_quotes(s) {
        serde_json::to_string(s)
            .map_err(|e| EngineError::InvalidInput(format!("failed to YAML-quote string: {e}")))
    } else {
        Ok(s.to_string())
    }
}

fn write_yaml_value(
    out: &mut String,
    value: &serde_json::Value,
    indent: usize,
) -> EngineResult<()> {
    let pad = " ".repeat(indent);
    match value {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                out.push_str(&i.to_string());
            } else if let Some(u) = n.as_u64() {
                out.push_str(&u.to_string());
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() {
                    return Err(EngineError::NumericalError(
                        "canonical YAML cannot encode non-finite float".into(),
                    ));
                }
                let canon = if f == 0.0 { 0.0 } else { f };
                let s = serde_json::to_string(&canon).map_err(|e| {
                    EngineError::NumericalError(format!("failed to format YAML float: {e}"))
                })?;
                out.push_str(&s);
            } else {
                out.push_str(&n.to_string());
            }
        }
        serde_json::Value::String(s) => {
            out.push_str(&format_yaml_scalar_str(s)?);
        }
        serde_json::Value::Array(items) => {
            if items.is_empty() {
                out.push_str("[]");
            } else {
                for (idx, item) in items.iter().enumerate() {
                    if idx > 0 {
                        out.push('\n');
                        out.push_str(&pad);
                    }
                    match item {
                        serde_json::Value::Object(map) if !map.is_empty() => {
                            out.push_str("- ");
                            let sorted: BTreeMap<&str, &serde_json::Value> =
                                map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                            for (k_idx, (k, v)) in sorted.iter().enumerate() {
                                if k_idx > 0 {
                                    out.push('\n');
                                    out.push_str(&" ".repeat(indent + 2));
                                }
                                out.push_str(&format_yaml_scalar_str(k)?);
                                match v {
                                    serde_json::Value::Object(inner) if !inner.is_empty() => {
                                        out.push_str(":\n");
                                        out.push_str(&" ".repeat(indent + 4));
                                        write_yaml_value(out, v, indent + 4)?;
                                    }
                                    serde_json::Value::Array(inner) if !inner.is_empty() => {
                                        out.push_str(":\n");
                                        out.push_str(&" ".repeat(indent + 4));
                                        write_yaml_value(out, v, indent + 4)?;
                                    }
                                    _ => {
                                        out.push_str(": ");
                                        write_yaml_value(out, v, indent + 4)?;
                                    }
                                }
                            }
                        }
                        serde_json::Value::Array(inner) if !inner.is_empty() => {
                            out.push_str("-\n");
                            out.push_str(&" ".repeat(indent + 2));
                            write_yaml_value(out, item, indent + 2)?;
                        }
                        _ => {
                            out.push_str("- ");
                            write_yaml_value(out, item, indent + 2)?;
                        }
                    }
                }
            }
        }
        serde_json::Value::Object(map) => {
            if map.is_empty() {
                out.push_str("{}");
            } else {
                let sorted: BTreeMap<&str, &serde_json::Value> =
                    map.iter().map(|(k, v)| (k.as_str(), v)).collect();
                for (idx, (k, v)) in sorted.iter().enumerate() {
                    if idx > 0 {
                        out.push('\n');
                        out.push_str(&pad);
                    }
                    out.push_str(&format_yaml_scalar_str(k)?);
                    match v {
                        serde_json::Value::Object(inner) if !inner.is_empty() => {
                            out.push_str(":\n");
                            out.push_str(&" ".repeat(indent + 2));
                            write_yaml_value(out, v, indent + 2)?;
                        }
                        serde_json::Value::Array(inner) if !inner.is_empty() => {
                            out.push_str(":\n");
                            out.push_str(&" ".repeat(indent + 2));
                            write_yaml_value(out, v, indent + 2)?;
                        }
                        _ => {
                            out.push_str(": ");
                            write_yaml_value(out, v, indent + 2)?;
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// 1. PipelineRecipeV1 & Parameter Sweep Specification
// ---------------------------------------------------------------------------

/// One grid dimension of a deterministic parameter sweep targeting a `QuantNode`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSweepAxis {
    pub node_id: QuantNodeId,
    /// Dot-separated path inside `node.params` (e.g. `"radius_px"` or `"h_maxima_h"`).
    pub param_path: String,
    /// Ordered candidate values evaluated across the Cartesian grid.
    pub values: Vec<serde_json::Value>,
}

/// Versioned, cryptographically sealed, firewall-validated Pixelogy pipeline recipe.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PipelineRecipeV1 {
    pub schema_version: String,
    pub name: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub raw_assets: Vec<RawAssetId>,
    pub quant_dag: QuantDag,
    pub display_dag: DisplayDag,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_edges: Vec<PipelineEdge>,
    #[serde(default)]
    pub parameter_sweeps: Vec<ParameterSweepAxis>,
    #[serde(default)]
    pub recipe_sha256: String,
}

#[derive(Serialize)]
struct RecipeHashPayload<'a> {
    schema_version: &'a str,
    name: &'a str,
    raw_assets: &'a [RawAssetId],
    quant_dag: &'a QuantDag,
    display_dag: &'a DisplayDag,
    extra_edges: &'a [PipelineEdge],
    parameter_sweeps: &'a [ParameterSweepAxis],
}

impl PipelineRecipeV1 {
    /// Construct a new validated and SHA-256-sealed `PipelineRecipeV1`.
    pub fn new(
        name: impl Into<String>,
        quant_dag: QuantDag,
        display_dag: DisplayDag,
    ) -> EngineResult<Self> {
        let mut recipe = Self {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.to_string(),
            name: name.into(),
            raw_assets: Vec::new(),
            quant_dag,
            display_dag,
            extra_edges: Vec::new(),
            parameter_sweeps: Vec::new(),
            recipe_sha256: String::new(),
        };
        recipe.seal()?;
        Ok(recipe)
    }

    /// Attach explicit raw asset declarations and re-seal `recipe_sha256`.
    pub fn with_raw_assets(mut self, raw_assets: Vec<RawAssetId>) -> EngineResult<Self> {
        self.raw_assets = raw_assets;
        self.recipe_sha256.clear();
        self.seal()?;
        Ok(self)
    }

    /// Attach parameter sweep axes and re-seal `recipe_sha256`.
    pub fn with_parameter_sweeps(
        mut self,
        parameter_sweeps: Vec<ParameterSweepAxis>,
    ) -> EngineResult<Self> {
        self.parameter_sweeps = parameter_sweeps;
        self.recipe_sha256.clear();
        self.seal()?;
        Ok(self)
    }

    /// Attach untyped extra edges (useful for validating deserialized external graphs).
    pub fn with_extra_edges(mut self, extra_edges: Vec<PipelineEdge>) -> Self {
        self.extra_edges = extra_edges;
        self
    }

    /// Collect the effective raw asset IDs used for firewall validation.
    /// If `self.raw_assets` is non-empty, returns it verbatim (preserving duplicate/missing checks);
    /// otherwise infers the sorted unique set of `RawAssetId`s referenced by quant/display nodes.
    pub fn effective_raw_assets(&self) -> Vec<RawAssetId> {
        if !self.raw_assets.is_empty() {
            return self.raw_assets.clone();
        }
        let mut ids: BTreeSet<String> = BTreeSet::new();
        for node in &self.quant_dag.nodes {
            for inp in &node.inputs {
                if let QuantInputRef::RawAsset { asset_id, .. } = inp {
                    ids.insert(asset_id.0.clone());
                }
            }
        }
        for node in &self.display_dag.nodes {
            for inp in &node.inputs {
                if let DisplayInputRef::RawAsset { asset_id, .. } = inp {
                    ids.insert(asset_id.0.clone());
                }
            }
        }
        ids.into_iter().map(RawAssetId).collect()
    }

    /// Compute the canonical SHA-256 digest of this recipe (excluding `recipe_sha256` itself).
    pub fn compute_recipe_sha256(&self) -> EngineResult<String> {
        let payload = RecipeHashPayload {
            schema_version: &self.schema_version,
            name: &self.name,
            raw_assets: &self.raw_assets,
            quant_dag: &self.quant_dag,
            display_dag: &self.display_dag,
            extra_edges: &self.extra_edges,
            parameter_sweeps: &self.parameter_sweeps,
        };
        let value = serde_json::to_value(&payload).map_err(|e| {
            EngineError::InvalidInput(format!("failed to serialize recipe payload: {e}"))
        })?;
        sha256_canonical_json(b"PIXELOLOGY_PIPELINE_RECIPE_V1\0", &value)
    }

    /// Validate against the scientific integrity firewall and seal `self.recipe_sha256`.
    pub fn seal(&mut self) -> EngineResult<String> {
        self.recipe_sha256.clear();
        self.validate(None)?;
        let digest = self.compute_recipe_sha256()?;
        self.recipe_sha256 = digest.clone();
        Ok(digest)
    }

    /// Strictly enforce schema version, `recipe_sha256` integrity, sweep validity, and
    /// `crate::dag::validate_pipeline` (`Display != Quantification` firewall, cycle detection,
    /// and forbidden retouch op rejection).
    pub fn validate(
        &self,
        runtime_raw_assets: Option<&[RawAssetId]>,
    ) -> EngineResult<PipelineValidationReport> {
        if self.schema_version != PIPELINE_SCHEMA_VERSION_V1 {
            return Err(EngineError::InvalidInput(format!(
                "unsupported pipeline schema_version '{}' (expected '{}')",
                self.schema_version, PIPELINE_SCHEMA_VERSION_V1
            )));
        }
        if self.name.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "pipeline recipe name must not be empty".into(),
            ));
        }
        if !self.recipe_sha256.is_empty() {
            let expected = self.compute_recipe_sha256()?;
            if self.recipe_sha256 != expected {
                return Err(EngineError::DagFirewallViolation(format!(
                    "recipe_sha256 mismatch: declared '{}', computed '{}'",
                    self.recipe_sha256, expected
                )));
            }
        }

        // Validate parameter sweep definitions against existing QuantNodes.
        let quant_ids: BTreeSet<&str> = self
            .quant_dag
            .nodes
            .iter()
            .map(|n| n.id.0.as_str())
            .collect();
        for axis in &self.parameter_sweeps {
            if !quant_ids.contains(axis.node_id.0.as_str()) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "parameter sweep targets unknown quant node '{}'",
                    axis.node_id.0
                )));
            }
            if axis.param_path.trim().is_empty()
                || axis.param_path.split('.').any(|seg| seg.trim().is_empty())
            {
                return Err(EngineError::InvalidInput(format!(
                    "invalid parameter sweep param_path '{}' for node '{}'",
                    axis.param_path, axis.node_id.0
                )));
            }
            if axis.values.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "parameter sweep axis '{}.{}' must contain at least one value",
                    axis.node_id.0, axis.param_path
                )));
            }
        }

        let effective_raws: Vec<RawAssetId> = match runtime_raw_assets {
            Some(supplied) => {
                if !self.raw_assets.is_empty() {
                    let supplied_set: BTreeSet<&str> =
                        supplied.iter().map(|r| r.0.as_str()).collect();
                    for declared in &self.raw_assets {
                        if !supplied_set.contains(declared.0.as_str()) {
                            return Err(EngineError::DagFirewallViolation(format!(
                                "declared raw asset '{}' was not supplied at runtime",
                                declared.0
                            )));
                        }
                    }
                }
                supplied.to_vec()
            }
            None => self.effective_raw_assets(),
        };

        validate_pipeline(
            &effective_raws,
            &self.quant_dag,
            &self.display_dag,
            &self.extra_edges,
        )
    }

    /// Serialize this validated recipe into canonical compact JSON with sorted object keys.
    pub fn to_canonical_json(&self) -> EngineResult<String> {
        self.validate(None)?;
        let mut copy = self.clone();
        if copy.recipe_sha256.is_empty() {
            copy.recipe_sha256 = copy.compute_recipe_sha256()?;
        }
        let val = serde_json::to_value(&copy).map_err(|e| {
            EngineError::InvalidInput(format!("failed to serialize recipe to JSON: {e}"))
        })?;
        to_canonical_json_string(&val)
    }

    /// Serialize this validated recipe into canonical deterministic YAML (sorted keys, 2-space indent).
    pub fn to_canonical_yaml(&self) -> EngineResult<String> {
        self.validate(None)?;
        let mut copy = self.clone();
        if copy.recipe_sha256.is_empty() {
            copy.recipe_sha256 = copy.compute_recipe_sha256()?;
        }
        let val = serde_json::to_value(&copy).map_err(|e| {
            EngineError::InvalidInput(format!("failed to serialize recipe to YAML: {e}"))
        })?;
        let mut out = String::new();
        write_yaml_value(&mut out, &val, 0)?;
        out.push('\n');
        Ok(out)
    }

    /// Parse a JSON recipe and enforce full firewall + SHA-256 verification before returning.
    pub fn from_json(json_str: &str) -> EngineResult<Self> {
        let mut recipe: Self = serde_json::from_str(json_str).map_err(|e| {
            EngineError::InvalidInput(format!("invalid PipelineRecipeV1 JSON: {e}"))
        })?;
        recipe.validate(None)?;
        if recipe.recipe_sha256.is_empty() {
            recipe.recipe_sha256 = recipe.compute_recipe_sha256()?;
        }
        Ok(recipe)
    }
}

// ---------------------------------------------------------------------------
// 2. Linear Calibrated f64 Plane Space & Node Artifacts
// ---------------------------------------------------------------------------

/// Linear calibrated physical-intensity 2D plane (`f64`, strictly finite).
#[derive(Debug, Clone, PartialEq)]
pub struct QuantPlane {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f64>,
    pub pixel_size_um: Option<f64>,
}

impl QuantPlane {
    /// Construct and validate a linear `f64` plane (`width * height == pixels.len()`, all finite).
    pub fn new(
        width: usize,
        height: usize,
        pixels: Vec<f64>,
        pixel_size_um: Option<f64>,
    ) -> EngineResult<Self> {
        let expected = width
            .checked_mul(height)
            .ok_or_else(|| EngineError::DimensionMismatch {
                expected: format!("{width}x{height} (overflow)"),
                actual: pixels.len().to_string(),
            })?;
        if width == 0 || height == 0 || pixels.len() != expected {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{width}x{height}"),
                actual: pixels.len().to_string(),
            });
        }
        if pixels.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::NumericalError(
                "QuantPlane pixels must all be finite f64 values".into(),
            ));
        }
        if let Some(um) = pixel_size_um {
            if !um.is_finite() || um <= 0.0 {
                return Err(EngineError::CalibrationError(format!(
                    "pixel_size_um must be finite and > 0.0 (got {um})"
                )));
            }
        }
        Ok(Self {
            width,
            height,
            pixels,
            pixel_size_um,
        })
    }

    /// Construct a `QuantPlane` from any native sensor `PixelBuffer` without lossy sRGB/8-bit conversion.
    pub fn from_pixel_buffer(
        buf: &PixelBuffer,
        width: usize,
        height: usize,
        pixel_size_um: Option<f64>,
    ) -> EngineResult<Self> {
        Self::new(width, height, pixel_buffer_to_f64(buf), pixel_size_um)
    }

    /// Compute canonical `(sha256, blake3)` digests over geometry, calibration, and LE `f64` bits.
    pub fn digests(&self) -> (String, String) {
        let mut sha = Sha256::new();
        let mut b3 = blake3::Hasher::new();
        self.hash_into(&mut sha, &mut b3);
        (
            bytes_to_hex(sha.finalize().as_slice()),
            bytes_to_hex(b3.finalize().as_bytes()),
        )
    }

    fn hash_into(&self, sha: &mut Sha256, b3: &mut blake3::Hasher) {
        update_both_bytes(sha, b3, b"QUANT_PLANE_V1\0");
        update_both_bytes(sha, b3, &(self.width as u64).to_le_bytes());
        update_both_bytes(sha, b3, &(self.height as u64).to_le_bytes());
        update_both_opt_f64(sha, b3, self.pixel_size_um);
        update_both_bytes(sha, b3, &(self.pixels.len() as u64).to_le_bytes());
        for &v in &self.pixels {
            update_both_bytes(sha, b3, &canonical_f64_bits(v).to_le_bytes());
        }
    }
}

/// Collection of immutable raw input planes wrapped in phantom-typed `QuantTensorRef<QuantPlane>`.
#[derive(Debug, Clone, Default)]
pub struct RawQuantInputs {
    planes: BTreeMap<(RawAssetId, usize), QuantTensorRef<QuantPlane>>,
}

impl RawQuantInputs {
    pub fn new() -> Self {
        Self {
            planes: BTreeMap::new(),
        }
    }

    /// Insert a raw asset channel plane, wrapping it in `QuantTensorRef::from_raw`.
    pub fn insert(&mut self, asset_id: RawAssetId, channel: usize, plane: QuantPlane) {
        let tensor = QuantTensorRef::from_raw(&asset_id, plane);
        self.planes.insert((asset_id, channel), tensor);
    }

    /// Retrieve a raw asset channel plane handle.
    pub fn get(
        &self,
        asset_id: &RawAssetId,
        channel: usize,
    ) -> Option<&QuantTensorRef<QuantPlane>> {
        self.planes.get(&(asset_id.clone(), channel))
    }

    /// Sorted unique raw asset IDs present in this input bundle.
    pub fn asset_ids(&self) -> Vec<RawAssetId> {
        let ids: BTreeSet<RawAssetId> = self.planes.keys().map(|(id, _)| id.clone()).collect();
        ids.into_iter().collect()
    }

    /// Compute canonical `(sha256, blake3)` digests over all raw input planes in sorted `(asset_id, channel)` order.
    pub fn digests(&self) -> (String, String) {
        let mut sha = Sha256::new();
        let mut b3 = blake3::Hasher::new();
        update_both_bytes(&mut sha, &mut b3, b"PIXELOLOGY_QUANT_INPUTS_V1\0");
        update_both_bytes(&mut sha, &mut b3, &(self.planes.len() as u64).to_le_bytes());
        for ((asset_id, ch), tensor) in &self.planes {
            update_both_len_prefixed(&mut sha, &mut b3, asset_id.0.as_bytes());
            update_both_bytes(&mut sha, &mut b3, &(*ch as u64).to_le_bytes());
            tensor.data().hash_into(&mut sha, &mut b3);
        }
        (
            bytes_to_hex(sha.finalize().as_slice()),
            bytes_to_hex(b3.finalize().as_bytes()),
        )
    }

    /// Canonical SHA-256 hex digest of all raw input planes.
    pub fn input_sha256(&self) -> String {
        self.digests().0
    }
}

/// Output produced by executing a single `QuantNode` in linear physical space.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantNodeArtifact {
    pub node_id: QuantNodeId,
    pub op_name: String,
    pub width: usize,
    pub height: usize,
    pub plane: Option<QuantTensorRef<QuantPlane>>,
    pub mask: Option<Vec<bool>>,
    pub labels: Option<Vec<u32>>,
    pub secondary_labels: Option<Vec<u32>>,
    pub metrics: serde_json::Value,
    pub digest_sha256: String,
    pub digest_blake3: String,
}

impl QuantNodeArtifact {
    #[allow(clippy::too_many_arguments)]
    fn build(
        node_id: QuantNodeId,
        op_name: String,
        width: usize,
        height: usize,
        plane: Option<QuantTensorRef<QuantPlane>>,
        mask: Option<Vec<bool>>,
        labels: Option<Vec<u32>>,
        secondary_labels: Option<Vec<u32>>,
        metrics: serde_json::Value,
    ) -> EngineResult<Self> {
        let mut sha = Sha256::new();
        let mut b3 = blake3::Hasher::new();
        update_both_bytes(&mut sha, &mut b3, b"QUANT_NODE_ARTIFACT_V1\0");
        update_both_len_prefixed(&mut sha, &mut b3, node_id.0.as_bytes());
        update_both_len_prefixed(&mut sha, &mut b3, op_name.as_bytes());
        update_both_bytes(&mut sha, &mut b3, &(width as u64).to_le_bytes());
        update_both_bytes(&mut sha, &mut b3, &(height as u64).to_le_bytes());

        match &plane {
            None => update_both_bytes(&mut sha, &mut b3, &[0u8]),
            Some(t) => {
                update_both_bytes(&mut sha, &mut b3, &[1u8]);
                t.data().hash_into(&mut sha, &mut b3);
            }
        }
        match &mask {
            None => update_both_bytes(&mut sha, &mut b3, &[0u8]),
            Some(m) => {
                update_both_bytes(&mut sha, &mut b3, &[1u8]);
                update_both_bytes(&mut sha, &mut b3, &(m.len() as u64).to_le_bytes());
                for &bit in m {
                    update_both_bytes(&mut sha, &mut b3, &[u8::from(bit)]);
                }
            }
        }
        match &labels {
            None => update_both_bytes(&mut sha, &mut b3, &[0u8]),
            Some(lbl) => {
                update_both_bytes(&mut sha, &mut b3, &[1u8]);
                update_both_bytes(&mut sha, &mut b3, &(lbl.len() as u64).to_le_bytes());
                for &l in lbl {
                    update_both_bytes(&mut sha, &mut b3, &l.to_le_bytes());
                }
            }
        }
        match &secondary_labels {
            None => update_both_bytes(&mut sha, &mut b3, &[0u8]),
            Some(lbl) => {
                update_both_bytes(&mut sha, &mut b3, &[1u8]);
                update_both_bytes(&mut sha, &mut b3, &(lbl.len() as u64).to_le_bytes());
                for &l in lbl {
                    update_both_bytes(&mut sha, &mut b3, &l.to_le_bytes());
                }
            }
        }

        let metrics_json = to_canonical_json_string(&metrics)?;
        update_both_len_prefixed(&mut sha, &mut b3, metrics_json.as_bytes());

        Ok(Self {
            node_id,
            op_name,
            width,
            height,
            plane,
            mask,
            labels,
            secondary_labels,
            metrics,
            digest_sha256: bytes_to_hex(sha.finalize().as_slice()),
            digest_blake3: bytes_to_hex(b3.finalize().as_bytes()),
        })
    }
}

/// Resolved read-only input passed to an operator during topological execution.
#[derive(Debug, Clone, Copy)]
pub enum QuantNodeInput<'a> {
    Raw(&'a QuantTensorRef<QuantPlane>),
    Artifact(&'a QuantNodeArtifact),
}

impl<'a> QuantNodeInput<'a> {
    /// Extract the linear `QuantTensorRef<QuantPlane>` from this input.
    pub fn plane(&self) -> EngineResult<&'a QuantTensorRef<QuantPlane>> {
        match self {
            Self::Raw(t) => Ok(t),
            Self::Artifact(a) => a.plane.as_ref().ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "upstream quant node '{}' does not expose a linear f64 plane",
                    a.node_id.0
                ))
            }),
        }
    }

    /// Extract a binary mask (`mask`, or `labels > 0`, or `plane > 0.0`).
    pub fn to_mask(&self) -> EngineResult<(Vec<bool>, usize, usize)> {
        match self {
            Self::Raw(t) => {
                let p = t.data();
                Ok((
                    p.pixels.iter().map(|&v| v > 0.0).collect(),
                    p.width,
                    p.height,
                ))
            }
            Self::Artifact(a) => {
                if let Some(m) = &a.mask {
                    return Ok((m.clone(), a.width, a.height));
                }
                if let Some(l) = &a.labels {
                    return Ok((l.iter().map(|&v| v > 0).collect(), a.width, a.height));
                }
                let p = a.plane.as_ref().ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "upstream quant node '{}' cannot be interpreted as a binary mask",
                        a.node_id.0
                    ))
                })?;
                Ok((
                    p.data().pixels.iter().map(|&v| v > 0.0).collect(),
                    p.data().width,
                    p.data().height,
                ))
            }
        }
    }

    /// Extract an instance label map (`labels`, or rounded non-negative `plane` values).
    pub fn to_labels(&self) -> EngineResult<(Vec<u32>, usize, usize, Option<f64>)> {
        match self {
            Self::Raw(t) => {
                let p = t.data();
                let lbl: Vec<u32> = p
                    .pixels
                    .iter()
                    .map(|&v| {
                        if v > 0.0 {
                            det_round(v).max(0.0) as u32
                        } else {
                            0
                        }
                    })
                    .collect();
                Ok((lbl, p.width, p.height, p.pixel_size_um))
            }
            Self::Artifact(a) => {
                let um = a.plane.as_ref().and_then(|t| t.data().pixel_size_um);
                if let Some(l) = &a.labels {
                    return Ok((l.clone(), a.width, a.height, um));
                }
                let p = a.plane.as_ref().ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "upstream quant node '{}' does not expose labels or a plane",
                        a.node_id.0
                    ))
                })?;
                let lbl: Vec<u32> = p
                    .data()
                    .pixels
                    .iter()
                    .map(|&v| {
                        if v > 0.0 {
                            det_round(v).max(0.0) as u32
                        } else {
                            0
                        }
                    })
                    .collect();
                Ok((lbl, p.data().width, p.data().height, p.data().pixel_size_um))
            }
        }
    }

    fn has_explicit_labels(&self) -> bool {
        matches!(self, Self::Artifact(a) if a.labels.is_some())
    }

    fn has_explicit_mask(&self) -> bool {
        matches!(self, Self::Artifact(a) if a.mask.is_some())
    }

    fn input_digest_sha256(&self) -> String {
        match self {
            Self::Raw(t) => {
                let mut h = Sha256::new();
                h.update(b"RAW_INPUT_REF_V1\0");
                h.update((t.source_id().len() as u64).to_le_bytes());
                h.update(t.source_id().as_bytes());
                let (d_sha, _) = t.data().digests();
                h.update(d_sha.as_bytes());
                bytes_to_hex(h.finalize().as_slice())
            }
            Self::Artifact(a) => {
                let mut h = Sha256::new();
                h.update(b"ARTIFACT_INPUT_REF_V1\0");
                h.update((a.node_id.0.len() as u64).to_le_bytes());
                h.update(a.node_id.0.as_bytes());
                h.update(a.digest_sha256.as_bytes());
                bytes_to_hex(h.finalize().as_slice())
            }
        }
    }
}

/// Output payload returned by an extensible `CustomQuantOperator`.
#[derive(Debug, Clone)]
pub struct CustomOpOutput {
    pub plane: Option<QuantPlane>,
    pub mask: Option<Vec<bool>>,
    pub labels: Option<Vec<u32>>,
    pub secondary_labels: Option<Vec<u32>>,
    pub metrics: serde_json::Value,
}

/// Extensible linear-space quantitative operator trait for `QuantOp::Custom(name)`.
pub trait CustomQuantOperator: Send + Sync {
    fn execute(
        &self,
        node_id: &QuantNodeId,
        inputs: &[QuantNodeInput<'_>],
        params: &serde_json::Value,
    ) -> EngineResult<CustomOpOutput>;
}

struct FnCustomQuantOperator<F>(F);

impl<F> CustomQuantOperator for FnCustomQuantOperator<F>
where
    F: Fn(&QuantNodeId, &[QuantNodeInput<'_>], &serde_json::Value) -> EngineResult<CustomOpOutput>
        + Send
        + Sync,
{
    fn execute(
        &self,
        node_id: &QuantNodeId,
        inputs: &[QuantNodeInput<'_>],
        params: &serde_json::Value,
    ) -> EngineResult<CustomOpOutput> {
        (self.0)(node_id, inputs, params)
    }
}

// ---------------------------------------------------------------------------
// 3. Intermediate Node Cache, Execution Manifest & Parameter Sweep Report
// ---------------------------------------------------------------------------

/// Content-addressed cache key for instant live split-curtain preview and sweep reuse.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct NodeCacheKey {
    pub node_id: String,
    pub op_name: String,
    pub inputs_sha256: String,
    pub params_sha256: String,
}

/// Canonical execution manifest guaranteeing 0-bit parity across Desktop, Python, WASM, and Slurm.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutionManifest {
    pub schema_version: String,
    pub recipe_sha256: String,
    pub input_sha256: String,
    pub output_sha256: String,
    pub execution_order: Vec<String>,
    /// Wall-clock timings per node in milliseconds (native only; `0.0` on `wasm32`, never hashed).
    pub node_timings_ms: BTreeMap<String, f64>,
    /// Per-node canonical SHA-256 artifact digests (0-bit identical across platforms).
    pub node_digests: BTreeMap<String, String>,
    /// Per-node canonical BLAKE3 artifact digests.
    pub node_blake3_digests: BTreeMap<String, String>,
    /// Nodes served from intermediate cache during this execution.
    pub cache_hits: Vec<String>,
    /// Nodes freshly evaluated during this execution.
    pub cache_misses: Vec<String>,
}

/// Full output returned by `QuantDagExecutor::execute`.
#[derive(Debug, Clone)]
pub struct ExecutionResult {
    pub validation: PipelineValidationReport,
    pub manifest: ExecutionManifest,
    pub outputs: BTreeMap<String, QuantNodeArtifact>,
}

/// Single evaluated combination in a deterministic parameter sweep grid.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSweepPoint {
    pub index: usize,
    /// Map of `"<node_id>.<param_path>"` -> assigned value.
    pub assignments: BTreeMap<String, serde_json::Value>,
    pub variant_recipe_sha256: String,
    pub output_sha256: String,
    pub node_metrics: BTreeMap<String, serde_json::Value>,
    pub cache_hits: Vec<String>,
    pub cache_misses: Vec<String>,
}

/// Comparative deterministic report across all combinations of a parameter sweep.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ParameterSweepReport {
    pub schema_version: String,
    pub base_recipe_sha256: String,
    pub input_sha256: String,
    pub axes: Vec<ParameterSweepAxis>,
    pub combinations: Vec<ParameterSweepPoint>,
    pub sweep_sha256: String,
}

// ---------------------------------------------------------------------------
// 4. Executable Topological QuantDagExecutor
// ---------------------------------------------------------------------------

/// Stateful deterministic `QuantDag` executor with content-addressed intermediate caching
/// and an extensible `QuantOp::Custom` registry.
#[derive(Default)]
pub struct QuantDagExecutor {
    cache: BTreeMap<NodeCacheKey, QuantNodeArtifact>,
    custom_ops: BTreeMap<String, Arc<dyn CustomQuantOperator>>,
    max_sweep_combinations: usize,
}

impl QuantDagExecutor {
    /// Construct a fresh `QuantDagExecutor` with empty cache and default sweep cap.
    pub fn new() -> Self {
        Self {
            cache: BTreeMap::new(),
            custom_ops: BTreeMap::new(),
            max_sweep_combinations: DEFAULT_MAX_SWEEP_COMBINATIONS,
        }
    }

    /// Override the maximum Cartesian combinations permitted in `run_parameter_sweep`.
    pub fn with_max_sweep_combinations(mut self, max_combinations: usize) -> Self {
        self.max_sweep_combinations = max_combinations.max(1);
        self
    }

    /// Register a custom linear-space operator for `QuantOp::Custom(name)`.
    /// Rejects empty names, prohibited retouching operations, and display-namespace names.
    pub fn register_custom_op(
        &mut self,
        name: impl Into<String>,
        op: Arc<dyn CustomQuantOperator>,
    ) -> EngineResult<()> {
        let name = name.into();
        if name.trim().is_empty() {
            return Err(EngineError::InvalidInput(
                "custom operator name must not be empty".into(),
            ));
        }
        if is_forbidden_retouch_op(&name) {
            return Err(EngineError::ForbiddenOperation(format!(
                "cannot register prohibited pixel-retouching operator '{name}'"
            )));
        }
        let norm: String = name
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if norm.contains("display") {
            return Err(EngineError::DagFirewallViolation(format!(
                "cannot register display-namespace operator '{name}' in QuantDagExecutor"
            )));
        }
        self.custom_ops.insert(name, op);
        Ok(())
    }

    /// Convenience closure-based custom operator registration.
    pub fn register_custom_op_fn<F>(&mut self, name: impl Into<String>, f: F) -> EngineResult<()>
    where
        F: Fn(
                &QuantNodeId,
                &[QuantNodeInput<'_>],
                &serde_json::Value,
            ) -> EngineResult<CustomOpOutput>
            + Send
            + Sync
            + 'static,
    {
        self.register_custom_op(name, Arc::new(FnCustomQuantOperator(f)))
    }

    /// Number of cached intermediate node artifacts currently retained.
    pub fn cache_len(&self) -> usize {
        self.cache.len()
    }

    /// Clear all cached intermediate node artifacts.
    pub fn clear_cache(&mut self) {
        self.cache.clear();
    }

    /// Inspect whether a specific cache key is present.
    pub fn contains_cache_key(&self, key: &NodeCacheKey) -> bool {
        self.cache.contains_key(key)
    }

    /// Execute a `PipelineRecipeV1` topologically over `raw_inputs`.
    ///
    /// Strictly validates the `Display != Quantification` firewall, cycles, forbidden retouch ops,
    /// and `recipe_sha256` BEFORE executing any operator.
    pub fn execute(
        &mut self,
        recipe: &PipelineRecipeV1,
        raw_inputs: &RawQuantInputs,
    ) -> EngineResult<ExecutionResult> {
        let supplied_assets = raw_inputs.asset_ids();
        let validation = recipe.validate(Some(&supplied_assets))?;
        let recipe_sha256 = if recipe.recipe_sha256.is_empty() {
            recipe.compute_recipe_sha256()?
        } else {
            recipe.recipe_sha256.clone()
        };
        let input_sha256 = raw_inputs.input_sha256();

        let node_map: BTreeMap<&str, &QuantNode> = recipe
            .quant_dag
            .nodes
            .iter()
            .map(|n| (n.id.0.as_str(), n))
            .collect();

        let mut outputs: BTreeMap<String, QuantNodeArtifact> = BTreeMap::new();
        let mut node_timings_ms: BTreeMap<String, f64> = BTreeMap::new();
        let mut node_digests: BTreeMap<String, String> = BTreeMap::new();
        let mut node_blake3_digests: BTreeMap<String, String> = BTreeMap::new();
        let mut cache_hits: Vec<String> = Vec::new();
        let mut cache_misses: Vec<String> = Vec::new();

        for node_id_str in &validation.quant_execution_order {
            let node = node_map.get(node_id_str.as_str()).ok_or_else(|| {
                EngineError::DagFirewallViolation(format!(
                    "validated execution order references missing node '{node_id_str}'"
                ))
            })?;

            let mut resolved_inputs: Vec<QuantNodeInput<'_>> =
                Vec::with_capacity(node.inputs.len());
            for inp in &node.inputs {
                match inp {
                    QuantInputRef::RawAsset { asset_id, channel } => {
                        let tensor = raw_inputs.get(asset_id, *channel).ok_or_else(|| {
                            EngineError::InvalidInput(format!(
                                "quant node '{}' requires missing raw asset '{}' channel {}",
                                node.id.0, asset_id.0, channel
                            ))
                        })?;
                        resolved_inputs.push(QuantNodeInput::Raw(tensor));
                    }
                    QuantInputRef::QuantOutput { node_id } => {
                        let art = outputs.get(&node_id.0).ok_or_else(|| {
                            EngineError::DagFirewallViolation(format!(
                                "quant node '{}' requires unexecuted upstream node '{}'",
                                node.id.0, node_id.0
                            ))
                        })?;
                        resolved_inputs.push(QuantNodeInput::Artifact(art));
                    }
                }
            }

            let inputs_sha256 = compute_inputs_digest(&resolved_inputs);
            let params_sha256 = sha256_canonical_json(b"QUANT_NODE_PARAMS_V1\0", &node.params)?;
            let cache_key = NodeCacheKey {
                node_id: node.id.0.clone(),
                op_name: node.op.op_name().to_string(),
                inputs_sha256,
                params_sha256,
            };

            #[cfg(not(target_arch = "wasm32"))]
            let t0 = std::time::Instant::now();

            let artifact = if let Some(cached) = self.cache.get(&cache_key) {
                cache_hits.push(node.id.0.clone());
                cached.clone()
            } else {
                cache_misses.push(node.id.0.clone());
                let computed = self.execute_node(node, &resolved_inputs)?;
                self.cache.insert(cache_key, computed.clone());
                computed
            };

            #[cfg(not(target_arch = "wasm32"))]
            let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
            #[cfg(target_arch = "wasm32")]
            let elapsed_ms = 0.0_f64;

            node_timings_ms.insert(node.id.0.clone(), elapsed_ms);
            node_digests.insert(node.id.0.clone(), artifact.digest_sha256.clone());
            node_blake3_digests.insert(node.id.0.clone(), artifact.digest_blake3.clone());
            outputs.insert(node.id.0.clone(), artifact);
        }

        let output_sha256 = compute_output_manifest_sha256(
            &recipe_sha256,
            &input_sha256,
            &validation.quant_execution_order,
            &node_digests,
        );

        let manifest = ExecutionManifest {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.to_string(),
            recipe_sha256,
            input_sha256,
            output_sha256,
            execution_order: validation.quant_execution_order.clone(),
            node_timings_ms,
            node_digests,
            node_blake3_digests,
            cache_hits,
            cache_misses,
        };

        Ok(ExecutionResult {
            validation,
            manifest,
            outputs,
        })
    }

    /// Execute a deterministic Cartesian grid parameter sweep over `axes` (or `recipe.parameter_sweeps`
    /// when `axes_override` is `None`), reusing intermediate node cache across shared upstream nodes.
    pub fn run_parameter_sweep(
        &mut self,
        recipe: &PipelineRecipeV1,
        raw_inputs: &RawQuantInputs,
        axes_override: Option<&[ParameterSweepAxis]>,
    ) -> EngineResult<ParameterSweepReport> {
        let supplied_assets = raw_inputs.asset_ids();
        recipe.validate(Some(&supplied_assets))?;
        let base_recipe_sha256 = if recipe.recipe_sha256.is_empty() {
            recipe.compute_recipe_sha256()?
        } else {
            recipe.recipe_sha256.clone()
        };
        let input_sha256 = raw_inputs.input_sha256();

        let axes: Vec<ParameterSweepAxis> = match axes_override {
            Some(a) => a.to_vec(),
            None => recipe.parameter_sweeps.clone(),
        };
        if axes.is_empty() {
            return Err(EngineError::EmptyData(
                "run_parameter_sweep requires at least one ParameterSweepAxis".into(),
            ));
        }

        let quant_ids: BTreeSet<&str> = recipe
            .quant_dag
            .nodes
            .iter()
            .map(|n| n.id.0.as_str())
            .collect();
        let mut total_combos: usize = 1;
        for axis in &axes {
            if !quant_ids.contains(axis.node_id.0.as_str()) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "parameter sweep targets unknown quant node '{}'",
                    axis.node_id.0
                )));
            }
            if axis.param_path.trim().is_empty()
                || axis.param_path.split('.').any(|seg| seg.trim().is_empty())
            {
                return Err(EngineError::InvalidInput(format!(
                    "invalid parameter sweep param_path '{}' for node '{}'",
                    axis.param_path, axis.node_id.0
                )));
            }
            if axis.values.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "parameter sweep axis '{}.{}' has zero candidate values",
                    axis.node_id.0, axis.param_path
                )));
            }
            total_combos = total_combos.checked_mul(axis.values.len()).ok_or_else(|| {
                EngineError::InvalidInput("parameter sweep Cartesian product overflow".into())
            })?;
            if total_combos > self.max_sweep_combinations {
                return Err(EngineError::InvalidInput(format!(
                    "parameter sweep grid size ({total_combos}) exceeds maximum allowed ({})",
                    self.max_sweep_combinations
                )));
            }
        }

        let mut combinations = Vec::with_capacity(total_combos);
        let mut sweep_hasher = Sha256::new();
        sweep_hasher.update(b"PIXELOLOGY_PARAM_SWEEP_V1\0");
        sweep_hasher.update(base_recipe_sha256.as_bytes());
        sweep_hasher.update(input_sha256.as_bytes());
        sweep_hasher.update((total_combos as u64).to_le_bytes());

        // Lexicographical mixed-radix enumeration over axes[0] x axes[1] x ... x axes[k-1].
        let mut idx_tuple = vec![0usize; axes.len()];
        for combo_idx in 0..total_combos {
            let mut variant = recipe.clone();
            variant.parameter_sweeps.clear();
            variant.recipe_sha256.clear();

            let mut assignments: BTreeMap<String, serde_json::Value> = BTreeMap::new();
            for (ax_i, axis) in axes.iter().enumerate() {
                let val = axis.values[idx_tuple[ax_i]].clone();
                let node = variant
                    .quant_dag
                    .nodes
                    .iter_mut()
                    .find(|n| n.id == axis.node_id)
                    .ok_or_else(|| {
                        EngineError::DagFirewallViolation(format!(
                            "missing node '{}' during sweep",
                            axis.node_id.0
                        ))
                    })?;
                set_json_path(&mut node.params, &axis.param_path, val.clone())?;
                assignments.insert(format!("{}.{}", axis.node_id.0, axis.param_path), val);
            }
            variant.seal()?;

            let exec = self.execute(&variant, raw_inputs)?;
            let mut node_metrics = BTreeMap::new();
            for (nid, art) in &exec.outputs {
                node_metrics.insert(nid.clone(), art.metrics.clone());
            }

            let assign_json =
                to_canonical_json_string(&serde_json::to_value(&assignments).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to serialize sweep assignments: {e}"))
                })?)?;
            sweep_hasher.update((combo_idx as u64).to_le_bytes());
            sweep_hasher.update((assign_json.len() as u64).to_le_bytes());
            sweep_hasher.update(assign_json.as_bytes());
            sweep_hasher.update(exec.manifest.output_sha256.as_bytes());

            combinations.push(ParameterSweepPoint {
                index: combo_idx,
                assignments,
                variant_recipe_sha256: exec.manifest.recipe_sha256,
                output_sha256: exec.manifest.output_sha256,
                node_metrics,
                cache_hits: exec.manifest.cache_hits,
                cache_misses: exec.manifest.cache_misses,
            });

            // Advance mixed-radix odometer (rightmost axis varies fastest).
            for ax_i in (0..axes.len()).rev() {
                idx_tuple[ax_i] += 1;
                if idx_tuple[ax_i] < axes[ax_i].values.len() {
                    break;
                }
                idx_tuple[ax_i] = 0;
            }
        }

        Ok(ParameterSweepReport {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.to_string(),
            base_recipe_sha256,
            input_sha256,
            axes,
            combinations,
            sweep_sha256: bytes_to_hex(sweep_hasher.finalize().as_slice()),
        })
    }

    fn execute_node(
        &self,
        node: &QuantNode,
        inputs: &[QuantNodeInput<'_>],
    ) -> EngineResult<QuantNodeArtifact> {
        let op_name = node.op.op_name().to_string();
        match &node.op {
            QuantOp::BackgroundRollingBall => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let radius_px = param_f64(&node.params, "radius_px", 50.0)?;
                let light_bg = param_bool(&node.params, "light_background", false)?;
                let presmooth = param_bool(&node.params, "presmooth", true)?;
                let (corrected, background) = rolling_ball_background(
                    &p.pixels, p.width, p.height, radius_px, light_bg, presmooth,
                )?;
                let out_plane = QuantPlane::new(p.width, p.height, corrected, p.pixel_size_um)?;
                let metrics = summarize_background_metrics(
                    &out_plane.pixels,
                    &background,
                    radius_px,
                    light_bg,
                    presmooth,
                );
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::BackgroundSlidingParaboloid => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let radius_px = param_f64(&node.params, "radius_px", 50.0)?;
                let light_bg = param_bool(&node.params, "light_background", false)?;
                let presmooth = param_bool(&node.params, "presmooth", true)?;
                let (corrected, background) = sliding_paraboloid_background(
                    &p.pixels, p.width, p.height, radius_px, light_bg, presmooth,
                )?;
                let out_plane = QuantPlane::new(p.width, p.height, corrected, p.pixel_size_um)?;
                let metrics = summarize_background_metrics(
                    &out_plane.pixels,
                    &background,
                    radius_px,
                    light_bg,
                    presmooth,
                );
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::BackgroundLocalBorderMedian => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let x0 = param_usize(&node.params, "x0", p.width / 4)?;
                let y0 = param_usize(&node.params, "y0", p.height / 4)?;
                let x1 = param_usize(&node.params, "x1", (p.width * 3 / 4).max(x0 + 1))?;
                let y1 = param_usize(&node.params, "y1", (p.height * 3 / 4).max(y0 + 1))?;
                let border_width = param_usize(&node.params, "border_width", 3)?;
                let quantile_pct = param_f64(&node.params, "quantile_pct", 50.0)?;
                let mode = match param_opt_str(&node.params, "mode")? {
                    Some("top_bottom") => BorderMode::TopBottom,
                    Some("left_right") => BorderMode::LeftRight,
                    Some("all_sides") | None => BorderMode::AllSides,
                    Some(other) => {
                        return Err(EngineError::InvalidInput(format!(
                            "unknown border mode '{other}'"
                        )));
                    }
                };
                let res = local_lane_border_median(
                    &p.pixels,
                    p.width,
                    p.height,
                    x0,
                    y0,
                    x1,
                    y1,
                    border_width,
                    mode,
                    quantile_pct,
                )?;
                let corrected: Vec<f64> = p
                    .pixels
                    .iter()
                    .map(|&v| v - res.background_per_pixel)
                    .collect();
                let out_plane = QuantPlane::new(p.width, p.height, corrected, p.pixel_size_um)?;
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::to_value(&res).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to serialize border metrics: {e}"))
                })?;
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::BackgroundValleyToValley => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                // 1D vertical profile summed across width
                let mut profile = vec![0.0_f64; p.height];
                for y in 0..p.height {
                    let row = &p.pixels[y * p.width..(y + 1) * p.width];
                    profile[y] = neumaier_sum_f64(row);
                }
                let y_left = param_usize(&node.params, "y_left", 0)?;
                let y_right = param_usize(&node.params, "y_right", p.height.saturating_sub(1))?;
                let res = valley_to_valley_baseline(&profile, y_left, y_right)?;
                let metrics = serde_json::to_value(&res).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to serialize v2v metrics: {e}"))
                })?;
                let out_tensor = in0.clone().map_quant(&node.id, |pl| pl);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::FlatFieldProspective => {
                let raw = require_input(node, inputs, 0)?.plane()?;
                let flat = require_input(node, inputs, 1)?.plane()?;
                let dark = inputs.get(2).map(|i| i.plane()).transpose()?;
                let p = raw.data();
                if flat.data().width != p.width || flat.data().height != p.height {
                    return Err(EngineError::DimensionMismatch {
                        expected: format!("{}x{}", p.width, p.height),
                        actual: format!("{}x{}", flat.data().width, flat.data().height),
                    });
                }
                if let Some(d) = dark {
                    if d.data().width != p.width || d.data().height != p.height {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("{}x{}", p.width, p.height),
                            actual: format!("{}x{}", d.data().width, d.data().height),
                        });
                    }
                }
                let eps = param_f64(&node.params, "eps", 1e-6)?;
                let corrected = flat_field_correct(
                    &p.pixels,
                    &flat.data().pixels,
                    dark.map(|d| d.data().pixels.as_slice()),
                    eps,
                )?;
                let (mean, std) = mean_std_f64(&corrected).unwrap_or((0.0, 0.0));
                let out_plane = QuantPlane::new(p.width, p.height, corrected, p.pixel_size_um)?;
                let out_tensor = raw.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::json!({
                    "eps": eps,
                    "has_dark_frame": dark.is_some(),
                    "corrected_mean": mean,
                    "corrected_std": std,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::SpectralUnmixNnls => {
                if inputs.is_empty() {
                    return Err(EngineError::InvalidInput(format!(
                        "quant node '{}' (SpectralUnmixNnls) requires >= 1 channel input",
                        node.id.0
                    )));
                }
                let first = inputs[0].plane()?.data();
                let mut channel_slices: Vec<&[f64]> = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    let pl = inp.plane()?.data();
                    if pl.width != first.width || pl.height != first.height {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("{}x{}", first.width, first.height),
                            actual: format!("{}x{}", pl.width, pl.height),
                        });
                    }
                    channel_slices.push(&pl.pixels);
                }
                let mixing_matrix =
                    param_f64_vec(&node.params, "mixing_matrix")?.ok_or_else(|| {
                        EngineError::InvalidInput(
                            "SpectralUnmixNnls requires 'mixing_matrix' parameter".into(),
                        )
                    })?;
                let num_fluorophores = param_usize(&node.params, "num_fluorophores", inputs.len())?;
                let output_channel = param_usize(&node.params, "output_channel", 0)?;
                let weights = param_f64_vec(&node.params, "channel_weights")?;
                let res = spectral_unmix_nnls(
                    &channel_slices,
                    &mixing_matrix,
                    num_fluorophores,
                    weights.as_deref(),
                )?;
                let selected = res.unmixed_channels.get(output_channel).ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "output_channel {output_channel} out of bounds for {} fluorophores",
                        res.unmixed_channels.len()
                    ))
                })?;
                let out_plane = QuantPlane::new(
                    first.width,
                    first.height,
                    selected.clone(),
                    first.pixel_size_um,
                )?;
                let out_tensor = inputs[0]
                    .plane()?
                    .clone()
                    .map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::json!({
                    "num_fluorophores": num_fluorophores,
                    "output_channel": output_channel,
                    "condition_number": res.condition_number,
                    "conditioning_warning": res.conditioning_warning,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    first.width,
                    first.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::PhaseRegistration => {
                let reference = require_input(node, inputs, 0)?.plane()?;
                let moving = require_input(node, inputs, 1)?.plane()?;
                let r = reference.data();
                let m = moving.data();
                if r.width != m.width || r.height != m.height {
                    return Err(EngineError::DimensionMismatch {
                        expected: format!("{}x{}", r.width, r.height),
                        actual: format!("{}x{}", m.width, m.height),
                    });
                }
                let upsample_factor = param_usize(&node.params, "upsample_factor", 10)?;
                let apply_hann = param_bool(&node.params, "apply_hann_window", true)?;
                let res = phase_cross_correlation_2d(
                    &r.pixels,
                    &m.pixels,
                    r.width,
                    r.height,
                    upsample_factor,
                    apply_hann,
                )?;
                let metrics = serde_json::to_value(&res).map_err(|e| {
                    EngineError::InvalidInput(format!(
                        "failed to serialize phase correlation metrics: {e}"
                    ))
                })?;
                let out_tensor = moving.clone().map_quant(&node.id, |pl| pl);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    r.width,
                    r.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::ThresholdAuto => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let method = parse_threshold_method(&node.params, "method")?;
                let manual_threshold = param_opt_f64(&node.params, "manual_threshold")?;
                let invert = param_bool(&node.params, "invert", false)?;

                let threshold = match manual_threshold {
                    Some(t) => {
                        if !t.is_finite() {
                            return Err(EngineError::InvalidInput(
                                "manual_threshold must be finite".into(),
                            ));
                        }
                        t
                    }
                    None => auto_threshold(&p.pixels, method)?,
                };

                let mut mask = Vec::with_capacity(p.pixels.len());
                let mut mask_f64 = Vec::with_capacity(p.pixels.len());
                let mut fg_count = 0usize;
                for &v in &p.pixels {
                    let is_fg = if invert { v < threshold } else { v > threshold };
                    mask.push(is_fg);
                    if is_fg {
                        fg_count += 1;
                        mask_f64.push(1.0);
                    } else {
                        mask_f64.push(0.0);
                    }
                }
                let total_px = p.pixels.len();
                let fg_fraction = if total_px > 0 {
                    (fg_count as f64) / (total_px as f64)
                } else {
                    0.0
                };
                let out_plane = QuantPlane::new(p.width, p.height, mask_f64, p.pixel_size_um)?;
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::json!({
                    "method": threshold_method_str(method),
                    "threshold": threshold,
                    "invert": invert,
                    "foreground_pixels": fg_count,
                    "total_pixels": total_px,
                    "foreground_fraction": fg_fraction,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    Some(mask),
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::WatershedNuclei => {
                let in0_ref = require_input(node, inputs, 0)?;
                let in0 = in0_ref.plane()?;
                let p = in0.data();
                let mut ws_params = NucleiWatershedParams::default();
                ws_params.threshold_method =
                    parse_threshold_method(&node.params, "threshold_method")?;
                ws_params.manual_threshold = param_opt_f64(&node.params, "manual_threshold")?;
                ws_params.h_maxima_h = param_f64(&node.params, "h_maxima_h", ws_params.h_maxima_h)?;
                ws_params.edt_smooth_sigma =
                    param_f64(&node.params, "edt_smooth_sigma", ws_params.edt_smooth_sigma)?;
                ws_params.min_area_px =
                    param_usize(&node.params, "min_area_px", ws_params.min_area_px)?;

                // If fed directly by a ThresholdAuto binary mask artifact and no manual_threshold
                // was explicitly overridden, honor the upstream binary mask exactly (`v > 0.5`).
                if ws_params.manual_threshold.is_none() && in0_ref.has_explicit_mask() {
                    ws_params.manual_threshold = Some(0.5);
                }

                let (labels, nuclei_count) =
                    segment_nuclei_watershed(&p.pixels, p.width, p.height, &ws_params)?;
                let mut fg_px = 0usize;
                let mut mask = Vec::with_capacity(labels.len());
                let mut label_f64 = Vec::with_capacity(labels.len());
                for &l in &labels {
                    let is_fg = l > 0;
                    if is_fg {
                        fg_px += 1;
                    }
                    mask.push(is_fg);
                    label_f64.push(l as f64);
                }
                let mean_area_px = if nuclei_count > 0 {
                    (fg_px as f64) / (nuclei_count as f64)
                } else {
                    0.0
                };
                let out_plane = QuantPlane::new(p.width, p.height, label_f64, p.pixel_size_um)?;
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::json!({
                    "nuclei_count": nuclei_count,
                    "foreground_pixels": fg_px,
                    "mean_area_px": mean_area_px,
                    "min_area_px": ws_params.min_area_px,
                    "h_maxima_h": ws_params.h_maxima_h,
                    "edt_smooth_sigma": ws_params.edt_smooth_sigma,
                    "threshold_method": threshold_method_str(ws_params.threshold_method),
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    Some(mask),
                    Some(labels),
                    None,
                    metrics,
                )
            }

            QuantOp::VoronoiCytoplasm => {
                let in0 = require_input(node, inputs, 0)?;
                let (nuc_labels, width, height, um_opt) = in0.to_labels()?;
                let fg_mask_opt = match inputs.get(1) {
                    Some(m_in) => {
                        let (m, mw, mh) = m_in.to_mask()?;
                        if mw != width || mh != height {
                            return Err(EngineError::DimensionMismatch {
                                expected: format!("{width}x{height}"),
                                actual: format!("{mw}x{mh}"),
                            });
                        }
                        Some(m)
                    }
                    None => None,
                };
                let pixel_size_um =
                    param_f64(&node.params, "pixel_size_um", um_opt.unwrap_or(1.0))?;
                let gap_um = param_f64(&node.params, "gap_um", 0.0)?;
                let ring_width_um = param_f64(&node.params, "ring_width_um", 3.0)?;

                let (whole_cell, cyto_ring) = voronoi_cytoplasmic_rings(
                    &nuc_labels,
                    width,
                    height,
                    pixel_size_um,
                    gap_um,
                    ring_width_um,
                    fg_mask_opt.as_deref(),
                )?;
                let cell_count = whole_cell.iter().copied().max().unwrap_or(0);
                let whole_cell_px = whole_cell.iter().filter(|&&l| l > 0).count();
                let cyto_px = cyto_ring.iter().filter(|&&l| l > 0).count();
                let label_f64: Vec<f64> = whole_cell.iter().map(|&l| l as f64).collect();
                let out_plane = QuantPlane::new(width, height, label_f64, Some(pixel_size_um))?;
                let out_tensor =
                    QuantTensorRef::from_raw(&RawAssetId(node.id.0.clone()), out_plane)
                        .map_quant(&node.id, |pl| pl);
                let metrics = serde_json::json!({
                    "cell_count": cell_count,
                    "whole_cell_pixels": whole_cell_px,
                    "cytoplasm_ring_pixels": cyto_px,
                    "pixel_size_um": pixel_size_um,
                    "gap_um": gap_um,
                    "ring_width_um": ring_width_um,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    width,
                    height,
                    Some(out_tensor),
                    None,
                    Some(whole_cell),
                    Some(cyto_ring),
                    metrics,
                )
            }

            QuantOp::PunctaDetect => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let roi_mask_opt = match inputs.get(1) {
                    Some(roi_in) => {
                        let (m, mw, mh) = roi_in.to_mask()?;
                        if mw != p.width || mh != p.height {
                            return Err(EngineError::DimensionMismatch {
                                expected: format!("{}x{}", p.width, p.height),
                                actual: format!("{mw}x{mh}"),
                            });
                        }
                        Some(m)
                    }
                    None => None,
                };
                let mut pd = PunctaDetectParams::default();
                pd.sigma_min = param_f64(&node.params, "sigma_min", pd.sigma_min)?;
                pd.sigma_max = param_f64(&node.params, "sigma_max", pd.sigma_max)?;
                pd.num_scales = param_usize(&node.params, "num_scales", pd.num_scales)?;
                pd.min_snr = param_f64(&node.params, "min_snr", pd.min_snr)?;
                pd.nms_radius_px = param_usize(&node.params, "nms_radius_px", pd.nms_radius_px)?;
                let method = param_opt_str(&node.params, "method")?.unwrap_or("log");
                let puncta = match method.to_ascii_lowercase().as_str() {
                    "log" => detect_puncta_log_in_roi(
                        &p.pixels,
                        p.width,
                        p.height,
                        roi_mask_opt.as_deref(),
                        &pd,
                    )?,
                    "dog" => detect_puncta_dog_in_roi(
                        &p.pixels,
                        p.width,
                        p.height,
                        roi_mask_opt.as_deref(),
                        &pd,
                    )?,
                    other => {
                        return Err(EngineError::InvalidInput(format!(
                            "unknown PunctaDetect method '{other}' (expected 'log' or 'dog')"
                        )));
                    }
                };
                let fluxes: Vec<f64> = puncta.iter().map(|pt| pt.integrated_flux).collect();
                let snrs: Vec<f64> = puncta.iter().map(|pt| pt.snr).collect();
                let total_flux = neumaier_sum_f64(&fluxes);
                let mean_snr = mean_std_f64(&snrs).map(|(m, _)| m).unwrap_or(0.0);
                let metrics = serde_json::json!({
                    "method": method.to_ascii_lowercase(),
                    "puncta_count": puncta.len(),
                    "total_integrated_flux": total_flux,
                    "mean_snr": mean_snr,
                    "puncta": puncta,
                });
                let out_tensor = in0.clone().map_quant(&node.id, |pl| pl);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::Colocalization => {
                let ch_a = require_input(node, inputs, 0)?.plane()?;
                let ch_b = require_input(node, inputs, 1)?.plane()?;
                let pa = ch_a.data();
                let pb = ch_b.data();
                if pa.width != pb.width || pa.height != pb.height {
                    return Err(EngineError::DimensionMismatch {
                        expected: format!("{}x{}", pa.width, pa.height),
                        actual: format!("{}x{}", pb.width, pb.height),
                    });
                }
                let roi_mask_opt = match inputs.get(2) {
                    Some(roi_in) => {
                        let (m, mw, mh) = roi_in.to_mask()?;
                        if mw != pa.width || mh != pa.height {
                            return Err(EngineError::DimensionMismatch {
                                expected: format!("{}x{}", pa.width, pa.height),
                                actual: format!("{mw}x{mh}"),
                            });
                        }
                        Some(m)
                    }
                    None => None,
                };
                let mut cp = ColocalizationParams::default();
                if let Some(arr) = param_f64_vec(&node.params, "manual_thresholds")? {
                    if arr.len() != 2 {
                        return Err(EngineError::InvalidInput(
                            "manual_thresholds must be a 2-element array [t_a, t_b]".into(),
                        ));
                    }
                    cp.manual_thresholds = Some((arr[0], arr[1]));
                }
                cp.psf_block_size_px = param_opt_usize(&node.params, "psf_block_size_px")?;
                cp.n_permutations = param_usize(&node.params, "n_permutations", cp.n_permutations)?;
                cp.seed = param_u64(&node.params, "seed", cp.seed)?;
                let res = compute_colocalization(
                    &pa.pixels,
                    &pb.pixels,
                    pa.width,
                    pa.height,
                    roi_mask_opt.as_deref(),
                    &cp,
                )?;
                let metrics = serde_json::to_value(&res).map_err(|e| {
                    EngineError::InvalidInput(format!(
                        "failed to serialize colocalization metrics: {e}"
                    ))
                })?;
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    pa.width,
                    pa.height,
                    None,
                    roi_mask_opt,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::BlotQuantifyLanes => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let mut lane_params = LaneTrackingParams::default();
                lane_params.initial_centers_x = param_f64_vec(&node.params, "initial_centers_x")?;
                lane_params.lane_width_px = param_f64(&node.params, "lane_width_px", 0.0)?;
                lane_params.max_lateral_shift_px = param_usize(
                    &node.params,
                    "max_lateral_shift_px",
                    lane_params.max_lateral_shift_px,
                )?;
                lane_params.strip_stride_px =
                    param_usize(&node.params, "strip_stride_px", lane_params.strip_stride_px)?;
                lane_params.lambda_slope =
                    param_f64(&node.params, "lambda_slope", lane_params.lambda_slope)?;
                lane_params.lambda_curvature = param_f64(
                    &node.params,
                    "lambda_curvature",
                    lane_params.lambda_curvature,
                )?;

                let mut peak_params = PeakDeconvParams::default();
                peak_params.min_snr = param_f64(&node.params, "min_snr", peak_params.min_snr)?;
                peak_params.min_sigma_px =
                    param_f64(&node.params, "min_sigma_px", peak_params.min_sigma_px)?;
                peak_params.max_sigma_px =
                    param_f64(&node.params, "max_sigma_px", peak_params.max_sigma_px)?;
                peak_params.max_peaks_per_cluster = param_usize(
                    &node.params,
                    "max_peaks_per_cluster",
                    peak_params.max_peaks_per_cluster,
                )?;
                peak_params.delta_bic_threshold = param_f64(
                    &node.params,
                    "delta_bic_threshold",
                    peak_params.delta_bic_threshold,
                )?;
                peak_params.smooth_sigma_px =
                    param_f64(&node.params, "smooth_sigma_px", peak_params.smooth_sigma_px)?;

                let lanes = track_curved_lanes(&p.pixels, p.width, p.height, &lane_params)?;
                let mut lane_summaries = Vec::with_capacity(lanes.len());
                let mut total_peak_count = 0usize;
                let mut lane_areas = Vec::with_capacity(lanes.len());
                for lane in &lanes {
                    let peaks = deconvolve_lane_peaks(&lane.profile, &peak_params)?;
                    let peak_areas: Vec<f64> = peaks.iter().map(|pk| pk.area).collect();
                    let lane_area = neumaier_sum_f64(&peak_areas);
                    total_peak_count += peaks.len();
                    lane_areas.push(lane_area);
                    let spine_mean =
                        neumaier_sum_f64(&lane.spine_x) / (lane.spine_x.len().max(1) as f64);
                    lane_summaries.push(serde_json::json!({
                        "lane_index": lane.lane_index,
                        "center_x_mean": spine_mean,
                        "lane_width_px": lane.lane_width_px,
                        "peak_count": peaks.len(),
                        "total_integrated_area": lane_area,
                        "peaks": peaks,
                    }));
                }
                let metrics = serde_json::json!({
                    "lane_count": lane_summaries.len(),
                    "total_peak_count": total_peak_count,
                    "total_integrated_area": neumaier_sum_f64(&lane_areas),
                    "lanes": lane_summaries,
                });
                let out_tensor = in0.clone().map_quant(&node.id, |pl| pl);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::DotBlotQuantify => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let grid: DotBlotGridSpec = if let Some(g) = node.params.get("grid") {
                    serde_json::from_value(g.clone()).map_err(|e| {
                        EngineError::InvalidInput(format!("invalid DotBlotGridSpec: {e}"))
                    })?
                } else {
                    DotBlotGridSpec {
                        rows: param_usize(&node.params, "rows", 2)?,
                        cols: param_usize(&node.params, "cols", 2)?,
                        origin_x: param_f64(&node.params, "origin_x", (p.width as f64) * 0.25)?,
                        origin_y: param_f64(&node.params, "origin_y", (p.height as f64) * 0.25)?,
                        spacing_x: param_f64(&node.params, "spacing_x", (p.width as f64) * 0.5)?,
                        spacing_y: param_f64(&node.params, "spacing_y", (p.height as f64) * 0.5)?,
                        spot_radius_px: param_f64(&node.params, "spot_radius_px", 5.0)?,
                        bg_ring_inner_pad_px: param_f64(&node.params, "bg_ring_inner_pad_px", 2.0)?,
                        bg_ring_outer_pad_px: param_f64(&node.params, "bg_ring_outer_pad_px", 5.0)?,
                    }
                };
                let declared_bits = param_usize(&node.params, "declared_bit_depth", 16)? as u8;
                let buf = PixelBuffer::F32(p.pixels.iter().map(|&v| v as f32).collect());
                let spots = quantify_dot_blot(&buf, p.width, p.height, declared_bits, &grid)?;
                let metrics = serde_json::json!({
                    "spot_count": spots.len(),
                    "spots": spots,
                });
                let out_tensor = in0.clone().map_quant(&node.id, |pl| pl);
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::SpatialMetrics => {
                let in0 = require_input(node, inputs, 0)?;
                let (nuc_labels, width, height, um_opt) = in0.to_labels()?;
                let (whole_cell_opt, ch_start_idx) =
                    if inputs.len() >= 2 && inputs[1].has_explicit_labels() {
                        let (wc, ww, wh, _) = inputs[1].to_labels()?;
                        if ww != width || wh != height {
                            return Err(EngineError::DimensionMismatch {
                                expected: format!("{width}x{height}"),
                                actual: format!("{ww}x{wh}"),
                            });
                        }
                        (Some(wc), 2usize)
                    } else {
                        (None, 1usize)
                    };

                let pixel_size_um =
                    param_f64(&node.params, "pixel_size_um", um_opt.unwrap_or(1.0))?;
                let experiment_id =
                    param_opt_str(&node.params, "experiment_id")?.unwrap_or("exp_01");
                let bio_rep =
                    param_opt_str(&node.params, "biological_replicate_id")?.unwrap_or("rep_01");
                let tech_rep =
                    param_opt_str(&node.params, "technical_replicate_id")?.unwrap_or("tech_01");
                let custom_names = param_string_vec(&node.params, "channel_names")?;

                let mut owned_names: Vec<String> = Vec::new();
                let mut channel_slices: Vec<&[f64]> = Vec::new();
                for (offset, inp) in inputs[ch_start_idx..].iter().enumerate() {
                    let pl = inp.plane()?.data();
                    if pl.width != width || pl.height != height {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("{width}x{height}"),
                            actual: format!("{}x{}", pl.width, pl.height),
                        });
                    }
                    let name = custom_names
                        .as_ref()
                        .and_then(|v| v.get(offset))
                        .cloned()
                        .unwrap_or_else(|| format!("ch_{offset}"));
                    owned_names.push(name);
                    channel_slices.push(&pl.pixels);
                }
                let channel_pairs: Vec<(&str, &[f64])> = owned_names
                    .iter()
                    .zip(channel_slices.iter())
                    .map(|(n, s)| (n.as_str(), *s))
                    .collect();

                let cells = extract_cell_table(
                    &nuc_labels,
                    whole_cell_opt.as_deref(),
                    width,
                    height,
                    pixel_size_um,
                    &channel_pairs,
                    experiment_id,
                    bio_rep,
                    tech_rep,
                )?;

                let areas: Vec<f64> = cells.iter().map(|c| c.area_um2).collect();
                let circs: Vec<f64> = cells.iter().map(|c| c.circularity).collect();
                let mean_area_um2 = mean_std_f64(&areas).map(|(m, _)| m).unwrap_or(0.0);
                let mean_circularity = mean_std_f64(&circs).map(|(m, _)| m).unwrap_or(0.0);

                let ripley_val =
                    if let Some(radii) = param_f64_vec(&node.params, "ripley_radii_um")? {
                        if cells.len() >= 2 && !radii.is_empty() {
                            let pts: Vec<(f64, f64)> = cells
                                .iter()
                                .map(|c| (c.centroid_x_um, c.centroid_y_um))
                                .collect();
                            let tissue_mask = vec![true; width * height];
                            let n_perm = param_usize(&node.params, "ripley_permutations", 0)?;
                            let seed = param_u64(&node.params, "seed", 42)?;
                            let r = compute_ripley_k_l(
                                &pts,
                                None,
                                &tissue_mask,
                                width,
                                height,
                                pixel_size_um,
                                &radii,
                                if n_perm > 0 { Some(&pts) } else { None },
                                n_perm,
                                seed,
                            )?;
                            serde_json::to_value(&r).map_err(|e| {
                                EngineError::InvalidInput(format!(
                                    "failed to serialize ripley metrics: {e}"
                                ))
                            })?
                        } else {
                            serde_json::Value::Null
                        }
                    } else {
                        serde_json::Value::Null
                    };

                let metrics = serde_json::json!({
                    "cell_count": cells.len(),
                    "pixel_size_um": pixel_size_um,
                    "mean_area_um2": mean_area_um2,
                    "mean_circularity": mean_circularity,
                    "cells": cells,
                    "ripley": ripley_val,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    width,
                    height,
                    None,
                    None,
                    Some(whole_cell_opt.unwrap_or(nuc_labels)),
                    None,
                    metrics,
                )
            }

            QuantOp::ColonyAssay => {
                let in0 = require_input(node, inputs, 0)?.plane()?;
                let p = in0.data();
                let mut ca = ColonyAssayParams::default();
                ca.rim_erosion_fraction = param_f64(
                    &node.params,
                    "rim_erosion_fraction",
                    ca.rim_erosion_fraction,
                )?;
                ca.dark_colonies_on_light_bg = param_bool(
                    &node.params,
                    "dark_colonies_on_light_bg",
                    ca.dark_colonies_on_light_bg,
                )?;
                if let Some(pol) = param_opt_str(&node.params, "polarity")? {
                    ca.polarity = Some(match pol.to_ascii_lowercase().as_str() {
                        "auto" => PolarityMode::Auto,
                        "dark_on_light" | "dark-on-light" => PolarityMode::DarkOnLight,
                        "light_on_dark" | "light-on-dark" => PolarityMode::LightOnDark,
                        other => {
                            return Err(EngineError::InvalidInput(format!(
                                "unknown ColonyAssay polarity '{other}'"
                            )));
                        }
                    });
                }
                ca.min_colony_area_px =
                    param_usize(&node.params, "min_colony_area_px", ca.min_colony_area_px)?;
                ca.h_maxima_h = param_f64(&node.params, "h_maxima_h", ca.h_maxima_h)?;
                ca.manual_threshold = param_opt_f64(&node.params, "manual_threshold")?;
                ca.pixel_size_mm = param_f64(&node.params, "pixel_size_mm", ca.pixel_size_mm)?;

                let wells: Vec<WellSpec> = if let Some(wval) = node.params.get("wells") {
                    serde_json::from_value(wval.clone()).map_err(|e| {
                        EngineError::InvalidInput(format!("invalid ColonyAssay wells spec: {e}"))
                    })?
                } else {
                    vec![WellSpec {
                        well_id: "W1".to_string(),
                        center_x: (p.width as f64) * 0.5,
                        center_y: (p.height as f64) * 0.5,
                        radius_px: (p.width.min(p.height) as f64) * 0.45,
                        dose: 0.0,
                        seeded_cells: 100.0,
                        is_control: true,
                    }]
                };

                let (report, full_labels) =
                    quantify_clonogenic_plate_with_mask(&p.pixels, p.width, p.height, &wells, &ca)?;
                let total_colonies: usize = report.wells.iter().map(|w| w.colony_count).sum();
                let label_f64: Vec<f64> = full_labels.iter().map(|&l| l as f64).collect();
                let out_plane = QuantPlane::new(p.width, p.height, label_f64, p.pixel_size_um)?;
                let out_tensor = in0.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::json!({
                    "total_colonies": total_colonies,
                    "control_plating_efficiency": report.control_plating_efficiency,
                    "area_corrected_control_plating_efficiency": report.area_corrected_control_plating_efficiency,
                    "wells": report.wells,
                });
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    Some(full_labels),
                    None,
                    metrics,
                )
            }

            QuantOp::SpheroidAssay => {
                let bf = require_input(node, inputs, 0)?.plane()?;
                let p = bf.data();
                let live = inputs.get(1).map(|i| i.plane()).transpose()?;
                let dead = inputs.get(2).map(|i| i.plane()).transpose()?;
                let pixel_size_um = param_f64(
                    &node.params,
                    "pixel_size_um",
                    p.pixel_size_um.unwrap_or(1.0),
                )?;
                let (res, labels) = quantify_spheroid_with_mask(
                    &p.pixels,
                    live.map(|t| t.data().pixels.as_slice()),
                    dead.map(|t| t.data().pixels.as_slice()),
                    p.width,
                    p.height,
                    pixel_size_um,
                )?;
                let label_f64: Vec<f64> = labels.iter().map(|&l| l as f64).collect();
                let out_plane = QuantPlane::new(p.width, p.height, label_f64, Some(pixel_size_um))?;
                let out_tensor = bf.clone().map_quant(&node.id, |_| out_plane);
                let metrics = serde_json::to_value(&res).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to serialize spheroid metrics: {e}"))
                })?;
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    p.width,
                    p.height,
                    Some(out_tensor),
                    None,
                    Some(labels),
                    None,
                    metrics,
                )
            }

            QuantOp::WoundAssay => {
                if inputs.is_empty() {
                    return Err(EngineError::InvalidInput(format!(
                        "quant node '{}' (WoundAssay) requires >= 1 timepoint frame",
                        node.id.0
                    )));
                }
                let first = inputs[0].plane()?.data();
                let mut frames: Vec<&[f64]> = Vec::with_capacity(inputs.len());
                for inp in inputs {
                    let pl = inp.plane()?.data();
                    if pl.width != first.width || pl.height != first.height {
                        return Err(EngineError::DimensionMismatch {
                            expected: format!("{}x{}", first.width, first.height),
                            actual: format!("{}x{}", pl.width, pl.height),
                        });
                    }
                    frames.push(&pl.pixels);
                }
                let mut wp = ScratchWoundParams::default();
                wp.texture_half_window_px = param_usize(
                    &node.params,
                    "texture_half_window_px",
                    wp.texture_half_window_px,
                )?;
                wp.pixel_size_um = param_f64(
                    &node.params,
                    "pixel_size_um",
                    first.pixel_size_um.unwrap_or(wp.pixel_size_um),
                )?;
                wp.dt_hours = param_f64(&node.params, "dt_hours", wp.dt_hours)?;
                wp.locked_texture_threshold =
                    param_opt_f64(&node.params, "locked_texture_threshold")?;

                let (report, masks) = quantify_scratch_wound_series_with_masks(
                    &frames,
                    first.width,
                    first.height,
                    &wp,
                )?;
                let last_mask_bool: Option<Vec<bool>> =
                    masks.last().map(|m| m.iter().map(|&v| v > 0).collect());
                let out_tensor = last_mask_bool.as_ref().map(|m| {
                    let vals: Vec<f64> = m.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
                    let pl = QuantPlane {
                        width: first.width,
                        height: first.height,
                        pixels: vals,
                        pixel_size_um: Some(wp.pixel_size_um),
                    };
                    inputs[0]
                        .plane()
                        .expect("checked")
                        .clone()
                        .map_quant(&node.id, |_| pl)
                });
                let metrics = serde_json::to_value(&report).map_err(|e| {
                    EngineError::InvalidInput(format!("failed to serialize wound metrics: {e}"))
                })?;
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    first.width,
                    first.height,
                    out_tensor,
                    last_mask_bool,
                    None,
                    None,
                    metrics,
                )
            }

            QuantOp::Custom(custom_name) => {
                let op = self.custom_ops.get(custom_name).ok_or_else(|| {
                    EngineError::InvalidInput(format!(
                        "quant node '{}' references unregistered custom operator '{}'",
                        node.id.0, custom_name
                    ))
                })?;
                let custom_out = op.execute(&node.id, inputs, &node.params)?;
                let (width, height) = if let Some(ref pl) = custom_out.plane {
                    // Re-verify plane finiteness and shape.
                    let validated =
                        QuantPlane::new(pl.width, pl.height, pl.pixels.clone(), pl.pixel_size_um)?;
                    (validated.width, validated.height)
                } else if let Some(first) = inputs.first() {
                    match first {
                        QuantNodeInput::Raw(t) => (t.data().width, t.data().height),
                        QuantNodeInput::Artifact(a) => (a.width, a.height),
                    }
                } else {
                    (0, 0)
                };
                let tensor = match custom_out.plane {
                    Some(pl) => {
                        let validated =
                            QuantPlane::new(pl.width, pl.height, pl.pixels, pl.pixel_size_um)?;
                        Some(
                            QuantTensorRef::from_raw(&RawAssetId(node.id.0.clone()), validated)
                                .map_quant(&node.id, |x| x),
                        )
                    }
                    None => None,
                };
                QuantNodeArtifact::build(
                    node.id.clone(),
                    op_name,
                    width,
                    height,
                    tensor,
                    custom_out.mask,
                    custom_out.labels,
                    custom_out.secondary_labels,
                    custom_out.metrics,
                )
            }
        }
    }
}

fn require_input<'a>(
    node: &QuantNode,
    inputs: &'a [QuantNodeInput<'a>],
    idx: usize,
) -> EngineResult<&'a QuantNodeInput<'a>> {
    inputs.get(idx).ok_or_else(|| {
        EngineError::InvalidInput(format!(
            "quant node '{}' ({}) requires input at index {idx} (got {} inputs)",
            node.id.0,
            node.op.op_name(),
            inputs.len()
        ))
    })
}

fn summarize_background_metrics(
    corrected: &[f64],
    background: &[f64],
    radius_px: f64,
    light_background: bool,
    presmooth: bool,
) -> serde_json::Value {
    let (bg_mean, _) = mean_std_f64(background).unwrap_or((0.0, 0.0));
    let bg_median = median_f64(background).unwrap_or(0.0);
    let (corr_mean, corr_std) = mean_std_f64(corrected).unwrap_or((0.0, 0.0));
    let mut cmin = f64::INFINITY;
    let mut cmax = f64::NEG_INFINITY;
    for &v in corrected {
        if v < cmin {
            cmin = v;
        }
        if v > cmax {
            cmax = v;
        }
    }
    if !cmin.is_finite() {
        cmin = 0.0;
    }
    if !cmax.is_finite() {
        cmax = 0.0;
    }
    serde_json::json!({
        "radius_px": radius_px,
        "light_background": light_background,
        "presmooth": presmooth,
        "bg_mean": bg_mean,
        "bg_median": bg_median,
        "corrected_mean": corr_mean,
        "corrected_std": corr_std,
        "corrected_min": cmin,
        "corrected_max": cmax,
    })
}

fn compute_inputs_digest(inputs: &[QuantNodeInput<'_>]) -> String {
    let mut h = Sha256::new();
    h.update(b"QUANT_NODE_INPUTS_V1\0");
    h.update((inputs.len() as u64).to_le_bytes());
    for inp in inputs {
        let d = inp.input_digest_sha256();
        h.update((d.len() as u64).to_le_bytes());
        h.update(d.as_bytes());
    }
    bytes_to_hex(h.finalize().as_slice())
}

fn compute_output_manifest_sha256(
    recipe_sha256: &str,
    input_sha256: &str,
    execution_order: &[String],
    node_digests: &BTreeMap<String, String>,
) -> String {
    let mut h = Sha256::new();
    h.update(b"PIXELOLOGY_QUANTDAG_OUTPUT_V1\0");
    h.update((recipe_sha256.len() as u64).to_le_bytes());
    h.update(recipe_sha256.as_bytes());
    h.update((input_sha256.len() as u64).to_le_bytes());
    h.update(input_sha256.as_bytes());
    h.update((execution_order.len() as u64).to_le_bytes());
    for nid in execution_order {
        h.update((nid.len() as u64).to_le_bytes());
        h.update(nid.as_bytes());
        if let Some(d) = node_digests.get(nid) {
            h.update((d.len() as u64).to_le_bytes());
            h.update(d.as_bytes());
        }
    }
    bytes_to_hex(h.finalize().as_slice())
}

fn set_json_path(
    root: &mut serde_json::Value,
    path: &str,
    new_value: serde_json::Value,
) -> EngineResult<()> {
    let segments: Vec<&str> = path.split('.').collect();
    if segments.is_empty() || segments.iter().any(|s| s.trim().is_empty()) {
        return Err(EngineError::InvalidInput(format!(
            "invalid parameter path '{path}'"
        )));
    }
    if root.is_null() {
        *root = serde_json::Value::Object(serde_json::Map::new());
    }
    let mut cur = root;
    for (i, seg) in segments.iter().enumerate() {
        if i + 1 == segments.len() {
            let obj = cur.as_object_mut().ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "cannot set '{path}': parent is not a JSON object"
                ))
            })?;
            obj.insert((*seg).to_string(), new_value);
            return Ok(());
        } else {
            let obj = cur.as_object_mut().ok_or_else(|| {
                EngineError::InvalidInput(format!(
                    "cannot traverse '{path}': intermediate value is not a JSON object"
                ))
            })?;
            let entry = obj
                .entry((*seg).to_string())
                .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()));
            if entry.is_null() {
                *entry = serde_json::Value::Object(serde_json::Map::new());
            }
            cur = entry;
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Parameter Extraction Helpers
// ---------------------------------------------------------------------------

fn param_f64(params: &serde_json::Value, key: &str, default: f64) -> EngineResult<f64> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    let val = v.as_f64().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be a finite number"))
    })?;
    if !val.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "parameter '{key}' must be finite"
        )));
    }
    Ok(val)
}

fn param_opt_f64(params: &serde_json::Value, key: &str) -> EngineResult<Option<f64>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let val = v.as_f64().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be a finite number"))
    })?;
    if !val.is_finite() {
        return Err(EngineError::InvalidInput(format!(
            "parameter '{key}' must be finite"
        )));
    }
    Ok(Some(val))
}

fn param_bool(params: &serde_json::Value, key: &str, default: bool) -> EngineResult<bool> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    v.as_bool()
        .ok_or_else(|| EngineError::InvalidInput(format!("parameter '{key}' must be a boolean")))
}

fn param_usize(params: &serde_json::Value, key: &str, default: usize) -> EngineResult<usize> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    let u = v.as_u64().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be a non-negative integer"))
    })?;
    usize::try_from(u)
        .map_err(|_| EngineError::InvalidInput(format!("parameter '{key}' overflows usize")))
}

fn param_opt_usize(params: &serde_json::Value, key: &str) -> EngineResult<Option<usize>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let u = v.as_u64().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be a non-negative integer"))
    })?;
    usize::try_from(u)
        .map(Some)
        .map_err(|_| EngineError::InvalidInput(format!("parameter '{key}' overflows usize")))
}

fn param_u64(params: &serde_json::Value, key: &str, default: u64) -> EngineResult<u64> {
    let Some(v) = params.get(key) else {
        return Ok(default);
    };
    if v.is_null() {
        return Ok(default);
    }
    v.as_u64().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be a non-negative integer"))
    })
}

fn param_opt_str<'a>(params: &'a serde_json::Value, key: &str) -> EngineResult<Option<&'a str>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    v.as_str()
        .map(Some)
        .ok_or_else(|| EngineError::InvalidInput(format!("parameter '{key}' must be a string")))
}

fn param_f64_vec(params: &serde_json::Value, key: &str) -> EngineResult<Option<Vec<f64>>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v.as_array().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be an array of numbers"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let f = item.as_f64().ok_or_else(|| {
            EngineError::InvalidInput(format!("parameter '{key}' elements must be finite numbers"))
        })?;
        if !f.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "parameter '{key}' contains non-finite value"
            )));
        }
        out.push(f);
    }
    Ok(Some(out))
}

fn param_string_vec(params: &serde_json::Value, key: &str) -> EngineResult<Option<Vec<String>>> {
    let Some(v) = params.get(key) else {
        return Ok(None);
    };
    if v.is_null() {
        return Ok(None);
    }
    let arr = v.as_array().ok_or_else(|| {
        EngineError::InvalidInput(format!("parameter '{key}' must be an array of strings"))
    })?;
    let mut out = Vec::with_capacity(arr.len());
    for item in arr {
        let s = item.as_str().ok_or_else(|| {
            EngineError::InvalidInput(format!("parameter '{key}' elements must be strings"))
        })?;
        out.push(s.to_string());
    }
    Ok(Some(out))
}

fn parse_threshold_method(params: &serde_json::Value, key: &str) -> EngineResult<ThresholdMethod> {
    match param_opt_str(params, key)? {
        None => Ok(ThresholdMethod::Otsu),
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "otsu" => Ok(ThresholdMethod::Otsu),
            "yen" => Ok(ThresholdMethod::Yen),
            "triangle" => Ok(ThresholdMethod::Triangle),
            "li" => Ok(ThresholdMethod::Li),
            other => Err(EngineError::InvalidInput(format!(
                "unknown threshold method '{other}' (expected otsu, yen, triangle, li)"
            ))),
        },
    }
}

fn threshold_method_str(m: ThresholdMethod) -> &'static str {
    match m {
        ThresholdMethod::Otsu => "otsu",
        ThresholdMethod::Yen => "yen",
        ThresholdMethod::Triangle => "triangle",
        ThresholdMethod::Li => "li",
    }
}

// ---------------------------------------------------------------------------
// 5. 1-Click HPC Workflow Exporters (Slurm / Nextflow nf-core / Snakemake)
// ---------------------------------------------------------------------------

/// Strict POSIX single-quote shell escaping (immune to `$()`, backticks, `;`, `|`, `&`, globs).
/// Rejects NUL bytes (`\0`).
pub fn posix_shell_quote(raw: &str) -> EngineResult<String> {
    if raw.contains('\0') {
        return Err(EngineError::InvalidInput(
            "shell argument must not contain NUL bytes".into(),
        ));
    }
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('\'');
    for ch in raw.chars() {
        if ch == '\'' {
            out.push_str("'\\''");
        } else {
            out.push(ch);
        }
    }
    out.push('\'');
    Ok(out)
}

/// Validate a directive token (e.g. Slurm partition/QOS/time/memory/job-name) against
/// newline/control/shell-metacharacter injection.
fn validate_directive_token(field: &str, value: &str) -> EngineResult<()> {
    if value.trim().is_empty() {
        return Err(EngineError::InvalidInput(format!(
            "HPC export field '{field}' must not be empty"
        )));
    }
    if value.chars().any(|c| {
        c.is_control()
            || c.is_whitespace()
            || matches!(
                c,
                ';' | '|'
                    | '&'
                    | '$'
                    | '`'
                    | '('
                    | ')'
                    | '<'
                    | '>'
                    | '\''
                    | '"'
                    | '\\'
                    | '#'
                    | '*'
                    | '?'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '!'
                    | '~'
            )
    }) {
        return Err(EngineError::InvalidInput(format!(
            "HPC export field '{field}' contains forbidden control, whitespace, or shell metacharacters"
        )));
    }
    Ok(())
}

/// Validate an HPC log/output path template (for `#SBATCH --output` / `--error`) against
/// newline/control/metacharacter injection while allowing `%x`, `%A`, `%a`, `/`, `_`, `-`, `.`.
fn validate_sbatch_path_token(field: &str, value: &str) -> EngineResult<()> {
    if value.trim().is_empty() {
        return Err(EngineError::InvalidInput(format!(
            "HPC export field '{field}' must not be empty"
        )));
    }
    if value.chars().any(|c| {
        c.is_control()
            || c.is_whitespace()
            || matches!(
                c,
                ';' | '|'
                    | '&'
                    | '$'
                    | '`'
                    | '('
                    | ')'
                    | '<'
                    | '>'
                    | '\''
                    | '"'
                    | '\\'
                    | '#'
                    | '*'
                    | '?'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '!'
            )
    }) {
        return Err(EngineError::InvalidInput(format!(
            "SBATCH path field '{field}' contains forbidden characters"
        )));
    }
    Ok(())
}

/// Validate a Groovy/Nextflow identifier (`^[A-Za-z_][A-Za-z0-9_]*$`).
fn validate_identifier(field: &str, value: &str) -> EngineResult<()> {
    let mut chars = value.chars();
    let Some(first) = chars.next() else {
        return Err(EngineError::InvalidInput(format!(
            "identifier '{field}' must not be empty"
        )));
    };
    if !(first.is_ascii_alphabetic() || first == '_')
        || !chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
    {
        return Err(EngineError::InvalidInput(format!(
            "identifier '{field}' ('{value}') must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )));
    }
    Ok(())
}

/// Validate a single-line safe string (e.g. container URI or conda path): rejects control chars,
/// newlines, quotes, and shell command-substitution metacharacters.
fn validate_safe_single_line(field: &str, value: &str) -> EngineResult<()> {
    if value.trim().is_empty() {
        return Err(EngineError::InvalidInput(format!(
            "HPC export field '{field}' must not be empty"
        )));
    }
    if value.chars().any(|c| {
        c.is_control()
            || matches!(
                c,
                '\'' | '"' | '\\' | '$' | '`' | ';' | '|' | '&' | '<' | '>'
            )
    }) {
        return Err(EngineError::InvalidInput(format!(
            "HPC export field '{field}' contains forbidden control, quote, or shell characters"
        )));
    }
    Ok(())
}

/// Escape a string for safe embedding inside a Groovy single-quoted literal `'...'`.
fn groovy_single_quote(raw: &str) -> EngineResult<String> {
    if raw.contains('\0') {
        return Err(EngineError::InvalidInput(
            "Groovy literal must not contain NUL bytes".into(),
        ));
    }
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('\'');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '\'' => out.push_str("\\'"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out.push('\'');
    Ok(out)
}

/// Escape a POSIX shell-quoted argument for safe embedding inside a Groovy `"""..."""` script block.
fn groovy_triple_double_escape_shell_arg(raw: &str) -> EngineResult<String> {
    let sh_quoted = posix_shell_quote(raw)?;
    let mut out = String::with_capacity(sh_quoted.len() + 8);
    for ch in sh_quoted.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '$' => out.push_str("\\$"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    Ok(out)
}

/// Escape a string as a safe Python double-quoted string literal (for Snakemake `input`/`output`/`params`).
fn python_double_quote(raw: &str) -> EngineResult<String> {
    if raw.contains('\0') {
        return Err(EngineError::InvalidInput(
            "Python literal must not contain NUL bytes".into(),
        ));
    }
    let mut out = String::with_capacity(raw.len() + 2);
    out.push('"');
    for ch in raw.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            _ => out.push(ch),
        }
    }
    out.push('"');
    Ok(out)
}

/// Escape a POSIX shell-quoted argument for safe embedding inside a Snakemake `shell: """..."""` block
/// (doubles `{`/`}` to prevent Snakemake format-string injection and escapes `\` and `"`).
fn snakemake_shell_escape_arg(raw: &str) -> EngineResult<String> {
    let sh_quoted = posix_shell_quote(raw)?;
    let mut out = String::with_capacity(sh_quoted.len() + 8);
    for ch in sh_quoted.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '{' => out.push_str("{{"),
            '}' => out.push_str("}}"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    Ok(out)
}

/// Configuration for `export_slurm_array_script`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SlurmExportConfig {
    pub job_name: String,
    pub partition: Option<String>,
    pub qos: Option<String>,
    pub account: Option<String>,
    /// Soft node-generation preference (`--prefer=<feature>`, e.g. `"v6"`).
    pub prefer: Option<String>,
    pub cpus_per_task: usize,
    pub memory: String,
    pub time_limit: String,
    pub shard_count: usize,
    pub max_concurrent_tasks: Option<usize>,
    pub manifest_path: String,
    pub recipe_path: String,
    pub output_dir: String,
    pub log_dir: String,
    pub pixelogy_hpc_bin: String,
    pub airgapped: bool,
    pub module_loads: Vec<String>,
    pub extra_args: Vec<String>,
}

impl Default for SlurmExportConfig {
    fn default() -> Self {
        Self {
            job_name: "pixelogy_quantdag".to_string(),
            partition: Some("cpu".to_string()),
            qos: None,
            account: None,
            prefer: Some("v6".to_string()),
            cpus_per_task: 8,
            memory: "32G".to_string(),
            time_limit: "04:00:00".to_string(),
            shard_count: 8,
            max_concurrent_tasks: None,
            manifest_path: "cohort_manifest.json".to_string(),
            recipe_path: "pipeline_recipe.json".to_string(),
            output_dir: "results".to_string(),
            log_dir: "logs".to_string(),
            pixelogy_hpc_bin: "pixelogy-hpc".to_string(),
            airgapped: true,
            module_loads: Vec::new(),
            extra_args: Vec::new(),
        }
    }
}

/// Export a production-ready, shell-escaped, zero-injection Slurm batch array script
/// matching `pixelogy-cli/src/slurm.rs` (`--shard-index` / `--shard-count`) and pinning
/// the exact validated `recipe_sha256`.
pub fn export_slurm_array_script(
    recipe: &PipelineRecipeV1,
    config: &SlurmExportConfig,
) -> EngineResult<String> {
    recipe.validate(None)?;
    let recipe_sha256 = if recipe.recipe_sha256.is_empty() {
        recipe.compute_recipe_sha256()?
    } else {
        recipe.recipe_sha256.clone()
    };

    if config.cpus_per_task == 0 {
        return Err(EngineError::InvalidInput(
            "SlurmExportConfig.cpus_per_task must be >= 1".into(),
        ));
    }
    if config.shard_count == 0 {
        return Err(EngineError::InvalidInput(
            "SlurmExportConfig.shard_count must be >= 1".into(),
        ));
    }
    if let Some(0) = config.max_concurrent_tasks {
        return Err(EngineError::InvalidInput(
            "SlurmExportConfig.max_concurrent_tasks must be >= 1".into(),
        ));
    }

    validate_directive_token("job_name", &config.job_name)?;
    validate_directive_token("memory", &config.memory)?;
    validate_directive_token("time_limit", &config.time_limit)?;
    if let Some(ref p) = config.partition {
        validate_directive_token("partition", p)?;
    }
    if let Some(ref q) = config.qos {
        validate_directive_token("qos", q)?;
    }
    if let Some(ref a) = config.account {
        validate_directive_token("account", a)?;
    }
    if let Some(ref pref) = config.prefer {
        validate_directive_token("prefer", pref)?;
    }
    validate_sbatch_path_token("log_dir", &config.log_dir)?;
    for m in &config.module_loads {
        validate_directive_token("module_loads", m)?;
    }

    let q_name = posix_shell_quote(&recipe.name)?;
    let q_sha = posix_shell_quote(&recipe_sha256)?;
    let q_schema = posix_shell_quote(PIPELINE_SCHEMA_VERSION_V1)?;
    let q_bin = posix_shell_quote(&config.pixelogy_hpc_bin)?;
    let q_manifest = posix_shell_quote(&config.manifest_path)?;
    let q_recipe = posix_shell_quote(&config.recipe_path)?;
    let q_out = posix_shell_quote(&config.output_dir)?;
    let q_log_dir = posix_shell_quote(&config.log_dir)?;
    let mut q_extra = Vec::with_capacity(config.extra_args.len());
    for arg in &config.extra_args {
        q_extra.push(posix_shell_quote(arg)?);
    }

    let array_spec = match config.max_concurrent_tasks {
        Some(cap) => format!("0-{}%{}", config.shard_count - 1, cap),
        None => format!("0-{}", config.shard_count - 1),
    };

    let mut s = String::new();
    s.push_str("#!/usr/bin/env bash\n");
    s.push_str(&format!("#SBATCH --job-name={}\n", config.job_name));
    if let Some(ref p) = config.partition {
        s.push_str(&format!("#SBATCH --partition={p}\n"));
    }
    if let Some(ref q) = config.qos {
        s.push_str(&format!("#SBATCH --qos={q}\n"));
    }
    if let Some(ref a) = config.account {
        s.push_str(&format!("#SBATCH --account={a}\n"));
    }
    if let Some(ref pref) = config.prefer {
        s.push_str(&format!("#SBATCH --prefer={pref}\n"));
    }
    s.push_str(&format!(
        "#SBATCH --cpus-per-task={}\n",
        config.cpus_per_task
    ));
    s.push_str(&format!("#SBATCH --mem={}\n", config.memory));
    s.push_str(&format!("#SBATCH --time={}\n", config.time_limit));
    s.push_str(&format!("#SBATCH --array={array_spec}\n"));
    s.push_str(&format!(
        "#SBATCH --output={}/%x_%A_%a.out\n",
        config.log_dir
    ));
    s.push_str(&format!(
        "#SBATCH --error={}/%x_%A_%a.err\n",
        config.log_dir
    ));
    s.push('\n');
    s.push_str("set -euo pipefail\n\n");
    s.push_str("# Pixelogy Deterministic QuantDag Pipeline (Display != Quantification Firewall)\n");
    s.push_str(&format!("export PIXELOGY_SCHEMA_VERSION={q_schema}\n"));
    s.push_str(&format!("export PIXELOGY_RECIPE_NAME={q_name}\n"));
    s.push_str(&format!("export PIXELOGY_RECIPE_SHA256={q_sha}\n\n"));

    if !config.module_loads.is_empty() {
        for m in &config.module_loads {
            let qm = posix_shell_quote(m)?;
            s.push_str(&format!("module load {qm}\n"));
        }
        s.push('\n');
    }

    s.push_str(&format!("PIXEL_BIN={q_bin}\n"));
    s.push_str(&format!("MANIFEST_PATH={q_manifest}\n"));
    s.push_str(&format!("RECIPE_PATH={q_recipe}\n"));
    s.push_str(&format!("OUT_DIR={q_out}\n"));
    s.push_str(&format!("LOG_DIR={q_log_dir}\n"));
    s.push_str(&format!("SHARD_COUNT={}\n", config.shard_count));
    s.push_str("SHARD_INDEX=\"${SLURM_ARRAY_TASK_ID:-0}\"\n");
    s.push_str(&format!(
        "THREADS=\"${{SLURM_CPUS_PER_TASK:-{}}}\"\n\n",
        config.cpus_per_task
    ));
    s.push_str("mkdir -p \"$OUT_DIR\" \"$LOG_DIR\"\n");
    s.push_str("if [[ ! -f \"$RECIPE_PATH\" ]]; then\n");
    s.push_str("  echo \"ERROR: recipe file not found: $RECIPE_PATH\" >&2\n");
    s.push_str("  exit 2\n");
    s.push_str("fi\n\n");

    s.push_str("CMD=(\n");
    s.push_str("  \"$PIXEL_BIN\"\n");
    s.push_str("  --json\n");
    if config.airgapped {
        s.push_str("  --airgapped\n");
    }
    s.push_str("  --threads \"$THREADS\"\n");
    s.push_str("  batch\n");
    s.push_str("  --manifest \"$MANIFEST_PATH\"\n");
    s.push_str("  --recipe \"$RECIPE_PATH\"\n");
    s.push_str("  --shard-index \"$SHARD_INDEX\"\n");
    s.push_str("  --shard-count \"$SHARD_COUNT\"\n");
    s.push_str("  --out \"$OUT_DIR\"\n");
    for arg in q_extra {
        s.push_str(&format!("  {arg}\n"));
    }
    s.push_str(")\n\n");
    s.push_str("exec \"${CMD[@]}\"\n");
    Ok(s)
}

/// Configuration for `export_nextflow_module` (`nf-core` DSL2 style).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct NextflowExportConfig {
    pub process_name: String,
    pub label: String,
    pub container: String,
    pub cpus: usize,
    pub memory: String,
    pub time: String,
    pub shard_count: usize,
    pub pixelogy_hpc_bin: String,
    pub airgapped: bool,
    pub extra_args: Vec<String>,
}

impl Default for NextflowExportConfig {
    fn default() -> Self {
        Self {
            process_name: "PIXELOGY_QUANTDAG".to_string(),
            label: "process_medium".to_string(),
            container: "ghcr.io/pixelogy/pixelogy-hpc:latest".to_string(),
            cpus: 8,
            memory: "32.GB".to_string(),
            time: "4.h".to_string(),
            shard_count: 1,
            pixelogy_hpc_bin: "pixelogy-hpc".to_string(),
            airgapped: true,
            extra_args: Vec::new(),
        }
    }
}

/// Export a production-ready Nextflow DSL2 (`nf-core` style `process PIXELOGY_QUANTDAG`)
/// module pinning the exact validated `recipe_sha256` and `pixelogy-hpc` invocation.
pub fn export_nextflow_module(
    recipe: &PipelineRecipeV1,
    config: &NextflowExportConfig,
) -> EngineResult<String> {
    recipe.validate(None)?;
    let recipe_sha256 = if recipe.recipe_sha256.is_empty() {
        recipe.compute_recipe_sha256()?
    } else {
        recipe.recipe_sha256.clone()
    };

    if config.cpus == 0 {
        return Err(EngineError::InvalidInput(
            "NextflowExportConfig.cpus must be >= 1".into(),
        ));
    }
    if config.shard_count == 0 {
        return Err(EngineError::InvalidInput(
            "NextflowExportConfig.shard_count must be >= 1".into(),
        ));
    }

    validate_identifier("process_name", &config.process_name)?;
    validate_identifier("label", &config.label)?;
    validate_safe_single_line("container", &config.container)?;
    validate_safe_single_line("memory", &config.memory)?;
    validate_safe_single_line("time", &config.time)?;

    let g_name = groovy_single_quote(&recipe.name)?;
    let g_sha = groovy_single_quote(&recipe_sha256)?;
    let g_schema = groovy_single_quote(PIPELINE_SCHEMA_VERSION_V1)?;
    let g_label = groovy_single_quote(&config.label)?;
    let g_container = groovy_single_quote(&config.container)?;

    let sh_bin = groovy_triple_double_escape_shell_arg(&config.pixelogy_hpc_bin)?;
    let mut sh_extra = Vec::with_capacity(config.extra_args.len());
    for arg in &config.extra_args {
        sh_extra.push(groovy_triple_double_escape_shell_arg(arg)?);
    }

    let mut s = String::new();
    s.push_str("// Pixelogy Deterministic QuantDag Nextflow DSL2 Module (nf-core style)\n");
    s.push_str(&format!(
        "// schema_version: {PIPELINE_SCHEMA_VERSION_V1} | recipe_sha256: {recipe_sha256}\n\n"
    ));
    s.push_str(&format!("process {} {{\n", config.process_name));
    s.push_str("    tag \"$meta.id\"\n");
    s.push_str(&format!("    label {g_label}\n"));
    s.push_str(&format!("    cpus {}\n", config.cpus));
    s.push_str(&format!("    memory '{}'\n", config.memory));
    s.push_str(&format!("    time '{}'\n", config.time));
    s.push_str(&format!("    container {g_container}\n\n"));

    s.push_str("    input:\n");
    s.push_str("    tuple val(meta), path(manifest), val(shard_index)\n");
    s.push_str("    path recipe\n\n");

    s.push_str("    output:\n");
    s.push_str(
        "    tuple val(meta), path(\"results_${meta.id}_shard_${shard_index}\"), emit: results\n",
    );
    s.push_str("    path \"versions.yml\", emit: versions\n\n");

    s.push_str("    when:\n");
    s.push_str("    task.ext.when == null || task.ext.when\n\n");

    s.push_str("    script:\n");
    s.push_str("    def args = task.ext.args ?: ''\n");
    s.push_str("    def prefix = task.ext.prefix ?: \"${meta.id}\"\n");
    s.push_str(&format!("    def expected_recipe_sha256 = {g_sha}\n"));
    s.push_str(&format!("    def recipe_name = {g_name}\n"));
    s.push_str(&format!("    def schema_version = {g_schema}\n"));
    s.push_str(&format!("    def shard_count = {}\n", config.shard_count));
    s.push_str("    \"\"\"\n");
    s.push_str("    set -euo pipefail\n");
    s.push_str("    export PIXELOGY_SCHEMA_VERSION='${schema_version}'\n");
    s.push_str("    export PIXELOGY_RECIPE_SHA256='${expected_recipe_sha256}'\n");
    s.push_str("    export PIXELOGY_RECIPE_NAME='${recipe_name}'\n");
    s.push_str("    OUT_DIR=\"results_${prefix}_shard_${shard_index}\"\n");
    s.push_str("    mkdir -p \"\\${OUT_DIR}\"\n\n");
    s.push_str(&format!("    {sh_bin} \\\n"));
    s.push_str("        --json \\\n");
    if config.airgapped {
        s.push_str("        --airgapped \\\n");
    }
    s.push_str("        --threads \"${task.cpus}\" \\\n");
    s.push_str("        batch \\\n");
    s.push_str("        --manifest \"${manifest}\" \\\n");
    s.push_str("        --recipe \"${recipe}\" \\\n");
    s.push_str("        --shard-index \"${shard_index}\" \\\n");
    s.push_str("        --shard-count \"${shard_count}\" \\\n");
    s.push_str("        --out \"\\${OUT_DIR}\"");
    for arg in sh_extra {
        s.push_str(&format!(" \\\n        {arg}"));
    }
    s.push_str(" \\\n        ${args}\n\n");
    s.push_str("    cat <<-END_VERSIONS > versions.yml\n");
    s.push_str("    \"${task.process}\":\n");
    s.push_str(&format!(
        "        pixelogy-hpc: \\$({sh_bin} --version | awk '{{print \\$NF}}')\n"
    ));
    s.push_str("        recipe_sha256: '${expected_recipe_sha256}'\n");
    s.push_str("    END_VERSIONS\n");
    s.push_str("    \"\"\"\n");
    s.push_str("}\n");
    Ok(s)
}

/// Configuration for `export_snakemake_rule`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SnakemakeExportConfig {
    pub rule_name: String,
    pub manifest_input: String,
    pub recipe_input: String,
    pub output_dir: String,
    pub log_file: String,
    pub threads: usize,
    pub mem_mb: u64,
    pub runtime_min: u64,
    pub shard_index: usize,
    pub shard_count: usize,
    pub container: Option<String>,
    pub conda_env: Option<String>,
    pub pixelogy_hpc_bin: String,
    pub airgapped: bool,
    pub extra_args: Vec<String>,
}

impl Default for SnakemakeExportConfig {
    fn default() -> Self {
        Self {
            rule_name: "pixelogy_quantdag".to_string(),
            manifest_input: "manifests/{sample}.json".to_string(),
            recipe_input: "recipes/pipeline_recipe.json".to_string(),
            output_dir: "results/{sample}".to_string(),
            log_file: "logs/pixelogy_quantdag/{sample}.log".to_string(),
            threads: 8,
            mem_mb: 32768,
            runtime_min: 240,
            shard_index: 0,
            shard_count: 1,
            container: Some("docker://ghcr.io/pixelogy/pixelogy-hpc:latest".to_string()),
            conda_env: None,
            pixelogy_hpc_bin: "pixelogy-hpc".to_string(),
            airgapped: true,
            extra_args: Vec::new(),
        }
    }
}

/// Export a production-ready, shell-escaped, zero-injection Snakemake rule pinning
/// the exact validated `recipe_sha256` and `pixelogy-hpc` invocation.
pub fn export_snakemake_rule(
    recipe: &PipelineRecipeV1,
    config: &SnakemakeExportConfig,
) -> EngineResult<String> {
    recipe.validate(None)?;
    let recipe_sha256 = if recipe.recipe_sha256.is_empty() {
        recipe.compute_recipe_sha256()?
    } else {
        recipe.recipe_sha256.clone()
    };

    if config.threads == 0 {
        return Err(EngineError::InvalidInput(
            "SnakemakeExportConfig.threads must be >= 1".into(),
        ));
    }
    if config.mem_mb == 0 {
        return Err(EngineError::InvalidInput(
            "SnakemakeExportConfig.mem_mb must be >= 1".into(),
        ));
    }
    if config.shard_count == 0 || config.shard_index >= config.shard_count {
        return Err(EngineError::InvalidInput(format!(
            "invalid shard ({}/{}) in SnakemakeExportConfig",
            config.shard_index, config.shard_count
        )));
    }

    validate_identifier("rule_name", &config.rule_name)?;
    if let Some(ref c) = config.container {
        validate_safe_single_line("container", c)?;
    }
    if let Some(ref env) = config.conda_env {
        validate_safe_single_line("conda_env", env)?;
    }

    let py_manifest = python_double_quote(&config.manifest_input)?;
    let py_recipe = python_double_quote(&config.recipe_input)?;
    let py_out = python_double_quote(&config.output_dir)?;
    let py_log = python_double_quote(&config.log_file)?;
    let py_sha = python_double_quote(&recipe_sha256)?;
    let py_schema = python_double_quote(PIPELINE_SCHEMA_VERSION_V1)?;
    let py_name = python_double_quote(&recipe.name)?;

    let sh_bin = snakemake_shell_escape_arg(&config.pixelogy_hpc_bin)?;
    let mut sh_extra = Vec::with_capacity(config.extra_args.len());
    for arg in &config.extra_args {
        sh_extra.push(snakemake_shell_escape_arg(arg)?);
    }

    let mut s = String::new();
    s.push_str("# Pixelogy Deterministic QuantDag Snakemake Rule\n");
    s.push_str(&format!(
        "# schema_version: {PIPELINE_SCHEMA_VERSION_V1} | recipe_sha256: {recipe_sha256}\n\n"
    ));
    s.push_str(&format!("rule {}:\n", config.rule_name));
    s.push_str("    input:\n");
    s.push_str(&format!("        manifest = {py_manifest},\n"));
    s.push_str(&format!("        recipe = {py_recipe},\n"));
    s.push_str("    output:\n");
    s.push_str(&format!("        outdir = directory({py_out}),\n"));
    s.push_str("    params:\n");
    s.push_str(&format!("        schema_version = {py_schema},\n"));
    s.push_str(&format!("        recipe_name = {py_name},\n"));
    s.push_str(&format!("        recipe_sha256 = {py_sha},\n"));
    s.push_str(&format!("        shard_index = {},\n", config.shard_index));
    s.push_str(&format!("        shard_count = {},\n", config.shard_count));
    s.push_str(&format!("    threads: {}\n", config.threads));
    s.push_str("    resources:\n");
    s.push_str(&format!("        mem_mb = {},\n", config.mem_mb));
    s.push_str(&format!("        runtime = {},\n", config.runtime_min));
    if let Some(ref c) = config.container {
        let py_c = python_double_quote(c)?;
        s.push_str(&format!("    container:\n        {py_c}\n"));
    }
    if let Some(ref env) = config.conda_env {
        let py_e = python_double_quote(env)?;
        s.push_str(&format!("    conda:\n        {py_e}\n"));
    }
    s.push_str("    log:\n");
    s.push_str(&format!("        {py_log}\n"));
    s.push_str("    shell:\n");
    s.push_str("        \"\"\"\n");
    s.push_str("        set -euo pipefail\n");
    s.push_str("        export PIXELOGY_SCHEMA_VERSION={params.schema_version:q}\n");
    s.push_str("        export PIXELOGY_RECIPE_NAME={params.recipe_name:q}\n");
    s.push_str("        export PIXELOGY_RECIPE_SHA256={params.recipe_sha256:q}\n");
    s.push_str("        mkdir -p {output.outdir:q}\n");
    s.push_str(&format!("        {sh_bin} \\\n"));
    s.push_str("            --json \\\n");
    if config.airgapped {
        s.push_str("            --airgapped \\\n");
    }
    s.push_str("            --threads {threads} \\\n");
    s.push_str("            batch \\\n");
    s.push_str("            --manifest {input.manifest:q} \\\n");
    s.push_str("            --recipe {input.recipe:q} \\\n");
    s.push_str("            --shard-index {params.shard_index} \\\n");
    s.push_str("            --shard-count {params.shard_count} \\\n");
    s.push_str("            --out {output.outdir:q}");
    for arg in sh_extra {
        s.push_str(&format!(" \\\n            {arg}"));
    }
    s.push_str(" \\\n            > {log:q} 2>&1\n");
    s.push_str("        \"\"\"\n");
    Ok(s)
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dag::{DisplayNode, DisplayNodeId, DisplayOp};
    use crate::math::{det_exp, det_fabs, det_sqrt};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn make_synthetic_nuclei_plane(width: usize, height: usize) -> QuantPlane {
        let centers = [
            (16.0_f64, 16.0_f64, 5.5_f64),
            (46.0_f64, 16.0_f64, 5.5_f64),
            (16.0_f64, 46.0_f64, 5.5_f64),
            (46.0_f64, 46.0_f64, 5.5_f64),
        ];
        let mut pixels = vec![0.0_f64; width * height];
        for y in 0..height {
            for x in 0..width {
                // Smooth tilted illumination gradient (background)
                let bg = 120.0 + 0.8 * (x as f64) + 0.6 * (y as f64);
                let mut sig = 0.0_f64;
                for &(cx, cy, r) in &centers {
                    let dx = (x as f64) - cx;
                    let dy = (y as f64) - cy;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r * r {
                        let profile = 1.0 - 0.35 * (d2 / (r * r));
                        sig = sig.max(1800.0 * profile);
                    }
                }
                pixels[y * width + x] = bg + sig;
            }
        }
        QuantPlane::new(width, height, pixels, Some(0.5)).unwrap()
    }

    fn make_bg_thresh_watershed_recipe() -> PipelineRecipeV1 {
        let qdag = QuantDag {
            nodes: vec![
                QuantNode {
                    id: QuantNodeId("q_bg".into()),
                    op: QuantOp::BackgroundSlidingParaboloid,
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("raw_dapi".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({
                        "radius_px": 20.0,
                        "light_background": false,
                        "presmooth": false
                    }),
                },
                QuantNode {
                    id: QuantNodeId("q_thresh".into()),
                    op: QuantOp::ThresholdAuto,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_bg".into()),
                    }],
                    params: serde_json::json!({ "method": "otsu" }),
                },
                QuantNode {
                    id: QuantNodeId("q_nuc".into()),
                    op: QuantOp::WatershedNuclei,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_thresh".into()),
                    }],
                    params: serde_json::json!({
                        "h_maxima_h": 1.2,
                        "edt_smooth_sigma": 0.8,
                        "min_area_px": 12
                    }),
                },
            ],
        };
        let ddag = DisplayDag {
            display_groups: vec![],
            nodes: vec![DisplayNode {
                id: DisplayNodeId("d_preview".into()),
                op: DisplayOp::LinearWindowLut,
                inputs: vec![DisplayInputRef::QuantOutput {
                    node_id: QuantNodeId("q_bg".into()),
                }],
                display_group: None,
                params: serde_json::json!({ "min": 0.0, "max": 2000.0 }),
            }],
        };
        PipelineRecipeV1::new("dapi_nuclei_pipeline", qdag, ddag).unwrap()
    }

    #[test]
    fn test_recipe_canonical_json_yaml_and_tamper_detection() {
        let recipe = make_bg_thresh_watershed_recipe();
        assert_eq!(recipe.schema_version, PIPELINE_SCHEMA_VERSION_V1);
        assert_eq!(recipe.recipe_sha256.len(), 64);

        let json = recipe.to_canonical_json().unwrap();
        let parsed = PipelineRecipeV1::from_json(&json).unwrap();
        assert_eq!(parsed, recipe);
        assert_eq!(parsed.recipe_sha256, recipe.recipe_sha256);

        let yaml = recipe.to_canonical_yaml().unwrap();
        assert!(yaml.contains("schema_version: pixelogy-pipeline-v1"));
        assert!(yaml.contains(&format!("recipe_sha256: {}", recipe.recipe_sha256)));
        assert!(yaml.contains("name: dapi_nuclei_pipeline"));
        // Deterministic repeated YAML serialization
        assert_eq!(yaml, parsed.to_canonical_yaml().unwrap());

        // Tampering with a parameter without re-sealing MUST fail validation and from_json
        let mut tampered = recipe.clone();
        tampered.quant_dag.nodes[0].params = serde_json::json!({ "radius_px": 99.0 });
        let err = tampered.validate(None).unwrap_err();
        assert!(matches!(err, EngineError::DagFirewallViolation(_)));

        let tampered_json = serde_json::to_string(&tampered).unwrap();
        let err_parse = PipelineRecipeV1::from_json(&tampered_json).unwrap_err();
        assert!(matches!(err_parse, EngineError::DagFirewallViolation(_)));

        // Wrong schema version MUST be rejected
        let mut bad_ver = recipe.clone();
        bad_ver.schema_version = "pixelogy-pipeline-v99".to_string();
        bad_ver.recipe_sha256.clear();
        assert!(matches!(
            bad_ver.validate(None).unwrap_err(),
            EngineError::InvalidInput(_)
        ));
    }

    #[test]
    fn test_cycle_and_display_to_quant_contamination_hard_rejected_before_execution() {
        let mut raw = RawQuantInputs::new();
        raw.insert(
            RawAssetId("raw_01".into()),
            0,
            make_synthetic_nuclei_plane(32, 32),
        );

        let call_counter = Arc::new(AtomicUsize::new(0));
        let counter_clone = Arc::clone(&call_counter);

        let mut exec = QuantDagExecutor::new();
        exec.register_custom_op_fn("science.spy", move |_nid, inputs, _params| {
            counter_clone.fetch_add(1, Ordering::SeqCst);
            let p = inputs[0].plane()?.data().clone();
            Ok(CustomOpOutput {
                plane: Some(p),
                mask: None,
                labels: None,
                secondary_labels: None,
                metrics: serde_json::json!({ "called": true }),
            })
        })
        .unwrap();

        // 1. Cycle in QuantDag: q_a -> q_b -> q_a
        let cyclic_recipe = PipelineRecipeV1 {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.into(),
            name: "cyclic".into(),
            raw_assets: vec![RawAssetId("raw_01".into())],
            quant_dag: QuantDag {
                nodes: vec![
                    QuantNode {
                        id: QuantNodeId("q_a".into()),
                        op: QuantOp::Custom("science.spy".into()),
                        inputs: vec![QuantInputRef::QuantOutput {
                            node_id: QuantNodeId("q_b".into()),
                        }],
                        params: serde_json::json!({}),
                    },
                    QuantNode {
                        id: QuantNodeId("q_b".into()),
                        op: QuantOp::Custom("science.spy".into()),
                        inputs: vec![QuantInputRef::QuantOutput {
                            node_id: QuantNodeId("q_a".into()),
                        }],
                        params: serde_json::json!({}),
                    },
                ],
            },
            display_dag: DisplayDag::default(),
            extra_edges: vec![],
            parameter_sweeps: vec![],
            recipe_sha256: String::new(),
        };
        let err_cyc = exec.execute(&cyclic_recipe, &raw).unwrap_err();
        assert!(matches!(err_cyc, EngineError::DagFirewallViolation(_)));
        assert_eq!(
            call_counter.load(Ordering::SeqCst),
            0,
            "cyclic DAG must never execute any node"
        );

        // 2. Display -> Quant contamination via extra_edges
        let display_leak_recipe = PipelineRecipeV1 {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.into(),
            name: "display_leak".into(),
            raw_assets: vec![RawAssetId("raw_01".into())],
            quant_dag: QuantDag {
                nodes: vec![QuantNode {
                    id: QuantNodeId("q_spy".into()),
                    op: QuantOp::Custom("science.spy".into()),
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("raw_01".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({}),
                }],
            },
            display_dag: DisplayDag {
                display_groups: vec![],
                nodes: vec![DisplayNode {
                    id: DisplayNodeId("d_gamma".into()),
                    op: DisplayOp::GammaDisplay,
                    inputs: vec![DisplayInputRef::RawAsset {
                        asset_id: RawAssetId("raw_01".into()),
                        channel: 0,
                    }],
                    display_group: None,
                    params: serde_json::json!({ "gamma": 1.8 }),
                }],
            },
            extra_edges: vec![PipelineEdge {
                from: "d_gamma".into(),
                to: "q_spy".into(),
            }],
            parameter_sweeps: vec![],
            recipe_sha256: String::new(),
        };
        let err_fw = exec.execute(&display_leak_recipe, &raw).unwrap_err();
        assert!(matches!(err_fw, EngineError::DagFirewallViolation(_)));
        assert_eq!(
            call_counter.load(Ordering::SeqCst),
            0,
            "Display->Quant breach must never execute any node"
        );

        // 3. Direct QuantInputRef pointing to a DisplayNodeId
        let direct_leak_recipe = PipelineRecipeV1 {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.into(),
            name: "direct_display_leak".into(),
            raw_assets: vec![RawAssetId("raw_01".into())],
            quant_dag: QuantDag {
                nodes: vec![QuantNode {
                    id: QuantNodeId("q_spy".into()),
                    op: QuantOp::Custom("science.spy".into()),
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("d_gamma".into()),
                    }],
                    params: serde_json::json!({}),
                }],
            },
            display_dag: display_leak_recipe.display_dag.clone(),
            extra_edges: vec![],
            parameter_sweeps: vec![],
            recipe_sha256: String::new(),
        };
        let err_direct = exec.execute(&direct_leak_recipe, &raw).unwrap_err();
        assert!(matches!(err_direct, EngineError::DagFirewallViolation(_)));
        assert_eq!(call_counter.load(Ordering::SeqCst), 0);

        // 4. Forbidden pixel-retouching / GenAI op in QuantDag or DisplayDag
        let retouch_recipe = PipelineRecipeV1 {
            schema_version: PIPELINE_SCHEMA_VERSION_V1.into(),
            name: "forbidden_retouch".into(),
            raw_assets: vec![RawAssetId("raw_01".into())],
            quant_dag: QuantDag {
                nodes: vec![QuantNode {
                    id: QuantNodeId("q_bad".into()),
                    op: QuantOp::Custom("photoshop.clone_stamp".into()),
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("raw_01".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({}),
                }],
            },
            display_dag: DisplayDag::default(),
            extra_edges: vec![],
            parameter_sweeps: vec![],
            recipe_sha256: String::new(),
        };
        assert!(matches!(
            exec.execute(&retouch_recipe, &raw).unwrap_err(),
            EngineError::ForbiddenOperation(_)
        ));
        assert!(matches!(
            exec.register_custom_op_fn("genai.generative_fill", |_, _, _| unreachable!()),
            Err(EngineError::ForbiddenOperation(_))
        ));
        assert!(matches!(
            exec.register_custom_op_fn("display.lut_hack", |_, _, _| unreachable!()),
            Err(EngineError::DagFirewallViolation(_))
        ));
    }

    #[test]
    fn test_multinode_background_threshold_watershed_deterministic_and_cached() {
        let recipe = make_bg_thresh_watershed_recipe();
        let mut raw = RawQuantInputs::new();
        raw.insert(
            RawAssetId("raw_dapi".into()),
            0,
            make_synthetic_nuclei_plane(64, 64),
        );

        let mut exec = QuantDagExecutor::new();

        // Run 1: cold cache -> all 3 nodes execute in topological order.
        let r1 = exec.execute(&recipe, &raw).unwrap();
        assert_eq!(
            r1.manifest.execution_order,
            vec!["q_bg", "q_thresh", "q_nuc"]
        );
        assert!(r1.manifest.cache_hits.is_empty());
        assert_eq!(r1.manifest.cache_misses, vec!["q_bg", "q_thresh", "q_nuc"]);
        assert_eq!(exec.cache_len(), 3);
        assert_eq!(
            r1.outputs["q_nuc"].metrics["nuclei_count"].as_u64(),
            Some(4)
        );

        // Run 2: warm cache -> all 3 nodes hit cache with 0-bit identical output & node digests.
        let r2 = exec.execute(&recipe, &raw).unwrap();
        assert_eq!(r2.manifest.cache_hits, vec!["q_bg", "q_thresh", "q_nuc"]);
        assert!(r2.manifest.cache_misses.is_empty());
        assert_eq!(r2.manifest.output_sha256, r1.manifest.output_sha256);
        assert_eq!(r2.manifest.node_digests, r1.manifest.node_digests);
        assert_eq!(
            r2.manifest.node_blake3_digests,
            r1.manifest.node_blake3_digests
        );

        // Run 3: tweak ONLY downstream `q_nuc` -> `q_bg` and `q_thresh` MUST hit cache!
        let mut tweaked = recipe.clone();
        tweaked.quant_dag.nodes[2].params = serde_json::json!({
            "h_maxima_h": 1.2,
            "edt_smooth_sigma": 0.8,
            "min_area_px": 20
        });
        tweaked.seal().unwrap();
        let r3 = exec.execute(&tweaked, &raw).unwrap();
        assert_eq!(r3.manifest.cache_hits, vec!["q_bg", "q_thresh"]);
        assert_eq!(r3.manifest.cache_misses, vec!["q_nuc"]);
        assert_eq!(
            r3.manifest.node_digests["q_bg"],
            r1.manifest.node_digests["q_bg"]
        );
        assert_eq!(
            r3.manifest.node_digests["q_thresh"],
            r1.manifest.node_digests["q_thresh"]
        );

        // Run 4: fresh executor with reversed node declaration order -> identical node & output digests.
        let mut reversed_dag = recipe.quant_dag.clone();
        reversed_dag.nodes.reverse();
        let rev_recipe = PipelineRecipeV1::new(
            "dapi_nuclei_pipeline",
            reversed_dag,
            recipe.display_dag.clone(),
        )
        .unwrap();
        let mut fresh_exec = QuantDagExecutor::new();
        let r4 = fresh_exec.execute(&rev_recipe, &raw).unwrap();
        assert_eq!(r4.manifest.execution_order, r1.manifest.execution_order);
        assert_eq!(r4.manifest.node_digests, r1.manifest.node_digests);
    }

    #[test]
    fn test_parameter_sweep_deterministic_grid_and_cache_reuse() {
        let base = make_bg_thresh_watershed_recipe()
            .with_parameter_sweeps(vec![
                ParameterSweepAxis {
                    node_id: QuantNodeId("q_thresh".into()),
                    param_path: "method".into(),
                    values: vec![serde_json::json!("otsu"), serde_json::json!("li")],
                },
                ParameterSweepAxis {
                    node_id: QuantNodeId("q_nuc".into()),
                    param_path: "h_maxima_h".into(),
                    values: vec![serde_json::json!(1.0), serde_json::json!(2.0)],
                },
            ])
            .unwrap();

        let mut raw = RawQuantInputs::new();
        raw.insert(
            RawAssetId("raw_dapi".into()),
            0,
            make_synthetic_nuclei_plane(64, 64),
        );

        let mut exec1 = QuantDagExecutor::new();
        let sweep1 = exec1.run_parameter_sweep(&base, &raw, None).unwrap();
        assert_eq!(sweep1.combinations.len(), 4);

        // Exact deterministic grid ordering: (otsu, 1.0), (otsu, 2.0), (li, 1.0), (li, 2.0)
        assert_eq!(
            sweep1.combinations[0].assignments["q_thresh.method"],
            "otsu"
        );
        assert_eq!(sweep1.combinations[0].assignments["q_nuc.h_maxima_h"], 1.0);
        assert_eq!(
            sweep1.combinations[1].assignments["q_thresh.method"],
            "otsu"
        );
        assert_eq!(sweep1.combinations[1].assignments["q_nuc.h_maxima_h"], 2.0);
        assert_eq!(sweep1.combinations[2].assignments["q_thresh.method"], "li");
        assert_eq!(sweep1.combinations[2].assignments["q_nuc.h_maxima_h"], 1.0);
        assert_eq!(sweep1.combinations[3].assignments["q_thresh.method"], "li");
        assert_eq!(sweep1.combinations[3].assignments["q_nuc.h_maxima_h"], 2.0);

        // Verify upstream cache reuse across grid combinations:
        // combo 0: all miss; combo 1: q_bg + q_thresh hit; combo 2: q_bg hits; combo 3: q_bg + q_thresh hit
        assert!(sweep1.combinations[0].cache_hits.is_empty());
        assert_eq!(sweep1.combinations[1].cache_hits, vec!["q_bg", "q_thresh"]);
        assert_eq!(sweep1.combinations[2].cache_hits, vec!["q_bg"]);
        assert_eq!(sweep1.combinations[3].cache_hits, vec!["q_bg", "q_thresh"]);

        // Fresh executor produces 0-bit identical sweep_sha256 and per-combination output digests.
        let mut exec2 = QuantDagExecutor::new();
        let sweep2 = exec2.run_parameter_sweep(&base, &raw, None).unwrap();
        assert_eq!(sweep1.sweep_sha256, sweep2.sweep_sha256);
        for (a, b) in sweep1.combinations.iter().zip(sweep2.combinations.iter()) {
            assert_eq!(a.output_sha256, b.output_sha256);
            assert_eq!(a.variant_recipe_sha256, b.variant_recipe_sha256);
        }
    }

    #[test]
    fn test_all_primary_builtin_ops_and_custom_registry() {
        let w = 64usize;
        let h = 64usize;
        let nuclei_plane = make_synthetic_nuclei_plane(w, h);
        let flat_plane = QuantPlane::new(w, h, vec![1.0; w * h], Some(0.5)).unwrap();

        // Channel B correlated with nuclei for colocalization + puncta
        let mut ch_b_px = vec![10.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let d1 =
                    ((x as f64 - 16.0).powi(2) + (y as f64 - 16.0).powi(2)) / (2.0 * 1.8 * 1.8);
                let d2 =
                    ((x as f64 - 46.0).powi(2) + (y as f64 - 46.0).powi(2)) / (2.0 * 1.8 * 1.8);
                ch_b_px[y * w + x] += 900.0 * det_exp(-d1) + 850.0 * det_exp(-d2);
            }
        }
        let ch_b_plane = QuantPlane::new(w, h, ch_b_px, Some(0.5)).unwrap();

        // Synthetic 3-lane blot
        let mut blot_px = vec![5.0_f64; w * h];
        for &lx in &[14.0_f64, 32.0, 50.0] {
            for y in 0..h {
                let band = det_exp(-((y as f64 - 30.0).powi(2)) / (2.0 * 3.0 * 3.0));
                for x in 0..w {
                    let dx = det_fabs((x as f64) - lx);
                    if dx <= 4.0 {
                        blot_px[y * w + x] += 500.0 * band;
                    }
                }
            }
        }
        let blot_plane = QuantPlane::new(w, h, blot_px, None).unwrap();

        // Synthetic colony plate (dark colonies on light background inside center well)
        let mut colony_px = vec![240.0_f64; w * h];
        for &(cx, cy) in &[(26.0_f64, 28.0_f64), (38.0_f64, 36.0_f64)] {
            for y in 0..h {
                for x in 0..w {
                    let d = det_sqrt((x as f64 - cx).powi(2) + (y as f64 - cy).powi(2));
                    if d <= 3.5 {
                        colony_px[y * w + x] = 30.0;
                    }
                }
            }
        }
        let colony_plane = QuantPlane::new(w, h, colony_px, None).unwrap();

        // Synthetic 2-frame scratch wound (textured monolayers with central smooth vertical gap)
        let make_wound_frame = |gap_half_w: usize| -> QuantPlane {
            let mut px = vec![120.0_f64; w * h];
            let mid = w / 2;
            for y in 0..h {
                for x in 0..w {
                    if x.abs_diff(mid) > gap_half_w {
                        // Deterministic checkerboard cell texture
                        let tex = if (x + y) % 2 == 0 { 45.0 } else { -45.0 };
                        px[y * w + x] += tex;
                    }
                }
            }
            QuantPlane::new(w, h, px, Some(1.0)).unwrap()
        };

        let mut raw = RawQuantInputs::new();
        raw.insert(RawAssetId("dapi".into()), 0, nuclei_plane);
        raw.insert(RawAssetId("flat".into()), 0, flat_plane);
        raw.insert(RawAssetId("puncta_ch".into()), 0, ch_b_plane);
        raw.insert(RawAssetId("blot".into()), 0, blot_plane);
        raw.insert(RawAssetId("colony".into()), 0, colony_plane);
        raw.insert(RawAssetId("wound".into()), 0, make_wound_frame(10));
        raw.insert(RawAssetId("wound".into()), 1, make_wound_frame(6));

        let qdag = QuantDag {
            nodes: vec![
                QuantNode {
                    id: QuantNodeId("q_ff".into()),
                    op: QuantOp::FlatFieldProspective,
                    inputs: vec![
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("dapi".into()),
                            channel: 0,
                        },
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("flat".into()),
                            channel: 0,
                        },
                    ],
                    params: serde_json::json!({ "eps": 1e-6 }),
                },
                QuantNode {
                    id: QuantNodeId("q_rb".into()),
                    op: QuantOp::BackgroundRollingBall,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_ff".into()),
                    }],
                    params: serde_json::json!({ "radius_px": 18.0 }),
                },
                QuantNode {
                    id: QuantNodeId("q_nuc".into()),
                    op: QuantOp::WatershedNuclei,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_rb".into()),
                    }],
                    params: serde_json::json!({ "min_area_px": 12 }),
                },
                QuantNode {
                    id: QuantNodeId("q_cyto".into()),
                    op: QuantOp::VoronoiCytoplasm,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_nuc".into()),
                    }],
                    params: serde_json::json!({ "pixel_size_um": 0.5, "ring_width_um": 2.0 }),
                },
                QuantNode {
                    id: QuantNodeId("q_spatial".into()),
                    op: QuantOp::SpatialMetrics,
                    inputs: vec![
                        QuantInputRef::QuantOutput {
                            node_id: QuantNodeId("q_nuc".into()),
                        },
                        QuantInputRef::QuantOutput {
                            node_id: QuantNodeId("q_cyto".into()),
                        },
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("puncta_ch".into()),
                            channel: 0,
                        },
                    ],
                    params: serde_json::json!({
                        "pixel_size_um": 0.5,
                        "channel_names": ["marker_b"]
                    }),
                },
                QuantNode {
                    id: QuantNodeId("q_puncta".into()),
                    op: QuantOp::PunctaDetect,
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("puncta_ch".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({ "method": "log", "min_snr": 3.0 }),
                },
                QuantNode {
                    id: QuantNodeId("q_coloc".into()),
                    op: QuantOp::Colocalization,
                    inputs: vec![
                        QuantInputRef::QuantOutput {
                            node_id: QuantNodeId("q_rb".into()),
                        },
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("puncta_ch".into()),
                            channel: 0,
                        },
                    ],
                    params: serde_json::json!({ "n_permutations": 20, "seed": 7 }),
                },
                QuantNode {
                    id: QuantNodeId("q_blot".into()),
                    op: QuantOp::BlotQuantifyLanes,
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("blot".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({
                        "initial_centers_x": [14.0, 32.0, 50.0],
                        "lane_width_px": 8.0
                    }),
                },
                QuantNode {
                    id: QuantNodeId("q_colony".into()),
                    op: QuantOp::ColonyAssay,
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("colony".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({ "min_colony_area_px": 6 }),
                },
                QuantNode {
                    id: QuantNodeId("q_wound".into()),
                    op: QuantOp::WoundAssay,
                    inputs: vec![
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("wound".into()),
                            channel: 0,
                        },
                        QuantInputRef::RawAsset {
                            asset_id: RawAssetId("wound".into()),
                            channel: 1,
                        },
                    ],
                    params: serde_json::json!({ "texture_half_window_px": 3, "dt_hours": 2.0 }),
                },
                QuantNode {
                    id: QuantNodeId("q_custom".into()),
                    op: QuantOp::Custom("physics.linear_gain".into()),
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_rb".into()),
                    }],
                    params: serde_json::json!({ "gain": 2.0 }),
                },
            ],
        };

        let recipe = PipelineRecipeV1::new("full_ops_suite", qdag, DisplayDag::default()).unwrap();
        let mut exec = QuantDagExecutor::new();
        exec.register_custom_op_fn("physics.linear_gain", |_nid, inputs, params| {
            let gain = params.get("gain").and_then(|v| v.as_f64()).unwrap_or(1.0);
            let p = inputs[0].plane()?.data();
            let scaled: Vec<f64> = p.pixels.iter().map(|&v| v * gain).collect();
            let out_plane = QuantPlane::new(p.width, p.height, scaled, p.pixel_size_um)?;
            Ok(CustomOpOutput {
                plane: Some(out_plane),
                mask: None,
                labels: None,
                secondary_labels: None,
                metrics: serde_json::json!({ "gain": gain }),
            })
        })
        .unwrap();

        let res = exec.execute(&recipe, &raw).unwrap();
        assert_eq!(res.outputs.len(), 11);
        assert_eq!(
            res.outputs["q_nuc"].metrics["nuclei_count"].as_u64(),
            Some(4)
        );
        assert_eq!(
            res.outputs["q_cyto"].metrics["cell_count"].as_u64(),
            Some(4)
        );
        assert_eq!(
            res.outputs["q_spatial"].metrics["cell_count"].as_u64(),
            Some(4)
        );
        assert!(
            res.outputs["q_puncta"].metrics["puncta_count"]
                .as_u64()
                .unwrap()
                >= 2
        );
        assert!(
            res.outputs["q_coloc"].metrics["pearson_r"]
                .as_f64()
                .unwrap()
                > 0.2
        );
        assert_eq!(
            res.outputs["q_blot"].metrics["lane_count"].as_u64(),
            Some(3)
        );
        assert!(
            res.outputs["q_colony"].metrics["total_colonies"]
                .as_u64()
                .unwrap()
                >= 2
        );
        assert!(
            res.outputs["q_wound"].metrics["final_pct_closure"]
                .as_f64()
                .unwrap()
                > 0.0
        );
        assert_eq!(res.outputs["q_custom"].metrics["gain"].as_f64(), Some(2.0));
    }

    #[test]
    fn test_hpc_exporters_structure_and_shell_injection_hardening() {
        let recipe = make_bg_thresh_watershed_recipe();
        let sha = &recipe.recipe_sha256;

        // 1. Slurm batch array script
        let slurm_cfg = SlurmExportConfig {
            job_name: "dapi_cohort".into(),
            partition: Some("cpu".into()),
            qos: Some("normal".into()),
            prefer: Some("v6".into()),
            cpus_per_task: 16,
            memory: "64G".into(),
            time_limit: "12:00:00".into(),
            shard_count: 12,
            max_concurrent_tasks: Some(4),
            manifest_path: "/data/my cohort/it's $(whoami); rm -rf / `id`.json".into(),
            recipe_path: "/data/recipes/dapi.json".into(),
            output_dir: "/scratch/out dir; touch /tmp/pwn".into(),
            log_dir: "slurm_logs".into(),
            ..SlurmExportConfig::default()
        };
        let slurm = export_slurm_array_script(&recipe, &slurm_cfg).unwrap();
        assert!(slurm.starts_with("#!/usr/bin/env bash\n"));
        assert!(slurm.contains("#SBATCH --job-name=dapi_cohort\n"));
        assert!(slurm.contains("#SBATCH --partition=cpu\n"));
        assert!(slurm.contains("#SBATCH --qos=normal\n"));
        assert!(slurm.contains("#SBATCH --prefer=v6\n"));
        assert!(slurm.contains("#SBATCH --array=0-11%4\n"));
        assert!(slurm.contains(&format!("export PIXELOGY_RECIPE_SHA256='{sha}'")));
        assert!(slurm.contains("--shard-index \"$SHARD_INDEX\""));
        assert!(slurm.contains("--shard-count \"$SHARD_COUNT\""));
        // Verify malicious payload is strictly POSIX single-quoted with escaped internal quote
        assert!(slurm
            .contains("MANIFEST_PATH='/data/my cohort/it'\\''s $(whoami); rm -rf / `id`.json'"));
        assert!(slurm.contains("OUT_DIR='/scratch/out dir; touch /tmp/pwn'"));

        // 2. Nextflow DSL2 (nf-core style) module
        let nf_cfg = NextflowExportConfig {
            shard_count: 8,
            extra_args: vec!["--stain".into(), "he; $(id) `uname`".into()],
            ..NextflowExportConfig::default()
        };
        let nf = export_nextflow_module(&recipe, &nf_cfg).unwrap();
        assert!(nf.contains("process PIXELOGY_QUANTDAG {"));
        assert!(nf.contains("tag \"$meta.id\""));
        assert!(nf.contains("path \"versions.yml\", emit: versions"));
        assert!(nf.contains(&format!("def expected_recipe_sha256 = '{sha}'")));
        assert!(nf.contains("--shard-index \"${shard_index}\""));
        assert!(nf.contains("--shard-count \"${shard_count}\""));
        // Verify `$` is escaped for Groovy AND wrapped in POSIX single quotes for bash!
        assert!(nf.contains("'he; \\$(id) `uname`'"));

        // 3. Snakemake rule
        let smk_cfg = SnakemakeExportConfig {
            shard_index: 2,
            shard_count: 8,
            extra_args: vec!["--flag=$(id); {evil}".into()],
            ..SnakemakeExportConfig::default()
        };
        let smk = export_snakemake_rule(&recipe, &smk_cfg).unwrap();
        assert!(smk.contains("rule pixelogy_quantdag:\n"));
        assert!(smk.contains(&format!("recipe_sha256 = \"{sha}\"")));
        assert!(smk.contains("--shard-index {params.shard_index}"));
        assert!(smk.contains("--shard-count {params.shard_count}"));
        assert!(smk.contains("--manifest {input.manifest:q}"));
        // Verify `{`/`}` doubled for Snakemake format-string safety + single-quoted for shell!
        assert!(smk.contains("'--flag=$(id); {{evil}}'"));

        // 4. Reject SBATCH directive newline injection, NUL bytes, and invalid identifiers
        let mut bad_slurm = slurm_cfg.clone();
        bad_slurm.job_name = "ok\n#SBATCH --partition=evil\nrm -rf /".into();
        assert!(matches!(
            export_slurm_array_script(&recipe, &bad_slurm),
            Err(EngineError::InvalidInput(_))
        ));

        let mut bad_slurm_nul = slurm_cfg.clone();
        bad_slurm_nul.manifest_path = "a\0b".into();
        assert!(matches!(
            export_slurm_array_script(&recipe, &bad_slurm_nul),
            Err(EngineError::InvalidInput(_))
        ));

        let mut bad_nf = nf_cfg.clone();
        bad_nf.process_name = "EVIL; rm -rf /".into();
        assert!(matches!(
            export_nextflow_module(&recipe, &bad_nf),
            Err(EngineError::InvalidInput(_))
        ));

        let mut bad_nf_container = nf_cfg.clone();
        bad_nf_container.container = "img:1'\nscript: 'evil".into();
        assert!(matches!(
            export_nextflow_module(&recipe, &bad_nf_container),
            Err(EngineError::InvalidInput(_))
        ));

        let mut bad_smk = smk_cfg.clone();
        bad_smk.rule_name = "bad rule:\n  run: import os".into();
        assert!(matches!(
            export_snakemake_rule(&recipe, &bad_smk),
            Err(EngineError::InvalidInput(_))
        ));

        // 5. Reject exporting a firewall-violating recipe
        let mut bad_recipe = recipe.clone();
        bad_recipe.extra_edges.push(PipelineEdge {
            from: "d_preview".into(),
            to: "q_nuc".into(),
        });
        bad_recipe.recipe_sha256.clear();
        assert!(matches!(
            export_slurm_array_script(&bad_recipe, &slurm_cfg),
            Err(EngineError::DagFirewallViolation(_))
        ));
        assert!(matches!(
            export_nextflow_module(&bad_recipe, &nf_cfg),
            Err(EngineError::DagFirewallViolation(_))
        ));
        assert!(matches!(
            export_snakemake_rule(&bad_recipe, &smk_cfg),
            Err(EngineError::DagFirewallViolation(_))
        ));
    }
}
