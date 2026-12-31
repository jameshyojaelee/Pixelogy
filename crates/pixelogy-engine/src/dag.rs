//! Compile-time and runtime type-enforced scientific integrity firewall separating
//! quantitative computation (`QuantDag`) from visualization (`DisplayDag`).
//!
//! By construction:
//! 1. `QuantInputRef` can ONLY refer to an immutable raw asset or another `QuantNode`.
//!    Connecting a `DisplayNode` output to a `QuantNode` input is unrepresentable in
//!    strongly typed Rust construction and rejected at runtime by `validate_pipeline`.
//! 2. Prohibited pixel-retouching / GenAI synthesis operations (Clone Stamp, Healing
//!    Brush, Patch, Content-Aware Fill, Eraser, Generative Fill) are structurally absent
//!    from the operator enums and rejected by `validate_pipeline`.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};

/// Strongly typed immutable raw asset identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct RawAssetId(pub String);

/// Strongly typed quantitative DAG node identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct QuantNodeId(pub String);

/// Strongly typed display DAG node identifier.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct DisplayNodeId(pub String);

/// Phantom-typed handle enforcing that quantitative functions only accept raw or quant tensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QuantTensorRef<T> {
    source_id: String,
    data: T,
}

/// Phantom-typed handle representing display-only sRGB/LUT output that cannot feed quant ops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DisplayBufferRef<T> {
    display_node_id: DisplayNodeId,
    data: T,
}

impl<T> QuantTensorRef<T> {
    pub fn from_raw(asset_id: &RawAssetId, data: T) -> Self {
        Self {
            source_id: asset_id.0.clone(),
            data,
        }
    }

    pub fn source_id(&self) -> &str {
        &self.source_id
    }

    pub fn data(&self) -> &T {
        &self.data
    }

    pub fn map_quant<U, F: FnOnce(T) -> U>(self, node_id: &QuantNodeId, f: F) -> QuantTensorRef<U> {
        QuantTensorRef {
            source_id: node_id.0.clone(),
            data: f(self.data),
        }
    }

    pub fn into_display<U, F: FnOnce(&T) -> U>(
        &self,
        display_node_id: DisplayNodeId,
        f: F,
    ) -> DisplayBufferRef<U> {
        DisplayBufferRef {
            display_node_id,
            data: f(&self.data),
        }
    }
}

impl<T> DisplayBufferRef<T> {
    pub fn display_node_id(&self) -> &DisplayNodeId {
        &self.display_node_id
    }

    pub fn data(&self) -> &T {
        &self.data
    }
}

/// Compile-time firewall: a `QuantNode` input may ONLY point to a raw asset or another `QuantNode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum QuantInputRef {
    RawAsset {
        asset_id: RawAssetId,
        channel: usize,
    },
    QuantOutput {
        node_id: QuantNodeId,
    },
}

/// A `DisplayNode` input may read from a raw asset, a `QuantNode` (read-only), or another `DisplayNode`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum DisplayInputRef {
    RawAsset {
        asset_id: RawAssetId,
        channel: usize,
    },
    QuantOutput {
        node_id: QuantNodeId,
    },
    DisplayOutput {
        node_id: DisplayNodeId,
    },
}

/// Whitelisted quantitative operators operating strictly in linear calibrated physical intensity space.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QuantOp {
    BackgroundRollingBall,
    BackgroundSlidingParaboloid,
    BackgroundLocalBorderMedian,
    BackgroundValleyToValley,
    FlatFieldProspective,
    SpectralUnmixNnls,
    PhaseRegistration,
    ThresholdAuto,
    WatershedNuclei,
    VoronoiCytoplasm,
    PunctaDetect,
    Colocalization,
    BlotQuantifyLanes,
    DotBlotQuantify,
    SpatialMetrics,
    ColonyAssay,
    SpheroidAssay,
    WoundAssay,
    Custom(String),
}

impl QuantOp {
    pub fn op_name(&self) -> &str {
        match self {
            Self::BackgroundRollingBall => "background.rolling_ball",
            Self::BackgroundSlidingParaboloid => "background.sliding_paraboloid",
            Self::BackgroundLocalBorderMedian => "background.local_border_median",
            Self::BackgroundValleyToValley => "background.valley_to_valley",
            Self::FlatFieldProspective => "illumination.flat_field_prospective",
            Self::SpectralUnmixNnls => "spectral.unmix_nnls",
            Self::PhaseRegistration => "registration.phase_cross_correlation",
            Self::ThresholdAuto => "segmentation.threshold_auto",
            Self::WatershedNuclei => "segmentation.watershed_nuclei",
            Self::VoronoiCytoplasm => "segmentation.voronoi_cytoplasm",
            Self::PunctaDetect => "microscopy.puncta_detect",
            Self::Colocalization => "microscopy.colocalization",
            Self::BlotQuantifyLanes => "blot.quantify_lanes",
            Self::DotBlotQuantify => "blot.quantify_dot_blot",
            Self::SpatialMetrics => "spatial.metrics",
            Self::ColonyAssay => "assay.colony",
            Self::SpheroidAssay => "assay.spheroid",
            Self::WoundAssay => "assay.scratch_wound",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// Non-destructive visualization operators (cannot feed back into `QuantDag`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DisplayOp {
    LinearWindowLut,
    InvertGrayscale,
    ColormapLut,
    GammaDisplay,
    BlotStripCrop,
    BlotLaneSplice,
    ScaleBarOverlay,
    InsetZoom,
    CvdSimulation,
    CompositeMerge,
    Custom(String),
}

impl DisplayOp {
    pub fn op_name(&self) -> &str {
        match self {
            Self::LinearWindowLut => "display.linear_window_lut",
            Self::InvertGrayscale => "display.invert_grayscale",
            Self::ColormapLut => "display.colormap_lut",
            Self::GammaDisplay => "display.gamma_display",
            Self::BlotStripCrop => "display.blot_strip_crop",
            Self::BlotLaneSplice => "display.blot_lane_splice",
            Self::ScaleBarOverlay => "display.scale_bar_overlay",
            Self::InsetZoom => "display.inset_zoom",
            Self::CvdSimulation => "display.cvd_simulation",
            Self::CompositeMerge => "display.composite_merge",
            Self::Custom(name) => name.as_str(),
        }
    }
}

/// Single node inside `QuantDag`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantNode {
    pub id: QuantNodeId,
    pub op: QuantOp,
    pub inputs: Vec<QuantInputRef>,
    #[serde(default)]
    pub params: serde_json::Value,
}

/// Shared contrast-lock group across conditions (enforces INT-003).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayChannelSetting {
    pub min: f64,
    pub max: f64,
    pub gamma: f64,
    pub invert: bool,
    pub lut: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayGroup {
    pub group_id: String,
    pub locked_contrast: bool,
    pub channel_settings: BTreeMap<usize, DisplayChannelSetting>,
}

/// Single node inside `DisplayDag`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DisplayNode {
    pub id: DisplayNodeId,
    pub op: DisplayOp,
    pub inputs: Vec<DisplayInputRef>,
    pub display_group: Option<String>,
    #[serde(default)]
    pub params: serde_json::Value,
}

/// Quantitative computation graph (strictly isolated from `DisplayDag`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct QuantDag {
    pub nodes: Vec<QuantNode>,
}

/// Visualization computation graph (read-only sink of raw assets & `QuantDag`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct DisplayDag {
    pub display_groups: Vec<DisplayGroup>,
    pub nodes: Vec<DisplayNode>,
}

/// Untyped edge `(from_node_id, to_node_id)` for validating deserialized JSON graphs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineEdge {
    pub from: String,
    pub to: String,
}

/// Validated topological execution plan returned by `validate_pipeline`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PipelineValidationReport {
    pub valid: bool,
    pub quant_execution_order: Vec<String>,
    pub display_execution_order: Vec<String>,
    pub raw_asset_count: usize,
    pub quant_node_count: usize,
    pub display_node_count: usize,
}

/// Prohibited pixel-retouching / generative-fill operation patterns banned by Nature, Cell,
/// Science, JBC, EMBO, eLife, and PLOS image-integrity policies.
pub const FORBIDDEN_RETOUCH_PATTERNS: &[&str] = &[
    "healing_brush",
    "spot_healing",
    "clone_stamp",
    "rubber_stamp",
    "pattern_stamp",
    "stamp_tool",
    "stamp_brush",
    "patch_tool",
    "content_aware_fill",
    "content_aware_move",
    "remove_tool",
    "eraser",
    "dodge_tool",
    "burn_tool",
    "dodge_burn",
    "burn_dodge",
    "dodge_brush",
    "burn_brush",
    "local_contrast_brush",
    "inpaint",
    "genai_fill",
    "generative_fill",
    "generative_ai",
    "pixel_retouch",
    "smudge",
    "blur_brush",
    "band_erase",
];

/// Split an operation identifier into lowercase alphanumeric tokens across punctuation/whitespace
/// separators AND camelCase / PascalCase boundaries so token-bounded rules catch `CloneStamp`
/// and `dodgeBurn` without falsely flagging `acquire.timestamp` or `mcmc.burnin`.
fn tokenize_op_name(op_name: &str) -> Vec<String> {
    let chars: Vec<char> = op_name.chars().collect();
    let mut tokens = Vec::new();
    let mut cur = String::new();
    for i in 0..chars.len() {
        let ch = chars[i];
        if !ch.is_ascii_alphanumeric() {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur));
            }
            continue;
        }
        if !cur.is_empty() && ch.is_ascii_uppercase() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() || next_lower {
                tokens.push(std::mem::take(&mut cur));
            }
        }
        cur.push(ch.to_ascii_lowercase());
    }
    if !cur.is_empty() {
        tokens.push(cur);
    }
    tokens
}

/// Returns `true` if `op_name` matches any prohibited pixel-retouching / GenAI synthesis op.
/// Multi-word retouching identifiers are matched after stripping non-alphanumeric separators so
/// obfuscated variants (`healing.brush`, `genai/fill`, `Photoshop::CloneStamp`) are caught, while
/// short ambiguous words (`stamp`, `burn`, `dodge`) are matched strictly at token boundaries so
/// legitimate scientific names like `acquire.timestamp` or `mcmc.burnin` are never falsely flagged.
pub fn is_forbidden_retouch_op(op_name: &str) -> bool {
    let stripped: String = op_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric())
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if FORBIDDEN_RETOUCH_PATTERNS.iter().any(|pat| {
        let pat_stripped: String = pat
            .chars()
            .filter(|c| c.is_ascii_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect();
        stripped.contains(&pat_stripped)
    }) {
        return true;
    }

    let tokens = tokenize_op_name(op_name);
    for (idx, tok) in tokens.iter().enumerate() {
        let prev = idx
            .checked_sub(1)
            .and_then(|p| tokens.get(p))
            .map(String::as_str);
        let next = tokens.get(idx + 1).map(String::as_str);
        match tok.as_str() {
            "stamp" if prev != Some("time") => return true,
            "burn" if next != Some("in") => return true,
            "dodge" => return true,
            _ => {}
        }
    }
    false
}

fn validate_non_empty_id(kind: &str, id: &str) -> EngineResult<()> {
    if id.trim().is_empty() {
        return Err(EngineError::DagFirewallViolation(format!(
            "{kind} must not be empty or whitespace"
        )));
    }
    Ok(())
}

fn validate_display_channel_setting(
    group_id: &str,
    channel: usize,
    setting: &DisplayChannelSetting,
) -> EngineResult<()> {
    if !setting.min.is_finite() || !setting.max.is_finite() || setting.min >= setting.max {
        return Err(EngineError::DagFirewallViolation(format!(
            "display group '{group_id}' channel {channel} has invalid contrast window [min={}, max={}] (require finite min < max)",
            setting.min, setting.max
        )));
    }
    if !setting.gamma.is_finite() || setting.gamma <= 0.0 {
        return Err(EngineError::DagFirewallViolation(format!(
            "display group '{group_id}' channel {channel} has invalid gamma {} (require finite gamma > 0)",
            setting.gamma
        )));
    }
    Ok(())
}

fn validate_display_node_params(node: &DisplayNode) -> EngineResult<()> {
    let Some(obj) = node.params.as_object() else {
        return Ok(());
    };
    let min_opt = obj.get("min");
    let max_opt = obj.get("max");
    if min_opt.is_some() || max_opt.is_some() {
        let min_v = min_opt.and_then(|v| v.as_f64());
        let max_v = max_opt.and_then(|v| v.as_f64());
        if let Some(min_val) = min_opt {
            if min_v.is_none_or(|x| !x.is_finite()) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "display node '{}' has non-finite or non-numeric min parameter {min_val}",
                    node.id.0
                )));
            }
        }
        if let Some(max_val) = max_opt {
            if max_v.is_none_or(|x| !x.is_finite()) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "display node '{}' has non-finite or non-numeric max parameter {max_val}",
                    node.id.0
                )));
            }
        }
        if let (Some(lo), Some(hi)) = (min_v, max_v) {
            if lo >= hi {
                return Err(EngineError::DagFirewallViolation(format!(
                    "display node '{}' has invalid contrast range [min={lo}, max={hi}] (require min < max)",
                    node.id.0
                )));
            }
        }
    }
    if let Some(gamma_val) = obj.get("gamma") {
        let Some(g) = gamma_val.as_f64() else {
            return Err(EngineError::DagFirewallViolation(format!(
                "display node '{}' has non-numeric gamma parameter {gamma_val}",
                node.id.0
            )));
        };
        if !g.is_finite() || g <= 0.0 {
            return Err(EngineError::DagFirewallViolation(format!(
                "display node '{}' has invalid gamma {g} (require finite gamma > 0)",
                node.id.0
            )));
        }
    }
    Ok(())
}

/// Validate both `QuantDag` and `DisplayDag` (plus any external untyped edges from deserialized
/// workspaces) against the scientific integrity firewall:
/// - Rejects any `DisplayNode -> QuantNode` edge
/// - Rejects any forbidden pixel-retouch / GenAI op
/// - Rejects empty/whitespace IDs and duplicate or colliding IDs across raw/quant/display namespaces
/// - Rejects duplicate `DisplayGroup` ids and invalid contrast (`min >= max`) or `gamma <= 0`
/// - Rejects missing references and cycles
///
/// Execution orders are canonical: they depend only on node ids and edges, never on the order
/// in which nodes or edges were declared.
pub fn validate_pipeline(
    raw_asset_ids: &[RawAssetId],
    quant_dag: &QuantDag,
    display_dag: &DisplayDag,
    extra_edges: &[PipelineEdge],
) -> EngineResult<PipelineValidationReport> {
    let mut raw_set: BTreeSet<&str> = BTreeSet::new();
    for r in raw_asset_ids {
        validate_non_empty_id("raw asset id", &r.0)?;
        if !raw_set.insert(r.0.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "duplicate raw asset id '{}'",
                r.0
            )));
        }
    }

    let mut quant_set: BTreeSet<&str> = BTreeSet::new();
    for q in &quant_dag.nodes {
        validate_non_empty_id("quant node id", &q.id.0)?;
        if let QuantOp::Custom(ref name) = q.op {
            validate_non_empty_id("quant custom op name", name)?;
        }
        if is_forbidden_retouch_op(q.op.op_name()) {
            return Err(EngineError::ForbiddenOperation(format!(
                "quant node '{}' uses prohibited operation '{}'",
                q.id.0,
                q.op.op_name()
            )));
        }
        if let QuantOp::Custom(ref name) = q.op {
            let norm: String = name
                .chars()
                .filter(|c| c.is_ascii_alphanumeric())
                .map(|c| c.to_ascii_lowercase())
                .collect();
            const DISPLAY_OP_STEMS: &[&str] = &[
                "linearwindowlut",
                "gammadisplay",
                "colormaplut",
                "invertgrayscale",
                "blotstripcrop",
                "blotlanesplice",
                "cvdsimulation",
            ];
            if norm.contains("display") || DISPLAY_OP_STEMS.iter().any(|stem| norm.contains(stem)) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "quant node '{}' cannot execute display-namespace custom op '{}'",
                    q.id.0, name
                )));
            }
        }
        if raw_set.contains(q.id.0.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "quant node id '{}' collides with raw asset id",
                q.id.0
            )));
        }
        if !quant_set.insert(q.id.0.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "duplicate quant node id '{}'",
                q.id.0
            )));
        }
    }

    let mut display_set: BTreeSet<&str> = BTreeSet::new();
    let mut group_set: BTreeSet<&str> = BTreeSet::new();
    for g in &display_dag.display_groups {
        validate_non_empty_id("display group id", &g.group_id)?;
        if !group_set.insert(g.group_id.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "duplicate display group id '{}'",
                g.group_id
            )));
        }
        for (&ch, setting) in &g.channel_settings {
            validate_display_channel_setting(&g.group_id, ch, setting)?;
        }
    }

    for d in &display_dag.nodes {
        validate_non_empty_id("display node id", &d.id.0)?;
        if let DisplayOp::Custom(ref name) = d.op {
            validate_non_empty_id("display custom op name", name)?;
        }
        if is_forbidden_retouch_op(d.op.op_name()) {
            return Err(EngineError::ForbiddenOperation(format!(
                "display node '{}' uses prohibited operation '{}'",
                d.id.0,
                d.op.op_name()
            )));
        }
        if raw_set.contains(d.id.0.as_str()) || quant_set.contains(d.id.0.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "display node id '{}' collides with raw/quant node id",
                d.id.0
            )));
        }
        if !display_set.insert(d.id.0.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "duplicate display node id '{}'",
                d.id.0
            )));
        }
        if let Some(ref gid) = d.display_group {
            validate_non_empty_id("display_group reference", gid)?;
            if !group_set.contains(gid.as_str()) {
                return Err(EngineError::DagFirewallViolation(format!(
                    "display node '{}' references unknown display_group '{}'",
                    d.id.0, gid
                )));
            }
        }
        validate_display_node_params(d)?;
    }

    // Check untyped extra edges for Display -> Quant firewall breaches
    for edge in extra_edges {
        validate_non_empty_id("edge source", &edge.from)?;
        validate_non_empty_id("edge target", &edge.to)?;
        if display_set.contains(edge.from.as_str()) && quant_set.contains(edge.to.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "Display->Quant firewall violation: display node '{}' cannot feed quant node '{}'",
                edge.from, edge.to
            )));
        }
        if !raw_set.contains(edge.from.as_str())
            && !quant_set.contains(edge.from.as_str())
            && !display_set.contains(edge.from.as_str())
        {
            return Err(EngineError::DagFirewallViolation(format!(
                "edge source '{}' does not exist",
                edge.from
            )));
        }
        if !quant_set.contains(edge.to.as_str()) && !display_set.contains(edge.to.as_str()) {
            return Err(EngineError::DagFirewallViolation(format!(
                "edge target '{}' is not a valid quant or display node",
                edge.to
            )));
        }
    }

    // Validate quant node inputs and run Kahn's topological sort
    let mut q_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut q_indeg: BTreeMap<&str, usize> = BTreeMap::new();
    for q in &quant_dag.nodes {
        q_adj.insert(q.id.0.as_str(), Vec::new());
        q_indeg.insert(q.id.0.as_str(), 0);
    }
    for q in &quant_dag.nodes {
        for inp in &q.inputs {
            match inp {
                QuantInputRef::RawAsset { asset_id, .. } => {
                    if !raw_set.contains(asset_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "quant node '{}' references unknown raw asset '{}'",
                            q.id.0, asset_id.0
                        )));
                    }
                }
                QuantInputRef::QuantOutput { node_id } => {
                    if display_set.contains(node_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "Display->Quant firewall violation: '{}' cannot feed '{}'",
                            node_id.0, q.id.0
                        )));
                    }
                    if !quant_set.contains(node_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "quant node '{}' references unknown quant node '{}'",
                            q.id.0, node_id.0
                        )));
                    }
                    q_adj
                        .get_mut(node_id.0.as_str())
                        .expect("exists")
                        .push(q.id.0.as_str());
                    *q_indeg.get_mut(q.id.0.as_str()).expect("exists") += 1;
                }
            }
        }
    }
    for edge in extra_edges {
        if quant_set.contains(edge.from.as_str()) && quant_set.contains(edge.to.as_str()) {
            q_adj
                .get_mut(edge.from.as_str())
                .expect("exists")
                .push(edge.to.as_str());
            *q_indeg.get_mut(edge.to.as_str()).expect("exists") += 1;
        }
    }
    let quant_order = topo_sort(&q_adj, &q_indeg, "quant_dag")?;

    // Validate display node inputs and run Kahn's topological sort
    let mut d_adj: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut d_indeg: BTreeMap<&str, usize> = BTreeMap::new();
    for d in &display_dag.nodes {
        d_adj.insert(d.id.0.as_str(), Vec::new());
        d_indeg.insert(d.id.0.as_str(), 0);
    }
    for d in &display_dag.nodes {
        for inp in &d.inputs {
            match inp {
                DisplayInputRef::RawAsset { asset_id, .. } => {
                    if !raw_set.contains(asset_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "display node '{}' references unknown raw asset '{}'",
                            d.id.0, asset_id.0
                        )));
                    }
                }
                DisplayInputRef::QuantOutput { node_id } => {
                    if !quant_set.contains(node_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "display node '{}' references unknown quant node '{}'",
                            d.id.0, node_id.0
                        )));
                    }
                }
                DisplayInputRef::DisplayOutput { node_id } => {
                    if !display_set.contains(node_id.0.as_str()) {
                        return Err(EngineError::DagFirewallViolation(format!(
                            "display node '{}' references unknown display node '{}'",
                            d.id.0, node_id.0
                        )));
                    }
                    d_adj
                        .get_mut(node_id.0.as_str())
                        .expect("exists")
                        .push(d.id.0.as_str());
                    *d_indeg.get_mut(d.id.0.as_str()).expect("exists") += 1;
                }
            }
        }
    }
    for edge in extra_edges {
        if display_set.contains(edge.from.as_str()) && display_set.contains(edge.to.as_str()) {
            d_adj
                .get_mut(edge.from.as_str())
                .expect("exists")
                .push(edge.to.as_str());
            *d_indeg.get_mut(edge.to.as_str()).expect("exists") += 1;
        }
    }
    let display_order = topo_sort(&d_adj, &d_indeg, "display_dag")?;

    Ok(PipelineValidationReport {
        valid: true,
        quant_execution_order: quant_order,
        display_execution_order: display_order,
        raw_asset_count: raw_asset_ids.len(),
        quant_node_count: quant_dag.nodes.len(),
        display_node_count: display_dag.nodes.len(),
    })
}

/// Kahn's algorithm with an id-sorted ready set, so equivalent graphs share one execution order.
fn topo_sort(
    adj: &BTreeMap<&str, Vec<&str>>,
    indeg_init: &BTreeMap<&str, usize>,
    dag_name: &str,
) -> EngineResult<Vec<String>> {
    let mut indeg = indeg_init.clone();
    let mut ready: BTreeSet<&str> = indeg
        .iter()
        .filter(|(_, &deg)| deg == 0)
        .map(|(&id, _)| id)
        .collect();
    let mut order = Vec::with_capacity(indeg.len());

    while let Some(u) = ready.pop_first() {
        order.push(u.to_string());
        if let Some(neighbors) = adj.get(u) {
            for &v in neighbors {
                let d = indeg.get_mut(v).expect("exists");
                *d -= 1;
                if *d == 0 {
                    ready.insert(v);
                }
            }
        }
    }

    if order.len() != indeg.len() {
        return Err(EngineError::DagFirewallViolation(format!(
            "cycle detected in {dag_name}"
        )));
    }
    Ok(order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_valid_firewalled_pipeline() {
        let raw = vec![RawAssetId("raw_blot_01".into())];
        let qdag = QuantDag {
            nodes: vec![
                QuantNode {
                    id: QuantNodeId("q_bg".into()),
                    op: QuantOp::BackgroundSlidingParaboloid,
                    inputs: vec![QuantInputRef::RawAsset {
                        asset_id: RawAssetId("raw_blot_01".into()),
                        channel: 0,
                    }],
                    params: serde_json::json!({ "radius_px": 50 }),
                },
                QuantNode {
                    id: QuantNodeId("q_lanes".into()),
                    op: QuantOp::BlotQuantifyLanes,
                    inputs: vec![QuantInputRef::QuantOutput {
                        node_id: QuantNodeId("q_bg".into()),
                    }],
                    params: serde_json::json!({}),
                },
            ],
        };
        let ddag = DisplayDag {
            display_groups: vec![],
            nodes: vec![DisplayNode {
                id: DisplayNodeId("d_lut".into()),
                op: DisplayOp::LinearWindowLut,
                inputs: vec![DisplayInputRef::RawAsset {
                    asset_id: RawAssetId("raw_blot_01".into()),
                    channel: 0,
                }],
                display_group: None,
                params: serde_json::json!({ "min": 100, "max": 50000 }),
            }],
        };

        let rep = validate_pipeline(&raw, &qdag, &ddag, &[]).unwrap();
        assert!(rep.valid);
        assert_eq!(rep.quant_execution_order, vec!["q_bg", "q_lanes"]);
        assert_eq!(rep.display_execution_order, vec!["d_lut"]);

        // Adding a Display -> Quant edge MUST be rejected!
        let err = validate_pipeline(
            &raw,
            &qdag,
            &ddag,
            &[PipelineEdge {
                from: "d_lut".into(),
                to: "q_lanes".into(),
            }],
        )
        .unwrap_err();
        assert!(matches!(err, EngineError::DagFirewallViolation(_)));
    }

    #[test]
    fn test_forbidden_retouch_op_rejected() {
        let raw = vec![RawAssetId("raw_01".into())];
        let qdag = QuantDag::default();
        let ddag = DisplayDag {
            display_groups: vec![],
            nodes: vec![DisplayNode {
                id: DisplayNodeId("d_bad".into()),
                op: DisplayOp::Custom("photoshop.clone_stamp".into()),
                inputs: vec![DisplayInputRef::RawAsset {
                    asset_id: RawAssetId("raw_01".into()),
                    channel: 0,
                }],
                display_group: None,
                params: serde_json::json!({}),
            }],
        };
        let err = validate_pipeline(&raw, &qdag, &ddag, &[]).unwrap_err();
        assert!(matches!(err, EngineError::ForbiddenOperation(_)));
    }

    fn quant_node(id: &str, parents: &[&str]) -> QuantNode {
        QuantNode {
            id: QuantNodeId(id.into()),
            op: QuantOp::ThresholdAuto,
            inputs: parents
                .iter()
                .map(|p| QuantInputRef::QuantOutput {
                    node_id: QuantNodeId((*p).into()),
                })
                .collect(),
            params: serde_json::Value::Null,
        }
    }

    fn display_node(id: &str, parents: &[&str]) -> DisplayNode {
        DisplayNode {
            id: DisplayNodeId(id.into()),
            op: DisplayOp::LinearWindowLut,
            inputs: parents
                .iter()
                .map(|p| DisplayInputRef::DisplayOutput {
                    node_id: DisplayNodeId((*p).into()),
                })
                .collect(),
            display_group: None,
            params: serde_json::Value::Null,
        }
    }

    #[test]
    fn test_dag_execution_order_is_independent_of_declaration_order() {
        // `root` unlocks `z` and `b`; `a` hangs off `z`. A FIFO queue leaks declaration order.
        let quant = [
            quant_node("root", &[]),
            quant_node("z", &["root"]),
            quant_node("b", &["root"]),
            quant_node("a", &["z"]),
            quant_node("sink", &["a", "b"]),
        ];
        let display = [
            display_node("d_root", &[]),
            display_node("d_z", &["d_root"]),
            display_node("d_b", &["d_root"]),
        ];
        let edges = [
            PipelineEdge {
                from: "root".into(),
                to: "sink".into(),
            },
            PipelineEdge {
                from: "d_root".into(),
                to: "d_z".into(),
            },
        ];
        for rotation in 0..quant.len() {
            for reversed in [false, true] {
                let mut qnodes = quant.to_vec();
                let mut dnodes = display.to_vec();
                let mut extra = edges.to_vec();
                qnodes.rotate_left(rotation);
                dnodes.rotate_left(rotation % display.len());
                if reversed {
                    qnodes.reverse();
                    dnodes.reverse();
                    extra.reverse();
                }
                let rep = validate_pipeline(
                    &[],
                    &QuantDag { nodes: qnodes },
                    &DisplayDag {
                        display_groups: vec![],
                        nodes: dnodes,
                    },
                    &extra,
                )
                .unwrap();
                assert_eq!(
                    rep.quant_execution_order,
                    vec!["root", "b", "z", "a", "sink"]
                );
                assert_eq!(rep.display_execution_order, vec!["d_root", "d_b", "d_z"]);
            }
        }
    }

    #[test]
    fn test_dag_rejects_duplicate_display_group_ids() {
        let group = |id: &str, locked: bool| DisplayGroup {
            group_id: id.into(),
            locked_contrast: locked,
            channel_settings: BTreeMap::new(),
        };
        let with_groups = |display_groups: Vec<DisplayGroup>| DisplayDag {
            display_groups,
            nodes: vec![],
        };
        let quant = QuantDag::default();
        let ok = with_groups(vec![group("g1", true), group("g2", false)]);
        assert!(validate_pipeline(&[], &quant, &ok, &[]).is_ok());

        let dup = with_groups(vec![group("g1", true), group("g1", false)]);
        let err = validate_pipeline(&[], &quant, &dup, &[]).unwrap_err();
        assert!(
            matches!(&err, EngineError::DagFirewallViolation(m) if m.contains("duplicate display group id 'g1'")),
            "{err}"
        );
    }
}
