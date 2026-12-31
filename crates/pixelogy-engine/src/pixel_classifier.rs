//! Pure-Rust, zero-unsafe, `ChaCha8Rng` + `libm`-deterministic **Interactive Brush-to-Train
//! Random Forest Pixel Classifier** (Ilastik / Trainable Weka / QuPath pixel classifier parity).
//!
//! Compiles identically for native desktop/HPC and `wasm32-unknown-unknown` with 0-bit drift:
//! - Multi-scale 1..C channel feature extractor: raw normalized intensity, 3×3 Sobel gradient
//!   magnitude, separable Gaussian blur, scale-normalized Gaussian gradient magnitude,
//!   Laplacian of Gaussian (LoG), 2D Hessian eigenvalues (`lambda1`, `lambda2`, `trace`,
//!   `determinant`), and Gaussian-weighted local standard deviation across configurable `sigmas`.
//! - Sparse brush training from class-labeled mask planes (`0` = unlabeled, `1..=255` = class)
//!   or explicit `(x, y, class_id)` samples, with optional inverse-frequency class balancing.
//! - Deterministic CART Gini-impurity Random Forest (`ChaCha8Rng` bootstrap bagging +
//!   `sqrt(F)` feature subsampling) with true Out-of-Bag (OOB) accuracy, per-class confusion
//!   matrix, precision/recall/F1, and normalized Gini feature importances.
//! - Full `serde` serialization/deserialization (`TrainedPixelClassifier`) for `.pixelogy.json`
//!   recipe persistence with bit-identical cross-platform inference.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_ceil, det_exp, det_floor, det_hypot, det_sqrt, deterministic_rng, next_u64_below,
    percentile_f64, NeumaierSum,
};

const SCHEMA_VERSION: u32 = 1;
const MAX_SIGMA: f64 = 64.0;
const MAX_TREES: usize = 2048;
const MAX_DEPTH_LIMIT: usize = 32;
const HIST_MAX_BINS: usize = 256;
const EXACT_SPLIT_THRESHOLD: usize = 128;
const FEATURE_CLAMP_LIMIT: f64 = 1.0e18;
const STREAM_TILE_DIM: usize = 256;
const SINGLE_PASS_STACK_LIMIT_BYTES: usize = 64 * 1024 * 1024;

/// Default peak-memory budget for multi-scale feature extraction (`extract_features*`).
#[cfg(target_arch = "wasm32")]
pub const MAX_FEATURE_STACK_BYTES: usize = 512 * 1024 * 1024;
/// Default peak-memory budget for multi-scale feature extraction (`extract_features*`).
#[cfg(not(target_arch = "wasm32"))]
pub const MAX_FEATURE_STACK_BYTES: usize = 1024 * 1024 * 1024;

// ---------------------------------------------------------------------------
// Configuration & Descriptor Types
// ---------------------------------------------------------------------------

/// Multi-scale pixel feature family extracted per image channel.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FeatureKind {
    RawIntensity,
    SobelGradientMagnitude,
    GaussianBlur,
    GaussianGradientMagnitude,
    LaplacianOfGaussian,
    HessianLambda1,
    HessianLambda2,
    HessianTrace,
    HessianDeterminant,
    LocalStdDev,
}

/// Metadata identifying one column in the extracted multi-scale feature stack.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureDescriptor {
    pub channel: usize,
    pub sigma: Option<f64>,
    pub kind: FeatureKind,
    pub name: String,
}

/// Multi-scale feature bank configuration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FeatureConfig {
    /// Gaussian scales in pixels (default `[1.0, 2.0, 4.0]`).
    #[serde(default = "default_sigmas")]
    pub sigmas: Vec<f64>,
    #[serde(default = "default_true")]
    pub include_raw: bool,
    #[serde(default = "default_true")]
    pub include_sobel: bool,
    #[serde(default = "default_true")]
    pub include_gaussian: bool,
    #[serde(default = "default_true")]
    pub include_gradient: bool,
    #[serde(default = "default_true")]
    pub include_log: bool,
    #[serde(default = "default_true")]
    pub include_hessian: bool,
    #[serde(default = "default_true")]
    pub include_local_std: bool,
}

fn default_sigmas() -> Vec<f64> {
    vec![1.0, 2.0, 4.0]
}

fn default_true() -> bool {
    true
}

impl Default for FeatureConfig {
    fn default() -> Self {
        Self {
            sigmas: default_sigmas(),
            include_raw: true,
            include_sobel: true,
            include_gaussian: true,
            include_gradient: true,
            include_log: true,
            include_hessian: true,
            include_local_std: true,
        }
    }
}

/// Per-channel Z-score normalization parameters computed on the training image and
/// stored inside `TrainedPixelClassifier` for consistent inference across images.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelNormalization {
    pub mean: f64,
    pub std_dev: f64,
    pub inv_scale: f64,
    /// Optional robust 99th-percentile white-point recorded on 3-channel brightfield tiles
    /// to enable exposure- and bit-depth-invariant inference across brightfield tiles.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub white_point_p99: Option<f64>,
}

/// Explicit labeled pixel sample `(x, y, class_id)` for sparse brush training.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BrushSample {
    pub x: usize,
    pub y: usize,
    /// User class ID (`1..=255`; `0` is reserved for unlabeled pixels).
    pub class_id: u8,
}

/// Sample weighting strategy for imbalanced brush strokes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClassWeightMode {
    /// Equal weight (`1.0`) for every labeled pixel.
    Uniform,
    /// Inverse class-frequency weighting `N / (K * N_c)` so thin foreground strokes
    /// carry equal total weight to broad background strokes.
    Balanced,
}

/// Random Forest pixel classifier training hyperparameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PixelClassifierParams {
    #[serde(default)]
    pub features: FeatureConfig,
    /// Number of decision trees in the forest (default `50`).
    #[serde(default = "default_num_trees")]
    pub num_trees: usize,
    /// Maximum depth per decision tree (default `12`).
    #[serde(default = "default_max_depth")]
    pub max_depth: usize,
    /// Minimum bootstrap-weighted sample count in each leaf (default `1`).
    #[serde(default = "default_min_samples_leaf")]
    pub min_samples_leaf: usize,
    /// Candidate features evaluated per split (`None` => `max(1, floor(sqrt(F)))`).
    #[serde(default)]
    pub max_features: Option<usize>,
    /// Class weighting mode (default `ClassWeightMode::Balanced`).
    #[serde(default = "default_class_weight")]
    pub class_weight: ClassWeightMode,
    /// Deterministic `ChaCha8Rng` seed (default `42`).
    #[serde(default = "default_seed")]
    pub seed: u64,
}

fn default_num_trees() -> usize {
    50
}

fn default_max_depth() -> usize {
    12
}

fn default_min_samples_leaf() -> usize {
    1
}

fn default_class_weight() -> ClassWeightMode {
    ClassWeightMode::Balanced
}

fn default_seed() -> u64 {
    42
}

impl Default for PixelClassifierParams {
    fn default() -> Self {
        Self {
            features: FeatureConfig::default(),
            num_trees: default_num_trees(),
            max_depth: default_max_depth(),
            min_samples_leaf: default_min_samples_leaf(),
            max_features: None,
            class_weight: default_class_weight(),
            seed: default_seed(),
        }
    }
}

/// Extracted multi-scale feature stack in feature-major planar layout.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureStack {
    pub width: usize,
    pub height: usize,
    pub num_channels: usize,
    pub descriptors: Vec<FeatureDescriptor>,
    /// Feature-major planes: `planes[feature_idx][y * width + x]`.
    pub planes: Vec<Vec<f32>>,
    pub channel_norms: Vec<ChannelNormalization>,
}

impl FeatureStack {
    /// Number of extracted features per pixel.
    pub fn num_features(&self) -> usize {
        self.descriptors.len()
    }
}

// ---------------------------------------------------------------------------
// Model, Diagnostics & Prediction Types
// ---------------------------------------------------------------------------

/// Node in a flat-arena CART decision tree (`left > idx` and `right > idx` always holds).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TreeNode {
    Split {
        feature_index: usize,
        threshold: f32,
        left: usize,
        right: usize,
    },
    Leaf {
        /// Normalized class probability distribution in `class_ids` order (sums to `1.0`).
        probabilities: Vec<f32>,
    },
}

/// Single deterministic CART decision tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionTree {
    pub nodes: Vec<TreeNode>,
}

/// Serializable Random Forest pixel classifier for `.pixelogy.json` recipes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainedPixelClassifier {
    pub schema_version: u32,
    pub num_channels: usize,
    pub class_ids: Vec<u8>,
    pub feature_config: FeatureConfig,
    pub feature_descriptors: Vec<FeatureDescriptor>,
    pub channel_norms: Vec<ChannelNormalization>,
    pub num_trees: usize,
    pub max_depth: usize,
    pub min_samples_leaf: usize,
    pub max_features_used: usize,
    pub class_weight: ClassWeightMode,
    pub seed: u64,
    pub trees: Vec<DecisionTree>,
}

impl TrainedPixelClassifier {
    /// Number of classes predicted by this model.
    pub fn num_classes(&self) -> usize {
        self.class_ids.len()
    }

    /// Number of multi-scale features expected per pixel.
    pub fn num_features(&self) -> usize {
        self.feature_descriptors.len()
    }

    /// Validate model structural invariants (called automatically on deserialization & prediction).
    pub fn validate(&self) -> EngineResult<()> {
        if self.schema_version != SCHEMA_VERSION {
            return Err(EngineError::InvalidInput(format!(
                "unsupported pixel classifier schema_version {} (expected {SCHEMA_VERSION})",
                self.schema_version
            )));
        }
        if self.num_channels == 0 {
            return Err(EngineError::InvalidInput(
                "model num_channels must be >= 1".into(),
            ));
        }
        if self.channel_norms.len() != self.num_channels {
            return Err(EngineError::DimensionMismatch {
                expected: self.num_channels.to_string(),
                actual: self.channel_norms.len().to_string(),
            });
        }
        for norm in &self.channel_norms {
            if !norm.mean.is_finite()
                || !norm.std_dev.is_finite()
                || norm.std_dev < 0.0
                || !norm.inv_scale.is_finite()
                || norm.inv_scale <= 0.0
            {
                return Err(EngineError::InvalidInput(
                    "model contains non-finite or invalid channel normalization".into(),
                ));
            }
            if let Some(wp) = norm.white_point_p99 {
                if !wp.is_finite() || wp <= 0.0 {
                    return Err(EngineError::InvalidInput(
                        "model contains non-finite or non-positive brightfield white_point_p99"
                            .into(),
                    ));
                }
            }
        }
        let expected_descs = describe_features(self.num_channels, &self.feature_config)?;
        if self.feature_descriptors.len() != expected_descs.len() {
            return Err(EngineError::DimensionMismatch {
                expected: expected_descs.len().to_string(),
                actual: self.feature_descriptors.len().to_string(),
            });
        }
        for (idx, (actual, expected)) in self
            .feature_descriptors
            .iter()
            .zip(expected_descs.iter())
            .enumerate()
        {
            if actual.channel != expected.channel
                || actual.kind != expected.kind
                || actual.sigma != expected.sigma
            {
                return Err(EngineError::InvalidInput(format!(
                    "feature_descriptors[{idx}] does not match feature_config (expected {:?}, got {:?})",
                    expected.name, actual.name
                )));
            }
        }
        let num_features = self.feature_descriptors.len();
        if self.class_ids.len() < 2 {
            return Err(EngineError::InvalidInput(
                "model must define at least 2 classes".into(),
            ));
        }
        let mut seen = [false; 256];
        for &cid in &self.class_ids {
            if cid == 0 {
                return Err(EngineError::InvalidInput(
                    "class_id 0 is reserved for unlabeled pixels".into(),
                ));
            }
            if seen[usize::from(cid)] {
                return Err(EngineError::InvalidInput(format!(
                    "duplicate class_id {cid} in model"
                )));
            }
            seen[usize::from(cid)] = true;
        }
        if self.trees.is_empty() || self.trees.len() > MAX_TREES {
            return Err(EngineError::InvalidInput(format!(
                "model tree count must be in 1..={MAX_TREES}, got {}",
                self.trees.len()
            )));
        }
        if self.num_trees != self.trees.len() {
            return Err(EngineError::InvalidInput(format!(
                "model num_trees ({}) does not match trees.len() ({})",
                self.num_trees,
                self.trees.len()
            )));
        }
        if self.max_depth > MAX_DEPTH_LIMIT {
            return Err(EngineError::InvalidInput(format!(
                "model max_depth ({}) exceeds limit {MAX_DEPTH_LIMIT}",
                self.max_depth
            )));
        }
        if self.min_samples_leaf == 0 {
            return Err(EngineError::InvalidInput(
                "model min_samples_leaf must be >= 1".into(),
            ));
        }
        if self.max_features_used == 0 || self.max_features_used > num_features {
            return Err(EngineError::InvalidInput(format!(
                "model max_features_used ({}) must be in 1..={num_features}",
                self.max_features_used
            )));
        }
        let num_classes = self.class_ids.len();
        for (t_idx, tree) in self.trees.iter().enumerate() {
            if tree.nodes.is_empty() {
                return Err(EngineError::InvalidInput(format!(
                    "tree {t_idx} contains zero nodes"
                )));
            }
            let n_nodes = tree.nodes.len();
            let mut max_node_depth = vec![0usize; n_nodes];
            for (n_idx, node) in tree.nodes.iter().enumerate() {
                let d_cur = max_node_depth[n_idx];
                if d_cur > MAX_DEPTH_LIMIT {
                    return Err(EngineError::InvalidInput(format!(
                        "tree {t_idx} node {n_idx}: depth {d_cur} exceeds MAX_DEPTH_LIMIT ({MAX_DEPTH_LIMIT})"
                    )));
                }
                match node {
                    TreeNode::Split {
                        feature_index,
                        threshold,
                        left,
                        right,
                    } => {
                        if *feature_index >= num_features {
                            return Err(EngineError::InvalidInput(format!(
                                "tree {t_idx} node {n_idx}: feature_index {feature_index} >= {num_features}"
                            )));
                        }
                        if !threshold.is_finite() {
                            return Err(EngineError::InvalidInput(format!(
                                "tree {t_idx} node {n_idx}: non-finite threshold"
                            )));
                        }
                        if *left <= n_idx
                            || *left >= n_nodes
                            || *right <= n_idx
                            || *right >= n_nodes
                            || *left == *right
                        {
                            return Err(EngineError::InvalidInput(format!(
                                "tree {t_idx} node {n_idx}: invalid child index (left={left}, right={right}, len={n_nodes})"
                            )));
                        }
                        max_node_depth[*left] = max_node_depth[*left].max(d_cur + 1);
                        max_node_depth[*right] = max_node_depth[*right].max(d_cur + 1);
                    }
                    TreeNode::Leaf { probabilities } => {
                        if probabilities.len() != num_classes {
                            return Err(EngineError::DimensionMismatch {
                                expected: num_classes.to_string(),
                                actual: probabilities.len().to_string(),
                            });
                        }
                        let mut psum = 0.0_f64;
                        for &p in probabilities {
                            if !p.is_finite() || p < 0.0 || p > 1.0 + 1e-5 {
                                return Err(EngineError::InvalidInput(format!(
                                    "tree {t_idx} node {n_idx}: invalid leaf probability {p}"
                                )));
                            }
                            psum += f64::from(p);
                        }
                        if psum <= 0.0 || (psum - 1.0).abs() > 1e-3 {
                            return Err(EngineError::InvalidInput(format!(
                                "tree {t_idx} node {n_idx}: leaf probabilities sum to {psum} (expected ~1.0)"
                            )));
                        }
                    }
                }
            }
        }
        Ok(())
    }

    /// Serialize the trained classifier to canonical JSON for `.pixelogy.json` persistence.
    pub fn to_json(&self) -> EngineResult<String> {
        self.validate()?;
        serde_json::to_string(self).map_err(|e| EngineError::InvalidInput(e.to_string()))
    }

    /// Deserialize and validate a trained classifier from JSON.
    pub fn from_json(json: &str) -> EngineResult<Self> {
        let model: Self =
            serde_json::from_str(json).map_err(|e| EngineError::InvalidInput(e.to_string()))?;
        model.validate()?;
        Ok(model)
    }

    /// Predict class labels and per-class probability maps on a 1..C channel 2D image.
    pub fn predict(
        &self,
        channels: &[&[f64]],
        width: usize,
        height: usize,
    ) -> EngineResult<PredictionResult> {
        predict_pixel_classifier(self, channels, width, height)
    }
}

/// Per-class Out-of-Bag validation statistics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassDiagnostics {
    pub class_id: u8,
    pub train_sample_count: usize,
    pub oob_sample_count: usize,
    pub oob_precision: f64,
    pub oob_recall: f64,
    pub oob_f1: f64,
}

/// Training & Out-of-Bag (OOB) validation diagnostics.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClassifierDiagnostics {
    pub total_train_samples: usize,
    pub oob_evaluated_samples: usize,
    pub oob_accuracy: f64,
    pub class_ids: Vec<u8>,
    /// `K × K` OOB confusion matrix (`confusion_matrix[true_idx][pred_idx]`).
    pub confusion_matrix: Vec<Vec<usize>>,
    pub per_class: Vec<ClassDiagnostics>,
    /// Normalized Gini impurity-decrease importance per feature (sums to `1.0` if splits occurred).
    pub feature_importances: Vec<f64>,
    pub feature_descriptors: Vec<FeatureDescriptor>,
}

/// Full-image classification output.
#[derive(Debug, Clone, PartialEq)]
pub struct PredictionResult {
    pub width: usize,
    pub height: usize,
    pub class_ids: Vec<u8>,
    /// Predicted class ID per pixel (`len == width * height`, values from `class_ids`).
    pub class_map: Vec<u8>,
    /// Planar per-class probabilities (`len == class_ids.len() * width * height`),
    /// indexed as `probabilities[class_index * width * height + y * width + x]`.
    /// For every pixel `(x, y)`, probabilities across all classes sum to `1.0`.
    pub probabilities: Vec<f32>,
}

impl PredictionResult {
    /// Borrow the `width * height` probability plane for class `class_index` (`0..class_ids.len()`).
    pub fn class_probability_map(&self, class_index: usize) -> Option<&[f32]> {
        if class_index >= self.class_ids.len() {
            return None;
        }
        let plane_len = self.width.checked_mul(self.height)?;
        let start = class_index.checked_mul(plane_len)?;
        let end = start.checked_add(plane_len)?;
        self.probabilities.get(start..end)
    }

    /// Find the `0..K` plane index corresponding to user `class_id`.
    pub fn class_index_for_id(&self, class_id: u8) -> Option<usize> {
        self.class_ids.iter().position(|&c| c == class_id)
    }

    /// Probability of `class_index` at pixel `(x, y)`.
    pub fn pixel_probability(&self, x: usize, y: usize, class_index: usize) -> Option<f32> {
        if x >= self.width || y >= self.height {
            return None;
        }
        let plane = self.class_probability_map(class_index)?;
        plane.get(y * self.width + x).copied()
    }
}

/// Output of training a Random Forest pixel classifier.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingResult {
    pub model: TrainedPixelClassifier,
    pub diagnostics: ClassifierDiagnostics,
}

/// Combined output of single-pass feature extraction + training + full-image prediction.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainAndPredictResult {
    pub model: TrainedPixelClassifier,
    pub diagnostics: ClassifierDiagnostics,
    pub prediction: PredictionResult,
}

// ---------------------------------------------------------------------------
// Validation Helpers
// ---------------------------------------------------------------------------

fn validate_feature_config(config: &FeatureConfig) -> EngineResult<()> {
    for &sigma in &config.sigmas {
        if !sigma.is_finite() || sigma <= 0.0 || sigma > MAX_SIGMA {
            return Err(EngineError::InvalidInput(format!(
                "sigma must be finite and in (0, {MAX_SIGMA}], got {sigma}"
            )));
        }
    }
    let has_base = config.include_raw || config.include_sobel;
    let has_scale_feats = !config.sigmas.is_empty()
        && (config.include_gaussian
            || config.include_gradient
            || config.include_log
            || config.include_hessian
            || config.include_local_std);
    if !has_base && !has_scale_feats {
        return Err(EngineError::InvalidInput(
            "feature configuration enables zero features".into(),
        ));
    }
    Ok(())
}

fn validate_params(params: &PixelClassifierParams) -> EngineResult<()> {
    validate_feature_config(&params.features)?;
    if params.num_trees == 0 || params.num_trees > MAX_TREES {
        return Err(EngineError::InvalidInput(format!(
            "num_trees must be in 1..={MAX_TREES}, got {}",
            params.num_trees
        )));
    }
    if params.max_depth > MAX_DEPTH_LIMIT {
        return Err(EngineError::InvalidInput(format!(
            "max_depth must be <= {MAX_DEPTH_LIMIT}, got {}",
            params.max_depth
        )));
    }
    if params.min_samples_leaf == 0 {
        return Err(EngineError::InvalidInput(
            "min_samples_leaf must be >= 1".into(),
        ));
    }
    if let Some(mf) = params.max_features {
        if mf == 0 {
            return Err(EngineError::InvalidInput(
                "max_features must be >= 1 when specified".into(),
            ));
        }
    }
    Ok(())
}

fn validate_channels(channels: &[&[f64]], width: usize, height: usize) -> EngineResult<usize> {
    if channels.is_empty() {
        return Err(EngineError::EmptyData(
            "at least one image channel is required".into(),
        ));
    }
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(format!(
            "image dimensions must be positive, got {width}x{height}"
        )));
    }
    let n = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput(format!("dimension overflow {width}x{height}")))?;
    for (idx, ch) in channels.iter().enumerate() {
        if ch.len() != n {
            return Err(EngineError::DimensionMismatch {
                expected: format!("{n} (channel {idx} for {width}x{height})"),
                actual: ch.len().to_string(),
            });
        }
    }
    Ok(n)
}

/// Enumerate the ordered multi-scale feature descriptors produced for `num_channels` and `config`.
pub fn describe_features(
    num_channels: usize,
    config: &FeatureConfig,
) -> EngineResult<Vec<FeatureDescriptor>> {
    if num_channels == 0 {
        return Err(EngineError::EmptyData(
            "at least one channel is required".into(),
        ));
    }
    validate_feature_config(config)?;
    let mut out = Vec::new();
    for c in 0..num_channels {
        if config.include_raw {
            out.push(FeatureDescriptor {
                channel: c,
                sigma: None,
                kind: FeatureKind::RawIntensity,
                name: format!("c{c}_raw"),
            });
        }
        if config.include_sobel {
            out.push(FeatureDescriptor {
                channel: c,
                sigma: None,
                kind: FeatureKind::SobelGradientMagnitude,
                name: format!("c{c}_sobel_grad"),
            });
        }
        for &sigma in &config.sigmas {
            let s_lbl = format!("{sigma:.2}");
            if config.include_gaussian {
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::GaussianBlur,
                    name: format!("c{c}_gauss_s{s_lbl}"),
                });
            }
            if config.include_gradient {
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::GaussianGradientMagnitude,
                    name: format!("c{c}_grad_s{s_lbl}"),
                });
            }
            if config.include_log {
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::LaplacianOfGaussian,
                    name: format!("c{c}_log_s{s_lbl}"),
                });
            }
            if config.include_hessian {
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::HessianLambda1,
                    name: format!("c{c}_hess_l1_s{s_lbl}"),
                });
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::HessianLambda2,
                    name: format!("c{c}_hess_l2_s{s_lbl}"),
                });
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::HessianTrace,
                    name: format!("c{c}_hess_trace_s{s_lbl}"),
                });
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::HessianDeterminant,
                    name: format!("c{c}_hess_det_s{s_lbl}"),
                });
            }
            if config.include_local_std {
                out.push(FeatureDescriptor {
                    channel: c,
                    sigma: Some(sigma),
                    kind: FeatureKind::LocalStdDev,
                    name: format!("c{c}_local_std_s{s_lbl}"),
                });
            }
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Deterministic Multi-Scale Feature Extractor (`libm`-backed)
// ---------------------------------------------------------------------------

#[inline]
fn clamp_to_f32(v: f64) -> f32 {
    if !v.is_finite() {
        return 0.0;
    }
    v.clamp(-FEATURE_CLAMP_LIMIT, FEATURE_CLAMP_LIMIT) as f32
}

fn sample_channel_quantiles(channel: &[f64]) -> (f64, f64, f64) {
    let mut min_v = f64::INFINITY;
    let stride = (channel.len() / 65_536).max(1);
    let mut sample = Vec::with_capacity((channel.len() / stride).min(65_536) + 1);
    for (idx, &v) in channel.iter().enumerate() {
        if v.is_finite() {
            if v < min_v {
                min_v = v;
            }
            if idx % stride == 0 {
                sample.push(v);
            }
        }
    }
    if sample.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let p50 = percentile_f64(&sample, 50.0).unwrap_or(0.0);
    let p99 = percentile_f64(&sample, 99.0).unwrap_or(0.0);
    (min_v, p50, p99)
}

fn nominal_bit_depth_ceiling(scale_ref: f64) -> Option<f64> {
    if !scale_ref.is_finite() || scale_ref <= 0.0 {
        return None;
    }
    if scale_ref <= 1.001 {
        Some(1.0)
    } else if scale_ref <= 255.1 {
        Some(255.0)
    } else if scale_ref <= 4095.1 {
        Some(4095.0)
    } else if scale_ref <= 65535.1 {
        Some(65535.0)
    } else {
        None
    }
}

/// Normalize brightfield RGB tile channels by their per-channel 99th-percentile white-point
/// into `[0.0, 1.0]`, canceling multiplicative exposure shifts and 8-bit/12-bit/16-bit scaling.
pub fn normalize_brightfield_tile_channels(channels: &[&[f64]]) -> EngineResult<Vec<Vec<f64>>> {
    if channels.is_empty() {
        return Err(EngineError::EmptyData(
            "normalize_brightfield_tile_channels: at least one channel is required".into(),
        ));
    }
    let len = channels[0].len();
    for ch in channels {
        if ch.len() != len {
            return Err(EngineError::DimensionMismatch {
                expected: len.to_string(),
                actual: ch.len().to_string(),
            });
        }
    }
    let mut out = Vec::with_capacity(channels.len());
    for ch in channels {
        let (_min_v, _p50, p99) = sample_channel_quantiles(ch);
        let wp = if p99.is_finite() && p99 > 1e-9 {
            p99
        } else {
            1.0
        };
        let inv_wp = 1.0 / wp;
        out.push(
            ch.iter()
                .map(|&v| {
                    if v.is_finite() {
                        (v * inv_wp).clamp(0.0, 1.0)
                    } else {
                        0.0
                    }
                })
                .collect(),
        );
    }
    Ok(out)
}

fn compute_channel_norm(channel: &[f64]) -> ChannelNormalization {
    let mut sum = NeumaierSum::new();
    let mut finite_count: usize = 0;
    for &v in channel {
        if v.is_finite() {
            sum.add(v);
            finite_count += 1;
        }
    }
    if finite_count == 0 {
        return ChannelNormalization {
            mean: 0.0,
            std_dev: 0.0,
            inv_scale: 1.0,
            white_point_p99: None,
        };
    }
    let mean = sum.total() / (finite_count as f64);
    let mut sq = NeumaierSum::new();
    for &v in channel {
        if v.is_finite() {
            let d = v - mean;
            sq.add(d * d);
        }
    }
    let var = (sq.total() / (finite_count as f64)).max(0.0);
    let std_dev = det_sqrt(var);
    let inv_scale = if std_dev.is_finite() && std_dev > 1e-12 {
        1.0 / std_dev
    } else {
        1.0
    };
    ChannelNormalization {
        mean,
        std_dev,
        inv_scale,
        white_point_p99: None,
    }
}

fn compute_channel_norms(channels: &[&[f64]]) -> Vec<ChannelNormalization> {
    let mut norms: Vec<ChannelNormalization> =
        channels.iter().map(|ch| compute_channel_norm(ch)).collect();
    // Record per-channel p99 white points on 3-channel brightfield tiles so cross-tile
    // exposure shifts and 8/12/16-bit rescaling normalize automatically during prediction
    // (1-channel and dark-background fluorescence models keep `white_point_p99: None`).
    if channels.len() == 3 {
        let stats: Vec<(f64, f64, f64)> = channels
            .iter()
            .map(|ch| sample_channel_quantiles(ch))
            .collect();
        let all_nonneg = stats.iter().all(|&(mn, _, p99)| mn >= 0.0 && p99 > 1e-9);
        if all_nonneg {
            let min_p99 = stats[0].2.min(stats[1].2).min(stats[2].2);
            let max_p99 = stats[0].2.max(stats[1].2).max(stats[2].2);
            let min_p50 = stats[0].1.min(stats[1].1).min(stats[2].1);
            let looks_brightfield =
                max_p99 > 0.0 && (min_p99 / max_p99) >= 0.4 && min_p50 >= 0.15 * max_p99;
            if looks_brightfield {
                for (norm, &(_, _, p99)) in norms.iter_mut().zip(stats.iter()) {
                    norm.white_point_p99 = Some(p99);
                }
            }
        }
    }
    norms
}

/// Align stored training channel normalizations to an incoming test image when brightfield
/// tile exposure or bit-depth scaling (8-bit <-> 12-bit <-> 16-bit <-> [0,1]) differs.
fn resolve_effective_channel_norms(
    channels: &[&[f64]],
    stored_norms: &[ChannelNormalization],
) -> Vec<ChannelNormalization> {
    if channels.len() != stored_norms.len() || channels.is_empty() {
        return stored_norms.to_vec();
    }
    let stats: Vec<(f64, f64, f64)> = channels
        .iter()
        .map(|ch| sample_channel_quantiles(ch))
        .collect();
    let all_nonneg = stats.iter().all(|&(mn, _, p99)| mn >= 0.0 && p99 > 1e-9);
    if !all_nonneg {
        return stored_norms.to_vec();
    }

    // 1. Brightfield per-channel white-point exposure + bit-depth alignment
    if stored_norms
        .iter()
        .all(|n| n.white_point_p99.is_some_and(|w| w.is_finite() && w > 1e-9))
    {
        let mut out = Vec::with_capacity(stored_norms.len());
        for (norm, &(_, _, test_p99)) in stored_norms.iter().zip(stats.iter()) {
            let train_p99 = norm.white_point_p99.unwrap();
            let ratio = test_p99 / train_p99;
            if ratio.is_finite() && ratio > 1e-6 && (ratio - 1.0).abs() > 1e-4 {
                out.push(ChannelNormalization {
                    mean: norm.mean * ratio,
                    std_dev: norm.std_dev * ratio,
                    inv_scale: norm.inv_scale / ratio,
                    white_point_p99: Some(test_p99),
                });
            } else {
                out.push(*norm);
            }
        }
        return out;
    }

    // 2. General bit-depth rescaling (e.g. trained on 8-bit [0..255], predicting on 16-bit [0..65535] or [0..1])
    if stored_norms.iter().all(|n| n.mean > 0.0) {
        let train_ref = stored_norms
            .iter()
            .map(|n| n.mean + 2.0 * n.std_dev)
            .fold(0.0_f64, f64::max);
        let test_ref = stats.iter().map(|&(_, _, p99)| p99).fold(0.0_f64, f64::max);
        if let (Some(train_ceil), Some(test_ceil)) = (
            nominal_bit_depth_ceiling(train_ref),
            nominal_bit_depth_ceiling(test_ref),
        ) {
            let rel = test_ref / train_ref.max(1e-12);
            if (train_ceil - test_ceil).abs() > 1e-6 && !(0.25..=4.0).contains(&rel) {
                let ratio = test_ceil / train_ceil;
                return stored_norms
                    .iter()
                    .map(|norm| ChannelNormalization {
                        mean: norm.mean * ratio,
                        std_dev: norm.std_dev * ratio,
                        inv_scale: norm.inv_scale / ratio,
                        white_point_p99: norm.white_point_p99.map(|w| w * ratio),
                    })
                    .collect();
            }
        }
    }

    stored_norms.to_vec()
}

#[allow(clippy::too_many_arguments)]
fn normalize_channel_tile_sanitized(
    channel: &[f64],
    img_w: usize,
    px0: usize,
    py0: usize,
    tile_w: usize,
    tile_h: usize,
    norm: ChannelNormalization,
    out: &mut [f64],
) {
    for ly in 0..tile_h {
        let src_row = &channel[(py0 + ly) * img_w + px0..(py0 + ly) * img_w + px0 + tile_w];
        let dst_row = &mut out[ly * tile_w..(ly + 1) * tile_w];
        for (dst, &v) in dst_row.iter_mut().zip(src_row.iter()) {
            if v.is_finite() {
                let z = (v - norm.mean) * norm.inv_scale;
                *dst = if z.is_finite() {
                    z.clamp(-FEATURE_CLAMP_LIMIT, FEATURE_CLAMP_LIMIT)
                } else {
                    0.0
                };
            } else {
                *dst = 0.0;
            }
        }
    }
}

/// 1D discrete Gaussian smoothing (`d0`), 1st-derivative (`d1`), and 2nd-derivative (`d2`)
/// kernels normalized so constant, linear, and quadratic polynomials differentiate exactly.
/// When `sigma < 0.35`, `d0_std` holds a non-degenerate local smoothing kernel so `LocalStdDev`
/// does not collapse identically to zero.
struct GaussianKernels1D {
    /// Half-kernels indexed by `0..=radius` (`d0` and `d2` are even, `d1` is odd with `d1[0] == 0`).
    d0: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
    d0_std: Option<Vec<f64>>,
}

fn build_gaussian_d0_kernel(sigma: f64) -> Vec<f64> {
    let radius = (det_ceil(3.0 * sigma) as usize).max(1);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut d0 = vec![0.0_f64; radius + 1];
    d0[0] = 1.0;
    let mut sum0 = 1.0_f64;
    for (k, slot) in d0.iter_mut().enumerate().skip(1) {
        let kf = k as f64;
        let g = det_exp(-(kf * kf) * inv_2s2);
        *slot = g;
        sum0 += 2.0 * g;
    }
    let inv_sum0 = 1.0 / sum0;
    for v in &mut d0 {
        *v *= inv_sum0;
    }
    d0
}

fn build_gaussian_kernels(sigma: f64) -> GaussianKernels1D {
    if sigma < 0.35 {
        // Exact discrete central finite-difference fallback when sigma << 1 px
        // (avoids Gaussian underflow / inv_s4 overflow to NaN while preserving polynomial exactness).
        // `d0_std` supplies a non-degenerate local Gaussian window (sigma=0.35) so `LocalStdDev`
        // remains informative instead of collapsing identically to zero.
        return GaussianKernels1D {
            d0: vec![1.0, 0.0],
            d1: vec![0.0, 0.5],
            d2: vec![-2.0, 1.0],
            d0_std: Some(build_gaussian_d0_kernel(0.35)),
        };
    }

    let d0 = build_gaussian_d0_kernel(sigma);
    let radius = d0.len() - 1;
    let inv_s2 = 1.0 / (sigma * sigma);
    let inv_s4 = inv_s2 * inv_s2;

    // Odd 1st-derivative correlation kernel: sum_{k=-r..r} k * d1[k] == 1.0
    // (correlating with f[x + k] yields +f'(x)).
    let mut d1 = vec![0.0_f64; radius + 1];
    let mut s1 = 0.0_f64;
    for k in 1..=radius {
        let kf = k as f64;
        let w = kf * inv_s2 * d0[k];
        d1[k] = w;
        s1 += 2.0 * kf * w;
    }
    if s1 > 1e-15 {
        let inv_s1 = 1.0 / s1;
        for v in &mut d1 {
            *v *= inv_s1;
        }
    }

    // Even 2nd-derivative kernel with exact zero DC response (sum d2 == 0)
    // and exact unit response on f(x) = x^2 / 2 (sum (k^2 / 2) * d2[k] == 1.0).
    let mut u2 = vec![0.0_f64; radius + 1];
    let mut sum_u2 = 0.0_f64;
    for k in 0..=radius {
        let kf = k as f64;
        let val = (kf * kf - sigma * sigma) * inv_s4 * d0[k];
        u2[k] = val;
        sum_u2 += if k == 0 { val } else { 2.0 * val };
    }
    let mut d2 = vec![0.0_f64; radius + 1];
    let mut s2 = 0.0_f64;
    for k in 0..=radius {
        // Since sum(d0) == 1.0, subtracting sum_u2 * d0[k] zeroes the DC gain while preserving decay.
        let w = u2[k] - sum_u2 * d0[k];
        d2[k] = w;
        if k > 0 {
            let kf = k as f64;
            // Both +k and -k contribute (k^2 / 2) * w, summing to k^2 * w.
            s2 += kf * kf * w;
        }
    }
    if s2.abs() > 1e-15 {
        let inv_s2_norm = 1.0 / s2;
        for v in &mut d2 {
            *v *= inv_s2_norm;
        }
    }

    GaussianKernels1D {
        d0,
        d1,
        d2,
        d0_std: None,
    }
}

/// Horizontal 1D convolution with an even symmetric kernel `half_ker[0..=r]`.
fn convolve_rows_even(src: &[f64], dst: &mut [f64], width: usize, height: usize, half_ker: &[f64]) {
    let r = half_ker.len() - 1;
    let left_end = r.min(width);
    let right_start = width.saturating_sub(r).max(left_end);
    let k0 = half_ker[0];
    let ker_tail = &half_ker[1..];

    for y in 0..height {
        let row_off = y * width;
        let in_row = &src[row_off..row_off + width];
        let out_row = &mut dst[row_off..row_off + width];

        // Left clamped border
        for (x, out_px) in out_row[..left_end].iter_mut().enumerate() {
            let mut acc = k0 * in_row[x];
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let xm = x.saturating_sub(k);
                let xp = (x + k).min(width - 1);
                acc += w * (in_row[xm] + in_row[xp]);
            }
            *out_px = acc;
        }

        // Interior unit-stride vectorizable loop
        if left_end < right_start {
            let interior_len = right_start - left_end;
            let dst_int = &mut out_row[left_end..right_start];
            let src_c = &in_row[left_end..right_start];
            for i in 0..interior_len {
                dst_int[i] = k0 * src_c[i];
            }
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let src_m = &in_row[left_end - k..right_start - k];
                let src_p = &in_row[left_end + k..right_start + k];
                for i in 0..interior_len {
                    dst_int[i] += w * (src_m[i] + src_p[i]);
                }
            }
        }

        // Right clamped border
        for (offset, out_px) in out_row[right_start..width].iter_mut().enumerate() {
            let x = right_start + offset;
            let mut acc = k0 * in_row[x];
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let xm = x.saturating_sub(k);
                let xp = (x + k).min(width - 1);
                acc += w * (in_row[xm] + in_row[xp]);
            }
            *out_px = acc;
        }
    }
}

/// Horizontal 1D correlation with an odd antisymmetric kernel (`half_ker[0] == 0`,
/// `ker[+k] = +half_ker[k]`, `ker[-k] = -half_ker[k]`).
fn convolve_rows_odd(src: &[f64], dst: &mut [f64], width: usize, height: usize, half_ker: &[f64]) {
    let r = half_ker.len() - 1;
    let left_end = r.min(width);
    let right_start = width.saturating_sub(r).max(left_end);
    let ker_tail = &half_ker[1..];

    for y in 0..height {
        let row_off = y * width;
        let in_row = &src[row_off..row_off + width];
        let out_row = &mut dst[row_off..row_off + width];

        for (x, out_px) in out_row[..left_end].iter_mut().enumerate() {
            let mut acc = 0.0;
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let xm = x.saturating_sub(k);
                let xp = (x + k).min(width - 1);
                acc += w * (in_row[xp] - in_row[xm]);
            }
            *out_px = acc;
        }

        if left_end < right_start {
            let interior_len = right_start - left_end;
            let dst_int = &mut out_row[left_end..right_start];
            dst_int.fill(0.0);
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let src_m = &in_row[left_end - k..right_start - k];
                let src_p = &in_row[left_end + k..right_start + k];
                for i in 0..interior_len {
                    dst_int[i] += w * (src_p[i] - src_m[i]);
                }
            }
        }

        for (offset, out_px) in out_row[right_start..width].iter_mut().enumerate() {
            let x = right_start + offset;
            let mut acc = 0.0;
            for (idx, &w) in ker_tail.iter().enumerate() {
                let k = idx + 1;
                let xm = x.saturating_sub(k);
                let xp = (x + k).min(width - 1);
                acc += w * (in_row[xp] - in_row[xm]);
            }
            *out_px = acc;
        }
    }
}

/// Vertical 1D convolution with an even symmetric kernel `half_ker[0..=r]` (row-major unit stride).
fn convolve_cols_even(src: &[f64], dst: &mut [f64], width: usize, height: usize, half_ker: &[f64]) {
    let k0 = half_ker[0];
    let ker_tail = &half_ker[1..];
    for y in 0..height {
        let out_row = &mut dst[y * width..(y + 1) * width];
        let center_row = &src[y * width..(y + 1) * width];
        for x in 0..width {
            out_row[x] = k0 * center_row[x];
        }
        for (idx, &w) in ker_tail.iter().enumerate() {
            let k = idx + 1;
            let ym = y.saturating_sub(k);
            let yp = (y + k).min(height - 1);
            let row_m = &src[ym * width..(ym + 1) * width];
            let row_p = &src[yp * width..(yp + 1) * width];
            for x in 0..width {
                out_row[x] += w * (row_m[x] + row_p[x]);
            }
        }
    }
}

/// Vertical 1D correlation with an odd antisymmetric kernel (row-major unit stride).
fn convolve_cols_odd(src: &[f64], dst: &mut [f64], width: usize, height: usize, half_ker: &[f64]) {
    let ker_tail = &half_ker[1..];
    for y in 0..height {
        let out_row = &mut dst[y * width..(y + 1) * width];
        out_row.fill(0.0);
        for (idx, &w) in ker_tail.iter().enumerate() {
            let k = idx + 1;
            let ym = y.saturating_sub(k);
            let yp = (y + k).min(height - 1);
            let row_m = &src[ym * width..(ym + 1) * width];
            let row_p = &src[yp * width..(yp + 1) * width];
            for x in 0..width {
                out_row[x] += w * (row_p[x] - row_m[x]);
            }
        }
    }
}

/// 3×3 Sobel gradient magnitude computed on a padded tile and written into a core window.
#[allow(clippy::too_many_arguments)]
fn compute_sobel_magnitude_core(
    norm: &[f64],
    tile_w: usize,
    tile_h: usize,
    off_x: usize,
    off_y: usize,
    core_w: usize,
    core_h: usize,
    out: &mut [f32],
) {
    for cy in 0..core_h {
        let y = off_y + cy;
        let ym = y.saturating_sub(1) * tile_w;
        let y0 = y * tile_w;
        let yp = (y + 1).min(tile_h - 1) * tile_w;
        let out_row = &mut out[cy * core_w..(cy + 1) * core_w];
        for (cx, out_px) in out_row.iter_mut().enumerate() {
            let x = off_x + cx;
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(tile_w - 1);

            let tl = norm[ym + xm];
            let tc = norm[ym + x];
            let tr = norm[ym + xp];
            let ml = norm[y0 + xm];
            let mr = norm[y0 + xp];
            let bl = norm[yp + xm];
            let bc = norm[yp + x];
            let br = norm[yp + xp];

            let gx = 0.125 * ((-tl + tr) + 2.0 * (-ml + mr) + (-bl + br));
            let gy = 0.125 * ((-tl - 2.0 * tc - tr) + (bl + 2.0 * bc + br));
            *out_px = clamp_to_f32(det_hypot(gx, gy));
        }
    }
}

fn max_filter_halo(kernels: &[(f64, GaussianKernels1D)], config: &FeatureConfig) -> usize {
    let mut halo = usize::from(config.include_sobel);
    for (_, ker) in kernels {
        halo = halo.max(ker.d0.len().saturating_sub(1));
        if let Some(ref k_std) = ker.d0_std {
            if config.include_local_std {
                halo = halo.max(k_std.len().saturating_sub(1));
            }
        }
    }
    halo
}

struct TileFeatureScratch {
    norm: Vec<f64>,
    tx0: Vec<f64>,
    tx1: Vec<f64>,
    blur: Vec<f64>,
    tmp_a: Vec<f64>,
    tmp_b: Vec<f64>,
}

impl TileFeatureScratch {
    fn new() -> Self {
        Self {
            norm: Vec::new(),
            tx0: Vec::new(),
            tx1: Vec::new(),
            blur: Vec::new(),
            tmp_a: Vec::new(),
            tmp_b: Vec::new(),
        }
    }

    fn ensure_len(&mut self, pn: usize, has_sigmas: bool) {
        if self.norm.len() < pn {
            self.norm.resize(pn, 0.0);
        }
        if has_sigmas {
            for buf in [
                &mut self.tx0,
                &mut self.tx1,
                &mut self.blur,
                &mut self.tmp_a,
                &mut self.tmp_b,
            ] {
                if buf.len() < pn {
                    buf.resize(pn, 0.0);
                }
            }
        }
    }
}

/// Extract exact multi-scale features for a single spatial tile core `[y0..y1, x0..x1)`
/// using halo-padded convolution (0-bit identical to full-image convolution) with only
/// 6 tile-sized `f64` scratch planes instead of 13 full-image `f64` scratch planes.
#[allow(clippy::too_many_arguments)]
fn extract_tile_features(
    channels: &[&[f64]],
    img_w: usize,
    img_h: usize,
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    halo: usize,
    config: &FeatureConfig,
    norms: &[ChannelNormalization],
    kernels: &[(f64, GaussianKernels1D)],
    scratch: &mut TileFeatureScratch,
    tile_planes: &mut [Vec<f32>],
) {
    let core_w = x1 - x0;
    let core_h = y1 - y0;
    let core_n = core_w * core_h;
    let px0 = x0.saturating_sub(halo);
    let py0 = y0.saturating_sub(halo);
    let px1 = (x1 + halo).min(img_w);
    let py1 = (y1 + halo).min(img_h);
    let tile_w = px1 - px0;
    let tile_h = py1 - py0;
    let pn = tile_w * tile_h;
    let off_x = x0 - px0;
    let off_y = y0 - py0;

    scratch.ensure_len(pn, !kernels.is_empty());
    for p in tile_planes.iter_mut() {
        p.resize(core_n, 0.0);
    }

    let need_blur = config.include_gaussian || config.include_local_std;
    let need_tx0 =
        need_blur || config.include_gradient || config.include_log || config.include_hessian;

    let mut f_idx = 0usize;
    for (c, &ch) in channels.iter().enumerate() {
        normalize_channel_tile_sanitized(
            ch,
            img_w,
            px0,
            py0,
            tile_w,
            tile_h,
            norms[c],
            &mut scratch.norm[..pn],
        );

        if config.include_raw {
            let dst = &mut tile_planes[f_idx];
            for cy in 0..core_h {
                let src_row = &scratch.norm
                    [(off_y + cy) * tile_w + off_x..(off_y + cy) * tile_w + off_x + core_w];
                let dst_row = &mut dst[cy * core_w..(cy + 1) * core_w];
                for (d, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                    *d = clamp_to_f32(v);
                }
            }
            f_idx += 1;
        }
        if config.include_sobel {
            compute_sobel_magnitude_core(
                &scratch.norm[..pn],
                tile_w,
                tile_h,
                off_x,
                off_y,
                core_w,
                core_h,
                &mut tile_planes[f_idx],
            );
            f_idx += 1;
        }

        for (sigma, ker) in kernels {
            let s = *sigma;
            let s2 = s * s;

            if need_tx0 {
                convolve_rows_even(
                    &scratch.norm[..pn],
                    &mut scratch.tx0[..pn],
                    tile_w,
                    tile_h,
                    &ker.d0,
                );
            }
            if need_blur {
                convolve_cols_even(
                    &scratch.tx0[..pn],
                    &mut scratch.blur[..pn],
                    tile_w,
                    tile_h,
                    &ker.d0,
                );
            }
            if config.include_gaussian {
                let dst = &mut tile_planes[f_idx];
                for cy in 0..core_h {
                    let src_row = &scratch.blur
                        [(off_y + cy) * tile_w + off_x..(off_y + cy) * tile_w + off_x + core_w];
                    let dst_row = &mut dst[cy * core_w..(cy + 1) * core_w];
                    for (d, &v) in dst_row.iter_mut().zip(src_row.iter()) {
                        *d = clamp_to_f32(v);
                    }
                }
                f_idx += 1;
            }

            let mut tx1_ready = false;
            if config.include_gradient {
                convolve_rows_odd(
                    &scratch.norm[..pn],
                    &mut scratch.tx1[..pn],
                    tile_w,
                    tile_h,
                    &ker.d1,
                );
                tx1_ready = true;
                convolve_cols_even(
                    &scratch.tx1[..pn],
                    &mut scratch.tmp_a[..pn],
                    tile_w,
                    tile_h,
                    &ker.d0,
                );
                convolve_cols_odd(
                    &scratch.tx0[..pn],
                    &mut scratch.tmp_b[..pn],
                    tile_w,
                    tile_h,
                    &ker.d1,
                );
                let dst = &mut tile_planes[f_idx];
                for cy in 0..core_h {
                    let base = (off_y + cy) * tile_w + off_x;
                    let dst_row = &mut dst[cy * core_w..(cy + 1) * core_w];
                    for (cx, dst_px) in dst_row.iter_mut().enumerate() {
                        let i = base + cx;
                        *dst_px = clamp_to_f32(s * det_hypot(scratch.tmp_a[i], scratch.tmp_b[i]));
                    }
                }
                f_idx += 1;
            }

            if config.include_log || config.include_hessian {
                // tx2 -> tmp_a, ixx -> tmp_b, iyy -> tmp_a (overwriting tx2 safely)
                convolve_rows_even(
                    &scratch.norm[..pn],
                    &mut scratch.tmp_a[..pn],
                    tile_w,
                    tile_h,
                    &ker.d2,
                );
                convolve_cols_even(
                    &scratch.tmp_a[..pn],
                    &mut scratch.tmp_b[..pn],
                    tile_w,
                    tile_h,
                    &ker.d0,
                );
                convolve_cols_even(
                    &scratch.tx0[..pn],
                    &mut scratch.tmp_a[..pn],
                    tile_w,
                    tile_h,
                    &ker.d2,
                );
            }

            if config.include_log {
                let dst = &mut tile_planes[f_idx];
                for cy in 0..core_h {
                    let base = (off_y + cy) * tile_w + off_x;
                    let dst_row = &mut dst[cy * core_w..(cy + 1) * core_w];
                    for (cx, dst_px) in dst_row.iter_mut().enumerate() {
                        let i = base + cx;
                        *dst_px = clamp_to_f32(s2 * (scratch.tmp_b[i] + scratch.tmp_a[i]));
                    }
                }
                f_idx += 1;
            }

            if config.include_hessian {
                if !tx1_ready {
                    convolve_rows_odd(
                        &scratch.norm[..pn],
                        &mut scratch.tx1[..pn],
                        tile_w,
                        tile_h,
                        &ker.d1,
                    );
                }
                // `tx0` is no longer needed once `iyy` is computed; reuse it for `ixy`.
                convolve_cols_odd(
                    &scratch.tx1[..pn],
                    &mut scratch.tx0[..pn],
                    tile_w,
                    tile_h,
                    &ker.d1,
                );
                let (head, tail) = tile_planes.split_at_mut(f_idx);
                let _ = head;
                let (l1_plane, rest) = tail.split_first_mut().expect("l1");
                let (l2_plane, rest) = rest.split_first_mut().expect("l2");
                let (tr_plane, rest) = rest.split_first_mut().expect("trace");
                let (det_plane, _) = rest.split_first_mut().expect("det");
                for cy in 0..core_h {
                    let base = (off_y + cy) * tile_w + off_x;
                    let out_off = cy * core_w;
                    for cx in 0..core_w {
                        let i = base + cx;
                        let hxx = s2 * scratch.tmp_b[i];
                        let hyy = s2 * scratch.tmp_a[i];
                        let hxy = s2 * scratch.tx0[i];
                        let tr = hxx + hyy;
                        let det = hxx * hyy - hxy * hxy;
                        let disc = det_hypot(hxx - hyy, 2.0 * hxy);
                        l1_plane[out_off + cx] = clamp_to_f32(0.5 * (tr + disc));
                        l2_plane[out_off + cx] = clamp_to_f32(0.5 * (tr - disc));
                        tr_plane[out_off + cx] = clamp_to_f32(tr);
                        det_plane[out_off + cx] = clamp_to_f32(det);
                    }
                }
                f_idx += 4;
            }

            if config.include_local_std {
                // Reuse tmp_a for norm_sq, tx1 for row conv, tmp_b for sq_blur.
                for i in 0..pn {
                    let v = scratch.norm[i];
                    scratch.tmp_a[i] = v * v;
                }
                if let Some(ref k_std) = ker.d0_std {
                    // sigma < 0.35: compute both mean and E[X^2] with the same non-degenerate
                    // local Gaussian window so variance is strictly >= 0 and informative.
                    convolve_rows_even(
                        &scratch.norm[..pn],
                        &mut scratch.tx1[..pn],
                        tile_w,
                        tile_h,
                        k_std,
                    );
                    convolve_cols_even(
                        &scratch.tx1[..pn],
                        &mut scratch.blur[..pn],
                        tile_w,
                        tile_h,
                        k_std,
                    );
                    convolve_rows_even(
                        &scratch.tmp_a[..pn],
                        &mut scratch.tx1[..pn],
                        tile_w,
                        tile_h,
                        k_std,
                    );
                    convolve_cols_even(
                        &scratch.tx1[..pn],
                        &mut scratch.tmp_b[..pn],
                        tile_w,
                        tile_h,
                        k_std,
                    );
                } else {
                    convolve_rows_even(
                        &scratch.tmp_a[..pn],
                        &mut scratch.tx1[..pn],
                        tile_w,
                        tile_h,
                        &ker.d0,
                    );
                    convolve_cols_even(
                        &scratch.tx1[..pn],
                        &mut scratch.tmp_b[..pn],
                        tile_w,
                        tile_h,
                        &ker.d0,
                    );
                }
                let dst = &mut tile_planes[f_idx];
                for cy in 0..core_h {
                    let base = (off_y + cy) * tile_w + off_x;
                    let dst_row = &mut dst[cy * core_w..(cy + 1) * core_w];
                    for (cx, dst_px) in dst_row.iter_mut().enumerate() {
                        let i = base + cx;
                        let mu = scratch.blur[i];
                        let var = (scratch.tmp_b[i] - mu * mu).max(0.0);
                        *dst_px = clamp_to_f32(det_sqrt(var));
                    }
                }
                f_idx += 1;
            }
        }
    }
    debug_assert_eq!(f_idx, tile_planes.len());
}

/// Extract multi-scale features for 1..C channels, computing channel Z-score norms from the image.
pub fn extract_features(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    config: &FeatureConfig,
) -> EngineResult<FeatureStack> {
    validate_channels(channels, width, height)?;
    validate_feature_config(config)?;
    let norms = compute_channel_norms(channels);
    extract_features_with_norms(channels, width, height, config, &norms)
}

/// Compute checked peak byte allocation required by `extract_features_with_norms` for
/// output `f32` feature planes plus tiled `f64` scratch planes.
pub fn estimate_feature_stack_peak_bytes(
    num_channels: usize,
    width: usize,
    height: usize,
    config: &FeatureConfig,
) -> EngineResult<usize> {
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(format!(
            "image dimensions must be positive, got {width}x{height}"
        )));
    }
    let n = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput(format!("dimension overflow {width}x{height}")))?;
    let descriptors = describe_features(num_channels, config)?;
    let has_sigmas = !config.sigmas.is_empty();
    let max_sigma_rad = config
        .sigmas
        .iter()
        .map(|&s| {
            if s < 0.35 {
                if config.include_local_std {
                    (det_ceil(3.0 * 0.35) as usize).max(1)
                } else {
                    1
                }
            } else {
                (det_ceil(3.0 * s) as usize).max(1)
            }
        })
        .max()
        .unwrap_or(0)
        .max(usize::from(config.include_sobel));
    let tile_w = width.min(STREAM_TILE_DIM);
    let tile_h = height.min(STREAM_TILE_DIM);
    let pad_w = (tile_w + 2 * max_sigma_rad).min(width);
    let pad_h = (tile_h + 2 * max_sigma_rad).min(height);
    let tile_padded_px = pad_w.saturating_mul(pad_h);
    let tile_core_px = tile_w.saturating_mul(tile_h);

    let scratch_planes = if has_sigmas { 6usize } else { 1usize };

    let plane_bytes = descriptors
        .len()
        .checked_mul(n)
        .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "feature stack allocation overflows address space for {width}x{height} ({} planes)",
                descriptors.len()
            ))
        })?;
    let scratch_bytes = scratch_planes
        .checked_mul(tile_padded_px)
        .and_then(|v| v.checked_mul(std::mem::size_of::<f64>()))
        .and_then(|s| {
            descriptors
                .len()
                .checked_mul(tile_core_px)
                .and_then(|v| v.checked_mul(std::mem::size_of::<f32>()))
                .and_then(|t| s.checked_add(t))
        })
        .ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "feature scratch allocation overflows address space for {width}x{height}"
            ))
        })?;
    plane_bytes.checked_add(scratch_bytes).ok_or_else(|| {
        EngineError::InvalidInput(format!(
            "peak feature extraction memory overflows address space for {width}x{height}"
        ))
    })
}

/// Preflight memory budget check before allocating multi-scale feature planes.
pub fn check_feature_stack_budget(
    num_channels: usize,
    width: usize,
    height: usize,
    config: &FeatureConfig,
    max_bytes: usize,
) -> EngineResult<usize> {
    let peak_bytes = estimate_feature_stack_peak_bytes(num_channels, width, height, config)?;
    if peak_bytes > max_bytes {
        let descriptors = describe_features(num_channels, config)?;
        return Err(EngineError::InvalidInput(format!(
            "feature extraction for {width}x{height}x{num_channels} ({} planes) requires ~{} MiB peak memory, exceeding the {} MiB safety budget; tile or downsample the image before pixel classification",
            descriptors.len(),
            peak_bytes.div_ceil(1024 * 1024),
            max_bytes / (1024 * 1024),
        )));
    }
    Ok(peak_bytes)
}

/// Extract multi-scale features using caller-supplied (e.g. model-stored) channel normalizations.
/// Uses halo-padded tile streaming so `f64` convolution scratch stays bounded to ~4 MiB
/// regardless of image size, while producing 0-bit identical output to full-image convolution.
pub fn extract_features_with_norms(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    config: &FeatureConfig,
    norms: &[ChannelNormalization],
) -> EngineResult<FeatureStack> {
    let n = validate_channels(channels, width, height)?;
    validate_feature_config(config)?;
    if norms.len() != channels.len() {
        return Err(EngineError::DimensionMismatch {
            expected: channels.len().to_string(),
            actual: norms.len().to_string(),
        });
    }
    check_feature_stack_budget(
        channels.len(),
        width,
        height,
        config,
        MAX_FEATURE_STACK_BYTES,
    )?;

    let descriptors = describe_features(channels.len(), config)?;
    let num_features = descriptors.len();
    let mut planes: Vec<Vec<f32>> = (0..num_features).map(|_| vec![0.0_f32; n]).collect();

    let kernels: Vec<(f64, GaussianKernels1D)> = config
        .sigmas
        .iter()
        .map(|&s| (s, build_gaussian_kernels(s)))
        .collect();
    let halo = max_filter_halo(&kernels, config);
    let mut scratch = TileFeatureScratch::new();
    let mut tile_planes: Vec<Vec<f32>> = vec![Vec::new(); num_features];

    let mut y0 = 0usize;
    while y0 < height {
        let y1 = (y0 + STREAM_TILE_DIM).min(height);
        let core_h = y1 - y0;
        let mut x0 = 0usize;
        while x0 < width {
            let x1 = (x0 + STREAM_TILE_DIM).min(width);
            let core_w = x1 - x0;
            extract_tile_features(
                channels,
                width,
                height,
                x0,
                y0,
                x1,
                y1,
                halo,
                config,
                norms,
                &kernels,
                &mut scratch,
                &mut tile_planes,
            );
            for f in 0..num_features {
                let src = &tile_planes[f];
                let dst = &mut planes[f];
                for cy in 0..core_h {
                    let dst_off = (y0 + cy) * width + x0;
                    let src_off = cy * core_w;
                    dst[dst_off..dst_off + core_w].copy_from_slice(&src[src_off..src_off + core_w]);
                }
            }
            x0 = x1;
        }
        y0 = y1;
    }

    Ok(FeatureStack {
        width,
        height,
        num_channels: channels.len(),
        descriptors,
        planes,
        channel_norms: norms.to_vec(),
    })
}

// ---------------------------------------------------------------------------
// Deterministic CART Random Forest Trainer (`ChaCha8Rng`)
// ---------------------------------------------------------------------------

#[inline]
fn safe_midpoint_f32(a: f32, b: f32) -> f32 {
    let mid = (0.5 * (f64::from(a) + f64::from(b))) as f32;
    if mid >= b {
        a
    } else {
        mid
    }
}

/// Precomputed quantile bin structure for one feature across training samples.
struct QuantileFeatureBins {
    num_bins: usize,
    /// Sorted split thresholds (`len == num_bins - 1`). Bin `b` satisfies `edges[b-1] < x <= edges[b]`.
    edges: Vec<f32>,
    /// Per-training-sample bin index (`len == num_samples`).
    sample_bins: Vec<u8>,
}

fn build_quantile_bins(values: &[f32]) -> QuantileFeatureBins {
    let m = values.len();
    let mut uniq = values.to_vec();
    uniq.sort_by(f32::total_cmp);
    uniq.dedup();

    let u = uniq.len();
    if u <= 1 {
        return QuantileFeatureBins {
            num_bins: 1,
            edges: Vec::new(),
            sample_bins: vec![0u8; m],
        };
    }

    let mut edges = Vec::with_capacity(HIST_MAX_BINS - 1);
    if u <= HIST_MAX_BINS {
        for i in 0..(u - 1) {
            edges.push(safe_midpoint_f32(uniq[i], uniq[i + 1]));
        }
    } else {
        for j in 1..HIST_MAX_BINS {
            let pos = (j * u) / HIST_MAX_BINS;
            let idx = pos.clamp(1, u - 1);
            let edge = safe_midpoint_f32(uniq[idx - 1], uniq[idx]);
            if edges
                .last()
                .copied()
                .map(|prev| edge > prev)
                .unwrap_or(true)
            {
                edges.push(edge);
            }
        }
    }

    let num_bins = edges.len() + 1;
    let mut sample_bins = vec![0u8; m];
    for (i, &v) in values.iter().enumerate() {
        let b = edges.partition_point(|&e| e < v);
        sample_bins[i] = b as u8;
    }

    QuantileFeatureBins {
        num_bins,
        edges,
        sample_bins,
    }
}

struct SplitCandidate {
    feature_index: usize,
    threshold: f32,
    /// Weighted impurity reduction `W * G_parent - (W_L * G_L + W_R * G_R)`.
    weighted_gain: f64,
}

struct TreeBuilderScratch {
    feat_perm: Vec<usize>,
    hist_w: Vec<f64>,
    hist_cnt: Vec<usize>,
    left_w: Vec<f64>,
    exact_buf: Vec<(f32, usize, u32)>,
    part_left: Vec<(usize, u32)>,
    part_right: Vec<(usize, u32)>,
}

impl TreeBuilderScratch {
    fn new(num_features: usize, num_classes: usize) -> Self {
        Self {
            feat_perm: (0..num_features).collect(),
            hist_w: vec![0.0; HIST_MAX_BINS * num_classes],
            hist_cnt: vec![0; HIST_MAX_BINS],
            left_w: vec![0.0; num_classes],
            exact_buf: Vec::with_capacity(EXACT_SPLIT_THRESHOLD),
            part_left: Vec::new(),
            part_right: Vec::new(),
        }
    }
}

struct TrainingDataset<'a> {
    num_features: usize,
    num_classes: usize,
    train_x: &'a [Vec<f32>],
    bins: &'a [QuantileFeatureBins],
    sample_classes: &'a [usize],
    class_weights: &'a [f64],
    max_depth: usize,
    min_samples_leaf: usize,
    m_try: usize,
}

#[allow(clippy::too_many_arguments)]
fn find_best_split_exact(
    feature_index: usize,
    samples: &[(usize, u32)],
    ds: &TrainingDataset<'_>,
    parent_class_w: &[f64],
    total_w: f64,
    total_cnt: usize,
    parent_score: f64,
    scratch: &mut TreeBuilderScratch,
) -> Option<SplitCandidate> {
    let feat_vals = &ds.train_x[feature_index];
    let first_v = feat_vals[samples[0].0];
    let mut all_equal = true;
    scratch.exact_buf.clear();
    for &(s_idx, mult) in samples {
        let v = feat_vals[s_idx];
        if v != first_v {
            all_equal = false;
        }
        scratch.exact_buf.push((v, s_idx, mult));
    }
    if all_equal {
        return None;
    }

    scratch
        .exact_buf
        .sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let k = ds.num_classes;
    for v in &mut scratch.left_w[..k] {
        *v = 0.0;
    }
    let mut left_total_w = 0.0_f64;
    let mut left_cnt: usize = 0;

    let mut best_gain = 1e-12_f64;
    let mut best_thresh = 0.0_f32;
    let mut found = false;

    let len = scratch.exact_buf.len();
    for i in 0..(len - 1) {
        let (v_cur, s_idx, mult) = scratch.exact_buf[i];
        let c = ds.sample_classes[s_idx];
        let w = (mult as f64) * ds.class_weights[c];
        scratch.left_w[c] += w;
        left_total_w += w;
        left_cnt += mult as usize;

        let v_next = scratch.exact_buf[i + 1].0;
        if v_cur == v_next {
            continue;
        }
        let right_cnt = total_cnt - left_cnt;
        if left_cnt < ds.min_samples_leaf || right_cnt < ds.min_samples_leaf {
            continue;
        }
        let right_total_w = total_w - left_total_w;
        if left_total_w <= 0.0 || right_total_w <= 0.0 {
            continue;
        }

        let mut left_sq = 0.0_f64;
        let mut right_sq = 0.0_f64;
        for c_idx in 0..k {
            let lw = scratch.left_w[c_idx];
            let rw = (parent_class_w[c_idx] - lw).max(0.0);
            left_sq += lw * lw;
            right_sq += rw * rw;
        }
        let child_score = (left_sq / left_total_w) + (right_sq / right_total_w);
        let gain = child_score - parent_score;
        if gain > best_gain {
            best_gain = gain;
            best_thresh = safe_midpoint_f32(v_cur, v_next);
            found = true;
        }
    }

    if found {
        Some(SplitCandidate {
            feature_index,
            threshold: best_thresh,
            weighted_gain: best_gain,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn find_best_split_histogram(
    feature_index: usize,
    samples: &[(usize, u32)],
    ds: &TrainingDataset<'_>,
    parent_class_w: &[f64],
    total_w: f64,
    total_cnt: usize,
    parent_score: f64,
    scratch: &mut TreeBuilderScratch,
) -> Option<SplitCandidate> {
    let q = &ds.bins[feature_index];
    if q.num_bins <= 1 {
        return None;
    }
    let k = ds.num_classes;
    let nb = q.num_bins;
    for v in &mut scratch.hist_w[..nb * k] {
        *v = 0.0;
    }
    for v in &mut scratch.hist_cnt[..nb] {
        *v = 0;
    }

    let mut min_bin = nb;
    let mut max_bin = 0usize;
    for &(s_idx, mult) in samples {
        let b = usize::from(q.sample_bins[s_idx]);
        if b < min_bin {
            min_bin = b;
        }
        if b > max_bin {
            max_bin = b;
        }
        let c = ds.sample_classes[s_idx];
        let w = (mult as f64) * ds.class_weights[c];
        scratch.hist_w[b * k + c] += w;
        scratch.hist_cnt[b] += mult as usize;
    }

    if min_bin >= max_bin {
        // All samples in this node landed in a single quantile bin; try exact split fallback.
        return find_best_split_exact(
            feature_index,
            samples,
            ds,
            parent_class_w,
            total_w,
            total_cnt,
            parent_score,
            scratch,
        );
    }

    for v in &mut scratch.left_w[..k] {
        *v = 0.0;
    }
    let mut left_total_w = 0.0_f64;
    let mut left_cnt: usize = 0;
    let mut best_gain = 1e-12_f64;
    let mut best_bin: usize = 0;
    let mut found = false;

    for b in min_bin..max_bin {
        let cnt_b = scratch.hist_cnt[b];
        if cnt_b == 0 {
            continue;
        }
        left_cnt += cnt_b;
        let base = b * k;
        for c_idx in 0..k {
            let wb = scratch.hist_w[base + c_idx];
            scratch.left_w[c_idx] += wb;
            left_total_w += wb;
        }

        let right_cnt = total_cnt - left_cnt;
        if left_cnt < ds.min_samples_leaf || right_cnt < ds.min_samples_leaf {
            continue;
        }
        let right_total_w = total_w - left_total_w;
        if left_total_w <= 0.0 || right_total_w <= 0.0 {
            continue;
        }

        let mut left_sq = 0.0_f64;
        let mut right_sq = 0.0_f64;
        for c_idx in 0..k {
            let lw = scratch.left_w[c_idx];
            let rw = (parent_class_w[c_idx] - lw).max(0.0);
            left_sq += lw * lw;
            right_sq += rw * rw;
        }
        let child_score = (left_sq / left_total_w) + (right_sq / right_total_w);
        let gain = child_score - parent_score;
        if gain > best_gain {
            best_gain = gain;
            best_bin = b;
            found = true;
        }
    }

    if found {
        Some(SplitCandidate {
            feature_index,
            threshold: q.edges[best_bin],
            weighted_gain: best_gain,
        })
    } else {
        None
    }
}

#[allow(clippy::too_many_arguments)]
fn build_tree_node(
    samples: &mut [(usize, u32)],
    depth: usize,
    ds: &TrainingDataset<'_>,
    tree_total_w: f64,
    rng: &mut crate::math::ChaCha8Rng,
    nodes: &mut Vec<TreeNode>,
    tree_importance: &mut [f64],
    scratch: &mut TreeBuilderScratch,
) -> usize {
    let k = ds.num_classes;
    let mut class_w = vec![0.0_f64; k];
    let mut total_w = 0.0_f64;
    let mut total_cnt: usize = 0;
    for &(s_idx, mult) in samples.iter() {
        let c = ds.sample_classes[s_idx];
        let w = (mult as f64) * ds.class_weights[c];
        class_w[c] += w;
        total_w += w;
        total_cnt += mult as usize;
    }

    let make_leaf = |nodes: &mut Vec<TreeNode>| -> usize {
        let mut probs = vec![0.0_f32; k];
        if total_w > 0.0 {
            let inv = 1.0 / total_w;
            for c in 0..k {
                probs[c] = (class_w[c] * inv) as f32;
            }
        } else {
            let uniform = (1.0 / (k as f64)) as f32;
            probs.fill(uniform);
        }
        let idx = nodes.len();
        nodes.push(TreeNode::Leaf {
            probabilities: probs,
        });
        idx
    };

    let mut parent_sq = 0.0_f64;
    let mut active_classes = 0usize;
    for &wc in &class_w {
        if wc > 0.0 {
            active_classes += 1;
            parent_sq += wc * wc;
        }
    }

    if depth >= ds.max_depth
        || active_classes <= 1
        || total_cnt < 2 * ds.min_samples_leaf
        || samples.len() <= 1
        || total_w <= 0.0
    {
        return make_leaf(nodes);
    }

    let parent_score = parent_sq / total_w;

    // Sample `m_try` distinct candidate features via partial deterministic Fisher-Yates.
    let nf = ds.num_features;
    let m_try = ds.m_try.min(nf);
    for i in 0..m_try {
        let j = i + (next_u64_below(rng, (nf - i) as u64) as usize);
        scratch.feat_perm.swap(i, j);
    }
    let chosen_feats: Vec<usize> = scratch.feat_perm[..m_try].to_vec();

    let mut best: Option<SplitCandidate> = None;
    let use_exact = samples.len() <= EXACT_SPLIT_THRESHOLD;
    for &f_idx in &chosen_feats {
        let cand = if use_exact {
            find_best_split_exact(
                f_idx,
                samples,
                ds,
                &class_w,
                total_w,
                total_cnt,
                parent_score,
                scratch,
            )
        } else {
            find_best_split_histogram(
                f_idx,
                samples,
                ds,
                &class_w,
                total_w,
                total_cnt,
                parent_score,
                scratch,
            )
        };
        if let Some(c) = cand {
            let replace = match &best {
                None => true,
                Some(prev) => {
                    c.weighted_gain > prev.weighted_gain + 1e-15
                        || ((c.weighted_gain - prev.weighted_gain).abs() <= 1e-15
                            && c.feature_index < prev.feature_index)
                }
            };
            if replace {
                best = Some(c);
            }
        }
    }

    let Some(split) = best else {
        return make_leaf(nodes);
    };

    // Stable deterministic partition preserving ascending `sample_idx` order.
    let feat_vals = &ds.train_x[split.feature_index];
    scratch.part_left.clear();
    scratch.part_right.clear();
    for &item in samples.iter() {
        if feat_vals[item.0] <= split.threshold {
            scratch.part_left.push(item);
        } else {
            scratch.part_right.push(item);
        }
    }
    let split_pos = scratch.part_left.len();
    if split_pos == 0 || split_pos == samples.len() {
        return make_leaf(nodes);
    }
    samples[..split_pos].copy_from_slice(&scratch.part_left);
    samples[split_pos..].copy_from_slice(&scratch.part_right);

    if tree_total_w > 0.0 {
        tree_importance[split.feature_index] += (split.weighted_gain / tree_total_w).max(0.0);
    }

    let my_idx = nodes.len();
    nodes.push(TreeNode::Leaf {
        probabilities: Vec::new(),
    });
    let (left_slice, right_slice) = samples.split_at_mut(split_pos);
    let left_idx = build_tree_node(
        left_slice,
        depth + 1,
        ds,
        tree_total_w,
        rng,
        nodes,
        tree_importance,
        scratch,
    );
    let right_idx = build_tree_node(
        right_slice,
        depth + 1,
        ds,
        tree_total_w,
        rng,
        nodes,
        tree_importance,
        scratch,
    );

    nodes[my_idx] = TreeNode::Split {
        feature_index: split.feature_index,
        threshold: split.threshold,
        left: left_idx,
        right: right_idx,
    };
    my_idx
}

#[inline]
fn traverse_tree<'a>(tree: &'a DecisionTree, features: &[f32]) -> &'a [f32] {
    let mut idx = 0usize;
    loop {
        match &tree.nodes[idx] {
            TreeNode::Split {
                feature_index,
                threshold,
                left,
                right,
            } => {
                idx = if features[*feature_index] <= *threshold {
                    *left
                } else {
                    *right
                };
            }
            TreeNode::Leaf { probabilities } => return probabilities,
        }
    }
}

fn collect_samples_from_mask(
    brush_mask: &[u8],
    width: usize,
    height: usize,
) -> EngineResult<Vec<(usize, u8)>> {
    let n = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("dimension overflow".into()))?;
    if brush_mask.len() != n {
        return Err(EngineError::DimensionMismatch {
            expected: n.to_string(),
            actual: brush_mask.len().to_string(),
        });
    }
    let mut out = Vec::new();
    for (idx, &lbl) in brush_mask.iter().enumerate() {
        if lbl != 0 {
            out.push((idx, lbl));
        }
    }
    Ok(out)
}

fn collect_samples_from_list(
    samples: &[BrushSample],
    width: usize,
    height: usize,
) -> EngineResult<Vec<(usize, u8)>> {
    // Deduplicate identical (x, y) pixel coordinates (last-write-wins, matching mask painting)
    // before OOB bootstrap splits so overlapping brush strokes never leak the same pixel across
    // in-bag training and out-of-bag validation folds.
    let mut by_pix: BTreeMap<usize, (usize, u8)> = BTreeMap::new();
    for (i, s) in samples.iter().enumerate() {
        if s.class_id == 0 {
            return Err(EngineError::InvalidInput(format!(
                "sample {i} has class_id 0 (reserved for unlabeled pixels)"
            )));
        }
        if s.x >= width || s.y >= height {
            return Err(EngineError::InvalidInput(format!(
                "sample {i} coordinate ({}, {}) is outside {width}x{height}",
                s.x, s.y
            )));
        }
        let pix = s.y * width + s.x;
        by_pix
            .entry(pix)
            .and_modify(|entry| entry.1 = s.class_id)
            .or_insert((i, s.class_id));
    }
    let mut ordered: Vec<(usize, usize, u8)> = by_pix
        .into_iter()
        .map(|(pix, (first_pos, cid))| (first_pos, pix, cid))
        .collect();
    ordered.sort_by_key(|&(first_pos, _, _)| first_pos);
    Ok(ordered
        .into_iter()
        .map(|(_, pix, cid)| (pix, cid))
        .collect())
}

fn extract_sparse_training_features(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    labeled_pixels: &[(usize, u8)],
    config: &FeatureConfig,
    norms: &[ChannelNormalization],
    descriptors: &[FeatureDescriptor],
) -> Vec<Vec<f32>> {
    let num_features = descriptors.len();
    let num_samples = labeled_pixels.len();
    let mut train_x: Vec<Vec<f32>> = (0..num_features)
        .map(|_| vec![0.0_f32; num_samples])
        .collect();

    // Group labeled samples by tile so untouched tiles incur zero compute and peak memory
    // stays O(num_samples * F) + ~6 MiB tile scratch regardless of image size.
    type TileSampleEntries = Vec<(usize, usize, usize)>;
    let mut by_tile: BTreeMap<(usize, usize), TileSampleEntries> = BTreeMap::new();
    for (s_idx, &(pix_idx, _)) in labeled_pixels.iter().enumerate() {
        let y = pix_idx / width;
        let x = pix_idx % width;
        let ty = y / STREAM_TILE_DIM;
        let tx = x / STREAM_TILE_DIM;
        by_tile.entry((ty, tx)).or_default().push((s_idx, y, x));
    }

    let kernels: Vec<(f64, GaussianKernels1D)> = config
        .sigmas
        .iter()
        .map(|&s| (s, build_gaussian_kernels(s)))
        .collect();
    let halo = max_filter_halo(&kernels, config);
    let mut scratch = TileFeatureScratch::new();
    let mut tile_planes: Vec<Vec<f32>> = vec![Vec::new(); num_features];

    for ((ty, tx), entries) in by_tile {
        let y0 = ty * STREAM_TILE_DIM;
        let y1 = (y0 + STREAM_TILE_DIM).min(height);
        let x0 = tx * STREAM_TILE_DIM;
        let x1 = (x0 + STREAM_TILE_DIM).min(width);
        let core_w = x1 - x0;
        extract_tile_features(
            channels,
            width,
            height,
            x0,
            y0,
            x1,
            y1,
            halo,
            config,
            norms,
            &kernels,
            &mut scratch,
            &mut tile_planes,
        );
        for &(s_idx, gy, gx) in &entries {
            let local_idx = (gy - y0) * core_w + (gx - x0);
            for f in 0..num_features {
                train_x[f][s_idx] = tile_planes[f][local_idx];
            }
        }
    }

    train_x
}

fn train_on_feature_matrix(
    num_channels: usize,
    descriptors: &[FeatureDescriptor],
    channel_norms: &[ChannelNormalization],
    train_x: Vec<Vec<f32>>,
    labeled_pixels: &[(usize, u8)],
    params: &PixelClassifierParams,
) -> EngineResult<TrainingResult> {
    if labeled_pixels.is_empty() {
        return Err(EngineError::EmptyData(
            "no labeled brush samples provided".into(),
        ));
    }

    let mut class_set = BTreeSet::new();
    for &(_, cid) in labeled_pixels {
        if cid == 0 {
            return Err(EngineError::InvalidInput(
                "class_id 0 is reserved for unlabeled pixels".into(),
            ));
        }
        class_set.insert(cid);
    }
    let class_ids: Vec<u8> = class_set.into_iter().collect();
    if class_ids.len() < 2 {
        return Err(EngineError::InvalidInput(format!(
            "at least 2 distinct labeled classes are required, found {}",
            class_ids.len()
        )));
    }

    let num_classes = class_ids.len();
    let mut id_to_idx = [u8::MAX; 256];
    for (c_idx, &cid) in class_ids.iter().enumerate() {
        id_to_idx[usize::from(cid)] = c_idx as u8;
    }

    let num_samples = labeled_pixels.len();
    let mut sample_classes = Vec::with_capacity(num_samples);
    let mut class_counts = vec![0usize; num_classes];
    for &(_, cid) in labeled_pixels {
        let c_idx = usize::from(id_to_idx[usize::from(cid)]);
        sample_classes.push(c_idx);
        class_counts[c_idx] += 1;
    }

    let class_weights: Vec<f64> = match params.class_weight {
        ClassWeightMode::Uniform => vec![1.0; num_classes],
        ClassWeightMode::Balanced => class_counts
            .iter()
            .map(|&cnt| (num_samples as f64) / ((num_classes * cnt) as f64))
            .collect(),
    };

    let num_features = descriptors.len();
    let bins: Vec<QuantileFeatureBins> = train_x.iter().map(|v| build_quantile_bins(v)).collect();

    let default_m_try = (det_floor(det_sqrt(num_features as f64)) as usize).clamp(1, num_features);
    let m_try = params
        .max_features
        .map(|mf| mf.clamp(1, num_features))
        .unwrap_or(default_m_try);

    let ds = TrainingDataset {
        num_features,
        num_classes,
        train_x: &train_x,
        bins: &bins,
        sample_classes: &sample_classes,
        class_weights: &class_weights,
        max_depth: params.max_depth,
        min_samples_leaf: params.min_samples_leaf,
        m_try,
    };

    let mut rng = deterministic_rng(params.seed);
    let mut trees = Vec::with_capacity(params.num_trees);
    let mut feature_importances = vec![0.0_f64; num_features];
    let mut tree_importance = vec![0.0_f64; num_features];
    let mut scratch = TreeBuilderScratch::new(num_features, num_classes);

    let mut boot_counts = vec![0u32; num_samples];
    let mut in_bag: Vec<(usize, u32)> = Vec::with_capacity(num_samples);
    let mut oob_prob_sum = vec![0.0_f64; num_samples * num_classes];
    let mut oob_vote_count = vec![0u32; num_samples];
    let mut sample_feat_buf = vec![0.0_f32; num_features];

    for _ in 0..params.num_trees {
        boot_counts.fill(0);
        for _ in 0..num_samples {
            let draw = next_u64_below(&mut rng, num_samples as u64) as usize;
            boot_counts[draw] += 1;
        }

        in_bag.clear();
        let mut tree_total_w = 0.0_f64;
        for (i, &mult) in boot_counts.iter().enumerate() {
            if mult > 0 {
                in_bag.push((i, mult));
                tree_total_w += (mult as f64) * class_weights[sample_classes[i]];
            }
        }

        tree_importance.fill(0.0);

        let mut nodes = Vec::with_capacity(64);
        build_tree_node(
            &mut in_bag,
            0,
            &ds,
            tree_total_w,
            &mut rng,
            &mut nodes,
            &mut tree_importance,
            &mut scratch,
        );
        let tree = DecisionTree { nodes };

        for f in 0..num_features {
            feature_importances[f] += tree_importance[f];
        }

        // Accumulate true Out-of-Bag predictions for samples excluded from this bootstrap draw.
        for (i, &mult) in boot_counts.iter().enumerate() {
            if mult == 0 {
                for f in 0..num_features {
                    sample_feat_buf[f] = train_x[f][i];
                }
                let probs = traverse_tree(&tree, &sample_feat_buf);
                let base = i * num_classes;
                for c in 0..num_classes {
                    oob_prob_sum[base + c] += f64::from(probs[c]);
                }
                oob_vote_count[i] += 1;
            }
        }

        trees.push(tree);
    }

    // Normalize feature importances to sum to 1.0 when splits occurred.
    let mut imp_sum = NeumaierSum::new();
    imp_sum.add_slice(&feature_importances);
    let total_imp = imp_sum.total();
    if total_imp > 0.0 {
        let inv = 1.0 / total_imp;
        for v in &mut feature_importances {
            *v *= inv;
        }
    }

    // Compute OOB accuracy, confusion matrix, and per-class precision/recall/F1.
    let mut confusion = vec![vec![0usize; num_classes]; num_classes];
    let mut oob_evaluated = 0usize;
    let mut oob_correct = 0usize;
    for i in 0..num_samples {
        if oob_vote_count[i] == 0 {
            continue;
        }
        let base = i * num_classes;
        let mut best_c = 0usize;
        let mut best_p = oob_prob_sum[base];
        for c in 1..num_classes {
            let p = oob_prob_sum[base + c];
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }
        let true_c = sample_classes[i];
        confusion[true_c][best_c] += 1;
        oob_evaluated += 1;
        if best_c == true_c {
            oob_correct += 1;
        }
    }
    let oob_accuracy = if oob_evaluated > 0 {
        (oob_correct as f64) / (oob_evaluated as f64)
    } else {
        0.0
    };

    let mut per_class = Vec::with_capacity(num_classes);
    for c in 0..num_classes {
        let tp = confusion[c][c];
        let row_sum: usize = confusion[c].iter().sum();
        let col_sum: usize = (0..num_classes).map(|r| confusion[r][c]).sum();
        let precision = if col_sum > 0 {
            (tp as f64) / (col_sum as f64)
        } else {
            0.0
        };
        let recall = if row_sum > 0 {
            (tp as f64) / (row_sum as f64)
        } else {
            0.0
        };
        let f1 = if precision + recall > 0.0 {
            (2.0 * precision * recall) / (precision + recall)
        } else {
            0.0
        };
        per_class.push(ClassDiagnostics {
            class_id: class_ids[c],
            train_sample_count: class_counts[c],
            oob_sample_count: row_sum,
            oob_precision: precision,
            oob_recall: recall,
            oob_f1: f1,
        });
    }

    let model = TrainedPixelClassifier {
        schema_version: SCHEMA_VERSION,
        num_channels,
        class_ids: class_ids.clone(),
        feature_config: params.features.clone(),
        feature_descriptors: descriptors.to_vec(),
        channel_norms: channel_norms.to_vec(),
        num_trees: params.num_trees,
        max_depth: params.max_depth,
        min_samples_leaf: params.min_samples_leaf,
        max_features_used: m_try,
        class_weight: params.class_weight,
        seed: params.seed,
        trees,
    };

    let diagnostics = ClassifierDiagnostics {
        total_train_samples: num_samples,
        oob_evaluated_samples: oob_evaluated,
        oob_accuracy,
        class_ids,
        confusion_matrix: confusion,
        per_class,
        feature_importances,
        feature_descriptors: descriptors.to_vec(),
    };

    Ok(TrainingResult { model, diagnostics })
}

fn train_on_feature_stack(
    stack: &FeatureStack,
    labeled_pixels: &[(usize, u8)],
    params: &PixelClassifierParams,
) -> EngineResult<TrainingResult> {
    let num_features = stack.num_features();
    let num_samples = labeled_pixels.len();
    let mut train_x: Vec<Vec<f32>> = Vec::with_capacity(num_features);
    for plane in &stack.planes {
        let mut col = Vec::with_capacity(num_samples);
        for &(pix_idx, _) in labeled_pixels {
            col.push(plane[pix_idx]);
        }
        train_x.push(col);
    }
    train_on_feature_matrix(
        stack.num_channels,
        &stack.descriptors,
        &stack.channel_norms,
        train_x,
        labeled_pixels,
        params,
    )
}

fn predict_on_feature_stack(
    model: &TrainedPixelClassifier,
    stack: &FeatureStack,
) -> PredictionResult {
    let n = stack.width * stack.height;
    let num_features = stack.num_features();
    let num_classes = model.class_ids.len();

    let mut class_map = vec![0u8; n];
    let mut probabilities = vec![0.0_f32; num_classes * n];
    let mut feat_buf = vec![0.0_f32; num_features];
    let mut prob_acc = vec![0.0_f64; num_classes];

    for pix in 0..n {
        for f in 0..num_features {
            feat_buf[f] = stack.planes[f][pix];
        }
        prob_acc.fill(0.0);
        for tree in &model.trees {
            let leaf_probs = traverse_tree(tree, &feat_buf);
            for c in 0..num_classes {
                prob_acc[c] += f64::from(leaf_probs[c]);
            }
        }

        let mut sum = 0.0_f64;
        let mut best_c = 0usize;
        let mut best_p = prob_acc[0];
        for (c, &p) in prob_acc.iter().enumerate() {
            sum += p;
            if p > best_p {
                best_p = p;
                best_c = c;
            }
        }

        class_map[pix] = model.class_ids[best_c];
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for c in 0..num_classes {
                probabilities[c * n + pix] = (prob_acc[c] * inv) as f32;
            }
        } else {
            let uniform = (1.0 / (num_classes as f64)) as f32;
            for c in 0..num_classes {
                probabilities[c * n + pix] = uniform;
            }
        }
    }

    PredictionResult {
        width: stack.width,
        height: stack.height,
        class_ids: model.class_ids.clone(),
        class_map,
        probabilities,
    }
}

/// Streaming tiled inference: never materializes a full-image `FeatureStack`, keeping peak
/// temporary memory constant (~4–10 MiB) even on multi-megapixel multiplex slides while
/// remaining 0-bit identical to full-stack prediction.
fn predict_pixel_classifier_streaming(
    model: &TrainedPixelClassifier,
    channels: &[&[f64]],
    width: usize,
    height: usize,
    effective_norms: &[ChannelNormalization],
) -> EngineResult<PredictionResult> {
    let n = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput(format!("dimension overflow {width}x{height}")))?;
    let num_features = model.num_features();
    let num_classes = model.class_ids.len();
    let prob_len = num_classes
        .checked_mul(n)
        .ok_or_else(|| EngineError::InvalidInput("probability buffer size overflow".into()))?;

    let mut class_map = vec![0u8; n];
    let mut probabilities = vec![0.0_f32; prob_len];
    let mut feat_buf = vec![0.0_f32; num_features];
    let mut prob_acc = vec![0.0_f64; num_classes];

    let kernels: Vec<(f64, GaussianKernels1D)> = model
        .feature_config
        .sigmas
        .iter()
        .map(|&s| (s, build_gaussian_kernels(s)))
        .collect();
    let halo = max_filter_halo(&kernels, &model.feature_config);
    let mut scratch = TileFeatureScratch::new();
    let mut tile_planes: Vec<Vec<f32>> = vec![Vec::new(); num_features];

    let mut y0 = 0usize;
    while y0 < height {
        let y1 = (y0 + STREAM_TILE_DIM).min(height);
        let core_h = y1 - y0;
        let mut x0 = 0usize;
        while x0 < width {
            let x1 = (x0 + STREAM_TILE_DIM).min(width);
            let core_w = x1 - x0;
            extract_tile_features(
                channels,
                width,
                height,
                x0,
                y0,
                x1,
                y1,
                halo,
                &model.feature_config,
                effective_norms,
                &kernels,
                &mut scratch,
                &mut tile_planes,
            );
            for cy in 0..core_h {
                let full_row = (y0 + cy) * width + x0;
                let local_row = cy * core_w;
                for cx in 0..core_w {
                    let lidx = local_row + cx;
                    for f in 0..num_features {
                        feat_buf[f] = tile_planes[f][lidx];
                    }
                    prob_acc.fill(0.0);
                    for tree in &model.trees {
                        let leaf_probs = traverse_tree(tree, &feat_buf);
                        for c in 0..num_classes {
                            prob_acc[c] += f64::from(leaf_probs[c]);
                        }
                    }
                    let mut sum = 0.0_f64;
                    let mut best_c = 0usize;
                    let mut best_p = prob_acc[0];
                    for (c, &p) in prob_acc.iter().enumerate() {
                        sum += p;
                        if p > best_p {
                            best_p = p;
                            best_c = c;
                        }
                    }
                    let pix = full_row + cx;
                    class_map[pix] = model.class_ids[best_c];
                    if sum > 0.0 {
                        let inv = 1.0 / sum;
                        for c in 0..num_classes {
                            probabilities[c * n + pix] = (prob_acc[c] * inv) as f32;
                        }
                    } else {
                        let uniform = (1.0 / (num_classes as f64)) as f32;
                        for c in 0..num_classes {
                            probabilities[c * n + pix] = uniform;
                        }
                    }
                }
            }
            x0 = x1;
        }
        y0 = y1;
    }

    Ok(PredictionResult {
        width,
        height,
        class_ids: model.class_ids.clone(),
        class_map,
        probabilities,
    })
}

fn train_streaming_from_labeled(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    labeled: &[(usize, u8)],
    params: &PixelClassifierParams,
) -> EngineResult<TrainingResult> {
    let descriptors = describe_features(channels.len(), &params.features)?;
    let norms = compute_channel_norms(channels);
    let train_x = extract_sparse_training_features(
        channels,
        width,
        height,
        labeled,
        &params.features,
        &norms,
        &descriptors,
    );
    train_on_feature_matrix(
        channels.len(),
        &descriptors,
        &norms,
        train_x,
        labeled,
        params,
    )
}

fn train_and_predict_from_labeled(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    labeled: &[(usize, u8)],
    params: &PixelClassifierParams,
) -> EngineResult<TrainAndPredictResult> {
    let est_bytes =
        estimate_feature_stack_peak_bytes(channels.len(), width, height, &params.features)
            .unwrap_or(usize::MAX);
    if est_bytes <= SINGLE_PASS_STACK_LIMIT_BYTES {
        let stack = extract_features(channels, width, height, &params.features)?;
        let trained = train_on_feature_stack(&stack, labeled, params)?;
        let prediction = predict_on_feature_stack(&trained.model, &stack);
        Ok(TrainAndPredictResult {
            model: trained.model,
            diagnostics: trained.diagnostics,
            prediction,
        })
    } else {
        let trained = train_streaming_from_labeled(channels, width, height, labeled, params)?;
        let prediction = predict_pixel_classifier_streaming(
            &trained.model,
            channels,
            width,
            height,
            &trained.model.channel_norms,
        )?;
        Ok(TrainAndPredictResult {
            model: trained.model,
            diagnostics: trained.diagnostics,
            prediction,
        })
    }
}

// ---------------------------------------------------------------------------
// Public Training & Inference Entrypoints
// ---------------------------------------------------------------------------

/// Train a deterministic Random Forest pixel classifier from a 2D brush stroke mask
/// (`0` = unlabeled, `1..=255` = class label).
pub fn train_pixel_classifier_from_mask(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    brush_mask: &[u8],
    params: &PixelClassifierParams,
) -> EngineResult<TrainingResult> {
    validate_channels(channels, width, height)?;
    validate_params(params)?;
    let labeled = collect_samples_from_mask(brush_mask, width, height)?;
    if labeled.is_empty() {
        return Err(EngineError::EmptyData(
            "no labeled brush strokes found in mask".into(),
        ));
    }
    train_streaming_from_labeled(channels, width, height, &labeled, params)
}

/// Train a deterministic Random Forest pixel classifier from explicit `(x, y, class_id)` samples.
pub fn train_pixel_classifier_from_samples(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    samples: &[BrushSample],
    params: &PixelClassifierParams,
) -> EngineResult<TrainingResult> {
    validate_channels(channels, width, height)?;
    validate_params(params)?;
    let labeled = collect_samples_from_list(samples, width, height)?;
    if labeled.is_empty() {
        return Err(EngineError::EmptyData(
            "no labeled brush samples provided".into(),
        ));
    }
    train_streaming_from_labeled(channels, width, height, &labeled, params)
}

/// Single-pass feature extraction + training + full-image prediction from a brush stroke mask.
/// Uses single-pass stacks for small interactive tiles and switches automatically to bounded-memory
/// halo-tiled streaming for large multi-channel images.
pub fn train_and_predict_from_mask(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    brush_mask: &[u8],
    params: &PixelClassifierParams,
) -> EngineResult<TrainAndPredictResult> {
    validate_channels(channels, width, height)?;
    validate_params(params)?;
    let labeled = collect_samples_from_mask(brush_mask, width, height)?;
    if labeled.is_empty() {
        return Err(EngineError::EmptyData(
            "no labeled brush strokes found in mask".into(),
        ));
    }
    train_and_predict_from_labeled(channels, width, height, &labeled, params)
}

/// Single-pass feature extraction + training + full-image prediction from explicit samples.
pub fn train_and_predict_from_samples(
    channels: &[&[f64]],
    width: usize,
    height: usize,
    samples: &[BrushSample],
    params: &PixelClassifierParams,
) -> EngineResult<TrainAndPredictResult> {
    validate_channels(channels, width, height)?;
    validate_params(params)?;
    let labeled = collect_samples_from_list(samples, width, height)?;
    if labeled.is_empty() {
        return Err(EngineError::EmptyData(
            "no labeled brush samples provided".into(),
        ));
    }
    train_and_predict_from_labeled(channels, width, height, &labeled, params)
}

/// Predict full-image class labels and per-class probability maps using a trained classifier
/// with bounded-memory tiled feature streaming and automatic brightfield exposure / bit-depth
/// normalization alignment.
pub fn predict_pixel_classifier(
    model: &TrainedPixelClassifier,
    channels: &[&[f64]],
    width: usize,
    height: usize,
) -> EngineResult<PredictionResult> {
    model.validate()?;
    validate_channels(channels, width, height)?;
    if channels.len() != model.num_channels {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{} channel(s)", model.num_channels),
            actual: format!("{} channel(s)", channels.len()),
        });
    }
    let effective_norms = resolve_effective_channel_norms(channels, &model.channel_norms);
    predict_pixel_classifier_streaming(model, channels, width, height, &effective_norms)
}

#[cfg(test)]
mod unit_tests {
    use super::*;

    #[test]
    fn gaussian_derivative_kernels_differentiate_polynomials_exactly() {
        for &sigma in &[0.5, 1.0, 2.0, 4.0] {
            let k = build_gaussian_kernels(sigma);
            let mut sum0 = k.d0[0];
            let mut sum_d1_x = 0.0;
            let mut sum_d2 = k.d2[0];
            let mut sum_d2_x2 = 0.0;
            let radius = k.d0.len() - 1;
            for i in 1..=radius {
                let x = i as f64;
                sum0 += 2.0 * k.d0[i];
                sum_d1_x += 2.0 * x * k.d1[i];
                sum_d2 += 2.0 * k.d2[i];
                sum_d2_x2 += x * x * k.d2[i];
            }
            assert!((sum0 - 1.0).abs() < 1e-12, "d0 sum failed at sigma={sigma}");
            assert!(
                (sum_d1_x - 1.0).abs() < 1e-12,
                "d1 ramp failed at sigma={sigma}"
            );
            assert!(sum_d2.abs() < 1e-12, "d2 DC gain non-zero at sigma={sigma}");
            assert!(
                (sum_d2_x2 - 1.0).abs() < 1e-12,
                "d2 quadratic failed at sigma={sigma}"
            );
        }
    }

    #[test]
    fn hessian_eigenvalues_satisfy_trace_and_determinant_identities() {
        let w = 32;
        let h = 32;
        let mut img = vec![0.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = (x as f64) - 16.0;
                let dy = (y as f64) - 16.0;
                img[y * w + x] = 100.0 * det_exp(-(dx * dx / 18.0 + dy * dy / 8.0));
            }
        }
        let cfg = FeatureConfig {
            sigmas: vec![1.5],
            include_raw: false,
            include_sobel: false,
            include_gaussian: false,
            include_gradient: false,
            include_log: true,
            include_hessian: true,
            include_local_std: false,
        };
        let stack = extract_features(&[&img], w, h, &cfg).expect("extract features");
        assert_eq!(stack.num_features(), 5); // log, l1, l2, trace, det
        let log_p = &stack.planes[0];
        let l1 = &stack.planes[1];
        let l2 = &stack.planes[2];
        let tr = &stack.planes[3];
        let det = &stack.planes[4];
        for i in 0..(w * h) {
            assert!(l1[i] >= l2[i] - 1e-6);
            assert!(((l1[i] + l2[i]) - tr[i]).abs() < 1e-4);
            assert!((log_p[i] - tr[i]).abs() < 1e-4);
            assert!(((l1[i] * l2[i]) - det[i]).abs() < 1e-3);
        }
    }

    #[test]
    fn test_pixel_classifier_preflight_budget_rejects_oversized() {
        let cfg = FeatureConfig::default();
        // 4096 x 4096 x 3 channels x 26 features x 4 bytes > 1 GiB peak budget
        let err = check_feature_stack_budget(3, 4096, 4096, &cfg, MAX_FEATURE_STACK_BYTES);
        assert!(
            err.is_err(),
            "oversized image feature stack must fail preflight budget check cleanly"
        );
        // Tiny 16 x 16 image passes preflight cleanly
        assert!(check_feature_stack_budget(1, 16, 16, &cfg, MAX_FEATURE_STACK_BYTES).is_ok());
    }
}
