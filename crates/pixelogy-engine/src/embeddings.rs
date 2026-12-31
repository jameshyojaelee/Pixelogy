//! Pure-Rust, `#![forbid(unsafe_code)]`, `ChaCha8Rng` + `libm`-deterministic
//! **Tissue Patch Embeddings, 1-Click Morphology Search ("Find Similar Tissue"),
//! 3-Channel PCA Embedding Maps, k-Means Clustering, and Slide-Level Attention-MIL**.
//!
//! Works identically across Desktop, WebGPU WASM, and Slurm HPC (`pixelogy-hpc`) on both
//! 3-channel brightfield histology (H&E / IHC) AND 1..N-channel fluorescence / multiplex IF
//! slides, with optional external ONNX deep-encoder embeddings.

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_exp, det_ln, det_sqrt, deterministic_rng, deterministic_shuffle, next_f64_unit,
    next_u64_below, percentile_f64, NeumaierSum,
};

const MAX_PATCH_DIM: usize = 256;
const MIN_PATCH_DIM: usize = 4;
const MAX_CLUSTERS: usize = 32;
const MAX_MIL_EPOCHS: usize = 400;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchEmbeddingRecord {
    pub patch_index: usize,
    pub grid_x: usize,
    pub grid_y: usize,
    pub x_px: usize,
    pub y_px: usize,
    pub width_px: usize,
    pub height_px: usize,
    pub is_tissue: bool,
    pub embedding: Vec<f32>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchEmbeddingGrid {
    pub image_width: usize,
    pub image_height: usize,
    pub channels: usize,
    pub patch_size: usize,
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub embedding_dim: usize,
    pub tissue_patch_count: usize,
    pub modality: String,
    pub patches: Vec<PatchEmbeddingRecord>,
}

impl PatchEmbeddingGrid {
    /// Validate structural invariants of a (possibly deserialized) patch embedding grid.
    pub fn validate(&self) -> EngineResult<()> {
        if self.patch_size == 0 {
            return Err(EngineError::InvalidInput(
                "PatchEmbeddingGrid: patch_size must be >= 1".to_string(),
            ));
        }
        if self.image_width == 0 || self.image_height == 0 || self.channels == 0 {
            return Err(EngineError::InvalidInput(
                "PatchEmbeddingGrid: image dimensions and channel count must be >= 1".to_string(),
            ));
        }
        if self.grid_cols == 0 || self.grid_rows == 0 || self.embedding_dim == 0 {
            return Err(EngineError::InvalidInput(
                "PatchEmbeddingGrid: grid_cols, grid_rows, and embedding_dim must be >= 1"
                    .to_string(),
            ));
        }
        let expected_patches = self.grid_cols.checked_mul(self.grid_rows).ok_or_else(|| {
            EngineError::InvalidInput("PatchEmbeddingGrid: grid dimensions overflow".to_string())
        })?;
        if self.patches.len() != expected_patches {
            return Err(EngineError::DimensionMismatch {
                expected: expected_patches.to_string(),
                actual: self.patches.len().to_string(),
            });
        }
        for (idx, p) in self.patches.iter().enumerate() {
            if p.patch_index != idx {
                return Err(EngineError::InvalidInput(format!(
                    "PatchEmbeddingGrid: patch at position {idx} has mismatched patch_index {}",
                    p.patch_index
                )));
            }
            if p.embedding.len() != self.embedding_dim {
                return Err(EngineError::DimensionMismatch {
                    expected: self.embedding_dim.to_string(),
                    actual: p.embedding.len().to_string(),
                });
            }
            if p.embedding.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::InvalidInput(format!(
                    "PatchEmbeddingGrid: patch {idx} contains non-finite embedding values"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PatchSimilarityMatch {
    pub patch_index: usize,
    pub grid_x: usize,
    pub grid_y: usize,
    pub x_px: usize,
    pub y_px: usize,
    pub similarity: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SimilarTissueResult {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub patch_size: usize,
    pub query_patch_indices: Vec<usize>,
    pub negative_patch_indices: Vec<usize>,
    /// Row-major `grid_cols * grid_rows` normalized similarity score in `[0.0, 1.0]` (`0.0` for background).
    pub heatmap: Vec<f32>,
    /// Raw cosine similarity in `[-1.0, 1.0]` for every patch.
    pub cosine_scores: Vec<f32>,
    pub top_matches: Vec<PatchSimilarityMatch>,
    pub mean_tissue_similarity: f64,
    pub high_similarity_fraction: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmbeddingPcaMap {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub patch_size: usize,
    /// Row-major RGB bytes (`grid_cols * grid_rows * 3`) mapping PC1->R, PC2->G, PC3->B.
    pub rgb_bytes: Vec<u8>,
    pub explained_variance_ratio: [f64; 3],
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TissueClusterSummary {
    pub cluster_id: usize,
    pub patch_count: usize,
    pub fraction_of_tissue: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TissueClusterResult {
    pub grid_cols: usize,
    pub grid_rows: usize,
    pub patch_size: usize,
    pub k: usize,
    /// Row-major cluster assignment (`-1` for background glass, `0..k` for tissue clusters).
    pub labels: Vec<i32>,
    pub summaries: Vec<TissueClusterSummary>,
    pub mean_intra_cosine: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SlideEmbeddingBag {
    pub slide_id: String,
    pub label: usize,
    pub patch_embeddings: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct AttentionMilConfig {
    pub hidden_dim: usize,
    pub epochs: usize,
    pub learning_rate: f64,
    pub l2_reg: f64,
    pub seed: u64,
}

impl Default for AttentionMilConfig {
    fn default() -> Self {
        Self {
            hidden_dim: 16,
            epochs: 80,
            learning_rate: 0.08,
            l2_reg: 1e-3,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainedAttentionMil {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub num_classes: usize,
    /// Optional external class label mapping (length `num_classes`, sorted ascending).
    /// When empty (legacy JSON), internal indices `0..num_classes` map to themselves.
    #[serde(default)]
    pub class_labels: Vec<usize>,
    /// `hidden_dim * input_dim` row-major projection matrix `V`.
    pub v_weights: Vec<f64>,
    pub v_bias: Vec<f64>,
    /// `hidden_dim` attention scoring vector `w`.
    pub attn_weights: Vec<f64>,
    /// `num_classes * input_dim` row-major classifier weights `U`.
    pub cls_weights: Vec<f64>,
    pub cls_bias: Vec<f64>,
}

impl TrainedAttentionMil {
    /// Validate dimensions and finiteness of a (possibly deserialized) Attention-MIL model.
    pub fn validate(&self) -> EngineResult<()> {
        if self.input_dim == 0 || self.hidden_dim == 0 || self.num_classes < 2 {
            return Err(EngineError::InvalidInput(
                "TrainedAttentionMil: input_dim >= 1, hidden_dim >= 1, and num_classes >= 2 are required".to_string(),
            ));
        }
        let expected_v = self.hidden_dim.checked_mul(self.input_dim).ok_or_else(|| {
            EngineError::InvalidInput("TrainedAttentionMil: v_weights size overflow".to_string())
        })?;
        if self.v_weights.len() != expected_v {
            return Err(EngineError::DimensionMismatch {
                expected: expected_v.to_string(),
                actual: self.v_weights.len().to_string(),
            });
        }
        if self.v_bias.len() != self.hidden_dim {
            return Err(EngineError::DimensionMismatch {
                expected: self.hidden_dim.to_string(),
                actual: self.v_bias.len().to_string(),
            });
        }
        if self.attn_weights.len() != self.hidden_dim {
            return Err(EngineError::DimensionMismatch {
                expected: self.hidden_dim.to_string(),
                actual: self.attn_weights.len().to_string(),
            });
        }
        let expected_cls = self
            .num_classes
            .checked_mul(self.input_dim)
            .ok_or_else(|| {
                EngineError::InvalidInput(
                    "TrainedAttentionMil: cls_weights size overflow".to_string(),
                )
            })?;
        if self.cls_weights.len() != expected_cls {
            return Err(EngineError::DimensionMismatch {
                expected: expected_cls.to_string(),
                actual: self.cls_weights.len().to_string(),
            });
        }
        if self.cls_bias.len() != self.num_classes {
            return Err(EngineError::DimensionMismatch {
                expected: self.num_classes.to_string(),
                actual: self.cls_bias.len().to_string(),
            });
        }
        if !self.class_labels.is_empty() {
            if self.class_labels.len() != self.num_classes {
                return Err(EngineError::DimensionMismatch {
                    expected: self.num_classes.to_string(),
                    actual: self.class_labels.len().to_string(),
                });
            }
            let unique: std::collections::BTreeSet<usize> =
                self.class_labels.iter().copied().collect();
            if unique.len() != self.class_labels.len() {
                return Err(EngineError::InvalidInput(
                    "TrainedAttentionMil: duplicate entries in class_labels".to_string(),
                ));
            }
        }
        if self.v_weights.iter().any(|v| !v.is_finite())
            || self.v_bias.iter().any(|v| !v.is_finite())
            || self.attn_weights.iter().any(|v| !v.is_finite())
            || self.cls_weights.iter().any(|v| !v.is_finite())
            || self.cls_bias.iter().any(|v| !v.is_finite())
        {
            return Err(EngineError::InvalidInput(
                "TrainedAttentionMil: model weights and biases must be finite".to_string(),
            ));
        }
        Ok(())
    }

    fn external_label_for(&self, internal_idx: usize) -> usize {
        if self.class_labels.len() == self.num_classes {
            self.class_labels[internal_idx]
        } else {
            internal_idx
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MilSlidePrediction {
    pub slide_id: String,
    pub predicted_class: usize,
    pub probabilities: Vec<f64>,
    pub patch_attention: Vec<f32>,
    pub top_patch_indices: Vec<usize>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MilTrainingReport {
    pub model: TrainedAttentionMil,
    pub num_slides: usize,
    pub num_classes: usize,
    #[serde(default)]
    pub class_labels: Vec<usize>,
    pub train_accuracy: f64,
    pub cv_accuracy: Option<f64>,
    pub cv_balanced_accuracy: Option<f64>,
    pub cv_confusion_matrix: Vec<Vec<usize>>,
    pub final_loss: f64,
    pub ruo_notice: String,
}

fn l2_normalize_f32(vec: &mut [f32]) {
    let mut sum = NeumaierSum::new();
    for v in vec.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
        let vf = f64::from(*v);
        sum.add(vf * vf);
    }
    let norm = det_sqrt(sum.total());
    if norm > 1e-12 {
        let inv = (1.0 / norm) as f32;
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

/// Exact inverse of the L2-normalized Ruifrok & Johnston (2001) H&E stain matrix
/// `M = [Hematoxylin, Eosin, Residual]` (columns in optical-density RGB space), so
/// `c = M^{-1} * OD` yields true Beer–Lambert deconvolved stain concentrations without
/// forward-projection cross-bleed.
fn ruifrok_he_inverse_matrix() -> [[f64; 3]; 3] {
    let raw_cols: [[f64; 3]; 3] = [
        [0.650, 0.704, 0.286], // Hematoxylin
        [0.072, 0.990, 0.105], // Eosin
        [0.268, 0.570, 0.776], // Residual
    ];
    let mut m = [[0.0_f64; 3]; 3]; // m[rgb_row][stain_col]
    for col in 0..3 {
        let v = raw_cols[col];
        let n = det_sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
        for row in 0..3 {
            m[row][col] = v[row] / n;
        }
    }
    let c00 = m[1][1] * m[2][2] - m[1][2] * m[2][1];
    let c01 = -(m[1][0] * m[2][2] - m[1][2] * m[2][0]);
    let c02 = m[1][0] * m[2][1] - m[1][1] * m[2][0];
    let c10 = -(m[0][1] * m[2][2] - m[0][2] * m[2][1]);
    let c11 = m[0][0] * m[2][2] - m[0][2] * m[2][0];
    let c12 = -(m[0][0] * m[2][1] - m[0][1] * m[2][0]);
    let c20 = m[0][1] * m[1][2] - m[0][2] * m[1][1];
    let c21 = -(m[0][0] * m[1][2] - m[0][2] * m[1][0]);
    let c22 = m[0][0] * m[1][1] - m[0][1] * m[1][0];
    let det = m[0][0] * c00 + m[0][1] * c01 + m[0][2] * c02;
    let inv_det = 1.0 / det;
    // Transpose of cofactor matrix divided by det
    [
        [c00 * inv_det, c10 * inv_det, c20 * inv_det],
        [c01 * inv_det, c11 * inv_det, c21 * inv_det],
        [c02 * inv_det, c12 * inv_det, c22 * inv_det],
    ]
}

fn robust_channel_scale(plane: &[f64]) -> (f64, f64, f64) {
    let mut raw_lo = f64::INFINITY;
    let mut raw_hi = f64::NEG_INFINITY;
    let stride = (plane.len() / 65_536).max(1);
    let mut sample = Vec::with_capacity((plane.len() / stride).min(65_536) + 1);
    for (idx, &v) in plane.iter().enumerate() {
        if v.is_finite() {
            if v < raw_lo {
                raw_lo = v;
            }
            if v > raw_hi {
                raw_hi = v;
            }
            if idx % stride == 0 {
                sample.push(v);
            }
        }
    }
    if !raw_lo.is_finite() || !raw_hi.is_finite() {
        return (0.0, 1.0, 0.0);
    }
    // Use robust [p0.5, p99.5] quantiles so a single hot camera pixel cannot crush
    // fluorescence dynamic range or wipe out the tissue mask.
    let p_lo = percentile_f64(&sample, 0.5).unwrap_or(raw_lo);
    let p_hi = percentile_f64(&sample, 99.5).unwrap_or(raw_hi);
    if p_hi > p_lo + 1e-12 {
        (p_lo, p_hi - p_lo, p_hi)
    } else if raw_hi > raw_lo + 1e-12 {
        (raw_lo, raw_hi - raw_lo, raw_hi)
    } else {
        (0.0, 1.0, raw_hi)
    }
}

#[inline]
fn sample_finite_norm(plane: &[f64], idx: usize, lo: f64, inv_span: f64) -> Option<f64> {
    let v = plane[idx];
    if v.is_finite() {
        let n = (v - lo) * inv_span;
        if n.is_finite() {
            return Some(n.clamp(0.0, 1.0));
        }
    }
    None
}

fn cosine_f32(a: &[f32], b: &[f32]) -> f64 {
    let n = a.len().min(b.len());
    let mut dot = NeumaierSum::new();
    let mut na = NeumaierSum::new();
    let mut nb = NeumaierSum::new();
    for i in 0..n {
        let av = f64::from(a[i]);
        let bv = f64::from(b[i]);
        dot.add(av * bv);
        na.add(av * av);
        nb.add(bv * bv);
    }
    let denom = det_sqrt(na.total()) * det_sqrt(nb.total());
    if denom > 1e-12 {
        (dot.total() / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Extract deterministic multi-scale morphology/stain/texture patch embeddings across any
/// `channels x width x height` image (works for both RGB brightfield H&E/IHC and multi-channel
/// fluorescence/multiplex IF).
pub fn extract_patch_embeddings(
    channel_planes: &[&[f64]],
    width: usize,
    height: usize,
    patch_size: usize,
    is_brightfield: bool,
    tissue_mask: Option<&[bool]>,
) -> EngineResult<PatchEmbeddingGrid> {
    if channel_planes.is_empty() {
        return Err(EngineError::InvalidInput(
            "extract_patch_embeddings: at least 1 channel plane is required".to_string(),
        ));
    }
    if width < MIN_PATCH_DIM || height < MIN_PATCH_DIM {
        return Err(EngineError::InvalidInput(
            "extract_patch_embeddings: image dimensions too small".to_string(),
        ));
    }
    let patch_size = patch_size.clamp(MIN_PATCH_DIM, MAX_PATCH_DIM);
    let npix = width.saturating_mul(height);
    for plane in channel_planes {
        if plane.len() != npix {
            return Err(EngineError::DimensionMismatch {
                expected: npix.to_string(),
                actual: plane.len().to_string(),
            });
        }
    }
    if let Some(tm) = tissue_mask {
        if tm.len() != npix {
            return Err(EngineError::DimensionMismatch {
                expected: npix.to_string(),
                actual: tm.len().to_string(),
            });
        }
    }

    let c_count = channel_planes.len();
    // Robust per-channel percentile normalization to [0, 1] and robust white ceiling per channel
    let mut ch_scales = Vec::with_capacity(c_count);
    let mut ch_robust_hi = Vec::with_capacity(c_count);
    for plane in channel_planes {
        let (lo, span, hi_ref) = robust_channel_scale(plane);
        ch_scales.push((lo, span));
        ch_robust_hi.push(hi_ref);
    }

    let grid_cols = width.div_ceil(patch_size);
    let grid_rows = height.div_ceil(patch_size);
    let include_he_od = is_brightfield && c_count >= 3;
    let he_inv = if include_he_od {
        ruifrok_he_inverse_matrix()
    } else {
        [[0.0; 3]; 3]
    };
    // Per channel: 8 features (mean, std, p10, p50, p90, grad_mean, grad_std, lap_energy)
    // Plus 4 brightfield H&E Beer-Lambert deconvolved stain/OD/saturation features when RGB brightfield
    let embedding_dim = c_count * 8 + if include_he_od { 4 } else { 0 };
    let total_patches = grid_cols * grid_rows;
    let mut raw_feats: Vec<Vec<f64>> = Vec::with_capacity(total_patches);
    let mut patches = Vec::with_capacity(total_patches);
    let mut tissue_patch_count = 0usize;

    for gy in 0..grid_rows {
        let y0 = gy * patch_size;
        let y1 = (y0 + patch_size).min(height);
        for gx in 0..grid_cols {
            let x0 = gx * patch_size;
            let x1 = (x0 + patch_size).min(width);
            let pw = x1 - x0;
            let ph = y1 - y0;
            let area = (pw * ph).max(1);

            let mut mask_hits = 0usize;
            if let Some(tm) = tissue_mask {
                for y in y0..y1 {
                    for x in x0..x1 {
                        if tm[y * width + x] {
                            mask_hits += 1;
                        }
                    }
                }
            }

            let mut feat = Vec::with_capacity(embedding_dim);
            let mut max_channel_std = 0.0_f64;
            let mut max_channel_mean = 0.0_f64;

            for ci in 0..c_count {
                let plane = channel_planes[ci];
                let (lo, span) = ch_scales[ci];
                let inv_span = 1.0 / span;
                let mut vals = Vec::with_capacity(area);
                let mut sum = NeumaierSum::new();
                let mut gsum = NeumaierSum::new();
                let mut g2sum = NeumaierSum::new();
                let mut lap_sum = NeumaierSum::new();
                let mut grad_count = 0usize;

                for y in y0..y1 {
                    let ym = y.saturating_sub(1);
                    let yp = (y + 1).min(height - 1);
                    for x in x0..x1 {
                        let xm = x.saturating_sub(1);
                        let xp = (x + 1).min(width - 1);
                        let Some(vc) = sample_finite_norm(plane, y * width + x, lo, inv_span)
                        else {
                            continue;
                        };
                        vals.push(vc);
                        sum.add(vc);

                        let vl =
                            sample_finite_norm(plane, y * width + xm, lo, inv_span).unwrap_or(vc);
                        let vr =
                            sample_finite_norm(plane, y * width + xp, lo, inv_span).unwrap_or(vc);
                        let vu =
                            sample_finite_norm(plane, ym * width + x, lo, inv_span).unwrap_or(vc);
                        let vd =
                            sample_finite_norm(plane, yp * width + x, lo, inv_span).unwrap_or(vc);
                        let gx_val = (vr - vl) * 0.5;
                        let gy_val = (vd - vu) * 0.5;
                        let gmag = det_sqrt(gx_val * gx_val + gy_val * gy_val);
                        gsum.add(gmag);
                        g2sum.add(gmag * gmag);
                        let lap = (vl + vr + vu + vd - 4.0 * vc).abs();
                        lap_sum.add(lap);
                        grad_count += 1;
                    }
                }

                let (mean, sd, p10, p50, p90, gmean, gsd, lap_e) = if vals.is_empty() {
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
                } else {
                    let n_f = vals.len() as f64;
                    let mean = sum.total() / n_f;
                    let mut var_sum = NeumaierSum::new();
                    for &v in &vals {
                        let d = v - mean;
                        var_sum.add(d * d);
                    }
                    let sd = det_sqrt((var_sum.total() / n_f).max(0.0));
                    let p10 = percentile_f64(&vals, 10.0).unwrap_or(mean);
                    let p50 = percentile_f64(&vals, 50.0).unwrap_or(mean);
                    let p90 = percentile_f64(&vals, 90.0).unwrap_or(mean);
                    let gn_f = grad_count.max(1) as f64;
                    let gmean = gsum.total() / gn_f;
                    let gvar = (g2sum.total() / gn_f - gmean * gmean).max(0.0);
                    let gsd = det_sqrt(gvar);
                    let lap_e = lap_sum.total() / gn_f;
                    (mean, sd, p10, p50, p90, gmean, gsd, lap_e)
                };

                if sd > max_channel_std {
                    max_channel_std = sd;
                }
                if mean > max_channel_mean {
                    max_channel_mean = mean;
                }

                feat.push(mean);
                feat.push(sd);
                feat.push(p10);
                feat.push(p50);
                feat.push(p90);
                feat.push(gmean * 3.0);
                feat.push(gsd * 3.0);
                feat.push(lap_e * 2.5);
            }

            let mut mean_sat = 0.0_f64;
            let mut mean_od = 0.0_f64;
            if include_he_od {
                // Use a shared brightfield white ceiling derived from robust p99.5 RGB maxima
                // so a single hot pixel cannot distort optical density and uniform stained fields
                // retain their true optical density instead of collapsing to white.
                let shared_white = ch_robust_hi[0]
                    .max(ch_robust_hi[1])
                    .max(ch_robust_hi[2])
                    .max(0.0);
                let white_ceil = if shared_white <= 1.0 {
                    1.0
                } else if shared_white <= 255.0 {
                    255.0
                } else if shared_white <= 65535.0 {
                    65535.0
                } else {
                    shared_white
                };
                let mut od_r_sum = NeumaierSum::new();
                let mut od_g_sum = NeumaierSum::new();
                let mut od_b_sum = NeumaierSum::new();
                let mut sat_sum = NeumaierSum::new();
                let mut valid_od_px = 0usize;
                for y in y0..y1 {
                    for x in x0..x1 {
                        let idx = y * width + x;
                        let r_raw = channel_planes[0][idx];
                        let g_raw = channel_planes[1][idx];
                        let b_raw = channel_planes[2][idx];
                        if !r_raw.is_finite() || !g_raw.is_finite() || !b_raw.is_finite() {
                            continue;
                        }
                        let r = (r_raw / white_ceil).clamp(0.01, 1.0);
                        let g = (g_raw / white_ceil).clamp(0.01, 1.0);
                        let b = (b_raw / white_ceil).clamp(0.01, 1.0);
                        let od_r = -det_ln(r);
                        let od_g = -det_ln(g);
                        let od_b = -det_ln(b);
                        od_r_sum.add(od_r);
                        od_g_sum.add(od_g);
                        od_b_sum.add(od_b);
                        let mx = r.max(g).max(b);
                        let mn = r.min(g).min(b);
                        sat_sum.add(if mx > 1e-6 { (mx - mn) / mx } else { 0.0 });
                        valid_od_px += 1;
                    }
                }
                let (hema_conc, eosin_conc) = if valid_od_px > 0 {
                    let nf = valid_od_px as f64;
                    let or = od_r_sum.total() / nf;
                    let og = od_g_sum.total() / nf;
                    let ob = od_b_sum.total() / nf;
                    mean_sat = sat_sum.total() / nf;
                    mean_od = (or + og + ob) / 3.0;
                    // True Beer-Lambert color deconvolution via M^{-1} * OD (Ruifrok & Johnston 2001)
                    let c_hema =
                        (he_inv[0][0] * or + he_inv[0][1] * og + he_inv[0][2] * ob).max(0.0);
                    let c_eosin =
                        (he_inv[1][0] * or + he_inv[1][1] * og + he_inv[1][2] * ob).max(0.0);
                    (c_hema / 2.5, c_eosin / 2.5)
                } else {
                    (0.0, 0.0)
                };
                feat.push(hema_conc);
                feat.push(eosin_conc);
                feat.push(mean_od / 2.5);
                feat.push(mean_sat);
            }

            let is_tissue = if tissue_mask.is_some() {
                mask_hits * 4 >= area
            } else if include_he_od {
                // Brightfield glass is bright (low OD) and unsaturated with low texture
                mean_od > 0.06 || mean_sat > 0.05 || max_channel_std > 0.03
            } else {
                // Fluorescence/grayscale background is dark with low signal/variance
                max_channel_mean > 0.02 || max_channel_std > 0.015
            };

            if is_tissue {
                tissue_patch_count += 1;
            }
            raw_feats.push(feat);

            patches.push(PatchEmbeddingRecord {
                patch_index: gy * grid_cols + gx,
                grid_x: gx,
                grid_y: gy,
                x_px: x0,
                y_px: y0,
                width_px: pw,
                height_px: ph,
                is_tissue,
                embedding: Vec::new(),
            });
        }
    }

    // Standardize (mean-center and z-score) tissue patch features across the slide before
    // L2-normalization when tissue patches exhibit non-zero variance, preventing positive-orthant
    // cosine saturation (~0.99 across all patches). Uniform constant tissue fields retain their
    // raw L2-normalized features so identical patches keep cosine similarity 1.0.
    let mut use_zscore = false;
    let mut dim_mean = vec![0.0_f64; embedding_dim];
    let mut dim_std = vec![0.0_f64; embedding_dim];
    if tissue_patch_count >= 2 {
        let inv_n = 1.0 / (tissue_patch_count as f64);
        for (idx, p) in patches.iter().enumerate() {
            if p.is_tissue {
                let rf = &raw_feats[idx];
                for d in 0..embedding_dim {
                    dim_mean[d] += rf[d];
                }
            }
        }
        for m in &mut dim_mean {
            *m *= inv_n;
        }
        let mut dim_var = vec![0.0_f64; embedding_dim];
        for (idx, p) in patches.iter().enumerate() {
            if p.is_tissue {
                let rf = &raw_feats[idx];
                for d in 0..embedding_dim {
                    let delta = rf[d] - dim_mean[d];
                    dim_var[d] += delta * delta;
                }
            }
        }
        for d in 0..embedding_dim {
            dim_std[d] = det_sqrt((dim_var[d] * inv_n).max(0.0));
            if dim_std[d] > 1e-6 {
                use_zscore = true;
            }
        }
    }

    for (idx, p) in patches.iter_mut().enumerate() {
        let rf = &raw_feats[idx];
        let mut emb = Vec::with_capacity(embedding_dim);
        if use_zscore {
            for d in 0..embedding_dim {
                let z = if dim_std[d] > 1e-6 {
                    (rf[d] - dim_mean[d]) / dim_std[d]
                } else {
                    0.0
                };
                emb.push(if z.is_finite() { z as f32 } else { 0.0 });
            }
        } else {
            for &v in rf {
                emb.push(if v.is_finite() { v as f32 } else { 0.0 });
            }
        }
        l2_normalize_f32(&mut emb);
        p.embedding = emb;
    }

    Ok(PatchEmbeddingGrid {
        image_width: width,
        image_height: height,
        channels: c_count,
        patch_size,
        grid_cols,
        grid_rows,
        embedding_dim,
        tissue_patch_count,
        modality: if include_he_od {
            "brightfield_rgb".to_string()
        } else {
            format!("multichannel_{c_count}ch")
        },
        patches,
    })
}

/// 1-click "Find Similar Tissue" morphology search across a patch embedding grid.
///
/// Supports 1 or more positive example coordinates `(x_px, y_px)` and optional negative examples.
pub fn find_similar_tissue(
    grid: &PatchEmbeddingGrid,
    positive_points_px: &[(f64, f64)],
    negative_points_px: &[(f64, f64)],
    top_k: usize,
) -> EngineResult<SimilarTissueResult> {
    if positive_points_px.is_empty() {
        return Err(EngineError::InvalidInput(
            "find_similar_tissue: at least 1 positive example point is required".to_string(),
        ));
    }
    grid.validate()?;

    let max_x = grid.image_width as f64;
    let max_y = grid.image_height as f64;
    let locate = |kind: &str, i: usize, x: f64, y: f64| -> EngineResult<usize> {
        if !x.is_finite() || !y.is_finite() || x < 0.0 || y < 0.0 || x >= max_x || y >= max_y {
            return Err(EngineError::InvalidInput(format!(
                "find_similar_tissue: {kind} point {i} ({x}, {y}) is outside image bounds [0, {}) x [0, {})",
                grid.image_width, grid.image_height
            )));
        }
        let gx = ((x as usize) / grid.patch_size).min(grid.grid_cols.saturating_sub(1));
        let gy = ((y as usize) / grid.patch_size).min(grid.grid_rows.saturating_sub(1));
        let idx = gy * grid.grid_cols + gx;
        if idx >= grid.patches.len() {
            return Err(EngineError::InvalidInput(format!(
                "find_similar_tissue: {kind} point {i} ({x}, {y}) maps outside patch grid"
            )));
        }
        Ok(idx)
    };

    let mut pos_indices = Vec::new();
    for (i, &(x, y)) in positive_points_px.iter().enumerate() {
        let idx = locate("positive", i, x, y)?;
        if !pos_indices.contains(&idx) {
            pos_indices.push(idx);
        }
    }

    let mut neg_indices = Vec::new();
    for (i, &(x, y)) in negative_points_px.iter().enumerate() {
        let idx = locate("negative", i, x, y)?;
        if !neg_indices.contains(&idx) && !pos_indices.contains(&idx) {
            neg_indices.push(idx);
        }
    }

    let dim = grid.embedding_dim;
    let tissue_indices: Vec<usize> = grid
        .patches
        .iter()
        .filter(|p| p.is_tissue)
        .map(|p| p.patch_index)
        .collect();

    // Mean-center tissue embeddings across the slide before L2-normalization when non-degenerate
    // so both built-in and externally supplied (e.g. positive-orthant / anisotropic ONNX)
    // embeddings yield discriminative cosine similarity instead of saturating near 1.0.
    let mut is_centered = false;
    let mut tissue_mean = vec![0.0_f64; dim];
    if tissue_indices.len() >= 2 {
        let inv_n = 1.0 / (tissue_indices.len() as f64);
        for &idx in &tissue_indices {
            let emb = &grid.patches[idx].embedding;
            for d in 0..dim {
                tissue_mean[d] += f64::from(emb[d]);
            }
        }
        for m in &mut tissue_mean {
            *m *= inv_n;
        }
        let mut dev_sum = NeumaierSum::new();
        for &idx in &tissue_indices {
            let emb = &grid.patches[idx].embedding;
            for d in 0..dim {
                let delta = f64::from(emb[d]) - tissue_mean[d];
                dev_sum.add(delta * delta);
            }
        }
        if dev_sum.total() * inv_n > 1e-10 {
            is_centered = true;
        }
    }

    let centered_vecs: Vec<Vec<f32>> = if is_centered {
        grid.patches
            .iter()
            .map(|p| {
                let mut v = Vec::with_capacity(dim);
                for d in 0..dim {
                    v.push((f64::from(p.embedding[d]) - tissue_mean[d]) as f32);
                }
                l2_normalize_f32(&mut v);
                v
            })
            .collect()
    } else {
        grid.patches.iter().map(|p| p.embedding.clone()).collect()
    };

    let mut pos_proto = vec![0.0_f32; dim];
    for &pi in &pos_indices {
        for d in 0..dim {
            pos_proto[d] += centered_vecs[pi][d] / (pos_indices.len() as f32);
        }
    }
    l2_normalize_f32(&mut pos_proto);

    let neg_proto = if !neg_indices.is_empty() {
        let mut np = vec![0.0_f32; dim];
        for &ni in &neg_indices {
            for d in 0..dim {
                np[d] += centered_vecs[ni][d] / (neg_indices.len() as f32);
            }
        }
        l2_normalize_f32(&mut np);
        Some(np)
    } else {
        None
    };

    let mut proto = pos_proto.clone();
    if let Some(ref np) = neg_proto {
        for d in 0..dim {
            proto[d] -= 0.5 * np[d];
        }
        l2_normalize_f32(&mut proto);
    }

    let mut cosine_scores = Vec::with_capacity(grid.patches.len());
    let mut tissue_scores = Vec::new();
    let mut min_s = f64::INFINITY;
    let mut max_s = f64::NEG_INFINITY;

    for p in &grid.patches {
        let s = cosine_f32(&proto, &centered_vecs[p.patch_index]);
        cosine_scores.push(s as f32);
        if p.is_tissue {
            tissue_scores.push((p.patch_index, s));
            if s < min_s {
                min_s = s;
            }
            if s > max_s {
                max_s = s;
            }
        }
    }

    let has_score_span = max_s.is_finite() && min_s.is_finite() && (max_s - min_s) > 1e-12;
    let span = if has_score_span { max_s - min_s } else { 1.0 };

    let mut heatmap = vec![0.0_f32; grid.patches.len()];
    let mut sim_sum = NeumaierSum::new();
    let mut high_count = 0usize;
    for p in &grid.patches {
        let idx = p.patch_index;
        let s = f64::from(cosine_scores[idx]);
        if p.is_tissue {
            let norm = if has_score_span {
                ((s - min_s) / span).clamp(0.0, 1.0)
            } else {
                // Constant-score field: preserve absolute positive cosine similarity instead of zeroing.
                s.clamp(0.0, 1.0)
            };
            heatmap[idx] = norm as f32;
            sim_sum.add(s);
            let is_high = if !is_centered {
                s >= 0.85
            } else if let Some(ref np) = neg_proto {
                let s_pos = cosine_f32(&pos_proto, &centered_vecs[idx]);
                let s_neg = cosine_f32(np, &centered_vecs[idx]);
                s >= 0.5 && (s_pos - s_neg) >= 0.2
            } else {
                s >= 0.6
            };
            if is_high {
                high_count += 1;
            }
        }
    }

    tissue_scores.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let limit = top_k.clamp(1, 500).min(tissue_scores.len());
    let top_matches = tissue_scores[..limit]
        .iter()
        .map(|&(idx, s)| {
            let p = &grid.patches[idx];
            PatchSimilarityMatch {
                patch_index: idx,
                grid_x: p.grid_x,
                grid_y: p.grid_y,
                x_px: p.x_px,
                y_px: p.y_px,
                similarity: s,
            }
        })
        .collect();

    let n_tissue = tissue_scores.len().max(1) as f64;
    Ok(SimilarTissueResult {
        grid_cols: grid.grid_cols,
        grid_rows: grid.grid_rows,
        patch_size: grid.patch_size,
        query_patch_indices: pos_indices,
        negative_patch_indices: neg_indices,
        heatmap,
        cosine_scores,
        top_matches,
        mean_tissue_similarity: sim_sum.total() / n_tissue,
        high_similarity_fraction: (high_count as f64) / n_tissue,
    })
}

/// Project tissue patch embeddings onto their top 3 deterministic PCA axes (`PC1->R, PC2->G, PC3->B`)
/// for instant visual tissue-morphology exploration.
pub fn compute_embedding_pca_rgb(
    grid: &PatchEmbeddingGrid,
    seed: u64,
) -> EngineResult<EmbeddingPcaMap> {
    grid.validate()?;
    let dim = grid.embedding_dim;
    let tissue_idx: Vec<usize> = grid
        .patches
        .iter()
        .filter(|p| p.is_tissue)
        .map(|p| p.patch_index)
        .collect();
    if tissue_idx.is_empty() || dim == 0 {
        return Ok(EmbeddingPcaMap {
            grid_cols: grid.grid_cols,
            grid_rows: grid.grid_rows,
            patch_size: grid.patch_size,
            rgb_bytes: vec![0u8; grid.patches.len() * 3],
            explained_variance_ratio: [0.0, 0.0, 0.0],
        });
    }

    let n = tissue_idx.len();
    let mut mean = vec![0.0_f64; dim];
    for &idx in &tissue_idx {
        let emb = &grid.patches[idx].embedding;
        for d in 0..dim {
            mean[d] += f64::from(emb[d]);
        }
    }
    for m in &mut mean {
        *m /= n as f64;
    }

    // Centered data matrix X (n x dim)
    let mut x_mat = vec![0.0_f64; n * dim];
    let mut total_var = NeumaierSum::new();
    for (row, &idx) in tissue_idx.iter().enumerate() {
        let emb = &grid.patches[idx].embedding;
        for d in 0..dim {
            let v = f64::from(emb[d]) - mean[d];
            x_mat[row * dim + d] = v;
            total_var.add(v * v);
        }
    }
    let total_var_val = total_var.total().max(1e-12);

    // Covariance matrix C = X^T X (dim x dim)
    let mut cov = vec![0.0_f64; dim * dim];
    for row in 0..n {
        let r = &x_mat[row * dim..(row + 1) * dim];
        for i in 0..dim {
            let ri = r[i];
            for j in i..dim {
                cov[i * dim + j] += ri * r[j];
            }
        }
    }
    for i in 0..dim {
        for j in 0..i {
            cov[i * dim + j] = cov[j * dim + i];
        }
    }

    // Power iteration with Hotelling deflation for top 3 components
    let mut rng = deterministic_rng(seed);
    let mut pcs = [[0.0_f64; 3]; 1];
    let _ = &mut pcs;
    let mut comps: Vec<Vec<f64>> = Vec::with_capacity(3);
    let mut explained = [0.0_f64; 3];

    for comp_idx in 0..3 {
        let mut v: Vec<f64> = (0..dim).map(|_| next_f64_unit(&mut rng) - 0.5).collect();
        let mut vnorm = det_sqrt(v.iter().map(|x| x * x).sum::<f64>());
        if vnorm < 1e-12 {
            v[comp_idx % dim] = 1.0;
            vnorm = 1.0;
        }
        for x in &mut v {
            *x /= vnorm;
        }

        let mut lambda = 0.0_f64;
        for _ in 0..40 {
            let mut next = vec![0.0_f64; dim];
            for i in 0..dim {
                let mut acc = NeumaierSum::new();
                for j in 0..dim {
                    acc.add(cov[i * dim + j] * v[j]);
                }
                next[i] = acc.total();
            }
            // Orthogonalize against previous PCs
            for prev in &comps {
                let dot: f64 = next.iter().zip(prev.iter()).map(|(a, b)| a * b).sum();
                for d in 0..dim {
                    next[d] -= dot * prev[d];
                }
            }
            let nrm = det_sqrt(next.iter().map(|x| x * x).sum::<f64>());
            if nrm < 1e-12 {
                lambda = 0.0;
                break;
            }
            lambda = nrm;
            for d in 0..dim {
                v[d] = next[d] / nrm;
            }
        }

        let ratio = (lambda / total_var_val).clamp(0.0, 1.0);
        if lambda <= 1e-10 * total_var_val || ratio < 1e-6 {
            // Rank-deficient / degenerate component: emit zero axis instead of keeping a random
            // vector that would stretch floating-point rounding noise across [0, 255] RGB.
            explained[comp_idx] = 0.0;
            comps.push(vec![0.0_f64; dim]);
        } else {
            // Canonicalize eigenvector sign for deterministic color polarity.
            let mut max_abs = 0.0_f64;
            let mut max_idx = 0usize;
            for (d, &val) in v.iter().enumerate() {
                if val.abs() > max_abs {
                    max_abs = val.abs();
                    max_idx = d;
                }
            }
            if v[max_idx] < 0.0 {
                for val in &mut v {
                    *val = -*val;
                }
            }
            explained[comp_idx] = ratio;
            // Deflate covariance matrix
            for i in 0..dim {
                for j in 0..dim {
                    cov[i * dim + j] -= lambda * v[i] * v[j];
                }
            }
            comps.push(v);
        }
    }

    // Project tissue patches onto the 3 PCs and normalize non-degenerate axes to [0, 255]
    let mut scores = vec![[0.0_f64; 3]; n];
    let mut mins = [f64::INFINITY; 3];
    let mut maxs = [f64::NEG_INFINITY; 3];
    for row in 0..n {
        let r = &x_mat[row * dim..(row + 1) * dim];
        for c in 0..3 {
            let val = if explained[c] > 0.0 {
                let mut dot = NeumaierSum::new();
                for d in 0..dim {
                    dot.add(r[d] * comps[c][d]);
                }
                dot.total()
            } else {
                0.0
            };
            scores[row][c] = val;
            if val < mins[c] {
                mins[c] = val;
            }
            if val > maxs[c] {
                maxs[c] = val;
            }
        }
    }

    let rms_scale = det_sqrt(total_var_val / (n.max(1) as f64));
    let min_meaningful_span = (1e-6 * rms_scale).max(1e-7);
    let mut rgb_bytes = vec![0u8; grid.patches.len() * 3];
    for (row, &idx) in tissue_idx.iter().enumerate() {
        for c in 0..3 {
            let span = maxs[c] - mins[c];
            if explained[c] <= 0.0 || !span.is_finite() || span <= min_meaningful_span {
                // Constant neutral mid-gray for rank-deficient PCs (never stretches roundoff noise).
                rgb_bytes[idx * 3 + c] = 128u8;
            } else {
                let norm = ((scores[row][c] - mins[c]) / span).clamp(0.0, 1.0);
                rgb_bytes[idx * 3 + c] = (norm * 255.0 + 0.5) as u8;
            }
        }
    }

    Ok(EmbeddingPcaMap {
        grid_cols: grid.grid_cols,
        grid_rows: grid.grid_rows,
        patch_size: grid.patch_size,
        rgb_bytes,
        explained_variance_ratio: explained,
    })
}

/// Deterministic `k-means++` clustering on tissue patch embeddings (cosine distance).
pub fn cluster_patch_embeddings(
    grid: &PatchEmbeddingGrid,
    k: usize,
    seed: u64,
) -> EngineResult<TissueClusterResult> {
    grid.validate()?;
    let k = k.clamp(2, MAX_CLUSTERS);
    let tissue_idx: Vec<usize> = grid
        .patches
        .iter()
        .filter(|p| p.is_tissue)
        .map(|p| p.patch_index)
        .collect();
    if tissue_idx.len() < k {
        return Err(EngineError::InvalidInput(format!(
            "cluster_patch_embeddings: need at least {k} tissue patches, found {}",
            tissue_idx.len()
        )));
    }
    let dim = grid.embedding_dim;
    let mut rng = deterministic_rng(seed);

    // k-means++ seeding
    let first = tissue_idx[next_u64_below(&mut rng, tissue_idx.len() as u64) as usize];
    let mut centroids: Vec<Vec<f32>> = vec![grid.patches[first].embedding.clone()];
    let mut dists = vec![1.0_f64; tissue_idx.len()];

    while centroids.len() < k {
        let mut total_d = 0.0_f64;
        for (i, &pidx) in tissue_idx.iter().enumerate() {
            let emb = &grid.patches[pidx].embedding;
            let mut min_d = f64::INFINITY;
            for c in &centroids {
                let d = (1.0 - cosine_f32(emb, c)).max(0.0);
                if d < min_d {
                    min_d = d;
                }
            }
            dists[i] = min_d * min_d;
            total_d += dists[i];
        }
        let chosen = if total_d <= 1e-12 {
            tissue_idx[centroids.len() % tissue_idx.len()]
        } else {
            let target = next_f64_unit(&mut rng) * total_d;
            let mut acc = 0.0_f64;
            let mut pick = tissue_idx[tissue_idx.len() - 1];
            for (i, &d) in dists.iter().enumerate() {
                acc += d;
                if acc >= target {
                    pick = tissue_idx[i];
                    break;
                }
            }
            pick
        };
        centroids.push(grid.patches[chosen].embedding.clone());
    }

    let mut assign = vec![0usize; tissue_idx.len()];
    for _iter in 0..30 {
        let mut changed = false;
        for (i, &pidx) in tissue_idx.iter().enumerate() {
            let emb = &grid.patches[pidx].embedding;
            let mut best_c = 0usize;
            let mut best_sim = f64::NEG_INFINITY;
            for (ci, c) in centroids.iter().enumerate() {
                let s = cosine_f32(emb, c);
                if s > best_sim {
                    best_sim = s;
                    best_c = ci;
                }
            }
            if assign[i] != best_c {
                assign[i] = best_c;
                changed = true;
            }
        }
        if !changed {
            break;
        }
        let mut sums = vec![vec![0.0_f32; dim]; k];
        let mut counts = vec![0usize; k];
        for (i, &pidx) in tissue_idx.iter().enumerate() {
            let ci = assign[i];
            counts[ci] += 1;
            let emb = &grid.patches[pidx].embedding;
            for d in 0..dim {
                sums[ci][d] += emb[d];
            }
        }
        for ci in 0..k {
            if counts[ci] > 0 {
                l2_normalize_f32(&mut sums[ci]);
                centroids[ci] = sums[ci].clone();
            }
        }
    }

    let mut labels = vec![-1i32; grid.patches.len()];
    let mut counts = vec![0usize; k];
    let mut sim_sum = NeumaierSum::new();
    for (i, &pidx) in tissue_idx.iter().enumerate() {
        let ci = assign[i];
        labels[pidx] = ci as i32;
        counts[ci] += 1;
        sim_sum.add(cosine_f32(&grid.patches[pidx].embedding, &centroids[ci]));
    }

    let n_tissue = tissue_idx.len().max(1) as f64;
    let summaries = (0..k)
        .map(|ci| TissueClusterSummary {
            cluster_id: ci,
            patch_count: counts[ci],
            fraction_of_tissue: (counts[ci] as f64) / n_tissue,
        })
        .collect();

    Ok(TissueClusterResult {
        grid_cols: grid.grid_cols,
        grid_rows: grid.grid_rows,
        patch_size: grid.patch_size,
        k,
        labels,
        summaries,
        mean_intra_cosine: sim_sum.total() / n_tissue,
    })
}

fn fit_mil_internal(
    bags: &[(&SlideEmbeddingBag, usize)],
    input_dim: usize,
    class_labels: &[usize],
    config: &AttentionMilConfig,
) -> (TrainedAttentionMil, f64) {
    let num_classes = class_labels.len();
    let hdim = config.hidden_dim.clamp(4, 128);
    let epochs = config.epochs.clamp(5, MAX_MIL_EPOCHS);
    let lr = config.learning_rate.clamp(1e-4, 1.0);
    let l2 = config.l2_reg.max(0.0);

    let mut rng = deterministic_rng(config.seed);
    let scale_v = 1.0 / det_sqrt(input_dim.max(1) as f64);
    let scale_w = 1.0 / det_sqrt(hdim as f64);

    let mut v_weights: Vec<f64> = (0..hdim * input_dim)
        .map(|_| (next_f64_unit(&mut rng) - 0.5) * 2.0 * scale_v)
        .collect();
    let mut v_bias = vec![0.0_f64; hdim];
    let mut attn_weights: Vec<f64> = (0..hdim)
        .map(|_| (next_f64_unit(&mut rng) - 0.5) * 2.0 * scale_w)
        .collect();
    let mut cls_weights: Vec<f64> = (0..num_classes * input_dim)
        .map(|_| (next_f64_unit(&mut rng) - 0.5) * 2.0 * scale_v)
        .collect();
    let mut cls_bias = vec![0.0_f64; num_classes];

    let mut order: Vec<usize> = (0..bags.len()).collect();
    let mut last_loss = 0.0_f64;

    for epoch in 0..epochs {
        deterministic_shuffle(&mut rng, &mut order);
        let step_lr = lr / (1.0 + 0.02 * (epoch as f64));
        let mut epoch_loss = NeumaierSum::new();

        for &bi in &order {
            let (bag, target_idx) = bags[bi];
            let m = bag.patch_embeddings.len();
            if m == 0 {
                continue;
            }
            // Forward pass: h_k = tanh(V x_k + b_v), score_k = w^T h_k
            let mut h_all = vec![0.0_f64; m * hdim];
            let mut raw_scores = vec![0.0_f64; m];
            let mut max_score = f64::NEG_INFINITY;

            for k in 0..m {
                let x = &bag.patch_embeddings[k];
                let mut s = 0.0_f64;
                for j in 0..hdim {
                    let mut pre = v_bias[j];
                    let row_off = j * input_dim;
                    for d in 0..input_dim {
                        pre += v_weights[row_off + d] * f64::from(x[d]);
                    }
                    // Deterministic tanh via libm exp
                    let e2 = det_exp(2.0 * pre.clamp(-20.0, 20.0));
                    let th = (e2 - 1.0) / (e2 + 1.0);
                    h_all[k * hdim + j] = th;
                    s += attn_weights[j] * th;
                }
                raw_scores[k] = s;
                if s > max_score {
                    max_score = s;
                }
            }

            let mut attn = vec![0.0_f64; m];
            let mut sum_exp = 0.0_f64;
            for k in 0..m {
                let e = det_exp((raw_scores[k] - max_score).clamp(-40.0, 0.0));
                attn[k] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            for a in &mut attn {
                *a *= inv_sum;
            }

            // Pooled bag representation z = sum_k attn_k x_k
            let mut z = vec![0.0_f64; input_dim];
            for k in 0..m {
                let ak = attn[k];
                let x = &bag.patch_embeddings[k];
                for d in 0..input_dim {
                    z[d] += ak * f64::from(x[d]);
                }
            }

            // Softmax classifier logits = U z + b_c
            let mut logits = vec![0.0_f64; num_classes];
            let mut max_logit = f64::NEG_INFINITY;
            for c in 0..num_classes {
                let mut acc = cls_bias[c];
                let row = c * input_dim;
                for d in 0..input_dim {
                    acc += cls_weights[row + d] * z[d];
                }
                logits[c] = acc;
                if acc > max_logit {
                    max_logit = acc;
                }
            }
            let mut probs = vec![0.0_f64; num_classes];
            let mut p_sum = 0.0_f64;
            for c in 0..num_classes {
                let e = det_exp((logits[c] - max_logit).clamp(-40.0, 0.0));
                probs[c] = e;
                p_sum += e;
            }
            for p in &mut probs {
                *p /= p_sum.max(1e-12);
            }

            let target = target_idx.min(num_classes - 1);
            epoch_loss.add(-det_ln(probs[target].max(1e-12)));

            // Backprop dL/dlogits
            let mut d_logits = probs;
            d_logits[target] -= 1.0;

            // dL/dz and update cls_weights, cls_bias
            let mut dz = vec![0.0_f64; input_dim];
            for c in 0..num_classes {
                let dl = d_logits[c];
                let row = c * input_dim;
                for d in 0..input_dim {
                    dz[d] += dl * cls_weights[row + d];
                    let grad = dl * z[d] + l2 * cls_weights[row + d];
                    cls_weights[row + d] -= step_lr * grad;
                }
                cls_bias[c] -= step_lr * dl;
            }

            // Backprop through attention pooling: dL/da_k = x_k^T dz
            let mut d_attn = vec![0.0_f64; m];
            let mut dot_da_a = 0.0_f64;
            for k in 0..m {
                let x = &bag.patch_embeddings[k];
                let mut g = 0.0_f64;
                for d in 0..input_dim {
                    g += f64::from(x[d]) * dz[d];
                }
                d_attn[k] = g;
                dot_da_a += g * attn[k];
            }

            let mut d_w = vec![0.0_f64; hdim];
            let mut d_vb = vec![0.0_f64; hdim];
            let mut d_v = vec![0.0_f64; hdim * input_dim];

            for k in 0..m {
                let d_score = attn[k] * (d_attn[k] - dot_da_a);
                let x = &bag.patch_embeddings[k];
                for j in 0..hdim {
                    let th = h_all[k * hdim + j];
                    d_w[j] += d_score * th;
                    let d_pre = d_score * attn_weights[j] * (1.0 - th * th);
                    d_vb[j] += d_pre;
                    let row = j * input_dim;
                    for d in 0..input_dim {
                        d_v[row + d] += d_pre * f64::from(x[d]);
                    }
                }
            }

            for j in 0..hdim {
                attn_weights[j] -= step_lr * (d_w[j] + l2 * attn_weights[j]);
                v_bias[j] -= step_lr * d_vb[j];
                let row = j * input_dim;
                for d in 0..input_dim {
                    v_weights[row + d] -= step_lr * (d_v[row + d] + l2 * v_weights[row + d]);
                }
            }
        }
        last_loss = epoch_loss.total() / (bags.len().max(1) as f64);
    }

    (
        TrainedAttentionMil {
            input_dim,
            hidden_dim: hdim,
            num_classes,
            class_labels: class_labels.to_vec(),
            v_weights,
            v_bias,
            attn_weights,
            cls_weights,
            cls_bias,
        },
        last_loss,
    )
}

/// Run slide-level inference with a trained pure-Rust Attention-MIL model, returning class
/// probabilities and per-patch attention weights for slide explainability.
pub fn predict_attention_mil(
    model: &TrainedAttentionMil,
    bag: &SlideEmbeddingBag,
    top_k_patches: usize,
) -> EngineResult<MilSlidePrediction> {
    model.validate()?;
    let m = bag.patch_embeddings.len();
    if m == 0 {
        return Err(EngineError::InvalidInput(
            "predict_attention_mil: slide bag contains 0 patches".to_string(),
        ));
    }
    let dim = model.input_dim;
    let hdim = model.hidden_dim;
    let mut raw_scores = vec![0.0_f64; m];
    let mut max_score = f64::NEG_INFINITY;
    for k in 0..m {
        let x = &bag.patch_embeddings[k];
        if x.len() != dim {
            return Err(EngineError::DimensionMismatch {
                expected: dim.to_string(),
                actual: x.len().to_string(),
            });
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput(format!(
                "predict_attention_mil: patch {k} contains non-finite values"
            )));
        }
        let mut s = 0.0_f64;
        for j in 0..hdim {
            let mut pre = model.v_bias[j];
            let row = j * dim;
            for d in 0..dim {
                pre += model.v_weights[row + d] * f64::from(x[d]);
            }
            let e2 = det_exp(2.0 * pre.clamp(-20.0, 20.0));
            let th = (e2 - 1.0) / (e2 + 1.0);
            s += model.attn_weights[j] * th;
        }
        raw_scores[k] = s;
        if s > max_score {
            max_score = s;
        }
    }

    let mut attn = vec![0.0_f64; m];
    let mut sum_exp = 0.0_f64;
    for k in 0..m {
        let e = det_exp((raw_scores[k] - max_score).clamp(-40.0, 0.0));
        attn[k] = e;
        sum_exp += e;
    }
    let inv = 1.0 / sum_exp.max(1e-12);
    for a in &mut attn {
        *a *= inv;
    }

    let mut z = vec![0.0_f64; dim];
    for k in 0..m {
        let ak = attn[k];
        let x = &bag.patch_embeddings[k];
        for d in 0..dim {
            z[d] += ak * f64::from(x[d]);
        }
    }

    let mut logits = vec![0.0_f64; model.num_classes];
    let mut max_l = f64::NEG_INFINITY;
    for c in 0..model.num_classes {
        let mut acc = model.cls_bias[c];
        let row = c * dim;
        for d in 0..dim {
            acc += model.cls_weights[row + d] * z[d];
        }
        logits[c] = acc;
        if acc > max_l {
            max_l = acc;
        }
    }
    let mut probs = vec![0.0_f64; model.num_classes];
    let mut psum = 0.0_f64;
    for c in 0..model.num_classes {
        let e = det_exp((logits[c] - max_l).clamp(-40.0, 0.0));
        probs[c] = e;
        psum += e;
    }
    let mut best_c = 0usize;
    let mut best_p = f64::NEG_INFINITY;
    for (c, prob) in probs.iter_mut().enumerate().take(model.num_classes) {
        *prob /= psum.max(1e-12);
        if *prob > best_p {
            best_p = *prob;
            best_c = c;
        }
    }

    let mut ranked: Vec<(usize, f64)> = attn.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let top_patch_indices = ranked
        .into_iter()
        .take(top_k_patches.clamp(1, 100))
        .map(|(i, _)| i)
        .collect();

    Ok(MilSlidePrediction {
        slide_id: bag.slide_id.clone(),
        predicted_class: model.external_label_for(best_c),
        probabilities: probs,
        patch_attention: attn.into_iter().map(|a| a as f32).collect(),
        top_patch_indices,
    })
}

/// Train a pure-Rust Slide-Level Attention-MIL classifier from slide-level labels alone,
/// automatically running leave-one-slide-out / k-fold slide-level cross-validation grouped
/// strictly by unique `slide_id` when at least 4 unique slides spanning >= 2 classes are provided.
pub fn train_attention_mil(
    bags: &[SlideEmbeddingBag],
    config: &AttentionMilConfig,
) -> EngineResult<MilTrainingReport> {
    if !config.learning_rate.is_finite() || config.learning_rate <= 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "train_attention_mil: learning_rate must be finite and > 0, got {}",
            config.learning_rate
        )));
    }
    if !config.l2_reg.is_finite() || config.l2_reg < 0.0 {
        return Err(EngineError::InvalidInput(format!(
            "train_attention_mil: l2_reg must be finite and >= 0, got {}",
            config.l2_reg
        )));
    }
    if bags.len() < 2 {
        return Err(EngineError::InvalidInput(
            "train_attention_mil: at least 2 labeled slides are required".to_string(),
        ));
    }
    let input_dim = bags
        .iter()
        .find_map(|b| b.patch_embeddings.first().map(Vec::len))
        .unwrap_or(0);
    if input_dim == 0 {
        return Err(EngineError::InvalidInput(
            "train_attention_mil: slide bags contain no patch embeddings".to_string(),
        ));
    }

    let mut distinct_labels = std::collections::BTreeSet::new();
    let mut slide_label_map: std::collections::BTreeMap<&str, usize> =
        std::collections::BTreeMap::new();
    let mut unique_slides: Vec<&str> = Vec::new();
    for bag in bags {
        if bag.patch_embeddings.is_empty() {
            return Err(EngineError::InvalidInput(format!(
                "train_attention_mil: slide '{}' has 0 patches",
                bag.slide_id
            )));
        }
        for p in &bag.patch_embeddings {
            if p.len() != input_dim {
                return Err(EngineError::DimensionMismatch {
                    expected: input_dim.to_string(),
                    actual: p.len().to_string(),
                });
            }
            if p.iter().any(|v| !v.is_finite()) {
                return Err(EngineError::InvalidInput(format!(
                    "train_attention_mil: slide '{}' contains non-finite patch embeddings",
                    bag.slide_id
                )));
            }
        }
        if let Some(&prev_label) = slide_label_map.get(bag.slide_id.as_str()) {
            if prev_label != bag.label {
                return Err(EngineError::InvalidInput(format!(
                    "train_attention_mil: conflicting labels ({prev_label} vs {}) for slide_id '{}'",
                    bag.label, bag.slide_id
                )));
            }
        } else {
            slide_label_map.insert(bag.slide_id.as_str(), bag.label);
            unique_slides.push(bag.slide_id.as_str());
        }
        distinct_labels.insert(bag.label);
    }
    if distinct_labels.len() < 2 {
        return Err(EngineError::InvalidInput(
            "train_attention_mil: slides must span at least 2 distinct classes".to_string(),
        ));
    }

    // Map potentially sparse external labels (e.g. 0, 65535) to contiguous internal class indices.
    let class_labels: Vec<usize> = distinct_labels.into_iter().collect();
    let num_classes = class_labels.len();
    let label_to_idx: std::collections::BTreeMap<usize, usize> = class_labels
        .iter()
        .enumerate()
        .map(|(i, &lbl)| (lbl, i))
        .collect();

    let indexed_bags: Vec<(&SlideEmbeddingBag, usize)> =
        bags.iter().map(|b| (b, label_to_idx[&b.label])).collect();

    let (model, final_loss) = fit_mil_internal(&indexed_bags, input_dim, &class_labels, config);

    let mut train_correct = 0usize;
    for bag in bags {
        let pred = predict_attention_mil(&model, bag, 5)?;
        if pred.predicted_class == bag.label {
            train_correct += 1;
        }
    }
    let train_accuracy = (train_correct as f64) / (bags.len() as f64);

    // Slide-grouped stratified cross-validation: assign folds strictly by unique slide_id so
    // duplicate bags/regions from the same slide never leak across train and validation, and
    // stratify k-fold assignments across classes so every fold retains class balance.
    let mut cv_confusion = vec![vec![0usize; num_classes]; num_classes];
    let n_unique_slides = unique_slides.len();
    let (cv_accuracy, cv_balanced_accuracy) = if n_unique_slides >= 4 {
        let folds = if n_unique_slides <= 20 {
            n_unique_slides
        } else {
            5
        };
        let mut slide_to_fold: std::collections::BTreeMap<&str, usize> =
            std::collections::BTreeMap::new();
        if folds == n_unique_slides {
            for (s_idx, &sid) in unique_slides.iter().enumerate() {
                slide_to_fold.insert(sid, s_idx);
            }
        } else {
            let mut slides_by_class: std::collections::BTreeMap<usize, Vec<&str>> =
                std::collections::BTreeMap::new();
            for &sid in &unique_slides {
                let cls_idx = label_to_idx[&slide_label_map[sid]];
                slides_by_class.entry(cls_idx).or_default().push(sid);
            }
            let mut fold_cursor = 0usize;
            for sids in slides_by_class.values() {
                for &sid in sids {
                    slide_to_fold.insert(sid, fold_cursor % folds);
                    fold_cursor += 1;
                }
            }
        }
        let mut total_eval = 0usize;
        let mut total_hit = 0usize;
        for f in 0..folds {
            let mut train_sub = Vec::new();
            let mut val_sub = Vec::new();
            let mut train_classes = std::collections::BTreeSet::new();
            for &(b, cls_idx) in &indexed_bags {
                if slide_to_fold[b.slide_id.as_str()] == f {
                    val_sub.push((b, cls_idx));
                } else {
                    train_classes.insert(cls_idx);
                    train_sub.push((b, cls_idx));
                }
            }
            if train_sub.len() < 2 || train_classes.len() < 2 || val_sub.is_empty() {
                continue;
            }
            let (fold_model, _) = fit_mil_internal(&train_sub, input_dim, &class_labels, config);
            for (vb, true_idx) in val_sub {
                let pred = predict_attention_mil(&fold_model, vb, 3)?;
                let pred_idx = label_to_idx[&pred.predicted_class];
                cv_confusion[true_idx][pred_idx] += 1;
                total_eval += 1;
                if pred_idx == true_idx {
                    total_hit += 1;
                }
            }
        }
        if total_eval > 0 {
            let acc = (total_hit as f64) / (total_eval as f64);
            let mut recall_sum = 0.0_f64;
            let mut active_classes = 0usize;
            for (c, row) in cv_confusion.iter().enumerate().take(num_classes) {
                let row_total: usize = row.iter().sum();
                if row_total > 0 {
                    active_classes += 1;
                    recall_sum += (row[c] as f64) / (row_total as f64);
                }
            }
            let bal = if active_classes > 0 {
                recall_sum / (active_classes as f64)
            } else {
                0.0
            };
            (Some(acc), Some(bal))
        } else {
            (None, None)
        }
    } else {
        (None, None)
    };

    Ok(MilTrainingReport {
        model,
        num_slides: n_unique_slides,
        num_classes,
        class_labels,
        train_accuracy,
        cv_accuracy,
        cv_balanced_accuracy,
        cv_confusion_matrix: cv_confusion,
        final_loss,
        ruo_notice: "Research Use Only (Not for Clinical Diagnosis)".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn find_similar_tissue_and_pca_separate_two_distinct_morphologies() {
        // 64x64 synthetic RGB brightfield slide: left half dense purple nuclei, right half pink stroma
        let w = 64usize;
        let h = 64usize;
        let mut r = vec![240.0_f64; w * h];
        let mut g = vec![210.0_f64; w * h];
        let mut b = vec![220.0_f64; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                if x < 32 {
                    // Dense hematoxylin-like textured region
                    let dot = if (x % 4 == 0) && (y % 4 == 0) {
                        1.0
                    } else {
                        0.0
                    };
                    r[idx] = 110.0 - 50.0 * dot;
                    g[idx] = 75.0 - 40.0 * dot;
                    b[idx] = 165.0 - 20.0 * dot;
                } else {
                    // Smooth eosinophilic stroma
                    r[idx] = 225.0;
                    g[idx] = 155.0;
                    b[idx] = 185.0;
                }
            }
        }
        let grid = extract_patch_embeddings(&[&r, &g, &b], w, h, 8, true, None).unwrap();
        assert_eq!(grid.grid_cols, 8);
        assert_eq!(grid.grid_rows, 8);
        assert_eq!(grid.tissue_patch_count, 64);

        // Query left half (4, 4) -> top matches should all lie in left half (x < 32)
        let sim = find_similar_tissue(&grid, &[(4.0, 4.0)], &[(52.0, 32.0)], 16).unwrap();
        assert_eq!(sim.top_matches.len(), 16);
        assert!(sim.top_matches.iter().all(|m| m.x_px < 32));

        let pca = compute_embedding_pca_rgb(&grid, 7).unwrap();
        assert_eq!(pca.rgb_bytes.len(), 64 * 3);
        assert!(pca.explained_variance_ratio[0] > 0.3);

        let cl = cluster_patch_embeddings(&grid, 2, 7).unwrap();
        assert_eq!(cl.summaries.len(), 2);
        // Left-half cluster should be consistent and distinct from right-half cluster
        let left_lbl = cl.labels[0];
        let right_lbl = cl.labels[7];
        assert_ne!(left_lbl, right_lbl);
    }

    #[test]
    fn attention_mil_learns_key_patch_signal_with_slide_level_cv() {
        // 8 synthetic slides: class 1 contains 1 key positive patch `[1, 0, 0, 0]`, class 0 only background patches
        let mut bags = Vec::new();
        for s in 0..8 {
            let is_pos = s % 2 == 1;
            let mut patches = vec![
                vec![0.0_f32, 0.9, 0.1, 0.0],
                vec![0.0_f32, 0.85, 0.15, 0.0],
                vec![0.0_f32, 0.8, 0.2, 0.0],
            ];
            if is_pos {
                patches.push(vec![0.98_f32, 0.02, 0.0, 0.0]);
            } else {
                patches.push(vec![0.05_f32, 0.9, 0.05, 0.0]);
            }
            bags.push(SlideEmbeddingBag {
                slide_id: format!("slide_{s}"),
                label: usize::from(is_pos),
                patch_embeddings: patches,
            });
        }
        let report = train_attention_mil(&bags, &AttentionMilConfig::default()).unwrap();
        assert_eq!(report.num_slides, 8);
        assert!(report.train_accuracy >= 0.99);
        assert!(report.cv_accuracy.unwrap() >= 0.85);
        // On a positive slide, the key patch (index 3) should receive the highest attention
        let pred = predict_attention_mil(&report.model, &bags[1], 1).unwrap();
        assert_eq!(pred.predicted_class, 1);
        assert_eq!(pred.top_patch_indices[0], 3);
    }

    #[test]
    fn test_mil_slide_grouped_cv_and_conflict_rejection() {
        let mut bags = Vec::new();
        for s in 0..4usize {
            let is_pos = s % 2 == 1;
            let mut patches = vec![vec![0.0_f32; 8]; 4];
            if is_pos {
                patches[0][0] = 3.0;
            } else {
                patches[0][1] = 3.0;
            }
            // Two bags sharing the exact same slide_id with the same label
            bags.push(SlideEmbeddingBag {
                slide_id: format!("slide_{s}"),
                label: usize::from(is_pos),
                patch_embeddings: patches.clone(),
            });
            bags.push(SlideEmbeddingBag {
                slide_id: format!("slide_{s}"),
                label: usize::from(is_pos),
                patch_embeddings: patches,
            });
        }
        let cfg = AttentionMilConfig::default();
        let rep = train_attention_mil(&bags, &cfg).unwrap();
        assert_eq!(rep.num_slides, 4);

        // Conflicting labels on the same slide_id must be rejected
        let mut bad = bags;
        bad[1].label = 1;
        assert!(train_attention_mil(&bad, &cfg).is_err());
    }

    #[test]
    fn test_mil_sparse_class_labels_no_quadratic_alloc() {
        let mut bags = Vec::new();
        for s in 0..6usize {
            let is_high = s % 2 == 1;
            let mut patches = vec![vec![0.0_f32; 8]; 4];
            if is_high {
                patches[1][0] = 4.0;
            } else {
                patches[1][1] = 4.0;
            }
            bags.push(SlideEmbeddingBag {
                slide_id: format!("sparse_{s}"),
                label: if is_high { 65535 } else { 0 },
                patch_embeddings: patches,
            });
        }
        let rep = train_attention_mil(&bags, &AttentionMilConfig::default()).unwrap();
        assert_eq!(rep.class_labels, vec![0, 65535]);
        assert_eq!(rep.model.num_classes, 2);
        assert_eq!(rep.model.cls_weights.len(), 2 * 8);
        let pred = predict_attention_mil(&rep.model, &bags[1], 1).unwrap();
        assert_eq!(pred.predicted_class, 65535);
    }

    #[test]
    fn test_uniform_stained_field_and_constant_cosine_heatmap() {
        // Uniform stained brightfield field (dark purple H&E RGB=(80, 40, 120), no white glass)
        let (w, h) = (32usize, 32usize);
        let r = vec![80.0_f64; w * h];
        let g = vec![40.0_f64; w * h];
        let b = vec![120.0_f64; w * h];
        let grid = extract_patch_embeddings(&[&r, &g, &b], w, h, 16, true, None).unwrap();
        assert!(
            grid.tissue_patch_count == 4,
            "uniform stained brightfield field must not collapse to white glass, got {} tissue patches",
            grid.tissue_patch_count
        );
        // Constant-score similarity against identical patch must produce heatmap value 1.0, not 0.0
        let sim = find_similar_tissue(&grid, &[(4.0, 4.0)], &[], 2).unwrap();
        for &v in &sim.heatmap {
            assert!(
                (v - 1.0).abs() < 1e-4,
                "constant cosine similarity heatmap must preserve score ~1.0, got {v}"
            );
        }
    }

    #[test]
    fn test_embedding_and_mil_validate_rejects_malformed() {
        let bad_grid = PatchEmbeddingGrid {
            image_width: 32,
            image_height: 32,
            channels: 3,
            patch_size: 0,
            grid_cols: 2,
            grid_rows: 2,
            embedding_dim: 4,
            tissue_patch_count: 0,
            modality: "brightfield".into(),
            patches: Vec::new(),
        };
        assert!(bad_grid.validate().is_err());

        let bad_mil = TrainedAttentionMil {
            input_dim: 4,
            hidden_dim: 2,
            num_classes: 2,
            class_labels: vec![0, 1],
            v_weights: vec![f64::NAN; 8],
            v_bias: vec![0.0; 2],
            attn_weights: vec![0.0; 2],
            cls_weights: vec![0.0; 8],
            cls_bias: vec![0.0; 2],
        };
        assert!(bad_mil.validate().is_err());
    }
}
