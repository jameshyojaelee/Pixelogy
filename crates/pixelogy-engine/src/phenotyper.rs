//! Pure-Rust, `#![forbid(unsafe_code)]`, `ChaCha8Rng` + `libm`-deterministic
//! **Cell Phenotyper & Spatial-Gap / Slide-Level Holdout Validation Engine**.
//!
//! Extracts per-cell morphology, nuclear/cytoplasmic ring intensity, and local microenvironment
//! features across brightfield (H&E/IHC) or multiplex IF channels, trains a deterministic
//! multi-class classifier on CPU in milliseconds, and validates honestly via either
//! spatial-gap holdout (excluding a physical buffer zone around held-out tissue to prevent
//! spatial autocorrelation leakage) or whole-slide leave-slide-out holdout.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    det_exp, det_floor, det_hypot, det_ln, det_sqrt, deterministic_rng, deterministic_shuffle,
    NeumaierSum,
};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellFeatureSample {
    pub cell_id: u32,
    pub slide_id: String,
    pub x_px: f64,
    pub y_px: f64,
    /// Optional ground-truth / user-annotated phenotype class label (`None` for unlabeled cells).
    pub label: Option<String>,
    pub features: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "mode", rename_all = "snake_case")]
pub enum HoldoutStrategy {
    /// Holds out contiguous spatial tiles with a spatial exclusion buffer (`gap_px`)
    /// so adjacent cells cannot leak between train and validation.
    SpatialBlockGap { val_fraction: f64, gap_px: f64 },
    /// Holds out entire slides (`slide_id`) when multiple slides are present.
    LeaveSlideOut,
}

impl Default for HoldoutStrategy {
    fn default() -> Self {
        Self::SpatialBlockGap {
            val_fraction: 0.20,
            gap_px: 32.0,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct PhenotyperConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub l2_reg: f64,
    pub seed: u64,
    pub holdout: HoldoutStrategy,
    /// Optional feature extraction radius in pixels (e.g. `ring_radius_px`) used to check
    /// whether `SpatialBlockGap::gap_px` is at least `2 * feature_radius_px`.
    #[serde(default)]
    pub feature_radius_px: Option<f64>,
}

impl Default for PhenotyperConfig {
    fn default() -> Self {
        Self {
            epochs: 120,
            learning_rate: 0.15,
            l2_reg: 1e-3,
            seed: 42,
            holdout: HoldoutStrategy::default(),
            feature_radius_px: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PerClassMetric {
    pub class_name: String,
    pub support: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HoldoutValidationReport {
    pub strategy: String,
    pub train_count: usize,
    pub gap_excluded_count: usize,
    pub val_count: usize,
    #[serde(default)]
    pub eligible_val_count: usize,
    #[serde(default)]
    pub evaluated_val_count: usize,
    #[serde(default)]
    pub total_folds: usize,
    #[serde(default)]
    pub evaluated_folds: usize,
    #[serde(default)]
    pub skipped_folds: usize,
    #[serde(default)]
    pub evaluated_classes: usize,
    pub accuracy: f64,
    pub balanced_accuracy: f64,
    pub macro_f1: f64,
    pub classes: Vec<String>,
    pub confusion_matrix: Vec<Vec<usize>>,
    pub per_class: Vec<PerClassMetric>,
    pub validated: bool,
    pub warning: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainedCellPhenotyper {
    pub classes: Vec<String>,
    pub feature_dim: usize,
    pub feature_mean: Vec<f64>,
    pub feature_inv_std: Vec<f64>,
    /// Row-major `num_classes * feature_dim` weights.
    pub weights: Vec<f64>,
    pub bias: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellPhenotypePrediction {
    pub cell_id: u32,
    pub slide_id: String,
    pub x_px: f64,
    pub y_px: f64,
    pub predicted_class: String,
    pub confidence: f64,
    pub probabilities: Vec<f64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellPhenotyperReport {
    pub model: TrainedCellPhenotyper,
    pub validation: HoldoutValidationReport,
    pub predictions: Vec<CellPhenotypePrediction>,
    pub class_counts: BTreeMap<String, usize>,
    pub ruo_notice: String,
}

/// Extract deterministic core + ring microenvironment features for cell centroids across
/// any `1..C` channel image (brightfield RGB or multiplex fluorescence).
pub fn extract_cell_features_from_image(
    channel_planes: &[&[f64]],
    width: usize,
    height: usize,
    cells: &[(u32, f64, f64, Option<String>)],
    slide_id: &str,
    core_radius_px: f64,
    ring_radius_px: f64,
) -> EngineResult<Vec<CellFeatureSample>> {
    if channel_planes.is_empty() || width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "extract_cell_features_from_image: non-empty image required".to_string(),
        ));
    }
    let npix = width.saturating_mul(height);
    for plane in channel_planes {
        if plane.len() != npix {
            return Err(EngineError::DimensionMismatch {
                expected: npix.to_string(),
                actual: plane.len().to_string(),
            });
        }
    }
    let r_core = core_radius_px.clamp(1.5, 32.0);
    let r_ring = ring_radius_px.clamp(r_core + 1.5, 48.0);
    let r_ceil = det_floor(r_ring) as isize + 1;

    let mut out = Vec::with_capacity(cells.len());
    for (cell_id, cx, cy, label) in cells {
        let mut feats = Vec::with_capacity(channel_planes.len() * 6);
        let ix0 = det_floor(*cx) as isize;
        let iy0 = det_floor(*cy) as isize;

        for plane in channel_planes {
            let mut core_sum = NeumaierSum::new();
            let mut core_sq = NeumaierSum::new();
            let mut core_n = 0usize;
            let mut core_min = f64::INFINITY;
            let mut core_max = f64::NEG_INFINITY;

            let mut ring_sum = NeumaierSum::new();
            let mut ring_sq = NeumaierSum::new();
            let mut ring_n = 0usize;

            for dy in -r_ceil..=r_ceil {
                let y = iy0 + dy;
                if y < 0 || (y as usize) >= height {
                    continue;
                }
                for dx in -r_ceil..=r_ceil {
                    let x = ix0 + dx;
                    if x < 0 || (x as usize) >= width {
                        continue;
                    }
                    let dist = det_hypot((x as f64) - cx, (y as f64) - cy);
                    if dist > r_ring {
                        continue;
                    }
                    let val = plane[(y as usize) * width + (x as usize)];
                    if !val.is_finite() {
                        continue;
                    }
                    if dist <= r_core {
                        core_sum.add(val);
                        core_sq.add(val * val);
                        core_n += 1;
                        if val < core_min {
                            core_min = val;
                        }
                        if val > core_max {
                            core_max = val;
                        }
                    } else {
                        ring_sum.add(val);
                        ring_sq.add(val * val);
                        ring_n += 1;
                    }
                }
            }

            let c_mean = if core_n > 0 {
                core_sum.total() / (core_n as f64)
            } else {
                0.0
            };
            let c_std = if core_n > 1 {
                det_sqrt(((core_sq.total() / (core_n as f64)) - c_mean * c_mean).max(0.0))
            } else {
                0.0
            };
            let r_mean = if ring_n > 0 {
                ring_sum.total() / (ring_n as f64)
            } else {
                c_mean
            };
            let r_std = if ring_n > 1 {
                det_sqrt(((ring_sq.total() / (ring_n as f64)) - r_mean * r_mean).max(0.0))
            } else {
                0.0
            };
            let c_span = if core_n > 0 && core_max >= core_min {
                core_max - core_min
            } else {
                0.0
            };

            feats.push(c_mean);
            feats.push(c_std);
            feats.push(r_mean);
            feats.push(r_std);
            feats.push(c_mean - r_mean); // core-vs-cytoplasm/stroma contrast
            feats.push(c_span);
        }

        out.push(CellFeatureSample {
            cell_id: *cell_id,
            slide_id: slide_id.to_string(),
            x_px: *cx,
            y_px: *cy,
            label: label.clone(),
            features: feats,
        });
    }
    Ok(out)
}

fn fit_softmax_model(
    samples: &[&CellFeatureSample],
    class_to_idx: &BTreeMap<String, usize>,
    classes: &[String],
    config: &PhenotyperConfig,
) -> TrainedCellPhenotyper {
    let dim = samples.first().map(|s| s.features.len()).unwrap_or(0);
    let num_classes = classes.len();
    let n = samples.len().max(1);

    let mut mean = vec![0.0_f64; dim];
    let mut finite_cnt = vec![0usize; dim];
    for s in samples {
        for d in 0..dim {
            let v = s.features[d];
            if v.is_finite() {
                mean[d] += v;
                finite_cnt[d] += 1;
            }
        }
    }
    for d in 0..dim {
        if finite_cnt[d] > 0 {
            mean[d] /= finite_cnt[d] as f64;
        } else {
            mean[d] = 0.0;
        }
    }

    let mut var = vec![0.0_f64; dim];
    for s in samples {
        for d in 0..dim {
            let v = s.features[d];
            if v.is_finite() {
                let diff = v - mean[d];
                var[d] += diff * diff;
            }
        }
    }
    let inv_std: Vec<f64> = var
        .iter()
        .enumerate()
        .map(|(d, &v)| {
            let denom = finite_cnt[d].max(1) as f64;
            let sd = det_sqrt((v / denom).max(0.0));
            if sd.is_finite() && sd > 1e-8 {
                1.0 / sd
            } else {
                1.0
            }
        })
        .collect();

    // Inverse-frequency class weights so rare immune subsets are not drowned out
    let mut class_counts = vec![0usize; num_classes];
    for s in samples {
        if let Some(ref lbl) = s.label {
            if let Some(&ci) = class_to_idx.get(lbl) {
                class_counts[ci] += 1;
            }
        }
    }
    let class_weights: Vec<f64> = class_counts
        .iter()
        .map(|&c| {
            if c > 0 {
                (n as f64) / ((num_classes as f64) * (c as f64))
            } else {
                1.0
            }
        })
        .collect();

    let mut weights = vec![0.0_f64; num_classes * dim];
    let mut bias = vec![0.0_f64; num_classes];
    let epochs = config.epochs.clamp(10, 600);
    let lr = config.learning_rate.clamp(1e-4, 2.0);
    let l2 = config.l2_reg.max(0.0);
    // Scale L2 penalty per sample step by 1 / N so one epoch applies epoch-level regularization `l2`
    // invariant to training cohort size `N`.
    let l2_per_step = l2 / (n as f64);

    let mut rng = deterministic_rng(config.seed);
    let mut order: Vec<usize> = (0..samples.len()).collect();
    let mut z_buf = vec![0.0_f64; dim];
    let mut logits = vec![0.0_f64; num_classes];
    let mut probs = vec![0.0_f64; num_classes];

    for epoch in 0..epochs {
        deterministic_shuffle(&mut rng, &mut order);
        let step_lr = lr / (1.0 + 0.015 * (epoch as f64));
        for &si in &order {
            let s = samples[si];
            let Some(ref lbl) = s.label else {
                continue;
            };
            let Some(&target) = class_to_idx.get(lbl) else {
                continue;
            };
            for d in 0..dim {
                let fv = s.features[d];
                z_buf[d] = if fv.is_finite() {
                    ((fv - mean[d]) * inv_std[d]).clamp(-10.0, 10.0)
                } else {
                    0.0
                };
            }
            let mut max_l = f64::NEG_INFINITY;
            for c in 0..num_classes {
                let mut acc = bias[c];
                let row = c * dim;
                for d in 0..dim {
                    acc += weights[row + d] * z_buf[d];
                }
                logits[c] = acc;
                if acc > max_l {
                    max_l = acc;
                }
            }
            let mut psum = 0.0_f64;
            for c in 0..num_classes {
                let e = det_exp((logits[c] - max_l).clamp(-40.0, 0.0));
                probs[c] = e;
                psum += e;
            }
            let inv_p = 1.0 / psum.max(1e-12);
            let cw = class_weights[target];
            for c in 0..num_classes {
                let p = probs[c] * inv_p;
                let err = cw * (p - if c == target { 1.0 } else { 0.0 });
                let row = c * dim;
                for d in 0..dim {
                    weights[row + d] -= step_lr * (err * z_buf[d] + l2_per_step * weights[row + d]);
                }
                bias[c] -= step_lr * err;
            }
        }
    }

    let _ = det_ln(1.0);
    TrainedCellPhenotyper {
        classes: classes.to_vec(),
        feature_dim: dim,
        feature_mean: mean,
        feature_inv_std: inv_std,
        weights,
        bias,
    }
}

/// Predict phenotype class and probabilities for a single feature vector.
pub fn predict_cell_sample(
    model: &TrainedCellPhenotyper,
    sample: &CellFeatureSample,
) -> EngineResult<CellPhenotypePrediction> {
    if sample.features.len() != model.feature_dim {
        return Err(EngineError::DimensionMismatch {
            expected: model.feature_dim.to_string(),
            actual: sample.features.len().to_string(),
        });
    }
    let num_classes = model.classes.len();
    let dim = model.feature_dim;
    if num_classes == 0 {
        return Err(EngineError::InvalidInput(
            "predict_cell_sample: model has zero classes".to_string(),
        ));
    }
    let mut logits = vec![0.0_f64; num_classes];
    let mut max_l = f64::NEG_INFINITY;
    for c in 0..num_classes {
        let mut acc = if model.bias[c].is_finite() {
            model.bias[c]
        } else {
            0.0
        };
        let row = c * dim;
        for d in 0..dim {
            let fv = sample.features[d];
            let m = model.feature_mean[d];
            let inv_s = model.feature_inv_std[d];
            let w = model.weights[row + d];
            let z = if fv.is_finite() && m.is_finite() && inv_s.is_finite() {
                ((fv - m) * inv_s).clamp(-10.0, 10.0)
            } else {
                0.0
            };
            if w.is_finite() {
                acc += w * z;
            }
        }
        if !acc.is_finite() {
            acc = 0.0;
        }
        logits[c] = acc;
        if acc > max_l {
            max_l = acc;
        }
    }
    if !max_l.is_finite() {
        max_l = 0.0;
    }
    let mut probs = vec![0.0_f64; num_classes];
    let mut psum = 0.0_f64;
    for c in 0..num_classes {
        let e = det_exp((logits[c] - max_l).clamp(-40.0, 0.0));
        let e_clean = if e.is_finite() && e >= 0.0 { e } else { 0.0 };
        probs[c] = e_clean;
        psum += e_clean;
    }
    let mut best_c = 0usize;
    let mut best_p = -1.0_f64;
    if psum > 1e-12 && psum.is_finite() {
        for (c, prob) in probs.iter_mut().enumerate().take(num_classes) {
            *prob = (*prob / psum).clamp(0.0, 1.0);
            if *prob > best_p {
                best_p = *prob;
                best_c = c;
            }
        }
    } else {
        let unif = 1.0 / (num_classes as f64);
        probs.fill(unif);
        best_p = unif;
    }
    Ok(CellPhenotypePrediction {
        cell_id: sample.cell_id,
        slide_id: sample.slide_id.clone(),
        x_px: sample.x_px,
        y_px: sample.y_px,
        predicted_class: model.classes[best_c].clone(),
        confidence: best_p,
        probabilities: probs,
    })
}

#[allow(clippy::too_many_arguments)]
fn summarize_confusion(
    classes: &[String],
    confusion: &[Vec<usize>],
    strategy: String,
    train_count: usize,
    gap_excluded_count: usize,
    eligible_val_count: usize,
    total_folds: usize,
    evaluated_folds: usize,
    skipped_folds: usize,
    initial_warnings: Vec<String>,
) -> HoldoutValidationReport {
    let k = classes.len();
    let mut total = 0usize;
    let mut correct = 0usize;
    for (i, row) in confusion.iter().enumerate().take(k) {
        for (j, &cnt) in row.iter().enumerate().take(k) {
            total += cnt;
            if i == j {
                correct += cnt;
            }
        }
    }
    let accuracy = if total > 0 {
        (correct as f64) / (total as f64)
    } else {
        0.0
    };

    let mut per_class = Vec::with_capacity(k);
    let mut recall_sum = 0.0_f64;
    let mut f1_sum = 0.0_f64;
    let mut active = 0usize;
    for c in 0..k {
        let tp = confusion[c][c];
        let row_sum: usize = confusion[c].iter().sum();
        let col_sum: usize = (0..k).map(|r| confusion[r][c]).sum();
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
            2.0 * precision * recall / (precision + recall)
        } else {
            0.0
        };
        if row_sum > 0 {
            active += 1;
            recall_sum += recall;
            f1_sum += f1;
        }
        per_class.push(PerClassMetric {
            class_name: classes[c].clone(),
            support: row_sum,
            precision,
            recall,
            f1,
        });
    }

    let balanced_accuracy = if active > 0 {
        recall_sum / (active as f64)
    } else {
        0.0
    };
    let macro_f1 = if active > 0 {
        f1_sum / (active as f64)
    } else {
        0.0
    };

    let mut warnings = initial_warnings;
    let mut validated = total > 0 && evaluated_folds > 0;
    if total > 0 && active < 2 {
        validated = false;
        warnings.push(format!(
            "Validation set contained only {active} class(es); at least 2 classes are required for validated holdout metrics."
        ));
    }
    if skipped_folds > 0 {
        let insufficient_sample_cov = eligible_val_count == 0 || total * 2 < eligible_val_count;
        let insufficient_fold_cov = total_folds == 0 || evaluated_folds * 2 < total_folds;
        if insufficient_sample_cov || insufficient_fold_cov {
            validated = false;
            warnings.push(format!(
                "Skipped {skipped_folds}/{total_folds} validation fold(s) leaving insufficient coverage ({total}/{eligible_val_count} eligible samples evaluated)."
            ));
        } else {
            warnings.push(format!(
                "Skipped {skipped_folds}/{total_folds} validation fold(s); evaluated {total}/{eligible_val_count} eligible samples."
            ));
        }
    }

    let warning = if warnings.is_empty() {
        None
    } else {
        Some(warnings.join(" "))
    };

    HoldoutValidationReport {
        strategy,
        train_count,
        gap_excluded_count,
        val_count: total,
        eligible_val_count,
        evaluated_val_count: total,
        total_folds,
        evaluated_folds,
        skipped_folds,
        evaluated_classes: active,
        accuracy,
        balanced_accuracy,
        macro_f1,
        classes: classes.to_vec(),
        confusion_matrix: confusion.to_vec(),
        per_class,
        validated,
        warning,
    }
}

/// Partition labeled `(x_px, y_px)` samples into `(train_indices, gap_excluded_indices, val_indices)`
/// using a contiguous spatial holdout strip plus a spatial exclusion gap buffer (`gap_px`).
pub fn split_spatial_block_with_gap(
    points: &[(f64, f64)],
    val_fraction: f64,
    gap_px: f64,
) -> (Vec<usize>, Vec<usize>, Vec<usize>) {
    if points.is_empty() {
        return (Vec::new(), Vec::new(), Vec::new());
    }
    let val_frac = val_fraction.clamp(0.05, 0.50);
    let gap = gap_px.max(0.0);

    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    for &(x, y) in points {
        if x < min_x {
            min_x = x;
        }
        if x > max_x {
            max_x = x;
        }
        if y < min_y {
            min_y = y;
        }
        if y > max_y {
            max_y = y;
        }
    }
    let split_by_x = (max_x - min_x) >= (max_y - min_y);
    let mut coords: Vec<(f64, usize)> = points
        .iter()
        .enumerate()
        .map(|(i, &(x, y))| (if split_by_x { x } else { y }, i))
        .collect();
    coords.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

    let val_count = ((points.len() as f64) * val_frac).round().max(1.0) as usize;
    let cutoff_idx = coords.len().saturating_sub(val_count);
    let boundary = coords[cutoff_idx].0;

    let mut train = Vec::new();
    let mut gap_excl = Vec::new();
    let mut val = Vec::new();
    for (coord, idx) in coords {
        if coord >= boundary {
            val.push(idx);
        } else if boundary - coord < gap {
            gap_excl.push(idx);
        } else {
            train.push(idx);
        }
    }
    (train, gap_excl, val)
}

/// Train a multi-class cell phenotyper on labeled cells, run spatial-gap or leave-slide-out
/// holdout validation, and classify every cell in `all_samples`.
pub fn train_and_validate_cell_phenotyper(
    all_samples: &[CellFeatureSample],
    config: &PhenotyperConfig,
) -> EngineResult<CellPhenotyperReport> {
    let labeled: Vec<&CellFeatureSample> =
        all_samples.iter().filter(|s| s.label.is_some()).collect();
    if labeled.len() < 4 {
        return Err(EngineError::InvalidInput(
            "train_and_validate_cell_phenotyper: at least 4 labeled cells are required".to_string(),
        ));
    }
    let dim = labeled[0].features.len();
    if dim == 0 {
        return Err(EngineError::InvalidInput(
            "train_and_validate_cell_phenotyper: empty feature vectors".to_string(),
        ));
    }
    for s in all_samples {
        if s.features.len() != dim {
            return Err(EngineError::DimensionMismatch {
                expected: dim.to_string(),
                actual: s.features.len().to_string(),
            });
        }
    }

    let mut class_set = std::collections::BTreeSet::new();
    for s in &labeled {
        if let Some(ref lbl) = s.label {
            class_set.insert(lbl.clone());
        }
    }
    if class_set.len() < 2 {
        return Err(EngineError::InvalidInput(
            "train_and_validate_cell_phenotyper: labeled cells must span at least 2 classes"
                .to_string(),
        ));
    }
    let classes: Vec<String> = class_set.into_iter().collect();
    let class_to_idx: BTreeMap<String, usize> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.clone(), i))
        .collect();
    let k = classes.len();

    let check_spatial_gap_warning = |gap_px: f64, warnings: &mut Vec<String>| {
        if let Some(radius) = config.feature_radius_px {
            if radius.is_finite() && radius > 0.0 {
                let min_safe_gap = 2.0 * radius;
                if gap_px < min_safe_gap {
                    warnings.push(format!(
                        "Spatial exclusion gap ({gap_px:.1}px) is smaller than 2 * feature_radius_px ({min_safe_gap:.1}px); train and validation cells may share overlapping feature neighborhoods."
                    ));
                }
            }
        } else if gap_px <= 0.0 {
            warnings.push(
                "Spatial exclusion gap is <= 0px; adjacent cells across the holdout boundary may leak spatial context."
                    .to_string(),
            );
        }
    };

    let distinct_class_count = |subset: &[&CellFeatureSample]| -> usize {
        subset
            .iter()
            .filter_map(|s| s.label.as_deref())
            .collect::<std::collections::BTreeSet<_>>()
            .len()
    };

    let validation = match config.holdout {
        HoldoutStrategy::LeaveSlideOut => {
            let slides: Vec<String> = labeled
                .iter()
                .map(|s| s.slide_id.clone())
                .collect::<std::collections::BTreeSet<_>>()
                .into_iter()
                .collect();
            if slides.len() < 2 {
                let fallback_gap = 24.0;
                let pts: Vec<(f64, f64)> = labeled.iter().map(|s| (s.x_px, s.y_px)).collect();
                let (tr, gap_ex, va) = split_spatial_block_with_gap(&pts, 0.20, fallback_gap);
                let mut confusion = vec![vec![0usize; k]; k];
                let mut warnings = vec![
                    "Only 1 slide provided; fell back to spatial-gap holdout validation."
                        .to_string(),
                ];
                check_spatial_gap_warning(fallback_gap, &mut warnings);
                let tr_samples: Vec<&CellFeatureSample> = tr.iter().map(|&i| labeled[i]).collect();
                let (eval_folds, skip_folds) = if tr_samples.len() >= 2
                    && distinct_class_count(&tr_samples) >= 2
                    && !va.is_empty()
                {
                    let fold_model =
                        fit_softmax_model(&tr_samples, &class_to_idx, &classes, config);
                    for &vi in &va {
                        let pred = predict_cell_sample(&fold_model, labeled[vi])?;
                        let ti = class_to_idx[labeled[vi].label.as_ref().unwrap()];
                        let pi = class_to_idx[&pred.predicted_class];
                        confusion[ti][pi] += 1;
                    }
                    (1, 0)
                } else {
                    warnings.push(
                            "Insufficient multi-class training samples after spatial gap exclusion for holdout validation."
                                .to_string(),
                        );
                    (0, 1)
                };
                summarize_confusion(
                    &classes,
                    &confusion,
                    "spatial_block_gap_fallback".to_string(),
                    tr.len(),
                    gap_ex.len(),
                    va.len(),
                    1,
                    eval_folds,
                    skip_folds,
                    warnings,
                )
            } else {
                let mut confusion = vec![vec![0usize; k]; k];
                let mut evaluated_folds = 0usize;
                let mut skipped_folds = 0usize;
                for held_slide in &slides {
                    let tr_samples: Vec<&CellFeatureSample> = labeled
                        .iter()
                        .copied()
                        .filter(|s| &s.slide_id != held_slide)
                        .collect();
                    let va_samples: Vec<&CellFeatureSample> = labeled
                        .iter()
                        .copied()
                        .filter(|s| &s.slide_id == held_slide)
                        .collect();
                    if tr_samples.len() < 2
                        || distinct_class_count(&tr_samples) < 2
                        || va_samples.is_empty()
                    {
                        skipped_folds += 1;
                        continue;
                    }
                    evaluated_folds += 1;
                    let fold_model =
                        fit_softmax_model(&tr_samples, &class_to_idx, &classes, config);
                    for vs in va_samples {
                        let pred = predict_cell_sample(&fold_model, vs)?;
                        let ti = class_to_idx[vs.label.as_ref().unwrap()];
                        let pi = class_to_idx[&pred.predicted_class];
                        confusion[ti][pi] += 1;
                    }
                }
                summarize_confusion(
                    &classes,
                    &confusion,
                    "leave_slide_out".to_string(),
                    labeled.len(),
                    0,
                    labeled.len(),
                    slides.len(),
                    evaluated_folds,
                    skipped_folds,
                    Vec::new(),
                )
            }
        }
        HoldoutStrategy::SpatialBlockGap {
            val_fraction,
            gap_px,
        } => {
            let mut by_slide: BTreeMap<String, Vec<usize>> = BTreeMap::new();
            for (idx, s) in labeled.iter().enumerate() {
                by_slide.entry(s.slide_id.clone()).or_default().push(idx);
            }
            let mut confusion = vec![vec![0usize; k]; k];
            let mut warnings = Vec::new();
            check_spatial_gap_warning(gap_px, &mut warnings);

            if by_slide.len() <= 1 {
                let pts: Vec<(f64, f64)> = labeled
                    .iter()
                    .map(|s| {
                        (
                            if s.x_px.is_finite() { s.x_px } else { 0.0 },
                            if s.y_px.is_finite() { s.y_px } else { 0.0 },
                        )
                    })
                    .collect();
                let (tr, gap_ex, va) = split_spatial_block_with_gap(&pts, val_fraction, gap_px);
                let tr_samples: Vec<&CellFeatureSample> = tr.iter().map(|&i| labeled[i]).collect();
                let (eval_folds, skip_folds) = if tr_samples.len() < 2
                    || distinct_class_count(&tr_samples) < 2
                    || va.is_empty()
                {
                    warnings.push(
                        "Insufficient multi-class samples after spatial gap exclusion for holdout validation."
                            .to_string(),
                    );
                    (0, 1)
                } else {
                    let fold_model =
                        fit_softmax_model(&tr_samples, &class_to_idx, &classes, config);
                    for &vi in &va {
                        let pred = predict_cell_sample(&fold_model, labeled[vi])?;
                        let ti = class_to_idx[labeled[vi].label.as_ref().unwrap()];
                        let pi = class_to_idx[&pred.predicted_class];
                        confusion[ti][pi] += 1;
                    }
                    (1, 0)
                };
                summarize_confusion(
                    &classes,
                    &confusion,
                    format!("spatial_block_gap({gap_px:.0}px)"),
                    tr.len(),
                    gap_ex.len(),
                    va.len(),
                    1,
                    eval_folds,
                    skip_folds,
                    warnings,
                )
            } else {
                // Multi-slide spatial holdout: partition each slide in its OWN local coordinate frame
                // (never pooling local (x, y) across distinct slides) and evaluate each slide's spatial
                // holdout block strictly against a model trained on the OTHER slides' training blocks
                // (preventing both coordinate-space collision and same-slide batch leakage).
                let mut per_slide_splits: Vec<[Vec<usize>; 3]> = Vec::with_capacity(by_slide.len());
                let mut total_tr = 0usize;
                let mut total_gap = 0usize;
                let mut total_va = 0usize;

                for idxs in by_slide.into_values() {
                    let pts: Vec<(f64, f64)> = idxs
                        .iter()
                        .map(|&i| {
                            let s = labeled[i];
                            (
                                if s.x_px.is_finite() { s.x_px } else { 0.0 },
                                if s.y_px.is_finite() { s.y_px } else { 0.0 },
                            )
                        })
                        .collect();
                    let (tr_loc, gap_loc, va_loc) =
                        split_spatial_block_with_gap(&pts, val_fraction, gap_px);
                    let tr_g: Vec<usize> = tr_loc.into_iter().map(|l| idxs[l]).collect();
                    let gap_g: Vec<usize> = gap_loc.into_iter().map(|l| idxs[l]).collect();
                    let va_g: Vec<usize> = va_loc.into_iter().map(|l| idxs[l]).collect();
                    total_tr += tr_g.len();
                    total_gap += gap_g.len();
                    total_va += va_g.len();
                    per_slide_splits.push([tr_g, gap_g, va_g]);
                }

                let total_folds = per_slide_splits.len();
                let mut eval_folds = 0usize;
                let mut skip_folds = 0usize;

                for (held_idx, [_tr_h, _gap_h, va_h]) in per_slide_splits.iter().enumerate() {
                    if va_h.is_empty() {
                        skip_folds += 1;
                        continue;
                    }
                    let mut tr_samples: Vec<&CellFeatureSample> = Vec::new();
                    for (other_idx, [tr_o, _gap_o, _va_o]) in per_slide_splits.iter().enumerate() {
                        if other_idx != held_idx {
                            for &gi in tr_o {
                                tr_samples.push(labeled[gi]);
                            }
                        }
                    }
                    if tr_samples.len() < 2 || distinct_class_count(&tr_samples) < 2 {
                        skip_folds += 1;
                        continue;
                    }
                    eval_folds += 1;
                    let fold_model =
                        fit_softmax_model(&tr_samples, &class_to_idx, &classes, config);
                    for &vi in va_h {
                        let pred = predict_cell_sample(&fold_model, labeled[vi])?;
                        let ti = class_to_idx[labeled[vi].label.as_ref().unwrap()];
                        let pi = class_to_idx[&pred.predicted_class];
                        confusion[ti][pi] += 1;
                    }
                }
                if eval_folds == 0 {
                    warnings.push(
                        "Insufficient cross-slide multi-class training samples after per-slide spatial gap exclusion."
                            .to_string(),
                    );
                }
                summarize_confusion(
                    &classes,
                    &confusion,
                    format!("spatial_block_gap({gap_px:.0}px)"),
                    total_tr,
                    total_gap,
                    total_va,
                    total_folds,
                    eval_folds,
                    skip_folds,
                    warnings,
                )
            }
        }
    };

    // Fit final production model on all labeled cells
    let model = fit_softmax_model(&labeled, &class_to_idx, &classes, config);

    let mut predictions = Vec::with_capacity(all_samples.len());
    let mut class_counts: BTreeMap<String, usize> = BTreeMap::new();
    for s in all_samples {
        let pred = predict_cell_sample(&model, s)?;
        *class_counts
            .entry(pred.predicted_class.clone())
            .or_insert(0) += 1;
        predictions.push(pred);
    }

    Ok(CellPhenotyperReport {
        model,
        validation,
        predictions,
        class_counts,
        ruo_notice: "Research Use Only (Not for Clinical Diagnosis)".to_string(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phenotyper_separates_two_cell_types_with_spatial_gap_and_slide_holdout() {
        let mut samples = Vec::new();
        for i in 0..40u32 {
            let is_tumor = i % 2 == 0;
            let slide_id = if i < 20 { "slide_A" } else { "slide_B" }.to_string();
            let x = (i as f64) * 10.0;
            let y = if is_tumor { 20.0 } else { 60.0 };
            let feats = if is_tumor {
                vec![0.85, 0.20, 0.90, 0.15]
            } else {
                vec![0.15, 0.85, 0.12, 0.88]
            };
            samples.push(CellFeatureSample {
                cell_id: i + 1,
                slide_id,
                x_px: x,
                y_px: y,
                label: Some(if is_tumor { "Tumor" } else { "CD8_T" }.to_string()),
                features: feats,
            });
        }
        // Spatial-gap holdout
        let rep =
            train_and_validate_cell_phenotyper(&samples, &PhenotyperConfig::default()).unwrap();
        assert!(rep.validation.validated);
        assert!(rep.validation.gap_excluded_count > 0);
        assert!(rep.validation.accuracy >= 0.95);
        assert!(rep.validation.macro_f1 >= 0.95);

        // Leave-slide-out holdout
        let cfg_lso = PhenotyperConfig {
            holdout: HoldoutStrategy::LeaveSlideOut,
            ..PhenotyperConfig::default()
        };
        let rep_lso = train_and_validate_cell_phenotyper(&samples, &cfg_lso).unwrap();
        assert_eq!(rep_lso.validation.strategy, "leave_slide_out");
        assert!(rep_lso.validation.accuracy >= 0.95);
    }

    #[test]
    fn test_phenotyper_single_class_val_and_gap_radius_warning() {
        // Put all class A on slide A and all class B on slide B: leave-slide-out yields
        // single-class training folds, so all folds are skipped and validated MUST be false.
        let mut samples = Vec::new();
        for i in 0..12u32 {
            samples.push(CellFeatureSample {
                cell_id: i + 1,
                slide_id: "slide_a".into(),
                x_px: (i as f64) * 5.0,
                y_px: 10.0,
                features: vec![1.0, 0.0, 0.1 * (i as f64)],
                label: Some("ClassA".into()),
            });
            samples.push(CellFeatureSample {
                cell_id: 100 + i + 1,
                slide_id: "slide_b".into(),
                x_px: (i as f64) * 5.0,
                y_px: 100.0,
                features: vec![0.0, 1.0, 0.1 * (i as f64)],
                label: Some("ClassB".into()),
            });
        }
        let cfg_lso = PhenotyperConfig {
            holdout: HoldoutStrategy::LeaveSlideOut,
            ..PhenotyperConfig::default()
        };
        let rep = train_and_validate_cell_phenotyper(&samples, &cfg_lso).unwrap();
        assert!(
            !rep.validation.validated,
            "single-class/skipped holdout folds must NEVER set validated=true"
        );
        assert_eq!(rep.validation.skipped_folds, 2);
        assert_eq!(rep.validation.evaluated_val_count, 0);
        assert_eq!(rep.validation.eligible_val_count, 24);

        // Spatial exclusion gap smaller than 2 * feature_radius_px must emit a leakage warning
        let cfg_gap = PhenotyperConfig {
            holdout: HoldoutStrategy::SpatialBlockGap {
                val_fraction: 0.3,
                gap_px: 8.0,
            },
            feature_radius_px: Some(12.0),
            ..PhenotyperConfig::default()
        };
        let rep_gap = train_and_validate_cell_phenotyper(&samples, &cfg_gap).unwrap();
        assert!(
            rep_gap
                .validation
                .warning
                .as_deref()
                .unwrap_or("")
                .contains("feature_radius"),
            "expected spatial gap radius warning, got {:?}",
            rep_gap.validation.warning
        );
    }
}
