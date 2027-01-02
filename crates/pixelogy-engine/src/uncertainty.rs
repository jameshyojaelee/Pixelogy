//! "Hardest-30 Cells" Uncertainty Scoring & Active Proofreading Triage Engine.
//!
//! Pure-Rust, zero-unsafe, deterministic (`libm` + `BTreeMap` + `NeumaierSum`) active
//! proofreading triage kernel compiling identically for native desktop/HPC and
//! `wasm32-unknown-unknown`.
//!
//! Combines three orthogonal per-instance uncertainty signals into a bounded `[0, 1]`
//! active triage queue:
//! 1. **Dihedral Test-Time Augmentation (TTA) Disagreement** (`compute_tta_instance_uncertainty`)
//! 2. **Boundary Probability Entropy & Margin Uncertainty** (`compute_boundary_entropy_per_instance`)
//! 3. **Morphological Outlier Z-Score** (`compute_morphology_anomaly`)
//! 4. **Ranked Active Triage Queue & Proofreading Session Tracker** (`build_triage_queue`,
//!    `TriageCellItem`, `TriageSessionSummary`)

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{det_exp, det_fabs, det_log2, det_sqrt, mad_sigma_f64, median_f64, NeumaierSum};

/// Default number of top-ranked ambiguous cells surfaced in the active proofreading queue.
pub const DEFAULT_TRIAGE_TOP_K: usize = 30;

/// Maximum 2D image pixel count (`width * height`) permitted for triage computation.
pub const MAX_TRIAGE_PIXELS: usize = 64_000_000;

/// Supported 2D dihedral group transforms for Test-Time Augmentation (TTA) views.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum DihedralView {
    Identity,
    FlipH,
    FlipV,
    Rot90Cw,
    Rot180,
    Rot270Cw,
}

impl DihedralView {
    /// Inverse dihedral transform satisfying `invert(apply(x)) == x`.
    #[inline]
    pub const fn inverse(self) -> Self {
        match self {
            Self::Identity => Self::Identity,
            Self::FlipH => Self::FlipH,
            Self::FlipV => Self::FlipV,
            Self::Rot90Cw => Self::Rot270Cw,
            Self::Rot180 => Self::Rot180,
            Self::Rot270Cw => Self::Rot90Cw,
        }
    }

    /// Output `(width, height)` after applying this transform to an image of `(width, height)`.
    #[inline]
    pub const fn output_dims(self, width: usize, height: usize) -> (usize, usize) {
        match self {
            Self::Identity | Self::FlipH | Self::FlipV | Self::Rot180 => (width, height),
            Self::Rot90Cw | Self::Rot270Cw => (height, width),
        }
    }
}

/// Apply a 2D dihedral transform to a row-major `u32` label mask, returning `(transformed, out_w, out_h)`.
pub fn apply_dihedral_transform_u32(
    labels: &[u32],
    width: usize,
    height: usize,
    view: DihedralView,
) -> EngineResult<(Vec<u32>, usize, usize)> {
    let hw = validate_grid(width, height)?;
    if labels.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("{width}x{height} ({hw})"),
            actual: labels.len().to_string(),
        });
    }
    let (out_w, out_h) = view.output_dims(width, height);
    let mut out = vec![0u32; hw];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let (dx, dy) = match view {
                DihedralView::Identity => (x, y),
                DihedralView::FlipH => (width - 1 - x, y),
                DihedralView::FlipV => (x, height - 1 - y),
                DihedralView::Rot90Cw => (height - 1 - y, x),
                DihedralView::Rot180 => (width - 1 - x, height - 1 - y),
                DihedralView::Rot270Cw => (y, width - 1 - x),
            };
            out[dy * out_w + dx] = labels[row + x];
        }
    }
    Ok((out, out_w, out_h))
}

/// Unflip / unrotate a TTA-space `u32` label mask back into primary image coordinates.
pub fn invert_dihedral_transform_u32(
    tta_labels: &[u32],
    tta_width: usize,
    tta_height: usize,
    applied_view: DihedralView,
) -> EngineResult<(Vec<u32>, usize, usize)> {
    apply_dihedral_transform_u32(tta_labels, tta_width, tta_height, applied_view.inverse())
}

// ---------------------------------------------------------------------------
// 1. Dihedral Test-Time Augmentation (TTA) Disagreement
// ---------------------------------------------------------------------------

/// Per-instance TTA stability and disagreement summary relative to the primary mask.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TtaInstanceUncertainty {
    pub label_id: u32,
    pub primary_area_px: usize,
    /// Number of TTA views evaluated (`0` when no TTA views were provided).
    pub views_evaluated: usize,
    /// Mean best-matching IoU across all evaluated TTA views in `[0.0, 1.0]`.
    pub mean_best_iou: f64,
    /// Minimum best-matching IoU across evaluated TTA views in `[0.0, 1.0]`.
    pub min_best_iou: f64,
    /// Primary disagreement score `1.0 - mean_best_iou` in `[0.0, 1.0]`.
    pub tta_disagreement: f64,
    /// Per-view best-matching IoU values in the exact order of `tta_views`.
    pub per_view_best_iou: Vec<f64>,
    /// Maximum number of distinct TTA instances overlapping this primary instance by >= 10%
    /// of its primary area in any single view (`>= 2` indicates a split/merge instability).
    pub max_split_overlap_count: usize,
}

/// Compute per-instance Dihedral Test-Time Augmentation (TTA) disagreement.
///
/// Given a primary instance label mask (`0` = background, `> 0` = instance ID) and `0..N`
/// (typically `1..=3`, e.g., unflipped `FlipH`, `FlipV`, `Rot90`) aligned TTA instance label
/// masks, matches each primary instance to its best-IoU counterpart in every TTA view and
/// computes `tta_disagreement = 1.0 - mean_best_iou`.
///
/// When `tta_views` is empty, every primary instance is returned with `views_evaluated = 0`,
/// `mean_best_iou = 1.0`, and `tta_disagreement = 0.0`.
pub fn compute_tta_instance_uncertainty(
    primary_labels: &[u32],
    tta_views: &[&[u32]],
    width: usize,
    height: usize,
) -> EngineResult<BTreeMap<u32, TtaInstanceUncertainty>> {
    let hw = validate_grid(width, height)?;
    if primary_labels.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("primary_labels: {width}x{height} ({hw})"),
            actual: primary_labels.len().to_string(),
        });
    }
    for (idx, view) in tta_views.iter().enumerate() {
        if view.len() != hw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("tta_views[{idx}]: {width}x{height} ({hw})"),
                actual: view.len().to_string(),
            });
        }
    }

    let mut primary_areas: BTreeMap<u32, usize> = BTreeMap::new();
    for &lbl in primary_labels {
        if lbl > 0 {
            *primary_areas.entry(lbl).or_insert(0) += 1;
        }
    }
    if primary_areas.is_empty() {
        return Ok(BTreeMap::new());
    }

    let num_views = tta_views.len();
    if num_views == 0 {
        let mut out = BTreeMap::new();
        for (&label_id, &primary_area_px) in &primary_areas {
            out.insert(
                label_id,
                TtaInstanceUncertainty {
                    label_id,
                    primary_area_px,
                    views_evaluated: 0,
                    mean_best_iou: 1.0,
                    min_best_iou: 1.0,
                    tta_disagreement: 0.0,
                    per_view_best_iou: Vec::new(),
                    max_split_overlap_count: 0,
                },
            );
        }
        return Ok(out);
    }

    struct Acc {
        area: usize,
        iou_sum: NeumaierSum,
        min_iou: f64,
        per_view: Vec<f64>,
        max_split_overlap: usize,
    }

    let mut accs: BTreeMap<u32, Acc> = primary_areas
        .iter()
        .map(|(&lbl, &area)| {
            (
                lbl,
                Acc {
                    area,
                    iou_sum: NeumaierSum::new(),
                    min_iou: 1.0,
                    per_view: Vec::with_capacity(num_views),
                    max_split_overlap: 0,
                },
            )
        })
        .collect();

    for &view in tta_views {
        let mut view_areas: BTreeMap<u32, usize> = BTreeMap::new();
        let mut intersections: BTreeMap<(u32, u32), usize> = BTreeMap::new();

        for (&p_lbl, &v_lbl) in primary_labels.iter().zip(view.iter()) {
            if v_lbl > 0 {
                *view_areas.entry(v_lbl).or_insert(0) += 1;
            }
            if p_lbl > 0 && v_lbl > 0 {
                *intersections.entry((p_lbl, v_lbl)).or_insert(0) += 1;
            }
        }

        for (&p_lbl, acc) in &mut accs {
            let mut best_iou = 0.0_f64;
            let mut significant_overlaps = 0usize;
            // Threshold: >= 10% of primary area (at least 1 pixel)
            let sig_thresh = (acc.area / 10).max(1);

            for (&(_, v_lbl), &inter) in intersections.range((p_lbl, 0u32)..=(p_lbl, u32::MAX)) {
                let v_area = view_areas[&v_lbl];
                let union = acc.area + v_area - inter;
                let iou = if union > 0 {
                    (inter as f64) / (union as f64)
                } else {
                    0.0
                };
                if iou > best_iou {
                    best_iou = iou;
                }
                if inter >= sig_thresh {
                    significant_overlaps += 1;
                }
            }

            let best_clamped = best_iou.clamp(0.0, 1.0);
            acc.iou_sum.add(best_clamped);
            if best_clamped < acc.min_iou {
                acc.min_iou = best_clamped;
            }
            acc.per_view.push(best_clamped);
            if significant_overlaps > acc.max_split_overlap {
                acc.max_split_overlap = significant_overlaps;
            }
        }
    }

    let mut out = BTreeMap::new();
    let denom = num_views as f64;
    for (label_id, acc) in accs {
        let mean_best_iou = (acc.iou_sum.total() / denom).clamp(0.0, 1.0);
        let tta_disagreement = (1.0 - mean_best_iou).clamp(0.0, 1.0);
        out.insert(
            label_id,
            TtaInstanceUncertainty {
                label_id,
                primary_area_px: acc.area,
                views_evaluated: num_views,
                mean_best_iou,
                min_best_iou: acc.min_iou.clamp(0.0, 1.0),
                tta_disagreement,
                per_view_best_iou: acc.per_view,
                max_split_overlap_count: acc.max_split_overlap,
            },
        );
    }

    Ok(out)
}

// ---------------------------------------------------------------------------
// 2. Boundary Probability Entropy & Margin Uncertainty
// ---------------------------------------------------------------------------

/// Per-instance probability uncertainty along the 2px perimeter ring and interior core.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BoundaryUncertainty {
    pub label_id: u32,
    pub has_probability_map: bool,
    /// Number of instance pixels in the 2px inner perimeter ring.
    pub perimeter_ring_px: usize,
    /// Number of pixels used to estimate interior probability variance.
    pub interior_px: usize,
    /// Mean Shannon binary entropy in bits (`[0.0, 1.0]`) along the 2px perimeter ring.
    pub boundary_entropy: f64,
    /// Mean margin uncertainty `1.0 - |2p - 1|` (`[0.0, 1.0]`) along the 2px perimeter ring.
    pub boundary_margin_uncertainty: f64,
    /// Population variance of foreground/seed probability across interior pixels (`[0.0, 0.25]`).
    pub interior_variance: f64,
    /// Popoviciu-normalized interior variance `(4.0 * interior_variance).clamp(0.0, 1.0)`.
    pub interior_variance_norm: f64,
    /// Mean probability across interior pixels (`[0.0, 1.0]`).
    pub interior_mean_prob: f64,
    /// Combined bounded `[0.0, 1.0]` probability uncertainty score blending boundary entropy,
    /// boundary margin uncertainty, and normalized interior variance.
    pub combined_score: f64,
}

/// Deterministic Shannon binary entropy in bits (`[0.0, 1.0]`) backed by `libm::log2`.
#[inline]
pub fn binary_shannon_entropy(p: f64) -> f64 {
    let p_clamped = p.clamp(0.0, 1.0);
    if p_clamped <= 1e-12 || p_clamped >= 1.0 - 1e-12 {
        return 0.0;
    }
    let h = -(p_clamped * det_log2(p_clamped) + (1.0 - p_clamped) * det_log2(1.0 - p_clamped));
    h.clamp(0.0, 1.0)
}

/// Compute per-instance Shannon binary entropy and margin uncertainty along each instance's
/// 2px perimeter ring, plus interior probability variance.
///
/// The 2px perimeter ring comprises all instance pixels at 4-connected erosion depth 1 or 2
/// from non-instance pixels (`labels != label_id` or image border). Interior variance is
/// computed over core pixels (`depth >= 3`), automatically falling back to `depth >= 2` or
/// all instance pixels for small cells whose radius is <= 2px.
///
/// When `prob_map` is `None`, returns a map with one entry per instance with `has_probability_map = false`
/// and zeroed probability metrics (while still reporting `perimeter_ring_px` and `interior_px`).
pub fn compute_boundary_entropy_per_instance(
    labels: &[u32],
    prob_map: Option<&[f32]>,
    width: usize,
    height: usize,
) -> EngineResult<BTreeMap<u32, BoundaryUncertainty>> {
    let hw = validate_grid(width, height)?;
    if labels.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("labels: {width}x{height} ({hw})"),
            actual: labels.len().to_string(),
        });
    }
    if let Some(pm) = prob_map {
        if pm.len() != hw {
            return Err(EngineError::DimensionMismatch {
                expected: format!("prob_map: {width}x{height} ({hw})"),
                actual: pm.len().to_string(),
            });
        }
        for (idx, &v) in pm.iter().enumerate() {
            if !v.is_finite() {
                return Err(EngineError::InvalidInput(format!(
                    "prob_map[{idx}] is non-finite ({v})"
                )));
            }
        }
    }

    // Distance class per pixel:
    // 0 = background
    // 1 = ring-1 perimeter (4-connected neighbor != lbl or image edge)
    // 2 = ring-2 perimeter (4-connected neighbor of same lbl is ring-1)
    // 3 = strict core interior (depth >= 3)
    let mut dist = vec![0u8; hw];
    let mut has_any = false;

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let lbl = labels[idx];
            if lbl == 0 {
                continue;
            }
            has_any = true;
            let is_ring1 = x == 0
                || y == 0
                || x + 1 == width
                || y + 1 == height
                || labels[idx - 1] != lbl
                || labels[idx + 1] != lbl
                || labels[idx - width] != lbl
                || labels[idx + width] != lbl;
            if is_ring1 {
                dist[idx] = 1;
            }
        }
    }

    if !has_any {
        return Ok(BTreeMap::new());
    }

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let lbl = labels[idx];
            if lbl == 0 || dist[idx] != 0 {
                continue;
            }
            let touches_ring1 = (x > 0 && labels[idx - 1] == lbl && dist[idx - 1] == 1)
                || (x + 1 < width && labels[idx + 1] == lbl && dist[idx + 1] == 1)
                || (y > 0 && labels[idx - width] == lbl && dist[idx - width] == 1)
                || (y + 1 < height && labels[idx + width] == lbl && dist[idx + width] == 1);
            dist[idx] = if touches_ring1 { 2 } else { 3 };
        }
    }

    #[derive(Default)]
    struct Stats {
        ring_px: usize,
        depth2_px: usize,
        core_px: usize,
        total_px: usize,
        ring_entropy: NeumaierSum,
        ring_margin: NeumaierSum,
        core_prob_sum: NeumaierSum,
        depth2plus_prob_sum: NeumaierSum,
        all_prob_sum: NeumaierSum,
        interior_mean: f64,
        interior_min_depth: u8,
        interior_count: usize,
        interior_sq_dev: NeumaierSum,
    }

    let mut per_inst: BTreeMap<u32, Stats> = BTreeMap::new();

    match prob_map {
        None => {
            for (&lbl, &d) in labels.iter().zip(dist.iter()) {
                if lbl == 0 {
                    continue;
                }
                let st = per_inst.entry(lbl).or_default();
                st.total_px += 1;
                if d == 1 || d == 2 {
                    st.ring_px += 1;
                }
                if d == 2 {
                    st.depth2_px += 1;
                } else if d == 3 {
                    st.core_px += 1;
                }
            }
            let mut out = BTreeMap::new();
            for (label_id, st) in per_inst {
                let interior_px = if st.core_px >= 2 {
                    st.core_px
                } else if st.core_px + st.depth2_px >= 2 {
                    st.core_px + st.depth2_px
                } else {
                    st.total_px
                };
                out.insert(
                    label_id,
                    BoundaryUncertainty {
                        label_id,
                        has_probability_map: false,
                        perimeter_ring_px: st.ring_px,
                        interior_px,
                        boundary_entropy: 0.0,
                        boundary_margin_uncertainty: 0.0,
                        interior_variance: 0.0,
                        interior_variance_norm: 0.0,
                        interior_mean_prob: 0.0,
                        combined_score: 0.0,
                    },
                );
            }
            Ok(out)
        }
        Some(pm) => {
            // Pass 1: perimeter entropy/margin + interior probability means
            for i in 0..hw {
                let lbl = labels[i];
                if lbl == 0 {
                    continue;
                }
                let d = dist[i];
                let p = (pm[i] as f64).clamp(0.0, 1.0);
                let st = per_inst.entry(lbl).or_default();
                st.total_px += 1;
                st.all_prob_sum.add(p);

                if d == 1 || d == 2 {
                    st.ring_px += 1;
                    st.ring_entropy.add(binary_shannon_entropy(p));
                    let margin_unc = (1.0 - det_fabs(2.0 * p - 1.0)).clamp(0.0, 1.0);
                    st.ring_margin.add(margin_unc);
                }
                if d == 2 {
                    st.depth2_px += 1;
                    st.depth2plus_prob_sum.add(p);
                } else if d == 3 {
                    st.core_px += 1;
                    st.core_prob_sum.add(p);
                    st.depth2plus_prob_sum.add(p);
                }
            }

            // Select interior domain per instance (core depth >= 3, else >= 2, else all >= 1)
            for st in per_inst.values_mut() {
                if st.core_px >= 2 {
                    st.interior_min_depth = 3;
                    st.interior_count = st.core_px;
                    st.interior_mean = st.core_prob_sum.total() / (st.core_px as f64);
                } else if st.core_px + st.depth2_px >= 2 {
                    st.interior_min_depth = 2;
                    st.interior_count = st.core_px + st.depth2_px;
                    st.interior_mean =
                        st.depth2plus_prob_sum.total() / (st.interior_count as f64);
                } else {
                    st.interior_min_depth = 1;
                    st.interior_count = st.total_px;
                    st.interior_mean = if st.total_px > 0 {
                        st.all_prob_sum.total() / (st.total_px as f64)
                    } else {
                        0.0
                    };
                }
            }

            // Pass 2: exact compensated centered variance over each instance's interior domain
            for i in 0..hw {
                let lbl = labels[i];
                if lbl == 0 {
                    continue;
                }
                if let Some(st) = per_inst.get_mut(&lbl) {
                    if dist[i] >= st.interior_min_depth {
                        let p = (pm[i] as f64).clamp(0.0, 1.0);
                        let diff = p - st.interior_mean;
                        st.interior_sq_dev.add(diff * diff);
                    }
                }
            }

            let mut out = BTreeMap::new();
            for (label_id, st) in per_inst {
                let boundary_entropy = if st.ring_px > 0 {
                    (st.ring_entropy.total() / (st.ring_px as f64)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let boundary_margin_uncertainty = if st.ring_px > 0 {
                    (st.ring_margin.total() / (st.ring_px as f64)).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let interior_variance = if st.interior_count >= 2 {
                    (st.interior_sq_dev.total() / (st.interior_count as f64)).clamp(0.0, 0.25)
                } else {
                    0.0
                };
                let interior_variance_norm = (4.0 * interior_variance).clamp(0.0, 1.0);
                let combined_score = (0.55 * boundary_entropy
                    + 0.20 * boundary_margin_uncertainty
                    + 0.25 * interior_variance_norm)
                    .clamp(0.0, 1.0);

                out.insert(
                    label_id,
                    BoundaryUncertainty {
                        label_id,
                        has_probability_map: true,
                        perimeter_ring_px: st.ring_px,
                        interior_px: st.interior_count,
                        boundary_entropy,
                        boundary_margin_uncertainty,
                        interior_variance,
                        interior_variance_norm,
                        interior_mean_prob: st.interior_mean.clamp(0.0, 1.0),
                        combined_score,
                    },
                );
            }
            Ok(out)
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Morphological Outlier Z-Score
// ---------------------------------------------------------------------------

/// Suggested active-proofreading action for a triaged cell instance.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum SuggestedAction {
    Split,
    Merge,
    Delete,
    Inspect,
}

/// Configurable robust z-score thresholds for morphological outlier triage.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologyAnomalyConfig {
    /// Positive area z-score above which an instance is a candidate merged doublet (`Split`).
    pub split_area_z: f64,
    /// Shape (low-solidity or high-aspect-ratio) z-score supporting `Split`.
    pub split_shape_z: f64,
    /// Negative area z-score magnitude above which an instance is flagged as a small fragment.
    pub fragment_area_z: f64,
    /// Maximum `area / median_area` ratio for isolated fragments to trigger `Delete`.
    pub debris_max_area_ratio: f64,
    /// Maximum `area / median_area` ratio for touching fragments to trigger `Merge`.
    pub merge_max_area_ratio: f64,
    /// Minimum shared-border fraction with adjacent instances to prefer `Merge` over `Delete`.
    pub merge_min_shared_boundary: f64,
    /// Absolute pixel area at or below which an outlier fragment is treated as tiny debris.
    pub tiny_debris_max_px: usize,
    /// Deadzone z-score below which `normalized_score == 0.0` (clean cohort members).
    pub score_deadzone_z: f64,
    /// Exponential saturation scale `tau` mapping excess `morphology_z` into `[0, 1]`.
    pub score_scale_tau: f64,
}

impl Default for MorphologyAnomalyConfig {
    fn default() -> Self {
        Self {
            split_area_z: 2.0,
            split_shape_z: 1.5,
            fragment_area_z: 2.0,
            debris_max_area_ratio: 0.45,
            merge_max_area_ratio: 0.60,
            merge_min_shared_boundary: 0.15,
            tiny_debris_max_px: 6,
            score_deadzone_z: 1.0,
            score_scale_tau: 2.5,
        }
    }
}

/// Per-instance morphological feature vector, robust cohort z-scores, and suggested action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MorphologyAnomaly {
    pub label_id: u32,
    pub area_px: usize,
    pub centroid_x: f64,
    pub centroid_y: f64,
    /// `[min_x, min_y, max_x_excl, max_y_excl]`
    pub bbox: [usize; 4],
    /// Exact unit-square pixel convex-hull solidity in `(0.0, 1.0]`.
    pub solidity: f64,
    /// Rotation-invariant PCA principal-axis elongation ratio (`>= 1.0`).
    pub aspect_ratio: f64,
    /// Number of distinct adjacent foreground instances sharing a 4-connected border.
    pub touching_neighbor_count: usize,
    /// Fraction of this instance's outer 4-connected boundary touching another instance.
    pub shared_boundary_fraction: f64,
    /// Ratio `area_px / cohort_median_area`.
    pub area_ratio_to_median: f64,
    /// Robust signed area z-score `(area - median) / robust_scale`.
    pub area_z: f64,
    /// Robust signed solidity z-score (negative indicates concave waist / indentation).
    pub solidity_z: f64,
    /// Robust signed aspect-ratio z-score (positive indicates unusual elongation).
    pub aspect_ratio_z: f64,
    /// Composite non-negative morphological outlier Z-score (`>= 0.0`).
    pub morphology_z: f64,
    /// Monotone bounded `[0.0, 1.0]` morphological anomaly uncertainty score.
    pub normalized_score: f64,
    pub suggested_action: SuggestedAction,
    pub reason_tags: Vec<String>,
}

/// Compute per-instance morphological outlier z-scores using robust cohort median / MAD scales.
///
/// Flags likely under-segmented merged doublets (high area, low solidity/convexity, high
/// rotation-invariant aspect ratio) as [`SuggestedAction::Split`], over-segmented touching
/// fragments as [`SuggestedAction::Merge`], and tiny debris fragments as
/// [`SuggestedAction::Delete`].
pub fn compute_morphology_anomaly(
    labels: &[u32],
    width: usize,
    height: usize,
) -> EngineResult<BTreeMap<u32, MorphologyAnomaly>> {
    compute_morphology_anomaly_with_config(labels, width, height, &MorphologyAnomalyConfig::default())
}

/// Configurable variant of [`compute_morphology_anomaly`].
pub fn compute_morphology_anomaly_with_config(
    labels: &[u32],
    width: usize,
    height: usize,
    config: &MorphologyAnomalyConfig,
) -> EngineResult<BTreeMap<u32, MorphologyAnomaly>> {
    let hw = validate_grid(width, height)?;
    if labels.len() != hw {
        return Err(EngineError::DimensionMismatch {
            expected: format!("labels: {width}x{height} ({hw})"),
            actual: labels.len().to_string(),
        });
    }
    if !config.score_scale_tau.is_finite() || config.score_scale_tau <= 0.0 {
        return Err(EngineError::InvalidInput(
            "MorphologyAnomalyConfig.score_scale_tau must be finite and > 0".into(),
        ));
    }

    struct RawInst {
        area_px: usize,
        sum_x: u64,
        sum_y: u64,
        sum_xx: u128,
        sum_yy: u128,
        sum_xy: u128,
        min_x: usize,
        min_y: usize,
        max_x: usize,
        max_y: usize,
        perimeter_px: usize,
        shared_border_px: usize,
        neighbors: BTreeSet<u32>,
        /// Per-row `(first_x, last_x)` extremes for exact O(h log h) unit-square convex hull.
        row_spans: BTreeMap<usize, (usize, usize)>,
    }

    let mut raw: BTreeMap<u32, RawInst> = BTreeMap::new();

    for y in 0..height {
        let row = y * width;
        let yu = y as u64;
        let y128 = y as u128;
        for x in 0..width {
            let idx = row + x;
            let lbl = labels[idx];
            if lbl == 0 {
                continue;
            }
            let xu = x as u64;
            let x128 = x as u128;

            let entry = raw.entry(lbl).or_insert_with(|| RawInst {
                area_px: 0,
                sum_x: 0,
                sum_y: 0,
                sum_xx: 0,
                sum_yy: 0,
                sum_xy: 0,
                min_x: x,
                min_y: y,
                max_x: x,
                max_y: y,
                perimeter_px: 0,
                shared_border_px: 0,
                neighbors: BTreeSet::new(),
                row_spans: BTreeMap::new(),
            });

            entry.area_px += 1;
            entry.sum_x += xu;
            entry.sum_y += yu;
            entry.sum_xx += x128 * x128;
            entry.sum_yy += y128 * y128;
            entry.sum_xy += x128 * y128;
            if x < entry.min_x {
                entry.min_x = x;
            }
            if x > entry.max_x {
                entry.max_x = x;
            }
            if y < entry.min_y {
                entry.min_y = y;
            }
            if y > entry.max_y {
                entry.max_y = y;
            }
            entry
                .row_spans
                .entry(y)
                .and_modify(|span| {
                    if x < span.0 {
                        span.0 = x;
                    }
                    if x > span.1 {
                        span.1 = x;
                    }
                })
                .or_insert((x, x));

            // 4-connected perimeter and touching-neighbor detection
            let mut is_border = false;
            let mut touches_other = false;
            let nbs: [Option<u32>; 4] = [
                if x > 0 { Some(labels[idx - 1]) } else { None },
                if x + 1 < width {
                    Some(labels[idx + 1])
                } else {
                    None
                },
                if y > 0 {
                    Some(labels[idx - width])
                } else {
                    None
                },
                if y + 1 < height {
                    Some(labels[idx + width])
                } else {
                    None
                },
            ];
            for nb in nbs {
                match nb {
                    None => is_border = true,
                    Some(nl) if nl != lbl => {
                        is_border = true;
                        if nl > 0 {
                            touches_other = true;
                            entry.neighbors.insert(nl);
                        }
                    }
                    _ => {}
                }
            }
            if is_border {
                entry.perimeter_px += 1;
            }
            if touches_other {
                entry.shared_border_px += 1;
            }
        }
    }

    if raw.is_empty() {
        return Ok(BTreeMap::new());
    }

    struct GeomFeat {
        area_px: usize,
        centroid_x: f64,
        centroid_y: f64,
        bbox: [usize; 4],
        solidity: f64,
        aspect_ratio: f64,
        touching_neighbor_count: usize,
        shared_boundary_fraction: f64,
    }

    let mut feats: BTreeMap<u32, GeomFeat> = BTreeMap::new();
    let mut areas_vec: Vec<f64> = Vec::with_capacity(raw.len());
    let mut solidities_vec: Vec<f64> = Vec::with_capacity(raw.len());
    let mut aspect_vec: Vec<f64> = Vec::with_capacity(raw.len());

    for (&label_id, inst) in &raw {
        let n = inst.area_px as f64;
        let cx = (inst.sum_x as f64) / n;
        let cy = (inst.sum_y as f64) / n;

        // Exact central second moments with unit-pixel square variance (+1/12)
        let exx = (inst.sum_xx as f64) / n;
        let eyy = (inst.sum_yy as f64) / n;
        let exy = (inst.sum_xy as f64) / n;
        let var_x = (exx - cx * cx).max(0.0) + (1.0 / 12.0);
        let var_y = (eyy - cy * cy).max(0.0) + (1.0 / 12.0);
        let cov_xy = exy - cx * cy;

        let trace = var_x + var_y;
        let diff = var_x - var_y;
        let disc = det_sqrt((diff * diff + 4.0 * cov_xy * cov_xy).max(0.0));
        let lambda1 = (0.5 * (trace + disc)).max(1.0 / 12.0);
        let lambda2 = (0.5 * (trace - disc)).max(1.0 / 12.0);
        let aspect_ratio = det_sqrt(lambda1 / lambda2).max(1.0);

        let solidity = row_spans_convex_hull_solidity(inst.area_px, &inst.row_spans);
        let shared_boundary_fraction = if inst.perimeter_px > 0 {
            (inst.shared_border_px as f64) / (inst.perimeter_px as f64)
        } else {
            0.0
        };

        areas_vec.push(n);
        solidities_vec.push(solidity);
        aspect_vec.push(aspect_ratio);

        feats.insert(
            label_id,
            GeomFeat {
                area_px: inst.area_px,
                centroid_x: cx,
                centroid_y: cy,
                bbox: [inst.min_x, inst.min_y, inst.max_x + 1, inst.max_y + 1],
                solidity,
                aspect_ratio,
                touching_neighbor_count: inst.neighbors.len(),
                shared_boundary_fraction,
            },
        );
    }

    let med_area = median_f64(&areas_vec).unwrap_or(1.0).max(1.0);
    let med_solidity = median_f64(&solidities_vec).unwrap_or(1.0);
    let med_aspect = median_f64(&aspect_vec).unwrap_or(1.0);

    // Robust normal-consistent MAD scales with physical floors so uniform cohorts (MAD == 0)
    // remain numerically well-conditioned without sacrificing the 50% breakdown point.
    let area_scale = mad_sigma_f64(&areas_vec)
        .unwrap_or(0.0)
        .max((0.10 * med_area).max(1.0));
    let solidity_scale = mad_sigma_f64(&solidities_vec).unwrap_or(0.0).max(0.03);
    let aspect_scale = mad_sigma_f64(&aspect_vec).unwrap_or(0.0).max(0.15);

    let cohort_n = feats.len();
    let mut out = BTreeMap::new();

    for (label_id, feat) in feats {
        let area_f = feat.area_px as f64;
        let area_ratio = area_f / med_area;

        let (area_z, solidity_z, aspect_ratio_z) = if cohort_n >= 2 {
            (
                (area_f - med_area) / area_scale,
                (feat.solidity - med_solidity) / solidity_scale,
                (feat.aspect_ratio - med_aspect) / aspect_scale,
            )
        } else {
            (0.0, 0.0, 0.0)
        };

        let area_pos_z = area_z.max(0.0);
        let area_neg_z = (-area_z).max(0.0);
        let low_sol_z = (-solidity_z).max(0.0);
        let high_ar_z = aspect_ratio_z.max(0.0);

        let doublet_z = 0.50 * area_pos_z + 0.30 * low_sol_z + 0.20 * high_ar_z;
        let shape_z = 0.60 * low_sol_z + 0.40 * high_ar_z;
        let fragment_z = area_neg_z;
        let morphology_z = doublet_z.max(fragment_z).max(shape_z);

        let excess_z = (morphology_z - config.score_deadzone_z).max(0.0);
        let normalized_score = (1.0 - det_exp(-excess_z / config.score_scale_tau)).clamp(0.0, 1.0);

        let mut reason_tags: Vec<String> = Vec::new();
        if area_z >= config.split_area_z {
            reason_tags.push("high_area_outlier".into());
        } else if area_z <= -config.fragment_area_z {
            reason_tags.push("low_area_outlier".into());
        }
        if low_sol_z >= config.split_shape_z || feat.solidity < 0.88 {
            reason_tags.push("low_solidity_concavity".into());
        }
        if high_ar_z >= config.split_shape_z || feat.aspect_ratio >= 1.65 {
            reason_tags.push("high_aspect_ratio".into());
        }
        if feat.touching_neighbor_count > 0
            && feat.shared_boundary_fraction >= config.merge_min_shared_boundary
        {
            reason_tags.push("touches_neighbor_instance".into());
        }

        // Classify suggested proofreading action
        let is_merged_doublet = (area_z >= config.split_area_z
            && (low_sol_z >= config.split_shape_z
                || high_ar_z >= config.split_shape_z
                || feat.solidity < 0.90
                || feat.aspect_ratio >= 1.55))
            || (area_z >= config.split_area_z * 1.5 && area_ratio >= 1.75)
            || (area_z >= 1.0 && area_ratio >= 1.35 && feat.solidity < 0.85 && low_sol_z >= 2.0);

        let is_small_fragment =
            area_z <= -config.fragment_area_z || area_ratio <= config.debris_max_area_ratio;

        let suggested_action = if is_merged_doublet {
            reason_tags.push("likely_merged_doublet".into());
            SuggestedAction::Split
        } else if is_small_fragment {
            let is_ultra_tiny_speckle = feat.area_px <= config.tiny_debris_max_px
                || (area_ratio <= 0.12 && feat.shared_boundary_fraction < 0.35);
            let is_touching_fragment = feat.touching_neighbor_count > 0
                && feat.shared_boundary_fraction >= config.merge_min_shared_boundary
                && area_ratio <= config.merge_max_area_ratio;

            if is_touching_fragment && !is_ultra_tiny_speckle {
                reason_tags.push("oversegmented_touching_fragment".into());
                SuggestedAction::Merge
            } else if feat.touching_neighbor_count == 0
                || area_ratio <= config.debris_max_area_ratio
                || is_ultra_tiny_speckle
            {
                reason_tags.push("tiny_debris_fragment".into());
                SuggestedAction::Delete
            } else {
                SuggestedAction::Inspect
            }
        } else {
            SuggestedAction::Inspect
        };

        out.insert(
            label_id,
            MorphologyAnomaly {
                label_id,
                area_px: feat.area_px,
                centroid_x: feat.centroid_x,
                centroid_y: feat.centroid_y,
                bbox: feat.bbox,
                solidity: feat.solidity,
                aspect_ratio: feat.aspect_ratio,
                touching_neighbor_count: feat.touching_neighbor_count,
                shared_boundary_fraction: feat.shared_boundary_fraction,
                area_ratio_to_median: area_ratio,
                area_z,
                solidity_z,
                aspect_ratio_z,
                morphology_z,
                normalized_score,
                suggested_action,
                reason_tags,
            },
        );
    }

    Ok(out)
}

/// Exact continuous unit-square pixel convex-hull solidity (`area_px / hull_area` in `(0, 1]`)
/// via Andrew's monotone chain on row extremes (pure `i64` arithmetic, O(h log h), 0-bit drift).
fn row_spans_convex_hull_solidity(
    area_px: usize,
    row_spans: &BTreeMap<usize, (usize, usize)>,
) -> f64 {
    if area_px < 4 || row_spans.is_empty() {
        return 1.0;
    }
    let mut pts: Vec<(i64, i64)> = Vec::with_capacity(row_spans.len() * 4);
    for (&y, &(first_x, last_x)) in row_spans {
        let x0 = first_x as i64;
        let x1 = (last_x + 1) as i64;
        let y0 = y as i64;
        let y1 = y0 + 1;
        pts.push((x0, y0));
        pts.push((x0, y1));
        pts.push((x1, y0));
        pts.push((x1, y1));
    }
    pts.sort_unstable();
    pts.dedup();
    if pts.len() < 3 {
        return 1.0;
    }

    #[inline]
    fn cross_i64(o: (i64, i64), a: (i64, i64), b: (i64, i64)) -> i64 {
        (a.0 - o.0) * (b.1 - o.1) - (a.1 - o.1) * (b.0 - o.0)
    }

    let mut lower: Vec<(i64, i64)> = Vec::with_capacity(pts.len());
    for &p in &pts {
        while lower.len() >= 2 && cross_i64(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0
        {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<(i64, i64)> = Vec::with_capacity(pts.len());
    for &p in pts.iter().rev() {
        while upper.len() >= 2 && cross_i64(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0
        {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend_from_slice(&upper);

    let nh = lower.len();
    if nh < 3 {
        return 1.0;
    }
    let mut area2: i128 = 0;
    for i in 0..nh {
        let p1 = lower[i];
        let p2 = lower[(i + 1) % nh];
        area2 += (p1.0 as i128) * (p2.1 as i128) - (p2.0 as i128) * (p1.1 as i128);
    }
    let hull_area = (area2.abs() as f64) * 0.5;
    if hull_area <= 0.0 {
        1.0
    } else {
        ((area_px as f64) / hull_area).clamp(0.0, 1.0)
    }
}

// ---------------------------------------------------------------------------
// 4. Ranked Active Triage Queue & Proofreading Session Tracker
// ---------------------------------------------------------------------------

/// Configuration for [`build_triage_queue`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriageConfig {
    /// Maximum number of top-ranked ambiguous cells to return (default: `30`).
    pub top_k: usize,
    /// Relative weight on dihedral TTA disagreement when TTA views are supplied.
    pub weight_tta: f64,
    /// Relative weight on boundary probability entropy/margin/variance when a prob map is supplied.
    pub weight_boundary: f64,
    /// Relative weight on morphological anomaly score.
    pub weight_morphology: f64,
    /// Morphological outlier detection thresholds.
    pub morphology: MorphologyAnomalyConfig,
    /// Readiness policy for triggering 2-second few-shot model adaptation.
    pub few_shot_policy: FewShotTriggerPolicy,
}

impl Default for TriageConfig {
    fn default() -> Self {
        Self {
            top_k: DEFAULT_TRIAGE_TOP_K,
            weight_tta: 0.40,
            weight_boundary: 0.30,
            weight_morphology: 0.30,
            morphology: MorphologyAnomalyConfig::default(),
            few_shot_policy: FewShotTriggerPolicy::default(),
        }
    }
}

/// Single ranked entry in the "Hardest-K" active proofreading queue.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriageCellItem {
    pub label_id: u32,
    pub centroid_x: f64,
    pub centroid_y: f64,
    /// Bounding box `[min_x, min_y, max_x_excl, max_y_excl]`.
    pub bbox: [usize; 4],
    /// Bounded composite active-triage uncertainty score in `[0.0, 1.0]`.
    pub uncertainty_score: f64,
    /// Dihedral TTA disagreement `1.0 - mean_best_iou` in `[0.0, 1.0]`.
    pub tta_disagreement: f64,
    /// Mean Shannon binary entropy (bits, in `[0.0, 1.0]`) along the 2px perimeter ring.
    pub boundary_entropy: f64,
    /// Robust non-negative morphological outlier Z-score (`>= 0.0`).
    pub morphology_z: f64,
    pub suggested_action: SuggestedAction,
    pub reason_tags: Vec<String>,
}

/// Human active-proofreading decision recorded for a triaged cell.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum TriageDecision {
    Accept,
    Split,
    Merge,
    Delete,
}

impl TriageDecision {
    /// Returns `true` for decisions that modify the segmentation (`Split`, `Merge`, `Delete`).
    #[inline]
    pub const fn is_correction(self) -> bool {
        !matches!(self, Self::Accept)
    }
}

/// Breakdown of recorded human proofreading decisions.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct TriageDecisionCounts {
    pub accept: usize,
    pub split: usize,
    pub merge: usize,
    pub delete: usize,
}

impl TriageDecisionCounts {
    /// Total number of reviewed cells across all four decision categories.
    #[inline]
    pub const fn total(&self) -> usize {
        self.accept + self.split + self.merge + self.delete
    }

    /// Total number of non-Accept edits (`split + merge + delete`).
    #[inline]
    pub const fn corrections(&self) -> usize {
        self.split + self.merge + self.delete
    }
}

/// Trigger criteria determining when enough proofread examples exist to launch
/// 2-second few-shot model adaptation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FewShotTriggerPolicy {
    /// Minimum total reviewed cells before triggering adaptation.
    pub min_reviewed_cells: usize,
    /// Minimum non-Accept corrections (`Split` / `Merge` / `Delete`) before triggering adaptation.
    pub min_corrections: usize,
    /// Minimum fraction of cohort uncertainty mass resolved (`[0.0, 1.0]`, default `0.0`).
    pub min_resolved_uncertainty_fraction: f64,
}

impl Default for FewShotTriggerPolicy {
    fn default() -> Self {
        Self {
            min_reviewed_cells: 5,
            min_corrections: 3,
            min_resolved_uncertainty_fraction: 0.0,
        }
    }
}

/// Live proofreading session state tracking human decisions, estimated cohort error
/// reduction, and readiness for 2-second few-shot model adaptation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriageSessionSummary {
    pub total_cohort_instances: usize,
    pub queue_size: usize,
    pub reviewed_count: usize,
    pub remaining_in_queue: usize,
    pub decision_counts: TriageDecisionCounts,
    /// Deterministic map from `label_id` to recorded human [`TriageDecision`].
    pub decisions: BTreeMap<u32, TriageDecision>,
    /// Stored per-decision uncertainty score (enables idempotent decision updates without drift).
    decision_uncertainties: BTreeMap<u32, f64>,
    /// Sum of uncertainty scores across all instances in the cohort.
    pub total_cohort_uncertainty_mass: f64,
    /// Sum of uncertainty scores for all reviewed instances.
    pub resolved_uncertainty_mass: f64,
    /// Fraction of cohort uncertainty mass reviewed (`[0.0, 1.0]`).
    pub resolved_uncertainty_fraction: f64,
    /// Estimated fraction of cohort segmentation error eliminated by recorded corrections (`[0.0, 1.0]`).
    pub estimated_cohort_error_reduction: f64,
    /// `true` once the session satisfies [`FewShotTriggerPolicy`] for 2-second few-shot adaptation.
    pub few_shot_adaptation_ready: bool,
    /// Progress toward triggering 2-second few-shot adaptation in `[0.0, 1.0]`.
    pub few_shot_readiness_progress: f64,
    /// Human-readable readiness status summary.
    pub few_shot_readiness_reason: String,
}

impl TriageSessionSummary {
    /// Initialize an empty session summary for a newly built triage queue.
    pub fn new(
        total_cohort_instances: usize,
        queue_size: usize,
        total_cohort_uncertainty_mass: f64,
        policy: &FewShotTriggerPolicy,
    ) -> Self {
        let mut summary = Self {
            total_cohort_instances,
            queue_size,
            reviewed_count: 0,
            remaining_in_queue: queue_size,
            decision_counts: TriageDecisionCounts::default(),
            decisions: BTreeMap::new(),
            decision_uncertainties: BTreeMap::new(),
            total_cohort_uncertainty_mass: total_cohort_uncertainty_mass.max(0.0),
            resolved_uncertainty_mass: 0.0,
            resolved_uncertainty_fraction: 0.0,
            estimated_cohort_error_reduction: 0.0,
            few_shot_adaptation_ready: false,
            few_shot_readiness_progress: 0.0,
            few_shot_readiness_reason: String::new(),
        };
        summary.recompute_metrics(policy);
        summary
    }

    /// Record (or update) a human decision for `label_id` with its known `uncertainty_score`
    /// and immediately refresh error-reduction and few-shot trigger readiness metrics.
    pub fn record_decision(
        &mut self,
        label_id: u32,
        decision: TriageDecision,
        uncertainty_score: f64,
        policy: &FewShotTriggerPolicy,
    ) -> EngineResult<()> {
        if label_id == 0 {
            return Err(EngineError::InvalidInput(
                "cannot record triage decision for background label_id 0".into(),
            ));
        }
        if !uncertainty_score.is_finite() {
            return Err(EngineError::InvalidInput(
                "uncertainty_score must be finite".into(),
            ));
        }
        self.decisions.insert(label_id, decision);
        self.decision_uncertainties
            .insert(label_id, uncertainty_score.clamp(0.0, 1.0));
        self.recompute_metrics(policy);
        Ok(())
    }

    /// Record (or update) a human decision for a `label_id` present in `queue`.
    pub fn record_decision_from_queue(
        &mut self,
        queue: &[TriageCellItem],
        label_id: u32,
        decision: TriageDecision,
        policy: &FewShotTriggerPolicy,
    ) -> EngineResult<()> {
        let item = queue.iter().find(|it| it.label_id == label_id).ok_or_else(|| {
            EngineError::InvalidInput(format!(
                "label_id {label_id} not found in active triage queue"
            ))
        })?;
        self.record_decision(label_id, decision, item.uncertainty_score, policy)
    }

    /// Recompute all counts, uncertainty mass fractions, error reduction, and few-shot readiness
    /// from the canonical `decisions` map (0-drift under repeated edits).
    pub fn recompute_metrics(&mut self, policy: &FewShotTriggerPolicy) {
        let mut counts = TriageDecisionCounts::default();
        let mut resolved_sum = NeumaierSum::new();
        let mut corrected_sum = NeumaierSum::new();

        for (&label_id, &dec) in &self.decisions {
            let u = self
                .decision_uncertainties
                .get(&label_id)
                .copied()
                .unwrap_or(0.0)
                .clamp(0.0, 1.0);
            match dec {
                TriageDecision::Accept => counts.accept += 1,
                TriageDecision::Split => counts.split += 1,
                TriageDecision::Merge => counts.merge += 1,
                TriageDecision::Delete => counts.delete += 1,
            }
            resolved_sum.add(u);
            if dec.is_correction() {
                corrected_sum.add(u);
            }
        }

        self.decision_counts = counts;
        self.reviewed_count = counts.total();
        self.remaining_in_queue = self.queue_size.saturating_sub(self.reviewed_count);
        self.resolved_uncertainty_mass = resolved_sum.total().max(0.0);

        let total_mass = self.total_cohort_uncertainty_mass;
        let corrected_mass = corrected_sum.total().max(0.0);

        if total_mass > 1e-12 {
            self.resolved_uncertainty_fraction =
                (self.resolved_uncertainty_mass / total_mass).clamp(0.0, 1.0);
            self.estimated_cohort_error_reduction =
                (corrected_mass / total_mass).clamp(0.0, 1.0);
        } else if self.total_cohort_instances > 0 {
            self.resolved_uncertainty_fraction =
                ((self.reviewed_count as f64) / (self.total_cohort_instances as f64))
                    .clamp(0.0, 1.0);
            self.estimated_cohort_error_reduction =
                ((counts.corrections() as f64) / (self.total_cohort_instances as f64))
                    .clamp(0.0, 1.0);
        } else {
            self.resolved_uncertainty_fraction = 0.0;
            self.estimated_cohort_error_reduction = 0.0;
        }

        // Few-shot adaptation readiness evaluation
        let rev_req = policy.min_reviewed_cells;
        let cor_req = policy.min_corrections;
        let frac_req = policy.min_resolved_uncertainty_fraction.clamp(0.0, 1.0);

        let rev_ok = self.reviewed_count >= rev_req;
        let cor_ok = counts.corrections() >= cor_req;
        let frac_ok = self.resolved_uncertainty_fraction + 1e-12 >= frac_req;
        self.few_shot_adaptation_ready = rev_ok && cor_ok && frac_ok;

        let rev_prog = if rev_req == 0 {
            1.0
        } else {
            ((self.reviewed_count as f64) / (rev_req as f64)).clamp(0.0, 1.0)
        };
        let cor_prog = if cor_req == 0 {
            1.0
        } else {
            ((counts.corrections() as f64) / (cor_req as f64)).clamp(0.0, 1.0)
        };
        let frac_prog = if frac_req <= 1e-12 {
            1.0
        } else {
            (self.resolved_uncertainty_fraction / frac_req).clamp(0.0, 1.0)
        };
        self.few_shot_readiness_progress = rev_prog.min(cor_prog).min(frac_prog);

        if self.few_shot_adaptation_ready {
            self.few_shot_readiness_reason = format!(
                "Ready for 2-second few-shot adaptation ({} reviewed, {} corrections)",
                self.reviewed_count,
                counts.corrections()
            );
        } else {
            let mut missing: Vec<String> = Vec::new();
            if !rev_ok {
                missing.push(format!(
                    "{} more reviewed cell(s)",
                    rev_req - self.reviewed_count
                ));
            }
            if !cor_ok {
                missing.push(format!(
                    "{} more correction(s)",
                    cor_req - counts.corrections()
                ));
            }
            if !frac_ok {
                missing.push(format!(
                    "resolved uncertainty >= {:.0}%",
                    frac_req * 100.0
                ));
            }
            self.few_shot_readiness_reason = format!(
                "Need {} before triggering 2-second few-shot adaptation",
                missing.join(" and ")
            );
        }
    }
}

/// Complete output of [`build_triage_queue`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TriageQueueResult {
    /// Top-K most uncertain cells, deterministically sorted highest-uncertainty first.
    pub items: Vec<TriageCellItem>,
    /// Total number of foreground instances in the primary label mask.
    pub total_instances: usize,
    /// Mean uncertainty score across all cohort instances.
    pub mean_cohort_uncertainty: f64,
    /// Sum of uncertainty scores across all cohort instances.
    pub total_uncertainty_mass: f64,
    /// Sum of uncertainty scores captured by the returned top-K queue.
    pub top_k_uncertainty_mass: f64,
    /// Fraction of total cohort uncertainty mass covered by the top-K queue (`[0.0, 1.0]`).
    pub top_k_uncertainty_coverage: f64,
    /// Number of TTA views incorporated.
    pub tta_views_used: usize,
    /// Whether a foreground/seed probability map was incorporated.
    pub used_probability_map: bool,
    /// Initialized proofreading session tracker ready to record human decisions.
    pub session_summary: TriageSessionSummary,
}

/// Build the ranked "Hardest-K" (default top-30) active proofreading triage queue.
///
/// Combines weighted uncertainty components (TTA disagreement, boundary probability
/// entropy/margin/interior-variance, and robust morphological anomaly score) into a
/// bounded `[0.0, 1.0]` `uncertainty_score`. Weights are automatically normalized over the
/// signals actually provided (`tta_views` non-empty, `prob_map` present, morphology always
/// present).
pub fn build_triage_queue(
    primary_labels: &[u32],
    tta_views: &[&[u32]],
    prob_map: Option<&[f32]>,
    width: usize,
    height: usize,
    config: &TriageConfig,
) -> EngineResult<TriageQueueResult> {
    validate_weights(config)?;

    let tta_map = compute_tta_instance_uncertainty(primary_labels, tta_views, width, height)?;
    let boundary_map =
        compute_boundary_entropy_per_instance(primary_labels, prob_map, width, height)?;
    let morph_map =
        compute_morphology_anomaly_with_config(primary_labels, width, height, &config.morphology)?;

    let total_instances = morph_map.len();
    let has_tta = !tta_views.is_empty();
    let has_prob = prob_map.is_some();

    if total_instances == 0 {
        let session_summary = TriageSessionSummary::new(0, 0, 0.0, &config.few_shot_policy);
        return Ok(TriageQueueResult {
            items: Vec::new(),
            total_instances: 0,
            mean_cohort_uncertainty: 0.0,
            total_uncertainty_mass: 0.0,
            top_k_uncertainty_mass: 0.0,
            top_k_uncertainty_coverage: 0.0,
            tta_views_used: tta_views.len(),
            used_probability_map: has_prob,
            session_summary,
        });
    }

    let w_tta = if has_tta { config.weight_tta } else { 0.0 };
    let w_bnd = if has_prob { config.weight_boundary } else { 0.0 };
    let w_morph = config.weight_morphology;
    let w_sum = w_tta + w_bnd + w_morph;
    if w_sum <= 0.0 {
        return Err(EngineError::InvalidInput(
            "active uncertainty weights sum to 0; provide non-zero weight for at least one enabled signal"
                .into(),
        ));
    }

    let mut all_items: Vec<TriageCellItem> = Vec::with_capacity(total_instances);
    let mut total_mass_acc = NeumaierSum::new();

    for (&label_id, morph) in &morph_map {
        let tta_entry = tta_map.get(&label_id);
        let bnd_entry = boundary_map.get(&label_id);

        let tta_disagreement = tta_entry.map_or(0.0, |t| t.tta_disagreement);
        let max_split_overlap = tta_entry.map_or(0, |t| t.max_split_overlap_count);
        let boundary_entropy = bnd_entry.map_or(0.0, |b| b.boundary_entropy);
        let boundary_score = bnd_entry.map_or(0.0, |b| b.combined_score);
        let morph_score = morph.normalized_score;

        let uncertainty_score = ((w_tta * tta_disagreement
            + w_bnd * boundary_score
            + w_morph * morph_score)
            / w_sum)
            .clamp(0.0, 1.0);

        let mut reason_tags = morph.reason_tags.clone();
        let mut suggested_action = morph.suggested_action;

        if has_tta && tta_disagreement >= 0.25 {
            push_unique(&mut reason_tags, "high_tta_disagreement");
        }
        if has_tta && max_split_overlap >= 2 {
            push_unique(&mut reason_tags, "tta_split_instability");
            if suggested_action == SuggestedAction::Inspect && morph.area_ratio_to_median >= 1.25 {
                suggested_action = SuggestedAction::Split;
            }
        }
        if has_prob && boundary_entropy >= 0.55 {
            push_unique(&mut reason_tags, "high_boundary_entropy");
        }
        if let Some(bnd) = bnd_entry {
            if has_prob && bnd.interior_variance_norm >= 0.25 {
                push_unique(&mut reason_tags, "high_interior_prob_variance");
            }
        }
        if reason_tags.is_empty() {
            reason_tags.push("routine_check".into());
        }

        total_mass_acc.add(uncertainty_score);

        all_items.push(TriageCellItem {
            label_id,
            centroid_x: morph.centroid_x,
            centroid_y: morph.centroid_y,
            bbox: morph.bbox,
            uncertainty_score,
            tta_disagreement,
            boundary_entropy,
            morphology_z: morph.morphology_z,
            suggested_action,
            reason_tags,
        });
    }

    // Deterministic sort: highest uncertainty_score first, with exact tie-breaking
    all_items.sort_by(|a, b| {
        b.uncertainty_score
            .total_cmp(&a.uncertainty_score)
            .then_with(|| b.tta_disagreement.total_cmp(&a.tta_disagreement))
            .then_with(|| b.boundary_entropy.total_cmp(&a.boundary_entropy))
            .then_with(|| b.morphology_z.total_cmp(&a.morphology_z))
            .then_with(|| a.label_id.cmp(&b.label_id))
    });

    all_items.truncate(config.top_k);

    let total_uncertainty_mass = total_mass_acc.total().max(0.0);
    let mean_cohort_uncertainty = total_uncertainty_mass / (total_instances as f64);

    let mut top_k_acc = NeumaierSum::new();
    for item in &all_items {
        top_k_acc.add(item.uncertainty_score);
    }
    let top_k_uncertainty_mass = top_k_acc.total().max(0.0);
    let top_k_uncertainty_coverage = if total_uncertainty_mass > 1e-12 {
        (top_k_uncertainty_mass / total_uncertainty_mass).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let session_summary = TriageSessionSummary::new(
        total_instances,
        all_items.len(),
        total_uncertainty_mass,
        &config.few_shot_policy,
    );

    Ok(TriageQueueResult {
        items: all_items,
        total_instances,
        mean_cohort_uncertainty,
        total_uncertainty_mass,
        top_k_uncertainty_mass,
        top_k_uncertainty_coverage,
        tta_views_used: tta_views.len(),
        used_probability_map: has_prob,
        session_summary,
    })
}

// ---------------------------------------------------------------------------
// Internal validation & helpers
// ---------------------------------------------------------------------------

fn validate_grid(width: usize, height: usize) -> EngineResult<usize> {
    if width == 0 || height == 0 {
        return Err(EngineError::InvalidInput(
            "image width and height must be > 0".into(),
        ));
    }
    let hw = width
        .checked_mul(height)
        .ok_or_else(|| EngineError::InvalidInput("image grid size overflow".into()))?;
    if hw > MAX_TRIAGE_PIXELS {
        return Err(EngineError::InvalidInput(format!(
            "image pixel count {width}x{height} ({hw}) exceeds maximum {MAX_TRIAGE_PIXELS}"
        )));
    }
    Ok(hw)
}

fn validate_weights(config: &TriageConfig) -> EngineResult<()> {
    for (name, val) in [
        ("weight_tta", config.weight_tta),
        ("weight_boundary", config.weight_boundary),
        ("weight_morphology", config.weight_morphology),
    ] {
        if !val.is_finite() || val < 0.0 {
            return Err(EngineError::InvalidInput(format!(
                "TriageConfig.{name} must be finite and >= 0 (got {val})"
            )));
        }
    }
    if config.weight_tta + config.weight_boundary + config.weight_morphology <= 0.0 {
        return Err(EngineError::InvalidInput(
            "TriageConfig weights must have a positive sum".into(),
        ));
    }
    Ok(())
}

fn push_unique(tags: &mut Vec<String>, tag: &str) {
    if !tags.iter().any(|t| t == tag) {
        tags.push(tag.to_string());
    }
}

// ---------------------------------------------------------------------------
// Unit tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn paint_disk(
        labels: &mut [u32],
        width: usize,
        height: usize,
        cx: isize,
        cy: isize,
        radius: f64,
        label_id: u32,
    ) {
        let r2 = radius * radius;
        for y in 0..height {
            for x in 0..width {
                let dx = (x as isize - cx) as f64;
                let dy = (y as isize - cy) as f64;
                if dx * dx + dy * dy <= r2 {
                    labels[y * width + x] = label_id;
                }
            }
        }
    }

    fn build_clean_cohort(width: usize, height: usize, count: usize) -> Vec<u32> {
        let mut labels = vec![0u32; width * height];
        // Place clean circular cells (radius 8, area ~197 px) on a well-spaced grid
        let cols = 5usize;
        for i in 0..count {
            let col = i % cols;
            let row = i / cols;
            let cx = 20 + (col as isize) * 32;
            let cy = 20 + (row as isize) * 32;
            paint_disk(&mut labels, width, height, cx, cy, 8.0, (i + 1) as u32);
        }
        labels
    }

    #[test]
    fn merged_doublet_gets_split_at_top_of_queue() {
        let (w, h) = (192, 160);
        let mut labels = build_clean_cohort(w, h, 10);

        // Add merged figure-8 doublet (two overlapping radius-8 disks under label 11)
        let doublet_id = 11u32;
        paint_disk(&mut labels, w, h, 40, 120, 8.0, doublet_id);
        paint_disk(&mut labels, w, h, 52, 120, 8.0, doublet_id);

        let morph = compute_morphology_anomaly(&labels, w, h).expect("morphology");
        let dbl = &morph[&doublet_id];
        assert_eq!(dbl.suggested_action, SuggestedAction::Split);
        assert!(dbl.area_z > 3.0, "expected high area_z, got {}", dbl.area_z);
        assert!(
            dbl.solidity < 0.92,
            "expected concave doublet solidity < 0.92, got {}",
            dbl.solidity
        );
        assert!(
            dbl.aspect_ratio > 1.5,
            "expected elongated doublet aspect_ratio > 1.5, got {}",
            dbl.aspect_ratio
        );

        let queue =
            build_triage_queue(&labels, &[], None, w, h, &TriageConfig::default()).expect("queue");
        assert_eq!(queue.total_instances, 11);
        assert!(!queue.items.is_empty());
        assert_eq!(queue.items[0].label_id, doublet_id);
        assert_eq!(queue.items[0].suggested_action, SuggestedAction::Split);
        assert!(queue.items[0].uncertainty_score > 0.75);
        assert!(queue.items[0]
            .reason_tags
            .iter()
            .any(|t| t == "likely_merged_doublet"));
        // Clean cells should sit far below the doublet
        for item in &queue.items[1..] {
            assert!(
                queue.items[0].uncertainty_score > item.uncertainty_score + 0.5,
                "doublet ({}) should strongly dominate clean cell {} ({})",
                queue.items[0].uncertainty_score,
                item.label_id,
                item.uncertainty_score
            );
        }
    }

    #[test]
    fn tiny_debris_fragment_gets_delete_at_top_of_queue() {
        let (w, h) = (192, 160);
        let mut labels = build_clean_cohort(w, h, 10);

        // Add tiny isolated debris fragment (radius 1.6 -> ~9 px vs ~197 px cohort median)
        let debris_id = 12u32;
        paint_disk(&mut labels, w, h, 140, 120, 1.6, debris_id);

        let morph = compute_morphology_anomaly(&labels, w, h).expect("morphology");
        let deb = &morph[&debris_id];
        assert_eq!(deb.suggested_action, SuggestedAction::Delete);
        assert!(deb.area_z < -4.0, "expected low area_z, got {}", deb.area_z);
        assert_eq!(deb.touching_neighbor_count, 0);

        let queue =
            build_triage_queue(&labels, &[], None, w, h, &TriageConfig::default()).expect("queue");
        assert_eq!(queue.items[0].label_id, debris_id);
        assert_eq!(queue.items[0].suggested_action, SuggestedAction::Delete);
        assert!(queue.items[0].uncertainty_score > 0.75);
        assert!(queue.items[0]
            .reason_tags
            .iter()
            .any(|t| t == "tiny_debris_fragment"));
    }

    #[test]
    fn touching_oversegmented_fragment_gets_merge() {
        let (w, h) = (192, 160);
        let mut labels = build_clean_cohort(w, h, 10);

        // Split an existing clean cell (#1 at (20,20), r=8) by relabeling its right cap (x >= 24)
        // as an over-segmented touching fragment (label 20)
        let frag_id = 20u32;
        for y in 0..h {
            for x in 24..w {
                if labels[y * w + x] == 1 {
                    labels[y * w + x] = frag_id;
                }
            }
        }

        let morph = compute_morphology_anomaly(&labels, w, h).expect("morphology");
        let frag = &morph[&frag_id];
        assert!(frag.touching_neighbor_count >= 1);
        assert!(frag.shared_boundary_fraction >= 0.15);
        assert_eq!(frag.suggested_action, SuggestedAction::Merge);
        assert!(frag
            .reason_tags
            .iter()
            .any(|t| t == "oversegmented_touching_fragment"));
    }

    #[test]
    fn perturbed_tta_views_rank_ambiguous_cells_above_clean_cells() {
        let (w, h) = (192, 128);
        let primary = build_clean_cohort(w, h, 10);

        // Create 3 dihedral TTA views (FlipH, FlipV, Rot90) and unflip them back into primary frame.
        // Perturb cell #3 heavily (erased in FlipH, shifted in FlipV, split in Rot90) and cell #7
        // moderately (shifted slightly in FlipH only).
        let (mut fliph_raw, fw, fh) =
            apply_dihedral_transform_u32(&primary, w, h, DihedralView::FlipH).unwrap();
        let (mut flipv_raw, vw, vh) =
            apply_dihedral_transform_u32(&primary, w, h, DihedralView::FlipV).unwrap();
        let (rot90_raw, rw, rh) =
            apply_dihedral_transform_u32(&primary, w, h, DihedralView::Rot90Cw).unwrap();

        // Erase cell #3 in FlipH view
        for p in &mut fliph_raw {
            if *p == 3 {
                *p = 0;
            }
        }
        // Unflip FlipH back to primary coordinates
        let (mut view_fliph, _, _) =
            invert_dihedral_transform_u32(&fliph_raw, fw, fh, DihedralView::FlipH).unwrap();

        // Shift cell #7 slightly in view_fliph (erase right half)
        for y in 0..h {
            for x in 0..w {
                if view_fliph[y * w + x] == 7 && x > 52 {
                    view_fliph[y * w + x] = 0;
                }
            }
        }

        // Unflip FlipV and shift cell #3 partially
        let (mut view_flipv, _, _) =
            invert_dihedral_transform_u32(&flipv_raw, vw, vh, DihedralView::FlipV).unwrap();
        for y in 0..h {
            for x in 0..w {
                if view_flipv[y * w + x] == 3 && y > 20 {
                    view_flipv[y * w + x] = 0;
                }
            }
        }

        // Unrotate Rot90 and split cell #3 into two labels (3 and 99)
        let (mut view_rot90, _, _) =
            invert_dihedral_transform_u32(&rot90_raw, rw, rh, DihedralView::Rot90Cw).unwrap();
        for y in 0..h {
            for x in 0..w {
                if view_rot90[y * w + x] == 3 && x >= 84 {
                    view_rot90[y * w + x] = 99;
                }
            }
        }
        // Also touch flipv_raw so no unused mut warnings
        let _ = &mut flipv_raw;

        let views: [&[u32]; 3] = [&view_fliph, &view_flipv, &view_rot90];
        let tta = compute_tta_instance_uncertainty(&primary, &views, w, h).expect("tta");

        assert!(tta[&3].tta_disagreement > 0.55);
        assert!(tta[&3].max_split_overlap_count >= 2);
        assert!(tta[&7].tta_disagreement > 0.05);
        assert!(tta[&3].tta_disagreement > tta[&7].tta_disagreement);
        for clean_id in [1u32, 2, 4, 5, 6, 8, 9, 10] {
            assert!(
                tta[&clean_id].tta_disagreement.abs() < 1e-12,
                "clean cell {clean_id} should have 0 TTA disagreement, got {}",
                tta[&clean_id].tta_disagreement
            );
        }

        let queue =
            build_triage_queue(&primary, &views, None, w, h, &TriageConfig::default()).expect("q");
        assert_eq!(queue.items[0].label_id, 3);
        assert_eq!(queue.items[1].label_id, 7);
        assert!(queue.items[0].uncertainty_score > queue.items[1].uncertainty_score);
        assert!(queue.items[1].uncertainty_score > queue.items[2].uncertainty_score);
        assert!(queue.items[0]
            .reason_tags
            .iter()
            .any(|t| t == "high_tta_disagreement"));
    }

    #[test]
    fn boundary_entropy_and_interior_variance_rank_fuzzy_cells_highest() {
        let (w, h) = (192, 128);
        let labels = build_clean_cohort(w, h, 8);

        // Clean cells get confident probability 0.99; background gets 0.01.
        // Cell #4 gets maximally uncertain 0.50 along its perimeter and bimodal interior (0.15 / 0.90).
        let mut prob = vec![0.01f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let lbl = labels[idx];
                if lbl == 0 {
                    continue;
                }
                if lbl == 4 {
                    // Check if on 2px edge vs interior
                    let is_edge = x < 2
                        || y < 2
                        || x + 2 >= w
                        || y + 2 >= h
                        || labels[idx - 1] != 4
                        || labels[idx + 1] != 4
                        || labels[idx - w] != 4
                        || labels[idx + w] != 4;
                    if is_edge {
                        prob[idx] = 0.50;
                    } else {
                        prob[idx] = if (x + y) % 2 == 0 { 0.15 } else { 0.90 };
                    }
                } else {
                    prob[idx] = 0.99;
                }
            }
        }

        let bnd =
            compute_boundary_entropy_per_instance(&labels, Some(&prob), w, h).expect("boundary");
        let c4 = &bnd[&4];
        let c1 = &bnd[&1];
        assert!(c4.has_probability_map);
        assert!(
            c4.boundary_entropy > 0.70,
            "expected high boundary entropy, got {}",
            c4.boundary_entropy
        );
        assert!(
            c4.interior_variance > 0.10,
            "expected high bimodal interior variance, got {}",
            c4.interior_variance
        );
        assert!(c1.boundary_entropy < 0.10);
        assert!(c1.interior_variance < 1e-6);

        let queue =
            build_triage_queue(&labels, &[], Some(&prob), w, h, &TriageConfig::default())
                .expect("queue");
        assert_eq!(queue.items[0].label_id, 4);
        assert!(queue.items[0].boundary_entropy > 0.70);
        assert!(queue.items[0].uncertainty_score > queue.items[1].uncertainty_score + 0.30);
    }

    #[test]
    fn deterministic_ordering_and_top_k_truncation_hold_across_runs() {
        let (w, h) = (256, 256);
        // Build 36 cells (> default top_k = 30) plus a doublet and a debris fragment
        let mut labels = vec![0u32; w * h];
        let mut next_id = 1u32;
        for row in 0..6 {
            for col in 0..6 {
                let cx = 20 + (col as isize) * 38;
                let cy = 20 + (row as isize) * 38;
                let r = 7.0 + ((row + col) % 3) as f64 * 0.4;
                paint_disk(&mut labels, w, h, cx, cy, r, next_id);
                next_id += 1;
            }
        }
        // Doublet at bottom-right
        paint_disk(&mut labels, w, h, 210, 235, 8.0, 100);
        paint_disk(&mut labels, w, h, 222, 235, 8.0, 100);
        // Debris at bottom-left
        paint_disk(&mut labels, w, h, 15, 240, 1.5, 101);

        let mut prob = vec![0.02f32; w * h];
        for (i, &lbl) in labels.iter().enumerate() {
            if lbl > 0 {
                // Deterministic slight variation per label
                prob[i] = (0.96 - ((lbl % 7) as f32) * 0.04).clamp(0.5, 0.99);
            }
        }

        let cfg = TriageConfig::default();
        assert_eq!(cfg.top_k, 30);

        let q1 = build_triage_queue(&labels, &[], Some(&prob), w, h, &cfg).expect("run 1");
        let q2 = build_triage_queue(&labels, &[], Some(&prob), w, h, &cfg).expect("run 2");
        let q3 = build_triage_queue(&labels, &[], Some(&prob), w, h, &cfg).expect("run 3");

        assert_eq!(q1.total_instances, 38);
        assert_eq!(q1.items.len(), 30);
        assert_eq!(q1, q2);
        assert_eq!(q2, q3);

        // Verify strictly non-increasing uncertainty scores and deterministic tie-breaking
        for pair in q1.items.windows(2) {
            let a = &pair[0];
            let b = &pair[1];
            assert!(a.uncertainty_score >= b.uncertainty_score);
            if a.uncertainty_score.to_bits() == b.uncertainty_score.to_bits()
                && a.tta_disagreement.to_bits() == b.tta_disagreement.to_bits()
                && a.boundary_entropy.to_bits() == b.boundary_entropy.to_bits()
                && a.morphology_z.to_bits() == b.morphology_z.to_bits()
            {
                assert!(a.label_id < b.label_id);
            }
        }
        // Top 2 must be the doublet (100) and debris (101)
        let top2: BTreeSet<u32> = q1.items[..2].iter().map(|i| i.label_id).collect();
        assert!(top2.contains(&100));
        assert!(top2.contains(&101));
    }

    #[test]
    fn triage_session_tracks_decisions_error_reduction_and_few_shot_readiness() {
        let (w, h) = (192, 160);
        let mut labels = build_clean_cohort(w, h, 8);
        // Add 2 doublets and 2 debris fragments
        paint_disk(&mut labels, w, h, 30, 120, 8.0, 20);
        paint_disk(&mut labels, w, h, 42, 120, 8.0, 20);
        paint_disk(&mut labels, w, h, 90, 120, 8.0, 21);
        paint_disk(&mut labels, w, h, 102, 120, 8.0, 21);
        paint_disk(&mut labels, w, h, 150, 115, 1.5, 22);
        paint_disk(&mut labels, w, h, 165, 130, 1.5, 23);

        let cfg = TriageConfig::default();
        let mut res = build_triage_queue(&labels, &[], None, w, h, &cfg).expect("queue");
        let policy = &cfg.few_shot_policy;

        assert!(!res.session_summary.few_shot_adaptation_ready);
        assert_eq!(res.session_summary.estimated_cohort_error_reduction, 0.0);

        // Record 2 Splits + 1 Delete + 1 Accept -> 4 reviewed, 3 corrections (not yet 5 reviewed)
        res.session_summary
            .record_decision_from_queue(&res.items, 20, TriageDecision::Split, policy)
            .unwrap();
        res.session_summary
            .record_decision_from_queue(&res.items, 21, TriageDecision::Split, policy)
            .unwrap();
        res.session_summary
            .record_decision_from_queue(&res.items, 22, TriageDecision::Delete, policy)
            .unwrap();
        let err_after_3 = res.session_summary.estimated_cohort_error_reduction;
        assert!(err_after_3 > 0.50, "expected >50% error reduction, got {err_after_3}");
        assert!(!res.session_summary.few_shot_adaptation_ready);

        // Accept a clean cell: error reduction should NOT falsely increase, reviewed goes to 4
        res.session_summary
            .record_decision_from_queue(&res.items, 1, TriageDecision::Accept, policy)
            .unwrap();
        assert!(
            (res.session_summary.estimated_cohort_error_reduction - err_after_3).abs() < 1e-12
        );
        assert!(!res.session_summary.few_shot_adaptation_ready);

        // Delete the 2nd debris fragment -> 5 reviewed, 4 corrections -> few-shot ready!
        res.session_summary
            .record_decision_from_queue(&res.items, 23, TriageDecision::Delete, policy)
            .unwrap();
        assert!(res.session_summary.few_shot_adaptation_ready);
        assert_eq!(res.session_summary.few_shot_readiness_progress, 1.0);
        assert_eq!(res.session_summary.decision_counts.split, 2);
        assert_eq!(res.session_summary.decision_counts.delete, 2);
        assert_eq!(res.session_summary.decision_counts.accept, 1);
        assert_eq!(res.session_summary.decision_counts.merge, 0);
        assert!(res.session_summary.estimated_cohort_error_reduction > err_after_3);

        // Updating an existing decision must not double-count
        res.session_summary
            .record_decision_from_queue(&res.items, 23, TriageDecision::Merge, policy)
            .unwrap();
        assert_eq!(res.session_summary.reviewed_count, 5);
        assert_eq!(res.session_summary.decision_counts.delete, 1);
        assert_eq!(res.session_summary.decision_counts.merge, 1);
    }

    #[test]
    fn dihedral_roundtrip_is_exact_on_nonsquare_masks() {
        let (w, h) = (17, 11);
        let mut mask = vec![0u32; w * h];
        for y in 0..h {
            for x in 0..w {
                mask[y * w + x] = ((y * w + x) % 7) as u32;
            }
        }
        for view in [
            DihedralView::Identity,
            DihedralView::FlipH,
            DihedralView::FlipV,
            DihedralView::Rot90Cw,
            DihedralView::Rot180,
            DihedralView::Rot270Cw,
        ] {
            let (t, tw, th) = apply_dihedral_transform_u32(&mask, w, h, view).unwrap();
            let (back, bw, bh) = invert_dihedral_transform_u32(&t, tw, th, view).unwrap();
            assert_eq!((bw, bh), (w, h));
            assert_eq!(back, mask, "roundtrip mismatch for {view:?}");
        }
    }

    #[test]
    fn empty_mask_and_invalid_inputs_handled_cleanly() {
        let empty = vec![0u32; 32 * 32];
        let res = build_triage_queue(&empty, &[], None, 32, 32, &TriageConfig::default()).unwrap();
        assert_eq!(res.total_instances, 0);
        assert!(res.items.is_empty());
        assert!(!res.session_summary.few_shot_adaptation_ready);

        // Dimension mismatch
        assert!(compute_tta_instance_uncertainty(&empty, &[&[0u32; 10]], 32, 32).is_err());
        // Non-finite prob map
        let mut bad_prob = vec![0.5f32; 32 * 32];
        bad_prob[10] = f32::NAN;
        assert!(compute_boundary_entropy_per_instance(&empty, Some(&bad_prob), 32, 32).is_err());
        // Zero weights
        let bad_cfg = TriageConfig {
            weight_tta: 0.0,
            weight_boundary: 0.0,
            weight_morphology: 0.0,
            ..TriageConfig::default()
        };
        assert!(build_triage_queue(&empty, &[], None, 32, 32, &bad_cfg).is_err());
    }
}
