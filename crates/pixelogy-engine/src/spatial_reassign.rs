//! Subcellular Spatial Omics Engine (Track 6B-1).
//!
//! 100% pure-Rust, `#![forbid(unsafe_code)]`, `ChaCha8Rng` + `libm` + `BTreeMap`
//! deterministic implementation (0-bit parity between native and `wasm32-unknown-unknown`):
//! - Joint morphology + transcript cell reassignment (`reassign_transcripts_baysor_style`):
//!   iterative EM with Dirichlet-smoothed per-cell multinomial gene profiles and mean-field
//!   Potts spatial Markov Random Field (MRF) via deterministic spatial grid hashing,
//!   rescuing extracellular spillover and broken-cytoplasm misassignments.
//! - Neighborhood contact enrichment (`neighborhood_contact_enrichment`):
//!   exact conditional label-permutation z-scores, Phipson-Smyth Monte Carlo p-values,
//!   and Benjamini-Hochberg FDR across all cell-type pairs.
//! - Spatial autocorrelation (`spatial_autocorrelation_morans_i`) and local hotspot/coldspot
//!   detection (`getis_ord_gi_star`) for gene expression patterns.
//! - Deterministic spatial niche clustering (`identify_spatial_niches`) on local cell-type
//!   neighborhood composition vectors.
//! - Ligand-receptor spatial co-expression (`ligand_receptor_spatial_coexpression`) with
//!   permutation null testing over the tissue neighbor graph.
//! - Biological-replicate-level cohort spatial niche shift comparison
//!   (`compare_cohort_spatial_niches`), strictly avoiding cell-level pseudoreplication.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::{EngineError, EngineResult};
use crate::math::{
    benjamini_hochberg_fdr, det_erfc, det_exp, det_fabs, det_floor, det_hypot, det_ln, det_log2,
    det_sqrt, deterministic_rng, deterministic_shuffle, mean_std_f64, next_f64_unit, NeumaierSum,
    SQRT_2,
};

// ===========================================================================
// Shared Deterministic Spatial Grid Hash Helpers
// ===========================================================================

#[inline]
fn grid_cell_key(x_um: f64, y_um: f64, cell_size_um: f64) -> (i64, i64) {
    let inv = 1.0 / cell_size_um;
    (det_floor(x_um * inv) as i64, det_floor(y_um * inv) as i64)
}

/// Build a deterministic spatial hash grid mapping `(gx, gy) -> sorted Vec<usize>`.
fn build_spatial_grid(
    points: &[(f64, f64)],
    cell_size_um: f64,
) -> BTreeMap<(i64, i64), Vec<usize>> {
    let mut grid: BTreeMap<(i64, i64), Vec<usize>> = BTreeMap::new();
    for (idx, &(x, y)) in points.iter().enumerate() {
        let key = grid_cell_key(x, y, cell_size_um);
        grid.entry(key).or_default().push(idx);
    }
    grid
}

/// Build a deterministic undirected radius graph `(i, j, dist_um)` with `i < j` and
/// `dist_um <= radius_um` using a `BTreeMap` spatial grid hash.
fn build_undirected_radius_edges(
    points: &[(f64, f64)],
    radius_um: f64,
) -> Vec<(usize, usize, f64)> {
    let grid = build_spatial_grid(points, radius_um);
    let r2 = radius_um * radius_um;
    let mut edges = Vec::new();
    for (i, &(xi, yi)) in points.iter().enumerate() {
        let (gx, gy) = grid_cell_key(xi, yi, radius_um);
        for dx_cell in -1..=1 {
            for dy_cell in -1..=1 {
                if let Some(bucket) = grid.get(&(gx + dx_cell, gy + dy_cell)) {
                    for &j in bucket {
                        if j <= i {
                            continue;
                        }
                        let dx = points[j].0 - xi;
                        let dy = points[j].1 - yi;
                        let d2 = dx * dx + dy * dy;
                        if d2 <= r2 {
                            edges.push((i, j, det_sqrt(d2)));
                        }
                    }
                }
            }
        }
    }
    // Canonical ordering for 0-bit determinism
    edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    edges
}

/// Numerically stable log-sum-exp over a non-empty slice of finite log-weights.
fn log_sum_exp(logs: &[f64]) -> f64 {
    let mut max_v = f64::NEG_INFINITY;
    for &v in logs {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return f64::NEG_INFINITY;
    }
    let mut sum = NeumaierSum::new();
    for &v in logs {
        sum.add(det_exp(v - max_v));
    }
    max_v + det_ln(sum.total().max(1e-300))
}

#[inline]
fn two_sided_normal_p(z: f64) -> f64 {
    if !z.is_finite() {
        return 1.0;
    }
    det_erfc(det_fabs(z) / SQRT_2).clamp(0.0, 1.0)
}

// ===========================================================================
// 1. Joint Morphology + Transcript Cell Reassignment (Baysor / ProSeg style)
// ===========================================================================

/// Single subcellular RNA transcript observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptObservation {
    pub x_um: f64,
    pub y_um: f64,
    pub gene_id: u32,
    /// Optional prior cell assignment from nuclear/cytoplasmic segmentation (`None` = extracellular).
    pub prior_cell_id: Option<u32>,
    /// Confidence of `prior_cell_id` in `[0.0, 1.0]` (e.g., high inside nucleus, lower near membrane).
    pub prior_confidence: f64,
}

/// Morphological cell prior (centroid and effective radius in micrometers).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CellMorphologyPrior {
    pub cell_id: u32,
    pub centroid_x_um: f64,
    pub centroid_y_um: f64,
    pub radius_um: f64,
}

/// Parameters controlling Baysor/ProSeg-style joint morphology + transcript EM/MRF reassignment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaysorReassignParams {
    /// Maximum EM + mean-field MRF iterations (default `20`).
    pub max_iterations: usize,
    /// Symmetric Dirichlet smoothing pseudocount `alpha` for per-cell multinomial gene profiles (default `0.5`).
    pub dirichlet_alpha: f64,
    /// Potts spatial MRF neighbor-agreement coupling weight `beta_mrf` (default `1.5`).
    pub beta_mrf: f64,
    /// Spatial radius in micrometers for transcript-to-transcript Potts MRF neighbors (default `3.0`).
    pub mrf_radius_um: f64,
    /// Weight scaling `prior_confidence` for retaining `prior_cell_id` (default `1.0`).
    pub prior_weight: f64,
    /// Spatial Gaussian kernel scale in units of `cell.radius_um` (default `1.0`).
    pub spatial_sigma_scale: f64,
    /// Maximum candidate assignment distance in multiples of `cell.radius_um` (default `2.5`).
    pub max_assign_radius_multiplier: f64,
    /// Whether transcripts far from cells or matching background can remain unassigned (`None`).
    pub allow_background: bool,
    /// Effective distance (in sigma units) at which spatial penalty equals the background log-prior (default `2.75`).
    pub background_distance_sigma: f64,
    /// Prior mixing probability of extracellular noise background in `(0, 1)` (default `0.02`).
    pub background_prior_prob: f64,
    /// Whether to gently refine cell centroids toward assigned transcripts (damped & clamped to morphology prior).
    pub update_centroids: bool,
    /// Early-stopping threshold on fraction of transcripts changing label between iterations (default `1e-4`).
    pub convergence_tol: f64,
}

impl Default for BaysorReassignParams {
    fn default() -> Self {
        Self {
            max_iterations: 20,
            dirichlet_alpha: 0.5,
            beta_mrf: 1.5,
            mrf_radius_um: 3.0,
            prior_weight: 1.0,
            spatial_sigma_scale: 1.0,
            max_assign_radius_multiplier: 2.5,
            allow_background: true,
            background_distance_sigma: 2.75,
            background_prior_prob: 0.02,
            update_centroids: true,
            convergence_tol: 1e-4,
        }
    }
}

/// Per-transcript reassignment output record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptAssignment {
    pub transcript_index: usize,
    pub assigned_cell_id: Option<u32>,
    pub prior_cell_id: Option<u32>,
    /// Posterior probability in `[0.0, 1.0]` of the selected assignment (`assigned_cell_id`).
    pub confidence: f64,
    pub reassigned: bool,
    pub rescued_from_extracellular: bool,
    pub rescued_from_misassignment: bool,
}

/// Complete output of `reassign_transcripts_baysor_style`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BaysorReassignResult {
    /// Sorted canonical cell IDs indexing rows of `count_matrix`.
    pub cell_ids: Vec<u32>,
    /// Sorted canonical gene IDs indexing columns of `count_matrix`.
    pub gene_ids: Vec<u32>,
    /// Reassigned cell-by-gene integer count matrix (`cell_ids.len() x gene_ids.len()`).
    pub count_matrix: Vec<Vec<u32>>,
    /// Sparse cell-by-gene count map (`cell_id -> (gene_id -> count)`).
    pub cell_gene_counts: BTreeMap<u32, BTreeMap<u32, u32>>,
    /// Per-transcript assignment and posterior confidence, ordered identically to input `transcripts`.
    pub assignments: Vec<TranscriptAssignment>,
    /// Final (refined or morphological) centroids keyed by `cell_id`.
    pub refined_centroids: BTreeMap<u32, (f64, f64)>,
    pub iterations_run: usize,
    pub converged: bool,
    pub total_transcripts: usize,
    pub assigned_count: usize,
    pub unassigned_count: usize,
    pub reassigned_count: usize,
    pub rescued_extracellular_count: usize,
    pub rescued_misassigned_count: usize,
    /// Fraction of all transcripts rescued from extracellular spillover or misassignment.
    pub rescued_transcript_fraction: f64,
    /// Fraction of initially unassigned (extracellular) transcripts rescued into cells.
    pub extracellular_rescue_fraction: f64,
    pub mean_assignment_confidence: f64,
    /// Per-iteration total log-evidence trace for EM diagnostics.
    pub log_likelihood_trace: Vec<f64>,
}

/// Joint morphology + transcript cell reassignment using iterative EM + mean-field Potts MRF
/// (Baysor / ProSeg paradigm).
///
/// Updates Dirichlet-smoothed per-cell multinomial gene expression profiles `P(gene | cell)` and
/// reassigns individual transcripts (rescuing both extracellular spillover and misassigned
/// boundary transcripts) by maximizing:
/// `log P(gene | cell) + log P_spatial(dist | cell_radius) + beta_mrf * neighbor_agreement + prior_weight * prior_confidence`.
pub fn reassign_transcripts_baysor_style(
    transcripts: &[TranscriptObservation],
    cells: &[CellMorphologyPrior],
    params: &BaysorReassignParams,
) -> EngineResult<BaysorReassignResult> {
    if transcripts.is_empty() {
        return Err(EngineError::EmptyData(
            "transcripts must not be empty".into(),
        ));
    }
    if cells.is_empty() {
        return Err(EngineError::EmptyData("cells must not be empty".into()));
    }
    if params.max_iterations == 0 {
        return Err(EngineError::InvalidInput(
            "max_iterations must be >= 1".into(),
        ));
    }
    if !params.dirichlet_alpha.is_finite() || params.dirichlet_alpha <= 0.0 {
        return Err(EngineError::InvalidInput(
            "dirichlet_alpha must be finite and > 0".into(),
        ));
    }
    if !params.beta_mrf.is_finite() || params.beta_mrf < 0.0 {
        return Err(EngineError::InvalidInput(
            "beta_mrf must be finite and >= 0".into(),
        ));
    }
    if !params.mrf_radius_um.is_finite() || params.mrf_radius_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "mrf_radius_um must be finite and > 0".into(),
        ));
    }
    if !params.spatial_sigma_scale.is_finite() || params.spatial_sigma_scale <= 0.0 {
        return Err(EngineError::InvalidInput(
            "spatial_sigma_scale must be finite and > 0".into(),
        ));
    }
    if !params.max_assign_radius_multiplier.is_finite()
        || params.max_assign_radius_multiplier <= 0.0
    {
        return Err(EngineError::InvalidInput(
            "max_assign_radius_multiplier must be finite and > 0".into(),
        ));
    }
    if !params.prior_weight.is_finite() || params.prior_weight < 0.0 {
        return Err(EngineError::InvalidInput(
            "prior_weight must be finite and >= 0".into(),
        ));
    }
    if params.allow_background
        && (!params.background_prior_prob.is_finite()
            || params.background_prior_prob <= 0.0
            || params.background_prior_prob >= 1.0
            || !params.background_distance_sigma.is_finite()
            || params.background_distance_sigma <= 0.0)
    {
        return Err(EngineError::InvalidInput(
            "background_prior_prob must be in (0, 1) and background_distance_sigma > 0".into(),
        ));
    }

    // Validate & sort cells canonically by cell_id for 0-bit determinism
    let mut cell_map: BTreeMap<u32, CellMorphologyPrior> = BTreeMap::new();
    for c in cells {
        if !c.centroid_x_um.is_finite()
            || !c.centroid_y_um.is_finite()
            || !c.radius_um.is_finite()
            || c.radius_um <= 0.0
        {
            return Err(EngineError::InvalidInput(format!(
                "cell {} has non-finite coordinates or non-positive radius",
                c.cell_id
            )));
        }
        if cell_map.insert(c.cell_id, c.clone()).is_some() {
            return Err(EngineError::InvalidInput(format!(
                "duplicate cell_id {}",
                c.cell_id
            )));
        }
    }
    let sorted_cells: Vec<CellMorphologyPrior> = cell_map.values().cloned().collect();
    let n_cells = sorted_cells.len();
    let cell_ids: Vec<u32> = sorted_cells.iter().map(|c| c.cell_id).collect();
    let mut cell_id_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (idx, &cid) in cell_ids.iter().enumerate() {
        cell_id_to_idx.insert(cid, idx);
    }

    // Validate transcripts and collect canonical gene vocabulary
    let mut gene_set: BTreeSet<u32> = BTreeSet::new();
    for (i, t) in transcripts.iter().enumerate() {
        if !t.x_um.is_finite() || !t.y_um.is_finite() || !t.prior_confidence.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "transcript {i} has non-finite coordinates or prior_confidence"
            )));
        }
        gene_set.insert(t.gene_id);
    }
    let gene_ids: Vec<u32> = gene_set.into_iter().collect();
    let n_genes = gene_ids.len();
    let mut gene_id_to_idx: BTreeMap<u32, usize> = BTreeMap::new();
    for (g_idx, &gid) in gene_ids.iter().enumerate() {
        gene_id_to_idx.insert(gid, g_idx);
    }

    let n_tx = transcripts.len();
    let tx_gene_idx: Vec<usize> = transcripts
        .iter()
        .map(|t| gene_id_to_idx[&t.gene_id])
        .collect();
    let tx_prior_idx: Vec<Option<usize>> = transcripts
        .iter()
        .map(|t| {
            t.prior_cell_id
                .and_then(|cid| cell_id_to_idx.get(&cid).copied())
        })
        .collect();
    let tx_prior_conf: Vec<f64> = transcripts
        .iter()
        .map(|t| t.prior_confidence.clamp(0.0, 1.0))
        .collect();

    // Spatial hash grid for candidate cell lookup
    let mut max_radius_um = 0.0_f64;
    for c in &sorted_cells {
        if c.radius_um > max_radius_um {
            max_radius_um = c.radius_um;
        }
    }
    let cell_search_bin = (max_radius_um * params.max_assign_radius_multiplier).max(1e-6);
    let cell_points: Vec<(f64, f64)> = sorted_cells
        .iter()
        .map(|c| (c.centroid_x_um, c.centroid_y_um))
        .collect();
    let cell_grid = build_spatial_grid(&cell_points, cell_search_bin);

    // Precompute candidate cell list per transcript (deterministic sorted cell indices)
    let mut tx_candidates: Vec<Vec<usize>> = Vec::with_capacity(n_tx);
    for (i, t) in transcripts.iter().enumerate() {
        let (gx, gy) = grid_cell_key(t.x_um, t.y_um, cell_search_bin);
        let mut cands: Vec<usize> = Vec::new();
        for dx_cell in -1..=1 {
            for dy_cell in -1..=1 {
                if let Some(bucket) = cell_grid.get(&(gx + dx_cell, gy + dy_cell)) {
                    for &c_idx in bucket {
                        let c = &sorted_cells[c_idx];
                        let dist = det_hypot(t.x_um - c.centroid_x_um, t.y_um - c.centroid_y_um);
                        if dist <= c.radius_um * params.max_assign_radius_multiplier {
                            cands.push(c_idx);
                        }
                    }
                }
            }
        }
        // Always include prior cell if within 1.5x max assign radius so moderate prior drift is considered
        if let Some(p_idx) = tx_prior_idx[i] {
            let c = &sorted_cells[p_idx];
            let dist = det_hypot(t.x_um - c.centroid_x_um, t.y_um - c.centroid_y_um);
            if dist <= c.radius_um * params.max_assign_radius_multiplier * 1.5
                && !cands.contains(&p_idx)
            {
                cands.push(p_idx);
            }
        }
        // If background is disallowed and no candidate is in radius, attach nearest cell
        if cands.is_empty() && !params.allow_background {
            let mut best_c = 0usize;
            let mut best_d = f64::INFINITY;
            for (c_idx, c) in sorted_cells.iter().enumerate() {
                let d = det_hypot(t.x_um - c.centroid_x_um, t.y_um - c.centroid_y_um);
                if d < best_d {
                    best_d = d;
                    best_c = c_idx;
                }
            }
            cands.push(best_c);
        }
        cands.sort_unstable();
        cands.dedup();
        tx_candidates.push(cands);
    }

    // Build deterministic transcript-to-transcript Potts MRF neighbor list
    let tx_points: Vec<(f64, f64)> = transcripts.iter().map(|t| (t.x_um, t.y_um)).collect();
    let mrf_edges = build_undirected_radius_edges(&tx_points, params.mrf_radius_um);
    let mut mrf_neighbors: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_tx];
    let mrf_sigma = (0.5 * params.mrf_radius_um).max(1e-6);
    for (i, j, dist) in mrf_edges {
        let w = det_exp(-0.5 * (dist / mrf_sigma) * (dist / mrf_sigma));
        mrf_neighbors[i].push((j, w));
        mrf_neighbors[j].push((i, w));
    }
    let mrf_weight_sum: Vec<f64> = mrf_neighbors
        .iter()
        .map(|nbrs| {
            let mut s = NeumaierSum::new();
            for &(_, w) in nbrs {
                s.add(w);
            }
            s.total()
        })
        .collect();

    // Global empirical gene frequencies for background prior initialization
    let mut global_gene_counts = vec![0.0_f64; n_genes];
    for &g in &tx_gene_idx {
        global_gene_counts[g] += 1.0;
    }

    // Initialize soft responsibilities aligned with `tx_candidates[i]` (plus optional background slot)
    let mut cand_probs: Vec<Vec<f64>> = Vec::with_capacity(n_tx);
    let mut bg_probs: Vec<f64> = vec![0.0; n_tx];
    let mut hard_labels: Vec<Option<usize>> = vec![None; n_tx];

    for i in 0..n_tx {
        let cands = &tx_candidates[i];
        if cands.is_empty() {
            cand_probs.push(Vec::new());
            bg_probs[i] = 1.0;
            hard_labels[i] = None;
            continue;
        }
        let mut probs = vec![0.0_f64; cands.len()];
        if let Some(p_idx) = tx_prior_idx[i] {
            if let Ok(pos) = cands.binary_search(&p_idx) {
                let w = tx_prior_conf[i].max(0.15);
                probs[pos] = w;
                bg_probs[i] = if params.allow_background {
                    (1.0 - w).min(0.25)
                } else {
                    0.0
                };
                // Normalize
                let denom = probs[pos] + bg_probs[i];
                probs[pos] /= denom;
                bg_probs[i] /= denom;
                hard_labels[i] = Some(p_idx);
            }
        }
        if hard_labels[i].is_none() {
            // Initialize extracellular / unlinked transcripts softly by spatial proximity
            let mut log_scores =
                Vec::with_capacity(cands.len() + usize::from(params.allow_background));
            for &c_idx in cands {
                let c = &sorted_cells[c_idx];
                let d = det_hypot(
                    transcripts[i].x_um - c.centroid_x_um,
                    transcripts[i].y_um - c.centroid_y_um,
                );
                let sigma = c.radius_um * params.spatial_sigma_scale;
                log_scores.push(-0.5 * (d / sigma) * (d / sigma));
            }
            if params.allow_background {
                let bg_pen = -0.5
                    * params.background_distance_sigma
                    * params.background_distance_sigma
                    + det_ln(params.background_prior_prob / (1.0 - params.background_prior_prob));
                log_scores.push(bg_pen);
            }
            let lse = log_sum_exp(&log_scores);
            let mut best_k = 0usize;
            let mut best_p = -1.0_f64;
            for k in 0..cands.len() {
                let p = det_exp(log_scores[k] - lse);
                probs[k] = p;
                if p > best_p {
                    best_p = p;
                    best_k = k;
                }
            }
            if params.allow_background {
                let bp = det_exp(log_scores[cands.len()] - lse);
                bg_probs[i] = bp;
                if bp > best_p {
                    hard_labels[i] = None;
                } else {
                    hard_labels[i] = Some(cands[best_k]);
                }
            } else {
                hard_labels[i] = Some(cands[best_k]);
            }
        }
        cand_probs.push(probs);
    }

    // Current working centroids (initialized to morphological priors)
    let mut cur_centroids: Vec<(f64, f64)> = sorted_cells
        .iter()
        .map(|c| (c.centroid_x_um, c.centroid_y_um))
        .collect();

    // Per-cell Dirichlet-smoothed log gene probabilities: log_theta[c][g]
    let mut log_theta: Vec<Vec<f64>> = vec![vec![0.0_f64; n_genes]; n_cells];
    let mut log_theta_bg: Vec<f64> = vec![0.0_f64; n_genes];

    let bg_spatial_log_offset = if params.allow_background {
        -0.5 * params.background_distance_sigma * params.background_distance_sigma
            + det_ln(params.background_prior_prob / (1.0 - params.background_prior_prob))
    } else {
        f64::NEG_INFINITY
    };

    let mut log_likelihood_trace: Vec<f64> = Vec::with_capacity(params.max_iterations);
    let mut iterations_run = 0usize;
    let mut converged = false;

    for iter in 0..params.max_iterations {
        iterations_run = iter + 1;

        // -------------------------------------------------------------------
        // M-step: update Dirichlet-smoothed multinomial gene profiles per cell
        // -------------------------------------------------------------------
        let mut cell_gene_exp = vec![vec![0.0_f64; n_genes]; n_cells];
        let mut cell_total_exp = vec![0.0_f64; n_cells];
        let mut bg_gene_exp = vec![0.0_f64; n_genes];
        let mut bg_total_exp = 0.0_f64;

        let mut cell_sum_x = vec![NeumaierSum::new(); n_cells];
        let mut cell_sum_y = vec![NeumaierSum::new(); n_cells];

        for i in 0..n_tx {
            let g = tx_gene_idx[i];
            let cands = &tx_candidates[i];
            let probs = &cand_probs[i];
            for (k, &c_idx) in cands.iter().enumerate() {
                let p = probs[k];
                if p > 0.0 {
                    cell_gene_exp[c_idx][g] += p;
                    cell_total_exp[c_idx] += p;
                    if params.update_centroids {
                        cell_sum_x[c_idx].add(p * transcripts[i].x_um);
                        cell_sum_y[c_idx].add(p * transcripts[i].y_um);
                    }
                }
            }
            if params.allow_background && bg_probs[i] > 0.0 {
                bg_gene_exp[g] += bg_probs[i];
                bg_total_exp += bg_probs[i];
            }
        }

        let alpha = params.dirichlet_alpha;
        let alpha_total = alpha * (n_genes as f64);
        for c_idx in 0..n_cells {
            let denom = cell_total_exp[c_idx] + alpha_total;
            for g in 0..n_genes {
                log_theta[c_idx][g] = det_ln((cell_gene_exp[c_idx][g] + alpha) / denom);
            }
            // Gently refine centroids while staying anchored to morphological centroid
            if params.update_centroids && cell_total_exp[c_idx] >= 3.0 {
                let tx_cx = cell_sum_x[c_idx].total() / cell_total_exp[c_idx];
                let tx_cy = cell_sum_y[c_idx].total() / cell_total_exp[c_idx];
                let morph = &sorted_cells[c_idx];
                let blend = 0.25;
                let mut nx = (1.0 - blend) * morph.centroid_x_um + blend * tx_cx;
                let mut ny = (1.0 - blend) * morph.centroid_y_um + blend * tx_cy;
                let shift = det_hypot(nx - morph.centroid_x_um, ny - morph.centroid_y_um);
                let max_shift = 0.5 * morph.radius_um;
                if shift > max_shift && shift > 1e-12 {
                    let scale = max_shift / shift;
                    nx = morph.centroid_x_um + (nx - morph.centroid_x_um) * scale;
                    ny = morph.centroid_y_um + (ny - morph.centroid_y_um) * scale;
                }
                cur_centroids[c_idx] = (nx, ny);
            }
        }

        if params.allow_background {
            // Blend observed background counts with smoothed global empirical distribution
            let global_weight = 1.0_f64;
            let global_total = n_tx as f64;
            let bg_denom = bg_total_exp + global_weight + alpha_total;
            for g in 0..n_genes {
                let global_frac = global_gene_counts[g] / global_total.max(1.0);
                log_theta_bg[g] =
                    det_ln((bg_gene_exp[g] + global_weight * global_frac + alpha) / bg_denom);
            }
        }

        // -------------------------------------------------------------------
        // E-step: update posteriors with log P(gene|c) + log P_spatial + MRF + prior
        // -------------------------------------------------------------------
        let mut next_cand_probs: Vec<Vec<f64>> = Vec::with_capacity(n_tx);
        let mut next_bg_probs: Vec<f64> = vec![0.0; n_tx];
        let mut next_hard_labels: Vec<Option<usize>> = vec![None; n_tx];
        let mut total_ll = NeumaierSum::new();
        let mut changed_count = 0usize;

        for i in 0..n_tx {
            let cands = &tx_candidates[i];
            if cands.is_empty() {
                next_cand_probs.push(Vec::new());
                next_bg_probs[i] = 1.0;
                next_hard_labels[i] = None;
                continue;
            }

            let g = tx_gene_idx[i];
            let prior_idx = tx_prior_idx[i];
            let prior_conf = tx_prior_conf[i];
            let nbrs = &mrf_neighbors[i];
            let w_sum = mrf_weight_sum[i];

            let mut scores = Vec::with_capacity(cands.len() + usize::from(params.allow_background));

            for &c_idx in cands {
                let log_p_gene = log_theta[c_idx][g];

                let (cx, cy) = cur_centroids[c_idx];
                let d = det_hypot(transcripts[i].x_um - cx, transcripts[i].y_um - cy);
                let sigma = sorted_cells[c_idx].radius_um * params.spatial_sigma_scale;
                let log_p_spatial = -0.5 * (d / sigma) * (d / sigma);

                // Mean-field Potts MRF neighbor agreement in [0, 1]
                let neighbor_agreement = if params.beta_mrf > 0.0 && w_sum > 1e-12 {
                    let mut agree = NeumaierSum::new();
                    for &(j, w_ij) in nbrs {
                        if let Ok(pos) = tx_candidates[j].binary_search(&c_idx) {
                            agree.add(w_ij * cand_probs[j][pos]);
                        }
                    }
                    agree.total() / w_sum
                } else {
                    0.0
                };

                let prior_bonus = if prior_idx == Some(c_idx) {
                    params.prior_weight * prior_conf
                } else {
                    0.0
                };

                scores.push(
                    log_p_gene + log_p_spatial + params.beta_mrf * neighbor_agreement + prior_bonus,
                );
            }

            if params.allow_background {
                let bg_agree = if params.beta_mrf > 0.0 && w_sum > 1e-12 {
                    let mut agree = NeumaierSum::new();
                    for &(j, w_ij) in nbrs {
                        agree.add(w_ij * bg_probs[j]);
                    }
                    agree.total() / w_sum
                } else {
                    0.0
                };
                scores.push(log_theta_bg[g] + bg_spatial_log_offset + params.beta_mrf * bg_agree);
            }

            let lse = log_sum_exp(&scores);
            total_ll.add(lse);

            let mut probs = vec![0.0_f64; cands.len()];
            let mut best_label: Option<usize> = None;
            let mut best_score = f64::NEG_INFINITY;

            for k in 0..cands.len() {
                probs[k] = det_exp(scores[k] - lse);
                // Strict `>` gives deterministic lowest cell_id tie-breaking (cands is sorted)
                if scores[k] > best_score {
                    best_score = scores[k];
                    best_label = Some(cands[k]);
                }
            }
            if params.allow_background {
                let bg_s = scores[cands.len()];
                next_bg_probs[i] = det_exp(bg_s - lse);
                if bg_s > best_score {
                    best_label = None;
                }
            }

            if best_label != hard_labels[i] {
                changed_count += 1;
            }
            next_cand_probs.push(probs);
            next_hard_labels[i] = best_label;
        }

        cand_probs = next_cand_probs;
        bg_probs = next_bg_probs;
        hard_labels = next_hard_labels;
        log_likelihood_trace.push(total_ll.total());

        let change_frac = (changed_count as f64) / (n_tx as f64);
        if iter >= 1 && change_frac <= params.convergence_tol {
            converged = true;
            break;
        }
    }

    // Assemble final count matrix, sparse map, and per-transcript assignment table
    let mut count_matrix = vec![vec![0u32; n_genes]; n_cells];
    let mut cell_gene_counts: BTreeMap<u32, BTreeMap<u32, u32>> = BTreeMap::new();
    for &cid in &cell_ids {
        cell_gene_counts.insert(cid, BTreeMap::new());
    }

    let mut assignments = Vec::with_capacity(n_tx);
    let mut assigned_count = 0usize;
    let mut unassigned_count = 0usize;
    let mut reassigned_count = 0usize;
    let mut rescued_extracellular_count = 0usize;
    let mut rescued_misassigned_count = 0usize;
    let mut initial_extracellular_count = 0usize;
    let mut conf_sum = NeumaierSum::new();

    for i in 0..n_tx {
        let prior_cid = transcripts[i].prior_cell_id;
        if prior_cid.is_none() {
            initial_extracellular_count += 1;
        }
        let assigned_cid = hard_labels[i].map(|c_idx| cell_ids[c_idx]);
        let confidence = match hard_labels[i] {
            Some(c_idx) => {
                if let Ok(pos) = tx_candidates[i].binary_search(&c_idx) {
                    cand_probs[i][pos].clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            None => bg_probs[i].clamp(0.0, 1.0),
        };
        conf_sum.add(confidence);

        if let Some(c_idx) = hard_labels[i] {
            assigned_count += 1;
            let g_idx = tx_gene_idx[i];
            count_matrix[c_idx][g_idx] = count_matrix[c_idx][g_idx].saturating_add(1);
            *cell_gene_counts
                .entry(cell_ids[c_idx])
                .or_default()
                .entry(gene_ids[g_idx])
                .or_insert(0) += 1;
        } else {
            unassigned_count += 1;
        }

        let reassigned = assigned_cid != prior_cid;
        let rescued_from_extracellular = prior_cid.is_none() && assigned_cid.is_some();
        let rescued_from_misassignment =
            prior_cid.is_some() && assigned_cid.is_some() && assigned_cid != prior_cid;

        if reassigned {
            reassigned_count += 1;
        }
        if rescued_from_extracellular {
            rescued_extracellular_count += 1;
        }
        if rescued_from_misassignment {
            rescued_misassigned_count += 1;
        }

        assignments.push(TranscriptAssignment {
            transcript_index: i,
            assigned_cell_id: assigned_cid,
            prior_cell_id: prior_cid,
            confidence,
            reassigned,
            rescued_from_extracellular,
            rescued_from_misassignment,
        });
    }

    let mut refined_centroids = BTreeMap::new();
    for (c_idx, &cid) in cell_ids.iter().enumerate() {
        refined_centroids.insert(cid, cur_centroids[c_idx]);
    }

    let rescued_total = rescued_extracellular_count + rescued_misassigned_count;
    let rescued_transcript_fraction = (rescued_total as f64) / (n_tx as f64);
    let extracellular_rescue_fraction = if initial_extracellular_count > 0 {
        (rescued_extracellular_count as f64) / (initial_extracellular_count as f64)
    } else {
        0.0
    };

    Ok(BaysorReassignResult {
        cell_ids,
        gene_ids,
        count_matrix,
        cell_gene_counts,
        assignments,
        refined_centroids,
        iterations_run,
        converged,
        total_transcripts: n_tx,
        assigned_count,
        unassigned_count,
        reassigned_count,
        rescued_extracellular_count,
        rescued_misassigned_count,
        rescued_transcript_fraction,
        extracellular_rescue_fraction,
        mean_assignment_confidence: conf_sum.total() / (n_tx as f64),
        log_likelihood_trace,
    })
}

// ===========================================================================
// Shared Spatial Cell Representation for Spatial Biology Statistics
// ===========================================================================

/// Spatially resolved cell record with coordinates, cell type, gene expression, and optional niche.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialCell {
    pub cell_id: u32,
    pub x_um: f64,
    pub y_um: f64,
    pub cell_type: String,
    pub expression: BTreeMap<String, f64>,
    #[serde(default)]
    pub niche_id: Option<String>,
}

fn validate_spatial_cells(cells: &[SpatialCell], radius_um: f64) -> EngineResult<Vec<(f64, f64)>> {
    if cells.len() < 3 {
        return Err(EngineError::InvalidInput(
            "spatial statistics require at least 3 cells".into(),
        ));
    }
    if !radius_um.is_finite() || radius_um <= 0.0 {
        return Err(EngineError::InvalidInput(
            "radius_um must be finite and > 0".into(),
        ));
    }
    let mut pts = Vec::with_capacity(cells.len());
    for c in cells {
        if !c.x_um.is_finite() || !c.y_um.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "cell {} has non-finite coordinates",
                c.cell_id
            )));
        }
        pts.push((c.x_um, c.y_um));
    }
    Ok(pts)
}

// ===========================================================================
// 2. Neighborhood Contact Enrichment (Cell-Type A <-> B Attraction/Avoidance)
// ===========================================================================

/// Qualitative spatial contact interaction classification (FDR-controlled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContactInteractionClass {
    Attracted,
    Avoided,
    Neutral,
}

/// Pairwise contact enrichment summary for `(cell_type_a, cell_type_b)`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactEnrichmentPair {
    pub cell_type_a: String,
    pub cell_type_b: String,
    pub observed_contacts: u64,
    pub expected_contacts: f64,
    pub perm_std: f64,
    pub log2_enrichment: f64,
    pub z_score: f64,
    pub p_value_enriched: f64,
    pub p_value_depleted: f64,
    pub p_value_two_sided: f64,
    pub q_value_fdr: f64,
    pub classification: ContactInteractionClass,
}

/// Complete symmetric matrix & pairwise table for cell-type neighborhood contact enrichment.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContactEnrichmentResult {
    /// Sorted unique cell type names indexing rows and columns of the matrices.
    pub cell_types: Vec<String>,
    pub radius_um: f64,
    pub total_edges: usize,
    pub n_permutations: usize,
    pub seed: u64,
    /// Symmetric `T x T` observed undirected contact counts.
    pub observed_matrix: Vec<Vec<u64>>,
    /// Symmetric `T x T` expected contact counts under label-permutation null.
    pub expected_matrix: Vec<Vec<f64>>,
    /// Symmetric `T x T` permutation z-scores (`> 0` attraction, `< 0` avoidance).
    pub z_score_matrix: Vec<Vec<f64>>,
    /// Symmetric `T x T` exact two-sided Phipson-Smyth permutation p-values.
    pub p_value_matrix: Vec<Vec<f64>>,
    /// Symmetric `T x T` Benjamini-Hochberg FDR-adjusted q-values (family: all `T*(T+1)/2` pairs).
    pub q_value_matrix: Vec<Vec<f64>>,
    /// Upper-triangular list (`a <= b`) of detailed pairwise enrichment records.
    pub pairs: Vec<ContactEnrichmentPair>,
}

/// Compute exact permutation z-score & p-value matrix for cell-type A <-> cell-type B spatial
/// attraction/avoidance within `radius_um` using conditional label permutations (`ChaCha8Rng`).
pub fn neighborhood_contact_enrichment(
    cells: &[SpatialCell],
    radius_um: f64,
    n_permutations: usize,
    seed: u64,
) -> EngineResult<ContactEnrichmentResult> {
    let points = validate_spatial_cells(cells, radius_um)?;
    if n_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "n_permutations must be >= 1".into(),
        ));
    }

    let edges = build_undirected_radius_edges(&points, radius_um);
    if edges.is_empty() {
        return Err(EngineError::EmptyData(
            "no spatial neighbor edges found within radius_um".into(),
        ));
    }

    let mut type_set: BTreeSet<String> = BTreeSet::new();
    for c in cells {
        type_set.insert(c.cell_type.clone());
    }
    let cell_types: Vec<String> = type_set.into_iter().collect();
    let t_count = cell_types.len();
    let mut type_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, name) in cell_types.iter().enumerate() {
        type_to_idx.insert(name.clone(), idx);
    }

    let labels: Vec<usize> = cells.iter().map(|c| type_to_idx[&c.cell_type]).collect();
    let pair_count = t_count * (t_count + 1) / 2;

    #[inline]
    fn upper_idx(a: usize, b: usize, t_count: usize) -> usize {
        let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
        lo * t_count - (lo * (lo.saturating_sub(1))) / 2 + (hi - lo)
    }

    // Observed undirected contacts per unique unordered pair (lo <= hi)
    let mut obs_upper = vec![0u64; pair_count];
    for &(i, j, _) in &edges {
        obs_upper[upper_idx(labels[i], labels[j], t_count)] += 1;
    }

    // Exact integer accumulation over permutations (zero FP accumulation error)
    let mut perm_sum = vec![0u128; pair_count];
    let mut perm_sq_sum = vec![0u128; pair_count];
    let mut exceed_high = vec![0u64; pair_count];
    let mut exceed_low = vec![0u64; pair_count];

    let mut rng = deterministic_rng(seed);
    let mut perm_labels = labels.clone();
    let mut counts = vec![0u64; pair_count];

    for _ in 0..n_permutations {
        deterministic_shuffle(&mut rng, &mut perm_labels);
        counts.fill(0);
        for &(i, j, _) in &edges {
            counts[upper_idx(perm_labels[i], perm_labels[j], t_count)] += 1;
        }
        for k in 0..pair_count {
            let c = counts[k];
            let c128 = c as u128;
            perm_sum[k] += c128;
            perm_sq_sum[k] += c128 * c128;
            if c >= obs_upper[k] {
                exceed_high[k] += 1;
            }
            if c <= obs_upper[k] {
                exceed_low[k] += 1;
            }
        }
    }

    let n_p = n_permutations as f64;
    let denom_p = (n_permutations + 1) as f64;

    let mut raw_p_two_sided = vec![1.0_f64; pair_count];
    let mut expected_upper = vec![0.0_f64; pair_count];
    let mut std_upper = vec![0.0_f64; pair_count];
    let mut z_upper = vec![0.0_f64; pair_count];
    let mut p_enr_upper = vec![1.0_f64; pair_count];
    let mut p_dep_upper = vec![1.0_f64; pair_count];

    for k in 0..pair_count {
        let mean = (perm_sum[k] as f64) / n_p;
        let var = if n_permutations > 1 {
            let ex2 = (perm_sq_sum[k] as f64) / n_p;
            let pop_var = (ex2 - mean * mean).max(0.0);
            pop_var * (n_p / (n_p - 1.0))
        } else {
            0.0
        };
        let sd = det_sqrt(var);
        let obs = obs_upper[k] as f64;
        let z = if sd > 1e-12 {
            (obs - mean) / sd
        } else if det_fabs(obs - mean) <= 1e-12 {
            0.0
        } else if obs > mean {
            10.0
        } else {
            -10.0
        };
        let p_enr = ((exceed_high[k] + 1) as f64) / denom_p;
        let p_dep = ((exceed_low[k] + 1) as f64) / denom_p;
        let p_two = (2.0 * p_enr.min(p_dep)).min(1.0);

        expected_upper[k] = mean;
        std_upper[k] = sd;
        z_upper[k] = z;
        p_enr_upper[k] = p_enr;
        p_dep_upper[k] = p_dep;
        raw_p_two_sided[k] = p_two;
    }

    let q_upper = benjamini_hochberg_fdr(&raw_p_two_sided);

    let mut observed_matrix = vec![vec![0u64; t_count]; t_count];
    let mut expected_matrix = vec![vec![0.0_f64; t_count]; t_count];
    let mut z_score_matrix = vec![vec![0.0_f64; t_count]; t_count];
    let mut p_value_matrix = vec![vec![1.0_f64; t_count]; t_count];
    let mut q_value_matrix = vec![vec![1.0_f64; t_count]; t_count];
    let mut pairs = Vec::with_capacity(pair_count);

    for a in 0..t_count {
        for b in a..t_count {
            let k = upper_idx(a, b, t_count);
            let obs = obs_upper[k];
            let exp = expected_upper[k];
            let sd = std_upper[k];
            let z = z_upper[k];
            let p_two = raw_p_two_sided[k];
            let q = q_upper[k];
            let log2_enr = det_log2(((obs as f64) + 0.5) / (exp + 0.5));
            let classification = if q < 0.05 {
                if z > 0.0 {
                    ContactInteractionClass::Attracted
                } else if z < 0.0 {
                    ContactInteractionClass::Avoided
                } else {
                    ContactInteractionClass::Neutral
                }
            } else {
                ContactInteractionClass::Neutral
            };

            observed_matrix[a][b] = obs;
            observed_matrix[b][a] = obs;
            expected_matrix[a][b] = exp;
            expected_matrix[b][a] = exp;
            z_score_matrix[a][b] = z;
            z_score_matrix[b][a] = z;
            p_value_matrix[a][b] = p_two;
            p_value_matrix[b][a] = p_two;
            q_value_matrix[a][b] = q;
            q_value_matrix[b][a] = q;

            pairs.push(ContactEnrichmentPair {
                cell_type_a: cell_types[a].clone(),
                cell_type_b: cell_types[b].clone(),
                observed_contacts: obs,
                expected_contacts: exp,
                perm_std: sd,
                log2_enrichment: log2_enr,
                z_score: z,
                p_value_enriched: p_enr_upper[k],
                p_value_depleted: p_dep_upper[k],
                p_value_two_sided: p_two,
                q_value_fdr: q,
                classification,
            });
        }
    }

    Ok(ContactEnrichmentResult {
        cell_types,
        radius_um,
        total_edges: edges.len(),
        n_permutations,
        seed,
        observed_matrix,
        expected_matrix,
        z_score_matrix,
        p_value_matrix,
        q_value_matrix,
        pairs,
    })
}

// ===========================================================================
// 3. Spatial Autocorrelation: Global Moran's I & Local Getis-Ord Gi*
// ===========================================================================

/// Global Moran's I spatial autocorrelation result (Cliff & Ord randomization + permutation test).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MoransIResult {
    pub gene: String,
    pub n_cells: usize,
    pub radius_um: f64,
    pub total_directed_edges: usize,
    pub morans_i: f64,
    pub expected_i: f64,
    pub variance_analytical: f64,
    pub z_score_analytical: f64,
    pub p_value_analytical: f64,
    pub n_permutations: usize,
    pub z_score_perm: f64,
    pub p_value_clustered_perm: f64,
    pub p_value_dispersed_perm: f64,
    pub p_value_two_sided_perm: f64,
}

/// Compute global Moran's I spatial autocorrelation for `gene` across `cells` within `radius_um`
/// using binary symmetric neighborhood weights (`w_ij = 1` for `0 < d_ij <= radius_um`).
///
/// Computes both exact Cliff & Ord (1981) randomization analytical inference and
/// `ChaCha8Rng`-seeded permutation inference when `n_permutations > 0`.
pub fn spatial_autocorrelation_morans_i(
    cells: &[SpatialCell],
    gene: &str,
    radius_um: f64,
    n_permutations: usize,
    seed: u64,
) -> EngineResult<MoransIResult> {
    let points = validate_spatial_cells(cells, radius_um)?;
    let n = cells.len();
    if n < 4 {
        return Err(EngineError::InvalidInput(
            "Moran's I requires at least 4 cells".into(),
        ));
    }

    let values: Vec<f64> = cells
        .iter()
        .map(|c| c.expression.get(gene).copied().unwrap_or(0.0))
        .collect();
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "cell index {idx} has non-finite expression for gene '{gene}'"
            )));
        }
    }

    let edges = build_undirected_radius_edges(&points, radius_um);
    if edges.is_empty() {
        return Err(EngineError::EmptyData(
            "no spatial neighbor edges found within radius_um".into(),
        ));
    }

    // Compute mean and centered deviations z_i = x_i - mean
    let mut sum_x = NeumaierSum::new();
    sum_x.add_slice(&values);
    let mean = sum_x.total() / (n as f64);

    let mut z = vec![0.0_f64; n];
    let mut sum_z2 = NeumaierSum::new();
    let mut sum_z4 = NeumaierSum::new();
    for i in 0..n {
        let d = values[i] - mean;
        z[i] = d;
        let d2 = d * d;
        sum_z2.add(d2);
        sum_z4.add(d2 * d2);
    }
    let denom_z2 = sum_z2.total();
    if denom_z2 <= 1e-18 {
        return Err(EngineError::NumericalError(format!(
            "gene '{gene}' has zero expression variance across cells"
        )));
    }

    // Binary symmetric weights: each undirected edge (i, j) represents w_ij = 1 and w_ji = 1
    let mut degree = vec![0u64; n];
    let mut cross_sum = NeumaierSum::new();
    for &(i, j, _) in &edges {
        degree[i] += 1;
        degree[j] += 1;
        cross_sum.add(2.0 * z[i] * z[j]);
    }
    let total_directed_edges = edges.len() * 2;
    let s0 = total_directed_edges as f64;
    let n_f = n as f64;

    let morans_i = (n_f / s0) * (cross_sum.total() / denom_z2);
    let expected_i = -1.0 / (n_f - 1.0);

    // Cliff & Ord (1981) randomization variance for symmetric binary weights:
    // S1 = 0.5 * sum_{i,j} (w_ij + w_ji)^2 = 0.5 * (2*|E|) * 4 = 2 * S0
    // S2 = sum_i (2 * deg_i)^2 = 4 * sum_i deg_i^2
    let s1 = 2.0 * s0;
    let mut s2_acc = NeumaierSum::new();
    for &d in &degree {
        let df = (2 * d) as f64;
        s2_acc.add(df * df);
    }
    let s2 = s2_acc.total();
    let b2 = n_f * sum_z4.total() / (denom_z2 * denom_z2);

    let s0_sq = s0 * s0;
    let num1 = n_f * ((n_f * n_f - 3.0 * n_f + 3.0) * s1 - n_f * s2 + 3.0 * s0_sq);
    let num2 = b2 * ((n_f * n_f - n_f) * s1 - 2.0 * n_f * s2 + 6.0 * s0_sq);
    let var_denom = (n_f - 1.0) * (n_f - 2.0) * (n_f - 3.0) * s0_sq;
    let e_i2 = (num1 - num2) / var_denom;
    let variance_analytical = (e_i2 - expected_i * expected_i).max(0.0);
    let z_score_analytical = if variance_analytical > 1e-18 {
        (morans_i - expected_i) / det_sqrt(variance_analytical)
    } else {
        0.0
    };
    let p_value_analytical = two_sided_normal_p(z_score_analytical);

    // Optional Monte Carlo permutation inference
    let (z_score_perm, p_clustered, p_dispersed, p_two_sided_perm) = if n_permutations > 0 {
        let mut rng = deterministic_rng(seed);
        let mut perm_z = z.clone();
        let scale = n_f / (s0 * denom_z2);

        let mut perm_sum = NeumaierSum::new();
        let mut perm_sq = NeumaierSum::new();
        let mut count_ge = 0u64;
        let mut count_le = 0u64;
        let mut count_two = 0u64;
        let obs_dev = det_fabs(morans_i - expected_i);

        for _ in 0..n_permutations {
            deterministic_shuffle(&mut rng, &mut perm_z);
            let mut cs = NeumaierSum::new();
            for &(i, j, _) in &edges {
                cs.add(2.0 * perm_z[i] * perm_z[j]);
            }
            let i_perm = scale * cs.total();
            perm_sum.add(i_perm);
            perm_sq.add(i_perm * i_perm);
            if i_perm >= morans_i {
                count_ge += 1;
            }
            if i_perm <= morans_i {
                count_le += 1;
            }
            if det_fabs(i_perm - expected_i) >= obs_dev - 1e-15 {
                count_two += 1;
            }
        }
        let np = n_permutations as f64;
        let p_mean = perm_sum.total() / np;
        let p_var = if n_permutations > 1 {
            ((perm_sq.total() / np - p_mean * p_mean).max(0.0)) * (np / (np - 1.0))
        } else {
            0.0
        };
        let p_sd = det_sqrt(p_var);
        let z_p = if p_sd > 1e-12 {
            (morans_i - p_mean) / p_sd
        } else {
            0.0
        };
        let denom_p = (n_permutations + 1) as f64;
        (
            z_p,
            ((count_ge + 1) as f64) / denom_p,
            ((count_le + 1) as f64) / denom_p,
            ((count_two + 1) as f64) / denom_p,
        )
    } else {
        (
            z_score_analytical,
            0.5 * p_value_analytical,
            0.5 * p_value_analytical,
            p_value_analytical,
        )
    };

    Ok(MoransIResult {
        gene: gene.to_string(),
        n_cells: n,
        radius_um,
        total_directed_edges,
        morans_i,
        expected_i,
        variance_analytical,
        z_score_analytical,
        p_value_analytical,
        n_permutations,
        z_score_perm,
        p_value_clustered_perm: p_clustered,
        p_value_dispersed_perm: p_dispersed,
        p_value_two_sided_perm: p_two_sided_perm,
    })
}

/// Local hotspot classification from Getis-Ord $G_i^*$ (FDR-controlled).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HotspotClass {
    Hotspot,
    Coldspot,
    NotSignificant,
}

/// Per-cell Getis-Ord $G_i^*$ local hotspot statistic.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GiStarCellScore {
    pub cell_id: u32,
    pub expression: f64,
    pub neighbor_count: usize,
    pub gi_star_z: f64,
    pub p_value: f64,
    pub q_value_fdr: f64,
    pub classification: HotspotClass,
}

/// Complete Getis-Ord $G_i^*$ local hotspot detection report for a gene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GetisOrdGiStarResult {
    pub gene: String,
    pub radius_um: f64,
    pub n_cells: usize,
    pub mean_expression: f64,
    pub std_expression_pop: f64,
    pub hotspot_count: usize,
    pub coldspot_count: usize,
    pub cells: Vec<GiStarCellScore>,
}

/// Compute local Getis-Ord $G_i^*$ z-scores (Ord & Getis 1995, self-inclusive binary weights
/// `w_ii = 1` and `w_ij = 1` for `d_ij <= radius_um`) with Benjamini-Hochberg FDR across all cells.
pub fn getis_ord_gi_star(
    cells: &[SpatialCell],
    gene: &str,
    radius_um: f64,
) -> EngineResult<GetisOrdGiStarResult> {
    let points = validate_spatial_cells(cells, radius_um)?;
    let n = cells.len();

    let values: Vec<f64> = cells
        .iter()
        .map(|c| c.expression.get(gene).copied().unwrap_or(0.0))
        .collect();
    for (idx, &v) in values.iter().enumerate() {
        if !v.is_finite() {
            return Err(EngineError::InvalidInput(format!(
                "cell index {idx} has non-finite expression for gene '{gene}'"
            )));
        }
    }

    let n_f = n as f64;
    let mut sum_x = NeumaierSum::new();
    let mut sum_x2 = NeumaierSum::new();
    for &x in &values {
        sum_x.add(x);
        sum_x2.add(x * x);
    }
    let mean_x = sum_x.total() / n_f;
    let pop_var = (sum_x2.total() / n_f - mean_x * mean_x).max(0.0);
    let s_pop = det_sqrt(pop_var);
    if s_pop <= 1e-18 {
        return Err(EngineError::NumericalError(format!(
            "gene '{gene}' has zero expression variance across cells"
        )));
    }

    let edges = build_undirected_radius_edges(&points, radius_um);
    let mut local_sum: Vec<NeumaierSum> = values
        .iter()
        .map(|&v| {
            let mut acc = NeumaierSum::new();
            acc.add(v); // self-inclusive w_ii = 1
            acc
        })
        .collect();
    let mut neighbor_count = vec![0usize; n];

    for &(i, j, _) in &edges {
        local_sum[i].add(values[j]);
        local_sum[j].add(values[i]);
        neighbor_count[i] += 1;
        neighbor_count[j] += 1;
    }

    let mut z_scores = vec![0.0_f64; n];
    let mut p_values = vec![1.0_f64; n];

    for i in 0..n {
        let w_i = (neighbor_count[i] + 1) as f64; // W_i = W_{i,2} for binary weights
        let denom_inner = (n_f * w_i - w_i * w_i) / (n_f - 1.0);
        let z = if denom_inner > 1e-18 {
            (local_sum[i].total() - mean_x * w_i) / (s_pop * det_sqrt(denom_inner))
        } else {
            0.0
        };
        z_scores[i] = z;
        p_values[i] = two_sided_normal_p(z);
    }

    let q_values = benjamini_hochberg_fdr(&p_values);

    let mut hotspot_count = 0usize;
    let mut coldspot_count = 0usize;
    let mut cell_scores = Vec::with_capacity(n);

    for i in 0..n {
        let z = z_scores[i];
        let q = q_values[i];
        let cls = if q < 0.05 {
            if z > 0.0 {
                hotspot_count += 1;
                HotspotClass::Hotspot
            } else if z < 0.0 {
                coldspot_count += 1;
                HotspotClass::Coldspot
            } else {
                HotspotClass::NotSignificant
            }
        } else {
            HotspotClass::NotSignificant
        };
        cell_scores.push(GiStarCellScore {
            cell_id: cells[i].cell_id,
            expression: values[i],
            neighbor_count: neighbor_count[i],
            gi_star_z: z,
            p_value: p_values[i],
            q_value_fdr: q,
            classification: cls,
        });
    }

    Ok(GetisOrdGiStarResult {
        gene: gene.to_string(),
        radius_um,
        n_cells: n,
        mean_expression: mean_x,
        std_expression_pop: s_pop,
        hotspot_count,
        coldspot_count,
        cells: cell_scores,
    })
}

// ===========================================================================
// 4. Deterministic Spatial Niche Identification (Local Neighborhood Composition)
// ===========================================================================

/// Spatial niche clustering output across a tissue section.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpatialNicheResult {
    pub k_niches: usize,
    pub radius_um: f64,
    pub cell_types: Vec<String>,
    /// Assigned canonical niche label (`"niche_0"`, `"niche_1"`, ...) per input cell.
    pub cell_niche_labels: Vec<String>,
    /// Mean local neighborhood cell-type composition per niche.
    pub niche_profiles: BTreeMap<String, BTreeMap<String, f64>>,
    /// Cell counts per niche.
    pub niche_counts: BTreeMap<String, usize>,
    /// Cell fractions per niche.
    pub niche_fractions: BTreeMap<String, f64>,
    pub inertia: f64,
    pub iterations_run: usize,
}

/// Partition cells into `k_niches` spatial microenvironments (niches) by clustering each cell's
/// local neighborhood cell-type composition vector within `radius_um` via deterministic k-means++
/// (`ChaCha8Rng`) + Lloyd refinement.
pub fn identify_spatial_niches(
    cells: &[SpatialCell],
    radius_um: f64,
    k_niches: usize,
    max_iterations: usize,
    seed: u64,
) -> EngineResult<SpatialNicheResult> {
    let points = validate_spatial_cells(cells, radius_um)?;
    let n = cells.len();
    if k_niches == 0 || k_niches > n {
        return Err(EngineError::InvalidInput(format!(
            "k_niches ({k_niches}) must be in 1..={n}"
        )));
    }
    if max_iterations == 0 {
        return Err(EngineError::InvalidInput(
            "max_iterations must be >= 1".into(),
        ));
    }

    let mut type_set: BTreeSet<String> = BTreeSet::new();
    for c in cells {
        type_set.insert(c.cell_type.clone());
    }
    let cell_types: Vec<String> = type_set.into_iter().collect();
    let t_count = cell_types.len();
    let mut type_to_idx: BTreeMap<String, usize> = BTreeMap::new();
    for (idx, name) in cell_types.iter().enumerate() {
        type_to_idx.insert(name.clone(), idx);
    }

    let labels: Vec<usize> = cells.iter().map(|c| type_to_idx[&c.cell_type]).collect();
    let edges = build_undirected_radius_edges(&points, radius_um);

    // Local self-inclusive cell-type proportion vector per cell
    let mut features = vec![vec![0.0_f64; t_count]; n];
    let mut totals = vec![1usize; n];
    for i in 0..n {
        features[i][labels[i]] += 1.0;
    }
    for &(i, j, _) in &edges {
        features[i][labels[j]] += 1.0;
        features[j][labels[i]] += 1.0;
        totals[i] += 1;
        totals[j] += 1;
    }
    for i in 0..n {
        let inv = 1.0 / (totals[i] as f64);
        for v in &mut features[i] {
            *v *= inv;
        }
    }

    #[inline]
    fn sq_dist(a: &[f64], b: &[f64]) -> f64 {
        let mut s = NeumaierSum::new();
        for (&x, &y) in a.iter().zip(b.iter()) {
            let d = x - y;
            s.add(d * d);
        }
        s.total()
    }

    // Deterministic k-means++ seeding via ChaCha8Rng
    let mut rng = deterministic_rng(seed);
    let mut centroids: Vec<Vec<f64>> = Vec::with_capacity(k_niches);
    let first = (crate::math::next_u64_below(&mut rng, n as u64)) as usize;
    centroids.push(features[first].clone());

    let mut min_d2 = vec![f64::INFINITY; n];
    for _ in 1..k_niches {
        let last = centroids.last().unwrap();
        let mut d2_sum = NeumaierSum::new();
        for i in 0..n {
            let d2 = sq_dist(&features[i], last);
            if d2 < min_d2[i] {
                min_d2[i] = d2;
            }
            d2_sum.add(min_d2[i]);
        }
        let total = d2_sum.total();
        let chosen = if total <= 1e-18 {
            // Fall back to deterministic scan if remaining points are identical
            let mut pick = 0usize;
            for (i, &d2) in min_d2.iter().enumerate().take(n) {
                if d2 > 0.0 {
                    pick = i;
                    break;
                }
            }
            pick
        } else {
            let target = next_f64_unit(&mut rng) * total;
            let mut acc = NeumaierSum::new();
            let mut pick = n - 1;
            for (i, &d2) in min_d2.iter().enumerate().take(n) {
                acc.add(d2);
                if acc.total() >= target {
                    pick = i;
                    break;
                }
            }
            pick
        };
        centroids.push(features[chosen].clone());
    }

    // Lloyd iterations
    let mut assign = vec![0usize; n];
    let mut iterations_run = 0usize;
    let mut inertia = 0.0_f64;

    for iter in 0..max_iterations {
        iterations_run = iter + 1;
        let mut changed = false;
        let mut cur_inertia = NeumaierSum::new();

        for i in 0..n {
            let mut best_k = 0usize;
            let mut best_d2 = f64::INFINITY;
            for (k, c) in centroids.iter().enumerate() {
                let d2 = sq_dist(&features[i], c);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_k = k;
                }
            }
            if assign[i] != best_k {
                assign[i] = best_k;
                changed = true;
            }
            cur_inertia.add(best_d2);
        }
        inertia = cur_inertia.total();

        let mut sums = vec![vec![NeumaierSum::new(); t_count]; k_niches];
        let mut counts = vec![0usize; k_niches];
        for i in 0..n {
            let k = assign[i];
            counts[k] += 1;
            for t in 0..t_count {
                sums[k][t].add(features[i][t]);
            }
        }
        for k in 0..k_niches {
            if counts[k] > 0 {
                let inv = 1.0 / (counts[k] as f64);
                for t in 0..t_count {
                    centroids[k][t] = sums[k][t].total() * inv;
                }
            }
        }

        if !changed {
            break;
        }
    }

    // Canonicalize cluster ordering lexicographically by centroid profile so labels are invariant
    let mut order: Vec<usize> = (0..k_niches).collect();
    order.sort_by(|&a, &b| {
        for t in 0..t_count {
            let cmp = centroids[b][t].total_cmp(&centroids[a][t]);
            if cmp != std::cmp::Ordering::Equal {
                return cmp;
            }
        }
        a.cmp(&b)
    });
    let mut remap = vec![0usize; k_niches];
    for (new_k, &old_k) in order.iter().enumerate() {
        remap[old_k] = new_k;
    }

    let mut cell_niche_labels = Vec::with_capacity(n);
    let mut niche_counts_raw = vec![0usize; k_niches];
    for &old_k in &assign {
        let nk = remap[old_k];
        niche_counts_raw[nk] += 1;
        cell_niche_labels.push(format!("niche_{nk}"));
    }

    let mut niche_profiles = BTreeMap::new();
    let mut niche_counts = BTreeMap::new();
    let mut niche_fractions = BTreeMap::new();
    for (new_k, &old_k) in order.iter().enumerate() {
        let key = format!("niche_{new_k}");
        let mut prof = BTreeMap::new();
        for (t, name) in cell_types.iter().enumerate() {
            prof.insert(name.clone(), centroids[old_k][t]);
        }
        niche_profiles.insert(key.clone(), prof);
        niche_counts.insert(key.clone(), niche_counts_raw[new_k]);
        niche_fractions.insert(key, (niche_counts_raw[new_k] as f64) / (n as f64));
    }

    Ok(SpatialNicheResult {
        k_niches,
        radius_um,
        cell_types,
        cell_niche_labels,
        niche_profiles,
        niche_counts,
        niche_fractions,
        inertia,
        iterations_run,
    })
}

// ===========================================================================
// 5. Ligand-Receptor Spatial Co-Expression
// ===========================================================================

/// Ligand-receptor gene pair specification.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LigandReceptorPair {
    pub ligand: String,
    pub receptor: String,
    #[serde(default)]
    pub pathway: Option<String>,
}

/// Spatial co-expression score and permutation inference for one ligand-receptor pair.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LigandReceptorScore {
    pub ligand: String,
    pub receptor: String,
    pub pathway: Option<String>,
    /// Mean directed neighbor product `mean_{(i->j)} (expr_L[i] * expr_R[j])`.
    pub observed_score: f64,
    pub expected_score: f64,
    pub perm_std: f64,
    pub fold_enrichment: f64,
    pub z_score: f64,
    /// Fraction of directed neighbor edges with both `expr_L[i] > 0` and `expr_R[j] > 0`.
    pub coexpressed_edge_fraction: f64,
    pub p_value_enriched: f64,
    pub p_value_two_sided: f64,
    pub q_value_enriched_fdr: f64,
    pub q_value_two_sided_fdr: f64,
}

/// Complete output of `ligand_receptor_spatial_coexpression`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LigandReceptorResult {
    pub radius_um: f64,
    pub total_directed_edges: usize,
    pub n_permutations: usize,
    pub seed: u64,
    pub scores: Vec<LigandReceptorScore>,
}

/// Compute exact spatial ligand-receptor co-expression scores and permutation p-values over the
/// tissue proximity graph (`radius_um`) using cell-location permutations (`ChaCha8Rng`),
/// with Benjamini-Hochberg FDR across all tested `lr_pairs`.
pub fn ligand_receptor_spatial_coexpression(
    cells: &[SpatialCell],
    lr_pairs: &[LigandReceptorPair],
    radius_um: f64,
    n_permutations: usize,
    seed: u64,
) -> EngineResult<LigandReceptorResult> {
    let points = validate_spatial_cells(cells, radius_um)?;
    if lr_pairs.is_empty() {
        return Err(EngineError::EmptyData("lr_pairs must not be empty".into()));
    }
    if n_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "n_permutations must be >= 1".into(),
        ));
    }

    let edges = build_undirected_radius_edges(&points, radius_um);
    if edges.is_empty() {
        return Err(EngineError::EmptyData(
            "no spatial neighbor edges found within radius_um".into(),
        ));
    }

    let n = cells.len();
    let total_directed = edges.len() * 2;
    let inv_directed = 1.0 / (total_directed as f64);

    // Pre-extract gene expression vectors per L-R pair
    let mut lig_vecs: Vec<Vec<f64>> = Vec::with_capacity(lr_pairs.len());
    let mut rec_vecs: Vec<Vec<f64>> = Vec::with_capacity(lr_pairs.len());
    for pair in lr_pairs {
        let mut lv = Vec::with_capacity(n);
        let mut rv = Vec::with_capacity(n);
        for (idx, c) in cells.iter().enumerate() {
            let l = c.expression.get(&pair.ligand).copied().unwrap_or(0.0);
            let r = c.expression.get(&pair.receptor).copied().unwrap_or(0.0);
            if !l.is_finite() || !r.is_finite() || l < 0.0 || r < 0.0 {
                return Err(EngineError::InvalidInput(format!(
                    "cell index {idx} has invalid expression for pair ({}, {})",
                    pair.ligand, pair.receptor
                )));
            }
            lv.push(l);
            rv.push(r);
        }
        lig_vecs.push(lv);
        rec_vecs.push(rv);
    }

    // Observed scores
    let m_pairs = lr_pairs.len();
    let mut obs_scores = vec![0.0_f64; m_pairs];
    let mut active_fracs = vec![0.0_f64; m_pairs];
    for p in 0..m_pairs {
        let lv = &lig_vecs[p];
        let rv = &rec_vecs[p];
        let mut sum = NeumaierSum::new();
        let mut active = 0usize;
        for &(i, j, _) in &edges {
            let prod_ij = lv[i] * rv[j];
            let prod_ji = lv[j] * rv[i];
            sum.add(prod_ij);
            sum.add(prod_ji);
            if lv[i] > 0.0 && rv[j] > 0.0 {
                active += 1;
            }
            if lv[j] > 0.0 && rv[i] > 0.0 {
                active += 1;
            }
        }
        obs_scores[p] = sum.total() * inv_directed;
        active_fracs[p] = (active as f64) * inv_directed;
    }

    // Permutation null: shuffle cell identities across fixed tissue graph nodes
    let mut perm_sum = vec![NeumaierSum::new(); m_pairs];
    let mut perm_sq = vec![NeumaierSum::new(); m_pairs];
    let mut exceed_high = vec![0u64; m_pairs];
    let mut exceed_low = vec![0u64; m_pairs];

    let mut rng = deterministic_rng(seed);
    let mut perm_idx: Vec<usize> = (0..n).collect();

    for _ in 0..n_permutations {
        deterministic_shuffle(&mut rng, &mut perm_idx);
        for p in 0..m_pairs {
            let lv = &lig_vecs[p];
            let rv = &rec_vecs[p];
            let mut sum = NeumaierSum::new();
            for &(i, j, _) in &edges {
                let pi = perm_idx[i];
                let pj = perm_idx[j];
                sum.add(lv[pi] * rv[pj]);
                sum.add(lv[pj] * rv[pi]);
            }
            let s = sum.total() * inv_directed;
            perm_sum[p].add(s);
            perm_sq[p].add(s * s);
            if s >= obs_scores[p] - 1e-15 {
                exceed_high[p] += 1;
            }
            if s <= obs_scores[p] + 1e-15 {
                exceed_low[p] += 1;
            }
        }
    }

    let np = n_permutations as f64;
    let denom_p = (n_permutations + 1) as f64;

    let mut p_enr_vec = vec![1.0_f64; m_pairs];
    let mut p_two_vec = vec![1.0_f64; m_pairs];
    let mut expected_vec = vec![0.0_f64; m_pairs];
    let mut std_vec = vec![0.0_f64; m_pairs];
    let mut z_vec = vec![0.0_f64; m_pairs];
    let mut fold_vec = vec![1.0_f64; m_pairs];

    for p in 0..m_pairs {
        let mean = perm_sum[p].total() / np;
        let var = if n_permutations > 1 {
            ((perm_sq[p].total() / np - mean * mean).max(0.0)) * (np / (np - 1.0))
        } else {
            0.0
        };
        let sd = det_sqrt(var);
        let obs = obs_scores[p];
        let z = if sd > 1e-12 {
            (obs - mean) / sd
        } else if det_fabs(obs - mean) <= 1e-12 {
            0.0
        } else if obs > mean {
            10.0
        } else {
            -10.0
        };
        let fold = if mean > 1e-12 {
            obs / mean
        } else if obs > 1e-12 {
            f64::INFINITY
        } else {
            1.0
        };
        let p_enr = ((exceed_high[p] + 1) as f64) / denom_p;
        let p_dep = ((exceed_low[p] + 1) as f64) / denom_p;
        let p_two = (2.0 * p_enr.min(p_dep)).min(1.0);

        expected_vec[p] = mean;
        std_vec[p] = sd;
        z_vec[p] = z;
        fold_vec[p] = fold;
        p_enr_vec[p] = p_enr;
        p_two_vec[p] = p_two;
    }

    let q_enr_vec = benjamini_hochberg_fdr(&p_enr_vec);
    let q_two_vec = benjamini_hochberg_fdr(&p_two_vec);

    let mut scores = Vec::with_capacity(m_pairs);
    for p in 0..m_pairs {
        scores.push(LigandReceptorScore {
            ligand: lr_pairs[p].ligand.clone(),
            receptor: lr_pairs[p].receptor.clone(),
            pathway: lr_pairs[p].pathway.clone(),
            observed_score: obs_scores[p],
            expected_score: expected_vec[p],
            perm_std: std_vec[p],
            fold_enrichment: fold_vec[p],
            z_score: z_vec[p],
            coexpressed_edge_fraction: active_fracs[p],
            p_value_enriched: p_enr_vec[p],
            p_value_two_sided: p_two_vec[p],
            q_value_enriched_fdr: q_enr_vec[p],
            q_value_two_sided_fdr: q_two_vec[p],
        });
    }

    Ok(LigandReceptorResult {
        radius_um,
        total_directed_edges: total_directed,
        n_permutations,
        seed,
        scores,
    })
}

// ===========================================================================
// 6. Biological-Replicate-Level Cohort Spatial Niche Shift Statistics
// ===========================================================================

/// Biological-replicate sample niche composition (unit of replication = donor/sample, never cell).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortNicheSample {
    pub sample_id: String,
    /// Map from spatial niche ID/name to cell count in this biological replicate.
    pub niche_counts: BTreeMap<String, usize>,
}

impl CohortNicheSample {
    /// Construct a `CohortNicheSample` directly from per-cell niche labels in one sample.
    pub fn from_niche_labels(sample_id: impl Into<String>, labels: &[String]) -> Self {
        let mut niche_counts = BTreeMap::new();
        for lbl in labels {
            *niche_counts.entry(lbl.clone()).or_insert(0) += 1;
        }
        Self {
            sample_id: sample_id.into(),
            niche_counts,
        }
    }
}

/// Differential spatial niche shift statistics for one niche across biological replicates.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortNicheShiftEntry {
    pub niche_id: String,
    pub control_mean_fraction: f64,
    pub control_sd_fraction: f64,
    pub treated_mean_fraction: f64,
    pub treated_sd_fraction: f64,
    /// `treated_mean_fraction - control_mean_fraction`.
    pub delta_fraction: f64,
    /// `(treated_mean_fraction + 1e-6) / (control_mean_fraction + 1e-6)`.
    pub fold_change: f64,
    pub log2_fold_change: f64,
    /// Small-sample bias-corrected Hedges' g across biological replicates.
    pub hedges_g: f64,
    /// Two-sided permutation p-value permuting biological replicate labels.
    pub p_value_perm: f64,
    /// Benjamini-Hochberg FDR adjusted across all niches in the cohort.
    pub q_value_fdr: f64,
}

/// Cohort-level differential spatial niche analysis report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CohortNicheShiftResult {
    pub n_control_replicates: usize,
    pub n_treated_replicates: usize,
    pub is_exact_permutation: bool,
    pub permutations_evaluated: usize,
    pub seed: u64,
    pub niches: Vec<CohortNicheShiftEntry>,
}

/// Compute exact binomial coefficient `C(n, k)` saturated at `u64::MAX`.
fn binom_u64_sat(n: usize, k: usize) -> u64 {
    if k > n {
        return 0;
    }
    let k = k.min(n - k);
    let mut res: u128 = 1;
    for i in 1..=k {
        res = res.saturating_mul((n - k + i) as u128) / (i as u128);
        if res > u64::MAX as u128 {
            return u64::MAX;
        }
    }
    res as u64
}

/// Recursively enumerate all combinations of `k` indices from `start..n` and evaluate exact
/// two-sided difference-in-means permutation exceedance count.
fn exact_combo_exceedance(
    all_vals: &[f64],
    total_sum: f64,
    n_treated: usize,
    obs_abs_diff: f64,
) -> (u64, u64) {
    let n_total = all_vals.len();
    let n_control = n_total - n_treated;
    let inv_t = 1.0 / (n_treated as f64);
    let inv_c = 1.0 / (n_control as f64);

    #[allow(clippy::too_many_arguments)]
    fn rec(
        all_vals: &[f64],
        start: usize,
        remaining: usize,
        cur_sum: f64,
        total_sum: f64,
        inv_t: f64,
        inv_c: f64,
        obs_abs_diff: f64,
        exceed: &mut u64,
        total_eval: &mut u64,
    ) {
        if remaining == 0 {
            *total_eval += 1;
            let mean_t = cur_sum * inv_t;
            let mean_c = (total_sum - cur_sum) * inv_c;
            if det_fabs(mean_t - mean_c) >= obs_abs_diff - 1e-12 {
                *exceed += 1;
            }
            return;
        }
        let max_start = all_vals.len() - remaining;
        for idx in start..=max_start {
            rec(
                all_vals,
                idx + 1,
                remaining - 1,
                cur_sum + all_vals[idx],
                total_sum,
                inv_t,
                inv_c,
                obs_abs_diff,
                exceed,
                total_eval,
            );
        }
    }

    let mut exceed = 0u64;
    let mut total_eval = 0u64;
    rec(
        all_vals,
        0,
        n_treated,
        0.0,
        total_sum,
        inv_t,
        inv_c,
        obs_abs_diff,
        &mut exceed,
        &mut total_eval,
    );
    (exceed, total_eval)
}

/// Compare spatial niche composition between control and treated cohorts strictly at the
/// **biological replicate (sample/donor) level**.
///
/// Automatically uses exact enumeration over all `C(n_control + n_treated, n_treated)` replicate
/// label assignments when `<= 10,000` combinations exist, and falls back to deterministic
/// `ChaCha8Rng` Monte Carlo permutation testing (`10,000` permutations) for larger cohorts.
pub fn compare_cohort_spatial_niches(
    control_samples: &[CohortNicheSample],
    treated_samples: &[CohortNicheSample],
) -> EngineResult<CohortNicheShiftResult> {
    compare_cohort_spatial_niches_with_config(
        control_samples,
        treated_samples,
        10_000,
        0x5EED_C040_771C_E001,
    )
}

/// Configurable version of `compare_cohort_spatial_niches` allowing custom Monte Carlo
/// permutation count and `ChaCha8Rng` seed (exact enumeration is still used whenever
/// `C(n_control + n_treated, n_treated) <= max_permutations`).
pub fn compare_cohort_spatial_niches_with_config(
    control_samples: &[CohortNicheSample],
    treated_samples: &[CohortNicheSample],
    max_permutations: usize,
    seed: u64,
) -> EngineResult<CohortNicheShiftResult> {
    if control_samples.len() < 2 || treated_samples.len() < 2 {
        return Err(EngineError::InvalidInput(
            "cohort niche comparison requires >= 2 biological replicates per group".into(),
        ));
    }
    if max_permutations == 0 {
        return Err(EngineError::InvalidInput(
            "max_permutations must be >= 1".into(),
        ));
    }

    let mut niche_set: BTreeSet<String> = BTreeSet::new();
    let mut ctrl_totals = Vec::with_capacity(control_samples.len());
    for s in control_samples {
        let tot: usize = s.niche_counts.values().copied().sum();
        if tot == 0 {
            return Err(EngineError::EmptyData(format!(
                "control replicate '{}' has zero cells",
                s.sample_id
            )));
        }
        ctrl_totals.push(tot);
        for k in s.niche_counts.keys() {
            niche_set.insert(k.clone());
        }
    }

    let mut trt_totals = Vec::with_capacity(treated_samples.len());
    for s in treated_samples {
        let tot: usize = s.niche_counts.values().copied().sum();
        if tot == 0 {
            return Err(EngineError::EmptyData(format!(
                "treated replicate '{}' has zero cells",
                s.sample_id
            )));
        }
        trt_totals.push(tot);
        for k in s.niche_counts.keys() {
            niche_set.insert(k.clone());
        }
    }

    if niche_set.is_empty() {
        return Err(EngineError::EmptyData(
            "no niches found across cohort samples".into(),
        ));
    }

    let niche_ids: Vec<String> = niche_set.into_iter().collect();
    let n_ctrl = control_samples.len();
    let n_trt = treated_samples.len();
    let n_total = n_ctrl + n_trt;
    let total_combos = binom_u64_sat(n_total, n_trt);
    let use_exact = total_combos <= (max_permutations as u64);

    let mut raw_p = Vec::with_capacity(niche_ids.len());
    let mut entries = Vec::with_capacity(niche_ids.len());
    let mut perms_evaluated = if use_exact {
        total_combos as usize
    } else {
        max_permutations
    };

    let mut rng = deterministic_rng(seed);
    let eps = 1e-6_f64;

    for niche_id in &niche_ids {
        let ctrl_fracs: Vec<f64> = control_samples
            .iter()
            .zip(ctrl_totals.iter())
            .map(|(s, &tot)| (*s.niche_counts.get(niche_id).unwrap_or(&0) as f64) / (tot as f64))
            .collect();
        let trt_fracs: Vec<f64> = treated_samples
            .iter()
            .zip(trt_totals.iter())
            .map(|(s, &tot)| (*s.niche_counts.get(niche_id).unwrap_or(&0) as f64) / (tot as f64))
            .collect();

        let (c_mean, c_sd) = mean_std_f64(&ctrl_fracs).unwrap_or((0.0, 0.0));
        let (t_mean, t_sd) = mean_std_f64(&trt_fracs).unwrap_or((0.0, 0.0));
        let delta = t_mean - c_mean;
        let fold_change = (t_mean + eps) / (c_mean + eps);
        let log2_fc = det_log2(fold_change);

        // Hedges' g across biological replicates
        let df = (n_ctrl + n_trt - 2) as f64;
        let pooled_var = (((n_ctrl - 1) as f64) * c_sd * c_sd + ((n_trt - 1) as f64) * t_sd * t_sd)
            / df.max(1.0);
        let pooled_sd = det_sqrt(pooled_var.max(0.0));
        let j_corr = if df > 1.0 {
            1.0 - 3.0 / (4.0 * df - 1.0)
        } else {
            1.0
        };
        let hedges_g = if pooled_sd > 1e-12 {
            j_corr * (delta / pooled_sd)
        } else {
            0.0
        };

        let mut pooled_vals = Vec::with_capacity(n_total);
        pooled_vals.extend_from_slice(&ctrl_fracs);
        pooled_vals.extend_from_slice(&trt_fracs);
        let mut tot_sum = NeumaierSum::new();
        tot_sum.add_slice(&pooled_vals);
        let total_val_sum = tot_sum.total();

        let obs_abs = det_fabs(delta);
        let p_val = if use_exact {
            let (exceed, total_eval) =
                exact_combo_exceedance(&pooled_vals, total_val_sum, n_trt, obs_abs);
            perms_evaluated = total_eval as usize;
            (exceed as f64) / (total_eval.max(1) as f64)
        } else {
            let mut perm_vals = pooled_vals.clone();
            let mut exceed = 0u64;
            let inv_t = 1.0 / (n_trt as f64);
            let inv_c = 1.0 / (n_ctrl as f64);
            for _ in 0..max_permutations {
                deterministic_shuffle(&mut rng, &mut perm_vals);
                let mut t_sum = NeumaierSum::new();
                t_sum.add_slice(&perm_vals[..n_trt]);
                let ts = t_sum.total();
                let diff = ts * inv_t - (total_val_sum - ts) * inv_c;
                if det_fabs(diff) >= obs_abs - 1e-12 {
                    exceed += 1;
                }
            }
            ((exceed + 1) as f64) / ((max_permutations + 1) as f64)
        };

        raw_p.push(p_val);
        entries.push(CohortNicheShiftEntry {
            niche_id: niche_id.clone(),
            control_mean_fraction: c_mean,
            control_sd_fraction: c_sd,
            treated_mean_fraction: t_mean,
            treated_sd_fraction: t_sd,
            delta_fraction: delta,
            fold_change,
            log2_fold_change: log2_fc,
            hedges_g,
            p_value_perm: p_val,
            q_value_fdr: p_val,
        });
    }

    let q_vals = benjamini_hochberg_fdr(&raw_p);
    for (entry, q) in entries.iter_mut().zip(q_vals) {
        entry.q_value_fdr = q;
    }

    Ok(CohortNicheShiftResult {
        n_control_replicates: n_ctrl,
        n_treated_replicates: n_trt,
        is_exact_permutation: use_exact,
        permutations_evaluated: perms_evaluated,
        seed,
        niches: entries,
    })
}

// ===========================================================================
// Comprehensive Unit Tests
// ===========================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::{det_cos, det_sin, next_u64_below, TAU};

    /// Test Baysor-style joint morphology + transcript EM/MRF reassignment on adjacent
    /// epithelial vs T-cell clusters with heavy boundary spillover and extracellular transcripts.
    /// Must rescue misassigned spillover transcripts with >= 95% accuracy and be 0-bit deterministic.
    #[test]
    fn test_baysor_reassignment_rescues_epithelial_tcell_spillover() {
        // 4 epithelial cells (left column, x = 20 um) and 4 T-cells (right column, x = 31 um)
        // touching along the x = 25.5 um interface (cell radius = 6.0 um -> overlapping cytoplasm!).
        let mut cells = Vec::new();
        for row in 0..4 {
            let y = 20.0 + (row as f64) * 14.0;
            // Epithelial cell IDs: 1..=4
            cells.push(CellMorphologyPrior {
                cell_id: (row + 1) as u32,
                centroid_x_um: 20.0,
                centroid_y_um: y,
                radius_um: 6.0,
            });
            // T-cell IDs: 101..=104
            cells.push(CellMorphologyPrior {
                cell_id: (101 + row) as u32,
                centroid_x_um: 31.0,
                centroid_y_um: y,
                radius_um: 6.0,
            });
        }

        // Genes 0..10 = epithelial markers (KRT8, EPCAM, CDH1, ...),
        // Genes 10..20 = T-cell markers (CD3D, CD3E, CD8A, PTPRC, ...).
        let mut rng = deterministic_rng(20270101);
        let mut transcripts = Vec::new();
        let mut ground_truth: Vec<u32> = Vec::new();
        let mut spillover_indices: Vec<usize> = Vec::new();

        for row in 0..4 {
            let epi_id = (row + 1) as u32;
            let tcell_id = (101 + row) as u32;
            let cy = 20.0 + (row as f64) * 14.0;

            // Core epithelial transcripts (60 per cell, high nuclear/cytoplasmic prior)
            for _ in 0..60 {
                let r = det_sqrt(next_f64_unit(&mut rng)) * 4.5;
                let ang = next_f64_unit(&mut rng) * TAU;
                let gene = next_u64_below(&mut rng, 10) as u32;
                transcripts.push(TranscriptObservation {
                    x_um: 20.0 + r * det_cos(ang),
                    y_um: cy + r * det_sin(ang),
                    gene_id: gene,
                    prior_cell_id: Some(epi_id),
                    prior_confidence: 0.90,
                });
                ground_truth.push(epi_id);
            }

            // Core T-cell transcripts (60 per cell, high prior)
            for _ in 0..60 {
                let r = det_sqrt(next_f64_unit(&mut rng)) * 4.5;
                let ang = next_f64_unit(&mut rng) * TAU;
                let gene = (10 + next_u64_below(&mut rng, 10)) as u32;
                transcripts.push(TranscriptObservation {
                    x_um: 31.0 + r * det_cos(ang),
                    y_um: cy + r * det_sin(ang),
                    gene_id: gene,
                    prior_cell_id: Some(tcell_id),
                    prior_confidence: 0.90,
                });
                ground_truth.push(tcell_id);
            }

            // Misassigned epithelial spillover transcripts located near the T-cell boundary
            // mistakenly given prior_cell_id = Some(tcell_id) or None (extracellular)
            for k in 0..16 {
                let idx = transcripts.len();
                let x = 25.2 + next_f64_unit(&mut rng) * 2.0; // slightly on T-cell side of midpoint
                let y = cy + (next_f64_unit(&mut rng) - 0.5) * 4.0;
                let gene = next_u64_below(&mut rng, 10) as u32;
                let (prior_cell, prior_conf) = if k < 10 {
                    (Some(tcell_id), 0.45) // broken boundary misassignment
                } else {
                    (None, 0.0) // extracellular spillover
                };
                transcripts.push(TranscriptObservation {
                    x_um: x,
                    y_um: y,
                    gene_id: gene,
                    prior_cell_id: prior_cell,
                    prior_confidence: prior_conf,
                });
                ground_truth.push(epi_id);
                spillover_indices.push(idx);
            }

            // Misassigned T-cell spillover transcripts near epithelial boundary
            for k in 0..16 {
                let idx = transcripts.len();
                let x = 25.8 - next_f64_unit(&mut rng) * 2.0; // slightly on epithelial side
                let y = cy + (next_f64_unit(&mut rng) - 0.5) * 4.0;
                let gene = (10 + next_u64_below(&mut rng, 10)) as u32;
                let (prior_cell, prior_conf) = if k < 10 {
                    (Some(epi_id), 0.45) // broken boundary misassignment
                } else {
                    (None, 0.0) // extracellular spillover
                };
                transcripts.push(TranscriptObservation {
                    x_um: x,
                    y_um: y,
                    gene_id: gene,
                    prior_cell_id: prior_cell,
                    prior_confidence: prior_conf,
                });
                ground_truth.push(tcell_id);
                spillover_indices.push(idx);
            }
        }

        let params = BaysorReassignParams::default();
        let res1 = reassign_transcripts_baysor_style(&transcripts, &cells, &params).unwrap();
        let res2 = reassign_transcripts_baysor_style(&transcripts, &cells, &params).unwrap();

        // 0-bit determinism check
        assert_eq!(res1, res2);
        assert_eq!(res1.total_transcripts, transcripts.len());
        assert_eq!(res1.cell_ids.len(), 8);
        assert_eq!(res1.gene_ids.len(), 20);

        // Overall accuracy
        let mut total_correct = 0usize;
        for (i, a) in res1.assignments.iter().enumerate() {
            if a.assigned_cell_id == Some(ground_truth[i]) {
                total_correct += 1;
            }
        }
        let overall_acc = (total_correct as f64) / (transcripts.len() as f64);

        // Spillover rescue accuracy specifically (both misassigned and extracellular)
        let mut spillover_correct = 0usize;
        for &idx in &spillover_indices {
            if res1.assignments[idx].assigned_cell_id == Some(ground_truth[idx]) {
                spillover_correct += 1;
            }
        }
        let spillover_acc = (spillover_correct as f64) / (spillover_indices.len() as f64);

        assert!(
            overall_acc >= 0.98,
            "overall accuracy expected >= 0.98, got {overall_acc:.4}"
        );
        assert!(
            spillover_acc >= 0.95,
            "spillover rescue accuracy expected >= 0.95, got {spillover_acc:.4} ({spillover_correct}/{})",
            spillover_indices.len()
        );
        assert!(res1.rescued_extracellular_count >= 44);
        assert!(res1.rescued_misassigned_count >= 75);
        assert!(res1.rescued_transcript_fraction > 0.15);
        assert!(res1.extracellular_rescue_fraction >= 0.95);

        // Count matrix sum must equal assigned_count
        let matrix_sum: usize = res1
            .count_matrix
            .iter()
            .flat_map(|row| row.iter())
            .map(|&v| v as usize)
            .sum();
        assert_eq!(matrix_sum, res1.assigned_count);
    }

    /// Test neighborhood contact enrichment recovers strong attraction for homotypic clusters
    /// and strong avoidance between spatially segregated compartments.
    #[test]
    fn test_neighborhood_contact_enrichment_attraction_and_avoidance() {
        let mut cells = Vec::new();
        let mut cid = 1u32;
        // 6x10 regular grid (spacing 10 um): left 5 cols = Tumor, right 5 cols = Stroma
        for r in 0..6 {
            for c in 0..10 {
                let ctype = if c < 5 { "Tumor" } else { "Stroma" };
                cells.push(SpatialCell {
                    cell_id: cid,
                    x_um: (c as f64) * 10.0,
                    y_um: (r as f64) * 10.0,
                    cell_type: ctype.to_string(),
                    expression: BTreeMap::new(),
                    niche_id: None,
                });
                cid += 1;
            }
        }

        let res = neighborhood_contact_enrichment(&cells, 12.0, 500, 42).unwrap();
        let res_repeat = neighborhood_contact_enrichment(&cells, 12.0, 500, 42).unwrap();
        assert_eq!(res, res_repeat);

        // cell_types sorted: ["Stroma", "Tumor"]
        assert_eq!(res.cell_types, vec!["Stroma", "Tumor"]);
        // Stroma-Stroma (0, 0) and Tumor-Tumor (1, 1) must be strongly attracted (z > 3, q < 0.01)
        assert!(
            res.z_score_matrix[0][0] > 3.0,
            "expected Stroma-Stroma z > 3, got {}",
            res.z_score_matrix[0][0]
        );
        assert!(res.q_value_matrix[0][0] < 0.01);
        assert!(res.z_score_matrix[1][1] > 3.0);
        assert!(res.q_value_matrix[1][1] < 0.01);

        // Stroma-Tumor (0, 1) must be strongly avoided (z < -4, q < 0.01)
        assert!(
            res.z_score_matrix[0][1] < -4.0,
            "expected Stroma-Tumor avoidance z < -4, got {}",
            res.z_score_matrix[0][1]
        );
        assert!(res.q_value_matrix[0][1] < 0.01);

        let cross = res
            .pairs
            .iter()
            .find(|p| p.cell_type_a == "Stroma" && p.cell_type_b == "Tumor")
            .unwrap();
        assert_eq!(cross.classification, ContactInteractionClass::Avoided);
        assert_eq!(cross.observed_contacts, 6); // 6 horizontal edges across column 4 <-> 5
    }

    /// Test Moran's I (clustered vs checkerboard dispersed) and Getis-Ord Gi* hotspot recovery.
    #[test]
    fn test_morans_i_and_getis_ord_gi_star_hotspots() {
        let mut cells = Vec::new();
        let mut cid = 1u32;
        // 8x8 tissue grid (spacing 10 um)
        for r in 0..8 {
            for c in 0..8 {
                let mut expr = BTreeMap::new();
                // Hotspot gene: high in top-left 3x3 quadrant, low elsewhere
                let hotspot_val = if r < 3 && c < 3 { 10.0 } else { 1.0 };
                // Checkerboard dispersed gene: alternating 10 / 0 -> strongly negative Moran's I
                let checker_val = if (r + c) % 2 == 0 { 10.0 } else { 0.0 };
                expr.insert("CXCL9".to_string(), hotspot_val);
                expr.insert("CHECKER".to_string(), checker_val);

                cells.push(SpatialCell {
                    cell_id: cid,
                    x_um: (c as f64) * 10.0,
                    y_um: (r as f64) * 10.0,
                    cell_type: if r < 3 && c < 3 { "Hot" } else { "Cold" }.to_string(),
                    expression: expr,
                    niche_id: None,
                });
                cid += 1;
            }
        }

        // Positive autocorrelation on hotspot gene
        let mi_hot = spatial_autocorrelation_morans_i(&cells, "CXCL9", 11.0, 500, 99).unwrap();
        assert!(
            mi_hot.morans_i > 0.55,
            "expected positive Moran's I > 0.55, got {}",
            mi_hot.morans_i
        );
        assert!(mi_hot.z_score_analytical > 5.0);
        assert!(mi_hot.p_value_analytical < 1e-6);
        assert!(mi_hot.p_value_clustered_perm < 0.01);

        // Negative autocorrelation on checkerboard gene (exact theoretical I = -1.0 on 4-neighbor grid!)
        let mi_disp = spatial_autocorrelation_morans_i(&cells, "CHECKER", 11.0, 300, 99).unwrap();
        assert!(
            (mi_disp.morans_i + 1.0).abs() < 1e-12,
            "checkerboard 4-neighbor Moran's I must equal -1.0 exactly, got {}",
            mi_disp.morans_i
        );
        assert!(mi_disp.z_score_analytical < -8.0);
        assert!(mi_disp.p_value_dispersed_perm < 0.01);

        // Getis-Ord Gi* detects the exact top-left 3x3 hotspot core
        let gi = getis_ord_gi_star(&cells, "CXCL9", 15.0).unwrap();
        assert!(gi.hotspot_count >= 9);
        // Corner cell (0, 0) has cell_id = 1 and all neighbors inside the 3x3 hotspot
        let corner = &gi.cells[0];
        assert!(
            corner.gi_star_z > 3.5,
            "expected corner Gi* z > 3.5, got {}",
            corner.gi_star_z
        );
        assert_eq!(corner.classification, HotspotClass::Hotspot);
        // Far opposite corner (7, 7) must not be a hotspot
        let far = &gi.cells[63];
        assert!(far.gi_star_z < 0.0);
        assert_ne!(far.classification, HotspotClass::Hotspot);
    }

    /// Test ligand-receptor spatial co-expression detects paracrine signaling pairs
    /// and rejects spatially separated non-interacting pairs.
    #[test]
    fn test_ligand_receptor_spatial_coexpression_recovery() {
        let mut cells = Vec::new();
        let mut cid = 1u32;
        // 8x8 grid (spacing 10 um):
        // - True paracrine pair (PDL1 <-> PDCD1): alternating columns 0..4 express PDL1 and PDCD1
        //   on immediate adjacent cells so every edge in the niche co-expresses L on one side and R on the other!
        // - Non-interacting pair (LIG_FAR <-> REC_FAR): LIG_FAR only in row 0, REC_FAR only in row 7 -> 0 contacts!
        for r in 0..8 {
            for c in 0..8 {
                let mut expr = BTreeMap::new();
                let (pdl1, pdcd1) = if r < 4 {
                    if (r + c) % 2 == 0 {
                        (8.0, 0.0)
                    } else {
                        (0.0, 8.0)
                    }
                } else {
                    (0.0, 0.0)
                };
                let lig_far = if r == 0 { 8.0 } else { 0.0 };
                let rec_far = if r == 7 { 8.0 } else { 0.0 };

                expr.insert("PDL1".to_string(), pdl1);
                expr.insert("PDCD1".to_string(), pdcd1);
                expr.insert("LIG_FAR".to_string(), lig_far);
                expr.insert("REC_FAR".to_string(), rec_far);

                cells.push(SpatialCell {
                    cell_id: cid,
                    x_um: (c as f64) * 10.0,
                    y_um: (r as f64) * 10.0,
                    cell_type: "Cell".to_string(),
                    expression: expr,
                    niche_id: None,
                });
                cid += 1;
            }
        }

        let pairs = vec![
            LigandReceptorPair {
                ligand: "PDL1".to_string(),
                receptor: "PDCD1".to_string(),
                pathway: Some("Checkpoint".to_string()),
            },
            LigandReceptorPair {
                ligand: "LIG_FAR".to_string(),
                receptor: "REC_FAR".to_string(),
                pathway: Some("Decoy".to_string()),
            },
        ];

        let res = ligand_receptor_spatial_coexpression(&cells, &pairs, 11.0, 500, 1234).unwrap();
        assert_eq!(res.scores.len(), 2);

        let checkpoint = &res.scores[0];
        assert!(
            checkpoint.z_score > 4.0,
            "paracrine PDL1-PDCD1 z expected > 4.0, got {}",
            checkpoint.z_score
        );
        assert!(checkpoint.fold_enrichment > 1.8);
        assert!(checkpoint.p_value_enriched < 0.01);
        assert!(checkpoint.q_value_enriched_fdr < 0.01);

        let decoy = &res.scores[1];
        assert_eq!(decoy.observed_score, 0.0);
        assert_eq!(decoy.coexpressed_edge_fraction, 0.0);
        assert!(decoy.z_score < -1.0);
        assert!(decoy.p_value_enriched > 0.5);
    }

    /// Test spatial niche clustering and biological-replicate-level cohort niche-shift stats.
    #[test]
    fn test_spatial_niches_and_cohort_niche_shift_exact_permutation() {
        // 1. Identify 2 spatial niches on a bimodal tissue section
        let mut tissue = Vec::new();
        let mut cid = 1u32;
        for r in 0..6 {
            for c in 0..8 {
                let ctype = if c < 4 { "Tumor" } else { "Immune" };
                tissue.push(SpatialCell {
                    cell_id: cid,
                    x_um: (c as f64) * 10.0,
                    y_um: (r as f64) * 10.0,
                    cell_type: ctype.to_string(),
                    expression: BTreeMap::new(),
                    niche_id: None,
                });
                cid += 1;
            }
        }
        let niches = identify_spatial_niches(&tissue, 15.0, 2, 50, 7).unwrap();
        assert_eq!(niches.k_niches, 2);
        assert_eq!(niches.cell_niche_labels.len(), tissue.len());
        // Leftmost column cells must share a niche distinct from rightmost column cells
        assert_ne!(niches.cell_niche_labels[0], niches.cell_niche_labels[7]);
        assert_eq!(niches.cell_niche_labels[0], niches.cell_niche_labels[8]);

        // 2. Cohort comparison across 5 control vs 5 treated biological replicates (exact C(10,5) = 252)
        let make_sample = |id: &str, immune_core: usize, tumor_core: usize, stroma: usize| {
            let mut m = BTreeMap::new();
            m.insert("Immune_Infiltrated".to_string(), immune_core);
            m.insert("Tumor_Core".to_string(), tumor_core);
            m.insert("Stroma".to_string(), stroma);
            CohortNicheSample {
                sample_id: id.to_string(),
                niche_counts: m,
            }
        };

        let controls = vec![
            make_sample("ctrl_1", 100, 600, 300),
            make_sample("ctrl_2", 120, 580, 300),
            make_sample("ctrl_3", 90, 610, 300),
            make_sample("ctrl_4", 110, 590, 300),
            make_sample("ctrl_5", 105, 595, 300),
        ];
        let treated = vec![
            make_sample("trt_1", 400, 300, 300),
            make_sample("trt_2", 420, 280, 300),
            make_sample("trt_3", 390, 310, 300),
            make_sample("trt_4", 410, 290, 300),
            make_sample("trt_5", 405, 295, 300),
        ];

        let report = compare_cohort_spatial_niches(&controls, &treated).unwrap();
        assert!(report.is_exact_permutation);
        assert_eq!(report.permutations_evaluated, 252); // C(10, 5)
        assert_eq!(report.n_control_replicates, 5);
        assert_eq!(report.n_treated_replicates, 5);

        let immune = report
            .niches
            .iter()
            .find(|e| e.niche_id == "Immune_Infiltrated")
            .unwrap();
        // ~0.405 / 0.105 ≈ 3.86x fold change, exact 2-sided permutation p = 2/252 ≈ 0.0079365
        assert!(
            immune.fold_change > 3.5 && immune.fold_change < 4.2,
            "expected ~3.86x fold change, got {}",
            immune.fold_change
        );
        assert!((immune.p_value_perm - (2.0 / 252.0)).abs() < 1e-12);
        assert!(immune.q_value_fdr < 0.02);

        let stroma = report
            .niches
            .iter()
            .find(|e| e.niche_id == "Stroma")
            .unwrap();
        assert!((stroma.fold_change - 1.0).abs() < 1e-6);
        assert!((stroma.p_value_perm - 1.0).abs() < 1e-12);
    }
}
