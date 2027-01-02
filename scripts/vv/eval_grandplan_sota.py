#!/usr/bin/env python3
"""Expanded Zero-Leakage SOTA V&V and Competitor Benchmark Evaluation Harness (v0.4-v1.0).

Provides deterministic, zero-borrowed-numbers Python evaluators for Pixelogy's
Grand Plan (Track 10C) aligned with `scripts/vv/common.py`,
`scripts/vv/pillar1_phantoms.py`, and `docs/benchmarks/audited_benchmark_data.json`:

  1. `evaluate_instance_segmentation`: 2D & 3D exact Hungarian IoU matching
     computing AP@0.5, AP@0.75, mAP@[0.5:0.95], PQ (= SQ * RQ), F1@0.5,
     F1@0.75, AJI, Dice, count Pearson r, and untouched blank-well FP count,
     with mechanical zero-leakage train/eval split enforcement.
  2. `evaluate_ctc_tracking`: Exact Cell Tracking Challenge (Matula et al. 2015)
     AOGM-based DET and TRA metrics plus exact parent->2-daughters mitosis
     F1 (`MIT_F1`) within configurable +/-1 frame tolerance.
  3. `evaluate_fewshot_adaptation`: Strict 5-cell proofread support -> unseen
     FOV F1 delta (>= +15 pp gate) and adaptation latency (< 3.0 s gate) with
     hard FOV disjointness checks.
  4. `evaluate_spatial_and_tma`: Spatial transcript reassignment accuracy +
     exact Hubert-Arabie Adjusted Rand Index (ARI) and TMA de-array core grid
     precision, recall, centroid error, and missing-core sensitivity.
  5. `benchmark_throughput_and_rss`: Wall-clock latency distribution, bounded-RAM
     peak RSS (`ru_maxrss` / `/proc/self/status` / `/usr/bin/time -v`), and
     0-bit SHA-256 determinism verification across repeated invocations.

Usage:
  python3 scripts/vv/eval_grandplan_sota.py --self-test --out /tmp/grandplan_sota_verdict.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

try:
    from scripts.vv.common import (
        DEFAULT_VERDICTS,
        git_head_sha,
        has_nan_or_inf,
        make_check,
        pearson_r,
        percentile,
        write_verdict,
    )
except ImportError:
    if str(_THIS_DIR) not in sys.path:
        sys.path.insert(0, str(_THIS_DIR))
    from common import (  # type: ignore[no-redef]
        DEFAULT_VERDICTS,
        git_head_sha,
        has_nan_or_inf,
        make_check,
        pearson_r,
        percentile,
        write_verdict,
    )

SCHEMA_VERSION = "pixelogy-grandplan-sota-vv-v1"
MAP_IOU_THRESHOLDS: tuple[float, ...] = (
    0.50,
    0.55,
    0.60,
    0.65,
    0.70,
    0.75,
    0.80,
    0.85,
    0.90,
    0.95,
)
_IOU_EPS = 1e-12

# Official Cell Tracking Challenge AOGM weights (Matula et al., PLOS ONE 2015, Table 1)
CTC_W_NS = 5.0
CTC_W_FN = 10.0
CTC_W_FP = 1.0
CTC_W_ED = 1.0
CTC_W_EA = 1.5
CTC_W_EC = 1.0


# ---------------------------------------------------------------------------
# Zero-Leakage Split Guards
# ---------------------------------------------------------------------------

def assert_zero_leakage_split(
    train_ids: Sequence[str] | None,
    eval_ids: Sequence[str] | None,
    *,
    context: str = "evaluation split",
) -> dict[str, Any]:
    """Verify strict disjointness between training/support IDs and evaluation IDs."""
    if eval_ids is None:
        return {"checked": False, "n_train": len(train_ids) if train_ids else 0, "n_eval": 0, "overlap": []}
    eval_list = [str(x) for x in eval_ids]
    if len(set(eval_list)) != len(eval_list):
        raise ValueError(f"Zero-leakage violation in {context}: duplicate eval IDs detected")
    if train_ids is None:
        return {"checked": True, "n_train": 0, "n_eval": len(eval_list), "overlap": []}
    train_set = {str(x) for x in train_ids}
    overlap = sorted(train_set.intersection(eval_list))
    if overlap:
        raise ValueError(
            f"Zero-leakage violation in {context}: {len(overlap)} overlapping ID(s): {overlap[:10]}"
        )
    return {
        "checked": True,
        "n_train": len(train_set),
        "n_eval": len(eval_list),
        "overlap": [],
    }


# ---------------------------------------------------------------------------
# 1. 2D & 3D Instance Segmentation Evaluator
# ---------------------------------------------------------------------------

def _validate_label_array(arr: np.ndarray, name: str) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim not in (2, 3):
        raise ValueError(f"{name} must be a 2D (H, W) or 3D (Z, Y, X) array, got shape {a.shape}")
    if not np.issubdtype(a.dtype, np.integer):
        raise ValueError(f"{name} must have an integer label dtype, got {a.dtype}")
    if a.size > 0 and int(np.min(a)) < 0:
        raise ValueError(f"{name} contains negative label values (min={int(np.min(a))})")
    return a.astype(np.int64, copy=False)


def _compute_overlap_matrices(
    gt: np.ndarray,
    pr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact nonzero label IDs, areas, intersection, union, and IoU matrices (2D or 3D)."""
    gt_ids, gt_counts = np.unique(gt, return_counts=True)
    pr_ids, pr_counts = np.unique(pr, return_counts=True)

    gt_nz = gt_ids > 0
    pr_nz = pr_ids > 0
    gt_valid = gt_ids[gt_nz]
    pr_valid = pr_ids[pr_nz]
    gt_areas = gt_counts[gt_nz].astype(np.float64)
    pr_areas = pr_counts[pr_nz].astype(np.float64)

    n_gt = len(gt_valid)
    n_pr = len(pr_valid)
    if n_gt == 0 or n_pr == 0:
        empty = np.zeros((n_gt, n_pr), dtype=np.float64)
        return gt_valid, pr_valid, gt_areas, pr_areas, empty, empty

    both = (gt > 0) & (pr > 0)
    inter = np.zeros((n_gt, n_pr), dtype=np.float64)
    if np.any(both):
        gi = np.searchsorted(gt_valid, gt[both])
        pi = np.searchsorted(pr_valid, pr[both])
        packed = gi.astype(np.int64) * np.int64(n_pr) + pi.astype(np.int64)
        uniq_pairs, pair_counts = np.unique(packed, return_counts=True)
        inter[uniq_pairs // n_pr, uniq_pairs % n_pr] = pair_counts.astype(np.float64)

    union = gt_areas[:, None] + pr_areas[None, :] - inter
    iou = np.where(union > 0.0, inter / union, 0.0)
    return gt_valid, pr_valid, gt_areas, pr_areas, inter, iou


def _hungarian_match_at_threshold(iou: np.ndarray, threshold: float) -> tuple[int, int, int, float]:
    """Exact maximum-cardinality 1-to-1 Hungarian matching at IoU >= threshold with IoU tie-break."""
    n_gt, n_pr = iou.shape
    if n_gt == 0 and n_pr == 0:
        return 0, 0, 0, 0.0
    if n_gt == 0 or n_pr == 0:
        return 0, n_pr, n_gt, 0.0

    eligible = iou >= (threshold - _IOU_EPS)
    if not np.any(eligible):
        return 0, n_pr, n_gt, 0.0

    # Weight 1.0 per eligible edge guarantees maximum TP cardinality; +iou maximizes sum of IoUs.
    score = np.where(eligible, 1.0 + iou, 0.0)
    row_ind, col_ind = linear_sum_assignment(-score)
    matched_ious = iou[row_ind, col_ind]
    tp_mask = matched_ious >= (threshold - _IOU_EPS)
    tp = int(np.count_nonzero(tp_mask))
    fp = n_pr - tp
    fn = n_gt - tp
    iou_sum = float(matched_ious[tp_mask].sum()) if tp > 0 else 0.0
    return tp, fp, fn, iou_sum


def _evaluate_single_instance_pair(
    gt_labels: np.ndarray,
    pred_labels: np.ndarray,
    thresholds: Sequence[float] = MAP_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Compute exact 2D/3D Hungarian instance segmentation metrics for a single GT/pred pair."""
    gt = _validate_label_array(gt_labels, "gt_labels")
    pr = _validate_label_array(pred_labels, "pred_labels")
    if gt.shape != pr.shape:
        raise ValueError(f"Label shape mismatch: gt={gt.shape} vs pred={pr.shape}")

    gt_fg = gt > 0
    pr_fg = pr > 0
    inter_bin = int(np.count_nonzero(gt_fg & pr_fg))
    denom_bin = int(np.count_nonzero(gt_fg)) + int(np.count_nonzero(pr_fg))
    binary_dice = (2.0 * inter_bin / denom_bin) if denom_bin > 0 else 1.0

    gt_valid, pr_valid, gt_areas, pr_areas, inter, iou = _compute_overlap_matrices(gt, pr)
    n_gt = int(len(gt_valid))
    n_pr = int(len(pr_valid))

    per_threshold_ap: dict[str, float] = {}
    per_threshold_f1: dict[str, float] = {}
    per_threshold_counts: dict[str, dict[str, float]] = {}

    for tau in thresholds:
        key = f"{tau:.2f}"
        if n_gt == 0 and n_pr == 0:
            tp, fp, fn, iou_sum = 0, 0, 0, 0.0
            ap_t = 1.0
            f1_t = 1.0
        elif n_gt == 0 or n_pr == 0:
            tp, fp, fn, iou_sum = 0, n_pr, n_gt, 0.0
            ap_t = 0.0
            f1_t = 0.0
        else:
            tp, fp, fn, iou_sum = _hungarian_match_at_threshold(iou, float(tau))
            ap_t = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            f1_t = (2.0 * tp) / (2.0 * tp + fp + fn) if (2 * tp + fp + fn) > 0 else 0.0
        per_threshold_ap[key] = round(ap_t, 6)
        per_threshold_f1[key] = round(f1_t, 6)
        per_threshold_counts[key] = {
            "tp": float(tp),
            "fp": float(fp),
            "fn": float(fn),
            "iou_sum": iou_sum,
            "ap": ap_t,
            "f1": f1_t,
        }

    if n_gt == 0 and n_pr == 0:
        tp_50, fp_50, fn_50, iou_sum_50 = 0, 0, 0, 0.0
        precision_50 = 1.0
        recall_50 = 1.0
        f1_50 = 1.0
        ap_50 = 1.0
        sq = 1.0
        rq = 1.0
        pq = 1.0
        ap_75 = 1.0
        f1_75 = 1.0
        aji = 1.0
    elif n_gt == 0 or n_pr == 0:
        tp_50, fp_50, fn_50, iou_sum_50 = 0, n_pr, n_gt, 0.0
        precision_50 = 0.0
        recall_50 = 0.0
        f1_50 = 0.0
        ap_50 = 0.0
        sq = 0.0
        rq = 0.0
        pq = 0.0
        ap_75 = 0.0
        f1_75 = 0.0
        aji = 0.0
    else:
        c50 = per_threshold_counts.get("0.50")
        if c50 is not None:
            tp_50 = int(c50["tp"])
            fp_50 = int(c50["fp"])
            fn_50 = int(c50["fn"])
            iou_sum_50 = float(c50["iou_sum"])
        else:
            tp_50, fp_50, fn_50, iou_sum_50 = _hungarian_match_at_threshold(iou, 0.50)

        precision_50 = tp_50 / (tp_50 + fp_50) if (tp_50 + fp_50) > 0 else 0.0
        recall_50 = tp_50 / (tp_50 + fn_50) if (tp_50 + fn_50) > 0 else 0.0
        f1_50 = (2.0 * tp_50) / (2.0 * tp_50 + fp_50 + fn_50) if (2 * tp_50 + fp_50 + fn_50) > 0 else 0.0
        ap_50 = tp_50 / (tp_50 + fp_50 + fn_50) if (tp_50 + fp_50 + fn_50) > 0 else 0.0
        sq = (iou_sum_50 / tp_50) if tp_50 > 0 else 0.0
        rq = f1_50
        pq = sq * rq

        c75 = per_threshold_counts.get("0.75")
        if c75 is not None:
            ap_75 = float(c75["ap"])
            f1_75 = float(c75["f1"])
        else:
            tp_75, fp_75, fn_75, _ = _hungarian_match_at_threshold(iou, 0.75)
            ap_75 = tp_75 / (tp_75 + fp_75 + fn_75) if (tp_75 + fp_75 + fn_75) > 0 else 0.0
            f1_75 = (2.0 * tp_75) / (2.0 * tp_75 + fp_75 + fn_75) if (2 * tp_75 + fp_75 + fn_75) > 0 else 0.0

        # Aggregated Jaccard Index (Kumar et al., IEEE TMI 2017)
        overall_inter = 0.0
        overall_union = 0.0
        used_pr: set[int] = set()
        union = gt_areas[:, None] + pr_areas[None, :] - inter
        for gi in range(n_gt):
            row = iou[gi]
            best_pi = int(np.argmax(row))
            if row[best_pi] > 0.0:
                overall_inter += float(inter[gi, best_pi])
                overall_union += float(union[gi, best_pi])
                used_pr.add(best_pi)
            else:
                overall_union += float(gt_areas[gi])
        for pi in range(n_pr):
            if pi not in used_pr:
                overall_union += float(pr_areas[pi])
        aji = (overall_inter / overall_union) if overall_union > 0.0 else 0.0

    map_50_95 = float(np.mean([v["ap"] for v in per_threshold_counts.values()])) if per_threshold_counts else 0.0

    return {
        "ndim": int(gt.ndim),
        "shape": list(gt.shape),
        "gt_count": n_gt,
        "pred_count": n_pr,
        "tp_50": int(tp_50),
        "fp_50": int(fp_50),
        "fn_50": int(fn_50),
        "iou_sum_50": round(iou_sum_50, 6),
        "precision_50": round(precision_50, 6),
        "recall_50": round(recall_50, 6),
        "f1_50": round(f1_50, 6),
        "ap_50": round(ap_50, 6),
        "ap_75": round(ap_75, 6),
        "f1_75": round(f1_75, 6),
        "map_50_95": round(map_50_95, 6),
        "pq": round(pq, 6),
        "sq": round(sq, 6),
        "rq": round(rq, 6),
        "aji": round(aji, 6),
        "binary_dice": round(binary_dice, 6),
        "per_threshold_ap": per_threshold_ap,
        "per_threshold_f1": per_threshold_f1,
        "_raw_counts": per_threshold_counts,
        "_raw": {
            "ap_50": ap_50,
            "ap_75": ap_75,
            "map_50_95": map_50_95,
            "pq": pq,
            "sq": sq,
            "rq": rq,
            "f1_50": f1_50,
            "f1_75": f1_75,
            "precision_50": precision_50,
            "recall_50": recall_50,
            "aji": aji,
            "binary_dice": binary_dice,
            "iou_sum_50": iou_sum_50,
        },
    }


def evaluate_instance_segmentation(
    gt_labels: np.ndarray | Sequence[np.ndarray],
    pred_labels: np.ndarray | Sequence[np.ndarray],
    *,
    blank_well_preds: Sequence[np.ndarray] | None = None,
    sample_ids: Sequence[str] | None = None,
    train_ids: Sequence[str] | None = None,
    thresholds: Sequence[float] = MAP_IOU_THRESHOLDS,
) -> dict[str, Any]:
    """Evaluate 2D or 3D instance segmentation via exact Hungarian IoU matching.

    Accepts either a single 2D/3D `(gt, pred)` label pair or sequences of label
    pairs for a full held-out cohort. Computes AP@0.5, AP@0.75, mAP@[0.5:0.95],
    PQ (= SQ * RQ), F1@0.5, F1@0.75, AJI, binary Dice, count Pearson r, and
    blank-well false positive counts (`blank_well_fp`).
    """
    if isinstance(gt_labels, np.ndarray) and isinstance(pred_labels, np.ndarray):
        gt_list = [gt_labels]
        pr_list = [pred_labels]
    else:
        gt_list = list(gt_labels)  # type: ignore[arg-type]
        pr_list = list(pred_labels)  # type: ignore[arg-type]

    if len(gt_list) != len(pr_list):
        raise ValueError(f"Mismatched sample counts: {len(gt_list)} GT vs {len(pr_list)} pred")
    if len(gt_list) == 0:
        raise ValueError("evaluate_instance_segmentation requires at least one GT/pred pair")

    if sample_ids is not None and len(sample_ids) != len(gt_list):
        raise ValueError(f"sample_ids length ({len(sample_ids)}) != number of samples ({len(gt_list)})")
    split_audit = assert_zero_leakage_split(
        train_ids,
        sample_ids,
        context="evaluate_instance_segmentation",
    )

    per_sample: list[dict[str, Any]] = []
    gt_counts: list[float] = []
    pred_counts: list[float] = []
    blank_well_fp = 0
    n_blank_wells = 0
    ndims: set[int] = set()

    pooled_tau: dict[str, list[float]] = {f"{t:.2f}": [0.0, 0.0, 0.0, 0.0] for t in thresholds}

    for idx, (gt_arr, pr_arr) in enumerate(zip(gt_list, pr_list)):
        rec = _evaluate_single_instance_pair(gt_arr, pr_arr, thresholds=thresholds)
        raw_counts = rec.pop("_raw_counts")
        raw_vals = rec.pop("_raw")
        rec["sample_id"] = str(sample_ids[idx]) if sample_ids is not None else f"sample_{idx}"
        rec["_raw"] = raw_vals
        per_sample.append(rec)

        ndims.add(int(rec["ndim"]))
        gt_counts.append(float(rec["gt_count"]))
        pred_counts.append(float(rec["pred_count"]))
        if rec["gt_count"] == 0:
            n_blank_wells += 1
            blank_well_fp += int(rec["pred_count"])

        for k, c in raw_counts.items():
            pooled_tau[k][0] += c["tp"]
            pooled_tau[k][1] += c["fp"]
            pooled_tau[k][2] += c["fn"]
            pooled_tau[k][3] += c["iou_sum"]

    if blank_well_preds is not None:
        for bw_arr in blank_well_preds:
            bw = _validate_label_array(bw_arr, "blank_well_pred")
            nz = np.unique(bw)
            n_fp = int(np.count_nonzero(nz > 0))
            blank_well_fp += n_fp
            n_blank_wells += 1

    # Macro (mean across samples, matching audited_benchmark_data.json 2D cohort reporting)
    macro_keys = (
        "ap_50",
        "ap_75",
        "map_50_95",
        "pq",
        "sq",
        "rq",
        "f1_50",
        "f1_75",
        "precision_50",
        "recall_50",
        "aji",
        "binary_dice",
    )
    macro_vals = {
        k: round(float(np.mean([s["_raw"][k] for s in per_sample])), 6)
        for k in macro_keys
    }

    macro_per_tau_ap = {
        f"{t:.2f}": round(float(np.mean([s["per_threshold_ap"][f"{t:.2f}"] for s in per_sample])), 6)
        for t in thresholds
    }

    # Pooled (micro across samples, matching audited_benchmark_data.json 3D stack reporting)
    pooled_ap_by_tau: dict[str, float] = {}
    pooled_f1_by_tau: dict[str, float] = {}
    for k, (tp, fp, fn, _isum) in pooled_tau.items():
        denom_ap = tp + fp + fn
        denom_f1 = 2.0 * tp + fp + fn
        pooled_ap_by_tau[k] = round((tp / denom_ap) if denom_ap > 0 else 1.0, 6)
        pooled_f1_by_tau[k] = round((2.0 * tp / denom_f1) if denom_f1 > 0 else 1.0, 6)

    tp50_p, fp50_p, fn50_p, isum50_p = pooled_tau.get("0.50", [0.0, 0.0, 0.0, 0.0])
    if tp50_p + fp50_p + fn50_p == 0:
        pooled_sq, pooled_rq, pooled_pq = 1.0, 1.0, 1.0
    else:
        pooled_sq = (isum50_p / tp50_p) if tp50_p > 0 else 0.0
        pooled_rq = (2.0 * tp50_p) / (2.0 * tp50_p + fp50_p + fn50_p)
        pooled_pq = pooled_sq * pooled_rq

    exact_count_samples = sum(1 for g, p in zip(gt_counts, pred_counts) if g == p)
    count_r = pearson_r(gt_counts, pred_counts)

    for s in per_sample:
        s.pop("_raw", None)

    ndim_label = next(iter(ndims)) if len(ndims) == 1 else sorted(ndims)

    return {
        "ndim": ndim_label,
        "n_samples": len(per_sample),
        "total_gt": int(sum(gt_counts)),
        "total_pred": int(sum(pred_counts)),
        "exact_count_samples": exact_count_samples,
        "exact_count_rate": round(exact_count_samples / len(per_sample), 6),
        "ap_50": macro_vals["ap_50"],
        "ap_75": macro_vals["ap_75"],
        "map_50_95": macro_vals["map_50_95"],
        "pq": macro_vals["pq"],
        "sq": macro_vals["sq"],
        "rq": macro_vals["rq"],
        "f1_50": macro_vals["f1_50"],
        "f1_75": macro_vals["f1_75"],
        "precision_50": macro_vals["precision_50"],
        "recall_50": macro_vals["recall_50"],
        "aji": macro_vals["aji"],
        "binary_dice": macro_vals["binary_dice"],
        "pearson_r": round(count_r, 6) if count_r is not None else None,
        "blank_well_fp": int(blank_well_fp),
        "n_blank_wells": int(n_blank_wells),
        "per_threshold_ap": macro_per_tau_ap,
        "pooled": {
            "tp_50": int(tp50_p),
            "fp_50": int(fp50_p),
            "fn_50": int(fn50_p),
            "ap_50": pooled_ap_by_tau.get("0.50", 0.0),
            "ap_75": pooled_ap_by_tau.get("0.75", 0.0),
            "map_50_95": round(float(np.mean(list(pooled_ap_by_tau.values()))), 6) if pooled_ap_by_tau else 0.0,
            "f1_50": pooled_f1_by_tau.get("0.50", 0.0),
            "f1_75": pooled_f1_by_tau.get("0.75", 0.0),
            "pq": round(pooled_pq, 6),
            "sq": round(pooled_sq, 6),
            "rq": round(pooled_rq, 6),
        },
        "zero_leakage_split": split_audit,
        "per_sample": per_sample,
    }


# ---------------------------------------------------------------------------
# 2. 4D Cell Tracking Challenge (CTC) Metrics (DET, TRA, MIT_F1)
# ---------------------------------------------------------------------------

def _parse_track_parents(
    tracks: Mapping[int, Mapping[str, Any] | int] | Sequence[Sequence[int]] | None,
) -> dict[int, int]:
    """Normalize CTC track metadata (`{id: {"parent": p}}`, `{id: p}`, or `[(L, B, E, P), ...]`)."""
    parents: dict[int, int] = {}
    if tracks is None:
        return parents
    if isinstance(tracks, Mapping):
        for tid, info in tracks.items():
            t_int = int(tid)
            if isinstance(info, Mapping):
                parents[t_int] = int(info.get("parent", 0) or 0)
            else:
                parents[t_int] = int(info or 0)
        return parents
    for row in tracks:
        if len(row) < 4:
            raise ValueError(f"CTC track tuple must have 4 ints (L, B, E, P), got {row}")
        tid, _b, _e, parent = int(row[0]), int(row[1]), int(row[2]), int(row[3])
        parents[tid] = parent
    return parents


def _extract_tracking_graph(
    frames: Sequence[np.ndarray],
    tracks: Mapping[int, Mapping[str, Any] | int] | Sequence[Sequence[int]] | None,
) -> dict[str, Any]:
    """Extract nodes, directed edges with semantics, per-track frame lists, and mitosis events."""
    parents = _parse_track_parents(tracks)
    track_frames: dict[int, list[int]] = defaultdict(list)
    frame_nodes: list[set[int]] = []
    all_nodes: set[tuple[int, int]] = set()

    for t, arr in enumerate(frames):
        lbl = _validate_label_array(arr, f"frame[{t}]")
        ids = np.unique(lbl)
        nz = [int(x) for x in ids if int(x) > 0]
        frame_nodes.append(set(nz))
        for lid in nz:
            all_nodes.add((t, lid))
            track_frames[lid].append(t)

    # Directed edges: map ((t_src, id_src), (t_dst, id_dst)) -> semantic ("continuation" | "division")
    edges: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
    for lid, t_list in track_frames.items():
        for i in range(len(t_list) - 1):
            edges[((t_list[i], lid), (t_list[i + 1], lid))] = "continuation"

    children_by_parent: dict[int, list[int]] = defaultdict(list)
    for lid, parent in sorted(parents.items()):
        if parent > 0 and lid in track_frames and parent in track_frames:
            t_start = track_frames[lid][0]
            prior_parent_frames = [ft for ft in track_frames[parent] if ft < t_start]
            if prior_parent_frames:
                t_parent_end = prior_parent_frames[-1]
                edges[((t_parent_end, parent), (t_start, lid))] = "division"
                children_by_parent[parent].append(lid)

    # Binary mitosis events: exact parent -> 2 daughters
    mitosis_events: list[dict[str, Any]] = []
    for parent, kids in sorted(children_by_parent.items()):
        if len(kids) == 2:
            d1, d2 = sorted(kids)
            t_div = min(track_frames[d1][0], track_frames[d2][0])
            prior_p = [ft for ft in track_frames[parent] if ft < t_div]
            if prior_p:
                mitosis_events.append(
                    {
                        "parent": parent,
                        "daughters": (d1, d2),
                        "t_parent": prior_p[-1],
                        "t_div": t_div,
                    }
                )

    return {
        "nodes": all_nodes,
        "frame_nodes": frame_nodes,
        "edges": edges,
        "track_frames": dict(track_frames),
        "parents": parents,
        "mitosis_events": mitosis_events,
    }


def _mask_centroid(mask: np.ndarray) -> np.ndarray:
    coords = np.argwhere(mask)
    if coords.size == 0:
        return np.zeros((mask.ndim,), dtype=np.float64)
    return coords.mean(axis=0).astype(np.float64)


def _tracks_match_near_frame(
    gt_frames: Sequence[np.ndarray],
    pred_frames: Sequence[np.ndarray],
    gt_track_frames: Mapping[int, list[int]],
    pred_track_frames: Mapping[int, list[int]],
    gt_tid: int,
    pred_tid: int,
    preferred_t: int,
    *,
    prefer_latest: bool,
    max_centroid_dist_px: float,
) -> tuple[bool, float]:
    """Check whether GT track `gt_tid` and predicted track `pred_tid` match at a common/adjacent frame."""
    g_ts = gt_track_frames.get(gt_tid, [])
    p_ts = pred_track_frames.get(pred_tid, [])
    if not g_ts or not p_ts:
        return False, 0.0

    common = sorted(set(g_ts).intersection(p_ts))
    if common:
        # Prefer exact preferred_t if common, else nearest common frame
        if preferred_t in common:
            t_cmp = preferred_t
        else:
            t_cmp = min(common, key=lambda t: (abs(t - preferred_t), -t if prefer_latest else t))
        g_mask = np.asarray(gt_frames[t_cmp]) == gt_tid
        p_mask = np.asarray(pred_frames[t_cmp]) == pred_tid
        g_area = int(np.count_nonzero(g_mask))
        p_area = int(np.count_nonzero(p_mask))
        inter = int(np.count_nonzero(g_mask & p_mask))
        if g_area == 0 or p_area == 0:
            return False, 0.0
        cov_gt = inter / float(g_area)
        iou = inter / float(g_area + p_area - inter)
        matched = (cov_gt > 0.5) or (iou >= 0.5 - _IOU_EPS)
        return matched, float(max(cov_gt, iou))

    # No common frame (e.g. short 1-frame track shifted by +-1): compare nearest frames spatially
    t_g = min(g_ts, key=lambda t: abs(t - preferred_t))
    t_p = min(p_ts, key=lambda t: abs(t - preferred_t))
    g_mask = np.asarray(gt_frames[t_g]) == gt_tid
    p_mask = np.asarray(pred_frames[t_p]) == pred_tid
    g_area = int(np.count_nonzero(g_mask))
    p_area = int(np.count_nonzero(p_mask))
    if g_area == 0 or p_area == 0:
        return False, 0.0
    inter = int(np.count_nonzero(g_mask & p_mask))
    iou = inter / float(g_area + p_area - inter)
    dist = float(np.linalg.norm(_mask_centroid(g_mask) - _mask_centroid(p_mask)))
    matched = (iou >= 0.25) or (dist <= max_centroid_dist_px)
    score = iou if iou > 0.0 else max(0.0, 1.0 - dist / max(max_centroid_dist_px, 1e-6))
    return matched, float(score)


def evaluate_ctc_tracking(
    gt_frames: Sequence[np.ndarray],
    pred_frames: Sequence[np.ndarray],
    *,
    gt_tracks: Mapping[int, Mapping[str, Any] | int] | Sequence[Sequence[int]] | None = None,
    pred_tracks: Mapping[int, Mapping[str, Any] | int] | Sequence[Sequence[int]] | None = None,
    mitosis_frame_tolerance: int = 1,
    mitosis_max_centroid_dist_px: float = 15.0,
) -> dict[str, Any]:
    """Evaluate 3D/4D Cell Tracking Challenge DET, TRA (AOGM), and exact Mitosis F1.

    Implements the official Matula et al. (PLOS ONE 2015) AOGM weights:
      w_NS=5, w_FN=10, w_FP=1, w_ED=1, w_EA=1.5, w_EC=1
    with strict CTC reference coverage criterion `|R ∩ C| > 0.5 * |R|`.
    Mitosis matching (`mit_f1`) requires exact parent -> 2-daughters bijection
    within `+/- mitosis_frame_tolerance` frames (default +/- 1).
    """
    if len(gt_frames) != len(pred_frames):
        raise ValueError(f"Frame count mismatch: {len(gt_frames)} GT vs {len(pred_frames)} pred")
    if len(gt_frames) == 0:
        raise ValueError("evaluate_ctc_tracking requires at least one frame")
    if mitosis_frame_tolerance < 0:
        raise ValueError("mitosis_frame_tolerance must be >= 0")

    for t, (gf, pf) in enumerate(zip(gt_frames, pred_frames)):
        g_arr = _validate_label_array(gf, f"gt_frames[{t}]")
        p_arr = _validate_label_array(pf, f"pred_frames[{t}]")
        if g_arr.shape != p_arr.shape:
            raise ValueError(f"Frame {t} shape mismatch: gt={g_arr.shape} vs pred={p_arr.shape}")

    gt_g = _extract_tracking_graph(gt_frames, gt_tracks)
    pr_g = _extract_tracking_graph(pred_frames, pred_tracks)

    ns_count = 0
    fn_count = 0
    fp_count = 0
    # 1-to-1 matched nodes for induced edge comparison (splits drop incident edges per Matula et al. 2015)
    pred_to_gt_1to1: dict[tuple[int, int], tuple[int, int]] = {}

    for t, (gf, pf) in enumerate(zip(gt_frames, pred_frames)):
        gt_arr = np.asarray(gf, dtype=np.int64)
        pr_arr = np.asarray(pf, dtype=np.int64)
        gt_ids, pr_ids, gt_areas, _pr_areas, inter, _iou = _compute_overlap_matrices(gt_arr, pr_arr)

        n_gt = len(gt_ids)
        n_pr = len(pr_ids)
        if n_gt == 0:
            fp_count += n_pr
            continue
        if n_pr == 0:
            fn_count += n_gt
            continue

        # Official CTC vertex mapping: |R ∩ C| > 0.5 * |R|
        matches_by_pr: dict[int, list[int]] = defaultdict(list)
        for gi in range(n_gt):
            half_area = 0.5 * float(gt_areas[gi])
            hit_pis = np.nonzero(inter[gi] > half_area)[0]
            if len(hit_pis) == 0:
                fn_count += 1
            else:
                # Strict > 0.5 implies at most one disjoint predicted region can satisfy this
                pi = int(hit_pis[0])
                matches_by_pr[pi].append(gi)

        for pi in range(n_pr):
            matched_gis = matches_by_pr.get(pi, [])
            if len(matched_gis) == 0:
                fp_count += 1
            elif len(matched_gis) == 1:
                g_id = int(gt_ids[matched_gis[0]])
                p_id = int(pr_ids[pi])
                pred_to_gt_1to1[(t, p_id)] = (t, g_id)
            else:
                # Non-split vertex covering k >= 2 GT vertices requires (k - 1) splits
                ns_count += len(matched_gis) - 1

    # Induced predicted edges among surviving 1-to-1 matched vertices
    induced_pred_edges: dict[tuple[tuple[int, int], tuple[int, int]], str] = {}
    for (u_pr, v_pr), sem in pr_g["edges"].items():
        if u_pr in pred_to_gt_1to1 and v_pr in pred_to_gt_1to1:
            u_gt = pred_to_gt_1to1[u_pr]
            v_gt = pred_to_gt_1to1[v_pr]
            induced_pred_edges[(u_gt, v_gt)] = sem

    gt_edges = gt_g["edges"]
    ed_count = 0
    ec_count = 0
    for edge_key, pr_sem in induced_pred_edges.items():
        if edge_key not in gt_edges:
            ed_count += 1
        elif gt_edges[edge_key] != pr_sem:
            ec_count += 1

    ea_count = sum(1 for edge_key in gt_edges if edge_key not in induced_pred_edges)

    n_gt_nodes = len(gt_g["nodes"])
    n_pr_nodes = len(pr_g["nodes"])
    n_gt_edges = len(gt_edges)
    n_pr_edges = len(pr_g["edges"])

    aogm_d = CTC_W_NS * ns_count + CTC_W_FN * fn_count + CTC_W_FP * fp_count
    aogm_d0 = CTC_W_FN * n_gt_nodes
    if aogm_d0 == 0.0:
        det = 1.0 if n_pr_nodes == 0 else 0.0
    else:
        det = 1.0 - min(aogm_d, aogm_d0) / aogm_d0

    aogm = aogm_d + CTC_W_ED * ed_count + CTC_W_EA * ea_count + CTC_W_EC * ec_count
    aogm_0 = CTC_W_FN * n_gt_nodes + CTC_W_EA * n_gt_edges
    if aogm_0 == 0.0:
        tra = 1.0 if (n_pr_nodes == 0 and n_pr_edges == 0) else 0.0
    else:
        tra = 1.0 - min(aogm, aogm_0) / aogm_0

    # Exact mitosis matching (parent -> 2 daughters within +-frame_tolerance)
    gt_mits = gt_g["mitosis_events"]
    pr_mits = pr_g["mitosis_events"]
    n_gt_mit = len(gt_mits)
    n_pr_mit = len(pr_mits)

    mit_matched_pairs: list[dict[str, Any]] = []
    if n_gt_mit > 0 and n_pr_mit > 0:
        score_mat = np.zeros((n_gt_mit, n_pr_mit), dtype=np.float64)
        valid_mat = np.zeros((n_gt_mit, n_pr_mit), dtype=bool)
        for gi, gm in enumerate(gt_mits):
            for pi, pm in enumerate(pr_mits):
                dt = abs(int(pm["t_div"]) - int(gm["t_div"]))
                if dt > mitosis_frame_tolerance:
                    continue
                t_par_pref = min(int(gm["t_parent"]), int(pm["t_parent"]))
                par_ok, par_sc = _tracks_match_near_frame(
                    gt_frames,
                    pred_frames,
                    gt_g["track_frames"],
                    pr_g["track_frames"],
                    int(gm["parent"]),
                    int(pm["parent"]),
                    t_par_pref,
                    prefer_latest=True,
                    max_centroid_dist_px=mitosis_max_centroid_dist_px,
                )
                if not par_ok:
                    continue

                gd1, gd2 = gm["daughters"]
                pd1, pd2 = pm["daughters"]
                t_dau_pref = max(int(gm["t_div"]), int(pm["t_div"]))

                ok_11, sc_11 = _tracks_match_near_frame(
                    gt_frames, pred_frames, gt_g["track_frames"], pr_g["track_frames"],
                    gd1, pd1, t_dau_pref, prefer_latest=False, max_centroid_dist_px=mitosis_max_centroid_dist_px,
                )
                ok_22, sc_22 = _tracks_match_near_frame(
                    gt_frames, pred_frames, gt_g["track_frames"], pr_g["track_frames"],
                    gd2, pd2, t_dau_pref, prefer_latest=False, max_centroid_dist_px=mitosis_max_centroid_dist_px,
                )
                ok_12, sc_12 = _tracks_match_near_frame(
                    gt_frames, pred_frames, gt_g["track_frames"], pr_g["track_frames"],
                    gd1, pd2, t_dau_pref, prefer_latest=False, max_centroid_dist_px=mitosis_max_centroid_dist_px,
                )
                ok_21, sc_21 = _tracks_match_near_frame(
                    gt_frames, pred_frames, gt_g["track_frames"], pr_g["track_frames"],
                    gd2, pd1, t_dau_pref, prefer_latest=False, max_centroid_dist_px=mitosis_max_centroid_dist_px,
                )

                best_d_sc = -1.0
                if ok_11 and ok_22:
                    best_d_sc = max(best_d_sc, 0.5 * (sc_11 + sc_22))
                if ok_12 and ok_21:
                    best_d_sc = max(best_d_sc, 0.5 * (sc_12 + sc_21))

                if best_d_sc >= 0.0:
                    valid_mat[gi, pi] = True
                    # Strongly prefer exact frame matches (dt == 0) over +-1 shifts
                    score_mat[gi, pi] = 10.0 - float(dt) + 0.5 * (par_sc + best_d_sc)

        row_ind, col_ind = linear_sum_assignment(-score_mat)
        for r, c in zip(row_ind, col_ind):
            if valid_mat[r, c]:
                gm = gt_mits[r]
                pm = pr_mits[c]
                mit_matched_pairs.append(
                    {
                        "gt_parent": int(gm["parent"]),
                        "pred_parent": int(pm["parent"]),
                        "gt_t_div": int(gm["t_div"]),
                        "pred_t_div": int(pm["t_div"]),
                        "frame_delta": int(pm["t_div"]) - int(gm["t_div"]),
                    }
                )

    mit_tp = len(mit_matched_pairs)
    mit_fp = n_pr_mit - mit_tp
    mit_fn = n_gt_mit - mit_tp
    if n_gt_mit == 0 and n_pr_mit == 0:
        mit_precision = 1.0
        mit_recall = 1.0
        mit_f1 = 1.0
    elif n_gt_mit == 0 or n_pr_mit == 0:
        mit_precision = 0.0
        mit_recall = 0.0
        mit_f1 = 0.0
    else:
        mit_precision = mit_tp / (mit_tp + mit_fp) if (mit_tp + mit_fp) > 0 else 0.0
        mit_recall = mit_tp / (mit_tp + mit_fn) if (mit_tp + mit_fn) > 0 else 0.0
        mit_f1 = (2.0 * mit_tp) / (2.0 * mit_tp + mit_fp + mit_fn)

    return {
        "n_frames": len(gt_frames),
        "ndim_spatial": int(np.asarray(gt_frames[0]).ndim),
        "det": round(det, 6),
        "tra": round(tra, 6),
        "mit_f1": round(mit_f1, 6),
        "mit_precision": round(mit_precision, 6),
        "mit_recall": round(mit_recall, 6),
        "mit_tp": int(mit_tp),
        "mit_fp": int(mit_fp),
        "mit_fn": int(mit_fn),
        "n_gt_mitoses": int(n_gt_mit),
        "n_pred_mitoses": int(n_pr_mit),
        "mitosis_frame_tolerance": int(mitosis_frame_tolerance),
        "matched_mitoses": mit_matched_pairs,
        "aogm": round(aogm, 6),
        "aogm_0": round(aogm_0, 6),
        "aogm_d": round(aogm_d, 6),
        "aogm_d0": round(aogm_d0, 6),
        "counts": {
            "gt_nodes": n_gt_nodes,
            "pred_nodes": n_pr_nodes,
            "gt_edges": n_gt_edges,
            "pred_edges": n_pr_edges,
            "ns": ns_count,
            "fn": fn_count,
            "fp": fp_count,
            "ed": ed_count,
            "ea": ea_count,
            "ec": ec_count,
        },
        "weights": {
            "ns": CTC_W_NS,
            "fn": CTC_W_FN,
            "fp": CTC_W_FP,
            "ed": CTC_W_ED,
            "ea": CTC_W_EA,
            "ec": CTC_W_EC,
        },
    }


# ---------------------------------------------------------------------------
# 3. Few-Shot Domain Adaptation Benchmark
# ---------------------------------------------------------------------------

def evaluate_fewshot_adaptation(
    unseen_gt_labels: Sequence[np.ndarray],
    baseline_pred_labels: Sequence[np.ndarray],
    adapted_pred_labels: Sequence[np.ndarray] | None = None,
    *,
    support_fov_ids: Sequence[str],
    unseen_fov_ids: Sequence[str],
    n_proofread_cells: int = 5,
    adaptation_latency_s: float | None = None,
    adapt_and_predict_fn: Callable[[], Sequence[np.ndarray]] | None = None,
    max_proofread_cells: int = 5,
    require_exact_proofread_count: bool = True,
    min_f1_delta_pp: float = 15.0,
    max_adaptation_latency_s: float = 3.0,
) -> dict[str, Any]:
    """Evaluate strict 5-cell proofread few-shot adaptation on unseen FOVs.

    Enforces:
      - Zero FOV leakage between `support_fov_ids` and `unseen_fov_ids`
      - Strict proofread cell budget (default exact 5 cells)
      - Unseen FOV F1@0.5 improvement gate (`>= +15.0 pp`)
      - Adaptation wall-clock latency gate (`< 3.0 s`)
    """
    if len(support_fov_ids) == 0:
        raise ValueError("support_fov_ids must be non-empty")
    if len(unseen_fov_ids) == 0:
        raise ValueError("unseen_fov_ids must be non-empty")
    if len(unseen_fov_ids) != len(unseen_gt_labels):
        raise ValueError("unseen_fov_ids length must match unseen_gt_labels")

    split_audit = assert_zero_leakage_split(
        support_fov_ids,
        unseen_fov_ids,
        context="evaluate_fewshot_adaptation",
    )

    if adapt_and_predict_fn is not None:
        if adapted_pred_labels is not None:
            raise ValueError("Provide either adapted_pred_labels or adapt_and_predict_fn, not both")
        t0 = time.perf_counter()
        adapted_pred_labels = list(adapt_and_predict_fn())
        adaptation_latency_s = time.perf_counter() - t0

    if adapted_pred_labels is None:
        raise ValueError("Either adapted_pred_labels or adapt_and_predict_fn must be provided")
    if adaptation_latency_s is None or not math.isfinite(float(adaptation_latency_s)) or float(adaptation_latency_s) < 0.0:
        raise ValueError("adaptation_latency_s must be a finite non-negative float (or measured via adapt_and_predict_fn)")

    lat_s = float(adaptation_latency_s)
    baseline_eval = evaluate_instance_segmentation(
        unseen_gt_labels,
        baseline_pred_labels,
        sample_ids=unseen_fov_ids,
        train_ids=support_fov_ids,
    )
    adapted_eval = evaluate_instance_segmentation(
        unseen_gt_labels,
        adapted_pred_labels,
        sample_ids=unseen_fov_ids,
        train_ids=support_fov_ids,
    )

    base_f1 = float(baseline_eval["f1_50"])
    adap_f1 = float(adapted_eval["f1_50"])
    base_ap50 = float(baseline_eval["ap_50"])
    adap_ap50 = float(adapted_eval["ap_50"])
    base_pq = float(baseline_eval["pq"])
    adap_pq = float(adapted_eval["pq"])

    f1_delta_pp = (adap_f1 - base_f1) * 100.0
    ap50_delta_pp = (adap_ap50 - base_ap50) * 100.0
    pq_delta_pp = (adap_pq - base_pq) * 100.0

    if require_exact_proofread_count:
        proofread_budget_ok = int(n_proofread_cells) == int(max_proofread_cells)
    else:
        proofread_budget_ok = 1 <= int(n_proofread_cells) <= int(max_proofread_cells)

    f1_gate_ok = f1_delta_pp >= (float(min_f1_delta_pp) - 1e-9)
    latency_gate_ok = lat_s < float(max_adaptation_latency_s)
    passed = bool(proofread_budget_ok and f1_gate_ok and latency_gate_ok)

    return {
        "n_support_fovs": len(set(support_fov_ids)),
        "n_unseen_fovs": len(unseen_fov_ids),
        "n_proofread_cells": int(n_proofread_cells),
        "max_proofread_cells": int(max_proofread_cells),
        "baseline_f1_50": round(base_f1, 6),
        "adapted_f1_50": round(adap_f1, 6),
        "f1_delta_pp": round(f1_delta_pp, 4),
        "baseline_ap_50": round(base_ap50, 6),
        "adapted_ap_50": round(adap_ap50, 6),
        "ap50_delta_pp": round(ap50_delta_pp, 4),
        "baseline_pq": round(base_pq, 6),
        "adapted_pq": round(adap_pq, 6),
        "pq_delta_pp": round(pq_delta_pp, 4),
        "adaptation_latency_s": round(lat_s, 6),
        "gates": {
            "proofread_budget_passed": proofread_budget_ok,
            "f1_delta_gate_passed": f1_gate_ok,
            "min_f1_delta_pp": float(min_f1_delta_pp),
            "latency_gate_passed": latency_gate_ok,
            "max_adaptation_latency_s": float(max_adaptation_latency_s),
        },
        "zero_leakage_split": split_audit,
        "passed": passed,
        "baseline_eval": baseline_eval,
        "adapted_eval": adapted_eval,
    }


# ---------------------------------------------------------------------------
# 4. Spatial Transcript Reassignment & TMA De-Array Benchmark
# ---------------------------------------------------------------------------

def adjusted_rand_index(
    gt_labels: Sequence[int] | np.ndarray,
    pred_labels: Sequence[int] | np.ndarray,
) -> float:
    """Compute exact Hubert-Arabie Adjusted Rand Index (ARI) in pure NumPy."""
    gt = np.asarray(gt_labels).ravel()
    pr = np.asarray(pred_labels).ravel()
    if gt.shape != pr.shape:
        raise ValueError(f"ARI length mismatch: {gt.shape} vs {pr.shape}")
    n = int(gt.size)
    if n <= 1:
        return 1.0

    _, gt_inv = np.unique(gt, return_inverse=True)
    _, pr_inv = np.unique(pr, return_inverse=True)
    n_gt = int(gt_inv.max()) + 1
    n_pr = int(pr_inv.max()) + 1

    # Sparse contingency table via packed pair counts
    packed = gt_inv.astype(np.int64) * np.int64(n_pr) + pr_inv.astype(np.int64)
    _, nij = np.unique(packed, return_counts=True)
    ai = np.bincount(gt_inv, minlength=n_gt).astype(np.int64)
    bj = np.bincount(pr_inv, minlength=n_pr).astype(np.int64)

    def _comb2_sum(arr: np.ndarray) -> float:
        a = arr.astype(np.float64)
        return float(np.sum(a * (a - 1.0) * 0.5))

    sum_comb = _comb2_sum(nij)
    sum_a = _comb2_sum(ai)
    sum_b = _comb2_sum(bj)
    total_comb = float(n) * float(n - 1) * 0.5

    expected = (sum_a * sum_b) / total_comb
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    if abs(denom) <= 1e-15:
        return 1.0 if abs(sum_comb - expected) <= 1e-15 else 0.0
    return float((sum_comb - expected) / denom)


def assign_transcripts_from_mask(
    coords: Sequence[Sequence[int | float]] | np.ndarray,
    label_mask: np.ndarray,
) -> np.ndarray:
    """Assign 2D (y, x) or 3D (z, y, x) transcript coordinates to integer cell IDs from a label mask."""
    mask = _validate_label_array(label_mask, "label_mask")
    pts = np.asarray(coords, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != mask.ndim:
        raise ValueError(f"coords must have shape (N, {mask.ndim}), got {pts.shape}")
    idx = np.rint(pts).astype(np.int64)
    out = np.zeros((pts.shape[0],), dtype=np.int64)
    in_bounds = np.ones((pts.shape[0],), dtype=bool)
    for d, dim_len in enumerate(mask.shape):
        in_bounds &= (idx[:, d] >= 0) & (idx[:, d] < dim_len)
    if np.any(in_bounds):
        valid_idx = idx[in_bounds]
        if mask.ndim == 2:
            out[in_bounds] = mask[valid_idx[:, 0], valid_idx[:, 1]]
        else:
            out[in_bounds] = mask[valid_idx[:, 0], valid_idx[:, 1], valid_idx[:, 2]]
    return out


def evaluate_transcript_reassignment(
    gt_assignments: Sequence[int] | np.ndarray,
    pred_assignments: Sequence[int] | np.ndarray,
    *,
    unassigned_label: int = 0,
    min_accuracy: float = 0.85,
    min_ari: float = 0.80,
) -> dict[str, Any]:
    """Evaluate spatial transcript-to-cell reassignment accuracy and exact ARI."""
    gt = np.asarray(gt_assignments, dtype=np.int64).ravel()
    pr = np.asarray(pred_assignments, dtype=np.int64).ravel()
    if gt.shape != pr.shape:
        raise ValueError(f"Transcript assignment length mismatch: {gt.shape} vs {pr.shape}")
    if gt.size == 0:
        raise ValueError("Transcript assignment arrays must be non-empty")

    n_total = int(gt.size)
    raw_acc = float(np.mean(gt == pr))

    # Optimal 1-to-1 cell-ID remapping accuracy (permutation-invariant across positive cell IDs)
    gt_pos = gt != unassigned_label
    pr_pos = pr != unassigned_label
    bg_correct = int(np.count_nonzero((~gt_pos) & (~pr_pos)))
    gt_cids = np.unique(gt[gt_pos])
    pr_cids = np.unique(pr[pr_pos])

    matched_fg = 0
    if len(gt_cids) > 0 and len(pr_cids) > 0:
        both_fg = gt_pos & pr_pos
        conf = np.zeros((len(gt_cids), len(pr_cids)), dtype=np.int64)
        if np.any(both_fg):
            gi = np.searchsorted(gt_cids, gt[both_fg])
            pi = np.searchsorted(pr_cids, pr[both_fg])
            packed = gi.astype(np.int64) * np.int64(len(pr_cids)) + pi.astype(np.int64)
            u_pairs, counts = np.unique(packed, return_counts=True)
            conf[u_pairs // len(pr_cids), u_pairs % len(pr_cids)] = counts
        r_ind, c_ind = linear_sum_assignment(-conf)
        matched_fg = int(conf[r_ind, c_ind].sum())

    hungarian_acc = float(bg_correct + matched_fg) / float(n_total)
    n_gt_assigned = int(np.count_nonzero(gt_pos))
    n_gt_unassigned = n_total - n_gt_assigned
    assigned_raw_acc = float(np.mean(gt[gt_pos] == pr[gt_pos])) if n_gt_assigned > 0 else None
    assigned_hungarian_acc = (float(matched_fg) / float(n_gt_assigned)) if n_gt_assigned > 0 else None
    unassigned_fp_rate = (
        float(np.count_nonzero((~gt_pos) & pr_pos)) / float(n_gt_unassigned)
        if n_gt_unassigned > 0
        else None
    )

    ari_all = adjusted_rand_index(gt, pr)
    ari_assigned = adjusted_rand_index(gt[gt_pos], pr[gt_pos]) if n_gt_assigned >= 2 else None

    passed = (hungarian_acc >= min_accuracy - 1e-12) and (ari_all >= min_ari - 1e-12)
    return {
        "n_transcripts": n_total,
        "n_gt_assigned": n_gt_assigned,
        "n_gt_unassigned": n_gt_unassigned,
        "n_gt_cells": int(len(gt_cids)),
        "n_pred_cells": int(len(pr_cids)),
        "assignment_accuracy": round(hungarian_acc, 6),
        "raw_assignment_accuracy": round(raw_acc, 6),
        "assigned_transcript_accuracy": round(assigned_hungarian_acc, 6) if assigned_hungarian_acc is not None else None,
        "assigned_raw_accuracy": round(assigned_raw_acc, 6) if assigned_raw_acc is not None else None,
        "unassigned_fp_rate": round(unassigned_fp_rate, 6) if unassigned_fp_rate is not None else None,
        "ari": round(ari_all, 6),
        "ari_assigned_only": round(ari_assigned, 6) if ari_assigned is not None else None,
        "passed": bool(passed),
    }


def evaluate_tma_dearray(
    gt_cores: Sequence[Mapping[str, Any]],
    pred_cores: Sequence[Mapping[str, Any]],
    *,
    center_tol_px: float | None = None,
    center_tol_radius_frac: float = 0.5,
    min_precision: float = 0.90,
    min_recall: float = 0.90,
    min_missing_sensitivity: float = 0.90,
) -> dict[str, Any]:
    """Evaluate TMA de-array grid core precision/recall, centroid error, and missing-core sensitivity.

    Each core record specifies `{"row": int, "col": int, "present": bool}` and
    optional `"cx"`, `"cy"`, `"radius"` in pixels.
    """
    if len(gt_cores) == 0:
        raise ValueError("gt_cores must be non-empty")

    gt_by_rc: dict[tuple[int, int], Mapping[str, Any]] = {}
    for c in gt_cores:
        rc = (int(c["row"]), int(c["col"]))
        if rc in gt_by_rc:
            raise ValueError(f"Duplicate GT core grid coordinate {rc}")
        gt_by_rc[rc] = c

    pred_by_rc: dict[tuple[int, int], Mapping[str, Any]] = {}
    for c in pred_cores:
        rc = (int(c["row"]), int(c["col"]))
        if rc in pred_by_rc:
            raise ValueError(f"Duplicate predicted core grid coordinate {rc}")
        pred_by_rc[rc] = c

    present_gt_rcs = {rc for rc, c in gt_by_rc.items() if bool(c.get("present", True))}
    missing_gt_rcs = {rc for rc, c in gt_by_rc.items() if not bool(c.get("present", True))}
    present_pred_rcs = {rc for rc, c in pred_by_rc.items() if bool(c.get("present", True))}

    core_tp = 0
    core_fp = 0
    core_fn = 0
    centroid_errors: list[float] = []

    # Evaluate predicted present cores against GT present cores
    matched_gt_present: set[tuple[int, int]] = set()
    for rc in sorted(present_pred_rcs):
        if rc not in present_gt_rcs:
            core_fp += 1
            continue
        gc = gt_by_rc[rc]
        pc = pred_by_rc[rc]
        has_xy = ("cx" in gc and "cy" in gc and "cx" in pc and "cy" in pc)
        if has_xy:
            dist = math.hypot(float(pc["cx"]) - float(gc["cx"]), float(pc["cy"]) - float(gc["cy"]))
            if center_tol_px is not None:
                tol = float(center_tol_px)
            elif "radius" in gc and gc["radius"] is not None:
                tol = float(gc["radius"]) * float(center_tol_radius_frac)
            else:
                tol = float("inf")
            if dist <= tol + 1e-12:
                core_tp += 1
                matched_gt_present.add(rc)
                centroid_errors.append(dist)
            else:
                # Present at right (row, col) but center shifted beyond tolerance -> FP + FN
                core_fp += 1
        else:
            core_tp += 1
            matched_gt_present.add(rc)

    core_fn = len(present_gt_rcs) - len(matched_gt_present)

    if len(present_gt_rcs) == 0 and len(present_pred_rcs) == 0:
        precision, recall, f1 = 1.0, 1.0, 1.0
    elif len(present_gt_rcs) == 0 or len(present_pred_rcs) == 0:
        precision = 0.0
        recall = 0.0
        f1 = 0.0
    else:
        precision = core_tp / (core_tp + core_fp) if (core_tp + core_fp) > 0 else 0.0
        recall = core_tp / (core_tp + core_fn) if (core_tp + core_fn) > 0 else 0.0
        f1 = (2.0 * core_tp) / (2.0 * core_tp + core_fp + core_fn) if (2 * core_tp + core_fp + core_fn) > 0 else 0.0

    # Missing-core sensitivity: fraction of true empty/missing punch sites NOT falsely called present
    missing_tp = sum(1 for rc in missing_gt_rcs if rc not in present_pred_rcs)
    missing_fn = len(missing_gt_rcs) - missing_tp
    missing_sensitivity = (missing_tp / len(missing_gt_rcs)) if len(missing_gt_rcs) > 0 else None

    total_slots = len(gt_by_rc)
    correct_slots = len(matched_gt_present) + missing_tp
    grid_slot_accuracy = correct_slots / float(total_slots)

    centroid_mae = float(np.mean(centroid_errors)) if centroid_errors else None
    centroid_rmse = float(np.sqrt(np.mean(np.square(centroid_errors)))) if centroid_errors else None

    miss_ok = True if missing_sensitivity is None else (missing_sensitivity >= min_missing_sensitivity - 1e-12)
    passed = (precision >= min_precision - 1e-12) and (recall >= min_recall - 1e-12) and miss_ok

    return {
        "n_grid_slots": total_slots,
        "n_gt_present": len(present_gt_rcs),
        "n_gt_missing": len(missing_gt_rcs),
        "n_pred_present": len(present_pred_rcs),
        "core_tp": int(core_tp),
        "core_fp": int(core_fp),
        "core_fn": int(core_fn),
        "core_precision": round(precision, 6),
        "core_recall": round(recall, 6),
        "core_f1": round(f1, 6),
        "missing_core_tp": int(missing_tp),
        "missing_core_fn": int(missing_fn),
        "missing_core_sensitivity": round(missing_sensitivity, 6) if missing_sensitivity is not None else None,
        "grid_slot_accuracy": round(grid_slot_accuracy, 6),
        "centroid_mae_px": round(centroid_mae, 4) if centroid_mae is not None else None,
        "centroid_rmse_px": round(centroid_rmse, 4) if centroid_rmse is not None else None,
        "passed": bool(passed),
    }


def evaluate_spatial_and_tma(
    *,
    gt_transcript_assignments: Sequence[int] | np.ndarray | None = None,
    pred_transcript_assignments: Sequence[int] | np.ndarray | None = None,
    gt_cores: Sequence[Mapping[str, Any]] | None = None,
    pred_cores: Sequence[Mapping[str, Any]] | None = None,
    unassigned_label: int = 0,
    center_tol_px: float | None = None,
    center_tol_radius_frac: float = 0.5,
    min_transcript_accuracy: float = 0.85,
    min_transcript_ari: float = 0.80,
    min_core_precision: float = 0.90,
    min_core_recall: float = 0.90,
    min_missing_core_sensitivity: float = 0.90,
) -> dict[str, Any]:
    """Unified evaluator for Spatial Transcript Reassignment + TMA De-Array grid QC."""
    has_tx = gt_transcript_assignments is not None or pred_transcript_assignments is not None
    has_tma = gt_cores is not None or pred_cores is not None
    if not has_tx and not has_tma:
        raise ValueError("Provide transcript assignments, TMA cores, or both")

    tx_res: dict[str, Any] | None = None
    tma_res: dict[str, Any] | None = None
    sub_passed: list[bool] = []

    if has_tx:
        if gt_transcript_assignments is None or pred_transcript_assignments is None:
            raise ValueError("Both gt_transcript_assignments and pred_transcript_assignments are required")
        tx_res = evaluate_transcript_reassignment(
            gt_transcript_assignments,
            pred_transcript_assignments,
            unassigned_label=unassigned_label,
            min_accuracy=min_transcript_accuracy,
            min_ari=min_transcript_ari,
        )
        sub_passed.append(bool(tx_res["passed"]))

    if has_tma:
        if gt_cores is None or pred_cores is None:
            raise ValueError("Both gt_cores and pred_cores are required")
        tma_res = evaluate_tma_dearray(
            gt_cores,
            pred_cores,
            center_tol_px=center_tol_px,
            center_tol_radius_frac=center_tol_radius_frac,
            min_precision=min_core_precision,
            min_recall=min_core_recall,
            min_missing_sensitivity=min_missing_core_sensitivity,
        )
        sub_passed.append(bool(tma_res["passed"]))

    return {
        "transcript_reassignment": tx_res,
        "tma_dearray": tma_res,
        "passed": all(sub_passed),
    }


# ---------------------------------------------------------------------------
# 5. Performance & Bounded-RAM Profiler + 0-Bit Determinism Check
# ---------------------------------------------------------------------------

def _read_proc_self_rss_mb() -> dict[str, float | None]:
    """Read current VmRSS and peak VmHWM from `/proc/self/status` on Linux."""
    out: dict[str, float | None] = {"vm_rss_mb": None, "vm_hwm_mb": None}
    status_path = Path("/proc/self/status")
    if not status_path.is_file():
        return out
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return out
    for key, field in (("VmRSS", "vm_rss_mb"), ("VmHWM", "vm_hwm_mb")):
        m = re.search(rf"^{key}:\s+(\d+)\s+kB", text, flags=re.MULTILINE)
        if m:
            out[field] = round(int(m.group(1)) / 1024.0, 3)
    return out


def _get_rusage_maxrss_mb(who: int) -> float:
    """Return `resource.getrusage(who).ru_maxrss` converted accurately to MiB."""
    ru = resource.getrusage(who)
    if sys.platform == "darwin":
        return round(float(ru.ru_maxrss) / (1024.0 * 1024.0), 3)
    return round(float(ru.ru_maxrss) / 1024.0, 3)


def canonical_output_sha256(obj: Any) -> str:
    """Compute a 0-bit exact SHA-256 digest of bytes, ndarrays, or nested JSON structures."""
    h = hashlib.sha256()

    def _update(val: Any) -> None:
        if val is None:
            h.update(b"N;")
        elif isinstance(val, bool):
            h.update(b"B1;" if val else b"B0;")
        elif isinstance(val, (int, np.integer)):
            h.update(f"I:{int(val)};".encode("utf-8"))
        elif isinstance(val, (float, np.floating)):
            fval = float(val)
            if math.isnan(fval) or math.isinf(fval):
                raise ValueError(f"Non-finite float encountered during canonical hashing: {fval}")
            # Normalize -0.0 to +0.0 while hashing exact IEEE-754 64-bit representation
            if fval == 0.0:
                fval = 0.0
            h.update(b"F:" + np.float64(fval).tobytes() + b";")
        elif isinstance(val, bytes):
            h.update(f"Y:{len(val)}:".encode("utf-8") + val + b";")
        elif isinstance(val, bytearray):
            h.update(f"Y:{len(val)}:".encode("utf-8") + bytes(val) + b";")
        elif isinstance(val, str):
            enc = val.encode("utf-8")
            h.update(f"S:{len(enc)}:".encode("utf-8") + enc + b";")
        elif isinstance(val, np.ndarray):
            arr = np.ascontiguousarray(val)
            if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
                raise ValueError("Non-finite float encountered in ndarray during canonical hashing")
            header = f"A:{arr.dtype.str}:{arr.shape}:".encode("utf-8")
            h.update(header + arr.tobytes() + b";")
        elif isinstance(val, Mapping):
            h.update(b"D{")
            for k in sorted(val.keys(), key=lambda x: str(x)):
                _update(str(k))
                h.update(b"=>")
                _update(val[k])
            h.update(b"};")
        elif isinstance(val, (list, tuple)):
            h.update(f"L[{len(val)}:".encode("utf-8"))
            for item in val:
                _update(item)
            h.update(b"];")
        else:
            enc = repr(val).encode("utf-8")
            h.update(f"R:{len(enc)}:".encode("utf-8") + enc + b";")

    _update(obj)
    return h.hexdigest()


def benchmark_throughput_and_rss(
    target: Callable[[], Any] | Sequence[str],
    *,
    repeats: int = 3,
    warmup: int = 1,
    items_per_run: int = 1,
    max_rss_mb: float | None = None,
    max_median_ms: float | None = None,
    require_determinism: bool = True,
    timeout_s: int = 180,
    env: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Profile wall-clock latency, peak RSS, and 0-bit SHA-256 determinism across repeated runs.

    Supports both in-process Python callables and external CLI command sequences.
    """
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    if warmup < 0:
        raise ValueError("warmup must be >= 0")
    if items_per_run < 1:
        raise ValueError("items_per_run must be >= 1")
    if require_determinism and repeats < 2:
        raise ValueError("repeats must be >= 2 when require_determinism=True")

    is_callable = callable(target)
    latencies_ms: list[float] = []
    hashes: list[str] = []
    rss_samples_mb: list[float] = []
    exit_codes: list[int] = []
    rss_source = "unknown"

    if is_callable:
        fn = target
        for _ in range(warmup):
            _ = fn()

        proc_before = _read_proc_self_rss_mb()
        for _ in range(repeats):
            t0 = time.perf_counter()
            out = fn()
            dt_ms = (time.perf_counter() - t0) * 1000.0
            latencies_ms.append(round(dt_ms, 4))
            hashes.append(canonical_output_sha256(out))
            proc_now = _read_proc_self_rss_mb()
            if proc_now["vm_rss_mb"] is not None:
                rss_samples_mb.append(float(proc_now["vm_rss_mb"]))

        proc_after = _read_proc_self_rss_mb()
        rusage_mb = _get_rusage_maxrss_mb(resource.RUSAGE_SELF)
        if proc_after["vm_hwm_mb"] is not None:
            peak_rss_mb = max(float(proc_after["vm_hwm_mb"]), rusage_mb)
            rss_source = "proc_self_status_VmHWM+rusage_self"
        else:
            peak_rss_mb = rusage_mb
            rss_source = "rusage_self"
        subprocess_ok = True
        mode = "callable"
        extra_rss = {
            "vm_rss_before_mb": proc_before["vm_rss_mb"],
            "vm_rss_after_mb": proc_after["vm_rss_mb"],
            "vm_hwm_mb": proc_after["vm_hwm_mb"],
            "rusage_self_maxrss_mb": rusage_mb,
        }
    else:
        cmd = [str(c) for c in target]
        if not cmd:
            raise ValueError("Subprocess command sequence must be non-empty")
        run_env = os.environ.copy()
        if env:
            run_env.update({str(k): str(v) for k, v in env.items()})
        time_bin = Path("/usr/bin/time")
        use_gnu_time = time_bin.is_file() and os.access(time_bin, os.X_OK)
        rss_source = "usr_bin_time_v" if use_gnu_time else "rusage_children"

        def _exec_once() -> tuple[int, float, bytes, float | None]:
            full_cmd = ([str(time_bin), "-v"] + cmd) if use_gnu_time else cmd
            t0 = time.perf_counter()
            proc = subprocess.run(
                full_cmd,
                capture_output=True,
                timeout=timeout_s,
                env=run_env,
            )
            dt_ms = (time.perf_counter() - t0) * 1000.0
            rss_val: float | None = None
            if use_gnu_time:
                stderr_txt = proc.stderr.decode("utf-8", errors="replace")
                m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", stderr_txt)
                if m:
                    rss_val = round(int(m.group(1)) / 1024.0, 3)
            if rss_val is None:
                rss_val = _get_rusage_maxrss_mb(resource.RUSAGE_CHILDREN)
            return proc.returncode, dt_ms, proc.stdout, rss_val

        for _ in range(warmup):
            _exec_once()

        for _ in range(repeats):
            rc, dt_ms, stdout_bytes, rss_val = _exec_once()
            exit_codes.append(rc)
            latencies_ms.append(round(dt_ms, 4))
            hashes.append(canonical_output_sha256({"exit": rc, "stdout": stdout_bytes}))
            if rss_val is not None:
                rss_samples_mb.append(float(rss_val))

        peak_rss_mb = max(rss_samples_mb) if rss_samples_mb else _get_rusage_maxrss_mb(resource.RUSAGE_CHILDREN)
        subprocess_ok = all(rc == 0 for rc in exit_codes)
        mode = "subprocess"
        extra_rss = {
            "exit_codes": exit_codes,
        }

    median_ms = float(statistics.median(latencies_ms))
    mean_ms = float(statistics.fmean(latencies_ms))
    min_ms = float(min(latencies_ms))
    max_ms = float(max(latencies_ms))
    p95_ms = percentile(latencies_ms, 95)
    throughput = (float(items_per_run) / (median_ms / 1000.0)) if median_ms > 0.0 else float("inf")

    unique_hashes = len(set(hashes))
    zero_bit_deterministic = (unique_hashes == 1) and (len(hashes) >= 2)
    det_gate_ok = zero_bit_deterministic if require_determinism else True
    rss_gate_ok = True if max_rss_mb is None else (peak_rss_mb <= float(max_rss_mb))
    lat_gate_ok = True if max_median_ms is None else (median_ms <= float(max_median_ms))
    passed = bool(subprocess_ok and det_gate_ok and rss_gate_ok and lat_gate_ok)

    return {
        "mode": mode,
        "warmup_runs": int(warmup),
        "timed_repeats": int(repeats),
        "items_per_run": int(items_per_run),
        "latencies_ms": latencies_ms,
        "median_ms": round(median_ms, 4),
        "mean_ms": round(mean_ms, 4),
        "min_ms": round(min_ms, 4),
        "max_ms": round(max_ms, 4),
        "p95_ms": p95_ms,
        "throughput_items_per_s": round(throughput, 4) if math.isfinite(throughput) else None,
        "peak_rss_mb": round(float(peak_rss_mb), 3),
        "rss_samples_mb": rss_samples_mb,
        "rss_source": rss_source,
        "output_sha256_hashes": hashes,
        "unique_output_hashes": unique_hashes,
        "zero_bit_deterministic": zero_bit_deterministic,
        "gates": {
            "determinism_gate_passed": det_gate_ok,
            "rss_gate_passed": rss_gate_ok,
            "max_rss_mb": max_rss_mb,
            "latency_gate_passed": lat_gate_ok,
            "max_median_ms": max_median_ms,
            "subprocess_exit_zero": subprocess_ok,
        },
        "passed": passed,
        **extra_rss,
    }


# ---------------------------------------------------------------------------
# Verdict Builder & Self-Test Runner
# ---------------------------------------------------------------------------

def build_sota_verdict(
    checks: Sequence[dict[str, Any]],
    sections: Mapping[str, Any],
    *,
    pixelogy_version: str = "0.4.0-dev",
    hardware: str | None = None,
    protocol_summary: str | None = None,
) -> dict[str, Any]:
    """Assemble an audited JSON verdict matching `audited_benchmark_data.json` & `pillar1_phantoms.py`."""
    check_list = list(checks)
    total = len(check_list)
    passed = sum(1 for c in check_list if bool(c.get("passed")))
    latencies = [float(c["latency_ms"]) for c in check_list if c.get("latency_ms") is not None]
    hw = hardware or f"{platform.system()} {platform.machine()} CPU"

    payload: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pixelogy_version": pixelogy_version,
        "pixelogy_git_commit": git_head_sha(),
        "hardware": hw,
        "protocol_summary": protocol_summary
        or (
            "100% locally measured with strict zero-leakage held-out splits, "
            "exact analytical evaluators, bounded-RAM checks, 0-bit determinism, "
            "and zero borrowed literature values."
        ),
        "summary": {
            "total_checks": total,
            "passed_checks": passed,
            "failed_checks": total - passed,
            "pass_rate_pct": round((passed / max(1, total)) * 100.0, 2),
            "latency_ms_p50": percentile(latencies, 50),
            "latency_ms_p95": percentile(latencies, 95),
            "nan_or_inf_detected": has_nan_or_inf(dict(sections)),
        },
        "sections": dict(sections),
        "checks": check_list,
    }
    return payload


def run_analytical_self_test(out_path: Path | None = None) -> dict[str, Any]:
    """Execute a fast, deterministic analytical self-verification across all 5 evaluators."""
    checks: list[dict[str, Any]] = []
    sections: dict[str, Any] = {}

    # 1. 2D + 3D instance segmentation exact identity + blank well check
    t0 = time.perf_counter()
    gt2d = np.zeros((32, 32), dtype=np.uint16)
    gt2d[4:12, 4:12] = 1
    gt2d[18:26, 18:26] = 2
    blank2d = np.zeros((32, 32), dtype=np.uint16)
    seg2d = evaluate_instance_segmentation(
        [gt2d, gt2d],
        [gt2d, gt2d],
        blank_well_preds=[blank2d],
        sample_ids=["eval_fov_0", "eval_fov_1"],
        train_ids=["train_fov_0"],
    )
    gt3d = np.zeros((8, 16, 16), dtype=np.uint16)
    gt3d[1:5, 2:6, 2:6] = 1
    gt3d[3:7, 9:13, 9:13] = 2
    seg3d = evaluate_instance_segmentation(gt3d, gt3d)
    ms1 = (time.perf_counter() - t0) * 1000.0
    ok1 = (
        seg2d["ap_50"] == 1.0
        and seg2d["ap_75"] == 1.0
        and seg2d["map_50_95"] == 1.0
        and seg2d["pq"] == 1.0
        and seg2d["blank_well_fp"] == 0
        and seg3d["map_50_95"] == 1.0
        and seg3d["pq"] == 1.0
    )
    sections["instance_segmentation"] = {"seg_2d": seg2d, "seg_3d": seg3d}
    checks.append(
        make_check(
            "SOTA_1_instance_seg_2d_3d",
            "B_C_instance_seg",
            "evaluate_instance_segmentation",
            "T0",
            ok1,
            {"ap_50_2d": seg2d["ap_50"], "map_50_95_3d": seg3d["map_50_95"], "blank_well_fp": seg2d["blank_well_fp"]},
            "AP@0.5 == AP@0.75 == mAP == PQ == 1.0, blank_well_fp == 0",
            latency_ms=ms1,
            dataset="analytical_2d_3d_identity",
        )
    )

    # 2. 4D CTC tracking with exact mitosis
    t0 = time.perf_counter()
    f0 = np.zeros((16, 16), dtype=np.uint16)
    f0[4:10, 4:10] = 1
    f1 = np.zeros((16, 16), dtype=np.uint16)
    f1[2:6, 2:6] = 2
    f1[10:14, 10:14] = 3
    tracks = {1: {"parent": 0}, 2: {"parent": 1}, 3: {"parent": 1}}
    ctc = evaluate_ctc_tracking([f0, f1], [f0, f1], gt_tracks=tracks, pred_tracks=tracks)
    ms2 = (time.perf_counter() - t0) * 1000.0
    ok2 = ctc["det"] == 1.0 and ctc["tra"] == 1.0 and ctc["mit_f1"] == 1.0
    sections["ctc_tracking_4d"] = ctc
    checks.append(
        make_check(
            "SOTA_2_ctc_tracking_mitosis",
            "G_4d_tracking",
            "evaluate_ctc_tracking",
            "T0",
            ok2,
            {"det": ctc["det"], "tra": ctc["tra"], "mit_f1": ctc["mit_f1"]},
            "DET == TRA == MIT_F1 == 1.0",
            latency_ms=ms2,
            dataset="analytical_ctc_mitosis",
        )
    )

    # 3. Few-shot 5-cell domain adaptation
    t0 = time.perf_counter()
    base_pred = np.zeros_like(gt2d)
    base_pred[4:12, 4:12] = 1  # misses 1 of 2 cells -> F1=2/3=0.6667; adapted finds both -> F1=1.0 (+33.33 pp)
    fs = evaluate_fewshot_adaptation(
        [gt2d],
        [base_pred],
        [gt2d],
        support_fov_ids=["support_fov_0"],
        unseen_fov_ids=["unseen_fov_0"],
        n_proofread_cells=5,
        adaptation_latency_s=0.15,
    )
    ms3 = (time.perf_counter() - t0) * 1000.0
    sections["fewshot_adaptation"] = fs
    checks.append(
        make_check(
            "SOTA_3_fewshot_adaptation",
            "F_fewshot",
            "evaluate_fewshot_adaptation",
            "T0",
            bool(fs["passed"]),
            {"f1_delta_pp": fs["f1_delta_pp"], "adaptation_latency_s": fs["adaptation_latency_s"]},
            "5-cell disjoint split, f1_delta_pp >= +15.0, latency < 3.0s",
            latency_ms=ms3,
            dataset="analytical_fewshot_5cell",
        )
    )

    # 4. Spatial transcript reassignment + TMA de-array
    t0 = time.perf_counter()
    tx_gt = np.array([1, 1, 1, 2, 2, 2, 0, 0], dtype=np.int64)
    tx_pr = np.array([7, 7, 7, 9, 9, 9, 0, 0], dtype=np.int64)
    gt_cores = [
        {"row": 0, "col": 0, "present": True, "cx": 50.0, "cy": 50.0, "radius": 20.0},
        {"row": 0, "col": 1, "present": False, "cx": 150.0, "cy": 50.0, "radius": 20.0},
        {"row": 1, "col": 0, "present": True, "cx": 50.0, "cy": 150.0, "radius": 20.0},
        {"row": 1, "col": 1, "present": True, "cx": 150.0, "cy": 150.0, "radius": 20.0},
    ]
    sp_tma = evaluate_spatial_and_tma(
        gt_transcript_assignments=tx_gt,
        pred_transcript_assignments=tx_pr,
        gt_cores=gt_cores,
        pred_cores=[c for c in gt_cores if c["present"]],
    )
    ms4 = (time.perf_counter() - t0) * 1000.0
    sections["spatial_and_tma"] = sp_tma
    checks.append(
        make_check(
            "SOTA_4_spatial_and_tma",
            "E_spatial_tma",
            "evaluate_spatial_and_tma",
            "T0",
            bool(sp_tma["passed"]),
            {
                "ari": sp_tma["transcript_reassignment"]["ari"],
                "core_f1": sp_tma["tma_dearray"]["core_f1"],
                "missing_core_sensitivity": sp_tma["tma_dearray"]["missing_core_sensitivity"],
            },
            "ARI == 1.0, core F1 == 1.0, missing_core_sensitivity == 1.0",
            latency_ms=ms4,
            dataset="analytical_spatial_tma",
        )
    )

    # 5. Performance & Bounded-RAM Profiler + 0-bit determinism
    t0 = time.perf_counter()
    prof = benchmark_throughput_and_rss(
        lambda: np.arange(1024, dtype=np.float32) * np.float32(0.5),
        repeats=3,
        warmup=1,
        items_per_run=1024,
        max_rss_mb=4096.0,
        max_median_ms=1000.0,
        require_determinism=True,
    )
    ms5 = (time.perf_counter() - t0) * 1000.0
    sections["performance_and_rss"] = prof
    checks.append(
        make_check(
            "SOTA_5_perf_rss_determinism",
            "pillar6_performance",
            "benchmark_throughput_and_rss",
            "T0",
            bool(prof["passed"]),
            {
                "median_ms": prof["median_ms"],
                "peak_rss_mb": prof["peak_rss_mb"],
                "zero_bit_deterministic": prof["zero_bit_deterministic"],
            },
            "zero_bit_deterministic == True and bounded RSS",
            latency_ms=ms5,
            dataset="analytical_deterministic_kernel",
        )
    )

    verdict = build_sota_verdict(checks, sections)
    if out_path is not None:
        write_verdict(out_path, verdict)
    return verdict


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pixelogy Grand Plan Zero-Leakage SOTA V&V Evaluation Harness"
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run fast analytical self-verification across all 5 evaluators",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_VERDICTS / "grandplan_sota_vv.json",
        help="Output JSON verdict file path",
    )
    args = parser.parse_args()

    if args.self_test:
        verdict = run_analytical_self_test(args.out)
        s = verdict["summary"]
        print(
            f"Grand Plan SOTA V&V self-test: {s['passed_checks']}/{s['total_checks']} passed "
            f"({s['pass_rate_pct']}%) -> {args.out}",
            flush=True,
        )
        return 0 if s["failed_checks"] == 0 else 1

    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
