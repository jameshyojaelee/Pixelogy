#!/usr/bin/env python3
"""Comprehensive analytical unit tests for `scripts/vv/eval_grandplan_sota.py`."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts.vv.eval_grandplan_sota import (
    SCHEMA_VERSION,
    adjusted_rand_index,
    assign_transcripts_from_mask,
    benchmark_throughput_and_rss,
    canonical_output_sha256,
    evaluate_ctc_tracking,
    evaluate_fewshot_adaptation,
    evaluate_instance_segmentation,
    evaluate_spatial_and_tma,
    evaluate_tma_dearray,
    evaluate_transcript_reassignment,
    run_analytical_self_test,
)


# ---------------------------------------------------------------------------
# 1. 2D & 3D Instance Segmentation Tests
# ---------------------------------------------------------------------------

def test_instance_seg_2d_perfect_permuted_labels() -> None:
    gt = np.zeros((32, 32), dtype=np.uint16)
    gt[2:10, 2:10] = 1
    gt[14:24, 14:24] = 2

    # Non-contiguous permuted IDs must still yield exact 1.0 across all metrics
    pred = np.zeros((32, 32), dtype=np.int32)
    pred[2:10, 2:10] = 99
    pred[14:24, 14:24] = 7

    res = evaluate_instance_segmentation(gt, pred)
    assert res["ndim"] == 2
    assert res["ap_50"] == pytest.approx(1.0)
    assert res["ap_75"] == pytest.approx(1.0)
    assert res["map_50_95"] == pytest.approx(1.0)
    assert res["pq"] == pytest.approx(1.0)
    assert res["sq"] == pytest.approx(1.0)
    assert res["rq"] == pytest.approx(1.0)
    assert res["f1_50"] == pytest.approx(1.0)
    assert res["f1_75"] == pytest.approx(1.0)
    assert res["aji"] == pytest.approx(1.0)
    assert res["binary_dice"] == pytest.approx(1.0)
    assert res["blank_well_fp"] == 0


def test_instance_seg_2d_shifted_box_exact_analytical_iou() -> None:
    # 10x10 box shifted by 2 px along X -> inter=80, union=120, IoU=2/3=0.666667
    # Matches thresholds 0.50, 0.55, 0.60, 0.65 (4/10 thresholds) -> mAP@[0.5:0.95] == 0.4
    gt = np.zeros((20, 20), dtype=np.uint16)
    gt[4:14, 4:14] = 1
    pred = np.zeros((20, 20), dtype=np.uint16)
    pred[4:14, 6:16] = 1

    res = evaluate_instance_segmentation(gt, pred)
    assert res["ap_50"] == pytest.approx(1.0)
    assert res["ap_75"] == pytest.approx(0.0)
    assert res["map_50_95"] == pytest.approx(0.4, abs=1e-6)
    assert res["f1_50"] == pytest.approx(1.0)
    assert res["sq"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res["rq"] == pytest.approx(1.0)
    assert res["pq"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res["aji"] == pytest.approx(2.0 / 3.0, abs=1e-6)


def test_instance_seg_3d_perfect_and_shifted_cube() -> None:
    gt = np.zeros((10, 12, 12), dtype=np.uint16)
    gt[2:6, 3:7, 3:7] = 1  # 4x4x4 = 64 voxels
    res_perf = evaluate_instance_segmentation(gt, gt)
    assert res_perf["ndim"] == 3
    assert res_perf["map_50_95"] == pytest.approx(1.0)
    assert res_perf["pq"] == pytest.approx(1.0)

    # Shift by 1 voxel in Z -> inter=48, union=80, IoU=0.60 exactly
    # Matches 0.50, 0.55, 0.60 (3/10 thresholds) -> mAP == 0.30
    pred = np.zeros_like(gt)
    pred[3:7, 3:7, 3:7] = 5
    res_shift = evaluate_instance_segmentation(gt, pred)
    assert res_shift["ap_50"] == pytest.approx(1.0)
    assert res_shift["ap_75"] == pytest.approx(0.0)
    assert res_shift["map_50_95"] == pytest.approx(0.3, abs=1e-6)
    assert res_shift["sq"] == pytest.approx(0.6, abs=1e-6)
    assert res_shift["pq"] == pytest.approx(0.6, abs=1e-6)


def test_instance_seg_split_and_merge_errors_exact() -> None:
    # Split: 1 GT (10x10=100) split into two 10x5 halves (IoU=0.5 each)
    # At 0.5: TP=1, FP=1, FN=0 -> AP@0.5=0.5, F1@0.5=2/3, SQ=0.5, PQ=1/3; at >=0.55: TP=0 -> mAP=0.05
    gt_split = np.zeros((16, 16), dtype=np.uint16)
    gt_split[2:12, 2:12] = 1
    pred_split = np.zeros((16, 16), dtype=np.uint16)
    pred_split[2:12, 2:7] = 1
    pred_split[2:12, 7:12] = 2

    res_split = evaluate_instance_segmentation(gt_split, pred_split)
    assert res_split["ap_50"] == pytest.approx(0.5, abs=1e-6)
    assert res_split["ap_75"] == pytest.approx(0.0)
    assert res_split["map_50_95"] == pytest.approx(0.05, abs=1e-6)
    assert res_split["f1_50"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res_split["sq"] == pytest.approx(0.5, abs=1e-6)
    assert res_split["pq"] == pytest.approx(1.0 / 3.0, abs=1e-6)

    # Merge: 2 GT (10x5=50 each) merged into 1 pred (10x10=100, IoU=0.5 with each)
    # At 0.5: TP=1, FP=0, FN=1 -> AP@0.5=0.5, F1@0.5=2/3, SQ=0.5, PQ=1/3, mAP=0.05
    res_merge = evaluate_instance_segmentation(pred_split, gt_split)
    assert res_merge["ap_50"] == pytest.approx(0.5, abs=1e-6)
    assert res_merge["map_50_95"] == pytest.approx(0.05, abs=1e-6)
    assert res_merge["f1_50"] == pytest.approx(2.0 / 3.0, abs=1e-6)
    assert res_merge["pq"] == pytest.approx(1.0 / 3.0, abs=1e-6)


def test_instance_seg_threshold_gated_hungarian_avoids_subthreshold_steal() -> None:
    # Construct 2 GT & 2 Pred where naive Hungarian on -IoU fails:
    #   GT1: 100 px (row 0, 0..99), GT2: 100 px (row 1, 0..99)
    #   P1: 80 px on GT1 + 60 px on GT2 (|P1|=140)
    #     IoU(GT1, P1) = 80/160 = 0.50, IoU(GT2, P1) = 60/180 = 0.3333
    #   P2: 20 px on GT1 (|P2|=20)
    #     IoU(GT1, P2) = 20/100 = 0.20, IoU(GT2, P2) = 0.00
    # Naive Hungarian picks (GT1-P2, GT2-P1) with sum 0.5333 > 0.50 -> 0 TP at 0.5!
    # Threshold-gated Hungarian MUST pick (GT1-P1) -> 1 TP at 0.5!
    gt = np.zeros((4, 100), dtype=np.uint16)
    pred = np.zeros((4, 100), dtype=np.uint16)
    gt[0, 0:100] = 1
    gt[1, 0:100] = 2
    pred[0, 0:80] = 1
    pred[1, 0:60] = 1
    pred[0, 80:100] = 2

    res = evaluate_instance_segmentation(gt, pred)
    assert res["pooled"]["tp_50"] == 1
    assert res["ap_50"] == pytest.approx(1.0 / 3.0, abs=1e-6)
    assert res["sq"] == pytest.approx(0.5, abs=1e-6)


def test_instance_seg_cohort_pearson_r_blank_well_and_zero_leakage() -> None:
    gts = []
    prs = []
    for n_obj in (1, 2, 3, 4):
        g = np.zeros((32, 32), dtype=np.uint16)
        for k in range(n_obj):
            y0 = 2 + k * 7
            g[y0 : y0 + 5, 4:10] = k + 1
        gts.append(g)
        prs.append(g.copy())

    bw_clean = np.zeros((16, 16), dtype=np.uint16)
    bw_noisy = np.zeros((16, 16), dtype=np.uint16)
    bw_noisy[2:5, 2:5] = 1
    bw_noisy[8:11, 8:11] = 2

    res = evaluate_instance_segmentation(
        gts,
        prs,
        blank_well_preds=[bw_clean, bw_noisy],
        sample_ids=["e1", "e2", "e3", "e4"],
        train_ids=["t1", "t2"],
    )
    assert res["pearson_r"] == pytest.approx(1.0)
    assert res["blank_well_fp"] == 2
    assert res["n_blank_wells"] == 2
    assert res["ap_50"] == pytest.approx(1.0)
    assert res["zero_leakage_split"]["checked"] is True

    # Leakage must raise ValueError
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        evaluate_instance_segmentation(
            gts,
            prs,
            sample_ids=["e1", "e2", "e3", "t1"],
            train_ids=["t1", "t2"],
        )


# ---------------------------------------------------------------------------
# 2. 4D Cell Tracking Challenge (CTC) Tests (DET, TRA, MIT_F1)
# ---------------------------------------------------------------------------

def _make_box_frame(shape: tuple[int, ...], boxes: list[tuple[int, tuple[slice, ...]]]) -> np.ndarray:
    arr = np.zeros(shape, dtype=np.uint16)
    for lid, slc in boxes:
        arr[slc] = lid
    return arr


def test_ctc_tracking_4d_perfect_mitosis() -> None:
    # 3 frames of 3D volumes (Z=4, Y=16, X=16): cell 1 moves, then divides into 2 & 3 at frame 2
    f0 = _make_box_frame((4, 16, 16), [(1, (slice(1, 3), slice(4, 10), slice(4, 10)))])
    f1 = _make_box_frame((4, 16, 16), [(1, (slice(1, 3), slice(5, 11), slice(5, 11)))])
    f2 = _make_box_frame(
        (4, 16, 16),
        [
            (2, (slice(1, 3), slice(2, 6), slice(2, 6))),
            (3, (slice(1, 3), slice(10, 14), slice(10, 14))),
        ],
    )
    # Use CTC (L, B, E, P) tuple syntax for GT and dict syntax for pred (permuted IDs!)
    gt_tracks = [(1, 0, 1, 0), (2, 2, 2, 1), (3, 2, 2, 1)]
    p0 = _make_box_frame((4, 16, 16), [(10, (slice(1, 3), slice(4, 10), slice(4, 10)))])
    p1 = _make_box_frame((4, 16, 16), [(10, (slice(1, 3), slice(5, 11), slice(5, 11)))])
    p2 = _make_box_frame(
        (4, 16, 16),
        [
            (20, (slice(1, 3), slice(2, 6), slice(2, 6))),
            (30, (slice(1, 3), slice(10, 14), slice(10, 14))),
        ],
    )
    pred_tracks = {10: {"parent": 0}, 20: {"parent": 10}, 30: {"parent": 10}}

    res = evaluate_ctc_tracking([f0, f1, f2], [p0, p1, p2], gt_tracks=gt_tracks, pred_tracks=pred_tracks)
    assert res["ndim_spatial"] == 3
    assert res["det"] == pytest.approx(1.0)
    assert res["tra"] == pytest.approx(1.0)
    assert res["mit_f1"] == pytest.approx(1.0)
    assert res["aogm"] == pytest.approx(0.0)
    assert res["counts"]["gt_nodes"] == 4
    assert res["counts"]["gt_edges"] == 3


def test_ctc_tracking_exact_aogm_swap_merge_and_semantic_error() -> None:
    # 2 cells across 3 frames -> 6 GT nodes, 4 GT edges -> AOGM_D0 = 60, AOGM_0 = 60 + 6 = 66
    b1 = (slice(2, 6), slice(2, 6))
    b2 = (slice(10, 14), slice(10, 14))
    gt = [
        _make_box_frame((16, 16), [(1, b1), (2, b2)]),
        _make_box_frame((16, 16), [(1, b1), (2, b2)]),
        _make_box_frame((16, 16), [(1, b1), (2, b2)]),
    ]

    # Case A: Track ID swap at frame 2 -> NS=0, FN=0, FP=0, ED=2, EA=2, EC=0 -> AOGM = 2*1 + 2*1.5 = 5
    pred_swap = [
        _make_box_frame((16, 16), [(1, b1), (2, b2)]),
        _make_box_frame((16, 16), [(1, b1), (2, b2)]),
        _make_box_frame((16, 16), [(2, b1), (1, b2)]),
    ]
    res_swap = evaluate_ctc_tracking(gt, pred_swap)
    assert res_swap["det"] == pytest.approx(1.0)
    assert res_swap["counts"]["ed"] == 2
    assert res_swap["counts"]["ea"] == 2
    assert res_swap["aogm"] == pytest.approx(5.0)
    assert res_swap["tra"] == pytest.approx(1.0 - 5.0 / 66.0, abs=1e-6)

    # Case B1: Merge both cells in frame 1 while cell 2 keeps ID 2 across frames 0->2 (gap-bridging edge)
    # NS=1 (cost 5), EA=4 (cost 6), ED=1 for gap edge (0,2)->(2,2) (cost 1) -> AOGM = 12
    merged_f1 = np.zeros((16, 16), dtype=np.uint16)
    merged_f1[b1] = 1
    merged_f1[b2] = 1
    pred_merge_gap = [gt[0].copy(), merged_f1, gt[2].copy()]
    res_merge_gap = evaluate_ctc_tracking(gt, pred_merge_gap)
    assert res_merge_gap["counts"]["ns"] == 1
    assert res_merge_gap["counts"]["fn"] == 0
    assert res_merge_gap["counts"]["fp"] == 0
    assert res_merge_gap["counts"]["ea"] == 4
    assert res_merge_gap["counts"]["ed"] == 1
    assert res_merge_gap["det"] == pytest.approx(1.0 - 5.0 / 60.0, abs=1e-6)
    assert res_merge_gap["tra"] == pytest.approx(1.0 - 12.0 / 66.0, abs=1e-6)

    # Case B2: Same merge without gap-bridging edge (reappearing cell gets new ID 3 in frame 2)
    # NS=1 (cost 5), EA=4 (cost 6), ED=0 -> AOGM = 11
    f2_new_id = _make_box_frame((16, 16), [(1, b1), (3, b2)])
    res_merge_nogap = evaluate_ctc_tracking(gt, [gt[0].copy(), merged_f1, f2_new_id])
    assert res_merge_nogap["counts"]["ns"] == 1
    assert res_merge_nogap["counts"]["ea"] == 4
    assert res_merge_nogap["counts"]["ed"] == 0
    assert res_merge_nogap["det"] == pytest.approx(1.0 - 5.0 / 60.0, abs=1e-6)
    assert res_merge_nogap["tra"] == pytest.approx(1.0 - 11.0 / 66.0, abs=1e-6)

    # Case C: Wrong edge semantic (EC=1): GT has division 1->2 from f0 to f1, pred has continuation 1->1
    gt_sem = [
        _make_box_frame((16, 16), [(1, b1)]),
        _make_box_frame((16, 16), [(2, b1)]),
    ]
    pred_sem = [
        _make_box_frame((16, 16), [(1, b1)]),
        _make_box_frame((16, 16), [(1, b1)]),
    ]
    res_sem = evaluate_ctc_tracking(
        gt_sem,
        pred_sem,
        gt_tracks={1: {"parent": 0}, 2: {"parent": 1}},
        pred_tracks={1: {"parent": 0}},
    )
    assert res_sem["counts"]["ec"] == 1
    assert res_sem["counts"]["ed"] == 0
    assert res_sem["counts"]["ea"] == 0
    assert res_sem["aogm"] == pytest.approx(1.0)
    assert res_sem["tra"] == pytest.approx(1.0 - 1.0 / 21.5, abs=1e-6)


def test_ctc_mitosis_tolerance_plus_minus_one_and_daughter_bijection() -> None:
    par = (slice(5, 11), slice(5, 11))
    d1 = (slice(2, 6), slice(2, 6))
    d2 = (slice(10, 14), slice(10, 14))
    other = (slice(2, 6), slice(10, 14))

    # GT divides at t_div = 2 (parent on frames 0,1; daughters on frames 2,3,4)
    gt_frames = [
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
    ]
    gt_tracks = {1: 0, 2: 1, 3: 1}

    # Predicted 1 frame early (t_div = 1): within +-1 tolerance -> MIT_F1 == 1.0
    pred_early = [
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
    ]
    res_early = evaluate_ctc_tracking(gt_frames, pred_early, gt_tracks=gt_tracks, pred_tracks=gt_tracks)
    assert res_early["mit_f1"] == pytest.approx(1.0)
    assert res_early["matched_mitoses"][0]["frame_delta"] == -1

    # Predicted 1 frame late (t_div = 3): within +-1 tolerance -> MIT_F1 == 1.0
    pred_late = [
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
    ]
    res_late = evaluate_ctc_tracking(gt_frames, pred_late, gt_tracks=gt_tracks, pred_tracks=gt_tracks)
    assert res_late["mit_f1"] == pytest.approx(1.0)
    assert res_late["matched_mitoses"][0]["frame_delta"] == 1

    # Predicted 2 frames late (t_div = 4): OUTSIDE +-1 tolerance -> MIT_F1 == 0.0
    pred_too_late = [
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2)]),
    ]
    res_too_late = evaluate_ctc_tracking(gt_frames, pred_too_late, gt_tracks=gt_tracks, pred_tracks=gt_tracks)
    assert res_too_late["mit_f1"] == pytest.approx(0.0)
    assert res_too_late["mit_fp"] == 1
    assert res_too_late["mit_fn"] == 1

    # Wrong second daughter (only 1 of 2 daughters matches) -> MIT_F1 == 0.0
    pred_wrong_d2 = [
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(1, par)]),
        _make_box_frame((16, 16), [(2, d1), (3, other)]),
        _make_box_frame((16, 16), [(2, d1), (3, other)]),
        _make_box_frame((16, 16), [(2, d1), (3, other)]),
    ]
    res_wrong = evaluate_ctc_tracking(gt_frames, pred_wrong_d2, gt_tracks=gt_tracks, pred_tracks=gt_tracks)
    assert res_wrong["mit_f1"] == pytest.approx(0.0)

    # 1 true mitosis + 1 spurious FP mitosis -> precision=0.5, recall=1.0, MIT_F1=2/3
    extra_par = (slice(0, 2), slice(12, 16))
    extra_d1 = (slice(0, 2), slice(12, 14))
    extra_d2 = (slice(0, 2), slice(14, 16))
    pred_with_fp_mit = [
        _make_box_frame((16, 16), [(1, par), (10, extra_par)]),
        _make_box_frame((16, 16), [(1, par), (10, extra_par)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2), (11, extra_d1), (12, extra_d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2), (11, extra_d1), (12, extra_d2)]),
        _make_box_frame((16, 16), [(2, d1), (3, d2), (11, extra_d1), (12, extra_d2)]),
    ]
    pred_tracks_fp = {1: 0, 2: 1, 3: 1, 10: 0, 11: 10, 12: 10}
    res_fp_mit = evaluate_ctc_tracking(
        gt_frames, pred_with_fp_mit, gt_tracks=gt_tracks, pred_tracks=pred_tracks_fp
    )
    assert res_fp_mit["mit_tp"] == 1
    assert res_fp_mit["mit_fp"] == 1
    assert res_fp_mit["mit_fn"] == 0
    assert res_fp_mit["mit_precision"] == pytest.approx(0.5)
    assert res_fp_mit["mit_recall"] == pytest.approx(1.0)
    assert res_fp_mit["mit_f1"] == pytest.approx(2.0 / 3.0, abs=1e-6)


def test_instance_seg_parity_with_common_compute_instance_metrics() -> None:
    from scripts.vv.common import compute_instance_metrics

    gt = np.zeros((32, 32), dtype=np.uint16)
    gt[2:10, 2:10] = 1
    gt[2:10, 16:24] = 2
    gt[18:26, 2:10] = 3

    pred = np.zeros((32, 32), dtype=np.uint16)
    pred[2:10, 3:11] = 10  # shifted match (IoU = 56/72 = 7/9)
    pred[2:10, 16:24] = 20  # exact match (IoU = 1.0)
    pred[18:24, 18:24] = 30  # FP

    ref = compute_instance_metrics(gt, pred)
    got = evaluate_instance_segmentation(gt, pred)
    for key in ("ap_50", "f1_50", "f1_75", "pq", "sq", "rq", "aji", "binary_dice"):
        assert got[key] == pytest.approx(ref[key], abs=1e-6), f"mismatch on {key}"


# ---------------------------------------------------------------------------
# 3. Few-Shot Domain Adaptation Tests
# ---------------------------------------------------------------------------

def test_fewshot_adaptation_gates_and_zero_leakage() -> None:
    gt = np.zeros((32, 32), dtype=np.uint16)
    gt[2:8, 2:8] = 1
    gt[2:8, 18:24] = 2
    gt[18:24, 2:8] = 3
    gt[18:24, 18:24] = 4

    # Baseline finds 2/4 cells -> F1 = 2*2/(2*2+0+2) = 2/3 = 0.666667
    base = np.zeros_like(gt)
    base[2:8, 2:8] = 1
    base[2:8, 18:24] = 2

    # Adapted finds all 4/4 cells -> F1 = 1.0 -> delta = +33.3333 pp (>= +15 pp)
    res_ok = evaluate_fewshot_adaptation(
        [gt],
        [base],
        [gt],
        support_fov_ids=["sup_0"],
        unseen_fov_ids=["unseen_0"],
        n_proofread_cells=5,
        adaptation_latency_s=0.85,
    )
    assert res_ok["passed"] is True
    assert res_ok["f1_delta_pp"] == pytest.approx(100.0 / 3.0, abs=1e-3)
    assert res_ok["gates"]["f1_delta_gate_passed"] is True
    assert res_ok["gates"]["latency_gate_passed"] is True
    assert res_ok["gates"]["proofread_budget_passed"] is True

    # Latency gate failure (>= 3.0 s)
    res_slow = evaluate_fewshot_adaptation(
        [gt],
        [base],
        [gt],
        support_fov_ids=["sup_0"],
        unseen_fov_ids=["unseen_0"],
        n_proofread_cells=5,
        adaptation_latency_s=3.0,
    )
    assert res_slow["passed"] is False
    assert res_slow["gates"]["latency_gate_passed"] is False

    # F1 delta gate failure: baseline finds 3/4 (F1=6/7=0.857143), adapted finds 4/4 (1.0) -> +14.2857 pp < 15 pp
    base3 = base.copy()
    base3[18:24, 2:8] = 3
    res_small_gain = evaluate_fewshot_adaptation(
        [gt],
        [base3],
        [gt],
        support_fov_ids=["sup_0"],
        unseen_fov_ids=["unseen_0"],
        n_proofread_cells=5,
        adaptation_latency_s=0.5,
    )
    assert res_small_gain["passed"] is False
    assert res_small_gain["gates"]["f1_delta_gate_passed"] is False
    assert res_small_gain["f1_delta_pp"] == pytest.approx((1.0 - 6.0 / 7.0) * 100.0, abs=1e-3)

    # Proofread cell budget violation (6 != 5)
    res_budget = evaluate_fewshot_adaptation(
        [gt],
        [base],
        [gt],
        support_fov_ids=["sup_0"],
        unseen_fov_ids=["unseen_0"],
        n_proofread_cells=6,
        adaptation_latency_s=0.5,
    )
    assert res_budget["passed"] is False
    assert res_budget["gates"]["proofread_budget_passed"] is False

    # Zero-leakage FOV overlap MUST raise ValueError
    with pytest.raises(ValueError, match="Zero-leakage violation"):
        evaluate_fewshot_adaptation(
            [gt],
            [base],
            [gt],
            support_fov_ids=["fov_shared"],
            unseen_fov_ids=["fov_shared"],
            n_proofread_cells=5,
            adaptation_latency_s=0.5,
        )

    # Live callable timing mode
    res_live = evaluate_fewshot_adaptation(
        [gt],
        [base],
        support_fov_ids=["sup_0"],
        unseen_fov_ids=["unseen_0"],
        n_proofread_cells=5,
        adapt_and_predict_fn=lambda: [gt],
    )
    assert res_live["passed"] is True
    assert 0.0 <= res_live["adaptation_latency_s"] < 3.0


# ---------------------------------------------------------------------------
# 4. Spatial Transcript Reassignment & TMA De-Array Tests
# ---------------------------------------------------------------------------

def test_adjusted_rand_index_and_transcript_reassignment_exact() -> None:
    # Exact analytical Hubert-Arabie ARI:
    # gt=[1,1,1,2,2,2], pred=[1,1,2,2,2,2] -> ARI = (4 - 42/15) / (6.5 - 42/15) = 1.2 / 3.7 = 12/37
    gt = [1, 1, 1, 2, 2, 2]
    pr = [1, 1, 2, 2, 2, 2]
    assert adjusted_rand_index(gt, pr) == pytest.approx(12.0 / 37.0, abs=1e-9)

    # Perfect partition under arbitrary ID permutation -> ARI=1.0, Hungarian accuracy=1.0
    tx_res = evaluate_transcript_reassignment(
        [1, 1, 1, 2, 2, 2, 0, 0],
        [42, 42, 42, 7, 7, 7, 0, 0],
    )
    assert tx_res["ari"] == pytest.approx(1.0)
    assert tx_res["assignment_accuracy"] == pytest.approx(1.0)
    assert tx_res["raw_assignment_accuracy"] == pytest.approx(2.0 / 8.0)
    assert tx_res["unassigned_fp_rate"] == pytest.approx(0.0)
    assert tx_res["passed"] is True

    # Mask coordinate lookup (2D + out-of-bounds)
    mask = np.zeros((10, 10), dtype=np.uint16)
    mask[2:5, 2:5] = 3
    assigned = assign_transcripts_from_mask([[3.0, 3.0], [0.0, 0.0], [20.0, 20.0]], mask)
    assert assigned.tolist() == [3, 0, 0]


def test_tma_dearray_and_unified_spatial_tma_evaluator() -> None:
    gt_cores = [
        {"row": 0, "col": 0, "present": True, "cx": 50.0, "cy": 50.0, "radius": 20.0},
        {"row": 0, "col": 1, "present": False, "cx": 150.0, "cy": 50.0, "radius": 20.0},
        {"row": 0, "col": 2, "present": False, "cx": 250.0, "cy": 50.0, "radius": 20.0},
        {"row": 1, "col": 0, "present": True, "cx": 50.0, "cy": 150.0, "radius": 20.0},
        {"row": 1, "col": 1, "present": True, "cx": 150.0, "cy": 150.0, "radius": 20.0},
        {"row": 1, "col": 2, "present": True, "cx": 250.0, "cy": 150.0, "radius": 20.0},
    ]
    # Imperfect prediction:
    # - (0,0) matched with 3 px error (within 0.5*20=10 px tol) -> TP
    # - (0,1) GT missing, falsely predicted present -> FP + missing_fn
    # - (0,2) GT missing, correctly omitted -> missing_tp
    # - (1,0) matched with 4 px error -> TP
    # - (1,1) shifted by 15 px (>10 px tol) -> FP + FN
    # - (1,2) omitted -> FN
    pred_cores = [
        {"row": 0, "col": 0, "present": True, "cx": 53.0, "cy": 50.0},
        {"row": 0, "col": 1, "present": True, "cx": 150.0, "cy": 50.0},
        {"row": 1, "col": 0, "present": True, "cx": 50.0, "cy": 154.0},
        {"row": 1, "col": 1, "present": True, "cx": 165.0, "cy": 150.0},
    ]
    tma = evaluate_tma_dearray(gt_cores, pred_cores)
    assert tma["core_tp"] == 2
    assert tma["core_fp"] == 2
    assert tma["core_fn"] == 2
    assert tma["core_precision"] == pytest.approx(0.5)
    assert tma["core_recall"] == pytest.approx(0.5)
    assert tma["core_f1"] == pytest.approx(0.5)
    assert tma["missing_core_tp"] == 1
    assert tma["missing_core_fn"] == 1
    assert tma["missing_core_sensitivity"] == pytest.approx(0.5)
    assert tma["centroid_mae_px"] == pytest.approx(3.5)
    assert tma["centroid_rmse_px"] == pytest.approx(math.sqrt((9.0 + 16.0) / 2.0), abs=1e-4)
    assert tma["passed"] is False

    # Unified perfect call
    unified = evaluate_spatial_and_tma(
        gt_transcript_assignments=[1, 1, 2, 2, 0],
        pred_transcript_assignments=[1, 1, 2, 2, 0],
        gt_cores=gt_cores,
        pred_cores=[c for c in gt_cores if c["present"]],
    )
    assert unified["passed"] is True
    assert unified["transcript_reassignment"]["ari"] == pytest.approx(1.0)
    assert unified["tma_dearray"]["missing_core_sensitivity"] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# 5. Performance, Bounded-RAM & 0-Bit Determinism Profiler Tests
# ---------------------------------------------------------------------------

def test_benchmark_throughput_rss_and_zero_bit_determinism() -> None:
    # Deterministic callable
    prof = benchmark_throughput_and_rss(
        lambda: {"scores": np.linspace(0.0, 1.0, 64, dtype=np.float32), "count": 64},
        repeats=3,
        warmup=1,
        items_per_run=64,
        max_rss_mb=8192.0,
        max_median_ms=2000.0,
        require_determinism=True,
    )
    assert prof["passed"] is True
    assert prof["zero_bit_deterministic"] is True
    assert prof["unique_output_hashes"] == 1
    assert prof["peak_rss_mb"] > 0.0
    assert prof["median_ms"] >= 0.0
    assert prof["throughput_items_per_s"] is not None

    # 1-bit drift MUST fail determinism check
    counter = {"n": 0}

    def _drifting_kernel() -> np.ndarray:
        counter["n"] += 1
        arr = np.ones((16,), dtype=np.float32)
        if counter["n"] >= 3:
            arr[0] = np.nextafter(np.float32(1.0), np.float32(2.0))
        return arr

    prof_drift = benchmark_throughput_and_rss(_drifting_kernel, repeats=3, warmup=0, require_determinism=True)
    assert prof_drift["zero_bit_deterministic"] is False
    assert prof_drift["unique_output_hashes"] == 2
    assert prof_drift["passed"] is False

    # Tight RSS cap failure
    prof_rss_fail = benchmark_throughput_and_rss(
        lambda: b"ok",
        repeats=2,
        warmup=0,
        max_rss_mb=0.001,
    )
    assert prof_rss_fail["gates"]["rss_gate_passed"] is False
    assert prof_rss_fail["passed"] is False

    # Subprocess CLI profiling mode
    prof_sub = benchmark_throughput_and_rss(
        [sys.executable, "-c", "print('pixelogy-0bit-ok')"],
        repeats=2,
        warmup=1,
        max_rss_mb=4096.0,
        require_determinism=True,
    )
    assert prof_sub["mode"] == "subprocess"
    assert prof_sub["zero_bit_deterministic"] is True
    assert prof_sub["peak_rss_mb"] > 0.0
    assert prof_sub["passed"] is True

    # Non-finite float rejected by canonical hasher
    with pytest.raises(ValueError, match="Non-finite"):
        canonical_output_sha256(np.array([1.0, float("nan")], dtype=np.float32))


def test_self_test_verdict_schema(tmp_path: Path) -> None:
    out_file = tmp_path / "grandplan_sota_verdict.json"
    verdict = run_analytical_self_test(out_file)
    assert out_file.is_file()
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == SCHEMA_VERSION
    assert loaded["summary"]["total_checks"] == 5
    assert loaded["summary"]["passed_checks"] == 5
    assert loaded["summary"]["failed_checks"] == 0
    assert loaded["summary"]["nan_or_inf_detected"] is False
    assert verdict["summary"]["pass_rate_pct"] == pytest.approx(100.0)
