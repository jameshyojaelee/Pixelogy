#!/usr/bin/env python3
"""
Zero-Leakage Compact 2D Nuclei Instance Segmentation Trainer (MIT License).

Trains compact pure-PyTorch MobileUNetV2 models (~1.9M params, ~7.6 MB FP32 / ~3.8 MB FP16)
matching Pixelogy's exact `decode_instanseg_2d` ONNX tensor contract:
  - Input:  [1, C, H, W] float32, per-channel (0.1, 99.9) percentile-normalized to [0, 1]
            (C=1 for fluorescence, C=3 for brightfield/H&E/IHC)
  - Output: [1, 4, H, W] float32 = [seed_prob (sigmoid), offset_y, offset_x, sigma (>0.5)]

Variants:
  --variant fluo         -> pixelogy-nuclei-2d-fluo
                            Train: BBBC038 train fluo + BBBC039 train (80% wells) + BBBC020 train
                            Held-out eval: BBBC039 eval (20% wells) + BBBC038 stage1_test (53 fluo)
  --variant brightfield  -> pixelogy-nuclei-2d-brightfield
                            Train: BBBC038 H&E train (80%) + DeepLIIF bc_train + DeepLIIF train
                            Held-out eval: BBBC038 H&E eval (20%) + DeepLIIF bc_validation (66 tiles)
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader, Dataset

from dataset_splits import (
    build_all_splits,
    load_bbbc038_instance_gt,
    load_bbbc038_stage1_rle_gt,
    load_bbbc039_instance_gt,
    load_deepliif_instance_gt,
    percentile_normalize,
    percentile_normalize_chw,
)
from export_and_quantize_onnx import export_and_package, save_instance_preview_pair


# ---------------------------------------------------------------------------
# Compact MobileUNetV2 Architecture (tract-onnx opset-17 native)
# ---------------------------------------------------------------------------


class ConvBNAct(nn.Module):
    def __init__(self, c_in: int, c_out: int, k: int = 3, s: int = 1, g: int = 1) -> None:
        super().__init__()
        self.conv = nn.Conv2d(c_in, c_out, k, stride=s, padding=k // 2, groups=g, bias=False)
        self.bn = nn.BatchNorm2d(c_out)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class MBConvBlock(nn.Module):
    """Inverted residual depthwise-separable block using only standard Conv/BN/SiLU/Add."""

    def __init__(self, c_in: int, c_out: int, stride: int = 1, expand: int = 3) -> None:
        super().__init__()
        mid = c_in * expand
        self.use_res = stride == 1 and c_in == c_out
        self.pw1 = ConvBNAct(c_in, mid, k=1, s=1)
        self.dw = ConvBNAct(mid, mid, k=3, s=stride, g=mid)
        self.pw2 = nn.Sequential(
            nn.Conv2d(mid, c_out, 1, bias=False),
            nn.BatchNorm2d(c_out),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.pw2(self.dw(self.pw1(x)))
        if self.use_res:
            return x + out
        return out


class MobileUNetV2(nn.Module):
    """
    4-stage (stride 16) compact MobileUNetV2 (~1.85M params).
    Compatible with Pixelogy's `run_onnx_f32_nchw_auto_pad16` and `tract-onnx` opset 17.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int = 4,
        widths: tuple[int, int, int, int, int] = (32, 64, 112, 160, 224),
        head_mode: str = "instanseg_1head",
    ) -> None:
        super().__init__()
        self.head_mode = head_mode
        c0, c1, c2, c3, c4 = widths

        self.stem = nn.Sequential(
            ConvBNAct(in_channels, c0, k=3, s=1),
            MBConvBlock(c0, c0, stride=1, expand=2),
        )
        self.enc1 = nn.Sequential(
            MBConvBlock(c0, c1, stride=2, expand=3),
            MBConvBlock(c1, c1, stride=1, expand=3),
        )
        self.enc2 = nn.Sequential(
            MBConvBlock(c1, c2, stride=2, expand=3),
            MBConvBlock(c2, c2, stride=1, expand=3),
            MBConvBlock(c2, c2, stride=1, expand=3),
        )
        self.enc3 = nn.Sequential(
            MBConvBlock(c2, c3, stride=2, expand=3),
            MBConvBlock(c3, c3, stride=1, expand=3),
            MBConvBlock(c3, c3, stride=1, expand=3),
        )
        self.bottleneck = nn.Sequential(
            MBConvBlock(c3, c4, stride=2, expand=3),
            MBConvBlock(c4, c4, stride=1, expand=3),
            MBConvBlock(c4, c4, stride=1, expand=3),
        )

        self.dec3 = nn.Sequential(
            ConvBNAct(c4 + c3, c3, k=1),
            MBConvBlock(c3, c3, stride=1, expand=2),
        )
        self.dec2 = nn.Sequential(
            ConvBNAct(c3 + c2, c2, k=1),
            MBConvBlock(c2, c2, stride=1, expand=2),
        )
        self.dec1 = nn.Sequential(
            ConvBNAct(c2 + c1, c1, k=1),
            MBConvBlock(c1, c1, stride=1, expand=2),
        )
        self.dec0 = nn.Sequential(
            ConvBNAct(c1 + c0, c0, k=1),
            MBConvBlock(c0, c0, stride=1, expand=2),
            ConvBNAct(c0, c0, k=3),
        )
        self.head = nn.Conv2d(c0, out_channels, kernel_size=1)
        self._init_head()

    def _init_head(self) -> None:
        if self.head.bias is None:
            return
        with torch.no_grad():
            nn.init.zeros_(self.head.bias)
            if self.head_mode == "instanseg_1head":
                self.head.bias[0] = -2.0  # low initial seed probability
                self.head.bias[3] = 2.0  # softplus(2.0) + 0.5 ~= 2.63 px initial sigma
            elif self.head_mode == "instanseg_2head":
                self.head.bias[0] = -2.0
                self.head.bias[3] = 2.0
                self.head.bias[4] = -2.0
                self.head.bias[7] = 3.5

    def _format_instanseg_head(self, raw4: torch.Tensor, max_offset: float = 32.0) -> torch.Tensor:
        seed = torch.sigmoid(raw4[:, 0:1])
        oy = max_offset * torch.tanh(raw4[:, 1:2] / max_offset)
        ox = max_offset * torch.tanh(raw4[:, 2:3] / max_offset)
        sigma = F.softplus(raw4[:, 3:4]) + 0.5
        return torch.cat([seed, oy, ox, sigma], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        b = self.bottleneck(s3)

        u3 = F.interpolate(b, scale_factor=2.0, mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, s3], dim=1))
        u2 = F.interpolate(d3, scale_factor=2.0, mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, s2], dim=1))
        u1 = F.interpolate(d2, scale_factor=2.0, mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, s1], dim=1))
        u0 = F.interpolate(d1, scale_factor=2.0, mode="bilinear", align_corners=False)
        d0 = self.dec0(torch.cat([u0, s0], dim=1))
        raw = self.head(d0)

        if self.head_mode == "instanseg_1head":
            return self._format_instanseg_head(raw, max_offset=48.0)
        if self.head_mode == "instanseg_2head":
            nuc = self._format_instanseg_head(raw[:, 0:4], max_offset=48.0)
            cell = self._format_instanseg_head(raw[:, 4:8], max_offset=64.0)
            return torch.cat([nuc, cell], dim=1)
        if self.head_mode == "sigmoid":
            return torch.sigmoid(raw)
        return raw


# ---------------------------------------------------------------------------
# Exact Python Mirror of Pixelogy's `decode_instanseg_2d` & Hungarian AP@0.5
# ---------------------------------------------------------------------------


def decode_instanseg_2d_np(
    out_4hw: np.ndarray,
    seed_threshold: float = 0.5,
    cluster_threshold: float = 0.5,
    min_area_px: int = 12,
    max_cluster_radius_px: int = 32,
    min_sigma: float = 0.5,
    max_instances: int = 2048,
) -> np.ndarray:
    """Exact NumPy/SciPy mirror of `decode_instanseg_2d` in crates/pixelogy-engine/src/onnx.rs."""
    seed_map = out_4hw[0]
    offset_y = out_4hw[1]
    offset_x = out_4hw[2]
    sigma_map = out_4hw[3]
    h, w = seed_map.shape

    # 3x3 local maxima >= seed_threshold
    max3 = ndi.maximum_filter(seed_map, size=3, mode="nearest")
    peak_mask = (seed_map >= seed_threshold) & (seed_map == max3) & np.isfinite(seed_map)
    ys, xs = np.nonzero(peak_mask)
    if ys.size == 0:
        return np.zeros((h, w), dtype=np.int32)
    scores = seed_map[ys, xs]
    order = np.argsort(-scores, kind="stable")
    ys, xs, scores = ys[order], xs[order], scores[order]

    max_sigma = max(float(max_cluster_radius_px), min_sigma)
    gauss_mult = math.sqrt(max(0.0, -2.0 * math.log(min(cluster_threshold, 0.999999))))

    kept: list[tuple[int, int, float, float, float, int]] = []
    for sy_i, sx_i in zip(ys.tolist(), xs.tolist()):
        if len(kept) >= max_instances:
            break
        raw_s = float(sigma_map[sy_i, sx_i])
        sig = min(max(raw_s, min_sigma), max_sigma) if math.isfinite(raw_s) else min_sigma
        oy = float(offset_y[sy_i, sx_i])
        ox = float(offset_x[sy_i, sx_i])
        oy = oy if math.isfinite(oy) else 0.0
        ox = ox if math.isfinite(ox) else 0.0
        ey = sy_i + oy
        ex = sx_i + ox

        suppressed = False
        for ksy, ksx, ksig, key, kex, _ in kept:
            dsy = sy_i - ksy
            dsx = sx_i - ksx
            sr_nms = max(2.0, 0.5 * ksig)
            if dsy * dsy + dsx * dsx <= sr_nms * sr_nms:
                suppressed = True
                break
            d_emb2 = (ey - key) ** 2 + (ex - kex) ** 2
            if math.exp(-d_emb2 / (2.0 * ksig * ksig)) >= cluster_threshold:
                suppressed = True
                break
        if suppressed:
            continue

        shift_pad = math.ceil(max(abs(oy), abs(ox)))
        dyn_r = math.ceil(max(4.0 * sig, 2.0 * sig * gauss_mult) + shift_pad)
        sr = int(min(max(dyn_r, min(4, max_cluster_radius_px)), max_cluster_radius_px))
        kept.append((sy_i, sx_i, sig, ey, ex, sr))

    best_seed = np.zeros((h, w), dtype=np.int32)
    best_aff = np.zeros((h, w), dtype=np.float32)

    yy_grid = np.arange(h, dtype=np.float32)[:, None] + offset_y
    xx_grid = np.arange(w, dtype=np.float32)[None, :] + offset_x

    for idx, (sy, sx, sig, ey, ex, sr) in enumerate(kept, start=1):
        y0, y1 = max(0, sy - sr), min(h, sy + sr + 1)
        x0, x1 = max(0, sx - sr), min(w, sx + sr + 1)
        d2 = (yy_grid[y0:y1, x0:x1] - ey) ** 2 + (xx_grid[y0:y1, x0:x1] - ex) ** 2
        aff = np.exp(-d2 / (2.0 * sig * sig))
        better = (aff >= cluster_threshold) & (aff > best_aff[y0:y1, x0:x1])
        best_aff[y0:y1, x0:x1][better] = aff[better]
        best_seed[y0:y1, x0:x1][better] = idx

    # Compact 4-connected masks filtered by min_area_px
    labels = np.zeros((h, w), dtype=np.int32)
    next_id = 1
    struct4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)
    for idx, (sy, sx, _, _, _, sr) in enumerate(kept, start=1):
        y0, y1 = max(0, sy - sr), min(h, sy + sr + 1)
        x0, x1 = max(0, sx - sr), min(w, sx + sr + 1)
        sub = best_seed[y0:y1, x0:x1] == idx
        if not np.any(sub):
            continue
        cc, n_cc = ndi.label(sub, structure=struct4)
        if n_cc == 0:
            continue
        if sub[sy - y0, sx - x0]:
            target_cc = int(cc[sy - y0, sx - x0])
        else:
            # Largest connected component matching seed fallback
            counts = np.bincount(cc.ravel())
            counts[0] = 0
            target_cc = int(np.argmax(counts))
        comp = cc == target_cc
        if int(comp.sum()) >= min_area_px:
            labels[y0:y1, x0:x1][comp] = next_id
            next_id += 1
    return labels


def compute_instance_ap50_f1(gt: np.ndarray, pred: np.ndarray, iou_thresh: float = 0.5) -> dict[str, float]:
    """Compute exact Hungarian-matched AP@0.5 (TP / (TP + FP + FN)) and F1@0.5."""
    gt_ids = np.unique(gt)
    gt_ids = gt_ids[gt_ids > 0]
    pr_ids = np.unique(pred)
    pr_ids = pr_ids[pr_ids > 0]

    n_gt = int(gt_ids.size)
    n_pr = int(pr_ids.size)
    if n_gt == 0 and n_pr == 0:
        return {"ap50": 1.0, "f1_50": 1.0, "tp": 0, "fp": 0, "fn": 0}
    if n_gt == 0 or n_pr == 0:
        return {"ap50": 0.0, "f1_50": 0.0, "tp": 0, "fp": n_pr, "fn": n_gt}

    # Remap to dense 1..N for fast bincount intersection
    gt_map = np.zeros(int(gt_ids.max()) + 1, dtype=np.int32)
    gt_map[gt_ids] = np.arange(1, n_gt + 1, dtype=np.int32)
    pr_map = np.zeros(int(pr_ids.max()) + 1, dtype=np.int32)
    pr_map[pr_ids] = np.arange(1, n_pr + 1, dtype=np.int32)

    g_dense = gt_map[gt]
    p_dense = pr_map[pred]
    g_areas = np.bincount(g_dense.ravel(), minlength=n_gt + 1)[1:]
    p_areas = np.bincount(p_dense.ravel(), minlength=n_pr + 1)[1:]

    both = (g_dense > 0) & (p_dense > 0)
    if not np.any(both):
        return {"ap50": 0.0, "f1_50": 0.0, "tp": 0, "fp": n_pr, "fn": n_gt}

    stride = n_pr + 1
    pair_idx = g_dense[both].astype(np.int64) * stride + p_dense[both].astype(np.int64)
    uniq_pairs, inter_counts = np.unique(pair_idx, return_counts=True)

    iou_mat = np.zeros((n_gt, n_pr), dtype=np.float32)
    for pidx, inter in zip(uniq_pairs.tolist(), inter_counts.tolist()):
        gi = pidx // stride - 1
        pi = pidx % stride - 1
        union = float(g_areas[gi] + p_areas[pi] - inter)
        if union > 0.0:
            iou_mat[gi, pi] = inter / union

    row_ind, col_ind = linear_sum_assignment(-iou_mat)
    tp = int(sum(1 for r, c in zip(row_ind, col_ind) if iou_mat[r, c] >= iou_thresh))
    fp = n_pr - tp
    fn = n_gt - tp
    ap50 = tp / max(tp + fp + fn, 1)
    f1_50 = (2.0 * tp) / max(2 * tp + fp + fn, 1)
    return {"ap50": float(ap50), "f1_50": float(f1_50), "tp": tp, "fp": fp, "fn": fn}


# ---------------------------------------------------------------------------
# Target Generation & Exact InstanSeg Spatial-Embedding + Boundary-Repulsion Loss
# ---------------------------------------------------------------------------


def build_instanseg_targets(labels: np.ndarray) -> dict[str, np.ndarray]:
    """
    Build exact dense supervision maps from an instance label map (H, W):
      - seed_map:      Gaussian peaks centered at each instance's EDT interior maximum
                       with touching-interface valleys explicitly zeroed.
      - offset_y/x:    (cy - y, cx - x) inside every instance; outward push on 2 px halo.
      - fg_mask:       binary foreground mask (labels > 0)
      - touch_mask:    pixels adjacent to a DIFFERENT non-zero instance (boundary repulsion)
      - instances:     list of (inst_id, cy, cx, radius_equiv, y0, y1, x0, x1)
    """
    h, w = labels.shape
    seed_map = np.zeros((h, w), dtype=np.float32)
    off_y = np.zeros((h, w), dtype=np.float32)
    off_x = np.zeros((h, w), dtype=np.float32)
    fg_mask = (labels > 0).astype(np.float32)

    # Touching-instance interface detection via 3x3 min/max label disagreement
    dil_max = ndi.maximum_filter(labels, size=3, mode="nearest")
    # Mask background out before computing local min
    sentinel = int(labels.max()) + 1
    lbl_nobg = np.where(labels > 0, labels, sentinel)
    dil_min = ndi.minimum_filter(lbl_nobg, size=3, mode="nearest")
    touch_mask = ((labels > 0) & (dil_max != dil_min) & (dil_min < sentinel)).astype(np.float32)

    # Immediate background ring (2 px around foreground) to repel background pixels from nuclei
    bg_ring = (ndi.binary_dilation(labels > 0, iterations=2) & (labels == 0)).astype(np.float32)

    slices = ndi.find_objects(labels)
    instances: list[tuple[int, float, float, float, int, int, int, int]] = []
    for inst_id, slc in enumerate(slices, start=1):
        if slc is None:
            continue
        sy, sx = slc
        sub = labels[sy, sx] == inst_id
        area = int(sub.sum())
        if area < 4:
            continue
        # EDT maximum guarantees seed center lies strictly INSIDE non-convex nuclei
        edt = ndi.distance_transform_edt(sub)
        max_idx = int(np.argmax(edt))
        local_cy, local_cx = divmod(max_idx, sub.shape[1])
        cy = float(sy.start + local_cy)
        cx = float(sx.start + local_cx)
        r_eq = math.sqrt(area / math.pi)
        r_seed = min(max(0.28 * r_eq, 1.5), 6.5)

        ys = np.arange(sy.start, sy.stop, dtype=np.float32)[:, None]
        xs = np.arange(sx.start, sx.stop, dtype=np.float32)[None, :]
        dy = cy - ys
        dx = cx - xs

        # Offset target inside this instance
        off_y[sy, sx] = np.where(sub, dy, off_y[sy, sx])
        off_x[sy, sx] = np.where(sub, dx, off_x[sy, sx])

        # Peak-centered Gaussian seed heatmap inside this instance
        g = np.exp(-(dy * dy + dx * dx) / (2.0 * r_seed * r_seed)).astype(np.float32)
        g = np.where(sub, g, 0.0)
        seed_map[sy, sx] = np.maximum(seed_map[sy, sx], g)

        pad = max(6, int(math.ceil(0.6 * r_eq)))
        y0 = max(0, sy.start - pad)
        y1 = min(h, sy.stop + pad)
        x0 = max(0, sx.start - pad)
        x1 = min(w, sx.stop + pad)
        instances.append((inst_id, cy, cx, r_eq, y0, y1, x0, x1))

    # Suppress seed heatmap right on touching-nuclei interfaces to guarantee distinct peaks
    seed_map = np.where(touch_mask > 0.5, seed_map * 0.15, seed_map)

    return {
        "seed_map": seed_map,
        "off_y": off_y,
        "off_x": off_x,
        "fg_mask": fg_mask,
        "touch_mask": touch_mask,
        "bg_ring": bg_ring,
        "instances": instances,
    }


def instanseg_multi_task_loss(
    pred: torch.Tensor,
    labels_batch: torch.Tensor,
    seed_gt: torch.Tensor,
    off_y_gt: torch.Tensor,
    off_x_gt: torch.Tensor,
    fg_gt: torch.Tensor,
    touch_gt: torch.Tensor,
    bg_ring_gt: torch.Tensor,
    instances_batch: list[list[tuple[int, float, float, float, int, int, int, int]]],
    max_target_sigma: float = 10.0,
) -> dict[str, torch.Tensor]:
    """
    Exact loss aligned with `decode_instanseg_2d`:
      1. Seed heatmap Focal-MSE + BCE (extra weight on peaks and touching valleys)
      2. Dense Smooth-L1 offset regression inside foreground
      3. Instance-wise Gaussian affinity Soft-Dice + BCE + explicit touching-neighbor repulsion
      4. Background ring repulsion (prevents background halo from collapsing onto centers)
    """
    pred = pred.float()
    seed_p = pred[:, 0].clamp(1e-6, 1.0 - 1e-6)
    oy_p = pred[:, 1]
    ox_p = pred[:, 2]
    sig_p = pred[:, 3]

    # 1. Seed loss: weighted BCE + MSE with peak boost and touching-interface valley boost
    seed_weight = 1.0 + 4.0 * seed_gt + 3.0 * touch_gt
    bce_seed = -(seed_gt * torch.log(seed_p) + (1.0 - seed_gt) * torch.log(1.0 - seed_p))
    l_seed = (seed_weight * (bce_seed + 1.5 * (seed_p - seed_gt) ** 2)).mean()

    # 2. Dense Smooth-L1 offset regression on foreground pixels
    fg_sum = fg_gt.sum().clamp_min(1.0)
    l_off = (
        F.smooth_l1_loss(oy_p, off_y_gt, reduction="none", beta=2.0) * fg_gt
        + F.smooth_l1_loss(ox_p, off_x_gt, reduction="none", beta=2.0) * fg_gt
    ).sum() / fg_sum

    # 3. Exact Gaussian affinity loss (Lovasz-like Soft-Dice + BCE + touching-neighbor repulsion)
    b, h, w = labels_batch.shape
    device = pred.device
    ys_full = torch.arange(h, device=device, dtype=torch.float32)[:, None]
    xs_full = torch.arange(w, device=device, dtype=torch.float32)[None, :]

    aff_losses: list[torch.Tensor] = []
    repulse_num = torch.tensor(0.0, device=device)
    repulse_den = torch.tensor(0.0, device=device)
    sigma_reg_losses: list[torch.Tensor] = []

    sig_clamp_hi = max(24.0, max_target_sigma * 2.0)
    for bi in range(b):
        insts = instances_batch[bi]
        if not insts:
            continue
        # Subsample up to 48 instances per crop for fast GPU step time even in ultra-dense crops
        if len(insts) > 48:
            chosen = random.sample(insts, 48)
        else:
            chosen = insts
        ey_map = ys_full + oy_p[bi]
        ex_map = xs_full + ox_p[bi]
        lbl_bi = labels_batch[bi]
        sig_bi = sig_p[bi]

        for inst_id, cy, cx, r_eq, y0, y1, x0, x1 in chosen:
            sub_lbl = lbl_bi[y0:y1, x0:x1]
            target = (sub_lbl == inst_id).float()
            target_sum = target.sum().clamp_min(1.0)
            other_fg = ((sub_lbl > 0) & (sub_lbl != inst_id)).float()

            iy = min(max(int(round(cy)), 0), h - 1)
            ix = min(max(int(round(cx)), 0), w - 1)
            # Match Rust decoder: read sigma and seed embedding at the seed pixel (iy, ix)
            # combined softly with instance mean for smooth gradients
            sig_k = 0.5 * sig_bi[iy, ix] + 0.5 * (sig_bi[y0:y1, x0:x1] * target).sum() / target_sum
            sig_k = sig_k.clamp(0.5, sig_clamp_hi)
            target_sig = min(max(0.45 * r_eq, 1.4), max_target_sigma)
            sigma_reg_losses.append(F.smooth_l1_loss(sig_k, torch.tensor(target_sig, device=device)))

            ey_k = 0.5 * ey_map[iy, ix] + 0.5 * cy
            ex_k = 0.5 * ex_map[iy, ix] + 0.5 * cx

            d2 = (ey_map[y0:y1, x0:x1] - ey_k) ** 2 + (ex_map[y0:y1, x0:x1] - ex_k) ** 2
            aff = torch.exp(-d2 / (2.0 * sig_k * sig_k)).clamp(1e-5, 1.0 - 1e-5)

            # Soft-Dice loss on instance affinity
            inter = (aff * target).sum()
            dice_loss = 1.0 - (2.0 * inter + 1.0) / (aff.sum() + target_sum + 1.0)

            # Weighted BCE with 3x penalty on touching neighbor nuclei
            w_pix = 1.0 + 3.0 * other_fg
            bce_aff = -(target * torch.log(aff) + (1.0 - target) * torch.log(1.0 - aff))
            aff_losses.append(dice_loss + 0.5 * (w_pix * bce_aff).mean())

            # Explicit boundary repulsion on touching neighbor pixels (zero GPU->CPU sync)
            other_sum = other_fg.sum()
            has_other = (other_sum > 0.5).float()
            repulse_num = repulse_num + has_other * (((aff * other_fg) ** 2).sum() / other_sum.clamp_min(1.0))
            repulse_den = repulse_den + has_other

    l_aff = torch.stack(aff_losses).mean() if aff_losses else torch.tensor(0.0, device=device)
    l_rep = repulse_num / repulse_den.clamp_min(1.0)
    l_sig = torch.stack(sigma_reg_losses).mean() if sigma_reg_losses else torch.tensor(0.0, device=device)

    # 4. Mild background ring regularization (keep seed_p near 0 on immediate background ring)
    ring_sum = bg_ring_gt.sum().clamp_min(1.0)
    l_ring = ((seed_p * bg_ring_gt) ** 2).sum() / ring_sum

    total = 1.5 * l_seed + 0.15 * l_off + 2.0 * l_aff + 1.5 * l_rep + 0.15 * l_sig + 0.5 * l_ring
    return {
        "total": total,
        "seed": l_seed.detach(),
        "off": l_off.detach(),
        "aff": l_aff.detach(),
        "rep": l_rep.detach(),
    }


# ---------------------------------------------------------------------------
# Augmentations (Domain-Matched for Fluorescence & Brightfield/H&E/IHC)
# ---------------------------------------------------------------------------


def _augment_spatial_and_crop(
    img_chw: np.ndarray,
    labels: np.ndarray,
    crop_size: int,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    c, h, w = img_chw.shape

    # Random multi-scale [0.55, 1.75] to cover both tiny (~4 px) and huge (~40 px) nuclei
    scale = rng.uniform(0.55, 1.75)
    nh = max(32, int(round(h * scale)))
    nw = max(32, int(round(w * scale)))
    if abs(scale - 1.0) > 0.04:
        img_resized = np.stack(
            [
                np.asarray(
                    Image.fromarray(img_chw[ci]).resize((nw, nh), resample=Image.BILINEAR),
                    dtype=np.float32,
                )
                for ci in range(c)
            ],
            axis=0,
        )
        lbl_resized = np.asarray(
            Image.fromarray(labels.astype(np.int32)).resize((nw, nh), resample=Image.NEAREST),
            dtype=np.int32,
        )
        img_chw, labels = img_resized, lbl_resized
        h, w = nh, nw

    # Pad if smaller than crop_size
    if h < crop_size or w < crop_size:
        ph = max(0, crop_size - h)
        pw = max(0, crop_size - w)
        img_chw = np.pad(img_chw, ((0, 0), (0, ph), (0, pw)), mode="reflect")
        labels = np.pad(labels, ((0, ph), (0, pw)), mode="constant", constant_values=0)
        h, w = labels.shape

    # Instance-biased crop selection (80% centered near a foreground nucleus)
    fg_ys, fg_xs = np.nonzero(labels > 0)
    if fg_ys.size > 0 and rng.random() < 0.85:
        pick = rng.randrange(fg_ys.size)
        cy, cx = int(fg_ys[pick]), int(fg_xs[pick])
        y0 = min(max(0, cy - crop_size // 2 + rng.randint(-48, 48)), h - crop_size)
        x0 = min(max(0, cx - crop_size // 2 + rng.randint(-48, 48)), w - crop_size)
    else:
        y0 = rng.randint(0, h - crop_size)
        x0 = rng.randint(0, w - crop_size)

    img_crop = img_chw[:, y0 : y0 + crop_size, x0 : x0 + crop_size].copy()
    lbl_crop = labels[y0 : y0 + crop_size, x0 : x0 + crop_size].copy()

    # D4 dihedral symmetry (flips + 90-deg rotations)
    k = rng.randint(0, 3)
    if k > 0:
        img_crop = np.rot90(img_crop, k, axes=(1, 2)).copy()
        lbl_crop = np.rot90(lbl_crop, k, axes=(0, 1)).copy()
    if rng.random() < 0.5:
        img_crop = img_crop[:, :, ::-1].copy()
        lbl_crop = lbl_crop[:, ::-1].copy()
    if rng.random() < 0.5:
        img_crop = img_crop[:, ::-1, :].copy()
        lbl_crop = lbl_crop[::-1, :].copy()

    # Re-compact instance IDs inside crop (1..K)
    uniq = np.unique(lbl_crop)
    uniq = uniq[uniq > 0]
    if uniq.size > 0:
        remap = np.zeros(int(uniq.max()) + 1, dtype=np.int32)
        remap[uniq] = np.arange(1, uniq.size + 1, dtype=np.int32)
        lbl_crop = remap[lbl_crop]

    return img_crop, lbl_crop


def _augment_photometric_fluo(img_chw: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
    x = img_chw.copy()
    # Gamma & contrast jitter
    if np_rng.random() < 0.7:
        gamma = float(np_rng.uniform(0.65, 1.55))
        x = np.power(np.clip(x, 0.0, 1.0), gamma)
    # Illumination gradient / vignette
    if np_rng.random() < 0.5:
        _, h, w = x.shape
        yy = np.linspace(-1.0, 1.0, h, dtype=np.float32)[:, None]
        xx = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, :]
        grad = 1.0 + float(np_rng.uniform(-0.25, 0.25)) * yy + float(np_rng.uniform(-0.25, 0.25)) * xx
        x = x * np.clip(grad, 0.5, 1.5)[None, :, :]
    # Slight PSF defocus blur
    if np_rng.random() < 0.35:
        sigma = float(np_rng.uniform(0.4, 1.4))
        x[0] = ndi.gaussian_filter(x[0], sigma=sigma)
    # Poisson-Gaussian shot + read noise
    if np_rng.random() < 0.65:
        peak = float(np_rng.uniform(15.0, 120.0))
        shot = np_rng.poisson(np.clip(x, 0.0, 1.0) * peak).astype(np.float32) / peak
        read = np_rng.normal(0.0, float(np_rng.uniform(0.005, 0.045)), size=x.shape).astype(np.float32)
        x = shot + read
    return percentile_normalize_chw(np.clip(x, 0.0, 2.0))


def _augment_photometric_brightfield(img_chw: np.ndarray, np_rng: np.random.Generator) -> np.ndarray:
    """Macenko/HED-inspired optical-density stain jitter + white-balance + blur/noise."""
    x = np.clip(img_chw.copy(), 1e-3, 1.0)
    # Optical density perturbation (stain concentration & matrix jitter)
    if np_rng.random() < 0.85:
        od = -np.log(x)
        # Random 3x3 near-identity stain mixing + channel scaling
        mix = np.eye(3, dtype=np.float32) + np_rng.uniform(-0.14, 0.14, size=(3, 3)).astype(np.float32)
        scale = np_rng.uniform(0.75, 1.30, size=(3, 1, 1)).astype(np.float32)
        shift = np_rng.uniform(-0.08, 0.08, size=(3, 1, 1)).astype(np.float32)
        od_flat = od.reshape(3, -1)
        od_aug = (mix @ od_flat).reshape(od.shape) * scale + shift
        x = np.exp(-np.clip(od_aug, 0.0, 6.0))
    # Illumination & white-balance shift
    if np_rng.random() < 0.6:
        wb = np_rng.uniform(0.88, 1.12, size=(3, 1, 1)).astype(np.float32)
        x = x * wb
    # Slight optical blur
    if np_rng.random() < 0.30:
        sigma = float(np_rng.uniform(0.35, 1.1))
        for c in range(3):
            x[c] = ndi.gaussian_filter(x[c], sigma=sigma)
    # Sensor noise
    if np_rng.random() < 0.45:
        x = x + np_rng.normal(0.0, float(np_rng.uniform(0.005, 0.025)), size=x.shape).astype(np.float32)
    return percentile_normalize_chw(np.clip(x, 0.0, 1.5))


# ---------------------------------------------------------------------------
# In-Memory Preloaded Training Datasets (Fast Zero-GPFS-I/O GPU Loops)
# ---------------------------------------------------------------------------


def _decode_hf_image_field(val: Any) -> np.ndarray:
    if isinstance(val, dict):
        raw = val.get("bytes")
        if raw is not None:
            with Image.open(io.BytesIO(raw)) as im:
                return np.asarray(im.convert("RGB"))
        path = val.get("path")
        if path:
            with Image.open(path) as im:
                return np.asarray(im.convert("RGB"))
    elif isinstance(val, (bytes, bytearray)):
        with Image.open(io.BytesIO(val)) as im:
            return np.asarray(im.convert("RGB"))
    raise ValueError(f"Unsupported parquet image column value type: {type(val)}")


def load_fluo_samples(manifest: dict[str, Any]) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Load BBBC038 train fluo + BBBC039 train (80% wells) + BBBC020 train nuclei."""
    train_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for rec in manifest["bbbc038"]["fluo_train"]:
        with Image.open(rec["image"]) as im:
            arr = np.asarray(im.convert("L"), dtype=np.float32)
        gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), arr.shape)
        if gt.max() > 0:
            train_pairs.append((percentile_normalize(arr)[None, ...], gt))

    for rec in manifest["bbbc039"]["train"]:
        if rec.get("is_blank_well"):
            continue
        arr = tifffile.imread(rec["image"]).astype(np.float32)
        if arr.ndim == 3:
            arr = arr.mean(axis=-1)
        gt = load_bbbc039_instance_gt(Path(rec["mask"]))
        if gt.max() > 0:
            train_pairs.append((percentile_normalize(arr)[None, ...], gt))

    for rec in manifest["bbbc020"]["train"]:
        arr = tifffile.imread(rec["image_nuclei"]).astype(np.float32)
        if arr.ndim == 3:
            # BBBC020 c5 DAPI lives in blue channel (channel 2) or max across channels
            arr = arr.max(axis=-1)
        gt = np.zeros(arr.shape, dtype=np.int32)
        next_id = 1
        for mp in rec["nuclei_masks"]:
            m = tifffile.imread(mp)
            if m.ndim == 3:
                m = m.max(axis=-1)
            mask_b = m > 0
            if mask_b.shape == arr.shape and np.any(mask_b):
                gt[mask_b] = next_id
                next_id += 1
        if gt.max() > 0:
            train_pairs.append((percentile_normalize(arr)[None, ...], gt))

    # Held-out evaluation descriptors (NEVER trained on!)
    eval_items: list[dict[str, Any]] = []
    for rec in manifest["bbbc039"]["eval"]:
        if rec.get("is_blank_well"):
            continue
        eval_items.append({"cohort": "bbbc039_eval", **rec})
    for rec in manifest["bbbc038"]["stage1_test_fluo"]:
        if rec.get("solution_csv") and Path(rec["solution_csv"]).is_file():
            eval_items.append({"cohort": "bbbc038_stage1_test", **rec})
    return train_pairs, eval_items


def load_brightfield_samples(
    manifest: dict[str, Any],
    max_deepliif_train: int = 1200,
) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[dict[str, Any]]]:
    """Load BBBC038 H&E train (80%) + DeepLIIF bc_train + DeepLIIF train parquets."""
    train_pairs: list[tuple[np.ndarray, np.ndarray]] = []

    for rec in manifest["bbbc038"]["he_train"]:
        with Image.open(rec["image"]) as im:
            rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
        gt = load_bbbc038_instance_gt(Path(rec["mask_dir"]), rgb.shape[:2])
        if gt.max() > 0:
            chw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
            # Upweight H&E tiles relative to larger DeepLIIF IHC corpus (~35% H&E share)
            for _ in range(4):
                train_pairs.append((chw, gt))

    dl = manifest["deepliif"]
    pq_paths = dl.get("bc_train_parquets", []) + dl.get("train_parquets", [])
    if pq_paths:
        import pyarrow.parquet as pq  # type: ignore[import-not-found]

        loaded_dl = 0
        for pq_path in pq_paths:
            if loaded_dl >= max_deepliif_train:
                break
            pf = pq.ParquetFile(pq_path)
            for batch in pf.iter_batches(batch_size=64, columns=["ihc", "seg_mask"]):
                ihc_col = batch["ihc"].to_pylist()
                seg_col = batch["seg_mask"].to_pylist()
                for ihc_raw, seg_raw in zip(ihc_col, seg_col):
                    if loaded_dl >= max_deepliif_train:
                        break
                    rgb = _decode_hf_image_field(ihc_raw).astype(np.float32)
                    seg = _decode_hf_image_field(seg_raw)
                    gt, _ = load_deepliif_instance_gt(seg)
                    if gt.max() >= 3:
                        chw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
                        train_pairs.append((chw, gt))
                        loaded_dl += 1

    eval_items: list[dict[str, Any]] = []
    for rec in manifest["bbbc038"]["he_eval"]:
        eval_items.append({"cohort": "bbbc038_he_eval", **rec})
    bc_val_resolved = 0
    if dl.get("bc_validation_manifest") and Path(dl["bc_validation_manifest"]).is_file():
        man_path = Path(dl["bc_validation_manifest"])
        man_dir = man_path.parent
        rows = json.loads(man_path.read_text(encoding="utf-8"))
        for row in rows:
            # Resolve strictly relative to staged PIXELOGY_DATA_ROOT (manifest parent dir),
            # never trusting hardcoded absolute paths recorded when the manifest was authored.
            ihc_name = Path(str(row.get("ihc", ""))).name
            seg_name = Path(str(row.get("seg_mask", ""))).name
            ihc_path = man_dir / "ihc" / ihc_name
            seg_path = man_dir / "seg_mask" / seg_name
            if ihc_path.is_file() and seg_path.is_file():
                eval_items.append(
                    {
                        "cohort": "deepliif_bc_validation",
                        "sample_id": row.get("sample_id", ihc_path.stem),
                        "ihc": str(ihc_path),
                        "seg_mask": str(seg_path),
                    }
                )
                bc_val_resolved += 1
    if bc_val_resolved == 0 and dl.get("bc_validation_parquet") and Path(dl["bc_validation_parquet"]).is_file():
        eval_items.append({"cohort": "deepliif_bc_validation_parquet", "parquet": dl["bc_validation_parquet"]})
    return train_pairs, eval_items


class Nuclei2DDataset(Dataset):
    def __init__(
        self,
        samples: list[tuple[np.ndarray, np.ndarray]],
        variant: str,
        crop_size: int = 256,
        steps_per_epoch: int = 512,
        seed: int = 42,
    ) -> None:
        self.samples = samples
        self.variant = variant
        self.crop_size = crop_size
        self.steps_per_epoch = steps_per_epoch
        self.base_seed = seed

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rng = random.Random(self.base_seed + idx * 1009 + random.randrange(1 << 20))
        np_rng = np.random.default_rng(rng.randrange(1 << 30))
        img_chw, labels = self.samples[rng.randrange(len(self.samples))]
        img_crop, lbl_crop = _augment_spatial_and_crop(img_chw, labels, self.crop_size, rng)

        # Synthetic touching-nuclei density boost for fluorescence (copy-paste small cluster)
        if self.variant == "fluo" and rng.random() < 0.25 and len(self.samples) > 1:
            img2, lbl2 = self.samples[rng.randrange(len(self.samples))]
            img2_c, lbl2_c = _augment_spatial_and_crop(img2, lbl2, self.crop_size, rng)
            fg2 = lbl2_c > 0
            # Paste non-overlapping foreground nuclei onto background to increase crowding
            paste = fg2 & (lbl_crop == 0)
            if paste.sum() > 20:
                offset_id = int(lbl_crop.max())
                lbl_crop = np.where(paste, lbl2_c + offset_id, lbl_crop)
                img_crop = np.where(paste[None, ...], np.maximum(img_crop, img2_c), img_crop)

        if self.variant == "fluo":
            img_crop = _augment_photometric_fluo(img_crop, np_rng)
        else:
            img_crop = _augment_photometric_brightfield(img_crop, np_rng)

        targets = build_instanseg_targets(lbl_crop)
        return {
            "image": torch.from_numpy(img_crop.astype(np.float32)),
            "labels": torch.from_numpy(lbl_crop.astype(np.int32)),
            "seed_map": torch.from_numpy(targets["seed_map"]),
            "off_y": torch.from_numpy(targets["off_y"]),
            "off_x": torch.from_numpy(targets["off_x"]),
            "fg_mask": torch.from_numpy(targets["fg_mask"]),
            "touch_mask": torch.from_numpy(targets["touch_mask"]),
            "bg_ring": torch.from_numpy(targets["bg_ring"]),
            "instances": targets["instances"],
        }


def collate_nuclei(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "image": torch.stack([b["image"] for b in batch], dim=0),
        "labels": torch.stack([b["labels"] for b in batch], dim=0),
        "seed_map": torch.stack([b["seed_map"] for b in batch], dim=0),
        "off_y": torch.stack([b["off_y"] for b in batch], dim=0),
        "off_x": torch.stack([b["off_x"] for b in batch], dim=0),
        "fg_mask": torch.stack([b["fg_mask"] for b in batch], dim=0),
        "touch_mask": torch.stack([b["touch_mask"] for b in batch], dim=0),
        "bg_ring": torch.stack([b["bg_ring"] for b in batch], dim=0),
        "instances": [b["instances"] for b in batch],
    }


# ---------------------------------------------------------------------------
# Held-Out Evaluation (Pad-to-16 Inference matching Pixelogy's Runtime)
# ---------------------------------------------------------------------------


@torch.no_grad()
def predict_padded_16(model: nn.Module, img_chw: np.ndarray, device: torch.device) -> np.ndarray:
    _, h, w = img_chw.shape
    ph = (16 - (h % 16)) % 16
    pw = (16 - (w % 16)) % 16
    x = np.pad(img_chw, ((0, 0), (0, ph), (0, pw)), mode="reflect")
    t = torch.from_numpy(x[None, ...]).to(device=device, dtype=torch.float32)
    out = model(t)[0, :, :h, :w].cpu().numpy()
    return out


def _estimate_ki67_positive_fraction(rgb_u8: np.ndarray, labels: np.ndarray) -> float:
    """Ruifrok-Johnston DAB optical density ratio per decoded nucleus for Ki-67 positivity."""
    ids = np.unique(labels)
    ids = ids[ids > 0]
    if ids.size == 0:
        return 0.0
    rgb = np.clip(rgb_u8.astype(np.float32) / 255.0, 1e-3, 1.0)
    od = -np.log(rgb)
    # Standard H-DAB optical density stain vectors (Ruifrok & Johnston 2001)
    h_vec = np.array([0.650, 0.704, 0.286], dtype=np.float32)
    dab_vec = np.array([0.268, 0.570, 0.776], dtype=np.float32)
    res_vec = np.cross(h_vec, dab_vec)
    res_vec /= np.linalg.norm(res_vec)
    M = np.stack([h_vec, dab_vec, res_vec], axis=1)
    Minv = np.linalg.inv(M)
    stains = np.tensordot(od, Minv.T, axes=([-1], [0]))
    hem = stains[..., 0]
    dab = stains[..., 1]

    n_pos = 0
    for oid in ids.tolist():
        m = labels == oid
        d_mean = float(dab[m].mean())
        h_mean = float(hem[m].mean())
        if d_mean > 0.22 and d_mean > 0.85 * h_mean:
            n_pos += 1
    return 100.0 * n_pos / float(ids.size)


def evaluate_held_out(
    model: nn.Module,
    eval_items: list[dict[str, Any]],
    variant: str,
    device: torch.device,
) -> tuple[dict[str, Any], tuple[np.ndarray, np.ndarray] | None]:
    model.eval()
    cohort_ap: dict[str, list[float]] = {}
    cohort_f1: dict[str, list[float]] = {}
    ki67_abs_errs: list[float] = []
    preview_sample: tuple[np.ndarray, np.ndarray] | None = None

    for item in eval_items:
        cohort = item["cohort"]
        if cohort == "bbbc039_eval":
            arr = tifffile.imread(item["image"]).astype(np.float32)
            if arr.ndim == 3:
                arr = arr.mean(axis=-1)
            chw = percentile_normalize(arr)[None, ...]
            gt = load_bbbc039_instance_gt(Path(item["mask"]))
            out = predict_padded_16(model, chw, device)
            pred = decode_instanseg_2d_np(out)
            m = compute_instance_ap50_f1(gt, pred)
            cohort_ap.setdefault(cohort, []).append(m["ap50"])
            cohort_f1.setdefault(cohort, []).append(m["f1_50"])
            if preview_sample is None and gt.max() >= 10:
                preview_sample = (arr, pred)

        elif cohort == "bbbc038_stage1_test":
            with Image.open(item["image"]) as im:
                arr = np.asarray(im.convert("L"), dtype=np.float32)
            gt = load_bbbc038_stage1_rle_gt(Path(item["solution_csv"]), item["id"], arr.shape)
            if gt.max() == 0:
                continue
            chw = percentile_normalize(arr)[None, ...]
            out = predict_padded_16(model, chw, device)
            pred = decode_instanseg_2d_np(out)
            m = compute_instance_ap50_f1(gt, pred)
            cohort_ap.setdefault(cohort, []).append(m["ap50"])
            cohort_f1.setdefault(cohort, []).append(m["f1_50"])

        elif cohort == "bbbc038_he_eval":
            with Image.open(item["image"]) as im:
                rgb = np.asarray(im.convert("RGB"), dtype=np.float32)
            gt = load_bbbc038_instance_gt(Path(item["mask_dir"]), rgb.shape[:2])
            if gt.max() == 0:
                continue
            chw = percentile_normalize_chw(np.transpose(rgb, (2, 0, 1)))
            out = predict_padded_16(model, chw, device)
            pred = decode_instanseg_2d_np(out)
            m = compute_instance_ap50_f1(gt, pred)
            cohort_ap.setdefault(cohort, []).append(m["ap50"])
            cohort_f1.setdefault(cohort, []).append(m["f1_50"])
            if preview_sample is None and gt.max() >= 15:
                preview_sample = (rgb.astype(np.uint8), pred)

        elif cohort == "deepliif_bc_validation":
            with Image.open(item["ihc"]) as im:
                rgb_u8 = np.asarray(im.convert("RGB"))
            with Image.open(item["seg_mask"]) as im:
                seg_u8 = np.asarray(im.convert("RGB"))
            gt, is_pos_map = load_deepliif_instance_gt(seg_u8)
            if not is_pos_map:
                continue
            chw = percentile_normalize_chw(np.transpose(rgb_u8.astype(np.float32), (2, 0, 1)))
            out = predict_padded_16(model, chw, device)
            pred = decode_instanseg_2d_np(out)
            m = compute_instance_ap50_f1(gt, pred)
            cohort_ap.setdefault(cohort, []).append(m["ap50"])
            cohort_f1.setdefault(cohort, []).append(m["f1_50"])
            gt_pct = 100.0 * sum(1 for v in is_pos_map.values() if v) / float(len(is_pos_map))
            pred_pct = _estimate_ki67_positive_fraction(rgb_u8, pred)
            ki67_abs_errs.append(abs(pred_pct - gt_pct))
            if preview_sample is None:
                preview_sample = (rgb_u8, pred)

        elif cohort == "deepliif_bc_validation_parquet":
            import pyarrow.parquet as pq  # type: ignore[import-not-found]

            tbl = pq.read_table(item["parquet"], columns=["ihc", "seg_mask"])
            for ihc_raw, seg_raw in zip(tbl["ihc"].to_pylist(), tbl["seg_mask"].to_pylist()):
                rgb_u8 = _decode_hf_image_field(ihc_raw)
                seg_u8 = _decode_hf_image_field(seg_raw)
                gt, is_pos_map = load_deepliif_instance_gt(seg_u8)
                if not is_pos_map:
                    continue
                chw = percentile_normalize_chw(np.transpose(rgb_u8.astype(np.float32), (2, 0, 1)))
                out = predict_padded_16(model, chw, device)
                pred = decode_instanseg_2d_np(out)
                m = compute_instance_ap50_f1(gt, pred)
                cohort_ap.setdefault("deepliif_bc_validation", []).append(m["ap50"])
                cohort_f1.setdefault("deepliif_bc_validation", []).append(m["f1_50"])
                gt_pct = 100.0 * sum(1 for v in is_pos_map.values() if v) / float(len(is_pos_map))
                pred_pct = _estimate_ki67_positive_fraction(rgb_u8, pred)
                ki67_abs_errs.append(abs(pred_pct - gt_pct))
                if preview_sample is None:
                    preview_sample = (rgb_u8, pred)

    summary: dict[str, Any] = {}
    for c in sorted(cohort_ap.keys()):
        summary[f"{c}_ap50"] = round(float(np.mean(cohort_ap[c])), 4)
        summary[f"{c}_f1_50"] = round(float(np.mean(cohort_f1[c])), 4)
        summary[f"{c}_n"] = len(cohort_ap[c])
    if ki67_abs_errs:
        summary["deepliif_bc_validation_ki67_mae_pp"] = round(float(np.mean(ki67_abs_errs)), 3)

    if variant == "fluo":
        primary = float(
            0.5 * summary.get("bbbc039_eval_ap50", 0.0)
            + 0.5 * summary.get("bbbc038_stage1_test_ap50", summary.get("bbbc039_eval_ap50", 0.0))
        )
    else:
        primary = float(
            0.6 * summary.get("bbbc038_he_eval_ap50", 0.0)
            + 0.4 * summary.get("deepliif_bc_validation_ap50", summary.get("bbbc038_he_eval_ap50", 0.0))
        )
    summary["primary_score"] = round(primary, 4)
    return summary, preview_sample


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def train(args: argparse.Namespace) -> int:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_id = f"pixelogy-nuclei-2d-{args.variant}"
    out_dir = args.out_dir / model_id
    out_dir.mkdir(parents=True, exist_ok=True)

    # Always run zero-leakage split & license audit before touching data!
    manifest, _ = build_all_splits(args.data_root, out_dir / "splits")

    if args.variant == "fluo":
        in_channels = 1
        train_pairs, eval_items = load_fluo_samples(manifest)
        datasets_used = ["Broad_BBBC038_train_fluo_CC0", "Broad_BBBC039_train_80pct_wells_CC0", "Broad_BBBC020_train_CC0"]
        tasks = ["nuclei_segmentation_fluo"]
        pretty_name = "Pixelogy Nuclei 2D Fluorescence"
    else:
        in_channels = 3
        train_pairs, eval_items = load_brightfield_samples(manifest, max_deepliif_train=args.max_deepliif)
        datasets_used = ["Broad_BBBC038_HE_train_80pct_CC0", "DeepLIIF_bc_train_CC_BY_4.0", "DeepLIIF_train_CC_BY_4.0"]
        tasks = ["nuclei_segmentation_he", "ihc_ki67_nuclei"]
        pretty_name = "Pixelogy Nuclei 2D Brightfield & H&E"

    if not train_pairs:
        raise RuntimeError(f"No training samples discovered for {model_id} under {args.data_root}")

    model = MobileUNetV2(in_channels=in_channels, out_channels=4, head_mode="instanseg_1head").to(device)
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        init_blob = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(init_blob["state_dict"], strict=True)
        print(f"[{model_id}] loaded init weights from {args.init_ckpt}", flush=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[{model_id}] device={device} params={n_params:,} "
        f"train_images={len(train_pairs)} eval_items={len(eval_items)}",
        flush=True,
    )

    dataset = Nuclei2DDataset(
        train_pairs,
        variant=args.variant,
        crop_size=args.crop_size,
        steps_per_epoch=args.samples_per_epoch,
        seed=args.seed,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_nuclei,
        drop_last=True,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    best_score = -1.0
    best_metrics: dict[str, Any] = {}
    best_preview: tuple[np.ndarray, np.ndarray] | None = None
    best_ckpt = out_dir / "best.pt"
    history: list[dict[str, Any]] = []

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        dataset.base_seed = args.seed + epoch * 100003
        running = {"total": 0.0, "seed": 0.0, "aff": 0.0, "rep": 0.0}
        n_steps = 0

        for batch in loader:
            img = batch["image"].to(device, non_blocking=True)
            lbl = batch["labels"].to(device, non_blocking=True)
            s_gt = batch["seed_map"].to(device, non_blocking=True)
            oy_gt = batch["off_y"].to(device, non_blocking=True)
            ox_gt = batch["off_x"].to(device, non_blocking=True)
            fg_gt = batch["fg_mask"].to(device, non_blocking=True)
            t_gt = batch["touch_mask"].to(device, non_blocking=True)
            r_gt = batch["bg_ring"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                pred = model(img)
            losses = instanseg_multi_task_loss(
                pred, lbl, s_gt, oy_gt, ox_gt, fg_gt, t_gt, r_gt, batch["instances"], max_target_sigma=14.0
            )
            scaler.scale(losses["total"]).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()

            for k in running:
                running[k] += float(losses[k].item())
            n_steps += 1

        scheduler.step()
        avg = {k: round(v / max(n_steps, 1), 4) for k, v in running.items()}

        should_eval = (epoch == 1) or (epoch % args.eval_every == 0) or (epoch == args.epochs)
        if should_eval:
            eval_metrics, preview = evaluate_held_out(model, eval_items, args.variant, device)
            rec = {"epoch": epoch, "lr": round(scheduler.get_last_lr()[0], 6), "loss": avg, "eval": eval_metrics}
            history.append(rec)
            print(
                f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s "
                f"loss={avg['total']:.4f} eval={json.dumps(eval_metrics)}",
                flush=True,
            )
            if eval_metrics["primary_score"] >= best_score:
                best_score = eval_metrics["primary_score"]
                best_metrics = eval_metrics
                if preview is not None:
                    best_preview = preview
                torch.save(
                    {
                        "model_id": model_id,
                        "epoch": epoch,
                        "state_dict": model.state_dict(),
                        "metrics": eval_metrics,
                        "in_channels": in_channels,
                    },
                    best_ckpt,
                )
        else:
            print(
                f"[{model_id}] epoch={epoch}/{args.epochs} elapsed={time.time()-t0:.0f}s loss={avg['total']:.4f}",
                flush=True,
            )

    # Reload best weights, export opset-17 FP32 + FP16 ONNX, verify parity, and generate previews
    ckpt = torch.load(best_ckpt, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    model.eval().cpu()

    export_info = export_and_package(
        model=model,
        model_id=model_id,
        name=pretty_name,
        out_dir=out_dir,
        dummy_shape=(1, in_channels, 256, 256),
        decoder_task="instanseg_2d",
        tasks=tasks,
        training_datasets=datasets_used,
        notes=(
            "Trained from scratch with zero-leakage deterministic splits on strictly permissive "
            "CC0/CC-BY-4.0 datasets. Outputs [seed_prob, offset_y, offset_x, sigma] matching "
            "Pixelogy's pure-Rust decode_instanseg_2d contract."
        ),
        metrics=best_metrics,
    )
    if best_preview is not None:
        save_instance_preview_pair(best_preview[0], best_preview[1], out_dir)

    report = {
        "model_id": model_id,
        "params": n_params,
        "best_metrics": best_metrics,
        "export": export_info,
        "history": history,
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"[{model_id}] DONE best_metrics={json.dumps(best_metrics)}", flush=True)
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Pixelogy 2D Nuclei MobileUNetV2 (MIT).")
    parser.add_argument("--variant", choices=["fluo", "brightfield"], required=True)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_DATA_ROOT", "./data")),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("PIXELOGY_OUT_DIR", "./outputs")),
    )
    parser.add_argument("--epochs", type=int, default=90)
    parser.add_argument("--samples-per-epoch", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--crop-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--max-deepliif", type=int, default=1200)
    parser.add_argument("--init-ckpt", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


if __name__ == "__main__":
    raise SystemExit(train(parse_args()))
